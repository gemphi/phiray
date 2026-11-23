// A homogeneous volume along the camera's path: fog in a box. Cycles'
// `kernel/integrator/shade_volume.h` for the one case of a constant
// medium (`volume_integrate_homogeneous`), with the distance sampled
// against the mean of the three channels' extinction and the channels
// weighted back by what each really does.
//
// The medium belongs to a mesh: its faces are no surface at all, and
// their material carries the coefficients under a tag (`Tri::with_medium`,
// a Subsurface Weight of -1). A ray is inside from a front face of that
// mesh to the next back face. The camera may stand inside to begin with —
// a city wrapped in a fog box — where most rays meet a building long
// before they meet the box, so where the camera starts is asked once per
// sample (`fog_start`), by a ray straight up that walks through whatever
// it meets until it meets a boundary: its back, and the camera is inside.
//
// What is here: scattering of the lamps and the world into the camera's
// ray, once, and the dimming of what lies beyond. What is not: the lean
// of the phase function (every direction scatters alike, `g = 0`), light
// scattered more than once, the dimming of shadow rays and of bounced
// light on their way through, and emission. A density that varies is a
// texture read along the ray (`fog_density`, `fog_reach`); there the three
// channels are dimmed as one, by their mean.

// `m` is the boundary's material and `inst` the instance it was met
// through: a density that varies is a texture in that material's first
// slot, read in that object's space (`fog_density`).
struct Fog { on: bool, scatter: vec3<f32>, extinction: vec3<f32>, m: u32, inst: u32 }

fn fog_none() -> Fog { return Fog(false, vec3<f32>(0.0), vec3<f32>(0.0), 0u, 0u); }

// Whether `t` is a face of a volume's boundary.
fn fog_wall(t: Tri) -> bool { return t.sss < 0.0; }

// The medium behind a boundary face of material `m`, met through `inst`.
fn fog_of(t: Tri, m: u32, inst: u32) -> Fog { return Fog(true, t.sheen_tint, t.sss_radius, m, inst); }

// Whether the medium's density is a texture's (`Fog.m`'s first slot).
fn fog_varies(fog: Fog) -> bool { return proc_kind(fog.m + 32u) != PROC_NONE; }

// The share of its full density the medium has at `at`: the texture's
// value there, through its ramp, held to 0..1.
fn fog_density(fog: Fog, at: vec3<f32>) -> f32 {
    return clamp(proc_value(fog.m + 32u, object_point(fog.inst, at), vec2<f32>(0.0), fog.inst).w, 0.0, 1.0);
}

// How many steps a ray takes through a medium of varying density.
const FOG_STEP: u32 = 48u;

// How many surfaces the start ray walks through looking for a boundary.
const FOG_PROBE: u32 = 12u;

// The medium `o` stands in: the first boundary straight up, met from
// behind. Nothing met, or a boundary met from in front, is open air.
fn fog_start(o: vec3<f32>) -> Fog {
    let up = vec3<f32>(0.0, 0.0, 1.0);
    var at = o;
    for (var k = 0u; k < FOG_PROBE; k++) {
        let h = trace(at, up, INF, false);
        if (h.tri == 0xffffffffu) { break; }
        let t = tri_with(h, mat_at(h.tri));
        if (fog_wall(t)) {
            if (dot(world_ng(h, t), up) > 0.0) { return fog_of(t, mat_at(h.tri), inst_at(h.inst)); }
            break;
        }
        let met = at + up * h.t;
        at = met + up * (through_lift(met, h.t) * 4.0);
    }
    return fog_none();
}

// The mean extinction the distance is sampled by.
fn fog_mean(fog: Fog) -> f32 {
    return max((fog.extinction.x + fog.extinction.y + fog.extinction.z) / 3.0, 1e-9);
}

// How far the ray from `o` along `d` goes before it scatters, or past
// `limit` when it does not within it. An even medium: one draw against
// the mean extinction. A varying one: Woodcock's walk (delta tracking,
// `volume_integrate_heterogeneous` does the same job by ray marching) —
// steps drawn against the full density, each a real scatter with the
// chance of the density's share there. A walk out of steps passes, which
// loses the fog beyond that many free paths.
fn fog_reach(fog: Fog, o: vec3<f32>, d: vec3<f32>, limit: f32, seed: ptr<function, u32>) -> f32 {
    let mean = fog_mean(fog);
    var far = -log(max(1.0 - rnd(seed), 1e-12)) / mean;
    if (!fog_varies(fog)) { return far; }
    for (var k = 0u; k < FOG_STEP; k++) {
        if (far >= limit) { return far; }
        if (rnd(seed) < fog_density(fog, o + d * far)) { return far; }
        far += -log(max(1.0 - rnd(seed), 1e-12)) / mean;
    }
    return limit + 1.0;
}

// What a scatter at distance `s` carries: the scattering there over the
// density it was sampled with, each channel dimmed by its own extinction.
fn fog_weight(fog: Fog, s: f32) -> vec3<f32> {
    let mean = fog_mean(fog);
    // A varying medium's walk already chose the point by its density;
    // what is left is the scattering's colour over the mean it walked by
    // (the channels' own extinctions are taken as that mean).
    if (fog_varies(fog)) { return fog.scatter / mean; }
    return fog.scatter * exp(-fog.extinction * s) / (mean * exp(-mean * s));
}

// What a ray that crossed `t` of the medium without scattering keeps: its
// channels' transmittance over the chance it had of getting through.
fn fog_pass(fog: Fog, t: f32) -> vec3<f32> {
    if (fog_varies(fog)) { return vec3<f32>(1.0); }
    return exp(-fog.extinction * t) / exp(-fog_mean(fog) * t);
}

// The light a point in the medium sends on, scattering every way alike.
// A point that scatters evenly is the mean of flat white surfaces facing
// every way: a light of irradiance `E` gives `E / 4π` from the one and,
// over all facings, `E · mean(cos⁺) / π = E / 4π` from the others. So one
// facing is drawn and lit as a surface is (`direct`), with every lamp,
// emitter and the world it already knows.
fn fog_light(at: vec3<f32>, seed: ptr<function, u32>) -> vec3<f32> {
    let facing = walk_dir(vec3<f32>(0.0, 0.0, 1.0), 1.0 - 2.0 * rnd(seed), rnd(seed));
    return direct(plain_surf(at, facing, facing, vec3<f32>(1.0), vec3<f32>(0.0), 1.0), seed, true, false);
}
