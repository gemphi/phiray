// Subsurface scattering as a random walk under the surface — Cycles'
// `kernel/integrator/subsurface_random_walk.h` ("Practical and Controllable
// Subsurface Scattering for Production Path Tracing", Chiang, Kutz, Burley,
// 2016), with its Dwivedi guiding (Křivánek and d'Eon 2014; Meng, Hanika,
// Dachsbacher 2016; d'Eon and Křivánek 2020).
//
// Light that enters skin leaves it somewhere else: a crease between an arm
// and a torso is lit from inside, and a shadow's edge goes red. The
// stand-in this replaces at the camera's hit (`brdf.wgsl`'s `bleed`) only
// wrapped the diffuse lobe past the terminator, so a crease stayed a black
// line and skin read as painted plastic.
//
// What is ported: the Van de Hulst albedo mapping, classic and guided
// (forward and backward) sampling under the balance heuristic, the three
// colour channels under the same. What is not: anisotropy (the walk is
// isotropic, `g = 0`, which is the Principled default). The walk casts
// against the object it went in through and nothing else
// (`scene_intersect_local`, here `trace_blas`): an eye in its socket or a
// dress lying on the skin is not the medium's boundary.

// Cycles' `BSSRDF_MAX_BOUNCES` is 256. A megakernel pays for the longest
// walk in a warp, so the bound is lower; a walk that reaches it brings
// nothing back, which loses a little light in the deepest media.
const WALK_STEPS: u32 = 96u;
// `VOLUME_THROUGHPUT_EPSILON`.
const WALK_FLOOR: f32 = 1e-6;

// The largest share of a material's scattering distance one point of it
// can hold, as the scene packs it (`phiphx`, `scene/texture_scale.rs`,
// `REACH`): the alpha of the roughness map, 254 of 255 being this many
// times the distance. An image plugged straight into Roughness is opaque,
// and opaque says nothing: the distance stands.
const WALK_REACH: f32 = 4.0;

fn walk_reach(alpha: f32) -> f32 {
    return select(alpha * (255.0 / 254.0) * WALK_REACH, 1.0, alpha > 0.998);
}

struct Walk { ok: bool, pos: vec3<f32>, n: vec3<f32>, thr: vec3<f32> }

// `subsurface_random_walk_remap`, the Van de Hulst form with `g = 0`: the
// single-scatter albedo that multiple scattering turns into the surface
// colour ("A Hitchhiker's Guide to Multiple Scattering", d'Eon, Eq. 53.7).
fn walk_alpha(color: vec3<f32>) -> vec3<f32> {
    let s = 4.20863 * color - sqrt(9.59217 + 41.6808 * color + 17.7126 * color * color) + 4.09712;
    return clamp(vec3<f32>(1.0) - s * s, vec3<f32>(0.0), vec3<f32>(0.999999));
}

// `diffusion_length_dwivedi`, Eq. 67 of d'Eon and Křivánek 2020.
fn walk_diffusion_length(alpha: f32) -> f32 {
    return 1.0 / sqrt(max(1.0 - pow(alpha, 2.44294 - 0.0215813 * alpha + 0.578637 / alpha), 1e-12));
}

// `subsurface_random_walk_pdf`: the density of stopping at `t`, or of
// reaching a surface there.
fn walk_pdf(sigma_t: vec3<f32>, t: f32, hit: bool) -> vec3<f32> {
    let tr = exp(-sigma_t * t);
    return select(sigma_t * tr, tr, hit);
}

// A direction at `cos_theta` to `axis`, turned by `turn` of a circle
// (`direction_from_cosine`).
fn walk_dir(axis: vec3<f32>, cos_theta: f32, turn: f32) -> vec3<f32> {
    let sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
    let phi = 2.0 * PI * turn;
    return normalize(onb(axis, sin_theta * cos(phi), sin_theta * sin(phi)) + axis * cos_theta);
}

// Walk in at `hit` on instance `inst`, whose outward geometric normal is
// `ng` and shading normal `n`, through a medium of surface colour `albedo`
// and mean free path `radius` (world units). `ok` with the point it left
// by, the outward normal there and what the walk did to the light; not
// `ok` when it never came out.
//
// The throughput starts at one: the caller's weight carries everything
// about the closure but its albedo, which the scattering supplies
// (`subsurface_random_walk_coefficients` divides it out for that reason).
fn subsurface_walk(hit: vec3<f32>, ng: vec3<f32>, n: vec3<f32>, inst: u32, lift: f32, albedo: vec3<f32>, radius: vec3<f32>, seed: ptr<function, u32>) -> Walk {
    var walk = Walk(false, hit, n, vec3<f32>(0.0));
    let color = clamp(albedo, vec3<f32>(0.0), vec3<f32>(1.0));
    var alpha = walk_alpha(color);
    let sigma_t = vec3<f32>(1.0) / max(radius, vec3<f32>(1e-16));
    var thr = vec3<f32>(1.0);
    // "With low albedo values (like 0.025) we get diffusion_length 1.0 and
    // infinite phase functions … increase alpha and reduce the throughput
    // to compensate."
    let low = alpha < vec3<f32>(0.2);
    thr = select(thr, thr * alpha / 0.2, low);
    alpha = select(alpha, vec3<f32>(0.2), low);
    let sigma_s = sigma_t * alpha;
    let spread = walk_diffusion_length(max(alpha.x, max(alpha.y, alpha.z)));
    if (!(spread > 1.0)) { return walk; }
    let phase_log = log((spread + 1.0) / (spread - 1.0));
    // An isotropic phase function: one over the sphere.
    let phase = 1.0 / (4.0 * PI);

    var pos = hit - ng * lift;
    var dir = cosine_dir(-n, seed);
    if (dot(dir, ng) >= 0.0) { dir = cosine_dir(-ng, seed); }
    var met = false;
    var opposite = false;
    var opposite_far = 0.0;
    var last = Hit(INF, 0xffffffffu, 0.0, 0.0, 0u);
    for (var hop = 0u; hop < WALK_STEPS; hop++) {
        // "Back to isotropic heuristic from Blender" past the similarity
        // level; before it, the compromise between guiding and classic.
        let guided_share = select(0.75, 0.5, hop <= 9u);
        // One colour channel a hop, by what it still carries
        // (`volume_sample_channel`).
        let carry = abs(alpha * thr);
        let total = carry.x + carry.y + carry.z;
        let channel_pdf = select(vec3<f32>(1.0 / 3.0), carry / total, total > 0.0);
        let pick = rnd(seed);
        var sample_sigma = sigma_t.z;
        if (pick < channel_pdf.x) { sample_sigma = sigma_t.x; } else if (pick < channel_pdf.x + channel_pdf.y) { sample_sigma = sigma_t.y; }
        let rand_t = rnd(seed);

        var back_share = 0.0;
        var forward_factor = 0.0;
        var forward_stretch = 1.0;
        var back_factor = 0.0;
        var back_stretch = 1.0;
        // The first ray's direction is the way in; after it, scatter.
        if (hop > 0u) {
            let guided = rnd(seed) < guided_share;
            var guide_back = false;
            if (opposite) {
                let x = clamp(dot(pos - hit, -n), 0.0, opposite_far);
                back_share = 1.0 / (1.0 + exp((opposite_far - 2.0 * x) / spread));
                guide_back = rnd(seed) < back_share;
            }
            let ra = rnd(seed);
            let rb = rnd(seed);
            var cos_theta = 0.0;
            if (guided) {
                // `sample_phase_dwivedi`, mirrored for the far side.
                cos_theta = spread - (spread + 1.0) * exp(-ra * phase_log);
                if (guide_back) { cos_theta = -cos_theta; }
                dir = walk_dir(n, clamp(cos_theta, -1.0, 1.0), rb);
            } else {
                dir = walk_dir(vec3<f32>(0.0, 0.0, 1.0), 1.0 - 2.0 * ra, rb);
                cos_theta = dot(dir, n);
            }
            // `eval_phase_dwivedi` over the phase function, each way.
            forward_factor = (1.0 / (2.0 * PI)) / ((spread - cos_theta) * phase_log) / phase;
            back_factor = (1.0 / (2.0 * PI)) / ((spread + cos_theta) * phase_log) / phase;
            forward_stretch = 1.0 - cos_theta / spread;
            back_stretch = 1.0 + cos_theta / spread;
            if (guided) { sample_sigma *= select(forward_stretch, back_stretch, guide_back); }
        }

        var t = -log(max(1.0 - rand_t, 1e-12)) / sample_sigma;
        // "On the first bounce, we use the ray-cast to check if the
        // opposite side is nearby."
        var reach = t;
        if (hop == 0u) { reach = max(t, 10.0 / min(sigma_t.x, min(sigma_t.y, sigma_t.z))); }
        // Against this object alone (`scene_intersect_local`): what stands
        // inside the medium or lies against it is not its boundary.
        var h = Hit(reach, 0xffffffffu, 0.0, 0.0, inst);
        trace_blas(inst, pos, dir, false, &h);
        met = h.tri != 0xffffffffu;
        if (met) { reach = h.t; last = h; }
        if (hop == 0u) {
            if (met) {
                opposite = true;
                opposite_far = dot(pos + dir * reach - hit, -n);
            }
            met = reach < t;
        }
        if (met) { t = reach; }
        pos += dir * t;

        let tr = exp(-sigma_t * t);
        var pdf = select(sigma_t * tr, tr, met);
        if (hop > 0u) {
            var guided_pdf = walk_pdf(forward_stretch * sigma_t, t, met);
            if (opposite) {
                let back_pdf = walk_pdf(back_stretch * sigma_t, t, met);
                guided_pdf = mix(guided_pdf * forward_factor, back_pdf * back_factor, back_share);
            } else {
                guided_pdf *= forward_factor;
            }
            pdf = mix(pdf, guided_pdf, guided_share);
        }
        thr *= select(sigma_s * tr, tr, met) / max(dot(channel_pdf, pdf), 1e-30);
        if (met) { break; }
        if (max(thr.x, max(thr.y, thr.z)) < WALK_FLOOR) { break; }
    }
    if (!met) { return walk; }
    // The way out: the face's own normals, turned to the side the walk
    // left by.
    let face_mat = mat_at(last.tri);
    let tri = tri_with(last, face_mat);
    let g0 = world_ng(last, tri);
    let g = select(-g0, g0, dot(g0, dir) > 0.0);
    let w = 1.0 - last.u - last.v;
    var shade_n = tri.na * w + tri.nb * last.u + tri.nc * last.v;
    shade_n = select(g, normalize(shade_n) * select(-1.0, 1.0, dot(shade_n, g) > 0.0), dot(shade_n, shade_n) > 1e-12);
    walk.ok = true;
    walk.pos = pos + g * lift;
    walk.n = shade_n;
    walk.thr = thr;
    return walk;
}
