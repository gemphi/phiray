// The frame's parameters (`kernel.rs`'s `Camera`, kept in step field for
// field), shared by every kernel and the raster prepass.
struct Camera {
    n: u32, groups_x: u32, w: u32, h: u32,
    right: vec3<f32>, persp: u32,
    up: vec3<f32>, scale: f32,
    back: vec3<f32>, units: f32,
    pivot: vec3<f32>, aspect: f32,
    sun: vec3<f32>, dist: f32,
    sky: vec4<f32>,
    pan: vec2<f32>, ao: f32, eps: f32,
    frame: u32, grid: f32, count: u32, glow: u32,
    grid_color: vec4<f32>,
    env: vec4<f32>,
    split: vec4<u32>,
    view: vec4<f32>,
    envmap: u32, env_rot: f32, bounces: u32, env_cdf: u32,
    aperture: f32, focus: f32, blades: u32, blade_spin: f32,
    aperture_ratio: f32, env_hidden: u32, see_through: f32, grid_hide: u32,
    tile: vec4<u32>,
    film: vec4<u32>,
    preview: vec4<u32>,
    slice: vec4<u32>,
    insts: vec4<u32>,
    vis: vec4<u32>,
    taa: vec4<f32>,
    fx: vec4<f32>,
    outline: vec4<f32>,
    shade: vec4<u32>,
    single: vec4<f32>,
    cavity: vec4<f32>,
    ssao: vec4<u32>,
    shadow: vec4<f32>,
    shadow_fade: vec4<f32>,
    matcap: vec4<u32>,
    dof: vec4<f32>,
    outline_fx: vec4<f32>,
    outline_pick: vec4<f32>,
    outline_active: vec4<f32>,
    outline_move: vec4<f32>,
    // Adaptive Sampling: [threshold, min samples, step, on].
    adapt: vec4<f32>,
    // Light Paths ▸ Clamping: [direct, indirect, 0, 0]; 0 is no clamp.
    limit: vec4<f32>,
    // Max Bounces: [total, transparent, transmission, glossy], each plus
    // one; 0 keeps the fixed limits (`Camera::depth`).
    depth: vec4<u32>,
    // Pixel Filter and Caustics: [filter (0 phiray's own, 1 Box,
    // 2 Gaussian, 3 Blackman-Harris), width px, filter glossy, caustics
    // bits (1 reflective, 2 refractive)].
    integrator: vec4<f32>,
    // Volumes: [0, 0, 0, any]; any is 1 when the scene holds a medium.
    fog: vec4<f32>,
    lights: array<Light, 64>,
}
struct Light { pos: vec3<f32>, kind: u32, color: vec3<f32>, size: f32, dir: vec3<f32>, cone: f32, right: vec3<f32>, size_y: f32, shape: u32, blend: f32, spot_scale: vec2<f32> }
// `Light::shape` (`eLightAreaShape`): the two rounded shapes. Here rather
// than in `shadow.wgsl`, which only Material Preview's kernel includes —
// the path tracer needs them too, for an area light's own area (§57).
const AREA_DISK: u32 = 4u;
const AREA_ELLIPSE: u32 = 5u;
