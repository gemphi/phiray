//! What Adaptive Sampling saves on a heavy scene, and what it costs the
//! image: the same view refined with it off and on, by the GPU's own
//! clock, and the two images compared.
//!
//! The rows are the viewport's defaults as phiber resolves them
//! (`BAdaptive::of_viewport`): threshold 0.1 compared as 0.5, 32 samples
//! at least, checked every 16th.
//!
//! Run: `cargo run -p phiray --example adapt_cost`

use phiray::{Atlas, Camera, Gpu, Mode, Ray, Tracer, Tri};

const W: u32 = 1280;
const H: u32 = 720;
/// Cells along a side of the height field: two triangles a cell.
const SIDE: usize = 700;
/// The viewport's Max Samples as phiber ships it.
const SAMPLE_COUNT: u32 = 1024;
const ROW_LIST: [f32; 4] = [0.5, 32.0, 16.0, 1.0];

/// The field's height at `(x, y)`: waves a ray can be shadowed by and
/// bounce between, so closest-hit and any-hit rays both have work.
fn height(x: f32, y: f32) -> f32 {
    0.12 * (9.0 * x).sin() * (7.0 * y).cos() + 0.03 * (41.0 * x + 3.0).sin() * (37.0 * y).sin()
}

fn point(i: usize, j: usize) -> [f32; 3] {
    let x = i as f32 / SIDE as f32 * 2.0 - 1.0;
    let y = j as f32 / SIDE as f32 * 2.0 - 1.0;
    [x, y, height(x, y)]
}

fn flat(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-20);
    [n[0] / len, n[1] / len, n[2] / len]
}

fn field() -> Vec<Tri> {
    let albedo = [0.8, 0.6, 0.4, 1.0];
    let mut tris = Vec::with_capacity(SIDE * SIDE * 2);
    for j in 0..SIDE {
        for i in 0..SIDE {
            let (a, b, c, d) = (point(i, j), point(i + 1, j), point(i + 1, j + 1), point(i, j + 1));
            tris.push(Tri::new([a, b, c], [flat(a, b, c); 3], albedo));
            tris.push(Tri::new([a, c, d], [flat(a, c, d); 3], albedo));
        }
    }
    tris
}

/// Looking down on the field at 45 degrees.
fn camera() -> Camera {
    let s = std::f32::consts::FRAC_1_SQRT_2;
    Camera {
        right: [1.0, 0.0, 0.0],
        up: [0.0, s, s],
        back: [0.0, -s, s],
        dist: 2.6,
        units: 1.0,
        persp: 1,
        scale: 1.0,
        aspect: W as f32 / H as f32,
        sky: [0.2, 0.2, 0.2, 0.0],
        sun: [0.3, -0.5, 0.6],
        env: [0.3, 0.3, 0.3, 1.0],
        bounces: 4,
        ..Default::default()
    }
}

/// One refinement: the image, the GPU's milliseconds, the samples run,
/// and the open pixels at each check.
fn refine(gpu: &Gpu, scene: &[Tri], rows: [f32; 4]) -> (Vec<u8>, f64, u32, Vec<(u32, u32)>) {
    let mut tracer = Tracer::new(gpu, scene, &Atlas::default()).expect("a tracer for the field");
    tracer.set_mode(Mode::Rendered);
    tracer.set_samples(SAMPLE_COUNT);
    tracer.set_adaptive(rows);
    let (mut ms, mut ran, mut open_list) = (0.0, 0, Vec::new());
    loop {
        let (sample, done) = tracer.sample(gpu, camera(), W, H);
        ms += tracer.time().gpu.as_secs_f64() * 1e3;
        ran = sample + 1;
        let asked = rows[3] != 0.0 && sample > rows[1] as u32 && sample & 15 == 15;
        let open = asked.then(|| tracer.unconverged(gpu)).flatten();
        if let Some(open) = open {
            open_list.push((sample, open));
        }
        if done || open == Some(0) {
            break;
        }
    }
    (tracer.pixels(gpu), ms, ran, open_list)
}

fn main() {
    let Some(gpu) = Ray::gpu() else {
        println!("no GPU: nothing to measure");
        return;
    };
    let scene = field();
    println!("{} x {}, {} triangles, {} on {:?}, up to {} samples", W, H, scene.len(), gpu.info.name, gpu.info.backend, SAMPLE_COUNT);
    let (plain, plain_ms, plain_ran, _) = refine(&gpu, &scene, [0.0; 4]);
    println!("off: {plain_ran} samples, {:.1} s of GPU", plain_ms / 1e3);
    let (adapted, ms, ran, open_list) = refine(&gpu, &scene, ROW_LIST);
    println!("on : {ran} samples, {:.1} s of GPU, {:.1}x less", ms / 1e3, plain_ms / ms.max(1e-9));
    for (sample, open) in &open_list {
        println!("  sample {sample}: {open} pixels open ({:.1}%)", f64::from(*open) * 100.0 / f64::from(W * H));
    }
    // The two images, channel by channel on the 0..255 scale.
    let gap_list: Vec<u8> = plain.iter().zip(&adapted).map(|(a, b)| a.abs_diff(*b)).collect();
    let mean = gap_list.iter().map(|g| f64::from(*g)).sum::<f64>() / gap_list.len().max(1) as f64;
    let most = gap_list.iter().copied().max().unwrap_or(0);
    let over = gap_list.iter().filter(|g| **g > 8).count();
    println!("image gap, on against off: mean {mean:.2} of 255, most {most}, {over} of {} channels over 8", gap_list.len());
}
