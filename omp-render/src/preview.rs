//! Material preview: a sphere of one [`MaterialAppearance`] on a checkered studio floor, path traced headless on the shared
//! device ([`super::pt::shared`]) under the `Studio` environment ([`super::env`]). Used for the swatches of the material editor
//! and of the assistant; the image shows base color, metal / roughness, transmission and refraction, emission and texture maps.

use super::accel::BuildQuality;
use super::env::{self, EnvPreset, EnvSettings};
use super::pt::{self, ColorMode, PtCamera, PtOptions};
use super::pt_scene::{PtGeometry, PtMaterial, PtSphere, PtTri};
use omp_core::materials::MaterialAppearance;
use std::path::Path;

/// Background of the few pixels no surface covers (sRGB).
const BG: [u8; 3] = [236, 236, 238];

/// The checkered floor and back wall: `n` x `n` tiles of `tile` m on z = `z0`, and the wall at y = `y_wall` up to `top`.
fn backdrop(g: &mut PtGeometry, z0: f64, y_wall: f64, top: f64) {
    let mat = g.add_material(PtMaterial::pbr(0.0, 0.85));
    let (light, dark) = ([206u8, 206, 210, 255], [150u8, 150, 156, 255]);
    let tile = 0.5;
    let n = 16i32;
    let x0 = -0.5 * n as f64 * tile;
    let y_front = y_wall - n as f64 * tile;
    let quad = |g: &mut PtGeometry, c: [[f64; 3]; 4], nrm: [f32; 3], col: [u8; 4]| {
        for idx in [[0usize, 1, 2], [0, 2, 3]] {
            g.tris.push(PtTri {
                v: idx.map(|i| c[i]),
                n: [nrm; 3],
                rgba: [col; 3],
                val: [f32::NAN; 3],
                mat,
                unlit: false,
                no_shadow: false,
            });
        }
    };
    for i in 0..n {
        for j in 0..n {
            let (xa, ya) = (x0 + i as f64 * tile, y_front + j as f64 * tile);
            let col = if (i + j) % 2 == 0 { light } else { dark };
            quad(
                g,
                [[xa, ya, z0], [xa + tile, ya, z0], [xa + tile, ya + tile, z0], [xa, ya + tile, z0]],
                [0.0, 0.0, 1.0],
                col,
            );
        }
    }
    // the wall: the same checker, facing -y (toward the camera)
    let rows = ((top - z0) / tile).ceil() as i32;
    for i in 0..n {
        for k in 0..rows {
            let (xa, za) = (x0 + i as f64 * tile, z0 + k as f64 * tile);
            let col = if (i + k) % 2 == 0 { dark } else { light };
            quad(
                g,
                [[xa, y_wall, za], [xa, y_wall, za + tile], [xa + tile, y_wall, za + tile], [xa + tile, y_wall, za]],
                [0.0, -1.0, 0.0],
                col,
            );
        }
    }
}

/// A `size` x `size` RGBA8 image (rows from the top) of a unit sphere of the appearance `app` on a checkered floor, lit by the
/// `Studio` environment, with `spp` samples per pixel (cinematic tone curve). Texture paths are resolved against `base_dir`.
/// Err without a graphics adapter with compute shaders, or when the size is outside 16 to 1024 pixels.
pub fn material_preview(
    app: &MaterialAppearance,
    base_dir: Option<&Path>,
    size: u32,
    spp: u32,
) -> Result<Vec<u8>, String> {
    if !(16..=1024).contains(&size) {
        return Err(format!("material preview: size {size} is outside 16 to 1024 pixels"));
    }
    let tracer = pt::shared()?;
    // one headless job at a time on the shared device (a still or export may run at the same time)
    let _job = pt::job_lock();
    let mut g = PtGeometry::default();
    let z0 = -1.0;
    backdrop(&mut g, z0, 3.0, 4.0);
    // the sphere: the material of the appearance (transmission, emission, maps); its color and opacity as in the 3D viewer
    let mat = g.appearance_material(app, base_dir);
    let m = g.add_material(mat);
    let alpha = ((app.opacity.clamp(0.05, 1.0) * 255.0).round() as u8).min(app.color[3].max(13));
    let col = [app.color[0], app.color[1], app.color[2], alpha];
    // a slight tilt shows the triplanar projection on three faces
    let q = {
        let (a, b) = (0.35f64, -0.5f64);
        let (qa, qb) = ([(0.5 * a).cos(), (0.5 * a).sin(), 0.0, 0.0], [(0.5 * b).cos(), 0.0, 0.0, (0.5 * b).sin()]);
        // qb * qa
        [
            qb[0] * qa[0] - qb[1] * qa[1] - qb[2] * qa[2] - qb[3] * qa[3],
            qb[0] * qa[1] + qb[1] * qa[0] + qb[2] * qa[3] - qb[3] * qa[2],
            qb[0] * qa[2] - qb[1] * qa[3] + qb[2] * qa[0] + qb[3] * qa[1],
            qb[0] * qa[3] + qb[1] * qa[2] - qb[2] * qa[1] + qb[3] * qa[0],
        ]
    };
    g.spheres.push(PtSphere { c: [0.0, 0.0, z0 + 1.0 + 1e-3], r: 1.0, q, rgba: [col; 2], mat: m });
    // the studio, key light from the upper left of the camera
    let key = {
        let d = [-0.55f64, -0.65, 0.75];
        let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        d.map(|v| v / l)
    };
    let lighting = env::lighting(&EnvSettings { preset: EnvPreset::Studio, ..EnvSettings::default() }, key, base_dir)?;
    let sc = tracer.prepare(&g, &lighting, BuildQuality::Fast)?;
    let space = sc.space();
    let eye = [0.0f64, -5.2, 1.15];
    let target = [0.0f64, 0.0, z0 + 1.0];
    let f = {
        let d = [target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]];
        let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        d.map(|v| v / l)
    };
    let r = {
        let l = (f[0] * f[0] + f[1] * f[1]).sqrt().max(1e-12);
        [f[1] / l, -f[0] / l, 0.0]
    };
    let up = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]];
    let to_r = |p: [f64; 3]| [0, 1, 2].map(|k| ((p[k] - space.center[k]) / space.radius) as f32);
    let v = |a: [f64; 3]| a.map(|x| x as f32);
    // vertical field of view 30 deg
    let focal = (size as f64 * 0.5) / 15f64.to_radians().tan();
    let cam = PtCamera {
        o: to_r(eye),
        f: v(f),
        r: v(r),
        u: v(up),
        c: [size as f32 * 0.5, size as f32 * 0.5],
        scale: focal as f32,
        ortho: false,
        width: size,
        height: size,
    };
    let opts = PtOptions {
        spp: spp.max(1),
        max_depth: 8,
        seed: 1,
        mode: ColorMode::Cinematic,
        exposure_ev: 0.0,
        ..Default::default()
    };
    let img = tracer.render(&sc, &cam, &opts)?;
    Ok(img.to_rgba8(BG, ColorMode::Cinematic, 0.0))
}
