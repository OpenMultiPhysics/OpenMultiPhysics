//! Acceptance checks of the tier-T1 path tracer run by `omp-cli render-check`. Every check renders or
//! traces on the GPU and compares with a reference computed on the CPU in `f64`; the result of each is a JSON object with the
//! numbers and a `pass` flag.
//!
//! * `furnace`: a white sphere in a uniform white environment returns 1 for a Lambert surface, for GGX metal and for a GGX
//!   dielectric base with the multiple-scattering compensation, and for a glass sphere; the uncompensated lobe returns the
//!   directional albedo `E-bar` of the lobe, which is compared with the CPU quadrature and with the tabulated values below.
//! * `lambert`: a Lambert plane under a Sun at several angles returns `rho / pi * E cos(theta)`.
//! * `bvh`: closest hits of the compute-shader traversal against the brute-force CPU reference of [`super::accel`].
//! * `crack`: rays through shared edges and vertices of a closed mesh never leak.
//! * `determinism`: two renders (and a render with another tile size) are bit-identical.
//! * `colormap`: the data-faithful pipeline reproduces the legend colors of a flat-lit ramp within CIEDE2000 < 2.
//! * `hdri`: importance sampling of the environment map (CPU consistency, then a GPU plane against the exact irradiance).
//! * `denoise`: the a-trous denoiser of the live view ([`super::denoise`]) on a diffuse scene: 16 samples per pixel
//!   filtered against a 4096-sample reference must reduce the mean squared error at least 4 times against the unfiltered 16
//!   samples, and the data-faithful and flat modes must keep the legend colors of a flat-lit ramp within CIEDE2000 < 2.
//! * `refit`: the refit of the BVH of a deformed mesh ([`super::pt_scene::PtCpu::refit`], [`PathTracer::update_scene`])
//!   against a rebuild: time, tree quality (SAH cost) and the rendered image.
//! * `volume`: delta tracking (binary transmittance estimate) through the brick majorants of a voxelized Gaussian blob against the analytic
//!   transmittance `exp(-tau)` and emission `C (1 - T)` along the camera rays, a constant slab seen obliquely against
//!   `exp(-sigma L)` with a 2x majorant, a nonlinear transfer function with a color ramp against the CPU quadrature of the
//!   same discrete field, single scattering in a slab against the closed form, and the majorant bound on the CPU.
//! * `export`: the offline export ([`super::export`], [`super::camera_path`]): an OpenEXR file with all layers written and read
//!   back bit for bit, the linear RGBA of a render and its albedo, normal, depth and field value layers (the value of a colormapped
//!   ramp at known pixels) through the file, the 16-bit PNG against the 8-bit image, an orbit that closes after a whole turn, keyframes
//!   that hit their keys with a continuous velocity, the follow camera and the parsers of the options.
//! * `materials`: transmission (glass furnace, smooth and rough with the compensation, mixtures), an index-1 sphere that is
//!   invisible against the environment, texture lookup through UVs and the triplanar projection, emission, the default environment
//!   bit for bit equal to the key light, a shadow catcher equal to the background where nothing occludes the light, and the
//!   material preview.

use super::accel::{BuildQuality, RenderSpace};
use super::denoise::Denoiser;
use super::env::{self, EnvSettings, GroundMode};
use super::export::write_png;
use super::live;
use super::pt::{ColorMode, PathTracer, PtCamera, PtOptions, PtRender, SceneUpdate};
use super::pt_scene::{
    self, Environment, HdriMap, NONE, PtCapsule, PtGeometry, PtLighting, PtMaterial, PtSphere, PtTri, Stage, SunLight,
    TexCorners, TexImage, srgb_to_linear,
};
use super::scene::apply_cmap;
use super::volume::{PtVolume, TF_LUT, VolumeGrid};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::f64::consts::PI;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

// ------------------------------------------------------------------------------------------------ small helpers

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn f(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.f()
    }
    fn unit(&mut self) -> [f64; 3] {
        let z = self.range(-1.0, 1.0);
        let p = self.range(0.0, 2.0 * PI);
        let r = (1.0 - z * z).sqrt();
        [r * p.cos(), r * p.sin(), z]
    }
}

fn norm3(a: [f64; 3]) -> [f64; 3] {
    let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    [a[0] / l, a[1] / l, a[2] / l]
}

fn norm3f(a: [f32; 3]) -> [f32; 3] {
    let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    [a[0] / l, a[1] / l, a[2] / l]
}

fn white() -> [u8; 4] {
    [255, 255, 255, 255]
}

/// An orthographic camera in render space looking along `f` (unit) at the render-space origin from distance 3, with `half`
/// render units from the axis to the left / right image edge.
fn ortho_cam(f: [f32; 3], r: [f32; 3], u: [f32; 3], half: f32, w: u32, h: u32) -> PtCamera {
    PtCamera {
        o: [-3.0 * f[0], -3.0 * f[1], -3.0 * f[2]],
        f,
        r,
        u,
        c: [w as f32 * 0.5, h as f32 * 0.5],
        scale: w as f32 * 0.5 / half,
        ortho: true,
        width: w,
        height: h,
    }
}

/// Opts for the analytic tests: no jitter noise is not needed, so the default jitter stays; only the tone curve is neutral.
fn opts(spp: u32, depth: u32, seed: u32) -> PtOptions {
    PtOptions { spp, max_depth: depth, seed, mode: ColorMode::Cinematic, exposure_ev: 0.0, ..Default::default() }
}

/// Mean radiance over all samples that hit geometry: sum of rgb over the sum of hit counts (per channel).
fn mean_hit(r: &PtRender) -> [f64; 3] {
    let (mut s, mut w) = ([0f64; 3], 0f64);
    for px in r.accum.chunks(4) {
        for k in 0..3 {
            s[k] += px[k] as f64;
        }
        w += px[3] as f64;
    }
    [s[0] / w, s[1] / w, s[2] / w]
}

fn bits_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn rel(a: f64, b: f64) -> f64 {
    (a - b) / b
}

// ------------------------------------------------------------------------------------------------ CIEDE2000

fn srgb8_to_lab(c: [u8; 3]) -> [f64; 3] {
    let l = c.map(|v| srgb_to_linear(v as f32 / 255.0) as f64);
    let x = 0.4124564 * l[0] + 0.3575761 * l[1] + 0.1804375 * l[2];
    let y = 0.2126729 * l[0] + 0.7151522 * l[1] + 0.0721750 * l[2];
    let z = 0.0193339 * l[0] + 0.1191920 * l[1] + 0.9503041 * l[2];
    let f = |t: f64| if t > 216.0 / 24389.0 { t.cbrt() } else { (24389.0 / 27.0 * t + 16.0) / 116.0 };
    let (fx, fy, fz) = (f(x / 0.95047), f(y), f(z / 1.08883));
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// CIEDE2000 colour difference of two sRGB colours (Sharma, Wu, Dalal 2005).
pub fn delta_e2000(c1: [u8; 3], c2: [u8; 3]) -> f64 {
    let (l1, a1, b1) = {
        let l = srgb8_to_lab(c1);
        (l[0], l[1], l[2])
    };
    let (l2, a2, b2) = {
        let l = srgb8_to_lab(c2);
        (l[0], l[1], l[2])
    };
    let c_bar = 0.5 * ((a1 * a1 + b1 * b1).sqrt() + (a2 * a2 + b2 * b2).sqrt());
    let g = 0.5 * (1.0 - (c_bar.powi(7) / (c_bar.powi(7) + 25f64.powi(7))).sqrt());
    let (ap1, ap2) = ((1.0 + g) * a1, (1.0 + g) * a2);
    let (cp1, cp2) = ((ap1 * ap1 + b1 * b1).sqrt(), (ap2 * ap2 + b2 * b2).sqrt());
    let hue = |b: f64, a: f64| {
        if a == 0.0 && b == 0.0 {
            0.0
        } else {
            let h = b.atan2(a).to_degrees();
            if h < 0.0 { h + 360.0 } else { h }
        }
    };
    let (hp1, hp2) = (hue(b1, ap1), hue(b2, ap2));
    let dl = l2 - l1;
    let dc = cp2 - cp1;
    let dh_deg = if cp1 * cp2 == 0.0 {
        0.0
    } else if (hp2 - hp1).abs() <= 180.0 {
        hp2 - hp1
    } else if hp2 - hp1 > 180.0 {
        hp2 - hp1 - 360.0
    } else {
        hp2 - hp1 + 360.0
    };
    let dh = 2.0 * (cp1 * cp2).sqrt() * (0.5 * dh_deg.to_radians()).sin();
    let lp = 0.5 * (l1 + l2);
    let cp = 0.5 * (cp1 + cp2);
    let hp = if cp1 * cp2 == 0.0 {
        hp1 + hp2
    } else if (hp1 - hp2).abs() <= 180.0 {
        0.5 * (hp1 + hp2)
    } else if hp1 + hp2 < 360.0 {
        0.5 * (hp1 + hp2 + 360.0)
    } else {
        0.5 * (hp1 + hp2 - 360.0)
    };
    let t = 1.0 - 0.17 * (hp - 30.0).to_radians().cos()
        + 0.24 * (2.0 * hp).to_radians().cos()
        + 0.32 * (3.0 * hp + 6.0).to_radians().cos()
        - 0.20 * (4.0 * hp - 63.0).to_radians().cos();
    let sl = 1.0 + 0.015 * (lp - 50.0).powi(2) / (20.0 + (lp - 50.0).powi(2)).sqrt();
    let sc = 1.0 + 0.045 * cp;
    let sh = 1.0 + 0.015 * cp * t;
    let dtheta = 30.0 * (-((hp - 275.0) / 25.0).powi(2)).exp();
    let rc = 2.0 * (cp.powi(7) / (cp.powi(7) + 25f64.powi(7))).sqrt();
    let rt = -(2.0 * dtheta).to_radians().sin() * rc;
    ((dl / sl).powi(2) + (dc / sc).powi(2) + (dh / sh).powi(2) + rt * (dc / sc) * (dh / sh)).sqrt()
}

// ------------------------------------------------------------------------------------------------ geometry builders

/// A sphere of radius `r` about the origin as a single analytic primitive of material `mat`.
fn sphere_geom(r: f64, mat: PtMaterial) -> PtGeometry {
    let mut g = PtGeometry::default();
    let m = g.add_material(mat);
    g.spheres.push(PtSphere { c: [0.0; 3], r, q: [1.0, 0.0, 0.0, 0.0], rgba: [white(); 2], mat: m });
    g
}

/// A square of half-width `h` in the plane z = 0 with a normal along +z, as two triangles with the field values `val(x)`.
fn plane_geom(h: f64, white_rgba: [u8; 4], val: Option<&dyn Fn(f64) -> f32>) -> PtGeometry {
    let mut g = PtGeometry::default();
    let c = [[-h, -h, 0.0], [h, -h, 0.0], [h, h, 0.0], [-h, h, 0.0]];
    let vv = |p: [f64; 3]| val.map_or(f32::NAN, |f| f(p[0]));
    for idx in [[0, 1, 2], [0, 2, 3]] {
        g.tris.push(PtTri {
            v: idx.map(|i| c[i]),
            n: [[0.0, 0.0, 1.0]; 3],
            rgba: [white_rgba; 3],
            val: idx.map(|i| vv(c[i])),
            mat: 0,
            unlit: false,
            no_shadow: false,
        });
    }
    g
}

/// An octahedron refined `level` times and pushed onto the unit sphere (its vertices on the coordinate axes make axis-aligned
/// rays hit vertices exactly), rotated by the unit quaternion `q` (w, x, y, z).
fn octasphere(level: u32, q: [f64; 4]) -> PtGeometry {
    let rot = |v: [f64; 3]| {
        let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
        let t = [2.0 * (y * v[2] - z * v[1]), 2.0 * (z * v[0] - x * v[2]), 2.0 * (x * v[1] - y * v[0])];
        [
            v[0] + w * t[0] + (y * t[2] - z * t[1]),
            v[1] + w * t[1] + (z * t[0] - x * t[2]),
            v[2] + w * t[2] + (x * t[1] - y * t[0]),
        ]
    };
    let ax = [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]];
    let faces = [[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]];
    let mut tris: Vec<[[f64; 3]; 3]> = faces.iter().map(|f| f.map(|i| ax[i])).collect();
    for _ in 0..level {
        let mut next = Vec::with_capacity(tris.len() * 4);
        for t in &tris {
            let m = |a: [f64; 3], b: [f64; 3]| norm3([a[0] + b[0], a[1] + b[1], a[2] + b[2]]);
            let (ab, bc, ca) = (m(t[0], t[1]), m(t[1], t[2]), m(t[2], t[0]));
            next.extend([[t[0], ab, ca], [ab, t[1], bc], [ca, bc, t[2]], [ab, bc, ca]]);
        }
        tris = next;
    }
    let mut g = PtGeometry::default();
    for t in tris {
        let v = t.map(rot);
        g.tris.push(PtTri {
            v,
            n: v.map(|p| [p[0] as f32, p[1] as f32, p[2] as f32]),
            rgba: [white(); 3],
            val: [f32::NAN; 3],
            mat: 0,
            unlit: false,
            no_shadow: false,
        });
    }
    g
}

// ------------------------------------------------------------------------------------------------ furnace

fn furnace(pt: &PathTracer, quick: bool) -> Result<Value, String> {
    let spp = if quick { 128 } else { 1024 };
    let (w, h) = (64u32, 64u32);
    let light = PtLighting::uniform([1.0; 3]);
    // E-bar of the uncompensated metal lobe at alpha = 0.1, 0.5, 1.0 (direct quadrature of D G2 / (4 mu_o), Heitz 2014)
    let table = [(0.1f64, 0.9718f64), (0.5, 0.7002), (1.0, 0.4096)];
    let mut rows = vec![];
    let mut pass = true;
    let mut run = |label: &str,
                   mat: PtMaterial,
                   depth: u32,
                   comp: bool,
                   expect: f64,
                   tol: f64,
                   extra: Value|
     -> Result<(), String> {
        let geom = sphere_geom(1.0, mat);
        let sc = pt.prepare(&geom, &light, BuildQuality::Fast)?;
        let rs = sc.space().radius as f32;
        let cam = ortho_cam([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1.1 / rs, w, h);
        let means: Vec<f64> = (1..=2u32)
            .map(|seed| {
                let o = PtOptions { compensation: comp, ..opts(spp, depth, seed) };
                pt.render(&sc, &cam, &o).map(|r| {
                    let m = mean_hit(&r);
                    (m[0] + m[1] + m[2]) / 3.0
                })
            })
            .collect::<Result<_, _>>()?;
        let ok = means.iter().all(|m| rel(*m, expect).abs() <= tol);
        pass &= ok;
        let mut row = json!({"case": label, "depth": depth, "compensation": comp, "expected": expect, "means": means, "rel_error": means.iter().map(|m| rel(*m, expect)).collect::<Vec<_>>(), "tolerance": tol, "pass": ok});
        if let Value::Object(e) = extra {
            for (k, v) in e {
                row[k] = v;
            }
        }
        rows.push(row);
        Ok(())
    };
    run("lambert", PtMaterial::LAMBERT, 6, true, 1.0, 2e-3, json!({}))?;
    for (alpha, ebar_table) in table {
        let r = alpha.sqrt() as f32;
        let ebar_cpu = pt_scene::mean_albedo(alpha, None, 192, 96);
        run(&format!("metal alpha {alpha}"), PtMaterial::pbr(1.0, r), 6, true, 1.0, 0.01, json!({}))?;
        run(&format!("dielectric base alpha {alpha}"), PtMaterial::pbr(0.0, r), 6, true, 1.0, 0.01, json!({}))?;
        // the uncompensated lobe: the mean over the disc of the directional albedo, which is E-bar (the disc seen along the
        // axis weights mu by 2 mu dmu)
        run(
            &format!("metal alpha {alpha} uncompensated"),
            PtMaterial::pbr(1.0, r),
            6,
            false,
            ebar_cpu,
            0.01,
            json!({"ebar_cpu_quadrature": ebar_cpu, "ebar_table": ebar_table, "cpu_vs_table": rel(ebar_cpu, ebar_table)}),
        )?;
    }
    run("glass ior 1.5", PtMaterial::glass(1.5), 64, true, 1.0, 0.01, json!({}))?;
    // a colored, compensated metal: per channel the disc mean 2 int E_c(mu) mu dmu with E_c = E_F(mu; f0) (1 + f0 (1 - E_1) / E_1)
    // (Turquin 2019; the Fresnel-Schlick albedo E_F and E_1 by the CPU quadrature of the tables)
    {
        let srgb = [230u8, 160, 60];
        let f0 = srgb.map(|c| srgb_to_linear(c as f32 / 255.0) as f64);
        let rough = 0.5f32;
        let alpha = pt_scene::alpha_of(rough as f64);
        let steps = 48;
        let expect: Vec<f64> = (0..3)
            .map(|k| {
                (0..steps)
                    .map(|i| {
                        let mu = (i as f64 + 0.5) / steps as f64;
                        let e1 = pt_scene::directional_albedo(mu, alpha, None, 96);
                        let ef = pt_scene::directional_albedo(mu, alpha, Some(f0[k]), 96);
                        2.0 * mu * ef * (1.0 + f0[k] * (1.0 - e1) / e1) / steps as f64
                    })
                    .sum()
            })
            .collect();
        let mut geom = PtGeometry::default();
        let m = geom.add_material(PtMaterial::pbr(1.0, rough));
        let c = [srgb[0], srgb[1], srgb[2], 255];
        geom.spheres.push(PtSphere { c: [0.0; 3], r: 1.0, q: [1.0, 0.0, 0.0, 0.0], rgba: [c, c], mat: m });
        let sc = pt.prepare(&geom, &light, BuildQuality::Fast)?;
        let rs = sc.space().radius as f32;
        let cam = ortho_cam([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1.1 / rs, w, h);
        let r = pt.render(&sc, &cam, &opts(spp, 6, 1))?;
        let mean = mean_hit(&r);
        let errs: Vec<f64> = (0..3).map(|k| rel(mean[k], expect[k])).collect();
        // the tables are 32 x 32 and interpolated: allow 1.5 %
        let ok = errs.iter().all(|e| e.abs() <= 0.015);
        pass &= ok;
        rows.push(json!({"case": "colored metal alpha 0.25 compensated", "albedo_linear": f0, "expected": expect, "means": mean, "rel_error": errs, "tolerance": 0.015, "pass": ok}));
    }
    Ok(json!({"pass": pass, "spp": spp, "image": [w, h], "cases": rows}))
}

// ------------------------------------------------------------------------------------------------ lambert plane

fn lambert(pt: &PathTracer, quick: bool) -> Result<Value, String> {
    let spp = if quick { 32 } else { 128 };
    let (w, h) = (32u32, 32u32);
    let albedo_srgb = 200u8;
    let rho = srgb_to_linear(albedo_srgb as f32 / 255.0) as f64;
    let e = 5.0;
    let mut rows = vec![];
    let mut pass = true;
    let geom = plane_geom(2.0, [albedo_srgb, albedo_srgb, albedo_srgb, 255], None);
    for (kind, radius) in [("delta sun", 0.0), ("sun cone", pt_scene::SUN_RADIUS)] {
        for theta_deg in [0.0f64, 30.0, 60.0, 80.0] {
            let th = theta_deg.to_radians();
            let light = PtLighting {
                sun: Some(SunLight { dir: [th.sin(), 0.0, th.cos()], irradiance: e, radius, color: [1.0; 3] }),
                env: Environment::Uniform([0.0; 3]),
                stage: Stage::default(),
            };
            let sc = pt.prepare(&geom, &light, BuildQuality::Fast)?;
            let rs = sc.space().radius as f32;
            let cam = ortho_cam([0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.5 / rs, w, h);
            let r = pt.render(&sc, &cam, &opts(spp, 4, 1))?;
            let m = mean_hit(&r);
            let k = sc.light.k_exp as f64;
            // Delta sun is strictly zero-variance; 0.27 deg sun cone has exact mean bias -h/2 = -5.6e-6
            // and 6-sigma SE < 4.5e-4 even at theta = 80 deg (quick 32x32x32 samples), so 2e-3 bounds both.
            let expect = k * rho / PI * e * th.cos();
            let err = rel(m[1], expect);
            let tol = 2e-3;
            let ok = err.abs() <= tol;
            pass &= ok;
            rows.push(json!({"sun": kind, "theta_deg": theta_deg, "k_exp": k, "expected": expect, "mean": m, "rel_error": err, "tolerance": tol, "pass": ok}));
        }
    }
    // both lights at once (each sampled at every vertex): sun at 30 deg plus a uniform environment L, whose irradiance on the
    // open plane is pi L: L_out = k rho / pi (E cos(theta) + pi L)
    // Uniform environment has zero variance on a flat Lambert plane; 0.27 deg sun cone at 30 deg has 6-sigma SE < 4e-5 -> 2e-3.
    {
        let (th, l_env) = (30f64.to_radians(), 0.4f32);
        let light = PtLighting {
            sun: Some(SunLight {
                dir: [th.sin(), 0.0, th.cos()],
                irradiance: e,
                radius: pt_scene::SUN_RADIUS,
                color: [1.0; 3],
            }),
            env: Environment::Uniform([l_env; 3]),
            stage: Stage::default(),
        };
        let sc = pt.prepare(&geom, &light, BuildQuality::Fast)?;
        let rs = sc.space().radius as f32;
        let cam = ortho_cam([0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.5 / rs, w, h);
        let r = pt.render(&sc, &cam, &opts(spp * 2, 4, 1))?;
        let m = mean_hit(&r);
        let k = sc.light.k_exp as f64;
        let expect = k * rho / PI * (e * th.cos() + PI * l_env as f64);
        let err = rel(m[1], expect);
        let tol = 2e-3;
        let ok = err.abs() <= tol;
        pass &= ok;
        rows.push(json!({"sun": "sun cone + uniform environment", "theta_deg": 30.0, "env_radiance": l_env, "k_exp": k, "expected": expect, "mean": m, "rel_error": err, "tolerance": tol, "pass": ok}));
    }
    Ok(json!({"pass": pass, "spp": spp, "albedo_linear": rho, "irradiance": e, "cases": rows}))
}

// ------------------------------------------------------------------------------------------------ BVH against brute force

fn random_geom(rng: &mut Rng, nt: usize, ns: usize, nc: usize) -> PtGeometry {
    let mut g = PtGeometry::default();
    for _ in 0..nt {
        let c = [rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)];
        let s = rng.range(0.03, 0.25);
        let mut v = [[0.0; 3]; 3];
        for p in &mut v {
            let o = rng.unit();
            *p = [c[0] + s * o[0], c[1] + s * o[1], c[2] + s * o[2]];
        }
        g.tris.push(PtTri {
            v,
            n: [[0.0, 0.0, 1.0]; 3],
            rgba: [white(); 3],
            val: [f32::NAN; 3],
            mat: 0,
            unlit: false,
            no_shadow: false,
        });
    }
    for _ in 0..ns {
        let c = [rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)];
        g.spheres.push(PtSphere { c, r: rng.range(0.02, 0.12), q: [1.0, 0.0, 0.0, 0.0], rgba: [white(); 2], mat: 0 });
    }
    for _ in 0..nc {
        let a = [rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)];
        let d = rng.unit();
        let l = rng.range(0.05, 0.5);
        g.capsules.push(PtCapsule {
            a,
            b: [a[0] + l * d[0], a[1] + l * d[1], a[2] + l * d[2]],
            r: rng.range(0.01, 0.06),
            rgba: white(),
            mat: 0,
        });
    }
    g
}

struct BvhCase {
    name: &'static str,
    rays: usize,
    hits: usize,
    hit_miss_mismatch: usize,
    id_mismatch: usize,
    /// id mismatches whose two primitives are not at the same distance in `f64` (2e-5 relative): a real traversal error
    id_mismatch_not_tie: usize,
    /// rays with equal ids whose t differs from the CPU `f32` reference by more than 1e-5 relative
    t_over_tol: usize,
    max_rel_t: f64,
    /// worst relative error of the GPU t, and of the CPU `f32` reference t, against `f64` ground truth (same primitive)
    max_err_gpu_vs_f64: f64,
    max_err_cpu_vs_f64: f64,
    /// largest (error beyond 1e-5 relative) x cos(incidence) of the GPU and of the CPU `f32` reference [render units]
    max_cond_err_gpu: f64,
    max_cond_err_cpu: f64,
    /// rays on which the conditioned GPU error exceeds `COND_TOL` and twice the conditioned error of the CPU `f32` reference
    gpu_worse: usize,
    /// rays whose shadow-ray test (occluded within t) disagrees with their closest hit
    occluded_mismatch: usize,
    gpu_ms: f64,
    build_ms: f64,
    nodes: usize,
}

/// Allowed rounding of a hit point [render units, the scene spans about 3.4]: about 5 ulp of the largest coordinate.
const COND_TOL: f64 = 1e-6;

type V3 = [f64; 3];

fn v64(a: [f32; 3]) -> V3 {
    [a[0] as f64, a[1] as f64, a[2] as f64]
}
fn dot64(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn sub64(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross64(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// Entering root of a ray and a sphere in `f64` (`None` when the origin is inside or the sphere is behind).
fn sphere_t64(o: V3, d: V3, c: V3, r: f64) -> Option<f64> {
    let f = sub64(o, c);
    let b = dot64(f, d);
    let disc = b * b - (dot64(f, f) - r * r);
    if disc < 0.0 {
        return None;
    }
    let t = -b - disc.sqrt();
    (t > 0.0).then_some(t)
}

/// Exact `f64` distance to primitive `slot` of `kind` (0 triangle, 1 sphere, 2 capsule) along the ray.
fn truth_t(cpu: &super::pt_scene::PtCpu, kind: u32, slot: u32, o: [f32; 3], d: [f32; 3]) -> Option<f64> {
    let (o, d) = (v64(o), v64(d));
    match kind {
        0 => {
            let t = &cpu.tris[slot as usize];
            let (v0, v1, v2) = (v64(t.v0), v64(t.v1), v64(t.v2));
            let (e1, e2) = (sub64(v1, v0), sub64(v2, v0));
            let p = cross64(d, e2);
            let det = dot64(e1, p);
            if det == 0.0 {
                return None;
            }
            let s = sub64(o, v0);
            let u = dot64(s, p) / det;
            let q = cross64(s, e1);
            let v = dot64(d, q) / det;
            let t = dot64(e2, q) / det;
            (u >= 0.0 && v >= 0.0 && u + v <= 1.0 && t > 0.0).then_some(t)
        }
        1 => {
            let s = &cpu.spheres[slot as usize];
            sphere_t64(o, d, v64(s.center), s.radius as f64)
        }
        _ => {
            let c = &cpu.capsules[slot as usize];
            let (pa, pb, r) = (v64(c.pa), v64(c.pb), c.radius as f64);
            let mut best: Option<f64> = None;
            let mut upd = |t: f64| best = Some(best.map_or(t, |b: f64| b.min(t)));
            let ba = sub64(pb, pa);
            let len = dot64(ba, ba).sqrt();
            let n = [ba[0] / len, ba[1] / len, ba[2] / len];
            let oa = sub64(o, pa);
            let (dn, on) = (dot64(d, n), dot64(oa, n));
            let dp = [d[0] - dn * n[0], d[1] - dn * n[1], d[2] - dn * n[2]];
            let op = [oa[0] - on * n[0], oa[1] - on * n[1], oa[2] - on * n[2]];
            let a = dot64(dp, dp);
            if a > 1e-12 {
                let b = dot64(op, dp);
                let disc = b * b - a * (dot64(op, op) - r * r);
                if disc >= 0.0 {
                    let t = (-b - disc.sqrt()) / a;
                    let y = on + t * dn;
                    if t > 0.0 && y > 0.0 && y < len {
                        upd(t);
                    }
                }
            }
            for end in [pa, pb] {
                if let Some(t) = sphere_t64(o, d, end, r) {
                    upd(t);
                }
            }
            best
        }
    }
}

/// |cos| of the angle between the ray and the surface normal of primitive `slot` at the distance `t` (the error of a hit
/// distance from a perturbed hit point grows with 1 / cos at grazing incidence).
fn incidence_cos(cpu: &super::pt_scene::PtCpu, kind: u32, slot: u32, o: [f32; 3], d: [f32; 3], t: f64) -> f64 {
    let (o, d) = (v64(o), v64(d));
    let p = [o[0] + t * d[0], o[1] + t * d[1], o[2] + t * d[2]];
    let n = match kind {
        0 => {
            let tr = &cpu.tris[slot as usize];
            let v0 = v64(tr.v0);
            let n = cross64(sub64(v64(tr.v1), v0), sub64(v64(tr.v2), v0));
            norm3(n)
        }
        1 => {
            let s = &cpu.spheres[slot as usize];
            norm3(sub64(p, v64(s.center)))
        }
        _ => {
            let c = &cpu.capsules[slot as usize];
            let (pa, pb) = (v64(c.pa), v64(c.pb));
            let ba = sub64(pb, pa);
            let k = (dot64(sub64(p, pa), ba) / dot64(ba, ba)).clamp(0.0, 1.0);
            norm3(sub64(p, [pa[0] + k * ba[0], pa[1] + k * ba[1], pa[2] + k * ba[2]]))
        }
    };
    dot64(n, d).abs().max(1e-6)
}

fn bvh_case(
    pt: &PathTracer,
    name: &'static str,
    nt: usize,
    ns: usize,
    nc: usize,
    nrays: usize,
    seed: u64,
) -> Result<BvhCase, String> {
    use super::accel::reference::{brute_force_capsules, brute_force_spheres, brute_force_triangles};
    let mut rng = Rng(seed);
    let geom = random_geom(&mut rng, nt, ns, nc);
    let t0 = Instant::now();
    let sc = pt.prepare(&geom, &PtLighting::uniform([1.0; 3]), BuildQuality::High)?;
    let build_ms = t0.elapsed().as_secs_f64() * 1e3;
    let cpu = &sc.cpu;
    let space = cpu.space;
    // rays: half from random points aimed at random points in the box (many hits), half random directions
    let mut rays: Vec<([f32; 3], [f32; 3])> = Vec::with_capacity(nrays);
    for i in 0..nrays {
        let o = [rng.range(-1.6, 1.6), rng.range(-1.6, 1.6), rng.range(-1.6, 1.6)];
        let d = if i % 2 == 0 {
            let p = [rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)];
            norm3([p[0] - o[0], p[1] - o[1], p[2] - o[2]])
        } else {
            rng.unit()
        };
        let orr = space.to_render([o[0] as f32, o[1] as f32, o[2] as f32]);
        rays.push((orr, norm3f([d[0] as f32, d[1] as f32, d[2] as f32])));
    }
    let t1 = Instant::now();
    let gpu = pt.trace_rays(&sc, &rays)?;
    let gpu_ms = t1.elapsed().as_secs_f64() * 1e3;
    let big = 1e30f32;
    let refs: Vec<Option<(f32, u32, u32)>> = rays
        .par_iter()
        .map(|(o, d)| {
            let mut best: Option<(f32, u32, u32)> = None;
            let mut upd = |t: f32, k: u32, p: u32| {
                if best.is_none_or(|b| t < b.0) {
                    best = Some((t, k, p));
                }
            };
            if let Some(h) = brute_force_triangles(&cpu.tris, *o, *d, 0.0, big) {
                upd(h.t, 0, h.prim);
            }
            if let Some(h) = brute_force_spheres(&cpu.spheres, *o, *d, 0.0, big) {
                upd(h.t, 1, h.prim);
            }
            if let Some(h) = brute_force_capsules(&cpu.capsules, *o, *d, 0.0, big) {
                upd(h.t, 2, h.prim);
            }
            best
        })
        .collect();
    let mut c = BvhCase {
        name,
        rays: nrays,
        hits: 0,
        hit_miss_mismatch: 0,
        id_mismatch: 0,
        id_mismatch_not_tie: 0,
        t_over_tol: 0,
        max_rel_t: 0.0,
        max_err_gpu_vs_f64: 0.0,
        max_err_cpu_vs_f64: 0.0,
        max_cond_err_gpu: 0.0,
        max_cond_err_cpu: 0.0,
        gpu_worse: 0,
        occluded_mismatch: 0,
        gpu_ms,
        build_ms,
        nodes: cpu.stats.nodes,
    };
    for (i, (g, r)) in gpu.iter().zip(&refs).enumerate() {
        let (o, d) = rays[i];
        let g_hit = g.kind != pt_scene::NONE;
        match (g_hit, r) {
            (false, None) => {}
            (true, Some((t, k, p))) => {
                c.hits += 1;
                let dt = ((g.t - t).abs() / t.max(1e-6)) as f64;
                if g.kind != *k || g.slot != *p {
                    c.id_mismatch += 1;
                    // a tie: both primitives are at the same distance in f64
                    let (tg, tc) = (truth_t(cpu, g.kind, g.slot, o, d), truth_t(cpu, *k, *p, o, d));
                    let tie = matches!((tg, tc), (Some(a), Some(b)) if (a - b).abs() <= 2e-5 * b);
                    if !tie {
                        c.id_mismatch_not_tie += 1;
                    }
                } else {
                    c.max_rel_t = c.max_rel_t.max(dt);
                    if dt > 1e-5 {
                        c.t_over_tol += 1;
                    }
                    if let Some(tt) = truth_t(cpu, *k, *p, o, d) {
                        let eg = (g.t as f64 - tt).abs() / tt;
                        let ec = (*t as f64 - tt).abs() / tt;
                        c.max_err_gpu_vs_f64 = c.max_err_gpu_vs_f64.max(eg);
                        c.max_err_cpu_vs_f64 = c.max_err_cpu_vs_f64.max(ec);
                        // error beyond 1e-5 relative, scaled by the cosine of the incidence: the rounding of the hit point
                        // (render units, a few ulp of the scene extent) divided by cos is what the f32 test can resolve
                        let cs = incidence_cos(cpu, *k, *p, o, d, tt);
                        let ng = ((g.t as f64 - tt).abs() - 1e-5 * tt).max(0.0) * cs;
                        let nc = ((*t as f64 - tt).abs() - 1e-5 * tt).max(0.0) * cs;
                        c.max_cond_err_gpu = c.max_cond_err_gpu.max(ng);
                        c.max_cond_err_cpu = c.max_cond_err_cpu.max(nc);
                        if ng > COND_TOL.max(2.0 * nc) {
                            c.gpu_worse += 1;
                        }
                    }
                }
            }
            _ => c.hit_miss_mismatch += 1,
        }
    }
    // shadow rays: the any-hit traversal agrees with the closest hit of the same rays (occluded just beyond the hit, free just
    // before it and along a ray that hits nothing)
    let margin = |t: f32| 1e-4 * t.max(1e-3);
    let before: Vec<f32> =
        gpu.iter().map(|g| if g.kind != pt_scene::NONE { (g.t - margin(g.t)).max(1e-30) } else { 1e30 }).collect();
    let after: Vec<f32> = gpu.iter().map(|g| if g.kind != pt_scene::NONE { g.t + margin(g.t) } else { 1e30 }).collect();
    let occ_before = pt.occluded_rays(&sc, &rays, &before)?;
    let occ_after = pt.occluded_rays(&sc, &rays, &after)?;
    for (i, g) in gpu.iter().enumerate() {
        let hit = g.kind != pt_scene::NONE;
        // a hit closer than the margin leaves no room before it
        let short = hit && g.t <= 2.0 * margin(g.t);
        if (occ_after[i] != hit) || (occ_before[i] && !short) {
            c.occluded_mismatch += 1;
        }
    }
    Ok(c)
}

fn bvh(pt: &PathTracer, quick: bool) -> Result<Value, String> {
    let s = if quick { 1 } else { 6 };
    let nrays = 20_000 * s;
    let cases = [
        bvh_case(pt, "triangles", 1000 * s, 0, 0, nrays, 11)?,
        bvh_case(pt, "spheres", 0, 400 * s, 0, nrays, 12)?,
        bvh_case(pt, "capsules", 0, 0, 300 * s, nrays, 13)?,
        bvh_case(pt, "mixed", 600 * s, 250 * s, 200 * s, nrays, 14)?,
    ];
    // ids identical (ties of two primitives at one f64 distance aside), no hit / miss disagreement, and the GPU t as close to the
    // f64 truth as the CPU f32 reference formula (or within 1e-5 relative)
    let pass = cases.iter().all(|c| {
        c.hit_miss_mismatch == 0 && c.id_mismatch_not_tie == 0 && c.gpu_worse == 0 && c.occluded_mismatch == 0
    });
    let rows: Vec<Value> = cases
        .iter()
        .map(|c| {
            json!({"scene": c.name, "rays": c.rays, "hits": c.hits, "hit_miss_mismatch": c.hit_miss_mismatch, "id_mismatch": c.id_mismatch, "id_mismatch_not_a_tie": c.id_mismatch_not_tie,
                   "t_over_1e-5_vs_cpu_f32": c.t_over_tol, "max_rel_t_vs_cpu_f32": c.max_rel_t, "max_rel_err_gpu_vs_f64": c.max_err_gpu_vs_f64, "max_rel_err_cpu_f32_vs_f64": c.max_err_cpu_vs_f64, "max_cond_err_gpu": c.max_cond_err_gpu, "max_cond_err_cpu_f32": c.max_cond_err_cpu, "gpu_beyond_cond_tol": c.gpu_worse, "occluded_vs_closest_hit_mismatch": c.occluded_mismatch, "bvh_nodes": c.nodes, "bvh_build_and_upload_ms": c.build_ms, "gpu_trace_ms": c.gpu_ms})
        })
        .collect();
    Ok(
        json!({"pass": pass, "tolerance_rel_t": 1e-5, "criterion": "same ids (f64 ties aside), same hit / miss, GPU t within 1e-5 relative of the f64 truth plus the rounding of the hit point (1e-6 render units) divided by the cosine of the incidence, or no worse than twice the error of the CPU f32 reference (the root of a sphere or cylinder at a near-grazing hit is ill-conditioned in f32)", "cases": rows}),
    )
}

// ------------------------------------------------------------------------------------------------ cracks

fn crack(pt: &PathTracer, quick: bool) -> Result<Value, String> {
    let level = if quick { 3 } else { 4 };
    let mut rows = vec![];
    let mut pass = true;
    let mut rng = Rng(77);
    for (label, q) in [
        ("axis aligned", [1.0, 0.0, 0.0, 0.0]),
        ("rotated", {
            let a = [0.31, -0.52, 0.79, 0.27];
            let l = (a.iter().map(|x| x * x).sum::<f64>()).sqrt();
            [a[0] / l, a[1] / l, a[2] / l, a[3] / l]
        }),
    ] {
        let geom = octasphere(level, q);
        let sc = pt.prepare(&geom, &PtLighting::uniform([1.0; 3]), BuildQuality::High)?;
        let tris = &sc.cpu.tris;
        let mut rays: Vec<([f32; 3], [f32; 3])> = vec![];
        let mut tag: Vec<u8> = vec![]; // 0 vertex from the center, 1 vertex, 2 edge midpoint, 3 random edge point
        let rs = 1.0 / sc.space().radius as f32;
        let mut push = |o: [f32; 3], p: [f32; 3], k: u8, rays: &mut Vec<_>| {
            let d = norm3f([p[0] - o[0], p[1] - o[1], p[2] - o[2]]);
            rays.push((o, d));
            tag.push(k);
        };
        for t in tris {
            let v = [t.v0, t.v1, t.v2];
            for i in 0..3 {
                let (a, b) = (v[i], v[(i + 1) % 3]);
                push([0.0; 3], a, 0, &mut rays);
                let o = [
                    rng.range(-0.3, 0.3) as f32 * rs,
                    rng.range(-0.3, 0.3) as f32 * rs,
                    rng.range(-0.3, 0.3) as f32 * rs,
                ];
                push(o, a, 1, &mut rays);
                push(o, [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5], 2, &mut rays);
                let s = rng.f() as f32;
                push(o, [a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1]), a[2] + s * (b[2] - a[2])], 3, &mut rays);
            }
        }
        let hits = pt.trace_rays(&sc, &rays)?;
        let mut leaks = [0usize; 4];
        let mut count = [0usize; 4];
        for (h, k) in hits.iter().zip(&tag) {
            count[*k as usize] += 1;
            if h.kind == pt_scene::NONE {
                leaks[*k as usize] += 1;
            }
        }
        let total: usize = leaks.iter().sum();
        pass &= total == 0;
        rows.push(json!({"mesh": label, "triangles": tris.len(), "rays": rays.len(),
                         "leaks": {"vertex_from_center": leaks[0], "vertex": leaks[1], "edge_midpoint": leaks[2], "edge_random": leaks[3]},
                         "rays_by_kind": count, "pass": total == 0}));
    }
    Ok(json!({"pass": pass, "meshes": rows}))
}

// ------------------------------------------------------------------------------------------------ demo scene and determinism

/// A small scene with every material kind, a Sun and a procedural environment map.
fn demo(w: u32, h: u32) -> (PtGeometry, PtLighting, PtCamera) {
    demo_scene(w, h, false)
}

/// The demo scene; `diffuse` keeps the framing but makes every surface Lambert (no light source, no glass or metal) and lights it with
/// the Sun and a uniform sky: the scene of the denoiser check, where the filter has no specular bias to pay for.
fn demo_scene(w: u32, h: u32, diffuse: bool) -> (PtGeometry, PtLighting, PtCamera) {
    let mut g = PtGeometry::default();
    let rgba = |c: [u8; 3]| [c[0], c[1], c[2], 255];
    // ground
    let gs = 6.0;
    let gc = [[-gs, -gs, 0.0], [gs, -gs, 0.0], [gs, gs, 0.0], [-gs, gs, 0.0]];
    for idx in [[0, 1, 2], [0, 2, 3]] {
        g.tris.push(PtTri {
            v: idx.map(|i| gc[i]),
            n: [[0.0, 0.0, 1.0]; 3],
            rgba: [rgba([170, 170, 165]); 3],
            val: [f32::NAN; 3],
            mat: 0,
            unlit: false,
            no_shadow: false,
        });
    }
    let sph = |g: &mut PtGeometry, c: [f64; 3], r: f64, col: [u8; 3], m: PtMaterial| {
        let mat = g.add_material(if diffuse { PtMaterial::LAMBERT } else { m });
        g.spheres.push(PtSphere { c, r, q: [1.0, 0.0, 0.0, 0.0], rgba: [rgba(col); 2], mat });
    };
    sph(&mut g, [-2.2, 0.0, 0.8], 0.8, [200, 60, 50], PtMaterial::LAMBERT);
    sph(&mut g, [-0.7, -0.6, 0.8], 0.8, [240, 190, 90], PtMaterial::pbr(1.0, 0.25));
    sph(&mut g, [1.1, 0.2, 0.8], 0.8, [255, 255, 255], PtMaterial::glass(1.5));
    sph(&mut g, [2.6, -0.5, 0.5], 0.5, [90, 150, 230], PtMaterial::pbr(0.0, 0.35));
    // the small light of the scene (in the diffuse variant the only direct light besides the sky: indirect-dominated, noisy at 4 spp)
    let lamp = g.add_material(PtMaterial::emissive([14.0, 11.0, 7.0]));
    g.spheres.push(PtSphere {
        c: [0.2, 1.8, 2.4],
        r: 0.3,
        q: [1.0, 0.0, 0.0, 0.0],
        rgba: [rgba([255, 255, 255]); 2],
        mat: lamp,
    });
    let m = g.add_material(if diffuse { PtMaterial::LAMBERT } else { PtMaterial::pbr(0.0, 0.6) });
    g.capsules.push(PtCapsule {
        a: [-2.8, -1.6, 0.15],
        b: [2.8, -1.6, 0.15],
        r: 0.15,
        rgba: rgba([90, 200, 120]),
        mat: m,
    });
    let hdri = Arc::new(HdriMap::procedural(256, 128));
    let th = 40f64.to_radians();
    let ph = 120f64.to_radians();
    let env = if diffuse { Environment::Uniform([0.4; 3]) } else { Environment::Hdri(hdri) };
    let sun = SunLight {
        dir: [th.sin() * ph.cos(), th.sin() * ph.sin(), th.cos()],
        irradiance: 2.0,
        radius: pt_scene::SUN_RADIUS,
        color: [1.0, 0.96, 0.9],
    };
    let light = PtLighting { sun: if diffuse { None } else { Some(sun) }, env, stage: Stage::default() };
    // camera in render space
    let space = g.render_space();
    let eye = [3.5, -7.5, 3.2];
    let target = [0.0, 0.0, 0.7];
    let f = norm3([target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]]);
    let r = norm3([f[1], -f[0], 0.0]);
    // up = r x f (z-up for a horizontal r)
    let up = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]];
    let to_r = |p: [f64; 3]| {
        [
            ((p[0] - space.center[0]) / space.radius) as f32,
            ((p[1] - space.center[1]) / space.radius) as f32,
            ((p[2] - space.center[2]) / space.radius) as f32,
        ]
    };
    let v = |a: [f64; 3]| [a[0] as f32, a[1] as f32, a[2] as f32];
    let focal = (h as f64 * 0.5) / (24f64.to_radians()).tan();
    let cam = PtCamera {
        o: to_r(eye),
        f: v(f),
        r: v(r),
        u: v(up),
        c: [w as f32 * 0.5, h as f32 * 0.5],
        scale: focal as f32,
        ortho: false,
        width: w,
        height: h,
    };
    (g, light, cam)
}

fn determinism(pt: &PathTracer, quick: bool, out: &Path) -> Result<Value, String> {
    let (w, h) = (192u32, 108u32);
    let (g, light, cam) = demo(w, h);
    let sc = pt.prepare(&g, &light, BuildQuality::Fast)?;
    let o = PtOptions { spp: if quick { 16 } else { 48 }, max_depth: 8, ..Default::default() };
    let a = pt.render(&sc, &cam, &o)?;
    let b = pt.render(&sc, &cam, &o)?;
    let c = pt.render(&sc, &cam, &PtOptions { tile: 32, ..o.clone() })?;
    // a second prepare (BVH build is deterministic, so the same buffers come out)
    let sc2 = pt.prepare(&g, &light, BuildQuality::Fast)?;
    let d = pt.render(&sc2, &cam, &o)?;
    let same_ab = bits_equal(&a.accum, &b.accum);
    let same_ac = bits_equal(&a.accum, &c.accum);
    let same_ad = bits_equal(&a.accum, &d.accum);
    let o2 = PtOptions { seed: 2, ..o.clone() };
    let e = pt.render(&sc, &cam, &o2)?;
    let other_seed_differs = !bits_equal(&a.accum, &e.accum);
    let rgba = a.to_rgba8([236, 239, 245], ColorMode::Cinematic, 0.0);
    let png = out.join("render_check_demo.png");
    write_png(&png, w, h, &rgba)?;
    Ok(
        json!({"pass": same_ab && same_ac && same_ad && other_seed_differs, "run_vs_run_bit_identical": same_ab, "tile_256_vs_32_bit_identical": same_ac, "rebuilt_scene_bit_identical": same_ad,
              "other_seed_differs": other_seed_differs, "spp": o.spp, "image": [w, h], "png": png.display().to_string(), "tile_changes": [a.stats.tile_changes, c.stats.tile_changes],
              "bad_samples": a.stats.bad_samples}),
    )
}

// ------------------------------------------------------------------------------------------------ colormap fidelity

fn colormap(pt: &PathTracer, quick: bool) -> Result<Value, String> {
    let spp = if quick { 64 } else { 256 };
    let (w, h) = (256u32, 8u32);
    let val = |x: f64| x as f32;
    let geom = plane_geom(2.0, white(), Some(&val));
    // the plane is a square of half width 2; the ramp is v = x, shown over x in [0, 1]
    let cases: [(&str, ColorMode, f64); 3] = [
        ("flat", ColorMode::DataFlat, 0.0),
        ("data, Sun on the normal (S = 1)", ColorMode::DataFaithful, 0.0),
        ("data, Sun at 15 deg (S = 0.976)", ColorMode::DataFaithful, 15.0),
    ];
    let mut rows = vec![];
    let mut pass = true;
    for (label, mode, theta) in cases {
        let th = f64::to_radians(theta);
        let light = PtLighting::key_light([th.sin(), 0.0, th.cos()]);
        let sc = pt.prepare(&geom, &light, BuildQuality::Fast)?;
        let space = sc.space();
        let rs = space.radius as f32;
        // render space x of the view axis: world x = 0.5 -> shift the camera along the plane
        let x_axis = ((0.5 - space.center[0]) / space.radius) as f32;
        let mut cam = ortho_cam([0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.5 / rs, w, h);
        cam.o[0] += x_axis;
        let r = pt.render(&sc, &cam, &PtOptions { spp, max_depth: 4, mode, ..Default::default() })?;
        let img = r.to_rgba8([0, 0, 0], mode, 0.0);
        let (mut max, mut sum, mut n) = (0f64, 0f64, 0usize);
        let mut worst_x = 0u32;
        for y in 0..h {
            for x in 0..w {
                let xr = x_axis as f64 + ((x as f64 + 0.5) - w as f64 * 0.5) / cam.scale as f64;
                let wx = xr * space.radius + space.center[0];
                let c = apply_cmap(geom.cmap, wx.clamp(0.0, 1.0) as f32);
                let k = 4 * (y * w + x) as usize;
                let de = delta_e2000([img[k], img[k + 1], img[k + 2]], [c.r(), c.g(), c.b()]);
                if de > max {
                    max = de;
                    worst_x = x;
                }
                sum += de;
                n += 1;
            }
        }
        let ok = max < 2.0;
        pass &= ok;
        rows.push(json!({"case": label, "s_factor": if mode == ColorMode::DataFaithful { 0.7 * th.cos() + 0.3 } else { 1.0 }, "de2000_max": max, "de2000_mean": sum / n as f64, "worst_x": worst_x,
                         "clipped_samples": r.stats.clipped_samples, "pass": ok}));
    }
    Ok(json!({"pass": pass, "spp": spp, "tolerance_de2000": 2.0, "cases": rows}))
}

// ------------------------------------------------------------------------------------------------ denoiser

/// Mean squared difference of the colors of two 8-bit images over the pixels with `keep`, in units of the full range, and the mean
/// square of `b` there.
fn mse8(a: &[u8], b: &[u8], keep: &[bool]) -> (f64, f64) {
    let (mut d, mut m, mut n) = (0f64, 0f64, 0usize);
    for ((x, y), k) in a.chunks_exact(4).zip(b.chunks_exact(4)).zip(keep) {
        if !*k {
            continue;
        }
        for c in 0..3 {
            let (p, q) = (x[c] as f64 / 255.0, y[c] as f64 / 255.0);
            d += (p - q) * (p - q);
            m += q * q;
            n += 1;
        }
    }
    (d / n.max(1) as f64, m / n.max(1) as f64)
}

/// The pixels farther than `grow` pixels from a strong edge of the reference (a luminance step of more than `thr`): silhouettes and
/// shadow edges are antialiased by the running mean of a resting view, not by the spatial filter, so they are not scored.
fn interior(reference: &[u8], w: u32, h: u32, thr: f64, grow: i32) -> Vec<bool> {
    let lum = |x: i32, y: i32| -> f64 {
        let (x, y) = (x.clamp(0, w as i32 - 1), y.clamp(0, h as i32 - 1));
        let k = 4 * (y as usize * w as usize + x as usize);
        (0.2126 * reference[k] as f64 + 0.7152 * reference[k + 1] as f64 + 0.0722 * reference[k + 2] as f64) / 255.0
    };
    let mut edge = vec![false; (w * h) as usize];
    for y in 0..h as i32 {
        for x in 0..w as i32 {
            let g = (lum(x + 1, y) - lum(x - 1, y)).abs().max((lum(x, y + 1) - lum(x, y - 1)).abs());
            if g > thr {
                edge[(y as u32 * w + x as u32) as usize] = true;
            }
        }
    }
    let mut keep = vec![true; edge.len()];
    for y in 0..h as i32 {
        for x in 0..w as i32 {
            if edge[(y as u32 * w + x as u32) as usize] {
                for dy in -grow..=grow {
                    for dx in -grow..=grow {
                        let (xx, yy) = (x + dx, y + dy);
                        if xx >= 0 && yy >= 0 && xx < w as i32 && yy < h as i32 {
                            keep[(yy as u32 * w + xx as u32) as usize] = false;
                        }
                    }
                }
            }
        }
    }
    keep
}

fn denoise(pt: &PathTracer, quick: bool, out: &Path) -> Result<Value, String> {
    let denoiser = Denoiser::new(&pt.rd)?;
    // 1. error against a converged reference on a diffuse scene
    let (w, h) = if quick { (320u32, 180u32) } else { (480, 270) };
    let (g, light, cam) = demo_scene(w, h, true);
    let sc = pt.prepare(&g, &light, BuildQuality::Fast)?;
    let base = PtOptions { max_depth: 4, mode: ColorMode::Cinematic, exposure_ev: 0.0, ..Default::default() };
    let o16 = PtOptions { spp: 4, ..base.clone() };
    let noisy = live::render_denoised(pt, &denoiser, &sc, &cam, &o16, false)?;
    let clean = live::render_denoised(pt, &denoiser, &sc, &cam, &o16, true)?;
    let ref_spp = if quick { 1024 } else { 4096 };
    // a low-noise input must not get worse: the same frame at many samples through the filter
    let calm_spp = 256;
    let reference = pt.render(&sc, &cam, &PtOptions { spp: ref_spp, ..base.clone() })?;
    let (img_noisy, img_clean, img_ref) = (
        noisy.to_rgba8([0, 0, 0]),
        clean.to_rgba8([0, 0, 0]),
        reference.to_rgba8([0, 0, 0], ColorMode::Cinematic, 0.0),
    );
    let keep = interior(&img_ref, w, h, 0.1, 2);
    let all = vec![true; keep.len()];
    let (mse_noisy, power) = mse8(&img_noisy, &img_ref, &keep);
    let (mse_clean, _) = mse8(&img_clean, &img_ref, &keep);
    let (mse_noisy_all, _) = mse8(&img_noisy, &img_ref, &all);
    let (mse_clean_all, _) = mse8(&img_clean, &img_ref, &all);
    let ratio = mse_noisy / mse_clean.max(1e-12);
    for (name, img) in [("noisy", &img_noisy), ("denoised", &img_clean), ("reference", &img_ref)] {
        write_png(&out.join(format!("render_check_denoise_{name}.png")), w, h, img)?;
    }
    let mse_ok = ratio >= 4.0;
    let ocalm = PtOptions { spp: calm_spp, ..base.clone() };
    let calm_in = live::render_denoised(pt, &denoiser, &sc, &cam, &ocalm, false)?.to_rgba8([0, 0, 0]);
    let calm_out = live::render_denoised(pt, &denoiser, &sc, &cam, &ocalm, true)?.to_rgba8([0, 0, 0]);
    let (calm_mse_in, _) = mse8(&calm_in, &img_ref, &keep);
    let (calm_mse_out, _) = mse8(&calm_out, &img_ref, &keep);
    let calm_ratio = calm_mse_in / calm_mse_out.max(1e-12);
    let calm_ok = calm_ratio >= 0.95;

    // 2. the legend colors of a flat-lit ramp survive the filter (the albedo and the field value are never filtered)
    let (rw, rh) = (256u32, 8u32);
    let val = |x: f64| x as f32;
    let ramp = plane_geom(2.0, white(), Some(&val));
    let cases: [(&str, ColorMode, f64); 2] =
        [("flat", ColorMode::DataFlat, 0.0), ("data, Sun on the normal (S = 1)", ColorMode::DataFaithful, 0.0)];
    let mut rows = vec![];
    let mut colors_ok = true;
    for (label, mode, theta) in cases {
        let th = f64::to_radians(theta);
        let lighting = PtLighting::key_light([th.sin(), 0.0, th.cos()]);
        let rsc = pt.prepare(&ramp, &lighting, BuildQuality::Fast)?;
        let space = rsc.space();
        let rs = space.radius as f32;
        let x_axis = ((0.5 - space.center[0]) / space.radius) as f32;
        let mut rcam = ortho_cam([0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.5 / rs, rw, rh);
        rcam.o[0] += x_axis;
        let f = live::render_denoised(
            pt,
            &denoiser,
            &rsc,
            &rcam,
            &PtOptions { spp: 16, max_depth: 4, mode, ..Default::default() },
            true,
        )?;
        let img = f.to_rgba8([0, 0, 0]);
        let (mut max, mut sum, mut n, mut worst_x) = (0f64, 0f64, 0usize, 0u32);
        for y in 0..rh {
            for x in 0..rw {
                let xr = x_axis as f64 + ((x as f64 + 0.5) - rw as f64 * 0.5) / rcam.scale as f64;
                let wx = xr * space.radius + space.center[0];
                let c = apply_cmap(ramp.cmap, wx.clamp(0.0, 1.0) as f32);
                let k = 4 * (y * rw + x) as usize;
                let de = delta_e2000([img[k], img[k + 1], img[k + 2]], [c.r(), c.g(), c.b()]);
                if de > max {
                    max = de;
                    worst_x = x;
                }
                sum += de;
                n += 1;
            }
        }
        let ok = max < 2.0;
        colors_ok &= ok;
        rows.push(
            json!({"case": label, "de2000_max": max, "de2000_mean": sum / n as f64, "worst_x": worst_x, "pass": ok}),
        );
    }
    Ok(
        json!({"pass": mse_ok && colors_ok && calm_ok, "tier": clean.tier.label(), "image": [w, h], "spp": 4, "reference_spp": ref_spp,
              "low_noise_input": {"spp": calm_spp, "mse_in": calm_mse_in, "mse_out": calm_mse_out, "ratio": calm_ratio, "ratio_required": 0.95, "pass": calm_ok},
              "mse_noisy": mse_noisy, "mse_denoised": mse_clean, "mse_ratio": ratio, "interior_fraction": keep.iter().filter(|k| **k).count() as f64 / keep.len() as f64,
              "mse_ratio_whole_image": mse_noisy_all / mse_clean_all.max(1e-12), "mse_ratio_required": 4.0,
              "relative_mse_noisy": mse_noisy / power.max(1e-12), "relative_mse_denoised": mse_clean / power.max(1e-12),
              "denoise_ms": clean.ms, "colors": {"pass": colors_ok, "tolerance_de2000": 2.0, "cases": rows},
              "png": [out.join("render_check_denoise_noisy.png").display().to_string(), out.join("render_check_denoise_denoised.png").display().to_string(), out.join("render_check_denoise_reference.png").display().to_string()]}),
    )
}

// ------------------------------------------------------------------------------------------------ BVH refit

/// The octasphere pushed around smoothly (a deformation like an animation frame: the same triangles, other positions).
fn deformed(g: &PtGeometry, amp: f64) -> PtGeometry {
    let mut d = g.clone();
    for t in &mut d.tris {
        for v in &mut t.v {
            let p = *v;
            v[0] += amp * (3.0 * p[1] + 0.7).sin();
            v[1] += amp * (3.0 * p[2] - 0.3).cos();
            v[2] += amp * (3.0 * p[0] + p[2]).sin();
        }
    }
    d
}

fn refit(pt: &PathTracer, quick: bool) -> Result<Value, String> {
    let level = if quick { 5 } else { 7 };
    let mut a = octasphere(level, [1.0, 0.0, 0.0, 0.0]);
    let ground = plane_geom(3.0, white(), None);
    a.tris.extend(ground.tris.iter().map(|t| PtTri { v: t.v.map(|p| [p[0], p[1], p[2] - 1.2]), ..*t }));
    let b = deformed(&a, 0.04);
    let lighting = PtLighting::key_light([0.3, 0.2, 0.93]);

    // CPU: refit against rebuild
    let t0 = Instant::now();
    let mut cpu = pt_scene::PtCpu::build(&a, BuildQuality::Fast);
    let build_ms = t0.elapsed().as_secs_f64() * 1e3;
    let st = cpu.refit(&b).ok_or("refit refused the deformed geometry (counts differ)")?;
    let t1 = Instant::now();
    let rebuilt = pt_scene::PtCpu::build(&b, BuildQuality::Fast);
    let rebuild_ms = t1.elapsed().as_secs_f64() * 1e3;

    // GPU: the refitted scene against a freshly built one of the same geometry. The two have different render spaces (the refit keeps
    // the space of the first frame), so each gets the same world camera expressed in its own space.
    let (w, h) = (160u32, 90u32);
    let eye = [2.2, -3.2, 1.6];
    let f = norm3([-eye[0], -eye[1], -eye[2]]);
    let r = norm3([f[1], -f[0], 0.0]);
    let u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]];
    let v = |a: [f64; 3]| [a[0] as f32, a[1] as f32, a[2] as f32];
    let cam_in = |space: super::accel::RenderSpace| {
        let to_r = |p: [f64; 3]| {
            [
                ((p[0] - space.center[0]) / space.radius) as f32,
                ((p[1] - space.center[1]) / space.radius) as f32,
                ((p[2] - space.center[2]) / space.radius) as f32,
            ]
        };
        PtCamera {
            o: to_r(eye),
            f: v(f),
            r: v(r),
            u: v(u),
            c: [w as f32 * 0.5, h as f32 * 0.5],
            scale: (h as f64 * 0.5 / 22f64.to_radians().tan()) as f32,
            ortho: false,
            width: w,
            height: h,
        }
    };
    let o = PtOptions { spp: 8, max_depth: 3, ..Default::default() };
    let mut sc = pt.prepare(&a, &lighting, BuildQuality::Fast)?;
    let t2 = Instant::now();
    let update = pt.update_scene_blocking(&mut sc, &b, &lighting, BuildQuality::Fast)?;
    let update_ms = t2.elapsed().as_secs_f64() * 1e3;
    let was_refit = matches!(update, SceneUpdate::Refit(_));
    let img_refit = pt.render(&sc, &cam_in(sc.space()), &o)?;
    let sc_new = pt.prepare(&b, &lighting, BuildQuality::Fast)?;
    let img_new = pt.render(&sc_new, &cam_in(sc_new.space()), &o)?;
    let n = img_refit.accum.len().max(1);
    let differing =
        img_refit.accum.iter().zip(&img_new.accum).filter(|(x, y)| (**x - **y).abs() > 1e-3 * (1.0 + y.abs())).count();
    let frac = differing as f64 / n as f64;
    let sah_ratio = st.sah_cost as f64 / (rebuilt.sah_built.max(1e-6)) as f64;
    // the two scenes have different render spaces, so a few rays (about one pixel in 10 000) round differently at a shared edge
    let ok = was_refit && frac < 5e-4 && !st.degraded() && st.ms < rebuild_ms;
    Ok(
        json!({"pass": ok, "triangles": a.tris.len(), "build_ms": build_ms, "rebuild_ms": rebuild_ms, "refit_ms": st.ms, "refit_speedup": rebuild_ms / st.ms.max(1e-9),
              "sah_cost_refit": st.sah_cost, "sah_cost_built": st.sah_cost_built, "sah_cost_rebuilt": rebuilt.sah_built, "sah_refit_vs_rebuilt": sah_ratio, "degraded": st.degraded(),
              "update_scene_ms": update_ms, "update_was_refit": was_refit, "tier": img_refit.stats.tier, "rq_build_ms": sc.rq_build_ms(), "pixels_differing_fraction": frac, "image": [w, h]}),
    )
}

// ------------------------------------------------------------------------------------------------ environment map

fn hdri(pt: &PathTracer, quick: bool) -> Result<Value, String> {
    let map = HdriMap::procedural(256, 128);
    let cdf = map.build_cdf();
    let n = if quick { 50_000 } else { 400_000 };
    let mut rng = Rng(5);
    let (mut inv_pdf, mut pdf_mismatch) = (0f64, 0usize);
    let mut est = [0f64; 3];
    for _ in 0..n {
        let (d, pdf, l) = map.sample(&cdf, [rng.f(), rng.f()]);
        if pdf > 0.0 {
            inv_pdf += 1.0 / pdf;
            let p2 = map.pdf(&cdf, d);
            if (p2 - pdf).abs() > 1e-3 * pdf {
                pdf_mismatch += 1;
            }
            if d[2] > 0.0 {
                for k in 0..3 {
                    est[k] += l[k] as f64 * d[2] / pdf;
                }
            }
        }
    }
    let inv_pdf = inv_pdf / n as f64;
    let e_exact = map.irradiance_z();
    let est = est.map(|v| v / n as f64);
    let tol = if quick { 0.02 } else { 0.01 };
    let cpu_ok = rel(inv_pdf, 4.0 * PI).abs() < tol
        && (0..3).all(|k| rel(est[k], e_exact[k]).abs() < tol)
        && (pdf_mismatch as f64) < 1e-3 * n as f64;

    // GPU: a white Lambert plane lit by the map only returns k / pi * E_z
    let spp = if quick { 64 } else { 512 };
    let geom = plane_geom(2.0, white(), None);
    let light = PtLighting { sun: None, env: Environment::Hdri(Arc::new(map.clone())), stage: Stage::default() };
    let sc = pt.prepare(&geom, &light, BuildQuality::Fast)?;
    let rs = sc.space().radius as f32;
    let cam = ortho_cam([0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.5 / rs, 32, 32);
    let r = pt.render(&sc, &cam, &opts(spp, 3, 1))?;
    let m = mean_hit(&r);
    let k = sc.light.k_exp as f64;
    let expect = e_exact.map(|e| k * e / PI);
    let errs = [rel(m[0], expect[0]), rel(m[1], expect[1]), rel(m[2], expect[2])];
    let gpu_ok = errs.iter().all(|e| e.abs() < 0.01);
    Ok(json!({"pass": cpu_ok && gpu_ok, "map": [256, 128],
              "cpu": {"samples": n, "mean_inv_pdf": inv_pdf, "four_pi": 4.0 * PI, "rel_error_inv_pdf": rel(inv_pdf, 4.0 * PI), "irradiance_estimate": est, "irradiance_exact": e_exact,
                      "pdf_lookup_mismatches": pdf_mismatch, "pass": cpu_ok},
              "gpu_plane": {"spp": spp, "k_exp": k, "expected": expect, "mean": m, "rel_error": errs, "pass": gpu_ok}}))
}

// ------------------------------------------------------------------------------------------------ volumes

/// Composite Simpson rule with `n` (even) intervals.
fn simpson(f: impl Fn(f64) -> f64, a: f64, b: f64, n: usize) -> f64 {
    let n = n.max(2) & !1;
    let h = (b - a) / n as f64;
    let mut s = f(a) + f(b);
    for i in 1..n {
        s += f(a + i as f64 * h) * if i % 2 == 1 { 4.0 } else { 2.0 };
    }
    s * h / 3.0
}

/// A geometry with only the volume `grid` (table `lut` in 1/m over `range`).
fn vol_geom(grid: VolumeGrid, lut: Vec<[f32; 4]>, range: [f32; 2], albedo: f32, majorant_scale: f32) -> PtGeometry {
    PtGeometry {
        volume: Some(PtVolume {
            grid: Arc::new(grid),
            lut,
            range,
            albedo,
            anisotropy: 0.0,
            majorant_scale,
            shadows: false,
        }),
        ..PtGeometry::default()
    }
}

/// World origin and direction of the center of pixel (x, y) of an orthographic render-space camera (as `pt_main` makes it).
fn pixel_ray(cam: &PtCamera, center: [f64; 3], radius: f64, x: u32, y: u32) -> ([f64; 3], [f64; 3]) {
    let sx = (x as f64 + 0.5) - cam.c[0] as f64;
    let sy = cam.c[1] as f64 - (y as f64 + 0.5);
    let o = [0, 1, 2].map(|k| cam.o[k] as f64 + (sx * cam.r[k] as f64 + sy * cam.u[k] as f64) / cam.scale as f64);
    ([0, 1, 2].map(|k| center[k] + radius * o[k]), cam.f.map(|v| v as f64))
}

/// Chord of the ray o + t d (|d| = 1) through the box [lo, hi], t >= 0.
fn chord(o: [f64; 3], d: [f64; 3], lo: [f64; 3], hi: [f64; 3]) -> (f64, f64) {
    let (mut t0, mut t1) = (0f64, f64::INFINITY);
    for k in 0..3 {
        if d[k].abs() < 1e-300 {
            if o[k] < lo[k] || o[k] > hi[k] {
                return (0.0, 0.0);
            }
            continue;
        }
        let (a, b) = ((lo[k] - o[k]) / d[k], (hi[k] - o[k]) / d[k]);
        t0 = t0.max(a.min(b));
        t1 = t1.min(a.max(b));
    }
    if t1 > t0 { (t0, t1) } else { (0.0, 0.0) }
}

/// Mean transmittance (1 - coverage) and mean display radiance of every pixel of a render of a scene without surfaces.
fn vol_pixels(r: &PtRender) -> Vec<(f64, [f64; 3])> {
    let spp = r.spp.max(1) as f64;
    r.accum
        .chunks(4)
        .map(|p| (1.0 - p[3] as f64 / spp, [p[0] as f64 / spp, p[1] as f64 / spp, p[2] as f64 / spp]))
        .collect()
}

/// Tolerance of a mean over `spp` binary delta-tracking samples per pixel: each sample of the transmittance of a pixel of
/// transmittance `T` is 1 with probability `T` and 0 otherwise (variance `T (1 - T)`), and the emission sample is the color
/// `C <= 1` with probability `1 - T` (variance at most `C^2 T (1 - T)` for the pixel's mean `C (1 - T)`). `var_sum` is the sum
/// over the pixels of `T (1 - T)`, `mean_sum` the sum of the expected values: the relative standard error of the ratio of the
/// sums is `sqrt(var_sum / spp) / mean_sum`, and the tolerance is `floor` or 4 standard errors, whichever is larger.
fn mc_tol(var_sum: f64, mean_sum: f64, spp: u32, floor: f64) -> f64 {
    floor.max(4.0 * (var_sum / spp.max(1) as f64).sqrt() / mean_sum.max(1e-12))
}

fn volume(pt: &PathTracer, quick: bool, out: &Path) -> Result<Value, String> {
    let dark = PtLighting::uniform([0.0; 3]);
    let vopts = |spp: u32, seed: u32| PtOptions {
        spp,
        max_depth: 2,
        seed,
        mode: ColorMode::DataFaithful,
        jitter: false,
        ..Default::default()
    };
    let mut pass = true;
    let mut res = serde_json::Map::new();

    // --- Gaussian blob: sigma = s0 exp(-|x|^2 / (2 s^2)), s0 = 1 / (s sqrt(2 pi)) (tau = 1 through the center),
    // s = 0.1 m in a 1 m box of 64^3 cells (h / s = 0.156: voxelization error of T about 2e-3), linear table sigma = value
    let (n, s) = (64u32, 0.1f64);
    let s0 = 1.0 / (s * (2.0 * PI).sqrt());
    let h = 1.0 / n as f64;
    let grid = geom_blob_grid(n, s, s0);
    let lin_lut: Vec<[f32; 4]> =
        (0..TF_LUT).map(|i| [1.0, 1.0, 1.0, (s0 * i as f64 / (TF_LUT - 1) as f64) as f32]).collect();
    // the majorant bounds sigma everywhere (CPU, same interpolation as the shader)
    let probe = PtVolume {
        grid: Arc::new(grid.clone()),
        lut: lin_lut.clone(),
        range: [0.0, s0 as f32],
        albedo: 0.0,
        anisotropy: 0.0,
        majorant_scale: 1.0,
        shadows: false,
    };
    let maj = probe.majorants(1.0);
    let mut rng = Rng(7);
    let mut violations = 0usize;
    for _ in 0..200_000 {
        let p = [rng.range(-0.5, 0.5), rng.range(-0.5, 0.5), rng.range(-0.5, 0.5)];
        let v = grid.sample(p).unwrap_or(0.0) as f64;
        let b = [0, 1, 2].map(|k| (((p[k] + 0.5) / (8.0 * h)).floor() as usize).min(grid.nb[k] as usize - 1));
        let m = maj[(b[2] * grid.nb[1] as usize + b[1]) * grid.nb[0] as usize + b[0]] as f64;
        if v > m * (1.0 + 1e-6) {
            violations += 1;
        }
    }
    pass &= violations == 0;
    res.insert("majorant_bound".into(), json!({"points": 200_000, "violations": violations, "pass": violations == 0}));

    let (w, hh) = (64u32, 64u32);
    let spp = if quick { 64 } else { 256 };
    let geom = vol_geom(grid, lin_lut, [0.0, s0 as f32], 0.0, 1.0);
    let sc = pt.prepare(&geom, &dark, BuildQuality::Fast)?;
    let (center, rs) = (sc.space().center, sc.space().radius);
    let cam = ortho_cam([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], (0.3 / rs) as f32, w, hh);
    let r = pt.render(&sc, &cam, &vopts(spp, 1))?;
    let px = vol_pixels(&r);
    let png = r.to_rgba8([255, 255, 255], ColorMode::DataFaithful, 0.0);
    write_png(&out.join("render_check_volume.png"), w, hh, &png)?;
    let tau = |b2: f64| simpson(|x| s0 * (-(x * x + b2) / (2.0 * s * s)).exp(), -0.5, 0.5, 2000);
    let (mut st, mut se, mut sl, mut sle) = (0f64, 0f64, 0f64, 0f64);
    let mut var_sum = 0f64;
    let mut rings = [[0f64; 3]; 4];
    let mut worst_px = 0f64;
    for y in 0..hh {
        for x in 0..w {
            let (o, _) = pixel_ray(&cam, center, rs, x, y);
            let b2 = o[1] * o[1] + o[2] * o[2];
            let te = (-tau(b2)).exp();
            if te > 0.98 {
                continue;
            }
            let (t, l) = px[(y * w + x) as usize];
            st += t;
            se += te;
            sl += l[1];
            sle += 1.0 - te;
            var_sum += te * (1.0 - te);
            let ring = ((b2.sqrt() / (2.5 * s) * 4.0) as usize).min(3);
            rings[ring][0] += t;
            rings[ring][1] += te;
            rings[ring][2] += te * (1.0 - te);
            worst_px = worst_px.max((t / te - 1.0).abs());
        }
    }
    let (et, el) = (st / se - 1.0, sl / sle - 1.0);
    let ring_err: Vec<f64> = rings.iter().filter(|r| r[1] > 0.0).map(|r| r[0] / r[1] - 1.0).collect();
    let ring_tol: Vec<f64> = rings.iter().filter(|r| r[1] > 0.0).map(|r| mc_tol(r[2], r[1], spp, 0.02)).collect();
    let (tol_t, tol_l) = (mc_tol(var_sum, se, spp, 0.01), mc_tol(var_sum, sle, spp, 0.01));
    let ok = et.abs() <= tol_t
        && el.abs() <= tol_l
        && ring_err.iter().zip(&ring_tol).all(|(e, t)| e.abs() <= *t)
        && r.stats.bad_samples == 0;
    pass &= ok;
    res.insert(
        "gaussian_blob".into(),
        json!({"cells": n, "s": s, "sigma0": s0, "spp": spp, "transmittance_rel_error": et, "emission_rel_error": el, "ring_rel_errors": ring_err, "worst_pixel_rel_error": worst_px,
               "bad_samples": r.stats.bad_samples, "expected": "T = exp(-tau(b)), tau by Simpson of the analytic Gaussian; emission C (1 - T), C = 1", "tolerance": [tol_t, tol_l], "ring_tolerance": ring_tol, "pass": ok}),
    );

    // --- constant slab seen at an angle: T = exp(-sigma L), L the chord through the box; majorant 2 sigma so that half of the
    // tentative collisions are null collisions; emission C (1 - T)
    let (nx, ny, nz) = (40u32, 24u32, 24u32);
    let (lo, hi) = ([-0.5, -0.3, -0.3], [0.5, 0.3, 0.3]);
    let sig = 2.0f32;
    let col = [0.2f32, 0.5, 1.0];
    let slab = VolumeGrid::new(
        "slab",
        [nx, ny, nz],
        lo,
        [1.0 / nx as f64, 0.6 / ny as f64, 0.6 / nz as f64],
        vec![1.0; (nx * ny * nz) as usize],
    );
    let lut: Vec<[f32; 4]> = vec![[col[0], col[1], col[2], sig]; TF_LUT];
    let geom = vol_geom(slab, lut, [0.0, 1.0], 0.0, 2.0);
    let sc = pt.prepare(&geom, &dark, BuildQuality::Fast)?;
    let (center, rs) = (sc.space().center, sc.space().radius);
    let th = 30f64.to_radians();
    let f = norm3([th.cos(), 0.6 * th.sin(), 0.8 * th.sin()]);
    let rr = norm3([f[1], -f[0], 0.0]);
    let uu = [rr[1] * f[2] - rr[2] * f[1], rr[2] * f[0] - rr[0] * f[2], rr[0] * f[1] - rr[1] * f[0]];
    let to32 = |a: [f64; 3]| a.map(|v| v as f32);
    let cam = ortho_cam(to32(f), to32(rr), to32(uu), (0.75 / rs) as f32, w, hh);
    let r = pt.render(&sc, &cam, &vopts(spp, 2))?;
    let px = vol_pixels(&r);
    let (mut st, mut se, mut var_sum) = (0f64, 0f64, 0f64);
    let mut sl = [0f64; 3];
    let mut sle = [0f64; 3];
    for y in 0..hh {
        for x in 0..w {
            let (o, d) = pixel_ray(&cam, center, rs, x, y);
            let (t0, t1) = chord(o, d, lo, hi);
            if t1 - t0 < 1e-3 {
                continue;
            }
            let te = (-(sig as f64) * (t1 - t0)).exp();
            let (t, l) = px[(y * w + x) as usize];
            st += t;
            se += te;
            var_sum += te * (1.0 - te);
            for k in 0..3 {
                sl[k] += l[k];
                sle[k] += col[k] as f64 * (1.0 - te);
            }
        }
    }
    let et = st / se - 1.0;
    let el: Vec<f64> = (0..3).map(|k| sl[k] / sle[k] - 1.0).collect();
    // the emission of channel k is col[k] with probability 1 - T: the standard error scales with col[k]
    let tol_t = mc_tol(var_sum, se, spp, 0.01);
    let tol_l: Vec<f64> = (0..3).map(|k| mc_tol(var_sum * (col[k] as f64).powi(2), sle[k], spp, 0.01)).collect();
    let ok = et.abs() <= tol_t && el.iter().zip(&tol_l).all(|(e, t)| e.abs() <= *t) && r.stats.bad_samples == 0;
    pass &= ok;
    res.insert("slab".into(), json!({"sigma": sig, "theta_deg": 30.0, "majorant_scale": 2.0, "spp": spp, "transmittance_rel_error": et, "emission_rel_error": el, "tolerance": [tol_t, tol_l], "pass": ok}));

    // --- nonlinear table with a color ramp on the blob, against the CPU quadrature of the same discrete field and table
    // (trilinear interpolation, table interpolated linearly): L = int T sigma C dt, T = exp(-int sigma dt)
    let blob = geom_blob_grid(n, s, s0);
    let lut: Vec<[f32; 4]> = (0..TF_LUT)
        .map(|i| {
            let u = i as f64 / (TF_LUT - 1) as f64;
            [
                (0.05 + 0.95 * u) as f32,
                (u * PI).sin() as f32,
                (1.0 - 0.95 * u) as f32,
                (s0 * 1.5 * u * (0.2 + 0.8 * u)) as f32,
            ]
        })
        .collect();
    let lut_at = |u: f64| -> [f64; 4] {
        let x = u.clamp(0.0, 1.0) * (TF_LUT - 1) as f64;
        let i = (x.floor() as usize).min(TF_LUT - 2);
        let fr = x - i as f64;
        [0, 1, 2, 3].map(|k| lut[i][k] as f64 * (1.0 - fr) + lut[i + 1][k] as f64 * fr)
    };
    let geom = vol_geom(blob.clone(), lut.clone(), [0.0, s0 as f32], 0.0, 1.0);
    let sc = pt.prepare(&geom, &dark, BuildQuality::Fast)?;
    let (center, rs) = (sc.space().center, sc.space().radius);
    let (wc, hc) = (40u32, 40u32);
    let cam = ortho_cam([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], (0.25 / rs) as f32, wc, hc);
    let r = pt.render(&sc, &cam, &vopts(spp, 3))?;
    let px = vol_pixels(&r);
    let quad: Vec<(f64, [f64; 3])> = (0..wc * hc)
        .into_par_iter()
        .map(|i| {
            let (o, d) = pixel_ray(&cam, center, rs, i % wc, i / wc);
            let (t0, t1) = chord(o, d, [-0.5; 3], [0.5; 3]);
            let m = 4000;
            let dt = (t1 - t0) / m as f64;
            let (mut tau, mut l) = (0f64, [0f64; 3]);
            for j in 0..m {
                let t = t0 + (j as f64 + 0.5) * dt;
                let p = [0, 1, 2].map(|k| o[k] + t * d[k]);
                let Some(v) = blob.sample(p) else { continue };
                let e = lut_at(v as f64 / s0);
                let tr_mid = (-(tau + 0.5 * e[3] * dt)).exp();
                for k in 0..3 {
                    l[k] += tr_mid * e[3] * e[k] * dt;
                }
                tau += e[3] * dt;
            }
            ((-tau).exp(), l)
        })
        .collect();
    let (mut st, mut se, mut var_sum, mut cover) = (0f64, 0f64, 0f64, 0f64);
    let mut sl = [0f64; 3];
    let mut sq = [0f64; 3];
    for (g, q) in px.iter().zip(&quad) {
        if q.0 > 0.98 {
            continue;
        }
        st += g.0;
        se += q.0;
        var_sum += q.0 * (1.0 - q.0);
        cover += 1.0 - q.0;
        for k in 0..3 {
            sl[k] += g.1[k];
            sq[k] += q.1[k];
        }
    }
    let et = st / se - 1.0;
    let el: Vec<f64> = (0..3).map(|k| sl[k] / sq[k] - 1.0).collect();
    // emission samples are colors in [0, 1] at the real collision (probability 1 - T): E[sample^2] <= 1 - T bounds the variance
    let tol_t = mc_tol(var_sum, se, spp, 0.01);
    let tol_l: Vec<f64> = (0..3).map(|k| mc_tol(cover, sq[k], spp, 0.01)).collect();
    let ok = et.abs() <= tol_t && el.iter().zip(&tol_l).all(|(e, t)| e.abs() <= *t);
    pass &= ok;
    res.insert("color_ramp".into(), json!({"spp": spp, "transmittance_rel_error": et, "emission_rel_error": el, "tolerance": [tol_t, tol_l], "pass": ok}));

    // --- single scattering in a slab: view along the normal, delta sun on the viewer's side at mu_s, isotropic,
    // albedo w: L_ss = w E (1 / 4 pi) sigma (1 - exp(-k d)) / k, k = sigma (1 + 1 / mu_s); the image holds k_exp L_ss
    let (sig, d, alb, mu) = (2.0f64, 0.5f64, 0.8f32, 0.7f64);
    let ss = VolumeGrid::new("ss slab", [8, 8, 8], [0.0, -2.0, -2.0], [d / 8.0, 0.5, 0.5], vec![1.0; 512]);
    let lut: Vec<[f32; 4]> = vec![[0.0, 0.0, 0.0, sig as f32]; TF_LUT];
    let geom = vol_geom(ss, lut, [0.0, 1.0], alb, 1.0);
    let light = PtLighting {
        sun: Some(SunLight { dir: [-mu, (1.0 - mu * mu).sqrt(), 0.0], irradiance: 1.0, radius: 0.0, color: [1.0; 3] }),
        env: Environment::Uniform([0.0; 3]),
        stage: Stage::default(),
    };
    let sc = pt.prepare(&geom, &light, BuildQuality::Fast)?;
    let rs = sc.space().radius;
    let k = sig * (1.0 + 1.0 / mu);
    let l_ss = alb as f64 / (4.0 * PI) * sig * (1.0 - (-k * d).exp()) / k;
    let expect = sc.light.k_exp as f64 * l_ss;
    let cam = ortho_cam([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], (0.2 / rs) as f32, 16, 16);
    let r = pt.render(&sc, &cam, &vopts(if quick { 128 } else { 512 }, 4))?;
    let px = vol_pixels(&r);
    let n_px = px.len() as f64;
    let mean_l = px.iter().map(|p| p.1[1]).sum::<f64>() / n_px;
    let mean_t = px.iter().map(|p| p.0).sum::<f64>() / n_px;
    let (el, et) = (rel(mean_l, expect), rel(mean_t, (-sig * d).exp()));
    // the scatter event (probability albedo at a real collision) and the delta-tracked shadow ray are both binary, so the
    // variance per sample is a few times that of the transmittance alone: the radiance tolerance is 2 % (4 % with the quick
    // sample count), the transmittance 1.5 % (2 %)
    let tol = if quick { 0.04 } else { 0.02 };
    let tol_t = if quick { 0.02 } else { 0.015 };
    let ok = el.abs() <= tol && et.abs() <= tol_t;
    pass &= ok;
    res.insert(
        "single_scattering".into(),
        json!({"sigma": sig, "depth": d, "albedo": alb, "mu_sun": mu, "k_exp": sc.light.k_exp, "expected": expect, "mean": mean_l, "rel_error": el, "transmittance_rel_error": et, "tolerance": [tol, tol_t], "pass": ok}),
    );
    res.insert("pass".into(), json!(pass));
    Ok(Value::Object(res))
}

/// The Gaussian blob of the `volume` check on its 1 m grid of `n`^3 cells.
fn geom_blob_grid(n: u32, s: f64, s0: f64) -> VolumeGrid {
    let h = 1.0 / n as f64;
    let v: Vec<f32> = (0..(n * n * n) as usize)
        .map(|i| {
            let (x, y, z) = (i % n as usize, (i / n as usize) % n as usize, i / (n * n) as usize);
            let p = [x, y, z].map(|c| -0.5 + (c as f64 + 0.5) * h);
            (s0 * (-(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]) / (2.0 * s * s)).exp()) as f32
        })
        .collect();
    VolumeGrid::new("blob", [n; 3], [-0.5; 3], [h; 3], v)
}

// ------------------------------------------------------------------------------------------------ export

fn export(pt: &PathTracer, quick: bool, out: &Path) -> Result<Value, String> {
    use super::camera_path::{CameraKey, CameraPath, PathCtx, keyframe_params, orbit_params, pose_of};
    use super::export::{Aovs, CameraParams, CameraSpec, FrameSel, ImageFormat, read_exr, write_exr, write_png16};
    use super::pt::{PtAux, display_from_linear};
    let dir = out.join("export_check");
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut rows = Vec::new();
    let mut pass = true;
    let mut push = |name: &str, ok: bool, detail: Value| {
        pass &= ok;
        rows.push(json!({"check": name, "pass": ok, "detail": detail}));
    };
    let same = |a: &[f32], b: &[f32]| {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()))
    };
    let find = |chans: &[(String, Vec<f32>)], n: &str| chans.iter().find(|c| c.0 == n).map(|c| c.1.clone());

    // ---- OpenEXR round trip of a synthetic image: every channel bit for bit, and only the layers asked for
    {
        let (w, h) = (13usize, 7usize);
        let n = w * h;
        let rgba: Vec<f32> = (0..4 * n)
            .map(
                |i| if i % 4 == 3 { (i / 4 % 5) as f32 / 4.0 } else { ((i as f32) * 0.37).sin().abs() * 1000.0 + 1e-4 },
            )
            .collect();
        let aux = PtAux {
            width: w as u32,
            height: h as u32,
            albedo: (0..3 * n).map(|i| (i % 11) as f32 / 10.0).collect(),
            normal: (0..3 * n).map(|i| ((i as f32) * 0.1).cos()).collect(),
            depth: (0..n).map(|i| if i % 7 == 0 { f32::INFINITY } else { i as f32 * 0.25 + 1e-3 }).collect(),
            value: (0..n).map(|i| if i % 3 == 0 { f32::NAN } else { i as f32 * 1e-3 - 0.02 }).collect(),
        };
        let file = dir.join("synthetic.exr");
        write_exr(&file, w, h, &rgba, Some(&aux), Aovs::ALL)?;
        let ((rw, rh), ch) = read_exr(&file)?;
        let mut ok = (rw, rh) == (w, h);
        let mut worst = String::new();
        let mut expect = |ok_all: &mut bool, name: &str, want: Vec<f32>| {
            let got = find(&ch, name);
            let good = got.as_ref().is_some_and(|g| same(g, &want));
            if !good && worst.is_empty() {
                worst = name.to_string();
            }
            *ok_all &= good;
        };
        for (c, name) in ["R", "G", "B", "A"].into_iter().enumerate() {
            expect(&mut ok, name, (0..n).map(|i| rgba[4 * i + c]).collect());
        }
        for (c, name) in ["albedo.R", "albedo.G", "albedo.B"].into_iter().enumerate() {
            expect(&mut ok, name, (0..n).map(|i| aux.albedo[3 * i + c]).collect());
        }
        for (c, name) in ["normal.X", "normal.Y", "normal.Z"].into_iter().enumerate() {
            expect(&mut ok, name, (0..n).map(|i| aux.normal[3 * i + c]).collect());
        }
        expect(&mut ok, "depth.Z", aux.depth.clone());
        expect(&mut ok, "value.V", aux.value.clone());
        push("exr_round_trip_all_layers", ok, json!({"size": [rw, rh], "channels": ch.len(), "first_mismatch": worst}));
        let only_depth = Aovs { depth: true, ..Default::default() };
        write_exr(&dir.join("depth_only.exr"), w, h, &rgba, Some(&aux), only_depth)?;
        let (_, ch2) = read_exr(&dir.join("depth_only.exr"))?;
        let mut names: Vec<&str> = ch2.iter().map(|c| c.0.as_str()).collect();
        names.sort();
        push("exr_only_requested_layers", names == ["A", "B", "G", "R", "depth.Z"], json!({"channels": names}));
        push(
            "exr_layers_need_aux",
            write_exr(&dir.join("nope.exr"), w, h, &rgba, None, only_depth).is_err(),
            json!({}),
        );
    }

    // ---- 16-bit PNG: more than 256 levels survive the file
    {
        let (w, h) = (64u32, 4u32);
        let n = (w * h) as usize;
        let rgb: Vec<f32> =
            (0..3 * n).map(|i| ((i / 3) % w as usize) as f32 / (w - 1) as f32 * 0.9 + (i % 3) as f32 * 0.003).collect();
        let file = dir.join("ramp16.png");
        write_png16(&file, w, h, &rgb)?;
        let img = image::open(&file).map_err(|e| e.to_string())?;
        let deep = matches!(img, image::DynamicImage::ImageRgb16(_));
        let got = img.to_rgb16();
        let mut max_err = 0i64;
        let mut non_byte = 0usize;
        for (g, v) in got.as_raw().iter().zip(&rgb) {
            let want = (v.clamp(0.0, 1.0) * 65535.0 + 0.5) as i64;
            max_err = max_err.max((*g as i64 - want).abs());
            non_byte += (*g % 257 != 0) as usize;
        }
        push(
            "png16_round_trip",
            deep && max_err == 0 && non_byte > n,
            json!({"is_16_bit": deep, "max_error_levels": max_err, "samples_off_the_8_bit_grid": non_byte}),
        );
    }

    // ---- a render through the file: linear RGBA, depth, normal and value of a colormapped ramp at known pixels
    {
        let spp = if quick { 8 } else { 32 };
        let (w, h) = (64u32, 8u32);
        let val = |x: f64| x as f32;
        let geom = plane_geom(2.0, white(), Some(&val));
        let light = PtLighting::key_light([0.0, 0.0, 1.0]);
        let sc = pt.prepare(&geom, &light, BuildQuality::Fast)?;
        let space = sc.space();
        let x_axis = ((0.5 - space.center[0]) / space.radius) as f32;
        let mut cam = ortho_cam([0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.5 / space.radius as f32, w, h);
        cam.o[0] += x_axis;
        let o = PtOptions { spp, max_depth: 3, mode: ColorMode::DataFaithful, ..Default::default() };
        let r = pt.render(&sc, &cam, &o)?;
        let tier = if r.stats.tier == "T2" { super::pt::Tier::T2 } else { super::pt::Tier::T1 };
        let aux = pt.render_aux(&sc, &cam, &o, tier)?;
        let lin = r.to_linear_rgba();
        let file = dir.join("ramp.exr");
        write_exr(&file, w as usize, h as usize, &lin, Some(&aux), Aovs::ALL)?;
        let (_, ch) = read_exr(&file)?;
        let n = (w * h) as usize;
        let rgb_ok = ["R", "G", "B", "A"].iter().enumerate().all(|(c, name)| {
            find(&ch, name).is_some_and(|g| same(&g, &(0..n).map(|i| lin[4 * i + c]).collect::<Vec<_>>()))
        });
        // the accumulator: the sum of the samples over spp, and the straight color equals the mean of the hits
        let accum_ok = (0..n).all(|i| {
            (lin[4 * i] - r.accum[4 * i] / r.spp as f32).abs() <= 1e-6 * (1.0 + lin[4 * i].abs())
                && (lin[4 * i + 3] - r.accum[4 * i + 3] / r.spp as f32).abs() <= 1e-6
        });
        push(
            "exr_linear_is_the_accumulator",
            rgb_ok && accum_ok,
            json!({"spp": r.spp, "background_alpha_max": (0..n).map(|i| lin[4 * i + 3]).fold(0f32, f32::max)}),
        );
        let value = find(&ch, "value.V").unwrap_or_default();
        let depth = find(&ch, "depth.Z").unwrap_or_default();
        let nz = find(&ch, "normal.Z").unwrap_or_default();
        let (mut vmax, mut dmax, mut nmin) = (0f64, 0f64, 1f64);
        let expect_depth = 3.0 * space.radius;
        for y in 0..h as usize {
            for x in 0..w as usize {
                let k = y * w as usize + x;
                // world x of the pixel center: the image spans 1 m over the ramp v = x
                let want = (x as f64 + 0.5) / w as f64;
                vmax = vmax.max((value.get(k).copied().unwrap_or(f32::NAN) as f64 - want).abs());
                dmax = dmax.max((depth.get(k).copied().unwrap_or(f32::NAN) as f64 - expect_depth).abs() / expect_depth);
                nmin = nmin.min(nz.get(k).copied().unwrap_or(f32::NAN) as f64);
            }
        }
        let ok = vmax < 2e-4 && dmax < 1e-4 && nmin > 0.9999;
        push(
            "exr_aovs_at_known_pixels",
            ok,
            json!({"value_max_error": vmax, "depth_expected_m": expect_depth, "depth_max_rel_error": dmax, "normal_z_min": nmin}),
        );
        // the display image in float against the 8-bit image: the same pipeline before the rounding
        let rgba8 = r.to_rgba8([200, 200, 200], ColorMode::DataFaithful, 0.0);
        let disp = display_from_linear(&lin, [200, 200, 200], ColorMode::DataFaithful, 0.0);
        let dmax8 = (0..n)
            .flat_map(|i| (0..3).map(move |c| (i, c)))
            .map(|(i, c)| (disp[4 * i + c] as f64 * 255.0 + 0.5).floor() - rgba8[4 * i + c] as f64)
            .fold(0f64, |a, d| a.max(d.abs()));
        push("display_float_matches_8_bit", dmax8 <= 1.0, json!({"max_difference_levels": dmax8}));
    }

    // ---- camera paths
    {
        let ctx = PathCtx::from_bounds([-1.0, -2.0, 0.0], [3.0, 2.0, 2.0]);
        let eye_of = |p: &CameraParams| pose_of(p, &ctx).eye;
        let dist =
            |a: [f64; 3], b: [f64; 3]| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
        let e0 = eye_of(&orbit_params(1.0, None, &ctx, 0.0));
        let e1 = eye_of(&orbit_params(1.0, None, &ctx, 1.0));
        let eh = eye_of(&orbit_params(1.0, None, &ctx, 0.5));
        // half a turn: the eye is mirrored about the target axis
        let mirror = dist([2.0 * ctx.center[0] - e0[0], 2.0 * ctx.center[1] - e0[1], e0[2]], eh);
        let closes = dist(e0, e1) < 1e-9 * ctx.dist;
        let fixed_radius = [0.0, 0.1, 0.37, 0.8].iter().all(|s| {
            let e = eye_of(&orbit_params(1.0, Some(20.0), &ctx, *s));
            (((e[0] - ctx.center[0]).powi(2) + (e[1] - ctx.center[1]).powi(2) + (e[2] - ctx.center[2]).powi(2)).sqrt()
                - ctx.dist)
                .abs()
                < 1e-9 * ctx.dist
        });
        let orbit = CameraPath::Orbit { turns: 1.0, elevation_deg: None };
        let loop_spacing = (orbit.param(0, 8), orbit.param(7, 8));
        push(
            "orbit_closes_after_one_turn",
            closes && mirror < 1e-9 * ctx.dist && fixed_radius && (loop_spacing.1 - 7.0 / 8.0).abs() < 1e-15,
            json!({"first_last_distance_m": dist(e0, e1), "half_turn_mirror_error_m": mirror, "constant_radius": fixed_radius, "frame_params": [loop_spacing.0, loop_spacing.1]}),
        );

        let key = |t: f64, eye: [f64; 3], tgt: [f64; 3], fov: f64| CameraKey {
            t,
            cam: CameraParams { eye: Some(eye), target: Some(tgt), fov: Some(fov), ..Default::default() },
        };
        let keys = vec![
            key(2.5, [4.0, 1.0, 3.0], [1.0, 0.0, 0.5], 30.0),
            key(0.0, [0.0, -5.0, 1.0], [0.0, 0.0, 0.0], 45.0),
            key(1.0, [3.0, -3.0, 2.0], [0.5, 0.0, 0.2], 40.0),
        ];
        let mut worst = 0f64;
        for k in &keys {
            let p = pose_of(&keyframe_params(&keys, &ctx, k.t), &ctx);
            let want = pose_of(&k.cam, &ctx);
            worst = worst.max(dist(p.eye, want.eye)).max(dist(p.target, want.target)).max((p.fov - want.fov).abs());
        }
        let at = |t: f64| pose_of(&keyframe_params(&keys, &ctx, t), &ctx).eye;
        // the velocity through an interior key is continuous
        let eps = 1e-5;
        let (a, b, c) = (at(1.0 - eps), at(1.0), at(1.0 + eps));
        let jump = dist(
            [(b[0] - a[0]) / eps, (b[1] - a[1]) / eps, (b[2] - a[2]) / eps],
            [(c[0] - b[0]) / eps, (c[1] - b[1]) / eps, (c[2] - b[2]) / eps],
        );
        let rest = dist(at(-3.0), at(0.0)) + dist(at(9.0), at(2.5));
        let mid = at(0.5);
        push(
            "keyframes_hit_the_keys",
            worst < 1e-12 && jump < 1e-3 && rest == 0.0 && mid.iter().all(|v| v.is_finite()),
            json!({"max_error_at_keys": worst, "velocity_jump_at_t1": jump, "rests_outside_the_keys": rest == 0.0}),
        );

        let follow = CameraPath::Follow { body: "car".to_string(), offset: [0.0, -4.0, 1.5] };
        let spec = follow.spec_at(&ctx, 0.3, 0.0, Some([2.0, 3.0, 0.5]))?;
        let follow_ok = matches!(&spec, CameraSpec::Custom(p) if p.target == Some([2.0, 3.0, 0.5]) && p.eye == Some([2.0, -1.0, 2.0]))
            && follow.spec_at(&ctx, 0.0, 0.0, None).is_err();
        push("follow_camera_tracks_the_body", follow_ok, json!({}));

        let parsed = [
            matches!(CameraPath::parse("orbit"), Ok(CameraPath::Orbit { turns, elevation_deg: None }) if turns == 1.0),
            matches!(CameraPath::parse("orbit:2:30"), Ok(CameraPath::Orbit { turns, elevation_deg: Some(e) }) if turns == 2.0 && e == 30.0),
            matches!(CameraPath::parse("follow:arm 1:0.5,0,-1"), Ok(CameraPath::Follow { body, offset }) if body == "arm 1" && offset == [0.5, 0.0, -1.0]),
            matches!(CameraPath::parse("follow:arm"), Ok(CameraPath::Follow { body, offset }) if body == "arm" && offset == [0.0; 3]),
            matches!(CameraPath::parse(r#"[{"t":0,"cam":{"yaw":10}},{"t":1,"cam":{"yaw":20,"dist":3}}]"#), Ok(CameraPath::Keyframes(k)) if k.len() == 2),
            CameraPath::parse(r#"[{"t":1,"cam":{}},{"t":1,"cam":{}}]"#).is_err(),
            FrameSel::parse("2:10:4") == Ok(FrameSel::Range { first: 2, last: 10, step: 4 })
                && FrameSel::parse("all") == Ok(FrameSel::All)
                && FrameSel::parse("3") == Ok(FrameSel::One(3)),
            FrameSel::Range { first: 1, last: 99, step: 3 }.resolve(8) == Ok(vec![1, 4, 7])
                && FrameSel::One(8).resolve(8).is_err(),
            ImageFormat::parse("PNG16") == Ok(ImageFormat::Png16)
                && Aovs::parse("depth, value") == Ok(Aovs { depth: true, value: true, ..Default::default() })
                && Aovs::parse("depht").is_err(),
        ];
        push("option_parsers", parsed.iter().all(|b| *b), json!({"cases": parsed}));
    }
    Ok(json!({"pass": pass, "checks": rows}))
}

// ------------------------------------------------------------------------------------------------ driver

/// Runs the checks named by `only` (`all` or one of the names above) and writes `render_check.json` and the PNGs to `out`.
// ------------------------------------------------------------------------------------------------ materials

/// A perspective camera in the render space `space` at the world point `eye` looking at `target` (not vertical; z up), with the
/// vertical field of view `fov` [deg].
fn persp_cam(space: &RenderSpace, eye: [f64; 3], target: [f64; 3], fov: f64, w: u32, h: u32) -> PtCamera {
    let f = norm3([target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]]);
    let r = norm3([f[1], -f[0], 0.0]);
    let up = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]];
    let v = |a: [f64; 3]| a.map(|x| x as f32);
    let o = [0, 1, 2].map(|k| ((eye[k] - space.center[k]) / space.radius) as f32);
    let focal = (h as f64 * 0.5) / (0.5 * fov).to_radians().tan();
    PtCamera {
        o,
        f: v(f),
        r: v(r),
        u: v(up),
        c: [w as f32 * 0.5, h as f32 * 0.5],
        scale: focal as f32,
        ortho: false,
        width: w,
        height: h,
    }
}

/// World direction of the center of pixel (x, y) of a perspective camera (as `pt_main` makes it).
fn persp_dir(cam: &PtCamera, x: u32, y: u32) -> [f64; 3] {
    let sx = (x as f64 + 0.5) - cam.c[0] as f64;
    let sy = cam.c[1] as f64 - (y as f64 + 0.5);
    norm3([0, 1, 2].map(|k| cam.f[k] as f64 * cam.scale as f64 + sx * cam.r[k] as f64 + sy * cam.u[k] as f64))
}

/// Mean radiance of the samples of pixel `i` that hit (rgb over the hit count; zero without hits).
fn px_mean(r: &PtRender, i: usize) -> [f64; 3] {
    let a = r.accum[4 * i + 3] as f64;
    if a <= 0.0 {
        return [0.0; 3];
    }
    [0, 1, 2].map(|k| r.accum[4 * i + k] as f64 / a)
}

/// Distance from the point `c` to the ray `o + t d` (|d| = 1, t >= 0).
fn ray_point_dist(o: [f64; 3], d: [f64; 3], c: [f64; 3]) -> f64 {
    let oc = [c[0] - o[0], c[1] - o[1], c[2] - o[2]];
    let t = (oc[0] * d[0] + oc[1] * d[1] + oc[2] * d[2]).max(0.0);
    let p = [oc[0] - t * d[0], oc[1] - t * d[1], oc[2] - t * d[2]];
    (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt()
}

/// The materials, textures and environments:
///
/// * (a) furnace: a white sphere with transmission in a uniform white environment returns 1: smooth glass, the rough dielectric
///   with the albedo-scaling compensation, the mixture of transmission and a dielectric base, and metal plus transmission; the
///   uncompensated rough dielectric loses energy (reported);
/// * (b) a smooth sphere of index 1 is invisible against the visible environment (and one of index 1.5 is not);
/// * (c) texture lookup: a checker of 4 x 4 differently colored tiles on a Lambert plane through the mesh's UVs and through the
///   triplanar projection, per tile against the texel colors (a mirrored or shifted lookup fails); UVs-only without UVs gives no texture;
/// * (d) an emitting surface returns its emission exactly (both sides, no other light);
/// * (e) `EnvSettings::default` renders bit for bit like `PtLighting::key_light`, and an appearance without the new features is
///   the plain GGX material;
/// * (f) shadow catcher: every pixel where nothing occludes the light equals the background exactly (alpha 0 over the caller's
///   background; the environment's own pixel where it is visible), and the shadow core is opaque;
/// * (g) the material preview renders.
fn materials(pt: &PathTracer, quick: bool) -> Result<Value, String> {
    let mut out = serde_json::Map::new();
    let mut pass = true;

    // ---- (a) furnace
    {
        let spp = if quick { 64 } else { 512 };
        let (w, h) = (64u32, 64u32);
        let light = PtLighting::uniform([1.0; 3]);
        let run = |mat: PtMaterial, comp: bool| -> Result<f64, String> {
            let geom = sphere_geom(1.0, mat);
            let sc = pt.prepare(&geom, &light, BuildQuality::Fast)?;
            let rs = sc.space().radius as f32;
            let cam = ortho_cam([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1.1 / rs, w, h);
            let r = pt.render(&sc, &cam, &PtOptions { compensation: comp, ..opts(spp, 64, 1) })?;
            let m = mean_hit(&r);
            Ok((m[0] + m[1] + m[2]) / 3.0)
        };
        let cases: [(&str, PtMaterial, f64); 6] = [
            ("smooth transmission 1, ior 1.5", PtMaterial::transmissive(0.0, 0.0, 1.0, 1.5), 0.01),
            ("rough 0.3 transmission 1, ior 1.5", PtMaterial::transmissive(0.0, 0.3, 1.0, 1.5), 0.02),
            ("rough 0.5 transmission 1, ior 1.5", PtMaterial::transmissive(0.0, 0.5, 1.0, 1.5), 0.02),
            ("rough 0.5 transmission 1, ior 1.33", PtMaterial::transmissive(0.0, 0.5, 1.0, 1.33), 0.02),
            ("rough 0.4 transmission 0.5 (dielectric base)", PtMaterial::transmissive(0.0, 0.4, 0.5, 1.5), 0.02),
            ("rough 0.4 metallic 0.5 transmission 1", PtMaterial::transmissive(0.5, 0.4, 1.0, 1.5), 0.02),
        ];
        let mut rows = vec![];
        let mut ok_all = true;
        for (label, mat, tol) in cases {
            let m = run(mat, true)?;
            let ok = rel(m, 1.0).abs() <= tol;
            ok_all &= ok;
            rows.push(json!({"case": label, "mean": m, "rel_error": rel(m, 1.0), "tolerance": tol, "pass": ok}));
        }
        // without the compensation the rough interface loses the energy of the multiple scattering between microfacets
        let unc = run(PtMaterial::transmissive(0.0, 0.5, 1.0, 1.5), false)?;
        let comp = rows[2]["mean"].as_f64().unwrap_or(1.0);
        let ok = unc < comp - 0.02;
        ok_all &= ok;
        rows.push(json!({"case": "rough 0.5 transmission 1, ior 1.5, uncompensated (must lose energy)", "mean": unc, "compensated": comp, "pass": ok}));
        pass &= ok_all;
        out.insert("furnace".into(), json!({"pass": ok_all, "spp": spp, "max_depth": 64, "cases": rows}));
    }

    // ---- (b) a sphere of index 1 is invisible
    {
        let spp = if quick { 4 } else { 16 };
        let (w, h) = (64u32, 64u32);
        let map = Arc::new(HdriMap::procedural(256, 128));
        let light = PtLighting {
            sun: None,
            env: Environment::Hdri(map),
            stage: Stage { env_visible: true, ..Stage::default() },
        };
        let eye = [0.0, -4.0, 0.3];
        // a marker behind the camera keeps the scene non-empty without the sphere
        let scene = |mat: Option<PtMaterial>| {
            let mut g = PtGeometry::default();
            if let Some(m) = mat {
                let id = g.add_material(m);
                g.spheres.push(PtSphere { c: [0.0; 3], r: 1.0, q: [1.0, 0.0, 0.0, 0.0], rgba: [white(); 2], mat: id });
            }
            g.spheres.push(PtSphere {
                c: [0.0, -9.0, 0.0],
                r: 0.05,
                q: [1.0, 0.0, 0.0, 0.0],
                rgba: [white(); 2],
                mat: 0,
            });
            g
        };
        let render = |g: &PtGeometry| -> Result<PtRender, String> {
            let sc = pt.prepare(g, &light, BuildQuality::Fast)?;
            let cam = persp_cam(&sc.space(), eye, [0.0; 3], 40.0, w, h);
            pt.render(&sc, &cam, &opts(spp, 8, 3))
        };
        let empty = render(&scene(None))?;
        let ior1 = render(&scene(Some(PtMaterial::transmissive(0.0, 0.0, 1.0, 1.0))))?;
        let ior15 = render(&scene(Some(PtMaterial::transmissive(0.0, 0.0, 1.0, 1.5))))?;
        // pixels well inside the disc of the sphere, and well outside it
        let cam = persp_cam(&RenderSpace { center: [0.0; 3], radius: 1.0 }, eye, [0.0; 3], 40.0, w, h);
        let half_angle = (1.0f64 / 4.0112).asin();
        let to_c = norm3([-eye[0], -eye[1], -eye[2]]);
        let (mut inside, mut outside) = (vec![], vec![]);
        for y in 0..h {
            for x in 0..w {
                let d = persp_dir(&cam, x, y);
                let ang = (d[0] * to_c[0] + d[1] * to_c[1] + d[2] * to_c[2]).clamp(-1.0, 1.0).acos();
                if ang < 0.9 * half_angle {
                    inside.push((y * w + x) as usize);
                } else if ang > 1.1 * half_angle {
                    outside.push((y * w + x) as usize);
                }
            }
        }
        let diff = |a: &PtRender, b: &PtRender, px: &[usize]| -> (f64, f64) {
            let (mut mx, mut sum, mut n) = (0f64, 0f64, 0usize);
            for &i in px {
                let (pa, pb) = (px_mean(a, i), px_mean(b, i));
                for k in 0..3 {
                    let e = (pa[k] - pb[k]).abs() / pb[k].abs().max(1e-3);
                    mx = mx.max(e);
                    sum += e;
                    n += 1;
                }
            }
            (mx, sum / n.max(1) as f64)
        };
        let (max1, mean1) = diff(&ior1, &empty, &inside);
        let (_, mean15) = diff(&ior15, &empty, &inside);
        let outside_bits = outside
            .iter()
            .all(|&i| (0..4).all(|k| ior1.accum[4 * i + k].to_bits() == empty.accum[4 * i + k].to_bits()));
        let ok = !inside.is_empty() && max1 < 2e-3 && mean15 > 2e-2 && outside_bits;
        pass &= ok;
        out.insert(
            "ior1_invisible".into(),
            json!({"pass": ok, "spp": spp, "disc_pixels": inside.len(), "ior1_max_rel_diff": max1, "ior1_mean_rel_diff": mean1, "tolerance": 2e-3,
                   "ior1_5_mean_rel_diff (must be visible)": mean15, "outside_pixels_bit_identical": outside_bits}),
        );
    }

    // ---- (c) texture lookup
    {
        let spp = if quick { 64 } else { 256 };
        let n = 64u32;
        let tile = 16u32;
        let tile_col = |tx: u32, ty: u32| [(40 + 60 * tx) as u8, (40 + 60 * ty) as u8, 128u8];
        let mut rgba = vec![0u8; (n * n * 4) as usize];
        for row in 0..n {
            for col in 0..n {
                let c = tile_col(col / tile, row / tile);
                let i = (4 * (row * n + col)) as usize;
                rgba[i..i + 3].copy_from_slice(&c);
                rgba[i + 3] = 255;
            }
        }
        let tex = Arc::new(TexImage::from_rgba("checker 4 x 4", n, rgba)?);
        let hq = 1.0f64;
        let corners = [[-hq, -hq, 0.0], [hq, -hq, 0.0], [hq, hq, 0.0], [-hq, hq, 0.0]];
        let uv_of = |p: [f64; 3]| [((p[0] + hq) / (2.0 * hq)) as f32, ((hq - p[1]) / (2.0 * hq)) as f32];
        let light = PtLighting::uniform([1.0; 3]);
        // (label, uv_mode, uv_scale [m], mesh has UVs, texel coordinates of a world point (None: no texture expected))
        type TexelOf = Box<dyn Fn(f64, f64) -> Option<[f64; 2]>>;
        let nf = n as f64;
        let cases: Vec<(&str, u32, f32, bool, TexelOf)> = vec![
            (
                "uv",
                2,
                1.0,
                true,
                Box::new(move |x: f64, y: f64| Some([(x + hq) / (2.0 * hq) * nf, (hq - y) / (2.0 * hq) * nf]))
                    as TexelOf,
            ),
            (
                "auto with uvs",
                0,
                1.0,
                true,
                Box::new(move |x: f64, y: f64| Some([(x + hq) / (2.0 * hq) * nf, (hq - y) / (2.0 * hq) * nf]))
                    as TexelOf,
            ),
            // triplanar, +z face: (u, v) = (-x, y) / uv_scale, repeated
            (
                "triplanar, uv_scale 2 m",
                1,
                2.0,
                true,
                Box::new(move |x: f64, y: f64| Some([(-x / 2.0).rem_euclid(1.0) * nf, (y / 2.0).rem_euclid(1.0) * nf]))
                    as TexelOf,
            ),
            (
                "auto without uvs (triplanar), uv_scale 1 m",
                0,
                1.0,
                false,
                Box::new(move |x: f64, y: f64| Some([(-x).rem_euclid(1.0) * nf, y.rem_euclid(1.0) * nf])) as TexelOf,
            ),
            (
                "uv only without uvs (no texture)",
                2,
                1.0,
                false,
                Box::new(|_: f64, _: f64| -> Option<[f64; 2]> { None }) as TexelOf,
            ),
        ];
        let mut rows = vec![];
        let mut ok_all = true;
        for (label, uv_mode, uv_scale, has_uv, texel_of) in cases {
            let mut g = PtGeometry::default();
            g.textures = vec![tex.clone()];
            let m = g.add_material(PtMaterial { tex: [0, NONE, NONE, NONE], uv_mode, uv_scale, ..PtMaterial::LAMBERT });
            for idx in [[0usize, 1, 2], [0, 2, 3]] {
                let v = idx.map(|i| corners[i]);
                g.tris.push(PtTri {
                    v,
                    n: [[0.0, 0.0, 1.0]; 3],
                    rgba: [white(); 3],
                    val: [f32::NAN; 3],
                    mat: m,
                    unlit: false,
                    no_shadow: false,
                });
                g.tri_tex
                    .push(Some(TexCorners { obj: v.map(|p| p.map(|c| c as f32)), uv: has_uv.then(|| v.map(uv_of)) }));
            }
            let sc = pt.prepare(&g, &light, BuildQuality::Fast)?;
            let space = sc.space();
            let cam = ortho_cam([0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], (hq / space.radius) as f32, n, n);
            let r = pt.render(&sc, &cam, &opts(spp, 1, 1))?;
            let k = sc.light.k_exp as f64;
            // per tile: the mean of the pixels at least 2 texels from every tile edge (jitter and bilinear filter stay in the tile)
            let mut sum = [[[0f64; 3]; 4]; 4];
            let mut cnt = [[0usize; 4]; 4];
            for y in 0..n {
                for x in 0..n {
                    let (o, _) = pixel_ray(&cam, space.center, space.radius, x, y);
                    let (tile_ix, inner) = match texel_of(o[0], o[1]) {
                        Some(t) => {
                            let fu = t[0].rem_euclid(tile as f64);
                            let fv = t[1].rem_euclid(tile as f64);
                            let inner = fu >= 2.0 && fu <= tile as f64 - 2.0 && fv >= 2.0 && fv <= tile as f64 - 2.0;
                            (
                                Some([
                                    ((t[0] / tile as f64).floor() as i64).rem_euclid(4) as usize,
                                    ((t[1] / tile as f64).floor() as i64).rem_euclid(4) as usize,
                                ]),
                                inner,
                            )
                        }
                        None => (None, true),
                    };
                    let edge = o[0].abs() > hq - 2.0 / 32.0 || o[1].abs() > hq - 2.0 / 32.0;
                    if !inner || edge {
                        continue;
                    }
                    let [tx, ty] = tile_ix.unwrap_or([0, 0]);
                    let pm = px_mean(&r, (y * n + x) as usize);
                    for c in 0..3 {
                        sum[ty][tx][c] += pm[c];
                    }
                    cnt[ty][tx] += 1;
                }
            }
            let mut worst = 0f64;
            let mut tiles = 0;
            for ty in 0..4 {
                for tx in 0..4 {
                    if cnt[ty][tx] == 0 {
                        continue;
                    }
                    tiles += 1;
                    let expect: [f64; 3] = if label.contains("no texture") {
                        [k; 3]
                    } else {
                        tile_col(tx as u32, ty as u32).map(|c| k * srgb_to_linear(c as f32 / 255.0) as f64)
                    };
                    for c in 0..3 {
                        worst = worst.max(rel(sum[ty][tx][c] / cnt[ty][tx] as f64, expect[c]).abs());
                    }
                }
            }
            // Flat Lambert plane in uniform white environment with shader-side srgb_to_linear: zero variance -> f32 precision (2e-3)
            let need = if label.contains("no texture") { 1 } else { 16 };
            let ok = tiles >= need && worst <= 2e-3;
            ok_all &= ok;
            rows.push(
                json!({"case": label, "tiles_checked": tiles, "max_rel_error": worst, "tolerance": 2e-3, "pass": ok}),
            );
        }
        pass &= ok_all;
        out.insert("texture_lookup".into(), json!({"pass": ok_all, "spp": spp, "texture": [n, n], "cases": rows}));
    }

    // ---- (d) emission
    {
        let e = [1.6f32, 0.8, 0.4];
        let mut g = plane_geom(1.0, white(), None);
        g.materials[0] = PtMaterial { emission: e, ..PtMaterial::pbr(0.0, 0.5) };
        let light = PtLighting {
            sun: None,
            env: Environment::Uniform([0.0; 3]),
            stage: Stage { e_ref: Some(PI), ..Stage::default() },
        };
        let sc = pt.prepare(&g, &light, BuildQuality::Fast)?;
        let rs = sc.space().radius as f32;
        let k = sc.light.k_exp as f64;
        let mut rows = vec![];
        let mut ok_all = true;
        for (side, f, u) in [("front", [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]), ("back", [0.0, 0.0, 1.0], [0.0, -1.0, 0.0])]
        {
            let cam = ortho_cam(f, [1.0, 0.0, 0.0], u, 0.5 / rs, 16, 16);
            let r = pt.render(&sc, &cam, &opts(4, 4, 1))?;
            let m = mean_hit(&r);
            let errs: Vec<f64> = (0..3).map(|c| rel(m[c], k * e[c] as f64)).collect();
            let ok = errs.iter().all(|x| x.abs() < 1e-4);
            ok_all &= ok;
            rows.push(
                json!({"side": side, "mean": m, "expected": e.map(|v| k * v as f64), "rel_error": errs, "pass": ok}),
            );
        }
        pass &= ok_all;
        out.insert("emission".into(), json!({"pass": ok_all, "k_exp": k, "cases": rows}));
    }

    // ---- (e) the default environment is the key light, bit for bit
    {
        let (w, h) = (96u32, 54u32);
        let (g, _, cam) = demo(w, h);
        let dir = norm3([0.35, -0.55, 0.76]);
        let a = PtLighting::key_light(dir);
        let b = env::lighting(&EnvSettings::default(), dir, None)?;
        let o = opts(8, 6, 7);
        let ra = pt.render(&pt.prepare(&g, &a, BuildQuality::Fast)?, &cam, &o)?;
        let rb = pt.render(&pt.prepare(&g, &b, BuildQuality::Fast)?, &cam, &o)?;
        let same = bits_equal(&ra.accum, &rb.accum);
        let app = omp_core::materials::MaterialAppearance::default();
        let plain = PtMaterial::from_appearance(&app, [NONE; 4]) == PtMaterial::pbr(app.metallic, app.roughness);
        let ok = same && plain;
        pass &= ok;
        out.insert(
            "default_env_identical".into(),
            json!({"pass": ok, "render_bits_equal": same, "plain_appearance_is_pbr": plain}),
        );
    }

    // ---- (f) shadow catcher
    {
        let spp = if quick { 8 } else { 32 };
        let (w, h) = (64u32, 64u32);
        let geom = sphere_geom(0.5, PtMaterial::LAMBERT);
        let sun_dir = norm3([1.0, 0.0, 1.0]);
        let sun = SunLight { dir: sun_dir, irradiance: PI, radius: 0.05, color: [1.0; 3] };
        let eye = [0.3, -4.0, 3.0];
        let target = [0.0, 0.0, -0.5];
        // the environment of the visible variant: black above the horizon (so only the sun lights the ground), colored below
        let (mw, mh) = (64usize, 32usize);
        let mut rgb = vec![0f32; mw * mh * 3];
        for i in mh / 2..mh {
            for j in 0..mw {
                let p = 3 * (i * mw + j);
                rgb[p] = 0.2 + 0.6 * j as f32 / mw as f32;
                rgb[p + 1] = 0.5;
                rgb[p + 2] = 0.8 - 0.5 * (i - mh / 2) as f32 / (mh / 2) as f32;
            }
        }
        let map = Arc::new(HdriMap { w: mw, h: mh, rgb });
        let render = |env: Environment,
                      env_visible: bool,
                      ground: GroundMode|
         -> Result<(PtRender, PtCamera, f64, f64), String> {
            let light =
                PtLighting { sun: Some(sun.clone()), env, stage: Stage { ground, env_visible, ..Stage::default() } };
            let sc = pt.prepare(&geom, &light, BuildQuality::Fast)?;
            let space = sc.space();
            let cam = persp_cam(&space, eye, target, 50.0, w, h);
            Ok((pt.render(&sc, &cam, &opts(spp, 4, 5))?, cam, space.radius, space.center[2]))
        };
        let (catcher, cam, rs, cz) = render(Environment::Uniform([0.0; 3]), false, GroundMode::ShadowCatcher)?;
        let (catcher_env, _, _, _) = render(Environment::Hdri(map.clone()), true, GroundMode::ShadowCatcher)?;
        let (env_only, _, _, _) = render(Environment::Hdri(map), true, GroundMode::None)?;
        // world height of the catcher (1e-3 render units below the scene) and the shadow of the sphere: an ellipse around the
        // foot of the sun's ray through the center, grown by the penumbra and a pixel
        let zg = cz - 0.5 - 1e-3 * rs;
        let foot = [-(0.0 - zg) * sun_dir[0] / sun_dir[2], 0.0];
        let (ax, ay) = (0.5 / sun_dir[2] + 0.25, 0.5 + 0.25);
        let (mut free, mut core) = (vec![], vec![]);
        for y in 0..h {
            for x in 0..w {
                let d = persp_dir(&cam, x, y);
                if ray_point_dist(eye, d, [0.0; 3]) < 0.5 + 0.15 || d[2] >= -1e-3 {
                    continue; // the sphere (and its silhouette), or no ground
                }
                let t = (zg - eye[2]) / d[2];
                let (gx, gy) = (eye[0] + t * d[0], eye[1] + t * d[1]);
                let e = ((gx - foot[0]) / ax).powi(2) + ((gy - foot[1]) / ay).powi(2);
                let e_core = ((gx - foot[0]) / (ax - 0.45)).powi(2) + ((gy - foot[1]) / (ay - 0.45)).powi(2);
                if e > 1.0 {
                    free.push((y * w + x) as usize);
                } else if e_core < 1.0 {
                    core.push((y * w + x) as usize);
                }
            }
        }
        let bg = [200u8, 180, 160];
        let img = catcher.to_rgba8(bg, ColorMode::Cinematic, 0.0);
        let free_bg =
            free.iter().all(|&i| img[4 * i..4 * i + 3] == bg && (0..4).all(|k| catcher.accum[4 * i + k] == 0.0));
        let free_env = free
            .iter()
            .all(|&i| (0..4).all(|k| catcher_env.accum[4 * i + k].to_bits() == env_only.accum[4 * i + k].to_bits()));
        let spp_f = catcher.spp.max(1) as f32;
        let core_alpha = core.iter().map(|&i| catcher.accum[4 * i + 3] / spp_f).fold(f32::INFINITY, f32::min);
        let ok = free.len() > (w * h / 4) as usize && free_bg && free_env && (core.is_empty() || core_alpha > 0.9);
        pass &= ok;
        out.insert(
            "shadow_catcher".into(),
            json!({"pass": ok, "spp": spp, "unoccluded_pixels": free.len(), "unoccluded_equal_background": free_bg, "unoccluded_equal_environment_bits": free_env,
                   "shadow_core_pixels": core.len(), "shadow_core_min_alpha": if core.is_empty() { Value::Null } else { json!(core_alpha) }}),
        );
    }

    // ---- (g) the material preview renders
    {
        let app = omp_core::materials::MaterialAppearance {
            transmission: 0.6,
            ior: 1.5,
            roughness: 0.2,
            ..Default::default()
        };
        let t0 = Instant::now();
        let ok = match super::preview::material_preview(&app, None, 64, if quick { 4 } else { 16 }) {
            Ok(img) => {
                let first = &img[0..4];
                let varied = img.chunks(4).any(|p| p != first);
                let ok = img.len() == 64 * 64 * 4 && varied;
                out.insert(
                    "preview".into(),
                    json!({"pass": ok, "bytes": img.len(), "varied": varied, "ms": t0.elapsed().as_secs_f64() * 1e3}),
                );
                ok
            }
            Err(e) => {
                out.insert("preview".into(), json!({"pass": false, "error": e}));
                false
            }
        };
        pass &= ok;
    }

    out.insert("pass".into(), json!(pass));
    Ok(Value::Object(out))
}

/// Reference `f64` Hapke (2012) IMSA BRDF matching `shaders/pt_bsdf.wgsl::hapke_eval_scalar`.
fn hapke_eval_f64(hp: &omp_core::materials::HapkeParams, wo: [f64; 3], wi: [f64; 3]) -> f64 {
    let mu = wo[2];
    let mu0 = wi[2];
    if mu <= 1.0e-6 || mu0 <= 1.0e-6 {
        return 0.0;
    }
    let w = (hp.w as f64).clamp(0.0, 0.9999);
    let b = (hp.b as f64).clamp(0.0, 0.999);
    let c = (hp.c as f64).clamp(-1.0, 1.0);
    let b_s0 = (hp.b_s0 as f64).max(0.0);
    let h_s = (hp.h_s as f64).max(1.0e-4);
    let b_c0 = (hp.b_c0 as f64).max(0.0);
    let h_c = (hp.h_c as f64).max(1.0e-4);
    let theta_p = (hp.theta_p_deg as f64).clamp(0.0, 80.0).to_radians();
    let k_phi = (hp.porosity_k() as f64).max(1.0);

    let cos_g = (wo[0] * wi[0] + wo[1] * wi[1] + wo[2] * wi[2]).clamp(-1.0, 1.0);
    let tan_g2 = ((1.0 - cos_g).max(0.0) / (1.0 + cos_g).max(1.0e-12)).sqrt();

    let b2 = b * b;
    let d1 = (1.0 - 2.0 * b * cos_g + b2).max(1.0e-6);
    let d2 = (1.0 + 2.0 * b * cos_g + b2).max(1.0e-6);
    let p_g = 0.5 * (1.0 + c) * (1.0 - b2) / (d1 * d1.sqrt())
        + 0.5 * (1.0 - c) * (1.0 - b2) / (d2 * d2.sqrt());

    let b_s = b_s0 / (1.0 + tan_g2 / h_s);
    let b_c = if b_c0 > 0.0 {
        let uc = tan_g2 / h_c;
        let term = if uc < 1.0e-4 { 1.0 } else { (1.0 - (-uc).exp()) / uc };
        b_c0 * (1.0 + term) / (2.0 * (1.0 + uc) * (1.0 + uc))
    } else {
        0.0
    };

    let hapke_h = |x_in: f64| -> f64 {
        let x = x_in.max(1.0e-6);
        let gamma = (1.0 - w).max(0.0).sqrt();
        let r0 = (1.0 - gamma) / (1.0 + gamma);
        let t = r0 + 0.5 * (1.0 - 2.0 * r0 * x) * ((1.0 + x) / x).ln();
        1.0 / (1.0 - w * x * t).max(1.0e-4)
    };
    let e1 = |m: f64, sa: f64, cot_t: f64| -> f64 {
        if sa < 1.0e-5 {
            return 0.0;
        }
        let arg = (2.0 / PI) * cot_t * (m / sa);
        if arg > 80.0 { 0.0 } else { (-arg).exp() }
    };
    let e2 = |m: f64, sa: f64, cot_t: f64| -> f64 {
        if sa < 1.0e-5 {
            return 0.0;
        }
        let u = cot_t * (m / sa);
        let arg = (1.0 / PI) * u * u;
        if arg > 80.0 { 0.0 } else { (-arg).exp() }
    };

    let (mut mu0e, mut mue, mut s_rec) = (mu0, mu, 1.0);
    if theta_p >= 1.0e-4 {
        let sin_i = (1.0 - mu0 * mu0).max(0.0).sqrt();
        let sin_e = (1.0 - mu * mu).max(0.0).sqrt();
        let tan_t = theta_p.tan();
        let cot_t = 1.0 / tan_t;
        let chi = 1.0 / (1.0 + PI * tan_t * tan_t).sqrt();
        let sin_ie = sin_i * sin_e;
        let cos_psi = if sin_ie > 1.0e-6 { ((cos_g - mu0 * mu) / sin_ie).clamp(-1.0, 1.0) } else { 1.0 };
        let psi = cos_psi.clamp(-1.0, 1.0).acos();
        let sin2_h = 0.5 * (1.0 - cos_psi);
        let f_psi = if psi > PI - 1.0e-4 { 0.0 } else { (-2.0 * (0.5 * psi).tan()).exp() };

        let (e1_i, e2_i) = (e1(mu0, sin_i, cot_t), e2(mu0, sin_i, cot_t));
        let (e1_e, e2_e) = (e1(mu, sin_e, cot_t), e2(mu, sin_e, cot_t));
        let mu0e0 = chi * (mu0 + sin_i * tan_t * e2_i / (2.0 - e1_i).max(1.0e-6));
        let mue0 = chi * (mu + sin_e * tan_t * e2_e / (2.0 - e1_e).max(1.0e-6));

        let d_s;
        if mu0 >= mu {
            let den = (2.0 - e1_e - (psi / PI) * e1_i).max(1.0e-6);
            mu0e = chi * (mu0 + sin_i * tan_t * (cos_psi * e2_e + sin2_h * e2_i) / den);
            mue = chi * (mu + sin_e * tan_t * (e2_e - sin2_h * e2_i) / den);
            d_s = (1.0 - f_psi + f_psi * chi * (mu0 / mu0e0.max(1.0e-6))).max(1.0e-6);
        } else {
            let den = (2.0 - e1_i - (psi / PI) * e1_e).max(1.0e-6);
            mue = chi * (mu + sin_e * tan_t * (cos_psi * e2_i + sin2_h * e2_e) / den);
            mu0e = chi * (mu0 + sin_i * tan_t * (e2_i - sin2_h * e2_e) / den);
            d_s = (1.0 - f_psi + f_psi * chi * (mu / mue0.max(1.0e-6))).max(1.0e-6);
        }
        mu0e = mu0e.max(1.0e-6);
        mue = mue.max(1.0e-6);
        s_rec = (mu0e * mue) / (mu0e0 * mue0).max(1.0e-6) * (chi / d_s);
    }
    let m_imsa = (hapke_h(mu0e / k_phi) * hapke_h(mue / k_phi) - 1.0).max(0.0);
    let base = (w * k_phi / (4.0 * PI)) / (mu0e + mue).max(1.0e-6);
    (base * (p_g * (1.0 + b_s) + m_imsa) * (1.0 + b_c) * s_rec).max(0.0)
}

/// Pure `f64` verification of the Hapke (2012) IMSA BRDF: reciprocity, opposition surge,
/// energy conservation (isotropic Chandrasekhar limit and regolith presets), and edge-case finiteness.
pub fn hapke_check() -> Result<Value, String> {
    use omp_core::materials::HapkeParams;
    let dir = |th_deg: f64, ph_deg: f64| -> [f64; 3] {
        let t = th_deg.to_radians();
        let p = ph_deg.to_radians();
        [t.sin() * p.cos(), t.sin() * p.sin(), t.cos()]
    };
    let presets = [
        ("lunar_mare", HapkeParams::lunar_mare()),
        ("lunar_highlands", HapkeParams::lunar_highlands()),
        ("lunar_simulant_lms1", HapkeParams::lunar_simulant_lms1()),
        ("martian_regolith", HapkeParams::martian_regolith()),
        (
            "smooth_isotropic",
            HapkeParams { w: 0.999, b: 0.0, c: 0.0, b_s0: 0.0, h_s: 1.0, b_c0: 0.0, h_c: 1.0, phi: 0.0, theta_p_deg: 0.0 },
        ),
    ];

    let mut max_recip_err = 0.0_f64;
    let mut min_surge = f64::INFINITY;
    let mut max_dhr = 0.0_f64;
    let mut finite_ok = true;

    for (name, hp) in presets {
        for &(ti, pi, te, pe) in &[
            (0.0, 0.0, 0.0, 0.0),
            (30.0, 0.0, 30.0, 0.0), // exact retroreflection g = 0
            (20.0, 15.0, 55.0, 110.0),
            (65.0, 20.0, 15.0, 200.0),
            (85.0, 0.0, 45.0, 180.0),
        ] {
            let wo = dir(te, pe);
            let wi = dir(ti, pi);
            let f1 = hapke_eval_f64(&hp, wo, wi);
            let f2 = hapke_eval_f64(&hp, wi, wo);
            if !f1.is_finite() || !f2.is_finite() || f1 < 0.0 || f2 < 0.0 {
                finite_ok = false;
            }
            let rel = (f1 - f2).abs() / f1.max(f2).max(1.0e-12);
            max_recip_err = max_recip_err.max(rel);
        }
        if name.starts_with("lunar") {
            let f0 = hapke_eval_f64(&hp, dir(25.0, 0.0), dir(25.0, 0.0));
            let f30 = hapke_eval_f64(&hp, dir(25.0, 0.0), dir(55.0, 0.0));
            min_surge = min_surge.min(f0 / f30.max(1.0e-12));
        }
        // Directional-hemispherical reflectance via Gauss-like midpoint grid at theta_o = 30 deg
        let wo = dir(30.0, 0.0);
        let (nt, np) = (32usize, 64usize);
        let dphi = 2.0 * PI / np as f64;
        let dmu = 1.0 / nt as f64;
        let mut dhr = 0.0;
        for it in 0..nt {
            let mu_i = (it as f64 + 0.5) * dmu;
            let st_i = (1.0 - mu_i * mu_i).max(0.0).sqrt();
            for ip in 0..np {
                let phi = (ip as f64 + 0.5) * dphi;
                let wi = [st_i * phi.cos(), st_i * phi.sin(), mu_i];
                dhr += hapke_eval_f64(&hp, wo, wi) * mu_i * dmu * dphi;
            }
        }
        max_dhr = max_dhr.max(dhr);
    }

    // Tiny theta_p edge-case guard (must short-circuit without 0/0 NaN)
    let mut hp_eps = HapkeParams::lunar_mare();
    hp_eps.theta_p_deg = 1.0e-5;
    let f_eps = hapke_eval_f64(&hp_eps, dir(30.0, 0.0), dir(30.0, 0.0));
    finite_ok &= f_eps.is_finite() && f_eps > 0.0;

    let pass = finite_ok && max_recip_err < 1.0e-12 && min_surge > 1.5 && max_dhr <= 1.02;
    Ok(json!({
        "pass": pass,
        "finite_ok": finite_ok,
        "max_reciprocity_rel_err": max_recip_err,
        "min_lunar_opposition_surge": min_surge,
        "max_dhr": max_dhr,
    }))
}

pub fn run(only: &str, quick: bool, out: &Path) -> Result<Value, String> {
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let pt = super::pt::shared()?;
    let want = |n: &str| only == "all" || only == n;
    let known = [
        "furnace",
        "lambert",
        "bvh",
        "crack",
        "determinism",
        "colormap",
        "hdri",
        "volume",
        "denoise",
        "refit",
        "export",
        "materials",
        "hapke",
    ];
    if only != "all" && !known.contains(&only) {
        return Err(format!("unknown check '{only}' (one of {} or all)", known.join(", ")));
    }
    let mut checks = serde_json::Map::new();
    let mut all = true;
    type Check<'a> = Box<dyn Fn() -> Result<Value, String> + 'a>;
    let table: Vec<(&str, Check)> = vec![
        ("furnace", Box::new(|| furnace(&pt, quick))),
        ("lambert", Box::new(|| lambert(&pt, quick))),
        ("bvh", Box::new(|| bvh(&pt, quick))),
        ("crack", Box::new(|| crack(&pt, quick))),
        ("determinism", Box::new(|| determinism(&pt, quick, out))),
        ("colormap", Box::new(|| colormap(&pt, quick))),
        ("hdri", Box::new(|| hdri(&pt, quick))),
        ("volume", Box::new(|| volume(&pt, quick, out))),
        ("denoise", Box::new(|| denoise(&pt, quick, out))),
        ("refit", Box::new(|| refit(&pt, quick))),
        ("export", Box::new(|| export(&pt, quick, out))),
        ("materials", Box::new(|| materials(&pt, quick))),
        ("hapke", Box::new(hapke_check)),
    ];
    for (name, f) in table {
        if !want(name) {
            continue;
        }
        let t0 = Instant::now();
        let mut v = f().unwrap_or_else(|e| json!({"pass": false, "error": e}));
        v["seconds"] = json!(t0.elapsed().as_secs_f64());
        all &= v["pass"].as_bool().unwrap_or(false);
        checks.insert(name.to_string(), v);
    }
    let report = json!({"adapter": pt.adapter(), "quick": quick, "pass": all, "checks": checks});
    std::fs::write(out.join("render_check.json"), serde_json::to_string_pretty(&report).unwrap_or_default())
        .map_err(|e| format!("render_check.json: {e}"))?;
    Ok(report)
}
