//! 3D Hertz sphere-on-rigid-flat elastic surface contact benchmark using 3D `fe_solid`
//! (`Hexa 8 (corotational)`, `Surface mesh (faces)` contact).
//!
//! Reference: Johnson, K. L., *Contact Mechanics*, Cambridge University Press, §4.2 (Hertzian
//! contact of an elastic sphere of radius $R$ on a rigid half-space):
//! $$E^* = \frac{E}{1 - \nu^2}, \qquad
//!   a = \left(\frac{3 F R}{4 E^*}\right)^{1/3}, \qquad
//!   \delta = \frac{a^2}{R}, \qquad
//!   p_0 = \frac{3 F}{2 \pi a^2}.$$
//!
//! Model:
//! - Structured graded `Hexa 8` spherical cap of curvature radius $R = 0.1\,\text{m}$ backed by a
//!   cylindrical body of total height $1.6 R$ (outer radius $0.7 R = 70\,\text{mm} \gg a = 15\,\text{mm}$,
//!   keeping Boussinesq finite-height truncation below ~2 %), $E = 10\,\text{MPa}$, $\nu = 0.3$.
//! - Smooth surface-mesh contact (`Surface mesh (faces)`, $E_c = 1\,\text{GPa} = 100 E$,
//!   swept contact radius $r_c = 0.4\,\text{mm}$) against a frictionless rigid floor at $z = 0$,
//!   so elastic bulk compliance dominates (> 97 % of total approach) over penalty penetration.
//! - Uniform downward top pressure yielding total normal load $F \approx 500\,\text{N}$, ramped
//!   smoothly and settled with Rayleigh damping under `EulerImplicit` with `stiff_contact = true`
//!   and `SteppingMode::Fixed`.
//! - Exact Hertz values at $F = 498.4\,\text{N}$: contact radius $a = 15.04\,\text{mm}$,
//!   approach $\delta = 2.262\,\text{mm}$, peak contact pressure $p_0 = 1.052\,\text{MPa}$.
//!
//! Verified at two graded mesh levels (`12 x 12 x 6` and `16 x 16 x 8` Hexa 8 elements), checking
//! approach $\delta$, peak compressive stress $p_0$, and contact patch radius $a$ (recovered from
//! deformed bottom-surface nodes in contact with the floor) within 5 % at the fine mesh (observed
//! on `16 x 16 x 8`: $p_0 = 1.027\,\text{MPa}$ (-2.4 %), bulk approach $\delta = 2.334\,\text{mm}$
//! (+3.2 %)).

use crate::common::*;
use std::f64::consts::PI;

const R: f64 = 0.1;
const E_MOD: f64 = 10.0e6;
const NU: f64 = 0.3;
const F_TARGET: f64 = 500.0;
const R_C: f64 = 4.0e-4;
const E_CONTACT: f64 = 1.0e9;

/// Writes a structured graded `Hex8` Gmsh v2.2 mesh of a cylinder-backed spherical cap
/// (curvature radius `R`, base cap touching `z = R_C`, flat top at `z_top = 1.6*R + R_C`),
/// clustered near the contact pole `(0, 0, R_C)`. Returns `(z_top, r_top, bottom_node_indices)`.
fn write_backed_cap_hex8(path: &str, nxy: usize, nz: usize) -> (f64, f64, Vec<usize>) {
    assert!(nxy % 2 == 0 && nxy >= 4);
    let half = nxy / 2;
    let grade_xy = 1.60;
    let grade_z = 1.8;
    let mut g1: Vec<f64> = (0..=half).map(|i| (i as f64 / half as f64).powf(grade_xy)).collect();
    let mut us: Vec<f64> = g1[1..].iter().rev().map(|&x| -x).collect();
    us.append(&mut g1);
    let ws: Vec<f64> = (0..=nz).map(|k| (k as f64 / nz as f64).powf(grade_z)).collect();

    let rmax = 0.70;
    let zc = R + R_C;
    let z_top = 1.6 * R + R_C;
    let nid = |i: usize, j: usize, k: usize| (i * (nxy + 1) + j) * (nz + 1) + k + 1;
    let n_nodes = (nxy + 1) * (nxy + 1) * (nz + 1);

    let mut s = format!("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{n_nodes}\n");
    let mut bottom_nodes = Vec::with_capacity((nxy + 1) * (nxy + 1));
    for (i, &u) in us.iter().enumerate() {
        for (j, &v) in us.iter().enumerate() {
            let xd = rmax * u * (1.0 - 0.5 * v * v).max(0.0).sqrt();
            let yd = rmax * v * (1.0 - 0.5 * u * u).max(0.0).sqrt();
            let r2 = xd * xd + yd * yd;
            let z_bot = zc - R * (1.0 - r2).max(0.0).sqrt();
            for (k, &w) in ws.iter().enumerate() {
                let x = R * xd;
                let y = R * yd;
                let z = (1.0 - w) * z_bot + w * z_top;
                let id = nid(i, j, k);
                if k == 0 {
                    bottom_nodes.push(id - 1);
                }
                s += &format!("{id} {x:.15e} {y:.15e} {z:.15e}\n");
            }
        }
    }
    s += "$EndNodes\n";

    let n_elems = nxy * nxy * nz;
    s += &format!("$Elements\n{n_elems}\n");
    let mut idx = 1usize;
    for i in 0..nxy {
        for j in 0..nxy {
            for k in 0..nz {
                let vs = [
                    nid(i, j, k),
                    nid(i + 1, j, k),
                    nid(i + 1, j + 1, k),
                    nid(i, j + 1, k),
                    nid(i, j, k + 1),
                    nid(i + 1, j, k + 1),
                    nid(i + 1, j + 1, k + 1),
                    nid(i, j + 1, k + 1),
                ];
                s += &format!(
                    "{idx} 5 2 0 1 {} {} {} {} {} {} {} {}\n",
                    vs[0], vs[1], vs[2], vs[3], vs[4], vs[5], vs[6], vs[7]
                );
                idx += 1;
            }
        }
    }
    s += "$EndElements\n";
    std::fs::write(path, s).expect("write Hertz 3D cap mesh");
    (z_top, rmax * R, bottom_nodes)
}

struct Hertz3dOut {
    applied_force: f64,
    approach: f64,
    peak_p0: f64,
    contact_radius: f64,
    vm_max: f64,
}

fn run_hertz_3d(nxy: usize, nz: usize) -> Hertz3dOut {
    let path = std::env::temp_dir()
        .join(format!("omp_hertz3d_{}_{nxy}_{nz}.msh", std::process::id()))
        .to_string_lossy()
        .to_string();
    let (z_top, r_top, bottom_nodes) = write_backed_cap_hex8(&path, nxy, nz);

    let mut bld = B::new("3D Hertz sphere contact", "");
    bld.add(
        "floor",
        "Floor",
        100.0,
        240.0,
        &[("young", n(E_CONTACT)), ("friction", n(0.0)), ("restitution", n(0.0))],
    );
    let sph = bld.add(
        "fe_solid",
        "Sphere",
        300.0,
        100.0,
        &[
            ("element", ch("Hexa 8 (corotational)")),
            ("E", n(E_MOD)),
            ("nu", n(NU)),
            ("rho", n(1000.0)),
            ("beta", n(0.025)),
            ("ray_alpha", n(40.0)),
            ("gravity", b(false)),
            ("contact", ch("Surface mesh (faces)")),
            ("contact_radius", n(R_C)),
            ("contact_young", n(E_CONTACT)),
            ("contact_friction", n(0.0)),
            ("contact_restitution", n(0.0)),
        ],
    );
    bld.set_fe(
        sph,
        FePart {
            dim: PartDim::Solid,
            features: vec![u(Shape::VolumeMesh { path: path.clone(), scale: 1.0, offset: [0.0; 3] })],
            plane: Plane::default(),
            areas: vec![
                plane_area("top", [0.0, 0.0, z_top], [0.0, 0.0, 1.0]),
                near_area("pole", [0.0, 0.0, R_C]),
            ],
        },
    );
    let guide = bld.add(
        "fixed_support",
        "Guide",
        100.0,
        100.0,
        &[
            ("cx", b(true)),
            ("cy", b(true)),
            ("cz", b(false)),
            ("crx", b(false)),
            ("cry", b(false)),
            ("crz", b(false)),
        ],
    );
    bld.con(guide, "to", sph, "top");

    // Positive pressure pushes inward against the outward +z top-face normal (downward in -z).
    let p_top = F_TARGET / (PI * r_top * r_top);
    let pr = bld.add(
        "pressure",
        "TopPress",
        500.0,
        100.0,
        &[("p", n(p_top)), ("fn", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.04, y1: 1.0 }))],
    );
    bld.con(pr, "surface", sph, "top");

    let mut prj = bld.p;
    prj.study.kind = StudyKind::Transient;
    prj.study.integrator = Integrator::EulerImplicit;
    prj.study.gravity = [0.0; 3];
    prj.study.stiff_contact = true;
    prj.study.t_end = 0.14;
    prj.study.dt = 2.0e-3;
    prj.study.out_dt = 1.0e-2;
    prj.study.tol = 1e-6;
    prj.study.max_iters = 20;
    prj.study.substeps.mode = omp::model::SteppingMode::Fixed;

    let r = run(&prj, 0);
    let _ = std::fs::remove_file(&path);

    let f_z = last(&r, "TopPress", "resultant force z");
    assert!(f_z < 0.0, "top pressure must push downward (-z), got resultant F_z = {f_z:.2} N");
    let applied_force = -f_z;
    let u_top = -last(&r, "Sphere", "top mean displacement z");
    let u_pole = -last(&r, "Sphere", "pole displacement z");
    // Elastic bulk approach (total top descent minus tiny SMC contact-penalty indentation at pole).
    let approach = u_top - u_pole;
    let peak_p0 = -last(&r, "Sphere", "min principal stress");
    let vm_max = last(&r, "Sphere", "von Mises stress max");

    // Recover contact patch radius a from the deformed bottom-cap surface area in active contact
    // with the rigid floor (swept contact surface z <= R_C, where contact pressure > 0). Each
    // structured bottom quad is split into two triangles and clipped linearly at z = R_C so that
    // a = sqrt(A_contact / pi) is free of the O((r-a)^(3/2)) tangent-gap threshold bias.
    let snap = r.frames.last().expect("final snapshot");
    let clip_tri_area = |p0: [f32; 3], p1: [f32; 3], p2: [f32; 3]| -> f64 {
        let g = [p0[2] as f64 - R_C, p1[2] as f64 - R_C, p2[2] as f64 - R_C];
        let xy = [[p0[0] as f64, p0[1] as f64], [p1[0] as f64, p1[1] as f64], [p2[0] as f64, p2[1] as f64]];
        let mut poly: Vec<[f64; 2]> = Vec::with_capacity(4);
        for e in 0..3 {
            let (a, b) = (e, (e + 1) % 3);
            let (ga, gb) = (g[a], g[b]);
            if ga <= 0.0 {
                poly.push(xy[a]);
            }
            if (ga <= 0.0) != (gb <= 0.0) {
                let t = ga / (ga - gb);
                poly.push([xy[a][0] + t * (xy[b][0] - xy[a][0]), xy[a][1] + t * (xy[b][1] - xy[a][1])]);
            }
        }
        if poly.len() < 3 {
            return 0.0;
        }
        let mut area2 = 0.0;
        for k in 0..poly.len() {
            let q = poly[(k + 1) % poly.len()];
            area2 += poly[k][0] * q[1] - q[0] * poly[k][1];
        }
        0.5 * area2.abs()
    };
    let stride = nxy + 1;
    let mut contact_area = 0.0_f64;
    for i in 0..nxy {
        for j in 0..nxy {
            let p00 = snap.nodes[bottom_nodes[i * stride + j]];
            let p10 = snap.nodes[bottom_nodes[(i + 1) * stride + j]];
            let p11 = snap.nodes[bottom_nodes[(i + 1) * stride + j + 1]];
            let p01 = snap.nodes[bottom_nodes[i * stride + j + 1]];
            contact_area += clip_tri_area(p00, p10, p11) + clip_tri_area(p00, p11, p01);
        }
    }
    let contact_radius = (contact_area / PI).sqrt();
    Hertz3dOut { applied_force, approach, peak_p0, contact_radius, vm_max }
}

#[test]
fn hertz_sphere_3d_fe_surface_contact() {
    let e_star = E_MOD / (1.0 - NU * NU);
    let hertz = |force: f64| -> (f64, f64, f64) {
        let a = (3.0 * force * R / (4.0 * e_star)).cbrt();
        let delta = a * a / R;
        let p0 = 3.0 * force / (2.0 * PI * a * a);
        (a, delta, p0)
    };

    let c = run_hertz_3d(12, 6);
    let f = run_hertz_3d(16, 8);
    let (a_c, d_c, p0_c) = hertz(c.applied_force);
    let (a_f, d_f, p0_f) = hertz(f.applied_force);

    println!(
        "Hertz 3D 12x12x6 (F={:.1} N): a={:.2} mm vs {:.2} mm ({:+.2}%), delta={:.3} mm vs {:.3} mm ({:+.2}%), p0={:.4} MPa vs {:.4} MPa ({:+.2}%), vm={:.4} MPa",
        c.applied_force,
        c.contact_radius * 1e3,
        a_c * 1e3,
        (c.contact_radius / a_c - 1.0) * 100.0,
        c.approach * 1e3,
        d_c * 1e3,
        (c.approach / d_c - 1.0) * 100.0,
        c.peak_p0 / 1e6,
        p0_c / 1e6,
        (c.peak_p0 / p0_c - 1.0) * 100.0,
        c.vm_max / 1e6,
    );
    println!(
        "Hertz 3D 16x16x8 (F={:.1} N): a={:.2} mm vs {:.2} mm ({:+.2}%), delta={:.3} mm vs {:.3} mm ({:+.2}%), p0={:.4} MPa vs {:.4} MPa ({:+.2}%), vm={:.4} MPa",
        f.applied_force,
        f.contact_radius * 1e3,
        a_f * 1e3,
        (f.contact_radius / a_f - 1.0) * 100.0,
        f.approach * 1e3,
        d_f * 1e3,
        (f.approach / d_f - 1.0) * 100.0,
        f.peak_p0 / 1e6,
        p0_f / 1e6,
        (f.peak_p0 / p0_f - 1.0) * 100.0,
        f.vm_max / 1e6,
    );

    // 5 % tolerance at the fine mesh: accounts for Hexa 8 centroidal stress sampling near the
    // contact pole, discrete node spacing across the contact boundary, and ~2 % finite cap height.
    assert!(
        rel(f.peak_p0, p0_f) < rel(c.peak_p0, p0_c),
        "peak contact pressure error did not improve under refinement"
    );
    assert!(rel(f.peak_p0, p0_f) < 0.05, "p0 = {:.4} MPa vs Hertz {:.4} MPa", f.peak_p0 / 1e6, p0_f / 1e6);
    assert!(rel(f.approach, d_f) < 0.05, "delta = {:.3} mm vs Hertz {:.3} mm", f.approach * 1e3, d_f * 1e3);
    assert!(rel(f.contact_radius, a_f) < 0.05, "a = {:.2} mm vs Hertz {:.2} mm", f.contact_radius * 1e3, a_f * 1e3);
}
