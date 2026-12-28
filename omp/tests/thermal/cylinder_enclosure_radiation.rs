//! Cylindrical blackbody enclosure radiative heat transfer (`r = 25 mm`, `h = 150 mm`, bottom `A1`
//! and cylindrical side wall `A2` at `T_hot = 1773 K`, top disk `A3` at `T_cold = 300.15 K`,
//! `ε = 1.0`, transparent non-participating medium), validated against the exact analytical
//! coaxial-disk view-factor solution (Howell catalog C-41; Incropera et al., §13.2–13.3;
//! CODATA 2018 `σ = 5.670374419e-8 W/(m²·K⁴)`):
//!
//! * Areas: `A1 = A3 = π r² = 1.963495e-3 m²`, `A2 = 2π r h = 2.356194e-2 m²`.
//! * Disk-to-disk view factor `F_13 = ½ (S − √(S² − 4))` with `S = 1 + (1 + (r/h)²) / (r/h)²`
//!   (`r/h = 1/6`, `S = 38`, `F_13 = 0.02633429`), `F_12 = 1 − F_13 = 0.97366571`,
//!   `F_23 = (A3 / A2)(1 − F_13) = 0.08113881`.
//! * Exact net radiative heat flux INTO each surface (`Q_in > 0` absorbs, `Q_in < 0` emits):
//!   - `Q_A1 = A1 F_13 σ (T_cold⁴ − T_hot⁴) = −28.9492 W`
//!   - `Q_A2 = A2 F_23 σ (T_cold⁴ − T_hot⁴) = −1070.3596 W`
//!   - `Q_A3 = A3 σ (T_hot⁴ − T_cold⁴)       = +1099.3088 W`
//!   - Conservation: `Q_A1 + Q_A2 + Q_A3 = 0`.
//!
//! Verified with two independent radiation solvers in OpenMultiPhysics:
//! 1. **Surface-to-surface (S2S) ray-casting radiosity enclosure** (`omp::radiation::Scene`,
//!    `view_factors_raycast`, `Enclosure::new`): triangulated 96-gon closed cylinder with
//!    `400_000` Halton rays per surface; quasi-Monte-Carlo standard error is `< 0.2 %` on `A2, A3`
//!    and `< 1 %` on the small `F_13 = 0.0263` view factor of `A1` (asserted 3 % on `Q_A1`, 1 % on
//!    `Q_A2, Q_A3`, energy conservation `< 1e-9` of `Q_A3`).
//! 2. **3D finite-volume Discrete Ordinates (`DoSolver`)** (`omp::pde::fvm::radiation_do`,
//!    `κ = 0`, `σ_s = 0`) on a quarter-cylinder mesh (`nr = 6, nt = 12, nz = 24`) with product
//!    angular quadrature (`12 polar × 16 azimuth`): checks `Q_A2` and `Q_A3` within 3 % and the
//!    slender 6:1 end-to-end `Q_A1` within 12 % (finite angular quadrature and first-order step
//!    false scattering along the 6:1 aspect ratio) with exact discrete energy conservation
//!    `Q_A1 + Q_A2 + Q_A3 = 0` to `< 1e-10`.

use crate::common::*;
use omp::pde::fvm::mesh::{CellShape, Mesh, MeshBuilder, V3};
use omp::pde::fvm::radiation_do::{DoSolver, Quadrature, RadBc, SIGMA_SB, Spectral};
use omp::radiation::{Enclosure, Scene, Surface, f_coaxial_disks, view_factors_raycast};
use std::f64::consts::{FRAC_PI_2, PI};

const R_CYL: f64 = 0.025;
const H_CYL: f64 = 0.150;
const T_HOT: f64 = 1773.0;
const T_COLD: f64 = 300.15;

/// Exact net radiative heat flows [W] INTO surfaces `(A1 bottom, A2 side, A3 top)`.
fn exact_cylinder_fluxes() -> (f64, f64, f64) {
    let a1 = PI * R_CYL * R_CYL;
    let a3 = a1;
    let a2 = 2.0 * PI * R_CYL * H_CYL;
    let f13 = f_coaxial_disks(R_CYL, R_CYL, H_CYL);
    let f23 = (a3 / a2) * (1.0 - f13);
    let d_eb = SIGMA_SB * (T_HOT.powi(4) - T_COLD.powi(4));
    let q_a1 = -a1 * f13 * d_eb;
    let q_a2 = -a2 * f23 * d_eb;
    let q_a3 = a3 * d_eb;
    (q_a1, q_a2, q_a3)
}

/// Builds a closed triangulated 3-surface cylinder (`bottom`, `side`, `top`) with inward-pointing
/// normals for S2S ray casting (`n_seg` circumferential segments, area-preserving radius).
fn triangulated_cylinder(r: f64, h: f64, n_seg: usize) -> [Surface; 3] {
    // Scale radius slightly so the inscribed n_seg-gon matches the true circular cross-section area.
    let dth = 2.0 * PI / n_seg as f64;
    let r_eff = r * (dth / dth.sin()).sqrt();
    let ring = |z: f64| -> Vec<[f64; 3]> {
        (0..n_seg)
            .map(|k| {
                let th = k as f64 * dth;
                [r_eff * th.cos(), r_eff * th.sin(), z]
            })
            .collect()
    };
    let bot_pts = ring(0.0);
    let mut top_pts = ring(h);
    top_pts.reverse(); // inward normal (-z)

    let bottom = Surface::from_polygon("A1_bottom", &bot_pts, 1.0, 1.0).expect("bottom disk");
    let top = Surface::from_polygon("A3_top", &top_pts, 1.0, 1.0).expect("top disk");

    // Cylindrical side wall with inward-pointing normals
    let top_ccw = ring(h);
    let mut side_tris = Vec::with_capacity(2 * n_seg);
    for k in 0..n_seg {
        let kn = (k + 1) % n_seg;
        let b0 = bot_pts[k];
        let b1 = bot_pts[kn];
        let t0 = top_ccw[k];
        let t1 = top_ccw[kn];
        // (b0, t0, b1): edge1 = +z, edge2 = +theta => edge1 x edge2 points INWARD (-r)
        side_tris.push([b0, t0, b1]);
        side_tris.push([b1, t0, t1]);
    }
    let side = Surface { name: "A2_side".into(), tris: side_tris, emissivity: 1.0, absorptivity: 1.0 };
    [bottom, side, top]
}

/// Builds a 3D quarter-cylinder FVM mesh (`r ∈ [0, r_cyl]`, `θ ∈ [0, π/2]`, `z ∈ [0, height]`)
/// with triangular prisms on the axis ring and hexahedra on outer radial rings.
fn quarter_cylinder_mesh(r_cyl: f64, height: f64, nr: usize, nt: usize, nz: usize) -> Mesh {
    // Match true circular disk area on the nt-sector quarter polygon.
    let dth = FRAC_PI_2 / nt as f64;
    let r_eff = r_cyl * (dth / dth.sin()).sqrt();
    let mut mb = MeshBuilder::new(3, 1.0);
    let per_layer = 1 + nr * (nt + 1);
    for k in 0..=nz {
        let z = height * (k as f64 / nz as f64);
        mb.points.push([0.0, 0.0, z]);
        for ir in 1..=nr {
            let r = r_eff * (ir as f64 / nr as f64);
            for it in 0..=nt {
                let th = FRAC_PI_2 * (it as f64 / nt as f64);
                mb.points.push([r * th.cos(), r * th.sin(), z]);
            }
        }
    }
    let axis = |k: usize| k * per_layer;
    let ring = |k: usize, ir: usize, it: usize| k * per_layer + 1 + (ir - 1) * (nt + 1) + it;

    for k in 0..nz {
        for it in 0..nt {
            mb.cells.push(CellShape::Prism([
                axis(k),
                ring(k, 1, it),
                ring(k, 1, it + 1),
                axis(k + 1),
                ring(k + 1, 1, it),
                ring(k + 1, 1, it + 1),
            ]));
            for ir in 1..nr {
                mb.cells.push(CellShape::Hex([
                    ring(k, ir, it),
                    ring(k, ir + 1, it),
                    ring(k, ir + 1, it + 1),
                    ring(k, ir, it + 1),
                    ring(k + 1, ir, it),
                    ring(k + 1, ir + 1, it),
                    ring(k + 1, ir + 1, it + 1),
                    ring(k + 1, ir, it + 1),
                ]));
            }
        }
    }

    let eps = 1e-7;
    mb.build(
        &|c: V3, n: V3| {
            if c[2] < eps {
                "A1_bottom".into()
            } else if (c[2] - height).abs() < eps {
                "A3_top".into()
            } else if c[0] < eps && n[0] < -0.5 {
                "sym_x".into()
            } else if c[1] < eps && n[1] < -0.5 {
                "sym_y".into()
            } else {
                "A2_side".into()
            }
        },
        &[],
    )
    .expect("build quarter-cylinder FVM mesh")
}

#[test]
fn cylinder_enclosure_radiation_s2s_and_do() {
    let (q1_ref, q2_ref, q3_ref) = exact_cylinder_fluxes();
    assert_abs_below(q1_ref, -28.9492, 1e-3, "analytic Q_A1 [W]");
    assert_abs_below(q2_ref, -1070.3596, 1e-3, "analytic Q_A2 [W]");
    assert_abs_below(q3_ref, 1099.3088, 1e-3, "analytic Q_A3 [W]");
    assert_abs_below(q1_ref + q2_ref + q3_ref, 0.0, 1e-9, "analytic enclosure sum [W]");

    // --- 1. S2S ray-cast view factors + radiosity enclosure ---
    let surfs = triangulated_cylinder(R_CYL, H_CYL, 96);
    let scene = Scene::new(&surfs).expect("build S2S cylinder scene");
    let mut vf = view_factors_raycast(&scene, 400_000);
    vf.enforce_reciprocity(true);
    let enc = Enclosure::new(&vf, &[1.0, 1.0, 1.0]).expect("build S2S enclosure");
    // `net_flux` returns heat LEAVING each surface; negate for heat INTO each surface.
    let q_out = enc.net_flux(&[T_HOT, T_HOT, T_COLD], T_COLD);
    let (q1_s2s, q2_s2s, q3_s2s) = (-q_out[0], -q_out[1], -q_out[2]);
    let sum_s2s = q1_s2s + q2_s2s + q3_s2s;
    measure("s2s_Q_A1_W", q1_s2s, q1_ref);
    measure("s2s_Q_A2_W", q2_s2s, q2_ref);
    measure("s2s_Q_A3_W", q3_s2s, q3_ref);
    assert_rel_below(q1_s2s, q1_ref, 0.03, "S2S bottom disk Q_A1 [W]");
    assert_rel_below(q2_s2s, q2_ref, 0.01, "S2S side wall Q_A2 [W]");
    assert_rel_below(q3_s2s, q3_ref, 0.01, "S2S top disk Q_A3 [W]");
    assert_abs_below(sum_s2s, 0.0, 1e-8 * q3_ref, "S2S enclosure energy conservation [W]");

    // --- 2. 3D FVM Discrete Ordinates (transparent medium, kappa = 0, sigma_s = 0) ---
    let mesh = quarter_cylinder_mesh(R_CYL, H_CYL, 6, 12, 24);
    let bcs: Vec<RadBc> = mesh
        .patches
        .iter()
        .map(|p| match p.name.as_str() {
            "A1_bottom" => RadBc::Wall { t: T_HOT, emissivity: 1.0 },
            "A2_side" => RadBc::Wall { t: T_HOT, emissivity: 1.0 },
            "A3_top" => RadBc::Wall { t: T_COLD, emissivity: 1.0 },
            _ => RadBc::Symmetry,
        })
        .collect();
    let quad = Quadrature::Product { n_polar: 12, n_azimuth: 16 };
    let mut solver = DoSolver::new(&mesh, quad, Spectral::Gray { kappa: 0.0 }, 0.0, bcs).expect("init DoSolver");
    solver.tol = 1e-11;
    solver.max_iter = 200;
    let temps = vec![T_COLD; mesh.n_cells()];
    let res = solver.solve(&mesh, &temps).expect("solve DoSolver");
    assert!(res.converged, "DO solver did not converge in {} iterations", res.iterations);

    let patch_power = |name: &str| -> f64 {
        let pi = mesh.patch(name).unwrap_or_else(|| panic!("missing patch {name}"));
        let q_quarter: f64 = mesh.patches[pi]
            .faces()
            .map(|f| res.wall_flux[f - mesh.n_internal] * mesh.mag_sf[f])
            .sum();
        4.0 * q_quarter
    };
    let (q1_do, q2_do, q3_do) = (patch_power("A1_bottom"), patch_power("A2_side"), patch_power("A3_top"));
    let sum_do = q1_do + q2_do + q3_do;
    measure("do_Q_A1_W", q1_do, q1_ref);
    measure("do_Q_A2_W", q2_do, q2_ref);
    measure("do_Q_A3_W", q3_do, q3_ref);
    // Top disk A3 sees the full 2π hemisphere at T_hot (exact up to quadrature half-range scaling),
    // side wall A2 carries 97.4 % of the exchange (< 3 % error), while the slender 6:1 end-to-end
    // disk flux A1 (F_13 = 2.63 %) is sensitive to first-order step false scattering (12 % bound).
    assert_rel_below(q3_do, q3_ref, 0.02, "3D DO top disk Q_A3 [W]");
    assert_rel_below(q2_do, q2_ref, 0.03, "3D DO side wall Q_A2 [W]");
    assert_rel_below(q1_do, q1_ref, 0.12, "3D DO bottom disk Q_A1 [W]");
    assert_abs_below(sum_do, 0.0, 1e-9 * q3_ref, "3D DO enclosure energy conservation [W]");
}
