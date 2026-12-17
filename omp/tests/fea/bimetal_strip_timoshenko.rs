//! Timoshenko (1925) bimetallic thermostat strip bending under uniform temperature rise.
//!
//! Reference: Timoshenko, S., "Analysis of Bi-Metal Thermostats", *Journal of the Optical Society
//! of America*, Vol. 11, No. 3, pp. 233–255, September 1925.
//!
//! For two bonded layers of equal thickness $h_1 = h_2 = h/2$ and equal elastic modulus
//! $E_1 = E_2 = E$ with thermal expansion difference $\Delta\alpha = \alpha_2 - \alpha_1$ under a
//! uniform temperature rise $\Delta T$, the exact Timoshenko curvature is:
//! $$\kappa = \frac{6\,\Delta\alpha\,\Delta T\,(1 + m)^2}{h\left[3(1 + m)^2 + (1 + mn)\left(m^2 + \frac{1}{mn}\right)\right]}
//!   \xrightarrow{m = 1,\,n = 1} \frac{3}{2}\,\frac{\Delta\alpha\,\Delta T}{h}.$$
//!
//! Benchmark parameters:
//! - Cantilever length $L = 0.1\,\text{m}$, total thickness $h = 2\,\text{mm}$ ($h_1 = h_2 = 1\,\text{mm}$).
//! - Equal modulus $E = 200\,\text{GPa}$, $\nu = 0.3$ (plane stress strip, width $b = 1\,\text{mm}$).
//! - $\alpha_1 = 6 \times 10^{-6}\,\text{K}^{-1}$, $\alpha_2 = 18 \times 10^{-6}\,\text{K}^{-1}$
//!   ($\Delta\alpha = 12 \times 10^{-6}\,\text{K}^{-1}$), $\Delta T = 100\,\text{K}$.
//! - Exact curvature: $\kappa = 1.5 \times 12 \times 10^{-6} \times 100 / 0.002 = 0.9\,\text{m}^{-1}$.
//! - Exact linearized tip deflection: $\delta = \kappa L^2 / 2 = 4.5\,\text{mm}$ (small-rotation
//!   regime $\kappa L = 0.09 \ll 1$; exact circular arc $(1 - \cos(\kappa L))/\kappa = 4.4970\,\text{mm}$,
//!   differing by 0.07 %).
//!
//! Verified with `omp::pde::solid::Solid2d` quadratic `Q8` plane-stress elements across two mesh
//! levels (20×2 and 40×4 elements, with conforming shared nodes along the interface and per-layer
//! consistent thermal load vectors from `Solid2d::thermal_load`), checking both tip deflection
//! and mid-span curvature within 2 % (expected < 0.3 % on Q8).
//!
//! A companion `#[ignore]` test documents that Chrono multiphysics thermo-elastic `fe_solid`
//! parts currently support only a single uniform $\alpha$ per part and `node_face_tie` does not
//! support multiphysics field nodes (`ChNodeFEAfieldXYZ`).

use crate::common::*;
use omp::pde::solid::mat::{PlaneKind, iso_plane};
use omp::pde::solid::mesh2d::{ElemKind, Mesh2d, uniform};
use omp::pde::solid::solid2d::{Solid2d, fix_nodes, solve_dirichlet};

const L: f64 = 0.1;
const H: f64 = 0.002;
const E_MOD: f64 = 200.0e9;
const NU: f64 = 0.3;
const ALPHA_BOT: f64 = 18.0e-6;
const ALPHA_TOP: f64 = 6.0e-6;
const DELTA_T: f64 = 100.0;

/// Builds a two-layer conforming `Q8` plane-stress mesh (`nx` along length, `ny_layer` per layer
/// through thickness), assembles each layer's consistent thermal load via `Solid2d::thermal_load`,
/// clamps the root at `x = 0` (`u_x = 0` on root, `u_y = 0` at the interface root node so free
/// through-thickness Poisson/thermal expansion at `x = 0` is unrestrained), and returns
/// `(tip_deflection, mid_span_curvature)`.
fn run_bimetal_q8(nx: usize, ny_layer: usize) -> (f64, f64) {
    let xs = uniform(0.0, L, nx);
    let ys_bot = uniform(0.0, 0.5 * H, ny_layer);
    let ys_top = uniform(0.5 * H, H, ny_layer);

    let m_bot = Mesh2d::tensor(&xs, &ys_bot, ElemKind::Q8);
    let m_top = Mesh2d::tensor(&xs, &ys_top, ElemKind::Q8);
    let d_mat = iso_plane(E_MOD, NU, PlaneKind::Stress);
    let thickness = 0.001;

    let s_bot = Solid2d::new(m_bot.clone(), vec![d_mat], thickness);
    let s_top = Solid2d::new(m_top.clone(), vec![d_mat], thickness);
    let f_bot = s_bot.thermal_load([ALPHA_BOT * DELTA_T, ALPHA_BOT * DELTA_T, 0.0]);
    let f_top = s_top.thermal_load([ALPHA_TOP * DELTA_T, ALPHA_TOP * DELTA_T, 0.0]);

    let mut mesh = m_bot;
    let top_off = mesh.append(&m_top);
    let map = mesh.merge_coincident(1e-12);

    let solid = Solid2d::new(mesh, vec![d_mat], thickness);
    let k = solid.stiffness();
    let mut f = vec![0.0_f64; solid.ndof()];
    for i in 0..s_bot.mesh.n_nodes() {
        let ni = map[i];
        f[2 * ni] += f_bot[2 * i];
        f[2 * ni + 1] += f_bot[2 * i + 1];
    }
    for i in 0..s_top.mesh.n_nodes() {
        let ni = map[top_off + i];
        f[2 * ni] += f_top[2 * i];
        f[2 * ni + 1] += f_top[2 * i + 1];
    }

    // Clamp axial motion on x = 0 and pin vertical motion at the interface root (0, h/2)
    // to eliminate rigid-body modes without inducing artificial root shear from through-thickness
    // thermal expansion.
    let root_nodes: Vec<usize> =
        solid.mesh.nodes.iter().enumerate().filter(|(_, p)| p[0].abs() < 1e-12).map(|(idx, _)| idx).collect();
    let mut fixed = fix_nodes(&root_nodes, Some(0), 0.0);
    let root_mid = solid
        .mesh
        .nodes
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a[0].hypot(a[1] - 0.5 * H).total_cmp(&b[0].hypot(b[1] - 0.5 * H)))
        .map(|(idx, _)| idx)
        .expect("root mid node");
    fixed.push((2 * root_mid + 1, 0.0));

    let u = solve_dirichlet(solid.ndof(), &k, &f, &fixed, true).expect("bimetal linear solve");

    let nearest = |tx: f64, ty: f64| -> usize {
        solid
            .mesh
            .nodes
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| (a[0] - tx).hypot(a[1] - ty).total_cmp(&(b[0] - tx).hypot(b[1] - ty)))
            .map(|(idx, _)| idx)
            .unwrap()
    };
    let tip_mid = nearest(L, 0.5 * H);
    let mid_span = nearest(0.5 * L, 0.5 * H);
    let w_tip = u[2 * tip_mid + 1];
    let w_mid = u[2 * mid_span + 1];
    let x_mid = solid.mesh.nodes[mid_span][0];
    let kappa_mid = 2.0 * w_mid / (x_mid * x_mid);
    (w_tip, kappa_mid)
}

#[test]
fn bimetal_strip_timoshenko_q8() {
    let delta_alpha = (ALPHA_BOT - ALPHA_TOP).abs();
    let kappa_exact = 1.5 * delta_alpha * DELTA_T / H; // 0.9 m^-1
    let delta_exact = 0.5 * kappa_exact * L * L; // 4.5e-3 m
    assert!((kappa_exact - 0.9).abs() < 1e-12);
    assert!((delta_exact - 4.5e-3).abs() < 1e-12);

    let (w_c, k_c) = run_bimetal_q8(20, 1);
    let (w_f, k_f) = run_bimetal_q8(40, 2);
    let ew_c = rel(w_c, delta_exact);
    let ew_f = rel(w_f, delta_exact);
    let ek_f = rel(k_f, kappa_exact);

    println!(
        "Timoshenko bimetal Q8: coarse tip = {:.4} mm ({:.3}%), fine tip = {:.4} mm ({:.3}%) vs {:.4} mm; \
         kappa = {:.4} m^-1 ({:.3}%) vs {:.4} m^-1",
        w_c * 1e3,
        ew_c * 100.0,
        w_f * 1e3,
        ew_f * 100.0,
        delta_exact * 1e3,
        k_f,
        ek_f * 100.0,
        kappa_exact
    );

    // 2 % tolerance: accounts for small end-effect Saint-Venant boundary layers at x = 0 and x = L
    // (length ~ h = 2 mm, 2 % of span) where plane-section beam theory differs slightly from 2D elasticity.
    assert!(ew_c < 0.02, "coarse Q8 tip deflection {w_c:.6e} vs {delta_exact:.6e}");
    assert!(ew_f < 0.02, "fine Q8 tip deflection {w_f:.6e} vs {delta_exact:.6e}");
    assert!(ek_f < 0.02, "fine Q8 curvature {k_f:.4} vs {kappa_exact:.4} (coarse {k_c:.4})");
}

#[test]
#[ignore = "blocked: Chrono multiphysics thermo-elastic fe_solid parts support only one uniform alpha per part and node_face_tie does not support multiphysics field nodes (ChNodeFEAfieldXYZ)"]
fn bimetal_strip_timoshenko_chrono_thermo_elastic_solid() {
    let delta_exact = 0.5 * (1.5 * (ALPHA_BOT - ALPHA_TOP) * DELTA_T / H) * L * L;
    assert!((delta_exact - 4.5e-3).abs() < 1e-12);
    unimplemented!(
        "requires multi-region thermal expansion alpha on thermo-elastic fe_solid or multiphysics node-to-face tie"
    );
}
