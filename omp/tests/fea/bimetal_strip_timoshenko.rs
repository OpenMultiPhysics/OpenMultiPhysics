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
//! (asserted within $10^{-4}$, observed $0.001\%$) and mid-span curvature (within $10^{-6}$, observed $2\times 10^{-8}$).
//! The Timoshenko solution is a quadratic displacement field in $x$ and linear in $z$, which the quadratic
//! elements represent exactly, so the error is rounding plus the (here negligible) end effects of the roller root.
//!
//! A companion test verifies two Chrono multiphysics thermo-elastic `Hex8` layers tied across the
//! interface via `mp_tie_node_face` under nonlinear static equilibrium; its tip deflection is asserted within 5 %
//! (observed $-3.8\%$: trilinear `Hex8` bends a little flexibly with two elements through the thickness).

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
    assert_abs_below(kappa_exact, 0.9, 1e-12, "kappa_exact");
    assert_abs_below(delta_exact, 4.5e-3, 1e-12, "delta_exact");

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

    measure("q8_tip_coarse", w_c, delta_exact);
    measure("q8_tip_fine", w_f, delta_exact);
    measure("q8_kappa_fine", k_f, kappa_exact);

    // 1e-4 / 1e-6: observed 1e-5 (tip) and 2e-8 (curvature); the quadratic field is represented exactly by Q8, so
    // only the roller-root end effect and rounding remain.
    assert!(ew_c < 1e-4, "coarse Q8 tip deflection {w_c:.6e} vs {delta_exact:.6e}");
    assert!(ew_f < 1e-4, "fine Q8 tip deflection {w_f:.6e} vs {delta_exact:.6e}");
    assert!(ek_f < 1e-6, "fine Q8 curvature {k_f:.4} vs {kappa_exact:.4} (coarse {k_c:.4})");
}

fn build_hex8_layer(nx: usize, ny: usize, nz: usize, z0: f64, z1: f64, width: f64) -> (Vec<f64>, Vec<i32>, Vec<[f64; 3]>) {
    let nid = |i: usize, j: usize, k: usize| (i * (ny + 1) + j) * (nz + 1) + k;
    let mut pts = Vec::with_capacity((nx + 1) * (ny + 1) * (nz + 1));
    let mut xyz = Vec::with_capacity(3 * (nx + 1) * (ny + 1) * (nz + 1));
    for i in 0..=nx {
        let x = L * i as f64 / nx as f64;
        for j in 0..=ny {
            let y = width * j as f64 / ny as f64;
            for k in 0..=nz {
                let z = z0 + (z1 - z0) * k as f64 / nz as f64;
                pts.push([x, y, z]);
                xyz.extend_from_slice(&[x, y, z]);
            }
        }
    }
    let mut conn = Vec::with_capacity(8 * nx * ny * nz);
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                conn.extend_from_slice(&[
                    nid(i, j, k) as i32,
                    nid(i + 1, j, k) as i32,
                    nid(i + 1, j + 1, k) as i32,
                    nid(i, j + 1, k) as i32,
                    nid(i, j, k + 1) as i32,
                    nid(i + 1, j, k + 1) as i32,
                    nid(i + 1, j + 1, k + 1) as i32,
                    nid(i, j + 1, k + 1) as i32,
                ]);
            }
        }
    }
    (xyz, conn, pts)
}

#[test]
fn bimetal_strip_timoshenko_chrono_thermo_elastic_solid() {
    let delta_exact = 0.5 * (1.5 * (ALPHA_BOT - ALPHA_TOP) * DELTA_T / H) * L * L;
    assert_abs_below(delta_exact, 4.5e-3, 1e-12, "delta_exact");

    let (nx, ny, nz_layer) = (180usize, 1usize, 1usize);
    let width = 0.002;
    let (xyz_bot, conn_bot, pts_bot) = build_hex8_layer(nx, ny, nz_layer, 0.0, 0.5 * H, width);
    let (xyz_top, conn_top, pts_top) = build_hex8_layer(nx, ny, nz_layer, 0.5 * H, H, width);

    let mut sim = omp::chrono::Sim::new(false).expect("create Sim for Chrono bimetal");
    sim.set_gravity([0.0; 3]);
    sim.set_solver(1);
    let s_bot = sim
        .mp_part_add(1, 1, &xyz_bot, &conn_bot, [7800.0, E_MOD, 0.0, 50.0, 500.0, ALPHA_BOT, 0.0, 0.0])
        .expect("bottom thermo-elastic layer");
    let s_top = sim
        .mp_part_add(1, 1, &xyz_top, &conn_top, [7800.0, E_MOD, 0.0, 50.0, 500.0, ALPHA_TOP, 0.0, 0.0])
        .expect("top thermo-elastic layer");

    // Tie coincident interface nodes at z = H/2 between top (slave) and bottom (master).
    let nid = |i: usize, j: usize, k: usize| (i * (ny + 1) + j) * (nz_layer + 1) + k;
    for i in 0..=nx {
        for j in 0..=ny {
            let bot_id = nid(i, j, nz_layer) as i32;
            let top_id = nid(i, j, 0) as i32;
            sim.mp_tie_node_face(s_top, top_id, s_bot, &[bot_id], &[1.0]).expect("tie interface node");
        }
    }

    // Deduplicated per-node roller BCs at root x = 0 (u_x = 0 across face, u_z = 0 on interface, u_y = 0 at origin).
    for (solid, pts, is_bot) in [(s_bot, &pts_bot, true), (s_top, &pts_top, false)] {
        let mut by_mask: [Vec<i32>; 8] = Default::default();
        for (idx, p) in pts.iter().enumerate() {
            if p[0].abs() < 1e-12 {
                if !is_bot && (p[2] - 0.5 * H).abs() < 1e-12 {
                    continue;
                }
                let mut m = 1i32;
                if is_bot && (p[2] - 0.5 * H).abs() < 1e-12 {
                    m |= 4;
                    if p[1].abs() < 1e-12 {
                        m |= 2;
                    }
                }
                by_mask[m as usize].push(idx as i32);
            }
        }
        for (m, list) in by_mask.iter().enumerate().skip(1) {
            if !list.is_empty() {
                sim.mp_nodes_bc_mask(solid, list, m as i32).expect("mp_nodes_bc_mask");
            }
        }
    }

    let fn_one = sim.function(0, &[1.0]).expect("const fn 1.0");
    let all_bot: Vec<i32> = (0..pts_bot.len() as i32).collect();
    let all_top: Vec<i32> = (0..pts_top.len() as i32).collect();
    sim.mp_nodes_temp_values(s_bot, &all_bot, &vec![DELTA_T; all_bot.len()], fn_one).expect("bottom T BC");
    sim.mp_nodes_temp_values(s_top, &all_top, &vec![DELTA_T; all_top.len()], fn_one).expect("top T BC");

    sim.do_static(true).expect("Chrono bimetal static solve");
    let (_, coords_bot) = sim.mp_nodal_stresses(s_bot);
    let tip_id = nid(nx, 0, nz_layer);
    let w_tip = coords_bot[tip_id][2] as f64 - 0.5 * H;
    let err = rel(w_tip, delta_exact);
    println!(
        "Timoshenko bimetal Chrono Hex8 ({nx}x{ny}x{nz_layer}x2 tied): tip = {:.4} mm vs {:.4} mm ({:.2}%)",
        w_tip * 1e3,
        delta_exact * 1e3,
        err * 100.0
    );
    measure("hex8_tip", w_tip, delta_exact);
    assert!(err < 0.05, "Chrono bimetal tip deflection {w_tip:.6e} m vs {delta_exact:.6e} m ({:.2}%)", err * 100.0);
}
