//! Joule heating of a series bar with piecewise-constant cross-section, solved with the `omp::pde` scalar assembly
//! (P2 Lagrange, a thin strip mesh standing for the 1D path), against the closed-form piecewise-parabolic solution.
//!
//! Problem (the electro-thermal path of a polysilicon folded-beam actuator, unfolded): a hot arm 255 x 40 um, a flexure
//! 90 x 75 um and a cold arm 1900 x 330 um, thickness 20 um, resistivity rho = 4.2e-4 ohm m, conductivity k = 148 W/(m K),
//! 15 V across the three in series, both ends held at 300 K. The loop current is I = V / sum(rho L_i / A_i) (resistances
//! 133.9, 25.2 and 120.9 ohm: I = 53.6 mA), the source per length is f_i = I^2 rho / A_i and the conduction conductance
//! k A_i, so
//!   -(k A_i T')' = f_i   in each segment, T and the heat flow Q = -k A T' continuous at the junctions, T(0) = T(L) = 300 K.
//! With Q'(x) = f_i, Q_i(x) = Q_i + f_i x, T' = -Q/(k A_i) and the closure sum_i dT_i = 0 over the path, the heat flow
//! at the start is Q_0 = -sum_i (F_i L_i + f_i L_i^2 / 2) / A_i / sum_i (L_i / A_i) with F_i = sum_{j<i} f_j L_j.
//! The mean temperature rise of segment i is T_i - (Q_i L_i / 2 + f_i L_i^2 / 6) / (k A_i) with
//! T_{i+1} = T_i - (Q_i L_i + f_i L_i^2 / 2) / (k A_i).
//! Tolerance 6e-6 (relative, on the mean rise of the hot and the cold arm; observed 2.9e-6 and 2.5e-6): the mesh has 5 um cells so that both junctions
//! (255 um and 345 um) fall on cell edges; the exact solution is then piecewise quadratic, i.e. in the P2 space, and the
//! Galerkin solution equals it up to the linear solver and the point-sampling of the mean (the observed remainder).

use crate::common::*;
use omp::pde::assembly::{assemble_scalar, point_value};
use omp::pde::mesh::SimplexMesh;
use omp::pde::space::{Space, SpaceKind};
use omp::pde::weakform::{At, Bc, Coef, ScalarPde};

#[test]
fn joule_heated_series_bar_matches_piecewise_parabolic_solution() {
    let (v, rho, k, thick, t_a) = (15.0_f64, 4.2e-4_f64, 148.0_f64, 20e-6_f64, 300.0_f64);
    // (length, width) of hot arm, flexure, cold arm [m]
    let seg = [(255e-6_f64, 40e-6_f64), (90e-6, 75e-6), (1900e-6, 330e-6)];
    let area: Vec<f64> = seg.iter().map(|s| s.1 * thick).collect();
    let len: Vec<f64> = seg.iter().map(|s| s.0).collect();
    let r_tot: f64 = (0..3).map(|i| rho * len[i] / area[i]).sum();
    let i_loop = v / r_tot;
    let f: Vec<f64> = (0..3).map(|i| i_loop * i_loop * rho / area[i]).collect();

    // closed form
    let mut big_f = [0.0_f64; 3];
    for i in 1..3 {
        big_f[i] = big_f[i - 1] + f[i - 1] * len[i - 1];
    }
    let num: f64 = (0..3).map(|i| (big_f[i] * len[i] + f[i] * len[i] * len[i] / 2.0) / area[i]).sum();
    let den: f64 = (0..3).map(|i| len[i] / area[i]).sum();
    let q0 = -num / den;
    let mut mean_rise = [0.0_f64; 3];
    let mut t_i = 0.0_f64;
    for i in 0..3 {
        let q_i = q0 + big_f[i];
        mean_rise[i] = t_i - (q_i * len[i] / 2.0 + f[i] * len[i] * len[i] / 6.0) / (k * area[i]);
        t_i -= (q_i * len[i] + f[i] * len[i] * len[i] / 2.0) / (k * area[i]);
    }
    assert!(t_i.abs() < 1e-9, "closed form must close the path: T(L) - T(0) = {t_i}");

    // omp::pde solution on a strip with 5 um cells (449 cells over 2245 um)
    let l_tot: f64 = len.iter().sum();
    let mesh = SimplexMesh::rectangle(0.0, 0.0, l_tot, 1.0e-6, 449, 1).expect("strip mesh");
    let space = Space::new(&mesh, SpaceKind::P2);
    let (l0, l1) = (len[0], len[0] + len[1]);
    let (a0, a1, a2) = (area[0], area[1], area[2]);
    let area_of = move |x: f64| if x < l0 { a0 } else if x < l1 { a1 } else { a2 };
    let pde = ScalarPde::<f64>::poisson(
        Coef::field(move |at: &At| k * area_of(at.x[0])),
        Coef::field(move |at: &At| i_loop * i_loop * rho / area_of(at.x[0])),
    )
    .with_bc(0, Bc::Dirichlet(Coef::constant(t_a)))
    .with_bc(1, Bc::Dirichlet(Coef::constant(t_a)));
    let sys = assemble_scalar(&mesh, &space, &pde, 0.0, false).expect("assemble");
    let sol = sys.solve().expect("solve");
    let mean_dt = |x0: f64, x1: f64| -> f64 {
        // midpoint rule with 200 samples; the solution is quadratic in each segment, so the error is O(h^2) of a smooth
        // quadratic: 1e-5 of the rise at most
        let ns = 200;
        (0..ns)
            .map(|j| {
                let x = x0 + (j as f64 + 0.5) * (x1 - x0) / ns as f64;
                point_value(&mesh, &space, &sol, [x, 0.5e-6, 0.0]).unwrap() - t_a
            })
            .sum::<f64>()
            / ns as f64
    };
    let hot = mean_dt(0.0, len[0]);
    let cold = mean_dt(len[0] + len[1], l_tot);
    measure("hot_arm_mean_rise_k", hot, mean_rise[0]);
    measure("cold_arm_mean_rise_k", cold, mean_rise[2]);
    // Observed 2.9e-6 (hot arm) and 2.5e-6 (cold arm), limit 6e-6 (about twice).
    assert_rel_close(hot, mean_rise[0], 6e-6, "hot-arm mean temperature rise");
    assert_rel_close(cold, mean_rise[2], 6e-6, "cold-arm mean temperature rise");
    assert!(hot > cold && hot > 10.0, "hot arm must run hotter: hot {hot} K, cold {cold} K");
}
