//! Example 'life_igbt_power_cycling': 150 active power cycles of an IGBT module (500 W for 2 s,
//! 0 W for 2 s, 0.05 s linear ramps, total 600 s) through a two-stage RC thermal network:
//! junction (C_j = 2 J/K) -> R_jc = 0.12 K/W -> base plate (C_b = 400 J/K) -> R_ch = 0.05 K/W ->
//! coolant at 65 C (338.15 K).
//!
//! Reference: exact continuous analytical solution of the 2x2 linear RC ODE via closed-form
//! eigendecomposition of A with exact piecewise-linear forcing integrals over each 0.05 s segment
//! (sampled at out_dt = 0.1 s): peak junction temperature 410.953 K, largest swing 72.803 K,
//! 149 full cycles with mean swing 60.567 K and mean temperature 380.259 K (150 total cycles with
//! the initial heat-up and final cool-down half cycles).
//! Bond-wire fatigue: LESIT (Held et al., Proc. PEDS 1997, pp. 425-430):
//! N_f = 3.025e5 * dT^-5.039 * exp(E_a / (k_B * T_jm)), E_a = 9.89e-20 J -> D = 3.1435e-3.
//! Die-attach solder fatigue: SAC305 Norris-Landzberg (Pan et al., 2005: n = 2.65, m = 0.136,
//! E_a/k = 2185 K, N_ref = 3000 at dT_ref = 165 K, f_ref = 24 /day, T_max,ref = 398.15 K) ->
//! D = 1.6473e-3.
//! Backward Euler with dt = 0.05 s lags during steep ramps (tau_j = 0.24 s) but decays by
//! exp(-2/0.24) = 2.4e-4 before each reversal, so reversals match the exact ODE within 0.012 K
//! and integrated life damages agree within 0.1% (< 1e-3).

use crate::common::*;
use crate::{metric, run_life};
use omp::life::rainflow::rainflow;
use omp::life::thermal::{Lesit, NorrisLandzberg, SolderRef};

/// Exact continuous solution of the two-node RC thermal ODE sampled at out_dt = 0.1 s.
fn exact_two_node_junction_k() -> Vec<f64> {
    let (cj, rjc, cb, rch, t_cool) = (2.0_f64, 0.12_f64, 400.0_f64, 0.05_f64, 338.15_f64);
    let (p_on, n_cycles, dt) = (500.0_f64, 150usize, 0.05_f64);

    // dx/dt = A x + b P(t), x = [T_j - T_cool, T_b - T_cool]^T
    let a00 = -1.0 / (rjc * cj);
    let a01 = 1.0 / (rjc * cj);
    let a10 = 1.0 / (rjc * cb);
    let a11 = -(1.0 / rjc + 1.0 / rch) / cb;
    let b0 = 1.0 / cj;

    // Closed-form 2x2 real eigenvalues and eigenvectors V = [[a01, a01], [l1 - a00, l2 - a00]]
    let tr = a00 + a11;
    let det = a00 * a11 - a01 * a10;
    let disc = (tr * tr - 4.0 * det).sqrt();
    let l1 = 0.5 * (tr + disc);
    let l2 = 0.5 * (tr - disc);
    let (v00, v01, v10, v11) = (a01, a01, l1 - a00, l2 - a00);
    let vdet = v00 * v11 - v01 * v10;
    let (vi00, vi01, vi10, vi11) = (v11 / vdet, -v01 / vdet, -v10 / vdet, v00 / vdet);
    let bv0 = vi00 * b0;
    let bv1 = vi10 * b0;

    let e0 = (l1 * dt).exp();
    let e1 = (l2 * dt).exp();
    let i0_0 = (e0 - 1.0) / l1;
    let i0_1 = (e1 - 1.0) / l2;
    let i1_0 = (e0 - 1.0 - l1 * dt) / (l1 * l1);
    let i1_1 = (e1 - 1.0 - l2 * dt) / (l2 * l2);

    let mut x = [0.0_f64; 2];
    let mut tj = Vec::with_capacity(6001);
    tj.push(t_cool);
    for _ in 0..n_cycles {
        for j in 0..80 {
            let (p0, p1) = match j {
                0 => (0.0, p_on),
                1..=39 => (p_on, p_on),
                40 => (p_on, 0.0),
                _ => (0.0, 0.0),
            };
            let s = (p1 - p0) / dt;
            let xv0 = vi00 * x[0] + vi01 * x[1];
            let xv1 = vi10 * x[0] + vi11 * x[1];
            let y0 = e0 * xv0 + (p0 * i0_0 + s * i1_0) * bv0;
            let y1 = e1 * xv1 + (p0 * i0_1 + s * i1_1) * bv1;
            x = [v00 * y0 + v01 * y1, v10 * y0 + v11 * y1];
            if j % 2 == 1 {
                tj.push(t_cool + x[0]);
            }
        }
    }
    tj
}

#[test]
fn bond_wire_life_of_the_power_cycling_example() {
    let p = demo_id("life_igbt_power_cycling");
    let res = run_life(&p);

    // Independent analytical reference from the exact 2-node RC ODE + published LESIT / SAC305 equations
    let tj_exact = exact_two_node_junction_k();
    let rf_exact: Vec<_> = rainflow(&tj_exact, 2.0).into_iter().filter(|c| c.range > 2.0).collect();
    let exact_cycles: f64 = rf_exact.iter().map(|c| c.count).sum();
    let exact_max_swing = rf_exact.iter().map(|c| c.range).fold(0.0_f64, f64::max);
    let exact_full: Vec<_> = rf_exact.iter().filter(|c| c.count >= 1.0).collect();
    let exact_mean_swing = exact_full.iter().map(|c| c.range).sum::<f64>() / exact_full.len() as f64;
    let exact_mean_temp = exact_full.iter().map(|c| c.mean).sum::<f64>() / exact_full.len() as f64;
    // Held et al. (1997) LESIT: N_f = 3.025e5 * dT^-5.039 * exp(9.89e-20 / (1.380649e-23 * T_jm))
    let exact_lesit_damage: f64 = rf_exact
        .iter()
        .map(|c| c.count / (3.025e5 * c.range.powf(-5.039) * (9.89e-20 / (1.380649e-23 * c.mean)).exp()))
        .sum();
    // Pan et al. (2005) SAC305 Norris-Landzberg: n=2.65, m=0.136, Ea/k=2185 K
    let f_use_exact = exact_cycles / (600.0 / 86400.0);
    let exact_solder_damage: f64 = rf_exact
        .iter()
        .map(|c| {
            let tmax = c.mean + 0.5 * c.range;
            let nf = 3000.0
                * (165.0 / c.range).powf(2.65)
                * (f_use_exact / 24.0).powf(0.136)
                * (2185.0 * (1.0 / tmax - 1.0 / 398.15)).exp();
            c.count / nf
        })
        .sum();

    let cycles = metric(&res, "Bond-wire life", "cycles counted");
    assert!((cycles - exact_cycles).abs() <= 0.5, "cycles {cycles} vs exact {exact_cycles}");
    let swing = metric(&res, "Bond-wire life", "largest junction temperature swing");
    assert!(
        (swing - exact_max_swing).abs() < 0.05,
        "largest swing {swing:.4} K vs exact ODE {exact_max_swing:.4} K (limit 0.05 K)"
    );

    // Check junction channel units and consistency between monitor, library, and exact analytical ODE
    let tj = channel(&res, "Junction", "temperature");
    assert!(tj.iter().all(|t| *t > 300.0), "the junction temperature is in K");
    let rf_sim: Vec<_> = rainflow(&tj, 2.0).into_iter().filter(|c| c.range > 2.0).collect();

    let lesit = Lesit::default();
    let d_lib: f64 = rf_sim.iter().map(|c| c.count / lesit.cycles(c.range, c.mean)).sum();
    let dm = metric(&res, "Bond-wire life", "damage");
    assert!(rel(dm, d_lib) < 1e-5, "bond-wire monitor {dm:.6e} vs library {d_lib:.6e}");
    assert!(
        rel(dm, exact_lesit_damage) < 1e-3,
        "bond-wire damage {dm:.6e} vs exact ODE LESIT {exact_lesit_damage:.6e} (limit 0.1%)"
    );

    // Full cycles (excluding start-up and cool-down half cycles) vs exact analytical ODE
    let full: Vec<_> = rf_sim.iter().filter(|c| c.count >= 1.0).collect();
    let mean_swing = full.iter().map(|c| c.range).sum::<f64>() / full.len() as f64;
    let mean_temp = full.iter().map(|c| c.mean).sum::<f64>() / full.len() as f64;
    assert!(
        (mean_swing - exact_mean_swing).abs() < 0.05,
        "mean full-cycle swing {mean_swing:.4} K vs exact ODE {exact_mean_swing:.4} K (limit 0.05 K)"
    );
    assert!(
        (mean_temp - exact_mean_temp).abs() < 0.05,
        "mean full-cycle temperature {mean_temp:.4} K vs exact ODE {exact_mean_temp:.4} K (limit 0.05 K)"
    );

    // Life in hours of the repeated 600 s mission
    let life = metric(&res, "Bond-wire life", "life");
    assert!(rel(life * 3600.0, 600.0 / dm) < 1e-6, "life {life} h vs 600/(3600*dm) = {} h", 600.0 / (3600.0 * dm));

    // Die-attach solder (SAC305, Norris-Landzberg): monitor vs library and vs exact analytical ODE
    let sref = SolderRef { n_ref: 3000.0, dt_ref: 165.0, f_ref: 24.0, tmax_ref: 398.15 };
    let f_use_sim = rf_sim.iter().map(|c| c.count).sum::<f64>() / (600.0 / 86400.0);
    let ds_lib: f64 = rf_sim
        .iter()
        .map(|c| c.count / sref.cycles(&NorrisLandzberg::SAC, c.range, f_use_sim, c.mean + 0.5 * c.range))
        .sum();
    let ds = metric(&res, "Die-attach solder", "damage");
    assert!(rel(ds, ds_lib) < 1e-5, "solder monitor {ds:.6e} vs library {ds_lib:.6e}");
    assert!(
        rel(ds, exact_solder_damage) < 1e-3,
        "solder damage {ds:.6e} vs exact ODE SAC305 {exact_solder_damage:.6e} (limit 0.1%)"
    );
}
