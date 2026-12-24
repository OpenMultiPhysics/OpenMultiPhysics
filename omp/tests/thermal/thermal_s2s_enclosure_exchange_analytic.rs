//! Gray-diffuse enclosure network against classical closed forms (Incropera §13.3, Howell):
//! * two parallel plates (`F_12 = 1`): `q = σ(T_1⁴ − T_2⁴)/(1/ε_1 + 1/ε_2 − 1)`;
//! * concentric spheres / long cylinders (`A_1 < A_2`, `F_12 = 1`, `F_21 = A_1/A_2`):
//!   `Q = σA_1(T_1⁴ − T_2⁴)/(1/ε_1 + (A_1/A_2)(1/ε_2 − 1))`;
//! * two surfaces connected by a reradiating (adiabatic) third surface: the series-parallel radiosity network
//!   `Q = (E_b1 − E_b2) / [(1−ε_1)/(ε_1A_1) + (1−ε_2)/(ε_2A_2) + 1/(A_1F_12 + 1/(1/(A_1F_13) + 1/(A_2F_23)))]`, and the
//!   reradiator's temperature from `J_3 = E_b3` with the node balance at `J_3`;
//! * a cube with six different temperatures: the exchange-area network `Q_i = Σ K_ij σ(T_i⁴ − T_j⁴)` equals the
//!   classical radiosity solve and conserves energy `ΣQ_i = 0`.
//! The formulas hold exactly for the radiosity equations, so the tolerances are those of the Newton iteration and
//! of the dense solves (1e-9 relative).

use crate::common::assert_abs_below;
use omp::radiation::*;
use omp::thermal_net::SIGMA;

fn vf(area: Vec<f64>, f: Vec<f64>) -> ViewFactors {
    let n = area.len();
    ViewFactors { n, area, f, f_env: vec![0.0; n], rays: 0 }
}

fn close(a: f64, b: f64, tol: f64, what: &str) {
    assert!((a - b).abs() <= tol * b.abs().max(1e-300), "{what}: {a} vs {b}");
}

#[test]
fn s2s_enclosure_matches_classical_exchange_formulas() {
    // two parallel plates
    let enc = Enclosure::new(&vf(vec![2.0, 2.0], vec![0.0, 1.0, 1.0, 0.0]), &[0.8, 0.5]).unwrap();
    let fixed = [Some(400.0), Some(300.0)];
    let (_, q, _) = enc.solve_nodal(&[400.0, 300.0], &[0.0; 2], 0.0, &[0.0; 2], &fixed, 293.15).unwrap();
    let exact = 2.0 * SIGMA * (400f64.powi(4) - 300f64.powi(4)) / (1.0 / 0.8 + 1.0 / 0.5 - 1.0);
    close(q[0], exact, 1e-9, "parallel plates Q1");
    close(q[1], -exact, 1e-9, "parallel plates Q2");
    assert!(enc.k_env.iter().all(|k| *k == 0.0), "a closed enclosure has no environment exchange");

    // concentric spheres: A1 = 1 inside A2 = 4
    let enc = Enclosure::new(&vf(vec![1.0, 4.0], vec![0.0, 1.0, 0.25, 0.75]), &[0.6, 0.3]).unwrap();
    let fixed = [Some(500.0), Some(300.0)];
    let (_, q, _) = enc.solve_nodal(&[500.0, 300.0], &[0.0; 2], 0.0, &[0.0; 2], &fixed, 293.15).unwrap();
    let exact = SIGMA * 1.0 * (500f64.powi(4) - 300f64.powi(4)) / (1.0 / 0.6 + 0.25 * (1.0 / 0.3 - 1.0));
    close(q[0], exact, 1e-9, "concentric spheres Q1");
    close(q[1], -exact, 1e-9, "concentric spheres Q2");

    // three surfaces, surface 3 reradiating; A = [1, 1, 2], F12 = 0.2, F13 = 0.8, F21 = 0.2, F23 = 0.8, F31 = F32 = 0.4, F33 = 0.2
    let area = vec![1.0, 1.0, 2.0];
    let f = vec![0.0, 0.2, 0.8, 0.2, 0.0, 0.8, 0.4, 0.4, 0.2];
    let (e1, e2, e3) = (0.7, 0.4, 0.9);
    let enc = Enclosure::new(&vf(area.clone(), f), &[e1, e2, e3]).unwrap();
    let (t1, t2) = (800.0, 350.0);
    let (t, q, _) =
        enc.solve_nodal(&[t1, t2, 500.0], &[0.0; 3], 0.0, &[0.0; 3], &[Some(t1), Some(t2), None], 293.15).unwrap();
    let (eb1, eb2) = (SIGMA * t1.powi(4), SIGMA * t2.powi(4));
    let r13 = 1.0 / (area[0] * 0.8);
    let r23 = 1.0 / (area[1] * 0.8);
    let r12 = 1.0 / (area[0] * 0.2);
    let r_mid = 1.0 / (1.0 / r12 + 1.0 / (r13 + r23));
    let r_tot = (1.0 - e1) / (e1 * area[0]) + r_mid + (1.0 - e2) / (e2 * area[1]);
    let q_exact = (eb1 - eb2) / r_tot;
    close(q[0], q_exact, 1e-9, "reradiating enclosure Q1");
    close(q[1], -q_exact, 1e-9, "reradiating enclosure Q2");
    assert_abs_below(q[2], 0.0, 1e-9 * q_exact, "the reradiating surface exchanges no net heat");
    let j1 = eb1 - q_exact * (1.0 - e1) / (e1 * area[0]);
    let j2 = eb2 + q_exact * (1.0 - e2) / (e2 * area[1]);
    let j3 = (j1 / r13 + j2 / r23) / (1.0 / r13 + 1.0 / r23);
    close(t[2], (j3 / SIGMA).powf(0.25), 1e-9, "reradiating surface temperature");

    // cube at six temperatures: network = radiosity, energy conserved
    let exact = box_view_factors([1.0, 1.0, 1.0]);
    let enc = Enclosure::new(&exact, &[0.9, 0.6, 0.8, 0.3, 0.5, 0.7]).unwrap();
    assert!(enc.asymmetry < 1e-9, "exchange-area asymmetry {}", enc.asymmetry);
    let temps = [500.0, 400.0, 350.0, 300.0, 450.0, 320.0];
    let qn = enc.net_flux(&temps, 293.15);
    let (_, qr) = enc.radiosity(&temps, 293.15).unwrap();
    let scale = qr.iter().fold(0.0f64, |a, b| a.max(b.abs()));
    for i in 0..6 {
        assert_abs_below(qn[i], qr[i], 1e-9 * scale, &format!("face {i}: network vs radiosity"));
    }
    assert_abs_below(qn.iter().sum::<f64>(), 0.0, 1e-9 * scale, "energy balance");
}
