//! Radiation between two painted FE surfaces through an S2S enclosure, in both directions of the heat flow.
//!
//! Example `th_fe_parallel_plates_radiation_cases`: two aluminium plates (0.5 m x 0.5 m x 50 mm, k = 200 W/(m K)) face each
//! other 0.5 mm apart (a / gap = 1000, F12 = 0.99801 from Hottel's closed form for aligned parallel rectangles, Howell
//! catalog C-11). The inner faces are the two surfaces of a gray-diffuse enclosure (emissivity 0.8 and 0.5, surroundings
//! 293.15 K), the outer faces are held by Fixed Temperatures: case 0 at 400 K / 300 K, case 1 at 300 K / 400 K.
//! Steady state (slowest diffusion time 12 s, run 200 s = 16 of them):
//! * radiosity: with the measured inner-face temperatures T1, T2 the exchange is the solution of the three-surface problem
//!   (plate 1, plate 2, black surroundings of area A_env = 2 A (1 - F12), view factors F_i,env = 1 - F12, F_env,i = 1/2),
//!   J_i = e_i E_bi + (1 - e_i) sum_j F_ij J_j, Q_i = A_i (J_i - sum_j F_ij J_j); the net loss of the plate faces is
//!   Q_1 = Q_12 + Q_1,env and Q_2 = -Q_12 + Q_2,env with the link heat flows of the enclosure. The infinite-plate value
//!   sigma (T1^4 - T2^4) / (1/e1 + 1/e2 - 1) is within 1 %, the leak to the surroundings explains the rest. Tolerance
//!   2e-3 of Q_12 (view factor and Newton tolerance, the same equations).
//! * energy across the interface: the heat conducted through plate 1, k A (T_held - T_1) / d with k A / d = 1000 W/K, is
//!   what its face radiates (Q_1); the heat conducted away through plate 2, k A (T_2 - T_held) / d, is what its face
//!   receives (-Q_2). 0.5 % of Q_12 (the FE profile is linear, so the conduction is exact; the rest is the staggered load).
//! * mirrored direction: case 1 reverses the exchange between the plates: Q_12 changes sign with equal magnitude (the
//!   gray exchange factor is symmetric in the two emissivities), 1e-3; the leaks differ, which the radiosity solve covers.
//! * step size: the steady exchange does not depend on the step (dt = 4 s and 1 s agree to 1e-4).

use crate::common::*;

const SIGMA: f64 = 5.670_374_419e-8;
const AREA: f64 = 0.25;
const KA_D: f64 = 200.0 * AREA / 0.05;

/// View factor of two aligned parallel rectangles a x b a distance c apart.
fn hottel(a: f64, b: f64, c: f64) -> f64 {
    let (x, y) = (a / c, b / c);
    2.0 / (std::f64::consts::PI * x * y)
        * (((1.0 + x * x) * (1.0 + y * y) / (1.0 + x * x + y * y)).sqrt().ln()
            + x * (1.0 + y * y).sqrt() * (x / (1.0 + y * y).sqrt()).atan()
            + y * (1.0 + x * x).sqrt() * (y / (1.0 + x * x).sqrt()).atan()
            - x * x.atan()
            - y * y.atan())
}

/// Net radiative heat loss [W] of plate 1, plate 2 and the surroundings for surface temperatures t1, t2 (K).
fn radiosity(t1: f64, t2: f64, t_env: f64, e1: f64, e2: f64, f: f64) -> [f64; 3] {
    let a_env = 2.0 * AREA * (1.0 - f);
    let area = [AREA, AREA, a_env];
    let eps = [e1, e2, 1.0];
    let fm = [[0.0, f, 1.0 - f], [f, 0.0, 1.0 - f], [0.5, 0.5, 0.0]];
    let eb = [t1, t2, t_env].map(|t| SIGMA * t.powi(4));
    // J_i - (1 - e_i) sum_j F_ij J_j = e_i E_bi
    let mut m = [[0.0f64; 4]; 3];
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] = if i == j { 1.0 } else { 0.0 } - (1.0 - eps[i]) * fm[i][j];
        }
        m[i][3] = eps[i] * eb[i];
    }
    for c in 0..3 {
        let piv = (c..3).max_by(|&p, &q| m[p][c].abs().partial_cmp(&m[q][c].abs()).unwrap()).unwrap();
        m.swap(c, piv);
        for r in c + 1..3 {
            let k = m[r][c] / m[c][c];
            for j in c..4 {
                m[r][j] -= k * m[c][j];
            }
        }
    }
    let mut jr = [0.0f64; 3];
    for i in (0..3).rev() {
        let s: f64 = (i + 1..3).map(|j| m[i][j] * jr[j]).sum();
        jr[i] = (m[i][3] - s) / m[i][i];
    }
    let mut q = [0.0f64; 3];
    for i in 0..3 {
        let g: f64 = (0..3).map(|j| fm[i][j] * jr[j]).sum();
        q[i] = area[i] * (jr[i] - g);
    }
    q
}

#[test]
fn thermal_fe_parallel_plates_radiation() {
    let f12 = hottel(0.5, 0.5, 0.0005);
    assert!((f12 - 0.99801).abs() < 2e-5, "view factor {f12}");
    let mut q12 = vec![];
    for (case, (held1, held2)) in [(0usize, (400.0f64, 300.0f64)), (1, (300.0, 400.0))] {
        let mut q12_dt = vec![];
        for dt in [4.0, 1.0] {
            let mut p = demo_id("th_fe_parallel_plates_radiation_cases");
            assert!(validation_errors(&p).is_empty(), "{:?}", validation_errors(&p));
            p.study.dt = dt;
            let r = run(&p, case);
            let label = format!("case {case}, dt = {dt} s");
            let (t1, t2) = (last(&r, "Plate1", "front temperature mean"), last(&r, "Plate2", "front temperature mean"));
            let (h1, h2) = (last(&r, "Plate1", "held temperature mean"), last(&r, "Plate2", "held temperature mean"));
            assert!((h1 - held1).abs() < 1e-6 && (h2 - held2).abs() < 1e-6, "{label}: held faces {h1} K, {h2} K");
            let flow = |c: &str| last(&r, c, "heat flow");
            let (q_12, q_1e, q_2e) =
                (flow("Plates [bottom-top]"), flow("Plates [bottom-env]"), flow("Plates [top-env]"));
            // radiosity solution at the measured face temperatures
            let q = radiosity(t1, t2, 293.15, 0.8, 0.5, f12);
            let (net1, net2) = (q_12 + q_1e, -q_12 + q_2e);
            assert!(
                (net1 - q[0]).abs() < 2e-3 * q_12.abs(),
                "{label}: plate 1 radiates {net1} W vs radiosity {} W",
                q[0]
            );
            assert!(
                (net2 - q[1]).abs() < 2e-3 * q_12.abs(),
                "{label}: plate 2 radiates {net2} W vs radiosity {} W",
                q[1]
            );
            // infinite plates
            let ideal = SIGMA * (t1.powi(4) - t2.powi(4)) / (1.0 / 0.8 + 1.0 / 0.5 - 1.0) * AREA;
            assert!(rel(q_12, ideal) < 0.01, "{label}: exchange {q_12} W vs infinite plates {ideal} W");
            assert!(
                q_12 * (held1 - held2) > 0.0,
                "{label}: heat must flow from the hotter plate to the colder one ({q_12} W)"
            );
            // energy across the interface: conduction through each plate = radiation at its face
            let cond1 = KA_D * (h1 - t1);
            let cond2 = KA_D * (t2 - h2);
            assert!(
                (cond1 - net1).abs() < 5e-3 * q_12.abs(),
                "{label}: plate 1 conducts {cond1} W, its face radiates {net1} W"
            );
            assert!(
                (cond2 + net2).abs() < 5e-3 * q_12.abs(),
                "{label}: plate 2 conducts {cond2} W, its face receives {} W",
                -net2
            );
            q12_dt.push(q_12);
        }
        assert!(
            rel(q12_dt[0], q12_dt[1]) < 1e-4,
            "case {case}: exchange {} W at dt = 4 s, {} W at dt = 1 s",
            q12_dt[0],
            q12_dt[1]
        );
        q12.push(q12_dt[1]);
    }
    assert!(rel(q12[0], -q12[1]) < 1e-3, "mirrored exchange {} W vs {} W", q12[0], q12[1]);
}
