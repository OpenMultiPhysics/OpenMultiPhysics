//! A reduced wall on two heat interfaces (`rom_thermal`): an 8-slice RC ladder of a brick wall (the full model of
//! the example `rom_thermal_wall`) reduced to 3 states by operator inference, with the room and outdoor temperatures as
//! inputs and the heat flows into the wall as outputs.
//!
//! * Passivity: the Hermitian part of the admittance is ≥ 0 on the imaginary axis and on the unit circle of the
//!   backward-Euler step map (Δt = 300 s and 3600 s), the step map is stable.
//! * Steady admittance: the full wall has `G_ss = (1/R) [[1, −1], [−1, 1]]` with `R = 1/g_a + (N−1)/g_w + 1/g_b`
//!   (series resistances, Incropera et al. 2007 §3.1); the ROM matches it to 1e-3.
//! * Implicit coupling (the scheme of `rom::couple`): a room node C_A dT/dt = P − Q_wall with the ROM's step
//!   admittance in its balance follows the monolithic backward-Euler solution of room + full wall to 0.02 K over 72 h
//!   (the prototype gives 0.004 K at Δt = 300 s), reaches the analytic steady temperature
//!   `T_out + P R_total` to 0.01 K, and closes the energy balance `P t = C_A ΔT_A + ∫Q_wall dt` to round-off
//!   (prototype 2e-14 relative), also at Δt = 3600 s and for a 500 J/K node at Δt = 60 s, where the explicit exchange
//!   (ROM driven by the start-of-step temperature) diverges within a few steps (stability limit 2 C/G ≈ 13 s).
//! * The example model (needs the `rom_thermal` component in the library and the network's cross-admittance
//!   coupling): Room A (ROM wall) follows Room B (full wall) to 0.02 K, both end at the analytic temperature, the
//!   heat the network gave to the ROM closes the room's energy balance and the coupling residual is at round-off.

use crate::common::measure;
use omp::demos::rom_kit::{Wall, train_wall_rom};
use omp::rom::interface::{admittance, output_gain, scheme, steady_affine};
use omp::rom::linalg::{DMat, Lu};
use omp::rom::{ReducedSystem, passivity};

const T_OUT: f64 = 273.15;

fn rom() -> ReducedSystem {
    train_wall_rom(&Wall::default()).expect("training the wall ROM")
}

#[test]
fn wall_rom_is_passive_and_matches_the_steady_admittance() {
    let w = Wall::default();
    let sys = rom();
    assert_eq!((sys.r, sys.m, sys.outputs.c.rows), (3, 2, 3));
    let u = [T_OUT, T_OUT];
    let (xc, xu) = steady_affine(&sys).unwrap();
    let mut x = xc.clone();
    xu.matvec_add(&u, &mut x);
    for dt in [300.0, 3600.0] {
        let p = passivity(&sys, &x, &u, scheme(&sys, dt, 0.0), 1.0).unwrap();
        assert!(p.passive(), "Δt = {dt} s: {}", p.summary());
        assert!(p.max_real_eig.unwrap() < 0.0, "unstable ROM: {}", p.summary());
    }
    let gs = output_gain(&sys, &xu);
    let g = 1.0 / w.r_total();
    for (i, j, want) in [(0, 0, g), (0, 1, -g), (1, 0, -g), (1, 1, g)] {
        measure(&format!("wall_rom_gss_{i}{j}"), gs.at(i, j), want);
        // the steady gain of the reduced model against the exact series resistance: observed 0.4e-4 to 1.7e-4 of
        // the value (the truncation of the 3-state ROM), so 3e-4
        assert!((gs.at(i, j) - want).abs() < 3e-4 * g, "G_ss[{i}][{j}] = {} W/K vs {want}", gs.at(i, j));
    }
}

/// Room node coupled to the ROM wall as `rom::couple` does it: the step admittance `Q = y_p + G (u − u_p)` enters the
/// room's backward-Euler balance; the ROM state follows with the solved temperature. Returns the room temperatures,
/// ∫Q_room dt and the largest |ROM output − heat used by the network|.
fn coupled(sys: &ReducedSystem, c_a: f64, p: f64, dt: f64, steps: usize, explicit: bool) -> (Vec<f64>, f64, f64) {
    let (xc, xu) = steady_affine(sys).unwrap();
    let mut x = xc.clone();
    xu.matvec_add(&[T_OUT, T_OUT], &mut x);
    let mut ta = T_OUT;
    let mut e = 0.0;
    let mut resid = 0.0_f64;
    let mut out = vec![];
    for _ in 0..steps {
        let u0 = [ta, T_OUT];
        let adm = admittance(sys, &x, &u0, scheme(sys, dt, 0.0)).unwrap();
        let q0 = adm.y_pred[0] - adm.g.at(0, 0) * u0[0];
        let (ta1, q_net) = if explicit {
            let q = adm.y_pred[0];
            (ta + dt / c_a * (p - q), q)
        } else {
            let t1 = (c_a / dt * ta + p - q0) / (c_a / dt + adm.g.at(0, 0));
            (t1, q0 + adm.g.at(0, 0) * t1)
        };
        let u1 = if explicit { u0 } else { [ta1, T_OUT] };
        x = adm.state_at(&u1);
        let y = sys.output(&x, &u1);
        resid = resid.max((y[0] - q_net).abs());
        e += q_net * dt;
        ta = ta1;
        out.push(ta);
        if !ta.is_finite() || (ta - T_OUT).abs() > 1e4 {
            break;
        }
    }
    (out, e, resid)
}

/// Room + full wall, monolithic backward Euler.
fn monolithic(w: &Wall, c_a: f64, p: f64, dt: f64, steps: usize) -> Vec<f64> {
    let (cap, km, ga, gb) = w.matrices();
    let n = w.n;
    let mut s = vec![T_OUT; n + 1];
    let mut out = vec![];
    for _ in 0..steps {
        let mut m = DMat::zeros(n + 1, n + 1);
        let mut rhs = vec![0.0; n + 1];
        m.set(0, 0, c_a / dt + ga);
        m.set(0, 1, -ga);
        m.set(1, 0, -ga);
        rhs[0] = c_a / dt * s[0] + p;
        for i in 0..n {
            for j in 0..n {
                m.add_at(i + 1, j + 1, km.at(i, j));
            }
            m.add_at(i + 1, i + 1, cap[i] / dt);
            rhs[i + 1] = cap[i] / dt * s[i + 1];
        }
        rhs[n] += gb * T_OUT;
        s = Lu::new(&m).unwrap().solve(&rhs);
        out.push(s[0]);
    }
    out
}

#[test]
fn wall_rom_implicit_coupling_is_stable_and_conserves_energy() {
    let w = Wall::default();
    let sys = rom();
    let t_end = 72.0 * 3600.0;
    let dtheta = w.p * w.r_total();
    for dt in [300.0, 3600.0] {
        let steps = (t_end / dt) as usize;
        let (ta, e, resid) = coupled(&sys, w.c_room, w.p, dt, steps, false);
        let full = monolithic(&w, w.c_room, w.p, dt, steps);
        let dmax = ta.iter().zip(&full).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        measure(&format!("wall_rom_room_vs_full_k_dt{dt}"), dmax, 0.0);
        let t_last = *ta.last().unwrap();
        measure(&format!("wall_rom_final_rise_k_dt{dt}"), t_last - T_OUT, dtheta);
        // observed 4.3e-3 K (dt = 300 s) and 3.7e-3 K (3600 s) of the 30.8 K rise: the truncation of the ROM, 8e-3 K
        assert!(dmax < 8e-3, "Δt = {dt} s: room temperature off the full model by {dmax} K");
        // observed -1.5e-3 K (-4.8e-5 of the rise), bound 3e-3 K
        assert!(
            (t_last - T_OUT - dtheta).abs() < 3e-3,
            "Δt = {dt} s: final rise {} K vs analytic {dtheta} K",
            t_last - T_OUT
        );
        let closure = w.p * t_end - w.c_room * (t_last - T_OUT) - e;
        measure(&format!("wall_rom_energy_closure_dt{dt}"), closure / (w.p * t_end), 0.0);
        // observed 2e-16 of the energy supplied
        assert!(closure.abs() < 1e-12 * w.p * t_end, "Δt = {dt} s: energy balance off by {closure} J");
        assert!(resid < 1e-8 * w.p, "Δt = {dt} s: ROM heat flow differs from the network's by {resid} W");
    }
    // a light node: the implicit exchange stays stable, the explicit one diverges
    let (ta, e, _) = coupled(&sys, 500.0, w.p, 60.0, 4320, false);
    let t_last = *ta.last().unwrap();
    assert!((t_last - T_OUT - dtheta).abs() < 0.05, "light node: final rise {} K vs {dtheta} K", t_last - T_OUT);
    assert!((w.p * 4320.0 * 60.0 - 500.0 * (t_last - T_OUT) - e).abs() < 1e-9 * w.p * 4320.0 * 60.0);
    let (tx, _, _) = coupled(&sys, 500.0, w.p, 60.0, 200, true);
    let last = *tx.last().unwrap();
    assert!(
        !last.is_finite() || (last - T_OUT).abs() > 1e3,
        "the explicit exchange was expected to diverge (C = 500 J/K, Δt = 60 s); final {last} K"
    );
}

#[test]
fn wall_rom_example_matches_the_full_wall() {
    use crate::common::run_case;
    use std::sync::atomic::AtomicBool;
    let w = Wall::default();
    let d = omp::demos::demos().into_iter().find(|d| d.id == "rom_thermal_wall").expect("example rom_thermal_wall");
    let p = (d.build)();
    let r = run_case(&p, 0, &AtomicBool::new(false), &mut |_| {});
    assert!(r.error.is_none(), "{:?}", r.error);
    let ch = |comp: &str, name: &str| -> Vec<f64> {
        let k = r
            .channels
            .iter()
            .position(|c| c.comp == comp && c.name == name)
            .unwrap_or_else(|| panic!("channel {comp}:{name}"));
        r.data[k].clone()
    };
    let (ta, tb) = (ch("Room A", "temperature"), ch("Room B", "temperature"));
    let dmax = ta.iter().zip(&tb).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    measure("rom_example_room_a_vs_b_k", dmax, 0.0);
    // observed 4.3e-3 K, bound 9e-3 K
    assert!(dmax < 9e-3, "Room A (ROM wall) vs Room B (full wall): {dmax} K");
    let dtheta = w.p * w.r_total();
    let t_last = *ta.last().unwrap();
    assert!((t_last - T_OUT - dtheta).abs() < 0.02, "final rise {} K vs analytic {dtheta} K", t_last - T_OUT);
    let mid = *ch("Wall ROM", "mid-plane temperature").last().unwrap();
    let mid_exact = T_OUT + w.p * (1.0 / (w.h_out * w.area) + w.l / (2.0 * w.k * w.area));
    assert!((mid - mid_exact).abs() < 0.05, "mid-plane {mid} K vs {mid_exact} K");
    // heat taken up by the ROM wall = ∫(Q_room + Q_out) dt = heat stored in the wall; the full wall stores
    // Σ C_i (T_i − T_out) (both start at T_out)
    let e = *ch("Wall ROM", "heat absorbed").last().unwrap();
    let (cap, _, _, _) = w.matrices();
    let stored: f64 =
        (0..w.n).map(|i| cap[i] * (ch(&format!("Slice {}", i + 1), "temperature").last().unwrap() - T_OUT)).sum();
    assert!((e - stored).abs() < 5e-3 * stored, "ROM wall took up {e} J, the full wall stores {stored} J");
    // residual as a magnitude: a negative residual must count too
    let resid = ch("Wall ROM", "coupling residual").iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    measure("rom_example_coupling_residual_w", resid, 0.0);
    // observed 1.5e-11 W (round-off of the exchange iteration)
    assert!(resid < 1e-9 * w.p, "coupling residual {resid} W");
}
