//! `el_solenoid` (analytic reluctance mode) pull-in under a DC voltage step, against closed forms
//! and an independent integration of the same electro-mechanical ODE:
//!
//!   1. Before the plunger moves the gap is fixed, so the coil is a linear RL circuit,
//!        i(t) = (V/R) (1 - exp(-t R / L0)),   L0 = N^2 / (g/(mu0 A_g) + R_fe) + L_leak,
//!      with the iron reluctance R_fe = l_c / (mu0 mu_r k_stack A_c) written out in the test.
//!      The pull force is F = (1/2) i^2 |dL/dx| with |dL/dx| = N^2 / (mu0 A_g R_tot^2).
//!   2. Pick-up: the plunger rests on its end stop under the spring preload P = k (x_rest - x_max).
//!      It starts to move when F = P, i.e. at i_pick = sqrt(2 P / |dL/dx|) and at
//!        t_pick = -tau ln(1 - i_pick R / V),   tau = L0 / R.
//!      After t_pick the net force grows linearly with jerk J = 2 P i'(t_pick) / i_pick, so the
//!      plunger has moved a distance d at t_pick + (6 m d / J)^(1/3).
//!   3. The closing time (x < 0.3 mm) and the stop penetration at impact are compared with a
//!      fine RK4 integration of the coupled system in the state (psi, x, v):
//!        dpsi/dt = V - R i,  i = psi / L(x),  m dv/dt = F_em - k (x - x_rest) - b v + F_stop,
//!      with F_stop = k_stop (x_min - x) - c_stop v below x_min and the mirrored law above x_max.
//!      The RK4 step is checked by halving.
//!
//! Numbers (V = 10 V, N = 1200, A_g = A_c = 8e-4 m^2, l_c = 0.16 m, k_stack = 0.95, mu_r = 1e6,
//! open gap 5 mm, closed gap 0.5 mm, L_leak = 2 mH, m = 0.4 kg, k = 2000 N/m, x_rest = 9.5 mm,
//! x_max = 4.5 mm so P = 10 N, tau = 50 ms):
//!   L0 = 0.29152 H, R = 5.8304 ohm, V/R = 1.7152 A, |dL/dx| = 57.90 H/m, i_pick = 0.5877 A,
//!   t_pick = 20.98 ms, plunger 5 um off the stop at 23.48 ms (analytic) and at 23.478 ms (RK4),
//!   closed (x < 0.3 mm) at 46.527 ms, stop penetration 5.28e-5 m. Halving the RK4 step from 2 us
//!   to 1 us moves these times by 1 us or less.
//!
//! Tolerances (set from the measured deviations of the first full run, about twice the observed value):
//!   - Current, 0.5 ms <= t <= 20 ms: 5e-5 of V/R. The rise is exact for a fixed gap; the residual is the TR-BDF2
//!     step error at dt = 50 us and the 1 um stop penetration of the resting plunger (dL/L <= 2e-4 at the
//!     largest). Observed 2.3e-5.
//!   - Force at 20 ms: 1e-4 relative (observed 3.5e-5).
//!   - Resting plunger: within 1.25 x the penetration P / (k + k_stop) (observed 1.16 x; the overshoot of the
//!     stop oscillator with damping ratio 0.50 is exp(-pi zeta / sqrt(1 - zeta^2)) = 0.16).
//!   - Event times against RK4: 5 us. The RK4 step halving (2 us against 1 us) bounds the reference error to about
//!     1 us and the events are read by linear interpolation between 50 us samples (error below 1 us here).
//!     Observed 0.3 us (pick-up) and 0.07 us (closing).
//!   - Start of motion against the closed form: 10 us (observed 1 us). The constant-jerk travel from pick-up to the
//!     5 um mark is an approximation; its error is small because the jerk changes by only a few percent over that
//!     2.5 ms.
//!   - Stop penetration against RK4: 3 % (observed 1.7 %). The ring-down is resolved with about 25 steps per period
//!     of the stop oscillation (k_stop = 1e7 N/m, m = 0.4 kg), and the sampled peak lies below the true peak.

use crate::common::*;
use omp::mag::MU0;
use omp::model::SteppingMode;

const V: f64 = 10.0;
const N_TURNS: f64 = 1200.0;
const A_G: f64 = 8.0e-4;
const A_C: f64 = 8.0e-4;
const L_C: f64 = 0.16;
const K_STACK: f64 = 0.95;
const MU_R: f64 = 1.0e6;
const G0: f64 = 0.5e-3;
const L_LEAK: f64 = 2.0e-3;
const MASS: f64 = 0.4;
const K_SPRING: f64 = 2000.0;
const X_REST: f64 = 9.5e-3;
const DAMP: f64 = 15.0;
const X_MIN: f64 = 0.0;
const X_MAX: f64 = 4.5e-3;
const K_STOP: f64 = 1.0e7;
const C_STOP: f64 = 2000.0;
const TAU: f64 = 0.050;
const X_SHORT: f64 = 5.0e-6;
const X_CLOSED: f64 = 0.3e-3;

/// Iron reluctance of the linear core (H^-1), written out independently of the component.
fn r_iron() -> f64 {
    L_C / (MU0 * MU_R * K_STACK * A_C)
}

/// Total reluctance of the magnetic circuit at plunger position x (gap = G0 + x).
fn r_total(x: f64) -> f64 {
    (G0 + x) / (MU0 * A_G) + r_iron()
}

/// Terminal inductance at plunger position x.
fn l_of(x: f64) -> f64 {
    N_TURNS * N_TURNS / r_total(x) + L_LEAK
}

/// dL/dx (negative: the force pulls the plunger toward a smaller gap).
fn dl_dx(x: f64) -> f64 {
    -N_TURNS * N_TURNS / (MU0 * A_G * r_total(x).powi(2))
}

/// First downward crossing of `thr` by `v(t)`, with linear interpolation between samples.
fn first_crossing_below(t: &[f64], v: &[f64], thr: f64) -> f64 {
    for k in 1..t.len() {
        if v[k] < thr && v[k - 1] >= thr {
            let w = (v[k - 1] - thr) / (v[k - 1] - v[k]);
            return t[k - 1] + w * (t[k] - t[k - 1]);
        }
    }
    panic!("signal never crossed {thr}");
}

/// RK4 integration of (psi, x, v) with the stop forces; returns (t_5um, t_closed, x_min_reached).
fn rk4_reference(r_coil: f64, h: f64, t_end: f64) -> (f64, f64, f64) {
    let f = |s: [f64; 3]| -> [f64; 3] {
        let (psi, x, v) = (s[0], s[1], s[2]);
        let i = psi / l_of(x);
        let mut force = 0.5 * i * i * dl_dx(x) - K_SPRING * (x - X_REST) - DAMP * v;
        if x < X_MIN {
            force += K_STOP * (X_MIN - x) - C_STOP * v;
        }
        if x > X_MAX {
            force -= K_STOP * (x - X_MAX) + C_STOP * v;
        }
        [V - r_coil * i, v, force / MASS]
    };
    let steps = (t_end / h).round() as usize;
    let mut s = [0.0, X_MAX, 0.0];
    let (mut ts, mut xs) = (Vec::with_capacity(steps + 1), Vec::with_capacity(steps + 1));
    ts.push(0.0);
    xs.push(s[1]);
    for j in 0..steps {
        let k1 = f(s);
        let k2 = f(std::array::from_fn(|a| s[a] + 0.5 * h * k1[a]));
        let k3 = f(std::array::from_fn(|a| s[a] + 0.5 * h * k2[a]));
        let k4 = f(std::array::from_fn(|a| s[a] + h * k3[a]));
        s = std::array::from_fn(|a| s[a] + h / 6.0 * (k1[a] + 2.0 * k2[a] + 2.0 * k3[a] + k4[a]));
        ts.push((j + 1) as f64 * h);
        xs.push(s[1]);
    }
    let t_short = first_crossing_below(&ts, &xs, X_MAX - X_SHORT);
    let t_closed = first_crossing_below(&ts, &xs, X_CLOSED);
    (t_short, t_closed, xs.iter().cloned().fold(f64::INFINITY, f64::min))
}

#[test]
fn solenoid_pull_in_rl_rise_pickup_and_closing_time() {
    // Independent closed forms.
    let l0 = l_of(X_MAX);
    let r_coil = l0 / TAU;
    let i_dc = V / r_coil;
    let preload = K_SPRING * (X_REST - X_MAX);
    let dl = -dl_dx(X_MAX);
    let i_pick = (2.0 * preload / dl).sqrt();
    let t_pick = -TAU * (1.0 - i_pick / i_dc).ln();
    let didt_pick = (V - r_coil * i_pick) / l0;
    let jerk = 2.0 * preload * didt_pick / i_pick;
    let t_short_analytic = t_pick + (6.0 * MASS * X_SHORT / jerk).cbrt();
    let penetration = preload / (K_SPRING + K_STOP);

    // Reference ODE with step halving.
    let (ts_a, tc_a, xmin_a) = rk4_reference(r_coil, 2.0e-6, 0.06);
    let (ts_b, tc_b, xmin_b) = rk4_reference(r_coil, 1.0e-6, 0.06);
    assert!((ts_a - ts_b).abs() < 2.0e-6 && (tc_a - tc_b).abs() < 2.0e-6, "RK4 step halving: {ts_a} {ts_b} {tc_a} {tc_b}");
    assert!(rel(xmin_a, xmin_b) < 5e-3, "RK4 stop penetration step halving: {xmin_a} {xmin_b}");

    // Model: V source - solenoid - ground.
    let linear_bh = FnSpec::Table { pts: vec![[0.0, 0.0], [10.0, MU_R * MU0 * 10.0], [1000.0, MU_R * MU0 * 1000.0]] };
    let mut b = B::new("solenoid_pull_in", "");
    let vs = b.add("el_vsource", "V1", 0.0, 0.0, &[("dc", n(V))]);
    let sol = b.add(
        "el_solenoid",
        "SOL",
        200.0,
        0.0,
        &[
            ("mag_mode", ch("Analytic reluctance")),
            ("material", ch("Custom B-H")),
            ("bh_table", f(linear_bh)),
            ("n_turns", n(N_TURNS)),
            ("a_c", n(A_C)),
            ("a_g", n(A_G)),
            ("l_c", n(L_C)),
            ("k_stack", n(K_STACK)),
            ("g0", n(G0)),
            ("g_min", n(1.0e-4)),
            ("gap_sign", n(1.0)),
            ("r_leak", n(0.0)),
            ("l_leak", n(L_LEAK)),
            ("r", n(r_coil)),
            ("alpha_r", n(0.0)),
            ("thermal", Value::Bool(false)),
            ("mass", n(MASS)),
            ("k_spring", n(K_SPRING)),
            ("x_rest", n(X_REST)),
            ("b", n(DAMP)),
            ("x_min", n(X_MIN)),
            ("x_max", n(X_MAX)),
            ("k_stop", n(K_STOP)),
            ("c_stop", n(C_STOP)),
            ("x0", n(X_MAX)),
            ("w0", n(0.0)),
        ],
    );
    let gnd = b.add("el_ground", "GND", 100.0, 100.0, &[]);
    b.con(vs, "p", sol, "p");
    b.con(sol, "n", gnd, "p");
    b.con(vs, "n", gnd, "p");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 0.06;
    p.study.dt = 5.0e-5;
    p.study.out_dt = 5.0e-5;
    p.study.substeps.mode = SteppingMode::Fixed;
    let r = run(&p, 0);
    let t = &r.time;
    let i_t = channel(&r, "SOL", "current");
    let x_t = channel(&r, "SOL", "position");
    let force_t = channel(&r, "SOL", "force");

    // 1. RL rise at fixed gap, from 0.5 ms to 20 ms (before pick-up at 21 ms).
    let mut worst = 0.0_f64;
    for k in 0..t.len() {
        if t[k] < 0.5e-3 || t[k] > 20.0e-3 {
            continue;
        }
        let ideal = i_dc * (1.0 - (-t[k] / TAU).exp());
        worst = worst.max((i_t[k] - ideal).abs() / i_dc);
    }
    measure("rl_rise_worst_dev_over_idc", worst, 0.0);
    assert!(worst < 5.0e-5, "RL rise: worst |i - ideal| / (V/R) = {worst:.3e}");

    // Pull force from the analytic law at 20 ms.
    let k20 = t.iter().position(|&tt| (tt - 20.0e-3).abs() < 1.0e-9).expect("sample at 20 ms");
    let i20 = i_dc * (1.0 - (-t[k20] / TAU).exp());
    let f20 = 0.5 * i20 * i20 * dl_dx(X_MAX);
    measure("force_at_20ms", force_t[k20], f20);
    assert_rel_close(force_t[k20], f20, 1.0e-4, "pull force at 20 ms");

    // Plunger stays on the stop before pick-up (ring-down of the 1 um preload penetration).
    let hold_max = (0..t.len()).filter(|&k| t[k] <= t_pick - 1.0e-3).map(|k| (x_t[k] - X_MAX).abs()).fold(0.0, f64::max);
    measure("hold_excursion_over_penetration", hold_max / penetration, 1.0);
    assert!(hold_max < 1.25 * penetration, "plunger left its stop before pick-up: {hold_max:.3e} m");

    // 2. Pick-up.
    let t_short = first_crossing_below(t, &x_t, X_MAX - X_SHORT);
    measure("t_5um_ms_vs_closed_form", t_short * 1e3, t_short_analytic * 1e3);
    measure("t_5um_ms_vs_rk4", t_short * 1e3, ts_a * 1e3);
    assert!(t_short > t_pick, "plunger moved before F = preload: t={t_short} t_pick={t_pick}");
    assert!((t_short - t_short_analytic).abs() < 1.0e-5, "start of motion {t_short} vs closed form {t_short_analytic}");
    assert!((t_short - ts_a).abs() < 5.0e-6, "start of motion {t_short} vs RK4 {ts_a}");

    // 3. Closing time and stop penetration.
    let t_closed = first_crossing_below(t, &x_t, X_CLOSED);
    measure("t_closed_ms", t_closed * 1e3, tc_a * 1e3);
    assert!((t_closed - tc_a).abs() < 5.0e-6, "closing time {t_closed} vs RK4 {tc_a}");
    let x_min = x_t.iter().cloned().fold(f64::INFINITY, f64::min);
    measure("stop_penetration_m", x_min, xmin_a);
    assert_rel_close(x_min, xmin_a, 3.0e-2, "stop penetration at closing");
}


// Merged from circuit/options_el_solenoid.rs
mod merged_options_el_solenoid {
    // `el_solenoid` core materials: the steady flux linkage of a plunger held at a fixed stroke against the
    // magnetic-circuit equation solved independently.
    //
    // Setup: 12 V across the coil resistance R = 4 ohm settles at I = V/R = 3 A (the back EMF vanishes when the flux is
    // steady). The spring is made 1e6 N/m stiff and the plunger damping 300 N s/m (damping ratio 0.67) so that the
    // plunger settles within 5e-5 m of its rest stroke under the electromagnetic force of 16 - 44 N; the settled stroke is
    // read from the `position` channel and used in the reference.
    // Magnetic circuit (N = 300 turns, core area A_c = 2e-4 m^2, stacking factor k = 0.95, path l_c = 0.10 m, gap area
    // A_g = A_c, air gap g = g0 + x with g0 = 0.5 mm, leakage inductance 1 mH):
    //
    //   H(B) l_c + k A_c g B / (mu0 A_g) = N I,   psi = N k A_c B + L_leak I.
    //
    // The core curve is the Froehlich-Kennelly law B(H) = mu0 H + J_s H / (|H| + H_0) of the material: a power ferrite with
    // J_s = 0.49 T and H_0 = 175 A/m (initial relative permeability J_s/(mu0 H_0) = 2230, the 2200 of MnZn power ferrite
    // datasheets) and a non-oriented silicon steel with J_s = 1.85 T and H_0 = 280 A/m. `Custom B-H` is given a table
    // sampled from the ferrite law at 14 field strengths; the monotone cubic interpolation between the samples leaves a
    // flux-linkage difference of 9e-5 (bound 2e-4; the operating point sits at the knee of the curve, where the core takes
    // about 40 % of the total magnetomotive force and the gap takes the rest, so the table error is diluted).
    //
    // The ferrite saturates at 0.49 T, so its flux linkage is a clear fraction below that of the steel in the same circuit
    // (the gap alone would allow 0.79 T).

    use crate::common::*;
    use omp::model::SteppingMode;

    const MU0: f64 = 1.256_637_062_12e-6;
    const V: f64 = 12.0;
    const R: f64 = 4.0;
    const N_TURNS: f64 = 300.0;
    const A_C: f64 = 2.0e-4;
    const L_C: f64 = 0.10;
    const K_STACK: f64 = 0.95;
    const G0: f64 = 0.5e-3;
    const L_LEAK: f64 = 1.0e-3;
    const X0: f64 = 1.0e-3;

    /// Froehlich-Kennelly flux density [T] at field strength `h` [A/m] (odd in `h`).
    fn fk_b(js: f64, h0: f64, h: f64) -> f64 {
        MU0 * h + js * h / (h.abs() + h0)
    }

    /// Field strength [A/m] of the Froehlich-Kennelly curve at flux density `b` >= 0 (bisection on the monotone curve).
    fn fk_h(js: f64, h0: f64, b: f64) -> f64 {
        let (mut lo, mut hi) = (0.0_f64, 1.0e9_f64);
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if fk_b(js, h0, mid) > b { hi = mid } else { lo = mid }
        }
        0.5 * (lo + hi)
    }

    /// Flux linkage of the magnetic circuit at coil current `i` and stroke `x` for the core curve (`js`, `h0`).
    fn psi_closed_form(js: f64, h0: f64, i: f64, x: f64) -> f64 {
        let c_ext = K_STACK * A_C * (G0 + x) / (MU0 * A_C);
        let target = N_TURNS * i;
        let (mut lo, mut hi) = (0.0_f64, 3.0_f64);
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if fk_h(js, h0, mid) * L_C + c_ext * mid > target { hi = mid } else { lo = mid }
        }
        let b = 0.5 * (lo + hi);
        N_TURNS * K_STACK * A_C * b + L_LEAK * i
    }

    fn run_solenoid(row: (&str, &str, &str), bh_table: Option<Vec<[f64; 2]>>) -> CaseResult {
        let mut bld = B::new("solenoid_material", "");
        let v = bld.add("el_vsource", "V1", 0.0, 0.0, &[("dc", n(V))]);
        let g = bld.add("el_ground", "GND", 100.0, 120.0, &[]);
        let mut params: Vec<(&str, Value)> = vec![
            ("r", n(R)),
            ("alpha_r", n(0.0)),
            ("mass", n(0.05)),
            ("k_spring", n(1.0e6)),
            ("x_rest", n(X0)),
            ("b", n(300.0)),
            ("x_min", n(0.0)),
            ("x_max", n(6.0e-3)),
            ("x0", n(X0)),
            ("w0", n(0.0)),
            ("mag_mode", ch("Analytic reluctance")),
            (row.1, ch(row.2)),
            ("n_turns", n(N_TURNS)),
            ("a_c", n(A_C)),
            ("l_c", n(L_C)),
            ("k_stack", n(K_STACK)),
            ("a_g", n(A_C)),
            ("g0", n(G0)),
            ("g_min", n(5.0e-5)),
            ("gap_sign", n(1.0)),
            ("l_leak", n(L_LEAK)),
        ];
        if let Some(pts) = bh_table {
            params.push(("bh_table", f(FnSpec::Table { pts })));
        }
        let sol = bld.add(row.0, "Sol", 200.0, 0.0, &params);
        bld.con(v, "p", sol, "p");
        bld.con(sol, "n", g, "p");
        bld.con(v, "n", g, "p");
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.gravity = [0.0; 3];
        p.study.t_end = 0.1;
        p.study.dt = 1e-4;
        p.study.out_dt = 1e-3;
        run(&p, 0)
    }

    #[test]
    fn core_material_options_set_the_flux_linkage_of_the_fixed_plunger_through_their_bh_curve() {
        // Table sampled from the ferrite law for `Custom B-H`: first-quadrant (H, B) points.
        let (js_f, h0_f) = (0.49, 175.0);
        let table: Vec<[f64; 2]> = [
            0.0, 25.0, 50.0, 100.0, 200.0, 400.0, 800.0, 1600.0, 3200.0, 6400.0, 12800.0, 25600.0, 51200.0, 100_000.0,
        ]
        .iter()
        .map(|&h| [h, fk_b(js_f, h0_f, h)])
        .collect();
        // (kind, key, option, J_s [T], H_0 [A/m], tolerance of psi, custom table). Observed: presets 5e-10 and 4e-11 from the
        // magnetic-circuit solve (bound 1e-8); the 14-point table sampled from the ferrite law is 9.3e-5 away (bound 2e-4).
        let rows: [(&str, &str, &str, f64, f64, f64, Option<Vec<[f64; 2]>>); 3] = [
            ("el_solenoid", "material", "M19 Silicon Steel", 1.85, 280.0, 1e-8, None),
            ("el_solenoid", "material", "MnZn power ferrite", js_f, h0_f, 1e-8, None),
            ("el_solenoid", "material", "Custom B-H", js_f, h0_f, 2e-4, Some(table)),
        ];
        let mut psi_of = Vec::new();
        for (kind, key, opt, js, h0, tol, tbl) in rows {
            let r = run_solenoid((kind, key, opt), tbl);
            let (i, x, psi) = (last(&r, "Sol", "current"), last(&r, "Sol", "position"), last(&r, "Sol", "flux linkage"));
            assert!((i - V / R).abs() < 1e-6, "{kind} {opt}: steady current {i} A vs V/R = {} A", V / R);
            assert!((x - X0).abs() < 1e-4, "{kind} {opt}: the stiff spring must hold the plunger, x = {x} m vs {X0} m");
            let psi_ref = psi_closed_form(js, h0, V / R, x);
            measure(&format!("solenoid_psi_{}", opt.split_whitespace().next().unwrap()), psi, psi_ref);
            assert!(rel(psi, psi_ref) < tol, "{kind} {opt}: psi = {psi:.6e} Wb vs magnetic circuit {psi_ref:.6e} Wb");
            psi_of.push(psi);
        }
        // The ferrite saturates at 0.49 T: its flux linkage is more than 30 % below the steel's in the same circuit.
        assert!(psi_of[1] < 0.7 * psi_of[0], "ferrite {:.5e} Wb vs steel {:.5e} Wb", psi_of[1], psi_of[0]);
        // The sampled table reproduces the ferrite preset it was cut from.
        assert!(rel(psi_of[2], psi_of[1]) < 2e-4, "custom table {:.5e} Wb vs ferrite preset {:.5e} Wb", psi_of[2], psi_of[1]);
    }
}
