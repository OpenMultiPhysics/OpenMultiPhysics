//! Reactor Time History ↔ thermal node in both directions and at two fixed step sizes. A closed constant-volume
//! reactor of air (5 bar, 1 L; the h2o2 mechanism has no reaction between O2 and N2 at these temperatures, so the
//! composition is frozen) exchanges heat h·A·(T_w − T) with A = 0.05 m², h·A = 5 W/K with a Thermal Mass of C = 2 J/K.
//!
//! * Hot gas / cold shell (800 K / 300 K) and the mirrored case, cold gas / hot shell (400 K / 1000 K): the isolated
//!   pair conserves energy, m u(T_g) + C T_w = m u(T_g0) + C T_w0, so at every output the heat the gas gained,
//!   m (u(T_g) − u(T_g0)), is the heat the shell lost, C (T_w0 − T_w); bound 2·10⁻³ of the total heat exchanged at
//!   dt = 1.25 ms and 4·10⁻³ at 8 dt = 10 ms (one step of exchange h·A·ΔT·dt ≈ 30 J of about 1.1 kJ is owed to
//!   the next step, of which the implicit shell leaves under 1 J outstanding).
//! * The reactor channel 'wall heat flow' (heat into the gas) has the sign of T_w − T_g and the size h·A·(T_w − T_g)
//!   at the first output (10 %).
//! * Both settle at the common temperature of the energy balance (0.3 %, time constant about 0.1 s, 2.0 s run, 0.5 K).
//! * Recorded species mass and mole fractions agree: Y_O2 = 32 / (32 + 3.76 · 28.014) and X_O2 = 1 / 4.76.
//! * The coarse step reproduces the fine one to 2 % of the initial temperature difference (first-order coupling lag of
//!   the coarse step).
//!
//! Skipped without Cantera.

use crate::common::*;
use omp::model::SteppingMode;

const VOL: f64 = 1e-3;
const P0: f64 = 5.0e5;
const C: f64 = 2.0;
const HA: f64 = 5.0;
/// `(kind, key, option)` rows of the reactor; `run_case` passes exactly these to the model.
const REACTOR_AIR: (&str, &str, &str) = ("chem_reactor", "comp", "Air (oxidizer)");
const REACTOR_WALL: (&str, &str, &str) = ("chem_reactor", "wall", "Heat transfer (h·A)");

struct Out {
    time: Vec<f64>,
    tg: Vec<f64>,
    tw: Vec<f64>,
    q: Vec<f64>,
    rho0: f64,
    yo2_end: f64,
    xo2_end: f64,
}

fn run_case(tg0: f64, tw0: f64, dt: f64) -> Out {
    let mut b = B::new("reactor heat interface", "");
    let r = b.add(
        REACTOR_AIR.0,
        "Reactor",
        0.0,
        0.0,
        &[
            ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")),
            (REACTOR_AIR.1, ch(REACTOR_AIR.2)),
            ("T0", n(tg0)),
            ("p0", n(P0)),
            ("reactor", ch("Constant volume (adiabatic)")),
            ("species", Value::Text("O2, N2".into())),
            ("v", n(VOL)),
            (REACTOR_WALL.1, ch(REACTOR_WALL.2)),
            ("h_wall", n(HA / 0.05)),
            ("a_wall", n(0.05)),
        ],
    );
    let shell = b.add("th_mass", "Shell", 200.0, 0.0, &[("c", n(C)), ("T0", n(tw0))]);
    b.con(r, "heat", shell, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 2.0;
    s.dt = dt;
    s.out_dt = 0.01;
    s.substeps.mode = SteppingMode::Fixed;
    let res = run(&b.p, 0);
    Out {
        time: res.time.clone(),
        tg: channel(&res, "Reactor", "T"),
        tw: channel(&res, "Shell", "temperature"),
        q: channel(&res, "Reactor", "wall heat flow"),
        rho0: channel(&res, "Reactor", "rho")[0],
        yo2_end: *channel(&res, "Reactor", "Y_O2").last().unwrap(),
        xo2_end: *channel(&res, "Reactor", "X_O2").last().unwrap(),
    }
}

fn check(tg0: f64, tw0: f64, dt: f64, mech: &omp::gas::thermo::Mech, label: &str) -> Out {
    let o = run_case(tg0, tw0, dt);
    let mix = mech.mix(&mech.y_of_x("O2:1, N2:3.76").unwrap());
    let m = o.rho0 * VOL;
    assert!(rel(m, P0 * VOL / (mix.r * tg0)) < 1e-6, "{label}: mass {m} kg");
    assert!(rel(o.tg[0], tg0) < 1e-9, "{label}: initial T {} K", o.tg[0]);
    let q_ref = HA * (tw0 - tg0);
    assert!(
        o.q[1] * q_ref > 0.0 && rel(o.q[1], q_ref) < 0.1,
        "{label}: wall heat flow {} W vs h A (T_w − T_g) = {q_ref} W",
        o.q[1]
    );
    let q_total = (m * (mix.e(tg0) - mix.e(*o.tg.last().unwrap()))).abs();
    assert!(q_total > 300.0, "{label}: only {q_total} J exchanged");
    let tol = (if dt > 5e-3 { 4e-3 } else { 2e-3 }) * q_total;
    for k in 1..o.time.len() {
        let q_gas = m * (mix.e(o.tg[k]) - mix.e(tg0));
        let q_node = C * (tw0 - o.tw[k]);
        assert!(
            (q_gas - q_node).abs() < tol,
            "{label}, t = {}: gas gained {q_gas} J, shell lost {q_node} J (bound {tol} J)",
            o.time[k]
        );
    }
    let total = m * mix.e(tg0) + C * tw0;
    let (mut lo, mut hi) = (tg0.min(tw0), tg0.max(tw0));
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if m * mix.e(mid) + C * mid > total { hi = mid } else { lo = mid }
    }
    let tf = 0.5 * (lo + hi);
    let (tgf, twf) = (*o.tg.last().unwrap(), *o.tw.last().unwrap());
    assert!(
        rel(tgf, tf) < 3e-3 && rel(twf, tf) < 3e-3,
        "{label}: final T gas {tgf} K, shell {twf} K vs energy balance {tf} K"
    );
    assert!((tgf - twf).abs() < 0.5, "{label}: not settled: {tgf} / {twf} K");
    // mass and mole fractions of the recorded species agree
    let want_y = 32.0 / (32.0 + 3.76 * 28.014);
    assert!(rel(o.yo2_end, want_y) < 2e-3, "{label}: Y_O2 = {} vs {want_y}", o.yo2_end);
    assert!(rel(o.xo2_end, 1.0 / 4.76) < 1e-3, "{label}: X_O2 = {} vs {}", o.xo2_end, 1.0 / 4.76);
    o
}

#[test]
fn reactor_wall_heat_balances_in_both_directions_and_at_a_coarse_step() {
    if !crate::require_cantera() {
        return;
    }
    let mech = omp::gas::thermo::load("h2o2.yaml", "").unwrap();
    for (tg0, tw0, dir) in [(800.0, 300.0, "gas hotter"), (400.0, 1000.0, "shell hotter")] {
        let fine = check(tg0, tw0, 1.25e-3, &mech, &format!("{dir}, dt = 1.25 ms"));
        let coarse = check(tg0, tw0, 1.0e-2, &mech, &format!("{dir}, dt = 10 ms"));
        assert_eq!(fine.time.len(), coarse.time.len(), "output counts");
        let d0 = (tw0 - tg0).abs();
        for k in 0..fine.time.len() {
            assert!(
                (fine.tg[k] - coarse.tg[k]).abs() < 0.02 * d0,
                "{dir}, t = {}: gas {} K (dt) vs {} K (8 dt)",
                fine.time[k],
                fine.tg[k],
                coarse.tg[k]
            );
            assert!(
                (fine.tw[k] - coarse.tw[k]).abs() < 0.02 * d0,
                "{dir}, t = {}: shell {} K (dt) vs {} K (8 dt)",
                fine.time[k],
                fine.tw[k],
                coarse.tw[k]
            );
        }
    }
}
