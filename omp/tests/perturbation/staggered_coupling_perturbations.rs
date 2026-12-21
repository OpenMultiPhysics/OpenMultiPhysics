//! Perturbations of the staggered (co-simulation) coupling interfaces: the macro step halved and doubled, adaptive
//! stepping, and a solver swap. Each test asserts an energy or power balance across an interface on an existing
//! example, not only finite output. The balances hold to the given tolerance for every perturbation because they are
//! conservation laws of the coupled model; a one-step coupling lag shows up as a residual that grows with the step.
//!
//! Interfaces and references (measured residuals in brackets are for the baseline and all perturbations):
//!   - machine on shaft (`el_induction_brake_load`: inverter, induction motor, shaft, limited-torque brake). In
//!     steady state (t >= 2.3 s) the rotor torque balance `T_em = T_brake = 10 N.m` (2e-5), the brake power
//!     `P = T * slip speed` (1e-15), and the drive power `Vdc * I_dc = P_el` of the motor (5e-10) hold, and the DC
//!     source covers brake power plus copper loss with a small remainder (31.7 W of 1769 W) for the other machine losses.
//!   - wall heat (`ref_ashp_frost_defrost`: refrigerant condenser, heat interface to a thermal mass that leaks to a
//!     room): energy conservation of the buffer, `E_heating = E_to_room + C (T_end - T_0)`, with `C = 4e5 J/K`
//!     (residual 7e-7 baseline, 4e-6 with the step halved).
//!   - liquid-loop heat (`hyd_pipe_usercode_htc`: pipe with a wall heat interface): the heat the wall node gives up equals
//!     the heat the pipe takes (action = reaction), exactly.
//!   - refrigerant coupling (`r290_monobloc_heat_pump_scop` case 0, `ref_co2_heat_pump`): the heat rejected in
//!     the condenser equals the compressor heating capacity, the heat absorbed in the evaporator its cooling
//!     capacity, and the first law over the run `E_heating - E_cooling = eta_motor (1 - f_loss) E_input`.
//! All tests are `#[ignore]` (opt in): each runs its example four or five times, 1 to 10 s per run in release mode.
//! Run them with `cargo test --release -p omp --test perturbation -- --ignored staggered`.

use crate::common::*;
use crate::{assert_all_finite, assert_audit_not_fail};
use omp::model::{LinearSolver, SteppingMode};

#[derive(Clone, Copy, Debug)]
enum Perturb {
    Baseline,
    StepHalved,
    StepDoubled,
    Adaptive,
    SolverApgd,
}

const IGNORE: &str =
    "nonstandard perturbation suite - run on demand: cargo test --release -p omp --test perturbation -- --ignored";

fn perturbed(id: &str, how: Perturb) -> Project {
    let mut p = demo_id(id);
    match how {
        Perturb::Baseline => {}
        Perturb::StepHalved => p.study.dt *= 0.5,
        Perturb::StepDoubled => p.study.dt *= 2.0,
        Perturb::Adaptive => p.study.substeps.mode = SteppingMode::AutoAdaptive,
        Perturb::SolverApgd => {
            p.study.solver = Some(LinearSolver::Apgd);
            p.study.solver_qr = false;
        }
    }
    p
}

fn num(p: &Project, kind: &str, key: &str) -> f64 {
    let c = p.components.iter().find(|c| c.kind == kind).unwrap_or_else(|| panic!("no {kind}"));
    match c.params.get(key) {
        Some(Value::Num(x)) => *x,
        other => panic!("{kind}.{key} is not a number: {other:?}"),
    }
}

fn mean_after(r: &CaseResult, comp: &str, name: &str, t0: f64) -> f64 {
    let v = channel(r, comp, name);
    let xs: Vec<f64> = r.time.iter().zip(&v).filter(|(t, _)| **t >= t0).map(|(_, x)| *x).collect();
    xs.iter().sum::<f64>() / xs.len() as f64
}

#[test]
#[ignore = "nonstandard perturbation suite - run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn staggered_machine_on_shaft_power_balance() {
    let _ = IGNORE;
    let mut slip0: Option<f64> = None;
    for how in [Perturb::Baseline, Perturb::StepHalved, Perturb::StepDoubled, Perturb::Adaptive, Perturb::SolverApgd] {
        let p = perturbed("el_induction_brake_load", how);
        let r = run(&p, 0);
        let label = format!("el_induction_brake_load/{how:?}");
        assert_all_finite(&label, &r);
        assert_audit_not_fail(&label, &p, &r);
        let m = |c: &str, n: &str| mean_after(&r, c, n, 2.3);
        let (t_brake, slip, t_em) =
            (m("Brake", "transmitted torque"), m("Brake", "slip speed"), m("Motor", "electromagnetic torque"));
        let (p_brake, i_dc, p_el, p_cu) = (
            m("Brake", "dissipated power"),
            m("Vdc", "current"),
            m("Motor", "electrical power"),
            m("Motor", "copper loss"),
        );
        assert!(slip > 100.0, "{label}: slip speed {slip:.2} rad/s, the brake locked");
        assert!((t_brake + 10.0).abs() < 1e-3, "{label}: brake torque {t_brake:.5} N.m vs -10");
        assert!(rel(t_em, 10.0) < 1e-3, "{label}: electromagnetic torque {t_em:.5} N.m vs the brake torque 10 N.m");
        assert!(
            rel(p_brake, 10.0 * slip) < 1e-4,
            "{label}: brake power {p_brake:.2} W vs torque * slip {:.2} W",
            10.0 * slip
        );
        assert!(
            rel(600.0 * i_dc, p_el) < 5e-4,
            "{label}: DC power {:.2} W vs motor electrical power {p_el:.2} W",
            600.0 * i_dc
        );
        let rest = 600.0 * i_dc - p_brake - p_cu;
        assert!(
            rest > 0.0 && rest < 0.05 * 600.0 * i_dc,
            "{label}: DC power minus brake power and copper loss = {rest:.2} W (expected a small positive remainder)"
        );
        match slip0 {
            None => slip0 = Some(slip),
            Some(s0) => assert!(rel(slip, s0) < 1e-3, "{label}: slip speed {slip:.4} vs baseline {s0:.4}"),
        }
    }
}

#[test]
#[ignore = "nonstandard perturbation suite - run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn staggered_wall_heat_buffer_energy_balance() {
    let mut e0: Option<f64> = None;
    for how in [Perturb::Baseline, Perturb::StepHalved, Perturb::StepDoubled, Perturb::Adaptive] {
        let p = perturbed("ref_ashp_frost_defrost", how);
        let r = run(&p, 0);
        let label = format!("ref_ashp_frost_defrost/{how:?}");
        assert_all_finite(&label, &r);
        assert_audit_not_fail(&label, &p, &r);
        let c = num(&p, "th_mass", "c");
        let t_start = num(&p, "th_mass", "T0");
        let e_heat = metric(&r, "Compressor", "heating energy") * 3.6e6; // kWh -> J
        let e_room = last(&r, "Load", "heat transferred");
        let t_end = last(&r, "Buffer", "temperature");
        let resid = e_heat - (e_room + c * (t_end - t_start));
        assert!(
            resid.abs() < 1e-4 * e_heat,
            "{label}: heating energy {e_heat:.4e} J vs heat to the room {e_room:.4e} J + stored {:.4e} J (residual {resid:.3e} J)",
            c * (t_end - t_start)
        );
        let (eh, ec, ei) = (
            metric(&r, "Compressor", "heating energy"),
            metric(&r, "Compressor", "cooling energy"),
            metric(&r, "Compressor", "energy input"),
        );
        let eta = num(&p, "ref_compressor", "eta_motor") * (1.0 - num(&p, "ref_compressor", "f_loss"));
        assert!(
            (eh - ec - eta * ei).abs() < 1e-4 * ei,
            "{label}: E_heating - E_cooling = {:.5} vs eta (1 - f_loss) E_input = {:.5}",
            eh - ec,
            eta * ei
        );
        match e0 {
            None => e0 = Some(e_heat),
            Some(b) => assert!(
                rel(e_heat, b) < 2e-2,
                "{label}: heating energy {e_heat:.4e} J vs baseline {b:.4e} J (defrost events move by a step)"
            ),
        }
    }
}

#[test]
#[ignore = "nonstandard perturbation suite - run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn staggered_liquid_pipe_wall_heat_action_reaction() {
    let mut q0: Option<f64> = None;
    for how in [Perturb::Baseline, Perturb::StepHalved, Perturb::StepDoubled, Perturb::Adaptive] {
        let p = perturbed("hyd_pipe_usercode_htc", how);
        let r = run(&p, 0);
        let label = format!("hyd_pipe_usercode_htc/{how:?}");
        assert_all_finite(&label, &r);
        assert_audit_not_fail(&label, &p, &r);
        for (pipe, wall) in [("Gnielinski", "WallGnielinski"), ("DittusBoelter", "WallDittusBoelter")] {
            let taken = last(&r, pipe, "heat from wall");
            let given = last(&r, wall, "heat flow in");
            assert!(taken > 100.0, "{label} {pipe}: the pipe takes only {taken:.2} W from the wall");
            assert!(rel(given, taken) < 1e-7, "{label} {pipe}: wall gives {given:.4} W, pipe takes {taken:.4} W");
        }
        let q = last(&r, "Gnielinski", "heat from wall");
        match q0 {
            None => q0 = Some(q),
            Some(b) => assert!(rel(q, b) < 1e-3, "{label}: steady pipe heat {q:.3} W vs baseline {b:.3} W"),
        }
    }
}

#[test]
#[ignore = "nonstandard perturbation suite - run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn staggered_refrigerant_heat_exchanger_and_compressor_balance() {
    // monobloc heat pump at the coldest rating point (defrost cycling): heat balance of the condenser and evaporator
    // interfaces and the first law of the compressor over the run
    for how in [Perturb::Baseline, Perturb::StepHalved, Perturb::StepDoubled, Perturb::Adaptive] {
        let p = perturbed("r290_monobloc_heat_pump_scop", how);
        let r = run(&p, 0);
        let label = format!("r290_monobloc_heat_pump_scop/{how:?}");
        assert_all_finite(&label, &r);
        let (qh, qc) = (channel(&r, "Compressor", "heating capacity"), channel(&r, "Compressor", "cooling capacity"));
        let (cond, evap) =
            (channel(&r, "BrazedPlateCond", "heat rejected"), channel(&r, "OutdoorCoil", "heat absorbed"));
        let scale = qh.iter().cloned().fold(0.0_f64, f64::max);
        assert!(scale > 1000.0, "{label}: heating capacity peaks at {scale:.1} W");
        for i in 0..qh.len() {
            assert!(
                (cond[i] - qh[i]).abs() < 1e-4 * scale,
                "{label} t = {}: condenser rejects {:.2} W, compressor heating capacity {:.2} W",
                r.time[i],
                cond[i],
                qh[i]
            );
            assert!(
                (evap[i] - qc[i]).abs() < 1e-4 * scale,
                "{label} t = {}: evaporator absorbs {:.2} W, compressor cooling capacity {:.2} W",
                r.time[i],
                evap[i],
                qc[i]
            );
        }
        let (eh, ec, ei) = (
            metric(&r, "Compressor", "heating energy"),
            metric(&r, "Compressor", "cooling energy"),
            metric(&r, "Compressor", "energy input"),
        );
        let eta = num(&p, "ref_compressor", "eta_motor") * (1.0 - num(&p, "ref_compressor", "f_loss"));
        assert!(
            (eh - ec - eta * ei).abs() < 1e-4 * ei,
            "{label}: E_heating - E_cooling = {:.5} vs eta (1 - f_loss) E_input = {:.5}",
            eh - ec,
            eta * ei
        );
    }

    // transcritical CO2 heat pump: gas cooler and evaporator against the compressor, first law with the shell loss
    for how in [Perturb::Baseline, Perturb::StepHalved, Perturb::StepDoubled, Perturb::Adaptive] {
        let p = perturbed("ref_co2_heat_pump", how);
        let r = run(&p, 0);
        let label = format!("ref_co2_heat_pump/{how:?}");
        assert_all_finite(&label, &r);
        let (qh, qc, sh) = (
            last(&r, "Compressor", "heating capacity"),
            last(&r, "Compressor", "cooling capacity"),
            last(&r, "Compressor", "shaft power"),
        );
        assert!(rel(last(&r, "GasCooler", "heat rejected"), qh) < 1e-5, "{label}: gas cooler heat vs heating capacity");
        assert!(
            rel(last(&r, "Evaporator", "heat absorbed"), qc) < 1e-5,
            "{label}: evaporator heat vs cooling capacity"
        );
        let w = (1.0 - num(&p, "ref_compressor", "f_loss")) * sh;
        assert!(
            (qh - qc - w).abs() < 1e-5 * sh,
            "{label}: Qh - Qc = {:.3} W vs (1 - f_loss) shaft power {w:.3} W",
            qh - qc
        );
    }
}
