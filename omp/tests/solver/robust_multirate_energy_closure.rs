//! Energy closure under multi-rate co-simulation: halving the sub-step of the thermal, liquid and refrigerant networks
//! (`CustomMultiRate`) must neither break an energy balance nor move the result beyond the time discretization.
//!
//! Balances checked in the baseline (fixed step) run and in the multi-rate run:
//!   - Pipe wall (`hyd_pipe_usercode_htc`, two pipes with the Gnielinski and the Dittus-Boelter heat transfer
//!     correlation, 300 K fluid, 305 K wall): the heat the wall node gives up equals the heat the pipe takes from it
//!     (action = reaction on the heat interface), to 1e-4 relative; the heat flows are about 1.6 kW.
//!   - Compressor (`ref_ashp_frost_defrost`, `r290_monobloc_heat_pump_scop` case 0): the first law of the refrigerant
//!     over the run, `E_heating - E_cooling = eta_motor (1 - f_loss) E_input` (the refrigerant gains the shaft power
//!     the motor delivers, less the shell loss), to 1e-4 relative of `E_input` (measured 2e-6).
//! Agreement of the multi-rate run with the fixed-step run:
//!   - the smooth pipe heat flows agree to 1e-4 relative (measured 1e-6: the sub-step only refines a smooth ramp);
//!   - the heat pump metrics are integrals over a cycling compressor with defrost events that switch on step
//!     boundaries, so a different sub-step moves an event by one step: the metrics differ by up to 0.27 % (measured),
//!     the bound is 1 % (the former opt-in check allowed 5 %). Signs must agree.
//! Run time: eight short runs (2 s in release mode).

use crate::common::*;
use omp::model::SteppingMode;

fn num(p: &Project, kind: &str, key: &str) -> f64 {
    let c = p.components.iter().find(|c| c.kind == kind).unwrap_or_else(|| panic!("no {kind}"));
    match c.params.get(key) {
        Some(Value::Num(x)) => *x,
        other => panic!("{kind}.{key} is not a number: {other:?}"),
    }
}

fn multirate(p: &Project, thermal: bool, hyd: bool, refrig: bool) -> Project {
    let mut q = p.clone();
    let dt = q.study.dt;
    q.study.substeps.mode = SteppingMode::CustomMultiRate;
    if thermal {
        q.study.substeps.thermal_dt = 0.5 * dt;
    }
    if hyd {
        q.study.substeps.hyd_dt = 0.5 * dt;
    }
    if refrig {
        q.study.substeps.refrig_dt = 0.5 * dt;
    }
    q
}

/// First law of the compressor over a run, from its energy metrics.
fn assert_compressor_first_law(label: &str, p: &Project, r: &CaseResult) {
    let (eh, ec, ei) = (
        metric(r, "Compressor", "heating energy"),
        metric(r, "Compressor", "cooling energy"),
        metric(r, "Compressor", "energy input"),
    );
    let eta = num(p, "ref_compressor", "eta_motor") * (1.0 - num(p, "ref_compressor", "f_loss"));
    assert!(ei > 0.0, "{label}: the compressor consumed no energy");
    assert!(
        (eh - ec - eta * ei).abs() < 1e-4 * ei,
        "{label}: E_heating - E_cooling = {:.5} vs eta (1 - f_loss) E_input = {:.5}",
        eh - ec,
        eta * ei
    );
}

/// Multi-rate result agrees with the fixed-step one within `tol` relative, with the same sign.
fn assert_agree(label: &str, mr: f64, fixed: f64, tol: f64) {
    assert_eq!(mr.signum(), fixed.signum(), "{label}: sign flipped ({mr:.4} vs {fixed:.4})");
    assert!(
        rel(mr, fixed) < tol,
        "{label}: multi-rate {mr:.5} vs fixed {fixed:.5} (rel {:.2e} > {tol:.0e})",
        rel(mr, fixed)
    );
}

#[test]
fn multirate_stepping_keeps_the_energy_balances() {
    // 1. pipe wall heat transfer
    {
        let p0 = demo_id("hyd_pipe_usercode_htc");
        let r0 = run(&p0, 0);
        let p1 = multirate(&p0, true, true, false);
        let r1 = run(&p1, 0);
        for (label, r) in [("fixed", &r0), ("multi-rate", &r1)] {
            for (pipe, wall) in [("Gnielinski", "WallGnielinski"), ("DittusBoelter", "WallDittusBoelter")] {
                let from_wall = last(r, pipe, "heat from wall");
                let wall_gives = last(r, wall, "heat flow in");
                assert!(
                    from_wall > 100.0,
                    "htc/{label} {pipe}: pipe takes {from_wall:.2} W from the wall, expected about 1.6 kW"
                );
                assert!(
                    rel(wall_gives, from_wall) < 1e-4,
                    "htc/{label} {pipe}: wall gives {wall_gives:.3} W, pipe takes {from_wall:.3} W"
                );
            }
        }
        for (comp, name) in [("Gnielinski", "heat from wall"), ("DittusBoelter", "heat from wall")] {
            assert_agree(&format!("htc {comp}/{name}"), last(&r1, comp, name), last(&r0, comp, name), 1e-4);
        }
    }

    // 2. air-source heat pump with frosting and defrost
    {
        let p0 = demo_id("ref_ashp_frost_defrost");
        let r0 = run(&p0, 0);
        let p1 = multirate(&p0, true, false, true);
        let r1 = run(&p1, 0);
        assert_compressor_first_law("ashp fixed", &p0, &r0);
        assert_compressor_first_law("ashp multi-rate", &p1, &r1);
        for (comp, name) in [
            ("Load", "average heat flow"),
            ("Compressor", "heating energy"),
            ("Compressor", "energy input"),
            ("Compressor", "mean COP heating"),
        ] {
            assert_agree(&format!("ashp {comp}/{name}"), metric(&r1, comp, name), metric(&r0, comp, name), 1e-2);
        }
    }

    // 3. monobloc R-290 heat pump at the coldest rating point (case 0, with defrost)
    {
        let p0 = demo_id("r290_monobloc_heat_pump_scop");
        let r0 = run(&p0, 0);
        let p1 = multirate(&p0, true, true, true);
        let r1 = run(&p1, 0);
        assert_compressor_first_law("r290 fixed", &p0, &r0);
        assert_compressor_first_law("r290 multi-rate", &p1, &r1);
        for (comp, name) in [
            ("BuildingLoad", "average heat flow"),
            ("Compressor", "heating energy"),
            ("Compressor", "energy input"),
            ("Compressor", "mean COP heating"),
        ] {
            assert_agree(&format!("r290 {comp}/{name}"), metric(&r1, comp, name), metric(&r0, comp, name), 1e-2);
        }
    }
}
