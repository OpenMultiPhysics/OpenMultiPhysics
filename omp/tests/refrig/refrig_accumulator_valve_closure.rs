//! A static refrigerant loop with a suction accumulator plus an orifice or thermostatic (TXV)
//! expansion valve over-determines the low-side pressure and must be rejected both by `validate()`
//! and during loop assembly (`Loop::check_closures`), rather than dropping one residual equation.

use crate::common::*;

const R134A: &str = "R-134a (Tillner-Roth EOS)";

fn loop_with_accumulator_and_valve(mode: &str) -> Project {
    let mut b = B::new("accum valve conflict", "");
    let comp = b.add(
        "ref_compressor",
        "Compressor",
        0.0,
        0.0,
        &[("fluid", ch(R134A)), ("disp", n(10.0)), ("rpm", f(FnSpec::Const { v: 3000.0 }))],
    );
    let cond = b.add(
        "ref_condenser",
        "Condenser",
        200.0,
        0.0,
        &[("ua", n(120.0)), ("flow", n(0.25)), ("cp", n(1006.0)), ("T_in", f(FnSpec::Const { v: 308.15 }))],
    );
    let valve = b.add("ref_valve", "Valve", 400.0, 0.0, &[("mode", ch(mode))]);
    let evap = b.add(
        "ref_evaporator",
        "Evaporator",
        400.0,
        200.0,
        &[("ua", n(150.0)), ("flow", n(0.15)), ("cp", n(1006.0)), ("T_in", f(FnSpec::Const { v: 300.0 }))],
    );
    let acc = b.add("ref_accumulator", "Accumulator", 200.0, 200.0, &[]);
    b.con(comp, "out", cond, "in");
    b.con(cond, "out", valve, "in");
    b.con(valve, "out", evap, "in");
    b.con(evap, "out", acc, "in");
    b.con(acc, "out", comp, "in");
    b.p.study.kind = StudyKind::Static;
    b.p.study.gravity = [0.0; 3];
    b.p
}

#[test]
fn static_loop_with_accumulator_and_orifice_or_txv_fails_cleanly() {
    for mode in ["Fixed orifice / capillary tube", "Thermostatic (superheat setpoint)"] {
        let p = loop_with_accumulator_and_valve(mode);
        let errs = validation_errors(&p);
        assert!(!errs.is_empty(), "{mode}: expected validation error, got none");
        let r = run_case(&p, 0, &AtomicBool::new(false), &mut |_| {});
        assert!(r.error.is_some(), "{mode}: expected run_case error, got none");
        // Even if validation is bypassed via direct assembly, Loop::check_closures must reject it
        let asm = omp::assemble::assemble(&p, 0);
        assert!(asm.is_err(), "{mode}: expected assemble error when bypassing validation");
    }
}
