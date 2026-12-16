//! Hydrodynamic torque converter (ChShaftsTorqueConverter): the impeller torque follows the capacity-factor law
//! K(SR) = ω_in / √T_in, so T_in = −(ω_in / K(SR))², and the turbine torque is T_out = TR(SR)·|T_in|, both from piecewise
//! linear curves of the speed ratio SR = ω_out / ω_in (stator at rest). The converter dissipates power, its efficiency
//! is η = P_out / P_in = TR(SR)·SR < 1 (and the stator takes −T_in − T_out). Source: the standard
//! capacity-factor / torque-ratio converter model (as documented for ChShaftsTorqueConverter: K = input speed / √(input
//! torque), TR = output torque / input torque); the curves are given below and interpolated linearly by hand.
//!
//! Curves: K = (0: 15, 0.25: 15, 0.5: 15.5, 0.75: 17, 0.9: 26, 1: 1000) rad/s/√(N·m); TR = (0: 2, 0.25: 1.8, 0.5: 1.5, 0.75: 1.15,
//! 1: 1). Impeller held at ω_in = 150 rad/s by a speed motor, turbine by another motor at SR·ω_in:
//!   SR = 0   (stall): K = 15, TR = 2 → T_in = −100 N·m, T_out = 200 N·m (torque multiplication 2);
//!   SR = 0.6: K = 15.5 + 0.4·1.5 = 16.1, TR = 1.5 − 0.4·0.35 = 1.36 → T_in = −86.80, T_out = 118.05 N·m;
//!   SR = 0.9: K = 26, TR = 1.15 − 0.6·0.15 = 1.06 → T_in = −33.28, T_out = 35.28 N·m.
//! Tolerance 1e-3: the law is algebraic at the imposed speeds; the speed ratio read back is exact.

use crate::common::*;

const W_IN: f64 = 150.0;

fn curve_k(sr: f64) -> f64 {
    let pts = [[0.0, 15.0], [0.25, 15.0], [0.5, 15.5], [0.75, 17.0], [0.9, 26.0], [1.0, 1000.0]];
    interp(&pts, sr)
}

fn curve_tr(sr: f64) -> f64 {
    let pts = [[0.0, 2.0], [0.25, 1.8], [0.5, 1.5], [0.75, 1.15], [1.0, 1.0]];
    interp(&pts, sr)
}

fn interp(pts: &[[f64; 2]], x: f64) -> f64 {
    for w in pts.windows(2) {
        if x >= w[0][0] && x <= w[1][0] {
            return w[0][1] + (w[1][1] - w[0][1]) * (x - w[0][0]) / (w[1][0] - w[0][0]);
        }
    }
    panic!("x = {x} outside the table");
}

fn converter(sr: f64) -> Project {
    let mut bld = B::new("torque converter", "");
    let imp = bld.add("shaft", "Impeller", 0.0, 0.0, &[("inertia", n(0.1)), ("speed0", n(W_IN))]);
    let tur = bld.add("shaft", "Turbine", 200.0, 0.0, &[("inertia", n(0.1)), ("speed0", n(sr * W_IN))]);
    let k =
        FnSpec::Table { pts: vec![[0.0, 15.0], [0.25, 15.0], [0.5, 15.5], [0.75, 17.0], [0.9, 26.0], [1.0, 1000.0]] };
    let tr = FnSpec::Table { pts: vec![[0.0, 2.0], [0.25, 1.8], [0.5, 1.5], [0.75, 1.15], [1.0, 1.0]] };
    let tc = bld.add("torque_converter", "TC", 100.0, 0.0, &[("capacity", f(k)), ("torque_ratio", f(tr))]);
    let m1 = bld.add("motor_speed", "DriveI", 0.0, 100.0, &[("speed", f(FnSpec::Const { v: W_IN }))]);
    let m2 = bld.add("motor_speed", "DriveT", 200.0, 100.0, &[("speed", f(FnSpec::Const { v: sr * W_IN }))]);
    bld.con(tc, "impeller", imp, "shaft");
    bld.con(tc, "turbine", tur, "shaft");
    bld.con(m1, "out", imp, "shaft");
    bld.con(m2, "out", tur, "shaft");
    let mut p = bld.p;
    p.study.t_end = 0.1;
    p.study.dt = 1e-3;
    p.study.out_dt = 0.01;
    p
}

#[test]
fn torque_converter_curve() {
    for sr in [0.0f64, 0.6, 0.9] {
        let r = run(&converter(sr), 0);
        let (t_in, t_out) = (last(&r, "TC", "impeller torque"), last(&r, "TC", "turbine torque"));
        let ratio = last(&r, "TC", "speed ratio");
        let (k, tr) = (curve_k(sr), curve_tr(sr));
        let t_in_exact = -(W_IN / k).powi(2);
        let t_out_exact = tr * t_in_exact.abs();
        assert!((ratio - sr).abs() < 1e-6, "SR = {sr}: speed ratio {ratio}");
        assert!(rel(t_in, t_in_exact) < 1e-3, "SR = {sr}: impeller torque {t_in} vs −(ω/K)² = {t_in_exact}");
        assert!(rel(t_out, t_out_exact) < 1e-3, "SR = {sr}: turbine torque {t_out} vs TR·|T_in| = {t_out_exact}");
        // power: the converter dissipates, η = TR·SR < 1
        let p_in = -t_in * W_IN;
        let p_out = t_out * sr * W_IN;
        if sr > 0.0 {
            assert!(rel(p_out / p_in, tr * sr) < 1e-3, "SR = {sr}: efficiency {} vs TR·SR = {}", p_out / p_in, tr * sr);
        }
        assert!(p_out < p_in, "SR = {sr}: output power {p_out} W exceeds input power {p_in} W");
    }
}
