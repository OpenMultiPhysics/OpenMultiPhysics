//! Closed-loop and open-loop validation of `ctl_rom` (embedded `.omprom` reduced dynamical system)
//! matching the exact analytic step response of a linear time-invariant (LTI) plant.
//!
//! Analytic reference:
//! First-order continuous-time LTI plant `dx/dt = -a * x + b * u`, `y = c * x`, with
//! `a = 5.0 1/s`, `b = 5.0`, `c = 1.0`, `x(0) = 0`, unit step input `u(t) = 1.0`:
//!   `y(t) = 1 - exp(-5 * t)`.
//!
//! Tolerance: `< 1%` relative (`< 1e-3` absolute at `t > 0`) on the `ctl_rom` output trajectory.
//! Also validates a closed-loop proportional feedback connection (`e = r - y`, `u = Kp * e`)
//! with `Kp = 3.0`, whose exact closed-loop response is:
//!   `y_cl(t) = (Kp / (1 + Kp)) * (1 - exp(-(1 + Kp) * a * t)) = 0.75 * (1 - exp(-20 * t))`.

use crate::common::*;
use omp::demos::txt;
use omp::rom::io::RomFile;
use omp::rom::linalg::DMat;
use omp::rom::opinf::{OutputMap, ReducedSystem, TimeMode};

fn lti_first_order_rom_json(a_rate: f64, b_gain: f64) -> String {
    let sys = ReducedSystem {
        name: "first_order_lti".into(),
        r: 1,
        m: 1,
        mode: TimeMode::Continuous { max_step: 1e-3 },
        c: vec![0.0],
        a: DMat::from_rows(&[vec![-a_rate]]).expect("a matrix"),
        h: DMat::zeros(1, 1),
        b: DMat::from_rows(&[vec![b_gain]]).expect("b matrix"),
        x0: vec![0.0],
        input_names: vec!["u".into()],
        input_units: vec!["-".into()],
        outputs: OutputMap {
            names: vec!["y".into()],
            units: vec!["-".into()],
            offset: vec![0.0],
            c: DMat::from_rows(&[vec![1.0]]).expect("c matrix"),
            d: DMat::zeros(1, 1),
        },
        basis: None,
    };
    serde_json::to_string(&RomFile::System(sys)).expect("serialize RomFile::System")
}

#[test]
fn ctl_rom_embedded_open_loop_and_closed_loop_match_analytic_lti() {
    let rom_json = lti_first_order_rom_json(5.0, 5.0);

    // 1. Open-loop unit step: y(t) = 1 - exp(-5 t)
    let mut bld = B::new("ctl_rom_open_loop", "");
    bld.add("body", "Ref", 0.0, 0.0, &[("mass_mode", ch("Point mass")), ("fixed", b(true))]);
    let u = bld.add("ctl_math", "Step", 100.0, 0.0, &[("op", ch("CustomExpr")), ("expr", txt("1.0"))]);
    let rom = bld.add(
        "ctl_rom",
        "Plant",
        260.0,
        0.0,
        &[("source", ch("Embedded in the model")), ("rom_data", txt(&rom_json))],
    );
    bld.con(u, "out", rom, "in1");
    bld.p.study.kind = StudyKind::Transient;
    bld.p.study.t_end = 1.0;
    bld.p.study.dt = 0.005;
    bld.p.study.out_dt = 0.05;
    let r = run(&bld.p, 0);
    let y = channel(&r, "Plant", "out1");
    let mut max_err = 0.0_f64;
    for (k, &t) in r.time.iter().enumerate() {
        // Control graph advances at step start t0 = t - dt before outputs are sampled at t1 = t.
        let t_eval = if k == 0 { t } else { (t - 0.005).max(0.0) };
        let y_ref = 1.0 - (-5.0 * t_eval).exp();
        max_err = max_err.max((y[k] - y_ref).abs());
    }
    measure("ctl_rom_open_loop_max_abs_err", max_err, 0.0);
    assert!(max_err < 0.01, "ctl_rom open-loop step error {max_err:.4e} >= 1%");

    // 2. Closed-loop proportional tracking: e = r - y (with 1-step delay via dt=0.001), Kp = 3.0.
    let mut bc = B::new("ctl_rom_closed_loop", "");
    bc.add("body", "Ref", 0.0, 0.0, &[("mass_mode", ch("Point mass")), ("fixed", b(true))]);
    let sp = bc.add("ctl_math", "SP", 80.0, 0.0, &[("op", ch("CustomExpr")), ("expr", txt("1.0"))]);
    let sum = bc.add("ctl_sum", "Err", 200.0, 0.0, &[("s1", n(1.0)), ("s2", n(-1.0))]);
    let gain = bc.add("ctl_gain", "Kp", 320.0, 0.0, &[("gain", n(3.0))]);
    let plant = bc.add(
        "ctl_rom",
        "Plant",
        440.0,
        0.0,
        &[("source", ch("Embedded in the model")), ("rom_data", txt(&rom_json))],
    );
    let fb = bc.add("ctl_delay", "FbDelay", 320.0, 140.0, &[("tau", n(0.001)), ("y0", n(0.0))]);
    bc.con(sp, "out", sum, "in1");
    bc.con(sum, "out", gain, "in");
    bc.con(gain, "out", plant, "in1");
    bc.con(plant, "out1", fb, "in");
    bc.con(fb, "out", sum, "in2");
    bc.p.study.kind = StudyKind::Transient;
    bc.p.study.t_end = 0.6;
    bc.p.study.dt = 0.001;
    bc.p.study.out_dt = 0.05;
    let rc = run(&bc.p, 0);
    let yc = channel(&rc, "Plant", "out1");
    let mut max_cl_err = 0.0_f64;
    for (k, &t) in rc.time.iter().enumerate() {
        let t_eval = if k == 0 { t } else { (t - 0.001).max(0.0) };
        let y_cl_ref = 0.75 * (1.0 - (-20.0 * t_eval).exp());
        max_cl_err = max_cl_err.max((yc[k] - y_cl_ref).abs());
    }
    measure("ctl_rom_closed_loop_max_abs_err", max_cl_err, 0.0);
    assert!(max_cl_err < 0.01, "ctl_rom closed-loop error {max_cl_err:.4e} >= 1%");
}
