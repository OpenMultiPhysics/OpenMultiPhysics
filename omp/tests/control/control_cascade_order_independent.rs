//! A cascade of controllers gives the same result whatever the order of the components in the model.
//!
//! Controller A (K_p = 2) measures a shaft speed (set-point 10 rad/s, drives torque source "Aux"); controller B
//! (K_p = 3, set-point 30) measures A's output and drives torque source "Drive" on the same shaft. At t = 0 the
//! speed is 0, so u_A = 2·10 = 20 and u_B = 3·(30 − 20) = 30. Controllers are ordered topologically (A before B)
//! whatever the insertion order: B sees A's present sample, so its measurement equals A's output at every output
//! instant and the two insertion orders give identical channels. In model order B first, B would measure A's
//! previous sample (one step of delay: u_B(0) = 3·30 = 90).

use crate::common::*;

fn cascade(b_first: bool) -> CaseResult {
    let mut b = B::new("cascade", "");
    let sh = b.add("shaft", "Wheel", 300.0, 0.0, &[("inertia", n(1.0))]);
    let drag = b.add("torsion_spring", "Drag", 300.0, 150.0, &[("k", n(0.0)), ("c", n(0.5))]);
    let drive = b.add("torque_source", "Drive", 100.0, 0.0, &[("torque", f(FnSpec::Const { v: 0.0 }))]);
    let aux = b.add("torque_source", "Aux", 100.0, 150.0, &[("torque", f(FnSpec::Const { v: 0.0 }))]);
    let a_attrs: Vec<(&str, Value)> = vec![
        ("meas", pid_text("Wheel | speed")),
        ("sp", f(FnSpec::Const { v: 10.0 })),
        ("target", pid_text("Aux | torque")),
        ("kp", n(2.0)),
        ("ki", n(0.0)),
        ("u_min", n(-100.0)),
        ("u_max", n(100.0)),
    ];
    let b_attrs: Vec<(&str, Value)> = vec![
        ("meas", pid_text("CtlA | output")),
        ("sp", f(FnSpec::Const { v: 30.0 })),
        ("target", pid_text("Drive | torque")),
        ("kp", n(3.0)),
        ("ki", n(0.0)),
        ("u_min", n(-100.0)),
        ("u_max", n(100.0)),
    ];
    if b_first {
        b.add("ctl_pid", "CtlB", 0.0, -150.0, &b_attrs);
        b.add("ctl_pid", "CtlA", 0.0, -300.0, &a_attrs);
    } else {
        b.add("ctl_pid", "CtlA", 0.0, -300.0, &a_attrs);
        b.add("ctl_pid", "CtlB", 0.0, -150.0, &b_attrs);
    }
    b.con(drive, "out", sh, "shaft");
    b.con(aux, "out", sh, "shaft");
    b.con(drag, "A", sh, "shaft");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 0.3;
    p.study.dt = 0.01;
    p.study.out_dt = 0.01;
    run(&p, 0)
}

#[test]
fn cascade_result_does_not_depend_on_insertion_order() {
    let (ab, ba) = (cascade(false), cascade(true));
    for (comp, name) in [("CtlA", "output"), ("CtlB", "measurement"), ("CtlB", "output"), ("Wheel", "speed")] {
        let (x, y) = (channel(&ab, comp, name), channel(&ba, comp, name));
        assert_eq!(x.len(), y.len());
        for k in 0..x.len() {
            assert!(
                (x[k] - y[k]).abs() < 1e-12 * (1.0 + x[k].abs()),
                "{comp}:{name} sample {k}: {} (A first) vs {} (B first)",
                x[k],
                y[k]
            );
        }
    }
    for r in [&ab, &ba] {
        let (ua, mb, ub) =
            (channel(r, "CtlA", "output"), channel(r, "CtlB", "measurement"), channel(r, "CtlB", "output"));
        assert!(
            (ua[0] - 20.0).abs() < 1e-12 && (ub[0] - 30.0).abs() < 1e-12,
            "t = 0: u_A = {}, u_B = {} vs 20, 30",
            ua[0],
            ub[0]
        );
        for k in 0..ua.len() {
            assert!(
                (mb[k] - ua[k]).abs() < 1e-12 * (1.0 + ua[k].abs()),
                "sample {k}: B measures {} but A outputs {}",
                mb[k],
                ua[k]
            );
        }
    }
}
