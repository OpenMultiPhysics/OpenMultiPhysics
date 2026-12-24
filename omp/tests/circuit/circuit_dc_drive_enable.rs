//! `enable` input (function of time, 1 = on) of the DC Drive Controller (example `el_dc_reversing`), with the semantics
//! of the FOC Controller's: while it is 0 the drive is off. The DC drive then holds zero current (zero current
//! reference, speed loop reset) and the motor stays at rest although the speed reference asks for 1300 rpm (the
//! reference ramps to 1300 rpm at 0.5 s). At the enable instant (0.5 s) the drive starts, catches up with the ramp at its
//! current limit (≈ 1.15 s) and holds the 3000 rpm plateau of the reference (1.05 … 1.4 s) to 10 rpm.

use crate::common::*;

#[test]
fn dc_drive_is_off_until_enabled() {
    let mut p = demo_id("el_dc_reversing");
    set_drive_enable(&mut p, "DriveCtrl", 0.5);
    p.study.t_end = 1.6;
    let r = run(&p, 0);
    let at = |t: f64| r.time.iter().position(|x| *x >= t).unwrap();
    let (rpm, iref, i) = (
        channel(&r, "Motor", "speed (rpm)"),
        channel(&r, "DriveCtrl", "current reference"),
        channel(&r, "Motor", "armature current"),
    );
    // the speed reference is already ramping (≈ 1300 rpm at 0.5 s): nothing happens before the enable
    for k in 0..at(0.49) {
        assert_abs_below(rpm[k], 0.0, 0.5, &format!("speed at {} s [rpm]", r.time[k]));
        assert!(iref[k] == 0.0, "current reference {} A at {} s", iref[k], r.time[k]);
        assert_abs_below(i[k], 0.0, 0.05, &format!("current at {} s [A]", r.time[k]));
    }
    // enabled: the drive catches up with the ramp at its current limit (≈ 1.15 s) and holds the 3000 rpm
    // plateau of the reference (1.05 … 1.4 s)
    let w = rpm[at(1.3)];
    assert_abs_below(w, 3000.0, 10.0, "speed at 1.3 s [rpm]");
    assert!(iref.iter().any(|a| a.abs() > 1.0), "the drive never delivers current");
}
