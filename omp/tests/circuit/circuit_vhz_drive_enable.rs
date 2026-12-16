//! `enable` input (function of time, 1 = on) of the V/Hz Controller (example `el_induction_vhz`), with the semantics of
//! the FOC Controller's: while it is 0 the drive is off, i.e. the V/Hz drive outputs no voltage and no frequency and the
//! motor stays at rest. At the enable instant (1 s) the frequency ramp (50 Hz/s) starts from zero again: about 25 Hz
//! at 1.5 s (20 … 30 Hz accepted) and 50 Hz at 2 s (50 ± 0.5 Hz at 2.4 s), with the motor above 1000 rpm.

use crate::common::*;

#[test]
fn vhz_drive_outputs_nothing_until_enabled() {
    let mut p = demo_id("el_induction_vhz");
    set_drive_enable(&mut p, "VHz", 1.0);
    let r = run(&p, 0);
    let at = |t: f64| r.time.iter().position(|x| *x >= t).unwrap();
    let (fs, vs, rpm) = (
        channel(&r, "VHz", "stator frequency"),
        channel(&r, "VHz", "voltage amplitude"),
        channel(&r, "Motor", "speed (rpm)"),
    );
    for k in 0..at(0.99) {
        assert!(fs[k] == 0.0 && vs[k] == 0.0, "frequency {} Hz, voltage {} V at {} s", fs[k], vs[k], r.time[k]);
        assert!(rpm[k].abs() < 0.5, "speed {} rpm at {} s", rpm[k], r.time[k]);
    }
    // enabled at 1 s: the ramp (50 Hz/s) starts from zero again and reaches 50 Hz at 2 s
    assert!(fs[at(1.5)] > 20.0 && fs[at(1.5)] < 30.0, "frequency {} Hz at 1.5 s", fs[at(1.5)]);
    assert!((fs[at(2.4)] - 50.0).abs() < 0.5, "frequency {} Hz at 2.4 s", fs[at(2.4)]);
    assert!(rpm[at(2.4)] > 1000.0, "speed {} rpm", rpm[at(2.4)]);
}
