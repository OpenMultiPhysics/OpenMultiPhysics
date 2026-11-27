//! `enable` input (function of time, 1 = on) of the DC Drive Controller and the V/Hz Controller, with the semantics
//! of the FOC Controller's: while it is 0 the drive is off. The DC drive then holds zero current (zero current
//! reference, speed loop reset) and the motor stays at rest although the speed reference asks for 1300 rpm; the
//! V/Hz drive outputs no voltage and no frequency. At the enable instant the drive starts and reaches its reference.

mod common;
use common::*;

fn set_enable(p: &mut Project, comp: &str, t_on: f64) {
    let id = p.components.iter().find(|c| c.name == comp).unwrap_or_else(|| panic!("component {comp}")).id;
    p.set(id, "enable", f(FnSpec::Step { t0: t_on, y0: 0.0, t1: t_on + 1e-4, y1: 1.0 }));
}

#[test]
fn dc_drive_is_off_until_enabled() {
    let mut p = demo_id("el_dc_reversing");
    set_enable(&mut p, "DriveCtrl", 0.5);
    p.study.t_end = 1.6;
    let r = run(&p, 0);
    let at = |t: f64| r.time.iter().position(|x| *x >= t).unwrap();
    let (rpm, iref, i) = (channel(&r, "Motor", "speed (rpm)"), channel(&r, "DriveCtrl", "current reference"), channel(&r, "Motor", "armature current"));
    // the speed reference is already ramping (≈ 1300 rpm at 0.5 s): nothing happens before the enable
    for k in 0..at(0.49) {
        assert!(rpm[k].abs() < 0.5, "speed {} rpm at {} s", rpm[k], r.time[k]);
        assert!(iref[k] == 0.0, "current reference {} A at {} s", iref[k], r.time[k]);
        assert!(i[k].abs() < 0.05, "current {} A at {} s", i[k], r.time[k]);
    }
    // enabled: the drive catches up with the ramp at its current limit (≈ 1.15 s) and holds the 3000 rpm
    // plateau of the reference (1.05 … 1.4 s)
    let w = rpm[at(1.3)];
    assert!((w - 3000.0).abs() < 10.0, "speed {w} rpm at 1.3 s");
    assert!(iref.iter().any(|a| a.abs() > 1.0), "the drive never delivers current");
}

#[test]
fn vhz_drive_outputs_nothing_until_enabled() {
    let mut p = demo_id("el_induction_vhz");
    set_enable(&mut p, "VHz", 1.0);
    let r = run(&p, 0);
    let at = |t: f64| r.time.iter().position(|x| *x >= t).unwrap();
    let (fs, vs, rpm) = (channel(&r, "VHz", "stator frequency"), channel(&r, "VHz", "voltage amplitude"), channel(&r, "Motor", "speed (rpm)"));
    for k in 0..at(0.99) {
        assert!(fs[k] == 0.0 && vs[k] == 0.0, "frequency {} Hz, voltage {} V at {} s", fs[k], vs[k], r.time[k]);
        assert!(rpm[k].abs() < 0.5, "speed {} rpm at {} s", rpm[k], r.time[k]);
    }
    // enabled at 1 s: the ramp (50 Hz/s) starts from zero again and reaches 50 Hz at 2 s
    assert!(fs[at(1.5)] > 20.0 && fs[at(1.5)] < 30.0, "frequency {} Hz at 1.5 s", fs[at(1.5)]);
    assert!((fs[at(2.4)] - 50.0).abs() < 0.5, "frequency {} Hz at 2.4 s", fs[at(2.4)]);
    assert!(rpm[at(2.4)] > 1000.0, "speed {} rpm", rpm[at(2.4)]);
}
