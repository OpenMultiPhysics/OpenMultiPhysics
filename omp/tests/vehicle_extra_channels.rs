//! Additional vehicle channels: chassis roll / pitch rate (the vehicle at rest on flat ground has none, a
//! steering vehicle rolls), per-wheel tire camber and deflection (a loaded tire is deflected: the vertical
//! load over the deflection is a plausible tire stiffness), and the torque converter of the HMMWV automatic
//! transmission (slippage = 1 − output speed / engine speed).

mod common;
use common::*;

#[test]
fn vehicle_extra_channels() {
    if std::env::var("OMP_SKIP_SLOW").is_ok() {
        return;
    }
    let mut bld = B::new("HMMWV channels", "");
    let v = bld.add("vehicle_wheeled", "HMMWV", 300.0, 100.0, &[("model", ch("HMMWV (full)")), ("tire", ch("TMeasy")), ("drive", ch("AWD")), ("init_pos", v3(0.0, 0.0, 0.7))]);
    let t = bld.add("vehicle_terrain", "Road", 100.0, 250.0, &[("type", ch("Rigid box patch")), ("length", n(400.0)), ("width", n(40.0))]);
    let d = bld.add(
        "vehicle_driver",
        "Driver",
        500.0,
        250.0,
        &[("throttle", f(FnSpec::Step { t0: 0.2, y0: 0.0, t1: 0.6, y1: 0.7 })), ("steering", f(FnSpec::Step { t0: 2.0, y0: 0.0, t1: 2.5, y1: 0.5 }))],
    );
    bld.con(t, "vehicle", v, "systems");
    bld.con(d, "vehicle", v, "systems");
    let mut p = bld.p;
    p.study.t_end = 4.0;
    p.study.dt = 2e-3;
    p.study.out_dt = 0.02;
    let r = run(&p, 0);
    // roll rate: a vehicle that steers while driving rolls (and pitches under acceleration)
    let roll = channel(&r, "HMMWV", "roll rate");
    let pitch = channel(&r, "HMMWV", "pitch rate");
    assert!(roll.iter().all(|v| v.is_finite()) && roll.iter().cloned().fold(0.0, |a: f64, v| a.max(v.abs())) > 1e-3, "roll rate");
    assert!(pitch.iter().cloned().fold(0.0, |a: f64, v| a.max(v.abs())) > 1e-3, "pitch rate");
    // tires: nearly upright, deflected under load
    for w in ["wheel 1L", "wheel 1R", "wheel 2L", "wheel 2R"] {
        let camber = channel(&r, "HMMWV", &format!("{w} camber angle"));
        assert!(camber.iter().all(|c| c.abs() < 0.1), "{w} camber {:?}", camber.iter().cloned().fold(0.0, f64::max));
        let defl = channel(&r, "HMMWV", &format!("{w} tire deflection"));
        let fz = channel(&r, "HMMWV", &format!("{w} tire force Fz"));
        let k = 20; // settled, still before the steering input
        assert!(defl[k] > 0.0 && defl[k] < 0.1, "{w} deflection {} m", defl[k]);
        // tire stiffness 0.1 .. 3 MN/m (HMMWV TMeasy ≈ 0.4 MN/m)
        let stiff = fz[k] / defl[k];
        assert!(stiff > 1e5 && stiff < 3e6, "{w}: Fz {} N over deflection {} m", fz[k], defl[k]);
    }
    // torque converter (HMMWV: automatic transmission with a converter)
    let slip = channel(&r, "HMMWV", "torque converter slippage");
    let w_out = channel(&r, "HMMWV", "torque converter output speed");
    let w_eng = channel(&r, "HMMWV", "engine speed");
    let t_in = channel(&r, "HMMWV", "torque converter input torque");
    assert!(t_in.iter().cloned().fold(0.0, |a: f64, v| a.max(v.abs())) > 1.0, "converter input torque");
    for i in (30..slip.len()).step_by(10) {
        if w_eng[i] > 100.0 {
            assert!((slip[i] - (1.0 - w_out[i] / w_eng[i])).abs() < 0.05, "slippage {} vs 1 − {}/{}", slip[i], w_out[i], w_eng[i]);
        }
    }
}
