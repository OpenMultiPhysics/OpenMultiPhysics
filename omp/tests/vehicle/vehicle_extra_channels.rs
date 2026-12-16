//! Additional vehicle channels: chassis roll / pitch rate (the vehicle at rest on flat ground has none, a
//! steering vehicle rolls), per-wheel tire camber and deflection (a loaded tire is deflected: the vertical
//! load over the deflection is a plausible tire stiffness), and the torque converter of the HMMWV automatic
//! transmission (slippage = 1 − output speed / engine speed).

use crate::common::*;

#[test]
fn vehicle_extra_channels() {
    if std::env::var("OMP_SKIP_SLOW").is_ok() {
        return;
    }
    let mut bld = B::new("HMMWV channels", "");
    let v = bld.add(
        "vehicle_wheeled",
        "HMMWV",
        300.0,
        100.0,
        &[("model", ch("HMMWV (full)")), ("tire", ch("TMeasy")), ("drive", ch("AWD")), ("init_pos", v3(0.0, 0.0, 0.7))],
    );
    let t = bld.add(
        "vehicle_terrain",
        "Road",
        100.0,
        250.0,
        &[("type", ch("Rigid box patch")), ("length", n(400.0)), ("width", n(40.0))],
    );
    let d = bld.add(
        "vehicle_driver",
        "Driver",
        500.0,
        250.0,
        &[
            ("throttle", f(FnSpec::Step { t0: 0.2, y0: 0.0, t1: 0.6, y1: 0.7 })),
            ("steering", f(FnSpec::Step { t0: 2.0, y0: 0.0, t1: 2.5, y1: 0.5 })),
        ],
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
    assert!(
        roll.iter().all(|v| v.is_finite()) && roll.iter().cloned().fold(0.0, |a: f64, v| a.max(v.abs())) > 1e-3,
        "roll rate"
    );
    assert!(pitch.iter().cloned().fold(0.0, |a: f64, v| a.max(v.abs())) > 1e-3, "pitch rate");
    // tires: nearly upright, deflected under load; vertical axle load sum equals vehicle weight mg within 2 %
    let k = 75; // t = 1.50 s: vertically settled on straight ground, before steering input at t = 2.0 s
    let mut fz_sum = vec![0.0; r.time.len()];
    for w in ["wheel 1L", "wheel 1R", "wheel 2L", "wheel 2R"] {
        let camber = channel(&r, "HMMWV", &format!("{w} camber angle"));
        assert!(camber.iter().all(|c| c.abs() < 0.1), "{w} camber {:?}", camber.iter().cloned().fold(0.0, f64::max));
        let defl = channel(&r, "HMMWV", &format!("{w} tire deflection"));
        let fz = channel(&r, "HMMWV", &format!("{w} tire force Fz"));
        for i in 0..fz_sum.len() {
            fz_sum[i] += fz[i];
        }
        assert!(defl[k] > 0.0 && defl[k] < 0.1, "{w} deflection {} m", defl[k]);
        // HMMWV TMeasy vertical stiffness ≈ 0.4 MN/m
        let stiff = fz[k] / defl[k];
        assert!(
            (0.25e6..=0.65e6).contains(&stiff),
            "{w}: stiffness {stiff} N/m (Fz {} N over deflection {} m)",
            fz[k],
            defl[k]
        );
    }
    let fz_mean = fz_sum[50..=90].iter().sum::<f64>() / 41.0;
    let weight = 2573.14 * 9.81; // full HMMWV mass 2573.14 kg (25.24 kN)
    assert!(rel(fz_mean, weight) < 0.02, "axle vertical load sum {fz_mean} N vs mg {weight} N");
    // torque converter (HMMWV: automatic transmission with a converter):
    // Chrono's ChShaftsTorqueConverter measures slippage relative to the chassis-coupled transmission block
    // (angular velocity = chassis roll rate) and exchanges motorshaft speed with ChEngineShafts via 1-step
    // (dt = 2 ms) explicit synchronization, giving an O(dt * alpha / w_eng) ~ 1.3e-3 lag during acceleration
    let slip = channel(&r, "HMMWV", "torque converter slippage");
    let w_out = channel(&r, "HMMWV", "torque converter output speed");
    let w_eng = channel(&r, "HMMWV", "engine speed");
    let t_in = channel(&r, "HMMWV", "torque converter input torque");
    assert!(t_in.iter().cloned().fold(0.0, |a: f64, v| a.max(v.abs())) > 1.0, "converter input torque");
    for i in (30..slip.len()).step_by(10) {
        if w_eng[i] > 100.0 {
            let expected = 1.0 - (w_out[i] - roll[i]) / (w_eng[i] - roll[i]);
            assert!(
                (slip[i] - expected).abs() < 5e-3,
                "slippage {} vs {expected} (w_out={}, w_eng={}, roll={})",
                slip[i],
                w_out[i],
                w_eng[i],
                roll[i]
            );
        }
    }
}
