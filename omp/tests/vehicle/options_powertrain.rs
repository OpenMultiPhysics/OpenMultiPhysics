//! Engine, transmission and driveline templates of an assembled vehicle: every file of the `veh_engine`,
//! `veh_transmission` and `veh_driveline` options `file` is built into the HMMWV rig (see `options_rig.rs`, the
//! driveline into the vehicle that references it) and the vehicle falls freely with spinning wheels and a constant
//! throttle, so that the powertrain runs through its speed range without load from the ground.
//!
//! Reference (template definitions of the part files):
//! * Engines. The torque at the sampled engine speed ω and the throttle θ = 0.5 is
//!     EngineSimple:     θ T_max for ω <= P_max / T_max, θ P_max / ω above, 0 from the maximum speed;
//!     EngineSimpleMap:  (1 - θ) T_zero(ω) + θ T_full(ω), ω limited to the maximum speed (maps in rpm);
//!     EngineShafts:     θ T_curve(ω) + T_losses(ω) (maps in rpm).
//!   The throttle is ramped from 0.2 to 1 over 0.8 s (the formula uses the sampled throttle channel) at initial speeds
//!   of 8, 18 and 30 m/s, so that the maps are read at several speeds and throttles (the wheels hold the engine speed
//!   in a band; it is not swept from idle to the limit). The largest deviation over 0.1-0.8 s, as a fraction of the
//!   peak of the full-throttle torque, is 1e-9 for the simple engines (speed and torque are set in the same step:
//!   round-off, 2e-15 observed) and 1.5e-2 for the shaft engines (the torque reaction of the thermal-engine element is
//!   sampled one step, 2 ms, behind the shaft speed and the ramped throttle, which change by up to about 1 rad/s and
//!   0.005 per step; 7.3e-3 observed at most, 4.6e-3 for the M113 engine file, 6.0e-3 for the FMTV and 1.5e-5 for the
//!   and the reference torque has to span more than 5 % of the peak torque reachable in the tested speed band
//!   (for `EngineSimple`, `min(T_max, P_max / w_min)` below `w_max`, so `truck_EngineSimple.json` with a 38.27 kN m
//!   low-speed stall limit and 6.69 rad/s corner speed is checked against its 1.02 kN m operating ceiling instead).
//! * Transmissions. With the clutch engaged, ω_driveshaft = r_gear ω_engine for the simple-map and the manual
//!   transmission (r_gear: "Forward Gear Ratios" at the current gear), ω_driveshaft = r_gear ω_converter,out for the
//!   shaft-based automatic one, and ω_engine r(ω_driveshaft) = ω_driveshaft with r interpolated linearly between the
//!   minimum ratio at the lower and the maximum ratio at the upper driveshaft speed for the CVT. At least 98 % of the
//!   samples with an engine speed above 20 rad/s agree to 3 % (the largest deviation observed over all rows is 1.8e-2, at a gear shift of the G500 file; the others stay below
//!   1e-2; the fraction of the samples inside the band is 1 in every row). The Gator transmission is paired with the
//!   Gator engine (its ratio of 0.07 makes the HMMWV shaft engine, which turns freely on its inertia, run away).
//! * Drivelines. The driveshaft speed follows from the speeds of the driven wheels ω_i (mean of the two wheels of an
//!   axle) and the conical gear ratios: ω_ds = ω_axle / r (2WD), (ω_front / r_f + ω_rear / r_r) / 2 (4WD, central
//!   differential), α ω_front / r_f + (1 - α) ω_rear / r_r (simple, α the front torque fraction), the mean of ω_axle / r
//!   over the driven axles (simple XWD, r = 1 when the file has no ratio), to 1.5 % on the means over 0.35-0.65 s (9.95e-3 observed at most, for the ACV file; 6.5e-3 for the Gator one). The
//!   transmission is the direct simple-map one: behind the torque converter of the HMMWV default, the airborne wheels
//!   overrun the turbine and almost no torque reaches the driveline. The initial speed is the 18 m/s of the other
//!   tests, lowered where the driveshaft speed would pass 150 rad/s (so lightweight-wheel vehicles such as Polaris
//!   start near 930 rpm in 6th gear instead of spinning into the 2500-2700 rpm governor cutoff where `driveshaft_torque`
//!   falls below `ChSimpleDriveline`'s 20 N m zero-torque band).
//!   The simple driveline divides the driveshaft torque by the same fractions: the torque sums of the front and rear
//!   axle are in the ratio (α / r_f) / ((1 - α) / r_r), and those of the axles of the XWD driveline are equal, both
//!   to 1e-6 (2e-16 and 0 observed: the torque splitters are exact). The XWD rows drive every axle of the vehicle (see
//!   `Rig::drive_all_axles_of_xwd`).

use super::options_rig::*;
use crate::common::*;

/// rad/s per rpm
const RPM: f64 = std::f64::consts::PI / 30.0;

/// Torque of an engine file at speed `w` [rad/s] and throttle `thr`, and the peak torque of the file.
fn engine_torque_ref(file: &str, w: f64, thr: f64) -> (f64, f64) {
    let j = load(file);
    match template(&j).as_str() {
        "EngineSimple" => {
            let (tmax, pmax, wmax) =
                (num(&j, "/Maximum Engine Torque"), num(&j, "/Maximum Engine Power"), num(&j, "/Maximum Engine Speed"));
            let mut t = if w <= pmax / tmax { tmax } else { pmax / w };
            if w >= wmax {
                t = 0.0;
            }
            (thr * t, tmax)
        }
        "EngineSimpleMap" => {
            let wmax = num(&j, "/Maximal Engine Speed RPM") * RPM;
            let (tf, t0) = (table(&j, "/Map Full Throttle"), table(&j, "/Map Zero Throttle"));
            let rpm = w.clamp(0.0, wmax) / RPM;
            let peak = tf.iter().fold(0.0_f64, |m, p| m.max(p[1].abs()));
            ((1.0 - thr) * interp(&t0, rpm) + thr * interp(&tf, rpm), peak)
        }
        "EngineShafts" => {
            let (tm, lm) = (table(&j, "/Torque Map"), table(&j, "/Losses Map"));
            let rpm = w / RPM;
            let peak = tm.iter().fold(0.0_f64, |m, p| m.max(p[1].abs()));
            (thr * interp(&tm, rpm) + interp(&lm, rpm), peak)
        }
        t => panic!("{file}: engine template {t} not handled"),
    }
}

fn engine_row(row: &(&str, &str, &str)) {
    let &(kind, key, opt) = row;
    let tag = format!("engine:{opt}");
    let j = load(opt);
    let tmpl = template(&j);
    let shafts = tmpl == "EngineShafts";
    let mut worst_nm = 0.0_f64;
    let (mut lo, mut hi) = (f64::MAX, f64::MIN);
    let (mut tlo_nm, mut thi_nm) = (f64::MAX, f64::MIN);
    let mut peak_ref = 0.0_f64;
    // three initial speeds put the engine at different points of its speed range (the wheels drive it through the
    // gears), a throttle ramp from 0.2 to 1 sweeps the throttle axis of the maps
    for v in [8.0, 18.0, 30.0] {
        let mut rig = Rig::hmmwv();
        rig.set(kind, key, opt);
        let sim = Sim { z0: 4.5, speed: v, dt: 2e-3, t_end: 0.8, out_dt: 0.01 };
        let drive = Drive {
            throttle: FnSpec::Table { pts: vec![[0.0, 0.2], [0.8, 1.0]] },
            steering: FnSpec::Const { v: 0.0 },
            braking: FnSpec::Const { v: 0.0 },
        };
        let r = run(&project(&rig, &sim, drive), 0);
        let (_, w) = window(&r, "engine speed", 0.1, 0.8);
        let (_, tq) = window(&r, "engine torque", 0.1, 0.8);
        let (_, th) = window(&r, "throttle input", 0.1, 0.8);
        for ((wi, ti), thi_) in w.iter().zip(&tq).zip(&th) {
            let (tr, peak) = engine_torque_ref(opt, *wi, *thi_);
            worst_nm = worst_nm.max((ti - tr).abs());
            lo = lo.min(*wi);
            hi = hi.max(*wi);
            tlo_nm = tlo_nm.min(tr);
            thi_nm = thi_nm.max(tr);
            peak_ref = peak;
        }
    }
    // For EngineSimple, normalize span and error by the peak torque reachable within the tested speed range
    // (min(T_max, P_max / w_min) when w_min < w_max). This avoids penalizing files whose T_max is far above the
    // power-limited operating curve (e.g. truck_EngineSimple.json: corner speed P_max/T_max = 6.69 rad/s).
    let peak_op = if tmpl == "EngineSimple" {
        let (pmax, wmax) = (num(&j, "/Maximum Engine Power"), num(&j, "/Maximum Engine Speed"));
        if hi > 0.0 && lo < wmax {
            peak_ref.min(pmax / lo.max(1e-9))
        } else {
            peak_ref
        }
    } else {
        peak_ref
    };
    let worst = worst_nm / peak_op;
    let (tlo, thi) = (tlo_nm / peak_op, thi_nm / peak_op);
    measure(&format!("{tag} worst torque deviation / peak"), worst, 0.0);
    measure(&format!("{tag} engine speed span"), hi - lo, 0.0);
    measure(&format!("{tag} reference torque span / peak"), thi - tlo, 0.0);
    assert!(peak_op > 0.0);
    // the throttle ramp makes the reference torque move by a good part of the reachable peak torque
    assert!(thi - tlo > 0.05, "{tag}: the reference torque only spans {tlo:.3}..{thi:.3} of the peak torque ({peak_op:.1} N m)");
    // Simple engines set speed and torque in the same step: round-off only (2e-15 observed). The shaft engine reads
    // the torque of its thermal-engine element one step (2 ms) behind the shaft speed, which changes by about
    // 1 rad/s per step and the ramped throttle by 0.005: 7.3e-3 of the peak observed at most, so 1.5e-2.
    let tol = if shafts { 1.5e-2 } else { 1e-9 };
    assert!(
        worst < tol,
        "{tag}: torque deviates from the file by {worst:.3e} of the peak torque (limit {tol}), engine speed {lo:.0}..{hi:.0} rad/s"
    );
}

fn trans_row(row: &(&str, &str, &str)) {
    let &(kind, key, opt) = row;
    let mut rig = Rig::hmmwv();
    rig.set(kind, key, opt);
    if opt.starts_with("gator/") {
        // the Gator gear ratio (0.07) is made for its small simple engine: the HMMWV shaft engine, which turns freely
        // on its inertia, is driven to 2800 rad/s by it and does not follow the ratio of the transmission
        rig.engine = "gator/json/Gator_EngineSimple.json".to_string();
    }
    let j = load(opt);
    let tm = template(&j);
    let sim = Sim { z0: 4.5, speed: 18.0, dt: 2e-3, t_end: 0.8, out_dt: 0.01 };
    let r = run(&project(&rig, &sim, Drive::throttle(0.3)), 0);
    let (_, we) = window(&r, "engine speed", 0.1, 0.8);
    let (_, wd) = window(&r, "driveshaft speed", 0.1, 0.8);
    let (_, g) = window(&r, "gear", 0.1, 0.8);
    let wc = if tm == "AutomaticTransmissionShafts" { window(&r, "torque converter output speed", 0.1, 0.8).1 } else { vec![] };
    let fwd: Vec<f64> = j
        .pointer("/Gear Box/Forward Gear Ratios")
        .and_then(|a| a.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_f64()).collect())
        .unwrap_or_default();
    let (mut used, mut ok) = (0usize, 0usize);
    let mut worst = 0.0_f64;
    for k in 0..we.len() {
        if we[k].abs() < 20.0 {
            continue;
        }
        let expect = if tm == "AutomaticTransmissionSimpleCVT" {
            let (rs, re) = (num(&j, "/Gear Box/Minimum Gear Ratio"), num(&j, "/Gear Box/Maximum Gear Ratio"));
            let (b, e) = (num(&j, "/Gear Box/Driveshaft Speed Begin"), num(&j, "/Gear Box/Driveshaft Speed End"));
            let ratio = interp(&[[-100.0, rs], [b, rs], [e, re], [e + 100.0, re]], wd[k].abs());
            ratio * we[k].abs()
        } else {
            let gi = g[k].round() as i64;
            if gi < 1 || gi as usize > fwd.len() {
                continue;
            }
            let input = if tm == "AutomaticTransmissionShafts" { wc[k].abs() } else { we[k].abs() };
            fwd[gi as usize - 1] * input
        };
        used += 1;
        let err = (wd[k].abs() - expect).abs() / expect.max(1e-9);
        worst = worst.max(err);
        if err < 0.03 {
            ok += 1;
        }
    }
    let tag = format!("transmission:{opt}");
    let frac = ok as f64 / used.max(1) as f64;
    measure(&format!("{tag} fraction within 3 %"), frac, 1.0);
    measure(&format!("{tag} worst relative deviation"), worst, 0.0);
    assert!(used >= 20, "{tag}: only {used} usable samples");
    // The worst deviation over all samples of the rows is 1.8e-2 (a gear shift: the ratio changes within a step), the
    // others stay below 1e-2, so every sample is within the 3 % band of the file; 98 % leaves room for a shift sample.
    assert!(frac >= 0.98, "{tag}: only {:.0} % of the samples satisfy the gear ratio of the file (worst {worst:.3})", 100.0 * frac);
}

/// Mean over 0.35-0.65 s of |channel| of the wheel of axle `a` on side `side` ("L" or "R").
fn wheel_mean(r: &CaseResult, a: usize, side: &str, name: &str) -> f64 {
    let (_, y) = window(r, &format!("wheel {}{side} {name}", a + 1), 0.35, 0.65);
    mean(&y)
}

fn axle_speed(r: &CaseResult, a: usize) -> f64 {
    0.5 * (wheel_mean(r, a, "L", "angular speed").abs() + wheel_mean(r, a, "R", "angular speed").abs())
}

fn axle_torque(r: &CaseResult, a: usize) -> f64 {
    (wheel_mean(r, a, "L", "drive torque") + wheel_mean(r, a, "R", "drive torque")).abs()
}

fn driveline_row(row: &(&str, &str, &str, &str)) {
    driveline_run(row, false);
}

/// `keep_driven`: keep the driven axles of the vehicle file also for the simple XWD template.
fn driveline_run(row: &(&str, &str, &str, &str), keep_driven: bool) {
    let &(kind, key, opt, home) = row;
    let mut rig = Rig::from_vehicle(home);
    // A direct (simple-map) transmission passes the engine torque to the driveshaft in the airborne state; behind the
    // torque converter of the HMMWV default the overrunning turbine speed leaves almost no torque at the wheels
    rig.trans = "hmmwv/powertrain/HMMWV_AutomaticTransmissionSimpleMap.json".to_string();
    rig.set(kind, key, opt);
    if keep_driven {
        rig.driven = Rig::from_vehicle(home).driven;
    }
    let j = load(opt);
    let tm = template(&j);
    // the initial speed keeps the driveshaft below the end of the torque map of the engine (see the header)
    let r_c = match tm.as_str() {
        "ShaftsDriveline2WD" => num(&j, "/Gear Ratio/Conical Gear"),
        "ShaftsDriveline4WD" => num(&j, "/Gear Ratio/Front Conical Gear").min(num(&j, "/Gear Ratio/Rear Conical Gear")),
        "SimpleDriveline" => num(&j, "/Front Conical Gear Ratio").min(num(&j, "/Rear Conical Gear Ratio")),
        _ => opt_num(&j, "/Conical Gear Ratio").unwrap_or(1.0),
    };
    let radius = tire_size(&rig.tire).map(|t| t.0).unwrap_or(0.4);
    // Keep initial driveshaft speed <= 150 rad/s (~930 rpm in 6th gear) so lightweight-wheel vehicles
    // stay inside the engine's torque band instead of hitting governor cutoff below ChSimpleDriveline's 20 N m deadband.
    let speed = 18.0_f64.min(150.0 * radius * r_c);
    let sim = Sim { z0: 4.5, speed, dt: 2e-3, t_end: 0.7, out_dt: 0.01 };
    let r = run(&project(&rig, &sim, Drive::throttle(0.4)), 0);
    let d = &rig.driven;
    let ds = mean(&window(&r, "driveshaft speed", 0.35, 0.65).1).abs();
    let tag = format!("driveline:{opt} on {home}");
    let alpha = opt_num(&j, "/Front Torque Fraction").unwrap_or(0.5);
    let expect = match tm.as_str() {
        "ShaftsDriveline2WD" => axle_speed(&r, d[0]) / num(&j, "/Gear Ratio/Conical Gear"),
        "ShaftsDriveline4WD" => {
            0.5 * (axle_speed(&r, d[0]) / num(&j, "/Gear Ratio/Front Conical Gear")
                + axle_speed(&r, d[1]) / num(&j, "/Gear Ratio/Rear Conical Gear"))
        }
        "SimpleDriveline" => {
            alpha * axle_speed(&r, d[0]) / num(&j, "/Front Conical Gear Ratio")
                + (1.0 - alpha) * axle_speed(&r, d[1]) / num(&j, "/Rear Conical Gear Ratio")
        }
        "SimpleDrivelineXWD" => {
            let c = opt_num(&j, "/Conical Gear Ratio").unwrap_or(1.0);
            d.iter().map(|a| axle_speed(&r, *a)).sum::<f64>() / d.len() as f64 / c
        }
        t => panic!("{tag}: driveline template {t} not handled"),
    };
    measure(&format!("{tag} driveshaft speed"), ds, expect);
    // 9.95e-3 observed at most over the rows (the wheel speeds are the means over the window, the driveshaft speed
    // follows them within the step of the sample), so 1.5e-2
    assert_rel_close(ds, expect, 1.5e-2, &format!("{tag}: driveshaft speed vs wheel speeds and conical gears"));
    match tm.as_str() {
        "SimpleDriveline" => {
            let (tf, tr) = (axle_torque(&r, d[0]), axle_torque(&r, d[1]));
            let want = (alpha / num(&j, "/Front Conical Gear Ratio")) / ((1.0 - alpha) / num(&j, "/Rear Conical Gear Ratio"));
            assert!(tf + tr > 100.0, "{tag}: no drive torque at the wheels ({tf}, {tr} N m)");
            measure(&format!("{tag} front/rear torque"), tf / tr, want);
            assert_rel_close(tf / tr, want, 1e-6, &format!("{tag}: front/rear axle torque ratio"));
        }
        "SimpleDrivelineXWD" => {
            let t: Vec<f64> = d.iter().map(|a| axle_torque(&r, *a)).collect();
            let m = mean(&t);
            assert!(m > 30.0, "{tag}: no drive torque at the wheels ({t:?} N m)");
            for (k, ti) in t.iter().enumerate() {
                measure(&format!("{tag} axle {} torque / mean", d[k] + 1), ti / m, 1.0);
                assert_rel_close(*ti, m, 1e-6, &format!("{tag}: torque of driven axle {}", d[k] + 1));
            }
        }
        _ => {}
    }
}

fn row_label(row: &(&str, &str, &str)) -> String {
    format!("{} / {}: {}", row.0, row.1, row.2)
}

fn home_label(row: &(&str, &str, &str, &str)) -> String {
    format!("{} / {}: {} (vehicle {})", row.0, row.1, row.2, row.3)
}

const ENGINE_ROWS_1: &[(&str, &str, &str)] = &[
        ("veh_engine", "file", "M113/powertrain/M113_EngineShafts.json"),
        ("veh_engine", "file", "M113/powertrain/M113_EngineSimple.json"),
        ("veh_engine", "file", "M113/powertrain/M113_EngineSimpleMap.json"),
        ("veh_engine", "file", "M113_RS/powertrain/M113_EngineShafts.json"),
        ("veh_engine", "file", "M113_RS/powertrain/M113_EngineSimple.json"),
        ("veh_engine", "file", "MAN/powertrain/MAN_7t_EngineSimpleMap.json"),
        ("veh_engine", "file", "Marder/powertrain/Marder_EngineSimple.json"),
        ("veh_engine", "file", "Marder/powertrain/Marder_EngineSimpleMap.json"),
        ("veh_engine", "file", "Nissan_Patrol/json/suv_EngineShafts.json"),
        ("veh_engine", "file", "Nissan_Patrol/json/suv_EngineSimple.json"),
        ("veh_engine", "file", "Polaris/Polaris_EngineSimpleMap.json"),
        ("veh_engine", "file", "VW_microbus/json/van_EngineSimpleMap.json"),
        ("veh_engine", "file", "articulated_chassis/ACV_EngineSimpleMap.json"),
        ("veh_engine", "file", "audi/json/audi_EngineSimpleMap.json"),
];

const ENGINE_ROWS_2: &[(&str, &str, &str)] = &[
        ("veh_engine", "file", "citybus/powertrain/CityBus_EngineSimpleMap.json"),
        ("veh_engine", "file", "duro/powertrain/duro_engine_simple_map.json"),
        ("veh_engine", "file", "fmi/powertrain/EngineShafts.json"),
        ("veh_engine", "file", "fmi/wheeled_vehicle_ptrain/EngineShafts.json"),
        ("veh_engine", "file", "gator/json/Gator_EngineSimple.json"),
        ("veh_engine", "file", "gclass/powertrain/G500_EngineSimpleMap.json"),
        ("veh_engine", "file", "generic/powertrain/EngineShafts.json"),
        ("veh_engine", "file", "generic/powertrain/EngineSimple.json"),
        ("veh_engine", "file", "hmmwv/powertrain/HMMWV_EngineSimple.json"),
        ("veh_engine", "file", "hmmwv/powertrain/HMMWV_EngineSimpleMap.json"),
        ("veh_engine", "file", "mtv/powertrain/FMTV_EngineShafts.json"),
        ("veh_engine", "file", "sedan/powertrain/Sedan_EngineShafts.json"),
        ("veh_engine", "file", "sedan/powertrain/Sedan_EngineSimpleMap.json"),
        ("veh_engine", "file", "truck/json/truck_EngineSimple.json"),
        ("veh_engine", "file", "uaz/powertrain/UAZBUS_EngineSimpleMap.json"),
];

#[test]
fn engine_files_follow_their_torque_curves_part_1() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    sweep("veh_engine file", ENGINE_ROWS_1, row_label, engine_row);
}

#[test]
fn engine_files_follow_their_torque_curves_part_2() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    sweep("veh_engine file", ENGINE_ROWS_2, row_label, engine_row);
}

const TRANS_ROWS_1: &[(&str, &str, &str)] = &[
        ("veh_transmission", "file", "M113/powertrain/M113_AutomaticTransmissionShafts.json"),
        ("veh_transmission", "file", "M113/powertrain/M113_AutomaticTransmissionSimpleMap.json"),
        ("veh_transmission", "file", "M113_RS/powertrain/M113_AutomaticTransmissionShafts.json"),
        ("veh_transmission", "file", "M113_RS/powertrain/M113_AutomaticTransmissionSimpleMap.json"),
        ("veh_transmission", "file", "MAN/powertrain/MAN_7t_AutomaticTransmissionSimpleMap.json"),
        ("veh_transmission", "file", "Marder/powertrain/Marder_AutomaticTransmissionSimpleMap.json"),
        ("veh_transmission", "file", "Nissan_Patrol/json/suv_AutomaticTransmissionShafts.json"),
        ("veh_transmission", "file", "Nissan_Patrol/json/suv_AutomaticTransmissionSimpleMap.json"),
        ("veh_transmission", "file", "Polaris/Polaris_AutomaticTransmissionSimpleMap.json"),
        ("veh_transmission", "file", "VW_microbus/json/van_AutomaticTransmissionSimpleMap.json"),
        ("veh_transmission", "file", "articulated_chassis/ACV_AutomaticTransmissionSimpleMap.json"),
        ("veh_transmission", "file", "audi/json/audi_AutomaticTransmissionSimpleMap.json"),
        ("veh_transmission", "file", "audi/json/audi_ManualTransmissionShafts.json"),
        ("veh_transmission", "file", "citybus/powertrain/CityBus_AutomaticTransmissionSimpleMap.json"),
];

const TRANS_ROWS_2: &[(&str, &str, &str)] = &[
        ("veh_transmission", "file", "duro/powertrain/duro_automatic_transmission_simple_map.json"),
        ("veh_transmission", "file", "fmi/powertrain/AutomaticTransmissionShafts.json"),
        ("veh_transmission", "file", "fmi/wheeled_vehicle_ptrain/AutomaticTransmissionShafts.json"),
        ("veh_transmission", "file", "gator/json/Gator_AutomaticTransmissionSimpleMap.json"),
        ("veh_transmission", "file", "gclass/powertrain/G500_AutomaticTransmissionSimpleMap.json"),
        ("veh_transmission", "file", "generic/powertrain/AutomaticTransmissionShafts.json"),
        ("veh_transmission", "file", "generic/powertrain/AutomaticTransmissionSimpleMap.json"),
        ("veh_transmission", "file", "hmmwv/powertrain/HMMWV_AutomaticTransmissionSimpleCVT.json"),
        ("veh_transmission", "file", "hmmwv/powertrain/HMMWV_AutomaticTransmissionSimpleMap.json"),
        ("veh_transmission", "file", "mtv/powertrain/FMTV_AutomaticTransmissionShafts.json"),
        ("veh_transmission", "file", "sedan/powertrain/Sedan_AutomaticTransmissionSimpleMap.json"),
        ("veh_transmission", "file", "sedan/powertrain/Sedan_ManualTransmissionShafts.json"),
        ("veh_transmission", "file", "truck/json/truck_AutomaticTransmissionSimpleMap.json"),
        ("veh_transmission", "file", "uaz/powertrain/UAZBUS_AutomaticTransmissionSimpleMap.json"),
];

#[test]
fn transmission_files_set_the_gear_ratios_part_1() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    sweep("veh_transmission file", TRANS_ROWS_1, row_label, trans_row);
}

#[test]
fn transmission_files_set_the_gear_ratios_part_2() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    sweep("veh_transmission file", TRANS_ROWS_2, row_label, trans_row);
}

const DRIVELINE_ROWS_1: &[(&str, &str, &str, &str)] = &[
        ("veh_driveline", "file", "MAN/driveline/MAN_5t_DrivelineSimple.json", "MAN/vehicle/MAN_5t_Vehicle_4WD.json"),
        ("veh_driveline", "file", "MAN/driveline/MAN_5t_DrivelineSimpleXWD.json", "MAN/vehicle/MAN_10t_Vehicle_8WD.json"),
        ("veh_driveline", "file", "Nissan_Patrol/json/suv_Driveline2WD.json", "Nissan_Patrol/json/suv_Vehicle.json"),
        ("veh_driveline", "file", "Polaris/Polaris_4WD.json", "Polaris/Polaris.json"),
        ("veh_driveline", "file", "Polaris/Polaris_DrivelineSimple.json", "Polaris/Polaris.json"),
        ("veh_driveline", "file", "VW_microbus/json/van_Driveline2WD.json", "VW_microbus/json/van_Vehicle.json"),
        ("veh_driveline", "file", "VW_microbus/json/van_Driveline4WD.json", "VW_microbus/json/van_Vehicle.json"),
        ("veh_driveline", "file", "articulated_chassis/ACV_Driveline2WD.json", "articulated_chassis/ACV_Vehicle.json"),
        ("veh_driveline", "file", "audi/json/audi_Driveline2WD.json", "audi/json/audi_Vehicle.json"),
        ("veh_driveline", "file", "citybus/driveline/CityBus_Driveline2WD.json", "citybus/vehicle/CityBus_Vehicle.json"),
        ("veh_driveline", "file", "duro/drivelines/duro_driveline_4x4.json", "duro/vehicle/duro_vehicle.json"),
        ("veh_driveline", "file", "fmi/wheeled_vehicle/Driveline2WD.json", "fmi/wheeled_vehicle/Vehicle.json"),
        ("veh_driveline", "file", "fmi/wheeled_vehicle_ptrain/Driveline2WD.json", "fmi/wheeled_vehicle_ptrain/Vehicle.json"),
];

const DRIVELINE_ROWS_2: &[(&str, &str, &str, &str)] = &[
        ("veh_driveline", "file", "gator/json/Gator_Driveline2WD.json", "gator/json/Gator_Vehicle.json"),
        ("veh_driveline", "file", "gclass/driveline/G500_Driveline4WD.json", "gclass/vehicle/G500_Vehicle.json"),
        ("veh_driveline", "file", "generic/driveline/Driveline2WD.json", "generic/vehicle/Vehicle_DoubleWishbones.json"),
        ("veh_driveline", "file", "generic/driveline/Driveline4WD.json", "generic/vehicle/Vehicle_ThreeAxles.json"),
        ("veh_driveline", "file", "generic/driveline/DrivelineSimple.json", "generic/vehicle/Vehicle_MacPhersonStruts.json"),
        ("veh_driveline", "file", "hmmwv/driveline/HMMWV_Driveline4WD.json", "hmmwv/vehicle/HMMWV_Vehicle_4WD.json"),
        ("veh_driveline", "file", "hmmwv/driveline/HMMWV_DrivelineSimple.json", "hmmwv/vehicle/HMMWV_Vehicle_simple.json"),
        ("veh_driveline", "file", "mtv/driveline/FMTV_Driveline4WD.json", "mtv/vehicle/MTV_Vehicle_WalkingBeam.json"),
        ("veh_driveline", "file", "sedan/driveline/Sedan_Driveline2WD.json", "sedan/vehicle/Sedan_Vehicle.json"),
        ("veh_driveline", "file", "uaz/driveline/UAZBUS_Driveline2WD.json", "uaz/vehicle/UAZ469_Vehicle.json"),
        ("veh_driveline", "file", "uaz/driveline/UAZBUS_Driveline4WD.json", "uaz/vehicle/UAZBUS_VehicleT.json"),
];

#[test]
fn driveline_files_set_the_driveshaft_speed_and_torque_split_part_1() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    sweep("veh_driveline file", DRIVELINE_ROWS_1, home_label, driveline_row);
}

#[test]
fn driveline_files_set_the_driveshaft_speed_and_torque_split_part_2() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    sweep("veh_driveline file", DRIVELINE_ROWS_2, home_label, driveline_row);
}


/// Partly driven vehicle with a simple XWD driveline (`truck_DrivelineSimpleXWD.json` on `truck_Vehicle.json`,
/// driving axles 1 and 2 of three): verifies spindle torque indexing across non-contiguous driven axles.
#[test]
fn xwd_driveline_on_a_partly_driven_vehicle_reports_the_spindle_torque() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    driveline_run(&("veh_driveline", "file", "truck/json/truck_DrivelineSimpleXWD.json", "truck/json/truck_Vehicle.json"), true);
}

/// M113_RS simple-map engine JSON file: verifies valid JSON parsing and torque-curve tracking.
#[test]
fn m113_rs_engine_simple_map_file_follows_its_torque_curve() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    engine_row(&("veh_engine", "file", "M113_RS/powertrain/M113_EngineSimpleMap.json"));
}
