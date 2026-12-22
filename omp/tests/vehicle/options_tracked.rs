//! Power-train options of the predefined tracked vehicle (M113): `engine` (Simple, Simple map), `transmission`
//! (Automatic (simple map)) and `driveline` (Simple). Each is built into a short run of the M113 on rigid ground
//! (gentle first contact at z = 0.68 m, the numerics of the Chrono tracked-vehicle demos: SMC tracks, linearized
//! implicit Euler, dt = 0.5 ms, Barzilai-Borwein) and compared with the law that defines it. The rows of every table
//! are `(kind, key, option)`; the test passes exactly these strings to the model.
//!
//! References (the M113 template of the Chrono vehicle models, whose numbers are the definition of the options):
//! * `engine` = Simple: the hyperbolic speed-torque curve of a DC motor or of a combustion engine behind a CVT,
//!     T(w, theta) = theta T_max for w <= P_max / T_max, theta P_max / w above, 0 from w_max,
//!   with T_max = 445 N m, P_max = 156 kW and w_max = 10 000 rad/s (critical speed 350.6 rad/s). The run starts at
//!   6 m/s (engine speed 120-215 rad/s, constant-torque branch) and at 12 m/s (330-420 rad/s, crossing into the
//!   hyperbolic branch) with the throttle ramped from 0.2 to 1 over 0.6 s; the formula is evaluated at the sampled
//!   engine speed and throttle. Speed and torque of the simple engine are set in the same step, so the deviation is
//!   round-off: limit 1e-9 of T_max (0 observed over 220 samples, both branches).
//! * `engine` = Simple map: T = (1 - theta) T_0(w) + theta T_F(w) with the maps in lbf ft over rpm
//!   (-100: 0, 500: 450, 1000: 450, 1500: 445, 2000: 435, 2500: 410, 2800: 395, 3000: 380, 3200: -100; both maps are
//!   equal, so the torque does not depend on the throttle), 1 lbf ft = 1.355 817 948 N m. The run at 1 m/s starts the
//!   engine at 180-600 rpm, so that the rising part of the map (below 500 rpm) is read as well as the plateau (the run
//!   at 9 m/s). Limit 1e-5 of the peak torque: the template converts with 1 / 0.73756 = 1.355 818 5, which is 3e-6 above
//!   the exact factor (2.9e-6 observed).
//! * `transmission` = Automatic (simple map): the gear ratios of the M113 box (0.240, 0.427, 0.685, 0.962) fix the
//!   driveshaft speed, w_ds = r_gear w_engine, with the gear taken from the sampled `gear` channel. Runs start at 3, 6 and
//!   9 m/s, where the box selects the gears 1, 2 and 3 (the lowest gear whose engine speed stays below the upshift
//!   speed 1500 rpm: 104, 116 and 109 rad/s). The engine speed is computed from the driveshaft speed of the previous
//!   step, and the driveshaft speed carries the chatter of the track (the single samples at 10 ms differ from the law by
//!   up to 7 %: 82 % of them within 3 %), so the law is compared on the means over each interval of constant gear
//!   (1 %; 0.1 % observed), and the shift points (750 and 1500 rpm for every gear) keep the mean engine speed of a gear
//!   inside the band of the box: at most 1500 rpm in the gears 1 to 3 and at least 750 rpm in the gears 2 to 4, with a
//!   margin of 3 %.
//! * `driveline` = Simple: the driveshaft torque is split equally between the two sprockets (a torque-biased
//!   differential with the maximum bias 1 of the M113 simple driveline, whose bias is 1 at any speed difference), and
//!   the driver's steering input s multiplies the torque of the inner side by (1 - |s|) (the gyration mode is off):
//!     tau_L / tau_R = 1 - s for s > 0,   tau_R / tau_L = 1 + s for s < 0.
//!   Both inputs +0.4 and -0.4 are run at full throttle. The ratio of two torques that are set in the same step is exact
//!   (1e-9 limit on the ratio; 0 observed).
//!
//! The final test checks that pairing `engine` = Simple with `transmission` = Automatic (simple map) shifts
//! across gears according to the upshift threshold (1500 rpm).

use super::options_rig::*;
use crate::common::*;
use omp::model::SteppingMode;

/// rad/s per rpm
const RPM: f64 = std::f64::consts::PI / 30.0;
/// N m per lbf ft
const LBFT: f64 = 1.355_817_948_331_400_4;

const ENGINE_ROWS: [(&str, &str, &str); 2] = [
    ("vehicle_tracked", "engine", "Simple"),
    ("vehicle_tracked", "engine", "Simple map"),
];
const TRANS_ROW: (&str, &str, &str) = ("vehicle_tracked", "transmission", "Automatic (simple map)");
const DRIVELINE_ROW: (&str, &str, &str) = ("vehicle_tracked", "driveline", "Simple");

/// Torque map of the M113 simple-map engine: (rpm, lbf ft), full and zero throttle alike.
const M113_MAP: [[f64; 2]; 9] = [
    [-100.0, 0.0],
    [500.0, 450.0],
    [1000.0, 450.0],
    [1500.0, 445.0],
    [2000.0, 435.0],
    [2500.0, 410.0],
    [2800.0, 395.0],
    [3000.0, 380.0],
    [3200.0, -100.0],
];

/// The M113 on rigid ground with the options of `rows` (all of the kind `vehicle_tracked`).
fn tracked(rows: &[(&str, &str, &str)], speed: f64, t_end: f64, drive: Drive) -> Project {
    let mut b = B::new("tracked_option", "");
    let mut params: Vec<(&str, Value)> =
        vec![("model", ch("M113")), ("init_pos", v3(0.0, 0.0, 0.68)), ("init_speed", n(speed))];
    for &(_, key, option) in rows {
        params.push((key, ch(option)));
    }
    let v = b.add(rows[0].0, "M113", 300.0, 100.0, &params);
    let t = b.add(
        "vehicle_terrain",
        "Ground",
        100.0,
        250.0,
        &[("type", ch("Rigid box patch")), ("length", n(200.0)), ("width", n(200.0))],
    );
    let d = b.add(
        "vehicle_driver",
        "Driver",
        500.0,
        250.0,
        &[("steering", f(drive.steering)), ("throttle", f(drive.throttle)), ("braking", f(drive.braking))],
    );
    b.con(t, "vehicle", v, "systems");
    b.con(d, "vehicle", v, "systems");
    let mut p = b.p;
    p.study.t_end = t_end;
    p.study.dt = 5e-4;
    p.study.out_dt = 0.01;
    p.study.max_iters = 800;
    p.study.substeps.mode = SteppingMode::Fixed;
    p.study.integrator = Integrator::EulerImplicitLinearized;
    p.study.solver = Some(omp::model::LinearSolver::BarzilaiBorwein);
    p
}

/// Throttle ramped from 0.2 to 1 over 0.6 s, no steering, no brake.
fn ramp() -> Drive {
    Drive {
        throttle: FnSpec::Table { pts: vec![[0.0, 0.2], [0.6, 1.0]] },
        steering: FnSpec::Const { v: 0.0 },
        braking: FnSpec::Const { v: 0.0 },
    }
}

/// Torque and peak torque of the M113 engine option `option` at engine speed `w` [rad/s] and throttle `thr`.
fn engine_torque_ref(option: &str, w: f64, thr: f64) -> (f64, f64) {
    match option {
        "Simple" => {
            let (t_max, p_max, w_max) = (445.0, 156_000.0, 10_000.0);
            let t = if w >= w_max { 0.0 } else if w <= p_max / t_max { t_max } else { p_max / w };
            (thr * t, t_max)
        }
        "Simple map" => {
            // zero- and full-throttle maps of the M113 are the same table
            let (t0, tf) = (interp(&M113_MAP, w / RPM) * LBFT, interp(&M113_MAP, w / RPM) * LBFT);
            ((1.0 - thr) * t0 + thr * tf, 450.0 * LBFT)
        }
        o => panic!("engine option {o} has no reference"),
    }
}

#[test]
fn tracked_engine_options_follow_their_torque_laws() {
    if crate::common::skip_if_slow("tracked vehicle runs") {
        return;
    }
    for row in ENGINE_ROWS {
        let option = row.2;
        // speeds that put the Simple engine on both branches of its curve (critical speed 350.6 rad/s) and the
        // simple-map engine from rest up the rising part of its map
        let speeds: &[f64] = if option == "Simple" { &[6.0, 12.0] } else { &[1.0, 9.0] };
        let (mut worst, mut peak) = (0.0_f64, 1.0_f64);
        let (mut lo, mut hi) = (f64::MAX, f64::MIN);
        let (mut tlo, mut thi) = (f64::MAX, f64::MIN);
        let (mut n_low, mut n_high) = (0usize, 0usize);
        for &v in speeds {
            // the simple-map engine runs behind the simple-map transmission (the torque converter of the default box
            // would stall it), the simple engine brings its own single-gear transmission
            let rows: Vec<(&str, &str, &str)> = if option == "Simple" { vec![row] } else { vec![row, TRANS_ROW] };
            let r = run(&tracked(&rows, v, 0.45, ramp()), 0);
            let (_, w) = window_of(&r, "M113", "engine speed", 0.05, 0.45);
            let (_, tq) = window_of(&r, "M113", "engine torque", 0.05, 0.45);
            let (_, th) = window_of(&r, "M113", "throttle input", 0.05, 0.45);
            for ((wi, ti), thr) in w.iter().zip(&tq).zip(&th) {
                let (tr, pk) = engine_torque_ref(option, *wi, *thr);
                peak = pk;
                worst = worst.max((ti - tr).abs() / pk);
                lo = lo.min(*wi);
                hi = hi.max(*wi);
                tlo = tlo.min(tr / pk);
                thi = thi.max(tr / pk);
                if *wi > 350.6 {
                    n_high += 1;
                } else {
                    n_low += 1;
                }
            }
        }
        let tag = format!("vehicle_tracked engine {option}");
        let tol = if option == "Simple" { 1e-9 } else { 1e-5 };
        measure(&format!("{tag}: worst torque deviation / peak"), worst, 0.0);
        measure(&format!("{tag}: engine speed span [rad/s]"), hi - lo, 0.0);
        measure(&format!("{tag}: reference torque span / peak"), thi - tlo, 0.0);
        assert!(peak > 0.0);
        assert!(
            worst < tol,
            "{tag}: torque deviates from the law by {worst:.3e} of the peak {peak:.0} N m (limit {tol}), engine speed {lo:.0}..{hi:.0} rad/s"
        );
        if option == "Simple" {
            // both branches of the curve and the throttle axis are read
            assert!(n_low >= 10 && n_high >= 10, "{tag}: samples on the constant-torque branch {n_low}, hyperbolic {n_high}");
            assert!(thi - tlo > 0.4, "{tag}: the reference torque only spans {tlo:.3}..{thi:.3} of the peak torque");
        } else {
            // the map is read from the idle ramp (below 500 rpm) to the plateau
            assert!(lo < 400.0 * RPM && hi > 900.0 * RPM, "{tag}: engine speed {lo:.0}..{hi:.0} rad/s does not cross the map ramp");
            assert!(thi - tlo > 0.3, "{tag}: the reference torque only spans {tlo:.3}..{thi:.3} of the peak torque");
        }
    }
}

#[test]
fn tracked_simple_map_transmission_sets_the_gear_ratios_and_shift_band() {
    if crate::common::skip_if_slow("tracked vehicle runs") {
        return;
    }
    let ratios: Vec<f64> = load("M113/powertrain/M113_AutomaticTransmissionSimpleMap.json")
        .pointer("/Gear Box/Forward Gear Ratios")
        .and_then(|a| a.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_f64()).collect())
        .expect("forward gear ratios");
    assert_eq!(ratios.len(), 4, "the M113 box has four forward gears");
    let (up, down) = (1500.0 * RPM, 750.0 * RPM);
    let (mut segments, mut worst_mean, mut band_worst) = (0usize, 0.0_f64, 0.0_f64);
    let (mut gmin, mut gmax) = (i64::MAX, i64::MIN);
    let (mut used, mut ok, mut worst_sample) = (0usize, 0usize, 0.0_f64);
    for v in [3.0, 6.0, 9.0] {
        let r = run(&tracked(&[ENGINE_ROWS[1], TRANS_ROW], v, 0.6, ramp()), 0);
        let (_, we) = window_of(&r, "M113", "engine speed", 0.05, 0.6);
        let (_, wd) = window_of(&r, "M113", "driveshaft speed", 0.05, 0.6);
        let (_, g) = window_of(&r, "M113", "gear", 0.05, 0.6);
        let gears: Vec<i64> = g.iter().map(|x| x.round() as i64).collect();
        assert!(gears.iter().all(|gi| (1..=4).contains(gi)), "gear outside the four forward gears of the box: {gears:?}");
        gmin = gmin.min(*gears.iter().min().unwrap());
        gmax = gmax.max(*gears.iter().max().unwrap());
        // intervals of constant gear
        let mut k = 0;
        while k < we.len() {
            let gi = gears[k];
            let mut e = k;
            while e < we.len() && gears[e] == gi {
                e += 1;
            }
            let r_gear = ratios[gi as usize - 1];
            for m in k..e {
                let err = (wd[m].abs() - r_gear * we[m].abs()).abs() / (r_gear * we[m].abs());
                used += 1;
                worst_sample = worst_sample.max(err);
                if err < 0.03 {
                    ok += 1;
                }
            }
            if e - k >= 10 {
                let me = mean(&we[k..e].iter().map(|x| x.abs()).collect::<Vec<_>>());
                let md = mean(&wd[k..e].iter().map(|x| x.abs()).collect::<Vec<_>>());
                worst_mean = worst_mean.max((md / (r_gear * me) - 1.0).abs());
                // shift band: first to third gear stay below the upshift speed, second to fourth above the downshift speed
                if gi < 4 {
                    band_worst = band_worst.max(me / up - 1.0);
                }
                if gi > 1 {
                    band_worst = band_worst.max(1.0 - me / down);
                }
                segments += 1;
            }
            k = e;
        }
    }
    measure("vehicle_tracked transmission simple map: worst deviation of the mean ratio over a gear interval", worst_mean, 0.0);
    measure("vehicle_tracked transmission simple map: worst single sample deviation (track chatter)", worst_sample, 0.0);
    measure("vehicle_tracked transmission simple map: fraction of the samples within 3 %", ok as f64 / used.max(1) as f64, 1.0);
    measure("vehicle_tracked transmission simple map: worst excess of the mean over the shift band", band_worst, 0.0);
    assert!(segments >= 3, "only {segments} intervals of constant gear with 10 samples or more");
    assert!(gmax > gmin, "the box selected the same gear {gmin} at 3, 6 and 9 m/s");
    assert!(worst_mean < 0.01, "the mean driveshaft / engine speed ratio deviates from the gear ratio by {:.2} %", 100.0 * worst_mean);
    assert!(
        band_worst < 0.03,
        "the mean engine speed leaves the shift band of its gear by {:.1} % (gears {gmin}..{gmax})",
        100.0 * band_worst
    );
}

#[test]
fn tracked_simple_driveline_splits_the_torque_by_the_steering_factor() {
    if crate::common::skip_if_slow("tracked vehicle runs") {
        return;
    }
    for steer in [0.4, -0.4] {
        let drive = Drive {
            throttle: FnSpec::Const { v: 1.0 },
            steering: FnSpec::Const { v: steer },
            braking: FnSpec::Const { v: 0.0 },
        };
        let r = run(&tracked(&[ENGINE_ROWS[1], TRANS_ROW, DRIVELINE_ROW], 3.0, 0.5, drive), 0);
        let (_, s) = window_of(&r, "M113", "steering input", 0.1, 0.5);
        let (_, tl) = window_of(&r, "M113", "sprocket torque L", 0.1, 0.5);
        let (_, tr) = window_of(&r, "M113", "sprocket torque R", 0.1, 0.5);
        let (mut used, mut worst) = (0usize, 0.0_f64);
        for k in 0..s.len() {
            // the torque of the outer side (right for s > 0) must be loaded for the ratio to be defined
            let (inner, outer) = if s[k] > 0.0 { (tl[k], tr[k]) } else { (tr[k], tl[k]) };
            if outer.abs() < 200.0 {
                continue;
            }
            let expect = 1.0 - s[k].abs();
            worst = worst.max((inner / outer - expect).abs());
            used += 1;
        }
        let tag = format!("vehicle_tracked driveline Simple, steering {steer:+}");
        measure(&format!("{tag}: worst deviation of the inner/outer torque ratio"), worst, 0.0);
        assert!(used >= 20, "{tag}: only {used} samples carry torque");
        assert!(worst < 1e-9, "{tag}: inner / outer sprocket torque deviates from 1 - |s| = {} by {worst:.3e}", 1.0 - steer.abs());
    }
}

/// Verify that pairing the M113 `Simple` engine with `Automatic (simple map)` selects higher gears and keeps the
/// engine speed below the 1500 rpm (157 rad/s) upshift threshold.
#[test]
fn tracked_simple_engine_keeps_the_selected_automatic_simple_map_transmission() {
    if crate::common::skip_if_slow("tracked vehicle runs") {
        return;
    }
    let r = run(&tracked(&[ENGINE_ROWS[0], TRANS_ROW], 9.0, 0.6, Drive::throttle(1.0)), 0);
    let (_, we) = window_of(&r, "M113", "engine speed", 0.1, 0.6);
    let (_, g) = window_of(&r, "M113", "gear", 0.1, 0.6);
    let w_max = we.iter().cloned().fold(0.0_f64, f64::max);
    let g_max = g.iter().cloned().fold(0.0_f64, f64::max);
    measure("vehicle_tracked engine Simple with transmission simple map: highest gear", g_max, 2.0);
    measure("vehicle_tracked engine Simple with transmission simple map: peak engine speed [rad/s]", w_max, 1500.0 * RPM);
    assert!(
        g_max > 1.5 && w_max < 1.03 * 1500.0 * RPM,
        "the box did not shift: gear {g_max}, engine speed up to {w_max:.0} rad/s against the upshift speed {:.0} rad/s",
        1500.0 * RPM
    );
}
