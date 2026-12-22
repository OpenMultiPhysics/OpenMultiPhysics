//! Options of the predefined wheeled and tracked vehicle components, of the data-file driver and of the height-map
//! terrain: each option is built into a small model and shows the behaviour that defines it.
//!
//! * `vehicle_wheeled` `drive`: a vehicle in free fall (no ground contact) with a constant throttle. The driveline
//!   splits the driveshaft torque over the driven axles through (open) differentials, which are torque splitters, so
//!   the driven axles carry equal torque sums and the undriven axles none: front axle only (FWD) and all four axles of
//!   the M-Role model (simple XWD) to 1e-6 (0 observed), the undriven axles carry less than 1e-4 of the driven mean (0
//!   observed). The shaft-based 6x6 and 8x8 options are the isolated tests at the end of the drive section (the 6x6 has
//!   its front axle hung on by a locked clutch, so that the axle torques are not equal and the balance is taken on the
//!   ground; the 8x8 is checked by the equal torques of its four driven axles, 9e-11 observed).
//! * `vehicle_wheeled` `steering`: parked vehicle, steering input ramped to 0.5, held, and then to +1. The front wheels
//!   turn to the left (positive angle), and the mean angle at input 0.5 is 0.5 of that at input 1 within ±0.06 of the
//!   ratio (0.03 observed at most; the sine of the linkage geometry; the spread of the two wheels of an Ackermann layout
//!   cancels in the mean). The "Maximum Steering Angle" of the vehicle file (30.23 deg)
//!   is only recorded (`measure`): the vehicle builder does not use that field (pitman 0.97, rack-pinion 0.74 of it).
//! * `vehicle_wheeled` `tire` (Reissner shell): wheel speed times tire radius equals the initial speed to 1e-6 (0
//!   observed), as for the deformable tires of the `veh_tire` files (see `options_tire.rs`).
//! * `vehicle_wheeled` `transmission` (CVT): ω_engine r(ω_driveshaft) = ω_driveshaft, r interpolated linearly between
//!   the minimum and maximum ratio of `HMMWV_AutomaticTransmissionSimpleCVT.json` over the driveshaft speed range
//!   (0.5 % on the samples with an engine speed above 20 rad/s; 2.5e-3 observed at most).
//! * `vehicle_tracked` `brake` (shafts): the M113 brakes on both sides have the same maximum torque (10 kN m) as the
//!   simple brake, so that the same pedal gives the same deceleration while both sprockets roll forward; ratio within
//!   5 %. Over 0.3-0.7 s (pedal 0.5 held constant, both sprockets > 2 rad/s), the shafts brake gives 3.10 m/s^2 against
//!   3.06 m/s^2 for the simple brake (+1.6 %, after aligning `ChTrackBrakeShafts`'s chassis reaction shaft direction
//!   `(0, -1, 0)` with `ChSprocket`). Beyond ~0.85 s the slacker right track (64 shoes vs 63 on the left) reaches zero
//!   speed; `ChLinkLockBrake` has no sticking constraint and flips/zeroes its torque around zero speed, lowering the
//!   simple brake's deceleration over 0.9-1.3 s to 1.94 m/s^2 against 2.45 m/s^2 for the shaft clutch brake.
//! * `vehicle_tracked` `shoe` (double pin): with 63 shoes on the left track and 64 on the right, the left track is one
//!   pitch shorter, so the idler spring (k = 1 MN/m) tightens it: T_L - T_R = k p_d / (1 + cos θ)^2 with the pitch
//!   p_d = 0.1524 m of the double-pin shoe (shoe 0.0984 m plus connector 0.054 m) and the lower-strand angle θ = 8 deg
//!   (4 to 17 deg, see `vehicle_track_tension.rs`), 39.0 kN, to the 18 % that the analysis of that test gives for
//!   the sampling noise of the maximum-shoe statistic (the output is sampled every 10 ms over 0.8 s). The sampling
//!   noise is not the cause of a deviation: with the single-pin shoe the same run gives 36.4 kN (-6.7 %, sub-window
//!   values 28 and 45 kN), with the double-pin shoe 51.1 kN (+31 %, sub-window values 51.9 and 50.2 kN, with the
//!   right track 26 kN less tense than the single-pin one): a model finding, the assertion keeps the 18 % limit.
//!   The difference to the single-pin track is not asserted otherwise: it depends on the offset of the pin axes from
//!   the wheel surfaces, which the pitch alone does not give.
//! * `vehicle_driver` data file: the throttle, steering and brake input channels follow the linear interpolation of
//!   the time table of the file; the driver applies the inputs of the step before, so the deviation is the largest
//!   slope times the step, 0.4/3 s^-1 x 2e-3 s = 2.7e-4 (observed exactly), limit 5e-4.
//! * `vehicle_terrain` height map: a uniform grey bitmap of level g gives a flat plane at the height hmax g / 255
//!   (surface height 0), so a parked vehicle rests higher than on flat rigid ground by that height, to 1 micrometre
//!   (4e-16 observed: both runs settle to the same state).
//!
//! Options that the predefined models cannot realise (a simple-CVT or manual transmission on the tracked models, a
//! manual transmission and a corotational FE tire on the wheeled models) are not offered by the choice lists.

use super::options_rig::*;
use crate::common::*;
use omp::model::SteppingMode;

fn wheeled(model: &str, extra: &[(&str, Value)], z0: f64, speed: f64, dt: f64, t_end: f64, out_dt: f64, drive: Drive) -> Project {
    let mut b = B::new("vehicle_option", "");
    let mut params: Vec<(&str, Value)> =
        vec![("model", ch(model)), ("init_pos", v3(0.0, 0.0, z0)), ("init_speed", n(speed))];
    for (k, v) in extra {
        params.push((*k, v.clone()));
    }
    let v = b.add("vehicle_wheeled", "Veh", 300.0, 100.0, &params);
    let t = b.add("vehicle_terrain", "Road", 100.0, 250.0, &[("type", ch("Flat rigid"))]);
    let d = b.add(
        "vehicle_driver",
        "Driver",
        500.0,
        250.0,
        &[
            ("type", ch("Open-loop inputs")),
            ("throttle", f(drive.throttle)),
            ("steering", f(drive.steering)),
            ("braking", f(drive.braking)),
        ],
    );
    b.con(t, "vehicle", v, "systems");
    b.con(d, "vehicle", v, "systems");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.substeps.mode = SteppingMode::Fixed;
    p.study.t_end = t_end;
    p.study.dt = dt;
    p.study.out_dt = out_dt;
    p.study.solver_qr = true;
    p
}

fn mean_of(r: &CaseResult, name: &str, t0: f64, t1: f64) -> f64 {
    mean(&window(r, name, t0, t1).1)
}

fn axle_torque_sum(r: &CaseResult, a: usize) -> f64 {
    axle_torque_sum_in(r, a, 0.35, 0.65)
}

fn axle_torque_sum_in(r: &CaseResult, a: usize, t0: f64, t1: f64) -> f64 {
    (mean_of(r, &format!("wheel {}L drive torque", a + 1), t0, t1) + mean_of(r, &format!("wheel {}R drive torque", a + 1), t0, t1)).abs()
}

// ---------------------------------------------------------------------------------------------------------------------
// vehicle_wheeled drive
// ---------------------------------------------------------------------------------------------------------------------

/// (kind, key, option, model, driven axles)
const DRIVE_ROWS: &[(&str, &str, &str, &str, &[usize])] = &[
    ("vehicle_wheeled", "drive", "FWD", "HMMWV (full)", &[0]),
    ("vehicle_wheeled", "drive", "Simple XWD", "M-Role (full)", &[0, 1, 2, 3]),
];

fn drive_row(row: &(&str, &str, &str, &str, &[usize])) {
    let &(_, key, opt, model, driven) = row;
    let n_axles = if model == "M-Role (full)" { 4 } else { 2 };
    let p = wheeled(model, &[(key, ch(opt))], 4.5, 18.0, 2e-3, 0.7, 0.01, Drive::throttle(0.4));
    let r = run(&p, 0);
    let tq: Vec<f64> = (0..n_axles).map(|a| axle_torque_sum(&r, a)).collect();
    let m = driven.iter().map(|a| tq[*a]).sum::<f64>() / driven.len() as f64;
    let tag = format!("{model} drive {opt}");
    assert!(m > 30.0, "{tag}: driven axles carry no torque ({tq:?} N m)");
    // Open differentials split the torque equally: the deviations observed are 0 (FWD, simple XWD) and 1e-10 (8x8, the
    // solver tolerance), so 1e-6 for the driven and 1e-4 of the driven mean for the undriven axles (0 observed)
    for a in 0..n_axles {
        if driven.contains(&a) {
            measure(&format!("{tag} axle {} torque / mean driven", a + 1), tq[a] / m, 1.0);
            assert_rel_close(tq[a], m, 1e-6, &format!("{tag}: torque of driven axle {}", a + 1));
        } else {
            measure(&format!("{tag} axle {} torque / mean driven", a + 1), tq[a] / m, 0.0);
            assert!(tq[a] < 1e-4 * m, "{tag}: undriven axle {} carries {} N m (driven mean {m})", a + 1, tq[a]);
        }
    }
}

#[test]
fn wheeled_drive_options_drive_the_listed_axles() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    sweep("vehicle_wheeled drive", DRIVE_ROWS, |r| format!("{} / {}: {}", r.0, r.1, r.2), drive_row);
}

// Isolated tests of the shaft-based all-wheel drives:
//  * AWD 6x6: Chrono's 6WD shafts driveline is a 6x4 (central differential to the two rear axles) until the hang-on
//    clutch to the front axle is locked; the bridge locks it, so that all three axles of the M-Role carry torque (the
//    front axle had 0.06 N m of the 283 N m driveshaft torque with the clutch open). The torque split of the locked
//    clutch is not fixed by the template, so the test asserts that every driven axle carries a share (more than 5 % of
//    the sum), that the two rear axles, behind an open differential, carry the same torque (1e-3; 9e-5 observed) and
//    that the axle torques add up to the driveshaft torque divided by the conical gear ratio (0.2 of the M-Role 6WD
//    driveline in chrono_models, front and rear). The balance needs a vehicle that is not spinning up its driveline: in
//    free fall the wheels accelerate with the whole torque, and the inertia of the driveshaft and the differentials,
//    which turns 5 times faster than the wheels, takes 22 % of the driveshaft torque (sum 3.92 times the driveshaft
//    torque instead of 5, with every solver choice alike: the vehicle study uses a direct solver). The vehicle,
//    released 1.2 m above flat ground, lands within half a second and the means are taken over 1.8-2.4 s of the drive
//    on the ground, where the sum is 4.97 times the driveshaft torque (-0.7 %); the limit is 2 %.
//  * AWD 8x8: the reported spindle torque was -2 on the right wheel for +1 on the left, on all four axles (1105 and
//    -2210 N m at full throttle), from `ChShaftsDriveline8WD::GetSpindleTorque` reading the differential reactions
//    instead of the clutch reactions (fixed in Chrono).

const AWD6_ROW: (&str, &str, &str) = ("vehicle_wheeled", "drive", "AWD 6x6");

#[test]
fn wheeled_awd_6x6_drive_option_drives_the_listed_axles() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    let row = AWD6_ROW;
    let p = wheeled("M-Role (full)", &[(row.1, ch(row.2))], 1.2, 18.0, 2e-3, 2.5, 0.01, Drive::throttle(0.4));
    let r = run(&p, 0);
    let (t0, t1) = (1.8, 2.4);
    let driven = [0usize, 2, 3];
    let tq: Vec<f64> = (0..4).map(|a| axle_torque_sum_in(&r, a, t0, t1)).collect();
    let sum: f64 = driven.iter().map(|a| tq[*a]).sum();
    let ds = mean_of(&r, "driveshaft torque", t0, t1).abs();
    let expect = ds / 0.2;
    measure("M-Role drive AWD 6x6 axle torques", sum, expect);
    measure("M-Role drive AWD 6x6 rear axle 4 / axle 3", tq[3] / tq[2], 1.0);
    for a in driven {
        measure(&format!("M-Role drive AWD 6x6 axle {} torque / sum", a + 1), tq[a] / sum, 1.0 / 3.0);
        assert!(tq[a] > 0.05 * sum, "AWD 6x6: axle {} carries {} N m of {sum} N m ({tq:?})", a + 1, tq[a]);
    }
    assert!(tq[1] < 1e-4 * sum, "AWD 6x6: the undriven second axle carries {} N m ({tq:?})", tq[1]);
    assert_rel_close(tq[3], tq[2], 1e-3, "AWD 6x6: the two rear axles behind the open differential");
    assert_rel_close(sum, expect, 0.02, "AWD 6x6: axle torques vs driveshaft torque / conical gear ratio");
}

#[test]
fn wheeled_awd_8x8_drive_option_drives_the_listed_axles() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    drive_row(&("vehicle_wheeled", "drive", "AWD 8x8", "M-Role (full)", &[0, 1, 2, 3]));
}

// ---------------------------------------------------------------------------------------------------------------------
// vehicle_wheeled steering
// ---------------------------------------------------------------------------------------------------------------------

const STEERING_ROWS: &[(&str, &str, &str)] = &[
    ("vehicle_wheeled", "steering", "Pitman arm (compliant column)"),
    ("vehicle_wheeled", "steering", "Rack-pinion"),
];

fn wheeled_steering_row(row: &(&str, &str, &str)) {
    let &(_, key, opt) = row;
    let drive = Drive {
        throttle: FnSpec::Const { v: 0.0 },
        steering: FnSpec::Table { pts: vec![[0.0, 0.0], [0.4, 0.0], [1.0, 0.5], [1.4, 0.5], [2.0, 1.0], [10.0, 1.0]] },
        braking: FnSpec::Const { v: 1.0 },
    };
    let p = wheeled("HMMWV (full)", &[(key, ch(opt))], 0.65, 0.0, 2e-3, 2.5, 0.05, drive);
    let r = run(&p, 0);
    let mean_angle = |t0: f64, t1: f64| -> f64 {
        0.5 * (mean_of(&r, "wheel 1L steer angle", t0, t1) + mean_of(&r, "wheel 1R steer angle", t0, t1))
    };
    let (half, full) = (mean_angle(1.25, 1.4), mean_angle(2.35, 2.5));
    let lock = 30.23_f64.to_radians();
    let tag = format!("HMMWV steering {opt}");
    measure(&format!("{tag} mean steer angle"), full, lock);
    measure(&format!("{tag} angle(0.5) / angle(1)"), half / full, 0.5);
    assert!(full > 0.0, "{tag}: full left input gives a mean steer angle of {full} rad (half input: {half} rad)");
    // 0.03 observed (pitman 0.514, rack-pinion 0.495): the sine of the linkage geometry, so 0.06
    assert!((half / full - 0.5).abs() < 0.06, "{tag}: angle at input 0.5 is {:.3} of the angle at input 1 (expected 0.5 ± 0.06)", half / full);
}

#[test]
fn wheeled_steering_options_turn_the_front_wheels_to_full_lock() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    sweep("vehicle_wheeled steering", STEERING_ROWS, |r| format!("{} / {}: {}", r.0, r.1, r.2), wheeled_steering_row);
}

// ---------------------------------------------------------------------------------------------------------------------
// vehicle_wheeled tire (deformable) and transmission (CVT)
// ---------------------------------------------------------------------------------------------------------------------

#[test]
fn wheeled_reissner_tire_option_starts_spinning_at_v_over_r() {
    if crate::common::skip_if_slow("deformable tire") {
        return;
    }
    let row = ("vehicle_wheeled", "tire", "Reissner shell");
    let mut p = wheeled("HMMWV (full)", &[(row.1, ch(row.2))], 4.5, 18.0, 5e-4, 0.003, 5e-4, Drive::coast());
    p.study.integrator = Integrator::Hht;
    let r = run(&p, 0);
    let w = channel(&r, "Veh", "wheel 1L angular speed");
    assert!(w.iter().all(|x| x.is_finite()), "wheel speed not finite");
    let radius = r.vehicles.first().and_then(|v| v.wheels.iter().find(|x| x.axle == 0)).expect("front wheel").radius;
    assert!(radius > 0.3 && radius < 0.7, "tire radius {radius} m");
    let v = w[0].abs() * radius;
    measure("vehicle_wheeled tire Reissner shell w R", v, 18.0);
    assert_rel_close(v, 18.0, 1e-6, "Reissner shell tire: wheel speed times tire radius vs 18 m/s");
}

#[test]
fn wheeled_cvt_transmission_option_follows_the_ratio_law() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    let row = ("vehicle_wheeled", "transmission", "Automatic (simple CVT)");
    let p = wheeled("HMMWV (full)", &[(row.1, ch(row.2))], 4.5, 18.0, 2e-3, 0.8, 0.01, Drive::throttle(0.3));
    let r = run(&p, 0);
    let j = load("hmmwv/powertrain/HMMWV_AutomaticTransmissionSimpleCVT.json");
    let (rs, re) = (num(&j, "/Gear Box/Minimum Gear Ratio"), num(&j, "/Gear Box/Maximum Gear Ratio"));
    let (b, e) = (num(&j, "/Gear Box/Driveshaft Speed Begin"), num(&j, "/Gear Box/Driveshaft Speed End"));
    let (_, we) = window(&r, "engine speed", 0.1, 0.8);
    let (_, wd) = window(&r, "driveshaft speed", 0.1, 0.8);
    let (mut used, mut ok) = (0usize, 0usize);
    let mut worst = 0.0_f64;
    for k in 0..we.len() {
        if we[k].abs() < 20.0 {
            continue;
        }
        let ratio = interp(&[[-100.0, rs], [b, rs], [e, re], [e + 100.0, re]], wd[k].abs());
        let expect = ratio * we[k].abs();
        let err = (wd[k].abs() - expect).abs() / expect.max(1e-9);
        worst = worst.max(err);
        used += 1;
        if err < 0.005 {
            ok += 1;
        }
    }
    let frac = ok as f64 / used.max(1) as f64;
    measure("vehicle_wheeled transmission CVT fraction within 0.5 %", frac, 1.0);
    measure("vehicle_wheeled transmission CVT worst deviation", worst, 0.0);
    assert!(used >= 20, "only {used} usable samples");
    assert!(frac >= 0.98, "only {:.0} % of the samples follow the CVT ratio law to 0.5 % (worst {worst:.4})", 100.0 * frac);
}

// ---------------------------------------------------------------------------------------------------------------------
// vehicle_tracked brake (shafts) and shoe (double pin)
// ---------------------------------------------------------------------------------------------------------------------

fn tracked(extra: &[(&str, Value)], z0: f64, speed: f64, t_end: f64, drive: Drive) -> Project {
    let mut b = B::new("tracked_option", "");
    let mut params: Vec<(&str, Value)> = vec![
        ("model", ch("M113")),
        ("engine", ch("Simple")),
        ("transmission", ch("Automatic (simple map)")),
        ("init_pos", v3(0.0, 0.0, z0)),
        ("init_speed", n(speed)),
    ];
    for (k, v) in extra {
        params.push((*k, v.clone()));
    }
    let v = b.add("vehicle_tracked", "M113", 300.0, 100.0, &params);
    let t = b.add("vehicle_terrain", "Ground", 100.0, 250.0, &[("type", ch("Rigid box patch")), ("length", n(200.0)), ("width", n(200.0))]);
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
    // numerics of the Chrono tracked-vehicle demos (SMC tracks: fixed dt <= 0.5 ms with linearized implicit Euler)
    p.study.dt = 5e-4;
    p.study.out_dt = 0.05;
    p.study.max_iters = 800;
    p.study.substeps.mode = SteppingMode::Fixed;
    p.study.integrator = Integrator::EulerImplicitLinearized;
    p.study.solver = Some(omp::model::LinearSolver::BarzilaiBorwein);
    p
}

/// Deceleration of the M113 braked from 4 m/s with pedal 0.5 over the rolling-brake window 0.3-0.7 s [m/s^2].
/// Stopping after ~0.85 s stalls the slacker right sprocket, where `ChLinkLockBrake` lacks a sticking constraint.
fn tracked_decel(brake: &str) -> f64 {
    let drive = Drive {
        throttle: FnSpec::Const { v: 0.0 },
        steering: FnSpec::Const { v: 0.0 },
        braking: FnSpec::Table { pts: vec![[0.0, 0.0], [0.2, 0.0], [0.3, 0.5], [10.0, 0.5]] },
    };
    let r = run(&tracked(&[("brake", ch(brake))], 0.68, 4.0, 0.8, drive), 0);
    let (t, v) = window_of(&r, "M113", "speed", 0.3, 0.7);
    -slope(&t, &v)
}

#[test]
fn tracked_shafts_brake_option_decelerates_like_the_simple_brake() {
    if crate::common::skip_if_slow("tracked vehicle runs") {
        return;
    }
    let row = ("vehicle_tracked", "brake", "Shafts");
    let a_shafts = tracked_decel(row.2);
    let a_simple = tracked_decel("Simple");
    measure("M113 brake Shafts vs Simple deceleration", a_shafts, a_simple);
    assert!(a_simple > 1.0, "simple brake: deceleration {a_simple} m/s^2 (no braking)");
    assert!(a_shafts > 1.0, "shafts brake: deceleration {a_shafts} m/s^2 (no braking)");
    assert_rel_close(a_shafts, a_simple, 0.05, "M113 shafts brake deceleration vs simple brake (same maximum torque)");
}

/// Mean maximum shoe tension of the left and right track over 0.7-1.5 s of the parked M113 [N].
fn tracked_tension(shoe: &str) -> (f64, f64) {
    let drive = Drive::parked();
    let mut p = tracked(&[("shoe", ch(shoe)), ("brake", ch("Shafts"))], 0.68, 0.0, 1.5, drive);
    p.study.out_dt = 0.01;
    let r = run(&p, 0);
    let k0 = r.time.iter().position(|&ti| ti >= 0.7).expect("settled window start");
    let m = |name: &str| {
        let y = channel(&r, "M113", name);
        y[k0..].iter().sum::<f64>() / (y.len() - k0) as f64
    };
    (m("max. track shoe tension L"), m("max. track shoe tension R"))
}

/// The data directory has no visualization mesh for the double-pin shoe (127 "Cannot open file ...
/// meshes/TrackShoeDoublePin.obj" warnings per run); the track is built without it.
#[test]
fn tracked_double_pin_shoe_option_tightens_the_track() {
    if crate::common::skip_if_slow("tracked vehicle runs") {
        return;
    }
    let row = ("vehicle_tracked", "shoe", "Double pin");
    let (l_dp, r_dp) = tracked_tension(row.2);
    let wrap = 1.0 + 8.0_f64.to_radians().cos();
    let k = 1.0e6_f64;
    let want_lr = k * 0.1524 / (wrap * wrap);
    measure("M113 double pin left minus right tension", l_dp - r_dp, want_lr);
    assert!(r_dp > 0.0 && l_dp > 0.0, "tensions {l_dp} N, {r_dp} N");
    assert_rel_close(l_dp - r_dp, want_lr, 0.18, "M113 double-pin track: left (63 shoes) minus right (64 shoes) tension");
}

// ---------------------------------------------------------------------------------------------------------------------
// vehicle_driver data file, vehicle_terrain height map
// ---------------------------------------------------------------------------------------------------------------------

fn temp_path(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("omp_vehicle_option_{}_{name}", std::process::id()))
}

#[test]
fn data_file_driver_option_replays_the_table() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    let row = ("vehicle_driver", "type", "Data file (t, steering, throttle, braking)");
    let path = temp_path("driver.txt");
    // t steering throttle braking: linear ramps, so that the interpolated values are known at every time
    std::fs::write(&path, "0.0 0.0 0.2 0.0\n3.0 0.3 0.6 0.3\n").expect("write driver file");
    let mut b = B::new("data_file_driver", "");
    let v = b.add("vehicle_wheeled", "Veh", 300.0, 100.0, &[("model", ch("HMMWV (full)")), ("init_pos", v3(0.0, 0.0, 0.65))]);
    let t = b.add("vehicle_terrain", "Road", 100.0, 250.0, &[("type", ch("Flat rigid"))]);
    let d = b.add("vehicle_driver", "Driver", 500.0, 250.0, &[(row.1, ch(row.2)), ("file", Value::Text(path.to_string_lossy().to_string()))]);
    b.con(t, "vehicle", v, "systems");
    b.con(d, "vehicle", v, "systems");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.substeps.mode = SteppingMode::Fixed;
    p.study.t_end = 3.0;
    p.study.dt = 2e-3;
    p.study.out_dt = 0.05;
    p.study.solver_qr = true;
    let r = run(&p, 0);
    let _ = std::fs::remove_file(&path);
    let mut worst = 0.0_f64;
    for (name, y0, y1) in [("steering input", 0.0, 0.3), ("throttle input", 0.2, 0.6), ("braking input", 0.0, 0.3)] {
        let y = channel(&r, "Veh", name);
        for (t, yi) in r.time.iter().zip(&y) {
            let want = y0 + (y1 - y0) * (t / 3.0).min(1.0);
            worst = worst.max((yi - want).abs());
        }
    }
    measure("data file driver worst deviation of the input channels", worst, 0.0);
    assert!(worst < 5e-4, "driver inputs deviate from the table by {worst}");
    assert!(mean(&channel(&r, "Veh", "throttle input")) > 0.3, "throttle channel does not follow the file");
}

/// Writes a 16 x 16 pixel 24-bit bitmap of one grey level.
fn write_grey_bmp(path: &std::path::Path, grey: u8) {
    let (w, h) = (16u32, 16u32);
    let row = (w * 3 + 3) / 4 * 4;
    let size = 54 + row * h;
    let mut b: Vec<u8> = vec![];
    b.extend_from_slice(b"BM");
    b.extend_from_slice(&size.to_le_bytes());
    b.extend_from_slice(&[0, 0, 0, 0]);
    b.extend_from_slice(&54u32.to_le_bytes());
    b.extend_from_slice(&40u32.to_le_bytes());
    b.extend_from_slice(&w.to_le_bytes());
    b.extend_from_slice(&h.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&24u16.to_le_bytes());
    b.extend_from_slice(&[0; 24]);
    for _ in 0..h {
        for _ in 0..w {
            b.extend_from_slice(&[grey, grey, grey]);
        }
        b.resize(b.len() + (row - w * 3) as usize, 0);
    }
    std::fs::write(path, b).expect("write bitmap");
}

#[test]
fn height_map_terrain_option_lifts_the_vehicle_by_the_map_height() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    let row = ("vehicle_terrain", "type", "Height map (BMP)");
    let (hmax, grey) = (0.5_f64, 128u8);
    let h = hmax * grey as f64 / 255.0;
    let path = temp_path("height.bmp");
    write_grey_bmp(&path, grey);
    let rest = |terrain: Vec<(&str, Value)>, z0: f64| -> f64 {
        let mut b = B::new("height_map", "");
        let v = b.add("vehicle_wheeled", "Veh", 300.0, 100.0, &[("model", ch("HMMWV (full)")), ("init_pos", v3(0.0, 0.0, z0))]);
        let t = b.add("vehicle_terrain", "Road", 100.0, 250.0, &terrain);
        let d = b.add("vehicle_driver", "Driver", 500.0, 250.0, &[("throttle", f(FnSpec::Const { v: 0.0 })), ("braking", f(FnSpec::Const { v: 1.0 }))]);
        b.con(t, "vehicle", v, "systems");
        b.con(d, "vehicle", v, "systems");
        let mut p = b.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.t_end = 1.5;
        p.study.dt = 2e-3;
        p.study.out_dt = 0.05;
        p.study.solver_qr = true;
        let r = run(&p, 0);
        let z = channel(&r, "Veh", "position z");
        let k0 = r.time.iter().position(|&ti| ti >= 1.2).expect("window");
        z[k0..].iter().sum::<f64>() / (z.len() - k0) as f64
    };
    let z_flat = rest(vec![("type", ch("Flat rigid"))], 0.65);
    let z_map = rest(
        vec![
            (row.1, ch(row.2)),
            ("file", Value::Text(path.to_string_lossy().to_string())),
            ("hmax", n(hmax)),
            ("length", n(200.0)),
            ("width", n(200.0)),
        ],
        0.65 + h,
    );
    let _ = std::fs::remove_file(&path);
    measure("height map terrain: rest height above flat ground", z_map - z_flat, h);
    assert!((z_map - z_flat - h).abs() < 1e-6, "rest height {z_map} m vs flat {z_flat} m: lift {} m, expected {h} m", z_map - z_flat);
}
