//! Vehicle roll and pitch channels are not swapped: a braked HMMWV parked on a 10 degree slope pitches by the slope
//! angle when it faces up the slope and rolls by the slope angle when it stands across it.
//!
//! Reference (geometry): the chassis lies parallel to the terrain plane z = x·tan(10°), a rotation of 10° = 0.1745 rad
//! about the world Y axis. The channels are the Cardan ZYX angles of the chassis (X forward, Y left, Z up): roll is
//! the rotation about the forward axis (positive, left side up), pitch the rotation about the left axis (positive,
//! nose down).
//! * heading +X (facing up the slope): nose up, pitch = −10°, roll = 0;
//! * heading +Y (the slope rises to the right of the vehicle): right side up, roll = −10°, pitch = 0.
//!
//! The terrain is an OBJ mesh of two triangles written here. The wheel brakes are fully applied (the tire friction of
//! 0.9 holds the vehicle: tan 10° = 0.18), so the vehicle comes to rest after the initial drop. Tolerances: the suspension
//! and the tires are compliant, so the chassis does not lie exactly in the slope plane. The run of this model gave
//! pitch −0.1752 rad against −0.1745 (0.4 %) and roll −0.1819 rad (4 %, the lateral load shifts the sprung mass
//! sideways); the main angle must be within 0.03 rad (1.7°) of the slope, the other one below 0.02 rad (1.1°).
//! Before the fix pitch and roll were interchanged, so each case showed the slope in the wrong channel.

use crate::common::*;

fn parked(obj: &str, yaw: f64) -> (f64, f64) {
    let mut bld = B::new("HMMWV on a slope", "");
    let v = bld.add(
        "vehicle_wheeled",
        "HMMWV",
        300.0,
        100.0,
        &[("model", ch("HMMWV (full)")), ("tire", ch("TMeasy")), ("init_pos", v3(0.0, 0.0, 0.7)), ("init_yaw", n(yaw))],
    );
    let t = bld.add(
        "vehicle_terrain",
        "Slope",
        100.0,
        250.0,
        &[("type", ch("Rigid mesh (OBJ)")), ("file", Value::Text(obj.to_string()))],
    );
    let d = bld.add(
        "vehicle_driver",
        "Driver",
        500.0,
        250.0,
        &[("throttle", f(FnSpec::Const { v: 0.0 })), ("braking", f(FnSpec::Const { v: 1.0 }))],
    );
    bld.con(t, "vehicle", v, "systems");
    bld.con(d, "vehicle", v, "systems");
    let mut p = bld.p;
    p.study.t_end = 3.0;
    p.study.dt = 2e-3;
    p.study.out_dt = 0.02;
    let r = run(&p, 0);
    let mean_last = |name: &str| {
        let y = channel(&r, "HMMWV", name);
        let k = r.time.iter().position(|t| *t >= 2.5).expect("time");
        y[k..].iter().sum::<f64>() / (y.len() - k) as f64
    };
    (mean_last("roll"), mean_last("pitch"))
}

#[test]
fn vehicle_roll_pitch_on_slope() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    let theta = 10f64.to_radians();
    let (l, tn) = (60.0, theta.tan());
    let obj = format!(
        "v {} {} {}\nv {} {} {}\nv {} {} {}\nv {} {} {}\nf 1 2 3\nf 1 3 4\n",
        -l,
        -l,
        -l * tn,
        l,
        -l,
        l * tn,
        l,
        l,
        l * tn,
        -l,
        l,
        -l * tn
    );
    let path = std::env::temp_dir().join(format!("omp_slope_{}.obj", std::process::id()));
    std::fs::write(&path, obj).expect("write the slope mesh");
    let path = path.to_string_lossy().to_string();

    let (roll, pitch) = parked(&path, 0.0);
    println!("facing up the slope: roll {roll:.4}, pitch {pitch:.4} rad (slope {theta:.4})");
    assert!((pitch + theta).abs() < 0.03, "facing up: pitch {pitch} rad vs −{theta}");
    assert!(roll.abs() < 0.02, "facing up: roll {roll} rad vs 0");

    let (roll, pitch) = parked(&path, 90.0);
    println!("across the slope: roll {roll:.4}, pitch {pitch:.4} rad (slope {theta:.4})");
    assert!((roll + theta).abs() < 0.03, "across: roll {roll} rad vs −{theta}");
    assert!(pitch.abs() < 0.02, "across: pitch {pitch} rad vs 0");
    let _ = std::fs::remove_file(&path);
}
