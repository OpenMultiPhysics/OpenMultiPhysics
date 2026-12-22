//! Mirrors Chrono's btest_VEH_hmmwvDLC: the full HMMWV (TMeasy tires, AWD) runs a double lane
//! change with the path-follower driver at 12 m/s on rigid ground. The vehicle holds its
//! speed, moves over by the lane offset and returns to the original lane.

use crate::common::*;

#[test]
fn hmmwv_double_lane_change() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    let offset = 3.6;
    let mut bld = B::new("HMMWV DLC", "");
    let v = bld.add(
        "vehicle_wheeled",
        "HMMWV",
        300.0,
        100.0,
        &[
            ("model", ch("HMMWV (full)")),
            ("tire", ch("TMeasy")),
            ("drive", ch("AWD")),
            ("init_pos", v3(0.0, 0.0, 0.7)),
            ("init_speed", n(12.0)),
        ],
    );
    let t = bld.add(
        "vehicle_terrain",
        "Road",
        100.0,
        250.0,
        &[("type", ch("Rigid box patch")), ("length", n(400.0)), ("width", n(40.0))],
    );
    let row = ("vehicle_driver", "path", "Double lane change");
    let d = bld.add(
        row.0,
        "Driver",
        500.0,
        250.0,
        &[
            ("type", ch("Path follower")),
            (row.1, ch(row.2)),
            ("path_length", n(25.0)),
            ("offset", n(offset)),
            ("speed", f(FnSpec::Const { v: 12.0 })),
        ],
    );
    bld.con(t, "vehicle", v, "systems");
    bld.con(d, "vehicle", v, "systems");
    let mut p = bld.p;
    // the lane change is over after ~8 s (≈ 100 m at 12 m/s), where the path ends
    p.study.t_end = 8.4;
    p.study.dt = 2e-3;
    p.study.out_dt = 0.05;
    let r = run(&p, 0);
    let y = channel(&r, "HMMWV", "position y");
    let speed = channel(&r, "HMMWV", "speed");
    let ymax =
        y.iter().cloned().fold(f64::NEG_INFINITY, f64::max).max(-y.iter().cloned().fold(f64::INFINITY, f64::min));
    assert!((ymax - offset).abs() < 0.35, "lateral excursion {ymax} m vs lane offset {offset} m");
    assert!(y.last().unwrap().abs() < 0.20, "back in the original lane: {} m", y.last().unwrap());
    let v_end = *speed.last().unwrap();
    assert!((v_end - 12.0).abs() < 0.4, "speed {v_end} m/s vs target 12.0 m/s");
}
