#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Integrator, Project, StudyKind, Value};

/// One cam drives two valves through an oil column that works as a hydraulic lever: pistons of 200/200 mm² and 200/100 mm² give lift ratios 1:1 and 2:1.
pub fn build() -> Project {
    let mut b = B::new(
        "Closed oil column between tappet and valve - hydraulic lift ratio a_in/a_out",
        "A 5 mm polynomial cam (70° ramps, 1500 rpm) drives a roller tappet whose piston (a_in) pushes a closed rigid oil column onto a valve piston (a_out); the column acts as a hydraulic lever. Two lines share the cam: a_out = 200 mm² (ratio 1:1) and 100 mm² (ratio 2:1). Check: an incompressible closed column transmits the displacement as x_valve = x_tappet·a_in/a_out: peak valve lift 5.0 mm (1:1) and 10.0 mm (2:1) for the 5 mm cam lift. The model gives 4.994 and 9.961 mm (metrics 'maximum lift' against 'kinematic maximum lift' of 5.000 and 10.000 mm): the oil compressibility and the compliance of the valve tip take 0.1 % and 0.4 % of the lift. The valve lands softly on the polynomial closing ramp (maximum seating velocity 24 mm/s and 120 mm/s) and does not bounce. The spring preload 200 N and rate 25 N/mm are low enough to follow the cam at 1500 rpm.",
    );
    let c1 = b.add(
        "vt_cam",
        "Cam",
        118.0,
        167.0,
        &[
            ("profile", ch("Polynomial 4-5-6-7 (zero jerk)")),
            ("lift", n(5.0)),
            ("nose", n(180.0)),
            ("dur_open", n(70.0)),
            ("dur_close", n(70.0)),
            ("ramp_h", n(0.1)),
            ("ramp_dur", n(15.0)),
            ("base_r", n(20.0)),
            ("speed_drive", ch("Speed function")),
            ("rpm", fc(1500.0)),
        ],
    );
    let c2 = b.add("vt_tappet", "Tappet 1to1", 290.0, 110.0, &[("mass", n(60.0)), ("k_in", n(400000.0)), ("zeta", n(0.05)), ("return_force", n(20.0)), ("face", ch("Roller")), ("r_roller", n(10.0))]);
    let c3 = b.add("vt_hydraulic", "Oil column 1to1", 462.0, 110.0, &[("mode", ch("Closed (rigid oil column)")), ("a_in", n(200.0)), ("a_out", n(200.0)), ("a_chk", n(80.0)), ("p_gal", n(5.0))]);
    let c4 = b.add("vt_valve", "Valve 1to1", 634.0, 110.0, &[("mass", n(55.0)), ("k_tip", n(300000.0)), ("zeta", n(0.05)), ("tip_lash", n(0.0)), ("k_seat", n(500000.0)), ("seat_zeta", n(0.4))]);
    let c5 = b.add("vt_spring", "Spring 1to1", 806.0, 110.0, &[("preload", n(200.0)), ("rate", n(25.0)), ("damping", n(2.0)), ("mass", n(25.0))]);
    let c6 = b.add("vt_tappet", "Tappet 2to1", 290.0, 224.0, &[("mass", n(60.0)), ("k_in", n(400000.0)), ("zeta", n(0.05)), ("return_force", n(20.0)), ("face", ch("Roller")), ("r_roller", n(10.0))]);
    let c7 = b.add("vt_hydraulic", "Oil column 2to1", 462.0, 224.0, &[("mode", ch("Closed (rigid oil column)")), ("a_in", n(200.0)), ("a_out", n(100.0)), ("a_chk", n(80.0)), ("p_gal", n(5.0))]);
    let c8 = b.add("vt_valve", "Valve 2to1", 634.0, 224.0, &[("mass", n(55.0)), ("k_tip", n(300000.0)), ("zeta", n(0.05)), ("tip_lash", n(0.0)), ("k_seat", n(500000.0)), ("seat_zeta", n(0.4))]);
    let c9 = b.add("vt_spring", "Spring 2to1", 806.0, 224.0, &[("preload", n(200.0)), ("rate", n(25.0)), ("damping", n(2.0)), ("mass", n(25.0))]);
    b.con(c1, "follower", c2, "in");
    b.con(c2, "out", c3, "in");
    b.con(c3, "out", c4, "in");
    b.con(c5, "valve", c4, "spring");
    b.con(c1, "follower", c6, "in");
    b.con(c6, "out", c7, "in");
    b.con(c7, "out", c8, "in");
    b.con(c9, "valve", c8, "spring");
    b.p.cases.cases = ["Case 1"].iter().map(|c| Case { name: c.to_string(), active: true }).collect();
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.15;
    s.dt = 0.0001;
    s.out_dt = 0.0002;
    s.gravity = [0.0; 3];
    b.p
}
