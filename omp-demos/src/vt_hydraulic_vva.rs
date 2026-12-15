#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Electro-hydraulic lost-motion variable valve actuation: the same cam drives two valves through oil chambers whose spill
/// valve is closed by a solenoid between two cam angles.
pub fn build() -> Project {
    let mut b = B::new(
        "Hydraulic lost-motion valve actuation - full lift and early closing",
        "One cam (9 mm lift, 4-5-6-7 polynomial, 140° flanks) drives two valves through a roller tappet, an oil chamber (200 mm² pistons, 1:1) and a spring-closed valve each. \
         The spill valve of the upper chamber is closed by the solenoid from 100° to 260° cam angle, longer than the cam lobe (so the valve follows the cam at full lift); the spill valve of the lower chamber opens at 165° cam angle, on the opening flank before the nose at 180°, so that the oil escapes, the lift collapses and the spring closes the valve early (lost motion). \
         Cam at 1500 rpm (0.04 s per revolution), 0.3 s. \
         Analytic check: with the spill valve closed the oil column is a rigid transmission with the area ratio a_in/a_out = 1, so the lift of the valve A equals the cam lift (peak 9.0 mm to within 0.02 mm, seating velocity below 0.1 m/s, oil pressure of about 5 bar gallery pressure at rest and the spring pressure plus the inertia pressure in the lift). \
         The valve B follows the same lift until the solenoid opens at 165° (cam lift 8.2 mm at that angle), coasts up a little while the oil escapes (peak lift 8.5 mm, 0.5 mm below the cam lift of the valve A) and then returns to the seat within about 5 ms under the spring force: it lands at 0.15 m/s or less because of the snubber of the output piston (the oil displaced by the piston leaves through a throttled orifice), while the cam is still retreating behind it. \
         The 'spill valve open' channel of the chamber B switches to 1 at 165° of the cam angle; the pressure of the chamber A and B coincide (73 bar peak) until then.",
    );
    let cam = b.add(
        "vt_cam",
        "Cam",
        60.0,
        300.0,
        &[
            ("profile", ch("Polynomial 4-5-6-7 (zero jerk)")),
            ("lift", n(9.0)),
            ("nose", n(180.0)),
            ("dur_open", n(70.0)),
            ("dur_close", n(70.0)),
            ("ramp_h", n(0.10)),
            ("ramp_dur", n(15.0)),
            ("base_r", n(20.0)),
            ("speed_drive", ch("Speed function")),
            ("rpm", f(FnSpec::Const { v: 1500.0 })),
        ],
    );
    let mk = |b: &mut B, tag: &str, y: f32, off: f64| {
        let t = b.add("vt_tappet", &format!("Tappet {tag}"), 260.0, y, &[("mass", n(60.0)), ("k_in", n(4.0e5)), ("zeta", n(0.05)), ("return_force", n(20.0)), ("face", ch("Roller")), ("r_roller", n(10.0))]);
        let h = b.add(
            "vt_hydraulic",
            &format!("Oil chamber {tag}"),
            470.0,
            y,
            &[("mode", ch("Solenoid window (lost motion)")), ("sol_on", n(100.0)), ("sol_off", n(off)), ("a_in", n(200.0)), ("a_out", n(200.0)), ("a_spill", n(8.0)), ("a_chk", n(80.0)), ("p_gal", n(5.0)), ("snub_lift", n(4.0)), ("snub_frac", n(0.1)), ("a_snub", n(20.0))],
        );
        let v = b.add("vt_valve", &format!("Valve {tag}"), 690.0, y, &[("mass", n(55.0)), ("k_tip", n(3.0e5)), ("zeta", n(0.05)), ("tip_lash", n(0.0)), ("k_seat", n(5.0e5)), ("seat_zeta", n(0.4))]);
        let s = b.add("vt_spring", &format!("Spring {tag}"), 690.0, y + 150.0, &[("preload", n(200.0)), ("rate", n(25.0)), ("damping", n(2.0)), ("mass", n(25.0))]);
        b.con(cam, "follower", t, "in");
        b.con(t, "out", h, "in");
        b.con(h, "out", v, "in");
        b.con(s, "valve", v, "spring");
    };
    mk(&mut b, "A", 140.0, 260.0);
    mk(&mut b, "B", 470.0, 165.0);
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.3;
    s.dt = 1e-4;
    s.out_dt = 2e-4;
    b.p
}
