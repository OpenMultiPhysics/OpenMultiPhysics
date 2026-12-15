#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, CaseParam, FnSpec, Project, StudyKind, Value};

/// Cam lobe laws on a flat tappet: one cam (9 mm lift, 65 deg flanks, no clearance ramps, 40 mm base circle, 600 cam rpm) drives a flat-faced
/// tappet and a spring-closed valve; the cases change only the cam profile (Polynomial 3-4-5, Cycloidal, Harmonic and a lift table interpolated by the
/// periodic cubic spline). With flank angle D = 65 deg = 1.1345 rad and lift H = 9 mm the peaks of the profile are the textbook values of the laws
/// (Rothbart, Cam Design Handbook; Norton, Cam Design and Manufacturing Handbook):
/// 3-4-5 h = H (10 s^3 - 15 s^4 + 6 s^5), s = phi/D: velocity 1.875 H/D = 14.88 mm/rad, acceleration 5.7735 H/D^2 = 40.37 mm/rad^2, jerk 60 H/D^3 = 369.9 mm/rad^3;
/// cycloidal h = H (s - sin(2 pi s) / (2 pi)): 2 H/D = 15.87 mm/rad, 2 pi H/D^2 = 43.94 mm/rad^2, 4 pi^2 H/D^3 = 243.3 mm/rad^3;
/// harmonic h = H/2 (1 - cos(pi s)): pi H/(2 D) = 12.45 mm/rad, pi^2 H/(2 D^2) = 34.51 mm/rad^2, and a jump of the acceleration at the base circle (the jerk peak
/// is limited by the 0.025 deg grid only);
/// table h = 4.5 mm (1 - cos(phi)) over the whole revolution, an eccentric disc with 4.5 mm eccentricity: velocity and acceleration peaks 4.5 mm/rad and mm/rad^2.
/// For a flat follower the radius of curvature of the profile is rho = r_b + h + h'' (r_b the base circle radius); its minimum is the metric 'smallest radius of curvature'.
/// For the eccentric disc rho = r_b + 4.5 mm = 44.5 mm everywhere, the radius of the disc.
pub fn build() -> Project {
    let mut b = B::new(
        "Cam profile laws - 3-4-5, cycloidal, harmonic and tabulated lobes on a flat follower (cases)",
        concat!(
            "One cam on a flat-faced tappet (face radius 20 mm) and a poppet valve with a 340 N, 40 N/mm return spring; the valve train runs at 600 cam rpm, far below the kinematic float speed (about 2.9 to 3.3 thousand rpm for the three analytic lobes and 9.3 thousand rpm for the gentle tabulated eccentric, reported as a metric), so the valve follows the cam lift (peak 8.995 mm of the 9 mm cam lift, the difference is the elastic compression of the contact chain).
",
            "The four cases change only the cam profile: 'Polynomial 3-4-5', 'Cycloidal', 'Harmonic' and 'Lift table / data file (spline)', the last given as a lift table of 73 points at 5 deg (an eccentric disc, lift 4.5 mm (1 - cos(cam angle))). Flanks are 65 deg from the seat to the nose (flank angle D = 1.1345 rad), the cam lift is H = 9 mm and no clearance ramps are used, so the closed-form cam laws apply directly.
",
            "Analytic check (Rothbart, Cam Design Handbook; Norton, Cam Design and Manufacturing Handbook), peak acceleration of the profile in mm/rad^2 (metric 'profile maximum acceleration'): 3-4-5: 5.7735 H/D^2 = 40.37 (measured 40.374); cycloidal: 2 pi H/D^2 = 43.94 (43.938); harmonic: pi^2 H/(2 D^2) = 34.51 (34.509); eccentric-disc table: 4.5 (4.503). Peak jerk 'profile peak jerk' in mm/rad^3: 3-4-5: 60 H/D^3 = 369.9 (369.85); cycloidal: 4 pi^2 H/D^3 = 243.3 (243.35); table: 4.5 (4.497); the harmonic law has an acceleration step at the ends of the flank, so its jerk peak (95.6 here) only reflects the 0.025 deg grid.
",
            "The lift velocity of the cam at 600 rpm (omega = 62.83 rad/s) is omega times the velocity peak: 3-4-5: 1.875 H/D = 14.88 mm/rad gives 0.935 m/s (measured 0.9346); cycloidal 2 H/D = 15.87 mm/rad gives 0.997 m/s (0.9969); harmonic pi H/(2 D) = 12.45 mm/rad gives 0.782 m/s (0.7830); table 4.5 mm/rad gives 0.283 m/s (0.2827); the lift acceleration channel peaks at omega^2 times the acceleration peaks (159.4, 173.4, 136.2 and 17.8 m/s^2 from the closed forms; 159.4, 173.4, 136.2 and 17.8 measured).
",
            "For the flat tappet face the radius of curvature of the profile is rho = r_b + h + h'' with r_b = 40 mm: the smallest radius of curvature is 8.00 mm for 3-4-5, 4.22 mm for cycloidal, 14.49 mm for harmonic (40 + 9 - 34.51) and exactly the disc radius 44.50 mm for the eccentric table (measured 44.497). The sharper laws (higher acceleration) leave less radius of curvature and a higher peak Hertz stress (507, 692, 385 and 222 MPa) and peak cam torque (8.4, 8.9, 7.1 and 2.6 N m).
",
            "The flat face also needs the contact offset |dh/dphi| (peak 15.9 mm/rad for cycloidal) to stay within the face radius of 20 mm.",
        ),
    );
    let cam = b.add(
        "vt_cam",
        "Cam",
        0.0,
        100.0,
        &[
            ("profile", Value::Param("profile".into())),
            ("lift", n(9.0)),
            ("nose", n(180.0)),
            ("dur_open", n(65.0)),
            ("dur_close", n(65.0)),
            ("ramp_h", n(0.0)),
            ("ramp_dur", n(0.0)),
            ("base_r", n(40.0)),
            ("width", n(12.0)),
            ("speed_drive", ch("Speed function")),
            ("rpm", fc(600.0)),
            ("table", f(FnSpec::Table { pts: vec![[0.0, 0.0], [5.0, 0.017123858587145047], [10.0, 0.06836511144506391], [15.0, 0.1533337816991926], [20.0, 0.2713832064634121], [25.0, 0.4216149583350753], [30.0, 0.6028856829700258], [35.0, 0.8138158006995369], [40.0, 1.052800005964599], [45.0, 1.318019484660536], [50.0, 1.607455756410573], [55.0, 1.9189060364202928], [60.0, 2.2499999999999996], [65.0, 2.5982178221668524], [70.0, 2.96090935503449], [75.0, 3.3353142970386567], [80.0, 3.7185832004988133], [85.0, 4.107799157635538], [90.0, 4.499999999999999], [95.0, 4.892200842364462], [100.0, 5.281416799501186], [105.0, 5.664685702961343], [110.0, 6.039090644965509], [115.0, 6.401782177833146], [120.0, 6.749999999999999], [125.0, 7.081093963579708], [130.0, 7.392544243589427], [135.0, 7.681980515339464], [140.0, 7.947199994035401], [145.0, 8.186184199300463], [150.0, 8.397114317029974], [155.0, 8.578385041664925], [160.0, 8.728616793536588], [165.0, 8.846666218300808], [170.0, 8.931634888554937], [175.0, 8.982876141412856], [180.0, 9.0], [185.0, 8.982876141412856], [190.0, 8.931634888554937], [195.0, 8.846666218300808], [200.0, 8.728616793536588], [205.0, 8.578385041664925], [210.0, 8.397114317029974], [215.0, 8.186184199300463], [220.0, 7.947199994035401], [225.0, 7.681980515339465], [230.0, 7.392544243589428], [235.0, 7.081093963579709], [240.0, 6.750000000000002], [245.0, 6.401782177833146], [250.0, 6.039090644965508], [255.0, 5.664685702961343], [260.0, 5.281416799501186], [265.0, 4.892200842364462], [270.0, 4.500000000000001], [275.0, 4.107799157635539], [280.0, 3.718583200498815], [285.0, 3.335314297038659], [290.0, 2.9609093550344894], [295.0, 2.598217822166852], [300.0, 2.2499999999999996], [305.0, 1.9189060364202928], [310.0, 1.6074557564105734], [315.0, 1.3180194846605369], [320.0, 1.0528000059645999], [325.0, 0.813815800699538], [330.0, 0.6028856829700273], [335.0, 0.4216149583350748], [340.0, 0.2713832064634121], [345.0, 0.1533337816991926], [350.0, 0.06836511144506391], [355.0, 0.017123858587145047], [360.0, 0.0]] })),
            ("show_profile", yes()),
        ],
    );
    let flat_tappet = b.add(
        "vt_tappet",
        "Flat tappet",
        250.0,
        100.0,
        &[
            ("mass", n(70.0)),
            ("k_in", n(400000.0)),
            ("zeta", n(0.1)),
            ("face", ch("Flat tappet face")),
            ("r_face", n(20.0)),
            ("return_force", n(25.0)),
        ],
    );
    let valve = b.add(
        "vt_valve",
        "Valve",
        500.0,
        100.0,
        &[
            ("mass", n(85.0)),
            ("k_tip", n(200000.0)),
            ("zeta", n(0.1)),
            ("tip_lash", n(0.0)),
            ("k_seat", n(100000.0)),
            ("seat_zeta", n(0.3)),
        ],
    );
    let valve_spring = b.add(
        "vt_spring",
        "Valve spring",
        500.0,
        250.0,
        &[
            ("preload", n(340.0)),
            ("rate", n(40.0)),
            ("damping", n(2.0)),
            ("mass", n(30.0)),
        ],
    );
    b.con(cam, "follower", flat_tappet, "in");
    b.con(flat_tappet, "out", valve, "in");
    b.con(valve_spring, "valve", valve, "spring");
    b.p.cases.cases = vec![Case { name: "3-4-5 polynomial".into(), active: true }, Case { name: "Cycloidal".into(), active: true }, Case { name: "Harmonic".into(), active: true }, Case { name: "Table (eccentric disc)".into(), active: true }];
    b.p.cases.choice_params = vec![
        ChoiceCaseParam { name: "profile".into(), description: String::new(), options: vec!["Polynomial 3-4-5".into(), "Cycloidal".into(), "Harmonic".into(), "Lift table / data file (spline)".into()], values: vec!["Polynomial 3-4-5".into(), "Cycloidal".into(), "Harmonic".into(), "Lift table / data file (spline)".into()] },
    ];
    let s = &mut b.p.study;
s.kind = StudyKind::Transient;
s.gravity = [0.0, 0.0, 0.0];
s.t_end = 0.2;
s.dt = 0.0002;
s.out_dt = 0.0005;
    b.p
}
