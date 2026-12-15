#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, CaseParam, FnSpec, Project, StudyKind, Value};

/// Follower face shapes: three cam-follower pairs with the same 3-4-5 lobes (flanks 65 deg, 45 mm base circle, 600 cam rpm) in which the face of the bucket
/// tappet, of the finger follower (rocker arm) and of the desmodromic closing arm is a case choice: flat, or crowned with a 800 mm or a 100 mm spherical crown.
/// The Hertz line contact of a cylinder of radius rho (the radius of curvature of the cam) on the face has the peak pressure p0 = sqrt(F E* / (pi b R)) with the
/// relative radius 1/R = 1/rho + 1/R_crown (Johnson, Contact Mechanics, Eq. 4.43 and 4.45), so at the same load and angle a crown of radius R_c raises the
/// pressure of a flat follower by sqrt(1 + rho / R_c). The kinematics, valve lifts and cam torques do not depend on the face.
pub fn build() -> Project {
    let mut b = B::new(
        "Follower faces - flat and crowned tappet, finger follower and desmodromic arm (cases)",
        concat!(
            "Three cam-follower pairs on the same 3-4-5 lobe laws (45 mm base circle, 65 deg flanks, 600 cam rpm, no clearance ramps): a cam on a bucket tappet that lifts a spring-closed valve A by 9 mm; a 6 mm cam on a finger follower (rocker 20:30) that opens the springless desmodromic valve B by 9 mm; and a 9 mm closing cam on the desmodromic closing arm that holds valve B to its lift bound (0.05 mm clearance). The cases only change the face of the three followers (tappet, finger follower and closing arm): 'Flat tappet face', and 'Crowned (mushroom) tappet face' with a 800 mm and a 100 mm crown.
",
            "Analytic check (Johnson, Contact Mechanics): the Hertz line-contact pressure p0 = sqrt(F E* / (pi b R)) of a cam of radius of curvature rho on a face with crown R_c has the relative radius 1/R = 1/rho + 1/R_c, so the peak stress of a crowned case divided by the flat case is sqrt(1 + rho/R_c) at the angle of the peak. For the bucket cam the stress peak occurs at the smallest radius of curvature rho = 13.0 mm (r_b + h + h'' on the flat follower: 45 + 8.39 - 40.37 mm): sqrt(1 + 13.0/800) = 1.0081 and sqrt(1 + 13.0/100) = 1.0630, measured 400.96/397.74 = 1.0081 and 422.84/397.74 = 1.0631 (peak Hertz stress 397.7, 401.0, 422.8 MPa). The finger cam and the closing cam have their stress peak elsewhere on the flank (cam radius of curvature 61 mm and about 15.6 mm there, implied equally by the 800 mm and the 100 mm crown): 130.7, 135.6 and 165.9 MPa, and 198.6, 200.5 and 213.7 MPa. The kinematics are independent of the face: cam peak torques (8.36, 0.77 and 0.79 N m), valve A peak lift 8.995 mm, valve B peak lift 9.05 mm (closing arm bound 9.0 mm plus compliance), seating velocities 13.7 mm/s and 1.0 mm/s are identical in the three cases. Valve B has no valve spring: its 'cam separation' count refers to the opening finger leaving its cam on the decelerating flank, where the closing arm positively holds the valve.",
        ),
    );
    let bucket_cam = b.add(
        "vt_cam",
        "Bucket cam",
        0.0,
        0.0,
        &[
            ("lift", n(9.0)),
            ("profile", ch("Polynomial 3-4-5")),
            ("nose", n(180.0)),
            ("dur_open", n(65.0)),
            ("dur_close", n(65.0)),
            ("ramp_h", n(0.0)),
            ("ramp_dur", n(0.0)),
            ("base_r", n(45.0)),
            ("width", n(12.0)),
            ("speed_drive", ch("Speed function")),
            ("rpm", fc(600.0)),
            ("e_star", n(115.0)),
        ],
    );
    let bucket_tappet = b.add(
        "vt_tappet",
        "Bucket tappet",
        250.0,
        0.0,
        &[
            ("mass", n(70.0)),
            ("k_in", n(400000.0)),
            ("zeta", n(0.1)),
            ("face", Value::Param("face".into())),
            ("r_face", n(20.0)),
            ("r_crown", Value::Param("r_crown".into())),
            ("return_force", n(25.0)),
        ],
    );
    let valve_a = b.add(
        "vt_valve",
        "Valve A",
        500.0,
        0.0,
        &[
            ("mass", n(85.0)),
            ("k_tip", n(200000.0)),
            ("zeta", n(0.1)),
            ("tip_lash", n(0.0)),
            ("k_seat", n(100000.0)),
            ("seat_zeta", n(0.3)),
        ],
    );
    let spring_a = b.add(
        "vt_spring",
        "Spring A",
        500.0,
        150.0,
        &[
            ("preload", n(340.0)),
            ("rate", n(40.0)),
            ("damping", n(2.0)),
            ("mass", n(30.0)),
        ],
    );
    let finger_cam = b.add(
        "vt_cam",
        "Finger cam",
        0.0,
        350.0,
        &[
            ("lift", n(6.0)),
            ("profile", ch("Polynomial 3-4-5")),
            ("nose", n(180.0)),
            ("dur_open", n(65.0)),
            ("dur_close", n(65.0)),
            ("ramp_h", n(0.0)),
            ("ramp_dur", n(0.0)),
            ("base_r", n(45.0)),
            ("width", n(12.0)),
            ("speed_drive", ch("Speed function")),
            ("rpm", fc(600.0)),
            ("e_star", n(115.0)),
        ],
    );
    let finger_follower = b.add(
        "vt_rocker",
        "Finger follower",
        250.0,
        350.0,
        &[
            ("l_in", n(20.0)),
            ("l_out", n(30.0)),
            ("inertia", n(25.0)),
            ("k_in", n(500000.0)),
            ("k_arm", n(300000.0)),
            ("zeta", n(0.05)),
            ("return_force", n(10.0)),
            ("face", Value::Param("face".into())),
            ("r_face", n(20.0)),
            ("r_crown", Value::Param("r_crown".into())),
        ],
    );
    let valve_b = b.add(
        "vt_valve",
        "Valve B",
        500.0,
        400.0,
        &[
            ("mass", n(60.0)),
            ("k_tip", n(300000.0)),
            ("zeta", n(0.1)),
            ("tip_lash", n(0.0)),
            ("k_seat", n(100000.0)),
            ("seat_zeta", n(0.3)),
        ],
    );
    let closing_cam = b.add(
        "vt_cam",
        "Closing cam",
        0.0,
        550.0,
        &[
            ("lift", n(9.0)),
            ("profile", ch("Polynomial 3-4-5")),
            ("nose", n(180.0)),
            ("dur_open", n(65.0)),
            ("dur_close", n(65.0)),
            ("ramp_h", n(0.0)),
            ("ramp_dur", n(0.0)),
            ("base_r", n(45.0)),
            ("width", n(12.0)),
            ("speed_drive", ch("Speed function")),
            ("rpm", fc(600.0)),
            ("e_star", n(115.0)),
        ],
    );
    let closing_arm = b.add(
        "vt_desmo",
        "Closing arm",
        250.0,
        550.0,
        &[
            ("l_in", n(20.0)),
            ("l_out", n(20.0)),
            ("inertia", n(25.0)),
            ("k_in", n(500000.0)),
            ("k_arm", n(300000.0)),
            ("return_force", n(10.0)),
            ("clearance", n(0.05)),
            ("face", Value::Param("face".into())),
            ("r_face", n(20.0)),
            ("r_crown", Value::Param("r_crown".into())),
        ],
    );
    b.con(bucket_cam, "follower", bucket_tappet, "in");
    b.con(bucket_tappet, "out", valve_a, "in");
    b.con(spring_a, "valve", valve_a, "spring");
    b.con(finger_cam, "follower", finger_follower, "in");
    b.con(finger_follower, "out", valve_b, "in");
    b.con(closing_cam, "follower", closing_arm, "in");
    b.con(closing_arm, "out", valve_b, "close");
    b.p.cases.cases = vec![Case { name: "Flat".into(), active: true }, Case { name: "Crowned R 800 mm".into(), active: true }, Case { name: "Crowned R 100 mm".into(), active: true }];
    b.p.cases.params = vec![
        CaseParam { name: "r_crown".into(), unit: "mm".into(), description: String::new(), values: vec![800.0, 800.0, 100.0] },
    ];
    b.p.cases.choice_params = vec![
        ChoiceCaseParam { name: "face".into(), description: String::new(), options: vec!["Flat tappet face".into(), "Crowned (mushroom) tappet face".into()], values: vec!["Flat tappet face".into(), "Crowned (mushroom) tappet face".into(), "Crowned (mushroom) tappet face".into()] },
    ];
    let s = &mut b.p.study;
s.kind = StudyKind::Transient;
s.gravity = [0.0, 0.0, 0.0];
s.t_end = 0.2;
s.dt = 0.0002;
s.out_dt = 0.0005;
    b.p
}
