//! Pushrod of an overhead-valve train: the axial compression is the force over the stiffness E·A/L, and the buckling
//! utilization is the force over the Euler load π²·E·I/(K·L)².
//!
//! Source: axial stiffness of a prismatic bar k = E·A/L and Euler's critical load of a pinned column
//! P_cr = π²·E·I/(K·L)² (Timoshenko & Gere, Theory of Elastic Stability, ch. 2; K = 1 for ball-and-cup ends). The tube is
//! 8 mm outer diameter with a 1.1 mm wall (inner diameter 5.8 mm), 280 mm long, E = 210 GPa:
//! A = π/4·(8² − 5.8²) = 23.85 mm², k = 210 000·23.85/280 = 17 884 N/mm,
//! I = π/64·(8⁴ − 5.8⁴) = 145.5 mm⁴, P_cr = π²·210 000·145.5/280² = 3847 N.
//! Train: cam (6.5 mm polydyne lobe at 60 rpm) → roller lifter → pushrod → rocker 1.6:1 → valve on a 340 N / 52 N/mm
//! spring (peak pushrod force 1.40 kN). A run of the model gives a peak compression of 0.0781 mm at 1397 N (17 884 N/mm)
//! and a buckling utilization of 0.3632 (3847 N).
//! Tolerances: the damping force of the rod contact is c·δ̇ ≈ 0.1 N against 1.4 kN at this speed, so compression·k
//! equals the force within 0.5 % of the peak force at every sample; the peak utilization times P_cr equals the peak
//! force within 0.5 %.

use crate::common::*;

#[test]
fn pushrod_compression_and_buckling_load() {
    let (d_o, wall, len, e_mod) = (8.0, 1.1, 280.0, 210e3); // mm, mm, mm, N/mm²
    let d_i = d_o - 2.0 * wall;
    let area = std::f64::consts::FRAC_PI_4 * (d_o * d_o - d_i * d_i);
    let inertia = std::f64::consts::PI / 64.0 * (d_o.powi(4) - d_i.powi(4));
    let k_axial = e_mod * area / len; // N/mm
    let p_cr = std::f64::consts::PI.powi(2) * e_mod * inertia / (len * len); // N
    let mut b = B::new("pushrod", "");
    let cam = b.add(
        "vt_cam",
        "Cam",
        0.0,
        0.0,
        &[
            ("profile", ch("Polydyne (high speed)")),
            ("lift", n(6.5)),
            ("nose", n(180.0)),
            ("dur_open", n(62.0)),
            ("dur_close", n(62.0)),
            ("ramp_h", n(0.20)),
            ("ramp_dur", n(18.0)),
            ("nose_k", n(4.0)),
            ("base_r", n(18.0)),
            ("speed_drive", ch("Speed function")),
            ("rpm", f(FnSpec::Const { v: 60.0 })),
            ("angle0", n(90.0)),
        ],
    );
    let lifter = b.add(
        "vt_tappet",
        "Lifter",
        200.0,
        0.0,
        &[
            ("mass", n(75.0)),
            ("k_in", n(5e5)),
            ("zeta", n(0.05)),
            ("lash", n(0.0)),
            ("return_force", n(0.0)),
            ("face", ch("Roller")),
            ("r_roller", n(11.0)),
        ],
    );
    let rod = b.add(
        "vt_pushrod",
        "Pushrod",
        400.0,
        0.0,
        &[("mass", n(50.0)), ("length", n(len)), ("diameter", n(d_o)), ("wall", n(wall)), ("e_mod", n(e_mod * 1e-3))],
    );
    let rocker = b.add(
        "vt_rocker",
        "Rocker",
        600.0,
        0.0,
        &[
            ("l_in", n(25.0)),
            ("l_out", n(40.0)),
            ("inertia", n(77.0)),
            ("k_in", n(5e5)),
            ("k_arm", n(5e5)),
            ("zeta", n(0.02)),
            ("lash", n(0.0)),
            ("return_force", n(0.0)),
        ],
    );
    let valve = b.add(
        "vt_valve",
        "Valve",
        800.0,
        0.0,
        &[
            ("mass", n(113.0)),
            ("k_tip", n(5e5)),
            ("zeta", n(0.05)),
            ("tip_lash", n(0.0)),
            ("k_seat", n(5e5)),
            ("seat_zeta", n(0.4)),
        ],
    );
    let spring = b.add(
        "vt_spring",
        "Spring",
        800.0,
        200.0,
        &[("preload", n(340.0)), ("rate", n(52.0)), ("damping", n(2.5)), ("mass", n(30.0))],
    );
    b.con(cam, "follower", lifter, "in");
    b.con(lifter, "out", rod, "in");
    b.con(rod, "out", rocker, "in");
    b.con(rocker, "out", valve, "in");
    b.con(spring, "valve", valve, "spring");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.45;
    s.dt = 1e-4;
    s.out_dt = 1e-3;
    let r = run(&b.p, 0);
    let (force, comp, util) = (
        channel(&r, "Pushrod", "force"),
        channel(&r, "Pushrod", "compression"),
        channel(&r, "Pushrod", "load to buckling load"),
    );
    let f_max = force.iter().cloned().fold(0.0, f64::max);
    assert!(f_max > 1000.0, "peak pushrod force {f_max} N");
    for k in 0..force.len() {
        assert!(
            (comp[k] * k_axial - force[k]).abs() < 0.005 * f_max,
            "t = {}: compression {} mm × {k_axial} N/mm = {} N vs force {} N",
            r.time[k],
            comp[k],
            comp[k] * k_axial,
            force[k]
        );
    }
    let u_max = util.iter().cloned().fold(0.0, f64::max);
    assert!(
        rel(u_max * p_cr, f_max) < 0.005,
        "peak utilization {u_max} × P_cr {p_cr} N = {} N vs peak force {f_max} N",
        u_max * p_cr
    );
}
