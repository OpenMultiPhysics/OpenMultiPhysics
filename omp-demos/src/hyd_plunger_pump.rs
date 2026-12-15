#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Cam-driven fuel plunger pump (port-and-helix metering) delivering through a delivery valve into a rail.
pub fn build() -> Project {
    let mut b = B::new(
        "Plunger pump element - port-and-helix metering into a 300 bar rail",
        "Jerk-pump element of a diesel unit pump at 600 rpm cam speed: an 8 mm plunger on a harmonic single-lobe cam (8 mm lift) draws diesel test oil (ISO 4113, 40 °C) from a 4 bar gallery through two 2.5 mm ports, closes them at 2.5 mm lift (geometric start of delivery) and spills the rest of the stroke when the helix uncovers them at 6 mm lift (end of delivery; the spill lift is the rack position, Plunger | h_spill). The chamber (200 mm³ dead volume) delivers through a 1.5 mm bore and a spring-loaded delivery valve into a 300 bar rail; the 2 µm plunger clearance leaks back to the gallery. Analytic check: the geometric delivery per stroke is A_p·(h_spill − h_close) = 50.27 mm² × 3.5 mm = 175.9 mm³; compressing the trapped volume V(h_close) = 476 mm³ from 4 to 300 bar takes V·Δp/B = 9.4 mm³ of it (B ≈ 1.5 GPa), while the throttling of the closing ports builds pressure before the geometric port closure (pre-stroke effect) and delivers about 6 mm³ more; the clearance leaks π·d·c³·Δp/(12·μ·L) ≈ 12 mm³/s, 0.5 mm³ over the delivery. A lumped model of the same element gives 172 mm³ per stroke. Expected: Plunger | delivery per stroke ≈ 172 mm³ (within 5 %) from the second stroke on, a chamber pressure peak a little above the rail pressure (the delivery bore), the mean rail inflow of 172 mm³ × 10 strokes/s = 1.72 cm³/s, a vacuum phase (vapour cavity) between the spill port closing and the fill port opening on the down-stroke, and a cam torque F·dh/dθ with F = (p − p_atm)·A_p ≈ 1.5 kN in delivery (≈ 6 N·m peak).",
    );
    b.add("hyd_setup", "HydraulicSettings", 300.0, -160.0, &[("cavitation", Value::Bool(true))]);
    let gallery = b.add("hyd_ambient", "Gallery", 0.0, 0.0, &[("fluid", ch("Diesel fuel (ISO 4113 test oil)")), ("p", f(FnSpec::Const { v: 4.0 })), ("T", f(FnSpec::Const { v: 313.15 }))]);
    let plunger = b.add(
        "hyd_plunger",
        "Plunger",
        250.0,
        0.0,
        &[
            ("drive", ch("Cam speed")),
            ("rpm", n(600.0)),
            ("phase", n(0.0)),
            ("profile", ch("Harmonic (1 − cos)")),
            ("h_max", n(8.0)),
            ("lobes", i(1)),
            ("d_p", n(8.0)),
            ("v_dead", n(200.0)),
            ("h_close", n(2.5)),
            ("h_spill", f(FnSpec::Const { v: 6.0 })),
            ("d_port", n(2.5)),
            ("n_port", i(2)),
            ("cd_port", n(0.7)),
            ("d_out", n(1.5)),
            ("cd_out", n(0.75)),
            ("gap", n(2.0)),
            ("l_gap", n(20.0)),
        ],
    );
    let dv = b.add(
        "hyd_check_valve",
        "DeliveryValve",
        500.0,
        0.0,
        &[("p_crack", n(0.5)), ("p_full", n(5.0)), ("d_seat", n(4.0)), ("x_max", n(1.0)), ("cd", n(0.7)), ("m", n(2.0)), ("zeta", n(0.6)), ("a_leak", n(0.001))],
    );
    let rail = b.add("hyd_ambient", "Rail", 750.0, 0.0, &[("fluid", ch("Diesel fuel (ISO 4113 test oil)")), ("p", f(FnSpec::Const { v: 300.0 })), ("T", f(FnSpec::Const { v: 313.15 }))]);
    b.con(gallery, "node", plunger, "in");
    b.con(plunger, "out", dv, "in");
    b.con(dv, "out", rail, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.35;
    s.dt = 2e-5;
    s.out_dt = 1e-4;
    s.gravity = [0.0; 3];
    b.p
}
