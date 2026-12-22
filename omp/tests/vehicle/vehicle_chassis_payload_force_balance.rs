//! Payload on the `chassis` interface of a wheeled vehicle (JSON-specified HMMWV): the mount force is the weight at rest and the
//! mass times the acceleration under braking, and the tires carry the payload.
//!
//! The payload (m = 1000 kg) is a rigid body on a 6-DOF bushing at its own centre of mass, so the bushing and gravity are
//! the only forces on it and Newton's law fixes the force the bushing transmits: F_payload = m (a - g). The bushing channels
//! give the force on the chassis (the second part) in the bushing frame, which turns with the chassis.
//! * Parked on flat ground with the brakes on, after the drop (mean over 3.0 s to 3.5 s): the vertical mount force is
//!   m g = 9.81 kN (1.5 %: the measured mean is 9.806 kN), the horizontal ones vanish (< 3 % of m g), and the tire
//!   loads add up to the weight of the vehicle plus the payload: with 1000 kg instead of 200 kg the four vertical tire forces
//!   add up to (1000 - 200) kg g more (2 %).
//! * Braking from 6 m/s (the example: pedal 0.3 from 1.5 s), over the window 1.7 s to 2.3 s: the force magnitude equals
//!   m |a - g| of the payload channels at every output (1e-3 of m g: the channels are the same quantity seen from the
//!   body), the mean forward force on the chassis is m times the payload's mean deceleration (3 %: the bushing frame turns with the
//!   chassis, so a little of the weight leaks into the horizontal axis) and m times the vehicle's
//!   (4 %: the mount stretches by a few mm, so the payload's mean deceleration differs from the vehicle's by up to 1.5 %,
//!   3 % allowed between the two).
//! The runs take a few seconds each; skipped with OMP_SKIP_SLOW like the other vehicle tests.

use crate::common::*;

const G: f64 = 9.81;
const WHEELS: [&str; 4] = ["wheel 1L", "wheel 1R", "wheel 2L", "wheel 2R"];

fn comp_id(p: &Project, name: &str) -> u32 {
    p.components.iter().find(|c| c.name == name).unwrap_or_else(|| panic!("component {name}")).id
}

/// The example parked: no speed, brakes on, the payload with mass `m`.
fn parked(m: f64) -> Project {
    let mut p = demo_id("veh_chassis_payload");
    let (v, d, pl) = (comp_id(&p, "JSONVehicle"), comp_id(&p, "Driver"), comp_id(&p, "Payload"));
    p.set(v, "init_speed", n(0.0));
    // Parked on flat ground with zero braking (avoids ChBrakeSimple / ChLinkLockBrake once-per-step chatter).
    p.set(d, "braking", f(FnSpec::Const { v: 0.0 }));
    p.set(pl, "vel", v3(0.0, 0.0, 0.0));
    p.set(pl, "mass", n(m));
    p.set(pl, "inertia", v3(0.1 * m, 0.1 * m, 0.1 * m));
    p.study.t_end = 3.5;
    p
}

fn mean_from(r: &CaseResult, y: &[f64], t0: f64, t1: f64) -> f64 {
    let sel: Vec<f64> = r.time.iter().zip(y).filter(|(t, _)| **t >= t0 && **t <= t1).map(|(_, v)| *v).collect();
    assert!(!sel.is_empty(), "no samples in [{t0}, {t1}]");
    sel.iter().sum::<f64>() / sel.len() as f64
}

fn tire_load(r: &CaseResult) -> f64 {
    let sum: Vec<f64> = (0..r.time.len())
        .map(|i| WHEELS.iter().map(|w| channel(r, "JSONVehicle", &format!("{w} tire force Fz"))[i]).sum())
        .collect();
    mean_from(r, &sum, 3.0, 3.5)
}

#[test]
fn chassis_payload_mount_force_is_the_weight_at_rest_and_the_tires_carry_it() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    let (heavy, light) = (1000.0, 200.0);
    let rh = run(&parked(heavy), 0);
    let fz = mean_from(&rh, &channel(&rh, "Mount", "bushing Fz (local)"), 3.0, 3.5);
    let (fx, fy) = (
        mean_from(&rh, &channel(&rh, "Mount", "bushing Fx (local)"), 3.0, 3.5),
        mean_from(&rh, &channel(&rh, "Mount", "bushing Fy (local)"), 3.0, 3.5),
    );
    assert!(
        rel(-fz, heavy * G) < 5e-3,
        "mount force {fz} N vs the weight {} N (the chassis carries it downwards)",
        heavy * G
    );
    assert!(
        fx.abs() < 1e-2 * heavy * G && fy.abs() < 1e-2 * heavy * G,
        "horizontal mount force ({fx}, {fy}) N at rest"
    );
    let rl = run(&parked(light), 0);
    let fz_l = mean_from(&rl, &channel(&rl, "Mount", "bushing Fz (local)"), 3.0, 3.5);
    assert!(rel(-fz_l, light * G) < 5e-3, "light payload: mount force {fz_l} N vs {} N", light * G);
    // the ground reaction rises by the same amount
    let rise = tire_load(&rh) - tire_load(&rl);
    assert!(
        rel(rise, (heavy - light) * G) < 1e-2,
        "tire loads rise by {rise} N vs (m1 - m2) g = {} N",
        (heavy - light) * G
    );
}

#[test]
fn chassis_payload_mount_force_is_mass_times_acceleration_under_braking() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    let m = 1000.0;
    let r = run(&demo_id("veh_chassis_payload"), 0);
    let n_s = r.time.len();
    let (fx, fy, fz) = (
        channel(&r, "Mount", "bushing Fx (local)"),
        channel(&r, "Mount", "bushing Fy (local)"),
        channel(&r, "Mount", "bushing Fz (local)"),
    );
    let acc = ["x", "y", "z"].map(|a| channel(&r, "Payload", &format!("acceleration {a}")));
    // Newton's law of the payload: the bushing force has the size of m (a - g) at every output (the first sample has no force yet)
    for i in 1..n_s {
        let force = (fx[i].powi(2) + fy[i].powi(2) + fz[i].powi(2)).sqrt();
        let newton = m * (acc[0][i].powi(2) + acc[1][i].powi(2) + (acc[2][i] + G).powi(2)).sqrt();
        assert!(
            (force - newton).abs() < 1e-3 * m * G,
            "t = {} s: bushing force {force} N vs m |a - g| = {newton} N",
            r.time[i]
        );
    }
    let (t0, t1) = (1.7, 2.3);
    let at = |t: f64| r.time.iter().position(|v| *v >= t - 1e-9).unwrap();
    let (i0, i1) = (at(t0), at(t1));
    let decel = |name: &str| {
        -(channel(&r, name, "velocity x")[i1] - channel(&r, name, "velocity x")[i0]) / (r.time[i1] - r.time[i0])
    };
    let (a_payload, a_vehicle) = (decel("Payload"), decel("JSONVehicle"));
    assert!(a_vehicle > 2.5, "the vehicle brakes at {a_vehicle} m/s2");
    assert!(
        rel(a_payload, a_vehicle) < 2e-2,
        "payload decelerates at {a_payload} m/s2, the vehicle at {a_vehicle} m/s2"
    );
    let force = mean_from(&r, &fx, t0, t1);
    assert!(force > 0.0, "the payload pushes the chassis forward under braking: {force} N");
    assert!(rel(force, m * a_payload) < 2e-2, "mean mount force {force} N vs m a (payload) = {} N", m * a_payload);
    assert!(rel(force, m * a_vehicle) < 2.5e-2, "mean mount force {force} N vs m a (vehicle) = {} N", m * a_vehicle);
}
