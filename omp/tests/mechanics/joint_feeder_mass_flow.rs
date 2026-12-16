//! Vibratory feeder (`feeder`, ChFeeder with virtual vibration): the feeder modifies the non-smooth contacts as if its
//! surface vibrated at high frequency along an inclined line, while the plate itself stays at rest. Parts resting on
//! it are carried at the commanded velocity component along the surface, v_x, so the mass flow of a row of parts
//! through a fixed plane is the mass per unit length times the speed: m_dot = (m_part / pitch) * v_x. The example
//! "feeder_virtual" has three parts of 60 x 40 x 30 mm and 1000 kg/m3 (m = 0.072 kg), 0.15 m apart, commanded to
//! v = (0.2, 0, 0.1) m/s on a plate 1.2 m long.
//!
//! * the plate does not move (|x| < 1e-6 m), and every part moves at exactly the commanded v_x (within 1e-3) once it rests on
//!   the plate; the part (here Part 1, which stays on the plate) is measured for the last second of the run;
//! * the three parts pass a fixed plane x = x_p one after the other at intervals pitch / v_x, so the mass flow
//!   m_dot = m_part / interval equals m_part v_x / pitch within 1.5 % (the crossing instants are interpolated from samples
//!   0.02 s apart) at three commanded speeds, and m_dot is proportional to the commanded speed (1 : 2 : 3);
//! * with the feeder at zero velocity nothing is conveyed: the parts stay where they were dropped.
//! Run times: well below a second per case.

use crate::common::*;

const PITCH: f64 = 0.15;
const M_PART: f64 = 1000.0 * 0.06 * 0.04 * 0.03;

fn feeder_run(vx: f64, vz: f64, t_end: f64) -> CaseResult {
    let mut p = demo_id("feeder_virtual");
    let id = p.components.iter().find(|c| c.name == "Feeder").expect("feeder").id;
    p.set(id, "v", v3(vx, 0.0, vz));
    p.study.t_end = t_end;
    run(&p, 0)
}

/// First time the position x of `part` reaches `plane` (linear interpolation between samples).
fn crossing(r: &CaseResult, part: &str, plane: f64) -> f64 {
    let x = channel(r, part, "position x");
    let k = x
        .iter()
        .position(|v| *v >= plane)
        .unwrap_or_else(|| panic!("{part} never reaches x = {plane} m (last {})", x.last().unwrap()));
    assert!(k > 0, "{part} starts beyond the plane");
    r.time[k - 1] + (r.time[k] - r.time[k - 1]) * (plane - x[k - 1]) / (x[k] - x[k - 1])
}

#[test]
fn feeder_conveys_parts_at_the_commanded_speed_and_mass_flow() {
    // the example commands v = (0.2, 0, 0.1) m/s
    let p = demo_id("feeder_virtual");
    let fd = p.components.iter().find(|c| c.name == "Feeder").expect("feeder");
    assert!(
        matches!(fd.params.get("v"), Some(Value::Vec3(v)) if (v[0] - 0.2).abs() < 1e-12 && v[1] == 0.0),
        "{:?}",
        fd.params.get("v")
    );

    // (commanded vx, vz, t_end, plane x_p)
    let cases = [(0.1, 0.1, 5.0, -0.1), (0.2, 0.1, 3.0, -0.05), (0.3, 0.1, 3.0, 0.0)];
    let mut flows = vec![];
    for (vx, vz, t_end, plane) in cases {
        let r = feeder_run(vx, vz, t_end);
        // the feeder body stays at rest
        let plate = channel(&r, "Plate", "position x");
        assert!(
            plate.iter().all(|x| x.abs() < 1e-6),
            "vx = {vx}: the plate moved by up to {} m",
            plate.iter().fold(0.0f64, |a, x| a.max(x.abs()))
        );
        // Part 1 stays on the plate for the whole run: its speed over the last second is the commanded one
        let v1 = channel(&r, "Part 1", "velocity x");
        for (t, v) in r.time.iter().zip(&v1) {
            if *t >= t_end - 1.0 {
                assert!(rel(*v, vx) < 1e-3, "vx = {vx}: Part 1 moves at {v} m/s at t = {t} s");
            }
        }
        // the three parts cross the plane one pitch / v_x apart: mass flow
        let t3 = crossing(&r, "Part 3", plane);
        let t2 = crossing(&r, "Part 2", plane);
        let t1 = crossing(&r, "Part 1", plane);
        let (dt21, dt32) = (t2 - t3, t1 - t2);
        let expected = PITCH / vx;
        assert!(
            rel(dt21, expected) < 1.5e-2 && rel(dt32, expected) < 1.5e-2,
            "vx = {vx}: passing intervals {dt21} s and {dt32} s vs pitch / v = {expected} s"
        );
        let m_dot = M_PART / (0.5 * (dt21 + dt32));
        let m_dot_exact = M_PART * vx / PITCH;
        assert!(
            rel(m_dot, m_dot_exact) < 1.5e-2,
            "vx = {vx}: mass flow {m_dot} kg/s vs m v / pitch = {m_dot_exact} kg/s"
        );
        flows.push(m_dot);
    }
    // proportional to the commanded speed
    assert!(rel(flows[1] / flows[0], 2.0) < 2e-2, "mass flow ratio 0.2 / 0.1 m/s: {}", flows[1] / flows[0]);
    assert!(rel(flows[2] / flows[0], 3.0) < 2e-2, "mass flow ratio 0.3 / 0.1 m/s: {}", flows[2] / flows[0]);
}

#[test]
fn feeder_at_zero_velocity_conveys_nothing() {
    let r = feeder_run(0.0, 0.0, 3.0);
    for part in ["Part 1", "Part 2", "Part 3"] {
        let x = channel(&r, part, "position x");
        let dx = x.last().unwrap() - x[0];
        assert!(dx.abs() < 1e-4, "{part} moved by {dx} m on a feeder at rest");
    }
}
