//! Chassis aerodynamic drag of a wheeled vehicle (ChChassis::SetAerodynamicDrag, F = ½·ρ·Cd·A·v² along
//! the chassis x axis at the center of mass): a coast-down of the same HMMWV on flat rigid terrain in
//! three runs. The driver accelerates with full throttle (to 20 m/s, the top speed of the automatic
//! HMMWV in 3rd gear), then coasts with throttle and brake at zero:
//!
//! 1. no drag (Cd = 0),
//! 2. drag, Cd = 1.2, A = 2.6 m², ρ = 1.225 kg/m³ (k = ½·ρ·Cd·A = 1.911 kg/m),
//! 3. no drag, plus a constant external force F₀ = 600 N against the motion, applied at the center
//!    of mass along the chassis x axis (a `force` component on the chassis).
//!
//! Between 17 and 13 m/s the decelerations at equal speed obey
//!   a₁(v) − a₂(v) = k·v² / m_eff   and   a₁(v) − a₃(v) = F₀ / m_eff.
//! The effective mass m_eff (total mass plus the rotating inertia of wheels and driveline reflected to
//! the translation, which the extra decelerations act on) is therefore measured in the same coast-down
//! with the known force F₀ and the aerodynamic force checked against it: the rolling resistance, the
//! engine braking and every other force are common to the runs at the same speed and cancel in the
//! difference. For plausibility, m_eff must lie above the static mass m = Σ F_z,tire / g plus the
//! rotating wheels Σ I_w / r² (spindle 0.0735, wheel 0.6243, TMeasy tire 6.69, axle 0.4 kg·m² per
//! wheel, HMMWV sources of Chrono; r = v/ω of the wheels) and not more than 25 % above m. Measured:
//! m = 2574 kg, wheels 143 kg, m_eff = 3050 kg (the engine and driveline inertia reflected through
//! the 3rd gear and the conical gears make up the rest, 330 kg).
//!
//! Checks:
//! - The drag channel equals k·v_x² with v_x the center-of-mass velocity projected on the chassis x axis
//!   (world velocity channels and yaw, pitch of the chassis) to 1e-3 (the channel is computed that way).
//!   The `speed` channel is the velocity of the chassis reference point along the chassis x axis, not that
//!   of the center of mass: while the chassis pitches (pitch rate up to 0.5 rad/s) the two differ by up to
//!   0.5 % in speed, 1.9 % in the drag force (start at 25 m/s, first second; 0.8 % in this test), which is
//!   the whole deviation of the drag channel from ½ρCdA·speed²; at constant speed they agree to 1e-4.
//! - Drag impulse: (a₁ − a₂)·m_eff = k·v² within 1 % at 13, 15 and 17 m/s (slopes of speed over ±1 m/s
//!   windows of 60–90 samples; the window means of the runs differ by < 0.03 m/s, and a₁ changes by
//!   0.012 m/s² per m/s: 0.1 % of the difference).
//! - m_eff from the three speeds agrees to 1 %.
//! - Drag ∝ v²: (a₁ − a₂) at 17 m/s over that at 13 m/s equals (v₁₇/v₁₃)² within 2 %.
//! - The drag channel does not exist for Cd = 0.

use crate::common::*;

const CD: f64 = 1.2;
const AREA: f64 = 2.6;
const RHO: f64 = 1.225;
/// end of the acceleration phase (s)
const T_CUT: f64 = 25.0;
/// calibration force (N)
const PULL: f64 = 600.0;
/// chassis center of mass in the chassis reference frame (HMMWV_Chassis.cpp)
const COM: [f64; 3] = [0.056, 0.0, 0.213];
const WHEELS: [&str; 4] = ["1L", "1R", "2L", "2R"];

fn coast(cd: f64, pull: f64) -> Project {
    let mut bld = B::new("coasting HMMWV", "");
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
            ("cd", n(cd)),
            ("frontal_area", n(AREA)),
            ("air_density", n(RHO)),
        ],
    );
    let t = bld.add(
        "vehicle_terrain",
        "Road",
        100.0,
        250.0,
        &[("type", ch("Rigid box patch")), ("length", n(1000.0)), ("width", n(40.0))],
    );
    // full throttle to the top speed, then neither throttle nor brake
    let d = bld.add(
        "vehicle_driver",
        "Driver",
        500.0,
        250.0,
        &[
            ("throttle", f(FnSpec::Table { pts: vec![[0.0, 0.0], [1.0, 1.0], [T_CUT, 1.0], [T_CUT + 0.1, 0.0]] })),
            ("braking", f(FnSpec::Const { v: 0.0 })),
        ],
    );
    bld.con(t, "vehicle", v, "systems");
    bld.con(d, "vehicle", v, "systems");
    if pull > 0.0 {
        // known force against the motion from the end of the acceleration phase on, at the center of mass
        let fo = bld.add(
            "force",
            "Pull",
            500.0,
            100.0,
            &[
                ("dir", v3(-pull, 0.0, 0.0)),
                ("fn", f(FnSpec::Table { pts: vec![[0.0, 0.0], [T_CUT, 0.0], [T_CUT + 0.1, 1.0], [100.0, 1.0]] })),
                ("point", v3(COM[0], COM[1], COM[2])),
                ("local", b(true)),
            ],
        );
        bld.con(fo, "to", v, "chassis");
    }
    let mut p = bld.p;
    p.study.t_end = 45.0;
    p.study.dt = 2e-3;
    p.study.out_dt = 0.05;
    p
}

/// Least-squares slope (m/s²) and mean speed (m/s) of the speed within ±1 m/s of `centre` during the coast.
fn window(t: &[f64], speed: &[f64], centre: f64) -> (f64, f64) {
    let mut pts: Vec<(f64, f64)> = vec![];
    for (ti, si) in t.iter().zip(speed.iter()) {
        if *ti > T_CUT + 2.0 && (*si - centre).abs() < 1.0 {
            pts.push((*ti, *si));
        }
    }
    assert!(pts.len() > 30, "only {} samples within 1 m/s of {centre} m/s", pts.len());
    let cnt = pts.len() as f64;
    let (mt, ms) = (pts.iter().map(|p| p.0).sum::<f64>() / cnt, pts.iter().map(|p| p.1).sum::<f64>() / cnt);
    let slope =
        pts.iter().map(|p| (p.0 - mt) * (p.1 - ms)).sum::<f64>() / pts.iter().map(|p| (p.0 - mt).powi(2)).sum::<f64>();
    (slope, ms)
}

#[test]
fn vehicle_aero_drag() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    let k = 0.5 * RHO * CD * AREA;
    let free = run(&coast(0.0, 0.0), 0);
    let pull = run(&coast(0.0, PULL), 0);
    let drag = run(&coast(CD, 0.0), 0);
    for r in [&free, &pull] {
        assert!(
            !r.channels.iter().any(|c| c.comp == "HMMWV" && c.name == "aerodynamic drag force"),
            "no drag channel without Cd"
        );
    }

    // ---- the drag channel follows the velocity of the center of mass along the chassis x axis
    let t = &drag.time;
    let force = channel(&drag, "HMMWV", "aerodynamic drag force");
    let g = |name: &str| channel(&drag, "HMMWV", name);
    let (vx, vy, vz, yaw, pitch, speed) =
        (g("velocity x"), g("velocity y"), g("velocity z"), g("yaw"), g("pitch"), g("speed"));
    let (mut worst, mut worst_ref, mut samples) = (0.0f64, 0.0f64, 0);
    for i in 0..t.len() {
        // chassis x axis in the world frame (Cardan angles Z-Y-X): (cos ψ cos θ, sin ψ cos θ, −sin θ)
        let v_loc =
            vx[i] * yaw[i].cos() * pitch[i].cos() + vy[i] * yaw[i].sin() * pitch[i].cos() - vz[i] * pitch[i].sin();
        if v_loc > 2.0 {
            samples += 1;
            worst = worst.max((force[i] / (k * v_loc * v_loc) - 1.0).abs());
            worst_ref = worst_ref.max((force[i] / (k * speed[i] * speed[i]) - 1.0).abs());
        }
    }
    eprintln!(
        "drag channel vs ½ρCdA·v²: {worst:.2e} with the center-of-mass velocity along the chassis x axis, {worst_ref:.2e} with the speed channel ({samples} samples)"
    );
    assert!(samples > 100, "the vehicle must drive: {samples} samples above 2 m/s");
    assert!(worst < 1e-3, "drag channel off ½ρCdA·v_x² (v_x: center of mass, chassis x axis) by {worst:.2e}");

    // ---- static mass and rotating wheels
    let mut weight = vec![0.0; free.time.len()];
    let mut omega = vec![0.0; free.time.len()];
    for w in WHEELS {
        let fz = channel(&free, "HMMWV", &format!("wheel {w} tire force Fz"));
        let om = channel(&free, "HMMWV", &format!("wheel {w} angular speed"));
        for i in 0..weight.len() {
            weight[i] += fz[i];
            omega[i] += om[i] / 4.0;
        }
    }
    let sp_free = channel(&free, "HMMWV", "speed");
    let sel: Vec<usize> = (0..free.time.len()).filter(|&i| free.time[i] > 30.0 && free.time[i] < 44.0).collect();
    let m_static = sel.iter().map(|&i| weight[i]).sum::<f64>() / sel.len() as f64 / 9.81;
    let r_wheel = sel.iter().map(|&i| sp_free[i] / omega[i]).sum::<f64>() / sel.len() as f64;
    let m_wheels = 4.0 * (0.07352 + 0.6243 + 6.69 + 0.4) / (r_wheel * r_wheel);
    eprintln!("static mass {m_static:.1} kg, rolling radius {r_wheel:.4} m, rotating wheels {m_wheels:.1} kg");

    // ---- decelerations at equal speed
    let sp_pull = channel(&pull, "HMMWV", "speed");
    let mut meffs = vec![];
    let mut dec = vec![];
    for centre in [13.0, 15.0, 17.0] {
        let (a_free, v_free) = window(&free.time, &sp_free, centre);
        let (a_pull, _) = window(&pull.time, &sp_pull, centre);
        let (a_drag, v_drag) = window(&drag.time, &speed, centre);
        let m_eff = PULL / (a_free - a_pull);
        let v_mid = 0.5 * (v_free + v_drag);
        let expected = k * v_mid * v_mid;
        let measured = (a_free - a_drag) * m_eff;
        eprintln!(
            "v = {v_mid:.2} m/s: a_free {a_free:.4}, a_pull {a_pull:.4}, a_drag {a_drag:.4} m/s²; m_eff {m_eff:.1} kg; (a_free − a_drag)·m_eff = {measured:.1} N vs ½ρCdA·v² = {expected:.1} N"
        );
        assert!(
            a_free - a_pull > 0.0 && a_free - a_drag > 0.0,
            "the extra forces must decelerate: {a_free} {a_pull} {a_drag}"
        );
        assert!(
            rel(measured, expected) < 0.01,
            "v = {v_mid:.2} m/s: drag from the coast-down {measured:.1} N vs ½ρCdA·v² = {expected:.1} N (m_eff {m_eff:.1} kg)"
        );
        meffs.push(m_eff);
        dec.push((a_free - a_drag, v_mid));
    }
    let m_mean = meffs.iter().sum::<f64>() / meffs.len() as f64;
    for m_eff in &meffs {
        assert!(rel(*m_eff, m_mean) < 0.01, "m_eff from the force calibration varies with speed: {meffs:?}");
    }
    assert!(
        m_mean > m_static + m_wheels && m_mean < 1.25 * m_static,
        "effective mass {m_mean:.1} kg vs static {m_static:.1} kg + wheels {m_wheels:.1} kg"
    );

    // ---- drag ∝ v²
    let ratio = dec[2].0 / dec[0].0;
    let expected = (dec[2].1 / dec[0].1).powi(2);
    assert!(
        rel(ratio, expected) < 0.02,
        "drag deceleration at 17 m/s over 13 m/s: {ratio:.4} vs (v/v)² = {expected:.4}"
    );
}
