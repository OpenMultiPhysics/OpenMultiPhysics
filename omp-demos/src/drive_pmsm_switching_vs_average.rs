#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// One PMSM / FOC drive twice on the same speed ramp: the inverter averaged (ideal voltage source behind the duty
/// cycles) and the inverter switching (six IGBTs with free-wheeling diodes, 10 kHz PWM, 1 µs dead time).
/// Kinetic energy ½Jω² = 109.7 J at 1000 rpm for J = 0.02 kg·m², ramp torque J·dω/dt = 20.9 N·m over the 0.1 s ramp.
/// DC-link energy balance: E_dc = ½Jω² + ∫(copper loss) dt + ∫(inverter loss) dt + ΔW_mag, with ΔW_mag ≈ 0 at id ≈ 0.
pub fn build() -> Project {
    let ramp = FnSpec::Table { pts: vec![[0.0, 0.0], [0.01, 0.0], [0.11, 1000.0], [0.2, 1000.0]] };
    let mut b = B::new(
        "PMSM drive - switching inverter against the averaged inverter",
        "Two identical PMSM / FOC drives (the generic 2.2 kW / 400 V interior-magnet preset; speed loop 20 rad/s, current loop 400 rad/s, current limit 12 A) on a 0.02 kg·m² flywheel, 540 V DC link. The speed reference ramps from 0 to 1000 rpm between 0.01 s and 0.11 s and is then held. Top: the inverter in its averaged model. Bottom: the same inverter in 'Switching' mode, 10 kHz SVPWM, 1 µs dead time, IGBT with free-wheeling diodes. The step and the output interval are 50 µs, so the switching ripple of the currents is resolved. \
Check: both flywheels reach 1000 rpm = 104.72 rad/s (obtained 104.721 and 104.726 rad/s); the electromagnetic torque during the ramp is J·dω/dt = 20.9 N·m for both (obtained about 21.4 N·m mean over 0.03 to 0.10 s); the kinetic energy is ½Jω² = 109.7 J. DC-link energy: the averaged drive takes 148.8 J = kinetic energy 109.7 J + copper loss 39.1 J (closes to 1e-6); the switching drive takes 150.6 J, 1.8 J more, which the inverter dissipates (conduction plus switching loss, 21 W at the end).",
    );
    let g = b.add("el_ground", "GND", 60.0, 330.0, &[]);
    // averaged lane
    let vdc_a = b.add("el_vsource", "VdcAvg", 60.0, 120.0, &[("dc", n(540.0))]);
    let inv_a = b.add("el_inverter3", "InvAvg", 240.0, 120.0, &[("fsw", n(10e3)), ("vdc_nom", n(540.0))]);
    let m_a = b.add("el_pmsm", "MotorAvg", 440.0, 120.0, &[]);
    let foc_a = b.add("el_foc", "FOCAvg", 340.0, 20.0, &[("ref", f(ramp.clone())), ("alpha_c", n(400.0)), ("alpha_s", n(20.0)), ("j_est", n(0.02)), ("i_max", n(12.0))]);
    let sh_a = b.add("shaft", "FlyAvg", 620.0, 120.0, &[("inertia", n(0.02))]);
    b.con(vdc_a, "p", inv_a, "dcp");
    b.con(vdc_a, "n", g, "p");
    b.con(inv_a, "dcn", g, "p");
    b.con(inv_a, "a", m_a, "a");
    b.con(inv_a, "b", m_a, "b");
    b.con(inv_a, "c", m_a, "c");
    b.con(foc_a, "meas", m_a, "sense");
    b.con(foc_a, "cmd", inv_a, "cmd");
    b.con(m_a, "shaft", sh_a, "shaft");
    // switching lane
    let vdc_s = b.add("el_vsource", "VdcSw", 60.0, 480.0, &[("dc", n(540.0))]);
    let inv_s = b.add(
        "el_inverter3",
        "InvSw",
        240.0,
        480.0,
        &[("fsw", n(10e3)), ("vdc_nom", n(540.0)), ("model", ch("Switching (PWM, power devices)")), ("device", ch("IGBT")), ("dead", n(1e-6))],
    );
    let m_s = b.add("el_pmsm", "MotorSw", 440.0, 480.0, &[]);
    let foc_s = b.add("el_foc", "FOCSw", 340.0, 380.0, &[("ref", f(ramp)), ("alpha_c", n(400.0)), ("alpha_s", n(20.0)), ("j_est", n(0.02)), ("i_max", n(12.0))]);
    let sh_s = b.add("shaft", "FlySw", 620.0, 480.0, &[("inertia", n(0.02))]);
    b.con(vdc_s, "p", inv_s, "dcp");
    b.con(vdc_s, "n", g, "p");
    b.con(inv_s, "dcn", g, "p");
    b.con(inv_s, "a", m_s, "a");
    b.con(inv_s, "b", m_s, "b");
    b.con(inv_s, "c", m_s, "c");
    b.con(foc_s, "meas", m_s, "sense");
    b.con(foc_s, "cmd", inv_s, "cmd");
    b.con(m_s, "shaft", sh_s, "shaft");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.2;
    s.dt = 5e-5;
    s.out_dt = 5e-5;
    b.p
}
