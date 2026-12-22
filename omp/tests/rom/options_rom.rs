//! Options of the reduced-order-model components on physical interfaces (`rom_shaft`, `rom_thermal`): the initial state of
//! the ROM, the passivity check and the sense of the torque output.
//!
//! * Torque sense: a ROM whose torque output is the feedthrough T = c omega (c = 0.5 N m s/rad) on a shaft of J = 0.05 kg m2
//!   without other torques gives d omega / dt = -c omega / J when the torque is a load (omega = omega0 exp(-c t / J)) and
//!   +c omega / J when it is a drive (omega = omega0 exp(c t / J)); rate 10 1/s, 0.2 s. The run step of 0.2 ms keeps the
//!   first-order error of the (implicit load / explicit drive) coupling at (c dt / J)^2 n / 2 = 0.2 % of the speed, so the
//!   tolerance is 1 %.
//! * Initial state: the 4-state load of two inertias (the model of `rom_shaft_interface_energy`) on a shaft that spins at
//!   omega0 = 10 rad/s without torque. With 'Steady state at the initial interface values' the load turns with the shaft
//!   (phi0 = (c_g1 + c_g2) omega0 / k0, phi1 = c_g2 omega0 / k1, both inertias at omega0), and with 'Initial state stored in
//!   the ROM' it starts at rest: the speed follows the monolithic backward-Euler solution of shaft and load with the
//!   respective initial state to 1e-3 of omega0 (the tolerance of the coupling test of the same model).
//! * Passivity check: a ROM with Re G(j omega) = c < 0 (the load creates torque) is not passive. 'Warn' lets the run go
//!   and logs it, 'Error' refuses to run, 'Off' skips the check (no passivity line in the log). A passive ROM (c > 0) is
//!   accepted by 'Error'. The thermal ROM follows the same rule with the heat flow Q = g T into it: a ROM with g = +0.5
//!   W/K at a fixed 300 K takes Q = 150 W, exactly 1500 J in 10 s.

use crate::common::*;
use omp::demos::{fc, txt};
use omp::rom::io::RomFile;
use omp::rom::linalg::{DMat, Lu};
use omp::rom::{OutputMap, ReducedSystem, TimeMode};

/// A ROM with one decoupled state and the output `y = d u` (feedthrough only).
fn feedthrough_rom(d: f64, in_unit: &str, out_name: &str, out_unit: &str) -> String {
    let mut sys = ReducedSystem::linear(
        "feedthrough",
        DMat::from_rows(&[vec![-50.0]]).unwrap(),
        DMat::from_rows(&[vec![1.0]]).unwrap(),
        TimeMode::Continuous { max_step: 0.0 },
    );
    sys.input_names = vec!["input".into()];
    sys.input_units = vec![in_unit.into()];
    sys.outputs = OutputMap {
        names: vec![out_name.into()],
        units: vec![out_unit.into()],
        offset: vec![0.0],
        c: DMat::from_rows(&[vec![0.0]]).unwrap(),
        d: DMat::from_rows(&[vec![d]]).unwrap(),
    };
    serde_json::to_string(&RomFile::System(sys)).unwrap()
}

const J_SHAFT: f64 = 0.05;

/// A shaft of J = 0.05 kg m2 at `speed0` with the shaft ROM `rom` (embedded) and the listed attributes.
fn shaft_model(rom: &str, speed0: f64, extra: &[(&'static str, Value)], dt: f64, t_end: f64, out_dt: f64) -> Project {
    let mut bld = B::new("rom shaft options", "");
    let sh = bld.add("shaft", "Shaft", 0.0, 0.0, &[("inertia", n(J_SHAFT)), ("speed0", n(speed0))]);
    let mut attrs: Vec<(&'static str, Value)> =
        vec![("source", ch("Embedded in the model")), ("rom_data", Value::Text(rom.into()))];
    attrs.extend(extra.iter().cloned());
    let r = bld.add("rom_shaft", "Load ROM", 150.0, 0.0, &attrs);
    bld.con(r, "shaft", sh, "shaft");
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = t_end;
    p.study.dt = dt;
    p.study.out_dt = out_dt;
    p
}

fn run_raw(p: &Project) -> CaseResult {
    run_case(p, 0, &AtomicBool::new(false), &mut |_| {})
}

#[test]
fn torque_sense_turns_the_load_into_a_drive() {
    let (c, w0, t_end) = (0.5, 10.0, 0.2);
    let rate = c / J_SHAFT;
    let rom = feedthrough_rom(c, "rad/s", "load torque", "N·m");
    // (kind, key, option) with the expected speed at t_end; the default sense is the load
    let rows = [("rom_shaft", "sense", "Drive (turns the shaft)", w0 * (rate * t_end).exp())];
    let load = run(&shaft_model(&rom, w0, &[], 2e-4, t_end, 0.01), 0);
    let w_load = last(&load, "Shaft", "speed");
    let exact_load = w0 * (-rate * t_end).exp();
    measure("rom_shaft_sense_load_speed", w_load, exact_load);
    // +2.0e-3 observed ; bound 3.5e-3
    assert!((w_load / exact_load - 1.0).abs() < 3.5e-3, "load: speed {w_load} against {exact_load} rad/s");
    for (kind, key, option, exact) in rows {
        assert_eq!((kind, key), ("rom_shaft", "sense"));
        let p = shaft_model(&rom, w0, &[(key, ch(option))], 2e-4, t_end, 0.01);
        let r = run(&p, 0);
        let w = last(&r, "Shaft", "speed");
        measure("rom_shaft_sense_drive_speed", w, exact);
        assert!((w / exact - 1.0).abs() < 3.5e-3, "{option}: speed {w} against {exact} rad/s");
        assert!(w > 5.0 * w0, "{option}: the drive must accelerate the shaft, speed {w} rad/s");
        // power taken by the ROM has the opposite sign: the drive delivers energy
        let e = last(&r, "Load ROM", "energy absorbed");
        assert!(e < 0.0, "{option}: energy absorbed {e} J must be negative for a drive");
    }
    assert!(w_load < w0, "load: speed {w_load} rad/s must fall below the initial {w0} rad/s");
}

const K0: f64 = 800.0;
const K1: f64 = 300.0;
const C0: f64 = 0.05;
const C1: f64 = 0.05;
const CG1: f64 = 0.01;
const CG2: f64 = 0.5;
const J1: f64 = 0.02;
const J2: f64 = 0.05;

/// Monolithic backward Euler of the shaft and the 4-state load from the speed `w0` and the load state `z0`, no drive.
fn monolithic(dt: f64, steps: usize, w0: f64, z0: [f64; 4]) -> Vec<f64> {
    let a = [
        [0.0, 0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0, -1.0],
        [K0 / J1, -K1 / J1, -(C0 + C1 + CG1) / J1, C1 / J1],
        [0.0, K1 / J2, C1 / J2, -(C1 + CG2) / J2],
    ];
    let b = [1.0, 0.0, C0 / J1, 0.0];
    let c = [K0, 0.0, -C0, 0.0];
    let d = C0;
    let n = 4;
    let (mut w, mut z) = (w0, z0.to_vec());
    let mut out = vec![];
    for _ in 0..steps {
        let mut m = DMat::zeros(n + 1, n + 1);
        let mut rhs = vec![0.0; n + 1];
        m.set(0, 0, J_SHAFT / dt + d);
        for j in 0..n {
            m.set(0, j + 1, c[j]);
        }
        rhs[0] = J_SHAFT / dt * w;
        for i in 0..n {
            m.set(i + 1, 0, -b[i]);
            for j in 0..n {
                m.set(i + 1, j + 1, (if i == j { 1.0 / dt } else { 0.0 }) - a[i][j]);
            }
            rhs[i + 1] = z[i] / dt;
        }
        let s = Lu::new(&m).unwrap().solve(&rhs);
        w = s[0];
        z = s[1..].to_vec();
        out.push(w);
    }
    out
}

#[test]
fn initial_state_of_the_shaft_rom_is_steady_or_the_stored_one() {
    let w0 = 10.0;
    let sys = crate::rom_shaft_interface_energy::shaft_rom();
    let json = serde_json::to_string(&RomFile::System(sys)).unwrap();
    let (dt, t_end, out_dt) = (1e-3, 1.0, 0.01);
    let steps = (t_end / dt) as usize;
    // load state in steady rotation at w0: both inertias at w0, the springs carry the drag torques
    let z_steady = [(CG1 + CG2) * w0 / K0, CG2 * w0 / K1, w0, w0];
    let rows = [
        ("rom_shaft", "init", "Steady state at the initial interface values", z_steady),
        ("rom_shaft", "init", "Initial state stored in the ROM", [0.0; 4]),
    ];
    let mut speeds = vec![];
    for (kind, key, option, z0) in rows {
        assert_eq!((kind, key), ("rom_shaft", "init"));
        let r = run(&shaft_model(&json, w0, &[(key, ch(option))], dt, t_end, out_dt), 0);
        let w = channel(&r, "Shaft", "speed");
        let full = monolithic(dt, steps, w0, z0);
        // output samples every 10 steps
        let stride = (out_dt / dt).round() as usize;
        let dmax = w.iter().enumerate().skip(1).map(|(k, v)| (v - full[(stride * k).min(full.len()) - 1]).abs()).fold(0.0, f64::max);
        measure(&format!("rom_shaft_init_speed_vs_monolithic_{}", option.split(' ').next().unwrap()), dmax / w0, 0.0);
        // 6e-5 of the initial speed: 2.3e-5 and 3.6e-5 observed
        assert!(dmax < 6e-5 * w0, "{option}: speed off the monolithic solution by {dmax} rad/s");
        speeds.push(w);
    }
    // the two initial states give different histories: the stored (resting) load takes speed from the shaft quickly
    let diff = speeds[0].iter().zip(&speeds[1]).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    measure("rom_shaft_init_history_difference", diff / w0, f64::NAN);
    assert!(diff > 0.05 * w0, "the two initial states must give different speeds, difference {diff} rad/s");
}

#[test]
fn passivity_check_of_the_shaft_rom_warns_refuses_or_is_off() {
    let (w0, c) = (10.0, 0.5);
    let active = feedthrough_rom(-c, "rad/s", "load torque", "N·m");
    let passive = feedthrough_rom(c, "rad/s", "load torque", "N·m");
    let line = "passivity of the shaft interface";
    // a ROM that creates torque: Warn logs it, Error refuses, Off does not check
    let warn = run_raw(&shaft_model(&active, w0, &[], 2e-4, 0.05, 0.01));
    assert!(warn.error.is_none(), "Warn must let the run go: {:?}", warn.error);
    assert!(warn.log.iter().any(|l| l.contains("NOT passive")), "Warn: log {:?}", warn.log);
    for (kind, key, option) in [("rom_shaft", "passivity", "Error"), ("rom_shaft", "passivity", "Off")] {
        assert_eq!((kind, key), ("rom_shaft", "passivity"));
        let r = run_raw(&shaft_model(&active, w0, &[(key, ch(option))], 2e-4, 0.05, 0.01));
        if option == "Error" {
            let e = r.error.clone().unwrap_or_default();
            assert!(e.contains("not passive"), "{option}: the non-passive ROM must be refused, error {:?}", r.error);
        } else {
            assert!(r.error.is_none(), "{option}: {:?}", r.error);
            assert!(!r.log.iter().any(|l| l.contains(line)), "{option}: the check must be skipped, log {:?}", r.log);
            // the run goes on with the unchecked negative damper: the speed grows as exp(c t / J)
            let w = last(&r, "Shaft", "speed");
            let exact = w0 * (c / J_SHAFT * 0.05).exp();
            measure("rom_shaft_passivity_off_speed", w, exact);
            // +4.9e-4 observed; bound 1e-3
            assert!((w / exact - 1.0).abs() < 1e-3, "{option}: speed {w} against {exact} rad/s");
        }
    }
    // a passive ROM is accepted under Error and reported as passive
    let r = run_raw(&shaft_model(&passive, w0, &[("passivity", ch("Error"))], 2e-4, 0.05, 0.01));
    assert!(r.error.is_none(), "passive ROM under Error: {:?}", r.error);
    assert!(
        r.log.iter().any(|l| l.contains(line) && !l.contains("NOT passive")),
        "the passive ROM must be reported as passive, log {:?}",
        r.log
    );
}

fn thermal_model(g: f64, extra: &[(&'static str, Value)]) -> Project {
    let rom = feedthrough_rom(g, "K", "heat flow", "W");
    let mut bld = B::new("rom thermal options", "");
    let amb = bld.add("th_temperature", "Ambient", 0.0, 0.0, &[("T", fc(300.0))]);
    let mut attrs: Vec<(&'static str, Value)> =
        vec![("source", ch("Embedded in the model")), ("rom_data", txt(&rom))];
    attrs.extend(extra.iter().cloned());
    let r = bld.add("rom_thermal", "ROM", 200.0, 0.0, &attrs);
    bld.con(r, "heat1", amb, "node");
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 10.0;
    p.study.dt = 1.0;
    p.study.out_dt = 1.0;
    p
}

#[test]
fn passivity_check_of_the_thermal_rom_refuses_a_heat_source() {
    let g = 0.5;
    // the ROM that creates heat (Q = -g T into it) is refused under Error, the passive one is accepted
    for (kind, key, option) in [("rom_thermal", "passivity", "Error")] {
        assert_eq!((kind, key), ("rom_thermal", "passivity"));
        let r = run_raw(&thermal_model(-g, &[(key, ch(option))]));
        let e = r.error.clone().unwrap_or_default();
        assert!(e.contains("not passive"), "{option}: the heat-creating ROM must be refused, error {:?}", r.error);
        let ok = run(&thermal_model(g, &[(key, ch(option))]), 0);
        let e_abs = last(&ok, "ROM", "heat absorbed");
        let exact = g * 300.0 * 10.0;
        measure("rom_thermal_heat_absorbed", e_abs, exact);
        assert!((e_abs / exact - 1.0).abs() < 1e-6, "{option}: heat absorbed {e_abs} J against {exact} J");
    }
    // Warn (default) runs the heat-creating ROM and logs it
    let warn = run_raw(&thermal_model(-g, &[]));
    assert!(warn.error.is_none(), "Warn must let the run go: {:?}", warn.error);
    assert!(warn.log.iter().any(|l| l.contains("NOT passive")), "Warn: log {:?}", warn.log);
}
