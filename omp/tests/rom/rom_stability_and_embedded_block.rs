//! Stability gate of the ROMs on physical interfaces, and the `ctl_rom` block with an embedded ROM.
//!
//! 1. A one-state thermal ROM `dx/dt = λ x + T`, `Q = x` with λ = +0.01 1/s grows by itself: its backward-Euler step
//!    map at Δt = 1 s has the spectral radius 1/(1 − λΔt) = 1.0101 > 1. The model check and the run refuse it under
//!    'Passivity check' = Warn; Off skips the check. The same ROM with λ = −1 1/s (Q(s)/T(s) = 1/(s + 1), positive
//!    real) passes without an issue.
//! 2. The example `ctl_rom_wall_virtual_sensor` (wall ROM embedded in a `ctl_rom` block, driven by the room and
//!    outdoor temperatures) reaches the analytic steady state of the plane wall: heat flow into the wall from the room
//!    P = 1000 W (out1), from the outdoors −P (out2), mid-plane temperature
//!    T_out + P (1/(h_out A) + L/(2 k A)) = 284.29 K (out3), room T_out + P R_total = 303.94 K (Incropera et al. 2007,
//!    §3.1: series thermal resistances of a plane wall).

use crate::common::measure;
use crate::common::run_case;
use omp::demos::rom_kit::Wall;
use omp::demos::{B, ch, fc, txt};
use omp::model::{Project, StudyKind};
use omp::rom::io::RomFile;
use omp::rom::linalg::DMat;
use omp::rom::{ReducedSystem, TimeMode};
use std::sync::atomic::AtomicBool;

const T_OUT: f64 = 273.15;

fn one_state_rom(lambda: f64) -> String {
    let mut sys = ReducedSystem::linear(
        "lag",
        DMat::from_rows(&[vec![lambda]]).unwrap(),
        DMat::from_rows(&[vec![1.0]]).unwrap(),
        TimeMode::Continuous { max_step: 0.0 },
    );
    sys.outputs.names = vec!["heat flow".into()];
    sys.outputs.units = vec!["W".into()];
    sys.input_units = vec!["K".into()];
    serde_json::to_string(&RomFile::System(sys)).unwrap()
}

const PASSIVITY_WARN: (&str, &str, &str) = ("rom_thermal", "passivity", "Warn");
const PASSIVITY_OFF: (&str, &str, &str) = ("rom_thermal", "passivity", "Off");
const INIT_STORED: (&str, &str, &str) = ("rom_thermal", "init", "Initial state stored in the ROM");

fn model(lambda: f64, passivity: (&str, &str, &str)) -> Project {
    let mut b = B::new("ROM stability gate", "");
    let amb = b.add("th_temperature", "Ambient", 0.0, 0.0, &[("T", fc(300.0))]);
    let rom = b.add(
        passivity.0,
        "ROM",
        200.0,
        0.0,
        &[
            ("source", ch("Embedded in the model")),
            ("rom_data", txt(&one_state_rom(lambda))),
            (passivity.1, ch(passivity.2)),
            (INIT_STORED.1, ch(INIT_STORED.2)),
        ],
    );
    b.con(rom, "heat1", amb, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 10.0;
    s.dt = 1.0;
    s.out_dt = 1.0;
    b.p
}

fn rom_issues(p: &Project) -> Vec<(bool, String)> {
    let id = p.components.iter().find(|c| c.name == "ROM").unwrap().id;
    omp::validate::validate(p).into_iter().filter(|i| i.comp == Some(id)).map(|i| (i.error, i.msg)).collect()
}

#[test]
fn unstable_rom_step_map_is_an_error_unless_the_check_is_off() {
    let bad = model(0.01, PASSIVITY_WARN);
    let issues = rom_issues(&bad);
    assert!(issues.iter().any(|(e, m)| *e && m.contains("unstable")), "{issues:?}");
    let r = run_case(&bad, 0, &AtomicBool::new(false), &mut |_| {});
    let err = r.error.expect("the run must be refused");
    assert!(err.contains("unstable"), "{err}");

    let off = model(0.01, PASSIVITY_OFF);
    let issues = rom_issues(&off);
    assert!(!issues.iter().any(|(_, m)| m.contains("unstable") || m.contains("passive")), "{issues:?}");

    let good = model(-1.0, PASSIVITY_WARN);
    let issues = rom_issues(&good);
    assert!(issues.iter().all(|(e, _)| !e), "{issues:?}");
    assert!(!issues.iter().any(|(_, m)| m.contains("passive")), "{issues:?}");
}

#[test]
fn embedded_ctl_rom_virtual_sensor_reaches_the_wall_steady_state() {
    let w = Wall::default();
    let d = omp::demos::demos()
        .into_iter()
        .find(|d| d.id == "ctl_rom_wall_virtual_sensor")
        .expect("example ctl_rom_wall_virtual_sensor");
    let p = (d.build)();
    let errors: Vec<String> = omp::validate::validate(&p).into_iter().filter(|i| i.error).map(|i| i.msg).collect();
    assert!(errors.is_empty(), "{errors:?}");
    let r = run_case(&p, 0, &AtomicBool::new(false), &mut |_| {});
    assert!(r.error.is_none(), "{:?}", r.error);
    let last = |comp: &str, name: &str| -> f64 {
        let k = r
            .channels
            .iter()
            .position(|c| c.comp == comp && c.name == name)
            .unwrap_or_else(|| panic!("channel {comp}:{name}"));
        *r.data[k].last().unwrap()
    };
    let room = last("Room", "temperature");
    measure("ctl_rom_room_temperature_k", room, T_OUT + w.p * w.r_total());
    // observed 4.8e-6 K (the remainder of the slowest mode after 72 h), 2e-5 K
    assert!((room - T_OUT - w.p * w.r_total()).abs() < 2e-5, "room {room} K");
    // 72 h ≫ the room–wall time constants (about 2 h and 8 h): steady to well below 1 W
    let (q_in, q_out, mid) = (last("Wall ROM", "out1"), last("Wall ROM", "out2"), last("Wall ROM", "out3"));
    // observed out1 = 1000.048 W for 1000 W (+4.8e-5): the remainder of the slowest mode after 72 h, bound 1e-4
    assert!((q_in - w.p).abs() < 1e-4 * w.p, "out1 {q_in} W vs {} W", w.p);
    assert!((q_out + w.p).abs() < 1e-4 * w.p, "out2 {q_out} W vs {} W", -w.p);
    let mid_exact = T_OUT + w.p * (1.0 / (w.h_out * w.area) + w.l / (2.0 * w.k * w.area));
    measure("ctl_rom_mid_plane_k", mid, mid_exact);
    measure("ctl_rom_q_in_w", q_in, w.p);
    // observed 2.4e-3 K (-8.3e-6 relative), bound 5e-3 K
    assert!((mid - mid_exact).abs() < 5e-3, "out3 {mid} K vs {mid_exact} K");
    // the full wall it stands for
    let q_full = last("Conduction 1", "heat flow");
    assert!((q_in - q_full).abs() < 1e-4 * w.p, "ROM {q_in} W vs full wall {q_full} W");
}
