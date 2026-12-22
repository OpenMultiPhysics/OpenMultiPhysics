//! Non-default source options of two control blocks: the loopback Modbus-TCP software-in-the-loop mode of the PLC block
//! (`ctl_plc`, language "Modbus-TCP SIL (127.0.0.1)") and the embedded source of the reduced-order-model block (`ctl_rom`,
//! source "Embedded in the model").
//!
//! 1. SIL mode. A Modbus-TCP server on 127.0.0.1 runs its own structured-text program `volt_cmd := sp_in * 2.0;` (the
//!    IEC 61131-3 law of an analogue gain of 2). The model holds an analogue input `sp_in` fed by a constant 3.0 signal and
//!    an analogue output `volt_cmd`, and its own program text is a different law (gain 5), which a block running the
//!    program in-process would obey. In SIL mode the block only exchanges the tags with the server, so the output must be
//!    2 * 3 = 6 (the server's law) and not 5 * 3 = 15. The 32-bit register image of 3.0 and 6.0 is exact. The PLC
//!    scans every 10 ms; the input is read at the scan, so the first scan at t = 0 can still see the start-up value and the
//!    check starts from t = 0.03 s.
//! 2. Embedded ROM. The one-state lag dx/dt = a x + b u with a = -2 1/s and b = 2 1/s, driven by u = 1 from rest, has the
//!    step response x(t) = (b / -a) u (1 - e^(a t)) = 1 - e^(-2 t) (any textbook on linear systems). The block advances the
//!    state with backward Euler at the solver step dt = 2e-4 s. Its global error is (dt / 2) |x''| = dt e^(-2 t) <= 7.4e-5 at
//!    t = 0.5 s, and the first sample returns the initial state without a step, a lag of one step, dt |x'| = 2 dt e^(-2 t)
//!    = 1.5e-4; together they stay below 3e-4, so the comparison at t = 0.5 s and t = 1 s allows 5e-4 (observed deviation -2.33e-4
//!    at t = 0.5 s and -6.3e-5 at t = 1 s, the sum of the two terms; the 6.0 of the server law is exact in the register image).

use crate::common::*;

fn txt(s: &str) -> Value {
    Value::Text(s.into())
}

fn fixed_transient(p: &mut Project, t_end: f64, dt: f64) {
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = t_end;
    p.study.dt = dt;
    p.study.out_dt = dt;
    p.study.substeps.mode = omp::model::SteppingMode::Fixed;
}

use omp::plc::{IoBinding, IoDir, LoopbackModbusTcpServer, ModbusRegisterMap, PlcRuntime, PlcType, compile_st};
use omp::rom::io::RomFile;
use omp::rom::linalg::DMat;
use omp::rom::{ReducedSystem, TimeMode};

/// (kind, key, option).
const SIL_ROW: (&str, &str, &str) = ("ctl_plc", "lang", "Modbus-TCP SIL (127.0.0.1)");

/// (kind, key, option).
const ROM_ROW: (&str, &str, &str) = ("ctl_rom", "source", "Embedded in the model");

fn binding(tag: &str, dir: IoDir, target_component: &str, target_channel: &str) -> IoBinding {
    IoBinding {
        tag: tag.into(),
        dir,
        data_type: PlcType::Real,
        unit: String::new(),
        default_val: 0.0,
        description: String::new(),
        target_component: target_component.into(),
        target_channel: target_channel.into(),
        scale: 1.0,
        offset: 0.0,
        threshold: 0.5,
    }
}

#[test]
fn modbus_sil_mode_exchanges_the_tags_with_the_external_server_program_not_the_model_program() {
    // Server side: its own program, tags without model targets.
    let ir = compile_st("volt_cmd := sp_in * 2.0;\n").expect("compile the server program");
    let server_io = vec![binding("sp_in", IoDir::Ai, "", ""), binding("volt_cmd", IoDir::Ao, "", "")];
    let reg_map = ModbusRegisterMap::from_bindings(&server_io);
    let rt = PlcRuntime::new(ir, server_io, vec![], 0.01, 0.05, false).expect("server runtime");
    let mut srv = LoopbackModbusTcpServer::start_loopback(0, Some(rt), reg_map).expect("start the loopback server");
    let port = srv.local_addr().port();

    // Model side: same tags and directions, the input read from a constant 3.0 signal.
    let model_io = vec![binding("sp_in", IoDir::Ai, "SigIn", "out"), binding("volt_cmd", IoDir::Ao, "", "")];
    let (kind, key, option) = SIL_ROW;
    let mut bld = B::new("options_ctl_plc_sil", "");
    bld.add("ctl_math", "SigIn", 0.0, 0.0, &[("op", ch("CustomExpr")), ("expr", txt("3.0"))]);
    bld.add(
        kind,
        "SilPlc",
        240.0,
        0.0,
        &[
            (key, ch(option)),
            ("program", txt("volt_cmd := sp_in * 5.0;")),
            ("io_map", txt(&serde_json::to_string(&model_io).unwrap())),
            ("scan_ms", n(10.0)),
            ("sil_host", txt("127.0.0.1")),
            ("sil_port", i(i64::from(port))),
            ("sil_unit_id", i(1)),
            ("emit_io_channels", b(true)),
        ],
    );
    let mut p = bld.p;
    fixed_transient(&mut p, 0.1, 0.01);
    let res = run(&p, 0);
    srv.stop();

    let t = res.time.clone();
    let cmd = channel(&res, "SilPlc", "io:volt_cmd");
    let sp = channel(&res, "SilPlc", "io:sp_in");
    let settled: Vec<usize> = (0..t.len()).filter(|&k| t[k] >= 0.03 - 1e-9).collect();
    assert!(settled.len() >= 5, "run too short: {} samples after 0.03 s", settled.len());
    for &k in &settled {
        measure("sil_volt_cmd", cmd[k], 6.0);
        close(sp[k], 3.0, 1e-9, &format!("analogue input at t = {}", t[k]));
        close(cmd[k], 6.0, 1e-9, &format!("server output at t = {} (the in-process gain 5 would give 15)", t[k]));
    }
}

fn lag_rom(a: f64, bb: f64) -> String {
    let mut sys = ReducedSystem::linear(
        "lag",
        DMat::from_rows(&[vec![a]]).unwrap(),
        DMat::from_rows(&[vec![bb]]).unwrap(),
        TimeMode::Continuous { max_step: 0.0 },
    );
    sys.outputs.names = vec!["x".into()];
    sys.outputs.units = vec!["-".into()];
    sys.input_units = vec!["-".into()];
    serde_json::to_string(&RomFile::System(sys)).unwrap()
}

#[test]
fn embedded_rom_source_runs_the_stored_lag_and_follows_the_first_order_step_response() {
    let (a, bb) = (-2.0_f64, 2.0_f64);
    let (kind, key, option) = ROM_ROW;
    let mut bld = B::new("options_ctl_rom_embedded", "");
    let u = bld.add("ctl_math", "U", 0.0, 0.0, &[("op", ch("CustomExpr")), ("expr", txt("1.0"))]);
    let rom = bld.add(kind, "Lag", 240.0, 0.0, &[(key, ch(option)), ("rom_data", txt(&lag_rom(a, bb)))]);
    bld.con(u, "out", rom, "in1");
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 1.0;
    p.study.dt = 2.0e-4;
    p.study.out_dt = 1.0e-2;
    let res = run(&p, 0);

    let t = res.time.clone();
    let x = channel(&res, "Lag", "out1");
    for t_check in [0.5, 1.0] {
        let k =
            (0..t.len()).min_by(|&i, &j| (t[i] - t_check).abs().partial_cmp(&(t[j] - t_check).abs()).unwrap()).unwrap();
        let exact = (bb / -a) * (1.0 - (a * t[k]).exp());
        measure(&format!("rom_lag_x_at_{t_check}"), x[k], exact);
        close(x[k], exact, 5.0e-4, &format!("lag state at t = {}", t[k]));
    }
    // the state starts at rest and rises monotonically towards b / -a = 1
    assert!(x[0].abs() < 1e-12, "initial state {}", x[0]);
    assert!(x.windows(2).all(|w| w[1] >= w[0] - 1e-12), "step response must not decrease");
}
