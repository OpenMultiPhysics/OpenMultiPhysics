//! Variable-speed air conditioner under PID control of the compressor speed (ctl_pid → ref_compressor rpm):
//! constant outdoor temperature and internal load, the room settles on its setpoint (zero steady-state error,
//! speed inside the limits), and the cooling capacity balances the envelope gain and the load,
//! Q_evap = UA·(T_out − T_room) + Q_load (2 %).

use crate::common::*;

#[test]
fn pid_compressor_speed_holds_the_room() {
    let (ua, t_out, q_load, sp) = (100.0, 308.15, 300.0, 297.15);
    let mut b = B::new("PID air conditioner", "");
    let out = b.add("th_temperature", "Outdoor", 0.0, 0.0, &[("T", f(FnSpec::Const { v: t_out }))]);
    let room = b.add("th_mass", "Room", 450.0, 0.0, &[("c", n(2e5)), ("T0", n(301.15))]);
    let env = b.add("th_conduction", "Envelope", 150.0, 0.0, &[("mode", ch("Thermal conductance")), ("g", n(ua))]);
    let occ = b.add("th_heat_source", "Load", 600.0, 0.0, &[("P", f(FnSpec::Const { v: q_load }))]);
    b.con(env, "a", room, "node");
    b.con(env, "b", out, "node");
    b.con(occ, "node", room, "node");
    let comp = b.add(
        "ref_compressor",
        "Compressor",
        300.0,
        120.0,
        &[
            ("fluid", ch("R-134a (Tillner-Roth EOS)")),
            ("model", ch("Quasi-steady cycle")),
            ("disp", n(25.0)),
            ("eta_is", n(0.65)),
            ("drive", ch("Speed over time")),
            ("rpm", f(FnSpec::Const { v: 3000.0 })),
            ("tau", n(30.0)),
        ],
    );
    let cond = b.add(
        "ref_condenser",
        "Condenser",
        450.0,
        240.0,
        &[("ua", n(400.0)), ("ua1", n(0.45)), ("vol", n(0.6)), ("flow", n(0.5)), ("cp", n(1006.0))],
    );
    let rec = b.add("ref_receiver", "Receiver", 600.0, 240.0, &[]);
    let txv = b.add(
        "ref_valve",
        "TXV",
        750.0,
        120.0,
        &[("mode", ch("Thermostatic (superheat setpoint)")), ("superheat", n(5.0))],
    );
    let evap = b.add(
        "ref_evaporator",
        "Evaporator",
        600.0,
        120.0,
        &[("ua", n(300.0)), ("ua1", n(0.4)), ("vol", n(0.5)), ("flow", n(0.15)), ("cp", n(1006.0))],
    );
    b.con(comp, "out", cond, "in");
    b.con(cond, "out", rec, "in");
    b.con(rec, "out", txv, "in");
    b.con(txv, "out", evap, "in");
    b.con(evap, "out", comp, "in");
    b.con(cond, "heat", out, "node");
    b.con(evap, "heat", room, "node");
    let (lo, hi) = (0.0, 4500.0);
    b.add(
        "ctl_pid",
        "SpeedPID",
        150.0,
        120.0,
        &[
            ("meas", Value::Text("Room | temperature".into())),
            ("sp", f(FnSpec::Const { v: sp })),
            ("target", Value::Text("Compressor | rpm".into())),
            ("action", ch("Reverse (more output lowers the measurement)")),
            ("kp", n(1000.0)),
            ("ki", n(5.0)),
            ("u_min", n(lo)),
            ("u_max", n(hi)),
        ],
    );
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 4.0 * 3600.0;
    p.study.dt = 5.0;
    p.study.out_dt = 60.0;
    let r = run(&p, 0);
    let t_room = last(&r, "Room", "temperature");
    assert!((t_room - sp).abs() < 0.05, "room {t_room} K vs setpoint {sp} K");
    let rpm = last(&r, "Compressor", "speed");
    assert!(rpm > lo + 1.0 && rpm < hi - 1.0, "speed {rpm} rpm at a limit");
    let q = last(&r, "Compressor", "cooling capacity");
    let qx = ua * (t_out - t_room) + q_load;
    assert!(rel(q, qx) < 0.02, "cooling capacity {q} W vs UA·ΔT + load = {qx} W");
}
