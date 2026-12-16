//! PID Controller driving the opening of a gas orifice (ctl_pid → gas_orifice open): a 10 L tank fed with a constant
//! 4 g/s of air at 300 K discharges through a 5 mm orifice to the atmosphere; the controller (reverse action: a
//! larger opening lowers the pressure) holds the tank at 3 bar. In the steady state the orifice passes the supply,
//! ṁ_out = ṁ_in, and being choked (3 bar against 1 atm) its opening follows from
//! ṁ = open·C_d·A·p·√(γ/(R·T))·(2/(γ+1))^((γ+1)/(2(γ−1))) with the tank at the supply temperature.

use crate::common::*;

#[test]
fn pid_orifice_opening_holds_the_tank_pressure_with_the_choked_flow_opening() {
    if !omp::gas::cantera::available() {
        return;
    }
    let (mdot, p_sp, cd, d) = (4e-3, 3e5, 0.8, 0.005);
    let mut b = B::new("PID tank pressure", "");
    let tank = b.add("gas_volume", "Tank", 200.0, 100.0, &[("v", n(0.01)), ("p0", n(1e5)), ("T0", n(300.0))]);
    let ori = b.add("gas_orifice", "Orifice", 400.0, 100.0, &[("d", n(d)), ("cd", n(cd))]);
    let amb = b.add("gas_ambient", "Atmosphere", 600.0, 100.0, &[]);
    let inj = b.add(
        "gas_injector",
        "Supply",
        200.0,
        260.0,
        &[("species", Value::Text("O2:1, N2:3.76".into())), ("flow", f(FnSpec::Const { v: mdot })), ("T", n(300.0))],
    );
    b.con(tank, "a", ori, "a");
    b.con(ori, "b", amb, "node");
    b.con(inj, "node", tank, "a");
    b.add("gas_setup", "GasSetup", 400.0, 260.0, &[("species_out", Value::Text(String::new()))]);
    b.add(
        "ctl_pid",
        "PressurePID",
        400.0,
        -60.0,
        &[
            ("meas", Value::Text("Tank | pressure".into())),
            ("sp", f(FnSpec::Const { v: p_sp })),
            ("target", Value::Text("Orifice | open".into())),
            ("action", ch("Reverse (more output lowers the measurement)")),
            ("kp", n(1e-3)),
            ("ki", n(2.1e-4)),
            ("bias", n(0.36)),
            ("u_min", n(0.0)),
            ("u_max", n(1.0)),
        ],
    );
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 150.0;
    p.study.dt = 0.01;
    p.study.out_dt = 0.5;
    let r = run(&p, 0);
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let mix = mech.mix(&mech.y_of_x("O2:1, N2:3.76").unwrap());
    let g = mix.gamma(300.0);
    let choked = cd * std::f64::consts::PI * d * d / 4.0
        * p_sp
        * (g / (mix.r * 300.0)).sqrt()
        * (2.0 / (g + 1.0)).powf((g + 1.0) / (2.0 * (g - 1.0)));
    let pt = last(&r, "Tank", "pressure");
    assert!(rel(pt, p_sp) < 5e-3, "tank pressure {pt} Pa vs setpoint {p_sp} Pa");
    // the orifice passes the supply and its opening is the one of the choked flow
    let md = last(&r, "Orifice", "mass flow");
    assert!(rel(md, mdot) < 1e-2, "orifice flow {md} kg/s vs supply {mdot} kg/s");
    let open = last(&r, "PressurePID", "output");
    assert!(rel(open, mdot / choked) < 2e-2, "opening {open} vs {}", mdot / choked);
    // the output stays inside [0, 1]
    assert!(channel(&r, "PressurePID", "output").iter().all(|u| (0.0..=1.0).contains(u)));
}
