use crate::prelude::*;

/// Hydro power plant: headrace tunnel, open surge shaft, steel penstock, Francis turbine on a shaft with a DC generator
/// feeding resistive loads, and a speed governor on the gate. Full load rejection at 20 s, partial load acceptance at 80 s.
pub fn build() -> Project {
    let mut b = B::new(
        "Hydro power plant - penstock water hammer, surge shaft and turbine governor (load rejection and acceptance cases)",
        concat!(
            "What happens to penstock pressure, turbine speed and surge level when an isolated 2.3 MW hydro set loses 90 % of its load, and how much does the gate stroke time or the surge shaft matter? A DC generator with switched resistors stands in for the synchronous machine and its grid. Water path (left to right): upper reservoir (surface 110 m above the turbine) -> 1000 m headrace tunnel (3.2 m, concrete-lined rock, wave speed about 1240 m/s) -> junction with an open surge shaft (19.6 m^2) -> 400 m steel penstock (1.0 m, 10 mm wall, wave speed about 1050 m/s, 100 m drop) -> Francis turbine (rated 107 m, 2.356 m^3/s, 500 rpm, eta 0.92, rated power 2.27 MW) -> tailrace -> lower reservoir. Both conduits are wave pipes (method of characteristics, 5 ms step). The turbine drives a 6625 kg m^2 shaft (runner and generator rotor, mechanical starting time T_m = J w^2 / P_r = 8 s) with a DC generator (k = 40 V s, R_a = 0.05 ohm) feeding three resistive loads: house load 10 % (always connected), load A 50 % and load B 40 % through ideal switches. A PI governor (ctl_pid) measures the shaft speed and drives the gate opening (Turbine | gate) through the gate servo (lag 0.2 s, closing / opening stroke time by case). At t = 20 s both breakers open (load rejection from 100 % to 10 %), at t = 80 s load A closes (acceptance of 50 %). Cases: fast gate (closing 3 s, opening 6 s), slow gate (8 s / 16 s) and fast gate without the surge shaft (shaft area 1e-3 m^2: dead end).\n",
            "Analytic checks. Water starting time of the penstock T_w = L v / (g H) = 400 x 2.98 / (9.807 x 107.7) = 1.13 s (1.41 s with the tunnel); the water inertia makes the gate-to-power response non-minimum-phase (dp/p0 = (1 - T_w s)/(1 + T_w s/2) dg/g0): at the load rejection the closing gate first raises the power, because the water column keeps the flow up while the head rises, and Turbine | mechanical power peaks at 2.51 MW (+10.5 %) 0.9 s after the gate starts to close in the fast case; for the gate ramp of 0.19 /s (0.24 /s relative to the 0.793 opening) the linear model gives a peak of 0.45 r T_w = +12 % at 0.55 T_w = 0.6 s after the ramp starts (plus the servo lag), the large head rise and the falling efficiency trim the simulated one. Hence the PI gains are low (K_p 0.0325 per rad/s, K_i 0.0046): a 1 % speed error moves the gate by 1.7 %. Initial equilibrium: gate 0.793 (rated opening 0.8), flow 2.34 m^3/s, net head 107.7 m, P = rho g Q H eta = 2.27 MW, speed 500 rpm (Turbine | head, flow, mechanical power; RotorShaft | speed 52.36 rad/s). Joukowsky for an instantaneous closure: dp = rho a v = 998 x 1050 x 2.98 = 31.3 bar (320 m, three times the head); the 2L/a = 0.76 s round trip is short against the gate stroke, so the rise follows Michaud dp = 2 rho L v / T_c = 10.0 bar (102 m) for the 2.4 s effective closing of the fast case and 3.7 bar (38 m) for 6.4 s of the slow case; the governor closes the gate non-linearly (flow is lost faster at small openings), so the simulated maximum of Penstock | maximum pressure sits below these linear-closure bounds (a reduced rigid-column model of the same plant gives +36 m fast, +23 m slow). Overspeed: with a linear power decay the kinetic energy balance gives (n_max)^2 = 1 + T_c / T_m = 1.30 (n_max = 1.14) for the full stroke; the water inertia and the servo delay add to it, the reduced model gives about 1.25 (fast) and 1.30 (slow) of rated speed (Turbine | speed (per unit)), and the speed returns to 1.00 within about 50 s because the governor holds the 10 % house load. Surge shaft (tunnel of area 8.04 m^2, shaft 19.6 m^2): mass oscillation period T = 2 pi sqrt(L A_t / (g A_s)) = 41 s, amplitude after a full rejection Z* = Q_0 sqrt(L / (g A_t A_s)) = 1.9 m (frictionless bound; SurgeShaft | level, about 10 m at rest); without the shaft the tunnel column is decelerated through the penstock and the hammer reaches the tunnel (compare Penstock | maximum pressure and the speed of the three cases). Load acceptance: opening the gate from 14 % to 52 % takes water out of the penstock, the head falls to about 90 m with the fast gate (case A) and about 95 m with the slow one (case B) (Turbine | head) and the speed dips to 0.85 - 0.87 before the PI recovers it. Power balance check at the start: Turbine | mechanical power (2.27 MW) equals the electrical power of the loads plus the armature loss R_a i^2 = 59 kW (current about 1.08 kA, Generator channels and the load resistor powers)."
        ),
    );
    // ---------------------------------------------------------------- water path (row y = 0)
    let up = b.add("hyd_ambient", "UpperReservoir", 0.0, 0.0, &[("fluid", ch("Water")), ("p", fc(1.99228)), ("T", fc(293.15))]);
    let tunnel = b.add(
        "hyd_pipe",
        "Headrace",
        230.0,
        0.0,
        &[("mode", ch("Wave (method of characteristics)")), ("len", n(1000.0)), ("d", n(3200.0)), ("rough", n(1000.0)), ("E_wall", n(30.0)), ("t_wall", n(500.0)), ("poisson", n(0.2)), ("nseg", i(20))],
    );
    let junc = b.add("hyd_junction", "SurgeJunction", 480.0, 0.0, &[("vol", n(1.0))]);
    let shaft_tank = b.add("hyd_tank", "SurgeShaft", 480.0, -170.0, &[("fluid", ch("Water")), ("vented", no()), ("surge", yes()), ("area", Value::Param("a_s".into())), ("p", n(1.99228))]);
    let pen = b.add(
        "hyd_pipe",
        "Penstock",
        660.0,
        0.0,
        &[("mode", ch("Wave (method of characteristics)")), ("len", n(400.0)), ("d", n(1000.0)), ("rough", n(100.0)), ("dz", n(-100.0)), ("E_wall", n(200.0)), ("t_wall", n(10.0)), ("poisson", n(0.3)), ("nseg", i(20))],
    );
    let tur = b.add(
        "hyd_turbine",
        "Turbine",
        900.0,
        0.0,
        &[
            ("kind", ch("Francis (reaction)")),
            ("drive", ch("Shaft (shaft interface)")),
            ("h_r", n(107.0)),
            ("q_r", n(2.356)),
            ("n_rated", n(500.0)),
            ("eta_max", n(0.92)),
            ("y_rated", n(0.8)),
            ("gate", f(FnSpec::Const { v: 0.8 })),
            ("tau", n(0.2)),
            ("t_close", Value::Param("t_close".into())),
            ("t_open", Value::Param("t_open".into())),
            ("k_flow", n(0.2)),
            ("q_nl", n(0.05)),
            ("n_run", n(1.8)),
            ("a_gate", n(0.35)),
        ],
    );
    let tail = b.add("hyd_pipe", "Tailrace", 1130.0, 0.0, &[("len", n(60.0)), ("d", n(2000.0)), ("rough", n(1000.0))]);
    let low = b.add("hyd_ambient", "LowerReservoir", 1330.0, 0.0, &[("fluid", ch("Water")), ("p", fc(1.01325)), ("T", fc(293.15))]);
    b.con(up, "node", tunnel, "in");
    b.con(tunnel, "out", junc, "node");
    b.con(shaft_tank, "node", junc, "node");
    b.con(junc, "node", pen, "in");
    b.con(pen, "out", tur, "in");
    b.con(tur, "out", tail, "in");
    b.con(tail, "out", low, "node");
    b.add("hyd_setup", "HydSettings", 0.0, -170.0, &[]);
    // ---------------------------------------------------------------- governor (above the turbine)
    b.add(
        "ctl_pid",
        "Governor",
        900.0,
        -190.0,
        &[
            ("meas", txt("RotorShaft | speed")),
            ("sp", fc(52.35988)),
            ("target", txt("Turbine | gate")),
            ("action", ch(omp_core::control::ACTIONS[0])),
            ("kp", n(0.0325)),
            ("ki", n(0.0046)),
            ("bias", n(0.8)),
            ("u_min", n(0.0)),
            ("u_max", n(1.0)),
        ],
    );
    // ---------------------------------------------------------------- shaft and generator (row y = 200)
    let rotor = b.add("shaft", "RotorShaft", 900.0, 200.0, &[("inertia", n(6625.0)), ("speed0", n(52.35988))]);
    let gen_m = b.add("el_dc_motor", "Generator", 1130.0, 200.0, &[("preset", ch("Custom")), ("ra", n(0.05)), ("la", n(0.05)), ("k", n(40.0)), ("housing_axis", v3(0.0, 0.0, 1.0))]);
    b.con(tur, "shaft", rotor, "shaft");
    b.con(gen_m, "shaft", rotor, "shaft");
    let am = b.add("el_ammeter", "GeneratorCurrent", 1330.0, 200.0, &[]);
    let vm = b.add("el_voltmeter", "TerminalVoltage", 1330.0, 340.0, &[]);
    let house = b.add("el_resistor", "LoadHouse", 1500.0, 130.0, &[("r", n(18.82))]);
    let load_a = b.add("el_resistor", "LoadA", 1500.0, 230.0, &[("r", n(3.76))]);
    let load_b = b.add("el_resistor", "LoadB", 1500.0, 330.0, &[("r", n(4.70))]);
    let sw_a = b.add("el_switch", "BreakerA", 1670.0, 230.0, &[("r_on", n(1e-3)), ("g_off", n(1e-9)), ("vth", n(2.5))]);
    let sw_b = b.add("el_switch", "BreakerB", 1670.0, 330.0, &[("r_on", n(1e-3)), ("g_off", n(1e-9)), ("vth", n(2.5))]);
    let cmd_a = b.add(
        "el_vsource",
        "CommandA",
        1840.0,
        230.0,
        &[("wave", ch("Function")), ("fn", f(FnSpec::Table { pts: vec![[0.0, 5.0], [20.0, 5.0], [20.001, 0.0], [80.0, 0.0], [80.001, 5.0], [200.0, 5.0]] }))],
    );
    let cmd_b = b.add(
        "el_vsource",
        "CommandB",
        1840.0,
        330.0,
        &[("wave", ch("Function")), ("fn", f(FnSpec::Table { pts: vec![[0.0, 5.0], [20.0, 5.0], [20.001, 0.0], [200.0, 0.0]] }))],
    );
    let gnd = b.add("el_ground", "GND", 1670.0, 450.0, &[]);
    b.con(gen_m, "p", am, "p");
    b.con(am, "n", house, "p");
    b.con(am, "n", load_a, "p");
    b.con(am, "n", load_b, "p");
    b.con(am, "n", vm, "p");
    b.con(vm, "n", gnd, "p");
    b.con(house, "n", gnd, "p");
    b.con(load_a, "n", sw_a, "d");
    b.con(load_b, "n", sw_b, "d");
    b.con(sw_a, "s", gnd, "p");
    b.con(sw_b, "s", gnd, "p");
    b.con(cmd_a, "p", sw_a, "g");
    b.con(cmd_b, "p", sw_b, "g");
    b.con(cmd_a, "n", gnd, "p");
    b.con(cmd_b, "n", gnd, "p");
    b.con(gen_m, "n", gnd, "p");
    b.p.cases.cases = vec![
        Case::new("Fast gate (3 s), surge shaft"),
        Case::new("Slow gate (8 s), surge shaft"),
        Case::new("Fast gate (3 s), no surge shaft"),
    ];
    b.p.cases.params = vec![
        CaseParam { name: "t_close".into(), unit: "s".into(), description: "full-stroke gate closing time".into(), values: vec![3.0, 8.0, 3.0] },
        CaseParam { name: "t_open".into(), unit: "s".into(), description: "full-stroke gate opening time".into(), values: vec![6.0, 16.0, 6.0] },
        CaseParam { name: "a_s".into(), unit: "m2".into(), description: "surge shaft cross-section".into(), values: vec![19.6, 19.6, 1e-3] },
    ];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 130.0;
    s.dt = 5e-3;
    s.out_dt = 0.05;
    b.p
}
