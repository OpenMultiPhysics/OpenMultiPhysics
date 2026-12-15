#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// Three IGBT converter topologies on the same 400 V DC link, each into a 10 ohm + 5 mH load at 10 kHz:
/// a discrete IGBT (el_igbt, generic 1200 V / 75 A) with a free-wheeling diode at duty 0.5, a half bridge (IGBT legs, 2 us dead time, duty 0.5) and an
/// H-bridge (bipolar PWM, duty 0.75, 2 us dead time). Mean load voltage: D*Vdc = 200 V (chopper, half bridge), (2D - 1)*Vdc = 200 V (H-bridge);
/// the mean current is V/R = 20 A before the dead-time loss t_d*f_sw*Vdc = 8 V per leg (0.8 A) and the device drops. Simulated: 19.8 A, 19.1 A, 18.2 A.
pub fn build() -> Project {
    let mut b = B::new(
        "IGBT converters - discrete IGBT chopper, half bridge and H-bridge from one 400 V link",
        "One 400 V DC link feeds three IGBT converters, each into its own 10 Ω + 5 mH load switched at 10 kHz: (1) a discrete IGBT chopper (el_igbt, generic 1200 V / 75 A IGBT with conduction and switching losses and junction temperature) with a 1200 V / 30 A SiC Schottky free-wheeling diode, gate pulses 0 / 15 V at duty 0.5; (2) a half bridge with IGBT legs (switching model, 2 µs dead time, duty 0.5) whose output drives the load against the negative rail; (3) an H-bridge with IGBT legs (bipolar PWM, duty 0.75, 2 µs dead time) driving the load between its two outputs. Analytic check: the mean load voltage is D·V_dc = 200 V for the chopper and the half bridge and (2D − 1)·V_dc = 200 V for the H-bridge, so the ideal mean load current is V/R = 20 A (the 0.5 ms load time constant L/R settles within 3 ms; the ripple is ΔI = (V_dc − V_o)·D/(L·f) = 2 A peak to peak). The dead time removes t_d·f_sw·V_dc = 2 µs × 10 kHz × 400 V = 8 V per leg from the mean output (0.8 A; 1.6 A for the two legs of the H-bridge) and the conducting IGBT / diode drops take about 0.2 A per device pair more: the simulated mean currents over the last 10 ms are 19.8 A (chopper), 19.1 A (half bridge) and 18.2 A (H-bridge). The chopper IGBT dissipates about 30 W on average (10 W conduction, 18 W switching, E = E_ref (i/i_ref)^ke (v/v_ref)^kv) and heats its junction a few kelvin above the 25 °C case reference within the 20 ms; the channels of each converter list conduction, switching and total losses and the junction temperatures of every device.",
    );
    let vdc = b.add("el_vsource", "Vdc", 60.0, 200.0, &[("dc", n(400.0))]);
    let chopper = b.add("el_igbt", "Chopper", 300.0, 60.0, &[("preset", ch("Generic 1200 V / 75 A IGBT")), ("thermal", yes())]);
    let gatedrive = b.add("el_pwm", "GateDrive", 300.0, 170.0, &[("lo", n(0.0)), ("hi", n(15.0)), ("fsw", n(10000.0)), ("duty", f(FnSpec::Const { v: 0.5 })), ("carrier", ch("Sawtooth (trailing edge)"))]);
    let dfw = b.add("el_diode", "Dfw", 440.0, 150.0, &[("preset", ch("Generic 1200 V / 30 A SiC Schottky")), ("thermal", no())]);
    let r1 = b.add("el_resistor", "R1", 560.0, 60.0, &[("r", n(10.0))]);
    let l1 = b.add("el_inductor", "L1", 680.0, 60.0, &[("l", n(0.005))]);
    let halfbridge = b.add("el_half_bridge", "HalfBridge", 300.0, 260.0, &[("model", ch("Switching (PWM, power devices)")), ("device", ch("IGBT")), ("igbt", ch("Generic 1200 V / 75 A IGBT")), ("fsw", n(10000.0)), ("dead", n(2e-06)), ("duty", f(FnSpec::Const { v: 0.5 }))]);
    let r2 = b.add("el_resistor", "R2", 560.0, 260.0, &[("r", n(10.0))]);
    let l2 = b.add("el_inductor", "L2", 680.0, 260.0, &[("l", n(0.005))]);
    let hbridge = b.add("el_hbridge", "HBridge", 300.0, 400.0, &[("model", ch("Switching (PWM, power devices)")), ("device", ch("IGBT")), ("igbt", ch("Generic 1200 V / 75 A IGBT")), ("fsw", n(10000.0)), ("dead", n(2e-06)), ("duty", f(FnSpec::Const { v: 0.75 }))]);
    let r3 = b.add("el_resistor", "R3", 560.0, 400.0, &[("r", n(10.0))]);
    let l3 = b.add("el_inductor", "L3", 680.0, 400.0, &[("l", n(0.005))]);
    let gnd = b.add("el_ground", "GND", 60.0, 500.0, &[]);
    b.con(vdc, "p", chopper, "c");
    b.con(vdc, "n", gnd, "p");
    b.con(gatedrive, "p", chopper, "g");
    b.con(chopper, "e", gatedrive, "n");
    b.con(chopper, "e", dfw, "n");
    b.con(dfw, "p", gnd, "p");
    b.con(chopper, "e", r1, "p");
    b.con(r1, "n", l1, "p");
    b.con(l1, "n", gnd, "p");
    b.con(vdc, "p", halfbridge, "dcp");
    b.con(halfbridge, "dcn", gnd, "p");
    b.con(halfbridge, "out", r2, "p");
    b.con(r2, "n", l2, "p");
    b.con(l2, "n", gnd, "p");
    b.con(vdc, "p", hbridge, "dcp");
    b.con(hbridge, "dcn", gnd, "p");
    b.con(hbridge, "a", r3, "p");
    b.con(r3, "n", l3, "p");
    b.con(l3, "n", hbridge, "b");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.02;
    s.dt = 2e-06;
    s.out_dt = 2e-05;
    s.circuit.sw_points = 20.0;
    b.p
}
