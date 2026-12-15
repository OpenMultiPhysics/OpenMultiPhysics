#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// Continuous-conduction flyback converter, 24 V -> 30 V at 0.94 A, 100 kHz, duty D = 0.4.
/// Coupled inductors (L1 = 200 uH, L2 = 800 uH, k = 0.998, turns ratio n = N2/N1 = sqrt(L2/L1) = 2) store the energy while the low-side switch
/// is on and deliver it through the diode while it is off. Volt-second balance of the magnetizing inductance gives
/// V_out + V_f = n * V_in * D / (1 - D) = 32 V, so V_out = 31.3 V with the 0.7 V diode; the winding / switch resistances and the leakage
/// inductance (commutation overlap) lower it to about 30.2 V. Off-state switch voltage V_in + (V_out + V_f) / n = 39.5 V.
pub fn build() -> Project {
    let mut b = B::new(
        "Flyback converter - coupled inductors, voltage-controlled switch and volt-second balance",
        "Continuous-conduction flyback converter: 24 V input, low-side voltage-controlled switch (R_on = 20 mΩ, 10 V gate pulses at 100 kHz, duty D = 0.4), coupled inductors (L1 = 200 µH primary, L2 = 800 µH secondary, k = 0.998, R1 = 20 mΩ, R2 = 40 mΩ; turns ratio n = N2/N1 = √(L2/L1) = 2, dots at p1 and p2), a 0.7 V output diode (secondary reversed so it blocks while the switch is on), 220 µF output capacitor and a 32 Ω load. Analytic check: volt-second balance on the magnetizing inductance, V_in·D = ((V_out + V_f)/n)·(1 − D), gives V_out + V_f = n·V_in·D/(1 − D) = 32 V, so V_out = 31.3 V with the diode drop; the resistive drops (≈ 0.3 V) and the leakage-inductance commutation overlap (k < 1) lower the simulated mean output to about 30.2 V (within 3 % of the drop-corrected 31 V). The magnetizing current ripple is ΔI = V_in·D/(f·L1) = 0.48 A about a mean of n·I_out/(1 − D) ≈ 3.1 A, so the primary current never reaches zero (continuous conduction); the off-state switch voltage is V_in + (V_out + V_f)/n ≈ 39.5 V (simulated peak 40 V). After a start-up transient the output rings weakly (the right-half-plane zero of the flyback limits the damping) and settles within about 8 ms; read the mean output voltage, input current (≈ 1.30 A) and load current (≈ 0.94 A) over the last 3 ms.",
    );
    let vin = b.add("el_vsource", "Vin", 60.0, 140.0, &[("dc", n(24.0))]);
    let cin = b.add("el_capacitor", "Cin", 160.0, 240.0, &[("c", n(0.0001)), ("ic", n(24.0))]);
    let flyback = b.add("el_coupled_inductors", "Flyback", 300.0, 140.0, &[("l1", n(0.0002)), ("l2", n(0.0008)), ("k", n(0.998)), ("r1", n(0.02)), ("r2", n(0.04))]);
    let q1 = b.add("el_switch", "Q1", 460.0, 240.0, &[("r_on", n(0.02)), ("vth", n(2.5)), ("g_off", n(1e-09))]);
    let gatedrive = b.add("el_pwm", "GateDrive", 460.0, 380.0, &[("lo", n(0.0)), ("hi", n(10.0)), ("fsw", n(100000.0)), ("duty", f(FnSpec::Const { v: 0.4 })), ("carrier", ch("Sawtooth (trailing edge)"))]);
    let d1 = b.add("el_diode", "D1", 560.0, 60.0, &[("preset", ch("Ideal (0.7 V)")), ("thermal", no())]);
    let cout = b.add("el_capacitor", "Cout", 700.0, 140.0, &[("c", n(0.00022)), ("ic", n(30.0))]);
    let rload = b.add("el_resistor", "Rload", 840.0, 140.0, &[("r", n(32.0))]);
    let gnd = b.add("el_ground", "GND", 460.0, 500.0, &[]);
    b.con(vin, "p", flyback, "p1");
    b.con(vin, "p", cin, "p");
    b.con(cin, "n", gnd, "p");
    b.con(vin, "n", gnd, "p");
    b.con(flyback, "n1", q1, "d");
    b.con(q1, "s", gnd, "p");
    b.con(gatedrive, "p", q1, "g");
    b.con(gatedrive, "n", gnd, "p");
    b.con(flyback, "p2", gnd, "p");
    b.con(flyback, "n2", d1, "p");
    b.con(d1, "n", cout, "p");
    b.con(cout, "n", gnd, "p");
    b.con(d1, "n", rload, "p");
    b.con(rload, "n", gnd, "p");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.02;
    s.dt = 2e-06;
    s.out_dt = 2e-06;
    s.circuit.sw_points = 25.0;
    b.p
}
