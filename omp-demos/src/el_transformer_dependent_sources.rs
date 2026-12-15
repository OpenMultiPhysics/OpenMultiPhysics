#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// 50 Hz, 100 V peak source into a 2:1 transformer (L1 = 2 H, k = 0.99, R1 = 0.5 ohm, R2 = 0.1 ohm) feeding a 25 ohm load, with three dependent sources:
/// a current-controlled voltage source senses the primary current (v = 10 ohm * i1), a current-controlled current source mirrors the
/// secondary current (0.5 * i2 into 10 ohm) and a voltage-controlled current source (0.01 S * v2 into 100 ohm) copies the load voltage.
/// Phasor solution of the coupled windings (L2 = L1 / n^2, M = k * sqrt(L1 * L2)): |I1| = 0.996 A, |I2| = 1.948 A, |V2| = 48.69 V
/// (the ideal transformer gives 1 A, 2 A, 50 V). The sensing outputs are 9.96 V, 9.74 V and 48.69 V peak.
pub fn build() -> Project {
    let mut b = B::new(
        "Transformer with dependent sources - current sensing, current mirror and transconductance buffer",
        "Mains-style 50 Hz source (100 V peak) into a step-down transformer (turns ratio N1/N2 = 2, magnetizing inductance L1 = 2 H, coupling k = 0.99, winding resistances 0.5 Ω and 0.1 Ω) feeding a 25 Ω load, instrumented with the three kinds of dependent source. A current-controlled voltage source (Ipri, transresistance 10 Ω) sits in the primary line and outputs 10 Ω·i1 into a sense resistor; a current-controlled current source (Isec, β = 0.5) sits in the secondary line and drives 0.5·i2 through a 10 Ω resistor; a voltage-controlled current source (Gm, g_m = 0.01 S) reads the load voltage and drives 0.01 S·v2 through a 100 Ω resistor, so its output voltage reproduces v2. Analytic check: the coupled-winding phasor equations V1 = (R1 + jωL1)·I1 − jωM·I2 and jωM·I1 = (R2 + R_L + jωL2)·I2 with L2 = L1/n² = 0.5 H and M = k·√(L1·L2) give |I1| = 0.996 A (lagging 16°), |I2| = 1.948 A and |V2| = 48.69 V, against 1 A, 2 A and 50 V for an ideal transformer. Expected peak sense voltages: Ipri 9.96 V, Rs2 (mirror) 0.5·1.948·10 = 9.74 V, Rs3 (transconductance buffer) 0.01·48.69·100 = 48.69 V. The source starts at the voltage maximum (phase +90°) so the magnetizing current has no DC offset and the run is in steady state after the first cycle.",
    );
    let vac = b.add("el_vsource", "Vac", 60.0, 160.0, &[("wave", ch("Sine")), ("amp", n(100.0)), ("freq", n(50.0)), ("phase", n(90.0))]);
    let ipri = b.add("el_ccvs", "Ipri", 200.0, 160.0, &[("rm", n(10.0))]);
    let tx = b.add("el_transformer", "Tx", 360.0, 160.0, &[("l1", n(2.0)), ("ratio", n(2.0)), ("k", n(0.99)), ("r1", n(0.5)), ("r2", n(0.1))]);
    let isec = b.add("el_cccs", "Isec", 520.0, 160.0, &[("beta", n(0.5))]);
    let rload = b.add("el_resistor", "Rload", 680.0, 160.0, &[("r", n(25.0))]);
    let gm = b.add("el_vccs", "Gm", 680.0, 300.0, &[("gm", n(0.01))]);
    let rs1 = b.add("el_resistor", "Rs1", 360.0, 320.0, &[("r", n(10.0))]);
    let rs2 = b.add("el_resistor", "Rs2", 520.0, 320.0, &[("r", n(10.0))]);
    let rs3 = b.add("el_resistor", "Rs3", 840.0, 300.0, &[("r", n(100.0))]);
    let gnd = b.add("el_ground", "GND", 360.0, 460.0, &[]);
    b.con(vac, "p", ipri, "cp");
    b.con(ipri, "cn", tx, "p1");
    b.con(tx, "n1", gnd, "p");
    b.con(vac, "n", gnd, "p");
    b.con(ipri, "p", rs1, "p");
    b.con(rs1, "n", gnd, "p");
    b.con(ipri, "n", gnd, "p");
    b.con(tx, "p2", isec, "cp");
    b.con(isec, "cn", rload, "p");
    b.con(rload, "n", gnd, "p");
    b.con(tx, "n2", gnd, "p");
    b.con(isec, "p", rs2, "p");
    b.con(rs2, "n", gnd, "p");
    b.con(isec, "n", gnd, "p");
    b.con(gm, "cp", rload, "p");
    b.con(gm, "cn", gnd, "p");
    b.con(gm, "p", rs3, "p");
    b.con(rs3, "n", gnd, "p");
    b.con(gm, "n", gnd, "p");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.06;
    s.dt = 0.0001;
    s.out_dt = 0.0002;
    b.p
}
