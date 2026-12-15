#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Three independent self-heating stages, each with its device heat interface wired to its own thermal mass: a PNP transistor in
/// common-base bias, a PMOS pull-up into a resistive load and an inverting op-amp amplifier on split supplies.
pub fn build() -> Project {
    let mut b = B::new(
        "Self-heating PNP, PMOS and op-amp stages - device losses into thermal masses",
        "Three stages in separate lanes. (1) PNP: an ideal 20 mA current source feeds the emitter of a PNP (saturation current 1e-14 A at 25 °C, β_F = 100, no Early effect and no parasitic resistances), the base is grounded and the collector returns to a −6 V supply through 100 Ω. Expected: I_c = β_F/(1+β_F) · I_e = 19.8 mA (the base takes 0.2 mA), V_eb = V_t · ln(I_c / I_s) ≈ 0.727 V at 25 °C (falling by about 2 mV/K as the die heats), power = V_ec · I_c + V_eb · I_b. (2) PMOS: a 1.8 V source feeds the source and bulk of a PMOS (180 nm class, W = 2 µm, 1000 fingers in parallel) whose gate is grounded and whose drain drives a 2 Ω load; Expected: V_sd + R_l · I_sd = 1.8 V and power = V_sd · I_sd. (3) Inverting amplifier: U1 with R_in = 1 kΩ and R_f = 4.7 kΩ on ±5 V supplies amplifies +0.5 V to −Rf/Rin · 0.5 V = −2.35 V (reduced by the finite open-loop gain, −2.3499 V), into a 1 kΩ load; the supply currents are the quiescent current plus the load current, and the amplifier dissipates the supply power minus the power delivered to the load and the feedback network. Every die has a heat capacity (0.3, 2 and 0.2 J/K) at 298.15 K; the device losses heat it during the 200 s run (the temperature fed back into the device lags one Run Setup step of 0.5 s). Expected energy balance in each die: C · ΔT = average heat dissipation · 200 s. Each stage drifts with temperature as the models prescribe: the PNP's β_F grows as (T/T_nom)^XTB and V_eb falls with temperature, the PMOS drain current falls as the mobility falls.",
    );
    let mut k = 0;
    let mut gnd = |b: &mut B, x: f32, y: f32, comp: u32, iface: &str| {
        let g = b.add("el_ground", &format!("GND{}", k), x, y, &[]);
        b.con(comp, iface, g, "p");
        k += 1;
    };
    // Lane 1: PNP in common-base bias.
    let ie = b.add("el_isource", "Ie", 60.0, 80.0, &[("dc", n(0.02))]);
    let q1 = b.add(
        "el_pnp",
        "Q1",
        320.0,
        80.0,
        &[("preset", ch("Custom")), ("is", n(1e-14)), ("bf", n(100.0)), ("br", n(2.0)), ("nf", n(1.0)), ("nr", n(1.0)), ("vaf", n(0.0)), ("var", n(0.0)), ("ikf", n(0.0)), ("rb", n(0.0)), ("rc", n(0.0)), ("re", n(0.0)), ("cje", n(0.0)), ("cjc", n(0.0)), ("tf", n(0.0)), ("tr", n(0.0)), ("eg", n(1.11)), ("xti", n(3.0)), ("xtb", n(1.5))],
    );
    let rc = b.add("el_resistor", "Rc", 560.0, 80.0, &[("r", n(100.0))]);
    let vee = b.add("el_vsource", "Vee", 780.0, 80.0, &[("dc", n(-6.0))]);
    let pnpdie = b.add("th_mass", "PnpDie", 320.0, 240.0, &[("c", n(0.3)), ("T0", n(298.15))]);
    gnd(&mut b, 60.0, 180.0, ie, "n");
    b.con(ie, "p", q1, "e");
    gnd(&mut b, 320.0, 180.0, q1, "b");
    b.con(q1, "c", rc, "p");
    b.con(rc, "n", vee, "p");
    gnd(&mut b, 780.0, 180.0, vee, "n");
    b.con(q1, "heat", pnpdie, "node");
    // Lane 2: PMOS pull-up.
    let vdd = b.add("el_vsource", "Vdd", 60.0, 420.0, &[("dc", n(1.8))]);
    let mp = b.add("el_pmos", "Mp", 320.0, 420.0, &[("preset", ch("Generic 180 nm PMOS")), ("w", n(2e-6)), ("mult", n(1000.0))]);
    let rl = b.add("el_resistor", "Rl", 560.0, 420.0, &[("r", n(2.0))]);
    let pmosdie = b.add("th_mass", "PmosDie", 320.0, 580.0, &[("c", n(2.0)), ("T0", n(298.15))]);
    b.con(vdd, "p", mp, "s");
    b.con(vdd, "p", mp, "b");
    gnd(&mut b, 60.0, 520.0, vdd, "n");
    gnd(&mut b, 200.0, 420.0, mp, "g");
    b.con(mp, "d", rl, "p");
    gnd(&mut b, 560.0, 520.0, rl, "n");
    b.con(mp, "heat", pmosdie, "node");
    // Lane 3: inverting amplifier on split supplies.
    let vin = b.add("el_vsource", "Vin", 60.0, 760.0, &[("dc", n(0.5))]);
    let rin = b.add("el_resistor", "Rin", 200.0, 760.0, &[("r", n(1000.0))]);
    let rf = b.add("el_resistor", "Rf", 400.0, 680.0, &[("r", n(4700.0))]);
    let u1 = b.add("el_opamp", "U1", 400.0, 800.0, &[]);
    let rload = b.add("el_resistor", "Rload", 620.0, 800.0, &[("r", n(1000.0))]);
    let vpos = b.add("el_vsource", "Vpos", 400.0, 960.0, &[("dc", n(5.0))]);
    let vss = b.add("el_vsource", "Vss", 620.0, 960.0, &[("dc", n(-5.0))]);
    let opdie = b.add("th_mass", "OpDie", 780.0, 800.0, &[("c", n(0.2)), ("T0", n(298.15))]);
    b.con(vin, "p", rin, "p");
    gnd(&mut b, 60.0, 860.0, vin, "n");
    b.con(rin, "n", u1, "inm");
    b.con(rf, "p", u1, "inm");
    b.con(rf, "n", u1, "out");
    gnd(&mut b, 300.0, 860.0, u1, "inp");
    b.con(u1, "out", rload, "p");
    gnd(&mut b, 620.0, 900.0, rload, "n");
    b.con(vpos, "p", u1, "vdd");
    gnd(&mut b, 400.0, 1040.0, vpos, "n");
    b.con(vss, "p", u1, "vss");
    gnd(&mut b, 620.0, 1040.0, vss, "n");
    b.con(u1, "heat", opdie, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 200.0;
    s.dt = 0.5;
    s.out_dt = 5.0;
    s.circuit.dc_init = true;
    b.p
}
