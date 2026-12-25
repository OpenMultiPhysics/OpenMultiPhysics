use crate::prelude::*;
use omp_core::delphi_dc::DELPHI_MODES;
use omp_core::pcb::l0::{microstrip_hammerstad_jansen, rectangular_loop_inductance_nh, via_current_capacity, via_parasitics};

/// Asynchronous buck converter (Schottky freewheeling diode), PCB switching-loop parasitics, stitching-via
/// transition, JEDEC 2-Resistor thermal package and copper thermal-via board cooling (24 V -> 5 V, 5 A, 200 kHz).
///
/// Analytic checks:
/// 1. Output voltage with the device drops: D (V_in - V_q) - (1 - D) V_f - V_L with D = 0.225, V_q = 0.09 V,
///    V_f = 0.34 V (hot Schottky) and V_L = 0.06 V gives 5.06 V; inductor ripple
///    Delta_I_L = (V_in - V_q - V_out) D / (L f_sw) = 0.96 A around 5 A.
/// 2. Loop trace and stitching-via parasitics come from the PCB stackup through `omp_core::pcb::l0` (2.0 mm wide,
///    70 um Cu microstrip 0.20 mm over the ground plane, 0.30 mm drill / 0.60 mm pad via through 1.6 mm FR-4).
///    The switches have no capacitance and the step is 1 us, so the loop's ringing (about 106 MHz with 500 pF) is
///    not resolved.
/// 3. Device losses enter a JEDEC 2-Resistor package (`th_delphi`: R_jc = 1.2 K/W to the top, R_jb = 3.2 K/W to
///    the board through a 12-via copper array) on a copper pour cooled by convection h = 15 W/(m^2 K) and radiation
///    eps = 0.85. The resistances are the real ones (R_jb + R_vias = 19.2 K/W; board to ambient 4.15 K/W); the heat
///    capacities are time-compressed so that the thermal transient fits the 0.2 ms electrical window:
///    C_pcb = 2e-5 J/K (tau = 83 us instead of 18 J/K and 75 s) and junction plus package 6.2e-7 J/K (tau = 12 us
///    instead of 0.2 J/K and 4 s), about 2.4 switching periods, so the die still averages the loss pulses.
pub fn build() -> Project {
    // Physical PCB geometry -> L0 closed-form hot-loop trace & stitching-via parasitics
    let trace = microstrip_hammerstad_jansen(2.0, 0.20, 0.070, 4.2, 200.0e3);
    let l_loop_nh = rectangular_loop_inductance_nh(10.0, 5.0, 2.0, 0.070, Some(0.20));
    let via = via_parasitics(1.6, 0.30, 0.60, 1.0, 4.2, 0.0);
    let (via_cu_area_mm2, via_r_dc, _) = via_current_capacity(0.30, 0.025, 1.6, 20.0, 25.0);

    // 2-section distributed hot-loop trace (12 mm total length) + stitching-via pi-model
    let l_seg = 0.5 * l_loop_nh * 1e-9;
    let c_seg = 0.5 * trace.c_f_per_m * 0.012;
    let l_via = via.l_nh * 1e-9;
    let c_via_half = 0.5 * via.c_pf * 1e-12;
    let n_therm_vias = 12.0;
    let a_therm_vias_m2 = n_therm_vias * via_cu_area_mm2 * 1e-6;
    let r_therm_vias = 1.6e-3 / (385.0 * a_therm_vias_m2);

    let mut b = B::new(
        "PCB buck converter - switching losses and thermal-via board cooling",
        &format!(
            "Where do the watts of a 24 V to 5 V, 5 A buck converter go, and how hot do the switch package and the \
board get? The map shows the power stage with the parasitics of its PCB loop on top and the heat path below; the \
plots give switch-node, output and inductor waveforms, device losses and temperatures. \
Model: a MOSFET switches at 200 kHz (duty 0.225) with a Schottky freewheeling diode into 22 uH, 100 uF and \
1 Ohm. The supply loop parasitics come from the 4-layer FR-4 geometry (2.0 mm trace 0.20 mm over ground: \
Z_0 = {:.1} Ohm, loop L = {:.2} nH, plus one stitching via with {:.2} nH, {:.2} pF, {:.1} mOhm). Both device \
losses feed a two-resistor package (R_jc = 1.2 K/W to the top, R_jb = 3.2 K/W to the board) and a 12-via copper \
array ({:.2} K/W) into a copper pour cooled by natural convection and radiation to 25 C. The heat resistances \
are real, but the heat capacities are reduced so that warm-up fits the 0.2 ms electrical run. \
Hand check: 0.225 x (24 - 0.09) - 0.775 x 0.34 - 0.06 = 5.06 V with the device drops; inductor ripple 0.96 A. \
Results: output 5.06 V on average, diode loss about 1.4 W, MOSFET 0.85 W of which 0.73 W is switching; at \
0.2 ms the junction is at 70 C and the board at 32 C, and about 90 % of the heat leaves through the board. \
Ringing and overshoot of the loop are not simulated: the switches carry no capacitance and the step is 1 us \
(the loop with 500 pF would ring near 100 MHz).",
            trace.z0_ohm,
            l_loop_nh,
            via.l_nh,
            via.c_pf,
            via_r_dc * 1e3,
            r_therm_vias,
        ),
    );

    // ------------------------------------------------------------------ Lane 1: Switching buck power stage + PCB hot loop & via
    let vin = b.add("el_vsource", "Vin_24V", 40.0, 120.0, &[("dc", n(24.0))]);
    let r_bus = b.add("el_resistor", "R_SupplyBus", 110.0, 60.0, &[("r", n(0.05))]);
    let r_cin = b.add("el_resistor", "ESR_Cin", 180.0, 160.0, &[("r", n(0.010))]);
    let cin = b.add("el_capacitor", "Cin_Bypass", 180.0, 240.0, &[("c", n(22e-6)), ("ic", n(24.0))]);

    // 2-section L0-derived hot-loop PCB trace + stitching-via pi-model
    let l_hot1 = b.add("el_inductor", "HotTrace_L1", 260.0, 60.0, &[("l", n(l_seg)), ("r", n(0.008)), ("ic", n(1.0))]);
    let c_hot1 = b.add("el_capacitor", "HotTrace_C1", 320.0, 160.0, &[("c", n(c_seg)), ("ic", n(24.0))]);
    let l_hot2 = b.add("el_inductor", "HotTrace_L2", 380.0, 60.0, &[("l", n(l_seg)), ("r", n(0.008)), ("ic", n(1.0))]);
    let c_via1 = b.add("el_capacitor", "ViaPad_C1", 440.0, 160.0, &[("c", n(c_via_half)), ("ic", n(24.0))]);
    let l_via_el = b.add("el_inductor", "ViaStitch_L", 500.0, 60.0, &[("l", n(l_via)), ("r", n(via_r_dc)), ("ic", n(1.0))]);
    let c_via2 = b.add("el_capacitor", "ViaPad_C2", 560.0, 160.0, &[("c", n(c_via_half)), ("ic", n(24.0))]);

    // High-side MOSFET + gate drive + freewheeling Schottky
    let q_hs = b.add(
        "el_mosfet",
        "Q_HS",
        660.0,
        60.0,
        &[("preset", ch("Generic 100 V / 40 A Si MOSFET"))],
    );
    let vg_hs = b.add(
        "el_pwm",
        "Gate_HS",
        660.0,
        220.0,
        &[
            ("lo", n(0.0)),
            ("hi", n(10.0)),
            ("fsw", n(200e3)),
            ("duty", f(FnSpec::Const { v: 0.225 })),
        ],
    );
    let d_ls = b.add(
        "el_diode",
        "D_Freewheel",
        780.0,
        220.0,
        &[("preset", ch("Generic 40 V / 10 A Schottky"))],
    );

    // Output LC filter + 5 A load + probes
    let l_out = b.add(
        "el_inductor",
        "L_Buck",
        900.0,
        60.0,
        &[("l", n(22e-6)), ("r", n(0.012)), ("ic", n(5.0))],
    );
    let c_out = b.add("el_capacitor", "Cout", 1020.0, 180.0, &[("c", n(100e-6)), ("ic", n(5.0))]);
    let i_out = b.add("el_ammeter", "I_Load", 1120.0, 60.0, &[]);
    let r_load = b.add("el_resistor", "R_Load", 1220.0, 180.0, &[("r", n(1.0))]);
    let v_sw = b.add("el_voltmeter", "V_SwitchNode", 780.0, 60.0, &[]);
    let v_out = b.add("el_voltmeter", "V_Out", 1320.0, 180.0, &[]);
    let gnd = b.add("el_ground", "PGND", 660.0, 340.0, &[]);

    // ------------------------------------------------------------------ Lane 2: JEDEC 2R thermal package + via array + PCB pour
    let die_node = b.add(
        "th_mass",
        "MOSFET_DieNode",
        240.0,
        480.0,
        &[("mode", ch("Heat capacity")), ("c", n(1.5e-7)), ("T0", n(298.15))], // time-compressed (physical 0.05 J/K)
    );
    let pkg = b.add(
        "th_delphi",
        "MOSFET_Pkg",
        440.0,
        480.0,
        &[
            ("mode", ch(DELPHI_MODES[0])),
            ("p_diss", f(FnSpec::Const { v: 0.0 })),
            ("c_j", n(4.7e-7)), // time-compressed (physical 0.15 J/K)
            ("T0", n(298.15)),
            ("r_jc", n(1.2)),
            ("r_jb", n(3.2)),
        ],
    );
    let top_conv = b.add(
        "th_convection",
        "TopPkgConv",
        660.0,
        410.0,
        &[("h", n(35.0)), ("area", n(1.5e-4)), ("Tf", f(FnSpec::Const { v: 298.15 }))],
    );
    let r_via_th = b.add(
        "th_conduction",
        "ThermalViaArray",
        660.0,
        540.0,
        &[
            ("mode", ch("Geometry (k·A / L)")),
            ("k", n(385.0)),
            ("area", n(a_therm_vias_m2)),
            ("length", n(1.6e-3)),
        ],
    );
    let pcb_mass = b.add(
        "th_mass",
        "PCB_CuPlane",
        860.0,
        540.0,
        &[("mode", ch("Heat capacity")), ("c", n(2e-5)), ("T0", n(298.15))], // time-compressed (physical 18 J/K)
    );
    let conv = b.add(
        "th_convection",
        "PCB_Convection",
        1080.0,
        480.0,
        &[("h", n(15.0)), ("area", n(0.012)), ("Tf", f(FnSpec::Const { v: 298.15 }))],
    );
    let rad = b.add(
        "th_radiation",
        "PCB_Radiation",
        1080.0,
        600.0,
        &[("emissivity", n(0.85)), ("area", n(0.012)), ("Tenv", f(FnSpec::Const { v: 298.15 }))],
    );

    // Electrical connections
    b.con(vin, "p", r_bus, "p");
    b.con(r_bus, "n", r_cin, "p");
    b.con(r_cin, "n", cin, "p");
    b.con(cin, "n", gnd, "p");
    b.con(vin, "n", gnd, "p");
    b.con(r_bus, "n", l_hot1, "p");
    b.con(l_hot1, "n", c_hot1, "p");
    b.con(c_hot1, "n", gnd, "p");
    b.con(l_hot1, "n", l_hot2, "p");
    b.con(l_hot2, "n", c_via1, "p");
    b.con(c_via1, "n", gnd, "p");
    b.con(l_hot2, "n", l_via_el, "p");
    b.con(l_via_el, "n", c_via2, "p");
    b.con(c_via2, "n", gnd, "p");
    b.con(l_via_el, "n", q_hs, "d");

    b.con(vg_hs, "p", q_hs, "g");
    b.con(vg_hs, "n", q_hs, "s");
    b.con(q_hs, "s", d_ls, "n");
    b.con(d_ls, "n", l_out, "p");
    b.con(d_ls, "p", gnd, "p");
    b.con(v_sw, "p", q_hs, "s");
    b.con(v_sw, "n", gnd, "p");
    b.con(l_out, "n", c_out, "p");
    b.con(c_out, "p", i_out, "p");
    b.con(i_out, "n", r_load, "p");
    b.con(c_out, "n", gnd, "p");
    b.con(r_load, "n", gnd, "p");
    b.con(v_out, "p", r_load, "p");
    b.con(v_out, "n", gnd, "p");

    // Electro-thermal coupling through JEDEC 2R package + 12-via thermal array
    b.con(q_hs, "heat", die_node, "node");
    b.con(d_ls, "heat", die_node, "node");
    b.con(die_node, "node", pkg, "junction");
    b.con(pkg, "case", top_conv, "surface");
    b.con(pkg, "board", r_via_th, "a");
    b.con(r_via_th, "b", pcb_mass, "node");
    b.con(conv, "surface", pcb_mass, "node");
    b.con(rad, "surface", pcb_mass, "node");

    b.note(80.0, 10.0, "Top: 24 V to 5 V buck stage with the PCB loop trace and stitching via. Bottom: package, thermal-via array and copper pour.");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 2.0e-4;
    s.dt = 1.0e-6;
    s.out_dt = 1.0e-6;
    s.circuit.sw_points = 25.0;
    s.gravity = [0.0; 3];
    b.p
}
