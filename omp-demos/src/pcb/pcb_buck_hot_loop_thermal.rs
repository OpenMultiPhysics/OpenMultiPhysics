use crate::prelude::*;
use omp_core::delphi_dc::DELPHI_MODES;
use omp_core::pcb::l0::{microstrip_hammerstad_jansen, rectangular_loop_inductance_nh, via_current_capacity, via_parasitics};

/// Synchronous buck converter PCB hot-loop parasitics, stitching-via transition, JEDEC 2-Resistor
/// thermal package, copper thermal-via array cooling, and power-cycling life monitors (24 V -> 5 V, 5 A, 200 kHz).
///
/// Analytic checks:
/// 1. Buck steady-state duty ratio D = V_out / V_in = 5 / 24 = 0.2083; main inductor current ripple
///    Delta_I_L = (V_in - V_out) * D / (L * f_sw) = 19 * 0.2083 / (22e-6 * 200e3) = 0.90 A around I_out = 5 A.
/// 2. Hot-loop trace + stitching-via parasitics are computed directly from PCB stackup geometry via
///    `omp_core::pcb::l0` (2.0 mm wide, 2 oz / 70 um Cu microstrip 0.20 mm over GND plane, 12 mm hot loop
///    + 0.30 mm drill / 0.60 mm pad stitching via through 1.6 mm FR-4), driving switch-node overshoot
///    Delta_V = L_loop * di/dt and ringing at f_ring ~ 1 / (2*pi*sqrt(L_loop * C_eff)).
/// 3. MOSFET and Schottky losses enter a JEDEC 2-Resistor compact thermal package (`th_delphi`:
///    R_jc = 1.2 K/W top convection, R_jb = 3.2 K/W downward through a 12-via copper thermal array
///    into a 4-layer PCB copper pour cooled by convection h = 15 W/(m^2*K) and radiation eps = 0.85).
///    The path resistances are the real ones (R_jb + R_vias = 3.2 + 16.0 K/W to the board, R_amb =
///    1 / (0.18 + 0.061 W/K) = 4.15 K/W from the board to ambient); the heat capacities are
///    time-compressed so that the thermal transient fits the 0.2 ms window: C_pcb = 2e-5 J/K
///    (tau = 83 us instead of 18 J/K and 75 s) and C_die = 6.2e-7 J/K (tau = 12 us instead of 0.2 J/K and
///    4 s), which keeps the die about 2.4 switching periods slow so it still averages the 5 us loss pulses.
/// 4. `ctl_life_bondwire` (LESIT) and `ctl_life_solder` (SAC305 Norris-Landzberg) evaluate
///    junction and board thermal-cycling life from the coupled electro-thermal transient (the run is one
///    time-compressed power cycle: junction swing 43 K, board swing 6.6 K).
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
        "PCB buck converter - switching hot loop and thermal-via board cooling",
        &format!(
            "Coupled power-electronics, PCB interconnect, JEDEC compact thermal, and reliability co-simulation \
for a 24 V -> 5 V, 5 A synchronous buck stage (f_sw = 200 kHz, D = 0.215, L = 22 uH, C_out = 100 uF, \
R_load = 1.0 Ohm). PCB hot-loop trace parasitics are derived directly from 4-layer FR-4 geometry \
(2.0 mm 2 oz Cu microstrip 0.20 mm over GND: Z_0 = {:.1} Ohm, Grover loop L = {:.2} nH split into a \
2-stage LC trace) in series with a stitching-via pi-model (0.30 mm drill, L_via = {:.2} nH, C_via = {:.2} pF, \
R_via = {:.1} mOhm). High-side MOSFET and freewheeling Schottky losses feed into a JEDEC 2-Resistor \
compact thermal package (th_delphi: R_jc = 1.2 K/W to top convection, R_jb = 3.2 K/W downward through \
a 12-via copper thermal-via array R_vias = {:.2} K/W into a 4-layer copper pour cooled by natural \
convection h = 15 W/(m^2*K) and radiation eps = 0.85 to 25 C). The thermal resistances are the real \
ones, but the heat capacities are time-compressed to fit the 0.2 ms electrical window: C_pcb = 2e-5 J/K \
(thermal time constant 2e-5 J/K * 4.15 K/W = 83 us; a real 18 J/K board needs about 75 s) and the die node \
plus package (0.05 + 0.15 J/K in the physical model) is 1.5e-7 + 4.7e-7 J/K (time constant 6.2e-7 J/K * \
19.2 K/W = 12 us, about 2.4 switching periods so the die still averages the 5 us loss pulses). The run is thus \
one time-compressed power cycle: junction +41 K to 339 K at 0.2 ms, board +6.6 K to 304.8 K (on its way to \
T_amb + P * 4.15 K/W with the mean device loss P of about 2 W), and the bond-wire (LESIT) and SAC305 solder \
(Norris-Landzberg) monitors count a 43 K junction swing and a 6.6 K board swing, a damage of about 6e-8 and \
6e-9 per such cycle (their per-hour and per-year damage rates assume this 0.2 ms window repeats back to \
back and are not meaningful for a compressed run). Analytic checks: V_out ~ 5.0 V, \
Delta_I_L = (24 - 5)*0.208/(22 uH * 200 kHz) = 0.90 A, the heat paths R_jb + R_vias = 19.2 K/W against \
R_jc top convection 190 K/W (about 90 % of the loss goes through the board), and the board settles \
to a temperature rise of P * R_amb.",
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
            ("duty", f(FnSpec::Const { v: 0.215 })),
        ],
    );
    let d_ls = b.add(
        "el_diode",
        "D_Sync",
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

    // ------------------------------------------------------------------ Lane 3: Power-cycling reliability monitors
    b.add(
        "ctl_life_bondwire",
        "BondWireLife",
        440.0,
        680.0,
        &[
            ("meas", txt("MOSFET_Pkg | temperature")),
            ("model", ch(omp_core::life::monitor::WIRE_MODELS[0])),
            ("a", n(3.025e5)),
            ("alpha", n(-5.039)),
            ("ea_ev", n(0.6172852)),
            ("gate", n(0.1)),
        ],
    );
    b.add(
        "ctl_life_solder",
        "SolderLife",
        860.0,
        680.0,
        &[
            ("meas", txt("PCB_CuPlane | temperature")),
            ("preset", ch("SAC305 (Pan et al.)")),
            ("n_ref", n(3000.0)),
            ("dt_ref", n(165.0)),
            ("f_ref", n(24.0)),
            ("tmax_ref", n(398.15)),
            ("gate", n(0.1)),
            ("cycles_per_day", n(24.0)),
        ],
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

    b.note(80.0, 10.0, "Top: 24V->5V Buck + L0 Hot-Loop Trace & Stitching Via | Middle: JEDEC 2R Package & Thermal-Via Array | Bottom: Life Monitors");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 2.0e-4;
    s.dt = 1.0e-6;
    s.out_dt = 1.0e-6;
    s.circuit.sw_points = 25.0;
    s.gravity = [0.0; 3];
    b.p
}
