use crate::prelude::*;
use omp_core::delphi_dc::{dc_crac_macro, dc_rack_airflow_m3s, dc_rack_macro, DcCracSpec, DcRackSpec, DELPHI_MODES};
use omp_core::materials::{find_builtin_material, MaterialState};
use omp_core::subassembly as sub;

/// Electronics compact thermal modeling (`th_delphi`: JEDEC JESD51-14 2-Resistor and 7-port
/// JEDEC JEP126 DELPHI star+shunt networks), project-level E1 packaging materials
/// (`pcb_cu_ed`, `tim_silicone_5w`, `fr4_tg170`), and a closed-loop data-center cooling macro
/// system (`dc_crac_macro` + `dc_rack_macro`).
///
/// Analytic steady-state checks:
/// 1. JEDEC 2-Resistor package (`SoC_2R`: $P = 15\text{ W}$, $R_{jc} = 0.8\text{ K/W}$,
///    $R_{jb} = 2.4\text{ K/W}$, $T_c = 320\text{ K}$, $T_b = 330\text{ K}$):
///    $$T_J = \frac{P + T_c / R_{jc} + T_b / R_{jb}}{1/R_{jc} + 1/R_{jb}} = 331.50\text{ K},
///      \quad Q_{\text{case}} = 14.375\text{ W}, \quad Q_{\text{board}} = 0.625\text{ W}.$$
/// 2. 7-port DELPHI package (`BGA_DELPHI`: $P = 25\text{ W}$, star + 5 lateral shunts) coupled
///    through E1 material paths — silicone TIM pad (`tim_silicone_5w`, $k = 5.0\text{ W/(m·K)}$,
///    $R = 0.25\text{ K/W}$) to a 305 K cold plate, copper PCB via (`pcb_cu_ed`, $k = 385\text{ W/(m·K)}$,
///    $R = 0.2078\text{ K/W}$) and FR-4 laminate (`fr4_tg170`, $k = 0.55\text{ W/(m·K)}$,
///    $R = 7.273\text{ K/W}$) to a 320 K board sink, with adiabatic `top_outer`, `sides`, `leads`:
///    $$T_J = 339.86\text{ K}, \quad Q_{\text{ColdPlate}} = 18.30\text{ W},
///      \quad Q_{\text{PCB}} = 6.70\text{ W} \quad (\sum Q = 25.00\text{ W}).$$
/// 3. Hybrid data-center rack + CRAC closed air loop ($P_{\text{IT}} = 20\text{ kW}$,
///    $\alpha_{\text{liq}} = 50\% \implies Q_{\text{air}} = Q_{\text{liq}} = 10\text{ kW}$,
///    $\Delta T_{\text{rack}} = 15\text{ K} \implies C_a = 666.67\text{ W/K}$,
///    CRAC $\varepsilon = 0.75$, $G_{\text{coil}} = 2000\text{ W/K}$, $T_{\text{chw}} = 288.15\text{ K}$,
///    $P_{\text{fan}} = 1\text{ kW}$, $\text{COP}_{\text{chiller}} = 4.0$):
///    $$Q_{\text{coil}} = 11.0\text{ kW}, \quad T_{\text{sup}} = 293.65\text{ K},
///      \quad T_{\text{ret}} = 308.65\text{ K}, \quad \Delta T_{\text{rack}} = 15.00\text{ K},
///      \quad T_{\text{server}} = 328.65\text{ K}, \quad T_{\text{cp}} = 313.15\text{ K},
///      \quad \text{PUE} = 1.1875.$$
pub fn build() -> Project {
    let mut b = B::new(
        "Electronics DELPHI packages and data-center cooling loop",
        "How hot do the chips run, and how much cooling power does the room need for them? The plots show the junction temperatures \
and their heat paths, the air temperatures of a rack loop and its PUE. Three independent systems share the map: a two-resistor \
package, a seven-port DELPHI package on a board, and a data-center loop built from subassemblies (CRAC unit and a half \
liquid-cooled rack). Materials pcb_cu_ed, tim_silicone_5w and fr4_tg170 are stored in the project library. Analytic \
steady-state checks: \
(1) JEDEC JESD51-14 2-Resistor package SoC_2R (P = 15 W, R_jc = 0.8 K/W, R_jb = 2.4 K/W, \
T_c = 320 K, T_b = 330 K): T_J = (P + T_c/R_jc + T_b/R_jb)/(1/R_jc + 1/R_jb) = 331.50 K, \
Q_case = 14.375 W, Q_board = 0.625 W. \
(2) 7-port DELPHI star+shunt package BGA_DELPHI (P = 25 W) cooled via a 0.5 mm silicone TIM pad \
(k = 5.0 W/(m*K)) to a 305 K cold plate plus copper thermal vias (k = 385 W/(m*K)) and FR-4 \
laminate (k = 0.55 W/(m*K)) to a 320 K board sink: T_J = 339.86 K, Q_ColdPlate = 18.30 W, \
Q_PCB = 6.70 W (sum = 25.00 W). \
(3) Data-center loop (P_IT = 20 kW, 50% direct-to-chip liquid, 50% air, CRAC coil eps = 0.75, \
T_chw = 288.15 K, P_fan = 1 kW, chiller COP = 4.0): Q_coil = 11.0 kW, CRAC supply air T_sup = 293.65 K (20.5 C), \
rack air rise dT = 15.00 K (return 308.65 K), server chassis 328.65 K (55.5 C), liquid cold plate 313.15 K, \
facility PUE = 1.1875. That PUE counts the CRAC fan and the chiller of the air side only: pumps, UPS losses and the heat \
rejection of the liquid loop are left out.",
    );

    // Register E1 unified electronics packaging materials on the project and resolve k_th at 20 C.
    let mat_state = MaterialState::default();
    let mut k_tim = 5.0;
    let mut k_cu = 385.0;
    let mut k_fr4 = 0.55;
    for id in ["pcb_cu_ed", "tim_silicone_5w", "fr4_tg170"] {
        if let Some(m) = find_builtin_material(id) {
            let props = m.resolve(&mat_state, &[]);
            match id {
                "tim_silicone_5w" => k_tim = props.k_th,
                "pcb_cu_ed" => k_cu = props.k_th,
                "fr4_tg170" => k_fr4 = props.k_th,
                _ => {}
            }
            b.p.materials.push(m);
        }
    }

    // ------------------------------------------------------------------ 1. JEDEC 2-Resistor package
    let soc_2r = b.add(
        "th_delphi",
        "SoC_2R",
        160.0,
        140.0,
        &[
            ("mode", ch(DELPHI_MODES[0])),
            ("p_diss", f(FnSpec::Const { v: 15.0 })),
            ("c_j", n(0.5)),
            ("T0", n(300.0)),
            ("r_jc", n(0.8)),
            ("r_jb", n(2.4)),
        ],
    );
    let case_sink = b.add(
        "th_temperature",
        "CaseSink",
        400.0,
        80.0,
        &[("T", f(FnSpec::Const { v: 320.0 }))],
    );
    let board_sink = b.add(
        "th_temperature",
        "BoardSink",
        400.0,
        200.0,
        &[("T", f(FnSpec::Const { v: 330.0 }))],
    );
    b.con(soc_2r, "case", case_sink, "node");
    b.con(soc_2r, "board", board_sink, "node");

    // ------------------------------------------------------------------ 2. 7-port DELPHI + E1 materials
    let bga = b.add(
        "th_delphi",
        "BGA_DELPHI",
        160.0,
        390.0,
        &[
            ("mode", ch(DELPHI_MODES[1])),
            ("p_diss", f(FnSpec::Const { v: 25.0 })),
            ("c_j", n(0.5)),
            ("T0", n(300.0)),
            ("r_j_ti", n(2.0)),
            ("r_j_to", n(6.0)),
            ("r_j_bi", n(4.0)),
            ("r_j_bo", n(8.0)),
            ("r_j_s", n(12.0)),
            ("r_j_l", n(10.0)),
            ("r_ti_to", n(5.0)),
            ("r_bi_bo", n(7.0)),
            ("r_to_s", n(9.0)),
            ("r_bo_l", n(11.0)),
            ("r_s_l", n(15.0)),
        ],
    );
    // 20x20 mm x 0.5 mm silicone TIM pad (R = 0.25 K/W)
    let tim_pad = b.add(
        "th_conduction",
        "TIM_Pad",
        360.0,
        310.0,
        &[
            ("mode", ch("Geometry (k·A / L)")),
            ("k", n(k_tim)),
            ("area", n(4.0e-4)),
            ("length", n(5.0e-4)),
        ],
    );
    // Copper thermal via array through 1.6 mm PCB (A = 20 mm^2, R = 0.2078 K/W)
    let pcb_via = b.add(
        "th_conduction",
        "PCB_CuVia",
        360.0,
        400.0,
        &[
            ("mode", ch("Geometry (k·A / L)")),
            ("k", n(k_cu)),
            ("area", n(2.0e-5)),
            ("length", n(1.6e-3)),
        ],
    );
    // FR-4 laminate footprint under outer BGA balls (20x20 mm x 1.6 mm, R = 7.273 K/W)
    let pcb_fr4 = b.add(
        "th_conduction",
        "PCB_FR4",
        360.0,
        490.0,
        &[
            ("mode", ch("Geometry (k·A / L)")),
            ("k", n(k_fr4)),
            ("area", n(4.0e-4)),
            ("length", n(1.6e-3)),
        ],
    );
    let cold_plate = b.add(
        "th_temperature",
        "ColdPlate",
        560.0,
        310.0,
        &[("T", f(FnSpec::Const { v: 305.0 }))],
    );
    let pcb_sink = b.add(
        "th_temperature",
        "PCB_Sink",
        560.0,
        445.0,
        &[("T", f(FnSpec::Const { v: 320.0 }))],
    );
    b.con(bga, "top_inner", tim_pad, "a");
    b.con(tim_pad, "b", cold_plate, "node");
    b.con(bga, "bot_inner", pcb_via, "a");
    b.con(pcb_via, "b", pcb_sink, "node");
    b.con(bga, "bot_outer", pcb_fr4, "a");
    b.con(pcb_fr4, "b", pcb_sink, "node");

    // ------------------------------------------------------------------ 3. Data-center CRAC + Rack loop
    let p_it = 20_000.0;
    let alpha_liq = 0.50;
    let t_chw = 288.15;
    let t_liq = 303.15;

    let rack_spec = DcRackSpec {
        name: "DC_Rack".into(),
        p_it: FnSpec::Const { v: p_it },
        p_it_design: p_it,
        airflow_m3s: None,
        delta_t_design: 15.0,
        alpha_liq,
        c_rack: 2.0e4,
        r_server_air: 0.002,
        r_cold_plate: 0.001,
        ..DcRackSpec::default()
    };
    let vdot = dc_rack_airflow_m3s(&rack_spec);

    let crac_spec = DcCracSpec {
        name: "DC_CRAC".into(),
        t_sup_set: 293.65,
        t_chw,
        coil_eff: 0.75,
        airflow_m3s: vdot,
        p_fan: 1000.0,
        cop_chiller: 4.0,
        use_fixed_setpoint: false,
        ..DcCracSpec::default()
    };

    let crac_sub = dc_crac_macro(&crac_spec);
    let mut rack_sub = dc_rack_macro(&rack_spec);
    // Slave the rack airflow section to the CRAC supply fan so the closed air loop shares one pump leader.
    if let Some(af) = rack_sub.components.iter_mut().find(|c| c.name == "rack_airflow") {
        af.params.insert("same_as".into(), txt("CRAC/crac_fan_flow"));
    }
    b.p.subs.push(crac_sub);
    b.p.subs.push(rack_sub);

    let crac = sub::add_instance(&mut b.p, "DC_CRAC", [160.0, 650.0], Some("CRAC"))
        .expect("place CRAC subassembly");
    let rack = sub::add_instance(&mut b.p, "DC_Rack", [460.0, 650.0], Some("Rack"))
        .expect("place Rack subassembly");

    let chw = b.add(
        "th_temperature",
        "CHW_Supply",
        160.0,
        800.0,
        &[("T", f(FnSpec::Const { v: t_chw }))],
    );
    let cdu = b.add(
        "th_temperature",
        "CDU_Manifold",
        460.0,
        800.0,
        &[("T", f(FnSpec::Const { v: t_liq }))],
    );

    b.con(crac, "air_supply", rack, "air_in");
    b.con(rack, "air_out", crac, "air_return");
    b.con(crac, "chw", chw, "node");
    b.con(rack, "liquid", cdu, "node");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, 0.0, 0.0];
    s.t_end = 400.0;
    s.dt = 0.5;
    s.out_dt = 2.0;
    b.p
}
