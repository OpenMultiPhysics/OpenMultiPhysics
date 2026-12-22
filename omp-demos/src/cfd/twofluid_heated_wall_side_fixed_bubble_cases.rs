use crate::prelude::*;

/// Heated side walls of a water column with the Eulerian two-fluid model and wall boiling (`fvm_twofluid_2d`, 'Heated side walls' None / Left / Right / Both,
/// bubble diameter 'Fixed (dispersed-phase diameter)'): the sensible heat of the liquid and the energy balance of the column.
///
/// Column 0.1 m wide, 1 m high, 0.1 m deep, water at j_c = 0.1 m/s (Q = 1e-3 m3/s) entering 10 K below saturation. Heat flux q'' on one wall adds q'' H depth = 200 W per
/// 2 kW/m2; in steady state the liquid carries it out: T_out - T_in = P / (rho_c c_p Q) = 200 / (998 x 4216 x 1e-3) = 0.0475 K per heated wall.
pub fn build() -> Project {
    let mut b = B::new(
        "Heated side walls of a water column - None, Left, Right, Both walls and a boiling wall with fixed bubble diameter (two-fluid model, cases)",
        "Water (rho_c = 998 kg/m3, c_p = 4216 J/(kg K), k = 0.68 W/(m K), j_c = 0.1 m/s through the 0.1 m wide, 1 m high, 0.1 m deep column, entering at 363.15 K, 10 K below saturation) with the two-fluid model and RPI wall boiling; the dispersed phase is the vapour (rho_d = 0.6 kg/m3) with a \
fixed bubble diameter of 1 mm ('Bubble diameter: Fixed'). Five cases choose the heated side wall [ht] (None, Left, Right, Both) and the wall heat flux [q]. Analytic check (steady state): the heat flux q'' on one wall delivers P = q'' H depth to the liquid, which carries it out at a mass flow rho_c Q: \
P = 200 W per 2 kW/m2 per wall (metric 'wall heat': 0, 200, 200, 400 W) and T_out - T_in = P / (rho_c c_p Q) = 0.0475 K per wall (Q = 1e-3 m3/s): the outlet liquid temperature is 363.1500, 363.1975, 363.1975 and 363.2451 K in the first four cases (run: 363.1500, 363.1975, 363.1975, 363.2451). \
The wall is hotter than the bulk by q''/h_c with the Dittus-Boelter coefficient h_c = 0.023 Re^0.8 Pr^0.4 k/D_h = 447 W/(m2 K) (Re = 20 000 for D_h = 2 W, Pr = 6.2): q''/h_c = 4.47 K, so the hottest wall cell is at about 367.7 K; the run gives 367.81 K (+3 %, the first wall cell of the mesh is not at the bulk temperature). \
The unheated wall does not matter: Left and Right give the same result, and Both is twice Left. The model check (which looks at the first case) warns that boiling is on without a heated wall: that is the unheated reference case, where only bulk condensation could act and the column stays at the inlet temperature. The fifth case heats the left wall at 10 kW/m2: the wall (374.50 K) exceeds saturation (373.12 K), the wall boils and a small vapour fraction (hold-up 7e-6) leaves with the liquid; the energy balance closes: the wall heat (1000 W) is the sum of the liquid and vapour enthalpy outflow \
(999.98 W + 0.02 W, residual 6e-9 W). Each case runs in about 1 s. The CFD Gas Inlet mass flow 0.998 kg/s (rho_c j_c A) sets j_c = 0.1 m/s and its temperature 363.15 K the liquid inlet temperature.",
    );
    let inlet = b.add("cfd_inlet", "WaterInlet", 100.0, 160.0, &[("flow", f(FnSpec::Const { v: 0.998 })), ("T", f(FnSpec::Const { v: 363.15 }))]);
    let dom = b.add(
        "cfd_domain",
        "ColumnDomain",
        280.0,
        160.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("depth", n(0.1)),
            ("fluid", ch("Custom")),
            ("rho", n(998.0)),
            ("nu", n(1.0e-3 / 998.0)),
            ("k", n(0.68)),
            ("cp", n(4216.0)),
            ("T0", n(363.15)),
            ("thermal", Value::Bool(true)),
            ("u_inf", f(FnSpec::Const { v: 0.1 })),
            ("dir", v3(0.0, 1.0, 0.0)),
        ],
    );
    b.set_geom(dom, rect_asset("ColumnDomain", [0.05, 0.5], [0.1, 1.0], 0.0));
    b.con(inlet, "domain", dom, "objects");
    let heater = b.add("th_heat_source", "WallHeater", 500.0, 310.0, &[("P", f(FnSpec::Const { v: 200.0 }))]);
    let tf = b.add(
        "fvm_twofluid_2d",
        "Heated column",
        500.0,
        160.0,
        &[
            ("shape", ch("Bubble column")),
            ("width", n(0.1)),
            ("height", n(1.0)),
            ("nx", i(4)),
            ("ny", i(40)),
            ("depth", n(0.1)),
            ("rho_c", n(998.0)),
            ("mu_c", n(1.0e-3)),
            ("rho_d", n(0.6)),
            ("mu_d", n(1.8e-5)),
            ("d_b", n(1.0e-3)),
            ("drag", ch("Schiller-Naumann")),
            ("gravity", v3(0.0, -9.81, 0.0)),
            ("j_c", n(0.1)),
            ("j_d", n(1.0e-8)),
            ("alpha_in", n(1.0e-6)),
            ("side", ch("Free slip")),
            ("p_out", n(0.0)),
            ("boiling", Value::Bool(true)),
            ("heated", Value::Param("ht".into())),
            ("bubble", ch("Fixed (dispersed-phase diameter)")),
            ("t_sat", n(373.12)),
            ("h_lv", n(2.257e6)),
            ("cp_l", n(4216.0)),
            ("k_l", n(0.68)),
            ("t_in", n(363.15)),
            ("q_wall", Value::Param("q".into())),
        ],
    );
    b.con(tf, "fluid", dom, "objects");
    b.con(tf, "thermal", heater, "node");
    b.note(280.0, 50.0, "Each heated wall: 200 W per 2 kW/m2; T_out - T_in = 0.0475 K per wall. 10 kW/m2 on the left wall boils.");
    b.p.cases.cases = vec![
        Case { name: "Unheated".into(), active: true },
        Case { name: "Left wall 2 kW/m2".into(), active: true },
        Case { name: "Right wall 2 kW/m2".into(), active: true },
        Case { name: "Both walls 2 kW/m2".into(), active: true },
        Case { name: "Left wall 10 kW/m2 (boiling)".into(), active: true },
    ];
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "ht".into(),
        description: "heated side wall".into(),
        options: vec!["None".into(), "Left".into(), "Right".into(), "Both".into()],
        values: vec!["None".into(), "Left".into(), "Right".into(), "Both".into(), "Left".into()],
    }];
    b.p.cases.params = vec![CaseParam { name: "q".into(), unit: "W/m^2".into(), description: "wall heat flux".into(), values: vec![2000.0, 2000.0, 2000.0, 2000.0, 10000.0] }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 300.0;
    s.dt = 0.05;
    s.out_dt = 50.0;
    s.gravity = [0.0, 0.0, 0.0];
    b.p
}
