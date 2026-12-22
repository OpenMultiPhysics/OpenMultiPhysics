use crate::prelude::*;

/// Steam Rankine cycle with a superheated boiler and a condenser at 10 kPa, checked against the hand calculation
/// (Static study).
pub fn build() -> Project {
    let mut b = B::new(
        "Steam Rankine cycle - superheated boiler, wet-expansion warning, hand-calculated efficiency",
        "Simple steam power cycle with water (IAPWS-95 equation of state): a feed pump (41.2 cm³ per revolution at 1500 rpm, ṁ ≈ 1 kg/s, η_is = 0.8) feeds a boiler whose wall is held at 500 °C (UA = 200 kW/K, so the steam leaves at the wall temperature), the turbine (Stodola design point 1 kg/s, 80 bar, 773.15 K, 0.1 bar; η_is = 0.85) swallows the flow at the high pressure of its cone law, and a condenser with a 44.85 °C wall (UA = 5 MW/K, 1 K subcooling) fixes the low pressure at ≈ 10 kPa (saturation 45.8 °C). Hand calculation with steam tables (8 MPa, 500 °C: h₁ = 3399 kJ/kg, s₁ = 6.727 kJ/(kg·K); 10 kPa: h_f = 191.8, h_fg = 2392.8 kJ/kg, s_f = 0.6493, s_fg = 7.5009 kJ/(kg·K), v_f = 0.00101 m³/kg): x₂s = (6.727 − 0.6493)/7.5009 = 0.810, h₂s = 2131 kJ/kg, w_t = 0.85·(3399 − 2131) = 1078 kJ/kg, h₂ = 2321 kJ/kg with quality x₂ = 0.890; pump w_p = v_f·Δp/η = 0.00101·7990 kPa/0.8 = 10.1 kJ/kg; q_in = h₁ − (h₃ + w_p) = 3399 − 198 = 3202 kJ/kg; η = (w_t − w_p)/q_in = 0.334 (0.394 for the ideal cycle), back-work ratio 0.9 %, net power 1.07 MW, Carnot efficiency between the wall temperatures 59 %. The outlet quality 0.89 is below the 0.9 limit of the turbine, so the run logs the wet-expansion warning (droplet erosion of the last stages) that steam plants avoid by superheating higher or reheating. Read the pump's thermal efficiency, net power and back-work ratio, the turbine's outlet quality and power, the boiler's outlet superheat and the p–h and T–s diagrams in the Curves tab.",
    );
    let pump = b.add(
        "ref_pump",
        "FeedPump",
        150.0,
        380.0,
        &[
            ("fluid", ch("R-718 (IAPWS-95)")),
            ("perf", ch("Displacement (positive-displacement pump)")),
            ("disp", n(41.2)),
            ("eta_v", n(0.98)),
            ("eta_is", n(0.8)),
            ("closure", ch("Condenser subcooling")),
            ("subcool", n(1.0)),
            ("drive", ch("Speed over time")),
            ("rpm", f(FnSpec::Const { v: 1500.0 })),
        ],
    );
    let boiler = b.add(
        "ref_evaporator",
        "Boiler",
        150.0,
        100.0,
        &[
            ("ua", n(2e5)),
            ("ua1", n(1.0)),
            ("nseg", i(40)),
            ("vol", n(20.0)),
            ("secondary", ch("Wall at the heat interface temperature")),
            ("T_in", f(FnSpec::Const { v: 773.15 })),
        ],
    );
    let turbine = b.add(
        "ref_turbine",
        "Turbine",
        750.0,
        100.0,
        &[
            ("mdot_d", n(1.0)),
            ("p_in_d", n(80.0)),
            ("t_in_d", n(773.15)),
            ("p_out_d", n(0.1)),
            ("eta_is", n(0.85)),
            ("rpm_d", n(3000.0)),
            ("x_wet", n(0.9)),
            ("drive", ch("Speed over time")),
            ("rpm", f(FnSpec::Const { v: 3000.0 })),
        ],
    );
    let cond = b.add(
        "ref_condenser",
        "Condenser",
        750.0,
        380.0,
        &[
            ("ua", n(5e6)),
            ("ua1", n(1.0)),
            ("nseg", i(40)),
            ("vol", n(50.0)),
            ("secondary", ch("Wall at the heat interface temperature")),
            ("T_in", f(FnSpec::Const { v: 318.0 })),
        ],
    );
    b.con(pump, "out", boiler, "in");
    b.con(boiler, "out", turbine, "in");
    b.con(turbine, "out", cond, "in");
    b.con(cond, "out", pump, "in");
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}
