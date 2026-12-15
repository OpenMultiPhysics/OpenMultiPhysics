#![allow(unused_imports)]
use super::*;
use omp_core::model::{Project, StudyKind, Value};

/// Subcooled flow boiling in a heated vertical tube (Bartolomei et al. 1982, run at 4.5 MPa,
/// G = 900 kg/(m²·s), q = 570 kW/m², inlet subcooling 58.2 K) with the area-averaged two-fluid model,
/// RPI wall boiling, liquid energy equation and Ranz–Marshall bulk condensation (`fvm_twofluid_2d`).
///
/// Water and steam at 4.5 MPa (IAPWS-IF97): T_sat = 530.59 K, ρ_l = 788 kg/m³, ρ_v = 22.7 kg/m³,
/// h_lv = 1.676 MJ/kg, k_l = 0.61 W/(m·K), μ_l = 1.0·10⁻⁴ Pa·s; c_p = (1121 − 850) kJ/kg / 58.21 K
/// = 4656 J/(kg·K) (mean over the subcooling, so the energy balance closes on the enthalpy rise).
/// Energy balance: the liquid reaches saturation at z_eq = G D c_p ΔT_sub / (4 q) = 1.647 m and the
/// outlet equilibrium quality is x_eq = (q π D L / ṁ − c_p ΔT_sub) / h_lv = 0.0346.
/// Prototype of the scheme (100 cells): void fraction against the 13 measured points (Fu & Anglart
/// 2017, Table 1) max deviation 0.118, RMS 0.076; Fu & Anglart's own 2D RPI CFD 0.126 / 0.069.
pub fn build() -> Project {
    let t_sat = 530.59;
    let t_in = 273.15 + 199.24;
    let cp_l = (1121.0e3 - 850.0e3) / (t_sat - t_in);
    let mut b = B::new(
        "Subcooled flow boiling in a heated tube - two-fluid RPI model versus Bartolomei et al. (1982)",
        "Vertical tube of 15.4 mm bore and 2 m heated length with water at 4.5 MPa entering at G = 900 kg/(m^2 s) and 58.2 K \
subcooling, heated with 570 kW/m^2 (the Bartolomei et al. 1982 subcooled boiling experiment, Thermal Engineering 29(3):132). \
Area-averaged two-fluid model (Two-phase flow 2D, heated tube, 100 cells along the axis) with the liquid energy equation, RPI wall \
boiling (Kurul-Podowski partition: evaporation, quenching and single-phase convection with Dittus-Boelter h_c = 10.6 kW/(m^2 K)), \
bubble diameter from the local subcooling and Ranz-Marshall condensation of the bubbles in the subcooled core. Checks: the energy \
balance puts saturation of the mean liquid at 1.647 m (metric 'length to saturation (energy balance)') and the outlet equilibrium \
quality at 0.035 (metric 'thermodynamic equilibrium quality at the outlet'); vapour already appears upstream of that point because \
the wall layer boils while the core is subcooled. The curve 'dispersed volume fraction along y' follows the measured void (0.007 \
at 0.98 m, 0.10 at 1.35 m, 0.27 at 1.63 m, 0.41 at 1.93 m) within about 0.12 (RMS about 0.08, comparable with published 2D RPI \
CFD of the same case): the model delays the onset (significant void at about 1.3 m instead of 1.0 m) and overshoots near the \
outlet (about 0.46 at 1.93 m). The wall superheat at the outlet is 6 to 10 K. The energy audit (wall heat = enthalpy outflow + \
storage) closes to better than 1e-8 of the wall heat (metric 'energy balance residual max'). Switch 'condensation' off to see the void generated near the onset of boiling grow \
without bound in the subcooled core (about 0.14 already at 0.98 m).",
    );
    let tube_dom = b.add(
        "cfd_domain",
        "BoilingChannel",
        120.0,
        180.0,
        &[
            ("dim", ch("3D")),
            ("fluid", ch("Custom")),
            ("rho", n(788.0)),
            ("nu", n(1.0e-4 / 788.0)),
        ],
    );
    b.set_geom(
        tube_dom,
        cyl_asset("HeatedTubeBore", [0.0, 0.0, 0.0], [0.0, 2.0, 0.0], 0.0077),
    );

    // Wall heat flux (570 kW/m^2 * pi * 0.0154 m * 2.0 m = 55.154 kW) and subcooled inlet temperature (472.39 K)
    let wall_q = b.add(
        "th_heat_source",
        "WallHeatFlux",
        280.0,
        320.0,
        &[("P", fc(570.0e3 * std::f64::consts::PI * 0.0154 * 2.0))],
    );
    let inlet_t = b.add(
        "th_temperature",
        "SubcooledInlet",
        460.0,
        320.0,
        &[("T", fc(t_in))],
    );

    let tf = b.add(
        "fvm_twofluid_2d",
        "Heated tube",
        370.0,
        180.0,
        &[
            ("shape", ch("Heated tube (area-averaged)")),
            ("tube_d", n(0.0154)),
            ("tube_l", n(2.0)),
            ("n_axial", i(100)),
            ("rho_c", n(788.0)),
            ("mu_c", n(1.0e-4)),
            ("rho_d", n(22.7)),
            ("mu_d", n(1.8e-5)),
            ("drag", ch("Schiller-Naumann")),
            ("gravity", v3(0.0, -9.81, 0.0)),
            ("g_mass", n(900.0)),
            ("p_out", n(0.0)),
            ("boiling", Value::Bool(true)),
            ("t_sat", n(t_sat)),
            ("h_lv", n(1.676e6)),
            ("cp_l", n(cp_l)),
            ("k_l", n(0.61)),
            ("t_in", n(t_in)),
            ("q_wall", n(570.0e3)),
            ("h_c", n(0.0)),
            ("bubble", ch("From the subcooling (Kurul-Podowski)")),
            ("d_min", n(1.5e-4)),
            ("d_max", n(1.0e-3)),
            ("condensation", Value::Bool(true)),
        ],
    );
    if let Some(c) = b.p.comp_mut(tf) {
        c.size = Some([140.0, 78.0]);
    }
    b.con(tube_dom, "objects", tf, "fluid");
    b.con(wall_q, "node", tf, "thermal");
    b.con(inlet_t, "node", tf, "thermal");
    b.note(60.0, 35.0, "Bartolomei 1982 (4.5 MPa, G = 900, q = 570 kW/m^2): BoilingChannel + WallHeatFlux + SubcooledInlet -> Heated tube.");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 6.0;
    s.dt = 0.004;
    s.out_dt = 0.05;
    s.gravity = [0.0, 0.0, 0.0];
    b.p
}
