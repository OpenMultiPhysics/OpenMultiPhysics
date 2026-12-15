#![allow(unused_imports)]
use super::*;
use omp_core::cfd::defs::{EROSION_MODES, EVAP_MODES, PARTICLE_MODES, PARTICLE_REGIONS};
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// A 50 um water droplet evaporating in still dry air at 450 K, with the droplet held at 300 K ('Isothermal droplet (d^2-law)') or with a
/// lumped droplet temperature that relaxes to the wet-bulb temperature ('Lumped droplet temperature (wet bulb)'), started at 300 K and at 360 K.
///
/// Quasi-steady Spalding evaporation of a sphere in quiescent gas (Sh = Nu = 2; Spalding 1953; Sirignano, Fluid Dynamics and Transport of Droplets
/// and Sprays, Cambridge, 1999, ch. 2; Kuo, Principles of Combustion, 2nd ed., sec. 9.4): d(d^2)/dt = -K, K = 8 rho_g D_v ln(1 + B_M)/rho_l,
/// B_M = (Y_s - Y_inf)/(1 - Y_s), and the lumped heat balance m c_l dT/dt = 2 pi d k_g (T_g - T) - m_dot L_v, whose steady state (the wet-bulb
/// temperature) satisfies k_g (T_g - T_wb) = rho_g D_v L_v ln(1 + B_M(T_wb)).
pub fn build() -> Project {
    let mut b = B::new(
        "Water droplet in hot dry air - lumped droplet temperature relaxes to the wet-bulb temperature (d²-law, 3D CFD, cases)",
        "One water droplet (d₀ = 50 µm, ρ_l = 997 kg/m³, c_l = 4182 J/(kg·K), L_v = 2.26 MJ/kg, D_v = 2.5×10⁻⁵ m²/s, Clausius–Clapeyron vapor pressure with T_boil = 373.15 K) sits in still, dry air (y_inf = 0) at T_g = 450 K and 1 atm in a 0.2 m cube (ρ_g = 0.783 kg/m³, k_g = 0.0373 W/(m·K); ν = 1×10⁻³ m²/s keeps the 16³ lattice stable and enters only the drag; \
the gas has no temperature field, so it stays at T₀ = 450 K). The droplet is a one-way parcel (mode 'Droplets', no feedback on the lattice). Case parameters [evap] and [Td]: (1) 'Isothermal droplet (d²-law)' at 300 K, (2) 'Lumped droplet temperature (wet bulb)' starting at 300 K, (3) the lumped droplet starting at 360 K (hotter than the wet-bulb temperature). \
Analytic check (quasi-steady Spalding evaporation, Sh = Nu = 2; Sirignano 1999, ch. 2): in the lumped model the droplet heats or cools to the wet-bulb temperature T_wb, the root of k_g·(T_g − T) = ρ_g·D_v·L_v·ln(1 + B_M(T)) with the Spalding number B_M = (Y_s − Y_inf)/(1 − Y_s): T_wb = 326.08 K (B_M = 0.110), where the evaporation constant is K = 8·ρ_g·D_v·ln(1 + B_M)/ρ_l = 1.641×10⁻⁸ m²/s, \
and the d² of the droplet falls linearly with slope −K afterwards; a droplet held at 300 K (B_M = 0.0264) has K = 4.10×10⁻⁹ m²/s, lifetime d₀²/K = 0.61 s. Integrating the lumped balance (heat-up time constant ρ_l·c_l·d²/(12·k_g) = 23 ms) gives the lifetime 0.156 s (start 300 K) and 0.147 s (start 360 K). \
Measured with the 2 ms exchange step: case 1 'mean d²' = 1.475×10⁻⁹ m² at 0.25 s, i.e. K = 4.099×10⁻⁹ m²/s (exact), 55 % of the mass gone at 0.25 s; case 2 'mean droplet temperature' 325.2 K at 10 ms, 326.1 K at 20 ms and 326.2 K from 50 ms on (+0.1 to +0.2 K above T_wb), d² = 1.747×10⁻⁹ m² at 50 ms and 9.22×10⁻¹⁰ m² at 0.1 s \
(1.745×10⁻⁹ and 9.24×10⁻¹⁰ from the ODE), the droplet is gone ('airborne parcels' 0) at 0.156 s; case 3 cools from 360 K to 326.1 K in 20 ms and is gone at 0.144 s. The wet-bulb temperature, 124 K below the gas temperature, makes the droplet live 4 times shorter than the 300 K isothermal droplet. \
The temperature channel of a droplet that has just evaporated (the last few per cent of its diameter) is not meaningful: read it before 'airborne parcels' drops to 0. Each case runs in about 0.3 s.",
    );
    let dom = b.add(
        "cfd_domain",
        "Hot chamber",
        360.0,
        260.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("cells", i(16)),
            ("fluid", ch("Custom")),
            ("rho", n(0.783)),
            ("nu", n(1.0e-3)),
            ("k", n(0.0373)),
            ("cp", n(1021.0)),
            ("beta", n(1.0 / 450.0)),
            ("T0", n(450.0)),
            ("gravity", no()),
            ("u_inf", fc(0.0)),
            ("init_flow", no()),
            ("bc_x", ch("No-slip walls")),
            ("bc_y", ch("No-slip walls")),
            ("bc_z", ch("No-slip walls")),
            ("u_ref", n(0.625)),
            ("u_lat", n(0.1)),
            ("precision", ch("FP32")),
            ("frame_px", i(64)),
            ("vol_cells", i(4096)),
        ],
    );
    b.set_geom(dom, box_asset("Hot chamber", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
    let drop = b.add(
        "cfd_particles",
        "Water droplet",
        120.0,
        260.0,
        &[
            ("mode", ch(PARTICLE_MODES[2])),
            ("count", i(1)),
            ("rho_p", n(997.0)),
            ("diameter", n(50e-6)),
            ("v0", v3(0.0, 0.0, 0.0)),
            ("region", ch(PARTICLE_REGIONS[1])),
            ("center", v3(0.0, 0.0, 0.0)),
            ("evaporation", Value::Param("evap".into())),
            ("t_drop", Value::Param("Td".into())),
            ("cp_l", n(4182.0)),
            ("h_lv", n(2.26e6)),
            ("m_vap", n(0.018015)),
            ("t_boil", n(373.15)),
            ("d_vap", n(2.5e-5)),
            ("y_inf", n(0.0)),
            ("p_gas", n(101325.0)),
            ("erosion", ch(EROSION_MODES[0])),
        ],
    );
    b.con(drop, "domain", dom, "objects");
    let combos = [(EVAP_MODES[1], 300.0, "Isothermal 300 K"), (EVAP_MODES[2], 300.0, "Lumped, start 300 K"), (EVAP_MODES[2], 360.0, "Lumped, start 360 K")];
    b.p.cases.cases = combos.iter().map(|c| Case { name: c.2.into(), active: true }).collect();
    b.p.cases.params = vec![CaseParam { name: "Td".into(), unit: "K".into(), description: "initial droplet temperature".into(), values: combos.iter().map(|c| c.1).collect() }];
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "evap".into(),
        description: "droplet evaporation model".into(),
        options: EVAP_MODES.iter().map(|s| s.to_string()).collect(),
        values: combos.iter().map(|c| c.0.to_string()).collect(),
    }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.25;
    s.dt = 0.002;
    s.out_dt = 0.002;
    b.p
}
