#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Integrator, Project, StudyKind, Value};

/// A heater warms an evaporator block that is connected through a heat pipe (conductance 5 W/K, capillary limit 30 W) to a 1D paraffin-like phase-change slab; three heater powers show proportional transport, the limit and the latent buffer.
pub fn build() -> Project {
    let mut b = B::new(
        "Heat pipe with capillary limit feeding a 1D PCM slab - thermal buffer for a pulsed load",
        "A heater of 15, 25 or 36 W (case parameter) warms a 200 J/K evaporator block, which is connected by a heat pipe (conductance 5 W/K above the start-up temperature 5 °C, maximum heat flow 30 W, 0.05 W/K when off) to the face of a 1D finite-volume PCM slab (50 cm², 10 mm thick in 20 layers, ρ = 800 kg/m³, k = 1 W/(m·K), cp = 2 kJ/(kg·K), melting at 42 °C over a 1 K mushy range, latent heat 165 kJ/kg, the far face adiabatic). 5400 s transient. Checks: (1) the heat pipe carries heat up to its capillary limit and no more: the heat pipe flow is the heater power for 15 W and 25 W (14.8 W after 5400 s for 15 W, the block still approaching its steady state; for 25 W up to 24.7 W while the slab melts and 20.0 W at the end of the run) and exactly 30.0 W for the 36 W case, whose evaporator block then heats at (36 - 30) W; (2) energy balance at the end of the run: Heater·t = block 200 J/K·ΔT + PCM stored sensible and latent energy, e.g. for 15 W 81 kJ = 75.5 kJ (slab, of which latent 57.2 kJ, 87 % molten) + 5.4 kJ (block, ΔT = 27.3 K); (3) the latent capacity of the slab is m·L = 0.4 kg × 165 kJ/kg = 66 kJ, which is the latent energy reached in the 25 W and 36 W cases (fully molten); (4) the slab's temperature plateaus near 42 °C while it melts. The melt fraction and the latent energy of the PCM, the heat pipe flow and the block temperature are the result channels.",
    );
    let c1 = b.add("th_heat_source", "Heater", 118.0, 110.0, &[("P", Value::Param("P_heater".into()))]);
    let c2 = b.add("th_mass", "EvaporatorBlock", 118.0, 208.0, &[("c", n(200.0)), ("T0", n(293.15))]);
    let c3 = b.add("th_heat_pipe", "HeatPipe", 290.0, 208.0, &[("g", n(5.0)), ("q_max", n(30.0)), ("T_min", n(278.15)), ("T_max", n(523.15)), ("g_off", n(0.05))]);
    let c4 = b.add(
        "th_pcm_slab",
        "PCMSlab",
        462.0,
        208.0,
        &[
            ("area", n(0.05)),
            ("thickness", n(0.01)),
            ("n", i(20)),
            ("rho", n(800.0)),
            ("t_melt", n(315.15)),
            ("dt_mushy", n(1.0)),
            ("latent", n(165000.0)),
            ("cp_s", n(2000.0)),
            ("cp_l", n(2000.0)),
            ("k_s", n(1.0)),
            ("k_l", n(1.0)),
            ("T0", n(293.15)),
        ],
    );
    b.con(c1, "node", c2, "node");
    b.con(c2, "node", c3, "evap");
    b.con(c3, "cond", c4, "a");
    b.p.cases.cases = ["15 W", "25 W", "36 W (above the capillary limit)"].iter().map(|c| Case { name: c.to_string(), active: true }).collect();
    b.p.cases.params = vec![CaseParam { name: "P_heater".into(), unit: "W".into(), description: "".into(), values: vec![15.0, 25.0, 36.0] }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 5400.0;
    s.dt = 10.0;
    s.out_dt = 60.0;
    s.gravity = [0.0; 3];
    b.p
}
