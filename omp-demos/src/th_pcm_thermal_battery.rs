#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Paraffin thermal battery: 10 kg of paraffin wax (~42 °C melt) charged by a hot and discharged by a cold heat-transfer fluid
/// through a 25 W/K heat exchanger. Check: latent energy m·L = 1.65 MJ, plateau around T_m = 42 °C.
pub fn build() -> Project {
    let mut b = B::new(
        "PCM thermal battery - paraffin charge and discharge",
        "Latent heat storage: 10 kg of paraffin wax (built-in phase-change material: T_m = 42 °C, melting range 4 K, L = 165 kJ/kg, c_p = 2000 J/(kg·K)) on a node, coupled to a heat-transfer fluid through a heat exchanger of 25 W/K. The fluid is at 60 °C for the first 9000 s (charge: the wax warms from 20 °C, melts and the liquid warms up) and at 10 °C for the next 9000 s (discharge: the liquid cools, freezes and the solid cools down). The enthalpy method resolves the melting range, so the node temperature rests on a plateau inside the melting range (40–44 °C, 42 °C when half melted) while the latent heat flows. Analytic checks: the latent energy stored after the charge is m·L = 10·165 kJ = 1.65 MJ (channel 'latent energy stored' of Battery, back to 0 after the discharge); the total stored energy at 9000 s is m·c_p·(T − 20 °C) + m·L = 20 kJ/K·(59.9 − 20) K + 1.65 MJ = 2.45 MJ (measured: latent energy 1.65 MJ, stored energy 2.449 MJ); during the plateau the heat flow is about G·(T_fluid − T_m) = 25·(60 − 42) = 450 W while melting (so the wax needs 1.65 MJ / 450 W ≈ 3700 s of plateau; it starts melting at about 600 s and is molten at about 4400 s) and G·(42 − 10) = 800 W while freezing (frozen at about 11500 s, 2500 s after the discharge starts). Over the cycle the energy balance closes: stored energy at 18000 s is m·c_p·(10 − 20) K = −0.2 MJ.",
    );
    let fluid_t = FnSpec::Table { pts: vec![[0.0, 333.15], [8999.0, 333.15], [9000.0, 283.15], [18000.0, 283.15]] };
    let fluid = b.add("th_temperature", "Fluid", 0.0, 0.0, &[("T", f(fluid_t))]);
    let link = b.add("th_conduction", "Link", 300.0, 0.0, &[("mode", ch("Thermal conductance")), ("g", n(25.0))]);
    let batt = b.add("th_pcm", "Battery", 600.0, 0.0, &[("material", Value::Text("paraffin_rt42".into())), ("m", n(10.0)), ("T0", n(293.15))]);
    b.con(fluid, "node", link, "a");
    b.con(link, "b", batt, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 18000.0;
    s.dt = 10.0;
    s.out_dt = 60.0;
    s.gravity = [0.0; 3];
    b.p
}
