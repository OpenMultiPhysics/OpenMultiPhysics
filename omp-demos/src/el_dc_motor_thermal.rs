#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// 24 V PM DC motor with a winding thermal model under a duty-cycle load.
pub fn build() -> Project {
    let mut b = B::new(
        "DC motor winding heating under a duty cycle",
        "Dissipation of an electric drive: a 24 V permanent-magnet DC motor (R_a = 0.5 Ω, k = 0.06 N·m/A) on a DC supply with the built-in rotor mechanics. It starts at its no-load speed (387 rad/s), carries a load torque of 0.45 N·m (≈ 8 A with the bearing friction) for 25 s, runs nearly unloaded (0.05 N·m) for 15 s and is loaded again. The copper loss R_a·i² (32 W cold, 38 W hot) heats the winding (heat capacity 6 J/K, 1.5 K/W to the 25 °C ambient, τ = 9 s, scaled down so the cycle fits in a minute). The winding reaches ≈ 76 °C, cools to ≈ 38 °C in the light-load phase and climbs again. Copper’s resistance grows with temperature (α = +0.0039 /K: +20 % at 76 °C), so at the fixed voltage the speed sags a little and the loss rises. See the winding temperature, winding resistance, copper loss and speed channels.",
    );
    let v = b.add("el_vsource", "Supply", 60.0, 140.0, &[("dc", n(24.0))]);
    let load = FnSpec::Table { pts: vec![[0.0, 0.05], [0.2, 0.45], [25.0, 0.45], [25.5, 0.05], [40.0, 0.05], [40.5, 0.45], [60.0, 0.45]] };
    let m = b.add("el_dc_motor", "Motor", 280.0, 140.0, &[("preset", ch("Custom")), ("ra", n(0.5)), ("la", n(1.5e-3)), ("k", n(0.06)), ("j", n(0.01)), ("b", n(1e-4)), ("w0", n(387.0)), ("load", f(load)), ("thermal", Value::Bool(true)), ("c_th", n(6.0)), ("r_th", n(1.5)), ("alpha_r", n(0.0039))]);
    let g = b.add("el_ground", "GND", 160.0, 280.0, &[]);
    b.con(v, "p", m, "p");
    b.con(m, "n", g, "p");
    b.con(v, "n", g, "p");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 60.0;
    s.dt = 5e-3;
    s.out_dt = 0.1;
    b.p
}
