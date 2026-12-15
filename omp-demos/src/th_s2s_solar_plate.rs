#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// A sunlit plate that loses heat only by radiation to the sky (S2S enclosure with one surface).
///
/// `α G sin(γ) = ε σ (T⁴ − T_env⁴)`: α = 0.9, ε = 0.85, G = 800 W/m², elevation γ = 60°, T_env = 293.15 K gives
/// 623.5 W/m² absorbed and the equilibrium `T = 377.57 K`; time constant `τ = C/(4εσAT³) ≈ 195 s` for C = 2000 J/K.
pub fn build() -> Project {
    let mut b = B::new(
        "Sunlit plate radiating to the sky (S2S solar load)",
        "One horizontal 1 m^2 plate (th_s2s_enclosure, Polygon list, one surface; absorptivity 0.9, emissivity 0.85, heat capacity 2000 J/K from the Thermal Mass wired to its surface, no heat transfer except radiation) in direct sunlight of 800 W/m^2 from 60 deg elevation (shading rays against the plate itself). The plate sees only the surroundings, a black environment at 293.15 K. Absorbed solar power = 0.9 * 800 * sin(60 deg) * 1 m^2 = 623.5 W; at equilibrium it equals e*sigma*A*(T^4 - Tenv^4), so T = (Tenv^4 + 623.5/(0.85*sigma))^(1/4) = 377.57 K (104.4 C). The plate warms from 293.15 K with the time constant C/(4 e sigma A T^3) ~ 195 s near equilibrium (the full nonlinear rise from 293.15 K reaches 63 % in about 250 s); read the 'Plate [s1]' temperature channel.",
    );
    let enc = b.add(
        "th_s2s_enclosure",
        "Plate",
        260.0,
        160.0,
        &[
            ("geometry", ch("Polygon list")),
            ("polygons", txt("0 0 0; 1 0 0; 1 1 0; 0 1 0")),
            ("emissivity", n(0.85)),
            ("absorptivity", n(0.9)),
            ("view_method", ch("Ray casting (BVH)")),
            ("n_rays", n(2000.0)),
            ("t_env", n(293.15)),
            ("c_surf", n(0.0)),
            ("T0", n(293.15)),
            ("solar", yes()),
            ("sun_irradiance", fc(800.0)),
            ("sun_azimuth", n(180.0)),
            ("sun_elevation", n(60.0)),
            ("sun_samples", n(256.0)),
        ],
    );
    let mass = b.add("th_mass", "PlateMass", 560.0, 160.0, &[("mode", ch("Heat capacity")), ("c", n(2000.0)), ("T0", n(293.15))]);
    b.con(enc, "s1", mass, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1800.0;
    s.dt = 5.0;
    s.out_dt = 10.0;
    s.gravity = [0.0; 3];
    b.p
}
