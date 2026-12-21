use crate::prelude::*;
use omp_core::cfd::defs::{BODY_SOURCES, COMPRESSIBILITY_MODES, DIMS, FLUIDS};

/// Hypersonic blunt-cylinder bow shock and aerodynamic heating at Ma∞ = 5.5 (2D compressible
/// ideal-gas lattice Boltzmann with Sutherland viscosity, `omp-lbm`).
///
/// Air at `T₀ = 293.15 K`, `p₀ = 101 325 Pa`, `γ = 1.4` (`c_p = 1005 J/(kg·K)`,
/// `R = c_p (1 − 1/γ) = 287.14 J/(kg·K)`, `c₀ = √(γ R T₀) = 343.3 m/s`, `ρ₀ = 1.204 kg/m³`),
/// Sutherland viscosity enabled (`S = 110.4 K`), free stream `U∞ = 1888.0 m/s` (`Ma∞ = 5.500`),
/// cylinder diameter `D = 0.040 m` (`R_cyl = 0.020 m`) centered at `(-0.06, 0.0)` inside a
/// `0.32 m × 0.24 m` domain (`384 × 288` D2Q9 cells, `dx = 0.833 mm`, 48 cells across `D`).
///
/// Calorically perfect ideal-gas checks at `γ = 1.4, Ma∞ = 5.500`
/// (Liepmann & Roshko 1957; Billig 1967):
/// - Normal-shock density ratio across the stagnation streamline: `ρ₂ / ρ₁ = 5.149`.
/// - Normal-shock static pressure ratio: `p₂ / p₁ = 35.12`.
/// - Normal-shock static temperature ratio: `T₂ / T₁ = 6.822` (`T₂ = 2000 K`), `Ma₂ = 0.409`.
/// - Calorically perfect stagnation temperature: `T₀,stag = T₀ · (1 + (γ − 1)/2 · Ma∞²) = 2066.7 K`.
/// - Rayleigh–Pitot stagnation pressure ratio: `p₀₂ / p₁ = 39.41` (`p₀₂,gauge = 3.89 MPa`).
/// - Modified-Newtonian forebody drag coefficient: `C_p,max = 1.814`,
///   `C_d,fore = (2/3) · C_p,max = 1.209` (total `C_d ≈ 1.21–1.35` including base deficit; measured `1.262` mean, `C_l < 10⁻⁷`).
/// - Billig (1967) bow-shock stand-off for a 2D circular cylinder:
///   `δ / R = 0.386 · exp(4.67 / Ma²) = 0.450` (`δ ≈ 9.0 mm`, ~11 cells ahead of the nose;
///   by contrast, Billig's 3D sphere correlation `0.143 · exp(3.24 / Ma²)` gives `0.159`, `3.2 mm`).
///
/// Modeling note: the model check emits automatic hypersonic warnings because a calorically
/// perfect ideal gas (`γ = const`) omits high-temperature real-gas vibrational excitation
/// (`> 800 K`), `O₂`/`N₂` dissociation and radiation (`> 2000 K`), and the default adiabatic wall
/// condition drives surface gas temperatures toward the recovery temperature `T_aw`.
pub fn build() -> Project {
    let mut b = B::new(
        "Hypersonic blunt cylinder bow shock and aerodynamic heating (Ma = 5.5)",
        "Air (T0 = 293.15 K, p0 = 101325 Pa, gamma = 1.4, Sutherland viscosity mu(T) with S = 110.4 K, \
R = 287.14 J/(kg*K), c0 = 343.3 m/s, rho0 = 1.204 kg/m^3) at U_inf = 1888.0 m/s (Ma_inf = 5.500) past a fixed \
circular cylinder of diameter D = 0.040 m (R = 0.020 m) centered at (-0.06, 0.0) in a 0.32 m x 0.24 m domain \
(D2Q9 compressible ideal-gas LBM, 384 x 288 cells, dx = 0.833 mm, 48 cells across D; automatic Mach-regime \
switching with supersonic outflow). Calorically perfect ideal-gas checks (Liepmann & Roshko 1957; Billig 1967): \
normal-shock density ratio rho_2/rho_1 = 5.149, static pressure ratio p_2/p_1 = 35.12, static temperature ratio \
T_2/T_1 = 6.822 (T_2 = 2000 K, Ma_2 = 0.409), stagnation temperature T0,stag = 2066.7 K, Rayleigh-Pitot ratio \
p_02/p_1 = 39.41 (p_02,gauge = 3.89 MPa), modified-Newtonian blunt-cylinder forebody drag C_d,fore = 1.209 \
(total C_d ~ 1.21-1.35 with base pressure deficit), and Billig (1967) 2D cylinder bow-shock stand-off \
delta/R = 0.386 * exp(4.67/Ma^2) = 0.450 (delta ~ 9.0 mm, ~11 cells ahead of the nose; cf. 3D sphere 0.159). \
The stagnation probe (-0.0815, 0.0) lies 1.5 mm ahead of the nose inside the bow-shock layer. Note: at Ma >= 5.0 \
and T0,stag >= 1000 K the solver automatically warns that calorically perfect gas (gamma = const) omits real-gas \
vibrational excitation (> 800 K) and dissociation/radiation (> 2000 K), and that adiabatic walls approach the \
recovery temperature T_aw.",
    );

    let dom = b.add(
        "cfd_domain",
        "Wind tunnel",
        340.0,
        220.0,
        &[
            ("dim", ch(DIMS[0])),
            ("cells", i(384)),
            ("fluid", ch(FLUIDS[0])),
            ("compressibility", ch(COMPRESSIBILITY_MODES[0])),
            ("gamma", n(1.4)),
            ("p_amb", n(101_325.0)),
            ("sutherland", yes()),
            ("T0", n(293.15)),
            ("u_inf", f(FnSpec::Const { v: 1888.0 })),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("frame_px", i(320)),
        ],
    );
    b.set_geom(dom, rect_asset("Wind tunnel", [0.0, 0.0], [0.32, 0.24], 0.0));

    let cyl = b.add("cfd_body", "Blunt cylinder", 120.0, 140.0, &[("source", ch(BODY_SOURCES[1]))]);
    b.set_geom(cyl, circle_asset("Blunt cylinder", [-0.06, 0.0], 0.020));

    let stag_probe = b.add("cfd_probe", "Stagnation probe", 560.0, 140.0, &[("pos", v3(-0.0815, 0.0, 0.0))]);
    let wake_probe = b.add("cfd_probe", "Wake probe", 560.0, 290.0, &[("pos", v3(0.02, 0.0, 0.0))]);

    b.con(cyl, "domain", dom, "objects");
    b.con(stag_probe, "domain", dom, "objects");
    b.con(wake_probe, "domain", dom, "objects");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 5.0e-4;
    s.dt = 1.0e-5;
    s.out_dt = 2.5e-5;
    b.p
}
