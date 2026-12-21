use crate::prelude::*;
use omp_core::cfd::defs::{BODY_SOURCES, COMPRESSIBILITY_MODES, DIMS, FLUIDS};

/// Supersonic flow over a symmetric 15° half-angle wedge at Ma∞ = 2.0 (2D compressible ideal-gas
/// lattice Boltzmann, `omp-lbm`).
///
/// Air at `T₀ = 293.15 K`, `p₀ = 101 325 Pa`, `γ = 1.4` (`c_p = 1005 J/(kg·K)`,
/// `R = c_p (1 − 1/γ) = 287.14 J/(kg·K)`, `c₀ = √(γ R T₀) = 343.3 m/s`, `ρ₀ = 1.204 kg/m³`),
/// free stream `U∞ = 686.5 m/s` (`Ma₁ = 2.000`), domain `0.36 m × 0.24 m`, `432 × 288` D2Q9 cells
/// (`dx = 0.833 mm`). The wedge apex sits at `(-0.08, 0.0)` with ramp length `0.10 m` rising to
/// half-thickness `0.10 · tan(15°) = 0.026795 m` at `x = 0.02 m` and a constant-thickness aft
/// shoulder to `x = 0.06 m`.
///
/// Exact weak oblique-shock `θ–β–Ma` checks for `γ = 1.4, Ma₁ = 2.000, θ = 15°`
/// (Liepmann & Roshko 1957):
/// - Shock angle: `β = 45.34°`, normal upstream Mach number: `Ma₁n = Ma₁ sin β = 1.423`.
/// - Density ratio: `ρ₂ / ρ₁ = 1.729`.
/// - Static pressure ratio: `p₂ / p₁ = 2.195` (`p₂ = 222.4 kPa abs`, `p₂,gauge = +121.0 kPa`).
/// - Static temperature ratio: `T₂ / T₁ = 1.269` (`T₂ = 372.1 K`).
/// - Downstream Mach number: `Ma₂ = 1.446` (`Ma₂n = 0.730`).
/// - Stagnation temperature (adiabatic shock): `T₀,stag = 527.7 K`.
/// - Inviscid forebody wave-drag coefficient (referenced to frontal thickness `2 h = 53.6 mm`):
///   `C_d,fore = (p₂ − p₁) / (½ ρ₁ U₁²) = 0.427` (wave drag on the forward ramps alone; total body
///   `C_d ≈ 0.70–0.75` — measured `0.713` mean — also includes the aft blunt-base expansion suction behind `x = +0.06 m`).
///
/// Probe clearance at `x = −0.01 m`: ramp wall is at `y = 0.0188 m`, the oblique shock stands at
/// `y = 0.0709 m`, and the shock-layer probe sits at `y = 0.036 m`.
pub fn build() -> Project {
    let mut b = B::new(
        "Supersonic wedge oblique shock - theta-beta-Mach jump relations (Ma = 2.0)",
        "Air (T0 = 293.15 K, p0 = 101325 Pa, gamma = 1.4, R = 287.14 J/(kg*K), c0 = 343.3 m/s, rho0 = 1.204 kg/m^3) \
at U_inf = 686.5 m/s (Ma_1 = 2.000) past a fixed symmetric 15 deg half-angle wedge (apex at x = -0.08 m, \
ramp half-height 0.10 * tan(15 deg) = 0.026795 m at x = 0.02 m, constant-thickness aft section to x = 0.06 m) \
in a 0.36 m x 0.24 m domain (D2Q9 compressible ideal-gas LBM, 432 x 288 cells, dx = 0.833 mm; automatic \
Mach-regime switching with supersonic outflow on the downstream face). Exact weak oblique-shock theta-beta-Mach \
relations for gamma = 1.4, Ma_1 = 2.000, theta = 15 deg (Liepmann & Roshko 1957): shock wave angle beta = 45.34 deg, \
normal upstream Mach number Ma_1n = 1.423, density ratio rho_2/rho_1 = 1.729, pressure ratio p_2/p_1 = 2.195 \
(p_2,gauge = +121.0 kPa), temperature ratio T_2/T_1 = 1.269 (T_2 = 372.1 K), downstream Mach number Ma_2 = 1.446, \
adiabatic stagnation temperature T0,stag = 527.7 K, and inviscid forebody wave-drag contribution C_d,fore = 0.427. \
That figure covers the forward oblique-shock ramps alone; total body C_d (~0.70-0.75, measured 0.713 mean, \
referenced to frontal thickness 2 h = 53.6 mm) also includes the aft blunt-base expansion suction behind x = +0.06 m. \
The upstream probe (-0.12, 0.04) samples undisturbed free stream while the shock-layer probe (-0.01, 0.036) sits \
between the wedge ramp (y = 0.0188 m) and the oblique shock (y = 0.0709 m).",
    );

    let dom = b.add(
        "cfd_domain",
        "Wind tunnel",
        340.0,
        220.0,
        &[
            ("dim", ch(DIMS[0])),
            ("cells", i(432)),
            ("fluid", ch(FLUIDS[0])),
            ("compressibility", ch(COMPRESSIBILITY_MODES[0])),
            ("gamma", n(1.4)),
            ("p_amb", n(101_325.0)),
            ("T0", n(293.15)),
            ("u_inf", f(FnSpec::Const { v: 686.5 })),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("frame_px", i(320)),
        ],
    );
    b.set_geom(dom, rect_asset("Wind tunnel", [0.0, 0.0], [0.36, 0.24], 0.0));

    // Counter-clockwise symmetric 15 deg half-angle wedge (0.10 * tan(15 deg) = 0.0267949 m).
    let wedge_pts = vec![
        [-0.08, 0.0],
        [0.02, -0.026795],
        [0.06, -0.026795],
        [0.06, 0.026795],
        [0.02, 0.026795],
    ];
    let wedge = b.add("cfd_body", "15-deg wedge", 120.0, 140.0, &[("source", ch(BODY_SOURCES[1]))]);
    b.set_geom(wedge, poly_asset("15-deg wedge", wedge_pts));

    let upstream_probe = b.add("cfd_probe", "Upstream probe", 560.0, 140.0, &[("pos", v3(-0.12, 0.04, 0.0))]);
    let shock_probe = b.add("cfd_probe", "Shock-layer probe", 560.0, 290.0, &[("pos", v3(-0.01, 0.036, 0.0))]);

    b.con(wedge, "domain", dom, "objects");
    b.con(upstream_probe, "domain", dom, "objects");
    b.con(shock_probe, "domain", dom, "objects");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.0016;
    s.dt = 2e-5;
    s.out_dt = 8e-5;
    b.p
}
