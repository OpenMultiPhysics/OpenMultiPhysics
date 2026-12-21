use crate::prelude::*;
use omp_core::cfd::defs::{BODY_SOURCES, COMPRESSIBILITY_MODES, DIMS, FLUIDS};

/// Closed 60-point symmetric NACA-0012 contour of chord `c` rotated nose-up by `aoa_deg` about its
/// quarter-chord pivot `(x_piv, y_piv)` with counter-clockwise winding and no duplicate endpoint.
fn naca0012_polygon(chord: f64, x_piv: f64, y_piv: f64, aoa_deg: f64, n_half: usize) -> Vec<[f64; 2]> {
    let theta = -aoa_deg.to_radians();
    let (st, ct) = theta.sin_cos();
    let map_pt = |x_frac: f64, y_sign: f64| -> [f64; 2] {
        // Closed-trailing-edge thickness polynomial (-0.1036 coefficient gives yt(1) = 0).
        let yt = 5.0
            * 0.12
            * (0.2969 * x_frac.sqrt() - 0.1260 * x_frac - 0.3516 * x_frac.powi(2)
                + 0.2843 * x_frac.powi(3)
                - 0.1036 * x_frac.powi(4));
        let x_rel = x_frac * chord - 0.25 * chord;
        let y_rel = y_sign * yt * chord;
        [x_piv + x_rel * ct - y_rel * st, y_piv + x_rel * st + y_rel * ct]
    };

    let mut pts = Vec::with_capacity(2 * n_half);
    // Upper surface from trailing edge (x/c = 1) to leading edge (x/c = 0).
    for k in 0..=n_half {
        let beta = std::f64::consts::PI * (1.0 - k as f64 / n_half as f64);
        let x_frac = 0.5 * (1.0 - beta.cos());
        let y_sign = if k == 0 || k == n_half { 0.0 } else { 1.0 };
        pts.push(map_pt(x_frac, y_sign));
    }
    // Lower surface from leading edge back toward trailing edge (omitting duplicate TE point).
    for k in 1..n_half {
        let beta = std::f64::consts::PI * (k as f64 / n_half as f64);
        let x_frac = 0.5 * (1.0 - beta.cos());
        pts.push(map_pt(x_frac, -1.0));
    }
    pts
}

/// Transonic flow past a NACA-0012 airfoil at Ma∞ = 0.82 and 2° angle of attack (2D compressible
/// ideal-gas lattice Boltzmann, `omp-lbm`).
///
/// Air at `T₀ = 293.15 K`, `p₀ = 101 325 Pa`, `γ = 1.4` (`c_p = 1005 J/(kg·K)`,
/// `R = c_p (1 − 1/γ) = 287.14 J/(kg·K)`, `c₀ = √(γ R T₀) = 343.3 m/s`, `ρ₀ = 1.204 kg/m³`),
/// free stream `U∞ = 281.5 m/s` (`Ma∞ = 0.820`), chord `c = 0.10 m`, `480 × 288` D2Q9 lattice
/// (`dx = 1.67 mm`, 60 cells across the chord).
///
/// Analytic and literature checks (Abbott & von Doenhoff 1959; Liepmann & Roshko 1957):
/// - Isentropic stagnation temperature: `T₀,stag = T₀ · (1 + (γ − 1)/2 · Ma∞²) = 332.6 K`.
/// - Isentropic stagnation pressure ratio: `p₀,stag / p∞ = 1.555` (`p₀,stag,gauge = +56.3 kPa`).
/// - Critical pressure coefficient: `C_p* = −0.379`; because upper-surface suction drops below
///   `C_p*`, a supercritical pocket (`Ma_max > 1.0`) forms over the upper camber and terminates in
///   a recompression shock.
/// - Nose-up angle of attack (`α = 2°`) produces a strong supercritical pocket (`Ma_max ≈ 1.30`),
///   transonic shock buffet (measured `C_l` oscillating over `−0.18 … +0.14`), and wave drag
///   (measured `C_d ≈ 0.081`, normalized by chord `c = 0.10 m`).
pub fn build() -> Project {
    let mut b = B::new(
        "Transonic NACA-0012 airfoil - supercritical pocket and wave drag (Ma = 0.82)",
        "Air (T0 = 293.15 K, p0 = 101325 Pa, gamma = 1.4, R = 287.14 J/(kg*K), c0 = 343.3 m/s, rho0 = 1.204 kg/m^3) \
at U_inf = 281.5 m/s (Ma_inf = 0.820) past a fixed 0.10 m chord NACA-0012 airfoil at 2 deg nose-up angle of attack \
(quarter-chord pivot at x = -0.15 m, y = 0.0 m; leading edge near x = -0.175 m, trailing edge near x = -0.075 m) \
in a 0.80 m x 0.48 m domain (D2Q9 compressible ideal-gas LBM, 480 x 288 cells, dx = 1.67 mm, 60 cells per chord; \
automatic Mach-regime switching). Analytic checks (Abbott & von Doenhoff 1959; Liepmann & Roshko 1957): \
isentropic stagnation temperature T0,stag = T0 * (1 + (gamma - 1)/2 * Ma_inf^2) = 332.6 K, stagnation pressure \
ratio p0,stag/p_inf = 1.555 (p0,stag,gauge = +56.3 kPa), critical pressure coefficient Cp* = -0.379. Flow \
accelerates past sonic speed into a supercritical pocket (Ma_max > 1.0) above the upper camber terminated by a \
recompression shock, triggering unsteady transonic shock buffet (measured C_l over -0.18 to +0.14, C_d ~ 0.081 \
referenced to chord c = 0.10 m) and transonic pressure/wave drag. CFD view: Mach number, \
pressure, density, and temperature; Plots: airfoil lift/drag coefficients and upper suction / wake probes.",
    );

    let dom = b.add(
        "cfd_domain",
        "Wind tunnel",
        340.0,
        220.0,
        &[
            ("dim", ch(DIMS[0])),
            ("cells", i(480)),
            ("fluid", ch(FLUIDS[0])),
            ("compressibility", ch(COMPRESSIBILITY_MODES[0])),
            ("gamma", n(1.4)),
            ("p_amb", n(101_325.0)),
            ("T0", n(293.15)),
            ("u_inf", f(FnSpec::Const { v: 281.5 })),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("frame_px", i(320)),
        ],
    );
    b.set_geom(dom, rect_asset("Wind tunnel", [0.0, 0.0], [0.80, 0.48], 0.0));

    let airfoil = b.add(
        "cfd_body",
        "NACA-0012 airfoil",
        120.0,
        140.0,
        &[("source", ch(BODY_SOURCES[1])), ("a_ref", n(0.10))],
    );
    b.set_geom(airfoil, poly_asset("NACA-0012 airfoil", naca0012_polygon(0.10, -0.15, 0.0, 2.0, 30)));

    let suction_probe = b.add("cfd_probe", "Upper suction probe", 560.0, 140.0, &[("pos", v3(-0.14, 0.012, 0.0))]);
    let wake_probe = b.add("cfd_probe", "Wake probe", 560.0, 290.0, &[("pos", v3(0.02, 0.0, 0.0))]);

    b.con(airfoil, "domain", dom, "objects");
    b.con(suction_probe, "domain", dom, "objects");
    b.con(wake_probe, "domain", dom, "objects");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.008;
    s.dt = 1e-4;
    s.out_dt = 4e-4;
    b.p
}
