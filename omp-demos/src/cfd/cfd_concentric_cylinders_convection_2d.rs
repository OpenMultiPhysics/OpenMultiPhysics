use crate::prelude::*;
use omp_core::cfd::defs::{BCS, BODY_SOURCES, DIMS, FLUIDS, HEAT_MODES};
use std::f64::consts::PI;

/// Simple closed CCW 2D annular sector polygon between `r_in` and `r_out` spanning
/// `[theta_start, theta_end]` [rad]. Splitting the outer cylinder shell into two slightly
/// overlapping semicircular halves avoids polygon-hole ambiguity in 2D `cfd_body` voxelization
/// while preserving an exact leak-free circular outer cavity wall.
fn annular_sector_pts(r_in: f64, r_out: f64, theta_start: f64, theta_end: f64, n_seg: usize) -> Vec<[f64; 2]> {
    let mut pts = Vec::with_capacity(2 * (n_seg + 1));
    for k in 0..=n_seg {
        let th = theta_start + (theta_end - theta_start) * (k as f64) / (n_seg as f64);
        pts.push([r_out * th.cos(), r_out * th.sin()]);
    }
    for k in (0..=n_seg).rev() {
        let th = theta_start + (theta_end - theta_start) * (k as f64) / (n_seg as f64);
        pts.push([r_in * th.cos(), r_in * th.sin()]);
    }
    pts
}

/// 2D natural convection in a horizontal concentric cylindrical annulus (Kuehn & Goldstein,
/// J. Fluid Mech. 74(4):695-719, 1976).
///
/// Exact benchmark geometry, dimensionless numbers, and analytic / experimental reference:
/// - Inner hot cylinder `R_i = 17.8 mm` (`T_i = 347 K`), outer cold cylinder `R_o = 46.25 mm`
///   (`T_o = 327 K`), radius ratio `R_o / R_i = 2.598`, gap `L = R_o - R_i = 28.45 mm`,
///   axial span `depth = 0.50 m`, temperature difference `dT = 20.0 K`, mean `T0 = 337.0 K`.
/// - Air properties: `rho = 1.196 kg/m^3`, `nu = 1.529e-5 m^2/s`, `c_p = 1004 J/(kg*K)`,
///   `k = 0.02575 W/(m*K)` (`Pr = 0.713`, `alpha = 2.1445e-5 m^2/s`), `beta = 3.43e-3 1/K`,
///   gravity `g = 9.81 m/s^2` along `-y`.
/// - Gap Rayleigh number:
///   `Ra_L = g * beta * dT * L^3 / (nu * alpha) = 4.73e4` (Kuehn & Goldstein 1976 air case
///   `Ra_L = 4.7e4`, `R_o / R_i = 2.6`, `Pr = 0.71`).
/// - Pure radial conduction across the annulus:
///   `Q_cond = 2 * pi * k * depth * dT / ln(R_o / R_i) = 1.694 W` (`3.389 W/m`).
/// - Kuehn & Goldstein (1976) equivalent thermal conductivity ratio `k_eq = Q_conv / Q_cond`:
///   `k_eq = 2.97` (experimental) / `3.02` (numerical), predicting steady convective heat flow
///   `Q_conv ~ 5.0-5.1 W` (`~10.1 W/m`, inner film coefficient `h_i ~ 4.5 W/(m^2*K)`).
/// - Dimensionless radial temperature `T_hat = (T - T_o) / (T_i - T_o)` at mid-gap `R_hat = 0.5`
///   (`R = 32.025 mm`): strong rising thermal plume at `theta = 0 deg` (top, `+y`) plateaus near
///   `T_hat ~ 0.55-0.65` (`T ~ 338-340 K`), whereas the stagnant lower region at `theta = 180 deg`
///   (bottom, `-y`) remains cold and stratified at `T_hat ~ 0.05-0.15` (`T ~ 328-330 K`).
pub fn build() -> Project {
    let mut b = B::new(
        "Natural convection in a horizontal concentric annulus - buoyant plume vs. Kuehn & Goldstein (1976)",
        "2D steady-laminar Boussinesq natural convection of air in the horizontal annulus between two \
         isothermal concentric cylinders, replicating the classic interferometric benchmark of \
         T. H. Kuehn & R. J. Goldstein (J. Fluid Mech. 74(4):695-719, 1976). The inner hot cylinder \
         (R_i = 17.8 mm, T_i = 347 K) and concentric outer cold shell (R_o = 46.25 mm, T_o = 327 K, \
         R_o/R_i = 2.60, gap L = 28.45 mm, axial span 0.50 m, dT = 20 K) enclose air \
         (rho = 1.196 kg/m^3, nu = 1.529e-5 m^2/s, k = 0.02575 W/(m*K), c_p = 1004 J/(kg*K), \
         Pr = 0.713, beta = 3.43e-3 1/K, g = 9.81 m/s^2 downward) at gap Rayleigh number \
         Ra_L = g*beta*dT*L^3/(nu*alpha) = 4.73e4. `omp-lbm` (240 x 240 D2Q9 + D2Q5 thermal lattice, \
         dx = 0.467 mm, 61 cells across the annular gap, tau = 0.520, tau_T = 0.537) resolves the \
         two counter-rotating kidney-shaped convection rolls, the buoyant plume rising off the inner \
         cylinder crest, and the cold thermal boundary layer impinging on the upper outer shell. \
         Reference checks (Kuehn & Goldstein 1976, Ra_L = 4.7e4, Pr = 0.71): pure conduction gives \
         Q_cond = 2*pi*k*L_z*dT / ln(R_o/R_i) = 1.694 W, while natural convection enhances heat \
         transfer by equivalent conductivity ratio k_eq = Q_conv / Q_cond = 2.97 (experiment) / 3.02 \
         (numerical), giving Q_conv ~ 5.0-5.1 W (inner h_i ~ 4.5 W/(m^2*K)). At mid-gap R_hat = 0.5 \
         (R = 32.025 mm), dimensionless temperature T_hat = (T - T_o)/(T_i - T_o) exhibits a strong \
         thermal inversion plateau near T_hat ~ 0.55-0.65 (T ~ 338-340 K) inside the top plume \
         (theta = 0 deg) versus stratified cold air near T_hat ~ 0.05-0.15 (T ~ 328-330 K) beneath \
         the cylinder (theta = 180 deg). Plots: inner cylinder heat flow and film coefficient, plus \
         temperature and velocity at mid-gap probes at 0 deg (top plume), 90 deg (side), and 180 deg (bottom).",
    );

    // 240 x 240 cells on 0.112 m x 0.112 m box -> dx = 4.667e-4 m (61 cells across the 28.45 mm gap).
    // u_ref = 0.25 m/s, u_lat = 0.05 -> dt_lbm = 9.333e-5 s, tau = 0.5197, tau_T = 0.5368 (clean 2D stability).
    let dom = b.add(
        "cfd_domain",
        "Air annulus",
        420.0,
        280.0,
        &[
            ("dim", ch(DIMS[0])),
            ("depth", n(0.50)),
            ("cells", i(240)),
            ("fluid", ch(FLUIDS[2])), // Custom air properties matching Kuehn & Goldstein (1976)
            ("rho", n(1.196)),
            ("nu", n(1.529e-5)),
            ("k", n(0.02575)),
            ("cp", n(1004.0)),
            ("beta", n(3.43e-3)),
            ("gravity", yes()),
            ("u_inf", fc(0.0)),
            ("init_flow", no()),
            ("bc_x", ch(BCS[2])), // No-slip closed box
            ("bc_y", ch(BCS[2])),
            ("thermal", yes()),
            ("buoyancy", yes()),
            ("T0", n(337.0)), // Mean temperature (T_i + T_o) / 2
            ("t_span", n(20.0)),
            ("u_ref", n(0.25)),
            ("u_lat", n(0.05)),
            ("revox", i(1)),
            ("frame_px", i(240)),
        ],
    );
    b.set_geom(dom, rect_asset("Air annulus", [0.0, 0.0], [0.112, 0.112], 0.0));

    let r_i = 0.0178;
    let r_o = 0.04625;
    let r_wall = 0.0525; // 6.25 mm solid wall (~13 cells thick), safely inside +/-56 mm box

    let inner = b.add(
        "cfd_body",
        "Inner cylinder (347 K)",
        140.0,
        140.0,
        &[
            ("source", ch(BODY_SOURCES[1])),
            ("heat", ch(HEAT_MODES[2])), // Resolved (LBM temperature field)
            ("T_wall", fc(347.0)),
            ("gravity", no()),
        ],
    );
    b.set_geom(inner, circle_asset("Inner cylinder", [0.0, 0.0], r_i));

    let outer_top = b.add(
        "cfd_body",
        "Outer shell upper (327 K)",
        140.0,
        280.0,
        &[
            ("source", ch(BODY_SOURCES[1])),
            ("heat", ch(HEAT_MODES[2])),
            ("T_wall", fc(327.0)),
            ("gravity", no()),
        ],
    );
    b.set_geom(
        outer_top,
        poly_asset("Outer shell upper", annular_sector_pts(r_o, r_wall, -0.02, PI + 0.02, 64)),
    );

    let outer_bot = b.add(
        "cfd_body",
        "Outer shell lower (327 K)",
        140.0,
        420.0,
        &[
            ("source", ch(BODY_SOURCES[1])),
            ("heat", ch(HEAT_MODES[2])),
            ("T_wall", fc(327.0)),
            ("gravity", no()),
        ],
    );
    b.set_geom(
        outer_bot,
        poly_asset("Outer shell lower", annular_sector_pts(r_o, r_wall, PI - 0.02, 2.0 * PI + 0.02, 64)),
    );

    // Mid-gap (R_hat = 0.5, R = 32.025 mm) probes at theta = 0 deg (top plume), 90 deg (side), 180 deg (bottom).
    let r_mid = 0.5 * (r_i + r_o);
    let p_top = b.add("cfd_probe", "Top plume probe (0 deg)", 700.0, 140.0, &[("pos", v3(0.0, r_mid, 0.0))]);
    let p_side = b.add("cfd_probe", "Side probe (90 deg)", 700.0, 280.0, &[("pos", v3(r_mid, 0.0, 0.0))]);
    let p_bot = b.add("cfd_probe", "Bottom probe (180 deg)", 700.0, 420.0, &[("pos", v3(0.0, -r_mid, 0.0))]);

    for c in [inner, outer_top, outer_bot, p_top, p_side, p_bot] {
        b.con(c, "domain", dom, "objects");
    }

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, -9.81, 0.0];
    s.t_end = 6.0;
    s.dt = 0.02;
    s.out_dt = 0.05;
    b.p
}
