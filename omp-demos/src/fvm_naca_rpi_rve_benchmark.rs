//! NACA-0012 airfoil 2D turbulent FVM aerodynamics benchmark (k-omega SST, AoA 0 deg vs 6 deg).
#![allow(unused_imports)]
use super::*;
use omp_core::geom::GeomOp;
use omp_core::model::{Case, CaseParam, Project, StudyKind};

/// Parametric NACA-0012 4-digit closed symmetric airfoil contour rotated nose-up by angle of attack
/// `aoa` (case parameter in degrees) about the quarter-chord pivot `(le_x + 0.25*chord, le_y)`.
fn naca0012_parametric_polygon(chord: f64, le_x: f64, le_y: f64, n_half: usize) -> Vec<[ParamNum; 2]> {
    let xc_piv = 0.25 * chord;
    let x_piv = le_x + xc_piv;
    let map_pt = |x_frac: f64, y_sign: f64| -> [ParamNum; 2] {
        let yt = 5.0
            * 0.12
            * (0.2969 * x_frac.sqrt() - 0.1260 * x_frac - 0.3516 * x_frac.powi(2)
                + 0.2843 * x_frac.powi(3)
                - 0.1036 * x_frac.powi(4));
        let lx = x_frac * chord - xc_piv;
        let ly = y_sign * yt * chord;
        let gx = format!("{x_piv:.6} + ({lx:.6})*cos(-aoa) - ({ly:.6})*sin(-aoa)");
        let gy = format!("{le_y:.6} + ({lx:.6})*sin(-aoa) + ({ly:.6})*cos(-aoa)");
        [ParamNum::expr(gx), ParamNum::expr(gy)]
    };

    let mut pts = Vec::with_capacity(2 * n_half);
    // Upper surface from trailing edge (x/c = 1) to leading edge (x/c = 0)
    for k in 0..=n_half {
        let beta = std::f64::consts::PI * (1.0 - k as f64 / n_half as f64);
        let xf = 0.5 * (1.0 - beta.cos());
        pts.push(map_pt(xf, if k == 0 || k == n_half { 0.0 } else { 1.0 }));
    }
    // Lower surface from leading edge back toward trailing edge
    for k in 1..n_half {
        let beta = std::f64::consts::PI * (k as f64 / n_half as f64);
        let xf = 0.5 * (1.0 - beta.cos());
        pts.push(map_pt(xf, -1.0));
    }
    pts
}

/// 2D steady incompressible turbulent RANS (`k-omega SST`) aerodynamics over a NACA-0012 airfoil
/// (`c = 0.40 m`, `U_in = 15 m/s`, `Re_c = 4.08e5`) comparing symmetric zero-lift (`0 deg`) against
/// lifting (`6 deg`) angle of attack via parametric geometry evaluation.
///
/// Analytic & literature checks (Abbott & von Doenhoff 1959; NASA TMR 2DN00):
/// - Dynamic pressure `q_inf = 0.5 * rho * U^2 = 137.8 Pa`, chord Reynolds number `Re_c = 4.08e5`.
/// - At `AoA = 0 deg`: symmetric pressure distribution gives zero net lift (`C_L = 0`, `F_y ~ 0`)
///   and symmetric velocity deficit in the downstream wake profile (`x = 1.20 m`).
/// - At `AoA = 6 deg`: thin-airfoil theory gives `C_L = 2 pi alpha = 0.658` (viscous NACA-0012
///   `C_L ~ 0.62–0.66`, sectional lift `L' = q_inf * c * C_L ~ 34–36 N/m`), upper-surface leading-edge
///   suction peak, and downward-deflected turbulent wake.
pub fn build() -> Project {
    let mut b = B::new(
        "NACA-0012 airfoil turbulent aerodynamics - FVM k-omega SST (AoA 0 deg vs 6 deg)",
        "Native 2D incompressible finite-volume RANS benchmark (fvm_flow_2d, SIMPLEC, 2nd-order linear upwind, \
Menter k-omega SST turbulence with automatic wall treatment) for air (rho = 1.225 kg/m^3, mu = 1.8e-5 Pa*s) \
at U_in = 15 m/s (q_inf = 137.8 Pa, Re_c = 4.08e5) past a 0.40 m chord NACA-0012 airfoil inside a \
2.4 m x 1.2 m virtual wind tunnel (velocity inlet left, pressure outlet right, symmetry top/bottom, \
no-slip wall on airfoil cutout bc_other). Cases compare parametric angle of attack AoA = 0 deg (symmetric \
zero-lift baseline) vs AoA = 6 deg (lifting condition), with wake pressure/velocity probe and profile \
station 0.5 c behind the trailing edge (x = 1.20 m). Analytic check (Abbott & von Doenhoff 1959; thin-airfoil \
theory): AoA = 0 deg yields C_L = 0 (F_y ~ 0) and symmetric wake; AoA = 6 deg gives C_L ~ 2 pi alpha = 0.658 \
(viscous reference C_L ~ 0.62–0.66, sectional lift L' = q_inf c C_L ~ 34–36 N/m) with a pronounced upper-nose \
suction peak and trailing-edge downwash.",
    );

    let tunnel_w = 2.4;
    let tunnel_h = 1.2;
    let mesh_h = 0.036;
    let airfoil_pts = naca0012_parametric_polygon(0.40, 0.60, 0.0, 18);

    // 2D wind-tunnel fluid domain wired to NACA0012_Tunnel.fluid (model-map workflow)
    let dom = b.add(
        "cfd_domain",
        "WindTunnelDomain",
        130.0,
        180.0,
        &[
            ("dim", ch("2D")),
            ("fluid", ch("Air")),
            ("rho", n(1.225)),
            ("nu", n(1.8e-5 / 1.225)),
            ("u_inf", v3(15.0, 0.0, 0.0)),
        ],
    );
    b.set_geom(dom, rect_asset("WindTunnelBox", [0.5 * tunnel_w, 0.0], [tunnel_w, tunnel_h], 0.0));

    let flow = b.add(
        "fvm_flow_2d",
        "NACA0012_Tunnel",
        380.0,
        180.0,
        &[
            ("shape", ch("Geometry")),
            ("mesh_h", n(mesh_h)),
            ("depth", n(1.0)),
            ("rho", n(1.225)),
            ("mu", n(1.8e-5)),
            ("turbulence", ch("k-ω SST")),
            ("wall_treat", ch("Automatic (wall functions)")),
            ("tu", n(0.01)),
            ("l_turb", n(0.005)),
            ("bc_left", ch("Velocity inlet")),
            ("bc_right", ch("Pressure outlet")),
            ("bc_bottom", ch("Symmetry")),
            ("bc_top", ch("Symmetry")),
            ("bc_other", ch("Wall")),
            ("u_in", n(15.0)),
            ("profile", ch("Uniform")),
            ("p_out", n(0.0)),
            ("algorithm", ch("SIMPLEC")),
            ("scheme", ch("Linear upwind (2nd order)")),
            ("alpha_u", n(0.65)),
            ("max_iter", i(600)),
            ("tol", n(1e-4)),
            ("probe", v3(1.20, 0.0, 0.0)),
            ("profile_x", n(1.20)),
        ],
    );
    if let Some(c) = b.p.comp_mut(flow) {
        c.size = Some([144.0, 78.0]);
    }
    b.con(dom, "objects", flow, "fluid");

    let mut tunnel = shell_asset(
        vec![
            geom_union(GeomOp::Rect {
                center: pv2([0.5 * tunnel_w, 0.0]),
                size: pv2([tunnel_w, tunnel_h]),
                angle_deg: pnum(0.0),
            }),
            geom_sub(GeomOp::Polygon { pts: airfoil_pts }),
        ],
        vec![],
        mesh_h,
    );
    tunnel.name = "NACA0012_Tunnel".into();
    if let Some(ms) = &mut tunnel.mesh_spec {
        ms.min_size = 0.009;
        ms.growth = 1.25;
    }
    b.set_geom(flow, tunnel);

    b.note(
        60.0,
        35.0,
        "NACA-0012 (c = 0.40 m, U = 15 m/s, k-omega SST): WindTunnelDomain -> NACA0012_Tunnel (AoA 0 deg C_L = 0 vs 6 deg C_L ~ 0.65).",
    );

    b.p.cases.cases = vec![
        Case {
            name: "AoA 0° (symmetric zero-lift)".into(),
            active: true,
        },
        Case {
            name: "AoA 6° (lifting, k-ω SST)".into(),
            active: true,
        },
    ];
    b.p.cases.params = vec![CaseParam {
        name: "aoa".into(),
        unit: "deg".into(),
        description: "airfoil angle of attack (nose-up)".into(),
        values: vec![0.0, 6.0],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}
