#![allow(unused_imports)]
use super::*;
use crate::fe::ElemShape;
use crate::model::{Case, CaseParam, FnSpec, Integrator, Project, StudyKind, Value};

/// LPBF Ti-6Al-4V powder-bed thermo-elastic cantilever distortion, cyclic thermal stress,
/// radiation/argon cooling, multi-point arch/tip probing, and rainflow fatigue life monitor.
///
/// Analytic checks:
/// - For a $100 \times 20 \times 20\,\text{mm}$ Ti-6Al-4V cantilever ($E = 114\,\text{GPa}$,
///   $\alpha = 9.0\times 10^{-6}\,\text{K}^{-1}$, $k = 7.2\,\text{W/(m}\cdot\text{K)}$,
///   $c_p = 560\,\text{J/(kg}\cdot\text{K)}$, $\rho = 4430\,\text{kg/m}^3$), a linear through-thickness
///   temperature difference $\Delta T = T_{\text{top}} - T_{\text{bot}}$ across thickness $h = 20\,\text{mm}$
///   induces thermal curvature $\kappa = \alpha \Delta T / h$ and free-end cantilever curling
///   $\delta_z = \kappa L^2 / 2 = \alpha \Delta T L^2 / (2 h) = 2.25\times 10^{-6}\,\text{m/K} \cdot \Delta T$
///   (e.g. $\delta_z \approx 0.225\,\text{mm}$ per $100\,\text{K}$ through-thickness gradient).
/// - Parametric cases compare as-built rapid argon cooling from a cold build plate (`T0 = 293.15 K`,
///   `h_argon = 80 W/(m²·K)`) against preheated stress-relief processing (`T0 = 573.15 K`,
///   `h_argon = 15 W/(m²·K)`), showing markedly lower thermal gradient and curling distortion in the
///   preheated/stress-relieved case.
pub fn build() -> Project {
    let mut b = B::new(
        "LPBF thermo-elastic cantilever - residual distortion and cooling",
        "Laser powder-bed fusion (LPBF) thermo-elastic distortion and thermal-cycling fatigue study on \
         a 100 × 20 × 20 mm Ti-6Al-4V cantilever (`fe_solid`, Hexa 8 corotational multiphysics thermo-elastic, \
         5 mm elements giving 4 layers through thickness so zero shear/volumetric locking, E = 114 GPa, \
         ν = 0.34, ρ = 4430 kg/m³, k = 7.2 W/(m·K), c_p = 560 J/(kg·K), α = 9.0e-6 1/K). Clamped at \
         the build-plate root x = 0 (held at 420 K), the top surface receives a 2-pass cyclic laser scan \
         flux (240 kW/m² for 0–1.5 s and 3.5–5.0 s) with argon shielding-gas convection (`[h_argon]`) \
         and chamber thermal radiation (ε = 0.45 to 313.15 K), while the underside loses heat to the \
         insulating powder bed (h = 12 W/(m²·K)). Three probes track tip, mid-span arch, and root-bottom \
         displacement & temperature, while a rainflow S-N fatigue monitor (`ctl_life_fatigue`) evaluates \
         cyclic bending stress on the tip curling history. Parametric cases compare as-built rapid cooling \
         (T0 = 293.15 K, h_argon = 80 W/(m²·K)) vs preheated stress-relief cooling (T0 = 573.15 K, \
         h_argon = 15 W/(m²·K)). Analytic check: free-end curling follows δ_z = α·ΔT·L²/(2·h) = 2.25 µm/K \
         of top-to-bottom ΔT, and preheating reduces both thermal gradient and peak curling distortion.",
    );

    b.note(
        40.0,
        -40.0,
        "LPBF Ti-6Al-4V cantilever (Hex8 thermo-elastic, 4 layers thick): 2-pass laser scan flux + argon convection + chamber radiation + powder-bed loss + 3 distortion probes + rainflow fatigue (as-built vs preheated cases).",
    );

    let beam = b.add(
        "fe_solid",
        "Cantilever",
        420.0,
        240.0,
        &[
            ("physics", ch("Thermo-elastic (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("E", n(114.0e9)),
            ("nu", n(0.34)),
            ("rho", n(4430.0)),
            ("k", n(7.2)),
            ("cp", n(560.0)),
            ("alpha", n(9.0e-6)),
            ("T0", Value::Param("T_init".into())),
            ("gravity", Value::Bool(false)),
        ],
    );
    b.set_geom_mesh(
        beam,
        solid_box_asset(
            [0.0, 0.0, 0.0],
            [0.10, 0.02, 0.02],
            vec![
                plane_iface("root", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
                plane_iface("top", [0.0, 0.0, 0.02], [0.0, 0.0, 1.0]),
                plane_iface("bottom", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
                plane_iface("tip", [0.10, 0.0, 0.0], [1.0, 0.0, 0.0]),
                near_iface("mid_top", [0.05, 0.01, 0.02]),
                near_iface("root_bot", [0.02, 0.01, 0.0]),
            ],
            0.005,
        ),
        ElemShape::Hex8,
        0.005,
        0.005,
        1.3,
    );

    // Build-plate clamp & temperature boundary at root x = 0
    b.fix(beam, "root", 140.0, 140.0);
    let base_t = b.add("temperature_bc", "BuildPlateTemp", 140.0, 300.0, &[("T", fc(420.0))]);
    b.con(base_t, "surface", beam, "root");

    // 2-pass cyclic laser scan heat flux + argon convection + chamber radiation on top face
    let laser_q = FnSpec::Table {
        pts: vec![
            [0.0, 2.4e5],
            [1.5, 2.4e5],
            [1.6, 0.0],
            [3.4, 0.0],
            [3.5, 2.4e5],
            [5.0, 2.4e5],
            [5.1, 0.0],
            [10.0, 0.0],
        ],
    };
    let heat = b.add("heat_flux_bc", "LaserScanFlux", 280.0, 60.0, &[("q", f(laser_q))]);
    b.con(heat, "surface", beam, "top");

    let argon = b.add(
        "convection_bc",
        "ArgonCooling",
        460.0,
        60.0,
        &[("h", Value::Param("h_argon".into())), ("Tinf", fc(303.15))],
    );
    b.con(argon, "surface", beam, "top");

    let rad = b.add(
        "radiation_bc",
        "ChamberRadiation",
        640.0,
        60.0,
        &[("emissivity", n(0.45)), ("Tenv", fc(313.15))],
    );
    b.con(rad, "surface", beam, "top");

    let powder = b.add(
        "convection_bc",
        "PowderBedLoss",
        420.0,
        420.0,
        &[("h", n(12.0)), ("Tinf", fc(420.0))],
    );
    b.con(powder, "surface", beam, "bottom");

    // Tip, mid-span arch, and root-bottom probes + thermal-cycling fatigue monitor
    let tip_probe = b.add("point_probe", "TipProbe", 700.0, 180.0, &[]);
    let mid_probe = b.add("point_probe", "MidSpanProbe", 700.0, 280.0, &[]);
    let root_probe = b.add("point_probe", "RootBottomProbe", 700.0, 380.0, &[]);
    b.con(tip_probe, "at", beam, "tip");
    b.con(mid_probe, "at", beam, "mid_top");
    b.con(root_probe, "at", beam, "root_bot");

    // Root bending stress per unit tip curling: 3 E c / L^2 = 3 * 114e9 * 0.01 / 0.01 = 3.42e11 Pa/m
    b.add(
        "ctl_life_fatigue",
        "ThermalCycleFatigue",
        920.0,
        180.0,
        &[
            ("meas", txt("TipProbe | area mean displacement z")),
            ("scale", n(3.42e11)),
            ("method", ch("Rainflow + S-N (time history)")),
            ("sn_source", ch("Basquin (σf', b)")),
            ("sf", n(1400e6)),
            ("b", n(-0.095)),
            ("se", n(450e6)),
        ],
    );

    b.p.cases.cases = vec![
        Case { name: "As-built rapid argon cool (293 K, h = 80)".into(), active: true },
        Case { name: "Preheated stress-relief cool (573 K, h = 15)".into(), active: true },
    ];
    b.p.cases.params = vec![
        CaseParam {
            name: "T_init".into(),
            unit: "K".into(),
            description: "initial part & bed preheat temperature".into(),
            values: vec![293.15, 573.15],
        },
        CaseParam {
            name: "h_argon".into(),
            unit: "W/(m²·K)".into(),
            description: "top-surface argon gas cooling coefficient".into(),
            values: vec![80.0, 15.0],
        },
    ];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 10.0;
    s.dt = 0.25;
    s.out_dt = 0.25;
    s.integrator = Integrator::EulerImplicit;
    s.max_iters = 20;
    s.tol = 1e-6;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}
