use crate::prelude::*;
use omp_core::model::WorkflowKind;
use omp_core::opt::inverse::{
    InverseMethod, InverseSensor, InverseSettings, InverseSetup, InverseUnknown, RegularizationConfig, SensorTarget,
    UnknownRole, UnknownTarget,
};

/// Inverse steady heat conduction problem: recover an unknown inaccessible wall heat flux `q_wall`
/// and hot-surface temperature from five interior thermocouple readings.
///
/// Governing PDE on `[0, L_x] × [0, L_y]` (`L_x = 0.20 m`, `L_y = 0.10 m`, depth `1.0 m`,
/// `k = 20 W/(m·K)`, `pde_field_2d`, Heat conduction, quadratic `P2 (Tri6)` triangles, `h = 0.02 m`):
/// ```text
///   -div(k grad T) = 0
///   Left  (x = 0.00 m): -k dT/dx = q_wall     (inward Neumann flux; unknown)
///   Right (x = 0.20 m): -k dT/dx = h_conv (T - T_inf),  h_conv = 100 W/(m^2·K), T_inf = 300 K
///   Top & Bottom (y = 0, 0.10 m): Zero flux (insulated)
/// ```
///
/// Exact 1D-in-2D analytic solution (Beck, Blackwell & St. Clair 1985, *Inverse Heat Conduction*;
/// Incropera et al., §3.1):
/// ```text
///   T(x) = T_inf + q_wall / h_conv + (q_wall / k) * (L_x - x)
/// ```
/// - Forward model at initial guess `q_wall = 1500 W/m^2`:
///   `T(x) = 330 - 75 x` [K] -> `T probe = T max = T(0) = 330.00 K`, `T min = T(0.20) = 315.00 K`,
///   `T mean = 322.50 K`, `heat inflow left = +150.0 W`, `heat inflow right = -150.0 W`.
/// - Hidden true boundary flux `q_wall* = 4000 W/m^2` (generating exact synthetic interior sensors):
///   `T*(x) = 380 - 200 x` [K] -> hot wall `T*(0) = 380.00 K`, cold wall `T*(0.20) = 340.00 K`,
///   thermocouples at `x = [0.03, 0.07, 0.11, 0.15, 0.18] m` read `[374.0, 366.0, 358.0, 350.0, 344.0] K`
///   (`noise_std = 0.5 K`).
/// - Inverse MAP estimate (`omp-cli inverse inverse_heat_wall_flux`, `Auto` -> regularized MAP Gauss-Newton
///   on the 2D FEM model with broad Gaussian prior `N(2500, 3000^2)`):
///   recovers `q_wall = 3999.96 +/- 15.06 W/m^2` (95% Student-t CI `[3958.1, 4041.8] W/m^2`),
///   reconstructing the inaccessible hot wall temperature `T(0) = 380.00 K` to `< 0.002%`.
pub fn build() -> Project {
    let mut b = B::new(
        "Inverse wall heat flux - steady conduction boundary estimation from interior sensors",
        "Inverse heat conduction (Beck, Blackwell & St. Clair 1985) in a 0.20 m × 0.10 m steel wall \
(k = 20 W/(m·K), PDE Field 2D, Heat conduction, quadratic P2 triangles, h = 0.02 m, Static study). The accessible \
right face (x = 0.20 m) is cooled by convection (h_conv = 100 W/(m²·K), T_inf = 300 K), top and bottom edges are \
insulated, and the inaccessible left face (x = 0 m) receives an unknown inward heat flux [q_wall] [W/m²].\n\n\
The forward model starts at the offset initial guess q_wall = 1500 W/m² so running a standard forward study \
yields T(x) = 330 − 75 x [K] (T probe = T_max = 330.0 K at x = 0, T_min = 315.0 K at x = 0.20 m, T_mean = 322.5 K, \
heat inflow left = +150.0 W, right = −150.0 W).\n\n\
Running the inverse study (`omp-cli inverse inverse_heat_wall_flux`, Method = Auto → regularized MAP Gauss-Newton \
on the 2D FEM solver; ES-MDA is also directly supported) assimilates five exact synthetic interior thermocouple \
readings at y = 0.05 m, x = [0.03, 0.07, 0.11, 0.15, 0.18] m ([374, 366, 358, 350, 344] K, noise_std = 0.5 K) \
generated from the true hidden flux q_wall* = 4000 W/m². Analytic check: T*(x) = T_inf + q_wall*/h_conv + \
(q_wall*/k)(L_x − x) = 380 − 200 x [K]; MAP Gauss-Newton corrects 1500 → 4000.0 ± 15.1 W/m² (95% Student-t CI \
[3958.1, 4041.8] W/m²), recovering the hidden hot-wall temperature T*(0) = 380.0 K to < 0.01%.",
    );

    let wall = b.add(
        "fe_solid",
        "WallSolid",
        140.0,
        180.0,
        &[
            ("physics", ch("Thermal (multiphysics)")),
            ("k", n(20.0)),
            ("rho", n(7850.0)),
            ("cp", n(500.0)),
        ],
    );
    b.set_geom_mesh(
        wall,
        solid_box_asset([0.0, 0.0, 0.0], [0.20, 0.10, 0.05], vec![all_iface("domain")], 0.02),
        ElemShape::Tet4,
        0.02,
        0.02,
        1.3,
    );

    let flux = b.add("th_heat_source", "WallFlux", 260.0, 340.0, &[("P", fc(150.0))]);
    let conv = b.add(
        "th_convection",
        "AmbientConv",
        500.0,
        340.0,
        &[("h", n(100.0)), ("area", n(0.10)), ("Tf", fc(300.0))],
    );

    let pde = b.add(
        "pde_field_2d",
        "HeatedWall",
        380.0,
        180.0,
        &[
            ("shape", ch("Rectangle")),
            ("lx", n(0.20)),
            ("ly", n(0.10)),
            ("element", ch("P2 (Tri6)")),
            ("h", n(0.02)),
            ("depth", n(1.0)),
            ("physics", ch("Heat conduction")),
            ("c", txt("20")),
            ("da", txt("7850 * 500")),
            ("f", txt("0")),
            ("u0", txt("300")),
            ("probe", v3(0.0, 0.05, 0.0)),
            ("bc_left", ch("Neumann (flux)")),
            ("left_val", txt("[q_wall]")),
            ("bc_right", ch("Robin (h, u∞)")),
            ("right_val", txt("300")),
            ("right_q", txt("100")),
            ("bc_bottom", ch("Zero flux")),
            ("bc_top", ch("Zero flux")),
        ],
    );

    b.con(pde, "part", wall, "domain");
    b.con(pde, "thermal", flux, "node");
    b.con(pde, "thermal", conv, "surface");

    b.note(
        60.0,
        40.0,
        "Inverse wall flux: k = 20 W/(m K), right Robin h = 100 W/(m^2 K) to 300 K, unknown left flux [q_wall]. Starts at 1500 W/m^2 (T(0) = 330 K).",
    );
    b.note(
        60.0,
        90.0,
        "5 interior thermocouples at x = 0.03..0.18 m measure T* = 380 - 200x K (true q_wall* = 4000 W/m^2). Run Inverse (Auto / MAP-LM or ES-MDA) to recover q_wall = 4000 +/- 15 W/m^2.",
    );

    b.p.cases.cases = vec![Case::new("Initial guess (q_wall = 1500 W/m^2)")];
    b.p.cases.params = vec![CaseParam {
        name: "q_wall".into(),
        unit: "W/m^2".into(),
        description: "inward heat flux on the inaccessible left wall (initial guess 1500, true 4000)".into(),
        values: vec![1500.0],
    }];

    // Exact analytic interior temperatures at true q_wall* = 4000 W/m^2:
    // T*(x) = 300 + 4000/100 + (4000/20)*(0.20 - x) = 380 - 200*x [K].
    let sensor_pts: [(&str, f64, f64); 5] = [
        ("TC1 (x=0.03 m)", 0.03, 374.0),
        ("TC2 (x=0.07 m)", 0.07, 366.0),
        ("TC3 (x=0.11 m)", 0.11, 358.0),
        ("TC4 (x=0.15 m)", 0.15, 350.0),
        ("TC5 (x=0.18 m)", 0.18, 344.0),
    ];
    let sensors = sensor_pts
        .iter()
        .map(|&(name, x, t_val)| InverseSensor {
            name: name.into(),
            target: SensorTarget::PdeFieldPoint { comp: "HeatedWall".into(), x, y: 0.05 },
            times: vec![0.0],
            values: vec![t_val],
            noise_std: 0.5,
            weight: 1.0,
            unit: "K".into(),
        })
        .collect();

    b.p.inverse = Some(InverseSetup {
        sensors,
        unknowns: vec![InverseUnknown {
            name: "q_wall".into(),
            role: UnknownRole::BoundaryCondition,
            target: UnknownTarget::CaseParam("q_wall".into()),
            lo: 0.0,
            hi: 10000.0,
            initial: Some(1500.0),
            prior_mean: Some(2500.0),
            prior_std: Some(3000.0),
            unit: "W/m^2".into(),
        }],
        known_bcs: vec![],
        pde: None,
        regularization: RegularizationConfig {
            lambda_l2: 1e-4,
            lambda_h1: 0.0,
            use_prior: true,
            discrepancy_check: true,
        },
        settings: InverseSettings {
            method: InverseMethod::Auto,
            max_evals: 80,
            esmda_ensemble: 32,
            esmda_steps: 4,
            seed: 42,
            max_wall_s: 60.0,
            ..Default::default()
        },
    });

    b.p.workflow = Some(WorkflowKind::Inverse);
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}
