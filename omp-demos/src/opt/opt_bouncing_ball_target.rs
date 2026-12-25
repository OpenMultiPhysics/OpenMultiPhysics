//! Parametric launch-velocity optimization of a bouncing rigid sphere hitting a second-bounce target.
use crate::prelude::*;
use BoolOpOrMod::{Subtract, Union};
use omp_core::opt::schema::{CmpOp, Constraint, DesignVar, DoeSampler, Objective, OptGoal, OptMethod, OptSettings, OptSetup, SurrogateConfig, SurrogateKind, VarKind};

/// Target pad on the floor: a base disc with a raised ring and centre spot, centred on the body frame.
fn target_pad_asset() -> GeometryAsset {
    let cyl =
        |z0: f64, z1: f64, r: f64| GeomOp::Cylinder { a: pv3([0.0, 0.0, z0]), b: pv3([0.0, 0.0, z1]), radius: pnum(r) };
    cad_csg(
        "TargetPad",
        vec![
            ("Base disc", Union, cyl(-0.002, 0.0, 0.22)),
            ("Outer ring", Union, cyl(-0.001, 0.002, 0.16)),
            ("Ring bore", Subtract, cyl(0.0, 0.01, 0.12)),
            ("Centre spot", Union, cyl(-0.001, 0.002, 0.05)),
        ],
    )
}

/// Stand with a shallow cup under a ball of radius `r` released at height `z0`.
fn launch_stand_asset(z0: f64, r: f64) -> GeometryAsset {
    let cyl = |za: f64, zb: f64, rad: f64| GeomOp::Cylinder {
        a: pv3([0.0, 0.0, za]),
        b: pv3([0.0, 0.0, zb]),
        radius: pnum(rad),
    };
    let top = z0 - r;
    cad_csg(
        "LaunchStand",
        vec![
            ("Base plate", Union, cyl(0.0, 0.02, 0.15)),
            ("Post", Union, cyl(0.01, top - 0.015, 0.025)),
            ("Cup", Union, cyl(top - 0.025, top + 0.02, 0.055)),
            ("Ball seat", Subtract, GeomOp::Sphere { center: pv3([0.0, 0.0, z0]), radius: pnum(r + 0.001) }),
        ],
    )
}

/// Optimization of a bouncing rigid sphere's initial launch velocity `(vx0, vz0)` so that its
/// second bounce lands on a specified floor target `x_target = 3.50 m` at `t_target = 1.40 s`.
///
/// Analytic parabolic + Newton restitution check (`g = 9.81 m/s²`, sphere radius `r = 0.05 m`,
/// release center `z₀ = 1.05 m` so clearance `h₀ = 1.00 m`, restitution `e = 0.70`, frictionless floor):
/// - First impact speed `v₁ = √(vz0² + 2 g h₀)`, time `t₁ = (vz0 + v₁)/g`.
/// - Rebound arc duration `Δt₁₂ = 2 e v₁ / g`, so second bounce time is
///   `t₂(vz0) = (vz0 + (1 + 2 e)·√(vz0² + 2 g h₀)) / g` and coordinate `x₂ = vx0 · t₂(vz0)`.
/// - Solving `t₂(vz0*) = 1.40 s` gives `vz0* = 2.0350 m/s` (`t₁* = 0.7043 s`, `Δt₁₂* = 0.6957 s`,
///   first rebound peak `z_peak1* = 0.6434 m`, launch apex `z_apex* = 1.2611 m <= 1.50 m`), and
///   `x₂* = 3.50 m` gives `vx0* = 3.50 / 1.40 = 2.5000 m/s` (first bounce at `x₁* = 1.761 m`).
pub fn build() -> Project {
    let g: f64 = 9.81;
    let r = 0.05;
    let h0 = 1.00;
    let z0 = h0 + r;
    let e = 0.70;
    let x_target = 3.50;
    let t_target = 1.40;

    // Exact analytic solution for t2(vz0) = t_target:
    // (1 + 2e)*sqrt(vz0^2 + 2 g h0) = g*t_target - vz0
    let k = 1.0 + 2.0 * e;
    let c = g * t_target;
    let qa = k * k - 1.0;
    let qb = 2.0 * c;
    let qc = k * k * 2.0 * g * h0 - c * c;
    let vz0_star = (-qb + (qb * qb - 4.0 * qa * qc).sqrt()) / (2.0 * qa);
    let vx0_star = x_target / t_target;
    let v1_star = (vz0_star * vz0_star + 2.0 * g * h0).sqrt();
    let t1_star = (vz0_star + v1_star) / g;
    let x1_star = vx0_star * t1_star;
    let z_peak1_star = r + (e * v1_star).powi(2) / (2.0 * g);
    let z_apex_star = z0 + vz0_star * vz0_star / (2.0 * g);

    let mut b = B::new(
        "Bouncing ball launch velocity optimization - second-bounce target",
        &format!(
            "A 0.5 kg rigid sphere (radius r = {r:.2} m, Hertz SMC contact with E = 20 MPa, restitution e = {e:.2}, \
             zero friction) launches from (0, 0, {z0:.2}) m (clearance h₀ = {h0:.2} m above a smooth horizontal \
             floor at z = 0) with parameterized initial velocity ([vx0], 0, [vz0]). Bayesian optimization tunes \
             [vx0] ∈ [1.0, 4.5] m/s and [vz0] ∈ [0.5, 3.5] m/s to minimize squared distance to the target pad \
             at ({x_target:.2}, 0, {r:.2}) m at t₂ = {t_target:.2} s (inside this velocity box, bounce 1 always \
             occurs in 0.50..0.94 s and bounce 3 after 1.58 s, so touching the floor at {t_target:.2} s uniquely \
             selects the second bounce) subject to ceiling clearance z_max ≤ 1.50 m. Analytic parabolic + \
             restitution check: t₂(vz0) = [vz0 + (1 + 2e)√(vz0² + 2gh₀)]/g = {t_target:.2} s yields \
             vz0* = {vz0_star:.4} m/s (first impact at t₁ = {t1_star:.4} s, x₁ = {x1_star:.3} m, first rebound \
             peak z_peak1 = {z_peak1_star:.3} m, launch apex {z_apex_star:.3} m) and vx0* = x_target / t₂ = \
             {vx0_star:.4} m/s. Nominal case is seeded at the analytic optimum (finite ~4 ms Hertz contact \
             duration shifts t₂ slightly relative to instantaneous impact).",
        ),
    );

    let floor = b.add(
        "floor",
        "Floor",
        300.0,
        340.0,
        &[("friction", n(0.0)), ("restitution", n(1.0)), ("young", n(2.0e7))],
    );
    b.set_geom(floor, box_asset("Floor", [2.5, 0.0, -0.05], [7.0, 2.0, 0.10], [0.0; 3]));

    let ball = b.add(
        "body",
        "Ball",
        180.0,
        140.0,
        &[
            ("mass", n(0.5)),
            ("pos", v3(0.0, 0.0, z0)),
            ("vel", Value::Param("vx0; 0; vz0".into())),
            ("collide", Value::Bool(true)),
            ("friction", n(0.0)),
            ("restitution", n(e)),
            ("young", n(2.0e7)),
        ],
    );
    b.set_geom(ball, sphere_asset("Ball", [0.0; 3], r));

    let target = b.add(
        "body",
        "TargetPad",
        420.0,
        140.0,
        &[
            ("fixed", Value::Bool(true)),
            ("mass", n(1.0)),
            ("pos", v3(x_target, 0.0, 0.002)),
            ("collide", Value::Bool(false)),
        ],
    );
    b.set_geom(target, target_pad_asset());

    // Drawn only (no contact): the stand that holds the ball at its release point.
    let stand = b.add(
        "body",
        "LaunchStand",
        60.0,
        340.0,
        &[
            ("fixed", Value::Bool(true)),
            ("mass", n(1.0)),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("collide", Value::Bool(false)),
        ],
    );
    b.set_geom(stand, launch_stand_asset(z0, r));

    b.add("energy_probe", "Energy", 560.0, 340.0, &[]);

    b.p.cases.cases = vec![Case::new("Nominal")];
    b.p.cases.params = vec![
        CaseParam { name: "vx0".into(), unit: "m/s".into(), description: "initial horizontal launch velocity".into(), values: vec![vx0_star] },
        CaseParam { name: "vz0".into(), unit: "m/s".into(), description: "initial vertical launch velocity".into(), values: vec![vz0_star] },
    ];
    b.p.opt = Some(OptSetup {
        vars: vec![
            DesignVar { param: "vx0".into(), kind: VarKind::Continuous { lo: 1.0, hi: 4.5, log_scale: false }, unit: "m/s".into(), initial: Some(1.8) },
            DesignVar { param: "vz0".into(), kind: VarKind::Continuous { lo: 0.5, hi: 3.5, log_scale: false }, unit: "m/s".into(), initial: Some(1.2) },
        ],
        objectives: vec![Objective {
            name: "Second-bounce target miss".into(),
            expr: format!(
                "pow(at_time(\"Ball.position x\", {t_target:.2}) - {x_target:.2}, 2) + 4.0 * pow(at_time(\"Ball.position z\", {t_target:.2}) - {r:.2}, 2)"
            ),
            goal: OptGoal::Minimize,
            weight: 1.0,
            unit: "m²".into(),
        }],
        constraints: vec![Constraint {
            name: "Ceiling clearance <= 1.50 m".into(),
            expr: "max(\"Ball.position z\")".into(),
            op: CmpOp::Le,
            limit: 1.50,
            tol: 0.0,
        }],
        settings: OptSettings {
            method: OptMethod::BayesianOpt,
            doe_sampler: DoeSampler::MaximinLhs,
            doe_samples: 8,
            max_evals: 24,
            surrogate: SurrogateConfig { kind: SurrogateKind::GpMatern52, ..Default::default() },
            ..Default::default()
        },
    });

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1.60;
    s.dt = 2e-4;
    s.out_dt = 5e-3;
    s.gravity = [0.0, 0.0, -g];
    s.solver_qr = false;
    b.p
}
