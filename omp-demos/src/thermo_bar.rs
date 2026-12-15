#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new(
        "Thermo-elastic bar heating",
        "Chrono FEA multiphysics (after demo_FEA_multiphysics): a steel bar clamped and held at 293 K at x = 0 receives a heat flux of 50 kW/m² on face x1 and convects to air (h = 25 W/m²K) on its top face. Thermal expansion makes it grow. All conditions are separate boundary-condition components.",
    );
    let bar = b.add(
        "fe_solid",
        "Bar",
        400.0,
        200.0,
        &[("physics", ch("Thermo-elastic (multiphysics)")), ("element", ch("Hexa 8 (corotational)")), ("T0", n(293.0)), ("gravity", Value::Bool(false))],
    );
    b.set_geom_mesh(
        bar,
        solid_box_asset(
            [0.0; 3],
            [0.2, 0.04, 0.04],
            vec![plane_iface("face x0", [0.0; 3], [1.0, 0.0, 0.0]), plane_iface("face x1", [0.2, 0.0, 0.0], [1.0, 0.0, 0.0]), plane_iface("face z1", [0.0, 0.0, 0.04], [0.0, 0.0, 1.0])],
            0.02,
        ),
        ElemShape::Hex8,
        0.02,
        0.02,
        1.3,
    );
    b.fix(bar, "face x0", 160.0, 120.0);
    let t = b.add("temperature_bc", "RootTemperature", 160.0, 280.0, &[("T", f(FnSpec::Const { v: 293.0 }))]);
    b.con(t, "surface", bar, "face x0");
    let q = b.add("heat_flux_bc", "Heater", 640.0, 200.0, &[("q", f(FnSpec::Const { v: 5.0e4 }))]);
    b.con(q, "surface", bar, "face x1");
    let h = b.add("convection_bc", "AirCooling", 400.0, 40.0, &[("h", n(25.0)), ("Tinf", f(FnSpec::Const { v: 293.0 }))]);
    b.con(h, "surface", bar, "face z1");
    let s = &mut b.p.study;
    s.t_end = 600.0;
    s.dt = 2.0;
    s.out_dt = 10.0;
    s.integrator = Integrator::EulerImplicit;
    s.max_iters = 20;
    // residuals of the heat equation are in W: the default absolute tolerance (1e-10) is never met and every step
    // would use all iterations
    s.tol = 1e-6;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}
