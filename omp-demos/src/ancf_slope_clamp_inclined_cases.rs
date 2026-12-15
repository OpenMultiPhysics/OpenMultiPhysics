#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, FnSpec, Integrator, Project, StudyKind, Value};

/// Tip displacement of a cantilever of weight per length `w`, bending stiffness `ei` and length `l`, clamped at the angle `theta` below the
/// horizontal: the component of the weight normal to the axis, w cos(theta), bends it by w cos(theta) L^4 / (8 EI) in the normal direction.
pub fn tip_displacement(w: f64, ei: f64, l: f64, theta: f64) -> (f64, f64) {
    let dn = w * l.powi(4) / (8.0 * ei);
    (-dn * theta.sin() * theta.cos(), -dn * theta.cos().powi(2))
}

/// An ANCF cable clamped at 30 deg below the horizontal with the slope clamp, as cases 'Direction (absolute)' and 'Current slope'.
pub fn build() -> Project {
    let theta = 30.0_f64.to_radians();
    let d = 0.04;
    let w = 1000.0 * std::f64::consts::PI / 4.0 * d * d * 9.81;
    let ei = 2e8 * std::f64::consts::PI * d.powi(4) / 64.0;
    let (dx, dz) = tip_displacement(w, ei, 1.0, theta);
    let mut b = B::new(
        "ANCF cable clamped at an inclined slope (slope clamp, absolute direction)",
        &format!(
            "An ANCF cable (d = 40 mm, E = 200 MPa, rho = 1000 kg/m^3, L = 1 m, EI = {ei:.1} N m^2, weight per length w = {w:.2} N/m) lies 30 deg below the horizontal. A Fixed Support (position only, rotation free) pins its end A and a Slope Clamp (ChLinkNodeSlopeFrame) holds the slope of that node: case 'Direction (absolute)' imposes the direction (cos 30 deg, 0, -sin 30 deg) given in the world frame, case 'Current slope' keeps the slope the node has at the start, which is the same here because the cable starts along that direction, so both cases must agree. Static analysis (linear) under gravity. Check: the component of the weight normal to the cable, w cos(theta), bends it like a cantilever, so the tip moves by delta = w cos(theta) L^4 / (8 EI) = {:.4} m normal to the axis, i.e. dx = -delta sin(theta) = {dx:.4} m and dz = -delta cos(theta) = {dz:.4} m (Euler-Bernoulli beam theory, small deflections). Run (both cases): dx = -0.0266 m (+0.1 %), dz = -0.0461 m (+0.2 %). A nonlinear static run differs by about 5 % in dz from the geometric stiffening of the 6 % sag.",
            -dz / theta.cos()
        ),
    );
    let c = b.add("fe_line", "Cable", 300.0, 200.0, &[("element", ch("ANCF cable")), ("d", n(d)), ("E", n(2e8)), ("rho", n(1000.0))]);
    b.set_geom(c, line_asset(vec![[0.0, 0.0, 0.0], [theta.cos(), 0.0, -theta.sin()]], vec![], 0.05));
    let pin = b.add("fixed_support", "Pin", 300.0, 340.0, &[("crx", Value::Bool(false)), ("cry", Value::Bool(false)), ("crz", Value::Bool(false))]);
    b.con(pin, "to", c, "end A");
    let sc = b.add("slope_clamp", "Slope clamp", 100.0, 200.0, &[("dir_mode", Value::Param("dir_mode".into())), ("dir", v3(theta.cos(), 0.0, -theta.sin()))]);
    b.con(sc, "to", c, "end A");
    b.p.cases.cases = vec![Case { name: "Direction (absolute)".into(), active: true }, Case { name: "Current slope".into(), active: true }];
    b.p.cases.choice_params = vec![ChoiceCaseParam { name: "dir_mode".into(), description: "slope clamp direction mode".into(), options: vec!["Current slope".into(), "Direction (absolute)".into()], values: vec!["Direction (absolute)".into(), "Current slope".into()] }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.static_nonlinear = false;
    b.p
}
