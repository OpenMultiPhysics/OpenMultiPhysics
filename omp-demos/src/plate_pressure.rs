#![allow(unused_imports)]
use super::*;
use omp_core::geom::{GeomEntityKind, GeomOp, GeomSelector, convert::rect_edge_interfaces};
use omp_core::library::Domain;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Plate under pressure", "A steel plate clamped on all four edges is hit by a 5 ms pressure pulse of 200 Pa (Pressure Load component on the plate surface) and rings down. Check: the 0.5 m square plate (t = 2 mm, E = 210 GPa, D = E t^3 / (12 (1 - nu^2)) = 154 N m) has the clamped fundamental frequency 35.99 / (2 pi a^2) sqrt(D / (rho t)) = 71.95 Hz (Leissa) and a static centre deflection 0.00126 p a^4 / D = 0.102 mm at 200 Pa. Run: ring-down at 72.2 Hz (half period 6.7 ms; 10 x 10 mesh, modal 72.3 Hz) with a first peak of 0.184 mm (the 5 ms pulse is a third of the 13.9 ms period). The pulse is kept at 200 Pa so that the plate stays linear (deflection below a tenth of the thickness): at 2 kPa the membrane stiffening of the larger deflection (w / t about 0.8) raises the frequency to 75 to 78 Hz.");
    let pl = b.add(
        "fe_shell",
        "Panel",
        300.0,
        200.0,
        &[("element", ch("Reissner shell (4-node)")), ("t", n(0.002)), ("E", n(2.1e11)), ("nu", n(0.3)), ("rho", n(7800.0)), ("beta", n(1e-4))],
    );
    let mut ifaces = rect_edge_interfaces([0.25, 0.25], [0.5, 0.5], 0.0, ["edge x0", "edge x1", "edge y0", "edge y1"], Some(Domain::Mech));
    ifaces.push(geom_iface("surface", GeomEntityKind::Face, GeomSelector::All));
    b.set_geom(
        pl,
        shell_asset(vec![geom_union(GeomOp::Rect { center: pv2([0.25, 0.25]), size: pv2([0.5, 0.5]), angle_deg: pnum(0.0) })], ifaces, 0.05),
    );
    b.fix(pl, "edge x0", 120.0, 200.0);
    b.fix(pl, "edge x1", 480.0, 200.0);
    b.fix(pl, "edge y0", 300.0, 360.0);
    b.fix(pl, "edge y1", 300.0, 60.0);
    let pr = b.add("pressure", "Blast", 480.0, 340.0, &[("p", n(200.0)), ("flip", Value::Bool(true)), ("fn", f(FnSpec::Pulse { t_on: 0.0, t_off: 0.005, value: 1.0 }))]);
    b.con(pr, "surface", pl, "surface");
    let s = &mut b.p.study;
    s.t_end = 0.1;
    s.dt = 2e-4;
    s.out_dt = 1e-3;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}
