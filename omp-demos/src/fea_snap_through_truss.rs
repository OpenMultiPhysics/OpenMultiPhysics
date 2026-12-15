#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new(
        "Snap-through of a shallow truss (arc-length)",
        "A shallow two-bar (von Mises) truss of steel truss bars (E = 210 GPa, d = 10 mm, EA = 16.49 MN): supports at x = ±1 m, apex 0.1 m high, a reference load of 5 kN down at the apex. A Static study with arc-length continuation (ChStaticArcLengthAnalysis, Crisfield) scales the load by a load factor λ and follows the equilibrium path through the limit point, the unstable branch with negative load and the inverted truss, up to λ = 2. Exact path, with w the apex deflection and L = √(a² + (h − w)²): P(w) = 2·EA·(h − w)·(1/L − 1/L₀). The limit point is at L³ = a²·L₀: w = 42.4 mm, P_lim = 6.285 kN (λ = 1.257); the load returns to 0 at w = 2h = 0.2 m and reaches 10 kN (λ = 2) at w = 0.2226 m. Load control cannot pass the limit point.",
    );
    let tr = b.add("fe_line", "Truss", 320.0, 200.0, &[("element", ch("Truss bar")), ("d", n(0.01)), ("E", n(2.1e11)), ("gravity", Value::Bool(false))]);
    // one bar element per bar (an intermediate pin node of a bar would have no transverse stiffness)
    b.set_geom(tr, line_asset(vec![[-1.0, 0.0, 0.0], [0.0, 0.0, 0.1], [1.0, 0.0, 0.0]], vec![near_iface("apex", [0.0, 0.0, 0.1])], 1.5));
    b.fix(tr, "end A", 120.0, 120.0);
    b.fix(tr, "end B", 120.0, 280.0);
    // a plane truss: the bars carry no load out of their plane, so the apex is held in y
    let pl = b.add("fixed_support", "In-plane guide", 520.0, 300.0, &[("cx", Value::Bool(false)), ("cz", Value::Bool(false)), ("crx", Value::Bool(false)), ("cry", Value::Bool(false)), ("crz", Value::Bool(false))]);
    b.con(pl, "to", tr, "apex");
    let ld = b.add("force", "Apex load", 520.0, 120.0, &[("dir", v3(0.0, 0.0, -5000.0))]);
    b.con(ld, "to", tr, "apex");
    b.note(80.0, 40.0, "Time axis = converged point of the path; channel 'study / load factor' against 'apex displacement z' traces the snap-through.");
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.static_nonlinear = true;
    s.static_continuation = omp_core::model::StaticContinuation::ArcLength;
    s.arc_lambda_end = 2.0;
    s.arc_dlambda = 0.05;
    s.arc_steps = 200;
    s.gravity = [0.0; 3];
    b.p
}
