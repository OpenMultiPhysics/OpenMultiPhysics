#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Craig-Bampton reduced beam", "After demo_MOD_reduction: a 10 m Euler beam part is reduced with Chrono::Modal (ChModalAssembly, Craig-Bampton, 6 modes) keeping only its two end nodes as boundary nodes. One end is clamped; compare the modal frequencies with the unreduced part (uncheck 'Modal reduction').");
    let beam = b.add("fe_line", "ReducedBeam", 320.0, 200.0, &[("element", ch("Euler beam")), ("wy", n(0.1)), ("wz", n(0.2)), ("E", n(1e9)), ("rho", n(1000.0)), ("beta", n(0.0)), ("reduce", Value::Bool(true)), ("n_modes", i(6)), ("gravity", Value::Bool(false))]);
    b.set_geom(beam, line_asset(vec![[0.0; 3], [10.0, 0.0, 0.0]], vec![], 0.25));
    b.fix(beam, "end A", 120.0, 200.0);
    let s = &mut b.p.study;
    s.kind = StudyKind::Modal;
    s.n_modes = 6;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}
