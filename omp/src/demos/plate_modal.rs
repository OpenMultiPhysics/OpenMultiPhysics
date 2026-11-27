#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new(
        "Clamped plate modes",
        "Aluminium plate 0.6 × 0.4 × 4 mm clamped along edge x0 by a Fixed Support (Reissner 4-node shells). Kirchhoff theory: f1 ≈ 0.56/L²·√(D/ρh) ≈ 9.7 Hz (D = Eh³/(12(1−ν²))).",
    );
    let pl = b.add("plate", "Plate", 300.0, 200.0, &[("lx", n(0.6)), ("ly", n(0.4)), ("nx", i(12)), ("ny", i(8)), ("t", n(0.004))]);
    b.fix(pl, "edge x0", 120.0, 200.0);
    let s = &mut b.p.study;
    s.kind = StudyKind::Modal;
    s.n_modes = 8;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}
