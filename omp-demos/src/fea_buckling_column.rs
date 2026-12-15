#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new(
        "Euler column buckling (linear buckling)",
        "A 1 m steel column (E = 210 GPa, 10 × 20 mm section, 10 Euler beam elements) clamped at its base and loaded by an axial compressive force of 100 N at its free top end. The linear buckling study (ChBucklingAnalysis: stiffness of the unloaded column, linear static pre-buckling state, stress stiffness Kσ from their difference, then (K₀ + λ·Kσ)·x = 0 by Krylov-Schur) gives the critical load factors. Euler: P_cr = π²·E·I/(4·L²) for a cantilever, I = b·h³/12 = 1.667e-9 m⁴ about the weak axis → P_cr = 863.6 N, load factor λ₁ = 8.636; the next ones are 4·λ₁ = 34.54 (strong axis, I four times larger), 9·λ₁ = 77.72 and 25·λ₁ = 215.9 (second and third weak-axis modes, P_n = (2n − 1)²·P_cr).",
    );
    let col = b.add(
        "fe_line",
        "Column",
        320.0,
        160.0,
        &[("element", ch("Euler beam")), ("wy", n(0.01)), ("wz", n(0.02)), ("E", n(210e9)), ("nu", n(0.3)), ("rho", n(7800.0)), ("gravity", Value::Bool(false))],
    );
    b.set_geom(col, line_asset(vec![[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], vec![], 0.1));
    b.fix(col, "end A", 120.0, 160.0);
    let ld = b.add("force", "Axial load", 520.0, 160.0, &[("dir", v3(0.0, 0.0, -100.0))]);
    b.con(ld, "to", col, "end B");
    b.note(80.0, 40.0, "Reference load: 100 N down at the top. Critical load = load factor × 100 N (Modes tab: load factors and buckling modes).");
    let s = &mut b.p.study;
    s.kind = StudyKind::Buckling;
    s.n_modes = 4;
    s.gravity = [0.0; 3];
    b.p
}
