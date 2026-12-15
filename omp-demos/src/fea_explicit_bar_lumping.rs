#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

/// Axial wave in a steel bar under the explicit Leapfrog integrator with diagonal mass lumping.
///
/// Bar 1 × 0.05 × 0.05 m (Hexa 8 corotational, 40 × 2 × 2 elements, E = 210 GPa, ρ = 7800 kg/m³, no Rayleigh damping), clamped at
/// x = 0, a force of 10 kN along +x applied to the tip face at t = 0 and held. One-dimensional wave theory:
/// c = sqrt(E/ρ) = 5189 m/s, the tip displacement is a triangle wave of period 4 L/c = 0.7709 ms between 0 and 2 P L/(E A) =
/// 3.81e-5 m (twice the static value P L/(E A) = 1.905e-5 m), first peak at 2 L/c = 0.3854 ms.
pub fn build() -> Project {
    let (l, h, p) = (1.0f64, 0.05f64, 1.0e4f64);
    let (e, rho) = (2.1e11f64, 7800.0f64);
    let c = (e / rho).sqrt();
    let mut b = B::new(
        "Axial wave in a bar - explicit Leapfrog with diagonal mass lumping",
        &format!(
            "A steel bar (1 × 0.05 × 0.05 m, Hexa 8 corotational, 40 × 2 × 2 elements, E = 210 GPa, ρ = 7800 kg/m³, no Rayleigh damping) is clamped at x = 0 and loaded at its tip face by a 10 kN force along +x that is applied at t = 0 and held. The study uses the explicit Leapfrog integrator with 'Diagonal lumping' of the mass matrix, so each step needs no linear solve (the Run Setup values ck = 1000, cr = 0 are unused here: the model has no penalty constraints, the root nodes are fixed exactly; Rayleigh β = 0 is required for explicit runs, since stiffness-proportional damping lowers the stable step to about 2/(β·ω²)), at a step of 2 µs (the Courant limit of the mesh, h/c = {:.1} µs, is 4.8 µs). \
             Analytic check (one-dimensional wave theory): c = sqrt(E/ρ) = {:.0} m/s; the tip displacement is a triangle wave of period 4L/c = {:.4} ms between 0 and 2PL/(EA) = {:.3e} m, i.e. twice the static value PL/(EA) = {:.3e} m, with the first peak at 2L/c = {:.4} ms. Measured (tip mean displacement x): peaks 1.95 to 1.97 times the static value (a little under 2: the mesh smooths the wavefront), period 0.7712 ms from the first to the fourth peak (+0.04 %). \
             Lumped and consistent mass: for the corotational Hexa 8 element Chrono's element mass matrix is already diagonal (a lumped nodal mass V ρ/8), so switching 'Diagonal lumping' off gives the same history to 11 digits, but the integrator then solves a linear system every step: 2.5 s against 26 s for the 1600 steps of this run (0.6 s against 3.5 s on a 20 × 1 × 1 mesh, which gives the same period, 0.7699 ms); with lumping the explicit integrator needs only the nodal masses. Elements with a full mass matrix, such as Hexa ANCF 3813, are lumped with the mass-preserving HRZ scaling of the diagonal, so their lumped period stays within about 1 % of the consistent-mass one (0.766 ms, -0.6 % against theory); lumping is exact for elements whose mass matrix is already diagonal (Hexa 8 / Tetra 4 corotational, Euler beam, truss).",
            0.025 / c * 1e6,
            c,
            4.0 * l / c * 1e3,
            2.0 * p * l / (e * h * h),
            p * l / (e * h * h),
            2.0 * l / c * 1e3
        ),
    );
    let bar = b.add(
        "fe_solid",
        "Bar",
        340.0,
        200.0,
        &[("element", ch("Hexa 8 (corotational)")), ("E", n(e)), ("nu", n(0.3)), ("rho", n(rho)), ("beta", n(0.0)), ("gravity", Value::Bool(false))],
    );
    b.set_geom_mesh(
        bar,
        solid_box_asset([0.0; 3], [l, h, h], vec![plane_iface("root", [0.0; 3], [1.0, 0.0, 0.0]), plane_iface("tip", [l, 0.0, 0.0], [1.0, 0.0, 0.0])], 0.025),
        ElemShape::Hex8,
        0.025,
        0.025,
        1.3,
    );
    b.fix(bar, "root", 120.0, 200.0);
    let load = b.add("force", "TipLoad", 640.0, 200.0, &[("dir", v3(p, 0.0, 0.0))]);
    b.con(load, "to", bar, "tip");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.integrator = Integrator::Leapfrog;
    s.explicit_lumping = true;
    s.explicit_ck = 1000.0;
    s.explicit_cr = 0.0;
    s.gravity = [0.0; 3];
    s.t_end = 3.2e-3;
    s.dt = 2e-6;
    s.out_dt = 5e-6;
    b.p
}
