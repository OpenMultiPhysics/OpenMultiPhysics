//! Self-weight of FE line parts: a horizontal cantilever carrying its own weight needs the support force Fz = m·g and the
//! moment My = -m·g·L/2 (statics, uniform weight; the moment is negative because the support resists the sag).
//!
//! Beam L = 1 m, 0.02 × 0.02 m section, E = 2e11 Pa, ρ = 7800 kg/m³ (m = 3.12 kg, m·g = 30.607 N), g = 9.81 m/s², element
//! size 0.1 m, nonlinear statics. The Fixed Support reaction channels are the force the support exerts on the part, so
//! the reaction must carry the whole weight whatever the element.
//!   - `beam_gravity_support_reaction`: Euler, IGA (Cosserat rod) and Timoshenko beams; tolerance 1e-3 on Fz and My (the
//!     runs gave 30.6072 N and -15.3036 N·m, exact to the printed digits).
//!   - `ancf_beam_support_reaction_carries_the_full_weight`: ANCF beam 3243. The run gave Fz = 29.077 N, 5.0 % = 1/(2·10)
//!     low for 10 elements (ANCF 3333: 1.7 % low for 10 elements, 0.83 % for 20): the reaction of a fixed ANCF node omits
//!     the weight share of that node itself, which goes straight into the support (the same mechanism that the solid
//!     tests in `multiphysics_gravity` accept as 1 - 1/(2·nz)). Statics requires the support to carry m·g, so the
//!     correct assertion is kept at a 1 % tolerance and is expected to fail until the reaction is completed; it is a
//!     known open issue in the ANCF nodal-weight reaction recovery, not a tolerance to widen.

use crate::common::*;

const L: f64 = 1.0;
const W: f64 = 0.02;
const RHO: f64 = 7800.0;
const G: f64 = 9.81;

fn weight_reaction(element: &str) -> CaseResult {
    let mut bld = B::new("self weight", "");
    let bm = bld.add(
        "fe_line",
        "Beam",
        300.0,
        100.0,
        &[
            ("element", ch(element)),
            ("size", n(0.1)),
            ("min_size", n(0.1)),
            ("wy", n(W)),
            ("wz", n(W)),
            ("E", n(2e11)),
            ("nu", n(0.0)),
            ("rho", n(RHO)),
            ("gravity", b(true)),
        ],
    );
    bld.set_fe(bm, line(vec![[0.0; 3], [L, 0.0, 0.0]], vec![]));
    let root = bld.add("fixed_support", "Root", 100.0, 100.0, &[]);
    bld.con(root, "to", bm, "end A");
    let mut p = bld.p;
    static_study(&mut p);
    p.study.gravity = [0.0, 0.0, -G];
    run(&p, 0)
}

#[test]
fn beam_gravity_support_reaction() {
    let weight = RHO * W * W * L * G;
    let mut fails = vec![];
    for el in ["Euler beam", "IGA beam (Cosserat rod)", "Tapered Timoshenko beam"] {
        let r = weight_reaction(el);
        let (fz, my) = (last(&r, "Root", "reaction Fz"), last(&r, "Root", "reaction Ty"));
        if rel(fz, weight) >= 1e-3 {
            fails.push(format!("{el}: support force Fz = {fz:.4} N vs m·g = {weight:.4} N"));
        }
        if rel(my, -0.5 * weight * L) >= 1e-3 {
            fails.push(format!("{el}: support moment My = {my:.4} N·m vs -m·g·L/2 = {:.4} N·m", -0.5 * weight * L));
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}

#[test]
fn ancf_beam_support_reaction_carries_the_full_weight() {
    let weight = RHO * W * W * L * G;
    let r = weight_reaction("ANCF beam 3243");
    let fz = last(&r, "Root", "reaction Fz");
    assert!(
        rel(fz, weight) < 0.01,
        "ANCF beam 3243: support force Fz = {fz:.4} N vs m·g = {weight:.4} N ({:.2} % off)",
        100.0 * (fz / weight - 1.0)
    );
}
