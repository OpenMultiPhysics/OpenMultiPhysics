#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::geom::{GeomEntityKind, GeomInterfaceDef, GeomSelector};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

/// A clamped IGA beam under its own weight, propped by a sliding sleeve: the sleeve reaction of a propped cantilever.
pub fn build() -> Project {
    let mut b = B::new(
        "Beam sleeve - cantilever propped by a sliding outlet",
        "A 1 m steel beam (20 x 20 mm, rho = 7800 kg/m3, E = 200 GPa, IGA Cosserat rod, cubic B-spline) is clamped at x = 0, loaded by its own weight q = rho A g = 30.61 N/m and passes through a sleeve (a frictionless 'Beam Sleeve' outlet fixed in space) 0.75 m from the clamp. The sleeve lets the beam slide along its axis but holds the beam's transverse position and slope on the outlet axis, which makes the beam a cantilever propped at a = 0.75 m with an overhang. Check (Euler-Bernoulli beam theory: the deflection at the prop of the clamped beam under q equals that caused by the prop reaction): R = q (6 L^2 - 4 L a + a^2) / (8 a) = 18.17 N, the clamp carries the rest of the weight, q L - R = 12.43 N. Run: the sleeve reaction is 17.94 N (1.3 % below the Euler-Bernoulli value; 10 cubic elements of 0.1 m). Static nonlinear solution.",
    );
    let rod = b.add(
        "fe_line",
        "Rod",
        320.0,
        200.0,
        &[
            ("element", ch("IGA beam (Cosserat rod)")),
            ("order", i(3)),
            ("wy", n(0.02)),
            ("wz", n(0.02)),
            ("ydir", v3(0.0, 1.0, 0.0)),
            ("E", n(2e11)),
            ("nu", n(0.0)),
            ("rho", n(7800.0)),
        ],
    );
    let mut asset = line_asset(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        vec![
            near_iface("root", [0.0, 0.0, 0.0]),
            GeomInterfaceDef { name: "span".into(), entity_kind: GeomEntityKind::Line, selectors: vec![GeomSelector::All], surface_only: false, frame_axis: None, default_domain: None },
        ],
        0.1,
    );
    asset.name = "Rod".into();
    b.set_geom(rod, asset);
    b.fix(rod, "root", 120.0, 200.0);
    let sleeve = b.add("beam_sleeve", "Sleeve", 560.0, 200.0, &[("pos", v3(0.75, 0.0, 0.0))]);
    b.con(sleeve, "beam", rod, "span");
    let support = b.add("ground", "Frame", 760.0, 200.0, &[]);
    b.con(sleeve, "body", support, "frame");
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.static_nonlinear = true;
    s.gravity = [0.0, 0.0, -9.81];
    s.solver_qr = false;
    b.p
}
