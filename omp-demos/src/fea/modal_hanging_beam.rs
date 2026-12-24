use crate::prelude::*;

/// Overhead bracket that holds the beam root: ceiling plate, two hangers and a clamp head. The origin is 0.5 m above
/// the root of the beam.
fn bracket_asset() -> GeometryAsset {
    let cube = |c: [f64; 3], s: [f64; 3]| GeomOp::Box { center: pv3(c), size: pv3(s), rot_deg: pv3([0.0; 3]) };
    let bolt = |x: f64, y: f64| GeomOp::Cylinder { a: pv3([x, y, 0.82]), b: pv3([x, y, 0.77]), radius: pnum(0.04) };
    cad_union(
        "Ceiling bracket",
        vec![
            ("Ceiling plate", cube([0.0, 0.0, 0.86], [0.9, 1.1, 0.08])),
            ("Hanger left", cube([0.0, -0.27, 0.22], [0.36, 0.08, 1.24])),
            ("Hanger right", cube([0.0, 0.27, 0.22], [0.36, 0.08, 1.24])),
            ("Clamp head", cube([0.0, 0.0, -0.4], [0.4, 0.62, 0.2])),
            ("Root plate", cube([0.0, 0.0, -0.485], [0.16, 0.44, 0.03])),
            ("Bolt 1", bolt(-0.34, -0.44)),
            ("Bolt 2", bolt(-0.34, 0.44)),
            ("Bolt 3", bolt(0.34, -0.44)),
            ("Bolt 4", bolt(0.34, 0.44)),
        ],
    )
}

/// A beam hanging under its own weight: modal analysis about the pre-stressed state, with modal damping.
pub fn build() -> Project {
    let mut b = B::new(
        "Hanging beam - pre-stressed modes with damping (modal preload)",
        "A 6 m Euler beam (0.05 x 0.3 m section, E = 100 MPa, rho = 1000 kg/m3, Rayleigh damping alpha = 0.001 1/s, beta = 1e-5 s) hangs from a fixed overhead bracket and carries its own weight, so it is in tension (T = rho A g s at a distance s above the free end, up to 882 N at the clamp). The modal study linearizes about the static gravity state ('Modal preload': geometric stiffness of that tension) and reports the damped modes ('Damped modes': complex eigenvalues of the Rayleigh-damped system). Check: without preload the weak-axis cantilever frequency is the Euler-Bernoulli value 1.875^2 / (2 pi L^2) sqrt(E I / (rho A)) = 0.0709 Hz (EI = 312.5 N m2); the tension stiffens the beam like a hanging chain to f1 = 0.2615 Hz, f2 = 0.737 Hz, f3 = 1.585 Hz in the weak bending plane (a Ritz solution of the beam with variable tension T(s) and a clamped top: 0.2617, 0.7406, 1.599 Hz; the chain without bending stiffness gives j0,1 / (4 pi) sqrt(g / L) = 0.2447 Hz) and 0.4956 Hz for the first strong-plane mode. The damping ratio is zeta = alpha / (2 omega) + beta omega / 2 = 3.1e-4 at f1 (run: 0.0003).",
    );
    let base = b.add(
        "body",
        "Base",
        80.0,
        160.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(800.0)),
            ("inertia", v3(1600.0 / 3.0, 1000.0 / 3.0, 1000.0 / 3.0)),
            ("pos", v3(0.0, 0.0, 0.5)),
        ],
    );
    b.set_geom(base, bracket_asset());
    b.fix(base, "frame", 80.0, 300.0);
    let beam = b.add(
        "fe_line",
        "Beam",
        320.0,
        160.0,
        &[
            ("element", ch("Euler beam")),
            ("wy", n(0.05)),
            ("wz", n(0.3)),
            ("E", n(100e6)),
            ("nu", n(0.31)),
            ("rho", n(1000.0)),
            ("alpha", n(0.001)),
            ("beta", n(1e-5)),
            ("gravity", Value::Bool(true)),
        ],
    );
    b.set_geom(beam, line_asset(vec![[0.0, 0.0, 0.0], [0.0, 0.0, -6.0]], vec![], 6.0 / 20.0));
    b.con(beam, "end A", base, "frame");
    let s = &mut b.p.study;
    s.kind = StudyKind::Modal;
    s.n_modes = 6;
    s.damped_modal = true;
    s.modal_preload = true;
    s.gravity = [0.0, 0.0, -9.81];
    b.p
}
