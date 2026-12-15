#![allow(unused_imports)]
use super::*;
use omp_core::fe::{BoolOp, Feature, Shape};
use omp_core::mag::link::MagInlineRegion;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

fn air_ball(r: f64) -> MagInlineRegion {
    MagInlineRegion {
        id: None,
        name: "air".into(),
        material: "Air".into(),
        features: vec![Feature { op: BoolOp::Union, shape: Shape::Sphere { center: [0.0; 3], r } }],
        sigma: Some(0.0),
        j_src: None,
        pm_dir: None,
        bh_points: None,
        use_total_potential: None,
    }
}

/// Scalar-potential 3D domain with an air ball of radius 0.2 m and a 10 mm mesh.
fn air_domain(b: &mut B, name: &str, x: f32, y: f32) -> u32 {
    let d = b.add(
        "mag_domain_3d",
        name,
        x,
        y,
        &[
            ("solver", ch("Scalar potential (φ_m/φ_r)")),
            ("formulation", ch("Magnetostatic")),
            ("elem", ch("Tet4")),
            ("size", n(0.01)),
            ("air_bc", ch("Dirichlet (grounded)")),
        ],
    );
    b.p.comp_mut(d).unwrap().mag_regions = Some(serde_json::to_string(&vec![air_ball(0.2)]).unwrap());
    d
}

/// Two analytic 3D Biot-Savart source primitives of `mag_winding`, each in its own air ball (`mag_domain_3d`, scalar potential solver):
/// a finite coaxial solenoid and a rectangular loop, with the axial field read by `mag_field_probe` and compared with the closed forms.
///
/// Solenoid (thin sheet, radius R = 40 mm, length L = 200 mm, N = 200 turns, I = 2 A, n = N / L): on the axis, at distance z from the centre,
/// B_z = (mu_0 n I / 2) (cos a1 - cos a2) with cos a1 = (L/2 - z) / sqrt((L/2 - z)^2 + R^2) and cos a2 = -(L/2 + z) / sqrt((L/2 + z)^2 + R^2)
/// (Griffiths, Introduction to Electrodynamics, ex. 5.6; Jackson sec. 5.5): 2.3335 mT at the centre, 2.1955 mT at z = 50 mm, 1.2322 mT at the end face.
///
/// Rectangular loop (half sides a = 50 mm along x and b = 30 mm along y, N I = 50 x 2 A = 100 A turns): summing the finite-wire law of the four sides
/// (B = mu_0 I / (4 pi d) (sin t2 - sin t1) per side, Griffiths ex. 5.5) gives B_z(0) = mu_0 N I sqrt(a^2 + b^2) / (pi a b) = 1.5549 mT at the centre
/// (a square of side s gives 2 sqrt(2) mu_0 I / (pi s)), 1.0843 mT at z = 20 mm and 0.5464 mT at z = 40 mm.
pub fn build() -> Project {
    let mut b = B::new(
        "Coaxial solenoid and rectangular loop - Biot-Savart sources on the axis (3D scalar potential, closed forms)",
        "The two analytic 3D coil primitives of the winding ('Coaxial solenoid' and 'Rect loop' coil shapes), each in its own air ball (radius 0.2 m, Tet4 10 mm, reduced scalar potential, Static study) with field probes on the axis. \
Coaxial solenoid: thin sheet of radius R = 40 mm and length L = 200 mm, N = 200 turns at 2 A (radius = r_outer selects the thin sheet; the winding is split into 8 axial filament loops). Closed form on the axis (Griffiths ex. 5.6, Jackson sec. 5.5): \
B_z = mu_0 n I / 2 (cos a1 - cos a2), n = N / L, which gives 2.3335 mT at the centre (= mu_0 N I / sqrt(L^2 + 4 R^2)), 2.1955 mT at z = 50 mm and 1.2322 mT at the end face z = L/2. Computed: 2.3354 mT (+0.08 %), 2.1904 mT (-0.2 %) and 1.1737 mT (-4.7 %); \
the end face has the steepest field gradient and the probe returns the field of the element that holds the point (piecewise constant on 10 mm elements), so the error there shrinks with the mesh size. \
Rect loop: the attributes 'radius' and 'r_outer' are the half sides a = 50 mm (x) and b = 30 mm (y) of the centre line, 'coil_len' the 2 mm square cross-section of the conductor; 50 turns at 2 A. The four finite wires give B_z(0) = mu_0 N I sqrt(a^2 + b^2) / (pi a b) = 1.5549 mT at the centre \
(a square of side s: 2 sqrt(2) mu_0 I / (pi s)), and 1.0843 mT at z = 20 mm, 0.5464 mT at z = 40 mm (exact sum of the four finite segments). Computed: 1.5630 mT (+0.5 %), 1.0714 mT (-1.2 %), 0.5366 mT (-1.8 %). \
The off-axis components Bx, By stay below 1 % of Bz on the axis. Each domain solves in about 15 s on a laptop.",
    );
    let d_sol = air_domain(&mut b, "SolenoidAir", 420.0, 150.0);
    let d_rect = air_domain(&mut b, "RectLoopAir", 420.0, 400.0);

    let sol = b.add(
        "mag_winding",
        "Solenoid",
        180.0,
        150.0,
        &[
            ("region", txt("air")),
            ("type", ch("Stranded")),
            ("turns", i(200)),
            ("polarity", i(1)),
            ("i_src", f(FnSpec::Const { v: 2.0 })),
            ("coil_shape", ch("Coaxial solenoid")),
            ("center", v3(0.0, 0.0, 0.0)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("radius", n(0.04)),
            ("r_outer", n(0.04)),
            ("coil_len", n(0.2)),
        ],
    );
    let rect = b.add(
        "mag_winding",
        "RectLoop",
        180.0,
        400.0,
        &[
            ("region", txt("air")),
            ("type", ch("Stranded")),
            ("turns", i(50)),
            ("polarity", i(1)),
            ("i_src", f(FnSpec::Const { v: 2.0 })),
            ("coil_shape", ch("Rect loop")),
            ("center", v3(0.0, 0.0, 0.0)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("radius", n(0.05)),
            ("r_outer", n(0.03)),
            ("coil_len", n(0.002)),
        ],
    );
    b.con(sol, "domain", d_sol, "domain");
    b.con(rect, "domain", d_rect, "domain");
    let probes = [
        (d_sol, "SolCentre", 0.0, 650.0, 90.0),
        (d_sol, "SolQuarter", 0.05, 650.0, 150.0),
        (d_sol, "SolEnd", 0.1, 650.0, 210.0),
        (d_rect, "RectCentre", 0.0, 650.0, 340.0),
        (d_rect, "Rect20mm", 0.02, 650.0, 400.0),
        (d_rect, "Rect40mm", 0.04, 650.0, 460.0),
    ];
    for (dom, name, z, x, y) in probes {
        let p = b.add("mag_field_probe", name, x, y, &[("pos", v3(0.0, 0.0, z)), ("component", ch("Bz"))]);
        b.con(p, "domain", dom, "domain");
    }
    b.note(420.0, 40.0, "Thin solenoid: Bz(0) = mu0 N I / sqrt(L^2 + 4 R^2) = 2.3335 mT; rect loop: Bz(0) = mu0 N I sqrt(a^2 + b^2) / (pi a b) = 1.5549 mT.");
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}
