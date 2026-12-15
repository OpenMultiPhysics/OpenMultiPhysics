#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

/// Thin steel plate 100 x 100 x 10 mm, clamped on one face and pulled through its other face by 100 kN:
/// once through a rigid (RBE2) coupling, once through a distributing (RBE3) coupling. With a rigid face
/// and a clamped root no cross-section can contract, so a plate this thin is in uniaxial strain and its
/// stiffness is the constrained modulus M = E (1 - nu) / ((1 + nu) (1 - 2 nu)): delta = P t / (M A).
pub fn build() -> Project {
    let (t, h, p, e, nu) = (0.01f64, 0.1f64, 1.0e5f64, 2.1e11f64, 0.3f64);
    let m = e * (1.0 - nu) / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let d_rigid = p * t / (m * h * h);
    let d_free = p * t / (e * h * h);
    let mut b = B::new(
        "Rigid (RBE2) vs distributing (RBE3) coupling of a thin plate",
        &format!(
            "Two identical steel plates (100 × 100 × 10 mm, Hexa 8 corotational, one element across the thickness, 10 × 10 across the face; E = 210 GPa, ν = 0.3), each clamped on its root face and pulled in +x by 100 kN (10 MPa) applied to a reference body at the centre of the tip face. \
             'PlateRigid' is coupled through an RBE2 (Rigid Coupling, CM = 123456): the tip face moves as one rigid face with the reference body, so the section cannot contract sideways. The clamped root cannot either, so the thin plate is in uniaxial strain and its stiffness is the constrained modulus M = E(1 − ν)/((1 + ν)(1 − 2ν)) = {:.1} GPa: δ = P t/(M A) = {:.4e} m. \
             'PlateFree' is pulled through an RBE3 (Distributing Coupling), which hands 1/n of the force to each tip node and leaves the face free to contract: it is softer, close to the free-bar value P t/(E A) = {:.4e} m (a few percent more because the clamped root still restrains the plate). \
             Measured: RBE2 3.5374e-7 m (equal to the constrained-modulus value to 4 digits), RBE3 4.931e-7 m, so the rigid coupling cuts the deflection by 28 % (the plate is 39 % stiffer). On a slender bar the difference vanishes (tip deflection of the 1 m cantilever of 'Cantilever loaded through an RBE3 coupling': RBE3 −2.93881 mm, RBE2 −2.93878 mm). \
             Try CM = 1 on the RBE2: only the x translation of the face follows the reference body, the face stays free to contract sideways and the plate lies in between (3.74e-7 m).",
            m / 1e9,
            d_rigid,
            d_free
        ),
    );
    let add_plate = |b: &mut B, name: &str, rigid: bool, y: f32| {
        let plate = b.add(
            "fe_solid",
            name,
            340.0,
            y,
            &[("element", ch("Hexa 8 (corotational)")), ("E", n(e)), ("nu", n(nu)), ("rho", n(7800.0)), ("gravity", Value::Bool(false))],
        );
        b.set_geom_mesh(
            plate,
            solid_box_asset([0.0; 3], [t, h, h], vec![plane_iface("root", [0.0; 3], [1.0, 0.0, 0.0]), plane_iface("tip", [t, 0.0, 0.0], [1.0, 0.0, 0.0])], t),
            ElemShape::Hex8,
            t,
            t,
            1.3,
        );
        b.fix(plate, "root", 120.0, y);
        let refb = b.add(
            "body",
            if rigid { "RefRigid" } else { "RefFree" },
            740.0,
            y,
            &[("mass_mode", ch("Given mass (scaled inertia)")), ("mass", n(0.01)), ("pos", v3(t, h / 2.0, h / 2.0))],
        );
        let cpl = if rigid {
            b.add("fe_rbe2", "RBE2", 540.0, y, &[("cm", Value::Text("123456".into()))])
        } else {
            b.add("fe_rbe3", "RBE3", 540.0, y, &[])
        };
        b.con(cpl, "nodes", plate, "tip");
        b.con(cpl, "ref", refb, "frame");
        let load = b.add("force", if rigid { "LoadRigid" } else { "LoadFree" }, 740.0, y + 120.0, &[("dir", v3(p, 0.0, 0.0)), ("point", v3(t, h / 2.0, h / 2.0))]);
        b.con(load, "to", refb, "frame");
    };
    add_plate(&mut b, "PlateRigid", true, 200.0);
    add_plate(&mut b, "PlateFree", false, 480.0);
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.static_nonlinear = false;
    s.gravity = [0.0; 3];
    b.p
}
