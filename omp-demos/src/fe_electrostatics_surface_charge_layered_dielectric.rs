#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::geom::{GeomDim, GeomEntityKind, GeomInterfaceDef, GeomOp, GeomSelector, GeometryAsset};
use omp_core::model::{Case, CaseParam, FnSpec, Integrator, Project, StudyKind, Value};

/// Permittivity of vacuum [F/m].
const E0: f64 = 8.8541878128e-12;

/// Volume region (all nodes inside the box, not only surface nodes): elements of a dielectric layer.
fn region(name: &str, min: [f64; 3], max: [f64; 3]) -> GeomInterfaceDef {
    GeomInterfaceDef { name: name.into(), entity_kind: GeomEntityKind::Volume, selectors: vec![GeomSelector::Box { min, max }], surface_only: false, frame_axis: None, default_domain: None }
}

/// A 20 mm two-layer dielectric slab between a grounded plate and a plate that carries a prescribed surface charge.
///
/// Gauss's law for the parallel-plate geometry gives a uniform displacement D = σ_s through both layers, so the field is
/// E_i = σ_s/ε_i and the potential of the charged plate V = σ_s·(d_1/ε_1 + d_2/ε_2); with d_1 = d_2 = 10 mm, ε_1 = ε_0,
/// ε_2 = ε_r·ε_0 and σ_s = 1 nC/m²: V = 1.1294 V·(1 + 1/ε_r) = 2.2588 / 1.4118 / 1.2424 V for ε_r = 1 / 4 / 10.
pub fn build() -> Project {
    let mut b = B::new(
        "Surface charge on a layered dielectric (Tetra 4_P electrostatics)",
        "A 20 × 20 × 20 mm block of dielectric (ε_0 in the lower half x < 10 mm, ε_r·ε_0 in the upper half, a dielectric region of the part) lies between a grounded face (x = 0) and a face on which a surface charge density σ_s is applied (x = 20 mm, ramped from 0 to 1 nC/m² over 0.05 s; the other faces are insulating, so the field is one-dimensional). The case parameter ε_r is 1, 4 and 10. Check (Gauss's law, D = σ_s through both layers): the potential of the charged face is V = σ_s·(d_1/ε_0 + d_2/(ε_r·ε_0)) = 1.1294 V·(1 + 1/ε_r) = 2.2588 V, 1.4118 V and 1.2424 V; the layer interface sits at σ_s·d_1/ε_0 = 1.1294 V whatever ε_r is; the total charge Q = σ_s·A = 1e-9 × 4e-4 m² = 4e-13 C and the stored energy W = ½·Q·V = 2.8235e-13 J for ε_r = 4, with the ground plate carrying -Q. The model reproduces V = 1.41176 V, the interface potential 1.12941 V, W = 2.8235e-13 J and Q = 4e-13 C (ε_r = 4) to 5 digits. The 5 mm mesh puts the layer interface on a plane of nodes (a dielectric region selects the elements whose nodes all lie inside its box).",
    );
    let d = 0.02;
    let slab =
        b.add("fe_solid", "Dielectric", 360.0, 220.0, &[("physics", ch("Scalar field: electrostatics (Tetra 4_P)")), ("element", ch("Tetra 4_P (scalar field)")), ("eps", n(E0)), ("sigma", n(0.0))]);
    b.set_geom_mesh(
        slab,
        solid_box_asset(
            [0.0; 3],
            [d, d, d],
            vec![
                plane_iface("ground", [0.0; 3], [1.0, 0.0, 0.0]),
                plane_iface("charged", [d, 0.0, 0.0], [1.0, 0.0, 0.0]),
                region("upper layer", [0.01, -0.001, -0.001], [d + 0.001, d + 0.001, d + 0.001]),
            ],
            0.005,
        ),
        ElemShape::Tet4,
        0.005,
        0.005,
        1.3,
    );
    let gnd = b.add("voltage_bc", "Ground0V", 130.0, 220.0, &[("V", fc(0.0))]);
    b.con(gnd, "surface", slab, "ground");
    let chg = b.add("surface_charge", "Charge", 590.0, 220.0, &[("sigma_s", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.05, y1: 1.0e-9 }))]);
    b.con(chg, "surface", slab, "charged");
    let up = b.add("dielectric_region", "UpperLayer", 360.0, 60.0, &[("eps", Value::Param("eps_upper".into())), ("sigma", n(0.0))]);
    b.con(up, "region", slab, "upper layer");
    b.p.cases.cases = ["eps_r = 1", "eps_r = 4", "eps_r = 10"].iter().map(|c| Case { name: c.to_string(), active: true }).collect();
    b.p.cases.params = vec![CaseParam { name: "eps_upper".into(), unit: "F/m".into(), description: "permittivity of the upper layer".into(), values: vec![E0, 4.0 * E0, 10.0 * E0] }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.2;
    s.dt = 0.01;
    s.out_dt = 0.01;
    s.integrator = Integrator::EulerImplicitLinearized;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}
