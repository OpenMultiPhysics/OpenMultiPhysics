#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::fe::meshops::MeshExt;
use omp_core::fe::sizing::SizingSpec;
use omp_core::geom::{GeomDim, GeomEntityKind, GeomInterfaceDef, GeomOp, GeomSelector, GeometryAsset, MeshSpec};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

/// Permittivity of vacuum [F/m].
const E0: f64 = 8.8541878128e-12;

/// Interface with several selectors (the nodes of any of them).
fn multi(name: &str, sels: Vec<GeomSelector>) -> GeomInterfaceDef {
    GeomInterfaceDef { name: name.into(), entity_kind: GeomEntityKind::Face, selectors: sels, surface_only: true, frame_axis: None, default_domain: None }
}

pub fn build() -> Project {
    let desc = "Adaptive meshing at a re-entrant corner (meshing option: size field with corner singularities). \
         An L-shaped dielectric block (0.2 × 0.2 m outline, 0.1 × 0.1 m notch, 20 mm thick, ε = ε₀) lies between a grounded inner \
         conductor, the two faces of the notch, and a 100 V electrode on the two opposite outer faces (x = −0.1 m and y = +0.1 m); the \
         other faces are insulating. The faces of the notch meet at the re-entrant edge, where the interior angle is α = 3π/2. \
         The Laplace solution there is V ≈ k r^μ sin(μθ) with μ = π/α = 2/3 (θ measured from a notch face): the potential grows only like \
         r^(2/3) away from the edge, the field |E| ∝ r^(−1/3) is unbounded, and V is not in H², so a uniform mesh converges slowly (energy \
         error ∝ h^(2/3)). The mesh settings add the 'singular corners' sizing: the 3D re-entrant edge is detected from the boundary, the \
         target size follows h ∝ r^(1−μ/2) = r^(2/3) from 20 mm far away to 3 mm at the edge (derived by equidistributing the \
         local energy error h⁴ r^(2μ−4)), and the base tetrahedral mesh is refined by Rivara longest-edge bisection (conforming, \
         no hanging nodes) until its longest edges follow it. The run log of the part shows the number of elements before and after, and \
         the quality line (min angle, aspect ratio). \
         Check: the potential along the diagonal from the edge into the block (the symmetry line, θ = 3π/4) follows V ∝ r^(2/3), a slope of \
         about 0.67 in a log-log plot near the edge; the potential stays within 0…100 V; the stored energy and the electrode charges change by \
         much less between this mesh and the uniform one (remove the 'sizing' mesh option to compare) than the peak nodal field, which keeps \
         growing as r^(−1/3) with refinement and is not a converged quantity.";
    let mut b = B::new("L-bracket electrostatics with adaptive corner refinement", desc);
    let part = b.add(
        "fe_solid",
        "L dielectric",
        420.0,
        220.0,
        &[("physics", ch("Scalar field: electrostatics (Tetra 4_P)")), ("element", ch("Tetra 4_P (scalar field)")), ("eps", n(E0)), ("sigma", n(0.0))],
    );
    let t = 0.02;
    let e = 1e-6;
    let mut asset = GeometryAsset {
        name: "L dielectric".into(),
        dim: GeomDim::D3,
        features: vec![
            geom_union(GeomOp::Box { center: pv3([0.0, 0.0, t / 2.0]), size: pv3([0.2, 0.2, t]), rot_deg: pv3([0.0; 3]) }),
            geom_sub(GeomOp::Box { center: pv3([0.05, -0.05, t / 2.0]), size: pv3([0.1, 0.1, t * 2.0]), rot_deg: pv3([0.0; 3]) }),
        ],
        interfaces: vec![
            // the two notch faces (x = 0, y < 0 and y = 0, x > 0)
            multi("corner electrode", vec![GeomSelector::Box { min: [-e, -0.1 - e, -e], max: [e, e, t + e] }, GeomSelector::Box { min: [-e, -e, -e], max: [0.1 + e, e, t + e] }]),
            // the opposite outer faces
            multi("outer electrode", vec![GeomSelector::Plane { point: [-0.1, 0.0, 0.0], normal: [1.0, 0.0, 0.0], tol: 1e-6 }, GeomSelector::Plane { point: [0.0, 0.1, 0.0], normal: [0.0, 1.0, 0.0], tol: 1e-6 }]),
        ],
        ..Default::default()
    };
    asset.mesh_spec = Some(MeshSpec {
        enabled: true,
        shape: ElemShape::Tet4,
        size: 0.02,
        min_size: 0.02,
        growth: 1.3,
        ext: MeshExt { sizing: Some(SizingSpec { h_max: 0.02, singular_corners: true, singular_h_tip: 0.003, growth: 1.3, max_passes: 12, ..Default::default() }), ..Default::default() },
        ..Default::default()
    });
    b.set_geom(part, asset);
    let v0 = b.add("voltage_bc", "InnerConductor0V", 140.0, 220.0, &[("V", f(FnSpec::Const { v: 0.0 }))]);
    b.con(v0, "surface", part, "corner electrode");
    let v1 = b.add("voltage_bc", "Outer100V", 700.0, 220.0, &[("V", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.05, y1: 100.0 }))]);
    b.con(v1, "surface", part, "outer electrode");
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
