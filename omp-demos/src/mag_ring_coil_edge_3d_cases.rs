#![allow(unused_imports)]
use super::*;
use omp_core::fe::{BoolOp, Feature, Shape};
use omp_core::mag::link::MagInlineRegion;
use omp_core::model::{Case, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

fn reg(name: &str, material: &str, features: Vec<Feature>) -> MagInlineRegion {
    MagInlineRegion {
        id: None,
        name: name.into(),
        material: material.into(),
        features,
        sigma: Some(0.0),
        j_src: None,
        pm_dir: None,
        bh_points: None,
        use_total_potential: None,
    }
}

/// Ring coil in free space (3D magnetostatics, `mag_domain_3d`, edge elements): a toroidal coil of 100 turns at 2 A (major radius R = 60 mm, circular
/// cross-section of radius a = 20 mm, uniform current density) in a 0.24 m air box, solved with the edge-element A-V solver for different gauges
/// (Tree-cotree, Regularized, Tree-cotree + reg), linear solvers (direct, CG + AMS) and outer boundaries (A x n = 0 'Dirichlet (grounded)', 'Natural (Neumann)').
///
/// Analytic reference: the axial field of a circular loop of radius rho at height z, B = mu_0 I rho^2 / (2 (rho^2 + z^2)^(3/2)), integrated over the
/// cross-section of the ring (Jackson, Classical Electrodynamics, sec. 5.5) with N I = 200 A turns: B_z(0) = 2.065 mT and B_z(z = 50 mm) = 0.953 mT.
pub fn build() -> Project {
    let mut b = B::new(
        "Ring coil in free space - edge-element gauges, CG + AMS solver and outer boundary conditions (3D magnetostatics, cases)",
        "3D magnetostatic edge-element model (Static study, Tet4, 20 mm mesh) of a toroidal coil of 100 turns carrying 2 A (200 A turns), major radius 60 mm, cross-section radius 20 mm, in an air box of side 0.24 m. \
Five cases vary the gauge [gauge], the linear solver [lin] and the outer boundary [bc]. Analytic check (axial field of a current ring integrated over the cross-section, Jackson sec. 5.5): \
B_z(0) = 2.065 mT, B_z(z = 50 mm) = 0.953 mT. With the tangential-A = 0 boundary the cases give 1.957 mT (-5.2 %, Tree-cotree), 1.957 mT (Regularized, direct and CG + AMS) and 1.955 mT (Tree-cotree + reg) at the centre and \
0.878 mT (-7.8 %) at 50 mm: the gauges and solvers agree to 0.1 %, so the 5-8 % error is the coarse mesh and the box truncation. The natural (Neumann) boundary closes the flux differently and overshoots: \
2.196 mT (+6.3 %) and 1.114 mT (+17 %), so the two boundaries bracket the free-space field. The flux linkage of the coil (inductance 0.962 mH) is 1.924 mWb with Tree-cotree and 2.190 mWb with the Neumann boundary.",
    );
    let regions = vec![
        reg(
            "air",
            "Air",
            vec![
                Feature { op: BoolOp::Union, shape: Shape::Box { center: [0.0; 3], size: [0.24, 0.24, 0.24], rot: [0.0; 3] } },
                Feature { op: BoolOp::Subtract, shape: Shape::Torus { center: [0.0; 3], axis: [0.0, 0.0, 1.0], major: 0.06, minor: 0.02 } },
            ],
        ),
        reg("coil", "Copper", vec![Feature { op: BoolOp::Union, shape: Shape::Torus { center: [0.0; 3], axis: [0.0, 0.0, 1.0], major: 0.06, minor: 0.02 } }]),
    ];
    let dom = b.add(
        "mag_domain_3d",
        "RingCoilAir",
        342.0,
        230.0,
        &[
            ("formulation", ch("Magnetostatic")),
            ("solver", ch("Edge elements (H(curl) A-V)")),
            ("elem", ch("Tet4")),
            ("size", n(0.02)),
            ("gauge", Value::Param("gauge".into())),
            ("edge_linear", Value::Param("lin".into())),
            ("air_bc", Value::Param("bc".into())),
        ],
    );
    b.p.comp_mut(dom).unwrap().mag_regions = Some(serde_json::to_string(&regions).unwrap());
    let coil = b.add(
        "mag_winding",
        "RingCoil",
        128.0,
        230.0,
        &[("region", txt("coil")), ("type", ch("Stranded")), ("turns", i(100)), ("polarity", i(1)), ("i_src", f(FnSpec::Const { v: 2.0 }))],
    );
    let p_c = b.add("mag_field_probe", "CentreBz", 342.0, 104.0, &[("pos", v3(0.0, 0.0, 0.0)), ("component", ch("Bz"))]);
    let p_o = b.add("mag_field_probe", "Axis50mm", 342.0, 356.0, &[("pos", v3(0.0, 0.0, 0.05)), ("component", ch("Bz"))]);
    for c in [coil, p_c, p_o] {
        b.con(c, "domain", dom, "domain");
    }
    let (tc, rg, tr) = ("Tree-cotree", "Regularized", "Tree-cotree + reg");
    let (dir, ams) = ("Direct (Cholesky / LU)", "CG + AMS");
    let (dbc, nbc) = ("Dirichlet (grounded)", "Natural (Neumann)");
    let combos = [
        ("Tree-cotree, direct, A x n = 0", tc, dir, dbc),
        ("Regularized, direct, A x n = 0", rg, dir, dbc),
        ("Regularized, CG + AMS, A x n = 0", rg, ams, dbc),
        ("Tree-cotree + reg, direct, A x n = 0", tr, dir, dbc),
        ("Tree-cotree, direct, Neumann", tc, dir, nbc),
    ];
    b.p.cases.cases = combos.iter().map(|c| Case { name: c.0.into(), active: true }).collect();
    b.p.cases.choice_params = vec![
        ChoiceCaseParam {
            name: "gauge".into(),
            description: "gauge of the edge-element system".into(),
            options: vec![tc.into(), rg.into(), tr.into()],
            values: combos.iter().map(|c| c.1.into()).collect(),
        },
        ChoiceCaseParam {
            name: "lin".into(),
            description: "linear solver of the edge-element system".into(),
            options: vec![dir.into(), ams.into()],
            values: combos.iter().map(|c| c.2.into()).collect(),
        },
        ChoiceCaseParam {
            name: "bc".into(),
            description: "outer boundary of the air box".into(),
            options: vec![dbc.into(), nbc.into()],
            values: combos.iter().map(|c| c.3.into()).collect(),
        },
    ];
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}
