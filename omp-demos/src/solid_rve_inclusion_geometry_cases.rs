#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::model::{Case, ChoiceCaseParam, Project, StudyKind, Value};

/// Glass/epoxy composites at 30 % filler (`solid_rve`): spheres in a cubic array and parallel layers homogenized on a periodic voxel cell, and short fibres
/// with the analytic Mori-Tanaka model and the orientation average of Advani and Tucker for three closures of the fourth-order orientation tensor.
///
/// Analytic references: layers (Backus 1962, J. Geophys. Res. 67) - the periodic cell reproduces the exact layered-medium stiffness, normal modulus
/// E3 = Reuss average, in-plane conductivity = rule of mixtures, normal conductivity = series. Spheres - Hashin and Shtrikman (1963) bounds on K and G.
/// Short fibres - Mori and Tanaka (1973) with Eshelby's tensor, orientation averaging after Advani and Tucker (1987, J. Rheol. 31).
pub fn build() -> Project {
    let mut b = B::new(
        "Glass/epoxy composite homogenization - spheres, layers and short fibres with three orientation closures (cases)",
        "Glass filler (E = 72 GPa, nu = 0.22, k = 1 W/(m K)) in epoxy (E = 3.5 GPa, nu = 0.35, k = 0.2 W/(m K)), filler fraction 0.30 (RVE homogenization, 12^3 voxels for the periodic cells). \
The case parameters [inc] and [clo] select the inclusion geometry and the closure of the fourth-order orientation tensor. 'Layers': the periodic cell reproduces the exact Backus (1962) stiffness of a laminate \
(max |C - C_Backus| / C11 = 3e-13); E3 = 7.42 GPa (Reuss), in-plane conductivity 0.4667 W/(m K) (rule of mixtures, exact) and normal conductivity 0.2727 W/(m K) (series, exact) with the voxel fraction 0.333. \
'Spheres': simple cubic array, voxel fraction 0.319; K = 6.40 GPa and the shear modulus C44 = 2.45 GPa lie inside the Hashin-Shtrikman bounds (K 6.06-11.60 GPa, G 2.45-6.88 GPa), the cell is cubic, not isotropic (E = 9.32 GPa along the cell axes). \
'Short fibres' (aspect ratio 20, a11 = 0.70, a22 = 0.25): the aligned Mori-Tanaka cell has E1 = 20.43 GPa and E2 = 6.17 GPa; averaging over the orientation tensor gives E1 = 11.65 (Linear closure), \
10.74 (Quadratic) and 11.05 GPa (Hybrid), and the conductivity k11 = 0.395 W/(m K) is the same for all three because it needs only the second-order tensor.",
    );
    let cell = b.add(
        "fe_solid",
        "UnitCell",
        280.0,
        160.0,
        &[("element", ch("Tetra 10 (corotational)")), ("E", n(3.5e9)), ("nu", n(0.35))],
    );
    b.set_geom_mesh(
        cell,
        solid_box_asset(
            [0.0, 0.0, 0.0],
            [0.01, 0.01, 0.01],
            vec![all_iface("domain"), plane_iface("base", [0.0, 0.0, 0.0], [-1.0, 0.0, 0.0])],
            0.005,
        ),
        ElemShape::Tet10,
        0.005,
        0.005,
        1.3,
    );
    let sup = b.add("fixed_support", "PeriodicRef", 100.0, 160.0, &[]);
    b.con(sup, "to", cell, "base");
    let analysis = b.add(
        "solid_rve",
        "Glass-epoxy RVE",
        500.0,
        160.0,
        &[
            ("inclusion", Value::Param("inc".into())),
            ("closure", Value::Param("clo".into())),
            ("vf", n(0.3)),
            ("n_vox", i(12)),
            ("aspect", n(20.0)),
            ("a11", n(0.7)),
            ("a22", n(0.25)),
            ("em", n(3.5e9)),
            ("num", n(0.35)),
            ("km", n(0.2)),
            ("ef", n(72.0e9)),
            ("nuf", n(0.22)),
            ("kf", n(1.0)),
        ],
    );
    b.con(analysis, "part", cell, "domain");
    b.note(280.0, 50.0, "Layers: Backus and series / parallel exact; spheres inside Hashin-Shtrikman; short fibres: three closures.");
    let names = ["Spheres", "Layers", "Short fibres, Linear", "Short fibres, Quadratic", "Short fibres, Hybrid"];
    b.p.cases.cases = names.iter().map(|s| Case { name: s.to_string(), active: true }).collect();
    let (sp, la, sf) = ("Spheres (cubic array)", "Layers", "Short fibres (Mori-Tanaka, analytic)");
    b.p.cases.choice_params = vec![
        ChoiceCaseParam {
            name: "inc".into(),
            description: "inclusion geometry".into(),
            options: vec![sp.into(), la.into(), sf.into()],
            values: vec![sp.into(), la.into(), sf.into(), sf.into(), sf.into()],
        },
        ChoiceCaseParam {
            name: "clo".into(),
            description: "closure of the orientation tensor".into(),
            options: vec!["Hybrid".into(), "Linear".into(), "Quadratic".into()],
            values: vec!["Hybrid".into(), "Hybrid".into(), "Linear".into(), "Quadratic".into(), "Hybrid".into()],
        },
    ];
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0, 0.0, 0.0];
    b.p
}
