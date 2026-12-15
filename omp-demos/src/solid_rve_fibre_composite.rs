#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::model::{Project, StudyKind, Value};

/// Square-array fibre RVE homogenization.
///
/// E1 vs rule of mixtures +0.06 %, E2 vs Halpin–Tsai +4.8 %, k22 vs Rayleigh +1.2 %, k11 exact.
pub fn build() -> Project {
    let mut b = B::new(
        "Glass/epoxy unidirectional composite - periodic RVE homogenization",
        "Unidirectional glass/epoxy (fibres E = 72 GPa, nu = 0.22, k = 1 W/(m K); matrix E = 3.5 GPa, nu = 0.35, k = 0.2 W/(m K)) at about 50 % fibre volume: a periodic cell of one fibre in a square array, 20^3 voxels (RVE homogenization, six strain and three temperature-gradient load cases). The voxel fibre fraction is 0.520. Checks: E1 = 39.14 GPa equals the rule of mixtures (39.12 GPa, +0.06 %); E2 = 12.71 GPa lies 4.8 % above Halpin-Tsai (12.12 GPa) and above the Mori-Tanaka lower estimate (9.48 GPa); E2 = E3 by the square symmetry; the axial conductivity equals the rule of mixtures exactly (0.616 W/(m K)) and the transverse one (0.420 W/(m K)) lies 1.2 % above Rayleigh's square-array solution. The full C matrix and all engineering constants are metrics; the Fields view shows the voxel phase map.",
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
            ("inclusion", ch("Fibres (square array)")),
            ("vf", n(0.5)),
            ("n_vox", i(20)),
            ("em", n(3.5e9)),
            ("num", n(0.35)),
            ("km", n(0.2)),
            ("ef", n(72.0e9)),
            ("nuf", n(0.22)),
            ("kf", n(1.0)),
        ],
    );
    b.con(analysis, "part", cell, "domain");
    b.note(280.0, 50.0, "One fibre per periodic cell, 20^3 voxels, v_f = 0.52.");
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0, 0.0, 0.0];
    b.p
}
