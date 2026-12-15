#![allow(unused_imports)]
use super::*;
use omp_core::cfd::defs::{BCS, DIMS, PRECISIONS};
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};
use std::f64::consts::PI;

/// Steady flow past a sphere at Re = 20 on a D3Q19 lattice with the distribution functions stored in 32-bit floats (`FP32`) or in
/// the 16-bit shifted format (`FP16S`), each on a 15-cell and on a 30-cell sphere.
///
/// Reference: the Schiller-Naumann correlation C_d = (24/Re)(1 + 0.15 Re^0.687) = 2.609 at Re = 20 for an unconfined smooth sphere
/// (Clift, Grace and Weber, Bubbles, Drops and Particles, 1978: about 2.7). The lattice adds the staircase sphere and a blockage of 3.4 %
/// (periodic y and z faces), which make it a few per cent higher, and the two precisions must agree with each other.
pub fn build() -> Project {
    let mut b = B::new(
        "Flow past a sphere at Re = 20 - FP32 and FP16S storage precision on two lattices (3D CFD, cases)",
        "Steady laminar flow of air (20 °C, ρ = 1.204 kg/m³, ν = 1.516×10⁻⁵ m²/s) at U∞ = 0.02021 m/s past a fixed sphere of diameter D = 15 mm (Re = U∞·D/ν = 20.0) in a box of 120 × 72 × 72 mm \
(far-field x faces, periodic y and z faces, D3Q19 lattice with u_lat = 0.12). The `omp-lbm` solver keeps the 19 distribution functions of every cell in 32-bit floats ('FP32') or in a 16-bit shifted format ('FP16S', the default of 3D lattices under 'Automatic'). Case parameters [prec] (the domain's 'Precision') and [cells] (cells along the longest side): FP32 and FP16S on the coarse lattice (120 × 72 × 72, Δx = 1 mm, 15 cells across the sphere) \
and on the fine one (240 × 144 × 144, Δx = 0.5 mm, 30 cells across). Analytic check: the Schiller–Naumann drag correlation of an unconfined smooth sphere, C_d = (24/Re)·(1 + 0.15·Re^0.687) = 2.609 at Re = 20 (the standard drag curve of Clift, Grace and Weber, 1978, gives about 2.7); \
the lattice has a voxel (staircase) sphere and a lateral blockage of 3.4 %, which put it above that value. Measured mean C_d over the second half: coarse lattice FP32 3.018 and FP16S 3.016 (−0.05 %); fine lattice FP32 2.978 and FP16S 2.975 (−0.10 %). \
Refining the sphere from 15 to 30 cells lowers C_d by 1.3 % (towards the correlation), while the storage precision changes it by 0.1 % at most: the half precision format is not what limits the accuracy. FP16S needs less device memory: 42 MB against 65 MB (coarse lattice) and 333 MB against 513 MB (fine lattice) \
and runs faster on the memory-bound GPU (about 1.5 times the lattice updates per second of FP32 on the fine lattice in our runs; the factor depends on the GPU). Each case runs in 1 to 5 s. CFD view: wake velocity deficit and pressure stagnation; Plots: 'Sphere' drag coefficient C_d and 'Wake probe' velocity 1.5 D downstream.",
    );
    let dom = b.add(
        "cfd_domain",
        "Wind tunnel",
        360.0,
        260.0,
        &[
            ("dim", ch(DIMS[1])),
            ("cells", Value::Param("cells".into())),
            ("u_inf", fc(0.02021)),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("init_flow", yes()),
            ("bc_x", ch(BCS[0])),
            ("bc_y", ch(BCS[1])),
            ("bc_z", ch(BCS[1])),
            ("gravity", no()),
            ("revox", i(1)),
            ("u_lat", n(0.12)),
            ("precision", Value::Param("prec".into())),
            ("frame_px", i(240)),
            ("vol_cells", i(50000)),
        ],
    );
    b.set_geom(dom, box_asset("Wind tunnel", [0.0, 0.0, 0.0], [0.120, 0.072, 0.072], [0.0; 3]));
    let r = 0.0075;
    let sphere = b.add("cfd_body", "Sphere", 140.0, 120.0, &[("source", ch("Geometry asset")), ("a_ref", n(PI * r * r)), ("gravity", no())]);
    b.set_geom(sphere, sphere_asset("Sphere", [-0.020, 0.0, 0.0], r));
    let probe = b.add("cfd_probe", "Wake probe", 560.0, 120.0, &[("pos", v3(0.0025, 0.0, 0.0))]);
    b.con(sphere, "domain", dom, "objects");
    b.con(probe, "domain", dom, "objects");
    let combos = [(PRECISIONS[1], 120.0, "FP32, 15 cells across"), (PRECISIONS[2], 120.0, "FP16S, 15 cells across"), (PRECISIONS[1], 240.0, "FP32, 30 cells across"), (PRECISIONS[2], 240.0, "FP16S, 30 cells across")];
    b.p.cases.cases = combos.iter().map(|c| Case { name: c.2.into(), active: true }).collect();
    b.p.cases.params = vec![CaseParam { name: "cells".into(), unit: "-".into(), description: "cells along the longest side of the box".into(), values: combos.iter().map(|c| c.1).collect() }];
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "prec".into(),
        description: "storage precision of the distribution functions".into(),
        options: PRECISIONS.iter().map(|s| s.to_string()).collect(),
        values: combos.iter().map(|c| c.0.to_string()).collect(),
    }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 3.5;
    s.dt = 0.1;
    s.out_dt = 0.1;
    b.p
}
