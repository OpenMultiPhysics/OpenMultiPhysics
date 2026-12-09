//! 3D edge-element (H(curl)) magnetostatics: the matrix-free CG + AMS linear solver (`edge_linear` = "CG + AMS", only with
//! the Regularized gauge) and the sparse direct solver solve the same discrete system, so the stored energy, the probe
//! flux densities and the winding flux linkage of the two runs agree.
//!
//! Model: a thick circular ring coil (torus, major radius R = 60 mm, minor radius a = 20 mm, N = 100 turns, I = 2 A, solenoidal
//! current from the cut-plane potential of the winding) in an air box of 0.24 m, A = 0 on the box faces, Tet4 elements of 20 mm
//! (coarse so that the two runs stay below the 300 s limit of a test; the numbers below are those of this mesh),
//! Regularized gauge (eps_rel = 1e-6, the Lorentz mass penalty is the same in both runs).
//! * Agreement: the CG iteration stops at a tenth of the Newton residual target (`ams_solve` in `mag/fem3d_edge.rs`; with
//!   linear materials the first Newton step already meets it, so no second step and no fallback to the direct solver happen).
//!   The energy is a quadratic functional, so its relative error is of the order of the square of the solution error, and
//!   the flux density is a first derivative of A: all are compared within 1e-6. The AMS run must not log "CG + AMS failed".
//! * Physical sanity (so that two zero fields cannot agree). Free-space reference: the on-axis field of N I = 200 A turns
//!   spread uniformly over the torus section (integral of the loop formula B_z = mu0 r^2 / (2 (r^2 + z^2)^(3/2)) over the
//!   section; Jackson, Classical Electrodynamics, sec. 5.5) is B_z(0) = 2.065 mT and B_z(50 mm) = 0.953 mT. The solved box has
//!   an n x A = 0 wall (B . n = 0), which confines the return flux and lowers the field in the box by about 5 % at the centre
//!   (direct solution 1.95 mT; 1.948 mT at 12 mm elements) and more farther out (0.74 mT at 50 mm and 12 mm elements; the
//!   single 20 mm tetrahedron that holds that probe gives 0.88 mT). The stored energy is 1.92 mJ (1.93 mJ at 12 mm).
//! * Flux linkage: for one winding in a linear problem W = 1/2 L I^2 and Psi = L I, so the "flux linkage" channel
//!   (Psi = integral of A . J_unit dV, the edge solution dotted with the unit-current load of the winding) satisfies
//!   L = Psi / I = 2 W / I^2 = 0.96 mH. These channels were 0 for every 3D winding.

use crate::common::*;
use omp::mag::link::MagInlineRegion;

fn ring_model(linear_solver: &str) -> Project {
    let torus = Shape::Torus { center: [0.0; 3], axis: [0.0, 0.0, 1.0], major: 0.06, minor: 0.02 };
    let region = |id: u32, name: &str, material: &str, features: Vec<Feature>, sigma: Option<f64>| MagInlineRegion {
        id: Some(id),
        name: name.into(),
        material: material.into(),
        features,
        sigma,
        j_src: None,
        pm_dir: None,
        bh_points: None,
        use_total_potential: Some(false),
    };
    let regions = vec![
        region(0, "air", "Air", vec![union(Shape::Box { center: [0.0; 3], size: [0.24; 3], rot: [0.0; 3] }), subtract(torus.clone())], None),
        region(1, "coil", "Copper", vec![union(torus)], Some(0.0)),
    ];
    let mut b = B::new("ring coil", "");
    let dom = b.add(
        "mag_domain_3d",
        "Dom",
        200.0,
        100.0,
        &[
            ("solver", ch("Edge elements (H(curl) A-V)")),
            ("formulation", ch("Magnetostatic")),
            ("gauge", ch("Regularized")),
            ("edge_linear", ch(linear_solver)),
            ("elem", ch("Tet4")),
            ("size", n(0.020)),
            ("air_bc", ch("Dirichlet (grounded)")),
            ("regions", Value::Text(serde_json::to_string(&regions).unwrap())),
        ],
    );
    let w = b.add(
        "mag_winding",
        "Coil",
        400.0,
        50.0,
        &[("region", Value::Text("coil".into())), ("coil_shape", ch("Region / Mesh")), ("center", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0)), ("turns", i(100)), ("i_src", f(FnSpec::Const { v: 2.0 }))],
    );
    let centre = b.add("mag_field_probe", "Centre", 400.0, 150.0, &[("pos", v3(0.0, 0.0, 0.0)), ("component", ch("Bz"))]);
    let axial = b.add("mag_field_probe", "Axial", 400.0, 200.0, &[("pos", v3(0.0, 0.0, 0.05)), ("component", ch("Bz"))]);
    for c in [w, centre, axial] {
        b.con(c, "domain", dom, "domain");
    }
    let mut p = b.p;
    p.study.kind = StudyKind::Static;
    p
}

fn metric(r: &CaseResult, comp: &str, name: &str) -> f64 {
    r.metrics.iter().find(|m| m.0 == comp && m.1 == name).map(|m| m.2).unwrap_or_else(|| panic!("metric {comp} / {name} in {:?}", r.metrics.iter().map(|m| (&m.0, &m.1)).collect::<Vec<_>>()))
}

#[test]
fn mag_edge_cg_ams_matches_direct() {
    let direct = run(&ring_model("Direct (Cholesky / LU)"), 0);
    let ams = run(&ring_model("CG + AMS"), 0);
    assert!(
        !ams.log.iter().any(|l| l.contains("CG + AMS failed")),
        "the CG + AMS run fell back to the direct solver: {:?}",
        ams.log.iter().filter(|l| l.contains("AMS")).collect::<Vec<_>>()
    );

    // Free-space on-axis field of the thick ring (see the header): the n x A = 0 box wall lowers it by about 5 % at the centre.
    let bz_free = 2.065e-3;
    let (bz_d, bz_a) = (last(&direct, "Centre", "Bz"), last(&ams, "Centre", "Bz"));
    assert!(rel(bz_d, 1.95e-3) < 0.03, "ring centre Bz {bz_d} T vs 1.95 mT of the direct solution in the 0.24 m box");
    assert!(bz_d < bz_free && bz_d > 0.90 * bz_free, "ring centre Bz {bz_d} T vs {bz_free} T of the ring in free space");
    // The 20 mm mesh holds the probe at 50 mm in one tetrahedron (0.88 mT here, 0.74 mT at 12 mm): a coarse check that the field
    // decays along the axis, below the free-space 0.953 mT of the ring.
    let axial_d = last(&direct, "Axial", "Bz");
    assert!(rel(axial_d, 0.74e-3) < 0.25 && axial_d < 0.953e-3, "axial Bz at 50 mm {axial_d} T (0.74 mT at 12 mm elements)");
    let w_d = metric(&direct, "Dom", "stored energy");
    assert!(rel(w_d, 1.93e-3) < 0.03, "stored energy {w_d} J vs 1.93 mJ");

    // Winding channels: the imposed current and Psi = L I with L = 2 W / I^2.
    let i_ring = 2.0;
    assert!((last(&direct, "Coil", "current") - i_ring).abs() < 1e-12, "winding current {}", last(&direct, "Coil", "current"));
    let psi_d = last(&direct, "Coil", "flux linkage Ψ");
    let l_d = last(&direct, "Coil", "inductance L");
    let l_energy = 2.0 * w_d / (i_ring * i_ring);
    assert!(psi_d > 0.0, "flux linkage of the ring winding {psi_d} Wb is not positive");
    assert!(rel(l_d, l_energy) < 1e-3, "inductance L = Psi / I = {l_d} H vs 2 W / I^2 = {l_energy} H");
    assert!((0.9e-3..1.0e-3).contains(&l_d), "ring inductance {l_d} H, expected about 0.96 mH");

    for (what, d, a) in [
        ("centre Bz", bz_d, bz_a),
        ("axial Bz at 50 mm", axial_d, last(&ams, "Axial", "Bz")),
        ("stored energy", w_d, metric(&ams, "Dom", "stored energy")),
        ("flux linkage", psi_d, last(&ams, "Coil", "flux linkage Ψ")),
    ] {
        assert!(rel(a, d) < 1e-6, "{what}: CG + AMS {a:e} vs direct {d:e}");
    }
}
