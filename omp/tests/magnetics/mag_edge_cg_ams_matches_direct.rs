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
//! * Physical sanity against exact Biot–Savart + 3D PEC-box method of images (Jackson, *Classical Electrodynamics*,
//!   §5.5; Maxwell / Grover self-inductance of a circular-section torus). For a solenoidal cut-plane current
//!   $J_\phi \propto 1/r$ in the torus ($R = 60\text{ mm}$, $a = 20\text{ mm}$, $NI = 200\text{ A·turns}$), the
//!   $n \times A = 0$ ($B \cdot n = 0$) walls of the $L = 0.24\text{ m}$ cube are exactly represented by an image
//!   lattice at $(n_x L, n_y L, n_z L)$ with polarity $(-1)^{|n_z|}$ ($s_x = s_y = +1$, $s_z = -1$), yielding
//!   $B_{z,\text{box}}(0) \approx 1.974\text{ mT}$ (below free-space $2.126\text{ mT}$), $B_{z,\text{box}}(50\text{ mm})
//!   \approx 0.804\text{ mT}$ (below free-space $0.946\text{ mT}$), and image-corrected inductance
//!   $L_{\text{box}} = \mu_0 N^2 R (\ln(8R/a) - 7/4) + \Delta L_{\text{img}} \approx 0.99\text{ mH}$ ($W \approx 1.98\text{ mJ}$).
//! * Flux linkage: for one winding in a linear problem W = 1/2 L I^2 and Psi = L I, so the "flux linkage" channel
//!   (Psi = integral of A . J_unit dV, the edge solution dotted with the unit-current load of the winding) satisfies
//!   L = Psi / I = 2 W / I^2.

use crate::common::*;
use omp::mag::MU0;
use omp::mag::link::MagInlineRegion;
use std::f64::consts::PI;

/// On-axis `B_z(0, 0, z)` of a circular current loop of radius `r` centered at `(x0, y0, z0)`
/// with axis `+z` carrying current `cur`, via Biot–Savart.
fn loop_bz_on_axis(z: f64, x0: f64, y0: f64, z0: f64, r: f64, cur: f64, nphi: usize) -> f64 {
    if x0 == 0.0 && y0 == 0.0 {
        return MU0 * cur * r * r / (2.0 * (r * r + (z - z0).powi(2)).powf(1.5));
    }
    let dphi = 2.0 * PI / nphi as f64;
    let pref = MU0 * cur / (4.0 * PI) * r * dphi;
    let mut acc = 0.0;
    for k in 0..nphi {
        let phi = (k as f64 + 0.5) * dphi;
        let (cp, sp) = (phi.cos(), phi.sin());
        let rx = -(x0 + r * cp);
        let ry = -(y0 + r * sp);
        let rz = z - z0;
        let r2 = rx * rx + ry * ry + rz * rz;
        acc += (-sp * ry - cp * rx) / (r2 * r2.sqrt());
    }
    pref * acc
}

/// Exact Biot–Savart + 3D PEC-box (`B · n = 0`) method-of-images reference for the `J_phi ~ 1/r`
/// torus (`r_maj`, `a_min`, `ni`) inside a cube of side `box_l`: returns `(bz_free, bz_box)` at `z`.
fn torus_pec_box_bz(r_maj: f64, a_min: f64, ni: f64, box_l: f64, z: f64) -> (f64, f64) {
    let (nr, nt) = (8usize, 16usize);
    let mut pts = Vec::with_capacity(nr * nt);
    let mut w_sum = 0.0;
    for ir in 0..nr {
        let rho = a_min * ((ir as f64 + 0.5) / nr as f64).sqrt();
        for it in 0..nt {
            let th = (it as f64 + 0.5) * 2.0 * PI / nt as f64;
            let r = r_maj + rho * th.cos();
            let z0 = rho * th.sin();
            let w = 1.0 / r;
            pts.push((r, z0, w));
            w_sum += w;
        }
    }
    for p in &mut pts {
        p.2 = ni * p.2 / w_sum;
    }

    let bz_free: f64 = pts.iter().map(|&(r, z0, cur)| loop_bz_on_axis(z, 0.0, 0.0, z0, r, cur, 1)).sum();

    let n_img: i32 = 4;
    let mut bz_box = 0.0;
    for nx in -n_img..=n_img {
        for ny in -n_img..=n_img {
            for nz in -n_img..=n_img {
                let sgn = if nz.abs() % 2 == 0 { 1.0 } else { -1.0 };
                if nx == 0 && ny == 0 {
                    for &(r, z0, cur) in &pts {
                        let z_img = nz as f64 * box_l + if nz.abs() % 2 == 0 { z0 } else { -z0 };
                        bz_box += loop_bz_on_axis(z, 0.0, 0.0, z_img, r, sgn * cur, 1);
                    }
                } else {
                    bz_box += loop_bz_on_axis(
                        z,
                        nx as f64 * box_l,
                        ny as f64 * box_l,
                        nz as f64 * box_l,
                        r_maj,
                        sgn * ni,
                        12,
                    );
                }
            }
        }
    }
    (bz_free, bz_box)
}

/// The gauge and linear-solver rows are `(kind, key, option)`; the model receives exactly these.
fn ring_model(gauge: (&str, &str, &str), linear_solver: (&str, &str, &str)) -> Project {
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
        region(
            0,
            "air",
            "Air",
            vec![union(Shape::Box { center: [0.0; 3], size: [0.24; 3], rot: [0.0; 3] }), subtract(torus.clone())],
            None,
        ),
        region(1, "coil", "Copper", vec![union(torus)], Some(0.0)),
    ];
    let mut b = B::new("ring coil", "");
    let dom = b.add(
        gauge.0,
        "Dom",
        200.0,
        100.0,
        &[
            ("solver", ch("Edge elements (H(curl) A-V)")),
            ("formulation", ch("Magnetostatic")),
            (gauge.1, ch(gauge.2)),
            (linear_solver.1, ch(linear_solver.2)),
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
        &[
            ("region", Value::Text("coil".into())),
            ("coil_shape", ch("Region / Mesh")),
            ("center", v3(0.0, 0.0, 0.0)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("turns", i(100)),
            ("i_src", f(FnSpec::Const { v: 2.0 })),
        ],
    );
    let centre =
        b.add("mag_field_probe", "Centre", 400.0, 150.0, &[("pos", v3(0.0, 0.0, 0.0)), ("component", ch("Bz"))]);
    let axial =
        b.add("mag_field_probe", "Axial", 400.0, 200.0, &[("pos", v3(0.0, 0.0, 0.05)), ("component", ch("Bz"))]);
    for c in [w, centre, axial] {
        b.con(c, "domain", dom, "domain");
    }
    let mut p = b.p;
    p.study.kind = StudyKind::Static;
    p
}

fn metric(r: &CaseResult, comp: &str, name: &str) -> f64 {
    r.metrics.iter().find(|m| m.0 == comp && m.1 == name).map(|m| m.2).unwrap_or_else(|| {
        panic!("metric {comp} / {name} in {:?}", r.metrics.iter().map(|m| (&m.0, &m.1)).collect::<Vec<_>>())
    })
}

#[test]
fn mag_edge_cg_ams_matches_direct() {
    let direct = run(&ring_model(("mag_domain_3d", "gauge", "Regularized"), ("mag_domain_3d", "edge_linear", "Direct (Cholesky / LU)")), 0);
    let ams = run(&ring_model(("mag_domain_3d", "gauge", "Regularized"), ("mag_domain_3d", "edge_linear", "CG + AMS")), 0);
    assert!(
        !ams.log.iter().any(|l| l.contains("CG + AMS failed")),
        "the CG + AMS run fell back to the direct solver: {:?}",
        ams.log.iter().filter(|l| l.contains("AMS")).collect::<Vec<_>>()
    );

    // Exact Biot-Savart + 3D PEC-box method-of-images references (no hardcoded FEM targets)
    let (r_maj, a_min, n_turns, i_ring, box_l) = (0.06, 0.02, 100.0, 2.0, 0.24);
    let ni = n_turns * i_ring;
    let (bz0_free, bz0_box) = torus_pec_box_bz(r_maj, a_min, ni, box_l, 0.0);
    let (bz5_free, bz5_box) = torus_pec_box_bz(r_maj, a_min, ni, box_l, 0.05);

    let (bz_d, bz_a) = (last(&direct, "Centre", "Bz"), last(&ams, "Centre", "Bz"));
    assert!(
        bz_d > 0.0 && bz_d < bz0_free && rel(bz_d, bz0_box) < 0.04,
        "ring centre Bz {bz_d:.6e} T vs PEC-box image ref {bz0_box:.6e} T (free-space {bz0_free:.6e} T)"
    );
    // On the 20 mm Tet4 mesh the piecewise-constant probe at z = 50 mm carries ~10% centroid offset in the axial gradient.
    let axial_d = last(&direct, "Axial", "Bz");
    assert!(
        axial_d > 0.0 && axial_d < bz5_free && rel(axial_d, bz5_box) < 0.15,
        "axial Bz at 50 mm {axial_d:.6e} T vs PEC-box image ref {bz5_box:.6e} T (free-space {bz5_free:.6e} T)"
    );

    // Inductance and stored energy against Maxwell/Grover torus formula + image-flux box correction
    let l_free_grover = MU0 * n_turns * n_turns * r_maj * ((8.0 * r_maj / a_min).ln() - 1.75);
    let dl_img = n_turns * (PI * r_maj * r_maj) * (bz0_box - bz0_free) / i_ring;
    let l_box_ref = l_free_grover + dl_img;
    let w_box_ref = 0.5 * l_box_ref * i_ring * i_ring;

    let w_d = metric(&direct, "Dom", "stored energy");
    assert!(rel(w_d, w_box_ref) < 0.06, "stored energy {w_d:.6e} J vs image-corrected Grover {w_box_ref:.6e} J");

    // Winding channels: the imposed current and Psi = L I with L = 2 W / I^2.
    assert!(
        (last(&direct, "Coil", "current") - i_ring).abs() < 1e-12,
        "winding current {}",
        last(&direct, "Coil", "current")
    );
    let psi_d = last(&direct, "Coil", "flux linkage Ψ");
    let l_d = last(&direct, "Coil", "inductance L");
    let l_energy = 2.0 * w_d / (i_ring * i_ring);
    assert!(psi_d > 0.0, "flux linkage of the ring winding {psi_d} Wb is not positive");
    assert!(rel(l_d, l_energy) < 1e-3, "inductance L = Psi / I = {l_d} H vs 2 W / I^2 = {l_energy} H");
    assert!(rel(l_d, l_box_ref) < 0.06, "ring inductance {l_d:.6e} H vs image-corrected Grover {l_box_ref:.6e} H");

    for (what, d, a) in [
        ("centre Bz", bz_d, bz_a),
        ("axial Bz at 50 mm", axial_d, last(&ams, "Axial", "Bz")),
        ("stored energy", w_d, metric(&ams, "Dom", "stored energy")),
        ("flux linkage", psi_d, last(&ams, "Coil", "flux linkage Ψ")),
    ] {
        assert!(rel(a, d) < 1e-6, "{what}: CG + AMS {a:e} vs direct {d:e}");
    }
}
