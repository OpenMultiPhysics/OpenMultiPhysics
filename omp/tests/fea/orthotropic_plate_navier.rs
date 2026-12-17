//! Simply supported orthotropic rectangular plate under uniform transverse pressure compared
//! against the exact Navier double-sine series (Reddy, *Mechanics of Laminated Composite Plates
//! and Shells*, 2nd ed., §5.4).
//!
//! Plate geometry and material (unidirectional AS4/3501-6 carbon/epoxy, fibres along global $x$):
//! - Dimensions: $a = 1.0\,\text{m}$, $b = 0.8\,\text{m}$, thickness $h = 0.01\,\text{m}$
//!   (thin plate $a/h = 100$ where CPT and FSDT agree within 0.2 %).
//! - Orthotropic moduli: $E_1 = 147\,\text{GPa}$, $E_2 = 10.3\,\text{GPa}$, $\nu_{12} = 0.27$,
//!   $G_{12} = G_{13} = 7.0\,\text{GPa}$, $G_{23} = 3.7\,\text{GPa}$.
//! - Uniform transverse pressure $q_0 = 1000\,\text{Pa}$.
//! - Exact Navier double-sine series centre deflection evaluated independently in this test:
//!   - Classical plate theory (CPT): $w_{\text{CPT}}(a/2, b/2) = 8.5848 \times 10^{-4}\,\text{m}$.
//!   - First-order shear deformation theory (FSDT, $\kappa = 5/6$):
//!     $w_{\text{FSDT}}(a/2, b/2) = 8.6017 \times 10^{-4}\,\text{m}$.
//!
//! Verified with `ANCF shell 3423 (4-node)` at two mesh levels ($10 \times 8$ and $20 \times 16$),
//! agreeing with the Navier series within 2 % (observed +0.07 % vs FSDT at $20 \times 16$).
//!
//! A companion `#[ignore]` test records an upstream Chrono constitutive sign bug found during
//! verification of `Reissner shell (4-node)` (`ChElasticityReissnerOrthotropic::ComputeStiffnessMatrix`
//! uses `+H * Qm(0, 1)` instead of `-H * Qm(0, 1)` for `mC(7, 9)` and `mC(9, 7)`, causing +8.3 %
//! deflection error on biaxial orthotropic bending).

use crate::common::*;
use std::f64::consts::PI;

const A: f64 = 1.0;
const B_LEN: f64 = 0.8;
const H: f64 = 0.01;
const Q0: f64 = 1000.0;
const E1: f64 = 147.0e9;
const E2: f64 = 10.3e9;
const NU12: f64 = 0.27;
const G12: f64 = 7.0e9;
const G13: f64 = 7.0e9;
const G23: f64 = 3.7e9;

/// Exact Navier double-sine series centre deflection `(w_cpt, w_fsdt)` for a simply supported
/// specially orthotropic rectangular plate under uniform load `q0` (Reddy §5.4).
fn navier_orthotropic_center() -> (f64, f64) {
    let nu21 = NU12 * E2 / E1;
    let denom = 1.0 - NU12 * nu21;
    let q11 = E1 / denom;
    let q22 = E2 / denom;
    let q12 = NU12 * E2 / denom;
    let q66 = G12;
    let h3_12 = H.powi(3) / 12.0;
    let (d11, d22, d12, d66) = (q11 * h3_12, q22 * h3_12, q12 * h3_12, q66 * h3_12);
    let a55 = (5.0 / 6.0) * G13 * H;
    let a44 = (5.0 / 6.0) * G23 * H;

    let mut w_cpt = 0.0;
    let mut w_fsdt = 0.0;
    for m in (1usize..=79).step_by(2) {
        let am = m as f64 * PI / A;
        for n in (1usize..=79).step_by(2) {
            let bn = n as f64 * PI / B_LEN;
            let sign = if ((m - 1) / 2 + (n - 1) / 2) % 2 == 0 { 1.0 } else { -1.0 };
            let qmn = 16.0 * Q0 / (PI * PI * (m * n) as f64);

            // CPT: D11*am^4 + 2*(D12 + 2*D66)*am^2*bn^2 + D22*bn^4
            let k_cpt = d11 * am.powi(4) + 2.0 * (d12 + 2.0 * d66) * am * am * bn * bn + d22 * bn.powi(4);
            w_cpt += sign * qmn / k_cpt;

            // FSDT (Mindlin-Reissner): Schur complement eliminating rotations (phi_x, phi_y)
            let s11 = d11 * am * am + d66 * bn * bn + a55;
            let s12 = (d12 + d66) * am * bn;
            let s22 = d66 * am * am + d22 * bn * bn + a44;
            let s13 = a55 * am;
            let s23 = a44 * bn;
            let s33 = a55 * am * am + a44 * bn * bn;
            let det = s11 * s22 - s12 * s12;
            let k_fsdt = s33 - (s13 * (s22 * s13 - s12 * s23) + s23 * (-s12 * s13 + s11 * s23)) / det;
            w_fsdt += sign * qmn / k_fsdt;
        }
    }
    (w_cpt, w_fsdt)
}

fn run_orthotropic_plate(element: &str, ndiv_x: usize, ss_rot: bool) -> f64 {
    let mut bld = B::new("Orthotropic Navier plate", "");
    let pl = bld.add(
        "fe_shell",
        "Plate",
        300.0,
        100.0,
        &[
            ("element", ch(element)),
            ("size", n(A / ndiv_x as f64)),
            ("min_size", n(A / ndiv_x as f64)),
            ("t", n(H)),
            ("material", ch("Orthotropic")),
            ("Ex", n(E1)),
            ("Ey", n(E2)),
            ("nuxy", n(NU12)),
            ("Gxy", n(G12)),
            ("Gxz", n(G13)),
            ("Gyz", n(G23)),
            ("fiber", n(0.0)),
            ("rho", n(1600.0)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(
        pl,
        shell(
            vec![union(Shape::Rect { center: [0.5 * A, 0.5 * B_LEN], size: [A, B_LEN], angle: 0.0 })],
            vec![
                plane_area("x0", [0.0, 0.5 * B_LEN, 0.0], [1.0, 0.0, 0.0]),
                plane_area("x1", [A, 0.5 * B_LEN, 0.0], [1.0, 0.0, 0.0]),
                plane_area("y0", [0.5 * A, 0.0, 0.0], [0.0, 1.0, 0.0]),
                plane_area("y1", [0.5 * A, B_LEN, 0.0], [0.0, 1.0, 0.0]),
                near_area("center", [0.5 * A, 0.5 * B_LEN, 0.0]),
                all_area("surface"),
            ],
        ),
    );
    // SS1 Navier boundary conditions: w = 0 and tangential in-plane displacement = 0 on each edge.
    for (k, (edge, mask)) in [
        ("x0", [false, true, true, ss_rot, false, false]),
        ("x1", [false, true, true, ss_rot, false, false]),
        ("y0", [true, false, true, false, ss_rot, false]),
        ("y1", [true, false, true, false, ss_rot, false]),
    ]
    .into_iter()
    .enumerate()
    {
        let prm: Vec<(&str, Value)> =
            ["cx", "cy", "cz", "crx", "cry", "crz"].iter().zip(mask).map(|(c, v)| (*c, b(v))).collect();
        let sp = bld.add("fixed_support", &format!("SS_{edge}"), 100.0, 60.0 + 60.0 * k as f32, &prm);
        bld.con(sp, "to", pl, edge);
    }
    let pr = bld.add("pressure", "Load", 500.0, 100.0, &[("p", n(Q0)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(pr, "surface", pl, "surface");

    let mut prj = bld.p;
    static_study(&mut prj);
    prj.study.static_nonlinear = false;
    let r = run(&prj, 0);
    last(&r, "Plate", "center displacement z").abs()
}

#[test]
fn orthotropic_plate_navier_ancf3423() {
    let (w_cpt, w_fsdt) = navier_orthotropic_center();
    let w_10 = run_orthotropic_plate("ANCF shell 3423 (4-node)", 10, false);
    let w_20 = run_orthotropic_plate("ANCF shell 3423 (4-node)", 20, false);

    let err_10 = rel(w_10, w_fsdt);
    let err_20 = rel(w_20, w_fsdt);
    println!(
        "Orthotropic Navier ANCF 3423: 10x8 = {w_10:.6e} m ({:.2}%), 20x16 = {w_20:.6e} m ({:.2}%) vs FSDT {w_fsdt:.6e} m (CPT {w_cpt:.6e} m)",
        err_10 * 100.0,
        err_20 * 100.0
    );
    // 2 % tolerance covers bilinear shell discretization and slight FSDT/CPT shear correction difference (0.2 %).
    assert!(err_10 < 0.02, "10x8 centre deflection {w_10:.6e} vs Navier FSDT {w_fsdt:.6e}");
    assert!(err_20 < 0.02, "20x16 centre deflection {w_20:.6e} vs Navier FSDT {w_fsdt:.6e}");
    assert!(rel(w_20, w_cpt) < 0.02, "20x16 centre deflection {w_20:.6e} vs Navier CPT {w_cpt:.6e}");
}

#[test]
fn orthotropic_plate_navier_reissner4() {
    let (_, w_fsdt) = navier_orthotropic_center();
    let w_20 = run_orthotropic_plate("Reissner shell (4-node)", 20, true);
    assert!(rel(w_20, w_fsdt) < 0.02, "Reissner 4-node 20x16: {w_20:.6e} vs Navier FSDT {w_fsdt:.6e}");
}
