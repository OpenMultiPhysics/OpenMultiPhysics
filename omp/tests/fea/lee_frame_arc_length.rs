//! Lee's right-angle frame snap-through and snap-back benchmark with arc-length continuation.
//!
//! Reference: Lee, S.-L., Manuel, F. S., & Rossow, E. C., "Large Deflections and Stability of
//! Elastic Frames", *Journal of the Engineering Mechanics Division* (ASCE), Vol. 94, No. EM2,
//! pp. 521–533, April 1968.
//!
//! Problem definition (consistent dimensionless units):
//! - Planar right-angle frame in the $x\text{–}z$ plane with two equal legs of length $L = 120$:
//!   vertical leg from $(0, 0, 0)$ to $(0, 0, 120)$ and horizontal leg from $(0, 0, 120)$ to
//!   $(120, 0, 120)$, rigidly joined at the corner $(0, 0, 120)$ and pinned (rotation about $y$
//!   free) at both supports $(0, 0, 0)$ and $(120, 0, 120)$.
//! - Material and cross-section: $E = 720$, $\nu = 0$, rectangular section $w_y = 3$ (out-of-plane
//!   width) by $w_z = 2$ (in-plane depth), giving area $A = 6$ and in-plane second moment of area
//!   $I = w_y w_z^3 / 12 = 2$.
//! - Downward vertical reference load $P_{\text{ref}} = 1$ applied along the horizontal leg at
//!   distance $L/5 = 24$ from the corner, i.e. at $(24, 0, 120)$.
//! - Analytical / converged limit load: $P_{\text{cr}} L^2 / (E I) = 18.55$, which for
//!   $E I / L^2 = 720 \times 2 / 120^2 = 0.1$ yields $P_{\text{cr}} = 1.855$.
//!
//! Beyond the first limit point ($P_{\text{cr}} = 1.855$), the frame undergoes snap-through
//! (dropping through a negative-load unstable branch to $\lambda \approx -0.94$) and snap-back
//! (reversal of the vertical load-point displacement $w = -u_z$ along the equilibrium path) before
//! stiffening again toward $\lambda = 2.5$.
//!
//! Tolerance: 2 % on the limit load at 40 Euler beam elements (20 per leg; observed convergence:
//! 1.8656 (+0.57 %) at 20 elements, 1.8582 (+0.17 %) at 40 elements, 1.8556 (+0.03 %) at 80
//! elements).

use crate::common::*;

const L: f64 = 120.0;
const E_MOD: f64 = 720.0;
const WY: f64 = 3.0;
const WZ: f64 = 2.0;
const LOAD_X: f64 = 24.0;
const P_CR_REF: f64 = 1.855;

fn run_lee_frame(elem_size: f64) -> (f64, f64, f64, bool, f64) {
    let mut bld = B::new("Lee right-angle frame", "");
    let frame = bld.add(
        "fe_line",
        "Frame",
        300.0,
        100.0,
        &[
            ("element", ch("Euler beam")),
            ("size", n(elem_size)),
            ("min_size", n(elem_size)),
            ("section", ch("Rectangular")),
            ("wy", n(WY)),
            ("wz", n(WZ)),
            ("ydir", v3(0.0, 1.0, 0.0)),
            ("E", n(E_MOD)),
            ("nu", n(0.0)),
            ("rho", n(1.0)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(
        frame,
        line(
            vec![[0.0, 0.0, 0.0], [0.0, 0.0, L], [LOAD_X, 0.0, L], [L, 0.0, L]],
            vec![near_area("load_pt", [LOAD_X, 0.0, L])],
        ),
    );

    // Pinned supports at both ends: translations + out-of-plane rotations fixed, in-plane cry free.
    let pin_prm: Vec<(&str, Value)> = [
        ("cx", b(true)),
        ("cy", b(true)),
        ("cz", b(true)),
        ("crx", b(true)),
        ("cry", b(false)),
        ("crz", b(true)),
    ]
    .into();
    let pin_a = bld.add("fixed_support", "PinA", 100.0, 80.0, &pin_prm);
    bld.con(pin_a, "to", frame, "end A");
    let pin_b = bld.add("fixed_support", "PinB", 100.0, 160.0, &pin_prm);
    bld.con(pin_b, "to", frame, "end B");

    // In-plane guide at load point (prevents out-of-plane y/rx/rz drift while leaving x, z, ry free).
    let guide = bld.add(
        "fixed_support",
        "Guide",
        100.0,
        240.0,
        &[
            ("cx", b(false)),
            ("cy", b(true)),
            ("cz", b(false)),
            ("crx", b(true)),
            ("cry", b(false)),
            ("crz", b(true)),
        ],
    );
    bld.con(guide, "to", frame, "load_pt");

    let ld = bld.add("force", "Load", 500.0, 100.0, &[("dir", v3(0.0, 0.0, -1.0)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(ld, "to", frame, "load_pt");

    let mut prj = bld.p;
    prj.study.kind = StudyKind::Static;
    prj.study.gravity = [0.0; 3];
    prj.study.static_nonlinear = true;
    prj.study.static_continuation = omp::model::StaticContinuation::ArcLength;
    prj.study.arc_lambda_end = 2.5;
    prj.study.arc_dlambda = 0.04;
    prj.study.arc_steps = 300;
    prj.study.tol = 1e-8;

    let r = run(&prj, 0);
    let lambda = channel(&r, "study", "load factor");
    let uz = channel(&r, "Frame", "load_pt displacement z");
    assert_eq!(lambda.len(), uz.len());
    assert!(lambda.len() >= 40, "too few arc-length points: {}", lambda.len());

    // First local maximum of load factor along the path = snap-through limit load.
    let k_lim = (1..lambda.len() - 1)
        .find(|&k| lambda[k] > lambda[k - 1] && lambda[k] >= lambda[k + 1])
        .expect("snap-through limit point not found on arc-length path");
    let p_lim = lambda[k_lim];
    let lam_min = lambda.iter().copied().fold(f64::INFINITY, f64::min);
    let lam_end = *lambda.last().unwrap();
    let ws: Vec<f64> = uz.iter().map(|&z| -z).collect();
    let has_snapback = ws.windows(2).any(|w| w[1] < w[0] - 1e-3);
    let lim_metric = metric(&r, "study", "limit load factor");
    (p_lim, lam_min, lam_end, has_snapback, lim_metric)
}

#[test]
fn lee_frame_arc_length_snap_through_and_snap_back() {
    // 2 mesh levels: 20 elements (size = 12) and 40 elements (size = 6), verifying monotonic
    // convergence to Lee, Manuel & Rossow (1968) P_cr = 1.855 plus snap-through and snap-back.
    let (p20, lmin20, lend20, sb20, m20) = run_lee_frame(12.0);
    let (p40, lmin40, lend40, sb40, m40) = run_lee_frame(6.0);

    let err20 = rel(p20, P_CR_REF);
    let err40 = rel(p40, P_CR_REF);
    println!(
        "Lee frame: 20 elem P_cr = {p20:.5} (err {:.2}%, lmin={lmin20:.4}, snapback={sb20}); \
         40 elem P_cr = {p40:.5} (err {:.2}%, lmin={lmin40:.4}, snapback={sb40})",
        err20 * 100.0,
        err40 * 100.0
    );

    assert!(err40 < err20, "limit load error must decrease on mesh refinement: {err20:.4} -> {err40:.4}");
    // 2 % tolerance (observed 0.17 % at 40 elements; discrete arc-length step samples within ~0.2 % of exact peak).
    assert!(err40 < 0.02, "Lee frame 40-elem limit load {p40:.5} vs {P_CR_REF} (rel_err = {err40:.4})");
    assert!(rel(m40, P_CR_REF) < 0.02, "limit load factor metric {m40:.5} vs {P_CR_REF}");
    assert!(rel(m20, p20) < 1e-6, "study metric {m20} should match path limit load {p20}");

    // Must traverse the negative-load unstable branch (snap-through) and exhibit vertical
    // displacement reversal (snap-back) before recovering to lambda_end = 2.5.
    assert!(lmin40 < -0.8, "path did not reach negative snap-through branch: lmin = {lmin40:.4}");
    assert!(sb20 && sb40, "expected snap-back (dw < 0 along path): sb20={sb20}, sb40={sb40}");
    assert!(rel(lend20, 2.5) < 1e-6 && rel(lend40, 2.5) < 1e-6, "arc-length end: {lend20}, {lend40}");
}
