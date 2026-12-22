//! Bimetallic strip built as a model: two thermo-elastic `fe_solid` parts of different materials, bonded with a
//! `node_face_tie`, supported by per-axis `fixed_support` rollers and heated uniformly (`temperature_bc`).
//!
//! `bimetal_strip_timoshenko` drives the same physics through `Sim` calls. This test goes through the model layer, so it
//! covers the multiphysics paths of the connector (`node_face_tie` between two multiphysics solids, projected on the
//! nearest master triangle with barycentric weights) and of the support (cx / cy / cz released one by one).
//!
//! Reference: Timoshenko, S., "Analysis of Bi-Metal Thermostats", J. Opt. Soc. Am. 11(3), 233-255 (1925). Two bonded
//! layers of thicknesses t1, t2 (h = t1 + t2), moduli E1, E2, thermal expansion coefficients α1, α2, uniform
//! temperature rise ΔT bend to the curvature
//!   κ = 6 (1+m)² Δα ΔT / ( h [ 3 (1+m)² + (1+m n) (m² + 1/(m n)) ] ),  m = t1/t2, n = E1/E2, Δα = |α2 − α1|,
//! which gives the tip deflection of a cantilever of length L (small rotation, κL ≪ 1) δ = κ L² / 2.
//!
//! Benchmark: L = 0.1 m, layers of 1 mm (m = 1) and width 2 mm, ν = 0, Δα = 12e-6 /K, ΔT = 100 K.
//! * n = 1 (E = 200 GPa both): κ = 1.5 Δα ΔT / h = 0.9 /m, δ = 4.5 mm.
//! * n = 2 (E1 = 200 GPa below, E2 = 100 GPa above): κ = 24 Δα ΔT / (16.5 h) = 0.8727 /m, δ = 4.364 mm.
//!
//! Supports (rollers, no rigid-body motion and no restraint of the free expansion): u_x = 0 on the root face x = 0,
//! u_y = 0 on the face y = 0 (the strain field is uniform in y, so u_y ∝ y vanishes there), u_z = 0 at one root node of
//! the interface. The nodes of the upper layer that lie on the interface are tied to the lower layer and carry no
//! support of their own (a support on a tied node would duplicate the tie).
//!
//! Tolerance: 5 % on the tip deflection (observed -3.1 % for n = 1 and -3.4 % for n = 2: trilinear `Hex8` with two
//! elements per layer through the thickness bends a little flexibly; the Sim-level companion observes -3.8 % and allows
//! 5 %). The two sides of the tied interface must agree within 2 % (tie quality, observed identical).
//!
//! Two solves: nonlinear static equilibrium (`static_nonlinear = true`, as the Sim-level companion), and the linear
//! static solve (`static_nonlinear = false`). The linear path of a tied multiphysics thermo-elastic pair does not give
//! the small-strain thermal bending: ΔT = 1 K gives +6.1e-5 m (expected 4.4e-5 m) and ΔT = 100 K gives -3.8e-4 m, i.e.
//! not proportional to ΔT. That second test keeps the honest assertion and fails until the linear path is fixed.

use crate::common::*;

const L: f64 = 0.1;
const T_LAYER: f64 = 0.001;
const H: f64 = 2.0 * T_LAYER;
const W: f64 = 0.002;
const ALPHA_BOT: f64 = 18.0e-6;
const ALPHA_TOP: f64 = 6.0e-6;
const DELTA_T: f64 = 100.0;
const T0: f64 = 293.0;
const MESH: f64 = 0.0005;

/// Timoshenko (1925) curvature of a bimetal strip.
fn timoshenko_curvature(m: f64, n: f64, d_alpha: f64, d_t: f64, h: f64) -> f64 {
    6.0 * (1.0 + m).powi(2) * d_alpha * d_t / (h * (3.0 * (1.0 + m).powi(2) + (1.0 + m * n) * (m * m + 1.0 / (m * n))))
}

fn layer_params(e: f64, alpha: f64) -> Vec<(&'static str, Value)> {
    vec![
        ("physics", ch("Thermo-elastic (multiphysics)")),
        ("element", ch("Hexa 8 (corotational)")),
        ("size", n(MESH)),
        ("min_size", n(MESH)),
        ("E", n(e)),
        ("nu", n(0.0)),
        ("rho", n(7800.0)),
        ("alpha", n(alpha)),
        ("T0", n(T0)),
        ("gravity", b(false)),
    ]
}

/// Roller support on one translation axis: the other axes and all rotations stay free.
fn roller(bld: &mut B, name: &str, axis: usize, part: u32, area: &str, y: f32) {
    let mut flags = [false; 3];
    flags[axis] = true;
    let s = bld.add(
        "fixed_support",
        name,
        60.0,
        y,
        &[
            ("cx", b(flags[0])),
            ("cy", b(flags[1])),
            ("cz", b(flags[2])),
            ("crx", b(false)),
            ("cry", b(false)),
            ("crz", b(false)),
        ],
    );
    bld.con(s, "to", part, area);
}

/// Bottom layer (α1, E1) and top layer (α2, E2) tied across z = H/2; returns the tip deflection of the bottom layer
/// interface relative to its root, and the tip deflection seen from the top layer.
fn run_bilayer(e_bot: f64, e_top: f64, nonlinear: bool) -> (f64, f64) {
    let zi = T_LAYER;
    let mut bld = B::new("bilayer", "");
    let bot = bld.add("fe_solid", "Lower layer", 300.0, 300.0, &layer_params(e_bot, ALPHA_BOT));
    bld.set_fe(
        bot,
        solid_box(
            [0.0, 0.0, 0.0],
            [L, W, zi],
            vec![
                plane_area("x0", [0.0; 3], [1.0, 0.0, 0.0]),
                plane_area("y0", [0.0; 3], [0.0, 1.0, 0.0]),
                plane_area("top", [0.0, 0.0, zi], [0.0, 0.0, 1.0]),
                near_area("pin", [0.0, 0.0, zi]),
                box_area("root_if", [-1e-6, -1.0, zi - 1e-6], [1e-6, 1.0, zi + 1e-6]),
                box_area("tip_if", [L - 1e-6, -1.0, zi - 1e-6], [L + 1e-6, 1.0, zi + 1e-6]),
                all_area("all"),
            ],
        ),
    );
    let top = bld.add("fe_solid", "Upper layer", 300.0, 100.0, &layer_params(e_top, ALPHA_TOP));
    // the interface row (z = H/2) of the upper layer is tied, not supported: the root and symmetry areas start above it
    bld.set_fe(
        top,
        solid_box(
            [0.0, 0.0, zi],
            [L, W, H],
            vec![
                box_area("x0_free", [-1e-6, -1.0, zi + 1e-5], [1e-6, 1.0, H + 1e-6]),
                box_area("y0_free", [-1.0, -1e-6, zi + 1e-5], [L + 1.0, 1e-6, H + 1e-6]),
                plane_area("bottom", [0.0, 0.0, zi], [0.0, 0.0, 1.0]),
                box_area("tip_if", [L - 1e-6, -1.0, zi - 1e-6], [L + 1e-6, 1.0, zi + 1e-6]),
                all_area("all"),
            ],
        ),
    );
    // bond: the nodes of the upper layer's lower face follow the surface of the lower layer's upper face
    let tie = bld.add("node_face_tie", "Bond", 500.0, 200.0, &[("max_gap", n(1e-4))]);
    bld.con(tie, "nodes", top, "bottom");
    bld.con(tie, "faces", bot, "top");

    roller(&mut bld, "Root x lower", 0, bot, "x0", 400.0);
    roller(&mut bld, "Sym y lower", 1, bot, "y0", 430.0);
    roller(&mut bld, "Pin z", 2, bot, "pin", 460.0);
    roller(&mut bld, "Root x upper", 0, top, "x0_free", 40.0);
    roller(&mut bld, "Sym y upper", 1, top, "y0_free", 70.0);

    for (i, part) in [bot, top].into_iter().enumerate() {
        let t = bld.add(
            "temperature_bc",
            &format!("Heat {i}"),
            600.0,
            100.0 + 200.0 * i as f32,
            &[("T", f(FnSpec::Const { v: T0 + DELTA_T }))],
        );
        bld.con(t, "surface", part, "all");
    }
    let mut p = bld.p;
    p.study.kind = StudyKind::Static;
    p.study.static_nonlinear = nonlinear;
    p.study.gravity = [0.0; 3];
    let r = run(&p, 0);
    let w_bot = last(&r, "Lower layer", "tip_if mean displacement z") - last(&r, "Lower layer", "root_if mean displacement z");
    let w_top = last(&r, "Upper layer", "tip_if mean displacement z") - last(&r, "Lower layer", "root_if mean displacement z");
    (w_bot, w_top)
}

fn check_bilayers(nonlinear: bool) {
    let d_alpha = ALPHA_BOT - ALPHA_TOP;
    for (e_bot, e_top) in [(200.0e9, 200.0e9), (200.0e9, 100.0e9)] {
        let kappa = timoshenko_curvature(1.0, e_bot / e_top, d_alpha, DELTA_T, H);
        let delta = 0.5 * kappa * L * L;
        let (w_bot, w_top) = run_bilayer(e_bot, e_top, nonlinear);
        println!(
            "bimetal model-level (nonlinear = {nonlinear}, E1/E2 = {}): tip {:.4} mm (lower side), {:.4} mm (upper side) vs Timoshenko {:.4} mm",
            e_bot / e_top,
            w_bot * 1e3,
            w_top * 1e3,
            delta * 1e3
        );
        measure(&format!("tip_n{}_{}", (e_bot / e_top) as i32, if nonlinear { "nl" } else { "lin" }), w_bot, delta);
        assert!(w_bot > 0.0, "the lower layer expands more, the strip must curve up: tip {w_bot:.6e} m");
        assert!(rel(w_bot, delta) < 0.05, "E1/E2 = {}: tip {w_bot:.6e} m vs Timoshenko {delta:.6e} m", e_bot / e_top);
        assert!(rel(w_top, w_bot) < 0.02, "tied sides disagree: {w_top:.6e} m vs {w_bot:.6e} m");
    }
}

#[test]
fn bimetal_strip_model_level_tie() {
    check_bilayers(true);
}

#[test]
fn bimetal_strip_model_level_tie_linear_static() {
    check_bilayers(false);
}
