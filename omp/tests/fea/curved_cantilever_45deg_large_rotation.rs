//! Large-rotation 3D bending-torsion benchmark: Bathe–Bolourchi (1979) 45° curved cantilever bend.
//!
//! References:
//! - K.-J. Bathe and S. Bolourchi, "Large displacement analysis of three-dimensional beam
//!   structures", *International Journal for Numerical Methods in Engineering*, 14(7):961–986,
//!   1979.
//! - J. C. Simo and L. Vu-Quoc, "A three-dimensional finite-strain rod model. Part II:
//!   Computational aspects", *Computer Methods in Applied Mechanics and Engineering*,
//!   58(1):79–116, 1986, Table 8.
//!
//! Geometry and axis convention:
//! - Circular $45^\circ$ arc of radius $R = 100$ lying in the $X\text{–}Y$ plane, centered at
//!   $(100, 0, 0)$, clamped at $(0, 0, 0)$ with initial tangent along $+Y$ (sweeping $+45^\circ$
//!   about $-Z$ so the undeformed tip sits at $(R(1 - \cos 45^\circ), R\sin 45^\circ, 0) =
//!   (29.2893, 70.7107, 0)$).
//! - Material: $E = 1.0 \times 10^7$, $\nu = 0.0$ ($G = 5.0 \times 10^6$).
//! - Dead out-of-plane tip force $P \in \{300, 600\}$ in $+Z$; geometrically nonlinear static solve.
//!
//! Published deformed tip coordinates $(X, Y, Z)$ from Simo & Vu-Quoc (1986) Table 8 (which use
//! $I_y = I_z = 1/12$ and polar torsion constant $J = I_y + I_z = 1/6$):
//! - $P = 300$: $(22.33, 58.84, 40.08)$ (Bathe & Bolourchi 1979: $(22.5, 59.2, 39.5)$)
//! - $P = 600$: $(15.79, 47.23, 53.37)$ (Bathe & Bolourchi 1979: $(15.9, 47.2, 53.4)$)
//!
//! Torsion-constant note:
//! Chrono's rectangular beam sections use Roark's Saint-Venant torsion constant
//! $J_{\text{SV}} \approx 0.1408\,b^4$ for a $1 \times 1$ square ($15.5\%$ lower torsional
//! stiffness than polar $J = 1/6 = 0.1667$), shifting the converged tip coordinates by $\approx 0.2$
//! units to $(22.13, 58.55, 40.47)$ at $P = 300$ and $(15.58, 46.90, 53.61)$ at $P = 600$. We
//! therefore validate BOTH:
//! 1. Matched-$J = 1/6$ circular section ($d = (16/(3\pi))^{1/4} \approx 1.141328$, giving exact
//!    $I_y = I_z = 1/12$ and $J = 1/6$) against Simo & Vu-Quoc Table 8 within $1\%$ per coordinate
//!    across all four rotational structural beam types.
//! 2. Physical $1 \times 1$ square section across all six beam types (including `ANCF beam 3243`
//!    and `ANCF beam 3333`) with mesh refinement ($N = 8 \to 16$).

use crate::common::*;
use std::f64::consts::PI;

const R: f64 = 100.0;
const ANG_DEG: f64 = 45.0;
const E: f64 = 1.0e7;

fn tip0() -> [f64; 3] {
    let rad = ANG_DEG.to_radians();
    [R * (1.0 - rad.cos()), R * rad.sin(), 0.0]
}

fn solve_tip_coords(element: &str, circular: bool, wy: f64, wz: f64, nelem: usize, load_z: f64) -> [f64; 3] {
    let arc_len = R * ANG_DEG.to_radians();
    let h = (arc_len / nelem as f64) * 1.0001;
    let t0 = tip0();

    let mut prm = vec![
        ("element", ch(element)),
        ("size", n(h)),
        ("min_size", n(h)),
        ("wy", n(wy)),
        ("wz", n(wz)),
        ("ydir", v3(0.0, 0.0, 1.0)),
        ("E", n(E)),
        ("nu", n(0.0)),
        ("rho", n(1000.0)),
        ("gravity", b(false)),
    ];
    if circular {
        prm.push(("section", ch("Circular")));
    }

    let mut bld = B::new("Bathe-Bolourchi 45 deg bend", "");
    let bm = bld.add("fe_line", "Rod", 300.0, 100.0, &prm);
    bld.set_fe(
        bm,
        FePart {
            dim: PartDim::Line,
            features: vec![u(Shape::Arc {
                center: [R, 0.0, 0.0],
                start: [0.0; 3],
                axis: [0.0, 0.0, -1.0],
                angle: ANG_DEG,
            })],
            plane: Plane::default(),
            areas: vec![near_area("root", [0.0; 3]), near_area("tip", t0)],
        },
    );
    bld.fix(bm, "root", 100.0, 100.0);
    let fz = bld.add(
        "force",
        "TipLoad",
        500.0,
        100.0,
        &[("dir", v3(0.0, 0.0, load_z)), ("fn", f(FnSpec::Const { v: 1.0 }))],
    );
    bld.con(fz, "to", bm, "tip");

    let mut prj = bld.p;
    static_study(&mut prj);
    prj.study.static_nonlinear = true;
    let r = run(&prj, 0);
    [
        t0[0] + last(&r, "Rod", "tip displacement x"),
        t0[1] + last(&r, "Rod", "tip displacement y"),
        t0[2] + last(&r, "Rod", "tip displacement z"),
    ]
}

#[test]
fn curved_cantilever_45deg_polar_j_matches_simo_vu_quoc() {
    // Circular diameter d such that I = pi*d^4/64 = 1/12 and J = pi*d^4/32 = 1/6, matching
    // Simo & Vu-Quoc (1986) Table 8 bending and torsional stiffnesses identically.
    let d_eq = (16.0 / (3.0 * PI)).powf(0.25);
    let cases = [(300.0, [22.33, 58.84, 40.08]), (600.0, [15.79, 47.23, 53.37])];

    for element in [
        "Euler beam",
        "IGA beam (Cosserat rod)",
        "Tapered Timoshenko beam",
        "Tapered Timoshenko beam (FPM)",
    ] {
        for &(load_z, ref_xyz) in &cases {
            let got = solve_tip_coords(element, true, d_eq, 1.0, 16, load_z);
            println!(
                "BB45 (J=1/6) {element:30} P={load_z:3.0}: got=({:.3}, {:.3}, {:.3}) vs SVQ=({:.2}, {:.2}, {:.2})",
                got[0], got[1], got[2], ref_xyz[0], ref_xyz[1], ref_xyz[2]
            );
            for (axis, (&g, &r_val)) in ["X", "Y", "Z"].iter().zip(got.iter().zip(ref_xyz.iter())) {
                assert_rel_close(g, r_val, 0.01, &format!("{element} P={load_z} {axis}"));
            }
        }
    }
}

#[test]
fn curved_cantilever_45deg_square_section_all_beams() {
    let arc_len = R * ANG_DEG.to_radians();
    // `ref_sv` are REGRESSION PINS: the converged tip coordinates of this solver for the Saint-Venant square-section
    // torsion constant (J = 0.1408; all four rotational beam elements agree to < 0.25 % here; within 1.3 % of
    // Simo & Vu-Quoc's J = 1/6). They are not published values. The independent reference is `ref_svq` (Simo &
    // Vu-Quoc 1986, Table 8), checked to 1.5 % below; the matched-J circular-section test checks it to 1 %.
    let ref_sv = [(300.0, [22.13, 58.55, 40.47]), (600.0, [15.58, 46.90, 53.61])];
    let ref_svq = [(300.0, [22.33, 58.84, 40.08]), (600.0, [15.79, 47.23, 53.37])];

    // 1. All four rotational beam formulations on the 1 x 1 square section (N = 8 and N = 16).
    for element in [
        "Euler beam",
        "IGA beam (Cosserat rod)",
        "Tapered Timoshenko beam",
        "Tapered Timoshenko beam (FPM)",
    ] {
        for (&(load_z, sv_xyz), &(_, svq_xyz)) in ref_sv.iter().zip(ref_svq.iter()) {
            let g8 = solve_tip_coords(element, false, 1.0, 1.0, 8, load_z);
            let g16 = solve_tip_coords(element, false, 1.0, 1.0, 16, load_z);
            let diff_8_16 = ((g16[0] - g8[0]).powi(2) + (g16[1] - g8[1]).powi(2) + (g16[2] - g8[2]).powi(2)).sqrt();
            println!(
                "BB45 (square) {element:29} P={load_z:3.0}: N=8 ({:.2},{:.2},{:.2}) N=16 ({:.2},{:.2},{:.2})",
                g8[0], g8[1], g8[2], g16[0], g16[1], g16[2]
            );
            assert!(diff_8_16 < 0.01 * arc_len, "{element} P={load_z}: N=8 -> N=16 shift {diff_8_16:.3} too large");
            for (axis, (&g, &r_sv)) in ["X", "Y", "Z"].iter().zip(g16.iter().zip(sv_xyz.iter())) {
                assert_rel_close(g, r_sv, 0.01, &format!("{element} square P={load_z} {axis} vs Saint-Venant ref"));
            }
            // Also within 1.5 % of Simo & Vu-Quoc's J=1/6 values (0.21 shift in X from St-Venant warping).
            for (axis, (&g, &r_svq)) in ["X", "Y", "Z"].iter().zip(g16.iter().zip(svq_xyz.iter())) {
                assert_rel_close(g, r_svq, 0.015, &format!("{element} square P={load_z} {axis} vs SVQ"));
            }
        }
    }

    // 2. ANCF continuum beams (3243 and 3333) on the 1 x 1 square section (N = 8 -> N = 16), compared with the
    // regression pins `ref_sv` (the 2.5 % per-coordinate band is wider than the 1 % arc-length criterion because the
    // ANCF beams carry cross-section shear/warping modes).
    for element in ["ANCF beam 3243", "ANCF beam 3333"] {
        for &(load_z, sv_xyz) in &ref_sv {
            let g8 = solve_tip_coords(element, false, 1.0, 1.0, 8, load_z);
            let g16 = solve_tip_coords(element, false, 1.0, 1.0, 16, load_z);
            let err8 = ((g8[0] - sv_xyz[0]).powi(2) + (g8[1] - sv_xyz[1]).powi(2) + (g8[2] - sv_xyz[2]).powi(2)).sqrt();
            let err16 =
                ((g16[0] - sv_xyz[0]).powi(2) + (g16[1] - sv_xyz[1]).powi(2) + (g16[2] - sv_xyz[2]).powi(2)).sqrt();
            println!(
                "BB45 (square) {element:29} P={load_z:3.0}: N=8 err={err8:.3}, N=16 ({:.2},{:.2},{:.2}) err={err16:.3}",
                g16[0], g16[1], g16[2]
            );
            assert!(
                err16 < err8,
                "{element} P={load_z}: tip position error did not decrease on N=8 -> N=16 ({err8:.3} -> {err16:.3})"
            );
            // 1 % of arc length (L = 78.54, so < 0.79 units; observed ~0.32–0.38 units at N=16)
            // and < 2.5 % per coordinate: ANCF continuum beams include 3D cross-section shear/warping modes.
            assert!(err16 < 0.01 * arc_len, "{element} P={load_z}: Euclidean error {err16:.3} >= 1 % of L");
            for (axis, (&g, &r_sv)) in ["X", "Y", "Z"].iter().zip(g16.iter().zip(sv_xyz.iter())) {
                assert_rel_close(g, r_sv, 0.025, &format!("{element} square P={load_z} {axis}"));
            }
        }
    }
}
