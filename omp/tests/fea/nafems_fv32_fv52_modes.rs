//! NAFEMS free-vibration benchmarks FV32 (cantilevered tapered membrane) and FV52 (simply
//! supported thick square plate).
//!
//! Reference: NAFEMS, *The Standard NAFEMS Benchmarks* (TNSB, Rev. 3), October 1990.
//!
//! 1. **FV32 — Cantilevered Tapered Membrane (in-plane modes)**:
//!    - Symmetric trapezoid of length $L = 10\,\text{m}$, root width $5\,\text{m}$ at $x = 0$,
//!      tip width $1\,\text{m}$ at $x = 10\,\text{m}$, thickness $t = 0.05\,\text{m}$.
//!    - $E = 200\,\text{GPa}$, $\nu = 0.3$, $\rho = 8000\,\text{kg/m}^3$.
//!    - Clamped at $x = 0$ ($u_x = u_y = 0$), out-of-plane motion suppressed ($u_z = 0$).
//!    - Target natural frequencies: Mode 1 = **44.623 Hz**, Mode 2 = **130.03 Hz**,
//!      Mode 3 = **162.70 Hz** (1 % tolerance, verified at 2 mesh levels with `Reissner shell`).
//!
//! 2. **FV52 — Simply Supported "Solid" Square Plate**:
//!    - Thick square plate $10 \times 10 \times 1\,\text{m}$ ($h/a = 0.1$),
//!      $E = 200\,\text{GPa}$, $\nu = 0.3$, $\rho = 8000\,\text{kg/m}^3$.
//!    - Two boundary-condition conventions appear in the literature for FV52, and both are
//!      verified here with 3D quadratic `Hexa 20 (corotational)` elements on a quarter-plate
//!      symmetry model ($[0, 5] \times [0, 5] \times [-0.5, 0.5]\,\text{m}$, symmetry rollers on
//!      $x = 5$ and $y = 5$ removing all three in-plane rigid-body modes cleanly):
//!      - **Soft simple support (NAFEMS TNSB Rev. 3 original 3D solid target)**: $u_z = 0$ on
//!        the four outer perimeter side faces with in-plane $u_x, u_y$ free. First bending mode
//!        target = **44.092 Hz** (observed 44.313 -> 44.144 Hz, +0.12 % at fine mesh).
//!      - **Hard 3D / Mindlin simple support (analytical thick-plate target)**: $u_z = 0$ and
//!        zero tangential in-plane displacement on the four outer side faces ($u_y = 0$ on $x = 0$,
//!        $u_x = 0$ on $y = 0$). Matches the exact closed-form Mindlin plate dispersion relation
//!        ($\kappa = \pi^2/12$: $45.895\,\text{Hz}$) and published modified FV52 target =
//!        **45.897 Hz** (observed 45.842 -> 45.905 Hz, +0.02 % at fine mesh).

use crate::common::*;

const E_MOD: f64 = 200.0e9;
const NU: f64 = 0.3;
const RHO: f64 = 8000.0;

fn add_sup(bld: &mut B, name: &str, part: u32, area: &str, mask: [bool; 6], y: f32) {
    let prm: Vec<(&str, Value)> =
        ["cx", "cy", "cz", "crx", "cry", "crz"].iter().zip(mask).map(|(k, v)| (*k, b(v))).collect();
    let sp = bld.add("fixed_support", name, 100.0, y, &prm);
    bld.con(sp, "to", part, area);
}

fn run_fv32_shell(elem_size: f64) -> Vec<f64> {
    let mut bld = B::new("NAFEMS FV32", "");
    let mem = bld.add(
        "fe_shell",
        "Membrane",
        300.0,
        100.0,
        &[
            ("element", ch("Reissner shell (4-node)")),
            ("size", n(elem_size)),
            ("min_size", n(elem_size)),
            ("t", n(0.05)),
            ("E", n(E_MOD)),
            ("nu", n(NU)),
            ("rho", n(RHO)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(
        mem,
        shell(
            vec![union(Shape::Polygon { pts: vec![[0.0, -2.5], [10.0, -0.5], [10.0, 0.5], [0.0, 2.5]] })],
            vec![plane_area("root", [0.0; 3], [1.0, 0.0, 0.0]), all_area("all")],
        ),
    );
    add_sup(&mut bld, "Root", mem, "root", [true, true, true, true, true, true], 60.0);
    add_sup(&mut bld, "InPlane", mem, "all", [false, false, true, true, true, false], 140.0);

    let mut prj = bld.p;
    prj.study.kind = StudyKind::Modal;
    prj.study.gravity = [0.0; 3];
    prj.study.n_modes = 6;
    let r = run(&prj, 0);
    r.modes.iter().map(|m| m.freq).collect()
}

fn run_fv52_quarter_hex20(elem_size: f64, hard_ss: bool) -> Vec<f64> {
    let mut bld = B::new("NAFEMS FV52 quarter", "");
    let pl = bld.add(
        "fe_solid",
        "Plate",
        300.0,
        100.0,
        &[
            ("element", ch("Hexa 20 (corotational)")),
            ("size", n(elem_size)),
            ("min_size", n(elem_size)),
            ("E", n(E_MOD)),
            ("nu", n(NU)),
            ("rho", n(RHO)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(
        pl,
        solid_box(
            [0.0, 0.0, -0.5],
            [5.0, 5.0, 0.5],
            vec![
                plane_area("sym_x", [5.0, 2.5, 0.0], [1.0, 0.0, 0.0]),
                plane_area("sym_y", [2.5, 5.0, 0.0], [0.0, 1.0, 0.0]),
                plane_area("x0", [0.0, 2.5, 0.0], [1.0, 0.0, 0.0]),
                plane_area("y0", [2.5, 0.0, 0.0], [0.0, 1.0, 0.0]),
            ],
        ),
    );
    add_sup(&mut bld, "SymX", pl, "sym_x", [true, false, false, false, false, false], 40.0);
    add_sup(&mut bld, "SymY", pl, "sym_y", [false, true, false, false, false, false], 100.0);
    add_sup(&mut bld, "EdgeX0", pl, "x0", [false, hard_ss, true, false, false, false], 160.0);
    add_sup(&mut bld, "EdgeY0", pl, "y0", [hard_ss, false, true, false, false, false], 220.0);

    let mut prj = bld.p;
    prj.study.kind = StudyKind::Modal;
    prj.study.gravity = [0.0; 3];
    prj.study.n_modes = 4;
    let r = run(&prj, 0);
    r.modes.iter().map(|m| m.freq).collect()
}

/// Exact analytical Mindlin-Reissner first flexural frequency [Hz] for a hard simply supported
/// square plate ($a \times a \times h$) with shear correction factor $\kappa$.
fn mindlin_square_f11(a: f64, h: f64, e: f64, nu: f64, rho: f64, kappa: f64) -> f64 {
    let d = e * h.powi(3) / (12.0 * (1.0 - nu * nu));
    let g = e / (2.0 * (1.0 + nu));
    let s = kappa * g * h;
    let i0 = rho * h;
    let i2 = rho * h.powi(3) / 12.0;
    let k2 = 2.0 * (std::f64::consts::PI / a).powi(2);
    let qa = i0 * i2;
    let qb = -(i0 * (d * k2 + s) + i2 * s * k2);
    let qc = d * s * k2 * k2;
    let w2 = (-qb - (qb * qb - 4.0 * qa * qc).sqrt()) / (2.0 * qa);
    w2.sqrt() / std::f64::consts::TAU
}

/// Exact 3D linear-elasticity first flexural frequency [Hz] for a hard simply supported square
/// plate ($a \times a \times h$) via the antisymmetric Rayleigh–Lamb $A_0$ dispersion relation
/// (Srinivas, Joga Rao & Rao 1970, *J. Sound Vib.* 12(2):187–199).
fn srinivas_3d_square_f11(a: f64, h: f64, e: f64, nu: f64, rho: f64) -> f64 {
    let g = e / (2.0 * (1.0 + nu));
    let cs = (g / rho).sqrt();
    let cp = (e * (1.0 - nu) / (rho * (1.0 + nu) * (1.0 - 2.0 * nu))).sqrt();
    let k = (2.0_f64).sqrt() * std::f64::consts::PI / a;
    let disp = |w: f64| -> f64 {
        let p = (k * k - (w / cp).powi(2)).sqrt();
        let q = (k * k - (w / cs).powi(2)).sqrt();
        4.0 * k * k * p * q * (0.5 * p * h).cosh() * (0.5 * q * h).sinh()
            - (k * k + q * q).powi(2) * (0.5 * p * h).sinh() * (0.5 * q * h).cosh()
    };
    let f_m = mindlin_square_f11(a, h, e, nu, rho, std::f64::consts::PI.powi(2) / 12.0);
    let mut lo = 0.5 * std::f64::consts::TAU * f_m;
    let mut hi = 0.999 * k * cs;
    let mut glo = disp(lo);
    debug_assert!(glo * disp(hi) < 0.0, "Rayleigh-Lamb A0 bracket did not change sign");
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let gm = disp(mid);
        if (gm > 0.0) == (glo > 0.0) {
            lo = mid;
            glo = gm;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi) / std::f64::consts::TAU
}

#[test]
fn nafems_fv32_tapered_cantilever_membrane() {
    let target = [44.623_f64, 130.03, 162.70];
    let f_coarse = run_fv32_shell(0.625);
    let f_fine = run_fv32_shell(0.3125);
    assert!(f_coarse.len() >= 3 && f_fine.len() >= 3);

    for k in 0..3 {
        let ec = rel(f_coarse[k], target[k]);
        let ef = rel(f_fine[k], target[k]);
        println!(
            "FV32 mode {}: coarse = {:.3} Hz ({:.2}%), fine = {:.3} Hz ({:.2}%) vs {:.3} Hz",
            k + 1,
            f_coarse[k],
            ec * 100.0,
            f_fine[k],
            ef * 100.0,
            target[k]
        );
        assert!(ef < ec, "FV32 mode {} did not converge on refinement: {ec:.4} -> {ef:.4}", k + 1);
        assert!(ef < 0.01, "FV32 mode {}: got {:.3} Hz vs {:.3} Hz (rel_err = {ef:.4})", k + 1, f_fine[k], target[k]);
    }
}

#[test]
fn nafems_fv52_thick_square_plate() {
    // 1. Original NAFEMS TNSB Rev. 3 soft simple support (u_z = 0 on outer side faces, u_x/u_y free).
    let target_soft = 44.092_f64;
    let soft_c = run_fv52_quarter_hex20(1.25, false)[0];
    let soft_f = run_fv52_quarter_hex20(0.625, false)[0];
    let e_soft_c = rel(soft_c, target_soft);
    let e_soft_f = rel(soft_f, target_soft);
    println!(
        "FV52 soft-SS Hexa 20: coarse = {soft_c:.3} Hz ({:.2}%), fine = {soft_f:.3} Hz ({:.2}%) vs {target_soft:.3} Hz",
        e_soft_c * 100.0,
        e_soft_f * 100.0
    );
    assert!(e_soft_f < e_soft_c, "FV52 soft-SS did not converge: {e_soft_c:.4} -> {e_soft_f:.4}");
    assert!(e_soft_f < 2.5e-3, "FV52 soft-SS: got {soft_f:.3} Hz vs {target_soft:.3} Hz");

    // 2. Hard 3D simple support (u_z = 0 and tangential in-plane displacement = 0 on side faces).
    // Hexa 20 solves exact 3D linear elasticity (Srinivas–Rao 1970, 45.971 Hz), slightly above the
    // 2D Mindlin plate approximation (45.897 Hz at kappa = pi^2/12).
    let target_hard_mindlin = 45.897_f64;
    let mindlin_exact = mindlin_square_f11(10.0, 1.0, E_MOD, NU, RHO, std::f64::consts::PI.powi(2) / 12.0);
    assert!(rel(mindlin_exact, target_hard_mindlin) < 1e-4, "Mindlin formula sanity: {mindlin_exact:.4} vs {target_hard_mindlin}");
    let target_hard_3d = srinivas_3d_square_f11(10.0, 1.0, E_MOD, NU, RHO);
    let hard_c = run_fv52_quarter_hex20(1.25, true)[0];
    let hard_f = run_fv52_quarter_hex20(0.625, true)[0];
    let e_hard_c = rel(hard_c, target_hard_3d);
    let e_hard_f = rel(hard_f, target_hard_3d);
    println!(
        "FV52 hard-SS Hexa 20: coarse = {hard_c:.3} Hz ({:.2}%), fine = {hard_f:.3} Hz ({:.2}%) vs 3D exact {target_hard_3d:.3} Hz (Mindlin {mindlin_exact:.3} Hz)",
        e_hard_c * 100.0,
        e_hard_f * 100.0
    );
    assert!(e_hard_f < e_hard_c, "FV52 hard-SS did not converge: {e_hard_c:.4} -> {e_hard_f:.4}");
    assert!(e_hard_f < 2.5e-3, "FV52 hard-SS: got {hard_f:.3} Hz vs {target_hard_3d:.3} Hz");
}
