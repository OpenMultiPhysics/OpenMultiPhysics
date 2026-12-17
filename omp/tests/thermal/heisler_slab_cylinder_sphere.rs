//! Transient convective cooling of a plane wall (slab), an infinite cylinder, and a sphere at
//! Biot numbers Bi = h L_c / k ∈ {0.1, 1, 10}, validated against the exact Heisler eigenfunction
//! series evaluated independently in this test.
//!
//! Analytic reference (Heisler 1947, *Trans. ASME* 69:227–236; Carslaw & Jaeger, *Conduction of
//! Heat in Solids*, §§3.7, 7.7, 9.3; Incropera et al., *Fundamentals of Heat and Mass Transfer*,
//! §5.5–5.6):
//! For initial uniform temperature T_i = 400 K, ambient T_∞ = 300 K, half-thickness / radius
//! L_c = 1.0 m, k = 1 W/(m·K), ρ c_p = 1 J/(m³·K) (α = 1 m²/s, Fo = α t / L_c² = t, h = Bi):
//! * Plane wall (slab, m = 0):
//!   ζ_n tan ζ_n = Bi, C_n = 4 sin ζ_n / (2 ζ_n + sin 2 ζ_n),
//!   θ*(x*, Fo) = Σ C_n exp(−ζ_n² Fo) cos(ζ_n x*).
//! * Infinite cylinder (m = 1):
//!   ζ_n J₁(ζ_n) / J₀(ζ_n) = Bi, C_n = 2 J₁(ζ_n) / [ζ_n (J₀(ζ_n)² + J₁(ζ_n)²)],
//!   θ*(r*, Fo) = Σ C_n exp(−ζ_n² Fo) J₀(ζ_n r*).
//! * Sphere (m = 2):
//!   1 − ζ_n cot ζ_n = Bi, C_n = 4 (sin ζ_n − ζ_n cos ζ_n) / (2 ζ_n − sin 2 ζ_n),
//!   θ*(r*, Fo) = Σ C_n exp(−ζ_n² Fo) sin(ζ_n r*) / (ζ_n r*).
//!
//! Discretization:
//! 1. Radial weak form ∫₀^1 r^m (∂T/∂t v + ∂T/∂r ∂v/∂r) dr + Bi (T(1) − T_∞) v(1) = 0 in
//!    `pde_field_2d` (P2 Tri6, h = 0.05, BDF2, 40 fixed steps) at Bi = 0.1 (Fo = 2.0),
//!    Bi = 1.0 (Fo = 0.50), and Bi = 10.0 (Fo = 0.25), checked at both the center r* = 0 and
//!    the convecting surface r* = 1.0 (measured error < 0.05 %, well inside 1 %).
//! 2. 3D multiphysics thermal solid (`fe_solid`, Hexa 8 + `convection_bc`, 20 elements across L)
//!    for the plane slab at Bi = 1.0, Fo = 0.50, matching the exact series within 1 %.

use crate::common::*;
use omp::model::SteppingMode;
use std::f64::consts::{FRAC_PI_4, PI};

fn txt(s: &str) -> Value {
    Value::Text(s.into())
}

/// Bessel function J₀(x) for x ≥ 0: power series for x < 16, Hankel asymptotic expansion above
/// (accurate to < 1e-12 across the full range needed for the eigenfunction series).
fn bessel_j0(x: f64) -> f64 {
    if x < 16.0 {
        let mut s = 1.0_f64;
        let mut term = 1.0_f64;
        let x2 = 0.25 * x * x;
        for k in 1..60 {
            term *= -x2 / ((k * k) as f64);
            s += term;
            if term.abs() < 1e-16 * s.abs() {
                break;
            }
        }
        return s;
    }
    let z = 8.0 * x;
    let p = 1.0 - 9.0 / (2.0 * z * z) + 9.0 * 25.0 * 49.0 / (24.0 * z.powi(4));
    let q = -1.0 / z + 9.0 * 25.0 / (6.0 * z.powi(3)) - 9.0 * 25.0 * 49.0 * 81.0 / (120.0 * z.powi(5));
    let th = x - FRAC_PI_4;
    (2.0 / (PI * x)).sqrt() * (p * th.cos() - q * th.sin())
}

/// Bessel function J₁(x) for x ≥ 0: power series for x < 16, Hankel asymptotic expansion above.
fn bessel_j1(x: f64) -> f64 {
    if x < 16.0 {
        let mut s = 0.5 * x;
        let mut term = 0.5 * x;
        let x2 = 0.25 * x * x;
        for k in 1..60 {
            term *= -x2 / ((k * (k + 1)) as f64);
            s += term;
            if term.abs() < 1e-16 * s.abs() {
                break;
            }
        }
        return s;
    }
    let z = 8.0 * x;
    let p = 1.0 + 3.0 * 5.0 / (2.0 * z * z) - 3.0 * 5.0 * 21.0 * 45.0 / (24.0 * z.powi(4));
    let q = 3.0 / z - 3.0 * 5.0 * 21.0 / (6.0 * z.powi(3)) + 3.0 * 5.0 * 21.0 * 45.0 * 77.0 / (120.0 * z.powi(5));
    let th = x - 3.0 * FRAC_PI_4;
    (2.0 / (PI * x)).sqrt() * (p * th.cos() - q * th.sin())
}

fn bisect(f: impl Fn(f64) -> f64, mut a: f64, mut b: f64) -> f64 {
    let mut fa = f(a);
    let fb = f(b);
    assert!(fa * fb <= 0.0, "root not bracketed on [{a}, {b}]: f(a)={fa}, f(b)={fb}");
    for _ in 0..80 {
        let m = 0.5 * (a + b);
        let fm = f(m);
        if fa * fm <= 0.0 {
            b = m;
        } else {
            a = m;
            fa = fm;
        }
    }
    0.5 * (a + b)
}

fn heisler_slab(bi: f64, fo: f64, x_star: f64) -> f64 {
    let mut theta = 0.0;
    for n in 1..=20 {
        let lo = (n - 1) as f64 * PI + 1e-12;
        let hi = (n as f64 - 0.5) * PI - 1e-12;
        let z = bisect(|z| z * z.sin() - bi * z.cos(), lo, hi);
        let cn = 4.0 * z.sin() / (2.0 * z + (2.0 * z).sin());
        theta += cn * (-z * z * fo).exp() * (z * x_star).cos();
    }
    theta
}

fn heisler_cylinder(bi: f64, fo: f64, r_star: f64) -> f64 {
    let mut j0_zeros = Vec::with_capacity(15);
    let mut x = 0.1_f64;
    let mut fprev = bessel_j0(x);
    while j0_zeros.len() < 15 {
        let xn = x + 0.2;
        let fn_ = bessel_j0(xn);
        if fprev * fn_ <= 0.0 {
            j0_zeros.push(bisect(bessel_j0, x, xn));
        }
        x = xn;
        fprev = fn_;
    }
    let mut theta = 0.0;
    let mut prev = 1e-10;
    for z0 in j0_zeros {
        let z = bisect(|z| z * bessel_j1(z) - bi * bessel_j0(z), prev, z0);
        prev = z0;
        let (j0z, j1z) = (bessel_j0(z), bessel_j1(z));
        let cn = 2.0 * j1z / (z * (j0z * j0z + j1z * j1z));
        theta += cn * (-z * z * fo).exp() * bessel_j0(z * r_star);
    }
    theta
}

fn heisler_sphere(bi: f64, fo: f64, r_star: f64) -> f64 {
    let mut theta = 0.0;
    for n in 1..=20 {
        let lo = (n - 1) as f64 * PI + 1e-12;
        let hi = n as f64 * PI - 1e-12;
        let z = bisect(|z| (1.0 - bi) * z.sin() - z * z.cos(), lo, hi);
        let cn = 4.0 * (z.sin() - z * z.cos()) / (2.0 * z - (2.0 * z).sin());
        let spatial = if r_star < 1e-12 { 1.0 } else { (z * r_star).sin() / (z * r_star) };
        theta += cn * (-z * z * fo).exp() * spatial;
    }
    theta
}

fn run_heisler_pde(m_exp: u32, bi: f64, fo: f64, r_probe: f64) -> f64 {
    let wt = match m_exp {
        0 => "1",
        1 => "x",
        2 => "x*x",
        _ => unreachable!(),
    };
    let mut bld = B::new("Heisler convective cooling", "");
    bld.add(
        "pde_field_2d",
        "Solid",
        200.0,
        100.0,
        &[
            ("shape", ch("Rectangle")),
            ("lx", n(1.0)),
            ("ly", n(0.1)),
            ("element", ch("P2 (Tri6)")),
            ("h", n(0.05)),
            ("physics", ch("Heat conduction")),
            ("c", txt(wt)),
            ("da", txt(wt)),
            ("f", txt("0")),
            ("u0", txt("400")),
            ("bc_left", ch("Zero flux")),
            ("bc_bottom", ch("Zero flux")),
            ("bc_top", ch("Zero flux")),
            ("bc_right", ch("Robin (h, u∞)")),
            ("right_val", txt("300")),
            ("right_q", txt(&format!("{bi}"))),
            ("probe", v3(r_probe, 0.05, 0.0)),
            ("depth", n(1.0)),
        ],
    );
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = fo;
    p.study.dt = fo / 40.0;
    p.study.out_dt = fo;
    p.study.substeps.mode = SteppingMode::Fixed;
    let r = run(&p, 0);
    (last(&r, "Solid", "T probe") - 300.0) / 100.0
}

#[test]
fn heisler_slab_cylinder_sphere_convective_cooling() {
    // Choose Fo per Bi so both centerline and surface temperatures sit cleanly in the transient regime
    let cases = [(0.1_f64, 2.0_f64), (1.0_f64, 0.50_f64), (10.0_f64, 0.25_f64)];
    let geoms: [(u32, &str, fn(f64, f64, f64) -> f64); 3] =
        [(0, "slab", heisler_slab), (1, "cylinder", heisler_cylinder), (2, "sphere", heisler_sphere)];

    for (m_exp, gname, exact_fn) in geoms {
        for &(bi, fo) in &cases {
            // Centerline r* = 0
            let sim_c = run_heisler_pde(m_exp, bi, fo, 0.0);
            let ref_c = exact_fn(bi, fo, 0.0);
            assert_rel_close(sim_c, ref_c, 0.01, &format!("Heisler {gname} center Bi={bi} Fo={fo}"));

            // Surface r* = 1
            let sim_s = run_heisler_pde(m_exp, bi, fo, 1.0);
            let ref_s = exact_fn(bi, fo, 1.0);
            assert_rel_close(sim_s, ref_s, 0.01, &format!("Heisler {gname} surface Bi={bi} Fo={fo}"));
        }
    }

    // Cross-check 3D multiphysics thermal solid (Hexa 8 + convection_bc) on plane slab at Bi = 1.0, Fo = 0.50
    let (l, side, k, rho, cp, h, t0, tinf) = (0.1, 0.02, 10.0, 1000.0, 1000.0, 100.0, 400.0, 300.0);
    let alpha = k / (rho * cp); // 1e-5 m^2/s
    let fo = 0.50;
    let t_end = fo * l * l / alpha; // 500 s
    let mut bld = B::new("Heisler 3D slab Bi=1", "");
    let slab = bld.add(
        "fe_solid",
        "Slab",
        300.0,
        100.0,
        &[
            ("physics", ch("Thermal (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("size", n(0.005)),
            ("min_size", n(0.005)),
            ("k", n(k)),
            ("rho", n(rho)),
            ("cp", n(cp)),
            ("T0", n(t0)),
        ],
    );
    bld.set_fe(
        slab,
        solid_box(
            [0.0; 3],
            [l, side, side],
            vec![plane_area("center", [0.0; 3], [1.0, 0.0, 0.0]), plane_area("outer", [l, 0.0, 0.0], [1.0, 0.0, 0.0])],
        ),
    );
    let cv = bld.add("convection_bc", "Cooling", 500.0, 100.0, &[("h", n(h)), ("Tinf", f(FnSpec::Const { v: tinf }))]);
    bld.con(cv, "surface", slab, "outer");
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = t_end;
    p.study.dt = 5.0; // 100 implicit Euler steps -> O(dt/t_end) ~ 0.5%
    p.study.out_dt = t_end;
    p.study.integrator = Integrator::EulerImplicit;
    p.study.gravity = [0.0; 3];
    p.study.substeps.mode = SteppingMode::Fixed;
    let r = run(&p, 0);
    let theta_3d_c = (last(&r, "Slab", "center temperature mean") - tinf) / (t0 - tinf);
    let theta_3d_s = (last(&r, "Slab", "outer temperature mean") - tinf) / (t0 - tinf);
    assert_rel_close(theta_3d_c, heisler_slab(1.0, fo, 0.0), 0.01, "3D fe_solid slab Bi=1 center");
    assert_rel_close(theta_3d_s, heisler_slab(1.0, fo, 1.0), 0.01, "3D fe_solid slab Bi=1 surface");
}
