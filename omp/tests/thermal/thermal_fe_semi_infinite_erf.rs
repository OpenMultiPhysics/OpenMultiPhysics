//! Transient conduction into a semi-infinite solid after a step of the wall temperature, which linear elements do not
//! reproduce exactly: T(x, t) = T0 + (Ts − T0)·erfc(x / (2·sqrt(α t))), α = k / (ρ c) (Carslaw and Jaeger, Conduction of
//! Heat in Solids, section 2.5; Incropera et al., Fundamentals of Heat and Mass Transfer, eq. 5.57).
//!
//! A bar of 0.2 m × 0.02 m × 0.02 m (multiphysics thermal part, Hexa 8) with k = 1 W/(m·K), ρ = 1000 kg/m³,
//! c = 1000 J/(kg·K) (α = 1e-6 m²/s), T0 = 300 K, wall x = 0 held at Ts = 400 K from the start, the other faces
//! insulated. At t = 625 s the penetration depth 2·sqrt(α t) is 0.05 m, so the far end (4 depths away, erfc(4) = 1.5e-8)
//! behaves as an infinite solid. The temperature is read at the nodes x = 0.04 m (25.8 K above T0) and x = 0.08 m
//! (2.4 K above T0).
//!
//! Meshes h = 20, 10, 5 mm (10, 20 and 40 elements along the bar). Euler implicit is first order in time, so the step is
//! reduced with h² (dt = 25, 6.25, 1.5625 s: 25, 100 and 400 steps) and both parts of the error fall as h²: the observed
//! order of the error at fixed t is 2. Measured error / (Ts − T0) at x = 0.04 m: +1.89 / +0.485 / +0.122 % (orders 1.97
//! and 1.99); at x = 0.08 m: +0.178 / +0.034 / +0.0078 % (2.4 and 2.1). The test requires 1.8 at both points and the
//! finest mesh to be within 0.25 % of the temperature step. A linear-profile test cannot detect these errors: the steady
//! profile is exact on any mesh, while a wrong heat capacity, a lumped-versus-consistent mass error or a time-stepping slip
//! changes the erfc profile at the percent level.

use crate::common::*;

/// erfc(z) for 0 ≤ z ≤ 3 by the Maclaurin series of erf (about 1e-12 absolute).
fn erfc(z: f64) -> f64 {
    let mut sum = 0.0;
    let mut term = z; // z^(2n+1) / n!
    for k in 0..80 {
        sum += if k % 2 == 0 { term } else { -term } / (2 * k + 1) as f64;
        term *= z * z / (k + 1) as f64;
    }
    1.0 - 2.0 / std::f64::consts::PI.sqrt() * sum
}

const L: f64 = 0.2;
const SIDE: f64 = 0.02;
const K: f64 = 1.0;
const RHO: f64 = 1000.0;
const CP: f64 = 1000.0;
const T0: f64 = 300.0;
const TS: f64 = 400.0;
const T_END: f64 = 625.0;
const XS: [f64; 2] = [0.04, 0.08];

/// Temperatures at `XS` at `T_END` for element size `h` and step `dt`.
fn bar_temperatures(h: f64, dt: f64) -> Vec<f64> {
    let mut bld = B::new("semi-infinite bar", "");
    let bar = bld.add(
        "fe_solid",
        "Bar",
        300.0,
        100.0,
        &[
            ("physics", ch("Thermal (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("size", n(h)),
            ("min_size", n(h)),
            ("k", n(K)),
            ("rho", n(RHO)),
            ("cp", n(CP)),
            ("T0", n(T0)),
        ],
    );
    let mut areas = vec![plane_area("x0", [0.0; 3], [1.0, 0.0, 0.0])];
    for (j, x) in XS.iter().enumerate() {
        areas.push(near_area(&format!("p{j}"), [*x, 0.0, 0.0]));
    }
    bld.set_fe(bar, solid_box([0.0; 3], [L, SIDE, SIDE], areas));
    let wall = bld.add("temperature_bc", "Wall", 100.0, 100.0, &[("T", f(FnSpec::Const { v: TS }))]);
    bld.con(wall, "surface", bar, "x0");
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = T_END;
    p.study.dt = dt;
    p.study.out_dt = T_END;
    p.study.integrator = Integrator::EulerImplicit;
    p.study.gravity = [0.0; 3];
    let r = run(&p, 0);
    (0..XS.len()).map(|j| last(&r, "Bar", &format!("p{j} temperature mean"))).collect()
}

#[test]
fn thermal_fe_semi_infinite_erf() {
    let alpha = K / (RHO * CP);
    let exact: Vec<f64> = XS.iter().map(|x| T0 + (TS - T0) * erfc(x / (2.0 * (alpha * T_END).sqrt()))).collect();
    // closed form sanity: x = 0.04 m is 0.8 penetration half-depths, erfc(0.8) = 0.25790
    assert_abs_below(exact[0], 325.7899, 1e-3, "erfc series");
    let mut err: Vec<Vec<f64>> = vec![vec![]; XS.len()];
    for (h, dt) in [(0.02, 25.0), (0.01, 6.25), (0.005, 1.5625)] {
        let t = bar_temperatures(h, dt);
        for j in 0..XS.len() {
            err[j].push((t[j] - exact[j]) / (TS - T0));
        }
    }
    for j in 0..XS.len() {
        let e = &err[j];
        let (p01, p12) = ((e[0] / e[1]).abs().log2(), (e[1] / e[2]).abs().log2());
        println!(
            "x = {} m: (T − exact) / (Ts − T0) = {:+.5} / {:+.5} / {:+.5} at h = 20 / 10 / 5 mm, observed order {p01:.2} and {p12:.2}",
            XS[j], e[0], e[1], e[2]
        );
        assert!(e[1].abs() < e[0].abs() && e[2].abs() < e[1].abs(), "x = {}: error not decreasing ({e:?})", XS[j]);
        assert!(p01 >= 1.8 && p12 >= 1.8, "x = {}: observed order {p01:.2} / {p12:.2} below 1.8 (errors {e:?})", XS[j]);
        assert_abs_below(
            e[2],
            0.0,
            2.5e-3,
            &format!("x = {}: error of the temperature step at the finest mesh", XS[j]),
        );
    }
}
