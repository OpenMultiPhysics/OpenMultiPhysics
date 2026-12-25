//! End-to-end run of the `pde_heat_slab_cooling` example (PDE Field 2D, Heat conduction, Transient):
//! aluminium bar section 0.1 m × 0.1 m at 400 K, sides held at 300 K, BDF2 steps of 0.1 s.
//!
//! Expected (Carslaw & Jaeger 1959, §6.3, double Fourier series with α = 237/(2700·897) m²/s): centre
//! temperature 323.486 K at 10 s, 303.404 K at 20 s, 300.493 K at 30 s. Tolerance 0.02 K (prototype of
//! the same discretization: 323.487, 303.404, 300.493). Energy balance: between two output times the
//! change of 'heat content' equals the time integral of the summed 'heat inflow' channels (trapezoidal
//! rule over 1 s outputs, second order): 1 % of the change after the first 5 s (the first second
//! carries the start-up discontinuity of the boundary temperature).

use crate::common::assert_abs_below;
use crate::common::run_case;
use std::sync::atomic::AtomicBool;

#[test]
fn pde_fe_component_heat_transient() {
    let d = omp::demos::demos()
        .into_iter()
        .find(|d| d.id == "pde_heat_slab_cooling")
        .expect("example pde_heat_slab_cooling");
    let p = (d.build)();
    let r = run_case(&p, 0, &AtomicBool::new(false), &mut |_| {});
    assert!(r.error.is_none(), "{:?}\n{}", r.error, r.log.join("\n"));
    let ch = |name: &str| -> Vec<f64> {
        let k = r
            .channels
            .iter()
            .position(|c| c.comp == "Bar" && c.name == name)
            .unwrap_or_else(|| panic!("channel {name}"));
        r.data[k].clone()
    };
    let t = &r.time;
    let tp = ch("T probe");
    let at = |time: f64| -> f64 {
        let i = t.iter().position(|&x| (x - time).abs() < 1e-6).unwrap_or_else(|| panic!("no sample at {time} s"));
        tp[i]
    };
    for (time, exact) in [(10.0, 323.486), (20.0, 303.404), (30.0, 300.493)] {
        let v = at(time);
        println!("T centre at {time} s: {v:.4} K (exact {exact})");
        assert_abs_below(v, exact, 0.02, "v vs exact");
    }
    let e = ch("heat content (rel. 0 K)");
    let flows: Vec<Vec<f64>> = ["heat inflow left", "heat inflow right", "heat inflow bottom", "heat inflow top"]
        .iter()
        .map(|n| ch(n))
        .collect();
    let total = |i: usize| flows.iter().map(|f| f[i]).sum::<f64>();
    let i5 = t.iter().position(|&x| (x - 5.0).abs() < 1e-6).unwrap();
    let iend = t.len() - 1;
    let mut q = 0.0;
    for i in i5..iend {
        q += 0.5 * (total(i) + total(i + 1)) * (t[i + 1] - t[i]);
    }
    let de = e[iend] - e[i5];
    println!("ΔE = {de:.4e} J, ∫Q dt = {q:.4e} J");
    assert!(de < 0.0 && q < 0.0);
    assert!(((q - de) / de).abs() < 0.01, "energy balance {q} vs {de}");
}
