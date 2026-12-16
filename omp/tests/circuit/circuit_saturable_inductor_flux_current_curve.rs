//! Flux-current curve of the saturable inductor under a voltage step, for the three saturation models of the example
//! `el_saturable_inductor_flux_models` (cases 0 = smooth L(i), 1 = flux table, 2 = core B-H).
//!
//! Physics: a 10 V step across the choke (R = 5 mOhm) gives d psi / dt = V - R i for every model, so
//! psi(t) = V t - R * integral(i dt) (Faraday). The integral is formed with the trapezoidal rule on the 5 us output grid;
//! tolerance 1e-3 of V t for t >= 0.1 ms (the error of the output-grid quadrature is of the order of 1e-5 of V t, the
//! rest is margin for the state integration).
//! - smooth model: psi(i) = L_inf i + (L0 - L_inf) I_sat atan(i / I_sat) and L_diff = L_inf + (L0 - L_inf) / (1 + (i / I_sat)^2)
//!   with L0 = 10 mH, L_inf = 1 mH, I_sat = 5 A, evaluated on the solved current (1e-9 Wb, 1e-9 relative);
//! - flux table: the table is monotone, so the flux linkage for a current lies between the table values of the two
//!   neighbouring nodes; and since the table samples the smooth curve at 0, 1, 2, 5, 10 ... A, the linear-interpolation error
//!   keeps it within 2 % of the smooth psi(i) (curvature of an arctangent over the 1 A spacing: about 1.2 % at most);
//! - core B-H: the knee of the M19 steel curve (about 0.03 Wb for N = 100, A_c = 2 cm^2, stacking factor 0.95) makes
//!   the differential inductance collapse: L_diff at the largest current is below 5 % of its initial value, while the flux
//!   linkage keeps growing monotonically.

use crate::common::*;

fn faraday(r: &CaseResult, label: &str) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let t = r.time.clone();
    let i = channel(r, "Choke", "current");
    let psi = channel(r, "Choke", "flux linkage");
    let mut integral = 0.0;
    for k in 1..t.len() {
        integral += 0.5 * (i[k] + i[k - 1]) * (t[k] - t[k - 1]);
        if t[k] >= 1e-4 {
            let psi_ex = 10.0 * t[k] - 0.005 * integral;
            close(psi[k], psi_ex, 1e-3 * 10.0 * t[k], &format!("{label}: Faraday at t = {}", t[k]));
        }
    }
    (t, i, psi)
}

#[test]
fn saturable_inductor_flux_current_curve() {
    let p = demo_id("el_saturable_inductor_flux_models");
    let (l0, l_inf, i_sat) = (10e-3, 1e-3, 5.0);
    let smooth = |i: f64| l_inf * i + (l0 - l_inf) * i_sat * (i / i_sat).atan();

    // smooth L(i)
    let r = run(&p, 0);
    let (_, i, psi) = faraday(&r, "smooth");
    let l_diff = channel(&r, "Choke", "inductance L_diff");
    for k in 0..i.len() {
        close(psi[k], smooth(i[k]), 1e-9, &format!("smooth psi(i) at sample {k}"));
        let x = i[k] / i_sat;
        assert_rel_close(
            l_diff[k],
            l_inf + (l0 - l_inf) / (1.0 + x * x),
            1e-9,
            &format!("smooth L_diff at sample {k}"),
        );
    }
    assert!(*i.last().unwrap() > 3.0, "the choke must be driven into saturation: i = {}", i.last().unwrap());

    // flux table
    let table =
        match p.components.iter().find(|c| c.kind == "el_saturable_inductor").and_then(|c| c.params.get("psi_table")) {
            Some(Value::Func(FnSpec::Table { pts })) => pts.clone(),
            other => panic!("psi_table of the choke: {other:?}"),
        };
    let r = run(&p, 1);
    let (_, i, psi) = faraday(&r, "table");
    for k in 0..i.len() {
        let x = i[k].abs();
        if let Some(w) = table.windows(2).find(|w| x >= w[0][0] && x <= w[1][0]) {
            let (lo, hi) = (w[0][1].min(w[1][1]), w[0][1].max(w[1][1]));
            let tol = 1e-9;
            assert!(
                psi[k].abs() >= lo - tol && psi[k].abs() <= hi + tol,
                "table psi {} Wb outside nodes [{lo}, {hi}] at i = {x} A",
                psi[k]
            );
        }
        if x > 1e-3 {
            assert!(
                (psi[k] - smooth(i[k])).abs() <= 0.02 * smooth(i[k]).abs(),
                "table psi {} vs smooth {} at i = {x} A",
                psi[k],
                smooth(i[k])
            );
        }
    }

    // core B-H curve
    let r = run(&p, 2);
    let (_, i, psi) = faraday(&r, "core");
    let l_diff = channel(&r, "Choke", "inductance L_diff");
    assert!(psi.windows(2).all(|w| w[1] > w[0]), "flux linkage must grow monotonically under a positive voltage");
    let (k_max, _) = i.iter().enumerate().fold((0, f64::MIN), |a, (k, &x)| if x > a.1 { (k, x) } else { a });
    assert!(
        l_diff[k_max] < 0.05 * l_diff[1],
        "core L_diff must collapse in saturation: {} H at i = {} A vs {} H at start",
        l_diff[k_max],
        i[k_max],
        l_diff[1]
    );
}
