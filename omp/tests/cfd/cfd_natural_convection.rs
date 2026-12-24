//! Natural convection from a horizontal cylinder (D = 10 mm, 30 K above still air, Ra ≈ 3100) in the 2D lattice with
//! a temperature field and Boussinesq buoyancy: the correlation body must reproduce Churchill–Chu, the resolved body
//! (20 cells across) must lie between 0.95 and 1.20 times Morgan's correlation for this range (Nu = 0.850·Ra^0.188,
//! 10² < Ra < 10⁴), and the plume must rise. At Ra ≈ 3100 the two correlations differ by 15 % (Churchill–Chu: h ≈ 8.6,
//! Morgan: 9.9 W/(m²·K)). The resolved value converges from above, first order in the cell size: 11.38 (20 cells per D)
//! and 10.39 (40 cells per D), extrapolated ≈ 9.4. The band is one-sided for that reason: a value below Morgan at 20
//! cells, or more than 20 % above it, means the wall heat sum or the buoyancy is wrong. Skipped without `omp-lbm`
//! or a compute device.

use crate::common::*;

#[test]
fn natural_convection_matches_churchill_chu() {
    if !crate::common::require_lbm() {
        return;
    }
    let mut p = demo_id("cfd_natural_convection_2d");
    let dom = p.components.iter().find(|c| c.kind == "cfd_domain").unwrap().id;
    p.set(dom, "frame_px", i(32));
    p.study.t_end = 6.0;
    let r = run(&p, 0);
    let [rho, nu, k, cp, beta] = omp::cfd::defs::fluid_props("Air (20 °C, 1 atm)").unwrap();
    let (d, dt) = (0.01, 30.0);
    let alpha = k / (rho * cp);
    let ra = 9.81 * beta * dt * d * d * d / (nu * alpha);
    let pr = nu / alpha;
    let nu_cc = (0.6 + 0.387 * ra.powf(1.0 / 6.0) / (1.0 + (0.559 / pr).powf(9.0 / 16.0)).powf(8.0 / 27.0)).powi(2);
    let h_cc = nu_cc * k / d;
    let h_morgan = 0.850 * ra.powf(0.188) * k / d;
    let mean = |c: &str| {
        let v = channel(&r, c, "film coefficient h");
        let n0 = r.time.iter().position(|t| *t >= 3.0).unwrap();
        v[n0..].iter().sum::<f64>() / (v.len() - n0) as f64
    };
    let (h_corr, h_res) = (mean("Cylinder correlation"), mean("Cylinder resolved"));
    measure("correlation_body_vs_churchill_chu", h_corr, h_cc);
    measure("resolved_body_vs_morgan", h_res, h_morgan);
    measure("resolved_body_vs_churchill_chu", h_res, h_cc);
    // The correlation body evaluates the same formula with the temperature of its approach flow, sampled one diameter
    // upstream of the cylinder (below it). Conduction has warmed that point by about 0.06 K of the 30 K after 6 s:
    // observed -0.05 %, limit 0.2 %.
    assert_rel_below(h_corr, h_cc, 2e-3, "correlation h vs Churchill–Chu");
    let t_app = channel(&r, "Cylinder correlation", "approach temperature");
    let warm = t_app.iter().fold(0.0_f64, |m, t| m.max(t - 293.15));
    assert!(warm < 0.3, "the approach temperature of the correlation body rose by {warm} K: sampled in a plume?");
    let ratio = h_res / h_morgan;
    assert!(
        (0.95..1.2).contains(&ratio),
        "resolved h {h_res} vs Morgan {h_morgan} (ratio {ratio}, Churchill–Chu {h_cc})"
    );
    assert!(last(&r, "Plume probe", "velocity y") > 0.02, "no plume");
}
