//! Validation test for `soft_nitinol_stent` (superelastic Nitinol vascular stent radial deployment).
//!
//! Independent references:
//! - T. Duerig, A. Pelton & D. Stockel, "An overview of nitinol medical applications,"
//!   *Mater. Sci. Eng. A* 273–275, 149–160 (1999), Fig. 2 (medical NiTi at 37 °C: loading upper
//!   plateau 340–500 MPa, unloading lower plateau 140–250 MPa, zero residual strain above A_f).
//! - F. Auricchio & R. L. Taylor, *Comput. Methods Appl. Mech. Eng.* 143, 175–194 (1997);
//!   L. C. Brinson, *J. Intell. Mater. Syst. Struct.* 4, 229–242 (1993) (thermodynamic loop
//!   dissipation W_diss = oint sigma d(eps) and Clausius–Clapeyron plateau scaling).
//! - K. Maleckis et al., *J. Mech. Behav. Biomed. Mater.* 75, 160–168 (2017) (vascular stent
//!   radial contact pressure p_r = F_rad / (pi D L) and RRF > COF deployment hysteresis).

use crate::support::{curve, metric, single_comp_project};
use omp::soft::cavity_link::{SOFT_NITINOL_STENT, defs, run_standalone, validate};
use std::f64::consts::PI;

#[test]
fn soft_nitinol_stent_crimp_deploy_hysteresis() {
    let comp_defs = defs();
    let p = single_comp_project(&comp_defs, SOFT_NITINOL_STENT, "NiTiStent", &[]);
    let mut issues = Vec::new();
    validate(&p, &mut issues);
    assert!(issues.is_empty(), "expected 0 validation issues, got {issues:?}");

    let r = run_standalone(&p, 0).expect("Nitinol stent run");
    let rrf = curve(&r, "NiTiStent", "RRF radial force (crimp)");
    let cof = curve(&r, "NiTiStent", "COF radial force (deploy)");
    let p_cof = curve(&r, "NiTiStent", "COF radial pressure (deploy)");
    let xi = curve(&r, "NiTiStent", "outer fiber martensite fraction");
    let loop_c = curve(&r, "NiTiStent", "uniaxial stress-strain loop");
    assert_eq!(rrf.x.len(), 31);
    assert_eq!(cof.x.len(), 31);
    assert_eq!(p_cof.y.len(), 31);
    assert_eq!(xi.y.len(), 31);
    assert!(loop_c.x.len() > 20);

    // 1. Independent published medical-grade NiTi 37 C uniaxial superelastic envelope
    //    (Duerig, Pelton & Stockel 1999, Mater. Sci. Eng. A 273-275, Fig. 2):
    //    Check the emitted stress-strain loop directly at ~3% strain on loading & unloading branches.
    let n_half = (loop_c.x.len() - 1) / 2;
    let load_idx = (1..=n_half).min_by(|&a, &b| (loop_c.x[a] - 0.03).abs().total_cmp(&(loop_c.x[b] - 0.03).abs())).unwrap();
    let unload_idx = (n_half..loop_c.x.len())
        .min_by(|&a, &b| (loop_c.x[a] - 0.03).abs().total_cmp(&(loop_c.x[b] - 0.03).abs()))
        .unwrap();
    let sig_load_3pct = loop_c.y[load_idx];
    let sig_unload_3pct = loop_c.y[unload_idx];
    assert!(
        sig_load_3pct > 340.0e6 && sig_load_3pct < 500.0e6,
        "NiTi 37 C loading stress at ~3% strain ({:.1} MPa) outside published [340, 500] MPa",
        sig_load_3pct * 1e-6
    );
    assert!(
        sig_unload_3pct > 140.0e6 && sig_unload_3pct < 250.0e6,
        "NiTi 37 C unloading stress at ~3% strain ({:.1} MPa) outside published [140, 250] MPa",
        sig_unload_3pct * 1e-6
    );
    assert!(sig_load_3pct > 1.5 * sig_unload_3pct, "expected >=1.5x superelastic plateau hysteresis ratio");

    // 2. Independent thermodynamic loop-area identity: W_diss == oint sigma d(eps) integrated directly
    //    from the emitted uniaxial stress-strain curve, and lies in published NiTi hysteresis range (~8-18 MJ/m^3).
    let w_diss = metric(&r, "NiTiStent", "superelastic loop dissipation");
    let mut w_area = 0.0;
    for i in 1..loop_c.x.len() {
        w_area += 0.5 * (loop_c.y[i - 1] + loop_c.y[i]) * (loop_c.x[i] - loop_c.x[i - 1]);
    }
    assert!(
        (w_diss - w_area).abs() / w_area.max(1.0) < 1e-9,
        "reported W_diss {:.4e} != integrated loop area {:.4e} J/m^3",
        w_diss,
        w_area
    );
    assert!(
        w_diss > 8.0e6 && w_diss < 18.0e6,
        "medical NiTi complete-loop dissipation {:.2} MJ/m^3 outside [8, 18] MJ/m^3",
        w_diss * 1e-6
    );

    // Plateau onset metrics sit inside published medical NiTi 37 C ranges
    let sig_am = metric(&r, "NiTiStent", "forward plateau stress");
    let sig_ma = metric(&r, "NiTiStent", "reverse plateau stress");
    assert!(sig_am > 280.0e6 && sig_am < 450.0e6, "forward onset stress {:.1} MPa", sig_am * 1e-6);
    assert!(sig_ma > 150.0e6 && sig_ma < 280.0e6 && sig_am > sig_ma, "reverse onset stress {:.1} MPa", sig_ma * 1e-6);

    // 3. Stent radial pressure geometric identity p_r = F_rad / (pi * D * L) at every diameter point
    let l_stent = 0.025;
    for i in 0..cof.x.len() {
        let p_expected = cof.y[i] / (PI * cof.x[i] * l_stent);
        assert!(
            (p_cof.y[i] - p_expected).abs() <= 1e-6 * p_expected.abs().max(1.0),
            "radial pressure at D={:.4} m: {:.2} Pa vs F/(pi D L)={:.2} Pa",
            cof.x[i],
            p_cof.y[i],
            p_expected
        );
    }

    // Superelastic martensite transformation & positive RRF > COF hysteresis
    let xi_peak = metric(&r, "NiTiStent", "peak martensite fraction");
    let rrf_mid = metric(&r, "NiTiStent", "RRF at mid-diameter");
    let cof_mid = metric(&r, "NiTiStent", "COF at mid-diameter");
    assert!(xi_peak > 0.5, "expected substantial martensite transformation during crimping, got xi_peak = {xi_peak}");
    assert!(cof_mid > 0.0 && rrf_mid > cof_mid, "expected RRF ({rrf_mid}) > COF ({cof_mid}) > 0");

    // Complete superelastic shape recovery at D_nom (T = 310.15 K > A_f = 292 K)
    let f_recovered = *cof.y.last().unwrap();
    assert!(f_recovered.abs() < 1e-9, "stent must fully recover to zero force at D_nom above A_f, got {f_recovered} N");
}
