//! Validation test for `echem_catalyst_brick` (DOC / NH3-SCR monolith + wall-flow DPF component).
//!
//! References: Voltz et al. (1973); Nova & Tronconi (2014); Konstandopoulos & Johnson (1989).
//! Verifies zero validation issues, CO light-off S-curve (low conversion cold, > 90% hot),
//! NH3-SCR deNOx conversion, and exact analytical DPF filtration area & soot-cake thickness.

use crate::support::{curve, metric, single_comp_project};
use omp::electrochem::aftertreatment::DpfConfig;
use omp::electrochem::comps::{CATALYST_BRICK, defs, run_standalone, validate};

#[test]
fn echem_catalyst_brick_light_off_and_dpf() {
    let comp_defs = defs();
    let p = single_comp_project(&comp_defs, CATALYST_BRICK, "AftertreatmentTrain", &[]);
    let mut issues = Vec::new();
    validate(&p, &mut issues);
    assert!(issues.is_empty(), "expected 0 validation issues, got {issues:?}");

    let r = run_standalone(&p, 0).expect("catalyst brick run");
    let co = curve(&r, "AftertreatmentTrain", "CO conversion");
    let nox = curve(&r, "AftertreatmentTrain", "NOx conversion");
    let dp = curve(&r, "AftertreatmentTrain", "DPF pressure drop");
    assert_eq!(co.x.len(), 20);
    assert_eq!(nox.y.len(), 20);
    assert_eq!(dp.y.len(), 20);

    // Voltz DOC light-off behavior: low cold, >90% hot
    assert!(co.y[0] < 0.25, "cold CO conversion at 380 K should be low, got {}", co.y[0]);
    let max_co = metric(&r, "AftertreatmentTrain", "max CO conversion");
    assert!(max_co > 0.90, "hot CO conversion must exceed 90%, got {max_co}");
    let t50_co = metric(&r, "AftertreatmentTrain", "CO light-off T50");
    assert!(t50_co > 400.0 && t50_co < 600.0, "CO T50 out of physical light-off window: {t50_co} K");

    // SCR deNOx conversion active at elevated temperature
    let max_nox = metric(&r, "AftertreatmentTrain", "max NOx conversion");
    assert!(max_nox > 0.50, "SCR max NOx conversion expected > 50%, got {max_nox}");

    // Exact Konstandopoulos & Johnson wall-flow DPF geometry checks
    let dpf = DpfConfig::default();
    let n_in = dpf.open_fraction * dpf.frontal_area_m2 / (dpf.channel_width_m * dpf.channel_width_m);
    let a_filt_exact = 4.0 * n_in * dpf.channel_width_m * dpf.length_m;
    let w_cake_exact = 0.010 / (dpf.soot_cake_density_kg_m3 * a_filt_exact);

    let a_filt = metric(&r, "AftertreatmentTrain", "DPF filtration area");
    let w_cake = metric(&r, "AftertreatmentTrain", "DPF soot cake thickness");
    assert!((a_filt - a_filt_exact).abs() / a_filt_exact < 1e-12, "A_filt {a_filt} != {a_filt_exact}");
    assert!((w_cake - w_cake_exact).abs() / w_cake_exact < 1e-12, "w_cake {w_cake} != {w_cake_exact}");

    // DPF pressure drop increases with gas temperature (lower density + higher Sutherland viscosity)
    assert!(
        dp.y[0] > 0.0 && *dp.y.last().unwrap() > dp.y[0],
        "DPF dP should rise with T: {} -> {}",
        dp.y[0],
        dp.y.last().unwrap()
    );
}
