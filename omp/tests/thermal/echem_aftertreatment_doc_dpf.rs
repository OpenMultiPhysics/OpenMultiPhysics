//! Aftertreatment validation: DOC Voltz (1973) light-off S-curve and Wall-Flow DPF
//! Konstandopoulos–Johnson (1989) Darcy wall + soot-cake pressure drop.
//!
//! The first step of a DOC brick at uniform temperature T is an isothermal plug-flow reactor over the residence time
//! L / u_int (every cell still sits at T when its rates are evaluated). The test integrates the Voltz
//! Langmuir-Hinshelwood CO / C3H6 / NO rate equations of the documented model (inhibition (1 + K_CO y_CO + K_HC y_HC)^2,
//! washcoat Thiele effectiveness tanh(phi)/phi with phi = delta sqrt(k_v / D_eff), and external mass transfer
//! r = r_kin r_mt / (r_kin + r_mt), Sh = 3, D_ab = 2e-5 (T/300)^1.75 m^2/s) along the channel with a classical
//! fourth-order Runge-Kutta scheme and compares the CO conversion at 380, 470 and 680 K. The brick marches 20 cells with
//! 4 backward-Euler substeps each (80 substeps), whose error in the unconverted fraction R = exp(-x) is about
//! R x^2 / 160, so the tolerance is twice that plus 0.01 % of the conversion.

use crate::common::measure;
use omp::electrochem::{
    CatalystBrick, CatalystKind, DocKinetics, DpfConfig, ExhaustGas, MonolithGeometry, R_GAS, ScrKinetics, WallFlowDpf,
};

#[test]
fn doc_light_off_scr_reduction_and_dpf_darcy_cake() {
    let geom = MonolithGeometry::default();
    let doc_cold = CatalystBrick::new(geom.clone(), CatalystKind::Doc(DocKinetics::default()), 20, 380.0);
    let doc_hot = CatalystBrick::new(geom.clone(), CatalystKind::Doc(DocKinetics::default()), 20, 680.0);

    let mut g_cold = ExhaustGas::default();
    g_cold.temp_k = 380.0;
    let mut d1 = doc_cold;
    let r_cold = d1.step(g_cold, 0.1);

    let mut g_hot = ExhaustGas::default();
    g_hot.temp_k = 680.0;
    let mut d2 = doc_hot;
    let r_hot = d2.step(g_hot, 0.1);

    assert!(
        r_cold.conversion_co < 0.05 && r_hot.conversion_co > 0.90,
        "DOC light-off curve failed: CO conv at 380 K = {:.3}, at 680 K = {:.3}",
        r_cold.conversion_co,
        r_hot.conversion_co
    );

    // NH3-SCR standard + fast SCR check at 550 K
    let mut scr = CatalystBrick::new(geom, CatalystKind::Scr(ScrKinetics::default()), 16, 550.0);
    let mut g_scr = ExhaustGas::default();
    g_scr.temp_k = 550.0;
    g_scr.y_nh3 = 4.5e-4;
    g_scr.y_no = 2.25e-4;
    g_scr.y_no2 = 2.25e-4;
    let mut r_scr = scr.step(g_scr, 0.5);
    for _ in 0..20 {
        r_scr = scr.step(g_scr, 0.5);
    }
    measure("scr_nox_conversion_550k", r_scr.conversion_nox, f64::NAN);
    // Fast SCR (2 NH3 + NO + NO2) takes 2 mol of NH3 per NO + NO2 pair: the 2.25e-4 pairs of the feed need exactly
    // the 4.5e-4 of NH3 supplied, so complete conversion is the limit (1.000 observed at 550 K after 21 steps)
    assert!(r_scr.conversion_nox > 0.99, "Fast NH3-SCR conversion expected > 99%, got {:.4}", r_scr.conversion_nox);

    // Wall-flow DPF Darcy wall + soot-cake pressure drop check
    let dpf_cfg = DpfConfig::default();
    let a_filt = WallFlowDpf::new(dpf_cfg.clone(), 0.0, 600.0).filtration_area();
    let target_cake_thickness = 1.0e-4; // 0.1 mm
    let m_soot = target_cake_thickness * dpf_cfg.soot_cake_density_kg_m3 * a_filt;
    let mut dpf = WallFlowDpf::new(dpf_cfg.clone(), m_soot, 600.0);
    let mut g_dpf = ExhaustGas::default();
    g_dpf.temp_k = 600.0;
    g_dpf.soot_conc_kg_m3 = 0.0;
    let r_dpf = dpf.step(g_dpf, 0.01);

    let mu_g = g_dpf.viscosity();
    let vw = r_dpf.wall_velocity_m_s;
    // Hand values (python3) for 0.08 kg/s of exhaust at 600 K and 101.325 kPa through the default filter:
    // filtration area A = 4 n_in a L = 4 (0.4 * 0.02 m2 / a^2) a L = 4 * 0.4 * 0.02 * 0.25 / 1.5e-3 = 5.33333 m2;
    // gas density rho = p M / (R T) = 101325 * 0.0289 / (8.314463 * 600) = 0.586988 kg/m3;
    // wall velocity v_w = (m_dot / rho) / A = 0.0255542 m/s; Sutherland viscosity of air
    // mu = 1.716e-5 (T / 273.15)^1.5 (273.15 + 110.4) / (T + 110.4) = 3.016209e-5 Pa s.
    assert!((a_filt - 16.0 / 3.0).abs() < 1e-9, "filtration area {a_filt} vs 5.33333 m2");
    assert!((mu_g - 3.016_209e-5).abs() / 3.016_209e-5 < 1e-6, "viscosity {mu_g} vs Sutherland 3.016209e-5 Pa s");
    assert!((vw - 0.025_554_197).abs() / 0.025_554_197 < 1e-6, "wall velocity {vw} vs hand value 0.0255542 m/s");
    let dp_wall_exact = mu_g * vw * dpf_cfg.wall_thickness_m / dpf_cfg.wall_permeability_m2;
    let dp_cake_exact = mu_g * vw * target_cake_thickness / dpf_cfg.soot_cake_permeability_m2;
    assert!(
        (r_dpf.dp_wall_pa - dp_wall_exact).abs() / dp_wall_exact < 1e-6,
        "DPF wall dP {} vs Darcy {}",
        r_dpf.dp_wall_pa,
        dp_wall_exact
    );
    assert!(
        (r_dpf.dp_cake_pa - dp_cake_exact).abs() / dp_cake_exact < 1e-6,
        "DPF cake dP {} vs Darcy {}",
        r_dpf.dp_cake_pa,
        dp_cake_exact
    );
}

/// CO conversion of an isothermal Voltz DOC channel (RK4 in the residence time) for the default geometry and kinetics.
fn doc_isothermal_pfr_co_conversion(t: f64, gas: &ExhaustGas) -> f64 {
    let geom = MonolithGeometry::default();
    let kin = DocKinetics::default();
    let c_tot = gas.pressure_pa / (R_GAS * t);
    let rho = c_tot * 0.0289;
    let u_int = gas.mass_flow_kg_s / (rho * geom.frontal_area_m2) / geom.void_fraction;
    let tau_total = geom.length_m / u_int;
    let k_mass = 3.0 * 2.0e-5 * (t / 300.0).powf(1.75) / geom.hydraulic_diam_m;
    let k_co = kin.a_co * (-kin.ea_co / (R_GAS * t)).exp() / t;
    let k_hc = kin.a_hc * (-kin.ea_hc / (R_GAS * t)).exp() / t;
    let k_no = kin.a_no * (-kin.ea_no / (R_GAS * t)).exp() / t;
    let k_eq_no = 1.5e-4 * (6880.0 / t).exp();
    let rhs = |y: [f64; 5]| -> [f64; 5] {
        let [yc, yh, yo, yno, yno2] = y.map(|v| v.max(0.0));
        let inh =
            (1.0 + kin.k_inh_co_0 * (kin.t_inh_co / t).exp() * yc + kin.k_inh_hc_0 * (kin.t_inh_hc / t).exp() * yh)
                .powi(2);
        let k_vol = geom.gsa_m2_m3 * k_co * yo / (inh * c_tot);
        let phi = geom.washcoat_thickness_m * (k_vol / geom.washcoat_diffusivity_m2_s).sqrt();
        let eta = if phi > 1e-3 { phi.tanh() / phi } else { 1.0 };
        let series = |kin_rate: f64, mt_rate: f64| {
            if kin_rate + mt_rate > 0.0 { kin_rate * mt_rate / (kin_rate + mt_rate) } else { 0.0 }
        };
        let r_co = series(eta * geom.gsa_m2_m3 * k_co * yc * yo / inh, geom.gsa_m2_m3 * k_mass * c_tot * yc);
        let r_hc = series(eta * geom.gsa_m2_m3 * k_hc * yh * yo / inh, geom.gsa_m2_m3 * k_mass * c_tot * yh);
        let drive = (yno * yo.sqrt() - yno2 / k_eq_no).max(0.0);
        let r_no = geom.gsa_m2_m3 * k_no * drive / inh.sqrt();
        [-r_co / c_tot, -r_hc / c_tot, -(0.5 * r_co + 4.5 * r_hc + 0.5 * r_no) / c_tot, -r_no / c_tot, r_no / c_tot]
    };
    let mut y = [gas.y_co, gas.y_hc, gas.y_o2, gas.y_no, gas.y_no2];
    let n = 4000;
    let h = tau_total / n as f64;
    for _ in 0..n {
        let add = |a: [f64; 5], b: [f64; 5], f: f64| -> [f64; 5] { std::array::from_fn(|i| a[i] + f * b[i]) };
        let k1 = rhs(y);
        let k2 = rhs(add(y, k1, 0.5 * h));
        let k3 = rhs(add(y, k2, 0.5 * h));
        let k4 = rhs(add(y, k3, h));
        y = std::array::from_fn(|i| y[i] + h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]));
    }
    1.0 - y[0] / gas.y_co
}

#[test]
fn doc_light_off_matches_isothermal_voltz_pfr() {
    for t in [380.0, 470.0, 680.0] {
        let mut gas = ExhaustGas::default();
        gas.temp_k = t;
        let conv_ref = doc_isothermal_pfr_co_conversion(t, &gas);
        let mut brick =
            CatalystBrick::new(MonolithGeometry::default(), CatalystKind::Doc(DocKinetics::default()), 20, t);
        let conv = brick.step(gas, 0.1).conversion_co;
        let (r, x) = (1.0 - conv_ref, -(1.0 - conv_ref).ln());
        // The brick has 20 cells: the first-order upwind error of the cell chain is of order r x^2 / (4 N) with N = 20,
        // plus 1e-4 of the conversion for the quadrature of the reference. Observed differences 7.6e-11, 1.6e-5 and
        // 3.1e-4 (the bound is 1.7e-8, 6.6e-5 and 6.7e-4): the bound follows the structure, with the largest margin
        // at the conversion that is small.
        let tol = 2.0 * r * x * x / 160.0 + 1e-4 * conv_ref;
        measure(&format!("doc_co_conversion_{t:.0}k"), conv, conv_ref);
        assert!(
            (conv - conv_ref).abs() <= tol,
            "DOC CO conversion at {t} K: {conv:.6} vs isothermal Voltz PFR {conv_ref:.6} (tolerance {tol:.2e})"
        );
    }
}

#[test]
fn doc_first_order_pfr_analytical_conversion() {
    // Isothermal trace-CO plug-flow benchmark with zero inhibition and thin washcoat (eta -> 1)
    // comparing spatial marching (`CatalystBrick::step` 4-substep per cell) against 1 - exp(-k_eff * tau).
    let mut geom = MonolithGeometry::default();
    geom.washcoat_thickness_m = 1.0e-9; // Thiele modulus < 1e-3 -> effectiveness factor = 1.0
    let mut kin = DocKinetics::default();
    kin.k_inh_co_0 = 0.0;
    kin.k_inh_hc_0 = 0.0;
    kin.a_hc = 0.0;
    kin.a_no = 0.0;

    let t_iso = 475.0;
    let mut gas = ExhaustGas::default();
    gas.temp_k = t_iso;
    gas.mass_flow_kg_s = 0.05;
    gas.y_co = 1.0e-4;
    gas.y_hc = 0.0;
    gas.y_no = 0.0;
    gas.y_no2 = 0.0;
    gas.y_o2 = 0.10;

    let c_tot = gas.total_molar_conc();
    let rho_g = gas.density();
    let u_int = gas.mass_flow_kg_s / (rho_g * geom.frontal_area_m2 * geom.void_fraction);
    let residence = geom.length_m / u_int;
    let d_ab = 2.0e-5 * (t_iso / 300.0).powf(1.75);
    let k_mass = 3.0 * d_ab / geom.hydraulic_diam_m;
    let k_co = kin.a_co * (-kin.ea_co / (R_GAS * t_iso)).exp() / t_iso;
    let k_kin = geom.gsa_m2_m3 * k_co * gas.y_o2 / c_tot;
    let k_mt = geom.gsa_m2_m3 * k_mass;
    let k_eff = (k_kin * k_mt) / (k_kin + k_mt);
    let conv_exact = 1.0 - (-k_eff * residence).exp();

    let mut doc_coarse = CatalystBrick::new(geom.clone(), CatalystKind::Doc(kin.clone()), 10, t_iso);
    let mut doc_fine = CatalystBrick::new(geom, CatalystKind::Doc(kin), 40, t_iso);
    let r_coarse = doc_coarse.step(gas, 1.0e-4);
    let r_fine = doc_fine.step(gas, 1.0e-4);

    let err_coarse = (r_coarse.conversion_co - conv_exact).abs() / conv_exact;
    let err_fine = (r_fine.conversion_co - conv_exact).abs() / conv_exact;
    assert!(
        err_coarse < 0.01,
        "10-cell 4-substep PFR CO conversion {:.6} vs exact {:.6} (rel err {:.4})",
        r_coarse.conversion_co,
        conv_exact,
        err_coarse
    );
    assert!(
        err_fine < 0.003 && err_fine < 0.35 * err_coarse,
        "40-cell PFR refinement failed: err_fine={err_fine:.5}, err_coarse={err_coarse:.5}"
    );
}


// Merged from thermal/echem_catalyst_brick_component.rs
mod merged_echem_catalyst_brick_component {
    // Validation test for `echem_catalyst_brick` (DOC / NH3-SCR monolith + wall-flow DPF component).
    //
    // References: Voltz et al. (1973); Nova & Tronconi (2014); Konstandopoulos & Johnson (1989).
    // Verifies zero validation issues, CO light-off S-curve (low conversion cold, > 90% hot),
    // NH3-SCR deNOx conversion, and exact analytical DPF filtration area & soot-cake thickness.

    use crate::common::measure;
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
        // T50 is the linear interpolation of the 50 % crossing of the swept conversion curve (first upward crossing).
        let k = (1..co.y.len()).find(|&k| co.y[k - 1] < 0.5 && co.y[k] >= 0.5).expect("CO curve never crosses 50 %");
        let t50_curve = co.x[k - 1] + (0.5 - co.y[k - 1]) / (co.y[k] - co.y[k - 1]) * (co.x[k] - co.x[k - 1]);
        measure("co_t50_k", t50_co, t50_curve);
        assert!((t50_co - t50_curve).abs() < 1e-6, "reported T50 {t50_co} K vs interpolation of the curve {t50_curve} K");
        // Light-off is monotone: raising the inlet temperature never lowers the CO conversion of the DOC (Arrhenius rate,
        // and at high temperature the film mass transfer limit, which rises with T as well).
        for w in co.y.windows(2) {
            assert!(w[1] >= w[0] - 1e-9, "CO conversion falls with temperature: {} -> {}", w[0], w[1]);
        }
        // The 380 K point is the isothermal Voltz plug-flow conversion of the default exhaust and brick, 1.7154e-4 (the
        // reference of `doc_light_off_matches_isothermal_voltz_pfr`, solved by RK4 there); observed 1.7147e-4 here
        measure("co_conversion_cold_380k", co.y[0], 1.715394e-4);
        assert!((co.y[0] / 1.715394e-4 - 1.0).abs() < 0.005, "cold CO conversion at 380 K {} vs 1.7154e-4", co.y[0]);

        // SCR deNOx conversion active at elevated temperature
        let max_nox = metric(&r, "AftertreatmentTrain", "max NOx conversion");
        // Complete conversion is the upper limit and is what the SCR brick reaches at its best inlet temperature (1.000
        // observed); the bound leaves 1 % for a lower plateau
        measure("max_nox_conversion", max_nox, 1.0);
        assert!(max_nox > 0.99 && max_nox <= 1.0 + 1e-12, "SCR max NOx conversion expected in (99 %, 100 %], got {max_nox}");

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
}
