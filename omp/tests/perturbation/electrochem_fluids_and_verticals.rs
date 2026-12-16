//! Electrochemistry, fluids, hydraulics/valvetrain, and vertical-domain extreme regime checks:
//! - High-C-rate Doyle-Fuller-Newman P2D Li-ion cell (`echem_p2d_cell`) convergence & solid-Li conservation.
//! - High-viscosity laminar backward-facing step (`fvm_backstep_sst`) with no `NaN` reattachment metric.
//! - Hydraulic column separation (`hyd_column_separation`) `dt` refinement & VVA (`vt_hydraulic_vva`)
//!   high-load absolute pressure floor (`p >= 0`).
//! - Nitinol stent (`soft_nitinol_stent`) across martensitic-to-austenitic temperatures, MHD blanket duct
//!   (`mhd_blanket_duct`) from `B = 0` to `12 T`, and point kinetics (`th_point_kinetics`) near prompt critical.
//!
//! References:
//! - Doyle, Fuller & Newman (1993), J. Electrochem. Soc. 140(6):1526–1533: solid-phase lithium mass
//!   conservation across anode and cathode active particles (`|n_Li(t) - n_Li(0)| / n_Li(0) < 1e-8`).
//! - Driver & Seegmiller (1985), AIAA J. 23(2):163–171: backward-facing step flow; increasing viscosity
//!   by 10x drops `Re_h` from `37 400` to `3740` (and 1000x to `37.4`, eliminating recirculation); all
//!   reported channels and metrics must remain finite (no `NaN`).
//! - Discrete Vapour Cavity Model (Wylie & Streeter 1993): absolute pressure cannot fall below vapour
//!   pressure (`~0.023 bar` for water at 20 °C), and hydraulic oil chamber pressure must stay `>= 0`.
//! - Brinson (1993) / Auricchio & Taylor (1997) NiTi SMA: Clausius-Clapeyron plateau stress increases
//!   with temperature above `M_f`.
//! - Hartmann (1937) / Shercliff (1953) / Hunt (1965): MHD duct pressure drop increases monotonically
//!   with transverse magnetic field `B` from the `Ha = 0` Poiseuille limit to fusion-blanket `B = 12 T`.
//! - Keepin (1957) / Duderstadt & Hamilton (1976): 6-group delayed-neutron point kinetics; for step
//!   reactivity `rho = 0.95 $`, exact prompt-jump ratio is `1 / (1 - 0.95) = 20.0`, and negative
//!   Doppler/coolant reactivity feedback turns over the excursion smoothly.

use crate::common::*;
use crate::{assert_all_finite, assert_audit_not_fail, assert_audit_pass, scale_param_keys};

/// Standalone `echem_p2d_cell` runs for `Graphite / LFP` at `3C` and `Graphite / NMC` at `5C` & `10C`
/// (`dt = 30 s`, `duration = 600 s`) must converge without `SymbolicSingular` and conserve solid
/// lithium to `< 1e-8`.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn p2d_cell_high_crate_convergence_and_li_conservation() {
    let cases = [
        ("Graphite / LFP", 3.0_f64, "LFP_3C"),
        ("Graphite / NMC", 5.0_f64, "NMC_5C"),
        ("Graphite / NMC", 10.0_f64, "NMC_10C"),
    ];

    for &(chem, c_rate, tag) in &cases {
        let mut bld = B::new("p2d_high_crate", "High C-rate P2D discharge check");
        bld.add(
            "echem_p2d_cell",
            "Cell",
            200.0,
            160.0,
            &[
                ("model", ch("P2D (Doyle–Fuller–Newman)")),
                ("chemistry", ch(chem)),
                ("c_rate", n(c_rate)),
                ("duration", n(600.0)),
                ("dt", n(30.0)),
                ("v_cutoff", n(2.0)),
                ("n_cells_x", i(8)),
                ("n_radial", i(8)),
            ],
        );
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.gravity = [0.0; 3];

        let r = run(&p, 0);
        let label = format!("echem_p2d_cell/{tag}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);

        let li_err = metric(&r, "Cell", "solid lithium balance error");
        assert!(li_err < 1.0e-8, "{label}: solid lithium conservation error {li_err:.3e} >= 1e-8");
        let v_init = metric(&r, "Cell", "initial voltage");
        let v_final = metric(&r, "Cell", "final voltage");
        assert!(
            v_init > 2.5 && v_final >= 1.9 && v_final <= v_init,
            "{label}: unphysical voltage trajectory {v_init:.3} -> {v_final:.3} V"
        );
    }
}

/// `fvm_backstep_sst` with `10x` viscosity (and `1000x` deep-laminar no-recirculation regime) must
/// produce finite channels, curves, and metrics with no `NaN` in reattachment length.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn fvm_backstep_high_viscosity_no_nan() {
    for &visc_scale in &[10.0_f64, 1000.0] {
        let mut p = demo_id("fvm_backstep_sst");
        scale_param_keys(&mut p, &["mu"], visc_scale);
        let r = run(&p, 0);
        let label = format!("fvm_backstep_sst/mu_x{visc_scale:.0}");
        assert_all_finite(&label, &r);
        assert_audit_not_fail(&label, &p, &r);

        let mass_imb = metric(&r, "Step", "mass imbalance (max cell, relative)");
        assert!(mass_imb < 1.0e-4, "{label}: relative cell mass imbalance {mass_imb:.3e} >= 1e-4");

        // Explicitly confirm any reattachment metric, if emitted, is finite and non-negative.
        for (comp, name, val, _) in &r.metrics {
            if name.to_lowercase().contains("reattachment") {
                assert!(
                    val.is_finite() && *val >= 0.0,
                    "{label}: invalid reattachment metric '{comp} | {name}' = {val}"
                );
            }
        }
    }
}

/// `hyd_column_separation` time-step refinement (`dt` vs `dt/2`) and `vt_hydraulic_vva` high-load
/// physical absolute pressure floor (`p >= 0`).
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn hyd_column_separation_dt_refinement_and_vva_pressure_floor() {
    // 1. hyd_column_separation: dt = 1e-3 s vs dt/2 = 5e-4 s.
    {
        let p_coarse = demo_id("hyd_column_separation");
        let r_coarse = run(&p_coarse, 0);
        assert_all_finite("hyd_column_separation/dt", &r_coarse);
        assert_audit_pass("hyd_column_separation/dt", &p_coarse, &r_coarse);

        let mut p_fine = demo_id("hyd_column_separation");
        p_fine.study.dt *= 0.5;
        let r_fine = run(&p_fine, 0);
        assert_all_finite("hyd_column_separation/dt_half", &r_fine);
        assert_audit_pass("hyd_column_separation/dt_half", &p_fine, &r_fine);

        let p_min_coarse = metric(&r_coarse, "Pipe", "lowest pressure");
        let p_min_fine = metric(&r_fine, "Pipe", "lowest pressure");
        let p_max_coarse = metric(&r_coarse, "Pipe", "peak pressure");
        let p_max_fine = metric(&r_fine, "Pipe", "peak pressure");

        // Water vapour pressure at 20 C is ~0.0233 bar; must never drop below zero tension.
        assert!(
            p_min_coarse >= 0.020 && p_min_fine >= 0.020,
            "hyd_column_separation: lowest pressure below vapour floor (coarse {p_min_coarse:.4}, fine {p_min_fine:.4} bar)"
        );
        // Discrete vapour cavity model (DVCM, Simpson & Bergant 1994):
        // (a) the primary Joukowsky / first-collapse peak (t <= 1.2 s) converges tightly across dt, dt/2, dt/4;
        // (b) late-cycle distributed interior-cavity collapse spikes (t > 1.2 s) vary non-monotonically with
        //     reach count N = L/(a*dt) while staying inside the double-wave superposition bound [10, 40] bar
        //     (p0 + 2*rho*a*v0 ≈ 32 bar), and the vapour-pressure floor holds strictly at all refinements.
        let peak_until = |r: &CaseResult, t_lim: f64| -> f64 {
            let p = channel(r, "Pipe", "maximum pressure");
            r.time
                .iter()
                .zip(p.iter())
                .filter(|&(&t, _)| t <= t_lim + 1e-9)
                .map(|(_, &v)| v / 1e5)
                .fold(0.0_f64, f64::max)
        };
        let p_prim_coarse = peak_until(&r_coarse, 1.2);
        let p_prim_fine = peak_until(&r_fine, 1.2);
        let mut p_finer = demo_id("hyd_column_separation");
        p_finer.study.dt *= 0.25;
        let r_finer = run(&p_finer, 0);
        assert_all_finite("hyd_column_separation/dt_quarter", &r_finer);
        assert_audit_pass("hyd_column_separation/dt_quarter", &p_finer, &r_finer);
        let p_min_finer = metric(&r_finer, "Pipe", "lowest pressure");
        let p_max_finer = metric(&r_finer, "Pipe", "peak pressure");
        let p_prim_finer = peak_until(&r_finer, 1.2);
        assert!(
            p_min_finer >= 0.020,
            "hyd_column_separation: dt/4 lowest pressure below vapour floor ({p_min_finer:.4} bar)"
        );
        assert!(
            rel(p_prim_fine, p_prim_coarse) < 0.05 && rel(p_prim_finer, p_prim_coarse) < 0.05,
            "hyd_column_separation: primary peak (t<=1.2s) did not converge under dt refinement (dt={p_prim_coarse:.2}, dt/2={p_prim_fine:.2}, dt/4={p_prim_finer:.2} bar)"
        );
        assert!(
            p_max_coarse > 10.0 && p_max_coarse < 40.0 && p_max_fine > 10.0 && p_max_fine < 40.0,
            "hyd_column_separation: peak pressure outside physical DVCM bound [10, 40] bar (dt={p_max_coarse:.2}, dt/2={p_max_fine:.2} bar)"
        );
        assert!(
            p_max_finer > 10.0 && p_max_finer < 40.0,
            "hyd_column_separation: peak pressure dt/4 {p_max_finer:.2} bar outside physical DVCM bound [10, 40] bar"
        );
    }

    // 2. vt_hydraulic_vva under high cam speed (3000 rpm, 4x inertia) and 2x spring preload:
    // oil chamber pressures must obey the physical absolute pressure floor p >= 0.
    {
        let mut p = demo_id("vt_hydraulic_vva");
        for c in &mut p.components {
            if c.kind == "vt_cam" {
                c.params.insert("rpm".into(), f(FnSpec::Const { v: 3000.0 }));
            } else if c.kind == "vt_spring" {
                if let Some(Value::Num(pre)) = c.params.get_mut("preload") {
                    *pre *= 2.0;
                }
            }
        }
        p.study.t_end = 0.12; // 3 full cam revolutions at 3000 rpm (0.02 s/rev)
        let r = run(&p, 0);
        assert_all_finite("vt_hydraulic_vva/high_load", &r);
        assert_audit_pass("vt_hydraulic_vva/high_load", &p, &r);

        for chamber in ["Oil chamber A", "Oil chamber B"] {
            let press = channel(&r, chamber, "pressure");
            let p_min = press.iter().copied().fold(f64::INFINITY, f64::min);
            assert!(
                p_min >= 0.0,
                "vt_hydraulic_vva/high_load: {chamber} dropped below 0 bar absolute (min {p_min:.4} bar)"
            );
        }
    }
}

/// Vertical-domain regime sweeps:
/// - `soft_nitinol_stent` across `T_K = 250, 280, 310.15, 350 K`
/// - `mhd_blanket_duct` across `B = 0, 1e-4, 12 T`
/// - `th_point_kinetics` near prompt critical (`rho_step_dollars = 0.95 $`)
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn verticals_nitinol_mhd_point_kinetics_regimes() {
    // 1. soft_nitinol_stent across T_K = 250, 280, 310.15, 350 K.
    {
        let mut prev_sigma_am: Option<f64> = None;
        for &temp_k in &[250.0_f64, 280.0, 310.15, 350.0] {
            let mut bld = B::new("nitinol_temp_sweep", "NiTi stent temperature sweep");
            bld.add("soft_nitinol_stent", "Stent", 200.0, 160.0, &[("temp", n(temp_k)), ("n_steps", i(24))]);
            let mut p = bld.p;
            p.study.kind = StudyKind::Static;
            p.study.gravity = [0.0; 3];

            let r = run(&p, 0);
            let label = format!("soft_nitinol_stent/T{temp_k:.2}K");
            assert_all_finite(&label, &r);
            assert_audit_pass(&label, &p, &r);

            let peak_rrf = metric(&r, "Stent", "peak RRF (crimped)");
            let sigma_am = metric(&r, "Stent", "forward plateau stress");
            assert!(peak_rrf > 0.0, "{label}: peak RRF must be positive (got {peak_rrf})");
            if let Some(prev) = prev_sigma_am {
                // Clausius-Clapeyron: forward transformation threshold rises with temperature.
                assert!(
                    sigma_am >= prev - 1.0,
                    "{label}: forward plateau stress {sigma_am:.2e} Pa dropped below previous {prev:.2e} Pa"
                );
            }
            prev_sigma_am = Some(sigma_am);
        }
    }

    // 2. mhd_blanket_duct across B = 0, 1e-4, 12 T.
    {
        let mut prev_dp = -1.0_f64;
        for &b_field in &[0.0_f64, 1.0e-4, 12.0] {
            let mut bld = B::new("mhd_b_sweep", "MHD duct magnetic field sweep");
            bld.add(
                "mhd_blanket_duct",
                "Duct",
                200.0,
                160.0,
                &[
                    ("fluid", ch("Pb-17Li")),
                    ("b_field", n(b_field)),
                    ("t_inlet", n(600.0)),
                    ("wall_heat_flux", n(2.5e5)),
                    ("n_axial", i(20)),
                ],
            );
            let mut p = bld.p;
            p.study.kind = StudyKind::Static;
            p.study.gravity = [0.0; 3];

            let r = run(&p, 0);
            let label = format!("mhd_blanket_duct/B{b_field}T");
            assert_all_finite(&label, &r);
            assert_audit_pass(&label, &p, &r);

            let dp = metric(&r, "Duct", "pressure drop");
            let t_out = metric(&r, "Duct", "outlet bulk temperature");
            assert!(
                dp > 0.0 && dp >= prev_dp * (1.0 - 1.0e-9),
                "{label}: MHD pressure drop {dp:.3e} Pa did not increase monotonically (prev {prev_dp:.3e} Pa)"
            );
            assert!(t_out > 600.0, "{label}: heated duct outlet bulk temperature {t_out:.2} K must exceed inlet 600 K");
            prev_dp = dp;
        }
    }

    // 3. th_point_kinetics near prompt critical (0.95 $).
    {
        let mut bld = B::new("pk_near_prompt_crit", "Point kinetics 0.95 $ step");
        bld.add(
            "th_point_kinetics",
            "Core",
            200.0,
            160.0,
            &[
                ("mode", ch("Reactivity step (ROS2 + feedback)")),
                ("rho_step_dollars", n(0.95)),
                ("duration", n(10.0)),
                ("dt", n(0.02)),
            ],
        );
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.gravity = [0.0; 3];

        let r = run(&p, 0);
        let label = "th_point_kinetics/0.95_dollars";
        assert_all_finite(label, &r);
        assert_audit_pass(label, &p, &r);

        // Prompt-jump approximation: n_1 / n_0 = 1 / (1 - rho/$) = 1 / (1 - 0.95) = 20.0.
        let pj = metric(&r, "Core", "prompt jump ratio");
        assert!(rel(pj, 20.0) < 1.0e-6, "{label}: prompt jump ratio {pj:.6} vs exact 1/(1 - 0.95) = 20.0");
        let n_peak = metric(&r, "Core", "peak normalized power");
        let n_final = metric(&r, "Core", "final normalized power");
        assert!(
            n_peak > 2.0 && n_final > 0.0 && n_final < n_peak,
            "{label}: expected excursion turnover under negative feedback (peak {n_peak:.3}, final {n_final:.3})"
        );
    }
}
