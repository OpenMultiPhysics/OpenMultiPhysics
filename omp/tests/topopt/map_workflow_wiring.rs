//! Model-map workflow validation and live parameter-propagation tests for all six topology
//! optimization analysis components (`topopt_simp_2d`, `topopt_solid_adv`,
//! `topopt_implicit_housing`, `topopt_fluid_cht`, `topopt_ipm_motor`, `topopt_wave`).
//!
//! Verifies:
//! 1. **Unwired validation rejection:** Every `topopt_*` component without its required physics
//!    part/domain wired on the model map fails validation cleanly, and `topopt_wave` enforces
//!    matching RF (`rf_waveguide_2d`) vs acoustic (`ac_domain`) domain wiring for active problems.
//! 2. **Live linear-elastic map propagation (`topopt_simp_2d`):** In linear elasticity
//!    $\mathbf{K}(\mathbf{x})\mathbf{u} = \mathbf{f}$ with $\mathbf{K} \propto E_0$ and void floor
//!    $E_{\min} = 10^{-9} E_0$, compliance satisfies
//!    $C = \mathbf{f}^T \mathbf{K}^{-1} \mathbf{f} \propto \|\mathbf{f}\|^2 / E_0$ (Bendsøe &
//!    Sigmund 2003; Svanberg 1987). Doubling `force.dir` on the wired load scales `final compliance`
//!    by exact $4.0$ (`rel < 1e-3`), and scaling `fe_solid.E` by $5.0$ scales `final compliance` by
//!    exact $0.2$ (`rel < 1e-3`) with invariant volume fraction.
//! 3. **Live thermal heat-load propagation (`topopt_fluid_cht`):** In steady incompressible
//!    Darcy–Brinkman conjugate heat transfer (Alexandersen et al. 2014), the advection–diffusion
//!    energy equation $\rho c_p (\mathbf{u}\cdot\nabla T) = \nabla\cdot(k\nabla T) + q'''$ is linear
//!    in $\Delta T = T - T_{\mathrm{in}}$ at fixed velocity field. Doubling `th_heat_source.P`
//!    ($300\text{ W} \to 600\text{ W}$) wired to `topopt_fluid_cht."heat"` raises
//!    `peak_temp_k - T_inlet` monotonically by $\approx 2\times$ while holding discrete mass and
//!    energy imbalance $< 10^{-6}$.
//! 4. **Live stack-length propagation (`topopt_ipm_motor`):** Active V-magnet mass obeys the closed
//!    form $m_{\mathrm{PM}} = 4 p \, L_m \, t_m \, L_z \, \rho_{\mathrm{PM}} \propto L_z$
//!    (Pyrhönen et al. 2014). For the 8-pole EV 150 kW Hairpin IPM baseline ($p = 4$,
//!    $L_m = 22\text{ mm}$, $t_m = 6.5\text{ mm}$, $\rho_{\mathrm{PM}} = 7500\text{ kg/m}^3$),
//!    halving `mag_domain_2d.depth` from $0.140\text{ m}$ ($m_{\mathrm{PM},0} = 2.7846\text{ kg}$)
//!    to $0.070\text{ m}$ ($1.2012\text{ kg}$) scales `baseline_magnet_mass_kg` by exact $0.5$
//!    (`rel < 1e-6`).
//! 5. **Single-branch wave wiring (`topopt_wave`):** Wiring only `rf_waveguide_2d` for RF problems
//!    and only `ac_domain` for acoustic problems validates with zero errors and executes. The RF branch
//!    asserts finite and passive S-parameters only as the one-sided bound $|S_{11}|^2 + |S_{21}|^2 \le 1.01$
//!    (Pozar 2011; Jin 2014); the optimised dielectric uses the default loss tangent term (`loss_imag = 0.1`), so
//!    the sum is not expected to be 1 and a fully reflecting design would pass (the sum is recorded for the run).
//!    The acoustic branch asserts that `final_tl_db` is finite and non-negative within 0.05 dB (a passive duct
//!    cannot amplify; the empty duct has TL = 0 dB).

use std::f64::consts::PI;

use crate::common::*;
use omp::pde::rf_topopt_comps::{RF_WAVEGUIDE_2D, TOPOPT_CASES, TOPOPT_SIMP_2D};
use omp::topopt::comps::{TOPOPT_FLUID_CHT, TOPOPT_IMPLICIT_HOUSING, TOPOPT_IPM_MOTOR, TOPOPT_SOLID_ADV, TOPOPT_WAVE};

fn build_wired_simp_mbb(e_pa: f64, fy_n: f64) -> Project {
    let mut bld = B::new("SIMP Map Wiring Propagation", "");
    let part = bld.add("fe_solid", "Design_Part", 160.0, 140.0, &[("E", n(e_pa)), ("nu", n(0.30)), ("rho", n(7850.0))]);
    bld.set_geom(
        part,
        solid_box_asset(
            [0.0, 0.0, 0.0],
            [0.24, 0.08, 0.01],
            vec![
                all_iface("design_domain"),
                plane_iface("symmetry_x", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
                near_iface("roller_y", [0.24, 0.0, 0.0]),
                near_iface("tip_load", [0.0, 0.08, 0.0]),
            ],
            0.02,
        ),
    );
    let sym_x =
        bld.add("fixed_support", "Symmetry_X", 40.0, 100.0, &[("cx", b(true)), ("cy", b(false)), ("cz", b(true))]);
    let roller_y =
        bld.add("fixed_support", "Roller_Y", 40.0, 180.0, &[("cx", b(false)), ("cy", b(true)), ("cz", b(true))]);
    let load = bld.add("force", "Tip_Load", 160.0, 40.0, &[("dir", v3(0.0, fy_n, 0.0))]);
    let topopt = bld.add(
        TOPOPT_SIMP_2D,
        "SimpTopOpt",
        340.0,
        140.0,
        &[("load_case", ch(TOPOPT_CASES[0])), ("nx", i(24)), ("ny", i(8)), ("vol_frac", n(0.50)), ("max_iter", i(20))],
    );
    bld.con(sym_x, "to", part, "symmetry_x");
    bld.con(roller_y, "to", part, "roller_y");
    bld.con(load, "to", part, "tip_load");
    bld.con(topopt, "part", part, "design_domain");
    bld.p.study.kind = StudyKind::Static;
    bld.p.study.gravity = [0.0; 3];
    bld.p
}

fn build_wired_fluid_cht(power_w: f64, t_inlet_k: f64) -> Project {
    let mut bld = B::new("Fluid CHT Map Wiring Propagation", "");
    let dom = bld.add(
        "cfd_domain",
        "Coolant_Domain",
        140.0,
        140.0,
        &[("dim", ch("2D (D2Q9, x–y plane)")), ("fluid", ch("Water (20 °C)")), ("T0", n(t_inlet_k))],
    );
    bld.set_geom(dom, rect_asset("Coolant_Rect", [0.05, 0.03], [0.10, 0.06], 0.0));

    let mass = bld.add("th_mass", "Heater_Node", 320.0, 260.0, &[("c", n(100.0)), ("T0", n(t_inlet_k))]);
    let src = bld.add("th_heat_source", "Die_Heat", 160.0, 260.0, &[("P", f(FnSpec::Const { v: power_w }))]);
    let topopt = bld.add(
        TOPOPT_FLUID_CHT,
        "ColdPlate_TopOpt",
        320.0,
        140.0,
        &[
            ("problem", ch("Cold Plate CHT 2D")),
            ("nx", i(12)),
            ("ny", i(8)),
            ("vol_frac", n(0.45)),
            ("reynolds", n(15.0)),
            ("weight_pressure", n(0.5)),
            ("max_iter", i(4)),
        ],
    );
    bld.con(topopt, "fluid", dom, "objects");
    bld.con(topopt, "heat", mass, "node");
    bld.con(src, "node", mass, "node");
    bld.p.study.kind = StudyKind::Static;
    bld.p.study.gravity = [0.0; 3];
    bld.p
}

fn build_wired_ipm_motor(stack_depth_m: f64) -> Project {
    let mut bld = B::new("IPM Motor Map Wiring Propagation", "");
    let mag = bld.add("mag_domain_2d", "Motor_Mag", 140.0, 140.0, &[("depth", n(stack_depth_m))]);
    let sh =
        bld.add("shaft", "Rotor_Shaft", 320.0, 260.0, &[("inertia", n(0.05)), ("speed0", n(12_000.0 * PI / 30.0))]);
    let topopt = bld.add(
        TOPOPT_IPM_MOTOR,
        "IpmTopOpt",
        320.0,
        140.0,
        &[
            ("preset", ch("EV 150kW Hairpin IPM")),
            ("param_mode", ch("Implicit MMV (Capsules)")),
            ("search_method", ch("Auto")),
            ("max_evals", i(4)),
            ("init_doe", i(2)),
            ("overspeed_factor", n(1.10)),
            ("pm_temp_c", n(150.0)),
            ("min_bridge_mm", n(1.0)),
            ("sigma_allow_mpa", n(320.0)),
            ("run_uq", i(0)),
        ],
    );
    bld.con(topopt, "machine", mag, "domain");
    bld.con(topopt, "shaft", sh, "shaft");
    bld.p.study.kind = StudyKind::Static;
    bld.p.study.gravity = [0.0; 3];
    bld.p
}

#[test]
fn unwired_topopt_components_fail_validation() {
    // 1. All six topopt_* analysis components must reject unwired configurations.
    for kind in
        [TOPOPT_SIMP_2D, TOPOPT_SOLID_ADV, TOPOPT_IMPLICIT_HOUSING, TOPOPT_FLUID_CHT, TOPOPT_IPM_MOTOR, TOPOPT_WAVE]
    {
        let mut bld = B::new(&format!("Unwired {kind}"), "");
        bld.add(kind, "UnwiredStudy", 200.0, 140.0, &[]);
        bld.p.study.kind = StudyKind::Static;
        bld.p.study.gravity = [0.0; 3];
        let errs = validation_errors(&bld.p);
        assert!(
            errs.iter().any(|e| e.contains("not connected")),
            "{kind}: expected 'not connected' validation error when unwired, got {errs:?}"
        );
    }

    // 2. topopt_simp_2d wired to an fe_solid without supports or loads in "Connected Part (from map)"
    //    mode must report both missing supports and missing loads.
    {
        let mut bld = B::new("SIMP Missing BCs", "");
        let part = bld.add("fe_solid", "Bare_Part", 140.0, 140.0, &[("E", n(200.0e9))]);
        bld.set_geom(
            part,
            solid_box_asset([0.0, 0.0, 0.0], [0.20, 0.10, 0.01], vec![all_iface("design_domain")], 0.02),
        );
        let topopt = bld.add(TOPOPT_SIMP_2D, "SimpNoBcs", 320.0, 140.0, &[("load_case", ch(TOPOPT_CASES[0]))]);
        bld.con(topopt, "part", part, "design_domain");
        bld.p.study.kind = StudyKind::Static;
        bld.p.study.gravity = [0.0; 3];
        let errs = validation_errors(&bld.p);
        assert!(
            errs.iter().any(|e| e.contains("no supports")),
            "expected missing-supports validation error, got {errs:?}"
        );
        assert!(errs.iter().any(|e| e.contains("no loads")), "expected missing-loads validation error, got {errs:?}");
    }

    // 3. topopt_wave active-domain validation: RF problem with only ac_domain wired must fail.
    {
        let mut bld = B::new("Wave RF Missing Waveguide", "");
        let ac = bld.add("ac_domain", "AcDuct", 140.0, 220.0, &[("adim", ch("2D"))]);
        let wave = bld.add(TOPOPT_WAVE, "WaveRfOnlyAc", 320.0, 140.0, &[("problem", ch("RF WR-90 Bandpass Filter"))]);
        bld.con(wave, "acoustic", ac, "boundaries");
        bld.p.study.kind = StudyKind::Static;
        let errs = validation_errors(&bld.p);
        assert!(
            errs.iter().any(|e| e.contains("waveguide")),
            "RF problem with only ac_domain wired must fail validation, got {errs:?}"
        );
    }

    // 4. topopt_wave active-domain validation: Acoustic problem with only rf_waveguide_2d wired must fail.
    {
        let mut bld = B::new("Wave Acoustic Missing AcDomain", "");
        let wg = bld.add(RF_WAVEGUIDE_2D, "Wr90Guide", 140.0, 140.0, &[]);
        let wave =
            bld.add(TOPOPT_WAVE, "WaveAcOnlyRf", 320.0, 140.0, &[("problem", ch("Acoustic Reactive Muffler 2D"))]);
        bld.con(wave, "waveguide", wg, "domain");
        bld.p.study.kind = StudyKind::Static;
        let errs = validation_errors(&bld.p);
        assert!(
            errs.iter().any(|e| e.contains("acoustic")),
            "Acoustic problem with only rf_waveguide_2d wired must fail validation, got {errs:?}"
        );
    }
}

#[test]
fn simp_2d_map_parameter_propagation_exact_scaling() {
    let p_base = build_wired_simp_mbb(200.0e9, -1000.0);
    let p_2f = build_wired_simp_mbb(200.0e9, -2000.0);
    let p_5e = build_wired_simp_mbb(1000.0e9, -1000.0);

    for (lbl, p) in [("base", &p_base), ("2F", &p_2f), ("5E", &p_5e)] {
        let errs = validation_errors(p);
        assert!(errs.is_empty(), "SIMP {lbl}: unexpected validation errors: {errs:?}");
    }

    let r_base = run(&p_base, 0);
    let r_2f = run(&p_2f, 0);
    let r_5e = run(&p_5e, 0);

    let c_base = metric(&r_base, "SimpTopOpt", "final compliance");
    let vf_base = metric(&r_base, "SimpTopOpt", "volume fraction");
    let c_2f = metric(&r_2f, "SimpTopOpt", "final compliance");
    let vf_2f = metric(&r_2f, "SimpTopOpt", "volume fraction");
    let c_5e = metric(&r_5e, "SimpTopOpt", "final compliance");
    let vf_5e = metric(&r_5e, "SimpTopOpt", "volume fraction");

    // Exact linear-elastic scaling C = f^T K^-1 f ~ ||f||^2 / E_0 (tolerance 1e-3 covers
    // OC Lagrange-multiplier bisection rounding across iterations).
    assert!(c_base > 0.0, "base compliance must be positive, got {c_base}");
    assert_rel_close(c_2f, 4.0 * c_base, 1e-3, "SIMP force 2x -> compliance 4x");
    assert!((vf_2f - vf_base).abs() < 1e-3, "SIMP volume fraction drifted under 2x force: {vf_2f:.5} vs {vf_base:.5}");

    assert_rel_close(c_5e, 0.2 * c_base, 1e-3, "SIMP stiffness 5x -> compliance 0.2x");
    assert!(
        (vf_5e - vf_base).abs() < 1e-3,
        "SIMP volume fraction drifted under 5x stiffness: {vf_5e:.5} vs {vf_base:.5}"
    );
}

#[test]
fn fluid_cht_map_heat_source_propagation() {
    let t_inlet = 300.0;
    let p_300 = build_wired_fluid_cht(300.0, t_inlet);
    let p_600 = build_wired_fluid_cht(600.0, t_inlet);

    for (lbl, p) in [("300 W", &p_300), ("600 W", &p_600)] {
        let errs = validation_errors(p);
        assert!(errs.is_empty(), "Fluid CHT {lbl}: unexpected validation errors: {errs:?}");
    }

    let r_300 = run(&p_300, 0);
    let r_600 = run(&p_600, 0);

    let dt_300 = metric(&r_300, "ColdPlate_TopOpt", "peak_temp_k") - t_inlet;
    let dt_600 = metric(&r_600, "ColdPlate_TopOpt", "peak_temp_k") - t_inlet;
    assert!(
        dt_300 > 0.0 && dt_600 > dt_300,
        "expected positive monotonic temperature rise: dT(300 W) = {dt_300:.3} K, dT(600 W) = {dt_600:.3} K"
    );

    // Steady advection-diffusion is linear in (T - T_inlet) at fixed velocity; +/-15% covers
    // any small MMA trajectory difference between the 300 W and 600 W runs over 4 iterations.
    let ratio = dt_600 / dt_300;
    assert!(
        (1.7..=2.3).contains(&ratio),
        "expected ~2x temperature rise when doubling th_heat_source.P (300 W -> 600 W), got ratio {ratio:.4} (dT_300 = {dt_300:.3} K, dT_600 = {dt_600:.3} K)"
    );

    for (lbl, r) in [("300 W", &r_300), ("600 W", &r_600)] {
        let mass_imb = metric(r, "ColdPlate_TopOpt", "mass_imbalance_rel");
        let energy_imb = metric(r, "ColdPlate_TopOpt", "energy_imbalance_rel");
        assert!(mass_imb < 1e-6, "Fluid CHT {lbl}: mass_imbalance_rel = {mass_imb:.3e} >= 1e-6");
        assert!(energy_imb < 1e-6, "Fluid CHT {lbl}: energy_imbalance_rel = {energy_imb:.3e} >= 1e-6");
    }
}

#[test]
fn ipm_motor_map_stack_length_propagation() {
    let p_140 = build_wired_ipm_motor(0.140);
    let p_070 = build_wired_ipm_motor(0.070);

    for (lbl, p) in [("140 mm", &p_140), ("70 mm", &p_070)] {
        let errs = validation_errors(p);
        assert!(errs.is_empty(), "IPM motor {lbl}: unexpected validation errors: {errs:?}");
    }

    let r_140 = run(&p_140, 0);
    let r_070 = run(&p_070, 0);

    let m_140 = metric(&r_140, "IpmTopOpt", "baseline_magnet_mass_kg");
    let m_070 = metric(&r_070, "IpmTopOpt", "baseline_magnet_mass_kg");

    // Closed-form V-magnet mass: 4 * p * L_m * t_m * L_z * rho_PM
    // = 16 * 0.0255 * 0.0065 * 0.140 * 7500 = 2.7846 kg at L_z = 0.140 m.
    let m_ref_140 = 16.0 * 0.0255 * 0.0065 * 0.140 * 7500.0;
    assert_rel_close(m_140, m_ref_140, 1e-3, "IPM baseline magnet mass at depth = 0.140 m");
    assert_rel_close(
        m_070 / m_140,
        0.5,
        1e-6,
        "IPM baseline magnet mass linear scaling with mag_domain_2d.depth (0.070 / 0.140)",
    );
}

#[test]
fn wave_single_branch_wiring_validates_and_runs() {
    // Branch 1: RF WR-90 Bandpass Filter wired only to rf_waveguide_2d.
    {
        let mut bld = B::new("Wave RF Only Branch", "");
        let wg = bld.add(
            RF_WAVEGUIDE_2D,
            "WR90_Guide",
            140.0,
            140.0,
            &[
                ("width_a", n(0.02286)),
                ("length_l", n(0.06)),
                ("slab_eps_r", n(4.0)),
                ("f_start", n(8.0e9)),
                ("f_stop", n(12.0e9)),
            ],
        );
        let wave = bld.add(
            TOPOPT_WAVE,
            "WaveRf",
            320.0,
            140.0,
            &[
                ("problem", ch("RF WR-90 Bandpass Filter")),
                ("nx", i(16)),
                ("ny", i(8)),
                ("vol_frac", n(0.50)),
                ("max_iter", i(3)),
            ],
        );
        bld.con(wave, "waveguide", wg, "domain");
        bld.p.study.kind = StudyKind::Static;
        bld.p.study.gravity = [0.0; 3];

        let errs = validation_errors(&bld.p);
        assert!(errs.is_empty(), "RF-only topopt_wave failed validation: {errs:?}");

        let r = run(&bld.p, 0);
        let s11 = metric(&r, "WaveRf", "final_s11_sq");
        let s21 = metric(&r, "WaveRf", "final_s21_sq");
        // Lossless guide + lossy dielectric (loss_imag = 0.1): s11 + s21 = 1 - absorbed fraction; recorded for the run.
        measure("wave_rf_s11_plus_s21", s11 + s21, 1.0);
        assert!(
            s11.is_finite() && s21.is_finite() && s11 + s21 <= 1.0 + 1e-2,
            "RF-only topopt_wave passivity violation: |S11|^2 = {s11:.5}, |S21|^2 = {s21:.5}"
        );
    }

    // Branch 2: Acoustic Reactive Muffler 2D wired only to ac_domain.
    {
        let mut bld = B::new("Wave Acoustic Only Branch", "");
        let ac =
            bld.add("ac_domain", "Duct_Air", 140.0, 220.0, &[("adim", ch("2D")), ("c", n(343.0)), ("rho", n(1.225))]);
        let wave = bld.add(
            TOPOPT_WAVE,
            "WaveAc",
            320.0,
            140.0,
            &[
                ("problem", ch("Acoustic Reactive Muffler 2D")),
                ("nx", i(16)),
                ("ny", i(8)),
                ("vol_frac", n(0.50)),
                ("max_iter", i(3)),
            ],
        );
        bld.con(wave, "acoustic", ac, "boundaries");
        bld.p.study.kind = StudyKind::Static;
        bld.p.study.gravity = [0.0; 3];

        let errs = validation_errors(&bld.p);
        assert!(errs.is_empty(), "Acoustic-only topopt_wave failed validation: {errs:?}");

        let r = run(&bld.p, 0);
        let tl = metric(&r, "WaveAc", "final_tl_db");
        measure("wave_ac_final_tl_db", tl, f64::NAN);
        assert!(tl.is_finite(), "Acoustic-only topopt_wave returned non-finite final_tl_db = {tl}");
        // A passive, lossless duct cannot transmit more than it receives: TL = -10 log10 |T|^2 >= 0 (the empty duct
        // gives 0 dB). 0.05 dB allows for the PML termination reflection of the discrete model.
        assert!(tl > -0.05, "acoustic-only topopt_wave final_tl_db = {tl} dB is negative: |T|^2 > 1 for a passive duct");
    }
}
