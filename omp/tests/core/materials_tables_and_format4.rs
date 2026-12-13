//! Materials and lookup-table validation: `FORMAT = 4` lossless v3 migration and JSON roundtrip, unified engineering
//! material presets (Sellmeier dispersion, Curie ferromagnetic transition, latent-heat PCM
//! enthalpy conservation), 1D/2D/3D Akima & PCHIP lookup tables with analytical gradients, DOE-to-LUT
//! construction, and `Project::eval_attr_with_assets` (`table(...)` / `mat(...)`) with dimensional
//! checking.
//!
//! Independent references:
//! * Borosilicate crown glass (BK7-type): 3-term Sellmeier dispersion (coefficients of the open
//!   refractiveindex.info database, CC0) at Fraunhofer d-line
//!   $\lambda_d = 587.5618\text{ nm}$ ($0.5875618\;\mu\text{m}$), $n_d = 1.5168$,
//!   $dn/dT = 3.0 \times 10^{-6}\text{ K}^{-1}$ relative to $T_0 = 293.15\text{ K}$.
//! * Temperature retention of structural steel (Lie 1992, ASCE Manual 78, closed-form fits):
//!   $E/E_{20}$ = $1 + \theta/(2000\ln(\theta/1100))$ for $\theta \le 600\,^\circ\text{C}$,
//!   $690(1 - \theta/1000)/(\theta - 53.5)$ above; yield strength analogously with
//!   $1 + \theta/(900\ln(\theta/1750))$ and $340(1 - \theta/1000)/(\theta - 240)$.
//! * Ferromagnetic Curie transition (non-oriented electrical steel preset M19, $T_C = 1013.15\text{ K}$):
//!   $B(H, T) = \mu_0 H + (B(H, T_0) - \mu_0 H)\sqrt{\max(0, 1 - (T/T_C)^2)}$, collapsing to
//!   vacuum permeability $\mu_0 H$ and $\mu_r = 1$ for $T \ge T_C$.
//! * First-law enthalpy conservation for the paraffin PCM preset ($T_m = 315.15\text{ K}$,
//!   $\Delta T = 4.0\text{ K}$, $L_f = 165\text{ kJ/kg}$, $c_{p,s} = c_{p,l} = 2000\text{ J/(kg\cdot K)}$):
//!   $\int_{T_{\text{lo}}}^{T_{\text{hi}}} c_{p,\text{eff}}(T)\,dT = c_p (T_{\text{hi}} - T_{\text{lo}}) + L_f = 185{,}000\text{ J/kg}$
//!   over $[T_m - 5, T_m + 5]\text{ K}$.
//! * Fritsch & Carlson (1980) PCHIP monotonicity (zero overshoot on monotone step data) and Akima
//!   (1970) / PCHIP analytical gradients vs centered finite differences ($h = 10^{-6}$, truncation
//!   error $O(h^2) \sim 10^{-12}$, tolerance $< 10^{-6}$).

use crate::common::*;
use omp::expr::Verdict;
use omp::materials::{
    builtin_materials, find_builtin_material, MaterialCategory, MaterialDef, MaterialState,
    PcmParams, PropLaw, TableAsset, TableAxis, TableExtrap, TableInterp, LAMBDA_D_NM, MU0, T_REF_K,
};
use omp::model::{CaseParam, PhysicsFlags, FORMAT};
use std::collections::BTreeSet;

fn custom_material_def() -> MaterialDef {
    MaterialDef {
        id: "custom_nicr_pcm".into(),
        name: "Custom Test Alloy".into(),
        category: MaterialCategory::Custom,
        description: "Custom test material exercising Table1D, Poly, Expr, Arrhenius, and PCM laws.".into(),
        color: [120, 140, 160, 255],
        appearance: None,
        rho: PropLaw::Const(7900.0),
        youngs: PropLaw::Poly {
            coeffs: vec![205e9, -6.0e7],
            t_ref: T_REF_K,
        },
        poisson: PropLaw::Const(0.31),
        yield_stress: Some(PropLaw::Const(420e6)),
        hardening_modulus: Some(PropLaw::Const(1.8e9)),
        orthotropic: None,
        constitutive: None,
        k_th: PropLaw::Table1D {
            table: "k_of_t".into(),
            var: "T".into(),
        },
        k_th_ortho: None,
        cp: PropLaw::Const(500.0),
        alpha_cte: PropLaw::Const(1.3e-5),
        emissivity: PropLaw::Const(0.65),
        pcm: Some(PcmParams {
            t_melt: 400.0,
            dt_mushy: 10.0,
            latent_heat: 50_000.0,
            k_liquid: 18.0,
            cp_liquid: 600.0,
        }),
        sigma_el: PropLaw::Expr {
            expr: "1.0e6 / (1 + 0.002 * (T - 293.15))".into(),
            unit: String::new(),
        },
        eps_r: PropLaw::Const(1.0),
        tan_delta: PropLaw::Const(0.0),
        mu_r: PropLaw::Arrhenius {
            pre: 10.0,
            ea_over_r: 300.0,
        },
        bh_table: None,
        bh_inline: None,
        curie_temp: Some(950.0),
        br_remanence: None,
        steinmetz: None,
        n_refractive: None,
        sellmeier: None,
        dn_dt: None,
    }
}

#[test]
fn format4_lossless_v3_migration_and_roundtrip() {
    assert_eq!(FORMAT, 4, "expected FORMAT = 4 for unified materials & tables");

    // Build a legacy format-3 project with components and a connection, without project-level material/table assets.
    let mut bld = B::new("v3_thermal_legacy", "v3 format migration check");
    let m1 = bld.add("th_mass", "BlockA", 0.0, 0.0, &[("c", n(250.0)), ("T0", n(310.0))]);
    let cond = bld.add(
        "th_conduction",
        "LinkAB",
        150.0,
        0.0,
        &[("mode", ch("Thermal conductance")), ("g", n(12.5))],
    );
    let sink = bld.add(
        "th_temperature",
        "SinkB",
        300.0,
        0.0,
        &[("T", f(FnSpec::Const { v: 295.0 }))],
    );
    bld.con(m1, "node", cond, "a");
    bld.con(cond, "b", sink, "node");

    let mut v3 = bld.p;
    v3.format = 3;
    v3.physics_flags = PhysicsFlags::default();
    v3.materials.clear();
    v3.tables.clear();

    let v3_json = serde_json::to_string_pretty(&v3).expect("serialize v3 project");
    assert!(v3_json.contains("\"format\": 3"), "v3 JSON should encode format = 3");

    let mut migrated: Project = serde_json::from_str(&v3_json).expect("deserialize v3 project");
    assert_eq!(migrated.format, 3);
    let log = omp::migrate::migrate(&mut migrated);
    assert!(
        log.iter().all(|l| !l.starts_with("warning:")),
        "unexpected migration warnings: {log:?}"
    );
    assert_eq!(migrated.format, FORMAT, "migrate must bump format 3 -> 4");
    assert_eq!(
        migrated.physics_flags.baseline_version, "0.4.0-legacy",
        "v3 migration sets legacy physics baseline"
    );
    assert_eq!(migrated.components, v3.components, "v3 -> v4 migration must preserve components losslessly");
    assert_eq!(migrated.connections, v3.connections, "v3 -> v4 migration must preserve connections losslessly");
    assert!(migrated.materials.is_empty());
    assert!(migrated.tables.is_empty());

    // Populate custom MaterialDef + 1D, 2D, and 3D TableAssets and verify JSON roundtrip.
    let tbl_1d = TableAsset::new_1d(
        "k_of_t",
        "T",
        "K",
        vec![250.0, 350.0, 500.0, 700.0],
        vec![14.0, 16.5, 20.0, 24.5],
        "W/(m·K)",
        TableInterp::MonotonicCubic,
        TableExtrap::Clamp,
    )
    .unwrap();
    let tbl_2d = TableAsset::new_2d(
        "eta_2d",
        TableAxis { name: "speed".into(), unit: "rpm".into(), coords: vec![1000.0, 2000.0, 3000.0] },
        TableAxis { name: "torque".into(), unit: "N·m".into(), coords: vec![10.0, 50.0, 100.0] },
        vec![0.84, 0.90, 0.88, 0.87, 0.94, 0.92, 0.85, 0.92, 0.90],
        "-",
        TableInterp::Akima,
        TableExtrap::Clamp,
    )
    .unwrap();
    let tbl_3d = TableAsset::new_3d(
        "map_3d",
        TableAxis { name: "x".into(), unit: "m".into(), coords: vec![0.0, 1.0] },
        TableAxis { name: "y".into(), unit: "m".into(), coords: vec![0.0, 2.0] },
        TableAxis { name: "z".into(), unit: "m".into(), coords: vec![0.0, 4.0] },
        vec![1.0, 5.0, 3.0, 7.0, 2.0, 6.0, 4.0, 8.0],
        "Pa",
        TableInterp::Linear,
        TableExtrap::Linear,
    )
    .unwrap();

    migrated.tables = vec![tbl_1d, tbl_2d, tbl_3d];
    migrated.materials = vec![custom_material_def()];

    let v4_json = serde_json::to_string_pretty(&migrated).expect("serialize v4 project");
    let roundtripped: Project = serde_json::from_str(&v4_json).expect("deserialize v4 project");
    assert_eq!(roundtripped, migrated, "FORMAT = 4 project with materials and 1D/2D/3D tables must roundtrip identically");
    assert_eq!(roundtripped.format, 4);
    assert_eq!(roundtripped.materials.len(), 1);
    assert_eq!(roundtripped.tables.len(), 3);

    // Confirm restored assets evaluate identically.
    let mat = roundtripped.material("custom_nicr_pcm").expect("custom material present");
    let k_350 = mat.eval_prop("k_th", &MaterialState::at_temp_k(350.0), &roundtripped.tables).unwrap();
    assert!((k_350 - 16.5).abs() < 1e-12, "Table1D material lookup after roundtrip: {k_350} vs 16.5");
    let v3d = roundtripped.table("map_3d").unwrap().eval_3d(0.5, 1.0, 2.0).unwrap();
    assert!((v3d - 4.5).abs() < 1e-12, "3D LUT midpoint after roundtrip: {v3d} vs 4.5");
}

#[test]
fn builtin_presets_sellmeier_curie_pcm_and_luts() {
    // 1. All built-in engineering material presets (>= 30; currently 32) have unique IDs and finite physical properties.
    let mats = builtin_materials();
    assert!(
        mats.len() >= 30,
        "expected at least 30 curated built-in material presets, found {}",
        mats.len()
    );
    let st_ref = MaterialState::default();
    let mut ids = BTreeSet::new();
    for m in &mats {
        assert!(ids.insert(m.id.clone()), "duplicate built-in material id '{}'", m.id);
        let p = m.resolve(&st_ref, &[]);
        assert!(p.rho > 0.0 && p.rho.is_finite(), "{}: invalid rho {}", m.id, p.rho);
        assert!(p.youngs > 0.0 && p.youngs.is_finite(), "{}: invalid E {}", m.id, p.youngs);
        assert!(p.poisson > 0.0 && p.poisson < 0.5, "{}: invalid nu {}", m.id, p.poisson);
        assert!(p.k_th > 0.0 && p.k_th.is_finite(), "{}: invalid k_th {}", m.id, p.k_th);
        assert!(p.cp > 0.0 && p.cp.is_finite(), "{}: invalid cp {}", m.id, p.cp);
        if let Some(ortho) = p.orthotropic {
            assert!(ortho.is_positive_definite(), "{}: orthotropic compliance tensor is not SPD", m.id);
        }
    }

    // 2. BK7-type borosilicate crown glass 3-term Sellmeier dispersion at Fraunhofer d-line (587.5618 nm).
    let nbk7 = find_builtin_material("nbk7").expect("nbk7 preset missing");
    let n_d = nbk7.eval_refractive_index(LAMBDA_D_NM, T_REF_K, &[]).expect("nbk7 refractive index");
    let lam_um = LAMBDA_D_NM * 1e-3;
    let l2 = lam_um * lam_um;
    let n_sellmeier_ref = (1.0
        + 1.03961212 * l2 / (l2 - 0.00600069867)
        + 0.231792344 * l2 / (l2 - 0.0200179144)
        + 1.01046945 * l2 / (l2 - 103.560653))
    .sqrt();
    assert!(
        (n_d - 1.51680).abs() < 1e-5,
        "BK7-type n_d(587.5618 nm) = {n_d}, expected 1.5168"
    );
    assert!(
        (n_d - n_sellmeier_ref).abs() < 1e-12,
        "BK7-type Sellmeier mismatch: {n_d} vs {n_sellmeier_ref}"
    );
    let n_hot = nbk7.eval_refractive_index(LAMBDA_D_NM, T_REF_K + 100.0, &[]).unwrap();
    assert!(
        ((n_hot - n_d) - 3.0e-4).abs() < 1e-9,
        "BK7-type thermo-optic shift over +100 K: {} vs 3.0e-4",
        n_hot - n_d
    );

    // 3. Non-oriented electrical steel (M19 class) Curie drop to vacuum permeability B = mu_0 * H at T >= T_C.
    let m19 = find_builtin_material("m19_silicon_steel").expect("m19_silicon_steel preset missing");
    let tc = m19.curie_temp.expect("m19 curie_temp");
    let h_field = 1000.0;
    let b_cold = m19.eval_bh(h_field, T_REF_K, &[]);
    let b_mid = m19.eval_bh(h_field, 0.8 * tc, &[]);
    let b_at_tc = m19.eval_bh(h_field, tc, &[]);
    let b_above_tc = m19.eval_bh(h_field, tc + 150.0, &[]);
    let b_vac = MU0 * h_field;
    // At H = 1000 A/m (a table knot), B0 = mu_0 H + J(H) of the class curve
    // J = J1 x / (1 + x^q)^(1/q) + J2 H / (H + a2), x = H / a1, with (J1, a1, q, J2, a2) =
    // (1.40 T, 180 A/m, 3.2, 0.70 T, 5000 A/m): x = 5.5556, x^3.2 = 241.6, (242.6)^(1/3.2) = 5.5627,
    // J = 1.40 * 5.5556 / 5.5627 + 0.70 * 1000 / 6000 = 1.3982 + 0.1167 = 1.5149 T, B0 = 1.5161 T;
    // then scaled by sqrt(1 - (T/Tc)^2).
    let (j1, a1, q, j2, a2) = (1.40_f64, 180.0_f64, 3.2_f64, 0.70_f64, 5000.0_f64);
    let x = h_field / a1;
    let b0 = b_vac + j1 * x / (1.0 + x.powf(q)).powf(1.0 / q) + j2 * h_field / (h_field + a2);
    assert!((b0 - 1.5161).abs() < 5e-4, "analytic class-curve B0(1000 A/m) = {b0}");
    let b_cold_ref = b_vac + (b0 - b_vac) * (1.0 - (T_REF_K / tc).powi(2)).sqrt();
    let b_mid_ref = b_vac + (b0 - b_vac) * (1.0 - 0.8_f64.powi(2)).sqrt();
    assert!((b_cold - b_cold_ref).abs() < 1e-12, "B(1000, 293.15 K) = {b_cold} vs {b_cold_ref}");
    assert!((b_mid - b_mid_ref).abs() < 1e-12, "B(1000, 0.8*Tc) = {b_mid} vs {b_mid_ref}");
    assert!((b_at_tc - b_vac).abs() < 1e-12, "At T_C must equal mu_0*H: {b_at_tc} vs {b_vac}");
    assert!((b_above_tc - b_vac).abs() < 1e-12, "Above T_C must equal mu_0*H: {b_above_tc} vs {b_vac}");
    assert!((m19.resolve(&MaterialState::at_temp_k(tc), &[]).mu_r - 1.0).abs() < 1e-12);
    assert!((m19.eval_bh(-h_field, T_REF_K, &[]) + b_cold).abs() < 1e-12, "B(H) must be odd");

    // 4. Paraffin PCM latent-heat enthalpy integral conservation.
    let rt42 = find_builtin_material("paraffin_rt42").expect("paraffin_rt42 preset missing");
    let pcm = rt42.pcm.as_ref().expect("paraffin_rt42 PCM params");
    let (t_lo, t_hi) = (pcm.t_melt - 5.0, pcm.t_melt + 5.0);
    let cp_s = rt42.cp.eval(&MaterialState::at_temp_k(t_lo), &[]);
    // Composite Simpson quadrature (n = 400 -> O(h^4) error << 1e-3 J/kg).
    let n_quad = 400usize;
    let dh_step = (t_hi - t_lo) / n_quad as f64;
    let mut sum = 0.0;
    for k in 0..=n_quad {
        let t = t_lo + k as f64 * dh_step;
        let w = if k == 0 || k == n_quad {
            1.0
        } else if k % 2 == 1 {
            4.0
        } else {
            2.0
        };
        sum += w * rt42.eval_cp_eff(&MaterialState::at_temp_k(t), &[]);
    }
    let dh_simpson = sum * dh_step / 3.0;
    let dh_exact = cp_s * (t_hi - t_lo) + pcm.latent_heat; // 2000*10 + 165000 = 185000 J/kg
    let dh_analytic = pcm.enthalpy_diff(t_hi, t_lo, cp_s);
    assert!(
        (dh_simpson - dh_exact).abs() < 1e-1,
        "Paraffin PCM Simpson enthalpy integral = {dh_simpson} J/kg vs exact {dh_exact} J/kg"
    );
    assert!(
        (dh_analytic - dh_exact).abs() < 1e-9,
        "Paraffin PCM analytic enthalpy_diff = {dh_analytic} J/kg vs exact {dh_exact} J/kg"
    );
    assert!((pcm.liquid_fraction(pcm.t_melt) - 0.5).abs() < 1e-12);

    // 5. PCHIP monotonicity (zero overshoot on step) + Akima & PCHIP 1D/2D/3D analytical gradients vs centered FD (< 1e-6).
    let step_tbl = TableAsset::new_1d(
        "mono_step",
        "x",
        "-",
        vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        "-",
        TableInterp::MonotonicCubic,
        TableExtrap::Clamp,
    )
    .unwrap();
    let mut prev = -1.0;
    for k in 0..=200 {
        let x = 5.0 * (k as f64) / 200.0;
        let v = step_tbl.eval_1d(x).unwrap();
        assert!(v >= -1e-12 && v <= 1.0 + 1e-12, "PCHIP overshoot at x={x}: {v}");
        assert!(v >= prev - 1e-12, "PCHIP monotonicity violation at x={x}: {v} < {prev}");
        prev = v;
    }

    let xs = vec![0.0, 1.0, 2.0, 3.0, 4.0];
    let ys = vec![-2.0, -1.0, 0.0, 1.0, 2.0];
    let zs = vec![0.0, 1.5, 3.0, 4.5];
    let f1 = |x: f64| 0.15 * x.powi(3) - 0.4 * x.powi(2) + 1.2 * x + 2.0;
    let f2 = |x: f64, y: f64| x * x + 1.5 * x * y - 0.5 * y * y + 3.0;
    let f3 = |x: f64, y: f64, z: f64| 1.0 + 2.0 * x - 0.8 * y + 1.5 * z + 0.4 * x * y * z;
    let vals1: Vec<f64> = xs.iter().map(|&x| f1(x)).collect();
    let mut vals2 = Vec::with_capacity(xs.len() * ys.len());
    for &x in &xs {
        for &y in &ys {
            vals2.push(f2(x, y));
        }
    }
    let mut vals3 = Vec::with_capacity(xs.len() * ys.len() * zs.len());
    for &x in &xs {
        for &y in &ys {
            for &z in &zs {
                vals3.push(f3(x, y, z));
            }
        }
    }

    let h_fd = 1e-6;
    for interp in [TableInterp::Akima, TableInterp::MonotonicCubic] {
        // 1D
        let t1 = TableAsset::new_1d("t1", "x", "-", xs.clone(), vals1.clone(), "-", interp, TableExtrap::Clamp).unwrap();
        let q1 = [1.73];
        let g1 = t1.grad(&q1).unwrap();
        let fd1 = (t1.eval(&[q1[0] + h_fd]).unwrap() - t1.eval(&[q1[0] - h_fd]).unwrap()) / (2.0 * h_fd);
        assert!((g1[0] - fd1).abs() < 1e-6, "1D {interp:?} grad {} vs FD {fd1}", g1[0]);

        // 2D
        let t2 = TableAsset::new_2d(
            "t2",
            TableAxis { name: "x".into(), unit: "".into(), coords: xs.clone() },
            TableAxis { name: "y".into(), unit: "".into(), coords: ys.clone() },
            vals2.clone(),
            "",
            interp,
            TableExtrap::Clamp,
        )
        .unwrap();
        let q2 = [1.62, 0.37];
        let g2 = t2.grad(&q2).unwrap();
        for d in 0..2 {
            let (mut qp, mut qm) = (q2, q2);
            qp[d] += h_fd;
            qm[d] -= h_fd;
            let fd = (t2.eval(&qp).unwrap() - t2.eval(&qm).unwrap()) / (2.0 * h_fd);
            assert!((g2[d] - fd).abs() < 1e-6, "2D {interp:?} grad[{d}] {} vs FD {fd}", g2[d]);
        }

        // 3D
        let t3 = TableAsset::new_3d(
            "t3",
            TableAxis { name: "x".into(), unit: "".into(), coords: xs.clone() },
            TableAxis { name: "y".into(), unit: "".into(), coords: ys.clone() },
            TableAxis { name: "z".into(), unit: "".into(), coords: zs.clone() },
            vals3.clone(),
            "",
            interp,
            TableExtrap::Clamp,
        )
        .unwrap();
        let q3 = [1.45, -0.35, 2.2];
        let g3 = t3.grad(&q3).unwrap();
        for d in 0..3 {
            let (mut qp, mut qm) = (q3, q3);
            qp[d] += h_fd;
            qm[d] -= h_fd;
            let fd = (t3.eval(&qp).unwrap() - t3.eval(&qm).unwrap()) / (2.0 * h_fd);
            assert!((g3[d] - fd).abs() < 1e-6, "3D {interp:?} grad[{d}] {} vs FD {fd}", g3[d]);
        }
    }

    // 6. `TableAsset::from_doe_cases` 2D LUT construction from unordered DOE samples with floating-point jitter.
    let speeds = [1000.0, 2000.0, 3000.0, 4000.0];
    let torques = [20.0, 60.0, 100.0];
    let eff_fn = |s: f64, tq: f64| 0.82 + 0.12 * (1.0 - ((s - 2500.0) / 2500.0).powi(2)) - 0.03 * ((tq - 60.0) / 60.0).powi(2);
    let mut samples = Vec::new();
    for &s in speeds.iter().rev() {
        for &tq in torques.iter().rev() {
            samples.push((vec![s + 1e-12, tq - 1e-12], eff_fn(s, tq)));
        }
    }
    let doe_lut = TableAsset::from_doe_cases(
        "motor_eff_doe",
        &["speed", "torque"],
        &["rpm", "N·m"],
        "-",
        &samples,
        TableInterp::Akima,
    )
    .expect("from_doe_cases 2D LUT");
    assert_eq!(doe_lut.axes[0].coords.len(), 4);
    assert_eq!(doe_lut.axes[1].coords.len(), 3);
    // Exact reproduction at DOE grid nodes and high accuracy at quadratic interior (Akima reproduces quadratic exactly).
    let v_node = doe_lut.eval_2d(2000.0, 60.0).unwrap();
    assert!((v_node - eff_fn(2000.0, 60.0)).abs() < 1e-12, "DOE node mismatch: {v_node}");
    let v_int = doe_lut.eval_2d(2500.0, 80.0).unwrap();
    assert!(
        (v_int - eff_fn(2500.0, 80.0)).abs() < 1e-3,
        "DOE interior mismatch: {v_int} vs {}",
        eff_fn(2500.0, 80.0)
    );
}

#[test]
fn expr_table_and_mat_eval() {
    let mut p = Project::default();
    p.cases.params.push(CaseParam {
        name: "x".into(),
        unit: "rpm".into(),
        description: "Motor speed".into(),
        values: vec![2000.0],
    });
    p.cases.params.push(CaseParam {
        name: "y".into(),
        unit: "N·m".into(),
        description: "Shaft torque".into(),
        values: vec![50.0],
    });

    // Bilinear-exact 2D efficiency map: eff(x, y) = 0.80 + 5e-5*x - 2e-4*y (dimensionless).
    let xs = vec![1000.0, 2000.0, 3000.0];
    let ys = vec![0.0, 50.0, 100.0];
    let mut vals = Vec::new();
    for &xv in &xs {
        for &yv in &ys {
            vals.push(0.80 + 5e-5 * xv - 2e-4 * yv);
        }
    }
    p.tables.push(
        TableAsset::new_2d(
            "eff_map",
            TableAxis { name: "speed".into(), unit: "rpm".into(), coords: xs },
            TableAxis { name: "torque".into(), unit: "N·m".into(), coords: ys },
            vals,
            "-",
            TableInterp::Linear,
            TableExtrap::Clamp,
        )
        .unwrap(),
    );
    // Unit-bearing 1D thermal conductivity table.
    p.tables.push(
        TableAsset::new_1d(
            "k_plate",
            "T",
            "K",
            vec![300.0, 400.0],
            vec![180.0, 160.0],
            "W/(m·K)",
            TableInterp::Linear,
            TableExtrap::Clamp,
        )
        .unwrap(),
    );

    // 1. `table("eff_map", x, y)` evaluates to 0.80 + 0.10 - 0.01 = 0.89 with dimensionless check passing.
    let eff = p.eval_attr_with_assets("table(\"eff_map\", x, y)", 0, "-").expect("eval table(eff_map, x, y)");
    let eff_exact = 0.80 + 5e-5 * 2000.0 - 2e-4 * 50.0;
    assert!((eff - eff_exact).abs() < 1e-12, "table(eff_map, x, y) = {eff} vs {eff_exact}");
    let ck_eff = p.check_attr_with_assets("table(\"eff_map\", x, y)", 0, "-");
    assert_eq!(ck_eff[0].verdict, Verdict::Ok, "expected Verdict::Ok for dimensionless eff_map: {:?}", ck_eff[0]);

    // 2. `mat("steel_s355", "E", 300)` matches Steel S355 Young's modulus at 300 K with Pressure dimension.
    let steel = find_builtin_material("steel_s355").expect("steel_s355 preset");
    let e_ref = steel.eval_prop("E", &MaterialState::at_temp_k(300.0), &[]).unwrap();
    let e_expr = p.eval_attr_with_assets("mat(\"steel_s355\", \"E\", 300)", 0, "Pa").expect("eval mat(steel_s355, E, 300)");
    assert!((e_expr - e_ref).abs() < 1e-3, "mat(steel_s355, E, 300) = {e_expr} vs {e_ref}");
    assert!(e_expr > 205e9 && e_expr <= 210e9, "S355 E(300 K) out of the retention-curve range: {e_expr}");
    // Lie (1992) closed form at theta = 26.85 C: E/E20 = 0.996384 / 0.997505 = 0.998877 -> 209.764 GPa
    // (the preset interpolates the sampled curve, so allow 0.1 %).
    assert!((e_expr / 209.764e9 - 1.0).abs() < 1e-3, "E(300 K) = {e_expr} vs Lie closed form 209.764e9");
    // Table knots reproduce the equations exactly: theta = 400 C -> 0.804300 E20 = 168.903 GPa and
    // theta = 700 C -> 690 (0.3) / 646.5 = 0.320186 / 0.997505 -> 67.407 GPa; yield 249.337 / 79.111 MPa.
    let e_400 = steel.eval_prop("E", &MaterialState::at_temp_k(673.15), &[]).unwrap();
    let e_700 = steel.eval_prop("E", &MaterialState::at_temp_k(973.15), &[]).unwrap();
    assert!((e_400 / 168.9031e9 - 1.0).abs() < 1e-6, "E(400 C) = {e_400}");
    assert!((e_700 / 67.40719e9 - 1.0).abs() < 1e-6, "E(700 C) = {e_700}");
    let sy_400 = steel.eval_prop("yield_stress", &MaterialState::at_temp_k(673.15), &[]).unwrap();
    let sy_700 = steel.eval_prop("yield_stress", &MaterialState::at_temp_k(973.15), &[]).unwrap();
    assert!((sy_400 / 249.3368e6 - 1.0).abs() < 1e-6, "sy(400 C) = {sy_400}");
    assert!((sy_700 / 79.11054e6 - 1.0).abs() < 1e-6, "sy(700 C) = {sy_700}");

    let ck_e_ok = p.check_attr_with_assets("mat(\"steel_s355\", \"E\", 300)", 0, "Pa");
    assert_eq!(ck_e_ok[0].verdict, Verdict::Ok, "mat(E) vs Pa must be Ok: {:?}", ck_e_ok[0]);

    // Unit-annotated product: Pa * m^2 -> N (strict dimensional consistency & conversion).
    let force_n = p
        .eval_attr_with_assets("mat(\"steel_s355\", \"E\", 300) * 1[m^2]", 0, "N")
        .expect("Pa * m^2 -> N");
    assert!((force_n - e_ref).abs() < 1e-3, "E * 1[m^2] = {force_n} N vs {e_ref} N");

    // 4-argument optical lookup `mat("nbk7", "n", 293.15, 587.5618)` -> 1.51680.
    let n_nbk7 = p
        .eval_attr_with_assets("mat(\"nbk7\", \"n\", 293.15, 587.5618)", 0, "-")
        .expect("eval mat(nbk7, n, T, lambda)");
    assert!((n_nbk7 - 1.51680).abs() < 1e-5, "expr N-BK7 n_d = {n_nbk7}");

    // 3. Dimensional checking catches mismatches for both `mat(...)` and `table(...)`.
    let ck_mat_bad = p.check_attr_with_assets("mat(\"steel_s355\", \"E\", 300)", 0, "m");
    assert_eq!(ck_mat_bad[0].verdict, Verdict::Mismatch, "Pressure vs Length must report Mismatch");

    // Strict (unit-annotated) mismatch must fail evaluation cleanly.
    assert!(
        p.eval_attr_with_assets("mat(\"steel_s355\", \"E\", 300) * 1[m]", 0, "m").is_err(),
        "strict unit mismatch (Pa*m vs m) must return Err"
    );

    let ck_tbl_ok = p.check_attr_with_assets("table(\"k_plate\", 350)", 0, "W/(m·K)");
    assert_eq!(ck_tbl_ok[0].verdict, Verdict::Ok, "k_plate vs W/(m·K) must be Ok");
    assert!((ck_tbl_ok[0].value.unwrap() - 170.0).abs() < 1e-12);

    let ck_tbl_bad = p.check_attr_with_assets("table(\"k_plate\", 350)", 0, "kg");
    assert_eq!(ck_tbl_bad[0].verdict, Verdict::Mismatch, "W/(m·K) vs kg must report Mismatch");
    assert!(
        p.eval_attr_with_assets("table(\"k_plate\", 350) + 1[kg]", 0, "kg").is_err(),
        "adding W/(m·K) to kg in strict mode must return Err"
    );
}
