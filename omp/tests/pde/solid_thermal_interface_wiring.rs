//! The `thermal` interface of all five solid analysis components (`solid_elastic_2d`, `solid_crack_2d`,
//! `solid_cohesive_2d`, `solid_rve`, and `solid_drape`) wired to a Fixed Temperature at 300 K and 600 K
//! (example `solid_thermal_interface_wiring_cases`, reference temperature T_ref = 293.15 K).
//!
//! Closed-form thermo-mechanical checks verified across 300 K vs 600 K (ΔT_step = 300 K):
//! * `Plate` (`solid_elastic_2d`, plane stress, w = 0.1 m, α = 12e-6 /K): uniform heating adds free thermal
//!   expansion Δu_x(w) = α ΔT w = 0.36 mm while keeping elastic stress / Heywood K_t invariant.
//! * `Cracked panel` (`solid_crack_2d`, plane strain, h = 0.3 m, ν = 0.33, α = 12e-6 /K): top-edge expansion
//!   increases by exact (1 + ν) α ΔT h = 1.4364 mm while Tada K_I stays invariant within 0.5 %.
//! * `DCB specimen` (`solid_cohesive_2d`, β_E = β_G = 5e-4 /K): arm stiffness and toughness soften by
//!   s(T) = 1 − β (T − T_ref), raising initial compliance by s(300)/s(600) and lowering peak load by
//!   s(600)/s(300), while matching temperature-adjusted corrected beam theory within 2 %.
//! * `RVE` (`solid_rve`, Levin's theorem): effective CTE α1 matches the exact 3D Levin identity in terms of
//!   (E1, ν12, ν13) to machine precision and lies within 3 % of the 3D Hill (1964) / Rosen–Hashin (1970)
//!   composite-cylinder-assemblage (CCA) solution (accounting for the Poisson mismatch ν_m = 0.35 vs ν_f = 0.22);
//!   macroscopic thermal strain ε_th and clamped thermal stress σ_th scale linearly with (T − T_ref)
//!   (compressive on heating); E1 and k11 remain within rule-of-mixtures tolerances.
//! * `Dome ply` (`solid_drape`, CLT thermal resultants): N_Tx and ε_Tx scale linearly with (T − T_ref);
//!   flat cross-ply satisfies ε_Tx = N_Tx / (A11 + A12) exactly; draped shear induces non-zero N_Txy;
//!   fishnet shear stays within 0.1 deg of the Chebyshev net.

use omp::run::{CaseResult, run_case};
use std::sync::atomic::AtomicBool;

const COMPS: [&str; 5] = ["Plate", "Cracked panel", "DCB specimen", "RVE", "Dome ply"];
const T_REF: f64 = 293.15;
const T_COLD: f64 = 300.0;
const T_HOT: f64 = 600.0;

fn solve(case: usize) -> CaseResult {
    let d = omp::demos::demos().into_iter().find(|d| d.id == "solid_thermal_interface_wiring_cases").expect("example");
    let r = run_case(&(d.build)(), case, &AtomicBool::new(false), &mut |_| {});
    assert!(r.error.is_none(), "case {case}: {:?}\n{}", r.error, r.log.join("\n"));
    r
}

fn metric(r: &CaseResult, comp: &str, name: &str) -> f64 {
    r.metrics.iter().find(|x| x.0 == comp && x.1 == name).unwrap_or_else(|| panic!("metric {comp} / {name}")).2
}

#[test]
fn solid_thermal_interface_wiring() {
    let (cold, hot) = (solve(0), solve(1));
    for c in COMPS {
        assert!(cold.metrics.iter().any(|m| m.0 == c), "component {c} produced no metrics");
        assert!(
            (metric(&cold, c, "operating temperature") - T_COLD).abs() < 1e-9,
            "{c}: cold operating temperature mismatch"
        );
        assert!(
            (metric(&hot, c, "operating temperature") - T_HOT).abs() < 1e-9,
            "{c}: hot operating temperature mismatch"
        );
    }

    let dt_ratio = (T_HOT - T_REF) / (T_COLD - T_REF);
    let dt_step = T_HOT - T_COLD;

    // 1. solid_elastic_2d: free thermal expansion Δu_x(w) = α ΔT w, invariant K_t
    let du_plate = metric(&hot, "Plate", "outer-edge mean u_x") - metric(&cold, "Plate", "outer-edge mean u_x");
    let du_plate_exact = 12.0e-6 * dt_step * 0.1;
    assert!(
        (du_plate - du_plate_exact).abs() < 1e-5 * du_plate_exact,
        "Plate Δu_x = {du_plate:.6e} m vs α ΔT w = {du_plate_exact:.6e} m"
    );
    assert!(
        (metric(&hot, "Plate", "K_t (global)") - metric(&cold, "Plate", "K_t (global)")).abs() < 1e-9,
        "Plate K_t must stay invariant under uniform free thermal expansion"
    );

    // 2. solid_crack_2d: plane-strain thermal expansion Δu_y(h) = (1 + ν) α ΔT h, invariant K_I
    let du_crack =
        metric(&hot, "Cracked panel", "top-edge mean u_y") - metric(&cold, "Cracked panel", "top-edge mean u_y");
    let du_crack_exact = (1.0 + 0.33) * 12.0e-6 * dt_step * 0.3;
    assert!(
        (du_crack - du_crack_exact).abs() < 1e-5 * du_crack_exact,
        "Cracked panel Δu_y = {du_crack:.6e} m vs (1+ν) α ΔT h = {du_crack_exact:.6e} m"
    );
    assert!(
        (metric(&hot, "Cracked panel", "K_I (interaction integral)")
            - metric(&cold, "Cracked panel", "K_I (interaction integral)"))
        .abs()
            < 1e-6 * metric(&cold, "Cracked panel", "K_I (interaction integral)").abs(),
        "Cracked panel K_I must stay invariant under uniform free thermal expansion"
    );

    // 3. solid_cohesive_2d: thermal softening of arm stiffness & toughness scales compliance and peak load
    let s_cold = 1.0 - 5.0e-4 * (T_COLD - T_REF);
    let s_hot = 1.0 - 5.0e-4 * (T_HOT - T_REF);
    let c_ratio =
        metric(&hot, "DCB specimen", "initial compliance") / metric(&cold, "DCB specimen", "initial compliance");
    assert!(
        (c_ratio - s_cold / s_hot).abs() < 1e-3,
        "DCB compliance ratio hot/cold = {c_ratio:.6} vs s_cold/s_hot = {:.6}",
        s_cold / s_hot
    );
    let p_ratio = metric(&hot, "DCB specimen", "peak load") / metric(&cold, "DCB specimen", "peak load");
    assert!(
        (p_ratio - s_hot / s_cold).abs() < 2e-2,
        "DCB peak load ratio hot/cold = {p_ratio:.6} vs s_hot/s_cold = {:.6}",
        s_hot / s_cold
    );

    // 4. solid_rve: Levin's exact 3D effective CTE identity, 3D Hill/Rosen-Hashin CCA reference,
    //    and linear scaling of thermal strain and clamped thermal stress with (T - T_ref)
    let vf = metric(&cold, "RVE", "volume fraction (voxels)");
    let (em, num_, am) = (3.5e9_f64, 0.35_f64, 60.0e-6_f64);
    let (ef, nuf, af) = (72.0e9_f64, 0.22_f64, 5.0e-6_f64);
    let km = em / (3.0 * (1.0 - 2.0 * num_));
    let kf = ef / (3.0 * (1.0 - 2.0 * nuf));
    let gm = em / (2.0 * (1.0 + num_));
    let gf = ef / (2.0 * (1.0 + nuf));
    let (kmp, kfp) = (km + gm / 3.0, kf + gf / 3.0);
    // Exact 3D Hill (1964) / Rosen-Hashin (1970) CCA longitudinal modulus & Poisson ratio (includes ν_m != ν_f)
    let denom_h = vf / kmp + (1.0 - vf) / kfp + 1.0 / gm;
    let e1_cca = vf * ef + (1.0 - vf) * em + 4.0 * vf * (1.0 - vf) * (nuf - num_).powi(2) / denom_h;
    let nu12_cca = vf * nuf + (1.0 - vf) * num_ + vf * (1.0 - vf) * (nuf - num_) * (1.0 / kmp - 1.0 / kfp) / denom_h;
    let levin_a1 = |e1: f64, nu12: f64, nu13: f64| {
        am + (af - am) / (1.0 / (3.0 * kf) - 1.0 / (3.0 * km)) * ((1.0 - nu12 - nu13) / e1 - 1.0 / (3.0 * km))
    };
    let alpha1_cca = levin_a1(e1_cca, nu12_cca, nu12_cca);
    let alpha1_rve = metric(&cold, "RVE", "effective CTE α1");
    let alpha1_id = levin_a1(metric(&cold, "RVE", "E1"), metric(&cold, "RVE", "ν12"), metric(&cold, "RVE", "ν13"));
    assert!(
        (alpha1_rve - alpha1_id).abs() < 1e-10 * alpha1_id.abs(),
        "RVE α1 = {alpha1_rve:.6e} /K vs exact Levin identity {alpha1_id:.6e} /K"
    );
    assert!(
        (alpha1_rve - alpha1_cca).abs() < 0.03 * alpha1_cca,
        "RVE α1 = {alpha1_rve:.4e} /K vs 3D Hill/Rosen-Hashin CCA {alpha1_cca:.4e} /K"
    );
    let eps1_c = metric(&cold, "RVE", "thermal strain ε_th1");
    let eps1_h = metric(&hot, "RVE", "thermal strain ε_th1");
    assert!(eps1_h > eps1_c && eps1_c > 0.0, "RVE thermal strain must grow with temperature ({eps1_c} -> {eps1_h})");
    assert!((eps1_h / eps1_c - dt_ratio).abs() < 1e-10, "RVE ε_th1 ratio {} vs {dt_ratio}", eps1_h / eps1_c);
    let sig1_c = metric(&cold, "RVE", "clamped thermal stress σ_th1");
    let sig1_h = metric(&hot, "RVE", "clamped thermal stress σ_th1");
    assert!(
        sig1_h < sig1_c && sig1_c < 0.0,
        "RVE clamped thermal stress must be compressive on heating ({sig1_c} -> {sig1_h} Pa)"
    );
    assert!((sig1_h / sig1_c - dt_ratio).abs() < 1e-10, "RVE σ_th1 ratio {} vs {dt_ratio}", sig1_h / sig1_c);

    // 5. solid_drape: CLT thermal resultants N_Tx, shear-induced N_Txy, and exact flat cross-ply strain
    let ntx_c = metric(&cold, "Dome ply", "N_Tx flat");
    let ntx_h = metric(&hot, "Dome ply", "N_Tx flat");
    assert!(
        ntx_h.abs() > ntx_c.abs() && ntx_c.abs() > 0.0,
        "Dome ply N_Tx flat must scale with ΔT ({ntx_c} -> {ntx_h} N/m)"
    );
    assert!((ntx_h / ntx_c - dt_ratio).abs() < 1e-10, "Dome ply N_Tx ratio {} vs {dt_ratio}", ntx_h / ntx_c);
    let eps_flat_h = metric(&hot, "Dome ply", "thermal strain ε_Tx flat");
    let a11_flat = metric(&hot, "Dome ply", "A11 flat");
    let a12_flat = metric(&hot, "Dome ply", "A12 flat");
    let eps_flat_exact = ntx_h / (a11_flat + a12_flat);
    assert!(
        (eps_flat_h - eps_flat_exact).abs() < 1e-10 * eps_flat_exact.abs(),
        "Dome ply flat ε_Tx = {eps_flat_h:.6e} vs N_Tx/(A11+A12) = {eps_flat_exact:.6e}"
    );
    let ntxy_h = metric(&hot, "Dome ply", "N_Txy draped (most sheared)");
    assert!(
        ntxy_h.abs() > 1.0e3,
        "sheared draped laminate at 600 K must develop non-zero thermal shear N_Txy, got {ntxy_h} N/m"
    );

    // Mechanical benchmarks remain satisfied at both temperatures
    for (label, r) in [("300 K", &cold), ("600 K", &hot)] {
        let kt_dev = metric(r, "Plate", "K_t deviation from Heywood (global)");
        assert!(kt_dev.abs() < 0.06, "{label}: K_t deviates {kt_dev} from Heywood");
        let k_dev = metric(r, "Cracked panel", "K_I deviation from Tada");
        assert!(k_dev.abs() < 5e-3, "{label}: K_I deviates {k_dev} from Tada");
        let (c, c_bt) =
            (metric(r, "DCB specimen", "initial compliance"), metric(r, "DCB specimen", "beam-theory compliance"));
        assert!((c / c_bt - 1.0).abs() < 0.02, "{label}: DCB compliance {c} vs beam theory {c_bt} m/N");
        let e1_dev = metric(r, "RVE", "E1 deviation from the rule of mixtures");
        assert!(e1_dev.abs() < 3e-3, "{label}: E1 deviates {e1_dev} from the rule of mixtures");
        let (k11, k11_rm) = (metric(r, "RVE", "k11"), metric(r, "RVE", "k11 rule of mixtures"));
        assert!((k11 / k11_rm - 1.0).abs() < 1e-9, "{label}: k11 {k11} vs rule of mixtures {k11_rm}");
        let shear = metric(r, "Dome ply", "max |γ − γ_Chebyshev| (K u v ≤ 1.2)");
        assert!(shear < 0.1, "{label}: shear deviates {shear} deg from the Chebyshev net");
    }
}
