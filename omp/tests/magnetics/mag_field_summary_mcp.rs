//! Structured magnetics field summary (`omp::mag::link::summarize_case_result`, powering MCP
//! `get_mag_field_summary`) validated against analytic benchmarks across 3D FE and 0D reluctance:
//!
//! 1. **3D Helmholtz coil pair (`mag_helmholtz_3d`)**: two coaxial circular coils of radius
//!    $R = 0.08\text{ m}$ carrying $N = 100$ turns at $I = 2.0\text{ A}$ ($200\text{ A·turns}$ each)
//!    at $z = \pm R/2 = \pm 0.04\text{ m}$. By Biot–Savart on the symmetry axis, the midpoint field is
//!    $$B_z(0) = \left(\frac{4}{5}\right)^{3/2} \frac{\mu_0 N I}{R} = 2.24794\text{ mT}$$
//!    with $\partial^2 B_z/\partial z^2 = 0$ at $z = 0$ keeping $B_z(0, 0, 20\text{ mm})$ within 0.5%
//!    of $B_z(0)$. Verifies `summarize_case_result` reports `peak_b_t > 0`, a `"3D"` domain with
//!    non-empty per-region stats (`regions[]`), and spatial probe `CenterProbe` matching $B_z(0)$
//!    within 1% (tet4 reduced scalar potential $\phi_r$ + analytic Biot–Savart source).
//!
//! 2. **0D saturable M19 C-core (`mag_c_core_reluctance`)**: 24 V step driving a 200-turn winding
//!    ($R = 2\ \Omega$, $L_{\text{end}} = 1\text{ mH}$) on a Silicon steel M19 core
//!    ($l_c = 0.24\text{ m}$, $A_c = 4\times 10^{-4}\text{ m}^2$, $k_{\text{stack}} = 0.95$) in series
//!    with a $g = 1\text{ mm}$ air gap ($A_g = 4\times 10^{-4}\text{ m}^2$). Steady current is
//!    $I = V/R = 12\text{ A}$ ($\mathcal{F} = N I = 2400\text{ A·turns}$, $P_{\text{cu}} = 288\text{ W}$).
//!    Solving Ampere's law $H_{\text{M19}}(B_c) l_c + (B_c k_{\text{stack}} A_c / (\mu_0 A_g)) g = N I$
//!    yields $B_c \approx 1.74474\text{ T}$, $\Phi = B_c k_{\text{stack}} A_c \approx 6.6300\times 10^{-4}\text{ Wb}$,
//!    air-gap $B_g = B_c k_{\text{stack}} \approx 1.6575\text{ T}$, gap energy
//!    $W_g = \frac{1}{2} \frac{g}{\mu_0 A_g} \Phi^2 \approx 0.4372\text{ J}$, and non-zero winding
//!    flux linkage $\Psi = N \Phi + L_{\text{end}} I \approx 0.1446\text{ Wb}$.

use crate::common::*;
use omp::mag::MU0;
use omp::mag::link::summarize_case_result;
use omp::mag::materials::BhCurve;

fn solve_c_core_b_ref(bh: &BhCurve, l_c: f64, a_c: f64, k_stack: f64, g: f64, a_g: f64, mmf: f64) -> f64 {
    let f = |b: f64| bh.h_of_b(b) * l_c + (b * k_stack * a_c / (MU0 * a_g)) * g - mmf;
    let (mut lo, mut hi) = (0.0_f64, 5.0_f64);
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if f(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[test]
fn mag_field_summary_helmholtz_3d() {
    let p = demo_id("mag_helmholtz_3d");
    let res = run(&p, 0);

    let summary = summarize_case_result(&res, None, None).expect("Helmholtz 3D summary");
    assert!(
        summary.peak_b_t > 0.0,
        "expected peak_b_t > 0, got {}",
        summary.peak_b_t
    );
    assert!(
        summary.total_stored_energy_j > 0.0,
        "expected positive stored energy, got {}",
        summary.total_stored_energy_j
    );

    // 3D domain with non-empty per-region statistics
    let dom = summary
        .domains
        .iter()
        .find(|d| d.kind == "3D")
        .expect("3D domain in Helmholtz summary");
    assert_eq!(dom.comp, "HelmholtzAir");
    assert!(!dom.regions.is_empty(), "expected non-empty 3D regions[]");
    let air = dom
        .regions
        .iter()
        .find(|r| r.region == "air")
        .expect("air region stats");
    assert!(air.elem_count > 0 && air.volume_m3 > 0.0);
    assert!(air.peak_b_t > 0.0 && air.mean_b_t > 0.0);

    // Analytic Helmholtz midpoint field: B_0 = (4/5)^(3/2) * mu_0 * N * I / R
    let (n_turns, current, radius) = (100.0_f64, 2.0_f64, 0.08_f64);
    let b0_exact = 0.8_f64.powf(1.5) * MU0 * n_turns * current / radius;

    let center = summary
        .probes
        .iter()
        .find(|pr| pr.comp == "CenterProbe")
        .expect("CenterProbe in summary.probes");
    let bz_center = center.b_t[2];
    assert!(
        rel(bz_center, b0_exact) < 0.01,
        "Helmholtz CenterProbe Bz={bz_center:.6e} T vs analytic {b0_exact:.6e} T (rel={:.4})",
        rel(bz_center, b0_exact)
    );

    // Helmholtz uniformity at z = 20 mm (d^2 Bz / dz^2 = 0 at origin)
    let off = summary
        .probes
        .iter()
        .find(|pr| pr.comp == "AxialProbe20mm")
        .expect("AxialProbe20mm in summary.probes");
    assert!(
        rel(off.b_t[2], b0_exact) < 0.005,
        "Helmholtz AxialProbe20mm Bz={:.6e} T vs B0={b0_exact:.6e} T",
        off.b_t[2]
    );

    // Domain filter selects the 3D domain cleanly
    let filtered = summarize_case_result(&res, Some("HelmholtzAir"), None)
        .expect("filtered HelmholtzAir summary");
    assert_eq!(filtered.domains.len(), 1);
    assert_eq!(filtered.domains[0].comp, "HelmholtzAir");
}

#[test]
fn mag_field_summary_c_core_reluctance() {
    let p = demo_id("mag_c_core_reluctance");
    let res = run(&p, 0);

    let summary = summarize_case_result(&res, None, None).expect("C-core reluctance summary");

    let (l_c, a_c, k_stack, g, a_g) = (0.24_f64, 4e-4_f64, 0.95_f64, 1e-3_f64, 4e-4_f64);
    let (n_turns, v_sup, r_coil, l_end) = (200.0_f64, 24.0_f64, 2.0_f64, 1e-3_f64);
    let i_ss = v_sup / r_coil; // 12 A
    let mmf = n_turns * i_ss; // 2400 A·turns
    let bh = BhCurve::preset("Non-oriented electrical steel (M19-class)");
    let b_c_ref = solve_c_core_b_ref(&bh, l_c, a_c, k_stack, g, a_g, mmf);
    let phi_ref = b_c_ref * k_stack * a_c;
    let b_g_ref = b_c_ref * k_stack;
    let r_g = g / (MU0 * a_g);
    let w_g_ref = 0.5 * r_g * phi_ref * phi_ref;
    let p_cu_ref = i_ss * i_ss * r_coil; // 288 W

    // 0D reluctance domain present with peak flux density matching saturated M19 operating point (~1.745 T)
    let dom = summary
        .domains
        .iter()
        .find(|d| d.kind == "0D reluctance network")
        .expect("0D reluctance domain in C-core summary");
    assert!(
        rel(dom.peak_b_t, b_c_ref) < 0.005,
        "0D domain peak_b_t={:.5} T vs saturated M19 root {b_c_ref:.5} T",
        dom.peak_b_t
    );
    assert!(
        rel(summary.peak_b_t, b_c_ref) < 0.005,
        "case peak_b_t={:.5} T vs saturated M19 root {b_c_ref:.5} T",
        summary.peak_b_t
    );
    assert!(
        rel(dom.copper_loss_w, p_cu_ref) < 0.005,
        "copper loss={:.3} W vs V^2/R={p_cu_ref:.3} W",
        dom.copper_loss_w
    );

    // Core branch B matches exact saturated operating point (~1.745 T)
    let core_br = dom
        .branches
        .iter()
        .find(|br| br.comp == "Core" && br.kind == "mag_core")
        .expect("Core branch in 0D reluctance summary");
    assert!(
        rel(core_br.b_t, b_c_ref) < 0.005,
        "Core branch b_t={:.5} T vs {b_c_ref:.5} T",
        core_br.b_t
    );

    // AirGap branch B and stored energy match reluctance theory
    let gap_br = dom
        .branches
        .iter()
        .find(|br| br.comp == "AirGap" && br.kind == "mag_reluctance")
        .expect("AirGap branch in 0D reluctance summary");
    assert!(
        rel(gap_br.b_t, b_g_ref) < 0.005,
        "AirGap branch b_t={:.5} T vs {b_g_ref:.5} T",
        gap_br.b_t
    );
    assert!(
        rel(gap_br.energy_j, w_g_ref) < 0.01,
        "AirGap branch energy={:.5} J vs 0.5*R_g*Phi^2={w_g_ref:.5} J",
        gap_br.energy_j
    );

    // Winding branch carries non-zero magnetic flux matching Phi (so flux linkage Psi = N*Phi + L_end*I > 0)
    let winding_br = dom
        .branches
        .iter()
        .find(|br| br.comp == "Winding" && br.kind == "mag_mmf")
        .expect("Winding branch in 0D reluctance summary");
    assert!(
        rel(winding_br.flux_wb.abs(), phi_ref) < 0.005,
        "Winding branch flux={:.6e} Wb vs {phi_ref:.6e} Wb",
        winding_br.flux_wb
    );
    let psi_winding = n_turns * winding_br.flux_wb.abs() + l_end * i_ss;
    assert!(psi_winding > 0.1, "expected non-zero winding flux linkage, got {psi_winding} Wb");
    if let Some(w_sum) = summary.windings.iter().find(|w| w.comp == "Winding") {
        assert!(
            w_sum.flux_linkage_wb.abs() > 0.0,
            "expected non-zero winding summary flux linkage, got {}",
            w_sum.flux_linkage_wb
        );
    }
}
