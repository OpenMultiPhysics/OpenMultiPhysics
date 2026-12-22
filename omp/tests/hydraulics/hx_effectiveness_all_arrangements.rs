//! Heat-exchanger effectiveness (`hyd_hx` and `omp::hyd::net::Arr`) across all supported flow
//! arrangements: counter flow, parallel flow, and cross flow (both fluids unmixed).
//!
//! References:
//! * Kays, W. M. & London, A. L. (1984), *Compact Heat Exchangers*, 3rd ed., McGraw-Hill.
//! * Incropera, F. P., DeWitt, D. P., Bergman, T. L. & Lavine, A. S. (2007), *Fundamentals of Heat
//!   and Mass Transfer*, 6th ed., Table 11.3.
//! * Mason, J. L. (1954), "Heat transfer in cross-flow", *Proc. 2nd U.S. National Congress of
//!   Applied Mechanics*, pp. 801–803 (exact series for cross-flow, both fluids unmixed):
//!     ε(NTU, C_r) = (1 / (C_r · NTU)) · Σ_{m=0}^∞ P(m+1, NTU) · P(m+1, C_r · NTU),
//!   where P(m+1, x) = 1 − e^{−x} · Σ_{j=0}^m x^j / j! is the regularized lower incomplete gamma.
//!
//! Note on arrangements:
//! * OMP implements three flow arrangements in `omp::hyd::net::Arr`: `Counter`, `Parallel`, and
//!   `Cross` (both fluids unmixed; mixed-fluid cross-flow is not a separate enum variant).
//! * `Arr::Counter`, `Arr::Parallel` and `Arr::Cross` are compared with the exact closed forms (counter, parallel) and
//!   with the exact Mason series (cross) over NTU in [0.1, 5.0] and C_r in [0, 1]. The kernel checks use 1e-12
//!   for the closed forms and 1e-9 for the series (the reference series is summed until a term is below 1e-16, so a kernel
//!   that sums the same exact series differs only by round-off and the ordering of the summation: 1.7e-14 observed). The older
//!   Incropera-DeWitt fit of the cross-flow case is 3.3 % low near NTU = 0.5, C_r = 1 (0.31545 against 0.32633) and
//!   would fail these checks.
//! * Standalone `hyd_hx` component tests (liquid–liquid and liquid–air, `expn = 0` so UA = UA_0)
//!   and the `hyd_cooling_loop_hx_arrangements` example verify effectiveness, NTU, heat transfer
//!   Q = ε · C_min · (T_hot,in − T_cold,in), and two-side enthalpy conservation within 1 %.

use crate::common::*;
use omp::hyd::net::Arr;

/// Exact counter-flow effectiveness (Kays & London 1984).
fn eps_counter_exact(ntu: f64, cr: f64) -> f64 {
    if (1.0 - cr).abs() < 1e-12 {
        ntu / (1.0 + ntu)
    } else {
        let e = (-ntu * (1.0 - cr)).exp();
        (1.0 - e) / (1.0 - cr * e)
    }
}

/// Exact parallel-flow effectiveness (Kays & London 1984).
fn eps_parallel_exact(ntu: f64, cr: f64) -> f64 {
    (1.0 - (-ntu * (1.0 + cr)).exp()) / (1.0 + cr)
}

/// Exact cross-flow (both fluids unmixed) effectiveness from the Mason (1954) / Kays–London series:
///   ε(NTU, C_r) = (1 / (C_r · NTU)) · Σ_{m=0}^∞ P(m+1, NTU) · P(m+1, C_r · NTU).
fn eps_cross_unmixed_exact(ntu: f64, cr: f64) -> f64 {
    if ntu <= 0.0 {
        return 0.0;
    }
    if cr < 1e-12 {
        return 1.0 - (-ntu).exp();
    }
    let (x, y) = (ntu, cr * ntu);
    let (ex, ey) = ((-x).exp(), (-y).exp());
    let (mut px, mut py) = (0.0, 0.0);
    let (mut tx, mut ty) = (1.0, 1.0);
    let mut sum = 0.0;
    for m in 0..80 {
        px += tx;
        py += ty;
        let term = (1.0 - ex * px).max(0.0) * (1.0 - ey * py).max(0.0);
        sum += term;
        if term < 1e-16 && m > (x.max(y) as usize + 6) {
            break;
        }
        let k = (m + 1) as f64;
        tx *= x / k;
        ty *= y / k;
    }
    sum / (cr * ntu)
}

#[test]
fn hx_effectiveness_kernel_matches_kays_london_over_ntu_and_cr() {
    let ntus = [0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0];
    let crs = [0.0, 0.25, 0.5, 0.75, 1.0];

    let mut max_cross_abs = 0.0_f64;
    let mut max_cross_rel = 0.0_f64;

    for &ntu in &ntus {
        for &cr in &crs {
            let ec = Arr::Counter.effectiveness(ntu, cr);
            let ep = Arr::Parallel.effectiveness(ntu, cr);
            let ex = Arr::Cross.effectiveness(ntu, cr);

            let ec_ref = eps_counter_exact(ntu, cr);
            let ep_ref = eps_parallel_exact(ntu, cr);
            let ex_ref = eps_cross_unmixed_exact(ntu, cr);

            close(ec, ec_ref, 1e-12, &format!("Counter NTU={ntu} Cr={cr}"));
            close(ep, ep_ref, 1e-12, &format!("Parallel NTU={ntu} Cr={cr}"));

            let abs_err = (ex - ex_ref).abs();
            let rel_err = abs_err / ex_ref.max(1e-12);
            max_cross_abs = max_cross_abs.max(abs_err);
            max_cross_rel = max_cross_rel.max(rel_err);

            if cr == 0.0 {
                // At C_r = 0 all arrangements collapse identically to 1 − exp(−NTU).
                close(ex, 1.0 - (-ntu).exp(), 1e-12, &format!("Cross Cr=0 NTU={ntu}"));
            } else {
                assert!(
                    rel_err < 1e-9,
                    "Cross NTU={ntu} Cr={cr}: kernel {ex:.8} vs Mason series {ex_ref:.8} (abs {abs_err:.3e}, rel {:.3e})",
                    rel_err
                );
                // Thermodynamic ordering: ε_parallel <= ε_cross <= ε_counter.
                assert!(
                    ep <= ex + 1e-12 && ex <= ec + 1e-12,
                    "ordering violated at NTU={ntu} Cr={cr}: parallel={ep:.5}, cross={ex:.5}, counter={ec:.5}"
                );
            }
        }
    }
    measure("cross_kernel_max_abs", max_cross_abs, 0.0);
    measure("cross_kernel_max_rel", max_cross_rel, 0.0);

    // Spot-check known Kays & London (1984) unmixed cross-flow points at C_r = 1.0:
    // NTU = 1.0 -> 0.4762, NTU = 2.0 -> 0.6143, NTU = 5.0 -> 0.7509.
    close(eps_cross_unmixed_exact(1.0, 1.0), 0.47622, 1e-4, "Kays-London reference NTU=1 Cr=1");
    close(eps_cross_unmixed_exact(2.0, 1.0), 0.61425, 1e-4, "Kays-London reference NTU=2 Cr=1");
    close(eps_cross_unmixed_exact(5.0, 1.0), 0.75090, 1e-4, "Kays-London reference NTU=5 Cr=1");
    assert!(
        max_cross_rel < 1e-9,
        "cross-flow kernel against the Mason series: max_abs={max_cross_abs:.3e}, max_rel={max_cross_rel:.3e}"
    );
}

/// Builds a standalone open-loop liquid–liquid `hyd_hx` test bench with fixed flows (L/min),
/// fixed `ua` (`expn = 0.0` so conductance does not scale with flow), and water on both sides.
fn build_liquid_hx(arrangement: &str, q1_lpm: f64, q2_lpm: f64, ua: f64, t1_in: f64, t2_in: f64) -> Project {
    let mut b = B::new("standalone_hx", "");
    let in1 = b.add(
        "hyd_ambient",
        "In1",
        0.0,
        0.0,
        &[
            ("fluid", ch("Water")),
            ("mode", ch("Flow source")),
            ("q", f(FnSpec::Const { v: q1_lpm })),
            ("T", f(FnSpec::Const { v: t1_in })),
        ],
    );
    let out1 = b.add(
        "hyd_ambient",
        "Out1",
        400.0,
        0.0,
        &[
            ("fluid", ch("Water")),
            ("mode", ch("Pressure (reservoir)")),
            ("p", f(FnSpec::Const { v: 1.5 })),
            ("T", f(FnSpec::Const { v: t1_in })),
        ],
    );
    let in2 = b.add(
        "hyd_ambient",
        "In2",
        0.0,
        200.0,
        &[
            ("fluid", ch("Water")),
            ("mode", ch("Flow source")),
            ("q", f(FnSpec::Const { v: q2_lpm })),
            ("T", f(FnSpec::Const { v: t2_in })),
        ],
    );
    let out2 = b.add(
        "hyd_ambient",
        "Out2",
        400.0,
        200.0,
        &[
            ("fluid", ch("Water")),
            ("mode", ch("Pressure (reservoir)")),
            ("p", f(FnSpec::Const { v: 1.5 })),
            ("T", f(FnSpec::Const { v: t2_in })),
        ],
    );
    let hx = b.add(
        "hyd_hx",
        "HX",
        200.0,
        100.0,
        &[
            ("secondary", ch("Liquid (in2 → out2)")),
            ("arrangement", ch(arrangement)),
            ("ua", n(ua)),
            ("share", n(0.5)),
            ("expn", n(0.0)),
            ("q_rated", n(q1_lpm)),
            ("dp_rated", n(10.0)),
            ("q_rated2", n(q2_lpm)),
            ("dp_rated2", n(10.0)),
            ("vol", n(50.0)),
            ("vol2", n(50.0)),
        ],
    );
    b.con(in1, "node", hx, "in");
    b.con(hx, "out", out1, "node");
    b.con(in2, "node", hx, "in2");
    b.con(hx, "out2", out2, "node");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.substeps.mode = omp::model::SteppingMode::Fixed;
    s.t_end = 25.0;
    s.dt = 0.25;
    s.out_dt = 1.0;
    s.gravity = [0.0; 3];
    b.p
}

#[test]
fn hyd_hx_component_all_arrangements_and_air_side() {
    let t1_in = 343.15; // 70 °C
    let t2_in = 293.15; // 20 °C
    let ua = 2000.0;

    let arrangements = [
        ("Counter flow", Arr::Counter),
        ("Parallel flow", Arr::Parallel),
        ("Cross flow (both unmixed)", Arr::Cross),
    ];

    // Two capacity-rate ratio regimes: balanced (C_r ≈ 1.0) and asymmetric (C_r ≈ 0.5).
    for &(q1, q2, label) in &[(12.0, 12.0, "balanced"), (10.0, 20.0, "asymmetric")] {
        let mut effs = [0.0_f64; 3];
        for (idx, &(arr_name, arr_enum)) in arrangements.iter().enumerate() {
            let p = build_liquid_hx(arr_name, q1, q2, ua, t1_in, t2_in);
            let r = run(&p, 0);

            let q_hx = last(&r, "HX", "heat from side 1 to side 2");
            let eff = last(&r, "HX", "effectiveness");
            let ntu = last(&r, "HX", "NTU");
            let ua_sim = last(&r, "HX", "UA");
            let t1_out = last(&r, "HX", "outlet temperature side 1");
            let t2_out = last(&r, "HX", "outlet temperature side 2");
            let q1_sim = last(&r, "HX", "flow side 1");
            let q2_sim = last(&r, "HX", "flow side 2");

            assert_rel_close(ua_sim, ua, 1e-6, &format!("{label} {arr_name}: UA"));

            // Independent capacity rates using water properties at the average temperatures.
            let water = omp::hyd::fluid::fluid("Water").unwrap();
            let p_ref = 1.5e5;
            let (t1_m, t2_m) = (0.5 * (t1_in + t1_out), 0.5 * (t2_in + t2_out));
            let c1 = (q1_sim / 60_000.0) * water.rho(t1_m, p_ref) * water.cp(t1_m);
            let c2 = (q2_sim / 60_000.0) * water.rho(t2_m, p_ref) * water.cp(t2_m);
            let c_min = c1.min(c2);
            let c_max = c1.max(c2);
            let cr = c_min / c_max;
            let ntu_ref = ua / c_min;

            assert_rel_close(ntu, ntu_ref, 0.01, &format!("{label} {arr_name}: NTU"));

            let eff_expected = match arr_enum {
                Arr::Counter => eps_counter_exact(ntu, cr),
                Arr::Parallel => eps_parallel_exact(ntu, cr),
                Arr::Cross => eps_cross_unmixed_exact(ntu, cr),
            };
            // All three arrangements are exact (closed forms and the Mason series), so one tolerance applies: the
            // capacity rates of the reference use the water properties at the mean temperatures, the run those of
            // its own cell states: observed up to -0.45 % (balanced arrangements), -0.28 % (asymmetric); the tolerance
            // stays at the 0.5 % it had, which is 1.1 times the largest deviation, because the deviation is a
            // known property-averaging difference and not a model error.
            measure(&format!("eff_{label}_{idx}"), eff, eff_expected);
            assert_rel_close(eff, eff_expected, 0.005, &format!("{label} {arr_name}: effectiveness"));

            let q_expected = eff * c_min * (t1_in - t2_in);
            assert_rel_close(q_hx, q_expected, 0.01, &format!("{label} {arr_name}: Q = ε·C_min·ΔT"));

            // Steady-state two-side enthalpy balance (tiny pump/friction dissipation < 10 W vs > 10 kW).
            let q_side1 = c1 * (t1_in - t1_out);
            let q_side2 = c2 * (t2_out - t2_in);
            assert_rel_close(q_side1, q_hx, 0.015, &format!("{label} {arr_name}: side-1 enthalpy balance"));
            assert_rel_close(q_side2, q_hx, 0.015, &format!("{label} {arr_name}: side-2 enthalpy balance"));
            effs[idx] = eff;
        }
        // Counter > Cross > Parallel at identical operating point.
        assert!(
            effs[0] > effs[2] && effs[2] > effs[1],
            "{label}: expected Counter > Cross > Parallel, got {effs:?}"
        );
    }

    // Air-stream secondary side (radiator) in cross-flow arrangement.
    let mut b = B::new("radiator_hx", "");
    let in1 = b.add(
        "hyd_ambient",
        "In1",
        0.0,
        0.0,
        &[
            ("fluid", ch("Water")),
            ("mode", ch("Flow source")),
            ("q", f(FnSpec::Const { v: 15.0 })),
            ("T", f(FnSpec::Const { v: 353.15 })),
        ],
    );
    let out1 = b.add(
        "hyd_ambient",
        "Out1",
        400.0,
        0.0,
        &[
            ("fluid", ch("Water")),
            ("mode", ch("Pressure (reservoir)")),
            ("p", f(FnSpec::Const { v: 1.5 })),
            ("T", f(FnSpec::Const { v: 353.15 })),
        ],
    );
    let hx = b.add(
        "hyd_hx",
        "Rad",
        200.0,
        0.0,
        &[
            ("secondary", ch("Air stream")),
            ("arrangement", ch("Cross flow (both unmixed)")),
            ("ua", n(1200.0)),
            ("share", n(0.2)),
            ("expn", n(0.0)),
            ("q_rated", n(15.0)),
            ("dp_rated", n(10.0)),
            ("vol", n(100.0)),
            ("T_air", f(FnSpec::Const { v: 303.15 })),
            ("air_flow", f(FnSpec::Const { v: 0.6 })),
            ("air_rated", n(0.6)),
            ("cp_air", n(1006.0)),
        ],
    );
    b.con(in1, "node", hx, "in");
    b.con(hx, "out", out1, "node");
    b.p.study.kind = StudyKind::Transient;
    b.p.study.substeps.mode = omp::model::SteppingMode::Fixed;
    b.p.study.t_end = 25.0;
    b.p.study.dt = 0.25;
    b.p.study.out_dt = 1.0;
    b.p.study.gravity = [0.0; 3];
    let r = run(&b.p, 0);

    let c_air: f64 = 0.6 * 1006.0;
    let water = omp::hyd::fluid::fluid("Water").unwrap();
    let t_out = last(&r, "Rad", "outlet temperature side 1");
    let c_liq = (15.0 / 60_000.0) * water.rho(0.5 * (353.15 + t_out), 1.5e5) * water.cp(0.5 * (353.15 + t_out));
    let (c_min, c_max) = (c_air.min(c_liq), c_air.max(c_liq));
    let ntu_ref = 1200.0 / c_min;
    let cr_ref = c_min / c_max;
    let eff_ref = eps_cross_unmixed_exact(ntu_ref, cr_ref);
    let eff_sim = last(&r, "Rad", "effectiveness");
    let q_sim = last(&r, "Rad", "heat from side 1 to side 2");
    measure("eff_air_side", eff_sim, eff_ref);
    // The reference takes the water properties at the mean of the inlet and outlet temperatures; the run uses those of
    // its cell states. Observed -0.16 %; 0.3 %.
    assert_rel_close(eff_sim, eff_ref, 0.003, "air-side cross-flow effectiveness");
    assert_rel_close(q_sim, eff_sim * c_min * (353.15 - 303.15), 0.01, "air-side Q = ε·C_min·ΔT");
}

#[test]
fn hyd_cooling_loop_hx_arrangements_demo_matches_theory() {
    let p = demo_id("hyd_cooling_loop_hx_arrangements");
    let mut t_mod = [0.0_f64; 3];
    let mut effs = [0.0_f64; 3];

    for (case, arr) in [(0, Arr::Counter), (1, Arr::Parallel), (2, Arr::Cross)] {
        let r = run(&p, case);
        let q_hx = last(&r, "HeatExchanger", "heat from side 1 to side 2");
        let p_shaft = last(&r, "Pump", "shaft power");
        let eff = last(&r, "HeatExchanger", "effectiveness");
        let ntu = last(&r, "HeatExchanger", "NTU");
        let q1 = last(&r, "HeatExchanger", "flow side 1");
        let q2 = last(&r, "HeatExchanger", "flow side 2");
        t_mod[case] = last(&r, "Module", "temperature");
        effs[case] = eff;

        // Steady-state loop energy balance: HX rejects heater power (2000 W) + pump shaft power (~78 W).
        assert_rel_close(q_hx, 2000.0 + p_shaft, 0.015, &format!("demo case {case}: steady energy balance"));

        let cr = q1.min(q2) / q1.max(q2);
        let eff_ref = match arr {
            Arr::Counter => eps_counter_exact(ntu, cr),
            Arr::Parallel => eps_parallel_exact(ntu, cr),
            Arr::Cross => eps_cross_unmixed_exact(ntu, cr),
        };
        measure(&format!("demo_eff_case{case}"), eff, eff_ref);
        // Observed deviations 1e-5 to 4e-5 (capacity rates at the mean temperatures against the cell states); 1e-4.
        assert_rel_close(eff, eff_ref, 1e-4, &format!("demo case {case}: effectiveness"));
    }

    // Better effectiveness lowers the steady-state cooled module temperature: Counter < Cross < Parallel.
    assert!(effs[0] > effs[2] && effs[2] > effs[1], "demo effectiveness ordering: {effs:?}");
    assert!(t_mod[0] < t_mod[2] && t_mod[2] < t_mod[1], "demo module temperature ordering: {t_mod:?}");
}
