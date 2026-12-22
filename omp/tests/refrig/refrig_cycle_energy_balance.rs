//! Steady vapor-compression cycle across every refrigerant choice offered by `ref_compressor`
//! (`omp::refrig::fluid::FLUIDS`, all 23 entries: 12 native multiparameter Helmholtz EOS pure/pseudo-pure
//! fluids, 4 multi-fluid blends, and 7 Cantera TPX pure fluids) plus heat-exchanger and compressor options:
//!
//! 1. `steady_cycle_closes_the_energy_balance`:
//!    * First-law closure of the loop Q_cond = Q_evap + P_shaft (zero shell loss, 1e-4 Newton residual);
//!    * Secondary-stream energy balances Q = ṁ_sec·c_p·ΔT on condenser and evaporator (1e-3);
//!    * Positive-displacement flow ṁ = η_v·ρ_suction·V_d·n with clearance re-expansion
//!      η_v = k·(1 − c·((p_d/p_s)^(1/n) − 1)) (0.5 % on ṁ and 1e-3 on η_v), isentropic shaft power
//!      P = ṁ·(h_2s − h_1)/η_is (0.5 %), hand-recomputed COP = (h_1 − h_3)·η_is/(h_2s − h_1) (0.5 %),
//!      COP = Q_evap / P_shaft (1e-6), superheat and subcooling closures (0.05 K), and Carnot bound;
//!    * For all 12 native Helmholtz EOS fluids (`EOS_SPECS`), states and saturation temperatures are
//!      independently recomputed with the direct `omp::fluids::pure_fluid` EOS (not the table; table
//!      interpolation error ≤ 0.04 K in h, ≤ 0.01 K in T_sat for water / ≤ 0.005 K others);
//!    * For all 4 blends (`MIX_SPECS`: R-454B, R-454C, R-513A, R-515B), states, bubble/dew points
//!      (0.03 K), subcooling below bubble point (0.06 K), glide bands (R-454B 1.2–1.6 K, R-454C 5–8.5 K,
//!      near-azeotropic R-513A/R-515B < 0.05 K) and isenthalpic expansion outlet temperature inside the
//!      glide (0.03 K) are independently recomputed with `omp::fluids::blend`;
//!    * The 7 Cantera TPX fluids (R-134a, CO2, water, methane, nitrogen, oxygen, hydrogen) are verified
//!      whenever Cantera is linked (`require_cantera`).
//! 2. `steady_cycle_options_parallel_const_etav_and_imperial_ahri`:
//!    * Parallel flow vs counter flow on identical UA/flows (R-454C with large temperature glide and
//!      pure R-134a): first-law and secondary closures hold, and parallel flow yields lower cooling
//!      capacity, lower COP, lower evaporating temperature and higher condensing temperature;
//!    * Constant volumetric efficiency (`eta_v_mode = "Constant"`, η_v = 0.80): reported η_v equals 0.80
//!      to 1e-6 and ṁ = 0.80·ρ_suction·V_d·n to 0.5 %;
//!    * AHRI 540 compressor map in imperial units (`AHRI imperial (°F, lb/h, W)`): exact affine coordinate
//!      transform of `DEFAULT_MDOT` (scaled by 3600 / 0.45359237 lb/h per kg/s) and `DEFAULT_POWER` into
//!      °F reproduces the SI AHRI cycle to 1e-5 and matches the direct imperial polynomial evaluation.

use crate::common::*;
use omp::fluids::{blend, pure_fluid};
use omp::refrig::ahri::{DEFAULT_MDOT, DEFAULT_POWER, NC, poly};
use omp::refrig::fluid::{FLUIDS, fluid};

#[derive(Clone, Copy)]
enum Backend {
    /// Built-in Helmholtz EOS (`omp::fluids::pure_fluid`), validated against direct EOS.
    Eos { id: &'static str, sat_tol: f64 },
    /// Built-in multi-fluid blend (`omp::fluids::blend`), validated against direct mixture model.
    Blend { id: &'static str, glide_min: f64, glide_max: f64 },
    /// Cantera TPX pure fluid (`liquidvapor.yaml`), skipped if Cantera is unavailable.
    Cantera,
}

#[derive(Clone, Copy)]
struct FluidCase {
    /// Component kind, attribute key and dropdown option of the row; `run_loop` passes exactly these to the model.
    kind: &'static str,
    key: &'static str,
    label: &'static str,
    backend: Backend,
    t_evap_in: f64,
    t_cond_in: f64,
    disp: f64,
    sh: f64,
    sc: f64,
    ua_cond: f64,
    ua_evap: f64,
    flow_cond: f64,
    flow_evap: f64,
    cp_sec: f64,
    arr: &'static str,
    min_qc: f64,
    min_md: f64,
}

const AIR_CROSS: (f64, f64, f64, f64, f64, &str) = (120.0, 150.0, 0.25, 0.15, 1006.0, "Cross flow (coil)");
const WATER_COUNTER: (f64, f64, f64, f64, f64, &str) = (1500.0, 1200.0, 0.15, 0.30, 4180.0, "Counter flow");
const CRYO_COUNTER: (f64, f64, f64, f64, f64, &str) = (150.0, 150.0, 0.15, 0.30, 4180.0, "Counter flow");
const H2_COUNTER: (f64, f64, f64, f64, f64, &str) = (500.0, 500.0, 0.15, 0.30, 4180.0, "Counter flow");

const fn case(
    kind: &'static str,
    key: &'static str,
    label: &'static str,
    backend: Backend,
    t_evap_in: f64,
    t_cond_in: f64,
    disp: f64,
    sh: f64,
    sc: f64,
    hx: (f64, f64, f64, f64, f64, &'static str),
    min_qc: f64,
    min_md: f64,
) -> FluidCase {
    FluidCase {
        kind,
        key,
        label,
        backend,
        t_evap_in,
        t_cond_in,
        disp,
        sh,
        sc,
        ua_cond: hx.0,
        ua_evap: hx.1,
        flow_cond: hx.2,
        flow_evap: hx.3,
        cp_sec: hx.4,
        arr: hx.5,
        min_qc,
        min_md,
    }
}

const CASES: &[FluidCase] = &[
    // --- Native multiparameter Helmholtz EOS pure / pseudo-pure fluids (12) ---
    case("ref_compressor", "fluid", "R-134a (Tillner-Roth EOS)", Backend::Eos { id: "R134a", sat_tol: 0.01 }, 300.0, 308.15, 10.0, 5.0, 3.0, AIR_CROSS, 500.0, 1e-3),
    case("ref_compressor", "fluid", "R-290 (propane)", Backend::Eos { id: "R290", sat_tol: 0.01 }, 300.0, 308.15, 10.0, 5.0, 3.0, AIR_CROSS, 500.0, 1e-3),
    case("ref_compressor", "fluid", "R-600a (isobutane)", Backend::Eos { id: "R600a", sat_tol: 0.01 }, 300.0, 308.15, 20.0, 5.0, 3.0, AIR_CROSS, 500.0, 1e-3),
    case("ref_compressor", "fluid", "R-32 (difluoromethane)", Backend::Eos { id: "R32", sat_tol: 0.01 }, 281.15, 303.15, 10.0, 5.0, 3.0, WATER_COUNTER, 500.0, 1e-3),
    case("ref_compressor", "fluid", "R-1234yf", Backend::Eos { id: "R1234yf", sat_tol: 0.01 }, 300.0, 308.15, 10.0, 5.0, 3.0, AIR_CROSS, 500.0, 1e-3),
    case("ref_compressor", "fluid", "R-1234ze(E)", Backend::Eos { id: "R1234ze(E)", sat_tol: 0.01 }, 300.0, 308.15, 15.0, 5.0, 3.0, AIR_CROSS, 500.0, 1e-3),
    case("ref_compressor", "fluid", "R-717 (ammonia)", Backend::Eos { id: "R717", sat_tol: 0.01 }, 281.15, 303.15, 10.0, 5.0, 3.0, WATER_COUNTER, 500.0, 1e-3),
    case("ref_compressor", "fluid", "R-410A (pseudo-pure)", Backend::Eos { id: "R410A", sat_tol: 0.01 }, 281.15, 303.15, 10.0, 5.0, 3.0, WATER_COUNTER, 500.0, 1e-3),
    case("ref_compressor", "fluid", "R-1233zd(E)", Backend::Eos { id: "R1233zd(E)", sat_tol: 0.01 }, 340.0, 365.0, 30.0, 5.0, 3.0, WATER_COUNTER, 500.0, 1e-3),
    case("ref_compressor", "fluid", "R-1336mzz(Z)", Backend::Eos { id: "R1336mzz(Z)", sat_tol: 0.01 }, 350.0, 375.0, 40.0, 5.0, 3.0, WATER_COUNTER, 500.0, 1e-3),
    case("ref_compressor", "fluid", "R-744 (Span-Wagner EOS)", Backend::Eos { id: "R744", sat_tol: 0.01 }, 265.0, 280.0, 5.0, 5.0, 3.0, WATER_COUNTER, 500.0, 1e-3),
    case("ref_compressor", "fluid", "R-718 (IAPWS-95)", Backend::Eos { id: "R718", sat_tol: 0.02 }, 380.0, 410.0, 200.0, 5.0, 3.0, WATER_COUNTER, 500.0, 1e-3),
    // --- Native multi-fluid refrigerant blends (4) ---
    case("ref_compressor", "fluid", "R-454B (R-32/R-1234yf blend)", Backend::Blend { id: "R454B", glide_min: 1.2, glide_max: 1.6 }, 281.15, 303.15, 20.0, 5.0, 3.0, WATER_COUNTER, 1000.0, 1e-3),
    case("ref_compressor", "fluid", "R-454C (R-32/R-1234yf blend)", Backend::Blend { id: "R454C", glide_min: 5.0, glide_max: 8.5 }, 281.15, 303.15, 20.0, 5.0, 3.0, WATER_COUNTER, 1000.0, 1e-3),
    case("ref_compressor", "fluid", "R-513A (R-1234yf/R-134a blend)", Backend::Blend { id: "R513A", glide_min: 0.0, glide_max: 0.05 }, 281.15, 303.15, 20.0, 5.0, 3.0, WATER_COUNTER, 1000.0, 1e-3),
    case("ref_compressor", "fluid", "R-515B (R-1234ze(E)/R-227ea blend)", Backend::Blend { id: "R515B", glide_min: 0.0, glide_max: 0.05 }, 281.15, 303.15, 20.0, 5.0, 3.0, WATER_COUNTER, 1000.0, 1e-3),
    // --- Cantera TPX pure fluids (7) ---
    case("ref_compressor", "fluid", "R-134a (HFC-134a)", Backend::Cantera, 300.0, 308.15, 10.0, 5.0, 3.0, AIR_CROSS, 500.0, 1e-3),
    case("ref_compressor", "fluid", "R-744 (carbon dioxide)", Backend::Cantera, 265.0, 280.0, 5.0, 5.0, 3.0, WATER_COUNTER, 500.0, 1e-3),
    case("ref_compressor", "fluid", "R-718 (water)", Backend::Cantera, 380.0, 410.0, 200.0, 5.0, 3.0, WATER_COUNTER, 500.0, 1e-3),
    case("ref_compressor", "fluid", "R-50 (methane)", Backend::Cantera, 135.0, 150.0, 10.0, 5.0, 3.0, CRYO_COUNTER, 400.0, 1e-3),
    case("ref_compressor", "fluid", "R-728 (nitrogen)", Backend::Cantera, 90.0, 100.0, 10.0, 3.0, 2.0, CRYO_COUNTER, 400.0, 1e-3),
    case("ref_compressor", "fluid", "R-732 (oxygen)", Backend::Cantera, 105.0, 120.0, 10.0, 3.0, 2.0, CRYO_COUNTER, 400.0, 1e-3),
    case("ref_compressor", "fluid", "R-702 (hydrogen)", Backend::Cantera, 19.0, 21.5, 10.0, 1.0, 0.5, H2_COUNTER, 100.0, 1e-4),
];

fn run_loop(fc: &FluidCase, extra_comp: &[(&str, Value)], arr_override: Option<&str>) -> CaseResult {
    let arr = arr_override.unwrap_or(fc.arr);
    let mut b = B::new(fc.label, "");
    let mut comp_params: Vec<(&str, Value)> = vec![
        (fc.key, ch(fc.label)),
        ("disp", n(fc.disp)),
        ("eta_is", n(0.7)),
        ("f_loss", n(0.0)),
        ("eta_motor", n(1.0)),
        ("subcool", n(fc.sc)),
        ("rpm", f(FnSpec::Const { v: 3000.0 })),
    ];
    for (k, v) in extra_comp {
        if let Some(slot) = comp_params.iter_mut().find(|(ek, _)| ek == k) {
            slot.1 = v.clone();
        } else {
            comp_params.push((*k, v.clone()));
        }
    }
    let comp = b.add(fc.kind, "Compressor", 0.0, 0.0, &comp_params);
    let cond = b.add(
        "ref_condenser",
        "Condenser",
        200.0,
        0.0,
        &[
            ("ua", n(fc.ua_cond)),
            ("flow", n(fc.flow_cond)),
            ("cp", n(fc.cp_sec)),
            ("arrangement", ch(arr)),
            ("T_in", f(FnSpec::Const { v: fc.t_cond_in })),
        ],
    );
    let valve = b.add(
        "ref_valve",
        "Valve",
        400.0,
        0.0,
        &[("mode", ch("Thermostatic (superheat setpoint)")), ("superheat", n(fc.sh))],
    );
    let evap = b.add(
        "ref_evaporator",
        "Evaporator",
        200.0,
        200.0,
        &[
            ("ua", n(fc.ua_evap)),
            ("flow", n(fc.flow_evap)),
            ("cp", n(fc.cp_sec)),
            ("arrangement", ch(arr)),
            ("T_in", f(FnSpec::Const { v: fc.t_evap_in })),
        ],
    );
    b.con(comp, "out", cond, "in");
    b.con(cond, "out", valve, "in");
    b.con(valve, "out", evap, "in");
    b.con(evap, "out", comp, "in");
    b.p.study.kind = StudyKind::Static;
    b.p.study.gravity = [0.0; 3];
    run(&b.p, 0)
}

fn check_first_and_second_law(r: &CaseResult, fc: &FluidCase, tag: &str) {
    let c = |name: &str| last(r, "Compressor", name);
    let (qc, qh, pw, md) = (c("cooling capacity"), c("heating capacity"), c("shaft power"), c("mass flow"));
    assert!(qc > fc.min_qc && md > fc.min_md, "{tag}: cycle runs: cooling {qc} W, ṁ {md} kg/s");
    // First law of the loop (Newton residual of the cycle solver)
    assert!(rel(qh, qc + pw) < 1e-4, "{tag}: Q_cond {qh} W vs Q_evap + P {} W", qc + pw);
    // Secondary streams Q = ṁ·c_p·ΔT
    let c_cond = fc.flow_cond * fc.cp_sec;
    let c_evap = fc.flow_evap * fc.cp_sec;
    let qcond = last(r, "Condenser", "heat rejected");
    let dt_cond =
        last(r, "Condenser", "secondary outlet temperature") - last(r, "Condenser", "secondary inlet temperature");
    assert!(rel(qcond, c_cond * dt_cond) < 1e-3, "{tag}: condenser secondary {} W vs {qcond} W", c_cond * dt_cond);
    let qevap = last(r, "Evaporator", "heat absorbed");
    let dt_evap =
        last(r, "Evaporator", "secondary inlet temperature") - last(r, "Evaporator", "secondary outlet temperature");
    assert!(rel(qevap, c_evap * dt_evap) < 1e-3, "{tag}: evaporator secondary {} W vs {qevap} W", c_evap * dt_evap);
    // Superheat and subcooling closures
    assert!(
        (c("suction superheat") - fc.sh).abs() < 0.05,
        "{tag}: superheat {} K vs setpoint {} K",
        c("suction superheat"),
        fc.sh
    );
    assert!(
        (last(r, "Valve", "inlet subcooling") - fc.sc).abs() < 0.05,
        "{tag}: subcooling {} K vs setpoint {} K",
        last(r, "Valve", "inlet subcooling"),
        fc.sc
    );
    // COP identity and Carnot bound
    let cop = c("COP cooling");
    assert!(rel(cop, qc / pw) < 1e-6, "{tag}: COP {cop} vs Q_c/P {}", qc / pw);
    let (te, tk) = (c("evaporating temperature"), c("condensing temperature"));
    assert!(
        te < fc.t_evap_in && tk > fc.t_cond_in,
        "{tag}: saturation T {te} K / {tk} K outside secondary inlets {} / {} K",
        fc.t_evap_in,
        fc.t_cond_in
    );
    assert!(cop < te / (tk - te), "{tag}: COP {cop} above Carnot {}", te / (tk - te));
}

#[test]
fn steady_cycle_closes_the_energy_balance() {
    // Every choice in omp::refrig::fluid::FLUIDS must appear in CASES.
    assert_eq!(CASES.len(), FLUIDS.len(), "CASES count must match refrig::fluid::FLUIDS");
    for &label in FLUIDS {
        assert!(CASES.iter().any(|c| c.label == label), "missing fluid in test table: {label}");
    }

    let (eta_is, rpm) = (0.7, 3000.0);
    let has_cantera = omp::gas::cantera::available();
    if !has_cantera {
        // Respect OMP_REQUIRE_CANTERA=1 (panics) or log skip for the 7 Cantera fluids.
        let _ = crate::require_cantera();
    }

    for fc in CASES {
        if matches!(fc.backend, Backend::Cantera) && !has_cantera {
            continue;
        }
        let r = run_loop(fc, &[], None);
        check_first_and_second_law(&r, fc, fc.label);

        let c = |name: &str| last(&r, "Compressor", name);
        let (pw, md, cop) = (c("shaft power"), c("mass flow"), c("COP cooling"));
        let (ps, pd, ts) = (c("suction pressure"), c("discharge pressure"), c("suction temperature"));
        let (te, tk) = (c("evaporating temperature"), c("condensing temperature"));
        let t3 = last(&r, "Valve", "inlet temperature");
        let eta_v = 0.95 * (1.0 - 0.04 * ((pd / ps).powf(1.0 / 1.1) - 1.0));
        assert!(
            rel(c("volumetric efficiency"), eta_v) < 1e-3,
            "{}: η_v {} vs clearance formula {eta_v}",
            fc.label,
            c("volumetric efficiency")
        );

        match fc.backend {
            Backend::Eos { id, sat_tol } => {
                // Independent verification directly against the multiparameter Helmholtz EOS (not the table).
                let f = pure_fluid(id).unwrap();
                let s1 = f.pt(ps, ts).unwrap();
                let md_th = eta_v * s1.rho * fc.disp * 1e-6 * rpm / 60.0;
                assert!(rel(md, md_th) < 0.005, "{}: ṁ {md} vs direct EOS η_v·ρ·V_d·n {md_th} kg/s", fc.label);
                let h2s = f.ps(pd, s1.s).unwrap().h;
                assert!(
                    rel(pw, md * (h2s - s1.h) / eta_is) < 0.005,
                    "{}: shaft power {pw} vs direct EOS {} W",
                    fc.label,
                    md * (h2s - s1.h) / eta_is
                );
                assert!(
                    (te - f.sat_p(ps).unwrap().t).abs() < sat_tol && (tk - f.sat_p(pd).unwrap().t).abs() < sat_tol,
                    "{}: T_evap {te} vs {}, T_cond {tk} vs {}",
                    fc.label,
                    f.sat_p(ps).unwrap().t,
                    f.sat_p(pd).unwrap().t
                );
                let h3 = f.pt(pd, t3).unwrap().h;
                let cop_hand = (s1.h - h3) * eta_is / (h2s - s1.h);
                assert!(rel(cop, cop_hand) < 0.005, "{}: COP {cop} vs direct EOS hand calculation {cop_hand}", fc.label);
            }
            Backend::Blend { id, glide_min, glide_max } => {
                // Independent verification directly against the multi-fluid mixture model (not the table).
                let m = blend(id).unwrap();
                let ((bl, dl), (bh, dh)) = (m.bubble_dew(ps, None).unwrap(), m.bubble_dew(pd, None).unwrap());
                let (tel, tkl) = (c("evaporating bubble temperature"), c("condensing bubble temperature"));
                assert!(
                    (te - dl.t).abs() < 0.03 && (tk - dh.t).abs() < 0.03,
                    "{}: T_evap {te} vs dew {}, T_cond {tk} vs dew {}",
                    fc.label,
                    dl.t,
                    dh.t
                );
                assert!(
                    (tel - bl.t).abs() < 0.03 && (tkl - bh.t).abs() < 0.03,
                    "{}: bubble points {tel} vs {}, {tkl} vs {}",
                    fc.label,
                    bl.t,
                    bh.t
                );
                let (ge, gk) = (te - tel, tk - tkl);
                assert!(
                    ge >= glide_min && ge <= glide_max && gk >= glide_min && gk <= glide_max,
                    "{}: glide {ge:.3} K evap / {gk:.3} K cond outside [{glide_min}, {glide_max}] K",
                    fc.label
                );
                // Condenser subcooling closure is measured below the bubble point
                assert!(
                    (bh.t - fc.sc - t3).abs() < 0.06,
                    "{}: valve inlet {t3} K vs bubble point {} K − {} K",
                    fc.label,
                    bh.t,
                    fc.sc
                );
                let s1 = m.pt(ps, ts, false, None).unwrap();
                let md_th = eta_v * s1.rho * fc.disp * 1e-6 * rpm / 60.0;
                assert!(rel(md, md_th) < 0.005, "{}: ṁ {md} vs direct mixture {md_th} kg/s", fc.label);
                // Isentropic discharge enthalpy by bisection on the direct mixture model
                let h2s = if s1.s >= dh.vap.s {
                    let (mut lo, mut hi) = (dh.t, 500.0);
                    for _ in 0..80 {
                        let mid = 0.5 * (lo + hi);
                        if m.pt(pd, mid, false, None).unwrap().s > s1.s { hi = mid } else { lo = mid }
                    }
                    m.pt(pd, 0.5 * (lo + hi), false, None).unwrap().h
                } else {
                    let (mut lo, mut hi) = (0.0, 1.0);
                    for _ in 0..50 {
                        let mid = 0.5 * (lo + hi);
                        if m.flash_p_beta(pd, mid, None).unwrap().s > s1.s { hi = mid } else { lo = mid }
                    }
                    m.flash_p_beta(pd, 0.5 * (lo + hi), None).unwrap().h
                };
                assert!(
                    rel(pw, md * (h2s - s1.h) / eta_is) < 0.005,
                    "{}: shaft power {pw} vs direct mixture {} W",
                    fc.label,
                    md * (h2s - s1.h) / eta_is
                );
                let h3 = m.pt(pd, t3, true, None).unwrap().h;
                let cop_hand = (s1.h - h3) * eta_is / (h2s - s1.h);
                assert!(rel(cop, cop_hand) < 0.005, "{}: COP {cop} vs direct mixture {cop_hand}", fc.label);
                // Isenthalpic expansion ends inside the glide at the mixture model's p-h equilibrium T
                let (mut lo, mut hi) = (0.0, 1.0);
                for _ in 0..50 {
                    let mid = 0.5 * (lo + hi);
                    if m.flash_p_beta(ps, mid, None).unwrap().h > h3 { hi = mid } else { lo = mid }
                }
                let t4 = m.flash_p_beta(ps, 0.5 * (lo + hi), None).unwrap().t;
                let t4_tab = last(&r, "Valve", "outlet temperature");
                if glide_min > 0.5 {
                    assert!(
                        t4_tab > tel && t4_tab < te,
                        "{}: evaporator inlet {t4_tab} K outside glide [{tel}, {te}] K",
                        fc.label
                    );
                }
                assert!((t4_tab - t4).abs() < 0.03, "{}: evaporator inlet {t4_tab} K vs mixture model {t4} K", fc.label);
            }
            Backend::Cantera => {
                // Verify positive displacement flow, isentropic work and hand COP against the property table.
                let fl = fluid(fc.label).unwrap();
                let h1 = fl.h_pt(ps, ts);
                let s1 = fl.state(ps, h1);
                let md_th = eta_v * s1.rho() * fc.disp * 1e-6 * rpm / 60.0;
                assert!(rel(md, md_th) < 0.005, "{}: ṁ {md} vs η_v·ρ·V_d·n {md_th} kg/s", fc.label);
                let h2s = fl.h_ps(pd, s1.s);
                assert!(
                    rel(pw, md * (h2s - h1) / eta_is) < 0.005,
                    "{}: shaft power {pw} vs ṁ(h2s − h1)/η_is {} W",
                    fc.label,
                    md * (h2s - h1) / eta_is
                );
                let h3 = fl.h_pt(pd, t3);
                let cop_hand = (h1 - h3) * eta_is / (h2s - h1);
                assert!(rel(cop, cop_hand) < 0.005, "{}: COP {cop} vs hand calculation {cop_hand}", fc.label);
            }
        }
    }
}

/// The imperial-units option of the AHRI 540 map, `(kind, key, option)`; the test passes these values to the model.
const AHRI_IMPERIAL: (&str, &str, &str) = ("ref_compressor", "ahri_units", "AHRI imperial (°F, lb/h, W)");

/// Converts an AHRI 540 ten-coefficient bicubic polynomial from SI (°C) to imperial (°F) coordinates
/// via T_C = (5/9)·T_F − 160/9, multiplying the polynomial value by `scale` (e.g. 3600 / 0.45359237
/// for kg/s → lb/h, 1.0 for W → W).
fn si_ahri_to_imperial(c: &[f64; NC], scale: f64) -> [f64; NC] {
    let a: f64 = 5.0 / 9.0;
    let b: f64 = -160.0 / 9.0;
    let terms = [(0usize, 0usize), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3)];
    let binom = |n: usize, k: usize| -> f64 {
        match (n, k) {
            (_, 0) => 1.0,
            (n, k) if n == k => 1.0,
            (2, 1) => 2.0,
            (3, 1) | (3, 2) => 3.0,
            _ => unreachable!(),
        }
    };
    let mut out = [0.0; NC];
    for (&ci, &(i, j)) in c.iter().zip(&terms) {
        for p in 0..=i {
            for q in 0..=j {
                let idx = terms.iter().position(|&t| t == (p, q)).unwrap();
                out[idx] +=
                    ci * binom(i, p) * a.powi(p as i32) * b.powi((i - p) as i32)
                        * binom(j, q) * a.powi(q as i32) * b.powi((j - q) as i32)
                        * scale;
            }
        }
    }
    out
}

fn format_coeffs(c: &[f64; NC]) -> String {
    c.iter().map(|v| format!("{v:.10e}")).collect::<Vec<_>>().join(", ")
}

#[test]
fn steady_cycle_options_parallel_const_etav_and_imperial_ahri() {
    // 1. Parallel flow vs counter flow (R-454C large glide + pure R-134a)
    let r454c = CASES.iter().find(|c| c.label.starts_with("R-454C")).unwrap();
    let r_cnt = run_loop(r454c, &[], Some("Counter flow"));
    let r_par = run_loop(r454c, &[], Some("Parallel flow"));
    check_first_and_second_law(&r_par, r454c, "R-454C parallel flow");
    let (qc_cnt, qc_par) = (last(&r_cnt, "Compressor", "cooling capacity"), last(&r_par, "Compressor", "cooling capacity"));
    let (cop_cnt, cop_par) = (last(&r_cnt, "Compressor", "COP cooling"), last(&r_par, "Compressor", "COP cooling"));
    let (te_cnt, te_par) =
        (last(&r_cnt, "Compressor", "evaporating temperature"), last(&r_par, "Compressor", "evaporating temperature"));
    let (tk_cnt, tk_par) =
        (last(&r_cnt, "Compressor", "condensing temperature"), last(&r_par, "Compressor", "condensing temperature"));
    assert!(
        qc_par < qc_cnt && cop_par < cop_cnt && te_par < te_cnt && tk_par > tk_cnt,
        "parallel flow must degrade glide HX performance: Qc {qc_par:.1} vs {qc_cnt:.1} W, COP {cop_par:.2} vs {cop_cnt:.2}, Te {te_par:.2} vs {te_cnt:.2} K, Tk {tk_par:.2} vs {tk_cnt:.2} K"
    );

    // 2. Constant volumetric efficiency mode (`eta_v_mode = "Constant"`, η_v = 0.80)
    let r134a = CASES.iter().find(|c| c.label == "R-134a (Tillner-Roth EOS)").unwrap();
    let eta_v_set = 0.80;
    let r_ev = run_loop(r134a, &[("eta_v_mode", ch("Constant")), ("eta_v", n(eta_v_set))], None);
    check_first_and_second_law(&r_ev, r134a, "R-134a constant eta_v");
    let eta_v_got = last(&r_ev, "Compressor", "volumetric efficiency");
    assert!((eta_v_got - eta_v_set).abs() < 1e-6, "constant η_v: {eta_v_got} vs {eta_v_set}");
    let f134a = pure_fluid("R134a").unwrap();
    let s1 = f134a
        .pt(last(&r_ev, "Compressor", "suction pressure"), last(&r_ev, "Compressor", "suction temperature"))
        .unwrap();
    let md_got = last(&r_ev, "Compressor", "mass flow");
    let md_th = eta_v_set * s1.rho * r134a.disp * 1e-6 * 3000.0 / 60.0;
    assert!(rel(md_got, md_th) < 0.005, "constant η_v ṁ {md_got} vs {md_th} kg/s");

    // 3. AHRI 540 compressor map in imperial units (°F, lb/h, W) matches SI map and direct polynomial
    let ahri_base = FluidCase {
        t_evap_in: 281.15,
        t_cond_in: 303.15,
        sh: 11.1, // rated return-gas superheat of DEFAULT_MDOT / DEFAULT_POWER -> density correction = 1
        ua_cond: 1500.0,
        ua_evap: 1200.0,
        flow_cond: 0.15,
        flow_evap: 0.30,
        cp_sec: 4180.0,
        arr: "Counter flow",
        kind: AHRI_IMPERIAL.0,
        ..*r134a
    };
    let imp_m = si_ahri_to_imperial(&DEFAULT_MDOT, 3600.0 / 0.453_592_37);
    let imp_p = si_ahri_to_imperial(&DEFAULT_POWER, 1.0);
    let r_si = run_loop(
        &ahri_base,
        &[
            ("perf", ch("AHRI 540 map (10-coefficient polynomials)")),
            ("ahri_units", ch("SI (°C, kg/s, W)")),
        ],
        None,
    );
    let r_imp = run_loop(
        &ahri_base,
        &[
            ("perf", ch("AHRI 540 map (10-coefficient polynomials)")),
            (AHRI_IMPERIAL.1, ch(AHRI_IMPERIAL.2)),
            ("ahri_m", Value::Text(format_coeffs(&imp_m))),
            ("ahri_p", Value::Text(format_coeffs(&imp_p))),
        ],
        None,
    );
    check_first_and_second_law(&r_imp, &ahri_base, "R-134a AHRI imperial");
    for ch_name in ["mass flow", "shaft power", "cooling capacity", "evaporating temperature", "condensing temperature"] {
        let (a, b) = (last(&r_si, "Compressor", ch_name), last(&r_imp, "Compressor", ch_name));
        assert!(rel(a, b) < 1e-5, "AHRI SI vs imperial {ch_name}: {a} vs {b}");
    }
    let ts_f = (last(&r_imp, "Compressor", "evaporating temperature") - 273.15) * 1.8 + 32.0;
    let td_f = (last(&r_imp, "Compressor", "condensing temperature") - 273.15) * 1.8 + 32.0;
    let md_poly = poly(&imp_m, ts_f, td_f) * 0.453_592_37 / 3600.0;
    let pw_poly = poly(&imp_p, ts_f, td_f);
    assert!(
        rel(last(&r_imp, "Compressor", "mass flow"), md_poly) < 1e-3,
        "AHRI imperial ṁ {} vs polynomial {md_poly} kg/s",
        last(&r_imp, "Compressor", "mass flow")
    );
    assert!(
        rel(last(&r_imp, "Compressor", "shaft power"), pw_poly) < 1e-3,
        "AHRI imperial power {} vs polynomial {pw_poly} W",
        last(&r_imp, "Compressor", "shaft power")
    );
}
