//! Bidirectional refrigerant line flow reversal and mirror symmetry:
//!
//! 1. Element-level test of [`omp::refrig::dynamic::reversible_line_flow`] on real R-134a states
//!    (subcooled liquid, two-phase mixture, superheated vapor): swapping ports `a` and `b` reverses
//!    the mass flow rate identically (`mdot_rev == -mdot_fwd` to 1e-12), swaps the upwind enthalpy
//!    and density donor (`h_upwind = h_a` for `p_a > p_b`, `h_b` for `p_b > p_a`), vanishes at
//!    `p_a == p_b`, and matches `sgn(dp) * sqrt(rho_up * |dp| / R)` for `|dp| >> dp_lin`.
//! 2. Full dynamic R-134a loop flow-reversal symmetry: a symmetric loop (identical condenser and
//!    evaporator volumes, UA, wall heat capacity, and pressure-drop resistance; stopped compressor
//!    with leak area equal to the fixed-orifice expansion valve `C_d·A = 2 mm²`, started at rest at
//!    300 K) is driven by mirrored wall temperatures `(315 K, 285 K)` vs `(285 K, 315 K)`.
//!    Swapping the hot and cold walls reverses the pressure gradient across the valve and compressor
//!    leak, reverses the signed valve and compressor mass flows with equal magnitude (within 1 %),
//!    mirrors the condenser/evaporator pressures, and conserves total refrigerant charge (1e-4).

use crate::common::*;
use omp::refrig::dynamic::reversible_line_flow;
use omp::refrig::fluid::fluid;

const R134A: &str = "R-134a (Tillner-Roth EOS)";

#[test]
fn reversible_line_element_is_antisymmetric_and_swaps_upwind_donor() {
    let fl = fluid(R134A).expect("load R-134a Helmholtz EOS");
    // Three pairs spanning subcooled liquid, two-phase, and superheated vapor
    let p_hi = 1.0e6; // 10 bar (T_sat ≈ 312.5 K)
    let p_lo = 0.5e6; // 5 bar  (T_sat ≈ 288.9 K)
    let sat_hi = fl.sat(p_hi);
    let sat_lo = fl.sat(p_lo);
    let pairs = [
        ("subcooled liquid", fl.state(p_hi, sat_hi.hl - 1.5e4), fl.state(p_lo, sat_lo.hl - 1.0e4)),
        (
            "two-phase mixture",
            fl.state(p_hi, sat_hi.hl + 0.35 * (sat_hi.hv - sat_hi.hl)),
            fl.state(p_lo, sat_lo.hl + 0.65 * (sat_lo.hv - sat_lo.hl)),
        ),
        ("superheated vapor", fl.state(p_hi, sat_hi.hv + 2.0e4), fl.state(p_lo, sat_lo.hv + 1.0e4)),
    ];
    let cda = 1.0e-6; // 1 mm²
    let r = 0.5 / (cda * cda);
    let lin = 200.0; // Pa

    for (label, sa, sb) in pairs {
        let fwd = reversible_line_flow(sa.p, sb.p, sa.rho(), sa.h, sb.rho(), sb.h, r, lin);
        let rev = reversible_line_flow(sb.p, sa.p, sb.rho(), sb.h, sa.rho(), sa.h, r, lin);
        assert!(
            fwd.mdot > 0.0 && rev.mdot < 0.0,
            "{label}: expected opposite flow signs, got {} / {}",
            fwd.mdot,
            rev.mdot
        );
        assert!(rel(-rev.mdot, fwd.mdot) < 1e-12, "{label}: |mdot_rev| {} vs mdot_fwd {}", -rev.mdot, fwd.mdot);
        // Upwind enthalpy and density swap cleanly to the high-pressure donor (|dp| = 5e5 >> lin = 200)
        assert!(rel(fwd.h_upwind, sa.h) < 1e-12, "{label}: forward upwind enthalpy {} vs h_a {}", fwd.h_upwind, sa.h);
        assert!(rel(rev.h_upwind, sa.h) < 1e-12, "{label}: reversed upwind enthalpy {} vs h_a {}", rev.h_upwind, sa.h);
        assert!(
            rel(fwd.rho_upwind, sa.rho()) < 1e-12 && rel(rev.rho_upwind, sa.rho()) < 1e-12,
            "{label}: upwind density mismatch"
        );
        // Matches quadratic orifice law sqrt(rho_up * dp / r) when |dp| >> lin
        let m_ideal = (sa.rho() * (sa.p - sb.p) / r).sqrt();
        assert!(rel(fwd.mdot, m_ideal) < 1e-6, "{label}: mdot {} vs ideal orifice {}", fwd.mdot, m_ideal);
        // Zero pressure drop yields zero flow
        let zero = reversible_line_flow(sa.p, sa.p, sa.rho(), sa.h, sb.rho(), sb.h, r, lin);
        assert_eq!(zero.mdot, 0.0, "{label}: zero dp must give zero flow");
    }
}

fn run_mirror_loop(t_cond_end: f64, t_evap_end: f64) -> CaseResult {
    let mut b = B::new("symmetric dynamic refrigerant loop reversal", "");
    let cda_mm2 = 0.5;
    let comp = b.add(
        "ref_compressor",
        "Compressor",
        0.0,
        0.0,
        &[
            ("fluid", ch(R134A)),
            ("model", ch("Dynamic (storage and pressure drops)")),
            ("start", ch("At rest (equalized pressures)")),
            ("closure", ch("Refrigerant charge")),
            ("charge", n(0.25)),
            ("disp", n(10.0)),
            ("rpm", f(FnSpec::Const { v: 0.0 })),
            ("rpm_static", n(3000.0)),
            ("leak", n(cda_mm2)),
            ("max_step", n(0.25)),
        ],
    );
    let hx_params = |t_end: f64| {
        vec![
            ("ua", n(150.0)),
            ("ua1", n(1.0)),
            ("nseg", i(4)),
            ("vol", n(0.5)),
            ("dp", n(2000.0)),
            ("dp_mdot", n(0.05)),
            ("dp_rho", n(500.0)),
            ("cw", n(0.0)),
            ("secondary", ch("Wall at the heat interface temperature")),
            ("T_in", f(FnSpec::Table { pts: vec![[0.0, 300.0], [1.0, t_end], [60.0, t_end]] })),
        ]
    };
    let cond = b.add("ref_condenser", "Condenser", 200.0, 0.0, &hx_params(t_cond_end));
    let valve =
        b.add("ref_valve", "Valve", 400.0, 0.0, &[("mode", ch("Fixed orifice / capillary tube")), ("cda", n(cda_mm2))]);
    let evap = b.add("ref_evaporator", "Evaporator", 200.0, 200.0, &hx_params(t_evap_end));
    let w_cond = b.add(
        "th_temperature",
        "WallCond",
        200.0,
        -140.0,
        &[("T", f(FnSpec::Table { pts: vec![[0.0, 300.0], [1.0, t_cond_end], [60.0, t_cond_end]] }))],
    );
    let w_evap = b.add(
        "th_temperature",
        "WallEvap",
        200.0,
        340.0,
        &[("T", f(FnSpec::Table { pts: vec![[0.0, 300.0], [1.0, t_evap_end], [60.0, t_evap_end]] }))],
    );
    b.con(comp, "out", cond, "in");
    b.con(cond, "out", valve, "in");
    b.con(valve, "out", evap, "in");
    b.con(evap, "out", comp, "in");
    b.con(cond, "heat", w_cond, "node");
    b.con(evap, "heat", w_evap, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 20.0;
    s.dt = 0.25;
    s.out_dt = 0.5;
    run(&b.p, 0)
}

#[test]
fn dynamic_loop_flow_reversal_is_mirror_symmetric_and_conserves_charge() {
    let fwd = run_mirror_loop(315.0, 285.0);
    let rev = run_mirror_loop(285.0, 315.0);

    let (mv_f, mv_r) = (last(&fwd, "Valve", "mass flow"), last(&rev, "Valve", "mass flow"));
    let (dp_f, dp_r) = (last(&fwd, "Valve", "pressure drop"), last(&rev, "Valve", "pressure drop"));
    let (mc_f, mc_r) = (last(&fwd, "Compressor", "mass flow"), last(&rev, "Compressor", "mass flow"));
    assert!(mv_f > 1e-4 && mv_r < -1e-4, "expected reversed valve mass flow: fwd {mv_f} kg/s, rev {mv_r} kg/s");
    assert!(dp_f > 1e3 && dp_r < -1e3, "expected reversed valve pressure drop: fwd {dp_f} Pa, rev {dp_r} Pa");
    assert!(mc_f < -1e-4 && mc_r > 1e-4, "expected reversed compressor leak flow: fwd {mc_f} kg/s, rev {mc_r} kg/s");

    // Mirror symmetry between forward (Cond 315 K / Evap 285 K) and reversed (Cond 285 K / Evap 315 K)
    assert!(rel(-mv_r, mv_f) < 0.01, "valve flow magnitude mismatch: fwd {mv_f} vs -rev {}", -mv_r);
    assert!(rel(-dp_r, dp_f) < 0.01, "valve pressure drop magnitude mismatch: fwd {dp_f} vs -rev {}", -dp_r);
    assert!(rel(-mc_r, mc_f) < 0.01, "compressor leak flow magnitude mismatch: fwd {mc_f} vs -rev {}", -mc_r);

    // Pressures mirror: Condenser in forward run matches Evaporator in reversed run
    let (pc_f, pe_f) = (last(&fwd, "Condenser", "inlet pressure"), last(&fwd, "Evaporator", "inlet pressure"));
    let (pc_r, pe_r) = (last(&rev, "Condenser", "inlet pressure"), last(&rev, "Evaporator", "inlet pressure"));
    assert!(
        rel(pc_f, pe_r) < 0.01 && rel(pe_f, pc_r) < 0.01,
        "pressures not mirrored: fwd ({pc_f}, {pe_f}) vs rev ({pc_r}, {pe_r})"
    );

    // Refrigerant charge conserved in both directions
    for (label, r) in [("forward", &fwd), ("reversed", &rev)] {
        let ch = channel(r, "Compressor", "refrigerant charge");
        let m0 = ch[0];
        let drift = ch.iter().fold(0.0_f64, |a, &v| a.max((v - m0).abs()));
        assert!(drift < 1e-4 * m0, "{label}: charge drifted by {drift} kg of {m0} kg");
    }
}
