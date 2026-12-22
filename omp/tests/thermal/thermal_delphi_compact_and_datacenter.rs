//! Validation of live transient electronics compact thermal models (`th_delphi`:
//! JEDEC JESD51-14 2-Resistor and 7-port JEDEC JEP126 DELPHI star+shunt networks) and
//! closed-loop data-center thermal macros (`dc_rack_macro`, `dc_crac_macro`,
//! `dc_perforated_tile_macro`).
//!
//! Independent references (assembled directly from first principles inside this test):
//! * JEDEC JESD51-14 2-Resistor network (`jedec_2r_delphi_live_network_matches_analytic`):
//!   $P_{\text{diss}} = 45\text{ W}$, $R_{jc} = 0.8\text{ K/W}$, $R_{jb} = 3.2\text{ K/W}$,
//!   $C_j = 0.5\text{ J/K}$, $T_{\text{case}} = 320\text{ K}$, $T_{\text{board}} = 335\text{ K}$.
//!   Steady analytic solution: $G_{jc} = 1.25$, $G_{jb} = 0.3125$, $G_{\text{par}} = 1.5625\text{ W/K}$,
//!   $T_j = (45 + 1.25\cdot 320 + 0.3125\cdot 335) / 1.5625 = 351.8\text{ K}$,
//!   $Q_{\text{case}} = 39.75\text{ W}$, $Q_{\text{board}} = 5.25\text{ W}$,
//!   $Q_{\text{case}} + Q_{\text{board}} = 45.0\text{ W}$.
//!   Time constant $\tau = C_j / G_{\text{par}} = 0.32\text{ s}$; at $t = 10\text{ s}$ ($> 31\tau$),
//!   transient residual $e^{-31} < 10^{-13}$, well within the $0.1\%$ tolerance.
//! * 7-port DELPHI star+shunt network (`delphi_7port_star_shunt_live_network_energy_balance`):
//!   6 star branches ($R = 2, 6, 4, 8, 12, 10\text{ K/W}$) + 5 lateral shunts
//!   ($R = 5, 7, 9, 11, 15\text{ K/W}$), $P_{\text{diss}} = 25\text{ W}$, with 4 fixed Dirichlet
//!   ports (`top_inner = 305 K`, `bot_inner = 320 K`, `bot_outer = 325 K`, `leads = 318 K`) and
//!   2 floating adiabatic ports (`top_outer`, `sides`) exercising lateral shunt heat spreading.
//!   Verified against a directly assembled 7x7 nodal conductance system solved via Gaussian
//!   elimination ($< 0.2\%$) and first-law conservation $\sum Q_i = P_{\text{diss}}$ ($< 0.1\%$).
//! * Data-center closed air loop (`datacenter_rack_crac_and_tile_macros_run_cleanly`):
//!   Hybrid IT rack ($P_{\text{IT}} = 20\text{ kW}$, $\alpha_{\text{liq}} = 0.50 \implies Q_{\text{air}} = Q_{\text{liq}} = 10\text{ kW}$,
//!   $\Delta T_{\text{design}} = 15\text{ K} \implies C_a = \rho c_p \dot{V} = 666.67\text{ W/K}$),
//!   raised-floor perforated tile ($\beta = 0.25$, $A = 0.36\text{ m}^2$, $\Delta p$ matched to $\dot{V}$),
//!   and CRAC ($\varepsilon = 0.75$, $T_{\text{chw}} = 280.15\text{ K}$, $P_{\text{fan}} = 1\text{ kW}$,
//!   $\text{COP}_{\text{chiller}} = 4.0$, $G_{\text{coil}} = C_a \frac{\varepsilon}{1 - \varepsilon} = 2000\text{ W/K}$).
//!   Exact closed-loop steady state:
//!   $Q_{\text{coil}} = Q_{\text{air}} + P_{\text{fan}} = 11\text{ kW}$,
//!   $T_{\text{sup}} = 280.15 + 11{,}000 / 2000 = 285.65\text{ K}$,
//!   $T_{\text{ret}} = T_{\text{sup}} + 15.0 = 300.65\text{ K}$,
//!   $T_{\text{server}} = T_{\text{ret}} + Q_{\text{air}} R_{\text{server,air}} = 320.65\text{ K}$,
//!   $T_{\text{cold\_plate}} = T_{\text{liq}} + Q_{\text{liq}} R_{\text{cold\_plate}} = 313.15\text{ K}$,
//!   $\text{PUE} = (20{,}000 + 1{,}000 + 11{,}000 / 4.0) / 20{,}000 = 1.1875$.
//!   Parallel raised-floor perforated-tile flow distribution conserves total airflow
//!   $\sum \dot{V}_i = \dot{V}_{\text{tot}}$ at uniform plenum pressure $\Delta p$ (orifice network with the model's
//!   tile loss coefficient). The loss coefficient itself is the thick-edged perforated-plate form of Idelchik
//!   (Diagram 8-1, Fried & Idelchik) with edge coefficient 1: it lies between the long-hole limit and the thin
//!   sharp-edged plate $\zeta = (0.707 (1-f)^{0.375} + 1 - f)^2 / f^2$ (249.517, 30.678, 8.758, 2.937 at
//!   $f$ = 0.10, 0.25, 0.40, 0.56) and its implied edge coefficient is 1.

use crate::common::*;
use omp::delphi_dc::{
    AIR_CP_STD, AIR_RHO_STD, DELPHI_MODES, DcCracSpec, DcPerforatedTileSpec, DcRackSpec, dc_crac_macro,
    dc_perforated_tile_macro, dc_rack_airflow_m3s, dc_rack_macro, distribute_tile_flows, tile_airflow_from_dp,
    tile_loss_coeff, tile_pressure_drop,
};

/// Local Gaussian elimination with partial pivoting for independent 7x7 nodal conductance checks.
fn solve_7x7(mut a: [[f64; 7]; 7], mut b: [f64; 7]) -> [f64; 7] {
    for k in 0..7 {
        let mut piv = k;
        for i in (k + 1)..7 {
            if a[i][k].abs() > a[piv][k].abs() {
                piv = i;
            }
        }
        a.swap(k, piv);
        b.swap(k, piv);
        let d = a[k][k];
        assert!(d.abs() > 1e-15, "singular conductance matrix at pivot {k}");
        for i in (k + 1)..7 {
            let fac = a[i][k] / d;
            a[i][k] = 0.0;
            for j in (k + 1)..7 {
                a[i][j] -= fac * a[k][j];
            }
            b[i] -= fac * b[k];
        }
    }
    let mut x = [0.0; 7];
    for i in (0..7).rev() {
        let mut s = b[i];
        for j in (i + 1)..7 {
            s -= a[i][j] * x[j];
        }
        x[i] = s / a[i][i];
    }
    x
}

/// Idelchik's perforated-plate loss coefficient (Idelchik, *Handbook of Hydraulic Resistance*, Diagram 8-1, Fried &
/// Idelchik; velocity on the upstream face, Re > 1e5) in its thick-edged form with edge coefficient `tau`:
/// zeta = (0.5 (1 - f)^0.75 + tau (1 - f)^1.375 + (1 - f)^2) / f^2, f the open-area ratio. `tau` falls from about 1.35 for
/// a thin sharp-edged plate to 0 for long holes.
fn idelchik_thick_edge_k(f: f64, tau: f64) -> f64 {
    let omb = 1.0 - f;
    (0.5 * omb.powf(0.75) + tau * omb.powf(1.375) + omb * omb) / (f * f)
}

/// The thin sharp-edged plate (l / d_h < 0.015) of the same diagram, zeta = (0.707 (1 - f)^0.375 + 1 - f)^2 / f^2.
/// Values (3 decimals): 249.517 at f = 0.10, 30.678 at 0.25, 8.758 at 0.40, 2.937 at 0.56. By hand at f = 0.25:
/// 0.75^0.375 = 0.89776, 0.707 x 0.89776 + 0.75 = 1.38471, squared 1.91742, divided by 0.0625 = 30.679.
fn idelchik_thin_plate_k(f: f64) -> f64 {
    let omb = 1.0 - f;
    (0.707 * omb.powf(0.375) + omb).powi(2) / (f * f)
}

#[test]
fn perforated_tile_loss_coefficient_lies_in_idelchik_thick_edge_family() {
    // the thin-plate relation reproduces its published values (guards the reference itself)
    for (f, published) in [(0.10, 249.517), (0.25, 30.678), (0.40, 8.758), (0.56, 2.937)] {
        let thin = idelchik_thin_plate_k(f);
        assert!(rel(thin, published) < 1e-3, "thin-plate relation at f = {f}: {thin} vs published {published}");
    }
    // The model's tile coefficient is the thick-edged form with tau = 1 and no hole friction: it lies between the
    // long-hole limit (tau = 0) and the thin sharp-edged plate, and its implied edge coefficient is exactly 1.
    for f in [0.10, 0.25, 0.40, 0.56] {
        let model = tile_loss_coeff(f);
        let (lo, hi) = (idelchik_thick_edge_k(f, 0.0), idelchik_thin_plate_k(f));
        measure(&format!("tile_k_over_thin_plate_f{:.0}pct", f * 100.0), model / hi, 1.0);
        assert!(lo < model && model < hi, "K({f}) = {model} must lie between tau = 0 ({lo}) and thin plate ({hi})");
        let omb = 1.0 - f;
        let tau = (model * f * f - 0.5 * omb.powf(0.75) - omb * omb) / omb.powf(1.375);
        measure(&format!("tile_implied_tau_f{:.0}pct", f * 100.0), tau, 1.0);
        assert!((tau - 1.0).abs() < 1e-9, "implied edge coefficient at f = {f}: {tau} instead of 1");
        assert!(rel(model, idelchik_thick_edge_k(f, 1.0)) < 1e-12, "K({f}) = {model} vs tau = 1 form");
    }
    // K falls with the open area and vanishes for a fully open tile
    let grid: Vec<f64> = (1..=20).map(|k| 0.05 * k as f64).collect();
    for w in grid.windows(2) {
        let (k0, k1) = (tile_loss_coeff(w[0]), tile_loss_coeff(w[1]));
        assert!(k1 < k0, "K must decrease with f: K({}) = {k0}, K({}) = {k1}", w[0], w[1]);
    }
    assert!(tile_loss_coeff(1.0).abs() < 1e-12, "K(1) = {}", tile_loss_coeff(1.0));
}

#[test]
fn jedec_2r_delphi_live_network_matches_analytic() {
    let p_diss = 45.0;
    let r_jc = 0.8;
    let r_jb = 3.2;
    let c_j = 0.5;
    let t_case = 320.0;
    let t_board = 335.0;

    // Independent closed-form nodal balance: (T_j - T_c)/R_jc + (T_j - T_b)/R_jb = P_diss
    let g_jc = 1.0 / r_jc;
    let g_jb = 1.0 / r_jb;
    let tj_exact = (p_diss + g_jc * t_case + g_jb * t_board) / (g_jc + g_jb);
    let qc_exact = (tj_exact - t_case) * g_jc;
    let qb_exact = (tj_exact - t_board) * g_jb;

    let mut bld = B::new("JEDEC 2R compact thermal model", "");
    let pkg = bld.add(
        "th_delphi",
        "Chip2R",
        160.0,
        0.0,
        &[
            ("mode", ch(DELPHI_MODES[0])),
            ("p_diss", f(FnSpec::Const { v: p_diss })),
            ("c_j", n(c_j)),
            ("T0", n(300.0)),
            ("r_jc", n(r_jc)),
            ("r_jb", n(r_jb)),
        ],
    );
    let cs = bld.add("th_temperature", "TCase", 340.0, -80.0, &[("T", f(FnSpec::Const { v: t_case }))]);
    let bs = bld.add("th_temperature", "TBoard", 340.0, 80.0, &[("T", f(FnSpec::Const { v: t_board }))]);
    bld.con(pkg, "case", cs, "node");
    bld.con(pkg, "board", bs, "node");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 10.0;
    p.study.dt = 0.02;
    p.study.out_dt = 0.1;

    let r = run(&p, 0);

    let tj = last(&r, "Chip2R", "temperature");
    let q_jc = last(&r, "Chip2R [jc]", "heat flow");
    let q_jb = last(&r, "Chip2R [jb]", "heat flow");
    let q_case_sink = last(&r, "TCase", "heat flow out");
    let q_board_sink = last(&r, "TBoard", "heat flow out");

    assert!(
        rel(tj, tj_exact) < 1e-3,
        "2R junction temperature {tj} K vs analytic {tj_exact} K (rel err {:.4e})",
        rel(tj, tj_exact)
    );
    assert!(rel(q_jc, qc_exact) < 1e-3, "2R case heat split {q_jc} W vs analytic {qc_exact} W");
    assert!(rel(q_jb, qb_exact) < 1e-3, "2R board heat split {q_jb} W vs analytic {qb_exact} W");
    assert!(
        rel(q_case_sink + q_board_sink, p_diss) < 1e-3,
        "2R first-law balance: Q_case ({q_case_sink}) + Q_board ({q_board_sink}) vs P_diss ({p_diss} W)"
    );
}

#[test]
fn delphi_7port_star_shunt_live_network_energy_balance() {
    let p_diss = 25.0;
    let c_j = 0.5;
    let t_ti = 305.0;
    let t_bi = 320.0;
    let t_bo = 325.0;
    let t_l = 318.0;

    let mut bld = B::new("DELPHI 7-port star + shunt compact thermal model", "");
    let pkg = bld.add(
        "th_delphi",
        "BGA7",
        160.0,
        0.0,
        &[
            ("mode", ch(DELPHI_MODES[1])),
            ("p_diss", f(FnSpec::Const { v: p_diss })),
            ("c_j", n(c_j)),
            ("T0", n(300.0)),
            ("r_j_ti", n(2.0)),
            ("r_j_to", n(6.0)),
            ("r_j_bi", n(4.0)),
            ("r_j_bo", n(8.0)),
            ("r_j_s", n(12.0)),
            ("r_j_l", n(10.0)),
            ("r_ti_to", n(5.0)),
            ("r_bi_bo", n(7.0)),
            ("r_to_s", n(9.0)),
            ("r_bo_l", n(11.0)),
            ("r_s_l", n(15.0)),
        ],
    );
    // Fix 4 external ports; leave `top_outer` and `sides` floating adiabatic to exercise lateral shunts.
    let bc_ti = bld.add("th_temperature", "T_ti", 340.0, -150.0, &[("T", f(FnSpec::Const { v: t_ti }))]);
    let bc_bi = bld.add("th_temperature", "T_bi", 340.0, -50.0, &[("T", f(FnSpec::Const { v: t_bi }))]);
    let bc_bo = bld.add("th_temperature", "T_bo", 340.0, 50.0, &[("T", f(FnSpec::Const { v: t_bo }))]);
    let bc_l = bld.add("th_temperature", "T_l", 340.0, 150.0, &[("T", f(FnSpec::Const { v: t_l }))]);
    bld.con(pkg, "top_inner", bc_ti, "node");
    bld.con(pkg, "bot_inner", bc_bi, "node");
    bld.con(pkg, "bot_outer", bc_bo, "node");
    bld.con(pkg, "leads", bc_l, "node");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 15.0;
    p.study.dt = 0.05;
    p.study.out_dt = 0.25;

    // Independently assemble and solve the 7x7 nodal conductance system G*T = P from raw resistances
    // Node order: 0=junction, 1=top_inner, 2=top_outer, 3=bot_inner, 4=bot_outer, 5=sides, 6=leads
    let branches: [(usize, usize, f64); 11] = [
        (0, 1, 2.0),  // j-ti
        (0, 2, 6.0),  // j-to
        (0, 3, 4.0),  // j-bi
        (0, 4, 8.0),  // j-bo
        (0, 5, 12.0), // j-s
        (0, 6, 10.0), // j-l
        (1, 2, 5.0),  // ti-to
        (3, 4, 7.0),  // bi-bo
        (2, 5, 9.0),  // to-s
        (4, 6, 11.0), // bo-l
        (5, 6, 15.0), // s-l
    ];
    let mut gmat = [[0.0; 7]; 7];
    let mut rhs = [0.0; 7];
    for &(ia, ib, res) in &branches {
        let g = 1.0 / res;
        gmat[ia][ia] += g;
        gmat[ib][ib] += g;
        gmat[ia][ib] -= g;
        gmat[ib][ia] -= g;
    }
    rhs[0] = p_diss;
    let fixed = [(1usize, "top_inner", t_ti), (3, "bot_inner", t_bi), (4, "bot_outer", t_bo), (6, "leads", t_l)];
    for &(idx, _, t_fix) in &fixed {
        gmat[idx] = [0.0; 7];
        gmat[idx][idx] = 1.0;
        rhs[idx] = t_fix;
    }
    let t_ref = solve_7x7(gmat, rhs);
    let mut net_into = [0.0; 7];
    for &(ia, ib, res) in &branches {
        let q = (t_ref[ia] - t_ref[ib]) / res;
        net_into[ia] -= q;
        net_into[ib] += q;
    }

    let r = run(&p, 0);

    let tj_live = last(&r, "BGA7", "temperature");
    let tj_ref = t_ref[0];
    assert!(
        rel(tj_live, tj_ref) < 2e-3,
        "DELPHI 7-port junction temperature {tj_live} K vs independent 7x7 solve {tj_ref} K"
    );

    // First-law energy conservation across all 4 boundary ports: sum(Q_i) = P_diss (< 0.1%).
    let q_ti = last(&r, "T_ti", "heat flow out");
    let q_bi = last(&r, "T_bi", "heat flow out");
    let q_bo = last(&r, "T_bo", "heat flow out");
    let q_l = last(&r, "T_l", "heat flow out");
    let q_sum = q_ti + q_bi + q_bo + q_l;
    assert!(rel(q_sum, p_diss) < 1e-3, "DELPHI 7-port energy balance: sum(Q_i) = {q_sum} W vs P_diss = {p_diss} W");

    // Verify individual boundary flows and lateral shunt heat spreading match independent 7x7 solve (< 0.2%).
    for ((idx, port, _), q_live) in fixed.iter().zip([q_ti, q_bi, q_bo, q_l]) {
        let q_ref = net_into[*idx];
        assert!(rel(q_live, q_ref) < 2e-3, "DELPHI boundary flow '{port}': live {q_live} W vs ref {q_ref} W");
    }
    let q_shunt_live = last(&r, "BGA7 [ti-to]", "heat flow");
    let q_shunt_ref = (t_ref[1] - t_ref[2]) / 5.0;
    assert!(q_shunt_ref.abs() > 0.1, "expected active shunt heat spreading on ti-to: {q_shunt_ref}");
    assert!(
        rel(q_shunt_live, q_shunt_ref) < 2e-3,
        "DELPHI shunt ti-to heat flow: live {q_shunt_live} W vs ref {q_shunt_ref} W"
    );
}

#[test]
fn datacenter_rack_crac_and_tile_macros_run_cleanly() {
    // 1. Closed-loop data-center model combining `dc_crac_macro`, `dc_perforated_tile_macro`, and `dc_rack_macro`.
    let p_it = 20_000.0;
    let alpha_liq = 0.50; // 10 kW air, 10 kW direct-to-chip liquid
    let delta_t_design = 15.0;
    let t_chw = 280.15;
    let t_liq = 303.15;

    let rack_spec = DcRackSpec {
        name: "DC_Rack".into(),
        p_it: FnSpec::Const { v: p_it },
        p_it_design: p_it,
        airflow_m3s: None,
        delta_t_design,
        alpha_liq,
        c_rack: 2.0e4, // 20 kJ/K -> tau_s = 40 s for crisp steady-state convergence in 400 s
        r_server_air: 0.002,
        r_cold_plate: 0.001,
        ..DcRackSpec::default()
    };
    let q_air_exact = (1.0 - alpha_liq) * p_it;
    let q_liq_exact = alpha_liq * p_it;
    let c_air_exact = q_air_exact / delta_t_design;
    let vdot_exact = c_air_exact / (AIR_RHO_STD * AIR_CP_STD);
    let vdot = dc_rack_airflow_m3s(&rack_spec);
    assert!(rel(vdot, vdot_exact) < 1e-12, "rack airflow {vdot} vs exact {vdot_exact}");

    let tile_area = 0.36;
    let tile_beta = 0.25;
    // The orifice relations below check dP(Q) and Q(dP) with the model's own loss coefficient; K(beta) itself is checked
    // against Idelchik's thick-edged family in `perforated_tile_loss_coefficient_lies_in_idelchik_thick_edge_family`.
    let k_tile_exact = tile_loss_coeff(tile_beta);
    let dp_exact = k_tile_exact * 0.5 * AIR_RHO_STD * (vdot_exact / tile_area).powi(2);
    let tile_spec = DcPerforatedTileSpec {
        name: "DC_Tile".into(),
        area: tile_area,
        open_area_ratio: tile_beta,
        delta_p: dp_exact,
        ..DcPerforatedTileSpec::default()
    };
    assert!(rel(tile_pressure_drop(&tile_spec, vdot_exact), dp_exact) < 1e-12, "orifice dP(Q) mismatch");
    assert!(rel(tile_airflow_from_dp(&tile_spec, dp_exact), vdot_exact) < 1e-12, "orifice Q(dP) mismatch");

    let crac_spec = DcCracSpec {
        name: "DC_CRAC".into(),
        t_sup_set: 285.65,
        t_chw,
        coil_eff: 0.75,
        airflow_m3s: vdot,
        p_fan: 1000.0,
        cop_chiller: 4.0,
        use_fixed_setpoint: false,
        ..DcCracSpec::default()
    };

    let mut p = Project { name: "Data-center closed air loop (CRAC + Tile + Rack)".into(), ..Default::default() };
    p.subs.push(dc_crac_macro(&crac_spec));
    p.subs.push(dc_perforated_tile_macro(&tile_spec));
    p.subs.push(dc_rack_macro(&rack_spec));

    let crac = omp::subassembly::add_instance(&mut p, "DC_CRAC", [0.0, 0.0], Some("CRAC")).unwrap();
    let tile = omp::subassembly::add_instance(&mut p, "DC_Tile", [260.0, 0.0], Some("Tile")).unwrap();
    let rack = omp::subassembly::add_instance(&mut p, "DC_Rack", [520.0, 0.0], Some("Rack")).unwrap();

    let chw = p.add("th_temperature", [0.0, 220.0]);
    p.rename(chw, "CHW");
    p.set(chw, "T", f(FnSpec::Const { v: t_chw }));

    let cdu = p.add("th_temperature", [520.0, 220.0]);
    p.rename(cdu, "CDU_Liq");
    p.set(cdu, "T", f(FnSpec::Const { v: t_liq }));

    // Closed air loop: CRAC.air_supply -> Tile.plenum -> Tile.aisle -> Rack.air_in -> Rack.air_out -> CRAC.air_return.
    p.connect((crac, "air_supply"), (tile, "plenum"));
    p.connect((tile, "aisle"), (rack, "air_in"));
    p.connect((rack, "air_out"), (crac, "air_return"));
    // Chilled-water and liquid cold-plate boundaries.
    p.connect((crac, "chw"), (chw, "node"));
    p.connect((rack, "liquid"), (cdu, "node"));

    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 800.0;
    p.study.dt = 0.5;
    p.study.out_dt = 4.0;

    let r = run(&p, 0);

    // Independent closed-form steady-state energy balance (without calling dc_rack_steady / dc_crac_telemetry):
    // Q_air = 10 kW, Q_liq = 10 kW, P_fan = 1 kW => Q_coil = 11 kW, C_a = 666.67 W/K,
    // G_coil = C_a * 0.75 / 0.25 = 2000 W/K => T_sup = 280.15 + 11000 / 2000 = 285.65 K,
    // T_ret = T_sup + 15.0 = 300.65 K, T_server = T_ret + Q_air * 0.002 = 320.65 K,
    // T_cold_plate = T_liq + Q_liq * 0.001 = 313.15 K, PUE = (20000 + 1000 + 11000 / 4) / 20000 = 1.1875.
    let g_coil_exact = c_air_exact * crac_spec.coil_eff / (1.0 - crac_spec.coil_eff);
    let q_coil_exact = q_air_exact + crac_spec.p_fan;
    let t_sup_exact = t_chw + q_coil_exact / g_coil_exact;
    let t_ret_exact = t_sup_exact + delta_t_design;
    let t_server_exact = t_ret_exact + q_air_exact * rack_spec.r_server_air;
    let t_cold_plate_exact = t_liq + q_liq_exact * rack_spec.r_cold_plate;
    let pue_exact = (p_it + crac_spec.p_fan + q_coil_exact / crac_spec.cop_chiller) / p_it;

    let t_sup_live = last(&r, "CRAC/supply_plenum", "temperature");
    let t_in_live = last(&r, "Rack/intake_air", "temperature");
    let t_out_live = last(&r, "Rack/exhaust_air", "temperature");
    let t_srv_live = last(&r, "Rack/server_mass", "temperature");
    let t_cp_live = last(&r, "Rack/cold_plate", "temperature");
    let q_coil_live = last(&r, "CHW", "heat flow out");
    let q_liq_live = last(&r, "CDU_Liq", "heat flow out");
    let dt_rack_live = t_out_live - t_in_live;
    let pue_live = (p_it + crac_spec.p_fan + q_coil_live / crac_spec.cop_chiller) / p_it;

    assert!(rel(t_sup_live, t_sup_exact) < 2e-3, "CRAC supply temp {t_sup_live} K vs exact {t_sup_exact} K");
    assert!(rel(t_out_live, t_ret_exact) < 2e-3, "rack exhaust temp {t_out_live} K vs exact {t_ret_exact} K");
    assert!(
        (t_in_live - t_sup_live).abs() < 1e-3,
        "adiabatic perforated tile should preserve supply temp: intake {t_in_live} K vs supply {t_sup_live} K"
    );
    assert!(rel(dt_rack_live, delta_t_design) < 2e-3, "rack air delta T {dt_rack_live} K vs design {delta_t_design} K");
    assert!(rel(t_srv_live, t_server_exact) < 2e-3, "server chassis temp {t_srv_live} K vs exact {t_server_exact} K");
    assert!(rel(t_cp_live, t_cold_plate_exact) < 2e-3, "cold-plate temp {t_cp_live} K vs exact {t_cold_plate_exact} K");
    assert!(
        rel(q_coil_live, q_coil_exact) < 2e-3,
        "CRAC coil heat rejection {q_coil_live} W vs exact {q_coil_exact} W"
    );
    assert!(
        rel(q_liq_live, q_liq_exact) < 2e-3,
        "liquid cold-plate heat capture {q_liq_live} W vs exact {q_liq_exact} W"
    );
    assert!(rel(pue_live, pue_exact) < 2e-3, "live facility PUE {pue_live:.5} vs exact {pue_exact:.5}");

    // 2. Parallel raised-floor perforated-tile flow conservation & independent orifice dP(Q) verification.
    let betas = [0.25, 0.40, 0.56];
    let tiles: Vec<DcPerforatedTileSpec> = betas
        .iter()
        .map(|&b| DcPerforatedTileSpec {
            name: format!("Tile_{:.0}pct", b * 100.0),
            open_area_ratio: b,
            ..DcPerforatedTileSpec::default()
        })
        .collect();
    let k_exact: Vec<f64> = betas.iter().map(|&b| tile_loss_coeff(b)).collect();
    assert!(k_exact[0] > k_exact[1] && k_exact[1] > k_exact[2]);

    let total_flow = 2.0;
    let cond_exact: Vec<f64> = tiles.iter().zip(&k_exact).map(|(t, &k)| t.area / k.sqrt()).collect();
    let sum_cond: f64 = cond_exact.iter().sum();
    let dp_plenum_exact = 0.5 * AIR_RHO_STD * (total_flow / sum_cond).powi(2);

    let dist = distribute_tile_flows(total_flow, &tiles, AIR_RHO_STD);
    assert_eq!(dist.len(), 3);
    let q_sum: f64 = dist.iter().map(|d| d.airflow_m3s).sum();
    let f_sum: f64 = dist.iter().map(|d| d.flow_fraction).sum();
    assert!((q_sum - total_flow).abs() < 1e-12, "parallel tile flow conservation: {q_sum} vs {total_flow}");
    assert!((f_sum - 1.0).abs() < 1e-12, "flow fractions sum to {f_sum} != 1");
    for ((spec, &k_ref), (res, &c_ref)) in tiles.iter().zip(&k_exact).zip(dist.iter().zip(&cond_exact)) {
        let q_ref = total_flow * c_ref / sum_cond;
        let dp_ref = k_ref * 0.5 * AIR_RHO_STD * (res.airflow_m3s / spec.area).powi(2);
        assert!(rel(res.airflow_m3s, q_ref) < 1e-12, "{}: flow {} vs exact {q_ref}", spec.name, res.airflow_m3s);
        assert!(
            rel(res.delta_p, dp_plenum_exact) < 1e-12,
            "{}: plenum dP {} vs exact {dp_plenum_exact}",
            spec.name,
            res.delta_p
        );
        assert!(
            rel(dp_ref, dp_plenum_exact) < 1e-12,
            "{}: independent orifice dP(Q) {dp_ref} vs {dp_plenum_exact}",
            spec.name
        );
    }
    assert!(
        dist[0].airflow_m3s < dist[1].airflow_m3s && dist[1].airflow_m3s < dist[2].airflow_m3s,
        "wider open-area tile must pass strictly more flow: {:?}",
        dist.iter().map(|d| d.airflow_m3s).collect::<Vec<_>>()
    );
}


// Merged from thermal/options_thermal.rs
mod merged_delphi_star_option {
    use crate::common::*;

    #[test]
    fn delphi_star_network_settles_at_the_parallel_resistance_temperature() {
        let (p_diss, c_j) = (10.0, 0.5);
        let r = [2.0, 8.0, 4.0, 10.0, 18.0, 12.0];
        let ports = ["top_inner", "top_outer", "bot_inner", "bot_outer", "sides", "leads"];
        let t_k = [300.0, 305.0, 310.0, 315.0, 320.0, 325.0];
        // (kind, key, option)
        let rows = [("th_delphi", "mode", "DELPHI (Star + Shunt)")];
        for (kind, key, option) in rows {
            let mut bld = B::new("DELPHI star", "");
            let pkg = bld.add(
                kind,
                "Pkg",
                160.0,
                0.0,
                &[
                    (key, ch(option)),
                    ("p_diss", f(FnSpec::Const { v: p_diss })),
                    ("c_j", n(c_j)),
                    ("T0", n(300.0)),
                    ("r_j_ti", n(r[0])),
                    ("r_j_to", n(r[1])),
                    ("r_j_bi", n(r[2])),
                    ("r_j_bo", n(r[3])),
                    ("r_j_s", n(r[4])),
                    ("r_j_l", n(r[5])),
                ],
            );
            for (k, port) in ports.iter().enumerate() {
                let bc = bld.add("th_temperature", &format!("T_{port}"), 340.0, -150.0 + 60.0 * k as f32, &[("T", f(FnSpec::Const { v: t_k[k] }))]);
                bld.con(pkg, port, bc, "node");
            }
            let mut p = bld.p;
            p.study.kind = StudyKind::Transient;
            p.study.gravity = [0.0; 3];
            p.study.t_end = 15.0;
            p.study.dt = 0.05;
            p.study.out_dt = 0.25;
            let res = run(&p, 0);
            let g: f64 = r.iter().map(|x| 1.0 / x).sum();
            let t_exact = (p_diss + r.iter().zip(&t_k).map(|(r, t)| t / r).sum::<f64>()) / g;
            let t_live = last(&res, "Pkg", "temperature");
            measure("delphi_star_junction_k", t_live, t_exact);
            // backward Euler with 0.05 s against a time constant of 0.45 s, 33 time constants: settled; the closed form is exact
            assert!((t_live - t_exact).abs() < 1e-3, "{option}: junction {t_live} K against {t_exact} K");
            // the first 2-resistor-like check of the star: the heat leaves through all six branches in proportion to 1 / R_k
            let q_sum: f64 = r.iter().zip(&t_k).map(|(r, t)| (t_live - t) / r).sum();
            assert!((q_sum - p_diss).abs() < 2e-3 * p_diss, "{option}: heat leaving {q_sum} W against P = {p_diss} W");
        }
    }

}
