//! A1-G13a validation: live transient electronics compact thermal models (`th_delphi`:
//! JEDEC JESD51-14 2-Resistor and 7-port JEDEC JEP126 DELPHI star+shunt networks) and
//! closed-loop data-center thermal macros (`dc_rack_macro`, `dc_crac_macro`,
//! `dc_perforated_tile_macro`).
//!
//! Independent references:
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
//!   Verified against exact nodal conductance solution `solve_delphi_steady` ($< 0.2\%$) and
//!   first-law conservation $\sum Q_i = P_{\text{diss}}$ ($< 0.1\%$).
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
//!   $\text{PUE} = (20{,}000 + 1{,}000 + 11{,}000 / 4.0) / 20{,}000 = 1.1875$.
//!   Parallel raised-floor perforated-tile flow distribution conserves total airflow
//!   $\sum \dot{V}_i = \dot{V}_{\text{tot}}$ at uniform plenum pressure $\Delta p$ (ASHRAE TC 9.9 /
//!   Idelchik correlation).

use crate::common::*;
use omp::assemble::P;
use omp::delphi_dc::{
    dc_crac_macro, dc_crac_telemetry, dc_perforated_tile_macro, dc_rack_airflow_m3s, dc_rack_macro,
    dc_rack_steady, distribute_tile_flows, expand_delphi, solve_delphi_steady, tile_airflow_from_dp,
    tile_loss_coeff, tile_pressure_drop, verify_jedec_2r_analytic, DcCracSpec,
    DcPerforatedTileSpec, DcRackSpec, AIR_RHO_STD, DELPHI_MODES,
};
use std::collections::BTreeMap;

#[test]
fn jedec_2r_delphi_live_network_matches_analytic() {
    let p_diss = 45.0;
    let r_jc = 0.8;
    let r_jb = 3.2;
    let c_j = 0.5;
    let t_case = 320.0;
    let t_board = 335.0;

    let (tj_exact, qc_exact, qb_exact) =
        verify_jedec_2r_analytic(p_diss, r_jc, r_jb, t_case, t_board);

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
    assert!(
        rel(q_jc, qc_exact) < 1e-3,
        "2R case heat split {q_jc} W vs analytic {qc_exact} W"
    );
    assert!(
        rel(q_jb, qb_exact) < 1e-3,
        "2R board heat split {q_jb} W vs analytic {qb_exact} W"
    );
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

    // Independent steady nodal conductance solution via `solve_delphi_steady`.
    let delphi_comp = p.comp(pkg).unwrap();
    let exp = expand_delphi(&P { comp: delphi_comp, project: &p, case: 0 }).expect("expand_delphi");
    let fixed_bcs = BTreeMap::from([
        ("top_inner", t_ti),
        ("bot_inner", t_bi),
        ("bot_outer", t_bo),
        ("leads", t_l),
    ]);
    let sol = solve_delphi_steady(&exp, &fixed_bcs, 0.0).expect("solve_delphi_steady");

    let r = run(&p, 0);

    let tj_live = last(&r, "BGA7", "temperature");
    let tj_ref = sol.temps["junction"];
    assert!(
        rel(tj_live, tj_ref) < 2e-3,
        "DELPHI 7-port junction temperature {tj_live} K vs solve_delphi_steady {tj_ref} K"
    );

    // First-law energy conservation across all 4 boundary ports: sum(Q_i) = P_diss (< 0.1%).
    let q_ti = last(&r, "T_ti", "heat flow out");
    let q_bi = last(&r, "T_bi", "heat flow out");
    let q_bo = last(&r, "T_bo", "heat flow out");
    let q_l = last(&r, "T_l", "heat flow out");
    let q_sum = q_ti + q_bi + q_bo + q_l;
    assert!(
        rel(q_sum, p_diss) < 1e-3,
        "DELPHI 7-port energy balance: sum(Q_i) = {q_sum} W vs P_diss = {p_diss} W"
    );

    // Verify individual boundary flows and lateral shunt heat spreading match steady reference (< 0.2%).
    for (port, q_live) in [("top_inner", q_ti), ("bot_inner", q_bi), ("bot_outer", q_bo), ("leads", q_l)] {
        let q_ref = sol.boundary_flows[port];
        assert!(
            rel(q_live, q_ref) < 2e-3,
            "DELPHI boundary flow '{port}': live {q_live} W vs ref {q_ref} W"
        );
    }
    let q_shunt_live = last(&r, "BGA7 [ti-to]", "heat flow");
    let q_shunt_ref = sol.branch_flows["ti-to"];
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
    let vdot = dc_rack_airflow_m3s(&rack_spec);

    let mut tile_spec = DcPerforatedTileSpec {
        name: "DC_Tile".into(),
        area: 0.36,
        open_area_ratio: 0.25,
        ..DcPerforatedTileSpec::default()
    };
    // Size plenum delta_p so the perforated tile passes the exact loop airflow vdot.
    tile_spec.delta_p = tile_pressure_drop(&tile_spec, vdot);
    assert!(
        rel(tile_airflow_from_dp(&tile_spec, tile_spec.delta_p), vdot) < 1e-12,
        "tile pressure drop / airflow roundtrip"
    );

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

    let mut p = Project {
        name: "Data-center closed air loop (CRAC + Tile + Rack)".into(),
        ..Default::default()
    };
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

    // Analytic closed-loop steady state:
    // Q_air = 10 kW, P_fan = 1 kW => Q_coil = 11 kW, G_coil = C_a * 0.75 / 0.25 = 2000 W/K
    // => T_sup = 280.15 + 11000 / 2000 = 285.65 K, T_ret = T_sup + 15.0 = 300.65 K.
    let c_air = crac_spec.rho_air * crac_spec.cp_air * vdot;
    let g_coil = c_air * crac_spec.coil_eff / (1.0 - crac_spec.coil_eff);
    let q_air_exact = (1.0 - alpha_liq) * p_it;
    let q_liq_exact = alpha_liq * p_it;
    let q_coil_exact = q_air_exact + crac_spec.p_fan;
    let t_sup_exact = t_chw + q_coil_exact / g_coil;
    let rack_ref = dc_rack_steady(&rack_spec, t_sup_exact, t_liq, 0.0);
    let crac_ref = dc_crac_telemetry(&crac_spec, rack_ref.t_air_out, p_it);

    let t_sup_live = last(&r, "CRAC/supply_plenum", "temperature");
    let t_in_live = last(&r, "Rack/intake_air", "temperature");
    let t_out_live = last(&r, "Rack/exhaust_air", "temperature");
    let t_srv_live = last(&r, "Rack/server_mass", "temperature");
    let t_cp_live = last(&r, "Rack/cold_plate", "temperature");
    let q_coil_live = last(&r, "CHW", "heat flow out");
    let q_liq_live = last(&r, "CDU_Liq", "heat flow out");
    let dt_rack_live = t_out_live - t_in_live;
    let pue_live = (p_it + crac_spec.p_fan + q_coil_live / crac_spec.cop_chiller) / p_it;

    assert!(
        rel(t_sup_live, crac_ref.t_supply) < 2e-3,
        "CRAC supply temp {t_sup_live} K vs analytic {} K",
        crac_ref.t_supply
    );
    assert!(
        (t_in_live - t_sup_live).abs() < 1e-3,
        "adiabatic perforated tile should preserve supply temp: intake {t_in_live} K vs supply {t_sup_live} K"
    );
    assert!(
        rel(dt_rack_live, rack_ref.delta_t_air) < 2e-3,
        "rack air delta T {dt_rack_live} K vs design {} K",
        rack_ref.delta_t_air
    );
    assert!(
        rel(t_srv_live, rack_ref.t_server) < 2e-3,
        "server chassis temp {t_srv_live} K vs analytic {} K",
        rack_ref.t_server
    );
    assert!(
        rel(t_cp_live, rack_ref.t_cold_plate) < 2e-3,
        "cold-plate temp {t_cp_live} K vs analytic {} K",
        rack_ref.t_cold_plate
    );
    assert!(
        rel(q_coil_live, q_coil_exact) < 2e-3,
        "CRAC coil heat rejection {q_coil_live} W vs analytic {q_coil_exact} W"
    );
    assert!(
        rel(q_liq_live, q_liq_exact) < 2e-3,
        "liquid cold-plate heat capture {q_liq_live} W vs analytic {q_liq_exact} W"
    );
    assert!(
        rel(pue_live, crac_ref.pue) < 2e-3,
        "live facility PUE {pue_live:.5} vs telemetry {:.5} (exact 1.1875)",
        crac_ref.pue
    );

    // 2. Parallel raised-floor perforated-tile flow conservation & ASHRAE TC 9.9 / Idelchik pressure balance.
    let tiles = vec![
        DcPerforatedTileSpec { name: "Tile_25pct".into(), open_area_ratio: 0.25, ..DcPerforatedTileSpec::default() },
        DcPerforatedTileSpec { name: "Tile_40pct".into(), open_area_ratio: 0.40, ..DcPerforatedTileSpec::default() },
        DcPerforatedTileSpec { name: "Tile_56pct".into(), open_area_ratio: 0.56, ..DcPerforatedTileSpec::default() },
    ];
    assert!(tile_loss_coeff(0.25) > tile_loss_coeff(0.40));
    assert!(tile_loss_coeff(0.40) > tile_loss_coeff(0.56));

    let total_flow = 2.0;
    let dist = distribute_tile_flows(total_flow, &tiles, AIR_RHO_STD);
    assert_eq!(dist.len(), 3);
    let q_sum: f64 = dist.iter().map(|d| d.airflow_m3s).sum();
    let f_sum: f64 = dist.iter().map(|d| d.flow_fraction).sum();
    assert!((q_sum - total_flow).abs() < 1e-12, "parallel tile flow conservation: {q_sum} vs {total_flow}");
    assert!((f_sum - 1.0).abs() < 1e-12, "flow fractions sum to {f_sum} != 1");
    for (spec, res) in tiles.iter().zip(&dist) {
        let dp_check = tile_pressure_drop(spec, res.airflow_m3s);
        assert!(
            (dp_check - res.delta_p).abs() < 1e-12,
            "{}: pressure drop {dp_check} Pa vs common plenum {} Pa",
            spec.name,
            res.delta_p
        );
    }
    assert!(
        dist[0].airflow_m3s < dist[1].airflow_m3s && dist[1].airflow_m3s < dist[2].airflow_m3s,
        "wider open-area tile must pass strictly more flow: {:?}",
        dist.iter().map(|d| d.airflow_m3s).collect::<Vec<_>>()
    );
}
