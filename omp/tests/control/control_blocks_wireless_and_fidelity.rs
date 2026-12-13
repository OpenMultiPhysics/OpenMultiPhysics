//! Control block validation: live wired control / signal / wireless bus / LUT / state-space closed-loop
//! transient control, 3-phase grid fault LVRT + SRF-PLL + Clarke-Park (`dq0`) tracking, and
//! per-case swappable-fidelity subassemblies.
//!
//! Independent references:
//! * Closed-loop thermal plant (`wired_filter_delay_statespace_and_lut_end_to_end`):
//!   Thermal mass $C = 100\text{ J/K}$ with conductance $G = 10\text{ W/K}$ to $T_{\text{amb}} = 300\text{ K}$
//!   and LUT feedback law $P(\Delta T) = 400 - 10\,\Delta T$ [W] (from `Project::tables["heater_lut"]`).
//!   At steady state, all unity-DC-gain dynamic blocks (`ctl_filter` LP1 $\tau = 0.5\text{ s}$,
//!   `ctl_delay` $\tau = 0.2\text{ s}$, `ctl_state_space` $\dot{x} = -5x + 5u$, `ctl_rate_limit`,
//!   `ctl_saturate` $[0, 300]\text{ W}$) pass the equilibrium signal unchanged, yielding
//!   $G\,\Delta T^* = 400 - 10\,\Delta T^* \implies \Delta T^* = 20\text{ K}$,
//!   $T_{\text{tank}}^* = 320.0\text{ K}$, $P^* = 200.0\text{ W}$.
//!   Closed-loop time constant $\tau_{\text{cl}} \approx C / (G + 10) = 5\text{ s}$; at $t = 50\text{ s}$
//!   ($10\tau_{\text{cl}}$), finite-horizon residual $e^{-10} < 5 \times 10^{-5}$.
//! * 3-phase LVRT + SRF-PLL + `dq0` (`grid_fault_pll_and_dq0_lvrt`):
//!   Balanced 60 Hz positive-sequence source $V_{\text{peak}} = 325\text{ V}$ with a 50% voltage sag
//!   ($v_{\text{rem}} = 0.5 \implies v_d = 162.5\text{ V}$) on $t \in [0.15, 0.30]\text{ s}$.
//!   Normalized SRF-PLL ($K_p = 180$, $K_i = 16000 \implies \omega_n \approx 126.5\text{ rad/s}$,
//!   $\zeta \approx 0.71$, 2% settling $\approx 44\text{ ms}$) locks to $60.0\text{ Hz}$ ($< 0.1\text{ Hz}$),
//!   regulating $v_q \to 0$ and tracking $v_d = 325\text{ V} \to 162.5\text{ V} \to 325\text{ V}$.
//! * Swappable-fidelity thermal subassembly (`swappable_fidelity_subassembly_per_case`):
//!   `"default"` (detailed 2-node series RC: $R_1 = R_2 = 0.5\text{ K/W}$) and `"lumped"` (1-node
//!   fast RC: $R_{\text{eq}} = 1.0\text{ K/W}$) both have total resistance $R_{\text{tot}} = 1.0\text{ K/W}$.
//!   Under $P = 50\text{ W}$ to $T_{\text{sink}} = 300\text{ K}$, exact steady-state hot-side
//!   temperature is $T_{\text{hot}}^* = 300 + 50 \times 1.0 = 350.0\text{ K}$ (and detailed midpoint
//!   $T_{\text{mid}}^* = 325.0\text{ K}$).

use crate::common::*;
use omp::control_blocks::{SubVariant, SwappableFidelitySpec};
use omp::library::Side;
use omp::materials::{TableAsset, TableExtrap, TableInterp};
use omp::model::{Case, ChoiceCaseParam, Component, Connection, InterfaceRef};
use omp::subassembly::{SubDef, SubPort};
use std::collections::BTreeMap;

fn make_inner_comp(id: u32, kind: &str, name: &str, pos: [f32; 2], params: &[(&str, Value)]) -> Component {
    Component {
        id,
        kind: kind.into(),
        name: name.into(),
        pos,
        params: params.iter().map(|(k, v)| ((*k).into(), v.clone())).collect(),
        note: String::new(),
        legacy_fe: None,
        interface_places: BTreeMap::new(),
        size: None,
        image: None,
        units: BTreeMap::new(),
        fn_exprs: BTreeMap::new(),
        sub: None,
        geom: None,
        mag_regions: None,
        material: None,
        table_links: Default::default(),
        cad_link: None,
    }
}

fn wire_inner(a: u32, ai: &str, b: u32, bi: &str) -> Connection {
    Connection {
        a: InterfaceRef { comp: a, interface: ai.into() },
        b: InterfaceRef { comp: b, interface: bi.into() },
        pts: vec![],
        ends: None,
        auto_sides: true,
        free_segs: vec![],
    }
}

#[test]
fn wired_filter_delay_statespace_and_lut_end_to_end() {
    let mut bld = B::new("Closed-loop wired + wireless control", "");

    // Thermal plant: C = 100 J/K, G = 10 W/K to 300 K ambient, heater driven by ctl_actuator.
    let tank = bld.add("th_mass", "Tank", 0.0, 0.0, &[("c", n(100.0)), ("T0", n(300.0))]);
    let loss = bld.add(
        "th_conduction",
        "Loss",
        160.0,
        0.0,
        &[("mode", ch("Thermal conductance")), ("g", n(10.0))],
    );
    let amb = bld.add("th_temperature", "Amb", 320.0, 0.0, &[("T", f(FnSpec::Const { v: 300.0 }))]);
    let heater = bld.add("th_heat_source", "Heater", -160.0, 0.0, &[("P", f(FnSpec::Const { v: 0.0 }))]);
    bld.con(tank, "node", loss, "a");
    bld.con(loss, "b", amb, "node");
    bld.con(heater, "node", tank, "node");

    // Wired + wireless control chain:
    // Sensor (T - 300) -> LP1 (tau=0.5s) -> Delay (tau=0.2s) -> WirelessTx("dt_meas")
    //   ~> WirelessRx("dt_meas") -> Lut1d("heater_lut") -> StateSpace(tau=0.2s, DC=1)
    //   -> RateLimit(+-100 W/s) -> Saturate([0, 300] W) -> Actuator("Heater | P").
    let sens = bld.add(
        "ctl_sensor",
        "TempSens",
        0.0,
        160.0,
        &[
            ("meas", Value::Text("Tank | temperature".into())),
            ("scale", n(1.0)),
            ("offset", n(-300.0)),
            ("default_val", n(0.0)),
        ],
    );
    let lp1 = bld.add(
        "ctl_filter",
        "LP1",
        140.0,
        160.0,
        &[
            ("filter_type", ch("1st-order LP")),
            ("tau", n(0.5)),
            ("gain", n(1.0)),
            ("y0", n(0.0)),
        ],
    );
    let delay = bld.add(
        "ctl_delay",
        "Delay",
        280.0,
        160.0,
        &[("tau", n(0.2)), ("y0", n(0.0))],
    );
    let tx = bld.add(
        "ctl_wireless_tx",
        "Tx",
        420.0,
        160.0,
        &[("tag", Value::Text("dt_meas".into()))],
    );
    let rx = bld.add(
        "ctl_wireless_rx",
        "Rx",
        0.0,
        300.0,
        &[("tag", Value::Text("dt_meas".into())), ("default_val", n(0.0))],
    );
    let lut = bld.add(
        "ctl_lut1d",
        "PowerMap",
        140.0,
        300.0,
        &[("table", Value::Text("heater_lut".into())), ("extrap", ch("Clamp"))],
    );
    let ss = bld.add(
        "ctl_state_space",
        "SS",
        280.0,
        300.0,
        &[
            ("a_mat", Value::Text("-5".into())),
            ("b_mat", Value::Text("5".into())),
            ("c_mat", Value::Text("1".into())),
            ("d_mat", Value::Text("0".into())),
            ("x0", Value::Text("0".into())),
            ("method", ch("RK4")),
        ],
    );
    let slew = bld.add(
        "ctl_rate_limit",
        "Slew",
        420.0,
        300.0,
        &[
            ("du_pos", n(100.0)),
            ("du_neg", n(-100.0)),
            ("y0", n(0.0)),
            ("init_from_input", b(false)),
        ],
    );
    let sat = bld.add(
        "ctl_saturate",
        "Sat",
        560.0,
        300.0,
        &[("u_min", n(0.0)), ("u_max", n(300.0)), ("knee", n(0.0))],
    );
    let act = bld.add(
        "ctl_actuator",
        "Act",
        700.0,
        300.0,
        &[
            ("target", Value::Text("Heater | P".into())),
            ("scale", n(1.0)),
            ("offset", n(0.0)),
            ("u_min", n(0.0)),
            ("u_max", n(500.0)),
        ],
    );

    bld.con(sens, "out", lp1, "in");
    bld.con(lp1, "out", delay, "in");
    bld.con(delay, "out", tx, "in");
    // Wireless hop: Tx("dt_meas") ~> Rx("dt_meas") (no physical wire).
    bld.con(rx, "out", lut, "in1");
    bld.con(lut, "out", ss, "in1");
    bld.con(ss, "out1", slew, "in");
    bld.con(slew, "out", sat, "in");
    bld.con(sat, "out", act, "in");

    let mut p = bld.p;
    p.tables.push(
        TableAsset::new_1d(
            "heater_lut",
            "dT",
            "K",
            vec![0.0, 20.0, 40.0],
            vec![400.0, 200.0, 0.0],
            "W",
            TableInterp::Linear,
            TableExtrap::Clamp,
        )
        .unwrap(),
    );
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 50.0;
    p.study.dt = 0.05;
    p.study.out_dt = 0.05;

    let r = run(&p, 0);

    // 1. Wireless bus equality: acyclic topological sort ensures Rx.out == Tx.tx at every sample.
    let tx_ch = channel(&r, "Tx", "tx");
    let rx_ch = channel(&r, "Rx", "out");
    assert_eq!(tx_ch.len(), rx_ch.len());
    for (k, (vt, vr)) in tx_ch.iter().zip(&rx_ch).enumerate() {
        assert!(
            (vt - vr).abs() < 1e-12,
            "wireless bus mismatch at sample {k}: Tx={vt} vs Rx={vr}"
        );
    }

    // 1b. Transport delay (tau = 0.2 s, y0 = 0): strictly zero for t < 0.2 s, and equals LP1(t - 0.2 s) thereafter.
    let sens_ch = channel(&r, "TempSens", "out");
    let lp1_ch = channel(&r, "LP1", "out");
    let delay_ch = channel(&r, "Delay", "out");
    let ss_ch = channel(&r, "SS", "out1");
    let mut n_pre_delay = 0usize;
    for (k, &t) in r.time.iter().enumerate() {
        if t < 0.2 - 1e-9 {
            assert!(
                delay_ch[k].abs() < 1e-12,
                "Delay.out must equal y0 = 0 for t = {t} s < 0.2 s, got {}",
                delay_ch[k]
            );
            n_pre_delay += 1;
        }
    }
    assert!(n_pre_delay >= 4, "expected >= 4 samples before tau = 0.2 s, got {n_pre_delay}");
    for t_chk in [0.5, 1.0, 2.0, 5.0] {
        let k_now = index_at_time(&r.time, t_chk);
        let k_lag = index_at_time(&r.time, t_chk - 0.2);
        assert!(
            (delay_ch[k_now] - lp1_ch[k_lag]).abs() < 1e-5,
            "Delay.out({t_chk}) = {} vs LP1.out({}) = {}",
            delay_ch[k_now],
            t_chk - 0.2,
            lp1_ch[k_lag]
        );
    }

    // 1c. Early transient milestones for SS (tau = 0.2 s, exact step 400*(1 - exp(-5*t)) while Delay.out ≈ 0)
    // and LP1 (tau = 0.5 s lags rising TempSens).
    for t_chk in [0.25, 0.5] {
        let k = index_at_time(&r.time, t_chk);
        // Control blocks are sampled at t0 = t - dt at the start of each macro step before physics advances.
        let t_ctl = (r.time[k] - p.study.dt).max(0.0);
        let ss_ref = 400.0 * (1.0 - (-5.0 * t_ctl).exp());
        assert!(
            rel(ss_ch[k], ss_ref) < 0.02,
            "SS.out1({} s, t_ctl={t_ctl} s) = {:.3} W vs 400*(1 - exp(-5*t_ctl)) = {ss_ref:.3} W",
            r.time[k],
            ss_ch[k]
        );
    }
    for t_chk in [1.0, 2.0] {
        let k = index_at_time(&r.time, t_chk);
        assert!(
            lp1_ch[k] > 0.0 && lp1_ch[k] < 0.75 * sens_ch[k],
            "LP1(tau=0.5 s) should lag rising TempSens at t = {t_chk} s: LP1={}, TempSens={}",
            lp1_ch[k],
            sens_ch[k]
        );
    }

    // 2. Saturation and rate-limit bounds hold across the entire transient.
    let sat_ch = channel(&r, "Sat", "out");
    let slew_ch = channel(&r, "Slew", "out");
    for (k, &v) in sat_ch.iter().enumerate() {
        assert!(v >= -1e-12 && v <= 300.0 + 1e-12, "Sat out of [0, 300] at sample {k}: {v}");
    }
    for k in 1..slew_ch.len() {
        let dt_samp = r.time[k] - r.time[k - 1];
        let rate = (slew_ch[k] - slew_ch[k - 1]).abs() / dt_samp;
        assert!(rate <= 100.0 + 1e-4, "RateLimit exceeded 100 W/s at sample {k}: {rate}");
    }
    // Verify saturation actually engaged during initial ramp (demand 400 W clamped at 300 W).
    let sat_peak = sat_ch.iter().copied().fold(0.0, f64::max);
    assert!(sat_peak > 250.0, "expected startup ramp to exercise saturation near 300 W, peak={sat_peak}");

    // 3. Closed-loop steady-state convergence: T_tank = 320 K, P = 200 W.
    let t_end_val = last(&r, "Tank", "temperature");
    let p_cmd_end = last(&r, "Act", "command");
    let lut_end = last(&r, "PowerMap", "out");
    let ss_end = last(&r, "SS", "out1");
    assert!(
        (t_end_val - 320.0).abs() < 0.05,
        "steady-state Tank temperature {t_end_val} K vs exact 320.0 K"
    );
    assert!(
        (p_cmd_end - 200.0).abs() < 0.5,
        "steady-state Actuator command {p_cmd_end} W vs exact 200.0 W"
    );
    assert!(
        (lut_end - 200.0).abs() < 0.5 && (ss_end - 200.0).abs() < 0.5,
        "steady-state LUT ({lut_end} W) / StateSpace ({ss_end} W) vs exact 200.0 W"
    );
}

#[test]
fn grid_fault_pll_and_dq0_lvrt() {
    let mut bld = B::new("3-phase grid fault LVRT + PLL + dq0", "");

    // Inert 1-DOF shaft provides a Chrono time-stepping clock alongside the pure signal graph.
    bld.add("shaft", "Clock", 0.0, 220.0, &[("inertia", n(1.0))]);

    let v_peak = 325.0;
    let grid = bld.add(
        "ctl_grid_fault",
        "Grid",
        0.0,
        0.0,
        &[
            ("v_peak", n(v_peak)),
            ("freq", n(60.0)),
            ("phase0_deg", n(25.0)),
            ("t_fault", n(0.15)),
            ("t_clear", n(0.30)),
            ("v_rem", n(0.5)),
            ("v_neg", n(0.0)),
            ("phase_jump_deg", n(0.0)),
        ],
    );
    let pll = bld.add(
        "ctl_pll",
        "PLL",
        220.0,
        0.0,
        &[
            ("f_nom", n(59.5)),
            ("kp", n(180.0)),
            ("ki", n(16000.0)),
            ("normalize", b(true)),
            ("v_min", n(1e-3)),
            ("f_min", n(40.0)),
            ("f_max", n(80.0)),
            ("theta0", n(0.0)),
        ],
    );
    let dq0 = bld.add(
        "ctl_dq0",
        "DQ0",
        440.0,
        0.0,
        &[
            ("mode", ch("abc -> dq0")),
            ("scaling", ch("Amplitude-invariant")),
        ],
    );

    bld.con(grid, "va", pll, "va");
    bld.con(grid, "vb", pll, "vb");
    bld.con(grid, "vc", pll, "vc");
    bld.con(grid, "va", dq0, "in1");
    bld.con(grid, "vb", dq0, "in2");
    bld.con(grid, "vc", dq0, "in3");
    bld.con(pll, "theta", dq0, "theta");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 0.45;
    p.study.dt = 2e-4;
    p.study.out_dt = 1e-3;

    let r = run(&p, 0);
    let freq = channel(&r, "PLL", "freq");
    let pll_vd = channel(&r, "PLL", "vd");
    let pll_vq = channel(&r, "PLL", "vq");
    let dq_d = channel(&r, "DQ0", "out1");
    let dq_q = channel(&r, "DQ0", "out2");
    let dq_0 = channel(&r, "DQ0", "out3");
    let fault = channel(&r, "Grid", "fault_active");

    // Pre-fault steady lock (t in [0.10, 0.14] s): 60 Hz (< 0.1 Hz), vd = 325 V, vq -> 0.
    let i_pre = index_at_time(&r.time, 0.12);
    assert!(fault[i_pre] < 0.5, "fault should be inactive pre-fault");
    assert!(
        (freq[i_pre] - 60.0).abs() < 0.1,
        "pre-fault PLL frequency {} Hz vs 60.0 Hz",
        freq[i_pre]
    );
    assert!(
        (pll_vd[i_pre] - v_peak).abs() < 1.0 && (dq_d[i_pre] - v_peak).abs() < 1.0,
        "pre-fault vd: PLL={}, DQ0={} vs {v_peak} V",
        pll_vd[i_pre],
        dq_d[i_pre]
    );
    assert!(
        pll_vq[i_pre].abs() < 1.0 && dq_q[i_pre].abs() < 1.0,
        "pre-fault vq did not regulate to 0: PLL={}, DQ0={}",
        pll_vq[i_pre],
        dq_q[i_pre]
    );
    assert!(dq_0[i_pre].abs() < 1e-9, "balanced 3-phase zero-sequence v0 = {}", dq_0[i_pre]);

    // Mid-fault 50% LVRT sag (t = 0.24 s inside [0.15, 0.30] s): vd = 162.5 V, freq stays locked at 60 Hz, vq -> 0.
    let i_sag = index_at_time(&r.time, 0.24);
    let v_sag = 0.5 * v_peak;
    assert!(fault[i_sag] > 0.5, "fault_active should be 1 during fault window");
    assert!(
        (freq[i_sag] - 60.0).abs() < 0.1,
        "during-fault PLL frequency {} Hz vs 60.0 Hz",
        freq[i_sag]
    );
    assert!(
        (pll_vd[i_sag] - v_sag).abs() < 1.0 && (dq_d[i_sag] - v_sag).abs() < 1.0,
        "50% sag vd: PLL={}, DQ0={} vs {v_sag} V",
        pll_vd[i_sag],
        dq_d[i_sag]
    );
    assert!(
        pll_vq[i_sag].abs() < 1.0 && dq_q[i_sag].abs() < 1.0,
        "during-fault vq: PLL={}, DQ0={}",
        pll_vq[i_sag],
        dq_q[i_sag]
    );

    // Post-fault recovery (t = 0.42 s after t_clear = 0.30 s): vd returns to 325 V, freq = 60 Hz, vq -> 0.
    let i_rec = index_at_time(&r.time, 0.42);
    assert!(fault[i_rec] < 0.5, "fault_active should clear after 0.30 s");
    assert!(
        (freq[i_rec] - 60.0).abs() < 0.1,
        "post-fault PLL frequency {} Hz vs 60.0 Hz",
        freq[i_rec]
    );
    assert!(
        (dq_d[i_rec] - v_peak).abs() < 1.0 && dq_q[i_rec].abs() < 1.0,
        "post-fault dq recovery: vd={}, vq={} vs ({v_peak}, 0)",
        dq_d[i_rec],
        dq_q[i_rec]
    );
    // DQ0 block wired to PLL.theta must match PLL's internal dq projection identically.
    assert!(
        (dq_d[i_sag] - pll_vd[i_sag]).abs() < 1e-9 && (dq_q[i_sag] - pll_vq[i_sag]).abs() < 1e-9,
        "DQ0 vs PLL dq mismatch"
    );
}

#[test]
fn swappable_fidelity_subassembly_per_case() {
    // Base "default" variant: detailed 2-node thermal RC (R1 = 0.5 K/W + R2 = 0.5 K/W = 1.0 K/W).
    let detailed_comps = vec![
        make_inner_comp(1, "th_mass", "Entry", [-160.0, 0.0], &[("c", n(20.0)), ("T0", n(300.0))]),
        make_inner_comp(2, "th_conduction", "R1", [-80.0, 0.0], &[("mode", ch("Thermal resistance")), ("r", n(0.5))]),
        make_inner_comp(3, "th_mass", "Mid", [0.0, 0.0], &[("c", n(20.0)), ("T0", n(300.0))]),
        make_inner_comp(4, "th_conduction", "R2", [80.0, 0.0], &[("mode", ch("Thermal resistance")), ("r", n(0.5))]),
        make_inner_comp(5, "th_mass", "Exit", [160.0, 0.0], &[("c", n(10.0)), ("T0", n(300.0))]),
    ];
    let detailed_conns = vec![
        wire_inner(1, "node", 2, "a"),
        wire_inner(2, "b", 3, "node"),
        wire_inner(3, "node", 4, "a"),
        wire_inner(4, "b", 5, "node"),
    ];
    let detailed_ports = vec![
        SubPort { name: "in".into(), comp: 1, interface: "node".into(), side: Some(Side::Left) },
        SubPort { name: "out".into(), comp: 5, interface: "node".into(), side: Some(Side::Right) },
    ];

    // Fast "lumped" variant: single 1-node thermal RC with identical total resistance R_eq = 1.0 K/W.
    let lumped_variant = SubVariant {
        description: "Fast 1-node lumped thermal RC".into(),
        components: vec![
            make_inner_comp(1, "th_mass", "Bulk", [-100.0, 0.0], &[("c", n(40.0)), ("T0", n(300.0))]),
            make_inner_comp(2, "th_conduction", "R_eq", [0.0, 0.0], &[("mode", ch("Thermal resistance")), ("r", n(1.0))]),
            make_inner_comp(3, "th_mass", "Exit", [100.0, 0.0], &[("c", n(10.0)), ("T0", n(300.0))]),
        ],
        connections: vec![wire_inner(1, "node", 2, "a"), wire_inner(2, "b", 3, "node")],
        notes: vec![],
        next_id: 4,
        ports: vec![
            SubPort { name: "in".into(), comp: 1, interface: "node".into(), side: Some(Side::Left) },
            SubPort { name: "out".into(), comp: 3, interface: "node".into(), side: Some(Side::Right) },
        ],
        params: vec![],
    };

    let mut variants = BTreeMap::new();
    variants.insert("lumped".into(), lumped_variant);

    let fid_spec = SwappableFidelitySpec {
        default_fidelity: String::new(),
        variants: variants.clone(),
    };
    assert!(
        fid_spec.check_port_compatibility(&detailed_ports).is_empty(),
        "swappable variants must expose matching boundary ports"
    );

    let sub_def = SubDef {
        name: "ThermalBlock".into(),
        description: "Swappable-fidelity thermal RC subassembly".into(),
        components: detailed_comps,
        connections: detailed_conns,
        notes: vec![],
        next_id: 6,
        ports: detailed_ports,
        params: vec![],
        default_fidelity: String::new(),
        variants,
    };

    // Assemble top-level project switching fidelity via Case Setup choice param `[fid]`.
    let mut bld = B::new("Swappable fidelity thermal RC", "");
    let heater = bld.add("th_heat_source", "Heater", -220.0, 0.0, &[("P", f(FnSpec::Const { v: 50.0 }))]);
    let hot = bld.add("th_mass", "HotSide", -60.0, 0.0, &[("c", n(1.0)), ("T0", n(300.0))]);
    let sink = bld.add("th_temperature", "Sink", 380.0, 0.0, &[("T", f(FnSpec::Const { v: 300.0 }))]);
    bld.con(heater, "node", hot, "node");

    let mut p = bld.p;
    p.subs.push(sub_def);
    let blk = omp::subassembly::add_instance(&mut p, "ThermalBlock", [160.0, 0.0], Some("Block"))
        .expect("add ThermalBlock instance");
    p.set(blk, "fidelity", Value::Param("fid".into()));
    p.connect((hot, "node"), (blk, "in"));
    p.connect((blk, "out"), (sink, "node"));

    p.cases.cases = vec![
        Case { name: "Detailed 2-node".into(), active: true },
        Case { name: "Lumped 1-node".into(), active: true },
    ];
    p.cases.choice_params.push(ChoiceCaseParam {
        name: "fid".into(),
        description: "Thermal subassembly fidelity".into(),
        options: vec!["default".into(), "lumped".into()],
        values: vec!["default".into(), "lumped".into()],
    });

    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 400.0;
    p.study.dt = 0.5;
    p.study.out_dt = 2.0;

    // 1. Verify Case 0 and Case 1 flatten to distinct topologies.
    let flat0 = omp::subassembly::flatten_for_case(&p, 0).expect("flatten Case 0");
    let flat1 = omp::subassembly::flatten_for_case(&p, 1).expect("flatten Case 1");
    assert_ne!(
        flat0.project.components.len(),
        flat1.project.components.len(),
        "Case 0 (detailed) and Case 1 (lumped) must resolve different component counts"
    );
    assert!(flat0.project.components.iter().any(|c| c.name == "Block/Mid"));
    assert!(!flat1.project.components.iter().any(|c| c.name == "Block/Mid"));
    assert!(flat1.project.components.iter().any(|c| c.name == "Block/Bulk"));

    // 2. Run both cases via `omp::run::run_case` and verify both transient separation and steady-state ΔT (< 0.5% of ΔT).
    let r0 = run(&p, 0);
    let r1 = run(&p, 1);

    // Early transient (t = 20 s): detailed 2-node (21 J/K entry node) heats faster than lumped 1-node (41 J/K bulk).
    let hot_0 = channel(&r0, "HotSide", "temperature");
    let hot_1 = channel(&r1, "HotSide", "temperature");
    let k20_0 = index_at_time(&r0.time, 20.0);
    let k20_1 = index_at_time(&r1.time, 20.0);
    let t_lump_exact_20 = 300.0 + 50.0 * (1.0 - (-r1.time[k20_1] / 41.0).exp());
    assert!(
        (hot_1[k20_1] - t_lump_exact_20).abs() < 0.5,
        "Lumped transient HotSide(20 s) = {:.3} K vs exact 1-node {t_lump_exact_20:.3} K",
        hot_1[k20_1]
    );
    assert!(
        hot_0[k20_0] - hot_1[k20_1] > 5.0,
        "Detailed HotSide(20 s) = {:.3} K should lead lumped {:.3} K by > 5 K during startup",
        hot_0[k20_0],
        hot_1[k20_1]
    );

    let t_hot_0 = *hot_0.last().unwrap();
    let t_hot_1 = *hot_1.last().unwrap();
    let t_mid_0 = last(&r0, "Block/Mid", "temperature");
    let dt_hot_exact = 50.0; // P (50 W) * R_tot (1.0 K/W)
    let dt_mid_exact = 25.0; // P (50 W) * R2 (0.5 K/W)

    // Compare temperature rise ΔT = T - 300 K within 0.5% (0.25 K on HotSide, 0.125 K on Mid)
    assert!(
        rel(t_hot_0 - 300.0, dt_hot_exact) < 0.005,
        "Case 0 detailed steady ΔT_hot = {:.4} K vs exact {dt_hot_exact} K",
        t_hot_0 - 300.0
    );
    assert!(
        rel(t_hot_1 - 300.0, dt_hot_exact) < 0.005,
        "Case 1 lumped steady ΔT_hot = {:.4} K vs exact {dt_hot_exact} K",
        t_hot_1 - 300.0
    );
    assert!(
        (t_hot_0 - t_hot_1).abs() < 0.25,
        "Case 0 ({t_hot_0:.4} K) vs Case 1 ({t_hot_1:.4} K) steady-state diff exceeds 0.25 K"
    );
    assert!(
        rel(t_mid_0 - 300.0, dt_mid_exact) < 0.005,
        "Case 0 detailed midpoint steady ΔT_mid = {:.4} K vs exact {dt_mid_exact} K",
        t_mid_0 - 300.0
    );
}
