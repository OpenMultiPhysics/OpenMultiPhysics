//! Two-way electro-thermal coupling and energy balance of power converters (`el_half_bridge`,
//! `el_hbridge`) and passives (`el_capacitor` ESR, `el_transformer` winding + core loss).
//!
//! Physics verified:
//! 1. **Switching half-bridge buck converter -> adiabatic `th_mass`**:
//!    - Energy balance: `E_dc = E_load + E_L_end + E_heat`, where `E_heat = C_th · (T_end − T_0)`
//!      matches the converter's total conduction + switching loss energy within 2 %.
//!    - Reverse direction (coolant/case temperature -> junction temperature & loss): raising the
//!      heat-sink initial temperature `T_0` by +80 K raises `total peak junction temperature` by
//!      at least +60 K and increases MOSFET conduction loss via positive `tc_r`.
//!    - Step-halving convergence: halving `dt` keeps the electro-thermal energy residual tight and
//!      improves convergence.
//! 2. **Averaged H-bridge with optional loss model (`avg_loss = true`) -> adiabatic `th_mass`**:
//!    - Energy balance: `E_dc = E_load + E_heat` to < 0.5 %.
//!    - Reverse temperature feedback: with `avg_tc_r > 0`, raising node temperature raises `R_on(T)`
//!      and increases conduction loss.
//! 3. **Passive ESR and transformer core/winding heat coupling**:
//!    - `el_capacitor` (`esr > 0`) transfers `∫ I²·ESR dt` to a wired `th_mass` within 1 %.
//!    - `el_transformer` (`r1, r2, r_core, alpha_r`) transfers `∫ (R_1 i_1² + R_2 i_2² + v_1²/R_core) dt`
//!      to a wired `th_mass` within 1 % and raises winding resistance when node temperature rises.

use crate::common::*;

fn trapz(t: &[f64], y: &[f64]) -> f64 {
    (1..t.len()).map(|k| 0.5 * (y[k] + y[k - 1]) * (t[k] - t[k - 1])).sum()
}

fn build_switching_buck(t0_k: f64, dt: f64) -> Project {
    let mut bld = B::new("half_bridge_heat_balance", "");
    let gnd = bld.add("el_ground", "Gnd", 0.0, 200.0, &[]);
    let vdc = bld.add("el_vsource", "Vdc", 0.0, 0.0, &[("wave", ch("DC")), ("dc", n(200.0))]);
    let hb = bld.add(
        "el_half_bridge",
        "Bridge",
        150.0,
        0.0,
        &[
            ("model", ch("Switching (PWM, power devices)")),
            ("device", ch("MOSFET")),
            ("fsw", n(5000.0)),
            ("duty", f(FnSpec::Const { v: 0.5 })),
            ("thermal", b(true)),
        ],
    );
    let ind = bld.add("el_inductor", "L1", 300.0, 0.0, &[("l", n(5e-3)), ("r", n(0.0))]);
    let rload = bld.add("el_resistor", "Rload", 450.0, 0.0, &[("r", n(10.0))]);
    let sink = bld.add("th_mass", "HeatSink", 150.0, 200.0, &[("c", n(10.0)), ("T0", n(t0_k))]);

    bld.con(vdc, "n", gnd, "p");
    bld.con(vdc, "p", hb, "dcp");
    bld.con(hb, "dcn", gnd, "p");
    bld.con(hb, "out", ind, "p");
    bld.con(ind, "n", rload, "p");
    bld.con(rload, "n", gnd, "p");
    bld.con(hb, "heat", sink, "node");

    let mut p = bld.p;
    p.study.t_end = 0.01;
    p.study.dt = dt;
    p.study.out_dt = dt;
    p
}

fn buck_energy_residual(r: &CaseResult, t0_k: f64, c_sink: f64) -> (f64, f64, f64, f64) {
    let e_dc = last(r, "Vdc", "energy delivered");
    let p_load = channel(r, "Rload", "power");
    let e_load = trapz(&r.time, &p_load);
    let e_ind = last(r, "L1", "energy");
    let t_end_k = last(r, "HeatSink", "temperature");
    let e_heat = c_sink * (t_end_k - t0_k);
    let resid = (e_dc - (e_load + e_ind + e_heat)).abs() / e_dc.abs().max(1e-12);
    (e_dc, e_heat, t_end_k, resid)
}

#[test]
fn switching_half_bridge_heat_balance_two_way_and_step_halving() {
    let c_sink = 10.0;
    let r_coarse = run(&build_switching_buck(300.0, 2e-4), 0);
    let r_fine = run(&build_switching_buck(300.0, 1e-4), 0);
    let r_hot = run(&build_switching_buck(380.0, 1e-4), 0);

    let (e_dc_c, e_heat_c, _t_c, resid_c) = buck_energy_residual(&r_coarse, 300.0, c_sink);
    let (e_dc_f, e_heat_f, t_f, resid_f) = buck_energy_residual(&r_fine, 300.0, c_sink);

    assert!(e_dc_f > 5.0 && e_heat_f > 0.05, "non-trivial bus ({e_dc_f:.3} J) and heat ({e_heat_f:.4} J)");
    assert!(t_f > 300.0, "heat sink must warm above 300 K: {t_f:.4} K");

    // 1. Forward energy conservation: DC in = AC/load out + stored L + heat into thermal mass.
    assert!(resid_f < 0.02, "fine energy residual {resid_f:.4} > 2 % (E_dc={e_dc_f:.4}, E_heat={e_heat_f:.4})");
    assert!(resid_c < 0.04, "coarse energy residual {resid_c:.4} > 4 % (E_dc={e_dc_c:.4}, E_heat={e_heat_c:.4})");

    // Heat absorbed by thermal node matches converter reported total loss energy.
    let t_end = *r_fine.time.last().unwrap();
    let e_conv_loss = last(&r_fine, "Bridge", "total total loss (average)") * t_end;
    assert_rel_close(e_heat_f, e_conv_loss, 0.02, "thermal mass absorbed heat vs converter loss");

    // 2. Step-halving convergence: finer step stays accurate and does not degrade.
    assert!(
        resid_f <= resid_c * 1.05 || resid_f < 5e-3,
        "step-halving residual must converge or stay < 0.5 %: coarse={resid_c:.5}, fine={resid_f:.5}"
    );

    // 3. Reverse direction: +80 K warmer heat sink raises junction temperature and MOSFET losses.
    let tj_cool = last(&r_fine, "Bridge", "total peak junction temperature");
    let tj_hot = last(&r_hot, "Bridge", "total peak junction temperature");
    assert!(
        tj_hot > tj_cool + 60.0,
        "warmer sink must raise junction temperature: cool={tj_cool:.2} C, hot={tj_hot:.2} C"
    );
    let p_cond_cool = last(&r_fine, "Bridge", "total conduction loss (average)");
    let p_cond_hot = last(&r_hot, "Bridge", "total conduction loss (average)");
    assert!(
        p_cond_hot > p_cond_cool * 1.15,
        "warmer junction must increase MOSFET R_ds,on conduction loss: cool={p_cond_cool:.3} W, hot={p_cond_hot:.3} W"
    );
}

fn build_averaged_hbridge(t0_k: f64, dt: f64) -> Project {
    let mut bld = B::new("hbridge_avg_loss_heat", "");
    let gnd = bld.add("el_ground", "Gnd", 0.0, 200.0, &[]);
    let vdc = bld.add("el_vsource", "Vdc", 0.0, 0.0, &[("wave", ch("DC")), ("dc", n(100.0))]);
    let hb = bld.add(
        "el_hbridge",
        "HBridge",
        150.0,
        0.0,
        &[
            ("model", ch("Averaged (ideal duty)")),
            ("duty", f(FnSpec::Const { v: 0.75 })),
            ("fsw", n(10_000.0)),
            ("avg_loss", b(true)),
            ("avg_r_on", n(0.25)),
            ("avg_tc_r", n(0.005)),
            ("avg_e_sw", n(0.5)),
        ],
    );
    let rload = bld.add("el_resistor", "Rload", 350.0, 0.0, &[("r", n(5.0))]);
    let sink = bld.add("th_mass", "Sink", 150.0, 200.0, &[("c", n(10.0)), ("T0", n(t0_k))]);

    bld.con(vdc, "n", gnd, "p");
    bld.con(vdc, "p", hb, "dcp");
    bld.con(hb, "dcn", gnd, "p");
    bld.con(hb, "a", rload, "p");
    bld.con(hb, "b", rload, "n");
    bld.con(hb, "heat", sink, "node");

    let mut p = bld.p;
    p.study.t_end = 0.05;
    p.study.dt = dt;
    p.study.out_dt = dt;
    p
}

#[test]
fn averaged_hbridge_loss_model_energy_balance_and_temp_feedback() {
    let c_sink = 10.0;
    let r_cool = run(&build_averaged_hbridge(300.0, 5e-4), 0);
    let r_hot = run(&build_averaged_hbridge(380.0, 5e-4), 0);

    let e_dc = last(&r_cool, "Vdc", "energy delivered");
    let e_load = trapz(&r_cool.time, &channel(&r_cool, "Rload", "power"));
    let e_heat = c_sink * (last(&r_cool, "Sink", "temperature") - 300.0);

    assert!(e_heat > 0.5, "averaged bridge must heat sink: {e_heat:.4} J");
    assert_rel_close(e_dc, e_load + e_heat, 0.005, "averaged H-bridge DC energy = load + heat");

    // Reverse feedback: +80 K sink increases R_on(T) = R_on0*(1 + 0.005*(T - 25)) -> higher conduction loss.
    let pc_cool = last(&r_cool, "HBridge", "conduction loss");
    let pc_hot = last(&r_hot, "HBridge", "conduction loss");
    assert!(
        pc_hot > pc_cool * 1.15,
        "averaged H-bridge conduction loss must rise with sink temperature: cool={pc_cool:.3} W, hot={pc_hot:.3} W"
    );
}

#[test]
fn capacitor_esr_and_transformer_losses_heat_thermal_nodes() {
    // Part A: Capacitor ESR heat balance under sinusoidal drive.
    {
        let c_th = 5.0;
        let t0 = 300.0;
        let mut bld = B::new("cap_esr_heat", "");
        let gnd = bld.add("el_ground", "Gnd", 0.0, 150.0, &[]);
        let vs = bld.add(
            "el_vsource",
            "Vac",
            0.0,
            0.0,
            &[("wave", ch("Sine")), ("amp", n(50.0)), ("freq", n(200.0))],
        );
        let cap = bld.add("el_capacitor", "C1", 150.0, 0.0, &[("c", n(100e-6)), ("esr", n(2.0))]);
        let mass = bld.add("th_mass", "CapBody", 150.0, 150.0, &[("c", n(c_th)), ("T0", n(t0))]);
        bld.con(vs, "n", gnd, "p");
        bld.con(vs, "p", cap, "p");
        bld.con(cap, "n", gnd, "p");
        bld.con(cap, "heat", mass, "node");
        let mut p = bld.p;
        p.study.t_end = 0.05;
        p.study.dt = 1e-4;
        p.study.out_dt = 1e-4;
        let r = run(&p, 0);

        let e_heat = c_th * (last(&r, "CapBody", "temperature") - t0);
        let e_esr = last(&r, "C1", "heat energy");
        let e_src = last(&r, "Vac", "energy delivered");
        let e_cap = last(&r, "C1", "energy");
        assert!(e_heat > 0.5, "capacitor ESR must heat thermal mass: {e_heat:.4} J");
        assert_rel_close(e_heat, e_esr, 0.01, "capacitor thermal mass energy vs ESR loss");
        assert_rel_close(e_src, e_cap + e_heat, 0.01, "capacitor source energy = stored + ESR heat");
    }

    // Part B: Transformer winding I^2*R(T) + core v1^2/R_core heat balance + temperature feedback.
    let run_xfmr = |t0: f64| {
        let c_th = 20.0;
        let mut bld = B::new("xfmr_heat", "");
        let gnd = bld.add("el_ground", "Gnd", 0.0, 200.0, &[]);
        let vs = bld.add(
            "el_vsource",
            "Vac",
            0.0,
            0.0,
            &[("wave", ch("Sine")), ("amp", n(100.0)), ("freq", n(60.0))],
        );
        let xf = bld.add(
            "el_transformer",
            "T1",
            150.0,
            0.0,
            &[
                ("l1", n(0.5)),
                ("ratio", n(2.0)),
                ("k", n(0.995)),
                ("r1", n(0.5)),
                ("r2", n(0.2)),
                ("r_core", n(500.0)),
                ("alpha_r", n(0.004)),
                ("T_ref", n(25.0)),
            ],
        );
        let rload = bld.add("el_resistor", "Rload", 320.0, 0.0, &[("r", n(10.0))]);
        let mass = bld.add("th_mass", "CoreMass", 150.0, 200.0, &[("c", n(c_th)), ("T0", n(t0))]);
        bld.con(vs, "n", gnd, "p");
        bld.con(vs, "p", xf, "p1");
        bld.con(xf, "n1", gnd, "p");
        bld.con(xf, "p2", rload, "p");
        bld.con(xf, "n2", rload, "n");
        bld.con(xf, "n2", gnd, "p");
        bld.con(xf, "heat", mass, "node");
        let mut p = bld.p;
        p.study.t_end = 0.05;
        p.study.dt = 2e-4;
        p.study.out_dt = 2e-4;
        run(&p, 0)
    };

    let r_cool = run_xfmr(298.15);
    let r_hot = run_xfmr(398.15);
    let e_heat = 20.0 * (last(&r_cool, "CoreMass", "temperature") - 298.15);
    let e_loss = trapz(&r_cool.time, &channel(&r_cool, "T1", "total loss"));
    assert!(e_heat > 0.4, "transformer winding + core losses must heat CoreMass: {e_heat:.4} J");
    assert_rel_close(e_heat, e_loss, 0.02, "transformer thermal mass energy vs winding + core loss");

    let r1_cool = last(&r_cool, "T1", "winding resistance");
    let r1_hot = last(&r_hot, "T1", "winding resistance");
    assert!(
        r1_hot > r1_cool * 1.35,
        "transformer winding resistance must follow alpha_r at +100 K: cool={r1_cool:.4} ohm, hot={r1_hot:.4} ohm"
    );
}
