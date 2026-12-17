use super::*;
use crate::model::FnSpec;

/// 5 V step into R = 1 kΩ, C = 1 µF (τ = 1 ms); nodes: 1 source, 2 capacitor.
fn rc(opts: Options, h: f64, t_end: f64) -> (f64, Circuit) {
    let src =
        Src { p: 1, n: 0, wave: Waveform::Dc(5.0), ac_mag: 0.0, ac_phase: 0.0, last: 5.0, e_del: 0.0, p_prev: 0.0 };
    let elems = vec![
        Elem::new("V", "", Kind::V(src)),
        Elem::new("R", "", Kind::R { a: 1, b: 2, r: 1e3, r0: 1e3, heat: None }),
        Elem::new("C", "", Kind::C { a: 2, b: 0, c: 1e-6, esr: 0.0, ic: 0.0, v0: 0.0, vm: 0.0, i0: 0.0, i: 0.0, heat: None }),
    ];
    let mut c = Circuit::new(3, elems, vec![], vec![], opts).unwrap();
    c.init().unwrap();
    let n = (t_end / h).round() as usize;
    let mut err = 0.0f64;
    for k in 1..=n {
        c.advance(h).unwrap();
        let t = k as f64 * h;
        err = err.max((c.x[1] - 5.0 * (1.0 - (-t / 1e-3).exp())).abs());
    }
    (err, c)
}

/// Two diodes in series (junction node 2, 100 V across them, R to ground at the junction) and a third, independent
/// diode on node 3 (50 V): the peak voltages are taken only from solutions in which the device and its series
/// partner are consistent, and a wrong state of one device does not stop the others.
#[test]
fn peak_values_per_device_exclude_the_series_partner_of_a_wrong_state() {
    let vs = |p: usize, v: f64| {
        Kind::V(Src { p, n: 0, wave: Waveform::Dc(v), ac_mag: 0.0, ac_phase: 0.0, last: v, e_del: 0.0, p_prev: 0.0 })
    };
    let dio = |d: usize, s: usize| Kind::Sw(Sw::new(d, s, Gate::Off, SwitchSpec::diode(0.7, 0.01), 25.0));
    let elems = vec![
        Elem::new("V1", "", vs(1, 100.0)),
        Elem::new("V2", "", vs(3, 50.0)),
        Elem::new("D1", "", dio(1, 2)),
        Elem::new("D2", "", dio(2, 0)),
        Elem::new("D3", "", dio(3, 0)),
        Elem::new("R", "", Kind::R { a: 2, b: 0, r: 1e3, r0: 1e3, heat: None }),
    ];
    let mut c = Circuit::new(4, elems, vec![], vec![], opts(CircuitMethod::TrBdf2, 1e-4)).unwrap();
    assert_eq!(c.partners[2], vec![3], "D1 and D2 share the junction node");
    assert_eq!(c.partners[3], vec![2]);
    assert!(c.partners[4].is_empty(), "D3 touches no other switch");
    c.init().unwrap();
    c.advance(1e-4).unwrap();
    let pk = |c: &Circuit, i: usize| if let Kind::Sw(s) = &c.elems[i].kind { s.v_peak } else { f64::NAN };
    assert!(pk(&c, 4) > 49.0 && pk(&c, 2) > 0.0, "peaks recorded in the consistent state: {} {}", pk(&c, 4), pk(&c, 2));
    for i in [2, 3, 4] {
        if let Kind::Sw(s) = &mut c.elems[i].kind {
            s.v_peak = 0.0;
        }
    }
    // D2 conducts in the state but its current is zero: the state is wrong for the solution
    if let Kind::Sw(s) = &mut c.elems[3].kind {
        s.d_on = true;
    }
    c.commit(1e-4, Coef::be(1e-4));
    assert_eq!(pk(&c, 3), 0.0, "the device with the wrong state records no peak");
    assert_eq!(pk(&c, 2), 0.0, "its series partner records no peak");
    assert!(pk(&c, 4) > 49.0, "an unrelated device still records its peak: {}", pk(&c, 4));
}

fn opts(method: CircuitMethod, h: f64) -> Options {
    Options { method, step: h, ..Options::default() }
}

/// Halving the step divides the error of a second-order method by about 4, of backward Euler by 2.
#[test]
fn rc_step_convergence_order() {
    for (m, lo, hi) in [
        (CircuitMethod::BackwardEuler, 1.7, 2.4),
        (CircuitMethod::Trapezoidal, 3.2, 5.0),
        (CircuitMethod::Bdf2, 3.0, 5.5),
        (CircuitMethod::TrBdf2, 3.2, 5.5),
    ] {
        let (e1, _) = rc(opts(m, 1e-4), 1e-4, 3e-3);
        let (e2, _) = rc(opts(m, 5e-5), 5e-5, 3e-3);
        let ratio = e1 / e2;
        assert!(ratio > lo && ratio < hi, "{m:?}: error ratio {ratio} (errors {e1:e}, {e2:e})");
    }
}

/// The adaptive step reaches the end of the interval exactly, meets the tolerance and needs few steps.
#[test]
fn rc_adaptive_error_control() {
    let mut o = opts(CircuitMethod::TrBdf2, 1e-5);
    o.adaptive = true;
    let src =
        Src { p: 1, n: 0, wave: Waveform::Dc(5.0), ac_mag: 0.0, ac_phase: 0.0, last: 5.0, e_del: 0.0, p_prev: 0.0 };
    let elems = vec![
        Elem::new("V", "", Kind::V(src)),
        Elem::new("R", "", Kind::R { a: 1, b: 2, r: 1e3, r0: 1e3, heat: None }),
        Elem::new("C", "", Kind::C { a: 2, b: 0, c: 1e-6, esr: 0.0, ic: 0.0, v0: 0.0, vm: 0.0, i0: 0.0, i: 0.0, heat: None }),
    ];
    let mut c = Circuit::new(3, elems, vec![], vec![], o).unwrap();
    c.init().unwrap();
    // one advance over the whole run: the controller chooses the steps, the end is hit exactly
    c.advance(5e-3).unwrap();
    assert!((c.t - 5e-3).abs() < 1e-15);
    let exact = 5.0 * (1.0 - (-5.0f64).exp());
    assert!((c.x[1] - exact).abs() < 2e-2, "adaptive result {} vs {exact}", c.x[1]);
    assert!(c.stats.steps < 200, "{} steps", c.stats.steps);
    // Micro-step integrated source energy must match analytic C·V²·(1 - e^{-t/τ}) with no double-counting on retries.
    let e_exact = 1e-6 * 25.0 * (1.0 - (-5.0f64).exp());
    let e_del = if let Kind::V(s) = &c.elems[0].kind { s.e_del } else { f64::NAN };
    assert!((e_del - e_exact).abs() / e_exact < 1e-2, "adaptive source energy {e_del:e} vs {e_exact:e}");
}

/// Snapshot capture and restore preserve all dynamic scalars bit-for-bit on elements carrying
/// heap tables/waveforms/switches without reallocating or replacing those immutable heap buffers.
#[test]
fn snapshot_restore_preserves_dynamic_state_for_heap_elements() {
    use crate::circuit::cells::{Batt, Rc as BattRc};
    use crate::circuit::devices::preset;
    use crate::circuit::semi::{CoreLossParams, PchipSpline, SatIndModel, SatInductorParams};

    let table_wave = Waveform::Func(FnSpec::Table { pts: vec![[0.0, 0.0], [1e-4, 12.0], [5e-3, 12.0]] });
    let src = Src { p: 1, n: 0, wave: table_wave, ac_mag: 0.0, ac_phase: 0.0, last: 0.0, e_del: 0.0, p_prev: 0.0 };

    let sw_spec = preset("Generic 100 V / 40 A Si MOSFET").expect("MOSFET preset");
    let mut sw = Sw::new(1, 2, Gate::Off, sw_spec, 25.0);
    sw.gate_on = true;

    let spline = PchipSpline::new_odd(&[[0.0, 0.0], [1.0, 1e-3], [5.0, 3e-3]], 1e-6).unwrap();
    let sat_params = SatInductorParams {
        model: SatIndModel::PsiTable(spline),
        r0: 0.2,
        tc_r: 0.00393,
        t_ref: 25.0,
        core_loss: CoreLossParams::default(),
    };
    let sat = SatInductorState::new(sat_params, 2, 3, 0.0, 25.0);

    let batt = Batt {
        p: 4,
        n: 0,
        ocv: FnSpec::Table { pts: vec![[0.0, 3.0], [1.0, 4.2]] },
        ns: 3.0,
        q: 3600.0,
        q_nom: 3600.0,
        soc: 0.8,
        r0: 0.05,
        r0_ref: 0.05,
        temp_r_factor: 1.0,
        aging_r_scale: 1.0,
        rc: vec![BattRc { r: 0.02, r_ref: 0.02, c: 200.0, v: 0.05 }],
        dudt: 0.0,
        i: 0.0,
        v: 0.0,
        p_heat: 0.0,
        e_heat: 0.0,
        ah: 0.0,
        e_out: 0.0,
        heat: None,
    };

    let elems = vec![
        Elem::new("V_tbl", "", Kind::V(src)),
        Elem::new("M1", "", Kind::Sw(sw)),
        Elem::new("L_sat", "", Kind::SatInd(sat)),
        Elem::new("R_load", "", Kind::R { a: 3, b: 0, r: 10.0, r0: 10.0, heat: None }),
        Elem::new("B1", "", Kind::Batt(batt)),
        Elem::new("R_batt", "", Kind::R { a: 4, b: 0, r: 5.0, r0: 5.0, heat: None }),
        Elem::new(
            "Loss",
            "",
            Kind::LossSum {
                idx: vec![1],
                dcp: 0,
                dcn: 0,
                tau_sw: 1e-4,
                e_sw_prev: 0.0,
                e_sw_pool: 0.0,
                g_sw: 0.0,
                p_sw_prev: 0.0,
            },
        ),
    ];

    let mut c = Circuit::new(5, elems, vec![], vec![], opts(CircuitMethod::TrBdf2, 1e-4)).unwrap();
    c.init().unwrap();
    for _ in 0..3 {
        c.advance(1e-4).unwrap();
    }

    // Record immutable heap backing pointers before snapshot/restore.
    let wave_ptr = match &c.elems[0].kind {
        Kind::V(Src { wave: Waveform::Func(FnSpec::Table { pts }), .. }) => pts.as_ptr(),
        _ => unreachable!(),
    };
    let spline_ptr = match &c.elems[2].kind {
        Kind::SatInd(s) => match &s.params.model {
            SatIndModel::PsiTable(sp) => sp.x.as_ptr(),
            _ => unreachable!(),
        },
        _ => unreachable!(),
    };
    let loss_ptr = match &c.elems[6].kind {
        Kind::LossSum { idx, .. } => idx.as_ptr(),
        _ => unreachable!(),
    };

    let t_ref = c.t;
    c.take_snapshot(t_ref);
    let snap_kinds_ptr = c.snap.kinds.as_ptr();

    // Capture expected dynamic states at snapshot time.
    let (v_last, v_e, v_p) = match &c.elems[0].kind {
        Kind::V(s) => (s.last, s.e_del, s.p_prev),
        _ => unreachable!(),
    };
    let (sw_tj, sw_ec, sw_vp, sw_gate) = match &c.elems[1].kind {
        Kind::Sw(s) => (s.tj, s.e_cond, s.v_peak, s.gate_on),
        _ => unreachable!(),
    };
    let (sat_i0, sat_psi0, sat_ecu) = match &c.elems[2].kind {
        Kind::SatInd(s) => (s.i0, s.psi0, s.e_cu),
        _ => unreachable!(),
    };
    let (b_soc, b_rcv, b_ah) = match &c.elems[4].kind {
        Kind::Batt(b) => (b.soc, b.rc[0].v, b.ah),
        _ => unreachable!(),
    };

    // Run one real stage without overwriting `c.snap` (mutating every dynamic state via MNA solve + commit),
    // then roll back to `t_ref`.
    c.run_stage(Coef::be(1e-4), 1e-4, t_ref, t_ref + 1e-4, false).unwrap();
    assert!(c.t > t_ref);
    c.restore_snapshot();
    assert_eq!(c.t, t_ref);
    match &c.elems[0].kind {
        Kind::V(s) => {
            assert_eq!(s.last, v_last);
            assert_eq!(s.e_del, v_e);
            assert_eq!(s.p_prev, v_p);
        }
        _ => unreachable!(),
    }
    match &c.elems[1].kind {
        Kind::Sw(s) => {
            assert_eq!(s.tj, sw_tj);
            assert_eq!(s.e_cond, sw_ec);
            assert_eq!(s.v_peak, sw_vp);
            assert_eq!(s.gate_on, sw_gate);
        }
        _ => unreachable!(),
    }
    match &c.elems[2].kind {
        Kind::SatInd(s) => {
            assert_eq!(s.i0, sat_i0);
            assert_eq!(s.psi0, sat_psi0);
            assert_eq!(s.e_cu, sat_ecu);
        }
        _ => unreachable!(),
    }
    match &c.elems[4].kind {
        Kind::Batt(b) => {
            assert_eq!(b.soc, b_soc);
            assert_eq!(b.rc[0].v, b_rcv);
            assert_eq!(b.ah, b_ah);
        }
        _ => unreachable!(),
    }

    // Re-take snapshot (verifying in-place reuse of `snap.kinds`), perturb scalars, and restore again.
    c.take_snapshot(t_ref);
    assert_eq!(c.snap.kinds.as_ptr(), snap_kinds_ptr, "snap.kinds buffer reused in-place");

    if let Kind::V(s) = &mut c.elems[0].kind {
        s.e_del += 99.0;
        s.last = -123.0;
    }
    if let Kind::Sw(s) = &mut c.elems[1].kind {
        s.tj = 150.0;
        s.gate_on = !sw_gate;
        s.e_cond += 5.0;
    }
    if let Kind::SatInd(s) = &mut c.elems[2].kind {
        s.psi0 = -9.0;
        s.i0 = 42.0;
    }
    if let Kind::Batt(b) = &mut c.elems[4].kind {
        b.soc = 0.1;
        b.rc[0].v = 1.23;
    }

    c.restore_snapshot();
    assert_eq!(c.t, t_ref);
    match &c.elems[0].kind {
        Kind::V(s) => {
            assert_eq!(s.e_del, v_e);
            assert_eq!(s.last, v_last);
            if let Waveform::Func(FnSpec::Table { pts }) = &s.wave {
                assert_eq!(pts.as_ptr(), wave_ptr);
            }
        }
        _ => unreachable!(),
    }
    match &c.elems[1].kind {
        Kind::Sw(s) => {
            assert_eq!(s.tj, sw_tj);
            assert_eq!(s.gate_on, sw_gate);
            assert_eq!(s.e_cond, sw_ec);
        }
        _ => unreachable!(),
    }
    match &c.elems[2].kind {
        Kind::SatInd(s) => {
            assert_eq!(s.psi0, sat_psi0);
            assert_eq!(s.i0, sat_i0);
            if let SatIndModel::PsiTable(sp) = &s.params.model {
                assert_eq!(sp.x.as_ptr(), spline_ptr);
            }
        }
        _ => unreachable!(),
    }
    match &c.elems[4].kind {
        Kind::Batt(b) => {
            assert_eq!(b.soc, b_soc);
            assert_eq!(b.rc[0].v, b_rcv);
        }
        _ => unreachable!(),
    }
    match &c.elems[6].kind {
        Kind::LossSum { idx, .. } => {
            assert_eq!(idx.as_ptr(), loss_ptr);
            assert_eq!(idx.as_slice(), &[1]);
        }
        _ => unreachable!(),
    }
}
