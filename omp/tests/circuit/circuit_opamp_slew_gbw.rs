//! Behavioral `el_opamp` closed-loop gain, bandwidth, and slew-rate limit:
//!   1. Inverting amplifier (R_i = 1 kΩ, R_f = 9 kΩ, A_0 = 1e5, GBW = 10 MHz, R_out = 1 mΩ):
//!      - `DcSweep`: V_out / V_in = -R_f / (R_i * (1 + (1 + R_f/R_i)/A_0)) ≈ -9.0 (< 0.1%).
//!      - `Frequency` AC sweep: -3 dB corner f_{-3dB} = GBW / (1 + R_f/R_i) = 1.0 MHz (< 2%).
//!   2. Voltage follower with large 0 -> 5 V step (`SR = 1e7 V/s = 10 V/µs`):
//!      linear ramp slope dV_out/dt matches SR = 1e7 V/s within < 2%.

use crate::common::*;

#[test]
fn opamp_gain_gbw_and_slew_rate() {
    let (ri, rf, a0, gbw, sr) = (1.0e3, 9.0e3, 1.0e5, 10.0e6, 1.0e7);

    // 1. Inverting amplifier: DcSweep + AC Frequency
    let mut b = B::new("opamp_inv", "");
    let vin = b.add("el_vsource", "Vin", 0.0, 100.0, &[("dc", n(1.0)), ("ac_mag", n(1.0))]);
    let r_in = b.add("el_resistor", "Ri", 120.0, 100.0, &[("r", n(ri))]);
    let r_fb = b.add("el_resistor", "Rf", 240.0, 20.0, &[("r", n(rf))]);
    let oa = b.add(
        "el_opamp",
        "U1",
        240.0,
        120.0,
        &[
            ("a0", n(a0)),
            ("gbw", n(gbw)),
            ("sr", n(sr)),
            ("rout", n(1e-3)),
            ("cin", n(0.0)),
            ("rail_powered", Value::Bool(false)),
            ("vdd_nom", n(15.0)),
            ("vss_nom", n(-15.0)),
        ],
    );
    let gnd = b.add("el_ground", "GND", 120.0, 220.0, &[]);
    b.con(vin, "p", r_in, "p");
    b.con(r_in, "n", oa, "inm");
    b.con(oa, "inm", r_fb, "p");
    b.con(r_fb, "n", oa, "out");
    b.con(oa, "inp", gnd, "p");
    b.con(vin, "n", gnd, "p");

    // 1a. DcSweep
    let mut pd = b.p.clone();
    pd.study.kind = StudyKind::DcSweep;
    pd.study.dc_sweep.primary_comp = "Vin".into();
    pd.study.dc_sweep.primary_attr = "dc".into();
    pd.study.dc_sweep.start = -1.0;
    pd.study.dc_sweep.stop = 1.0;
    pd.study.dc_sweep.steps = 5;
    let rd = run(&pd, 0);
    let c_vout = rd.curves.iter().find(|c| c.comp == "U1" && c.name == "vout").expect("U1 vout curve");
    let gain_exact = -(rf / ri) / (1.0 + (1.0 + rf / ri) / a0);
    for (&x, &y) in c_vout.x.iter().zip(&c_vout.y) {
        let exact = gain_exact * x;
        assert!(
            (y - exact).abs() < 1e-3,
            "DcSweep Vin={x}: Vout={y:.6} V vs {exact:.6} V"
        );
    }

    // 1b. AC Frequency sweep: check gain at f = f_{-3dB} = 1.0 MHz equals |G_dc| / sqrt(2)
    let f_3db = gbw / (1.0 + rf / ri);
    let mut pf = b.p;
    pf.study.kind = StudyKind::Frequency;
    pf.study.f_min = 1e3;
    pf.study.f_max = f_3db;
    pf.study.n_freq = 2;
    pf.study.freq_log = true;
    let rf_res = run(&pf, 0);
    let vout_ac = rf_res
        .spectra
        .iter()
        .find(|s| s.comp == "U1" && s.name == "vout amplitude")
        .expect("U1 vout AC amplitude");
    let g_dc = vout_ac.data[0];
    let g_3db = vout_ac.data[1];
    assert!(rel(g_dc, rf / ri) < 1e-3, "Low-freq AC gain={g_dc} vs {}", rf / ri);
    assert!(
        rel(g_3db, g_dc / std::f64::consts::SQRT_2) < 0.02,
        "At f_{{-3dB}}={f_3db:.1} Hz: |Vout|={g_3db:.4} vs |G_dc|/sqrt(2)={:.4}",
        g_dc / std::f64::consts::SQRT_2
    );

    // 2. Voltage follower large-step slew rate (0 -> 5 V step, SR = 1e7 V/s -> ramps in 0.5 µs)
    let mut bs = B::new("opamp_slew", "");
    let vstep = bs.add(
        "el_vsource",
        "Vin",
        0.0,
        100.0,
        &[
            ("wave", ch("Pulse")),
            ("v1", n(0.0)),
            ("v2", n(5.0)),
            ("td", n(0.0)),
            ("tr", n(1e-9)),
            ("tf", n(1e-9)),
            ("width", n(1.0)),
            ("period", n(0.0)),
        ],
    );
    let u2 = bs.add(
        "el_opamp",
        "U2",
        200.0,
        100.0,
        &[
            ("a0", n(1e5)),
            ("gbw", n(10e6)),
            ("sr", n(sr)),
            ("rout", n(1e-3)),
            ("cin", n(0.0)),
            ("rail_powered", Value::Bool(false)),
            ("vdd_nom", n(15.0)),
            ("vss_nom", n(-15.0)),
        ],
    );
    let g2 = bs.add("el_ground", "GND", 100.0, 200.0, &[]);
    bs.con(vstep, "p", u2, "inp");
    bs.con(u2, "out", u2, "inm");
    bs.con(vstep, "n", g2, "p");
    let mut ps = bs.p;
    ps.study.kind = StudyKind::Transient;
    ps.study.t_end = 0.8e-6;
    ps.study.dt = 2e-9;
    ps.study.out_dt = 2e-9;
    let rs = run(&ps, 0);

    let vo = channel(&rs, "U2", "vout");
    let i0 = index_at_time(&rs.time, 0.08e-6);
    let i1 = index_at_time(&rs.time, 0.30e-6);
    let slope = (vo[i1] - vo[i0]) / (rs.time[i1] - rs.time[i0]);
    assert!(
        rel(slope, sr) < 0.02,
        "Op-amp slew rate dVout/dt = {slope:.4e} V/s vs SR = {sr:.4e} V/s"
    );
}
