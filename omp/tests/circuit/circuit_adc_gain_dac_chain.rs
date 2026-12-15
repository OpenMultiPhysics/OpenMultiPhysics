//! ADC normalized word routed through a wired `ctl_gain` control block into a DAC (`el_adc.sig_out` ->
//! `ctl_gain` -> `el_dac.sig_in`).
//!
//! Physics:
//! - An 8-bit ADC (V_fs = 2.0 V, ts = 20 us) samples a 50 Hz sine v_in(t) = 0.5 - 0.4 * cos(2 pi 50 t)
//!   in [0.1, 0.9] V, producing normalized word `w = code / 255` in [~0.047, ~0.451].
//! - `Gain` (`ctl_gain`, K = 2.0, b = 0.0) doubles the normalized word: `y = 2 * w` in [~0.094, ~0.902],
//!   staying strictly inside [0, 1] without clipping.
//! - An 8-bit DAC (V_fs = 2.0 V) wired on `sig_in` from `Gain.out` decodes `code_dac = round(y * 255) = 2 * code_adc`
//!   and drives `v_out = code_dac * 2.0 / 256` into a 1 MOhm load (so `v_out ≈ 2 * v_in` within 1 DAC LSB).
//! - Sampled 10 us after each 20 us ADC tick (well after the 1-step co-simulation latency dt = 1 us),
//!   `Gain.out = 2 * ADC.word`, `DAC.code = 2 * ADC.code`, and `DAC.vout = DAC.code * 2.0 / 256`.

use crate::common::*;

#[test]
fn adc_word_through_ctl_gain_to_dac() {
    let mut b = B::new("adc_gain_dac", "");
    let vin = b.add(
        "el_vsource",
        "Vin",
        40.0,
        120.0,
        &[("wave", ch("Sine")), ("amp", n(0.4)), ("offset", n(0.5)), ("freq", n(50.0)), ("phase", n(-90.0))],
    );
    let adc = b.add("el_adc", "ADC", 240.0, 120.0, &[("bits", i(8)), ("v_fs", n(2.0)), ("ts", n(20e-6))]);
    let gain = b.add("ctl_gain", "Gain", 460.0, 120.0, &[("gain", n(2.0)), ("bias", n(0.0))]);
    let dac = b.add("el_dac", "DAC", 680.0, 120.0, &[("bits", i(8)), ("v_fs", n(2.0))]);
    let rload = b.add("el_resistor", "Rload", 900.0, 120.0, &[("r", n(1e6))]);
    let g0 = b.add("el_ground", "GND0", 40.0, 240.0, &[]);
    let g1 = b.add("el_ground", "GND1", 240.0, 240.0, &[]);
    let g2 = b.add("el_ground", "GND2", 680.0, 240.0, &[]);
    let g3 = b.add("el_ground", "GND3", 900.0, 240.0, &[]);

    b.con(vin, "p", adc, "in");
    b.con(vin, "n", g0, "p");
    b.con(adc, "vref_n", g1, "p");
    b.con(adc, "sig_out", gain, "in");
    b.con(gain, "out", dac, "sig_in");
    b.con(dac, "vref_n", g2, "p");
    b.con(dac, "out", rload, "p");
    b.con(rload, "n", g3, "p");

    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 0.02;
    p.study.dt = 1e-6;
    p.study.out_dt = 1e-6;

    let r = run(&p, 0);
    let t = &r.time;
    let adc_code = channel(&r, "ADC", "code");
    let adc_word = channel(&r, "ADC", "word");
    let gain_out = channel(&r, "Gain", "out");
    let dac_code = channel(&r, "DAC", "code");
    let dac_vout = channel(&r, "DAC", "vout");

    let lsb = 2.0 / 256.0;
    let mut checked = 0usize;
    let mut max_vout = 0.0_f64;
    for k in 2..998 {
        let t_s = k as f64 * 20e-6;
        let idx = t.iter().position(|&x| x >= t_s + 10e-6 - 1e-9).expect("mid-hold sample");
        close(adc_word[idx], adc_code[idx] / 255.0, 1e-12, "ADC word = code/255");
        close(gain_out[idx], 2.0 * adc_word[idx], 1e-9, "ctl_gain output = 2 * ADC.word");
        let exp_code = (2.0 * adc_code[idx]).round();
        assert_eq!(dac_code[idx], exp_code, "t = {t_s}: DAC code {} != 2 * ADC code {}", dac_code[idx], adc_code[idx]);
        close(dac_vout[idx], exp_code * lsb, 3e-4, &format!("DAC vout at t = {t_s}"));
        max_vout = max_vout.max(dac_vout[idx]);
        checked += 1;
    }
    assert!(checked > 900, "only {checked} samples checked");
    assert!(max_vout > 1.7, "DAC must track the gained signal up to ~1.8 V, got max {max_vout:.3} V");
}
