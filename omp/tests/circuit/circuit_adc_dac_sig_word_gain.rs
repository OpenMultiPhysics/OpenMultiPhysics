//! ADC word carried over the control-signal interface (sig_out to sig_in) into a DAC with twice the full scale
//! (example `el_adc_sig_word_dac_gain_round_trip`).
//!
//! Physics: the 8-bit ADC (V_fs = 1.8 V) samples v_in(t) = 0.9 - 0.8 cos(2 pi 50 t) every 20 us and holds
//! code = floor(v_in 256 / 1.8) and the normalized word code / 255. The 8-bit DAC reads code' = round(word 255) = code
//! (no bit pins wired) and outputs code * V_fs,dac / 256 with V_fs,dac = 3.6 V, i.e. a gain of 2 on the quantized input.
//! Checks per 20 us period, read 10 us after the sample:
//! - DAC code = ADC code, and ADC code lies between the exact codes one step before and two steps after the sample instant;
//! - v_out = code * 3.6 / 256 within 3e-4 V (the 50 ohm output resistance into 1 Mohm divides by 1 - 5e-5, at most 1.8e-4 V);
//! - the reconstruction error e = 2 v_in(t_s) - v_out lies in [-1 mV, LSB_dac + 1 mV] with LSB_dac = 3.6 / 256 = 14.06 mV:
//!   at least 0 (the quantizer rounds down) and at most one DAC LSB (2 ADC LSB of 7.03 mV each halve), widened by 1 mV for
//!   the input moving up to 0.25 mV per us during the 1 us sampling step.

use crate::common::*;

fn vin(t: f64) -> f64 {
    0.9 - 0.8 * (2.0 * std::f64::consts::PI * 50.0 * t).cos()
}

#[test]
fn adc_dac_sig_word_gain() {
    let r = run(&demo_id("el_adc_sig_word_dac_gain_round_trip"), 0);
    let t = &r.time;
    let adc = channel(&r, "ADC", "code");
    let dac = channel(&r, "DAC", "code");
    let vout = channel(&r, "DAC", "vout");
    let lsb_dac = 3.6 / 256.0;
    let code_of = |v: f64| (v * 256.0 / 1.8).floor();
    let mut checked = 0;
    for k in 1..999 {
        let t_s = k as f64 * 20e-6;
        let idx = t.iter().position(|&x| x >= t_s + 10e-6 - 1e-9).expect("sample time");
        let (a, bnd) = (code_of(vin(t_s - 1e-6)), code_of(vin(t_s + 2e-6)));
        let (lo, hi) = (a.min(bnd), a.max(bnd));
        assert!(adc[idx] >= lo && adc[idx] <= hi, "t = {t_s}: ADC code {} outside [{lo}, {hi}]", adc[idx]);
        assert_eq!(dac[idx], adc[idx], "t = {t_s}: DAC code must equal the ADC code");
        close(vout[idx], adc[idx] * lsb_dac, 3e-4, &format!("DAC output at t = {t_s}"));
        let e = 2.0 * vin(t_s) - vout[idx];
        assert!(e >= -1e-3 && e <= lsb_dac + 1e-3, "t = {t_s}: reconstruction error {e} V outside [0, 1 DAC LSB]");
        checked += 1;
    }
    assert!(checked > 900, "only {checked} samples checked");
}
