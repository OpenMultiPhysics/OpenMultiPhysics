//! ADC bits b0 ... b7 wired one by one to DAC bits b0 ... b7 (example `el_adc_dac_bit_bus_round_trip`).
//!
//! Physics: an 8-bit ADC with V_fs = 1.8 V converts v_in at every rising clock edge to
//! code = floor(v_in * 2^8 / V_fs); its bit j is the logic level of bit j of the code (V_hi = 1.8 V when 1);
//! the DAC reads the same bits and outputs code * V_fs / 2^8 through 50 ohm into 1 Mohm.
//! The input is v_in(t) = 0.9 - 0.8 cos(2 pi 50 t) (offset 0.9 V, amplitude 0.8 V, phase -90 deg).
//!
//! Checks, once per clock period (20 us), 10 us after the edge when everything has settled:
//! - the ADC code lies between the codes of the exact input one step before and two steps after the edge
//!   (the sample is taken within one 1 us study step of the edge; the input moves less than 0.04 code per us);
//! - bit j of the bus is above 0.9 V (half of V_hi) exactly when bit j of the ADC code is 1;
//! - the DAC code equals the ADC code and the DAC output is code * V_fs / 256 within 2e-4 V
//!   (the 50 ohm output resistance into 1 Mohm divides by 1 - 5e-5, i.e. at most 9e-5 V at 1.8 V; the rest is margin).

use crate::common::*;

fn vin(t: f64) -> f64 {
    0.9 - 0.8 * (2.0 * std::f64::consts::PI * 50.0 * t).cos()
}

fn code_of(v: f64) -> f64 {
    (v * 256.0 / 1.8).floor()
}

#[test]
fn adc_dac_bit_bus_codes() {
    let p = demo_id("el_adc_dac_bit_bus_round_trip");
    let r = run(&p, 0);
    let t = &r.time;
    let adc = channel(&r, "ADC", "code");
    let dac = channel(&r, "DAC", "code");
    let vout = channel(&r, "DAC", "vout");
    let bits: Vec<Vec<f64>> = (0..8).map(|j| channel(&r, "ADC", &format!("b{j}"))).collect();
    let dt = 1e-6;
    let period = 20e-6;
    let mut checked = 0;
    for k in 1..999 {
        let t_edge = k as f64 * period;
        let t_mid = t_edge + 10e-6;
        if t_mid > *t.last().unwrap() {
            break;
        }
        let idx = t.iter().position(|&x| x >= t_mid - 1e-9).expect("sample time");
        let lo = code_of(vin(t_edge - dt)).min(code_of(vin(t_edge + 2.0 * dt)));
        let hi = code_of(vin(t_edge - dt)).max(code_of(vin(t_edge + 2.0 * dt)));
        let code = adc[idx];
        assert!(code >= lo && code <= hi, "t = {t_mid}: ADC code {code} outside [{lo}, {hi}]");
        for j in 0..8 {
            let high = bits[j][idx] > 0.9;
            let expected = ((code as u32) >> j) & 1 == 1;
            assert_eq!(high, expected, "t = {t_mid}: bit {j} level {} V for code {code}", bits[j][idx]);
        }
        assert_eq!(dac[idx], code, "t = {t_mid}: DAC code must equal the ADC code");
        close(vout[idx], code * 1.8 / 256.0, 2e-4, &format!("DAC output at t = {t_mid}"));
        checked += 1;
    }
    assert!(checked > 900, "only {checked} clock periods checked");
}
