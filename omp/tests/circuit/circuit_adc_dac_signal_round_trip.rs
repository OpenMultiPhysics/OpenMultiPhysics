//! ADC `sig_out` wired to DAC `sig_in` (the digital word carried as a normalized control signal, no bit pins):
//! an 8-bit ADC (V_fs = 1.8 V, periodic sampling) quantizes a DC input with code = floor(v_in / V_fs * 2^N);
//! the DAC reconstructs v_out = code / 2^N * V_fs. The round trip reproduces the input from below within one
//! LSB = V_fs / 2^N, and the reconstructed code equals the ADC code exactly (the 50 ohm DAC output into the
//! 1 Mohm load divides the voltage by 1 - 5e-5).

use crate::common::*;

fn round_trip(v_in: f64) -> (f64, f64, f64) {
    let mut b = B::new("adc_dac_sig", "");
    let vs = b.add("el_vsource", "Vin", 0.0, 0.0, &[("dc", n(v_in))]);
    let gnd = b.add("el_ground", "GND", 0.0, 200.0, &[]);
    let adc = b.add("el_adc", "ADC", 150.0, 0.0, &[("bits", i(8)), ("v_fs", n(1.8)), ("ts", n(1.0e-6))]);
    let dac = b.add("el_dac", "DAC", 350.0, 0.0, &[("bits", i(8)), ("v_fs", n(1.8))]);
    let load = b.add("el_resistor", "Load", 500.0, 0.0, &[("r", n(1.0e6))]);
    b.con(vs, "p", adc, "in");
    b.con(vs, "n", gnd, "p");
    b.con(adc, "vref_n", gnd, "p");
    b.con(dac, "vref_n", gnd, "p");
    b.con(adc, "sig_out", dac, "sig_in");
    b.con(dac, "out", load, "p");
    b.con(load, "n", gnd, "p");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 20.0e-6;
    p.study.dt = 1.0e-6;
    p.study.out_dt = 1.0e-6;
    let r = run(&p, 0);
    (last(&r, "ADC", "code"), last(&r, "DAC", "code"), last(&r, "DAC", "vout"))
}

#[test]
fn adc_dac_signal_round_trip() {
    let lsb = 1.8 / 256.0;
    for v_in in [0.25, 1.0, 1.7] {
        let (adc_code, dac_code, v_out) = round_trip(v_in);
        let expected = (v_in / 1.8 * 256.0).floor();
        assert_eq!(adc_code, expected, "ADC code at v_in = {v_in} V");
        assert_eq!(dac_code, adc_code, "DAC code must follow the sig_in word at v_in = {v_in} V");
        assert!(
            v_out <= v_in + 1e-9 && v_in - v_out < lsb,
            "round trip at v_in = {v_in} V: v_out = {v_out} V is not within 1 LSB ({lsb} V)"
        );
        assert!((v_out - expected * lsb).abs() < 2e-4, "v_out = {v_out} V vs code * LSB = {} V", expected * lsb);
    }
}
