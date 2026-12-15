#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// 8-bit ADC (1.8 V full scale, sampling every 20 us) whose normalized word crosses the control-signal interface (sig_out to
/// sig_in, no bit pins) to an 8-bit DAC with a 3.6 V full scale: reconstructed voltage = 2 * quantized input.
pub fn build() -> Project {
    let mut b = B::new(
        "ADC word over the control-signal interface into a DAC with twice the full scale",
        "A 50 Hz sine (offset 0.9 V, amplitude 0.8 V, phase −90°, so v_in = 0.9 − 0.8·cos(2π·50·t)) is sampled by an 8-bit ADC (full scale 1.8 V) every 20 µs by its own timer (no clock pin). The ADC passes its normalized word code/255 through the control-signal interface (sig_out to sig_in) to an 8-bit DAC with a 3.6 V full scale; no digital bit pins are wired. The DAC code is round(word · 255), equal to the ADC code, and the DAC output is code · 3.6 V / 256 into a 1 MΩ load: a known gain of 2 (the ratio of the full scales). Expected: ADC code = floor(v_in · 256 / 1.8) at each sample; DAC code = ADC code; v_out = code · 3.6 V / 256 (within 3e-4 V of the 50 Ω output into 1 MΩ); the reconstruction error 2 · v_in − v_out lies between 0 and one DAC LSB (3.6 V / 256 = 14.06 mV), plus about 0.4 mV for the input moving during the sampling step (slew at most 0.25 mV per µs).",
    );
    let vin = b.add("el_vsource", "Vin", 80.0, 120.0, &[("wave", ch("Sine")), ("amp", n(0.8)), ("offset", n(0.9)), ("freq", n(50.0)), ("phase", n(-90.0))]);
    let adc = b.add("el_adc", "ADC", 360.0, 120.0, &[("bits", i(8)), ("v_fs", n(1.8)), ("ts", n(20e-6))]);
    let dac = b.add("el_dac", "DAC", 640.0, 120.0, &[("bits", i(8)), ("v_fs", n(3.6))]);
    let rload = b.add("el_resistor", "Rload", 880.0, 120.0, &[("r", n(1e6))]);
    let mut k = 0;
    let mut gnd = |b: &mut B, x: f32, y: f32, comp: u32, iface: &str| {
        let g = b.add("el_ground", &format!("GND{}", k), x, y, &[]);
        b.con(comp, iface, g, "p");
        k += 1;
    };
    b.con(vin, "p", adc, "in");
    gnd(&mut b, 80.0, 220.0, vin, "n");
    gnd(&mut b, 360.0, 220.0, adc, "vref_n");
    b.con(adc, "sig_out", dac, "sig_in");
    gnd(&mut b, 640.0, 220.0, dac, "vref_n");
    b.con(dac, "out", rload, "p");
    gnd(&mut b, 880.0, 220.0, rload, "n");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.02;
    s.dt = 1e-6;
    s.out_dt = 1e-6;
    b.p
}
