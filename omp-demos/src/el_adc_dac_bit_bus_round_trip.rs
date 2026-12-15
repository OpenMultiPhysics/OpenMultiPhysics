#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// 8-bit successive-sampling ADC wired to an 8-bit DAC through the eight single-bit interfaces b0 ... b7.
/// A 50 Hz sine (0.9 V offset, 0.8 V amplitude, starting at its minimum) is sampled by a 50 kHz clock; the DAC re-creates it
/// as a staircase on a 1 Mohm load. Every ground symbol belongs to one connection only (all are circuit node 0).
pub fn build() -> Project {
    let mut b = B::new(
        "Mixed-signal bit bus - 8-bit ADC wired to an 8-bit DAC through b0 … b7",
        "An 8-bit ADC (full scale 1.8 V) samples a 50 Hz sine (offset 0.9 V, amplitude 0.8 V, phase −90°, so it starts at its 0.1 V minimum) on every rising edge of a 50 kHz clock (10 ns edges, 1.8 V swing). Its eight output bits b0 … b7 are wired one by one to the bits b0 … b7 of an 8-bit DAC with the same 1.8 V full scale and a grounded negative reference; the DAC output drives a 1 MΩ load. Expected: at every clock edge the ADC code is floor(v_in · 256 / 1.8) (0 … 255, within one code of the exact value because the sample is taken within one 1 µs step of the edge); bit j of the bus is high (above 0.9 V) exactly when bit j of the code is 1; the DAC code equals the ADC code and the DAC output is code · 1.8 V / 256, a staircase that follows the input within one LSB (7.03 mV) plus the sampling delay (the sine moves at most 2π · 50 · 0.8 V = 251 V/s, i.e. up to 5 mV per 20 µs clock period, so the staircase error stays below 1.5 LSB). The DAC output spans 0.1 … 1.7 V, so the codes run from 14 to 241.",
    );
    let vin = b.add("el_vsource", "Vin", 80.0, 120.0, &[("wave", ch("Sine")), ("amp", n(0.8)), ("offset", n(0.9)), ("freq", n(50.0)), ("phase", n(-90.0))]);
    let clk = b.add("el_clock", "Clk", 80.0, 360.0, &[("freq", n(50e3)), ("duty", n(0.5)), ("v_lo", n(0.0)), ("v_hi", n(1.8)), ("tr", n(10e-9)), ("tf", n(10e-9)), ("delay", n(0.0))]);
    let adc = b.add("el_adc", "ADC", 360.0, 240.0, &[("bits", i(8)), ("v_fs", n(1.8)), ("v_hi", n(1.8))]);
    let dac = b.add("el_dac", "DAC", 640.0, 240.0, &[("bits", i(8)), ("v_fs", n(1.8))]);
    let rload = b.add("el_resistor", "Rload", 880.0, 240.0, &[("r", n(1e6))]);
    let mut k = 0;
    let mut gnd = |b: &mut B, x: f32, y: f32, comp: u32, iface: &str| {
        let g = b.add("el_ground", &format!("GND{}", k), x, y, &[]);
        b.con(comp, iface, g, "p");
        k += 1;
    };
    b.con(vin, "p", adc, "in");
    gnd(&mut b, 80.0, 40.0, vin, "n");
    b.con(clk, "out", adc, "clk");
    gnd(&mut b, 80.0, 440.0, clk, "vss");
    gnd(&mut b, 360.0, 400.0, adc, "vref_n");
    gnd(&mut b, 640.0, 400.0, dac, "vref_n");
    for j in 0..8 {
        let bit = format!("b{}", j);
        b.con(adc, &bit, dac, &bit);
    }
    b.con(dac, "out", rload, "p");
    gnd(&mut b, 880.0, 360.0, rload, "n");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.02;
    s.dt = 1e-6;
    s.out_dt = 1e-6;
    b.p
}
