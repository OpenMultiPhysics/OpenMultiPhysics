#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// Mixed-signal chain on a 1.8 V supply: a 1 kHz sine (0.45 V offset, 0.2 V amplitude, phase -90 deg) is amplified by a non-inverting
/// op-amp (gain 1 + Rf/Rg = 2), digitised by a 6-bit ADC clocked at 8 kHz and rebuilt by a 6-bit DAC, and also drives a comparator against a
/// 0.9 V reference whose output clocks a two-stage ripple counter of D flip-flops (each toggling through qn -> d).
/// Checks: op-amp output 0.9 V + 0.4 V sin(wt - 90 deg) (0.5 ... 1.3 V); comparator rises at t = 0.25 ms + k * 1 ms; Q0 toggles at every
/// comparator rise (500 Hz, period 2 ms), Q1 at every falling edge of Q0 (250 Hz, period 4 ms); ADC code = floor(v_in * 64 / 1.8 V) at every
/// sample edge; the DAC holds the staircase floor(v_in * 64 / 1.8 V) * 1.8 V / 64, i.e. 0 ... 1 LSB (28.1 mV) below the sample.
pub fn build() -> Project {
    let mut b = B::new(
        "Mixed-signal chain - op-amp, comparator, ADC / DAC and flip-flop counter",
        "Mixed-signal chain on a single 1.8 V supply. A 1 kHz sine (0.45 V offset, 0.2 V amplitude, starting at its minimum) is amplified by a non-inverting op-amp (Rf = Rg = 10 kΩ, gain 1 + Rf/Rg = 2, A0 = 1e5) to 0.9 V + 0.4 V·sin(ωt − 90°) = 0.5 … 1.3 V. A 6-bit ADC samples it on every rising edge of an 8 kHz clock and a 6-bit DAC rebuilds the staircase from the ADC bit pins. A comparator (0.9 V reference, 10 mV hysteresis, push-pull output) squares the amplified signal and clocks a two-stage ripple counter of edge-triggered D flip-flops (each stage feeds qn back to d, the second stage is clocked by qn of the first; FF0 starts set). Analytic checks: the comparator output rises at t = 0.25 ms + k·1 ms (the op-amp output crosses 0.9 V on its way up) and falls 0.5 ms later; Q0 toggles on every rise (500 Hz, 2 ms period) and Q1 on every fall of Q0 (250 Hz, 4 ms period), so (Q1 Q0) counts 01 → 10 → 11 → 00 → 01. ADC code = floor(v_in·64 / 1.8 V) at every sample edge (LSB = 1.8/64 = 28.1 mV); the DAC output is the staircase floor(v_in·64/1.8 V)·1.8 V/64, 0 … 1 LSB below the sampled input. The op-amp gain error is 1/(1 + A0/2) = 2e-5. Supply pins of the op-amp, comparator and flip-flops are wired to the 1.8 V rail.",
    );
    let vdd = b.add("el_vsource", "Vdd", 60.0, 40.0, &[("dc", n(1.8))]);
    let vsig = b.add("el_vsource", "Vsig", 60.0, 200.0, &[("wave", ch("Sine")), ("amp", n(0.2)), ("offset", n(0.45)), ("freq", n(1000.0)), ("phase", n(-90.0))]);
    let opamp = b.add("el_opamp", "OpAmp", 240.0, 200.0, &[("rail_powered", yes()), ("rout", n(50.0))]);
    let rf = b.add("el_resistor", "Rf", 240.0, 80.0, &[("r", n(10000.0))]);
    let rg = b.add("el_resistor", "Rg", 240.0, 330.0, &[("r", n(10000.0))]);
    let vmid = b.add("el_vsource", "Vmid", 440.0, 40.0, &[("dc", n(0.9))]);
    let cmp = b.add("el_comparator", "Cmp", 440.0, 160.0, &[("hyst", n(0.01)), ("tpd", n(1e-06)), ("open_drain", no())]);
    let sampleclk = b.add("el_clock", "SampleClk", 440.0, 330.0, &[("freq", n(8000.0)), ("v_hi", n(1.8)), ("tr", n(1e-06)), ("tf", n(1e-06))]);
    let adc = b.add("el_adc", "ADC", 620.0, 300.0, &[("bits", i(6)), ("v_fs", n(1.8)), ("v_hi", n(1.8)), ("tr", n(1e-06))]);
    let dac = b.add("el_dac", "DAC", 800.0, 300.0, &[("bits", i(6)), ("v_fs", n(1.8)), ("tr", n(1e-06))]);
    let rdac = b.add("el_resistor", "Rdac", 960.0, 300.0, &[("r", n(10000.0))]);
    let vdac = b.add("el_voltmeter", "VDac", 1060.0, 300.0, &[]);
    let ff0 = b.add("el_dff", "FF0", 620.0, 140.0, &[("tp_cq", n(1e-06)), ("init_q", yes())]);
    let ff1 = b.add("el_dff", "FF1", 800.0, 140.0, &[("tp_cq", n(1e-06)), ("init_q", no())]);
    let vq0 = b.add("el_voltmeter", "VQ0", 620.0, 60.0, &[]);
    let vq1 = b.add("el_voltmeter", "VQ1", 800.0, 60.0, &[]);
    let gnd = b.add("el_ground", "GND", 440.0, 440.0, &[]);
    b.con(vdd, "n", gnd, "p");
    b.con(vsig, "n", gnd, "p");
    b.con(vmid, "n", gnd, "p");
    b.con(vsig, "p", opamp, "inp");
    b.con(opamp, "out", rf, "p");
    b.con(rf, "n", opamp, "inm");
    b.con(opamp, "inm", rg, "p");
    b.con(rg, "n", gnd, "p");
    b.con(opamp, "out", cmp, "inp");
    b.con(vmid, "p", cmp, "inm");
    b.con(opamp, "out", adc, "in");
    b.con(sampleclk, "out", adc, "clk");
    b.con(sampleclk, "vss", gnd, "p");
    b.con(adc, "vref_n", gnd, "p");
    b.con(adc, "b0", dac, "b0");
    b.con(adc, "b1", dac, "b1");
    b.con(adc, "b2", dac, "b2");
    b.con(adc, "b3", dac, "b3");
    b.con(adc, "b4", dac, "b4");
    b.con(adc, "b5", dac, "b5");
    b.con(dac, "vref_n", gnd, "p");
    b.con(dac, "out", rdac, "p");
    b.con(rdac, "n", gnd, "p");
    b.con(dac, "out", vdac, "p");
    b.con(vdac, "n", gnd, "p");
    b.con(vdd, "p", opamp, "vdd");
    b.con(gnd, "p", opamp, "vss");
    b.con(vdd, "p", cmp, "vdd");
    b.con(gnd, "p", cmp, "vss");
    b.con(vdd, "p", ff0, "vdd");
    b.con(gnd, "p", ff0, "vss");
    b.con(vdd, "p", ff1, "vdd");
    b.con(gnd, "p", ff1, "vss");
    b.con(cmp, "out", ff0, "clk");
    b.con(ff0, "qn", ff0, "d");
    b.con(ff0, "qn", ff1, "clk");
    b.con(ff1, "qn", ff1, "d");
    b.con(ff0, "q", vq0, "p");
    b.con(vq0, "n", gnd, "p");
    b.con(ff1, "q", vq1, "p");
    b.con(vq1, "n", gnd, "p");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.004;
    s.dt = 2e-06;
    s.out_dt = 2e-06;
    b.p
}
