#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Low-side chopper: 400 V bus, IGBT switched at 10 kHz and 50 % duty, freewheel diode, 10 ohm load and a 5 mH inductor with
/// 0.2 ohm winding resistance. The IGBT, the diode and the inductor winding share one heat sink (thermal mass) that is
/// connected to ambient through a thermal resistance.
pub fn build() -> Project {
    let mut b = B::new(
        "Chopper on a shared heat sink - IGBT, freewheel diode and inductor winding heat one thermal mass",
        "A 400 V bus feeds a 10 Ω load in series with a 5 mH inductor (winding resistance 0.2 Ω at 25 °C, copper coefficient 0.0039 /K) through an IGBT (generic 1200 V / 75 A) that is switched by a 10 kHz, 15 V trailing-edge PWM source at 50 % duty; a generic 1200 V SiC Schottky diode freewheels the load current. The heat interfaces of the IGBT, the diode and the inductor are wired to one heat sink (thermal mass, 1 J/K, 298.15 K) that is connected to a 298.15 K ambient through 0.2 K/W; the 20 ms run is much shorter than the sink time constant C · R = 0.2 s, so the sink is still heating up (a few kelvin). Expected: the mean load current settles towards 0.5 · 400 V / 10.2 Ω ≈ 19.6 A minus the device drops (about 19 A; the 75 A rating is not approached). The energy that the three devices dissipate (average conduction + switching loss of the IGBT, conduction + switching loss of the diode, copper loss of the winding; each average × run time) equals the heat stored in the sink, C · ΔT, plus the heat that has flowed to ambient through the 0.2 K/W resistance. The winding resistance follows R(T) = 0.2 Ω · (1 + 0.0039 · (T − 25 °C)) at the winding temperature, and the junction of the IGBT is warmer than the sink.",
    );
    let vdc = b.add("el_vsource", "Vdc", 80.0, 200.0, &[("dc", n(400.0))]);
    let gate = b.add("el_pwm", "Gate", 80.0, 440.0, &[("lo", n(0.0)), ("hi", n(15.0)), ("fsw", n(10000.0)), ("duty", fc(0.5)), ("carrier", ch("Sawtooth (trailing edge)"))]);
    let q1 = b.add("el_igbt", "Q1", 340.0, 200.0, &[("preset", ch("Generic 1200 V / 75 A IGBT")), ("thermal", yes())]);
    let dfw = b.add("el_diode", "Dfw", 340.0, 440.0, &[("preset", ch("Generic 1200 V / 30 A SiC Schottky")), ("thermal", no())]);
    let rload = b.add("el_resistor", "Rload", 600.0, 200.0, &[("r", n(10.0))]);
    let l1 = b.add("el_inductor", "L1", 800.0, 200.0, &[("l", n(5e-3)), ("r", n(0.2))]);
    let sink = b.add("th_mass", "HeatSink", 560.0, 600.0, &[("c", n(1.0)), ("T0", n(298.15))]);
    let rsa = b.add("th_conduction", "Rsa", 800.0, 600.0, &[("mode", ch("Thermal resistance")), ("r", n(0.2))]);
    let amb = b.add("th_temperature", "Ambient", 1000.0, 600.0, &[("T", fc(298.15))]);
    let mut k = 0;
    let mut gnd = |b: &mut B, x: f32, y: f32, comp: u32, iface: &str| {
        let g = b.add("el_ground", &format!("GND{}", k), x, y, &[]);
        b.con(comp, iface, g, "p");
        k += 1;
    };
    b.con(vdc, "p", q1, "c");
    gnd(&mut b, 80.0, 300.0, vdc, "n");
    b.con(gate, "p", q1, "g");
    b.con(gate, "n", q1, "e");
    b.con(q1, "e", dfw, "n");
    gnd(&mut b, 340.0, 540.0, dfw, "p");
    b.con(q1, "e", rload, "p");
    b.con(rload, "n", l1, "p");
    gnd(&mut b, 800.0, 300.0, l1, "n");
    for dev in [q1, dfw, l1] {
        b.con(dev, "heat", sink, "node");
    }
    b.con(rsa, "a", sink, "node");
    b.con(rsa, "b", amb, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.02;
    s.dt = 5e-6;
    s.out_dt = 5e-5;
    s.circuit.sw_points = 20.0;
    b.p
}
