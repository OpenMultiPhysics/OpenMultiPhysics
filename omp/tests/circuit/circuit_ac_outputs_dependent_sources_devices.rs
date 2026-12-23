//! AC small-signal outputs of the elements that had none: dependent sources, ideal transformer, diodes and an averaged
//! converter leg. Every element is driven by a 1 V AC source (zero DC unless noted); amplitudes (spectra at 50 and 100 Hz):
//! * VCVS μ = 3, control v(In): voltage 3 V, current 3 V / 1 kΩ = 3 mA;
//! * VCCS g_m = 2 mS: current 2 mA, voltage 2 mA·500 Ω = 1 V;
//! * CCVS r_m = 2 kΩ, control current 1 V / 1 kΩ = 1 mA: voltage 2 V, current 2 V / 1 kΩ = 2 mA;
//! * CCCS β = 5: current 5 mA, voltage 5 mA·200 Ω = 1 V;
//! * ideal transformer n = 4, secondary 10 Ω: primary voltage 1 V, secondary 0.25 V, primary current 0.25/10/4 = 6.25 mA;
//! * Shockley diode (I_s = 1 pA, n = 1) biased at DC 5 V through 1 kΩ: V_d from the bias equation (0.5742 V), small signal
//!   g = I_s/V_T·exp(V_d/V_T) (V_T = 25.852 mV): current 1/(R + 1/g) = 0.99419 mA, voltage (1/g)/(R + 1/g);
//! * piecewise-linear diode (V_f = 0.7 V, r_d = 10 mΩ) conducting at DC 5 V through 1 kΩ: current 1/(R + r_d), voltage
//!   r_d·i;
//! * averaged half bridge (default duty 0.75, mean output (2·duty − 1)·V_dc, here 1 V AC on the DC link), 10 Ω: output
//!   voltage 0.5 V, output current 50 mA, DC link voltage 1 V.
//! Tolerance 1e-4 relative (exact linear algebra; the nΩ-size gain of the sense branches and the 1e-12 S GMIN are below).

use crate::common::*;

#[test]
fn ac_sweep_reports_dependent_sources_transformer_diodes_and_legs() {
    let mut m = B::new("AC outputs", "");
    let g = m.add("el_ground", "GND", 0.0, 0.0, &[]);
    let v1 = m.add("el_vsource", "V1", 0.0, 0.0, &[("dc", n(0.0)), ("ac_mag", n(1.0))]);
    let rin = m.add("el_resistor", "Rin", 100.0, 0.0, &[("r", n(1000.0))]);
    m.con(v1, "p", rin, "p");
    m.con(rin, "n", g, "p");
    m.con(v1, "n", g, "p");
    // dependent sources
    let e1 = m.add("el_vcvs", "E1", 200.0, 0.0, &[("mu", n(3.0))]);
    let re = m.add("el_resistor", "RE", 300.0, 0.0, &[("r", n(1000.0))]);
    m.con(e1, "cp", v1, "p");
    m.con(e1, "cn", g, "p");
    m.con(e1, "p", re, "p");
    m.con(re, "n", g, "p");
    m.con(e1, "n", g, "p");
    let g1 = m.add("el_vccs", "G1", 200.0, 100.0, &[("gm", n(2e-3))]);
    let rg = m.add("el_resistor", "RG", 300.0, 100.0, &[("r", n(500.0))]);
    m.con(g1, "cp", v1, "p");
    m.con(g1, "cn", g, "p");
    m.con(g1, "p", rg, "p");
    m.con(rg, "n", g, "p");
    m.con(g1, "n", g, "p");
    let h1 = m.add("el_ccvs", "H1", 200.0, 200.0, &[("rm", n(2000.0))]);
    let r1 = m.add("el_resistor", "R1", 300.0, 200.0, &[("r", n(1000.0))]);
    let rh = m.add("el_resistor", "RH", 400.0, 200.0, &[("r", n(1000.0))]);
    m.con(v1, "p", h1, "cp");
    m.con(h1, "cn", r1, "p");
    m.con(r1, "n", g, "p");
    m.con(h1, "p", rh, "p");
    m.con(rh, "n", g, "p");
    m.con(h1, "n", g, "p");
    let f1 = m.add("el_cccs", "F1", 200.0, 300.0, &[("beta", n(5.0))]);
    let r2 = m.add("el_resistor", "R2", 300.0, 300.0, &[("r", n(1000.0))]);
    let rf = m.add("el_resistor", "RF", 400.0, 300.0, &[("r", n(200.0))]);
    m.con(v1, "p", f1, "cp");
    m.con(f1, "cn", r2, "p");
    m.con(r2, "n", g, "p");
    m.con(f1, "p", rf, "p");
    m.con(rf, "n", g, "p");
    m.con(f1, "n", g, "p");
    // ideal transformer
    let t1 = m.add("el_ideal_transformer", "T1", 200.0, 400.0, &[("ratio", n(4.0))]);
    let rt = m.add("el_resistor", "RT", 300.0, 400.0, &[("r", n(10.0))]);
    m.con(t1, "p1", v1, "p");
    m.con(t1, "n1", g, "p");
    m.con(t1, "p2", rt, "p");
    m.con(rt, "n", g, "p");
    m.con(t1, "n2", g, "p");
    // Shockley diode
    let vd = m.add("el_vsource", "Vd", 500.0, 0.0, &[("dc", n(5.0)), ("ac_mag", n(1.0))]);
    let rd = m.add("el_resistor", "Rd", 600.0, 0.0, &[("r", n(1000.0))]);
    let d1 = m.add("el_diode", "D1", 700.0, 0.0, &[("mode", ch("Shockley (exponential)"))]);
    m.con(vd, "p", rd, "p");
    m.con(rd, "n", d1, "p");
    m.con(d1, "n", g, "p");
    m.con(vd, "n", g, "p");
    // piecewise-linear diode
    let vp = m.add("el_vsource", "Vp", 500.0, 100.0, &[("dc", n(5.0)), ("ac_mag", n(1.0))]);
    let rp = m.add("el_resistor", "Rp", 600.0, 100.0, &[("r", n(1000.0))]);
    let d2 = m.add(
        "el_diode",
        "D2",
        700.0,
        100.0,
        &[("preset", ch("Custom")), ("vf", n(0.7)), ("rd", n(0.01)), ("thermal", b(false))],
    );
    m.con(vp, "p", rp, "p");
    m.con(rp, "n", d2, "p");
    m.con(d2, "n", g, "p");
    m.con(vp, "n", g, "p");
    // averaged half bridge
    let vdc = m.add("el_vsource", "Vdc", 500.0, 200.0, &[("dc", n(100.0)), ("ac_mag", n(1.0))]);
    let hb = m.add("el_half_bridge", "HB", 600.0, 200.0, &[]);
    let rl = m.add("el_resistor", "RL", 700.0, 200.0, &[("r", n(10.0))]);
    m.con(vdc, "p", hb, "dcp");
    m.con(vdc, "n", g, "p");
    m.con(hb, "dcn", g, "p");
    m.con(hb, "out", rl, "p");
    m.con(rl, "n", g, "p");
    let mut p = m.p;
    p.study.kind = StudyKind::Frequency;
    p.study.f_min = 50.0;
    p.study.f_max = 100.0;
    p.study.n_freq = 2;
    p.study.freq_log = false;
    let res = run(&p, 0);
    let amp = |comp: &str, name: &str| -> Vec<f64> {
        res.spectra
            .iter()
            .find(|s| s.comp == comp && s.name == name)
            .unwrap_or_else(|| panic!("spectrum {comp}:{name}"))
            .data
            .clone()
    };
    let check = |comp: &str, name: &str, ex: f64| {
        for a in amp(comp, name) {
            assert_rel_below(a, ex, 1e-4, &format!("{comp} {name}"));
        }
    };
    check("E1", "voltage amplitude", 3.0);
    check("E1", "current amplitude", 3e-3);
    check("G1", "current amplitude", 2e-3);
    check("G1", "voltage amplitude", 1.0);
    check("H1", "voltage amplitude", 2.0);
    check("H1", "current amplitude", 2e-3);
    check("F1", "current amplitude", 5e-3);
    check("F1", "voltage amplitude", 1.0);
    check("T1", "primary voltage amplitude", 1.0);
    check("T1", "secondary voltage amplitude", 0.25);
    check("T1", "primary current amplitude", 0.25 / 10.0 / 4.0);
    // Shockley diode: bias point by bisection (25 °C)
    let (is, nvt) = (1e-12_f64, omp::circuit::semi::thermal_voltage(25.0));
    let (mut lo, mut hi) = (0.0_f64, 5.0_f64);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if (5.0 - mid) / 1000.0 - is * ((mid / nvt).exp() - 1.0) > 0.0 { lo = mid } else { hi = mid }
    }
    let gd = is / nvt * (lo / nvt).exp() + 1e-12;
    check("D1", "current amplitude", 1.0 / (1000.0 + 1.0 / gd));
    check("D1", "voltage amplitude", (1.0 / gd) / (1000.0 + 1.0 / gd));
    check("D2", "current amplitude", 1.0 / (1000.0 + 0.01));
    check("D2", "voltage amplitude", 0.01 / (1000.0 + 0.01));
    check("HB", "leg output voltage amplitude", 0.5);
    check("HB", "leg output current amplitude", 0.05);
    check("HB", "leg DC link voltage amplitude", 1.0);
}
