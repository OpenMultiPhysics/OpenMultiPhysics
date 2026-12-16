//! End to end on a circuit: a sine voltage of 100 V at 50 Hz across a resistor is scaled to a stress of 280 MPa amplitude
//! (2.8e6 Pa/V). With sigma_a = 900 MPa (2N)^-0.09 the life of the 280 MPa cycles is N = 0.5 (280/900)^(-1/0.09) = 215398.157,
//! and 20 periods sampled from zero to zero are 19.5 full cycles of range 560 MPa plus two half cycles of 280 MPa
//! (negligible damage: N(140 MPa) = 5e8), so D = 19.5 / N = 9.053e-5 and the life of a repeated 0.4 s history is 0.4 / D = 4419 s.
//! The post-processing entry point (`fatigue_tool`, the MCP tool) gives the same damage on the saved channel.

use crate::common::*;
use crate::{metric, run_life};
use omp::demos::txt;
use omp::life::monitor::*;
use omp::life::sn::SnCurve;

fn model() -> Project {
    let mut b = B::new("life circuit sine", "");
    let v = b.add("el_vsource", "V1", 0.0, 0.0, &[("wave", ch("Sine")), ("amp", n(100.0)), ("freq", n(50.0))]);
    let r = b.add("el_resistor", "R1", 100.0, 0.0, &[("r", n(10.0))]);
    let g = b.add("el_ground", "GND", 50.0, 100.0, &[]);
    b.con(v, "p", r, "p");
    b.con(v, "n", g, "p");
    b.con(r, "n", g, "p");
    b.add(
        "ctl_life_fatigue",
        "Monitor",
        200.0,
        0.0,
        &[("meas", txt("R1 | voltage")), ("scale", n(2.8e6)), ("sf", n(900e6)), ("b", n(-0.09)), ("se", n(0.0))],
    );
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 0.4;
    p.study.dt = 1e-4;
    p.study.out_dt = 1e-4;
    p
}

#[test]
fn monitor_damage_equals_n_over_n() {
    let res = run_life(&model());
    let nf = 0.5 * (280e6f64 / 900e6).powf(-1.0 / 0.09);
    assert!(rel(nf, 215398.157) < 1e-6);
    let d = metric(&res, "Monitor", "damage");
    assert!(rel(d, 19.5 / nf) < 5e-3, "damage {d} vs {}", 19.5 / nf);
    assert!((metric(&res, "Monitor", "cycles counted") - 20.5).abs() < 0.01);
    assert!(rel(metric(&res, "Monitor", "max stress range"), 560e6) < 5e-3);
    let life_h = metric(&res, "Monitor", "life");
    assert!(rel(life_h * 3600.0, 0.4 / (19.5 / nf)) < 5e-3, "life {life_h} h");
    // the damage history channel ends at the total damage
    let h = channel(&res, "Monitor", "damage");
    assert!(rel(*h.last().unwrap(), d) < 1e-9);
}

#[test]
fn post_processing_api_on_a_result_channel() {
    let mut res = run(&model(), 0);
    res.metrics.clear();
    let nf = 0.5 * (280e6f64 / 900e6).powf(-1.0 / 0.09);
    let curve = SnCurve::basquin(900e6, -0.09);
    let sa = StressAnalysis {
        curve,
        gate: 0.0,
        nseg: 8,
        f_min: 0.0,
        f_max: 0.0,
        steinberg: omp::life::spectral::Steinberg { z_allow: 1e-3, n_ref: 2e7, b: 6.4 },
        fn_hz: 0.0,
    };
    let rep =
        analyze_stress_channel(&res, "R1 | voltage", 2.8e6, 0.0, omp::life::monitor::METHODS[0], &sa, 0.0).unwrap();
    assert!(rel(rep.get("damage").unwrap(), 19.5 / nf) < 5e-3);
    // the JSON entry point of the MCP tool
    let text = omp::life::fatigue_tool(
        &res,
        &serde_json::json!({"channel": "R1 | voltage", "scale": 2.8e6, "sf": 900e6, "b": -0.09}),
    )
    .unwrap();
    assert!(text.contains("damage") && text.contains("R1 | voltage"), "{text}");
    // a Dirlik estimate of a sine is the narrow-band value: Rayleigh stress of rms 280 MPa / sqrt 2
    let sp = serde_json::json!({"channel": "R1 | voltage", "scale": 2.8e6, "sf": 900e6, "b": -0.09, "method": "narrow_band"});
    let text = omp::life::fatigue_tool(&res, &sp).unwrap();
    assert!(text.contains("stress rms"), "{text}");
    assert!(omp::life::fatigue_tool(&res, &serde_json::json!({"scale": 1.0})).is_err());
    assert!(omp::life::fatigue_tool(&res, &serde_json::json!({"channel": "Nobody | x"})).is_err());
}
