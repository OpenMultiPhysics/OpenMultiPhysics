//! Model rules of the circuit components.

use crate::common::*;
use omp::validate::validate;

fn errors(p: &Project) -> Vec<String> {
    validate(p).into_iter().filter(|i| i.error).map(|i| i.text(p)).collect()
}

#[test]
fn circuit_model_checks() {
    // all circuit examples are valid
    for id in [
        "el_rc_step",
        "el_rlc_step",
        "el_rlc_ac",
        "el_buck",
        "el_boost",
        "el_inverter_rl",
        "el_rectifier",
        "el_induction_vhz",
        "el_pmsm_foc",
        "el_dc_motor_arm",
    ] {
        assert!(errors(&demo_id(id)).is_empty(), "{id}: {:?}", errors(&demo_id(id)));
    }
    // no ground
    let mut b = B::new("x", "");
    let v = b.add("el_vsource", "V1", 0.0, 0.0, &[]);
    let r = b.add("el_resistor", "R1", 100.0, 0.0, &[]);
    b.con(v, "p", r, "p");
    b.con(v, "n", r, "n");
    assert!(errors(&b.p).iter().any(|e| e.contains("Ground")));
    // shorted source and a loop of sources
    let mut b = B::new("x", "");
    let v = b.add("el_vsource", "V1", 0.0, 0.0, &[]);
    let g = b.add("el_ground", "GND", 100.0, 0.0, &[]);
    b.con(v, "p", g, "p");
    b.con(v, "n", g, "p");
    assert!(errors(&b.p).iter().any(|e| e.contains("short-circuited")));
    let mut b = B::new("x", "");
    let (v1, v2) = (b.add("el_vsource", "V1", 0.0, 0.0, &[]), b.add("el_vsource", "V2", 0.0, 100.0, &[]));
    let g = b.add("el_ground", "GND", 100.0, 0.0, &[]);
    b.con(v1, "p", v2, "p");
    b.con(v1, "n", g, "p");
    b.con(v2, "n", g, "p");
    assert!(errors(&b.p).iter().any(|e| e.contains("loop of voltage sources")));
    // a controller without converter / machine
    let mut b = B::new("x", "");
    b.add("el_ground", "GND", 0.0, 0.0, &[]);
    b.add("el_foc", "FOC", 100.0, 0.0, &[]);
    let e = errors(&b.p);
    assert!(e.iter().any(|x| x.contains("cmd interface")) && e.iter().any(|x| x.contains("meas interface")), "{e:?}");
    // electrical and shaft interfaces cannot be mixed
    let mut b = B::new("x", "");
    let m = b.add("el_pmsm", "M", 0.0, 0.0, &[]);
    let s = b.add("shaft", "S", 100.0, 0.0, &[]);
    b.con(m, "a", s, "shaft");
    assert!(!errors(&b.p).is_empty());
}
