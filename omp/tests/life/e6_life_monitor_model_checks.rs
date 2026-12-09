//! Model checks of the life monitors (`omp::life::validate`): a monitor that names a missing component is an error, an empty
//! channel is a warning, a valid monitor and a monitor of an existing channel give no issue, and an unphysical S-N curve is an error.

use crate::common::*;
use omp::demos::txt;
use omp::validate::Issue;

fn project(meas: &str, extra: &[(&str, Value)]) -> Project {
    let mut b = B::new("life checks", "");
    let v = b.add("el_vsource", "V1", 0.0, 0.0, &[("dc", n(1.0))]);
    let r = b.add("el_resistor", "R1", 100.0, 0.0, &[("r", n(10.0))]);
    let g = b.add("el_ground", "GND", 50.0, 100.0, &[]);
    b.con(v, "p", r, "p");
    b.con(v, "n", g, "p");
    b.con(r, "n", g, "p");
    let mut params = vec![("meas", txt(meas)), ("scale", n(1e6))];
    params.extend_from_slice(extra);
    b.add("ctl_life_fatigue", "Monitor", 200.0, 0.0, &params);
    b.p
}

fn issues(p: &Project) -> Vec<Issue> {
    let mut out = vec![];
    omp::life::validate(p, &mut out);
    out
}

#[test]
fn missing_component_is_an_error() {
    let out = issues(&project("Nobody | voltage", &[]));
    assert!(out.iter().any(|i| i.error && i.msg.contains("Nobody")), "{out:?}");
}

#[test]
fn empty_channel_is_a_warning() {
    let out = issues(&project("", &[]));
    assert!(out.iter().any(|i| !i.error && i.msg.contains("no measured channel")), "{out:?}");
    assert!(out.iter().all(|i| !i.error), "{out:?}");
}

#[test]
fn valid_monitor_has_no_issue_and_bad_curve_is_an_error() {
    let out = issues(&project("R1 | voltage", &[]));
    assert!(out.is_empty(), "{out:?}");
    // a positive Basquin exponent is not a fatigue curve
    let out = issues(&project("R1 | voltage", &[("b", n(0.1))]));
    assert!(out.iter().any(|i| i.error && i.msg.contains("negative")), "{out:?}");
    // a monitor cannot measure another monitor
    let mut p = project("R1 | voltage", &[]);
    let id = p.components.iter().position(|c| c.name == "Monitor").unwrap();
    let mut other = p.components[id].clone();
    other.id += 100;
    other.name = "Monitor2".into();
    other.params.insert("meas".into(), txt("Monitor | damage"));
    p.components.push(other);
    let out = issues(&p);
    assert!(out.iter().any(|i| i.error && i.msg.contains("no channels to measure")), "{out:?}");
}
