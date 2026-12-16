//! The model check of the signal graph (control blocks, PID controllers, actuators) must report wiring that gives an
//! input two drivers, a driver nothing to drive, a measured channel that does not exist, and limits that contradict
//! each other, each with the way to fix it. Each bad model must produce an issue (error or warning, as stated)
//! containing the quoted fragment; a block input with one wire must produce none of the fan-in message.
//! Structural check of `omp::validate::validate`, no numerical reference. The fragments are the messages of
//! `control.rs` and `control_blocks.rs`.

use crate::common::*;
use omp::demos::txt;
use omp::validate::validate;

fn listing(p: &Project) -> Vec<String> {
    validate(p).iter().map(|i| format!("{}{}", if i.error { "[error] " } else { "[warning] " }, i.msg)).collect()
}

/// Fails unless the check of `p` has an issue (an error when `error`, else a warning) containing `needle`.
fn expect(what: &str, p: &Project, error: bool, needle: &str) {
    let issues = validate(p);
    assert!(
        issues.iter().any(|i| i.error == error && i.msg.contains(needle)),
        "{what}: expected {} containing '{needle}', got {:#?}",
        if error { "an error" } else { "a warning" },
        listing(p)
    );
}

/// Number of issues of `p` whose text contains `needle`.
fn count(p: &Project, needle: &str) -> usize {
    validate(p).iter().filter(|i| i.msg.contains(needle)).count()
}

/// A Heat Flow Source `Q` (its 'P' can be driven) with the given blocks, in a Transient study.
fn with_heater(blocks: &[(&str, &str, Vec<(&str, Value)>)]) -> B {
    let mut b = B::new("signal graph", "");
    b.add("th_heat_source", "Q", 0.0, 0.0, &[("P", f(FnSpec::Const { v: 1.0 }))]);
    for (k, (kind, name, params)) in blocks.iter().enumerate() {
        b.add(kind, name, 200.0 + 200.0 * k as f32, 0.0, params);
    }
    b.p.study.kind = StudyKind::Transient;
    b
}

#[test]
fn signal_input_takes_one_source() {
    let wire = |sources: usize| {
        let mut b = with_heater(&[]);
        let gain = b.add("ctl_gain", "Gain", 600.0, 0.0, &[]);
        for k in 0..sources {
            let s = b.add("ctl_sensor", &format!("Sensor{k}"), 200.0, 200.0 * k as f32, &[("meas", txt("Q | T"))]);
            b.con(s, "out", gain, "in");
        }
        b.p
    };
    let msg =
        "a scalar signal input accepts only one source (use a Signal Sum or Signal Mux to combine multiple signals)";
    expect("two sensors on one gain input", &wire(2), true, "signal input 'in' has 2 wires (Sensor0.out, Sensor1.out)");
    expect("two sensors on one gain input", &wire(2), true, msg);
    assert_eq!(
        count(&wire(1), "a scalar signal input accepts only one source"),
        0,
        "one wire on the gain input: {:#?}",
        listing(&wire(1))
    );
}

#[test]
fn one_driver_per_input() {
    let pid = |name: &str| (("ctl_pid"), name.to_string(), vec![("meas", txt("Q | T")), ("target", txt("Q | P"))]);
    let actuator = |name: &str| ("ctl_actuator", name.to_string(), vec![("target", txt("Q | P"))]);
    let model = |blocks: Vec<(&str, String, Vec<(&str, Value)>)>| {
        let mut b = with_heater(&[]);
        for (k, (kind, name, params)) in blocks.iter().enumerate() {
            b.add(kind, name, 200.0 + 200.0 * k as f32, 0.0, params);
        }
        b.p
    };
    let two_pids = model(vec![pid("Pid1"), pid("Pid2")]);
    expect(
        "two PIDs on Q | P",
        &two_pids,
        true,
        "driven input 'Q | P' is also driven by another controller or actuator (Pid2): one driver per input",
    );
    expect(
        "two PIDs on Q | P (second)",
        &two_pids,
        true,
        "driven input 'Q | P' is also driven by another controller or actuator (Pid1): one driver per input",
    );
    let two_actuators = model(vec![actuator("Act1"), actuator("Act2")]);
    expect(
        "two actuators on Q | P",
        &two_actuators,
        true,
        "driven input 'Q | P' is also driven by another controller or actuator",
    );
    // an actuator next to a PID on the same input is refused on BOTH blocks, with Pid naming Act
    let mixed = model(vec![pid("Pid"), actuator("Act")]);
    expect(
        "PID flagged when sharing Q | P with an actuator",
        &mixed,
        true,
        "driven input 'Q | P' is also driven by another controller or actuator (Act): one driver per input",
    );
    assert!(
        count(&mixed, "is also driven by another controller or actuator") >= 2,
        "both Pid and Act should report the conflict on Q | P: {:#?}",
        listing(&mixed)
    );
    // one driver per input is fine
    assert_eq!(count(&model(vec![pid("Pid")]), "one driver per input"), 0, "single PID flagged");
    assert_eq!(count(&model(vec![actuator("Act")]), "one driver per input"), 0, "single actuator flagged");
}

#[test]
fn driven_input_must_exist_and_be_drivable() {
    let actuator = |target: &str| {
        let b = with_heater(&[("ctl_actuator", "Act", vec![("target", txt(target))])]);
        b.p
    };
    expect(
        "actuator without a target",
        &actuator(""),
        false,
        "no driven input ('Component | attribute'): the actuator does nothing",
    );
    expect("actuator on a missing component", &actuator("Nope | P"), true, "driven input: no component 'Nope'");
    let p = actuator("Q | nothing");
    expect(
        "actuator on an attribute that cannot be driven",
        &p,
        true,
        "attribute 'nothing' of a th_heat_source cannot be driven; possible inputs: Heat Flow Source | P",
    );
    expect("actuator target without a bar", &actuator("QP"), true, "driven input 'QP' is not 'Component | attribute'");
}

#[test]
fn pid_measured_channel_and_limits() {
    let pid = |params: Vec<(&str, Value)>| with_heater(&[("ctl_pid", "Pid", params)]).p;
    expect(
        "PID without a measured channel",
        &pid(vec![("target", txt("Q | P"))]),
        false,
        "no measured channel ('Component | channel'): the controller does nothing",
    );
    expect(
        "PID measuring a missing component",
        &pid(vec![("meas", txt("Nope | T")), ("target", txt("Q | P"))]),
        true,
        "measured channel: no component 'Nope'",
    );
    expect(
        "PID measured channel without a bar",
        &pid(vec![("meas", txt("QT")), ("target", txt("Q | P"))]),
        true,
        "measured channel 'QT' is not 'Component | channel'",
    );
    expect(
        "PID with u_max below u_min",
        &pid(vec![("meas", txt("Q | T")), ("target", txt("Q | P")), ("u_min", n(5.0)), ("u_max", n(1.0))]),
        true,
        "the output maximum (1) is below the output minimum (5)",
    );
}

#[test]
fn block_attribute_and_wireless_rules() {
    let blocks = with_heater(&[
        ("ctl_sensor", "Sensor", vec![]),
        ("ctl_saturate", "Limit", vec![("u_min", n(2.0)), ("u_max", n(1.0))]),
        ("ctl_rate_limit", "Rate", vec![("du_neg", n(5.0)), ("du_pos", n(1.0))]),
        ("ctl_delay", "Delay", vec![("tau", n(-1.0))]),
        ("ctl_wireless_rx", "Receiver", vec![("tag", txt("alpha"))]),
        ("ctl_wireless_tx", "Transmitter", vec![("tag", txt(""))]),
    ])
    .p;
    expect(
        "sensor without a measured channel",
        &blocks,
        false,
        "no measured channel ('Component | channel'): the sensor outputs default_val",
    );
    expect("saturation with u_max below u_min", &blocks, true, "u_max (1) is below u_min (2)");
    expect("rate limit with du_neg above du_pos", &blocks, true, "du_neg (5) exceeds du_pos (1)");
    expect("negative transport delay", &blocks, true, "transport delay τ must be non-negative");
    expect(
        "receiver with no transmitter",
        &blocks,
        false,
        "no Wireless Signal Transmitter publishes tag 'alpha': receiver will hold default_val",
    );
    expect("transmitter with an empty tag", &blocks, true, "wireless transmitter tag cannot be empty");
}
