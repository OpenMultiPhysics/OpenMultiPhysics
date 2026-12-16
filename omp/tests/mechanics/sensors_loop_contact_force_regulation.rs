//! Contact-force feedback loop: a block (m = 2 kg) rests on a floor and is pressed down by a Linear Actuator. A Contact Force Sensor
//! reads the normal force fn = m g + F; a Signal Sum forms F_t - fn (F_t = 40 N), a State-Space block integrates it with gain
//! K_i = 5 1/s and a Signal Actuator writes the integral to the actuator force F. So F' = K_i (F_t - m g - F) and
//!   F(t) = (F_t - m g)(1 - exp(-K_i t)),  fn(t) = F_t - (F_t - m g) exp(-K_i t),
//! F -> F_t - m g = 20.38 N, fn -> 40 N with the time constant 0.2 s (fn = 30 N at 0.142 s), and the tangential force stays zero.
//! The run lasts 10 time constants. The sensor reading and the command are held for one 1 ms step, a delay of 0.5 % of the time
//! constant that moves fn by under 0.5 N at the start, and the NSC contact force carries solver noise of a few percent of m g;
//! tolerances: trajectory 4 % of F_t (1.6 N), final values 2 %, tangential force below 0.1 N.

use crate::common::*;

fn num_of(p: &Project, comp: &str, key: &str) -> f64 {
    match p.components.iter().find(|c| c.name == comp).unwrap_or_else(|| panic!("no component {comp}")).params.get(key)
    {
        Some(Value::Num(v)) => *v,
        other => panic!("{comp}.{key} = {other:?}"),
    }
}

fn text_of(p: &Project, comp: &str, key: &str) -> String {
    match p.components.iter().find(|c| c.name == comp).unwrap_or_else(|| panic!("no component {comp}")).params.get(key)
    {
        Some(Value::Text(s)) => s.clone(),
        other => panic!("{comp}.{key} = {other:?}"),
    }
}

#[test]
fn contact_force_integral_loop_regulates_the_normal_force() {
    let p = demo_id("sens_contact_force_regulation");
    let m = num_of(&p, "Block", "mass");
    let g = -p.study.gravity[2];
    let f_t = num_of(&p, "Error", "bias");
    let ki: f64 = text_of(&p, "Integrator", "b_mat").trim().parse().expect("integrator gain");
    let (w, push_final) = (m * g, f_t - m * g);
    assert!(
        (ki - 5.0).abs() < 1e-12 && (f_t - 40.0).abs() < 1e-12 && (push_final - 20.38).abs() < 0.01,
        "example constants changed"
    );
    let r = run(&p, 0);
    let t = r.time.clone();
    assert!(t[t.len() - 1] >= 1.99);
    let fnn = channel(&r, "Contact", "fn");
    let ft = channel(&r, "Contact", "ft");
    let push: Vec<f64> = channel(&r, "Push", "force").iter().map(|x| x.abs()).collect(); // magnitude: the sign convention of the channel is not part of this check
    let (mut worst_fn, mut worst_f) = (0.0_f64, 0.0_f64);
    // Start at i = 1: sample 0 is the pre-step t = 0 state before NSC contact multipliers are solved.
    for i in 1..t.len() {
        worst_fn = worst_fn.max((fnn[i] - (f_t - push_final * (-ki * t[i]).exp())).abs());
        worst_f = worst_f.max((push[i] - push_final * (1.0 - (-ki * t[i]).exp())).abs());
    }
    assert!(worst_fn < 0.04 * f_t, "worst normal-force deviation {worst_fn} N (4 % of F_t = {} N)", 0.04 * f_t);
    assert!(worst_f < 0.04 * f_t, "worst push-force deviation {worst_f} N");
    // start: the block rests (fn = m g); end: regulated
    assert_rel_close(fnn[1], w, 0.05, "initial normal force m g");
    let tail: Vec<usize> = (0..t.len()).filter(|&i| t[i] >= 1.5).collect();
    let mean = |y: &[f64]| tail.iter().map(|&i| y[i]).sum::<f64>() / tail.len() as f64;
    assert_rel_close(mean(&fnn), f_t, 0.02, "regulated normal force");
    assert_rel_close(mean(&push), push_final, 0.02, "final push force F_t - m g");
    assert_rel_close(mean(&channel(&r, "PushCmd", "command")), push_final, 0.02, "final actuator command");
    // no tangential force; the block stays on the floor
    assert!(
        ft.iter().all(|x| x.abs() < 0.1),
        "tangential force up to {}",
        ft.iter().fold(0.0_f64, |a, b| a.max(b.abs()))
    );
    let z = channel(&r, "Block", "position z");
    assert!(
        z.iter().all(|&v| (v - z[0]).abs() < 2e-3),
        "block moved by {} m",
        z.iter().fold(0.0_f64, |a, &b| a.max((b - z[0]).abs()))
    );
    // the 30 N crossing time tau ln((F_t - m g)/(F_t - 30)) = 0.142 s
    let i30 = fnn.iter().position(|&x| x >= 30.0).expect("fn never reaches 30 N");
    let t30 = (push_final / (f_t - 30.0)).ln() / ki;
    close(t[i30], t30, 0.05, "time to reach 30 N");
}
