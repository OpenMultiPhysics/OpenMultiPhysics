//! DC motor on a free housing with its winding heat interface on a thermal node (example `housing_dc_motor_heat`): 12 V,
//! R_a = 1 Ω, k = 0.05 N·m/A, flywheel 0.002 kg·m², frame 0.1 kg·m² about the shaft axis, winding node 5 J/K with 2 K/W
//! to a 25 °C ambient. (1) Angular momentum: J_f·ω_f + J_b·ω_b = 0 at every sample (1e-3 of the exchanged momentum;
//! the 1e-6 kg·m² reaction shaft rides with the frame), and the frame turns against the flywheel. (2) Energy: the supply
//! delivers ½J_f·ω_f² + ½J_b·ω_b² + ∫R_a·i² dt (2 %: the 5 ms output samples of the start-up current, which falls from
//! 12 A in 60 ms, limit the trapezoidal integral of the copper loss). (3) Heat: the copper loss enters the node,
//! ∫P_cu dt = C·(T − T₀) + (heat passed to the ambient) (2 %, same sampling), the node warms, and the winding
//! temperature channel of the motor equals the node temperature.

use crate::common::*;

#[test]
fn dc_motor_reaction_and_winding_heat() {
    let p = demo_id("housing_dc_motor_heat");
    let r = run(&p, 0);
    let (jf, jb, c_th) = (0.002, 0.1, 5.0);
    let wf = channel(&r, "Flywheel", "speed");
    let wb = channel(&r, "Frame", "angular velocity z");
    let exchanged = wb.iter().fold(0.0f64, |a, x| a.max((jb * x).abs()));
    assert!(exchanged > 0.3, "the frame takes no reaction: {exchanged} kg·m²/s");
    for (k, (a, c)) in wf.iter().zip(&wb).enumerate() {
        let l = jf * a + jb * c;
        assert_abs_below(
            l,
            0.0,
            1e-3 * exchanged,
            &format!("sample {k}: angular momentum (flywheel {a} rad/s, frame {c} rad/s)"),
        );
    }
    assert!(wf.last().unwrap() * wb.last().unwrap() < 0.0, "frame turns with the flywheel");
    // energy
    let trapz =
        |y: &[f64]| -> f64 { (1..r.time.len()).map(|k| 0.5 * (y[k] + y[k - 1]) * (r.time[k] - r.time[k - 1])).sum() };
    let cu = trapz(&channel(&r, "Motor", "copper loss"));
    let ke = 0.5 * jf * wf.last().unwrap().powi(2) + 0.5 * jb * wb.last().unwrap().powi(2);
    assert_rel_close(
        ke + cu,
        last(&r, "Battery", "energy delivered"),
        0.02,
        "supply energy = kinetic energy + copper loss",
    );
    // heat
    let t_node = channel(&r, "Winding", "temperature");
    let stored = c_th * (t_node.last().unwrap() - 298.15);
    let passed = last(&r, "Rth", "heat transferred");
    assert!(stored > 10.0, "the winding node did not warm: {stored} J stored");
    assert_rel_close(stored + passed, cu, 0.02, "heat in the node + heat to the ambient = copper loss");
    close(
        last(&r, "Motor", "winding temperature") + 273.15,
        *t_node.last().unwrap(),
        1e-3,
        "motor winding temperature against the node",
    );
}
