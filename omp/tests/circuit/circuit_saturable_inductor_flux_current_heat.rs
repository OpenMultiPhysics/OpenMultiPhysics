//! Saturable choke on a current ramp with its heat interface on a thermal mass
//! (example `el_saturable_inductor_flux_current_heat`).
//!
//! Physics, smooth L(i) model with L0 = 10 mH, L_inf = 1 mH, I_sat = 5 A, n = 1:
//!   L_diff(i) = L_inf + (L0 - L_inf) / (1 + (i / I_sat)^2),
//!   psi(i)    = L_inf i + (L0 - L_inf) I_sat atan(i / I_sat)     (its integral, so d psi / d i = L_diff).
//! Both curves are checked on every output sample (tolerances 1e-9 Wb and 1e-9 relative: the channels are evaluated
//! from the same closed form with the solved current). The ramp 0 -> 10 A over 0.1 s and the hold put 10 A through
//! the choke at the end (1e-6 A), where psi = 59.82 mWb and L_diff = 2.8 mH.
//! Heating: R(T) = 0.1 ohm (1 + 0.0039 (T - 25 C)) at the reported winding temperature (1e-4 relative). With the
//! smooth model there is no core loss, so the average heat dissipation is the average copper loss
//! (1/0.2 s) integral of i^2 R dt, bounded by the cold value R_0 (13.33 A^2 s / 0.2 s) = 6.667 W from below and,
//! from above, by R at the final temperature rise of 1.3 K: 6.667 W * (1 + 0.0039 * 1.3) = 6.70 W.
//! Energy balance of the thermal node: C dT + heat that flowed to ambient = average heat dissipation * t_end
//! (0.1 % tolerance, the metric and the node integrate the same step losses).

use crate::common::*;

#[test]
fn saturable_inductor_flux_current_heat() {
    let p = demo_id("el_saturable_inductor_flux_current_heat");
    let r = run(&p, 0);
    let (l0, l_inf, i_sat) = (10e-3, 1e-3, 5.0);
    let i = channel(&r, "Choke", "current");
    let psi = channel(&r, "Choke", "flux linkage");
    let l_diff = channel(&r, "Choke", "inductance L_diff");
    for k in 0..i.len() {
        let x = i[k] / i_sat;
        let psi_ex = l_inf * i[k] + (l0 - l_inf) * i_sat * x.atan();
        let l_ex = l_inf + (l0 - l_inf) / (1.0 + x * x);
        close(psi[k], psi_ex, 1e-9, &format!("flux linkage at sample {k}"));
        assert_rel_close(l_diff[k], l_ex, 1e-9, &format!("L_diff at sample {k}"));
    }
    close(*i.last().unwrap(), 10.0, 1e-6, "final current");
    close(*psi.last().unwrap(), 0.059821692, 1e-6, "flux linkage at 10 A");
    assert_rel_close(*l_diff.last().unwrap(), 2.8e-3, 1e-6, "L_diff at 10 A");

    let r_w = last(&r, "Choke", "winding resistance");
    let t_w = last(&r, "Choke", "temperature");
    assert_rel_close(r_w, 0.1 * (1.0 + 0.0039 * (t_w - 25.0)), 1e-4, "winding resistance R(T)");

    let t_end = *r.time.last().unwrap();
    let copper = metric(&r, "Choke", "average copper loss");
    let core_loss = metric(&r, "Choke", "average core loss");
    let total = metric(&r, "Choke", "average heat dissipation");
    let cold = 0.1 * (100.0 * 100.0 * 0.1 * 0.1 * 0.1 / 3.0 + 100.0 * 0.1) / 0.2;
    assert!(
        copper >= cold * (1.0 - 1e-3) && copper <= cold * (1.0 + 0.0039 * 1.3),
        "average copper loss {copper} W vs cold {cold} W"
    );
    close(core_loss, 0.0, 1e-9, "no core loss in the smooth model");
    assert_rel_close(total, copper + core_loss, 1e-9, "heat dissipation = copper + core");

    let d_t = last(&r, "Core", "temperature") - 298.15;
    let to_ambient = last(&r, "Rsa", "heat transferred");
    assert!(d_t > 0.5 && to_ambient > 0.0, "core must heat: dT = {d_t} K, to ambient = {to_ambient} J");
    assert_rel_close(1.0 * d_t + to_ambient, total * t_end, 1e-3, "core energy balance");
}
