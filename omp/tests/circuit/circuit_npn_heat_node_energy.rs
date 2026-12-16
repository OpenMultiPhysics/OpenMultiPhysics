//! NPN dissipation into a thermal node (example `el_npn_heat_node_dissipation`).
//!
//! Physics: a collector resistor R_c = 47 ohm from V_cc = 10 V and a base resistor R_b = 4.3 kohm from V_bb = 5 V bias
//! the transistor; its terminal voltages therefore obey V_CE = V_cc - R_c I_C and V_BE = V_bb - R_b I_B at every
//! output (Kirchhoff, tolerance 1e-6 V). The power delivered into the device is P = V_CE I_C + V_BE I_B, which the `power`
//! channel must reproduce (1e-6 relative), and with the emitter at ground I_E = I_C + I_B in magnitude (1e-7 A: the engine closes KCL to its Newton tolerance).
//! The heat interface is wired to a 2 J/K mass with no path to ambient, so the node energy is the time integral of the
//! dissipation: C (T_end - T_0) = integral of P dt. It is compared with the "average heat dissipation" metric times
//! t_end (0.1 %: the exchange is staggered by one 0.5 s Run Setup step) and with the trapezoidal integral of the output
//! samples (0.5 %: 1 s output grid, P varies by 2 % over the run). The transistor heats the node by more than 20 K, the
//! reported junction temperature equals the node temperature, V_BE falls and I_C rises as it heats (thermal feedback).

use crate::common::*;

#[test]
fn npn_heat_node_energy() {
    let r = run(&demo_id("el_npn_heat_node_dissipation"), 0);
    let t = &r.time;
    let (vce, vbe, ic, ib, ie) = (
        channel(&r, "Q1", "Vce"),
        channel(&r, "Q1", "Vbe"),
        channel(&r, "Q1", "Ic"),
        channel(&r, "Q1", "Ib"),
        channel(&r, "Q1", "Ie"),
    );
    let (pw, tj, node) = (channel(&r, "Q1", "power"), channel(&r, "Q1", "Tj"), channel(&r, "Die", "temperature"));
    let n_s = t.len();
    for k in 0..n_s {
        close(vce[k], 10.0 - 47.0 * ic[k], 1e-6, &format!("V_CE loop at sample {k}"));
        close(vbe[k], 5.0 - 4300.0 * ib[k], 1e-6, &format!("V_BE loop at sample {k}"));
        assert_rel_close(pw[k], vce[k] * ic[k] + vbe[k] * ib[k], 1e-6, &format!("power at sample {k}"));
        close(ie[k].abs(), ic[k] + ib[k], 1e-7, &format!("emitter current at sample {k}"));
    }
    let t_end = *t.last().unwrap();
    let d_t = node[n_s - 1] - 298.15;
    assert!(d_t > 20.0, "node must heat by more than 20 K, got {d_t}");
    let e_node = 2.0 * d_t;
    let p_avg = metric(&r, "Q1", "average heat dissipation");
    assert_rel_close(e_node, p_avg * t_end, 1e-3, "C dT vs average dissipation * t_end");
    let e_int: f64 = (1..n_s).map(|k| 0.5 * (pw[k] + pw[k - 1]) * (t[k] - t[k - 1])).sum();
    assert_rel_close(e_node, e_int, 5e-3, "C dT vs integral of the power channel");
    close(tj[n_s - 1], node[n_s - 1] - 273.15, 1e-6, "junction temperature = node temperature");
    assert!(
        vbe[n_s - 1] < vbe[1] && ic[n_s - 1] > ic[1],
        "thermal feedback: V_BE {} -> {} V, I_C {} -> {} A",
        vbe[1],
        vbe[n_s - 1],
        ic[1],
        ic[n_s - 1]
    );
}
