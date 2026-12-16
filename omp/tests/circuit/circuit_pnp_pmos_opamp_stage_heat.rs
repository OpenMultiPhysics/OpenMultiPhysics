//! Self-heating PNP, PMOS and inverting op-amp stages, each heat interface on its own thermal mass
//! (example `el_pnp_pmos_opamp_stage_heat`).
//!
//! PNP (I_e = 20 mA from an ideal source, base grounded, no Early effect, no parasitic resistances):
//!   I_c = -beta_F(T) I_b with beta_F(T) = beta_F0 (T/T_nom)^XTB (XTB = 1.5, beta_F0 = 100, T_nom = 298.15 K),
//!   V_eb = V_t ln(|I_c| / I_s(T)), I_s(T) = I_s0 (T/T_nom)^XTI exp(-E_g/V_t + E_g/V_t,nom) (XTI = 3, E_g = 1.11 eV),
//!   I_c + I_b + I_e = 0 (Kirchhoff), P = V_ec |I_c| + V_eb |I_b|.
//! The device sees the node temperature one Run Setup step (0.5 s) late, during which the die warms by at most
//! 0.12 K. That shifts beta_F by 6e-4 relative (tolerance 3e-3 on the ratio, which also covers the small base
//! current taken by the gmin shunts) and V_eb by 0.25 mV (tolerance 1 mV).
//! PMOS pull-up into 2 ohm: V_sd + R_l I_sd = 1.8 V (Kirchhoff, 1e-6 V), P = V_sd I_sd, and the drain current
//! falls as the die heats (mobility ~ T^-1.5): the final current is lower than the first sample by more than 2 %.
//! Inverting amplifier: the op-amp is a Thevenin source V_out = A_0 (v_+ - v_-) - R_out I_out (A_0 = 1e5, R_out = 50 ohm,
//! v_+ = 0) with I_out = V_out / R_load + (V_out - v_-) / R_f and the node equation of the inverting input
//! (V_in - v_-) / R_in = (v_- - V_out) / R_f; the 2 x 2 system is solved in the test (1e-6 relative; the ideal
//! -V_in R_f / R_in = -2.35 V differs by only 6e-5). Supplies: I(Vpos) = I_Q = 1 mA, |I(Vss)| = I_Q + |I_out|.
//! Tellegen: the power delivered by Vin, Vpos and Vss equals the power in R_in, R_f, R_load plus the op-amp's
//! dissipation (1e-6 relative of the 24.5 mW delivered).
//! Energy: C dT of every die equals its device's "average heat dissipation" times t_end (0.2 %).

use crate::common::*;

const KB_OVER_Q: f64 = 1.380649e-23 / 1.602176634e-19;

#[test]
fn pnp_pmos_opamp_stage_heat() {
    let p = demo_id("el_pnp_pmos_opamp_stage_heat");
    let r = run(&p, 0);
    let t_end = *r.time.last().unwrap();
    let n_s = r.time.len();
    assert!(n_s > 20, "samples: {n_s}");

    // PNP
    let (ic, ib, ie) = (channel(&r, "Q1", "Ic"), channel(&r, "Q1", "Ib"), channel(&r, "Q1", "Ie"));
    let (veb, vec_, pw, tj) =
        (channel(&r, "Q1", "Veb"), channel(&r, "Q1", "Vec"), channel(&r, "Q1", "power"), channel(&r, "Q1", "Tj"));
    let (t_nom, is0, bf0, eg) = (298.15, 1e-14, 100.0, 1.11);
    for k in 1..n_s {
        let tk = tj[k] + 273.15;
        let (vt, vt_nom) = (KB_OVER_Q * tk, KB_OVER_Q * t_nom);
        let beta = bf0 * (tk / t_nom).powf(1.5);
        let is_t = is0 * (tk / t_nom).powi(3) * (-eg / vt + eg / vt_nom).exp();
        assert_rel_close(ic[k].abs() / ib[k].abs(), beta, 3e-3, &format!("PNP Ic/Ib at sample {k}"));
        close(veb[k], vt * (ic[k].abs() / is_t).ln(), 1e-3, &format!("PNP Veb at sample {k}"));
        close(ic[k] + ib[k] + ie[k], 0.0, 1e-9, "PNP terminal currents");
        close(ie[k], 0.02, 1e-9, "PNP emitter current");
        assert_rel_close(
            pw[k],
            vec_[k] * ic[k].abs() + veb[k] * ib[k].abs(),
            1e-6,
            &format!("PNP power at sample {k}"),
        );
    }
    assert!(tj[n_s - 1] > tj[1] + 20.0, "PNP die must heat: {} -> {} C", tj[1], tj[n_s - 1]);

    // PMOS
    let (vsd, isd, pm, tp) =
        (channel(&r, "Mp", "Vsd"), channel(&r, "Mp", "Isd"), channel(&r, "Mp", "power"), channel(&r, "Mp", "Tj"));
    for k in 1..n_s {
        close(vsd[k] + 2.0 * isd[k], 1.8, 1e-6, &format!("PMOS loop at sample {k}"));
        assert_rel_close(pm[k], vsd[k] * isd[k], 1e-6, &format!("PMOS power at sample {k}"));
    }
    assert!(
        isd[n_s - 1] < 0.98 * isd[1] && tp[n_s - 1] > tp[1] + 10.0,
        "PMOS current {} -> {} A, Tj {} -> {} C",
        isd[1],
        isd[n_s - 1],
        tp[1],
        tp[n_s - 1]
    );

    // inverting amplifier, closed form of the Thevenin macromodel
    let (a0, ro, rin, rf, rl, vin, iq) = (1e5, 50.0, 1e3, 4.7e3, 1e3, 0.5, 1e-3);
    // unknowns (v_-, V_out): -(1/Rin + 1/Rf) v_- + V_out / Rf = -V_in / Rin ; (A0 - Ro/Rf) v_- + (1 + Ro/Rl + Ro/Rf) V_out = 0
    let (a11, a12, b1) = (-(1.0 / rin + 1.0 / rf), 1.0 / rf, -vin / rin);
    let (a21, a22) = (a0 - ro / rf, 1.0 + ro / rl + ro / rf);
    let det = a11 * a22 - a12 * a21;
    let vm = (b1 * a22) / det;
    let vo = (-a21 * b1) / det;
    let i_out_ex = vo / rl + (vo - vm) / rf;
    let (vout, iout) = (channel(&r, "U1", "vout"), channel(&r, "U1", "iout"));
    close(vo, -2.35, 1e-3, "ideal inverting gain (sanity of the closed form)");
    for k in 1..n_s {
        assert_rel_close(vout[k], vo, 1e-6, &format!("op-amp output at sample {k}"));
        assert_rel_close(iout[k].abs(), i_out_ex.abs(), 1e-5, &format!("op-amp output current at sample {k}"));
        let i_pos = channel(&r, "Vpos", "current")[k];
        let i_neg = channel(&r, "Vss", "current")[k];
        close(i_pos.abs(), iq, 1e-8, "positive supply current = I_Q");
        close(i_neg.abs(), iq + i_out_ex.abs(), 1e-7, "negative supply current = I_Q + |I_out|");
        let delivered: f64 = ["Vin", "Vpos", "Vss"].iter().map(|c| channel(&r, c, "power delivered")[k]).sum();
        let absorbed: f64 = ["Rin", "Rf", "Rload"].iter().map(|c| channel(&r, c, "power")[k]).sum::<f64>()
            + channel(&r, "U1", "power")[k];
        assert_rel_close(delivered, absorbed, 1e-6, &format!("Tellegen at sample {k}"));
    }

    // die energy balances
    for (die, c, dev) in [("PnpDie", 0.3, "Q1"), ("PmosDie", 2.0, "Mp"), ("OpDie", 0.2, "U1")] {
        let d_t = last(&r, die, "temperature") - 298.15;
        let q = metric(&r, dev, "average heat dissipation") * t_end;
        assert!(d_t > 1.0, "{die} must heat: {d_t} K");
        assert_rel_close(c * d_t, q, 2e-3, &format!("{die} energy balance"));
    }
}
