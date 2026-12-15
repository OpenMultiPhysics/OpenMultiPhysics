//! Moving-coil voice-coil actuator housing reaction (`el_voice_coil_housing_recoil`).
//!
//! Physics: 2 A DC current source drives `el_voice_coil` (R_e = 4 Ohm, L_e = 0, Bl = 10 T*m)
//! coupled to a 0.1 kg moving coil shaft and a free 0.5 kg 3D housing body along +z (zero gravity).
//! - Constant Lorentz force F = Bl * I = 20 N accelerates coil at +200 m/s^2 and housing at -40 m/s^2.
//! - Linear momentum is conserved: m_c * v_c(t) + m_h * v_h(t) = 0 identically.
//! - Back-EMF uses relative velocity: e = Bl * (v_c - v_h) = 120 V at t = 0.05 s.
//! - Electrical energy delivered by the current source equals coil KE + housing KE + copper loss.

use crate::common::*;

#[test]
fn voice_coil_housing_recoil_conserves_momentum_and_energy() {
    let p = demo_id("el_voice_coil_housing_recoil");
    let r = run(&p, 0);

    let m_c = 0.1;
    let m_h = 0.5;
    let bl = 10.0;
    let i_dc = 2.0;
    let r_e = 4.0;
    let t_end = *r.time.last().unwrap();
    let f_em = bl * i_dc;

    let vc = channel(&r, "Coil", "speed");
    let vh = channel(&r, "Housing", "velocity z");

    // Linear momentum conservation at every recorded frame.
    let max_mom = vc
        .iter()
        .zip(vh.iter())
        .map(|(&a, &b)| (m_c * a + m_h * b).abs())
        .fold(0.0_f64, f64::max);
    assert!(max_mom < 1e-4, "linear momentum m_c*v_c + m_h*v_h drifted by {max_mom:.3e} N*s");

    let vc_end = *vc.last().unwrap();
    let vh_end = *vh.last().unwrap();
    assert_rel_close(vc_end, (f_em / m_c) * t_end, 2e-3, "coil final velocity");
    assert_rel_close(vh_end, -(f_em / m_h) * t_end, 2e-3, "housing recoil velocity");
    assert_rel_close(vh_end / vc_end, -m_c / m_h, 1e-4, "recoil speed ratio -m_c/m_h");

    // Relative velocity & back-EMF reflect moving housing.
    let v_rel = last(&r, "VoiceCoil", "velocity");
    let emf = last(&r, "VoiceCoil", "back EMF");
    assert_rel_close(v_rel, vc_end - vh_end, 2e-3, "relative velocity v_c - v_h");
    assert_rel_close(emf, bl * (vc_end - vh_end), 2e-3, "back-EMF from relative velocity");

    // Total energy balance: E_supply = KE_coil + KE_housing + I^2 * R_e * t_end.
    let e_sup = last(&r, "Drive", "energy delivered");
    let e_vc = last(&r, "VoiceCoil", "electrical energy");
    let ke = 0.5 * m_c * vc_end * vc_end + 0.5 * m_h * vh_end * vh_end;
    let e_cu = i_dc * i_dc * r_e * t_end;
    assert_rel_close(e_sup, ke + e_cu, 5e-3, "source energy = total KE + copper loss");
    assert_rel_close(e_vc, e_sup, 1e-3, "voice-coil electrical energy = source energy");
}
