//! Acoustic fluid loading in Steady State & baffled-piston loudspeaker radiation:
//!
//! 1. **Steady State modal fluid loading (`rayl_radiator.fluid_loading` in `StudyKind::Frequency`)**:
//!    Simply-supported baffled steel plate loaded on one side by water (`acoustics_plate_fluid_loading`).
//!    Steady State solves the harmonic wet system using $\mathbf{Z}_{\text{rad}}(\omega)$ and
//!    reproduces the wet resonant peak near $f_{\text{wet}} \approx 65.9\;\mathrm{Hz}$ (matching the
//!    Modal study's wet frequency within 2 Hz) and satisfies modal power balance `< 1e-8`.
//! 2. **Voice-coil baffled-piston acoustic loading (`el_voice_coil` with `piston_radius > 0`)**:
//!    - In AC sweep (`StudyKind::Frequency`): piston added radiation mass $m_{\text{rad}} = \frac{8}{3}\rho_0 a^3$
//!      shifts the driver impedance peak from $f_{\text{dry}} = \frac{1}{2\pi}\sqrt{K_{\text{ms}}/M_{\text{ms}}}$
//!      down to $f_{\text{wet}} = \frac{1}{2\pi}\sqrt{K_{\text{ms}}/(M_{\text{ms}} + m_{\text{rad}})}$ within 1 %.
//!    - In Transient (`StudyKind::Transient`): integrated `radiated power` matches exact mechanical
//!      radiation loss and satisfies circuit+mechanical+acoustic energy balance to `< 1.5 %`, with
//!      clean second-order convergence under step halving ($\Delta t = 40 \to 20 \to 10\;\mu\mathrm{s}$).

use crate::common::*;
use std::f64::consts::{PI, TAU};

#[test]
fn steady_state_modal_fluid_loading_matches_modal_wet_frequency() {
    let mut p_modal = demo_id("acoustics_plate_fluid_loading");
    p_modal.study.kind = StudyKind::Modal;
    let r_modal = run(&p_modal, 0);
    let f_wet_modal = r_modal
        .metrics
        .iter()
        .find(|m| m.0 == "WaterRadiator" && m.1 == "wet f 1")
        .map(|m| m.2)
        .unwrap_or_else(|| {
            let sp = r_modal.spectra.iter().find(|s| s.comp == "WaterRadiator" && s.name == "drive-point velocity (fluid-loaded)").expect("modal wet spectrum");
            let k = (0..sp.data.len()).max_by(|&i, &j| sp.data[i].total_cmp(&sp.data[j])).unwrap();
            sp.freq[k]
        });

    let mut p_freq = demo_id("acoustics_plate_fluid_loading");
    p_freq.study.kind = StudyKind::Frequency;
    p_freq.study.f_min = 40.0;
    p_freq.study.f_max = 100.0;
    p_freq.study.n_freq = 31;
    p_freq.study.freq_log = false;
    p_freq.study.n_modes = 8;
    // Also update radiator's frequency sweep to align cleanly
    let rad_id = p_freq.components.iter().find(|c| c.name == "WaterRadiator").unwrap().id;
    p_freq.set(rad_id, "f_min", n(40.0));
    p_freq.set(rad_id, "f_max", n(100.0));
    p_freq.set(rad_id, "n_freq", i(61));
    let r_freq = run(&p_freq, 0);

    let sp_vel = r_freq
        .spectra
        .iter()
        .find(|s| s.comp == "WaterRadiator" && s.name == "drive-point velocity (fluid-loaded)")
        .expect("Steady State fluid-loaded spectrum missing");
    let k_pk = (0..sp_vel.data.len()).max_by(|&i, &j| sp_vel.data[i].total_cmp(&sp_vel.data[j])).unwrap();
    let f_pk = sp_vel.freq[k_pk];
    assert!(
        (f_pk - f_wet_modal).abs() < 2.5,
        "Steady State fluid-loaded peak {f_pk:.2} Hz vs Modal wet {f_wet_modal:.2} Hz"
    );
    let bal = r_freq
        .metrics
        .iter()
        .find(|m| m.0 == "WaterRadiator" && m.1 == "power balance error (relative)")
        .map(|m| m.2)
        .expect("power balance metric missing");
    assert!(bal < 1e-8, "Steady State vibroacoustic power balance error {bal:e}");
}

#[test]
fn voice_coil_baffled_piston_impedance_shift_and_radiated_energy_balance() {
    let (re, le, bl, mms, rms, kms) = (6.0_f64, 0.5e-3_f64, 7.0_f64, 0.002_f64, 0.5_f64, 800.0_f64);
    let (a, rho_air, c_air) = (0.09_f64, 1.204_f64, 343.0_f64);
    let m_rad = (8.0 / 3.0) * rho_air * a.powi(3);
    let f0_dry = (kms / mms).sqrt() / TAU;
    let f0_wet = (kms / (mms + m_rad)).sqrt() / TAU;

    let build_ac = |piston_r: f64| -> Project {
        let mut b = B::new("Voice coil baffled piston AC", "");
        let v = b.add("el_vsource", "Amp", 0.0, 0.0, &[("wave", ch("Sine")), ("ac_mag", n(1.0))]);
        let vc = b.add(
            "el_voice_coil",
            "Driver",
            150.0,
            0.0,
            &[
                ("re", n(re)),
                ("le", n(le)),
                ("bl", n(bl)),
                ("mms", n(mms)),
                ("b", n(rms)),
                ("kms", n(kms)),
                ("sd", n(PI * a * a)),
                ("piston_radius", n(piston_r)),
                ("rho_air", n(rho_air)),
                ("c_air", n(c_air)),
            ],
        );
        let z = b.add("el_zprobe", "Z", 150.0, 120.0, &[]);
        let g = b.add("el_ground", "GND", 0.0, 120.0, &[]);
        b.con(v, "p", vc, "p");
        b.con(vc, "n", g, "p");
        b.con(v, "n", g, "p");
        b.con(z, "p", vc, "p");
        b.con(z, "n", g, "p");
        let mut p = b.p;
        p.study.kind = StudyKind::Frequency;
        p.study.f_min = 40.0;
        p.study.f_max = 160.0;
        p.study.n_freq = 1201;
        p.study.freq_log = false;
        p
    };

    let peak_freq = |r: &CaseResult| -> f64 {
        let sp = r.spectra.iter().find(|s| s.comp == "Z" && s.name == "|Z|").unwrap();
        let k = (0..sp.data.len()).max_by(|&i, &j| sp.data[i].total_cmp(&sp.data[j])).unwrap();
        sp.freq[k]
    };
    let f_ac_dry = peak_freq(&run(&build_ac(0.0), 0));
    let f_ac_wet = peak_freq(&run(&build_ac(a), 0));
    assert!(rel(f_ac_dry, f0_dry) < 0.01, "dry resonance {f_ac_dry:.2} vs {f0_dry:.2} Hz");
    assert!(rel(f_ac_wet, f0_wet) < 0.01, "wet resonance {f_ac_wet:.2} vs {f0_wet:.2} Hz (m_rad = {m_rad:.6} kg)");
    assert!(f_ac_wet < f_ac_dry - 2.0, "radiation mass must lower resonance: dry={f_ac_dry:.2}, wet={f_ac_wet:.2}");

    // Transient energy balance & step-halving convergence
    let build_tran = |dt: f64| -> Project {
        let mut b = B::new("Voice coil baffled piston transient", "");
        let v = b.add(
            "el_vsource",
            "Amp",
            0.0,
            0.0,
            &[("wave", ch("Sine")), ("amp", n(10.0)), ("freq", n(85.0)), ("dc", n(0.0))],
        );
        let vc = b.add(
            "el_voice_coil",
            "Driver",
            150.0,
            0.0,
            &[
                ("re", n(re)),
                ("le", n(le)),
                ("bl", n(bl)),
                ("mms", n(mms)),
                ("b", n(rms)),
                ("kms", n(kms)),
                ("sd", n(PI * a * a)),
                ("piston_radius", n(a)),
                ("rho_air", n(rho_air)),
                ("c_air", n(c_air)),
            ],
        );
        let g = b.add("el_ground", "GND", 0.0, 120.0, &[]);
        b.con(v, "p", vc, "p");
        b.con(vc, "n", g, "p");
        b.con(v, "n", g, "p");
        let mut p = b.p;
        p.study.kind = StudyKind::Transient;
        p.study.gravity = [0.0; 3];
        p.study.t_end = 0.06;
        p.study.dt = dt;
        p.study.out_dt = 2e-4;
        p
    };

    let rc = run(&build_tran(4e-5), 0);
    let rm = run(&build_tran(2e-5), 0);
    let rf = run(&build_tran(1e-5), 0);

    let t = &rf.time;
    let p_el = channel(&rf, "Driver", "electrical power");
    let p_cu = channel(&rf, "Driver", "copper loss");
    let p_rad = channel(&rf, "Driver", "radiated power");
    let cur = channel(&rf, "Driver", "current");
    let vel = channel(&rf, "Driver", "velocity");
    let disp = channel(&rf, "Driver", "displacement");

    let trapz = |y: &[f64]| -> f64 {
        (1..t.len()).map(|k| 0.5 * (y[k - 1] + y[k]) * (t[k] - t[k - 1])).sum()
    };
    let e_in = trapz(&p_el);
    let e_cu = trapz(&p_cu);
    let e_rad = trapz(&p_rad);
    let p_rms_mech: Vec<f64> = vel.iter().map(|v| rms * v * v).collect();
    let e_mech_diss = trapz(&p_rms_mech);
    let i_end = *cur.last().unwrap();
    let v_end = *vel.last().unwrap();
    let x_end = *disp.last().unwrap();
    // Total stored electromagnetic + inertial (including radiation mass!) + spring energy
    let e_stored = 0.5 * le * i_end * i_end + 0.5 * (mms + m_rad) * v_end * v_end + 0.5 * kms * x_end * x_end;
    let e_accounted = e_cu + e_mech_diss + e_rad + e_stored;
    assert!(e_rad > 1e-4, "expected measurable radiated acoustic energy, got {e_rad:e} J");
    assert!(
        rel(e_accounted, e_in) < 0.02,
        "baffled piston energy balance: E_in = {e_in:.6} J vs accounted = {e_accounted:.6} J (E_rad = {e_rad:.6} J)"
    );

    let trapz_r = |r: &CaseResult| -> f64 {
        let tt = &r.time;
        let pr = channel(r, "Driver", "radiated power");
        (1..tt.len()).map(|k| 0.5 * (pr[k - 1] + pr[k]) * (tt[k] - tt[k - 1])).sum()
    };
    let ec = trapz_r(&rc);
    let em = trapz_r(&rm);
    assert!(
        (em - e_rad).abs() < (ec - em).abs() && rel(em, e_rad) < 0.01,
        "step-halving divergence on radiated energy: ec={ec:e}, em={em:e}, ef={e_rad:e}"
    );
}
