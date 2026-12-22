//! `mag_domain_3d` `Time-harmonic (MQS)` formulation (edge elements, `Frequency` study): the eddy-current power of a
//! conducting sphere in a slowly varying field.
//!
//! Model: the aluminium sphere of the example `mag_edge_3d_eddy_loss_heat` (radius a = 30 mm, sigma = 3.5e7 S/m) in the hole of
//! a toroidal ring coil (100 turns, 100 A peak), air box of 0.2 m, Tet4 mesh graded from 45 mm to 11 mm.
//!
//! Reference: for a sphere in a uniform field B0 sin(omega t) with a much smaller than the skin depth, the induced electric field is
//! E_phi = -(omega B0 / 2) r sin(theta) (Faraday's law on circles around the axis), and the time-averaged dissipation
//! P = (sigma / 2) integral |E|^2 dV with integral r^2 sin^2(theta) dV = 8 pi a^5 / 15 is
//!
//!   P = pi sigma omega^2 B0^2 a^5 / 15           (Landau and Lifshitz, *Electrodynamics of Continuous Media*, section 59)
//!
//! quadratic in the frequency; the corrections are of the order of (a / delta)^4 with a / delta = 0.35 at 1 Hz and 0.49 at
//! 2 Hz (delta = sqrt(2 / (omega mu0 sigma)) = 85 mm and 60 mm). B0 is the static field of the same ring at the sphere
//! centre (magnetostatic run of the same model, the sphere is not magnetic). The ring field is not uniform (24 % stronger at
//! the rim of the sphere than at its centre) and the mesh is coarse: observed -2.5 % at 1 Hz and -2.6 % at 2 Hz, so the
//! absolute value is compared to 4 %; the ratio P(2 Hz) / P(1 Hz) = 4 does not depend on the field shape (observed
//! 3.994, -0.15 %) and is compared to 0.3 %.

use crate::common::*;
use std::f64::consts::PI;

const A_SPHERE: f64 = 0.03;
const SIGMA: f64 = 3.5e7;
const I_PEAK: f64 = 100.0;

#[test]
fn time_harmonic_edge_domain_dissipates_the_low_frequency_eddy_power_of_a_sphere() {
    let coil_id = |p: &Project| p.components.iter().find(|c| c.name == "RingCoil").unwrap().id;
    let dom_id = |p: &Project| p.components.iter().find(|c| c.name == "SphereDomain").unwrap().id;

    // Static field of the ring at the sphere centre for 100 A.
    let mut st = demo_id("mag_edge_3d_eddy_loss_heat");
    let (coil, dom) = (coil_id(&st), dom_id(&st));
    st.set(dom, "formulation", ch("Magnetostatic"));
    st.set(coil, "i_src", f(FnSpec::Const { v: I_PEAK }));
    st.study.kind = StudyKind::Static;
    let b0 = last(&run(&st, 0), "SphereCentre", "Bz");

    // Time-harmonic run at 1 Hz and 2 Hz: the row names the kind, the key and the option that the model receives.
    let row = ("mag_domain_3d", "formulation", "Time-harmonic (MQS)");
    let mut th = demo_id("mag_edge_3d_eddy_loss_heat");
    let (coil, dom) = (coil_id(&th), dom_id(&th));
    assert_eq!(th.components.iter().find(|c| c.id == dom).unwrap().kind, row.0);
    th.set(dom, row.1, ch(row.2));
    th.set(coil, "ac_mag", n(I_PEAK));
    th.study.kind = StudyKind::Frequency;
    th.study.f_min = 1.0;
    th.study.f_max = 2.0;
    th.study.n_freq = 2;
    th.study.freq_log = false;
    let r = run(&th, 0);
    let spec = r
        .spectra
        .iter()
        .find(|s| s.comp == "SphereDomain" && s.name == "eddy loss")
        .expect("eddy loss spectrum of the time-harmonic domain");
    assert_eq!(spec.data.len(), 2, "two frequency lines");
    for (k, &freq) in [1.0_f64, 2.0].iter().enumerate() {
        let w = 2.0 * PI * freq;
        let p_ref = PI * SIGMA * w * w * b0 * b0 * A_SPHERE.powi(5) / 15.0;
        measure(&format!("th_eddy_loss_{freq:.0}hz"), spec.data[k], p_ref);
        assert!(
            rel(spec.data[k], p_ref) < 0.04,
            "{freq} Hz: eddy loss {:.5} W vs pi sigma w^2 B0^2 a^5 / 15 = {p_ref:.5} W (B0 = {b0:.5} T)",
            spec.data[k]
        );
    }
    let ratio = spec.data[1] / spec.data[0];
    measure("th_eddy_loss_ratio_2hz_over_1hz", ratio, 4.0);
    assert!((ratio / 4.0 - 1.0).abs() < 0.003, "P(2 Hz) / P(1 Hz) = {ratio:.4}, the low-frequency law gives 4");
}
