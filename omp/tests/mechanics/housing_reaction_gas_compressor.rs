//! Turbo compressor on a free casing (example `housing_gas_compressor`): the compressor loads a flywheel of
//! J_f = 0.001 kg·m² that starts at 5000 rad/s, its casing (housing interface) on a free body of J_b = 0.1 kg·m² about the
//! shaft axis. The torque on the casing is the negative of the torque on the shaft, so at every output sample
//! J_f·α_f + J_b·α_b = 0 (accelerations of the Flywheel and of the Frame channels, 1e-3 of the peak casing torque) and
//! J_f·(ω_f − ω_f0) + J_b·ω_b = 0 (1e-3 of the exchanged momentum). The compressor must load the shaft (the speed drops by
//! several hundred rad/s) and the casing must turn forwards. An unwired housing would react on the ground and leave the
//! frame at rest.

use crate::common::*;

#[test]
fn compressor_reaction_is_the_negative_shaft_torque() {
    let p = demo_id("housing_gas_compressor");
    let r = run(&p, 0);
    let (jf, jb, w0) = (1e-3, 0.1, 5000.0);
    let wf = channel(&r, "Flywheel", "speed");
    let wb = channel(&r, "Frame", "angular velocity z");
    let af = channel(&r, "Flywheel", "acceleration");
    let ab = channel(&r, "Frame", "angular acceleration z");
    let dw = w0 - wf.last().unwrap();
    assert!(dw > 100.0, "the compressor does not load the shaft: Δω = {dw} rad/s");
    assert!(*wb.last().unwrap() > 1.0, "casing speed {} rad/s", wb.last().unwrap());
    let exchanged = wb.iter().fold(0.0f64, |a, x| a.max((jb * x).abs()));
    let tmax = ab.iter().fold(0.0f64, |a, x| a.max((jb * x).abs()));
    assert!(tmax > 1.0, "peak casing torque {tmax} N·m");
    for k in 0..wf.len() {
        let l = jf * (wf[k] - w0) + jb * wb[k];
        assert_abs_below(l, 0.0, 1e-3 * exchanged, &format!("sample {k}: angular momentum"));
        let t = jf * af[k] + jb * ab[k];
        assert_abs_below(
            t,
            0.0,
            1e-3 * tmax,
            &format!("sample {k}: shaft torque and reaction torque differ by (peak {tmax})"),
        );
    }
    assert_rel_close(*wb.last().unwrap(), jf * dw / jb, 1e-3, "casing speed J_f·Δω/J_b");
}
