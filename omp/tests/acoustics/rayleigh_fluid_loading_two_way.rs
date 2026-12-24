//! Two-way (fluid-loaded) Rayleigh coupling: the panel radiation impedance matrix of a baffled surface acts back on
//! the structure.
//!
//! 1. Baffled rigid circular piston (a = 0.1 m, 8-ring disc mesh, air ρ = 1.2 kg/m³, c = 340 m/s): the modal
//!    impedance 1ᵀZ1 equals the closed form ρcS(R1(2ka) + jX1(2ka)) (Rayleigh; Kinsler et al. §7.5) within 1 % at
//!    ka = 0.1, 0.5, 1, 2 (independent numpy calculation of the same quadrature: R 0.0050 / 0.1196 / 0.4223 / 1.0320 vs
//!    0.0050 / 0.1199 / 0.4233 / 1.0330, X 0.0844 / 0.3959 / 0.6453 / 0.5340 vs 0.0847 / 0.3969 / 0.6468 / 0.5349).
//!    The low-frequency added mass is 8ρa³/3 (within 1.5 % at ka = 0.1).
//! 2. The matrix is symmetric (reciprocity) and its real part is positive semi-definite (passive: the radiated power
//!    ½ vᴴ Re(Z) v ≥ 0 for every velocity pattern, here random ones), and ½ vᴴ Re(Z) v equals `rayleigh::power` of
//!    the same velocities (edge-midpoint quadrature) to 2 %.
//! 3. A light piston (m = 1 g, k = 400 N/m, in vacuo 100.7 Hz) loaded by water (ρ = 1000 kg/m³, c = 1480 m/s): the
//!    added mass 8ρa³/3 = 2.67 kg moves the resonance to √(k/(m + m_a))/2π ≈ 1.95 Hz. Away from that resonance
//!    (0.5, 1 and 5 Hz) `fluid_loaded_response` equals F/(k − ω²m + jω Z_piston) with the closed-form impedance
//!    within 2 %.

use crate::common::assert_abs_below;
use num_complex::Complex64 as C;
use omp::acoustics1d::rayleigh as ry;
use omp::acoustics1d::special::piston_impedance;
use std::f64::consts::PI;

#[test]
fn rayleigh_fluid_loading_two_way() {
    let (rho, c, a) = (1.2, 340.0, 0.1);
    let (verts, tris) = ry::disc_mesh(a, 8);
    let panels = ry::panels(&verts, &tris);
    let s: f64 = panels.iter().map(|p| p.area).sum();
    let ones = vec![vec![1.0; panels.len()]];
    for ka in [0.1, 0.5, 1.0, 2.0] {
        let k = ka / a;
        let w = k * c;
        let z = ry::impedance_matrix(&verts, &panels, w, rho, c);
        let zm = ry::modal_impedance(&z, &ones)[0][0] / (rho * c * s);
        let (r1, x1) = piston_impedance(2.0 * ka);
        println!("ka = {ka}: Z/(ρcS) = {zm} vs {r1} + j{x1}");
        assert_abs_below(zm.re / r1, 1.0, 0.01, &format!("ka = {ka}: R {} vs {r1}", zm.re));
        assert_abs_below(zm.im / x1, 1.0, 0.01, &format!("ka = {ka}: X {} vs {x1}", zm.im));
        if ka == 0.1 {
            let m_added = (zm.im * rho * c * s) / w;
            let m_lf = 8.0 * rho * a * a * a / 3.0;
            assert_abs_below(m_added / m_lf, 1.0, 0.015, &format!("added mass {m_added} vs 8ρa³/3 = {m_lf}"));
        }
        // reciprocity and passivity
        let n = panels.len();
        for i in (0..n).step_by(17) {
            for j in (0..n).step_by(13) {
                assert!((z[i][j] - z[j][i]).norm() <= 1e-12 * z[i][i].norm(), "Z not symmetric at ({i}, {j})");
            }
        }
        let mut seed = 12345u64;
        for _ in 0..3 {
            let v: Vec<C> = (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let r = ((seed >> 33) as f64 / (1u64 << 31) as f64) - 0.5;
                    C::new(r, 0.3 * r * r)
                })
                .collect();
            let zv: Vec<C> = z.iter().map(|row| row.iter().zip(&v).map(|(zz, vv)| *zz * *vv).sum::<C>()).collect();
            let pw = 0.5 * v.iter().zip(&zv).map(|(vv, f)| (vv.conj() * *f).re).sum::<f64>();
            assert!(pw >= 0.0, "negative radiated power {pw}");
            let pref = ry::power(&panels, &v, w, rho, c, ry::Quad::Mid3);
            assert_abs_below(pw / pref, 1.0, 0.02, &format!("ka = {ka}: ½vᴴRe(Z)v = {pw} vs power {pref}"));
        }
    }
    // 3. light piston in water
    let (rw, cw) = (1000.0, 1480.0);
    let (m, kk): (f64, f64) = (1e-3, 400.0);
    for fhz in [0.5, 1.0, 5.0] {
        let w = 2.0 * PI * fhz;
        let z = ry::impedance_matrix(&verts, &panels, w, rw, cw);
        let zm = ry::modal_impedance(&z, &ones);
        let q = ry::fluid_loaded_response(&[(kk / m).sqrt()], &[m], 0.0, &zm, &[C::new(1.0, 0.0)], w).unwrap()[0];
        let (r1, x1) = piston_impedance(2.0 * w / cw * a);
        let zc = C::new(r1, x1) * (rw * cw * s);
        let q_ref = C::new(1.0, 0.0) / (C::new(kk - w * w * m, 0.0) + C::new(0.0, w) * zc);
        println!("water f = {fhz} Hz: q = {q} vs {q_ref}");
        assert!((q - q_ref).norm() / q_ref.norm() < 0.02, "f = {fhz} Hz: {q} vs {q_ref}");
    }
}
