//! Internal consistency of the multi-fluid mixture model (Kunz & Wagner 2012, GERG-2008 form):
//! * fugacity coefficients ln φᵢ = (∂(n αʳ)/∂nᵢ)_{T,V,n_j} − ln Z (Kunz & Wagner 2012, Table B4; Michelsen
//!   & Mollerup 2007, ch. 2) against central differences of n·αʳ in the mole numbers at constant T and V,
//!   in a liquid and a vapor state, and the Gibbs–Duhem sum Σ xᵢ ln φᵢ = αʳ + Z − 1 − ln Z;
//! * the pure-fluid limit: a binary at x = (1, 0) gives the pressure of the pure component's equation of
//!   state (the reducing functions reduce to the component's own reducing state);
//! * phase equilibria: equal fugacities of every component in the coexisting phases, the material balance,
//!   T–β ↔ p–β and p–q flashes inverting each other.
//!
//! Tolerances: central differences with h = 1e-5 mol in 1 mol have truncation h²/6·∂³ ≈ 1e-10 and rounding
//! 1e-16/h·|n αʳ| ≈ 1e-11 (measured 4e-9), so 1e-7; the flashes converge the residuals to 1e-12 (accepted at
//! 1e-9), so 1e-8 for the fugacities and 1e-6 K / 1e-6 relative for the round trips.

use omp::fluids::{blend, pure_fluid};

#[test]
fn mixture_fugacities_limits_and_equilibria_are_consistent() {
    for id in ["R454B", "R513A", "R515B"] {
        let m = blend(id).unwrap();
        let z = m.z.clone();
        let nc = m.n();
        for (t, p, liquid) in [(280.0, 2e6, true), (320.0, 5e5, false)] {
            let st = m.pt(p, t, liquid, None).unwrap();
            let v = 1.0 / st.rhom; // volume of 1 mol [m³]
            // n·αʳ at mole numbers n, constant T and V
            let nar = |n: &[f64]| -> f64 {
                let nt: f64 = n.iter().sum();
                let x: Vec<f64> = n.iter().map(|a| a / nt).collect();
                let (tr, vr, _, _) = m.reducing(&x);
                nt * m.alphar(tr / t, nt / v * vr, &x).a
            };
            let lnphi = m.ln_phi(t, st.rhom, &z);
            let (tr, vr, _, _) = m.reducing(&z);
            let ar = m.alphar(tr / t, st.rhom * vr, &z);
            let zf = 1.0 + st.rhom * vr * ar.d;
            for i in 0..nc {
                let h = 1e-5;
                let (mut a, mut b) = (z.clone(), z.clone());
                a[i] += h;
                b[i] -= h;
                let fd = (nar(&a) - nar(&b)) / (2.0 * h) - zf.ln();
                assert!(
                    (fd - lnphi[i]).abs() < 1e-7,
                    "{id} at {t} K, {p} Pa: ln φ_{i} {} vs finite differences {fd}",
                    lnphi[i]
                );
            }
            let gd: f64 = (0..nc).map(|i| z[i] * lnphi[i]).sum();
            let rhs = ar.a + zf - 1.0 - zf.ln();
            assert!((gd - rhs).abs() < 1e-10, "{id}: Gibbs–Duhem Σ x ln φ {gd} vs {rhs}");
        }
        // pure-fluid limit of every component
        for i in 0..nc {
            let mut x = vec![0.0; nc];
            x[i] = 1.0;
            let c = m.comps[i];
            let pure = pure_fluid(c.data.name).unwrap();
            let (t, rho) = (0.9 * c.tc, 0.5 * c.rhoc);
            let pm = m.p_dp(t, rho / c.m, &x).0;
            assert!(
                (pm / pure.p(t, rho) - 1.0).abs() < 1e-12,
                "{id}: pure-component limit of {} {pm} vs {}",
                c.data.name,
                pure.p(t, rho)
            );
        }
        // equilibria
        for (p, beta) in [(4e5, 0.2), (1.5e6, 0.7)] {
            let e = m.flash_p_beta(p, beta, None).unwrap();
            let (fl, fv) = (m.ln_fugacity(e.t, e.liq.rhom, &e.x), m.ln_fugacity(e.t, e.vap.rhom, &e.y));
            for i in 0..nc {
                assert!((fl[i] - fv[i]).abs() < 1e-8, "{id}: ln f_{i} liquid {} vapor {}", fl[i], fv[i]);
                assert!(((1.0 - beta) * e.x[i] + beta * e.y[i] - z[i]).abs() < 1e-10, "{id}: material balance");
            }
            assert!(
                (m.p_dp(e.t, e.liq.rhom, &e.x).0 / p - 1.0).abs() < 1e-8
                    && (m.p_dp(e.t, e.vap.rhom, &e.y).0 / p - 1.0).abs() < 1e-8,
                "{id}: phase pressures"
            );
            let back = m.flash_t_beta(e.t, beta, None).unwrap();
            assert!((back.p / p - 1.0).abs() < 1e-6, "{id}: T–β flash at {} K gave {} Pa, expected {p}", e.t, back.p);
            let pq = m.flash_pq(p, e.q, None).unwrap();
            assert!(
                (pq.beta - beta).abs() < 1e-6 && (pq.t - e.t).abs() < 1e-6 && (pq.h - e.h).abs() < 1e-3,
                "{id}: p–q flash at q = {} gave β {} T {}",
                e.q,
                pq.beta,
                pq.t
            );
        }
    }
}
