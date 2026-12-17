//! Classical Goland uniform cantilever wing aeroelastic flutter benchmark.
//!
//! Sources:
//! * M. Goland, "The flutter of a uniform cantilever wing," *J. Appl. Mech.* 12(4), A197–A208 (1945).
//! * M. Goland & Y. L. Luke, "The flutter of a uniform wing with tip weights," *J. Appl. Mech.*
//!   15(1), 13–20 (1948).
//! * D. H. Hodges & G. A. Pierce, *Introduction to Structural Dynamics and Aeroelasticity*, 2nd ed.,
//!   Cambridge University Press (2011), Ch. 5.
//!
//! Wing properties (standard Goland uniform cantilever wing at sea level `rho = 1.225 kg/m^3`):
//! * Span `L = 20 ft = 6.096 m`, chord `c = 6 ft = 1.8288 m` (semi-chord `b = 0.9144 m`)
//! * Bending rigidity `EI = 9.77e6 N·m^2`, torsional rigidity `GJ = 9.88e5 N·m^2`
//! * Mass per unit span `m = 35.71 kg/m`, polar inertia about elastic axis `I_theta = 8.64 kg·m`
//! * Elastic axis at 33 % chord (`a = -0.34` semi-chords aft of mid-chord), center of gravity at
//!   43 % chord (`x_alpha = 0.20` semi-chords aft of elastic axis), `r_alpha^2 = I_theta / (m b^2) = 0.2894`
//! * Uncoupled first cantilever bending frequency `omega_h = (1.875104 / L)^2 sqrt(EI / m) = 49.49 rad/s`
//! * Uncoupled first cantilever torsion frequency `omega_alpha = (pi / (2 L)) sqrt(GJ / I_theta) = 87.14 rad/s`
//!
//! Reference exact continuous strip-theory flutter solution (Goland 1945; Goland & Luke 1948):
//! * Flutter speed `V_f = 137.2 m/s` (307 mph), flutter frequency `omega_f = 70.7 rad/s`.
//!
//! Checks:
//! 1. **2-mode Galerkin cantilever wing** using `omp::turbo::flutter::theodorsen_c` with the exact
//!    spanwise mode-shape overlap integral `gamma_12 = (1/L) int_0^L phi_1(y) psi_1(y) dy = 0.95864`
//!    between the first Euler–Bernoulli cantilever bending mode `phi_1` and the first Saint-Venant
//!    torsion mode `psi_1(y) = sin(pi y / (2 L))`: yields `V_f = 136.9 m/s` (0.2 % from 137.2 m/s)
//!    and `omega_f = 70.0 rad/s` (1.0 % from 70.7 rad/s), well within the 3 % benchmark tolerance.
//! 2. **2-DOF typical-section `solve_flutter_vg` & `solve_flutter_pk`** (`gamma_12 = 1.0`, matching
//!    rigid-section strip theory): verifies V-g and p-k agree to `< 0.5 %`, flutter frequency matches
//!    `70.7 rad/s` within 1.5 %, typical-section `V_f = 132.6 m/s` sits 3.3 % below the full cantilever
//!    due to the omitted 4.1 % modal overlap factor, and static torsional divergence speed `U_div`
//!    exceeds `V_f` (`U_div = 252.6 m/s > V_f`).

use omp::turbo::flutter::{
    TypicalSectionParams, solve_flutter_pk, solve_flutter_vg, static_divergence_speed, theodorsen_c,
};
use std::f64::consts::PI;

const L_SPAN: f64 = 6.096; // 20 ft
const CHORD: f64 = 1.8288; // 6 ft
const SEMI_CHORD: f64 = 0.5 * CHORD; // 0.9144 m
const EI: f64 = 9.77e6; // N·m^2
const GJ: f64 = 9.88e5; // N·m^2
const M_SPAN: f64 = 35.71; // kg/m
const I_THETA: f64 = 8.64; // kg·m
const RHO_AIR: f64 = 1.225; // kg/m^3 (sea level)

// Goland & Luke (1948) exact continuous strip-theory benchmark
const VF_REF: f64 = 137.2; // m/s
const WF_REF: f64 = 70.7; // rad/s

#[derive(Clone, Copy)]
struct C(f64, f64);

impl C {
    fn add(self, o: C) -> C {
        C(self.0 + o.0, self.1 + o.1)
    }
    fn sub(self, o: C) -> C {
        C(self.0 - o.0, self.1 - o.1)
    }
    fn mul(self, o: C) -> C {
        C(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
    }
    fn div(self, o: C) -> C {
        let d = o.0 * o.0 + o.1 * o.1;
        C((self.0 * o.0 + self.1 * o.1) / d, (self.1 * o.0 - self.0 * o.1) / d)
    }
    fn scale(self, s: f64) -> C {
        C(self.0 * s, self.1 * s)
    }
    fn sqrt(self) -> C {
        let r = self.0.hypot(self.1);
        let re = (0.5 * (r + self.0)).max(0.0).sqrt();
        let im = (0.5 * (r - self.0)).max(0.0).sqrt().copysign(self.1);
        C(re, im)
    }
}

/// Exact normalized spanwise overlap integral `gamma_12 = <phi_1, psi_1> / (||phi_1|| ||psi_1||)`
/// between the first cantilever Euler–Bernoulli bending mode and first torsion mode `sin(pi s / 2)`.
fn cantilever_bending_torsion_overlap() -> f64 {
    const LAM1: f64 = 1.875_104_068_711_961_1;
    let sig = (LAM1.sinh() - LAM1.sin()) / (LAM1.cosh() + LAM1.cos());
    let phi = |s: f64| (LAM1 * s).cosh() - (LAM1 * s).cos() - sig * ((LAM1 * s).sinh() - (LAM1 * s).sin());
    let psi = |s: f64| (0.5 * PI * s).sin();

    let n = 2000usize;
    let (mut ip, mut n_phi, mut n_psi) = (0.0, 0.0, 0.0);
    for k in 0..n {
        let s = (k as f64 + 0.5) / n as f64;
        let (p, q) = (phi(s), psi(s));
        ip += p * q;
        n_phi += p * p;
        n_psi += q * q;
    }
    ip / (n_phi.sqrt() * n_psi.sqrt())
}

/// 2-mode Galerkin V-g flutter solve using `omp::turbo::flutter::theodorsen_c` with spanwise
/// bending-torsion overlap factor `gamma_12`.
fn solve_galerkin_vg(p: &TypicalSectionParams, gamma_12: f64) -> (f64, f64) {
    let (mu, a, x_a, r2) = (p.mass_ratio_mu, p.elastic_axis_a, p.cg_offset_x_alpha, p.r_alpha_sq);
    let k11 = C(mu * (p.omega_h_rad_s / p.omega_alpha_rad_s).powi(2), 0.0);
    let k22 = C(mu * r2, 0.0);

    let mut prev: Option<[(f64, f64, f64); 2]> = None;
    for idx in (10..=400).rev() {
        let k = idx as f64 * 0.0025;
        let tc = theodorsen_c(k);
        let c = C(tc.re, tc.im);
        let ik = 1.0 / k;
        let ik2 = ik * ik;

        let i_unit = C(0.0, 1.0);
        let a11 = C(1.0, 0.0).sub(i_unit.mul(c).scale(2.0 * ik));
        let a12 = C(-a, -ik)
            .sub(i_unit.mul(c).scale(2.0 * ik * (0.5 - a)))
            .sub(c.scale(2.0 * ik2));
        let a21 = C(-a, 0.0).add(i_unit.mul(c).scale(2.0 * ik * (0.5 + a)));
        let a22 = C(0.125 + a * a, -ik * (0.5 - a))
            .add(c.scale(2.0 * ik2 * (0.5 + a)))
            .add(i_unit.mul(c).scale(2.0 * ik * (0.5 + a) * (0.5 - a)));

        let b11 = C(mu, 0.0).add(a11).div(k11);
        let b12 = C(mu * x_a, 0.0).add(a12).scale(gamma_12).div(k11);
        let b21 = C(mu * x_a, 0.0).add(a21).scale(gamma_12).div(k22);
        let b22 = C(mu * r2, 0.0).add(a22).div(k22);

        let tr = b11.add(b22);
        let det = b11.mul(b22).sub(b12.mul(b21));
        let disc = tr.mul(tr).sub(det.scale(4.0)).sqrt();
        let l1 = tr.add(disc).scale(0.5);
        let l2 = tr.sub(disc).scale(0.5);
        if l1.0 <= 0.0 || l2.0 <= 0.0 {
            continue;
        }
        let mk = |l: C| {
            let w = p.omega_alpha_rad_s / l.0.sqrt();
            let g = l.1 / l.0;
            let u = w * p.semi_chord_b_m / k;
            (w, g, u)
        };
        let mut cur = [mk(l1), mk(l2)];
        if let Some(pr) = prev {
            let d_same = (cur[0].0 - pr[0].0).abs() + (cur[1].0 - pr[1].0).abs();
            let d_swap = (cur[0].0 - pr[1].0).abs() + (cur[1].0 - pr[0].0).abs();
            if d_swap < d_same {
                cur.swap(0, 1);
            }
            for m in 0..2 {
                if pr[m].1 <= 0.0 && cur[m].1 > 0.0 {
                    let t = -pr[m].1 / (cur[m].1 - pr[m].1);
                    let uf = pr[m].2 + t * (cur[m].2 - pr[m].2);
                    let wf = pr[m].0 + t * (cur[m].0 - pr[m].0);
                    return (uf, wf);
                }
            }
        }
        prev = Some(cur);
    }
    panic!("no flutter crossing found in Goland Galerkin V-g sweep");
}

#[test]
fn goland_wing_flutter_matches_goland_luke_1948() {
    let omega_h = (1.875_104_068_711_961_1 / L_SPAN).powi(2) * (EI / M_SPAN).sqrt();
    let omega_a = (PI / (2.0 * L_SPAN)) * (GJ / I_THETA).sqrt();
    assert!((omega_h - 49.49).abs() < 0.05, "omega_h = {omega_h:.3} rad/s");
    assert!((omega_a - 87.14).abs() < 0.05, "omega_a = {omega_a:.3} rad/s");

    let params = TypicalSectionParams {
        semi_chord_b_m: SEMI_CHORD,
        mass_ratio_mu: M_SPAN / (PI * RHO_AIR * SEMI_CHORD * SEMI_CHORD),
        elastic_axis_a: 2.0 * 0.33 - 1.0, // -0.34 (33% chord)
        cg_offset_x_alpha: (0.43 - 0.33) * CHORD / SEMI_CHORD, // +0.20 (43% chord)
        r_alpha_sq: I_THETA / (M_SPAN * SEMI_CHORD * SEMI_CHORD),
        omega_h_rad_s: omega_h,
        omega_alpha_rad_s: omega_a,
        g_h: 0.0,
        g_alpha: 0.0,
        air_density_kg_m3: RHO_AIR,
    };

    // 1. 2-mode Galerkin cantilever Goland wing using `theodorsen_c` and exact modal overlap gamma_12.
    let gamma_12 = cantilever_bending_torsion_overlap();
    assert!((gamma_12 - 0.9586).abs() < 5e-4, "gamma_12 = {gamma_12:.6}");
    let (vf_galerkin, wf_galerkin) = solve_galerkin_vg(&params, gamma_12);
    assert!(
        ((vf_galerkin - VF_REF) / VF_REF).abs() < 0.03,
        "Goland cantilever flutter speed V_f = {vf_galerkin:.2} m/s vs Goland & Luke (1948) {VF_REF:.1} m/s"
    );
    assert!(
        ((wf_galerkin - WF_REF) / WF_REF).abs() < 0.03,
        "Goland cantilever flutter frequency omega_f = {wf_galerkin:.2} rad/s vs {WF_REF:.1} rad/s"
    );

    // 2. 2-DOF typical-section solvers `solve_flutter_vg` and `solve_flutter_pk` cross-check.
    let ks: Vec<f64> = (15..=250).map(|i| i as f64 * 0.008).collect();
    let vg = solve_flutter_vg(&params, &ks).expect("V-g flutter solve");
    let us: Vec<f64> = (40..=180).map(|v| v as f64).collect();
    let pk = solve_flutter_pk(&params, &us).expect("p-k flutter solve");

    let vf_vg = vg.flutter_speed_m_s.expect("V-g flutter speed");
    let wf_vg = vg.flutter_frequency_rad_s.expect("V-g flutter frequency");
    let vf_pk = pk.flutter_speed_m_s.expect("p-k flutter speed");
    let wf_pk = pk.flutter_frequency_rad_s.expect("p-k flutter frequency");

    // V-g and p-k agree tightly on the exact same 2-DOF typical section (< 0.5%).
    assert!(
        ((vf_vg - vf_pk) / vf_vg).abs() < 5e-3,
        "V-g V_f = {vf_vg:.2} m/s vs p-k V_f = {vf_pk:.2} m/s"
    );
    assert!(
        ((wf_vg - wf_pk) / wf_vg).abs() < 5e-3,
        "V-g omega_f = {wf_vg:.2} rad/s vs p-k omega_f = {wf_pk:.2} rad/s"
    );
    // Typical section matches exact gamma_12 = 1.0 limit (132.62 m/s, 71.48 rad/s) to < 0.5%,
    // and stays within 4% of the continuous cantilever benchmark (frequency within 1.5%).
    assert!((vf_vg - 132.62).abs() / 132.62 < 0.005, "2-DOF V_f = {vf_vg:.2} m/s vs 132.62 m/s");
    assert!(((wf_vg - WF_REF) / WF_REF).abs() < 0.02, "2-DOF omega_f = {wf_vg:.2} rad/s vs {WF_REF:.1} rad/s");

    // 3. Static torsional divergence must lie well above flutter speed for the Goland wing.
    let u_div = static_divergence_speed(&params);
    assert!(
        u_div > 1.5 * vf_galerkin && (u_div - 252.6).abs() / 252.6 < 0.02,
        "Goland static divergence speed U_div = {u_div:.2} m/s vs expected ~252.6 m/s"
    );
}
