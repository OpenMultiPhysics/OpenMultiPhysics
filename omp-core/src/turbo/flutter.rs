//! 2-DOF pitch-plunge aeroelastic wing / blade flutter and static divergence solver.
//!
//! Uses exact Theodorsen circulation `C(k) = H_1^(2)(k) / (H_1^(2)(k) + i H_0^(2)(k))`
//! via `wbm::special::hankel2_01`, V-g (K-method) eigenvalue branch tracking, and
//! Hassig (1971) p-k modal damping/frequency iteration.
//!
//! References:
//! - Theodorsen, T., "General theory of aerodynamic instability and the mechanism of flutter",
//!   NACA Technical Report 496 (1935).
//! - Bisplinghoff, R. L., Ashley, H. & Halfman, R. L., *Aeroelasticity*, Dover (1996).
//! - Hodges, D. H. & Pierce, G. A., *Introduction to Structural Dynamics and Aeroelasticity*,
//!   2nd ed., Cambridge University Press (2011).
//! - Hassig, H. J., "An approximate true damping solution of the flutter equation by
//!   determinant iteration", J. Aircraft 8(11), 885-889 (1971).

use std::f64::consts::PI;

use num_complex::Complex64;
use wbm::special::hankel2_01;

/// Exact Theodorsen circulation function `C(k) = H_1^(2)(k) / (H_1^(2)(k) + i * H_0^(2)(k))`
/// for reduced frequency `k = omega * b / U`.
///
/// Asymptotic limits:
/// - `C(0) = 1 + 0i` (quasi-steady aerodynamics)
/// - `C(k -> inf) = 0.5 + 0i`
pub fn theodorsen_c(k: f64) -> Complex64 {
    if k <= 1e-8 {
        return Complex64::new(1.0, 0.0);
    }
    let (h0, h1) = hankel2_01(Complex64::new(k, 0.0));
    let denom = h1 + Complex64::new(0.0, 1.0) * h0;
    if denom.norm() < 1e-30 {
        Complex64::new(1.0, 0.0)
    } else {
        h1 / denom
    }
}

/// 2-DOF typical-section aeroelastic parameters (plunge `h` downward positive, pitch `alpha` nose-up positive).
#[derive(Debug, Clone, Copy)]
pub struct TypicalSectionParams {
    /// Wing/blade half-chord `b = chord / 2` (m).
    pub semi_chord_b_m: f64,
    /// Airfoil mass ratio `mu = m_span / (pi * rho * b^2)` (-).
    pub mass_ratio_mu: f64,
    /// Elastic axis location aft of mid-chord in semi-chords `a` (`-1` LE, `-0.5` quarter-chord AC, `+1` TE).
    pub elastic_axis_a: f64,
    /// Static unbalance CG offset aft of elastic axis in semi-chords `x_alpha`.
    pub cg_offset_x_alpha: f64,
    /// Dimensionless radius of gyration squared about elastic axis `r_alpha^2 = I_alpha / (m * b^2)`.
    pub r_alpha_sq: f64,
    /// Uncoupled structural plunge angular frequency `omega_h` (rad/s).
    pub omega_h_rad_s: f64,
    /// Uncoupled structural pitch angular frequency `omega_alpha` (rad/s).
    pub omega_alpha_rad_s: f64,
    /// Structural hysteretic damping loss factors `(g_h, g_alpha)` (or `2 * zeta` in p-k).
    pub g_h: f64,
    pub g_alpha: f64,
    /// Freestream air density `rho` (kg/m^3).
    pub air_density_kg_m3: f64,
}

impl Default for TypicalSectionParams {
    /// Classic benchmark typical section (standard Goland/Hodges-Pierce 2-DOF flutter testbed).
    fn default() -> Self {
        Self {
            semi_chord_b_m: 0.5,
            mass_ratio_mu: 20.0,
            elastic_axis_a: -0.2,
            cg_offset_x_alpha: 0.2,
            r_alpha_sq: 0.25,
            omega_h_rad_s: 20.0,
            omega_alpha_rad_s: 50.0,
            g_h: 0.0,
            g_alpha: 0.0,
            air_density_kg_m3: 1.225,
        }
    }
}

impl TypicalSectionParams {
    /// Equivalent section torsional stiffness per unit span `K_alpha = mu * pi * rho * b^4 * r_alpha^2 * omega_alpha^2` (N).
    pub fn torsional_stiffness_per_span(&self) -> f64 {
        let m_span = self.mass_ratio_mu * PI * self.air_density_kg_m3 * self.semi_chord_b_m.powi(2);
        let i_alpha = m_span * self.r_alpha_sq * self.semi_chord_b_m.powi(2);
        i_alpha * self.omega_alpha_rad_s.powi(2)
    }

    /// Dimensionless offset of aerodynamic center (quarter-chord) ahead of elastic axis in **quarter-chords**:
    /// `e_qc = 1 + 2 * a` (`= 2 * e_half` where `e_half = 0.5 + a` is offset in semi-chords).
    #[inline]
    pub fn ac_offset_quarter_chords(&self) -> f64 {
        1.0 + 2.0 * self.elastic_axis_a
    }

    /// Dimensionless offset of aerodynamic center ahead of elastic axis in **semi-chords**: `e = 0.5 + a`.
    #[inline]
    pub fn ac_offset_semi_chords(&self) -> f64 {
        0.5 + self.elastic_axis_a
    }
}

/// Exact static torsional divergence speed:
/// `U_div = sqrt(K_alpha / (pi * rho * b^2 * (1 + 2 * a))) = b * omega_alpha * sqrt(mu * r_alpha^2 / (1 + 2 * a))`.
///
/// Note: in terms of `e_qc = 1 + 2 * a` (quarter-chord offset), `U_div = sqrt(K_alpha / (pi * rho * b^2 * e_qc))`;
/// in terms of semi-chords `e_half = 0.5 + a`, the denominator is `2 * pi * rho * b^2 * e_half`.
/// Returns `f64::INFINITY` if elastic axis lies at or ahead of the quarter-chord aerodynamic center (`a <= -0.5`).
pub fn static_divergence_speed(params: &TypicalSectionParams) -> f64 {
    let e_qc = params.ac_offset_quarter_chords();
    if e_qc <= 0.0 {
        return f64::INFINITY;
    }
    let k_alpha = params.torsional_stiffness_per_span();
    (k_alpha / (PI * params.air_density_kg_m3 * params.semi_chord_b_m.powi(2) * e_qc)).sqrt()
}

/// Sample point along a tracked V-g or p-k aeroelastic branch.
#[derive(Debug, Clone, Copy)]
pub struct FlutterBranchPoint {
    pub airspeed_m_s: f64,
    pub reduced_freq_k: f64,
    pub frequency_rad_s: f64,
    /// Structural V-g artificial damping `g` (in V-g) or `2 * zeta` (in p-k); unstable when `> 0`.
    pub damping_g: f64,
}

/// Complete tracked curves for both aeroelastic modes.
#[derive(Debug, Clone)]
pub struct FlutterCurve {
    pub mode_1: Vec<FlutterBranchPoint>,
    pub mode_2: Vec<FlutterBranchPoint>,
}

/// Flutter speed & divergence summary returned by `solve_flutter_vg` or `solve_flutter_pk`.
#[derive(Debug, Clone)]
pub struct FlutterResult {
    /// Critical flutter onset airspeed `U_F` (m/s), if instability occurs.
    pub flutter_speed_m_s: Option<f64>,
    /// Critical flutter angular frequency `omega_F` (rad/s).
    pub flutter_frequency_rad_s: Option<f64>,
    /// Critical flutter reduced frequency `k_F = omega_F * b / U_F`.
    pub flutter_reduced_freq: Option<f64>,
    /// Exact static torsional divergence airspeed `U_div` (m/s).
    pub divergence_speed_m_s: f64,
    /// Tracked modal V-g / V-f curves.
    pub curves: FlutterCurve,
}

/// Computes dimensionless harmonic Theodorsen matrix `A_aero(k)` appearing in `[M_s + A_aero(k)] q = lambda K_s q`
/// divided by `pi * rho * b^4` (so `M_s = [[mu, mu*x_a], [mu*x_a, mu*r_a^2]]`).
fn theodorsen_aero_matrix(k: f64, a: f64) -> [[Complex64; 2]; 2] {
    let c = theodorsen_c(k);
    let i = Complex64::new(0.0, 1.0);
    let inv_k = 1.0 / k.max(1e-8);
    let inv_k2 = inv_k * inv_k;

    let a11 = Complex64::new(1.0, 0.0) - 2.0 * i * inv_k * c;
    let a12 = Complex64::new(-a, 0.0)
        - i * inv_k
        - 2.0 * i * inv_k * (0.5 - a) * c
        - 2.0 * inv_k2 * c;
    let a21 = Complex64::new(-a, 0.0) + 2.0 * i * inv_k * (0.5 + a) * c;
    let a22 = Complex64::new(0.125 + a * a, 0.0)
        - i * inv_k * (0.5 - a)
        + 2.0 * inv_k2 * (0.5 + a) * c
        + 2.0 * i * inv_k * (0.5 + a) * (0.5 - a) * c;
    [[a11, a12], [a21, a22]]
}

/// Non-circulatory (apparent added-mass) matrix `M_nc = Re(A_aero(infinity))`.
#[inline]
fn apparent_mass_matrix(a: f64) -> [[f64; 2]; 2] {
    [[1.0, -a], [-a, 0.125 + a * a]]
}

/// Solves 2-DOF V-g (K-method) flutter equations across `k_values` (ordered e.g. from high `k` -> low `k`).
pub fn solve_flutter_vg(params: &TypicalSectionParams, k_values: &[f64]) -> Result<FlutterResult, String> {
    if k_values.len() < 4 {
        return Err("Provide at least 4 reduced frequency samples for V-g sweep".into());
    }
    let mut ks = k_values.to_vec();
    // Sweep high-k (low speed) down to low-k (high speed) so Mode 1 & Mode 2 stay continuously tracked.
    ks.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));

    let mu = params.mass_ratio_mu;
    let x_a = params.cg_offset_x_alpha;
    let r2 = params.r_alpha_sq;
    let ratio_wh_wa_sq = (params.omega_h_rad_s / params.omega_alpha_rad_s).powi(2);

    let k11 = Complex64::new(mu * ratio_wh_wa_sq, mu * ratio_wh_wa_sq * params.g_h);
    let k22 = Complex64::new(mu * r2, mu * r2 * params.g_alpha);

    let mut mode_1 = Vec::new();
    let mut mode_2 = Vec::new();
    let mut prev_vecs: Option<([Complex64; 2], [Complex64; 2])> = None;

    for &k in &ks {
        if k <= 1e-6 {
            continue;
        }
        let aero = theodorsen_aero_matrix(k, params.elastic_axis_a);
        let m11 = Complex64::new(mu, 0.0) + aero[0][0];
        let m12 = Complex64::new(mu * x_a, 0.0) + aero[0][1];
        let m21 = Complex64::new(mu * x_a, 0.0) + aero[1][0];
        let m22 = Complex64::new(mu * r2, 0.0) + aero[1][1];

        // Generalized problem M_tot q = lambda * diag(k11, k22) q  =>  K^-1 M_tot q = lambda q
        let b11 = m11 / k11;
        let b12 = m12 / k11;
        let b21 = m21 / k22;
        let b22 = m22 / k22;

        let trace = b11 + b22;
        let det = b11 * b22 - b12 * b21;
        let disc = (trace * trace - 4.0 * det).sqrt();
        let lam_a = 0.5 * (trace + disc);
        let lam_b = 0.5 * (trace - disc);

        let vec_for = |lam: Complex64| -> [Complex64; 2] {
            let v1 = [b12, lam - b11];
            let v2 = [lam - b22, b21];
            let v = if v1[0].norm_sqr() + v1[1].norm_sqr() >= v2[0].norm_sqr() + v2[1].norm_sqr() {
                v1
            } else {
                v2
            };
            let n = (v[0].norm_sqr() + v[1].norm_sqr()).sqrt().max(1e-30);
            [v[0] / n, v[1] / n]
        };
        let va = vec_for(lam_a);
        let vb = vec_for(lam_b);

        let ((l1, v1), (l2, v2)) = if let Some((pv1, pv2)) = prev_vecs {
            let score_same = (va[0].conj() * pv1[0] + va[1].conj() * pv1[1]).norm()
                + (vb[0].conj() * pv2[0] + vb[1].conj() * pv2[1]).norm();
            let score_swap = (vb[0].conj() * pv1[0] + vb[1].conj() * pv1[1]).norm()
                + (va[0].conj() * pv2[0] + va[1].conj() * pv2[1]).norm();
            if score_same >= score_swap {
                ((lam_a, va), (lam_b, vb))
            } else {
                ((lam_b, vb), (lam_a, va))
            }
        } else {
            // Order initially by lower frequency (larger Re(lambda)) -> mode 1
            if lam_a.re >= lam_b.re {
                ((lam_a, va), (lam_b, vb))
            } else {
                ((lam_b, vb), (lam_a, va))
            }
        };
        prev_vecs = Some((v1, v2));

        let to_pt = |lam: Complex64| -> Option<FlutterBranchPoint> {
            if lam.re <= 1e-12 {
                return None;
            }
            let omega = params.omega_alpha_rad_s / lam.re.sqrt();
            let g = lam.im / lam.re;
            let u = omega * params.semi_chord_b_m / k;
            Some(FlutterBranchPoint {
                airspeed_m_s: u,
                reduced_freq_k: k,
                frequency_rad_s: omega,
                damping_g: g,
            })
        };

        if let Some(p1) = to_pt(l1) {
            mode_1.push(p1);
        }
        if let Some(p2) = to_pt(l2) {
            mode_2.push(p2);
        }
    }

    // Sort branches by increasing airspeed U.
    mode_1.sort_by(|a, b| a.airspeed_m_s.partial_cmp(&b.airspeed_m_s).unwrap());
    mode_2.sort_by(|a, b| a.airspeed_m_s.partial_cmp(&b.airspeed_m_s).unwrap());

    let (flutter_speed_m_s, flutter_frequency_rad_s, flutter_reduced_freq) =
        find_earliest_crossing(&mode_1, &mode_2);

    Ok(FlutterResult {
        flutter_speed_m_s,
        flutter_frequency_rad_s,
        flutter_reduced_freq,
        divergence_speed_m_s: static_divergence_speed(params),
        curves: FlutterCurve { mode_1, mode_2 },
    })
}

/// Solves 2-DOF Hassig p-k aeroelastic equations over a sweep of airspeeds `airspeeds_m_s`.
pub fn solve_flutter_pk(
    params: &TypicalSectionParams,
    airspeeds_m_s: &[f64],
) -> Result<FlutterResult, String> {
    if airspeeds_m_s.is_empty() {
        return Err("airspeeds_m_s must not be empty".into());
    }
    let mut us = airspeeds_m_s.to_vec();
    us.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let mu = params.mass_ratio_mu;
    let x_a = params.cg_offset_x_alpha;
    let r2 = params.r_alpha_sq;
    let b = params.semi_chord_b_m;
    let wh2 = params.omega_h_rad_s.powi(2);
    let wa2 = params.omega_alpha_rad_s.powi(2);

    let m_nc = apparent_mass_matrix(params.elastic_axis_a);
    let m_eff = [
        [mu + m_nc[0][0], mu * x_a + m_nc[0][1]],
        [mu * x_a + m_nc[1][0], mu * r2 + m_nc[1][1]],
    ];
    let ds = [
        mu * params.g_h * params.omega_h_rad_s,
        mu * r2 * params.g_alpha * params.omega_alpha_rad_s,
    ];

    let mut mode_1 = Vec::new();
    let mut mode_2 = Vec::new();
    let mut omega_track = [params.omega_h_rad_s, params.omega_alpha_rad_s];

    for &u in &us {
        if u <= 1e-4 {
            mode_1.push(FlutterBranchPoint {
                airspeed_m_s: u,
                reduced_freq_k: 1e6,
                frequency_rad_s: params.omega_h_rad_s,
                damping_g: -params.g_h,
            });
            mode_2.push(FlutterBranchPoint {
                airspeed_m_s: u,
                reduced_freq_k: 1e6,
                frequency_rad_s: params.omega_alpha_rad_s,
                damping_g: -params.g_alpha,
            });
            continue;
        }

        let mut pts = [None, None];
        for m_idx in 0..2 {
            let mut omega_guess = omega_track[m_idx].max(0.5);
            let mut p_converged = Complex64::new(0.0, omega_guess);
            for _ in 0..25 {
                let k = (omega_guess * b / u).clamp(1e-4, 50.0);
                let aero = theodorsen_aero_matrix(k, params.elastic_axis_a);
                let k2u2_b2 = (k * u / b).powi(2);
                let ku_b = k * u / b;

                let d_eff = [
                    [ds[0] - ku_b * aero[0][0].im, -ku_b * aero[0][1].im],
                    [-ku_b * aero[1][0].im, ds[1] - ku_b * aero[1][1].im],
                ];
                let k_eff = [
                    [
                        mu * wh2 - k2u2_b2 * (aero[0][0].re - m_nc[0][0]),
                        -k2u2_b2 * (aero[0][1].re - m_nc[0][1]),
                    ],
                    [
                        -k2u2_b2 * (aero[1][0].re - m_nc[1][0]),
                        mu * r2 * wa2 - k2u2_b2 * (aero[1][1].re - m_nc[1][1]),
                    ],
                ];

                let roots = solve_2dof_quadratic_roots(m_eff, d_eff, k_eff);
                // Pick oscillatory root with Im(p) > 0 closest to omega_guess.
                let mut best: Option<Complex64> = None;
                let mut best_dist = f64::INFINITY;
                for r in roots {
                    if r.im >= 0.0 {
                        let dist = (r.im - omega_guess).abs();
                        if dist < best_dist {
                            best_dist = dist;
                            best = Some(r);
                        }
                    }
                }
                if let Some(p_pick) = best {
                    let diff = (p_pick.im - omega_guess).abs();
                    p_converged = p_pick;
                    omega_guess = p_pick.im.max(0.1);
                    if diff < 1e-6 {
                        break;
                    }
                }
            }
            omega_track[m_idx] = omega_guess;
            let k_final = p_converged.im * b / u;
            // Convert Laplace damping sigma = Re(p) to V-g equivalent g ≈ 2 * Re(p) / Im(p)
            let g_equiv = 2.0 * p_converged.re / p_converged.im.max(1e-4);
            pts[m_idx] = Some(FlutterBranchPoint {
                airspeed_m_s: u,
                reduced_freq_k: k_final,
                frequency_rad_s: p_converged.im,
                damping_g: g_equiv,
            });
        }
        if let Some(p) = pts[0] {
            mode_1.push(p);
        }
        if let Some(p) = pts[1] {
            mode_2.push(p);
        }
    }

    let (flutter_speed_m_s, flutter_frequency_rad_s, flutter_reduced_freq) =
        find_earliest_crossing(&mode_1, &mode_2);

    Ok(FlutterResult {
        flutter_speed_m_s,
        flutter_frequency_rad_s,
        flutter_reduced_freq,
        divergence_speed_m_s: static_divergence_speed(params),
        curves: FlutterCurve { mode_1, mode_2 },
    })
}

fn find_earliest_crossing(
    mode_1: &[FlutterBranchPoint],
    mode_2: &[FlutterBranchPoint],
) -> (Option<f64>, Option<f64>, Option<f64>) {
    let scan = |branch: &[FlutterBranchPoint]| -> Option<FlutterBranchPoint> {
        for w in branch.windows(2) {
            let a = w[0];
            let b = w[1];
            if a.damping_g <= 0.0 && b.damping_g > 0.0 {
                let t = -a.damping_g / (b.damping_g - a.damping_g).max(1e-18);
                return Some(FlutterBranchPoint {
                    airspeed_m_s: a.airspeed_m_s + t * (b.airspeed_m_s - a.airspeed_m_s),
                    reduced_freq_k: a.reduced_freq_k + t * (b.reduced_freq_k - a.reduced_freq_k),
                    frequency_rad_s: a.frequency_rad_s + t * (b.frequency_rad_s - a.frequency_rad_s),
                    damping_g: 0.0,
                });
            }
        }
        None
    };

    match (scan(mode_1), scan(mode_2)) {
        (Some(a), Some(b)) => {
            let pick = if a.airspeed_m_s <= b.airspeed_m_s { a } else { b };
            (
                Some(pick.airspeed_m_s),
                Some(pick.frequency_rad_s),
                Some(pick.reduced_freq_k),
            )
        }
        (Some(a), None) | (None, Some(a)) => (
            Some(a.airspeed_m_s),
            Some(a.frequency_rad_s),
            Some(a.reduced_freq_k),
        ),
        (None, None) => (None, None, None),
    }
}

/// Computes all 4 complex roots of `det(p^2 M + p D + K) = 0` via Aberth-Ehrlich iteration.
fn solve_2dof_quadratic_roots(m: [[f64; 2]; 2], d: [[f64; 2]; 2], k: [[f64; 2]; 2]) -> [Complex64; 4] {
    // Expand P_ij(p) = m_ij p^2 + d_ij p + k_ij, and compute P00*P11 - P01*P10:
    let mul_quad = |a: [f64; 3], b: [f64; 3]| -> [f64; 5] {
        // [c4, c3, c2, c1, c0] for (a2 p^2 + a1 p + a0)*(b2 p^2 + b1 p + b0)
        [
            a[0] * b[0],
            a[0] * b[1] + a[1] * b[0],
            a[0] * b[2] + a[1] * b[1] + a[2] * b[0],
            a[1] * b[2] + a[2] * b[1],
            a[2] * b[2],
        ]
    };
    let diag = mul_quad([m[0][0], d[0][0], k[0][0]], [m[1][1], d[1][1], k[1][1]]);
    let off = mul_quad([m[0][1], d[0][1], k[0][1]], [m[1][0], d[1][0], k[1][0]]);
    let c = [
        diag[0] - off[0],
        diag[1] - off[1],
        diag[2] - off[2],
        diag[3] - off[3],
        diag[4] - off[4],
    ];
    let c4 = c[0].max(1e-30);
    let a = [c[1] / c4, c[2] / c4, c[3] / c4, c[4] / c4];

    // Characteristic scale for initial root guesses on complex circle
    let scale = a[3].abs().powf(0.25).max(1.0);
    let mut z = [
        Complex64::new(-0.1 * scale, 0.4 * scale),
        Complex64::new(-0.1 * scale, -0.4 * scale),
        Complex64::new(-0.2 * scale, 1.3 * scale),
        Complex64::new(-0.2 * scale, -1.3 * scale),
    ];

    for _ in 0..80 {
        let mut max_step = 0.0_f64;
        for i in 0..4 {
            let zi = z[i];
            let p = (((zi + a[0]) * zi + a[1]) * zi + a[2]) * zi + a[3];
            let dp = ((4.0 * zi + 3.0 * a[0]) * zi + 2.0 * a[1]) * zi + a[2];
            if dp.norm() < 1e-30 {
                continue;
            }
            let w = p / dp;
            let mut sum_inv = Complex64::new(0.0, 0.0);
            for j in 0..4 {
                if i != j {
                    let diff = zi - z[j];
                    if diff.norm() > 1e-18 {
                        sum_inv += 1.0 / diff;
                    }
                }
            }
            let step = w / (Complex64::new(1.0, 0.0) - w * sum_inv);
            z[i] -= step;
            max_step = max_step.max(step.norm());
        }
        if max_step < 1e-12 * scale {
            break;
        }
    }
    z
}
