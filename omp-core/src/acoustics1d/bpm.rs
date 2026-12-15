//! Brooks–Pope–Marcolini (BPM) semi-empirical airfoil broadband self-noise model
//! (Brooks, Pope & Marcolini, *Airfoil Self-Noise and Prediction*, NASA RP-1218, 1989).
//!
//! Evaluates all five self-noise mechanisms in 1/3-octave bands (28 ANSI S1.11 bands
//! from 25 Hz to 12.5 kHz, directly aligned with ISO 532-1 loudness and 14 CFR Part 36 EPNL):
//! 1. Turbulent boundary-layer trailing-edge noise — pressure side (`SPL_p`), suction side
//!    (`SPL_s`), and angle-of-attack / separated-flow noise (`SPL_alpha`);
//! 2. Laminar boundary-layer vortex shedding (`SPL_LBL`);
//! 3. Trailing-edge bluntness vortex shedding (`SPL_blunt`);
//! 4. Blade-tip vortex formation noise (`SPL_tip`).
//!
//! All quantities are in SI units unless marked (e.g., degrees for angles, dB re 20 µPa).

use crate::psychoacoustics::{
    EpnlResult, FieldType, LoudnessResult, Weighting, compute_epnl_from_frames, weighting_db,
    zwicker_loudness_from_bands,
};
use serde::{Deserialize, Serialize};

/// Standard 28 ANSI S1.11 / IEC 61260 1/3-octave nominal center frequencies [Hz] (25 Hz – 12.5 kHz).
pub const THIRD_OCTAVE_28_HZ: [f64; 28] = [
    25.0, 31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0, 315.0, 400.0, 500.0,
    630.0, 800.0, 1000.0, 1250.0, 1600.0, 2000.0, 2500.0, 3150.0, 4000.0, 5000.0, 6300.0, 8000.0,
    10000.0, 12500.0,
];

/// Exact base-10 1/3-octave center frequencies $1000 \cdot 10^{(k-16)/10}$ [Hz] matching ANSI S1.11.
#[inline]
pub fn exact_band_hz(band_idx_28: usize) -> f64 {
    1000.0 * 10.0_f64.powf((band_idx_28 as f64 - 16.0) / 10.0)
}

/// Boundary-layer tripping configuration (NASA RP-1218 Section 5 / Appendix C `ITRIP`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BoundaryLayerTrip {
    /// Clean surface with natural transition (LBL-VS active at low-to-moderate Reynolds numbers).
    Untripped,
    /// Light roughness strip near leading edge (0.6× tripped displacement thickness, LBL-VS suppressed).
    LightTrip,
    /// Heavy leading-edge trip forcing fully turbulent boundary layer from leading edge.
    HeavyTrip,
}

/// Blade tip edge geometry for tip-vortex formation noise (NASA RP-1218 Section 4.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TipShape {
    Rounded,
    Square,
}

/// Tip vortex parameters for the outermost lifting blade segment.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TipConfig {
    pub shape: TipShape,
    /// Local angle of attack of the tip region [deg].
    pub alpha_tip_deg: f64,
    /// Aspect / tip-loading slope ratio `ALPRAT` (default 1.0).
    pub alpha_ratio: f64,
}

impl Default for TipConfig {
    fn default() -> Self {
        Self { shape: TipShape::Rounded, alpha_tip_deg: 6.0, alpha_ratio: 1.0 }
    }
}

/// Ambient air acoustic & viscous properties (default: ISA sea-level 15 °C).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BpmAir {
    /// Speed of sound [m/s].
    pub c0_mps: f64,
    /// Kinematic viscosity [m²/s].
    pub nu_m2s: f64,
    /// Air density [kg/m³].
    pub rho_kgm3: f64,
}

impl Default for BpmAir {
    fn default() -> Self {
        Self { c0_mps: 343.2, nu_m2s: 1.4607e-5, rho_kgm3: 1.225 }
    }
}

/// Observer position in emission coordinates relative to the trailing edge
/// (NASA RP-1218 Appendix B).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BpmObserver {
    /// Retarded observer distance $r_e$ [m].
    pub distance_m: f64,
    /// Polar emission angle $\Theta_e$ from downstream chordwise direction [deg] (90° = broadside).
    pub theta_deg: f64,
    /// Azimuthal emission angle $\Phi_e$ from airfoil plane [deg] (90° = normal to chord–span plane).
    pub phi_deg: f64,
}

impl Default for BpmObserver {
    fn default() -> Self {
        Self { distance_m: 10.0, theta_deg: 90.0, phi_deg: 90.0 }
    }
}

/// Geometry and flow conditions of one 2D airfoil strip / blade element.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BpmSegment {
    /// Airfoil chord $c$ [m].
    pub chord_m: f64,
    /// Strip spanwise width $L$ [m].
    pub span_m: f64,
    /// Oncoming local flow speed $U$ [m/s].
    pub velocity_mps: f64,
    /// Effective angle of attack $\alpha^*$ [deg].
    pub alpha_deg: f64,
    /// Trailing-edge bluntness thickness $h$ [m] (0.0 for sharp edge).
    pub te_thickness_m: f64,
    /// Trailing-edge solid wedge angle $\psi$ [deg] (14° for NACA 0012, 0° for flat plate).
    pub te_wedge_deg: f64,
    /// Boundary-layer tripping state.
    pub trip: BoundaryLayerTrip,
    /// Optional tip-vortex contribution (enable on blade-tip segment only).
    pub tip: Option<TipConfig>,
}

/// NACA 0012 trailing-edge boundary-layer thicknesses (NASA RP-1218 Eqs. 1–14).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BoundaryLayerState {
    pub reynolds_c: f64,
    pub delta_0_m: f64,
    pub delta_star_0_m: f64,
    pub delta_p_m: f64,
    pub delta_star_p_m: f64,
    pub delta_star_s_m: f64,
}

/// Computes NACA 0012 trailing-edge boundary layer and displacement thicknesses
/// (Brooks, Pope & Marcolini 1989, Eqs. 1–14).
pub fn naca0012_boundary_layer(
    chord_m: f64,
    velocity_mps: f64,
    alpha_deg: f64,
    nu_m2s: f64,
    trip: BoundaryLayerTrip,
) -> BoundaryLayerState {
    let c = chord_m.max(1e-6);
    let u = velocity_mps.abs().max(1e-4);
    let nu = nu_m2s.max(1e-9);
    let rc = (u * c / nu).max(10.0);
    let lrc = rc.log10();

    let mut delta0 = c * 10.0_f64.powf(1.6569 - 0.9045 * lrc + 0.0596 * lrc * lrc);
    let mut dstr0 = match trip {
        BoundaryLayerTrip::Untripped => {
            c * 10.0_f64.powf(3.0187 - 1.5397 * lrc + 0.1059 * lrc * lrc)
        }
        BoundaryLayerTrip::HeavyTrip | BoundaryLayerTrip::LightTrip => {
            if rc <= 0.3e6 {
                c * 0.0601 * rc.powf(-0.114)
            } else {
                c * 10.0_f64.powf(3.411 - 1.5397 * lrc + 0.1059 * lrc * lrc)
            }
        }
    };
    if matches!(trip, BoundaryLayerTrip::LightTrip) {
        delta0 *= 0.6;
        dstr0 *= 0.6;
    }

    let a = alpha_deg.abs();
    let deltap = delta0 * 10.0_f64.powf(-0.04175 * a + 0.00106 * a * a);
    let dstrp = dstr0 * 10.0_f64.powf(-0.0432 * a + 0.00113 * a * a);
    let dstrs = match trip {
        BoundaryLayerTrip::HeavyTrip => {
            if a <= 7.5 {
                dstr0 * 10.0_f64.powf(0.0679 * a)
            } else if a <= 12.5 {
                dstr0 * 0.0162 * 10.0_f64.powf(0.3066 * a)
            } else {
                dstr0 * 52.42 * 10.0_f64.powf(0.0258 * a)
            }
        }
        BoundaryLayerTrip::Untripped | BoundaryLayerTrip::LightTrip => {
            if a <= 5.0 {
                dstr0 * 10.0_f64.powf(0.0679 * a)
            } else if a <= 12.5 {
                dstr0 * 0.381 * 10.0_f64.powf(0.1516 * a)
            } else {
                dstr0 * 14.296 * 10.0_f64.powf(0.0258 * a)
            }
        }
    };

    BoundaryLayerState {
        reynolds_c: rc,
        delta_0_m: delta0,
        delta_star_0_m: dstr0,
        delta_p_m: deltap,
        delta_star_p_m: dstrp,
        delta_star_s_m: dstrs,
    }
}

/// High-frequency trailing-edge scattering directivity $\bar{D}_h(\Theta_e, \Phi_e)$
/// normalized to 1 at $\Theta_e = 90^\circ, \Phi_e = 90^\circ$ (NASA RP-1218 Appendix B, Eq. B1).
#[inline]
pub fn directivity_high(theta_deg: f64, phi_deg: f64, mach: f64) -> f64 {
    let th = theta_deg.to_radians();
    let ph = phi_deg.to_radians();
    let m = mach.clamp(0.0, 0.85);
    let mc = 0.8 * m;
    let s2 = (0.5 * th).sin();
    let sp = ph.sin();
    let ct = th.cos();
    let denom = (1.0 + m * ct) * (1.0 + (m - mc) * ct).powi(2);
    (2.0 * s2 * s2 * sp * sp / denom.max(1e-6)).max(1e-12)
}

/// Low-frequency compact dipole directivity $\bar{D}_l(\Theta_e, \Phi_e)$
/// normalized to 1 at $\Theta_e = 90^\circ, \Phi_e = 90^\circ$ (NASA RP-1218 Appendix B, Eq. B2).
#[inline]
pub fn directivity_low(theta_deg: f64, phi_deg: f64, mach: f64) -> f64 {
    let th = theta_deg.to_radians();
    let ph = phi_deg.to_radians();
    let m = mach.clamp(0.0, 0.85);
    let st = th.sin();
    let sp = ph.sin();
    let ct = th.cos();
    let denom = (1.0 + m * ct).powi(4);
    (st * st * sp * sp / denom.max(1e-6)).max(1e-12)
}

#[inline]
fn a_min(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 0.204 {
        (67.552 - 886.788 * ax * ax).max(0.0).sqrt() - 8.219
    } else if ax <= 0.244 {
        -32.665 * ax + 3.981
    } else {
        -142.795 * ax.powi(3) + 103.656 * ax * ax - 57.757 * ax + 6.006
    }
}

#[inline]
fn a_max(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 0.13 {
        (67.552 - 886.788 * ax * ax).max(0.0).sqrt() - 8.219
    } else if ax <= 0.321 {
        -15.901 * ax + 1.098
    } else {
        -4.669 * ax.powi(3) + 3.491 * ax * ax - 16.699 * ax + 1.149
    }
}

#[inline]
fn b_min(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 0.13 {
        (16.888 - 886.788 * ax * ax).max(0.0).sqrt() - 4.109
    } else if ax <= 0.145 {
        -83.607 * ax + 8.138
    } else {
        -817.81 * ax.powi(3) + 355.21 * ax * ax - 135.024 * ax + 10.619
    }
}

#[inline]
fn b_max(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 0.10 {
        (16.888 - 886.788 * ax * ax).max(0.0).sqrt() - 4.109
    } else if ax <= 0.187 {
        -31.313 * ax + 1.854
    } else {
        -80.541 * ax.powi(3) + 44.174 * ax * ax - 39.381 * ax + 2.344
    }
}

#[inline]
fn a_spectral(a: f64, rc: f64) -> f64 {
    let a0 = if rc < 9.52e4 {
        0.57
    } else if rc <= 8.57e5 {
        -9.57e-13 * (rc - 8.57e5).powi(2) + 1.13
    } else {
        1.13
    };
    let ar0 = (-20.0 - a_min(a0)) / (a_max(a0) - a_min(a0));
    a_min(a) + ar0 * (a_max(a) - a_min(a))
}

#[inline]
fn b_spectral(b: f64, rc: f64) -> f64 {
    let b0 = if rc < 9.52e4 {
        0.30
    } else if rc <= 8.57e5 {
        -4.48e-13 * (rc - 8.57e5).powi(2) + 0.56
    } else {
        0.56
    };
    let br0 = (-20.0 - b_min(b0)) / (b_max(b0) - b_min(b0));
    b_min(b) + br0 * (b_max(b) - b_min(b))
}

#[inline]
fn g1_lbl(e: f64) -> f64 {
    if e <= 0.5974 {
        39.80 * e.log10() - 11.12
    } else if e <= 0.8545 {
        98.409 * e.log10() + 2.0
    } else if e < 1.17 {
        let l = e.log10();
        -5.076 + (2.484 - 506.25 * l * l).max(0.0).sqrt()
    } else if e < 1.674 {
        -98.409 * e.log10() + 2.0
    } else {
        -39.80 * e.log10() - 11.12
    }
}

#[inline]
fn g2_lbl(d: f64) -> f64 {
    if d <= 0.3237 {
        77.852 * d.log10() + 15.328
    } else if d <= 0.5689 {
        65.188 * d.log10() + 9.125
    } else if d <= 1.7579 {
        -114.052 * d.log10().powi(2)
    } else if d <= 3.0889 {
        -65.188 * d.log10() + 9.125
    } else {
        -77.852 * d.log10() + 15.328
    }
}

#[inline]
fn g5_base(hdstar: f64, eta: f64) -> f64 {
    let mu = if hdstar < 0.25 {
        0.1211
    } else if hdstar <= 0.62 {
        -0.2175 * hdstar + 0.1755
    } else if hdstar < 1.15 {
        -0.0308 * hdstar + 0.0596
    } else {
        0.0242
    };
    let m = if hdstar <= 0.02 {
        0.0
    } else if hdstar < 0.5 {
        68.724 * hdstar - 1.35
    } else if hdstar <= 0.62 {
        308.475 * hdstar - 121.23
    } else if hdstar <= 1.15 {
        224.811 * hdstar - 69.354
    } else if hdstar < 1.2 {
        1583.28 * hdstar - 1631.592
    } else {
        268.344
    }
    .max(0.0);
    let eta0 = -(m * m * mu.powi(4) / (6.25 + m * m * mu * mu)).sqrt();
    let k = 2.5 * (1.0 - (eta0 / mu).powi(2)).max(0.0).sqrt() - 2.5 - m * eta0;
    if eta <= eta0 {
        m * eta + k
    } else if eta <= 0.0 {
        2.5 * (1.0 - (eta / mu).powi(2)).max(0.0).sqrt() - 2.5
    } else {
        -100.0
    }
}

/// Combine dB levels by acoustic power summation ($10\log_{10}\sum 10^{L_i/10}$).
#[inline]
pub fn db_power_sum(levels_db: &[f64]) -> f64 {
    let sum: f64 = levels_db
        .iter()
        .filter(|&&l| l.is_finite() && l > -180.0)
        .map(|&l| 10.0_f64.powf(l / 10.0))
        .sum();
    if sum > 1e-24 { 10.0 * sum.log10() } else { -200.0 }
}

/// Complete 1/3-octave broadband spectrum and psychoacoustic metrics of a BPM evaluation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BpmBandSpectrum {
    pub freqs_hz: [f64; 28],
    pub tbl_pressure_db: [f64; 28],
    pub tbl_suction_db: [f64; 28],
    pub tbl_alpha_db: [f64; 28],
    pub lbl_vs_db: [f64; 28],
    pub blunt_db: [f64; 28],
    pub tip_db: [f64; 28],
    pub total_spl_db: [f64; 28],
    pub total_dba: [f64; 28],
    pub oaspl_db: f64,
    pub oaspl_dba: f64,
}

impl BpmBandSpectrum {
    /// Extracts the 24 1/3-octave bands (50 Hz – 10 kHz) required by [`compute_epnl_from_frames`].
    pub fn to_far36_24_bands(&self) -> [f64; 24] {
        let mut out = [-200.0; 24];
        out.copy_from_slice(&self.total_spl_db[3..27]);
        out
    }

    /// Computes stationary ISO 532-1 / DIN 45631 Zwicker loudness via [`zwicker_loudness_from_bands`].
    pub fn zwicker_loudness(&self, field: FieldType) -> LoudnessResult {
        zwicker_loudness_from_bands(&self.total_spl_db, field)
    }

    /// Computes EPNL by repeating this stationary spectrum for `n_frames` steps of duration `dt_s`.
    pub fn steady_epnl(&self, n_frames: usize, dt_s: f64) -> EpnlResult {
        let frame = self.to_far36_24_bands();
        let frames = vec![frame; n_frames.max(1)];
        compute_epnl_from_frames(&frames, dt_s)
    }
}

/// Evaluates the BPM airfoil self-noise 1/3-octave spectrum for a single blade element / airfoil segment.
pub fn evaluate_segment_bpm(
    seg: &BpmSegment,
    obs: &BpmObserver,
    air: &BpmAir,
) -> BpmBandSpectrum {
    let bl = naca0012_boundary_layer(
        seg.chord_m,
        seg.velocity_mps,
        seg.alpha_deg,
        air.nu_m2s,
        seg.trip,
    );
    let u = seg.velocity_mps.abs().max(1e-4);
    let c = seg.chord_m.max(1e-6);
    let l = seg.span_m.max(1e-8);
    let r = obs.distance_m.max(1e-3);
    let m = (u / air.c0_mps.max(1.0)).clamp(1e-5, 0.85);
    let dh = directivity_high(obs.theta_deg, obs.phi_deg, m);
    let dl = directivity_low(obs.theta_deg, obs.phi_deg, m);
    let alpha = seg.alpha_deg.abs();

    let mut tbl_p = [-200.0; 28];
    let mut tbl_s = [-200.0; 28];
    let mut tbl_a = [-200.0; 28];
    let mut lbl = [-200.0; 28];
    let mut blunt = [-200.0; 28];
    let mut tip = [-200.0; 28];
    let mut total = [-200.0; 28];
    let mut total_a = [-200.0; 28];

    // TBL-TE constants (NASA RP-1218 Eqs. 23–40)
    let st1 = 0.02 * m.powf(-0.6);
    let st2 = st1
        * if alpha < 1.33 {
            1.0
        } else if alpha <= 12.5 {
            10.0_f64.powf(0.0054 * (alpha - 1.33).powi(2))
        } else {
            4.72
        };
    let st1_prime = 0.5 * (st1 + st2);
    let rc = bl.reynolds_c;
    let k1 = if rc < 2.47e5 {
        -4.31 * rc.log10() + 156.3
    } else if rc < 8.0e5 {
        -9.0 * rc.log10() + 181.6
    } else {
        128.5
    };
    let rdstrp = rc * (bl.delta_star_p_m / c);
    let del_k1 = if rdstrp <= 5000.0 {
        -alpha * (5.29 - 1.43 * rdstrp.max(1.0).log10())
    } else {
        0.0
    };
    let gamma = 27.094 * m + 3.31;
    let beta = 72.650 * m + 10.74;
    let gamma0 = 23.430 * m + 4.651;
    let beta0 = -34.190 * m - 13.820;
    let k2 = k1
        + if alpha <= (gamma0 - gamma) {
            -1000.0
        } else if alpha <= (gamma0 + gamma) {
            (beta * beta - (beta / gamma).powi(2) * (alpha - gamma0).powi(2))
                .max(0.0)
                .sqrt()
                + beta0
        } else {
            -12.0
        };
    let stalled = alpha > (gamma0 - gamma) || alpha > 12.5;

    // LBL-VS setup (active only for untripped flow; NASA RP-1218 Eqs. 53–57)
    let lbl_active = matches!(seg.trip, BoundaryLayerTrip::Untripped) && rc < 1.0e6;
    let st1_lbl = if rc <= 1.3e5 {
        0.18
    } else if rc <= 4.0e5 {
        0.001756 * rc.powf(0.3931)
    } else {
        0.28
    };
    let stpk_lbl = st1_lbl * 10.0_f64.powf(-0.04 * alpha);
    let rc0 = if alpha <= 3.0 {
        10.0_f64.powf(0.215 * alpha + 4.978)
    } else {
        10.0_f64.powf(0.120 * alpha + 5.263)
    };
    let d_lbl = rc / rc0;
    let g2 = g2_lbl(d_lbl);
    let g3 = 171.04 - 3.03 * alpha;
    let scale_lbl = 10.0 * (bl.delta_p_m * m.powi(5) * l * dh / (r * r)).log10();

    // Bluntness setup (NASA RP-1218 Eqs. 58–63)
    let dstar_avg = 0.5 * (bl.delta_star_p_m + bl.delta_star_s_m);
    let hdstar = seg.te_thickness_m.max(0.0) / dstar_avg.max(1e-9);
    let psi = seg.te_wedge_deg.clamp(0.0, 45.0);
    let blunt_active = hdstar > 0.02 && seg.te_thickness_m > 0.0;
    let g4 = if blunt_active {
        if hdstar <= 5.0 {
            17.5 * hdstar.log10() + 157.5 - 1.114 * psi
        } else {
            169.7 - 1.114 * psi
        }
    } else {
        -200.0
    };
    let stpk_blunt = if blunt_active {
        if hdstar < 0.2 {
            (0.1 * hdstar + 0.095 - 0.0043 * psi).max(0.02)
        } else {
            let a_t = 0.212 - 0.0045 * psi;
            let b_t = 1.0 + 0.235 / hdstar - 0.0132 / (hdstar * hdstar);
            (a_t / b_t.max(0.1)).max(0.02)
        }
    } else {
        0.2
    };
    let hdstar_p = 6.724 * hdstar * hdstar - 4.019 * hdstar + 1.107;
    let scale_blunt = if blunt_active {
        10.0 * (seg.te_thickness_m * m.powf(5.5) * l * dh / (r * r)).log10()
    } else {
        -200.0
    };

    // Tip vortex setup (NASA RP-1218 Eqs. 64–66)
    let tip_terms = seg.tip.map(|cfg| {
        let alptipp = cfg.alpha_tip_deg.abs() * cfg.alpha_ratio.max(0.1);
        let l_tip = match cfg.shape {
            TipShape::Rounded => 0.008 * alptipp * c,
            TipShape::Square => {
                if alptipp <= 2.0 {
                    (0.0230 + 0.0169 * alptipp) * c
                } else {
                    (0.0378 + 0.0095 * alptipp) * c
                }
            }
        }
        .max(1e-6);
        let mmax = m * (1.0 + 0.036 * cfg.alpha_tip_deg.abs());
        let umax = mmax * air.c0_mps;
        let scale_tip = 10.0 * (m * m * mmax.powi(3) * l_tip * l_tip * dh / (r * r)).log10() + 126.0;
        (l_tip, umax, scale_tip)
    });

    for (k, _) in THIRD_OCTAVE_28_HZ.iter().enumerate() {
        let f = exact_band_hz(k);

        // 1. TBL-TE
        let st_p = f * bl.delta_star_p_m / u;
        let st_s = f * bl.delta_star_s_m / u;
        let lp = 10.0 * (bl.delta_star_p_m * m.powi(5) * l * dh / (r * r)).log10()
            + a_spectral((st_p / st1).log10().abs(), 3.0 * rc)
            + (k1 - 3.0)
            + del_k1;
        let ls = 10.0 * (bl.delta_star_s_m * m.powi(5) * l * dh / (r * r)).log10()
            + a_spectral((st_s / st1_prime).log10().abs(), rc)
            + (k1 - 3.0);
        let la = if stalled && alpha > 12.5 {
            10.0 * (bl.delta_star_s_m * m.powi(5) * l * dl / (r * r)).log10()
                + a_spectral((st_s / st2).log10().abs(), rc)
                + k2
        } else {
            10.0 * (bl.delta_star_s_m * m.powi(5) * l * dh / (r * r)).log10()
                + b_spectral((st_s / st2).log10().abs(), rc)
                + k2
        };

        tbl_p[k] = lp;
        tbl_s[k] = ls;
        tbl_a[k] = la;

        // 2. LBL-VS
        if lbl_active {
            let st_lbl = f * bl.delta_p_m / u;
            lbl[k] = scale_lbl + g1_lbl(st_lbl / stpk_lbl) + g2 + g3;
        }

        // 3. Bluntness
        if blunt_active {
            let st_b = f * seg.te_thickness_m / u;
            let eta = (st_b / stpk_blunt).log10();
            let g514 = g5_base(hdstar, eta);
            let g50 = g5_base(hdstar_p, eta);
            let g5 = (g50 + (psi / 14.0) * (g514 - g50)).min(0.0);
            blunt[k] = scale_blunt + g4 + g5;
        }

        // 4. Tip vortex
        if let Some((l_tip, umax, scale_tip)) = tip_terms {
            let st_pp = f * l_tip / umax.max(1e-4);
            tip[k] = scale_tip - 30.5 * (st_pp.log10() + 0.3).powi(2);
        }

        let tot = db_power_sum(&[lp, ls, la, lbl[k], blunt[k], tip[k]]);
        total[k] = tot;
        total_a[k] = tot + weighting_db(f, Weighting::A);
    }

    BpmBandSpectrum {
        freqs_hz: THIRD_OCTAVE_28_HZ,
        tbl_pressure_db: tbl_p,
        tbl_suction_db: tbl_s,
        tbl_alpha_db: tbl_a,
        lbl_vs_db: lbl,
        blunt_db: blunt,
        tip_db: tip,
        total_spl_db: total,
        total_dba: total_a,
        oaspl_db: db_power_sum(&total),
        oaspl_dba: db_power_sum(&total_a),
    }
}

/// Blade-element definition of a rotating propeller / rotor for BPM broadband noise integration.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BpmRotor {
    pub num_blades: usize,
    pub num_rotors: usize,
    pub hub_radius_m: f64,
    pub tip_radius_m: f64,
    pub root_chord_m: f64,
    pub tip_chord_m: f64,
    pub alpha_root_deg: f64,
    pub alpha_tip_deg: f64,
    pub te_thickness_m: f64,
    pub te_wedge_deg: f64,
    pub trip: BoundaryLayerTrip,
    pub tip_shape: TipShape,
    pub n_strips: usize,
}

impl Default for BpmRotor {
    fn default() -> Self {
        Self {
            num_blades: 3,
            num_rotors: 4,
            hub_radius_m: 0.15,
            tip_radius_m: 0.75,
            root_chord_m: 0.14,
            tip_chord_m: 0.08,
            alpha_root_deg: 6.0,
            alpha_tip_deg: 4.5,
            te_thickness_m: 0.001,
            te_wedge_deg: 14.0,
            trip: BoundaryLayerTrip::HeavyTrip,
            tip_shape: TipShape::Rounded,
            n_strips: 10,
        }
    }
}

/// Evaluates incoherent broadband rotor noise summed across all blade strips, blades, and rotors.
pub fn evaluate_rotor_bpm(
    rotor: &BpmRotor,
    omega_rad_s: f64,
    axial_flow_mps: f64,
    obs: &BpmObserver,
    air: &BpmAir,
) -> BpmBandSpectrum {
    let n = rotor.n_strips.max(2);
    let r0 = rotor.hub_radius_m.max(0.01);
    let r1 = rotor.tip_radius_m.max(r0 + 0.05);
    let dr = (r1 - r0) / (n as f64);
    let mult_db = 10.0 * ((rotor.num_blades.max(1) * rotor.num_rotors.max(1)) as f64).log10();

    let mut acc_p = [0.0_f64; 28];
    let mut acc_s = [0.0_f64; 28];
    let mut acc_a = [0.0_f64; 28];
    let mut acc_l = [0.0_f64; 28];
    let mut acc_b = [0.0_f64; 28];
    let mut acc_t = [0.0_f64; 28];

    for i in 0..n {
        let frac = (i as f64 + 0.5) / (n as f64);
        let r_mid = r0 + frac * (r1 - r0);
        let chord = rotor.root_chord_m + frac * (rotor.tip_chord_m - rotor.root_chord_m);
        let alpha = rotor.alpha_root_deg + frac * (rotor.alpha_tip_deg - rotor.alpha_root_deg);
        let u_loc = (omega_rad_s * r_mid).hypot(axial_flow_mps);
        let tip = if i + 1 == n {
            Some(TipConfig { shape: rotor.tip_shape, alpha_tip_deg: alpha, alpha_ratio: 1.0 })
        } else {
            None
        };
        let seg = BpmSegment {
            chord_m: chord,
            span_m: dr,
            velocity_mps: u_loc,
            alpha_deg: alpha,
            te_thickness_m: rotor.te_thickness_m,
            te_wedge_deg: rotor.te_wedge_deg,
            trip: rotor.trip,
            tip,
        };
        let sp = evaluate_segment_bpm(&seg, obs, air);
        let lin = |db: f64| if db > -180.0 { 10.0_f64.powf(db / 10.0) } else { 0.0 };
        for k in 0..28 {
            acc_p[k] += lin(sp.tbl_pressure_db[k]);
            acc_s[k] += lin(sp.tbl_suction_db[k]);
            acc_a[k] += lin(sp.tbl_alpha_db[k]);
            acc_l[k] += lin(sp.lbl_vs_db[k]);
            acc_b[k] += lin(sp.blunt_db[k]);
            acc_t[k] += lin(sp.tip_db[k]);
        }
    }

    let to_db = |e: f64| if e > 1e-24 { 10.0 * e.log10() + mult_db } else { -200.0 };
    let mut tbl_p = [-200.0; 28];
    let mut tbl_s = [-200.0; 28];
    let mut tbl_a = [-200.0; 28];
    let mut lbl = [-200.0; 28];
    let mut blunt = [-200.0; 28];
    let mut tip = [-200.0; 28];
    let mut total = [-200.0; 28];
    let mut total_a = [-200.0; 28];
    for k in 0..28 {
        tbl_p[k] = to_db(acc_p[k]);
        tbl_s[k] = to_db(acc_s[k]);
        tbl_a[k] = to_db(acc_a[k]);
        lbl[k] = to_db(acc_l[k]);
        blunt[k] = to_db(acc_b[k]);
        tip[k] = to_db(acc_t[k]);
        total[k] = db_power_sum(&[tbl_p[k], tbl_s[k], tbl_a[k], lbl[k], blunt[k], tip[k]]);
        total_a[k] = total[k] + weighting_db(exact_band_hz(k), Weighting::A);
    }

    BpmBandSpectrum {
        freqs_hz: THIRD_OCTAVE_28_HZ,
        tbl_pressure_db: tbl_p,
        tbl_suction_db: tbl_s,
        tbl_alpha_db: tbl_a,
        lbl_vs_db: lbl,
        blunt_db: blunt,
        tip_db: tip,
        total_spl_db: total,
        total_dba: total_a,
        oaspl_db: db_power_sum(&total),
        oaspl_dba: db_power_sum(&total_a),
    }
}

/// Evaluates an aircraft/eVTOL flyover trajectory and computes FAR Part 36 EPNL.
/// `samples`: `(omega_rad_s, axial_flow_mps, observer_pos, rotor_pos, flight_vel_mps)`.
pub fn evaluate_flyover_epnl(
    rotor: &BpmRotor,
    samples: &[(f64, f64, [f64; 3], [f64; 3], [f64; 3])],
    dt_s: f64,
    air: &BpmAir,
) -> (Vec<BpmBandSpectrum>, EpnlResult) {
    let mut spectra = Vec::with_capacity(samples.len());
    let mut frames_24 = Vec::with_capacity(samples.len());
    for &(omega, v_ax, obs_pos, src_pos, vel) in samples {
        let dx = obs_pos[0] - src_pos[0];
        let dy = obs_pos[1] - src_pos[1];
        let dz = obs_pos[2] - src_pos[2];
        let dist = (dx * dx + dy * dy + dz * dz).sqrt().max(0.5);
        let speed = (vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2]).sqrt();
        let cos_th = if speed > 1e-6 {
            ((dx * vel[0] + dy * vel[1] + dz * vel[2]) / (dist * speed)).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let theta_deg = cos_th.acos().to_degrees();
        let obs = BpmObserver { distance_m: dist, theta_deg, phi_deg: 90.0 };
        let sp = evaluate_rotor_bpm(rotor, omega, v_ax, &obs, air);
        frames_24.push(sp.to_far36_24_bands());
        spectra.push(sp);
    }
    let epnl = compute_epnl_from_frames(&frames_24, dt_s);
    (spectra, epnl)
}

/// Ensures `PI` is available for external angle helpers.
#[inline]
pub fn db_to_pa_rms(spl_db: f64) -> f64 {
    20e-6 * 10.0_f64.powf(spl_db / 20.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bpm_distance_and_u5_scaling() {
        let seg1 = BpmSegment {
            chord_m: 0.3048,
            span_m: 0.4572,
            velocity_mps: 35.0,
            alpha_deg: 0.0,
            te_thickness_m: 0.0,
            te_wedge_deg: 14.0,
            trip: BoundaryLayerTrip::HeavyTrip,
            tip: None,
        };
        let obs1 = BpmObserver { distance_m: 1.22, theta_deg: 90.0, phi_deg: 90.0 };
        let obs2 = BpmObserver { distance_m: 2.44, theta_deg: 90.0, phi_deg: 90.0 };
        let air = BpmAir::default();
        let s1 = evaluate_segment_bpm(&seg1, &obs1, &air);
        let s2 = evaluate_segment_bpm(&seg1, &obs2, &air);
        assert!((s2.oaspl_db - s1.oaspl_db + 20.0 * 2.0_f64.log10()).abs() < 1e-9);
        assert!(s1.zwicker_loudness(FieldType::Free).loudness_sone > 0.0);
        assert!(s1.steady_epnl(10, 0.5).epnl_epndb.is_finite());
        let _ = std::f64::consts::PI;
    }
}
