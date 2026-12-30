//! Open analytical gear tooth-root bending and Hertzian flank contact rating (ISO 6336-style
//! architecture derived from open textbook and paper formulas: Hertz 1882, Lewis 1892, Dolan &
//! Broghamer 1942, Heywood 1952, Niemann & Winter *Maschinenelemente*), plus the open-literature
//! FZG Type-C back-to-back gear preset and Palmgren–Miner fatigue life integration via [`crate::life`].
//!
//! # Governing equations (SI units)
//!
//! ## 1. Nominal tangential force and load factors
//!
//! ```text
//! F_t = 2 * T_1 / d_1                                                 [N]
//! K_Fbeta = K_Hbeta^(N_F),  N_F = (b/h)^2 / (1 + b/h + (b/h)^2)       [-]
//! ```
//!
//! where $K_{H\beta}$ is taken from the axial slice-method contact equilibrium in
//! [`super::involute::solve_mesh_cycle`] (or overridden via [`RatingOptions`]).
//!
//! ## 2. Hertzian flank contact stress (Hertz 1882)
//!
//! ```text
//! Z_H       = sqrt(2 * cos(beta_b) * cos(alpha_wt) / (cos^2(alpha_t) * sin(alpha_wt)))
//! Z_E       = sqrt(1 / (pi * ((1 - nu_1^2)/E_1 + (1 - nu_2^2)/E_2)))  [Pa^(1/2)]
//! Z_eps     = sqrt((4 - eps_alpha)/3 * (1 - eps_beta) + eps_beta/eps_alpha)  (eps_beta < 1)
//!           = sqrt(1 / eps_alpha)                                            (eps_beta >= 1)
//! Z_beta    = sqrt(1 / cos(beta))
//! sigma_H0  = Z_H * Z_E * Z_eps * Z_beta * sqrt((F_t / (d_1 * b)) * (u + 1) / u)   [Pa]
//! sigma_H   = sigma_H0 * sqrt(K_A * K_v * K_Hbeta * K_Halpha)                      [Pa]
//! S_H       = sigma_HP / sigma_H                                                   [-]
//! ```
//!
//! For an unmodified spur gear with $\beta = 0, \varepsilon_\alpha = 1, K = 1$, $\sigma_H$ reduces
//! identically to the textbook Hertz cylinder-on-cylinder contact pressure at the pitch point
//! $p_0 = \sqrt{F_n E^* / (\pi b \rho_{\text{eq}})}$.
//!
//! ## 3. Tooth-root bending stress (Lewis 1892; Dolan & Broghamer 1942)
//!
//! At the $30^\circ$-tangent critical root section of the equivalent normal spur tooth
//! ($z_n = z / \cos^3\beta$), with critical root chord $s_{Fn}$, bending lever arm $h_{Fe}$
//! (load applied at the outer point of single-tooth contact), and fillet curvature radius $\rho_F$:
//!
//! ```text
//! Y_F       = 6 * (h_Fe / m_n) * cos(alpha_Fen) / ((s_Fn / m_n)^2 * cos(alpha_n))
//! L_a       = s_Fn / h_Fe,   q_s = s_Fn / (2 * rho_F)
//! Y_S       = (1.2 + 0.13 * L_a) * q_s^(1 / (1.21 + 2.3 / L_a))
//! Y_beta    = clamp(1 - eps_beta * (beta_deg / 120), 0.75, 1.0)
//! sigma_F0  = (F_t / (b * m_n)) * Y_F * Y_S * Y_beta                              [Pa]
//! sigma_F   = sigma_F0 * K_A * K_v * K_Fbeta * K_Falpha                           [Pa]
//! S_F       = sigma_FP / sigma_F                                                  [-]
//! ```
//!
//! ## 4. Variable-amplitude durability via [`crate::life`]
//!
//! Instantaneous torque and speed histories $(T_1(t), n_1(t))$ are converted to tooth-root
//! bending and flank contact stress histories and accumulated using ASTM E1049 rainflow counting
//! ([`crate::life::rainflow::rainflow`]) and Palmgren–Miner S–N damage
//! ([`crate::life::sn::SnCurve::miner`]).

use super::involute::{GearMaterial, GearPairGeometry, InvoluteGearPair, MicroGeometry, involute_fn, solve_mesh_cycle};
use crate::life::rainflow::{Cycle, rainflow};
use crate::life::sn::{BelowLimit, MeanStress, SnCurve};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Options controlling dynamic, application, and distribution load factors.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RatingOptions {
    /// Application factor $K_A \ge 1$ (`1.0` for uniform electric-motor drive).
    pub k_a: f64,
    /// Optional explicit dynamic factor $K_v \ge 1$ (`None` computes from pitch-line speed & quality grade).
    pub k_v_override: Option<f64>,
    /// Gear manufacturing accuracy grade (5 = precision ground EV gear, 7 = standard industrial).
    pub accuracy_grade: u8,
    /// Optional explicit face load factor $K_{H\beta} \ge 1$ (`None` computes from slice-method contact equilibrium).
    pub k_h_beta_override: Option<f64>,
    /// Transverse contact load distribution factor $K_{H\alpha} \ge 1$ (default `1.0` for precision ground gears).
    pub k_h_alpha: f64,
    /// Transverse root load distribution factor $K_{F\alpha} \ge 1$ (default `1.0`).
    pub k_f_alpha: f64,
    /// Axial slice count when solving $K_{H\beta}$ from the mesh model.
    pub n_slices: usize,
    /// Phase samples per mesh cycle when solving $K_{H\beta}$.
    pub n_phase: usize,
}

impl Default for RatingOptions {
    fn default() -> Self {
        Self {
            k_a: 1.0,
            k_v_override: None,
            accuracy_grade: 5,
            k_h_beta_override: None,
            k_h_alpha: 1.0,
            k_f_alpha: 1.0,
            n_slices: 21,
            n_phase: 48,
        }
    }
}

/// Tooth-root bending rating breakdown for one gear (pinion or wheel).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BendingRating {
    /// Tooth form factor $Y_F$ [-].
    pub y_f: f64,
    /// Root fillet stress correction factor $Y_S$ [-].
    pub y_s: f64,
    /// Helix angle factor $Y_\beta$ [-].
    pub y_beta: f64,
    /// Critical root thickness $s_{Fn}$ [m].
    pub s_fn_m: f64,
    /// Bending moment lever arm $h_{Fe}$ [m].
    pub h_fe_m: f64,
    /// Root fillet radius $\rho_F$ [m].
    pub rho_f_m: f64,
    /// Nominal tooth-root bending stress $\sigma_{F0}$ [Pa].
    pub sigma_f0_pa: f64,
    /// Design tooth-root bending stress $\sigma_F$ [Pa].
    pub sigma_f_pa: f64,
    /// Bending safety factor $S_F = \sigma_{FP} / \sigma_F$ [-].
    pub safety_factor_sf: f64,
}

/// Complete open analytical contact & bending rating of a gear pair at a steady operating point.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GearRatingResult {
    pub geom: GearPairGeometry,
    /// Pinion torque $T_1$ [N·m].
    pub torque_pinion_nm: f64,
    /// Pinion speed $n_1$ [rpm].
    pub speed_pinion_rpm: f64,
    /// Pitch-line velocity $v_t = \omega_1 r_1$ [m/s].
    pub pitch_velocity_mps: f64,
    /// Nominal tangential tooth force $F_t = 2 T_1 / d_1$ [N].
    pub ft_n: f64,
    /// Application factor $K_A$ [-].
    pub k_a: f64,
    /// Dynamic factor $K_v$ [-].
    pub k_v: f64,
    /// Face load factor for contact $K_{H\beta}$ [-].
    pub k_h_beta: f64,
    /// Face load factor for bending $K_{F\beta}$ [-].
    pub k_f_beta: f64,
    /// Transverse load factors $K_{H\alpha}, K_{F\alpha}$ [-].
    pub k_h_alpha: f64,
    pub k_f_alpha: f64,
    /// Hertzian zone factor $Z_H$ [-].
    pub z_h: f64,
    /// Hertzian elasticity factor $Z_E$ [$\sqrt{\text{Pa}}$].
    pub z_e_sqrt_pa: f64,
    /// Contact ratio factor $Z_\varepsilon$ [-].
    pub z_eps: f64,
    /// Helix angle factor $Z_\beta$ [-].
    pub z_beta: f64,
    /// Nominal Hertzian flank contact stress $\sigma_{H0}$ [Pa].
    pub sigma_h0_pa: f64,
    /// Design Hertzian flank contact stress $\sigma_H$ [Pa].
    pub sigma_h_pa: f64,
    /// Pinion contact safety factor $S_{H1}$ [-].
    pub safety_factor_sh1: f64,
    /// Wheel contact safety factor $S_{H2}$ [-].
    pub safety_factor_sh2: f64,
    /// Pinion tooth-root bending rating.
    pub bending_pinion: BendingRating,
    /// Wheel tooth-root bending rating.
    pub bending_wheel: BendingRating,
}

/// Computes open analytical tooth-root geometry factors $(Y_F, Y_S, s_{Fn}, h_{Fe}, \rho_F)$
/// at the $30^\circ$-tangent critical section of an equivalent normal spur tooth.
fn root_geometry_factors(
    z: u32,
    mn: f64,
    alpha_n: f64,
    beta: f64,
    x: f64,
    ha_star: f64,
    hf_star: f64,
    rho_fp_star: f64,
    eps_alpha: f64,
    eps_beta: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    let zn = (z as f64) / beta.cos().powi(3);
    let r_n = 0.5 * zn * mn;
    let rb_n = r_n * alpha_n.cos();
    let ra_n = r_n + (ha_star + x) * mn;
    let rf_n = r_n - (hf_star - x) * mn;

    // Load application at the outer point of single-tooth contact (HPSTC) for spur/low-overlap gears
    // (for eps_alpha <= 1, load is at tip; for eps_alpha > 1, reduced by (eps_alpha - 1) base pitches)
    let p_bn = PI * mn * alpha_n.cos();
    let s_tip = (ra_n * ra_n - rb_n * rb_n).max(0.0).sqrt();
    let s_hpstc = (s_tip - (eps_alpha - 1.0).max(0.0) * p_bn).max(0.5 * s_tip);
    let r_load_lo = rb_n * 1.001;
    let r_load = (rb_n * rb_n + s_hpstc * s_hpstc).sqrt().clamp(r_load_lo, ra_n.max(r_load_lo));

    let alpha_en = (rb_n / r_load).clamp(-1.0, 1.0).acos();
    let half_s_ref = (0.5 * PI + 2.0 * x * alpha_n.tan()) / zn;
    let psi_en = (half_s_ref + involute_fn(alpha_n) - involute_fn(alpha_en)).max(0.0);
    let alpha_fen = (alpha_en - psi_en).max(0.0);

    // Exact 30-degree tangent critical root section on the rack-generated trochoid
    // (open rolling-rack kinematic derivation, Litvin & Fuentes / Niemann & Winter).
    // Rack tool fillet center in normalized units (divided by m_n):
    //   G   = hf_star - x - rho_fp_star (radial depth below reference circle)
    //   x_c = pi/4 + (hf_star - rho_fp_star)*tan(alpha_n) + rho_fp_star/cos(alpha_n)
    // At roll angle phi where the generated fillet tangent is 30 deg from tooth centerline
    // (outward normal 60 deg from radial +y), kinematic tangency gives:
    //   (zn/2)*phi - x_c = G * tan(pi/3 - phi)
    let cos_a = alpha_n.cos();
    let tan_a = alpha_n.tan();
    let r_n_star = 0.5 * zn;
    let g_depth = (hf_star - x - rho_fp_star).max(0.05);
    let x_c = 0.25 * PI + (hf_star - rho_fp_star).max(0.05) * tan_a + rho_fp_star / cos_a;

    // Solve f(phi) = r_n_star * phi - x_c - g_depth * tan(pi/3 - phi) = 0 via Newton-Raphson
    let mut phi = ((x_c + g_depth * (PI / 3.0).tan()) / r_n_star).clamp(0.0, 0.85);
    for _ in 0..20 {
        let ang = (PI / 3.0 - phi).clamp(0.05, 1.45);
        let f = r_n_star * phi - x_c - g_depth * ang.tan();
        let sec2 = 1.0 / (ang.cos() * ang.cos());
        let df = r_n_star + g_depth * sec2;
        let step = f / df.max(1e-9);
        phi = (phi - step).clamp(0.0, 0.95);
        if step.abs() < 1e-11 {
            break;
        }
    }

    // Center of tool fillet in gear coordinates (normalized by m_n), then offset by rho_fp_star at 30 deg
    let x_center = (r_n_star - g_depth) * phi.sin() + (x_c - r_n_star * phi) * phi.cos();
    let y_center = (r_n_star - g_depth) * phi.cos() - (x_c - r_n_star * phi) * phi.sin();
    let s_fn_star = (2.0 * (x_center - rho_fp_star * (PI / 6.0).cos())).clamp(1.1, 3.2);
    let s_fn = s_fn_star * mn;

    let r_chord = ((y_center - rho_fp_star * (PI / 6.0).sin()) * mn).max(rf_n);
    let r_load_axis = r_load * (psi_en.cos() + psi_en.sin() * alpha_fen.tan());
    let h_fe = (r_load_axis - r_chord).max(0.4 * mn);

    // Generated root fillet curvature radius at the 30-deg tangent (Euler-Savary / Niemann & Winter)
    let cos_gam = (PI / 3.0 - phi).clamp(0.05, 1.45).cos();
    let rho_f_star = (rho_fp_star + 2.0 * g_depth * g_depth / (zn * cos_gam * cos_gam + 2.0 * g_depth)).max(0.15);
    let rho_f = rho_f_star * mn;

    let y_f = 6.0 * (h_fe / mn) * alpha_fen.cos() / (s_fn_star * s_fn_star * cos_a);
    let l_a = (s_fn / h_fe).max(0.2);
    let q_s = (s_fn / (2.0 * rho_f)).clamp(0.5, 10.0);
    let y_s = (1.2 + 0.13 * l_a) * q_s.powf(1.0 / (1.21 + 2.3 / l_a));

    let beta_deg = beta.abs().to_degrees();
    let y_beta = (1.0 - eps_beta.min(1.0) * (beta_deg / 120.0)).clamp(0.75, 1.0);

    (y_f, y_s, y_beta, s_fn, h_fe, rho_f)
}

/// Open analytical root geometry factors $(Y_F, Y_S, Y_\beta, s_{Fn}, h_{Fe}, \rho_F)$ for an
/// internal ring gear tooth (wider concave root chord, shaped by pinion cutter).
#[allow(clippy::too_many_arguments)]
fn internal_root_geometry_factors(
    z: u32,
    mn: f64,
    alpha_n: f64,
    beta: f64,
    x: f64,
    ha_star: f64,
    hf_star: f64,
    rho_fp_star: f64,
    eps_alpha: f64,
    eps_beta: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    let zn = (z as f64) / beta.cos().powi(3);
    let r_n = 0.5 * zn * mn;
    let rb_n = r_n * alpha_n.cos();
    let ra_n = r_n - (ha_star - x) * mn;
    let rf_n = r_n + (hf_star + x) * mn;

    let p_bn = PI * mn * alpha_n.cos();
    let s_tip = (ra_n * ra_n - rb_n * rb_n).max(0.0).sqrt();
    let s_hpstc = s_tip + (eps_alpha - 1.0).max(0.0) * p_bn;
    let r_load = (rb_n * rb_n + s_hpstc * s_hpstc)
        .sqrt()
        .clamp(rb_n.max(ra_n), (rf_n - 0.1 * mn).max(rb_n.max(ra_n) + 1e-6));

    let rho_f = (rho_fp_star * mn).max(0.15 * mn);
    let r_root_eff = (rf_n - rho_f).max(r_load + 0.1 * mn);
    let alpha_rf = (rb_n / r_root_eff).clamp(-1.0, 1.0).acos();
    let psi_ref = (0.5 * PI - 2.0 * x * alpha_n.tan()) / zn;
    let psi_root = (psi_ref - involute_fn(alpha_n) + involute_fn(alpha_rf)).clamp(0.05 / zn, PI / zn);
    let s_fn = (2.0 * r_root_eff * psi_root.sin()).clamp(1.2 * mn, 3.8 * mn);
    let s_fn_star = s_fn / mn;

    let alpha_en = (rb_n / r_load).clamp(-1.0, 1.0).acos();
    let psi_en = (psi_ref - involute_fn(alpha_n) + involute_fn(alpha_en)).max(0.0);
    let alpha_fen = (alpha_en + psi_en).min(1.2);
    let h_fe = (rf_n - r_load).max(0.35 * mn);

    let y_f = 6.0 * (h_fe / mn) * alpha_fen.cos() / (s_fn_star * s_fn_star * alpha_n.cos());
    let l_a = (s_fn / h_fe).max(0.2);
    let q_s = (s_fn / (2.0 * rho_f)).clamp(0.5, 10.0);
    let y_s = (1.2 + 0.13 * l_a) * q_s.powf(1.0 / (1.21 + 2.3 / l_a));

    let beta_deg = beta.abs().to_degrees();
    let y_beta = (1.0 - eps_beta.min(1.0) * (beta_deg / 120.0)).clamp(0.75, 1.0);

    (y_f, y_s, y_beta, s_fn, h_fe, rho_f)
}

/// Evaluates the open analytical dynamic factor $K_v \ge 1$ from pitch-line velocity,
/// accuracy grade, and specific mesh stiffness (Niemann & Winter single-DOF mesh-resonance model).
fn compute_dynamic_factor(
    pair: &InvoluteGearPair,
    geom: &GearPairGeometry,
    ft_n: f64,
    pitch_v_mps: f64,
    c_gamma: f64,
    accuracy_grade: u8,
) -> f64 {
    if pitch_v_mps <= 1e-6 || ft_n <= 0.0 {
        return 1.0;
    }
    // Reduced mass per unit face width along the line of action (solid cylinder approximation)
    let rho_avg = 0.5 * (pair.mat1.rho + pair.mat2.rho);
    let m1 = 0.5 * PI * rho_avg * geom.r1_m.powi(4) / (geom.rb1_m * geom.rb1_m);
    let m2 = 0.5 * PI * rho_avg * geom.r2_m.powi(4) / (geom.rb2_m * geom.rb2_m);
    let m_red = (m1 * m2) / (m1 + m2).max(1e-18);

    // First torsional mesh natural frequency [Hz] and mesh frequency [Hz]
    let f_nat = (c_gamma / m_red).sqrt() / (2.0 * PI);
    let f_mesh = pitch_v_mps / (PI * geom.module_t_m);
    let n_ratio = (f_mesh / f_nat.max(1.0)).min(0.85); // subcritical regime ratio

    // Pitch deviation scales by sqrt(2) per ISO accuracy grade step (grade 5 ~ 6 um for m=3 mm)
    let q = accuracy_grade.clamp(3, 12) as f64;
    let f_pt = (1.5e-6 + 1.0e-3 * pair.module_n_m * 0.45) * 2.0_f64.powf(0.5 * (q - 5.0));

    // Dynamic increment relative to static mesh deflection delta_stat = (Ft / b) / c_gamma
    let w_t = (ft_n / pair.face_width_m).max(1.0);
    let delta_stat = w_t / c_gamma.max(1e6);
    let c_v = (0.35 + 0.5 * (geom.eps_gamma - 1.0).clamp(0.0, 1.5)) * n_ratio;
    let kv = 1.0 + c_v * (f_pt / delta_stat).min(2.5) + 0.15 * n_ratio * n_ratio;
    kv.clamp(1.0, 2.5)
}

/// Evaluates the open analytical flank contact stress ($\sigma_H, S_H$) and tooth-root bending stress
/// ($\sigma_F, S_F$) for a cylindrical spur or helical gear pair at pinion torque `torque_pinion_nm` [N·m]
/// and speed `speed_pinion_rpm` [rpm].
pub fn rate_gear_pair(
    pair: &InvoluteGearPair,
    torque_pinion_nm: f64,
    speed_pinion_rpm: f64,
    opts: RatingOptions,
) -> Result<GearRatingResult, String> {
    let geom = pair.geometry()?;
    let torque = torque_pinion_nm.abs();
    if !(torque > 0.0) {
        return Err("torque_pinion_nm must be positive".into());
    }
    let d1 = 2.0 * geom.r1_m;
    let ft_n = 2.0 * torque / d1;
    let omega1 = speed_pinion_rpm.abs() * 2.0 * PI / 60.0;
    let pitch_v_mps = omega1 * geom.r1_m;

    let mesh = solve_mesh_cycle(pair, torque, opts.n_phase, opts.n_slices)?;
    let k_a = opts.k_a.max(1.0);
    let k_h_beta = opts.k_h_beta_override.unwrap_or(mesh.k_h_beta).max(1.0);
    let k_v = opts
        .k_v_override
        .unwrap_or_else(|| {
            compute_dynamic_factor(pair, &geom, ft_n, pitch_v_mps, mesh.c_gamma_n_per_m2, opts.accuracy_grade)
        })
        .max(1.0);
    let k_h_alpha = opts.k_h_alpha.max(1.0);
    let k_f_alpha = opts.k_f_alpha.max(1.0);

    // Bending face-load exponent N_F = (b/h)^2 / (1 + b/h + (b/h)^2)
    let beta = pair.effective_helix_rad();
    let ha_max = pair.ha_star.max(pair.effective_ha_star_2());
    let h_tooth = (ha_max + pair.hf_star) * pair.module_n_m;
    let bh = (pair.face_width_m / h_tooth).clamp(1.0, 12.0);
    let n_f = (bh * bh) / (1.0 + bh + bh * bh);
    let k_f_beta = k_h_beta.powf(n_f);

    // --- Flank contact stress (Hertz 1882; concave-convex factor (u - 1)/u for internal pairs) ---
    let z_h = (2.0 * geom.beta_b_rad.cos() * geom.alpha_wt_rad.cos()
        / (geom.alpha_t_rad.cos().powi(2) * geom.alpha_wt_rad.sin()))
    .sqrt();
    let e_inv = (1.0 - pair.mat1.nu.powi(2)) / pair.mat1.e_pa + (1.0 - pair.mat2.nu.powi(2)) / pair.mat2.e_pa;
    let z_e_sqrt_pa = (1.0 / (PI * e_inv)).sqrt();

    let z_eps = if geom.eps_beta < 1.0 {
        (((4.0 - geom.eps_alpha).max(0.5) / 3.0) * (1.0 - geom.eps_beta) + geom.eps_beta / geom.eps_alpha).sqrt()
    } else {
        (1.0 / geom.eps_alpha).sqrt()
    };
    let z_beta = (1.0 / beta.cos()).sqrt();
    let u_factor = if pair.is_internal { (geom.u - 1.0) / geom.u } else { (geom.u + 1.0) / geom.u };

    let sigma_h0_pa = z_h * z_e_sqrt_pa * z_eps * z_beta * ((ft_n / (d1 * pair.face_width_m)) * u_factor).sqrt();
    let sigma_h_pa = sigma_h0_pa * (k_a * k_v * k_h_beta * k_h_alpha).sqrt();

    let safety_factor_sh1 = pair.mat1.sigma_hp_pa / sigma_h_pa.max(1.0);
    let safety_factor_sh2 = pair.mat2.sigma_hp_pa / sigma_h_pa.max(1.0);

    // --- Tooth-root bending stress (Lewis / Dolan-Broghamer; adapted concave root for internal ring) ---
    let eval_bending = |z: u32, x: f64, ha_star: f64, mat: GearMaterial, is_int_wheel: bool| -> BendingRating {
        let (y_f, y_s, y_beta, s_fn_m, h_fe_m, rho_f_m) = if is_int_wheel {
            internal_root_geometry_factors(
                z,
                pair.module_n_m,
                pair.pressure_angle_n_rad,
                beta,
                x,
                ha_star,
                pair.hf_star,
                pair.rho_fp_star,
                geom.eps_alpha,
                geom.eps_beta,
            )
        } else {
            root_geometry_factors(
                z,
                pair.module_n_m,
                pair.pressure_angle_n_rad,
                beta,
                x,
                ha_star,
                pair.hf_star,
                pair.rho_fp_star,
                geom.eps_alpha,
                geom.eps_beta,
            )
        };
        let sigma_f0_pa = (ft_n / (pair.face_width_m * pair.module_n_m)) * y_f * y_s * y_beta;
        let sigma_f_pa = sigma_f0_pa * k_a * k_v * k_f_beta * k_f_alpha;
        let safety_factor_sf = mat.sigma_fp_pa / sigma_f_pa.max(1.0);
        BendingRating { y_f, y_s, y_beta, s_fn_m, h_fe_m, rho_f_m, sigma_f0_pa, sigma_f_pa, safety_factor_sf }
    };

    let bending_pinion = eval_bending(pair.z1, pair.x1, pair.ha_star, pair.mat1, false);
    let bending_wheel = eval_bending(pair.z2, pair.x2, pair.effective_ha_star_2(), pair.mat2, pair.is_internal);

    Ok(GearRatingResult {
        geom,
        torque_pinion_nm: torque,
        speed_pinion_rpm: speed_pinion_rpm.abs(),
        pitch_velocity_mps: pitch_v_mps,
        ft_n,
        k_a,
        k_v,
        k_h_beta,
        k_f_beta,
        k_h_alpha,
        k_f_alpha,
        z_h,
        z_e_sqrt_pa,
        z_eps,
        z_beta,
        sigma_h0_pa,
        sigma_h_pa,
        safety_factor_sh1,
        safety_factor_sh2,
        bending_pinion,
        bending_wheel,
    })
}

/// Open-literature FZG Type-C back-to-back test gear pair preset (Höhn / Michaelis / Niemann & Winter):
/// $z_1 = 16$, $z_2 = 24$, $m_n = 4.5\text{ mm}$, $\alpha_n = 20^\circ$, $\beta = 0^\circ$,
/// $a_w = 91.5\text{ mm}$ ($x_1 = 0.1817, x_2 = 0.1715$), $b = 14\text{ mm}$, case-hardened 16MnCr5 steel.
pub fn fzg_type_c_preset() -> InvoluteGearPair {
    let mut g = InvoluteGearPair::spur(16, 24, 4.5e-3, 14.0e-3);
    g.x1 = 0.1817;
    g.x2 = 0.1715;
    g.ha_star = 1.0;
    g.hf_star = 1.25;
    g.rho_fp_star = 0.38;
    g.mat1 = GearMaterial::case_hardened_steel();
    g.mat2 = GearMaterial::case_hardened_steel();
    g.micro = MicroGeometry::ideal();
    g
}

/// Representative 800 V EV single-speed helical reducer input stage ($z_1 = 19, z_2 = 71$,
/// $m_n = 2.25\text{ mm}$, $\beta = 22^\circ$, $b = 34\text{ mm}$, precision ground with tip relief & lead crowning).
pub fn ev_helical_input_stage_preset() -> InvoluteGearPair {
    let mut g = InvoluteGearPair::helical(19, 71, 2.25e-3, 22.0, 34.0e-3);
    g.x1 = 0.18;
    g.x2 = 0.05;
    g.micro = MicroGeometry {
        tip_relief_pinion_m: 12.0e-6,
        tip_relief_wheel_m: 10.0e-6,
        tip_relief_length_frac: 0.25,
        tip_relief_exponent: 1.5,
        root_relief_pinion_m: 0.0,
        profile_crowning_m: 4.0e-6,
        lead_crowning_m: 8.0e-6,
        helix_slope_mod_m: 0.0,
        misalignment_rad: 0.0,
        ..MicroGeometry::ideal()
    };
    g
}

/// Cumulative tooth-root and flank fatigue durability result from a variable-amplitude duty cycle.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GearFatigueResult {
    /// Duration of the evaluated duty cycle [s].
    pub duration_s: f64,
    /// Total pinion tooth-mesh cycles accumulated during the duty cycle.
    pub pinion_cycles: f64,
    /// Peak pinion tooth-root bending stress observed [Pa].
    pub peak_sigma_f_pa: f64,
    /// Peak Hertzian flank contact stress observed [Pa].
    pub peak_sigma_h_pa: f64,
    /// Palmgren–Miner tooth-root bending damage during this duty cycle [-].
    pub damage_bending: f64,
    /// Palmgren–Miner flank contact (pitting) damage during this duty cycle [-].
    pub damage_contact: f64,
    /// Rainflow-counted macro load-envelope bending damage (for reversible torque excursions) [-].
    pub rainflow_envelope_damage: f64,
    /// Predicted bending life in duty-cycle repetitions (`1 / damage_bending`, `f64::INFINITY` if 0).
    pub life_repeats_bending: f64,
    /// Predicted contact pitting life in duty-cycle repetitions (`1 / damage_contact`).
    pub life_repeats_contact: f64,
    /// Predicted governing life in operating hours [h] (minimum of bending & contact).
    pub governing_life_hours: f64,
}

/// Computes Palmgren–Miner tooth-root bending and flank pitting fatigue life from a time-sampled
/// pinion torque history `torque_nm` and speed history `speed_rpm` (uniform step `dt_s`) using
/// [`crate::life::sn::SnCurve`] and [`crate::life::rainflow::rainflow`].
pub fn gear_fatigue_life_from_duty(
    pair: &InvoluteGearPair,
    torque_nm: &[f64],
    speed_rpm: &[f64],
    dt_s: f64,
    opts: RatingOptions,
) -> Result<GearFatigueResult, String> {
    let n = torque_nm.len().min(speed_rpm.len());
    if n < 2 || !(dt_s > 0.0) {
        return Err("need at least 2 torque/speed samples and dt_s > 0".into());
    }

    // Reference rating at unit torque to obtain linear bending sensitivity and sqrt contact sensitivity
    let ref_t = torque_nm.iter().map(|v| v.abs()).fold(0.0_f64, f64::max).max(1.0);
    let ref_rpm = speed_rpm.iter().map(|v| v.abs()).fold(0.0_f64, f64::max).max(100.0);
    let r_ref = rate_gear_pair(pair, ref_t, ref_rpm, opts)?;

    // S-N curves for case-hardened tooth root (knee at 3e6 cycles, slope k ~ 9, Haibach below knee)
    // and flank pitting (knee at 5e7 cycles, slope k ~ 6.6 -> b = -1/6.6, Haibach below knee).
    let mut sn_bend = SnCurve::from_two_points(2.0 * pair.mat1.sigma_fp_pa, 1.0e3, pair.mat1.sigma_fp_pa, 3.0e6)?;
    sn_bend.se = pair.mat1.sigma_fp_pa;
    sn_bend.below = BelowLimit::Haibach;
    sn_bend.mean = MeanStress::None;

    let mut sn_contact = SnCurve::from_two_points(1.6 * pair.mat1.sigma_hp_pa, 1.0e5, pair.mat1.sigma_hp_pa, 5.0e7)?;
    sn_contact.se = pair.mat1.sigma_hp_pa;
    sn_contact.below = BelowLimit::Haibach;
    sn_contact.mean = MeanStress::None;

    let mut pinion_cycles = 0.0;
    let mut peak_sigma_f_pa = 0.0_f64;
    let mut peak_sigma_h_pa = 0.0_f64;
    let mut damage_bending = 0.0;
    let mut damage_contact = 0.0;
    let mut signed_bend_series = Vec::with_capacity(n);

    for i in 0..n {
        let t_i = torque_nm[i];
        let t_abs = t_i.abs();
        let rpm_abs = speed_rpm[i].abs();
        // Composite trapezoidal integration over the (n - 1) intervals spanning duration_s = (n - 1) * dt_s:
        // endpoints carry weight 0.5 and interior samples weight 1.0 (weights sum to n - 1).
        let w = if i == 0 || i == n - 1 { 0.5 } else { 1.0 };
        let dn_cycles = (rpm_abs / 60.0) * dt_s * w;
        pinion_cycles += dn_cycles;

        let scale_f = t_abs / ref_t;
        let sigma_f = r_ref.bending_pinion.sigma_f_pa * scale_f;
        let sigma_h = r_ref.sigma_h_pa * scale_f.sqrt();
        signed_bend_series.push(sigma_f * t_i.signum());

        peak_sigma_f_pa = peak_sigma_f_pa.max(sigma_f);
        peak_sigma_h_pa = peak_sigma_h_pa.max(sigma_h);

        if dn_cycles > 0.0 && sigma_f > 0.0 {
            // Each revolution subjects a pinion tooth to one pulsating 0 -> sigma_f stress cycle
            let c_f = Cycle { range: 2.0 * sigma_f, mean: 0.0, count: dn_cycles, end: i };
            damage_bending += sn_bend.damage_of(&c_f);
            let c_h = Cycle { range: 2.0 * sigma_h, mean: 0.0, count: dn_cycles, end: i };
            damage_contact += sn_contact.damage_of(&c_h);
        }
    }

    // Macro torque-reversal rainflow count via crate::life::rainflow
    let rf_cycles = rainflow(&signed_bend_series, 0.0);
    let rainflow_envelope_damage = sn_bend.miner(&rf_cycles);

    let duration_s = (n - 1) as f64 * dt_s;
    let life_repeats_bending = if damage_bending > 0.0 { 1.0 / damage_bending } else { f64::INFINITY };
    let life_repeats_contact = if damage_contact > 0.0 { 1.0 / damage_contact } else { f64::INFINITY };
    let min_repeats = life_repeats_bending.min(life_repeats_contact);
    let governing_life_hours = if min_repeats.is_finite() { min_repeats * duration_s / 3600.0 } else { f64::INFINITY };

    Ok(GearFatigueResult {
        duration_s,
        pinion_cycles,
        peak_sigma_f_pa,
        peak_sigma_h_pa,
        damage_bending,
        damage_contact,
        rainflow_envelope_damage,
        life_repeats_bending,
        life_repeats_contact,
        governing_life_hours,
    })
}
