//! 3D involute spur & helical gear geometry, micro-geometry modifications, Weber–Banaschek
//! tooth/foundation compliance, slice-method time-varying mesh stiffness $k_m(\theta)$, loaded
//! static transmission error (STE), peak-to-peak transmission error (PPTE), and face load
//! distribution factor $K_{H\beta}$.
//!
//! # Governing equations (SI units)
//!
//! ## 1. Involute macro-geometry (Litvin & Fuentes 2004; Townsend *Dudley's Gear Handbook*)
//!
//! Given normal module $m_n$ [m], helix angle $\beta$ [rad], normal pressure angle $\alpha_n$ [rad],
//! tooth counts $z_1, z_2$, profile shifts $x_1, x_2$, and face width $b$ [m]:
//!
//! ```text
//! m_t = m_n / cos(beta)
//! alpha_t = atan(tan(alpha_n) / cos(beta))
//! beta_b = atan(tan(beta) * cos(alpha_t))
//! r_i = 0.5 * z_i * m_t,   r_{b,i} = r_i * cos(alpha_t),   a_0 = r_1 + r_2
//! inv(alpha_wt) = inv(alpha_t) + 2 * (x_1 + x_2) / (z_1 + z_2) * tan(alpha_n)
//! a_w = a_0 * cos(alpha_t) / cos(alpha_wt),   r_{w,i} = a_w * z_i / (z_1 + z_2)
//! p_{bt} = pi * m_t * cos(alpha_t)
//! eps_alpha = (sqrt(r_{a1}^2 - r_{b1}^2) + sqrt(r_{a2}^2 - r_{b2}^2) - a_w * sin(alpha_wt)) / p_{bt}
//! eps_beta  = b * sin(beta) / (pi * m_n)
//! eps_gamma = eps_alpha + eps_beta
//! ```
//!
//! ## 2. Tooth, fillet foundation, and Hertzian contact compliance (Weber & Banaschek 1953;
//!    Sainsot, Velex & Duverger 2004)
//!
//! At contact position $s$ along the active line of action, each tooth is modeled as a plane-strain
//! variable-width Timoshenko cantilever beam (bending + shear + axial compression) mounted on an
//! elastic rim foundation, in series with local Hertzian line contact:
//!
//! ```text
//! 1 / c'(s) = delta_b1 + delta_f1 + delta_b2 + delta_f2 + delta_h   [m^2 / N]
//! delta_b   = ((1 - nu^2) / E) * cos^2(alpha_c)
//!             * integral_{y_f}^{y_c} [ 12*(y_c - y)^2 / t(y)^3 + (2.4*(1 + nu) + tan^2(alpha_c)) / t(y) ] dy
//! delta_h   = 4 * (1 - nu^2) / (pi * E_eff)
//! ```
//!
//! where $1/E_{\text{eff}} = \frac{1}{2}\big((1-\nu_1^2)/E_1 + (1-\nu_2^2)/E_2\big)$ and
//! $c'(s)$ [N/(m·m)] is the single-pair mesh stiffness per unit face width.
//!
//! ## 3. Axial slice contact equilibrium, STE, PPTE, and $K_{H\beta}$
//!
//! Discretizing the face width into $N_s$ axial slices of width $\Delta b = b / N_s$ at axial
//! coordinates $z_j \in [-b/2, b/2]$ with helical roll shift $\Delta \xi_j = z_j \tan\beta_b / p_{bt}$,
//! the unilateral contact equilibrium under normal load $F_n = T_1 / (r_{b1} \cos\beta_b)$ finds
//! the scalar static transmission error $\delta(\phi)$ [m] along the normal line of action:
//!
//! ```text
//! sum_{j, k} k_{j,k}(phi) * max(0, delta(phi) - e_{j,k}(phi)) = F_n
//! ```
//!
//! where $e_{j,k}(\phi) \ge 0$ [m] is the combined micro-geometry modification (tip/root relief,
//! profile crowning, lead crowning, helix slope modification) plus shaft misalignment gap.
//!
//! * Peak-to-peak transmission error: $\text{PPTE} = \max_\phi \delta(\phi) - \min_\phi \delta(\phi)$ [m].
//! * Effective time-varying mesh stiffness: $k_m(\phi) = F_n / \delta(\phi)$ (or tangent active
//!   stiffness $\sum_{\text{active}} k_{j,k}$).
//! * Face load distribution factor: $K_{H\beta} = \max_j w_j / (F_n / b)$, where
//!   $w_j = \frac{1}{\Delta b}\sum_k F_{j,k}$ is the local line load on slice $j$.

use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Involute function $\operatorname{inv}(\alpha) = \tan\alpha - \alpha$ [rad].
#[inline]
pub fn involute_fn(alpha_rad: f64) -> f64 {
    alpha_rad.tan() - alpha_rad
}

/// Inverse involute function $\alpha = \operatorname{inv}^{-1}(y)$ via Newton-Raphson ($y \ge 0$).
pub fn involute_inv(y: f64) -> f64 {
    if y <= 0.0 {
        return 0.0;
    }
    // Initial guess from asymptotic expansion inv(a) ~ a^3 / 3
    let mut a = (3.0 * y).cbrt().min(1.45);
    for _ in 0..30 {
        let t = a.tan();
        let f = t - a - y;
        let df = t * t;
        if df.abs() < 1e-18 {
            break;
        }
        let step = f / df;
        a = (a - step).clamp(0.0, 1.55);
        if step.abs() < 1e-13 {
            break;
        }
    }
    a
}

/// Elastic material parameters of a gear body.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GearMaterial {
    /// Young's modulus $E$ [Pa].
    pub e_pa: f64,
    /// Poisson's ratio $\nu$ [-].
    pub nu: f64,
    /// Material density $\rho$ [kg/m³].
    pub rho: f64,
    /// Allowable bending fatigue stress limit $\sigma_{FP}$ [Pa] (used by rating helpers).
    pub sigma_fp_pa: f64,
    /// Allowable flank contact stress limit $\sigma_{HP}$ [Pa] (used by rating helpers).
    pub sigma_hp_pa: f64,
}

impl Default for GearMaterial {
    /// Case-hardened alloy gear steel (16MnCr5 / 20MnCr5 class, typical textbook properties).
    fn default() -> Self {
        Self::case_hardened_steel()
    }
}

impl GearMaterial {
    /// Typical case-hardened gear steel (e.g., 16MnCr5 / 20MnCr5 class).
    pub fn case_hardened_steel() -> Self {
        Self {
            e_pa: 206.0e9,
            nu: 0.30,
            rho: 7850.0,
            sigma_fp_pa: 430.0e6,
            sigma_hp_pa: 1500.0e6,
        }
    }

    /// Through-hardened alloy gear steel (42CrMo4 class).
    pub fn through_hardened_steel() -> Self {
        Self {
            e_pa: 206.0e9,
            nu: 0.30,
            rho: 7850.0,
            sigma_fp_pa: 320.0e6,
            sigma_hp_pa: 1100.0e6,
        }
    }
}

/// Flank micro-geometry modifications and shaft misalignment (all clearances/reliefs in [m], angles in [rad]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MicroGeometry {
    /// Pinion tip relief amplitude $C_{a1}$ [m] (positive removes material near pinion tip, $\xi \to 1$).
    pub tip_relief_pinion_m: f64,
    /// Wheel tip relief amplitude $C_{a2}$ [m] (positive removes material near wheel tip / pinion root, $\xi \to 0$).
    pub tip_relief_wheel_m: f64,
    /// Normalized active-profile length fraction over which tip relief ramps in (e.g. `0.25` = outer 25% of roll).
    pub tip_relief_length_frac: f64,
    /// Parabolic relief exponent (`1.0` = linear ramp, `2.0` = parabolic ease-off; default `1.5` when 0).
    pub tip_relief_exponent: f64,
    /// Root relief amplitude on pinion $C_{f1}$ [m] (adds ease-off at mesh entry $\xi \to 0$).
    pub root_relief_pinion_m: f64,
    /// Symmetric profile crowning $C_\alpha$ [m] (parabolic $4 C_\alpha (\xi - 0.5)^2$ along line of action).
    pub profile_crowning_m: f64,
    /// Symmetric lead (barreling) crowning $C_\beta$ [m] (parabolic $4 C_\beta (\zeta - 0.5)^2$ across face width).
    pub lead_crowning_m: f64,
    /// Helix slope modification $C_{H\beta}$ [m] across full face width (compensates shaft misalignment).
    pub helix_slope_mod_m: f64,
    /// Effective mesh misalignment angle $\gamma_{\text{mis}}$ [rad] in the plane of action.
    pub misalignment_rad: f64,
}

impl MicroGeometry {
    /// Unmodified ideal involute flanks with zero misalignment.
    pub fn ideal() -> Self {
        Self::default()
    }

    /// Evaluates total flank separation (ease-off + misalignment gap) $e(\xi, \zeta)$ [m]
    /// at normalized active-profile position $\xi \in [0, 1]$ (0 = pinion SAP/wheel tip, 1 = pinion tip/wheel SAP)
    /// and normalized axial coordinate $\zeta \in [0, 1]$ across face width $b$ [m].
    pub fn gap_at(&self, xi: f64, zeta: f64, face_width_m: f64) -> f64 {
        let xi = xi.clamp(0.0, 1.0);
        let zeta = zeta.clamp(0.0, 1.0);
        let len = if self.tip_relief_length_frac > 1e-6 {
            self.tip_relief_length_frac.clamp(0.02, 0.5)
        } else {
            0.25
        };
        let exp = if self.tip_relief_exponent > 0.1 {
            self.tip_relief_exponent
        } else {
            1.5
        };

        // Pinion tip relief acts near xi -> 1 (end of mesh cycle for pinion)
        let e_tip1 = if xi > 1.0 - len && self.tip_relief_pinion_m > 0.0 {
            let u = (xi - (1.0 - len)) / len;
            self.tip_relief_pinion_m * u.powf(exp)
        } else {
            0.0
        };

        // Wheel tip relief + pinion root relief act near xi -> 0 (start of mesh cycle)
        let e_entry = if xi < len {
            let u = (len - xi) / len;
            (self.tip_relief_wheel_m.max(0.0) + self.root_relief_pinion_m.max(0.0)) * u.powf(exp)
        } else {
            0.0
        };

        // Symmetric parabolic profile crowning and lead crowning
        let dx = xi - 0.5;
        let dz = zeta - 0.5;
        let e_prof = 4.0 * self.profile_crowning_m.max(0.0) * dx * dx;
        let e_lead = 4.0 * self.lead_crowning_m.max(0.0) * dz * dz;

        // Net linear helix error = misalignment minus helix slope correction
        let f_net = face_width_m * self.misalignment_rad - self.helix_slope_mod_m;
        let e_mis = f_net * dz;

        e_tip1 + e_entry + e_prof + e_lead + e_mis
    }
}

/// Macro- and micro-geometric specification of an external cylindrical spur or helical gear pair.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InvoluteGearPair {
    /// Pinion tooth count $z_1$ (driving gear).
    pub z1: u32,
    /// Wheel tooth count $z_2$ (driven gear).
    pub z2: u32,
    /// Normal module $m_n$ [m].
    pub module_n_m: f64,
    /// Normal pressure angle $\alpha_n$ [rad] (typically 20° = 0.349066 rad).
    pub pressure_angle_n_rad: f64,
    /// Helix angle at reference cylinder $\beta$ [rad] (`0.0` for spur gears).
    pub helix_angle_rad: f64,
    /// Common working face width $b$ [m].
    pub face_width_m: f64,
    /// Profile shift coefficient of pinion $x_1$ [-].
    pub x1: f64,
    /// Profile shift coefficient of wheel $x_2$ [-].
    pub x2: f64,
    /// Addendum factor $h_a^*$ [-] (standard 1.0).
    pub ha_star: f64,
    /// Dedendum factor $h_f^*$ [-] (standard 1.25).
    pub hf_star: f64,
    /// Tool tip fillet radius factor $\rho_{fp}^*$ [-] (standard 0.38).
    pub rho_fp_star: f64,
    /// Pinion rim thickness ratio $s_R / h_t$ (use >= 1.5 for solid body).
    pub rim_ratio_1: f64,
    /// Wheel rim thickness ratio $s_R / h_t$ (use >= 1.5 for solid body).
    pub rim_ratio_2: f64,
    /// Pinion material.
    pub mat1: GearMaterial,
    /// Wheel material.
    pub mat2: GearMaterial,
    /// Flank micro-geometry and misalignment.
    pub micro: MicroGeometry,
}

impl InvoluteGearPair {
    /// Creates a standard external spur gear pair with default ISO-style proportions ($h_a^*=1.0, h_f^*=1.25$).
    pub fn spur(z1: u32, z2: u32, module_m: f64, face_width_m: f64) -> Self {
        Self {
            z1,
            z2,
            module_n_m: module_m,
            pressure_angle_n_rad: 20.0_f64.to_radians(),
            helix_angle_rad: 0.0,
            face_width_m,
            x1: 0.0,
            x2: 0.0,
            ha_star: 1.0,
            hf_star: 1.25,
            rho_fp_star: 0.38,
            rim_ratio_1: 2.5,
            rim_ratio_2: 2.5,
            mat1: GearMaterial::case_hardened_steel(),
            mat2: GearMaterial::case_hardened_steel(),
            micro: MicroGeometry::ideal(),
        }
    }

    /// Creates a standard external helical gear pair with helix angle `helix_deg` [deg].
    pub fn helical(z1: u32, z2: u32, module_n_m: f64, helix_deg: f64, face_width_m: f64) -> Self {
        let mut g = Self::spur(z1, z2, module_n_m, face_width_m);
        g.helix_angle_rad = helix_deg.to_radians();
        g
    }

    /// Validates geometry and computes derived kinematic and contact-ratio properties.
    pub fn geometry(&self) -> Result<GearPairGeometry, String> {
        if self.z1 < 6 || self.z2 < 6 {
            return Err("gear tooth counts z1 and z2 must be >= 6".into());
        }
        if !(self.module_n_m > 0.0 && self.face_width_m > 0.0) {
            return Err("module_n_m and face_width_m must be positive".into());
        }
        if !(self.pressure_angle_n_rad > 0.05 && self.pressure_angle_n_rad < 0.75) {
            return Err("pressure_angle_n_rad must lie in (0.05, 0.75) rad".into());
        }
        if self.helix_angle_rad.abs() > 0.85 {
            return Err("|helix_angle_rad| must be <= 0.85 rad (~48.7 deg)".into());
        }

        let mn = self.module_n_m;
        let cos_b = self.helix_angle_rad.cos();
        let sin_b = self.helix_angle_rad.abs().sin();
        let mt = mn / cos_b;
        let alpha_t = (self.pressure_angle_n_rad.tan() / cos_b).atan();
        let beta_b = (self.helix_angle_rad.abs().tan() * alpha_t.cos()).atan();

        let z1 = self.z1 as f64;
        let z2 = self.z2 as f64;
        let r1 = 0.5 * z1 * mt;
        let r2 = 0.5 * z2 * mt;
        let rb1 = r1 * alpha_t.cos();
        let rb2 = r2 * alpha_t.cos();
        let a0 = r1 + r2;

        let inv_awt = involute_fn(alpha_t)
            + 2.0 * (self.x1 + self.x2) / (z1 + z2) * self.pressure_angle_n_rad.tan();
        if inv_awt < 0.0 {
            return Err("negative working involute angle (profile shift sum too negative)".into());
        }
        let alpha_wt = involute_inv(inv_awt);
        let aw = a0 * alpha_t.cos() / alpha_wt.cos();
        let rw1 = aw * z1 / (z1 + z2);
        let rw2 = aw * z2 / (z1 + z2);

        // Center-distance modification y and tip-shortening delta_y to preserve standard bottom clearance
        let y_mod = (aw - a0) / mn;
        let delta_y = (self.x1 + self.x2 - y_mod).max(0.0);

        let ra1 = r1 + (self.ha_star + self.x1 - delta_y) * mn;
        let ra2 = r2 + (self.ha_star + self.x2 - delta_y) * mn;
        let rf1 = r1 - (self.hf_star - self.x1) * mn;
        let rf2 = r2 - (self.hf_star - self.x2) * mn;

        let pbt = PI * mt * alpha_t.cos();
        let g1 = (ra1 * ra1 - rb1 * rb1).max(0.0).sqrt();
        let g2 = (ra2 * ra2 - rb2 * rb2).max(0.0).sqrt();
        let path_of_contact = g1 + g2 - aw * alpha_wt.sin();
        if path_of_contact <= 0.0 {
            return Err("gear pair has non-positive path of contact".into());
        }

        let eps_alpha = path_of_contact / pbt;
        let eps_beta = self.face_width_m * sin_b / (PI * mn);
        let eps_gamma = eps_alpha + eps_beta;

        Ok(GearPairGeometry {
            u: z2 / z1,
            module_t_m: mt,
            alpha_t_rad: alpha_t,
            alpha_wt_rad: alpha_wt,
            beta_b_rad: beta_b,
            r1_m: r1,
            r2_m: r2,
            rb1_m: rb1,
            rb2_m: rb2,
            rw1_m: rw1,
            rw2_m: rw2,
            ra1_m: ra1,
            ra2_m: ra2,
            rf1_m: rf1,
            rf2_m: rf2,
            a0_m: a0,
            aw_m: aw,
            pbt_m: pbt,
            path_of_contact_m: path_of_contact,
            eps_alpha,
            eps_beta,
            eps_gamma,
        })
    }
}

/// Derived kinematic & geometric quantities of an involute gear pair.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GearPairGeometry {
    /// Gear ratio $u = z_2 / z_1$ [-].
    pub u: f64,
    /// Transverse module $m_t$ [m].
    pub module_t_m: f64,
    /// Transverse reference pressure angle $\alpha_t$ [rad].
    pub alpha_t_rad: f64,
    /// Working transverse pressure angle $\alpha_{wt}$ [rad].
    pub alpha_wt_rad: f64,
    /// Base helix angle $\beta_b$ [rad].
    pub beta_b_rad: f64,
    /// Pinion reference pitch radius $r_1$ [m].
    pub r1_m: f64,
    /// Wheel reference pitch radius $r_2$ [m].
    pub r2_m: f64,
    /// Pinion base radius $r_{b1}$ [m].
    pub rb1_m: f64,
    /// Wheel base radius $r_{b2}$ [m].
    pub rb2_m: f64,
    /// Pinion working pitch radius $r_{w1}$ [m].
    pub rw1_m: f64,
    /// Wheel working pitch radius $r_{w2}$ [m].
    pub rw2_m: f64,
    /// Pinion tip radius $r_{a1}$ [m].
    pub ra1_m: f64,
    /// Wheel tip radius $r_{a2}$ [m].
    pub ra2_m: f64,
    /// Pinion root radius $r_{f1}$ [m].
    pub rf1_m: f64,
    /// Wheel root radius $r_{f2}$ [m].
    pub rf2_m: f64,
    /// Standard center distance $a_0$ [m].
    pub a0_m: f64,
    /// Working center distance $a_w$ [m].
    pub aw_m: f64,
    /// Transverse base pitch $p_{bt}$ [m].
    pub pbt_m: f64,
    /// Active path of contact length $g_\alpha$ [m].
    pub path_of_contact_m: f64,
    /// Transverse contact ratio $\varepsilon_\alpha$ [-].
    pub eps_alpha: f64,
    /// Overlap (axial) contact ratio $\varepsilon_\beta$ [-].
    pub eps_beta: f64,
    /// Total contact ratio $\varepsilon_\gamma = \varepsilon_\alpha + \varepsilon_\beta$ [-].
    pub eps_gamma: f64,
}

/// 3D structured involute flank mesh with micro-geometry ease-off applied along the surface normal.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InvoluteFlankMesh {
    /// Grid dimensions `(n_profile, n_axial)`.
    pub n_profile: usize,
    pub n_axial: usize,
    /// 3D flank points `[x, y, z]` [m], row-major `[i_profile * n_axial + j_axial]`.
    pub points_m: Vec<[f64; 3]>,
    /// Micro-geometry relief magnitude applied at each point [m].
    pub relief_m: Vec<f64>,
}

/// Generates a 3D parametric right-hand involute flank grid for the pinion (or wheel when `is_pinion = false`),
/// incorporating helix twist and micro-geometry relief along the local flank normal.
pub fn involute_flank_surface(
    pair: &InvoluteGearPair,
    is_pinion: bool,
    n_profile: usize,
    n_axial: usize,
) -> Result<InvoluteFlankMesh, String> {
    let g = pair.geometry()?;
    let np = n_profile.max(2);
    let na = n_axial.max(2);
    let (rb, ra, rf, r_ref, z_teeth, x_shift) = if is_pinion {
        (g.rb1_m, g.ra1_m, g.rf1_m, g.r1_m, pair.z1 as f64, pair.x1)
    } else {
        (g.rb2_m, g.ra2_m, g.rf2_m, g.r2_m, pair.z2 as f64, pair.x2)
    };
    let r_start = rb.max(rf + 0.1 * pair.module_n_m);
    let t_start = ((r_start * r_start - rb * rb).max(0.0).sqrt() / rb).max(0.0);
    let t_end = ((ra * ra - rb * rb).max(0.0).sqrt() / rb).max(t_start + 1e-6);

    // Half tooth angular thickness at base circle
    let s_ref = (0.5 * PI + 2.0 * x_shift * pair.pressure_angle_n_rad.tan()) / z_teeth;
    let psi_b = s_ref + involute_fn(g.alpha_t_rad);

    let mut points_m = Vec::with_capacity(np * na);
    let mut relief_m = Vec::with_capacity(np * na);

    for i in 0..np {
        let xi = i as f64 / (np - 1) as f64;
        let t = t_start + xi * (t_end - t_start);
        // Standard involute coordinates before helix rotation:
        // x0 = rb * (cos(t) + t*sin(t)), y0 = rb * (sin(t) - t*cos(t))
        // Rotated by -psi_b so tooth centerline aligns with +x
        let phi = t - psi_b;
        let x_inv = rb * (phi.cos() + t * phi.sin());
        let y_inv = rb * (phi.sin() - t * phi.cos());
        // Outward unit normal to involute at roll angle t (tangent to base circle)
        let nx0 = -phi.sin();
        let ny0 = phi.cos();

        for j in 0..na {
            let zeta = j as f64 / (na - 1) as f64;
            let z = (zeta - 0.5) * pair.face_width_m;
            let twist = z * pair.helix_angle_rad.tan() / r_ref;
            let e = pair.micro.gap_at(xi, zeta, pair.face_width_m).max(0.0);
            // Apply relief inward along flank normal
            let xl = x_inv - e * nx0;
            let yl = y_inv - e * ny0;
            let ct = twist.cos();
            let st = twist.sin();
            points_m.push([xl * ct - yl * st, xl * st + yl * ct, z]);
            relief_m.push(e);
        }
    }

    Ok(InvoluteFlankMesh { n_profile: np, n_axial: na, points_m, relief_m })
}

/// Computes single-tooth dimensionless compliance (bending + shear + axial + fillet foundation)
/// multiplied by `(1 - nu^2) / E`, returning `[m^2 / N]` (deflection per unit normal line load $F_n / b$).
fn single_tooth_compliance_per_unit_width(
    z: u32,
    mn: f64,
    alpha_n: f64,
    beta: f64,
    x: f64,
    ha_star: f64,
    hf_star: f64,
    rim_ratio: f64,
    mat: GearMaterial,
    r_contact: f64,
    rb: f64,
    rf: f64,
    r_ref: f64,
    alpha_t: f64,
) -> f64 {
    // Equivalent spur tooth in normal section
    let zn = (z as f64) / beta.cos().powi(3);
    let r_n = 0.5 * zn * mn;
    let rb_n = r_n * alpha_n.cos();
    let rf_n = r_n - (hf_star - x) * mn;
    let ra_n = r_n + (ha_star + x) * mn;

    // Map transverse contact radius fraction onto normal-section tooth height
    let r_lo = rf.max(rb * 0.98);
    let r_hi = r_ref + (ha_star + x) * mn;
    let frac = ((r_contact - r_lo) / (r_hi - r_lo).max(1e-9)).clamp(0.05, 1.0);
    let rc_n = (rf_n + frac * (ra_n - rf_n)).clamp(rb_n.max(rf_n + 0.1 * mn), ra_n);

    // Contact pressure angle and half-tooth angle at contact point
    let alpha_c = (rb_n / rc_n).clamp(-1.0, 1.0).acos();
    let psi_ref = (0.5 * PI + 2.0 * x * alpha_n.tan()) / zn;
    let psi_c = (psi_ref + involute_fn(alpha_n) - involute_fn(alpha_c)).max(0.0);
    let alpha_load = (alpha_c - psi_c).max(0.0);

    // Height of load application above root circle along tooth centerline
    let y_c = (rc_n * psi_c.cos() - rf_n).max(0.15 * mn);

    // Half-tooth thickness at root fillet base
    let psi_root = (psi_ref + involute_fn(alpha_n) + 0.35 / zn).min(PI / zn);
    let s_root = 2.0 * rf_n * psi_root.sin().max(1e-4);

    // Numerical Gauss-Legendre / midpoint integration of Timoshenko bending + shear + axial compliance
    let n_int = 16usize;
    let dy = y_c / n_int as f64;
    let cos_al = alpha_load.cos();
    let tan_al = alpha_load.tan();
    let shear_coeff = 2.4 * (1.0 + mat.nu) + tan_al * tan_al;

    let mut int_term = 0.0;
    for k in 0..n_int {
        let y = (k as f64 + 0.5) * dy;
        let r_y = rf_n + y;
        let s_y = if r_y <= rb_n {
            // Smooth fillet transition between root circle and base circle
            let t = ((r_y - rf_n) / (rb_n - rf_n).max(1e-9)).clamp(0.0, 1.0);
            let s_base = 2.0 * rb_n * (psi_ref + involute_fn(alpha_n)).sin().max(1e-4);
            s_root * (1.0 - t) + s_base * t
        } else {
            let a_y = (rb_n / r_y).clamp(-1.0, 1.0).acos();
            let psi_y = (psi_ref + involute_fn(alpha_n) - involute_fn(a_y)).max(1e-4);
            2.0 * r_y * psi_y.sin().max(1e-4)
        };
        let arm = y_c - y;
        let bend = 12.0 * arm * arm / (s_y * s_y * s_y);
        let shear_ax = shear_coeff / s_y;
        int_term += (bend + shear_ax) * dy;
    }

    let c_beam = cos_al * cos_al * int_term;

    // Fillet foundation compliance (Sainsot, Velex & Duverger 2004, ASME J. Mech. Des. 126(4), 748-752)
    // Dimensionless coefficients for rim ratio h_fi = r_f / r_int; solid gear limit h_fi >= 3.0.
    let h_fi = (1.0 + rim_ratio.max(0.5)).clamp(1.5, 4.0);
    let theta_f = psi_root.clamp(0.02, 0.30);
    let coeff = |a: f64, b: f64, c: f64, d: f64, e: f64, f: f64| -> f64 {
        a / (theta_f * theta_f) + b * h_fi * h_fi + c * h_fi / theta_f + d / theta_f + e * h_fi + f
    };
    let l_star = coeff(-5.574e-5, -1.9986e-3, -2.3015e-4, 4.7702e-3, 0.0271, 6.8045).max(1.0);
    let m_star = coeff(60.111e-5, 28.100e-3, -83.431e-4, -9.9256e-3, 0.1624, 0.9086).max(0.2);
    let p_star = coeff(-50.952e-5, 185.50e-3, 0.0538e-4, 53.300e-3, 0.2895, 0.9236).max(0.5);
    let q_star = coeff(-6.2042e-5, 9.0889e-3, -4.0964e-4, 7.8297e-3, -0.1472, 0.6904).max(0.1);

    let uf_sf = y_c / s_root.max(1e-6);
    let c_found = cos_al * cos_al * (l_star * uf_sf * uf_sf + m_star * uf_sf + p_star * (1.0 + q_star * tan_al * tan_al));

    // Transverse plane projection factor for helical gears (normal compliance projected onto plane of action)
    let _ = alpha_t;
    let plane_strain = (1.0 - mat.nu * mat.nu) / mat.e_pa;
    plane_strain * (c_beam + c_found)
}

/// Evaluates the Weber–Banaschek single-pair mesh stiffness per unit face width $c'(\xi)$ [N/(m·m)]
/// at normalized position $\xi \in [0, 1]$ along the active path of contact.
pub fn single_pair_stiffness_per_width(pair: &InvoluteGearPair, geom: &GearPairGeometry, xi: f64) -> f64 {
    let xi = xi.clamp(0.0, 1.0);
    let s_max1 = (geom.ra1_m * geom.ra1_m - geom.rb1_m * geom.rb1_m).max(0.0).sqrt();
    let s_min1 = (s_max1 - geom.path_of_contact_m).max(0.0);
    let s1 = s_min1 + xi * geom.path_of_contact_m;
    let r_c1 = (geom.rb1_m * geom.rb1_m + s1 * s1).sqrt();

    let s_max2 = (geom.ra2_m * geom.ra2_m - geom.rb2_m * geom.rb2_m).max(0.0).sqrt();
    let s2 = (s_max2 - xi * geom.path_of_contact_m).max(0.0);
    let r_c2 = (geom.rb2_m * geom.rb2_m + s2 * s2).sqrt();

    let d1 = single_tooth_compliance_per_unit_width(
        pair.z1,
        pair.module_n_m,
        pair.pressure_angle_n_rad,
        pair.helix_angle_rad,
        pair.x1,
        pair.ha_star,
        pair.hf_star,
        pair.rim_ratio_1,
        pair.mat1,
        r_c1,
        geom.rb1_m,
        geom.rf1_m,
        geom.r1_m,
        geom.alpha_t_rad,
    );
    let d2 = single_tooth_compliance_per_unit_width(
        pair.z2,
        pair.module_n_m,
        pair.pressure_angle_n_rad,
        pair.helix_angle_rad,
        pair.x2,
        pair.ha_star,
        pair.hf_star,
        pair.rim_ratio_2,
        pair.mat2,
        r_c2,
        geom.rb2_m,
        geom.rf2_m,
        geom.r2_m,
        geom.alpha_t_rad,
    );

    // Local Hertzian line-contact compliance (Yang & Lin 1987 / Weber-Banaschek)
    let d_hertz = (2.0 / PI) * ((1.0 - pair.mat1.nu.powi(2)) / pair.mat1.e_pa
        + (1.0 - pair.mat2.nu.powi(2)) / pair.mat2.e_pa);

    1.0 / (d1 + d2 + d_hertz).max(1e-18)
}

/// Time-varying mesh stiffness, loaded STE, PPTE, and face load distribution over one tooth-mesh cycle.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MeshCycleResult {
    /// Derived gear pair geometry.
    pub geom: GearPairGeometry,
    /// Applied pinion torque $T_1$ [N·m].
    pub torque_pinion_nm: f64,
    /// Normal mesh force $F_n = T_1 / (r_{b1} \cos\beta_b)$ [N].
    pub normal_force_n: f64,
    /// Mesh-cycle phase grid $\phi \in [0, 1)$ (fraction of one base pitch $p_{bt}$).
    pub phase_frac: Vec<f64>,
    /// Loaded static transmission error $\delta(\phi)$ along the normal line of action [m].
    pub ste_m: Vec<f64>,
    /// Effective secant mesh stiffness $k_m(\phi) = F_n / \delta(\phi)$ [N/m].
    pub stiffness_n_per_m: Vec<f64>,
    /// Tangent active mesh stiffness $\sum_{\text{contacting}} k_{j,k}(\phi)$ [N/m].
    pub tangent_stiffness_n_per_m: Vec<f64>,
    /// Mean mesh stiffness over the cycle $\bar{k}_m$ [N/m].
    pub mean_stiffness_n_per_m: f64,
    /// Specific mean mesh stiffness $c_\gamma = \bar{k}_m / b$ [N/(m·m)].
    pub c_gamma_n_per_m2: f64,
    /// Peak-to-peak static transmission error $\text{PPTE} = \max\delta - \min\delta$ [m].
    pub ppte_m: f64,
    /// Mean static transmission error [m].
    pub mean_ste_m: f64,
    /// Peak face load distribution factor $K_{H\beta} = \max_{\phi, j} (w_j / \bar{w})$ [-].
    pub k_h_beta: f64,
    /// Time-averaged normalized line-load distribution across axial slices $w_j / \bar{w}$ [-].
    pub mean_face_load_dist: Vec<f64>,
    /// Fourier peak amplitudes of $\delta(\phi)$ at mesh harmonic orders $h = 1, 2, \dots, 6$ [m].
    pub ste_harmonics_m: Vec<f64>,
    /// Fourier peak amplitudes of $k_m(\phi)$ at mesh harmonic orders $h = 1, 2, \dots, 6$ [N/m].
    pub stiffness_harmonics_n_per_m: Vec<f64>,
}

/// Solves unilateral linear contact equilibrium $\sum_i k_i \max(0, \delta - e_i) = F_n$ for $\delta$ [m].
fn solve_contact_ste(contacts: &[(f64, f64)], fn_load: f64) -> f64 {
    if contacts.is_empty() || fn_load <= 0.0 {
        return 0.0;
    }
    let mut e_min = f64::INFINITY;
    let mut k_sum = 0.0;
    for &(k, e) in contacts {
        if k > 0.0 {
            e_min = e_min.min(e);
            k_sum += k;
        }
    }
    if k_sum <= 0.0 || !e_min.is_finite() {
        return 0.0;
    }

    // Exact piecewise-linear breakpoint sort
    let mut sorted: Vec<(f64, f64)> = contacts.iter().copied().filter(|&(k, _)| k > 0.0).collect();
    sorted.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

    let mut k_acc = 0.0;
    let mut ke_acc = 0.0;
    for i in 0..sorted.len() {
        let (k_i, e_i) = sorted[i];
        k_acc += k_i;
        ke_acc += k_i * e_i;
        let delta_cand = (fn_load + ke_acc) / k_acc;
        let next_e = if i + 1 < sorted.len() { sorted[i + 1].1 } else { f64::INFINITY };
        if delta_cand <= next_e + 1e-15 {
            return delta_cand;
        }
    }
    (fn_load + ke_acc) / k_acc
}

/// Computes one full tooth-mesh cycle of time-varying mesh stiffness, loaded STE, PPTE,
/// harmonic amplitudes, and face load distribution factor $K_{H\beta}$ via the axial slice method.
///
/// Recommended resolution: `n_phase = 64`, `n_slices = 25`.
pub fn solve_mesh_cycle(
    pair: &InvoluteGearPair,
    torque_pinion_nm: f64,
    n_phase: usize,
    n_slices: usize,
) -> Result<MeshCycleResult, String> {
    let geom = pair.geometry()?;
    let torque = torque_pinion_nm.abs();
    if !(torque > 0.0) {
        return Err("torque_pinion_nm must be non-zero".into());
    }
    let n_ph = n_phase.max(16);
    let n_sl = n_slices.max(5);
    let db = pair.face_width_m / n_sl as f64;
    let fn_load = torque / (geom.rb1_m * geom.beta_b_rad.cos());
    let w_mean = fn_load / pair.face_width_m;

    // Precompute single-pair specific stiffness lookup along active path xi in [0, 1]
    let n_lut = 65usize;
    let c_lut: Vec<f64> = (0..n_lut)
        .map(|i| single_pair_stiffness_per_width(pair, &geom, i as f64 / (n_lut - 1) as f64))
        .collect();
    let eval_c = |xi: f64| -> f64 {
        let u = xi.clamp(0.0, 1.0) * (n_lut - 1) as f64;
        let i0 = (u.floor() as usize).min(n_lut - 2);
        let f = u - i0 as f64;
        c_lut[i0] * (1.0 - f) + c_lut[i0 + 1] * f
    };

    // Axial helical shift in units of base pitch across face width
    let total_axial_pitch_shift = pair.face_width_m * geom.beta_b_rad.tan() / geom.pbt_m;
    let k_span = (geom.eps_gamma.ceil() as i32) + 2;

    let mut phase_frac = Vec::with_capacity(n_ph);
    let mut ste_m = Vec::with_capacity(n_ph);
    let mut stiffness_n_per_m = Vec::with_capacity(n_ph);
    let mut tangent_stiffness_n_per_m = Vec::with_capacity(n_ph);
    let mut mean_face_load_dist = vec![0.0; n_sl];
    let mut k_h_beta = 1.0_f64;

    // Reference minimum geometric gap across active mesh so pure rigid-body offset doesn't skew secant stiffness
    let mut e_ref = f64::INFINITY;
    for j in 0..n_sl {
        let zeta = (j as f64 + 0.5) / n_sl as f64;
        for m in 0..=20 {
            let xi = m as f64 / 20.0;
            e_ref = e_ref.min(pair.micro.gap_at(xi, zeta, pair.face_width_m));
        }
    }
    if !e_ref.is_finite() {
        e_ref = 0.0;
    }

    let mut contacts: Vec<(f64, f64)> = Vec::with_capacity(n_sl * 4);
    let mut contact_slice: Vec<usize> = Vec::with_capacity(n_sl * 4);

    for ip in 0..n_ph {
        let phi = ip as f64 / n_ph as f64;
        phase_frac.push(phi);
        contacts.clear();
        contact_slice.clear();

        for j in 0..n_sl {
            let zeta = (j as f64 + 0.5) / n_sl as f64;
            let shift = (zeta - 0.5) * total_axial_pitch_shift;
            for k in -k_span..=k_span {
                let s_pitch = phi + shift + k as f64;
                if s_pitch >= 0.0 && s_pitch <= geom.eps_alpha {
                    let xi = (s_pitch / geom.eps_alpha).clamp(0.0, 1.0);
                    let k_jk = eval_c(xi) * db;
                    let e_jk = pair.micro.gap_at(xi, zeta, pair.face_width_m) - e_ref;
                    contacts.push((k_jk, e_jk));
                    contact_slice.push(j);
                }
            }
        }

        let delta = solve_contact_ste(&contacts, fn_load);
        ste_m.push(delta);
        stiffness_n_per_m.push(if delta > 1e-18 { fn_load / delta } else { 0.0 });

        let mut k_tan = 0.0;
        let mut slice_force = vec![0.0; n_sl];
        for (idx, &(k_jk, e_jk)) in contacts.iter().enumerate() {
            if delta > e_jk {
                k_tan += k_jk;
                slice_force[contact_slice[idx]] += k_jk * (delta - e_jk);
            }
        }
        tangent_stiffness_n_per_m.push(k_tan);

        for j in 0..n_sl {
            let ratio = (slice_force[j] / db) / w_mean.max(1e-12);
            mean_face_load_dist[j] += ratio / n_ph as f64;
            if ratio > k_h_beta {
                k_h_beta = ratio;
            }
        }
    }

    let ste_min = ste_m.iter().copied().fold(f64::INFINITY, f64::min);
    let ste_max = ste_m.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let ppte_m = (ste_max - ste_min).max(0.0);
    let mean_ste_m = ste_m.iter().sum::<f64>() / n_ph as f64;
    let mean_stiffness_n_per_m = stiffness_n_per_m.iter().sum::<f64>() / n_ph as f64;
    let c_gamma_n_per_m2 = mean_stiffness_n_per_m / pair.face_width_m;

    // Harmonic peak amplitudes (h = 1..=6) via exact DFT over one period
    let mut ste_harmonics_m = Vec::with_capacity(6);
    let mut stiffness_harmonics_n_per_m = Vec::with_capacity(6);
    for h in 1..=6 {
        let (mut cs, mut ss, mut ck, mut sk) = (0.0, 0.0, 0.0, 0.0);
        for ip in 0..n_ph {
            let ang = 2.0 * PI * (h as f64) * phase_frac[ip];
            let c = ang.cos();
            let s = ang.sin();
            cs += ste_m[ip] * c;
            ss += ste_m[ip] * s;
            ck += stiffness_n_per_m[ip] * c;
            sk += stiffness_n_per_m[ip] * s;
        }
        let scale = 2.0 / n_ph as f64;
        ste_harmonics_m.push(scale * cs.hypot(ss));
        stiffness_harmonics_n_per_m.push(scale * ck.hypot(sk));
    }

    Ok(MeshCycleResult {
        geom,
        torque_pinion_nm: torque,
        normal_force_n: fn_load,
        phase_frac,
        ste_m,
        stiffness_n_per_m,
        tangent_stiffness_n_per_m,
        mean_stiffness_n_per_m,
        c_gamma_n_per_m2,
        ppte_m,
        mean_ste_m,
        k_h_beta,
        mean_face_load_dist,
        ste_harmonics_m,
        stiffness_harmonics_n_per_m,
    })
}
