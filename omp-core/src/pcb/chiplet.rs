//! L3 & 2.5D/3D Chiplet / Power-Module Packaging & Relative EMI Screening (`chiplet`).
//!
//! # Governing Equations & Open References
//! 1. **Multilayer Reflow CTE Warpage (Timoshenko 1925 / Stoney 1909 / Classical Plate Theory)**:
//!    For `n` isotropic layers `(t_i, E_i, ν_i, α_i)` with biaxial modulus `M_i = E_i / (1 - ν_i)`
//!    undergoing uniform temperature change `ΔT = T_final - T_reflow`:
//!    `[A B; B D] [ε_0; κ] = [N_T; M_T]` ⇒ `κ = (A M_T - B N_T) / (A D - B²)`,
//!    center-to-corner warpage across diagonal `L_d`: `w_max = (1/8) κ L_d²`.
//!    Reduces identically to Timoshenko's exact bilayer equation and Stoney's thin-film formula.
//! 2. **Orthotropic TSV & Micro-Bump Homogenization**:
//!    - Through-plane `k_z` (parallel rule with liner): `k_z = f_cu k_cu + f_ox k_ox + f_si k_si`.
//!    - In-plane `k_xy` (Maxwell–Garnett / Hashin–Shtrikman effective medium for cylindrical inclusions
//!      of conductivity `k_inc` in matrix `k_mat` at volume fraction `f`):
//!      `k_xy = k_mat * (k_inc + k_mat + f (k_inc - k_mat)) / (k_inc + k_mat - f (k_inc - k_mat))`.
//!    - Effective orthotropic elastic moduli `(E_z, E_xy)` and CTEs `(α_z, α_xy)` via rule of mixtures
//!      / Halpin–Tsai cylindrical reinforcement.
//! 3. **Foster & Cauer Transient Thermal Impedance `Z_th(t)`**:
//!    - Foster evaluation `Z_th(t) = ∑ R_i (1 - exp(-t / (R_i C_i)))`.
//!    - Exact Foster → Cauer ladder conversion via Cauer-I continued-fraction expansion at `s → ∞`.
//! 4. **Solder / Micro-Bump Fatigue**:
//!    Delegates directly to [`crate::life::thermal::NorrisLandzberg`] / [`crate::life::thermal::coffin_manson`]
//!    and [`crate::life::spectral::Steinberg`] / [`crate::life::spectral::steinberg_z_allow`].
//! 5. **Ott / Paul Differential-Mode & Common-Mode Radiated EMI Relative Ranking**:
//!    - DM (Paul 2006, Eq. 8.31): `E_DM = 1.316e-14 * f² * A_loop * I_DM / r` [V/m].
//!    - CM (Paul 2006, Eq. 8.21): `E_CM = 1.257e-6 * f * L_cable * I_CM / r` [V/m].
//!    - Explicitly reported as a **relative layout ranking metric**, never a regulatory EMC
//!      compliance prediction.

use crate::life::spectral::{Steinberg, steinberg_z_allow};
use crate::life::thermal::{NorrisLandzberg, SolderRef, coffin_manson};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

// ---------------------------------------------------------------------------
// Multilayer Reflow CTE Warpage (Timoshenko / Stoney / CLT)
// ---------------------------------------------------------------------------

/// One layer in a 2.5D/3D chiplet, interposer, or PCB laminate warpage stack.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WarpageLayer {
    pub name: String,
    /// Layer thickness `t` [mm].
    pub thickness_mm: f64,
    /// Young's modulus `E` [GPa].
    pub e_gpa: f64,
    /// Poisson's ratio `ν` (dimensionless).
    pub nu: f64,
    /// Coefficient of thermal expansion `α` [ppm/K] (`1e-6 / K`).
    pub cte_ppm_k: f64,
}

/// Result of multilayer reflow CTE warpage calculation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WarpageResult {
    /// Spherical curvature `κ = 1 / R` [1/m] (positive = concave up / smiling).
    pub curvature_1_per_m: f64,
    /// Radius of curvature `R = 1 / |κ|` [m].
    pub radius_of_curvature_m: f64,
    /// Peak center-to-corner warpage `w_max = κ L_d² / 8` [µm] across diagonal `L_d`.
    pub warpage_um: f64,
    /// In-plane reference strain `ε_0` (dimensionless).
    pub midplane_strain: f64,
    /// Maximum biaxial thermal stress `|σ_max|` across layers [MPa].
    pub max_layer_stress_mpa: f64,
}

/// Computes exact multilayer biaxial CTE curvature and warpage across package diagonal `diag_mm`
/// for uniform temperature excursion `delta_t_k = T_final - T_reflow` [K].
pub fn compute_multilayer_warpage(
    layers: &[WarpageLayer],
    delta_t_k: f64,
    diag_mm: f64,
) -> Result<WarpageResult, String> {
    if layers.is_empty() {
        return Err("warpage stack must have at least one layer".into());
    }
    let mut a = 0.0_f64;
    let mut b = 0.0_f64;
    let mut d = 0.0_f64;
    let mut nt = 0.0_f64;
    let mut mt = 0.0_f64;
    let mut z0 = 0.0_f64;

    let mut layer_z = Vec::with_capacity(layers.len());
    for l in layers {
        let t = l.thickness_mm.max(1e-6) * 1e-3;
        let z1 = z0 + t;
        let m = (l.e_gpa * 1e9) / (1.0 - l.nu.clamp(0.0, 0.49));
        let alpha = l.cte_ppm_k * 1e-6;
        let dz = z1 - z0;
        let dz2 = 0.5 * (z1 * z1 - z0 * z0);
        let dz3 = (z1.powi(3) - z0.powi(3)) / 3.0;
        a += m * dz;
        b += m * dz2;
        d += m * dz3;
        nt += m * alpha * delta_t_k * dz;
        mt += m * alpha * delta_t_k * dz2;
        layer_z.push((z0, z1, m, alpha));
        z0 = z1;
    }

    let det = a * d - b * b;
    if det.abs() < 1e-30 {
        return Err("singular laminate stiffness matrix in warpage solve".into());
    }
    let eps0 = (d * nt - b * mt) / det;
    let kappa = (a * mt - b * nt) / det;

    let mut max_stress_pa = 0.0_f64;
    for &(zl, zu, m, alpha) in &layer_z {
        for z in [zl, zu] {
            let eps_tot = eps0 + kappa * z;
            let sigma = m * (eps_tot - alpha * delta_t_k);
            max_stress_pa = max_stress_pa.max(sigma.abs());
        }
    }

    let l_d = diag_mm.max(1e-3) * 1e-3;
    let warpage_m = 0.125 * kappa * l_d * l_d;
    let radius = if kappa.abs() > 1e-12 {
        1.0 / kappa.abs()
    } else {
        f64::INFINITY
    };

    Ok(WarpageResult {
        curvature_1_per_m: kappa,
        radius_of_curvature_m: radius,
        warpage_um: warpage_m * 1e6,
        midplane_strain: eps0,
        max_layer_stress_mpa: max_stress_pa * 1e-6,
    })
}

/// Classical Timoshenko (1925) exact bilayer curvature `κ` [1/m] (biaxial plate form) for direct
/// verification against [`compute_multilayer_warpage`].
pub fn timoshenko_bilayer_curvature(
    t1_m: f64,
    m1_pa: f64,
    alpha1: f64,
    t2_m: f64,
    m2_pa: f64,
    alpha2: f64,
    delta_t_k: f64,
) -> f64 {
    let h = t1_m + t2_m;
    let m = t1_m / t2_m;
    let n = m1_pa / m2_pa;
    let num = 6.0 * (alpha2 - alpha1) * delta_t_k * (1.0 + m).powi(2);
    let den = h * (3.0 * (1.0 + m).powi(2) + (1.0 + m * n) * (m * m + 1.0 / (m * n)));
    num / den
}

// ---------------------------------------------------------------------------
// Orthotropic TSV & Micro-Bump Homogenization
// ---------------------------------------------------------------------------

/// Unit-cell geometry and constituent properties for a copper TSV array in a silicon interposer
/// (with `SiO_2` isolation liner).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TsvArraySpec {
    /// Center-to-center TSV pitch `p` [µm].
    pub pitch_um: f64,
    /// Copper via diameter `d_cu` [µm].
    pub diameter_um: f64,
    /// `SiO_2` liner thickness `t_ox` [µm].
    pub liner_um: f64,
    /// Silicon thermal conductivity [W/(m·K)] (typical 148).
    pub k_si: f64,
    /// Copper thermal conductivity [W/(m·K)] (typical 385).
    pub k_cu: f64,
    /// `SiO_2` liner thermal conductivity [W/(m·K)] (typical 1.4).
    pub k_ox: f64,
    /// Silicon Young's modulus [GPa] (typical 130).
    pub e_si_gpa: f64,
    /// Copper Young's modulus [GPa] (typical 117).
    pub e_cu_gpa: f64,
    /// Silicon CTE [ppm/K] (typical 2.6).
    pub cte_si_ppm: f64,
    /// Copper CTE [ppm/K] (typical 16.5).
    pub cte_cu_ppm: f64,
}

impl Default for TsvArraySpec {
    fn default() -> Self {
        Self {
            pitch_um: 50.0,
            diameter_um: 10.0,
            liner_um: 0.5,
            k_si: 148.0,
            k_cu: 385.0,
            k_ox: 1.4,
            e_si_gpa: 130.0,
            e_cu_gpa: 117.0,
            cte_si_ppm: 2.6,
            cte_cu_ppm: 16.5,
        }
    }
}

/// Homogenized orthotropic effective properties for a TSV interposer or micro-bump underfill layer.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct OrthotropicEffective {
    /// Metal (Cu / solder) area volume fraction.
    pub metal_fraction: f64,
    /// Effective in-plane thermal conductivity `k_xy` [W/(m·K)].
    pub k_xy_w_mk: f64,
    /// Effective through-plane thermal conductivity `k_z` [W/(m·K)].
    pub k_z_w_mk: f64,
    /// Effective through-plane elastic modulus `E_z` [GPa].
    pub e_z_gpa: f64,
    /// Effective in-plane elastic modulus `E_xy` [GPa].
    pub e_xy_gpa: f64,
    /// Effective through-plane CTE `α_z` [ppm/K].
    pub cte_z_ppm_k: f64,
    /// Effective in-plane CTE `α_xy` [ppm/K].
    pub cte_xy_ppm_k: f64,
}

/// Homogenizes a square-array copper TSV silicon interposer into effective orthotropic thermal
/// and thermo-mechanical properties.
pub fn homogenize_tsv_interposer(spec: &TsvArraySpec) -> OrthotropicEffective {
    let cell_area = (spec.pitch_um.max(1.0)).powi(2);
    let r_cu = 0.5 * spec.diameter_um.max(0.5);
    let r_ox = r_cu + spec.liner_um.max(0.0);
    let f_cu = (PI * r_cu * r_cu / cell_area).clamp(0.0, 0.75);
    let f_tot = (PI * r_ox * r_ox / cell_area).clamp(f_cu, 0.85);
    let f_ox = (f_tot - f_cu).max(0.0);
    let f_si = (1.0 - f_tot).max(0.05);

    // Through-plane conductivity: exact parallel rule.
    let k_z = f_cu * spec.k_cu + f_ox * spec.k_ox + f_si * spec.k_si;

    // Effective transverse conductivity of coated cylinder `(Cu + SiO2)` using Hasselman–Johnson
    // coated-cylinder formula, then Maxwell–Garnett in silicon matrix.
    let gamma = (r_cu / r_ox.max(1e-6)).powi(2);
    let k_inc = spec.k_ox
        * ((spec.k_cu + spec.k_ox) + gamma * (spec.k_cu - spec.k_ox))
        / ((spec.k_cu + spec.k_ox) - gamma * (spec.k_cu - spec.k_ox)).max(1e-9);
    let k_xy = spec.k_si
        * ((k_inc + spec.k_si) + f_tot * (k_inc - spec.k_si))
        / ((k_inc + spec.k_si) - f_tot * (k_inc - spec.k_si)).max(1e-9);

    // Through-plane axial modulus (Voigt parallel rule) & Halpin–Tsai transverse modulus (`ξ = 2`).
    let e_ox = 70.0;
    let e_z = f_cu * spec.e_cu_gpa + f_ox * e_ox + f_si * spec.e_si_gpa;
    let eta = (spec.e_cu_gpa / spec.e_si_gpa - 1.0) / (spec.e_cu_gpa / spec.e_si_gpa + 2.0);
    let e_xy = spec.e_si_gpa * (1.0 + 2.0 * eta * f_cu) / (1.0 - eta * f_cu).max(0.1);

    // Effective CTEs (Schapery axial balance & rule-of-mixtures transverse).
    let cte_z = (f_cu * spec.e_cu_gpa * spec.cte_cu_ppm + f_si * spec.e_si_gpa * spec.cte_si_ppm)
        / (f_cu * spec.e_cu_gpa + f_si * spec.e_si_gpa).max(1e-9);
    let cte_xy = f_cu * spec.cte_cu_ppm + (1.0 - f_cu) * spec.cte_si_ppm;

    OrthotropicEffective {
        metal_fraction: f_cu,
        k_xy_w_mk: k_xy,
        k_z_w_mk: k_z,
        e_z_gpa: e_z,
        e_xy_gpa: e_xy,
        cte_z_ppm_k: cte_z,
        cte_xy_ppm_k: cte_xy,
    }
}

/// Homogenizes a micro-bump / C4 solder array embedded in epoxy underfill.
pub fn homogenize_microbump_layer(
    pitch_um: f64,
    bump_dia_um: f64,
    k_solder: f64,
    k_underfill: f64,
    e_solder_gpa: f64,
    e_underfill_gpa: f64,
    cte_solder_ppm: f64,
    cte_underfill_ppm: f64,
) -> OrthotropicEffective {
    let f = (PI * (0.5 * bump_dia_um).powi(2) / pitch_um.max(1.0).powi(2)).clamp(0.01, 0.75);
    let k_z = f * k_solder + (1.0 - f) * k_underfill;
    let k_xy = k_underfill
        * ((k_solder + k_underfill) + f * (k_solder - k_underfill))
        / ((k_solder + k_underfill) - f * (k_solder - k_underfill)).max(1e-9);
    let e_z = f * e_solder_gpa + (1.0 - f) * e_underfill_gpa;
    let eta = (e_solder_gpa / e_underfill_gpa.max(0.1) - 1.0)
        / (e_solder_gpa / e_underfill_gpa.max(0.1) + 2.0);
    let e_xy = e_underfill_gpa * (1.0 + 2.0 * eta * f) / (1.0 - eta * f).max(0.1);
    let cte_z = (f * e_solder_gpa * cte_solder_ppm + (1.0 - f) * e_underfill_gpa * cte_underfill_ppm)
        / e_z.max(1e-9);
    let cte_xy = f * cte_solder_ppm + (1.0 - f) * cte_underfill_ppm;
    OrthotropicEffective {
        metal_fraction: f,
        k_xy_w_mk: k_xy,
        k_z_w_mk: k_z,
        e_z_gpa: e_z,
        e_xy_gpa: e_xy,
        cte_z_ppm_k: cte_z,
        cte_xy_ppm_k: cte_xy,
    }
}

// ---------------------------------------------------------------------------
// Foster & Cauer Transient Thermal Impedance Z_th(t)
// ---------------------------------------------------------------------------

/// One RC stage `(R [K/W], C [J/K])` of a Foster or Cauer compact thermal impedance network.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ThermalRcStage {
    pub r_k_w: f64,
    pub c_j_k: f64,
}

/// Evaluates Foster step thermal impedance `Z_th(t) = ∑ R_i (1 - exp(-t / (R_i C_i)))` [K/W].
pub fn foster_zth(stages: &[ThermalRcStage], t_s: f64) -> f64 {
    if t_s <= 0.0 {
        return 0.0;
    }
    stages
        .iter()
        .map(|s| {
            let tau = (s.r_k_w * s.c_j_k).max(1e-12);
            s.r_k_w * (1.0 - (-t_s / tau).exp())
        })
        .sum()
}

/// Converts a physical Foster RC chain (`R_i > 0`, `C_i > 0`, distinct time constants) into its
/// exact equivalent Cauer ladder `[(R_c1, C_c1), ...]` via Cauer-I continued-fraction expansion
/// at `s → ∞`.
///
/// The resulting Cauer ladder matches `Z_th(s)` identically at all frequencies and satisfies
/// `∑ R_ci = ∑ R_fi` (exact steady-state thermal resistance conservation).
pub fn foster_to_cauer(foster: &[ThermalRcStage]) -> Result<Vec<ThermalRcStage>, String> {
    let n = foster.len();
    if n == 0 {
        return Ok(vec![]);
    }
    // Build rational function Z(s) = N(s) / D(s) = ∑ R_i / (1 + s τ_i) = ∑ (1/C_i) / (s + p_i),
    // where p_i = 1 / (R_i C_i). Polynomials stored lowest-degree first: p[k] * s^k.
    let mut denom = vec![1.0_f64];
    for s in foster {
        if !(s.r_k_w > 0.0 && s.c_j_k > 0.0) {
            return Err("Foster stages must have positive R and C".into());
        }
        let p = 1.0 / (s.r_k_w * s.c_j_k);
        denom = poly_mul(&denom, &[p, 1.0]);
    }

    let mut numer = vec![0.0_f64; n];
    for i in 0..n {
        let mut prod = vec![1.0 / foster[i].c_j_k];
        for (j, sj) in foster.iter().enumerate() {
            if j == i {
                continue;
            }
            let pj = 1.0 / (sj.r_k_w * sj.c_j_k);
            prod = poly_mul(&prod, &[pj, 1.0]);
        }
        for (k, &v) in prod.iter().enumerate() {
            numer[k] += v;
        }
    }

    // Continued fraction at s -> ∞:
    // Y(s) = D(s) / N(s) = C_1 * s + R_rem(s) / N(s)
    // Z_1(s) = N(s) / R_rem(s) = R_1 + rem2(s) / R_rem(s) ...
    let mut num = trim_poly(numer);
    let mut den = trim_poly(denom);
    let mut cauer = Vec::with_capacity(n);

    for _ in 0..n {
        if num.is_empty() || den.is_empty() {
            break;
        }
        // Step 1: Extract C_k from leading ratio of `den / num` (degree(den) = degree(num) + 1).
        let c_k = *den.last().unwrap() / *num.last().unwrap();
        let mut rem_y = den.clone();
        // rem_y(s) = den(s) - c_k * s * num(s)
        for (k, &nv) in num.iter().enumerate() {
            rem_y[k + 1] -= c_k * nv;
        }
        let rem_y = trim_poly(rem_y);
        if rem_y.is_empty() {
            cauer.push(ThermalRcStage { r_k_w: f64::INFINITY, c_j_k: c_k });
            break;
        }

        // Step 2: Extract R_k from leading ratio of `num / rem_y` (equal degrees).
        let r_k = *num.last().unwrap() / *rem_y.last().unwrap();
        let mut rem_z = num.clone();
        for (k, &rv) in rem_y.iter().enumerate() {
            rem_z[k] -= r_k * rv;
        }
        let rem_z = trim_poly(rem_z);
        cauer.push(ThermalRcStage { r_k_w: r_k, c_j_k: c_k });

        den = rem_y;
        num = rem_z;
    }

    Ok(cauer)
}

fn poly_mul(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; a.len() + b.len() - 1];
    for (i, &av) in a.iter().enumerate() {
        for (j, &bv) in b.iter().enumerate() {
            out[i + j] += av * bv;
        }
    }
    out
}

fn trim_poly(mut p: Vec<f64>) -> Vec<f64> {
    let scale = p.iter().map(|x| x.abs()).fold(0.0_f64, f64::max).max(1e-30);
    while p.len() > 1 && p.last().unwrap().abs() <= 1e-12 * scale {
        p.pop();
    }
    if p.len() == 1 && p[0].abs() <= 1e-18 {
        p.clear();
    }
    p
}

// ---------------------------------------------------------------------------
// Solder / Bump Fatigue Wrapper (Reuses `crate::life`)
// ---------------------------------------------------------------------------

/// Combined solder/micro-bump thermal-cycling & random-vibration fatigue assessment.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SolderFatigueSummary {
    /// Coffin–Manson cycles to failure (ΔT only).
    pub cycles_coffin_manson: f64,
    /// Norris–Landzberg SAC305 cycles to failure.
    pub cycles_norris_landzberg_sac: f64,
    /// Steinberg allowable board displacement `Z_allow` [mm].
    pub steinberg_z_allow_mm: f64,
    /// Steinberg 3-band random-vibration damage over the mission duration `t_vib_s`.
    pub steinberg_damage: f64,
}

/// Evaluates solder / micro-bump fatigue life via [`crate::life::thermal`] and
/// [`crate::life::spectral`].
#[allow(clippy::too_many_arguments)]
pub fn evaluate_solder_fatigue(
    dt_use_k: f64,
    tmax_use_c: f64,
    cycles_per_day: f64,
    board_edge_mm: f64,
    board_thick_mm: f64,
    pkg_len_mm: f64,
    pkg_c_factor: f64,
    fn_hz: f64,
    rms_disp_mm: f64,
    mission_vib_s: f64,
) -> SolderFatigueSummary {
    let sref = SolderRef {
        n_ref: 3000.0,
        dt_ref: 165.0,
        f_ref: 24.0,
        tmax_ref: 398.15,
    };
    let n_cm = coffin_manson(sref.n_ref, sref.dt_ref, dt_use_k.max(1.0), 2.0);
    let n_sac = sref.cycles(
        &NorrisLandzberg::SAC,
        dt_use_k.max(1.0),
        cycles_per_day.max(0.1),
        tmax_use_c + 273.15,
    );
    let z_allow_m = steinberg_z_allow(
        board_edge_mm * 1e-3,
        pkg_c_factor.max(0.5),
        board_thick_mm * 1e-3,
        1.0,
        pkg_len_mm * 1e-3,
    );
    let st = Steinberg { z_allow: z_allow_m, n_ref: 2.0e7, b: 6.4 };
    let dmg = st.damage(fn_hz.max(1.0), (rms_disp_mm * 1e-3).max(1e-9), mission_vib_s.max(0.0));

    SolderFatigueSummary {
        cycles_coffin_manson: n_cm,
        cycles_norris_landzberg_sac: n_sac,
        steinberg_z_allow_mm: z_allow_m * 1e3,
        steinberg_damage: dmg,
    }
}

// ---------------------------------------------------------------------------
// Ott / Paul DM & CM Radiated EMI Relative Ranking
// ---------------------------------------------------------------------------

/// Relative radiated emissions screening result (NOT a regulatory EMC compliance prediction).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EmiScreeningResult {
    pub freq_hz: f64,
    pub distance_m: f64,
    /// Differential-mode electric field magnitude `E_DM` [dBµV/m].
    pub e_dm_dbuv_m: f64,
    /// Common-mode electric field magnitude `E_CM` [dBµV/m].
    pub e_cm_dbuv_m: f64,
    /// Combined RSS screening metric [dBµV/m].
    pub e_total_dbuv_m: f64,
    /// Explicit engineering scope disclaimer.
    pub disclaimer: String,
}

/// Evaluates Ott / Paul closed-form differential-mode and common-mode electric field estimates
/// at observation distance `r_m` [m] (typical 3 m or 10 m) for relative layout comparison.
///
/// Equations (Paul, *Introduction to Electromagnetic Compatibility*, 2nd ed., Ch. 8):
/// - `E_DM = 1.316e-14 * f² * A_loop * I_DM / r` [V/m]
/// - `E_CM = 1.257e-6 * f * L_cable * I_CM / r` [V/m]
pub fn emi_ott_paul_estimate(
    freq_hz: f64,
    loop_area_mm2: f64,
    i_dm_a: f64,
    cable_len_m: f64,
    i_cm_a: f64,
    distance_m: f64,
) -> EmiScreeningResult {
    let f = freq_hz.max(1.0);
    let r = distance_m.max(0.1);
    let area_m2 = loop_area_mm2.max(0.0) * 1e-6;

    let e_dm_v_m = 1.316e-14 * f * f * area_m2 * i_dm_a.abs() / r;
    let e_cm_v_m = 1.257e-6 * f * cable_len_m.max(0.0) * i_cm_a.abs() / r;
    let e_tot_v_m = e_dm_v_m.hypot(e_cm_v_m);

    let to_dbuv = |e: f64| 20.0 * (e.max(1e-12) * 1e6).log10();

    EmiScreeningResult {
        freq_hz: f,
        distance_m: r,
        e_dm_dbuv_m: to_dbuv(e_dm_v_m),
        e_cm_dbuv_m: to_dbuv(e_cm_v_m),
        e_total_dbuv_m: to_dbuv(e_tot_v_m),
        disclaimer: "Relative layout screening metric (Ott/Paul closed-form); not a regulatory EMC compliance prediction.".into(),
    }
}

/// Compares two layouts (`baseline` vs `candidate`), returning relative reduction `ΔdB`
/// (positive = candidate reduces estimated emissions relative to baseline).
pub fn emi_relative_improvement_db(baseline: &EmiScreeningResult, candidate: &EmiScreeningResult) -> f64 {
    baseline.e_total_dbuv_m - candidate.e_total_dbuv_m
}
