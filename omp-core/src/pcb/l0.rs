//! L0 (<10 ms) closed-form PCB physics evaluators and rule library.
//!
//! All closed-form models are derived from open peer-reviewed papers and engineering textbooks:
//! - Microstrip static & dispersion: Hammerstad & Jensen (IEEE MTT-S 1980), Kirschning & Jansen (IEEE MTT 1982, 1984).
//! - Stripline & coupled stripline: Wheeler (IEEE MTT 1978), Cohn (IRE Trans. MTT 1955), Wadell (*Transmission Line Design Handbook*, 1991).
//! - Trace heating & fusing: open power-law copper trace heating empirical fits (external/internal with board-thickness & plane-proximity modifiers; user-supplied tables supported) and Onderdonk's copper fusing equation.
//! - Via parasitics & stub resonance: Goldfarb & Pucel (IEEE MGWL 1991), Johnson & Graham (*High-Speed Digital Design*, 1993).
//! - Rectangular loop self-inductance: Grover (*Inductance Calculations*, 1946).
//! - Weak-coupling NEXT / FEXT: Paul (*Analysis of Multiconductor Transmission Lines*, 2008).

use super::board::{
    BoardModel, LayerKind, Point2, Track, Via, point_to_segment_distance, segment_distance,
};
use super::intent::{DesignIntent, FunctionalZoneKind};
use serde::{Deserialize, Serialize};
use std::f64::consts::{E, PI};

/// Speed of light in vacuum [m/s].
pub const C0: f64 = 299_792_458.0;
/// Permeability of free space `μ_0` [H/m].
pub const MU0: f64 = 4.0e-7 * PI;
/// Permittivity of free space `ε_0` [F/m].
pub const EPS0: f64 = 1.0 / (MU0 * C0 * C0);
/// Free-space wave impedance `η_0 = √(μ_0/ε_0)` [Ω].
pub const ETA0: f64 = 376.730_313_668;

// ---------------------------------------------------------------------------
// Trace Ampacity, Temperature Rise, Onderdonk Fusing, and Via Current
// ---------------------------------------------------------------------------

/// Optional user-supplied lookup table `(area_mm2, current_a)` for trace ampacity at a reference `ΔT`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AmpacityTable {
    pub reference_dt_k: f64,
    /// Sorted pairs `(cross_section_area_mm2, ampacity_a)`.
    pub points: Vec<(f64, f64)>,
}

/// Parameters for trace current-carrying / temperature-rise evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TraceAmpacityInput {
    /// Trace width `w` [mm].
    pub width_mm: f64,
    /// Copper thickness `t` [mm] (1 oz ≈ 0.035 mm).
    pub thickness_mm: f64,
    /// True for outer copper layers (`F.Cu`/`B.Cu`), false for internal layers.
    pub is_external: bool,
    /// Board thickness [mm] (thicker boards spread more heat; 1.6 mm reference).
    pub board_thickness_mm: f64,
    /// True when an adjacent copper reference plane aids lateral heat spreading.
    pub has_adjacent_plane: bool,
    /// Ambient temperature `T_a` [°C].
    pub ambient_c: f64,
}

/// Result of L0 trace ampacity and temperature-rise evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TraceAmpacityResult {
    /// Copper cross-sectional area [mm²].
    pub area_mm2: f64,
    /// Allowable continuous current [A] for the specified `ΔT` [K].
    pub ampacity_a: f64,
    /// Steady-state temperature rise `ΔT` [K] at the given operating current.
    pub delta_t_k: f64,
    /// DC resistance per metre at `T_a + ΔT` [Ω/m].
    pub r_dc_ohm_per_m: f64,
    /// Onderdonk copper fusing current [A] for a 10 ms fault pulse.
    pub fusing_current_10ms_a: f64,
}

/// Open empirical copper trace ampacity fit (power-law form `I = k * m * ΔT^0.44 * A_mils2^0.725`,
/// with thermal spreading modifiers for board thickness and adjacent copper plane proximity, plus
/// optional user-supplied table interpolation).
pub fn trace_ampacity(
    inp: &TraceAmpacityInput,
    current_a: f64,
    target_dt_k: f64,
    user_table: Option<&AmpacityTable>,
) -> TraceAmpacityResult {
    let area_mm2 = (inp.width_mm.max(1e-4)) * (inp.thickness_mm.max(1e-4));
    // 1 mm² = 1550.0031 sq mils.
    let area_mils2 = area_mm2 * 1_550.003_1;

    let base_k = if inp.is_external { 0.048 } else { 0.024 };
    // Smooth thermal spreading modifiers grounded in published PCB thermal-spreading studies:
    // adjacent plane and thicker laminate reduce trace temperature rise.
    let plane_mod = if inp.has_adjacent_plane { 1.28 } else { 1.0 };
    let board_mod = (inp.board_thickness_mm.clamp(0.4, 3.2) / 1.6).powf(0.12);
    let thick_mod = if inp.thickness_mm > 0.035 {
        (0.035 / inp.thickness_mm).powf(0.08)
    } else {
        1.0
    };
    let k_eff = base_k * plane_mod * board_mod * thick_mod;

    let dt_ref = target_dt_k.max(0.1);
    let ampacity_a = if let Some(tbl) = user_table {
        let i_tbl = interp_table(&tbl.points, area_mm2);
        i_tbl * (dt_ref / tbl.reference_dt_k.max(0.1)).powf(0.44)
    } else {
        k_eff * dt_ref.powf(0.44) * area_mils2.powf(0.725)
    };

    // Invert power law to get ΔT at actual operating current.
    let delta_t_k = if current_a <= 0.0 {
        0.0
    } else {
        dt_ref * (current_a / ampacity_a.max(1e-9)).powf(1.0 / 0.44)
    };

    let t_op = inp.ambient_c + delta_t_k;
    let rho_cu = 1.724e-8 * (1.0 + 0.00393 * (t_op - 20.0));
    let r_dc_ohm_per_m = rho_cu / (area_mm2 * 1e-6);
    let fusing_current_10ms_a = onderdonk_fusing_current(area_mm2, inp.ambient_c, 0.01);

    TraceAmpacityResult {
        area_mm2,
        ampacity_a,
        delta_t_k,
        r_dc_ohm_per_m,
        fusing_current_10ms_a,
    }
}

/// Onderdonk's equation for copper fusing current [A] over pulse duration `t_sec` [s].
///
/// `I_fuse = A_cmils * sqrt(log10((T_m - T_a)/(234 + T_a) + 1) / (33 * t_sec))`
/// where `T_m = 1083 °C` (melting point of copper) and `1 mm² = 1973.525 circular mils`.
pub fn onderdonk_fusing_current(area_mm2: f64, ambient_c: f64, t_sec: f64) -> f64 {
    let a_cmils = area_mm2.max(1e-6) * 1_973.525_24;
    let tm = 1083.0;
    let ta = ambient_c.clamp(-55.0, 250.0);
    let num = ((tm - ta) / (234.0 + ta) + 1.0).log10();
    a_cmils * (num / (33.0 * t_sec.max(1e-9))).sqrt()
}

/// Via barrel cross-section area [mm²], DC resistance [Ω], and continuous current capacity [A]
/// at allowable temperature rise `dt_k` [K].
pub fn via_current_capacity(
    drill_mm: f64,
    plating_mm: f64,
    length_mm: f64,
    dt_k: f64,
    ambient_c: f64,
) -> (f64, f64, f64) {
    let r_out = 0.5 * drill_mm.max(0.05);
    let r_in = (r_out - plating_mm.max(0.005)).max(0.0);
    let area_mm2 = PI * (r_out * r_out - r_in * r_in);
    let area_mils2 = area_mm2 * 1_550.003_1;
    // Plated copper barrel has good radial coupling to internal planes (similar to external k).
    let i_max = 0.048 * dt_k.max(0.1).powf(0.44) * area_mils2.powf(0.725);
    let rho = 1.724e-8 * (1.0 + 0.00393 * (ambient_c + dt_k - 20.0));
    let r_dc = rho * (length_mm.max(0.05) * 1e-3) / (area_mm2 * 1e-6).max(1e-12);
    (area_mm2, r_dc, i_max)
}

fn interp_table(pts: &[(f64, f64)], x: f64) -> f64 {
    if pts.is_empty() {
        return 0.0;
    }
    if x <= pts[0].0 {
        return pts[0].1 * (x / pts[0].0.max(1e-9)).powf(0.725);
    }
    for w in pts.windows(2) {
        if x >= w[0].0 && x <= w[1].0 {
            let t = (x - w[0].0) / (w[1].0 - w[0].0).max(1e-12);
            return w[0].1 + t * (w[1].1 - w[0].1);
        }
    }
    let last = pts[pts.len() - 1];
    last.1 * (x / last.0.max(1e-9)).powf(0.725)
}

// ---------------------------------------------------------------------------
// Microstrip, Stripline, and Coupled Differential Impedances
// ---------------------------------------------------------------------------

/// Single-ended transmission-line impedance result.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TlineImpedance {
    /// Characteristic impedance `Z_0` [Ω] at `freq_hz`.
    pub z0_ohm: f64,
    /// Effective relative permittivity `ε_eff` at `freq_hz`.
    pub eps_eff: f64,
    /// Propagation delay per unit length `t_pd` [ns/m].
    pub delay_ns_per_m: f64,
    /// Phase velocity `v_p` [m/s].
    pub v_phase_m_s: f64,
    /// Per-unit-length inductance `L` [H/m].
    pub l_h_per_m: f64,
    /// Per-unit-length capacitance `C` [F/m].
    pub c_f_per_m: f64,
}

/// Hammerstad–Jensen (1980) microstrip impedance with finite copper thickness correction and
/// Kirschning–Jansen (1982) frequency dispersion at `freq_hz` [Hz] (`0.0` for static quasi-TEM).
///
/// Dimensions `w_mm` (width), `h_mm` (substrate height), `t_mm` (copper thickness) in mm.
pub fn microstrip_hammerstad_jansen(
    w_mm: f64,
    h_mm: f64,
    t_mm: f64,
    eps_r: f64,
    freq_hz: f64,
) -> TlineImpedance {
    let h = h_mm.max(1e-4);
    let u = (w_mm / h).max(1e-3);
    let th = (t_mm / h).max(0.0);
    let er = eps_r.max(1.0);

    // Thickness correction (Hammerstad & Jensen 1980, Eq. 6-7).
    let du1 = if th > 1e-6 {
        let s = (6.517 * u).sqrt();
        let coth = s.cosh() / s.sinh().max(1e-12);
        (th / PI) * (1.0 + 4.0 * E / (th * coth * coth)).ln()
    } else {
        0.0
    };
    let dur = 0.5 * (1.0 + 1.0 / (er - 1.0).max(0.0).sqrt().cosh()) * du1;
    let u1 = u + du1;
    let ur = u + dur;

    let a_fn = |x: f64| {
        let x4 = x.powi(4);
        1.0 + (1.0 / 49.0) * ((x4 + (x / 52.0).powi(2)) / (x4 + 0.432)).ln()
            + (1.0 / 18.7) * (1.0 + (x / 18.1).powi(3)).ln()
    };
    let b_er = 0.564 * ((er - 0.9) / (er + 3.0)).powf(0.053);
    let ee0 = 0.5 * (er + 1.0)
        + 0.5 * (er - 1.0) * (1.0 + 10.0 / ur).powf(-a_fn(ur) * b_er);
    // Finite-thickness correction to ε_eff (Hammerstad & Jensen 1980, Eq. 9).
    let ee_static = if th > 1e-6 {
        let z01_u1 = microstrip_z01(u1);
        let z01_ur = microstrip_z01(ur);
        ee0 * (z01_u1 / z01_ur).powi(2)
    } else {
        ee0
    };
    let ee_static = ee_static.clamp(1.0, er);
    let z0_static = microstrip_z01(ur) / ee_static.sqrt();

    // Kirschning & Jansen (1982) frequency dispersion model.
    let (eps_eff, z0_ohm) = if freq_hz > 1.0e6 {
        let f_ghz = freq_hz * 1e-9;
        let h_cm = h * 0.1;
        let p1 = 0.27488
            + (0.6315 + 0.525 / (1.0 + 0.0157 * f_ghz * h_cm).powi(20)) * u
            - 0.065683 * (-8.7513 * u).exp();
        let p2 = 0.33622 * (1.0 - (-0.03442 * er).exp());
        let p3 = 0.0363 * (-4.6 * u).exp() * (1.0 - (-(f_ghz * h_cm / 3.87).powf(4.97)).exp());
        let p4 = 1.0 + 2.751 * (1.0 - (-(er / 15.916).powi(8)).exp());
        let p = p1 * p2 * ((0.1844 + p3 * p4) * f_ghz * h_cm).powf(1.5763);
        let ee_f = er - (er - ee_static) / (1.0 + p);
        // Hammerstad & Jensen (1980, Eq. 17) characteristic impedance dispersion.
        let z0_f = z0_static
            * ((ee_f - 1.0) / (ee_static - 1.0).max(1e-9))
            * (ee_static / ee_f).sqrt();
        (ee_f.clamp(ee_static, er), z0_f)
    } else {
        (ee_static, z0_static)
    };

    let v_phase_m_s = C0 / eps_eff.sqrt();
    let delay_ns_per_m = 1e9 / v_phase_m_s;
    let c_f_per_m = 1.0 / (z0_ohm * v_phase_m_s);
    let l_h_per_m = z0_ohm / v_phase_m_s;

    TlineImpedance {
        z0_ohm,
        eps_eff,
        delay_ns_per_m,
        v_phase_m_s,
        l_h_per_m,
        c_f_per_m,
    }
}

fn microstrip_z01(u: f64) -> f64 {
    let fu = 6.0 + (2.0 * PI - 6.0) * (-(30.666 / u).powf(0.7528)).exp();
    (ETA0 / (2.0 * PI)) * (fu / u + (1.0 + (2.0 / u).powi(2)).sqrt()).ln()
}

/// Wheeler (1978) / Cohn centered stripline characteristic impedance (Wadell §3.3).
///
/// `w_mm`: trace width [mm], `b_mm`: ground-plane-to-ground-plane dielectric separation [mm],
/// `t_mm`: copper thickness [mm], `eps_r`: relative permittivity.
pub fn stripline_wheeler(w_mm: f64, b_mm: f64, t_mm: f64, eps_r: f64) -> TlineImpedance {
    let b = b_mm.max(1e-3);
    let t = t_mm.clamp(0.0, 0.35 * b);
    let w = w_mm.max(1e-4);
    let er = eps_r.max(1.0);

    let x = t / b;
    let m = 6.0 / (3.0 + 2.0 * x);
    let dw = if x > 1e-6 {
        let term1 = (x / (2.0 - x)).powi(2);
        let term2 = (0.0796 * x / (w / b + 1.1 * x)).powf(m);
        (t / PI) * (1.0 - 0.5 * (term1 + term2).ln())
    } else {
        0.0
    };
    let w_eff = (w + dw).max(1e-4);
    let q = (4.0 / PI) * (b - t) / w_eff;
    let z0_ohm = (30.0 / er.sqrt()) * (1.0 + q * (2.0 * q + (4.0 * q * q + 6.27).sqrt())).ln();

    let v_phase_m_s = C0 / er.sqrt();
    let delay_ns_per_m = 1e9 / v_phase_m_s;
    let c_f_per_m = 1.0 / (z0_ohm * v_phase_m_s);
    let l_h_per_m = z0_ohm / v_phase_m_s;

    TlineImpedance {
        z0_ohm,
        eps_eff: er,
        delay_ns_per_m,
        v_phase_m_s,
        l_h_per_m,
        c_f_per_m,
    }
}

/// Edge-coupled differential pair impedance & modal coupling metrics.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DiffPairImpedance {
    pub z_even_ohm: f64,
    pub z_odd_ohm: f64,
    pub z_diff_ohm: f64,
    pub z_cm_ohm: f64,
    pub eps_eff_even: f64,
    pub eps_eff_odd: f64,
    /// Capacitive coupling ratio `k_C = C_m / C_self`.
    pub k_c: f64,
    /// Inductive coupling ratio `k_L = L_m / L_self`.
    pub k_l: f64,
}

/// Edge-coupled differential microstrip using Kirschning–Jansen (1984) closed-form even/odd
/// mode equations.
pub fn diff_microstrip_kirschning_jansen(
    w_mm: f64,
    s_mm: f64,
    h_mm: f64,
    t_mm: f64,
    eps_r: f64,
    freq_hz: f64,
) -> DiffPairImpedance {
    let single = microstrip_hammerstad_jansen(w_mm, h_mm, t_mm, eps_r, freq_hz);
    let h = h_mm.max(1e-4);
    let u = (w_mm / h).max(0.05);
    let g = (s_mm / h).max(0.02);
    let er = eps_r.max(1.0);

    // Even-mode effective permittivity (Kirschning & Jansen 1984, Eq. 3).
    let v = u * (20.0 + g * g) / (10.0 + g * g) + g * (-g).exp();
    let a_e = 1.0
        + (1.0 / 49.0) * ((v.powi(4) + (v / 52.0).powi(2)) / (v.powi(4) + 0.432)).ln()
        + (1.0 / 18.7) * (1.0 + (v / 18.1).powi(3)).ln();
    let b_e = 0.564 * ((er - 0.9) / (er + 3.0)).powf(0.053);
    let ee_even = (0.5 * (er + 1.0) + 0.5 * (er - 1.0) * (1.0 + 10.0 / v).powf(-a_e * b_e))
        .clamp(single.eps_eff, er);

    // Odd-mode effective permittivity (Kirschning & Jansen 1984, Eq. 4).
    let a_o = 0.7287 * (single.eps_eff - 0.5 * (er + 1.0)) * (1.0 - (-0.179 * u).exp());
    let b_o = 0.747 * er / (0.15 + er);
    let c_o = b_o - (b_o - 0.207) * (-0.414 * u).exp();
    let d_o = 0.593 + 0.694 * (-0.562 * u).exp();
    let ee_odd = ((0.5 * (er + 1.0) + a_o - single.eps_eff) * (-c_o * g.powf(d_o)).exp()
        + single.eps_eff)
        .clamp(1.0, single.eps_eff);

    // Even- and odd-mode impedances (Kirschning & Jansen 1984, Eq. 5-6).
    let q1 = 0.8695 * u.powf(0.194);
    let q2 = 1.0 + 0.7519 * g + 0.189 * g.powf(2.31);
    let q3 = 0.1975 + (16.6 + (8.4 / g).powi(6)).powf(-0.387)
        + (1.0 / 241.0) * (g.powi(10) / (1.0 + (g / 3.4).powi(10))).ln();
    let eg = (-g).exp();
    let q4 = (2.0 * q1 / q2)
        / (eg * u.powf(q3) + (2.0 - eg) * u.powf(-q3));

    let z_even = single.z0_ohm * (single.eps_eff / ee_even).sqrt() / (1.0 - (single.z0_ohm / ETA0) * single.eps_eff.sqrt() * q4).max(0.2);

    let q5 = 1.794 + 1.14 * (1.0 + 0.638 / (g + 0.517 * g.powf(2.43))).ln();
    let q6 = 0.2305
        + (1.0 / 281.3) * (g.powi(10) / (1.0 + (g / 5.8).powi(10))).ln()
        + (1.0 / 5.1) * (1.0 + 0.598 * g.powf(1.154)).ln();
    let q7 = (10.0 + 190.0 * g * g) / (1.0 + 82.3 * g.powi(3));
    let q8 = (-6.5 - 0.95 * g.ln() - (g / 0.15).powi(5)).exp();
    let q9 = q7.ln() * (q8 + 1.0 / 16.5);
    let q10 = (q2 * q4 - q5 * (u.ln() * q6 * u.powf(-q9)).exp()) / q2;

    let z_odd = single.z0_ohm * (single.eps_eff / ee_odd).sqrt() / (1.0 - (single.z0_ohm / ETA0) * single.eps_eff.sqrt() * q10).max(0.2);

    let (k_c, k_l) = modal_coupling_ratios(z_even, z_odd, ee_even, ee_odd);
    DiffPairImpedance {
        z_even_ohm: z_even,
        z_odd_ohm: z_odd,
        z_diff_ohm: 2.0 * z_odd,
        z_cm_ohm: 0.5 * z_even,
        eps_eff_even: ee_even,
        eps_eff_odd: ee_odd,
        k_c,
        k_l,
    }
}

/// Edge-coupled centered stripline using Cohn's (1955) exact conformal-mapping elliptic integral
/// formula with thickness scaling.
pub fn diff_stripline_cohn(
    w_mm: f64,
    s_mm: f64,
    b_mm: f64,
    t_mm: f64,
    eps_r: f64,
) -> DiffPairImpedance {
    let b = b_mm.max(1e-3);
    let er = eps_r.max(1.0);
    let single_0 = stripline_wheeler(w_mm, b, 0.0, er);
    let single_t = stripline_wheeler(w_mm, b, t_mm, er);
    let t_scale = (single_t.z0_ohm / single_0.z0_ohm.max(1e-6)).clamp(0.7, 1.1);

    let w_b = (w_mm / b).max(0.02);
    let s_b = (s_mm / b).max(0.01);
    let ke = (0.5 * PI * w_b).tanh() * (0.5 * PI * (w_b + s_b)).tanh();
    let ko = (0.5 * PI * w_b).tanh() / (0.5 * PI * (w_b + s_b)).tanh();

    let z_even = (30.0 * PI / er.sqrt()) * elliptic_kp_over_k(ke) * t_scale;
    let z_odd = (30.0 * PI / er.sqrt()) * elliptic_kp_over_k(ko) * t_scale;
    let (k_c, k_l) = modal_coupling_ratios(z_even, z_odd, er, er);

    DiffPairImpedance {
        z_even_ohm: z_even,
        z_odd_ohm: z_odd,
        z_diff_ohm: 2.0 * z_odd,
        z_cm_ohm: 0.5 * z_even,
        eps_eff_even: er,
        eps_eff_odd: er,
        k_c,
        k_l,
    }
}

/// Hilberg (1969) approximation of `K'(k) / K(k)` accurate to better than `1e-5` across `(0, 1)`.
fn elliptic_kp_over_k(k: f64) -> f64 {
    let k = k.clamp(1e-9, 1.0 - 1e-9);
    let kp = (1.0 - k * k).sqrt();
    if k <= std::f64::consts::FRAC_1_SQRT_2 {
        (1.0 / PI) * (2.0 * (1.0 + kp.sqrt()) / (1.0 - kp.sqrt()).max(1e-15)).ln()
    } else {
        PI / (2.0 * (1.0 + k.sqrt()) / (1.0 - k.sqrt()).max(1e-15)).ln()
    }
}

fn modal_coupling_ratios(ze: f64, zo: f64, ee_e: f64, ee_o: f64) -> (f64, f64) {
    let vp_e = C0 / ee_e.sqrt();
    let vp_o = C0 / ee_o.sqrt();
    let ce = 1.0 / (ze * vp_e);
    let co = 1.0 / (zo * vp_o);
    let le = ze / vp_e;
    let lo = zo / vp_o;
    let c_self = 0.5 * (ce + co);
    let c_m = 0.5 * (co - ce).max(0.0);
    let l_self = 0.5 * (le + lo);
    let l_m = 0.5 * (le - lo).max(0.0);
    (c_m / c_self.max(1e-18), l_m / l_self.max(1e-18))
}

// ---------------------------------------------------------------------------
// Via Parasitics & Stub Resonance
// ---------------------------------------------------------------------------

/// L0 via parasitic inductance, capacitance, and stub resonance metrics.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ViaParasitics {
    /// Via barrel self-inductance `L_via` [nH] (Goldfarb–Pucel / Johnson–Graham).
    pub l_nh: f64,
    /// Via pad-to-plane capacitance `C_via` [pF].
    pub c_pf: f64,
    /// Effective via impedance `Z_via = sqrt(L / C)` [Ω].
    pub z_via_ohm: f64,
    /// Unused via stub length [mm].
    pub stub_length_mm: f64,
    /// Quarter-wave stub notch resonance `f_stub = c / (4 * L_stub * sqrt(eps_eff))` [GHz]
    /// (`f64::INFINITY` when `stub_length_mm <= 0`).
    pub f_stub_ghz: f64,
}

/// Computes via inductance, capacitance, and quarter-wave stub resonance.
///
/// Equations:
/// - `L_via = (μ_0 * h / (2π)) * (ln(4h / d) + 1)` [H] (Johnson & Graham 1993)
/// - `C_via = 1.41 * ε_r * h_in * d_pad_in / (d_anti_in - d_pad_in)` [pF]
/// - `f_stub = c / (4 * L_stub * sqrt(ε_r))` [Hz]
pub fn via_parasitics(
    height_mm: f64,
    drill_mm: f64,
    pad_mm: f64,
    antipad_mm: f64,
    eps_r: f64,
    stub_length_mm: f64,
) -> ViaParasitics {
    let h_m = height_mm.max(0.05) * 1e-3;
    let d_m = drill_mm.max(0.05) * 1e-3;
    let l_h = (MU0 * h_m / (2.0 * PI)) * ((4.0 * h_m / d_m).max(1.01).ln() + 1.0);
    let l_nh = l_h * 1e9;

    let h_in = height_mm.max(0.05) / 25.4;
    let d1_in = pad_mm.max(drill_mm + 0.1) / 25.4;
    let d2_in = antipad_mm.max(pad_mm + 0.15) / 25.4;
    let c_pf = (1.41 * eps_r.max(1.0) * h_in * d1_in / (d2_in - d1_in)).max(0.01);
    let z_via_ohm = ((l_nh * 1e-9) / (c_pf * 1e-12)).sqrt();

    let f_stub_ghz = if stub_length_mm > 1e-3 {
        C0 / (4.0 * stub_length_mm * 1e-3 * eps_r.max(1.0).sqrt()) * 1e-9
    } else {
        f64::INFINITY
    };

    ViaParasitics {
        l_nh,
        c_pf,
        z_via_ohm,
        stub_length_mm,
        f_stub_ghz,
    }
}

// ---------------------------------------------------------------------------
// Closed-Form Weak-Coupling Crosstalk (NEXT & FEXT)
// ---------------------------------------------------------------------------

/// Closed-form coupled-line crosstalk estimate (Paul 2008).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CrosstalkResult {
    /// Near-end crosstalk ratio `NEXT` (dimensionless amplitude ratio).
    pub next_ratio: f64,
    /// Near-end crosstalk [dB] (`20 log10(NEXT)`).
    pub next_db: f64,
    /// Far-end crosstalk ratio `FEXT` (dimensionless amplitude ratio).
    pub fext_ratio: f64,
    /// Far-end crosstalk [dB] (`20 log10(|FEXT|)`).
    pub fext_db: f64,
}

/// Evaluates weak-coupling near-end (NEXT) and far-end (FEXT) crosstalk for parallel traces.
///
/// - Saturated backward coefficient `K_b = 0.25 * (k_C + k_L)`; scales linearly when `2*t_d < t_r`.
/// - Forward coefficient `K_f = 0.5 * |k_C - k_L| * (t_d / t_r)` (clamped at 0.5).
pub fn coupled_line_crosstalk(
    diff: &DiffPairImpedance,
    coupled_len_mm: f64,
    rise_time_ns: f64,
) -> CrosstalkResult {
    let eps_avg = 0.5 * (diff.eps_eff_even + diff.eps_eff_odd);
    let td_ns = (coupled_len_mm * 1e-3) * eps_avg.sqrt() / C0 * 1e9;
    let tr = rise_time_ns.max(1e-3);

    let kb_sat = 0.25 * (diff.k_c + diff.k_l);
    let next_ratio = (kb_sat * ((2.0 * td_ns) / tr).min(1.0)).clamp(1e-6, 0.5);
    let fext_ratio = (0.5 * (diff.k_c - diff.k_l).abs() * (td_ns / tr)).clamp(1e-6, 0.5);

    CrosstalkResult {
        next_ratio,
        next_db: 20.0 * next_ratio.log10(),
        fext_ratio,
        fext_db: 20.0 * fext_ratio.log10(),
    }
}

// ---------------------------------------------------------------------------
// Switching Hot-Loop Inductance & Decap Mounting Inductance
// ---------------------------------------------------------------------------

/// Rectangular loop self-inductance [nH] via Rosa / Grover (1946) formula.
///
/// `a_mm`, `b_mm`: rectangle loop side lengths [mm]; `trace_w_mm`: conductor width [mm];
/// `trace_t_mm`: conductor thickness [mm]; `h_plane_mm`: optional height above a solid copper
/// return plane [mm] (image current reduces loop inductance).
pub fn rectangular_loop_inductance_nh(
    a_mm: f64,
    b_mm: f64,
    trace_w_mm: f64,
    trace_t_mm: f64,
    h_plane_mm: Option<f64>,
) -> f64 {
    let a = a_mm.max(0.2) * 1e-3;
    let b = b_mm.max(0.2) * 1e-3;
    let gmd = 0.2235 * (trace_w_mm.max(0.1) + trace_t_mm.max(0.01)) * 1e-3;
    let diag = a.hypot(b);
    let l_free = (MU0 / PI)
        * (a * ((2.0 * a * b) / (gmd * (a + diag))).max(1.01).ln()
            + b * ((2.0 * a * b) / (gmd * (b + diag))).max(1.01).ln()
            - 2.0 * (a + b - diag)
            + 0.25 * (a + b));
    let plane_factor = match h_plane_mm {
        Some(h) if h > 0.0 => {
            // Image-plane reduction factor: tight plane coupling significantly lowers loop L.
            let r = (h * 1e-3) / (0.5 * (a + b));
            (1.0 - (-2.2 * r).exp()).clamp(0.25, 1.0)
        }
        _ => 1.0,
    };
    (l_free * plane_factor * 1e9).max(0.1)
}

/// Estimates decoupling capacitor mounting inductance [nH] (pad-to-via traces + pair of vias to plane).
pub fn decap_mounting_inductance_nh(
    pad_to_via_mm: f64,
    trace_w_mm: f64,
    plane_depth_mm: f64,
    via_drill_mm: f64,
    via_pitch_mm: f64,
) -> f64 {
    // 1. Pair of short pad-to-via microstrip traces over reference plane using exact air-line
    //    inductance per unit length `L_trace = Z_01(w/h) / c_0` (Hammerstad & Jensen 1980).
    let u_tr = (trace_w_mm.max(0.1) / plane_depth_mm.max(0.05)).max(0.05);
    let l_trace_per_m = microstrip_z01(u_tr) / C0;
    let l_traces_nh = 2.0 * pad_to_via_mm.max(0.0) * 1e-3 * l_trace_per_m * 1e9;
    // 2. Pair of opposite-current vias separated by `via_pitch_mm`: L_loop = (μ_0 h / π) ln(s / r_via).
    let h_m = plane_depth_mm.max(0.05) * 1e-3;
    let r_v = 0.5 * via_drill_mm.max(0.1) * 1e-3;
    let s_v = via_pitch_mm.max(via_drill_mm * 1.5) * 1e-3;
    let l_vias_nh = (MU0 * h_m / PI) * (s_v / r_v).max(1.1).ln() * 1e9;
    (l_traces_nh + l_vias_nh).max(0.1)
}

// ---------------------------------------------------------------------------
// Board-Level L0 Evaluation & Rule Library
// ---------------------------------------------------------------------------

/// Metadata for a physics-backed PCB rule.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RuleDef {
    pub id: &'static str,
    pub title: &'static str,
    pub unit: &'static str,
    pub physics: &'static str,
    pub reference: &'static str,
}

/// Complete L0 rule library mapping layout rules to physics KPIs and open references.
pub fn rule_library() -> &'static [RuleDef] {
    &[
        RuleDef {
            id: "stackup_ref_plane",
            title: "Signal layer adjacent reference plane",
            unit: "count",
            physics: "Every high-speed signal layer requires an adjacent continuous reference plane to bound return-current loop inductance and radiated emissions.",
            reference: "Ott, Electromagnetic Compatibility Engineering (2009), Ch. 16",
        },
        RuleDef {
            id: "return_path_split",
            title: "Trace crossing reference-plane gap/split",
            unit: "count",
            physics: "Crossing a slot in the reference plane forces return current around the gap, adding series loop inductance and strong common-mode radiation.",
            reference: "Paul, Introduction to Electromagnetic Compatibility (2006), Ch. 11",
        },
        RuleDef {
            id: "stitching_via_dist",
            title: "Layer-transition return stitching via distance",
            unit: "mm",
            physics: "When a signal changes reference planes, displacement current must transition through a nearby stitching via or decap to prevent cavity excitation.",
            reference: "Bogatin, Signal and Power Integrity – Simplified (2018)",
        },
        RuleDef {
            id: "trace_impedance_err",
            title: "Characteristic / differential impedance error",
            unit: "%",
            physics: "Impedance mismatch produces reflection coefficient Γ = (Z_L - Z_0)/(Z_L + Z_0), closing eye diagrams and increasing ISI.",
            reference: "Hammerstad & Jensen (IEEE MTT-S 1980); Kirschning & Jansen (IEEE MTT 1984); Wadell (1991)",
        },
        RuleDef {
            id: "trace_temp_rise",
            title: "Trace Joule heating temperature rise ΔT",
            unit: "K",
            physics: "Steady-state trace heating balances I²R(T) Joule loss against laminate conduction and surface convection.",
            reference: "Open copper trace ampacity empirical fit; Onderdonk copper fusing equation",
        },
        RuleDef {
            id: "via_stub_resonance",
            title: "Via stub quarter-wave resonance",
            unit: "GHz",
            physics: "An unused through-via stub acts as an open-circuited transmission line creating a deep insertion-loss notch at f = c/(4 L_stub √ε_eff).",
            reference: "Goldfarb & Pucel (IEEE MGWL 1991); Johnson & Graham (1993)",
        },
        RuleDef {
            id: "crosstalk_max",
            title: "Coupled-line NEXT/FEXT crosstalk",
            unit: "dB",
            physics: "Mutual capacitance C_m and mutual inductance L_m couple energy between adjacent traces proportional to coupled length and edge rate.",
            reference: "Paul, Analysis of Multiconductor Transmission Lines (2008)",
        },
        RuleDef {
            id: "hot_loop_inductance",
            title: "Switching power hot-loop inductance",
            unit: "nH",
            physics: "High di/dt in buck/boost input switching loops creates voltage overshoot V = L_loop · di/dt and magnetic dipole EMI.",
            reference: "Grover, Inductance Calculations (1946); Ott (2009)",
        },
        RuleDef {
            id: "decap_mount_inductance",
            title: "Decoupling capacitor mounting inductance",
            unit: "nH",
            physics: "Pad-to-via trace and via barrel inductance dominate high-frequency ESL and lower the self-resonant frequency of bypass capacitors.",
            reference: "Smith & Bogatin, Principles of Power Integrity for PDN Design (2017)",
        },
        RuleDef {
            id: "mixed_signal_separation",
            title: "Analog/digital aggressor-to-victim separation",
            unit: "mm",
            physics: "Close proximity or shared return paths between fast digital I/O and sensitive analog ADC/DAC nets inject switching noise into the analog noise floor.",
            reference: "Ott, Electromagnetic Compatibility Engineering (2009), Ch. 17",
        },
    ]
}

/// Summary of a single L0 check finding.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct L0CheckItem {
    pub rule_id: String,
    pub target: String,
    pub value: f64,
    pub threshold: f64,
    pub unit: String,
    pub passed: bool,
    pub location_mm: Option<Point2>,
    pub detail: String,
}

/// Aggregate L0 evaluation report for a board.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct L0Report {
    pub signal_layers_without_ref_plane: Vec<String>,
    pub plane_split_crossings: usize,
    pub missing_stitching_vias: usize,
    pub max_impedance_error_pct: f64,
    pub max_trace_dt_k: f64,
    pub min_via_stub_ghz: f64,
    pub worst_crosstalk_db: f64,
    pub hot_loop_inductance_nh: f64,
    pub worst_decap_mount_nh: f64,
    pub min_analog_digital_sep_mm: f64,
    pub checks: Vec<L0CheckItem>,
}

/// Runs the complete L0 (<10 ms) evaluator suite on `board` against `intent`.
pub fn evaluate_l0(
    board: &BoardModel,
    intent: &DesignIntent,
    net_filter: Option<&[String]>,
) -> L0Report {
    let mut rep = L0Report {
        min_via_stub_ghz: f64::INFINITY,
        worst_crosstalk_db: -120.0,
        min_analog_digital_sep_mm: f64::INFINITY,
        ..Default::default()
    };

    let allow_net = |net: &str| -> bool {
        match net_filter {
            Some(list) if !list.is_empty() => list.iter().any(|x| x == net),
            _ => true,
        }
    };

    // 1. Stackup check: every signal layer must have an adjacent reference plane.
    for (_, l) in board.stackup.copper_layers() {
        if l.kind == LayerKind::Signal && board.stackup.adjacent_reference_plane(&l.name).is_none() {
            rep.signal_layers_without_ref_plane.push(l.name.clone());
            rep.checks.push(L0CheckItem {
                rule_id: "stackup_ref_plane".into(),
                target: l.name.clone(),
                value: 0.0,
                threshold: 1.0,
                unit: "planes".into(),
                passed: false,
                location_mm: None,
                detail: format!("Signal layer '{}' has no adjacent continuous reference plane.", l.name),
            });
        }
    }
    if rep.signal_layers_without_ref_plane.is_empty() {
        rep.checks.push(L0CheckItem {
            rule_id: "stackup_ref_plane".into(),
            target: "stackup".into(),
            value: 1.0,
            threshold: 1.0,
            unit: "planes".into(),
            passed: true,
            location_mm: None,
            detail: "Every signal layer has an adjacent reference plane.".into(),
        });
    }

    // 2. Return-path split crossings: check midpoints & quarter-points of each track against
    //    zones on its adjacent reference plane.
    for tr in &board.tracks {
        if !allow_net(&tr.net) || tr.net.is_empty() {
            continue;
        }
        let Some((ref_layer, _, _, _)) = board.stackup.adjacent_reference_plane(&tr.layer) else {
            continue;
        };
        let ref_zones: Vec<_> = board.zones.iter().filter(|z| z.layer == ref_layer).collect();
        if ref_zones.is_empty() {
            continue;
        }
        let samples = [0.2, 0.5, 0.8];
        let mut crossed = false;
        let mut cross_pt = tr.midpoint_mm();
        for &alpha in &samples {
            let p = [
                tr.start_mm[0] + alpha * (tr.end_mm[0] - tr.start_mm[0]),
                tr.start_mm[1] + alpha * (tr.end_mm[1] - tr.start_mm[1]),
            ];
            if !ref_zones.iter().any(|z| z.contains_point(p)) {
                crossed = true;
                cross_pt = p;
                break;
            }
        }
        if crossed {
            rep.plane_split_crossings += 1;
            rep.checks.push(L0CheckItem {
                rule_id: "return_path_split".into(),
                target: tr.net.clone(),
                value: 1.0,
                threshold: 0.0,
                unit: "crossings".into(),
                passed: false,
                location_mm: Some(cross_pt),
                detail: format!(
                    "Track on '{}' (net '{}') crosses a gap/split on reference plane '{}'.",
                    tr.layer, tr.net, ref_layer
                ),
            });
        }
    }

    // 3. Stitching-via check: every signal via transitioning layers should have a ground/power
    //    stitching via within `intent.max_stitch_via_dist_mm`.
    let gnd_vias: Vec<&Via> = board
        .vias
        .iter()
        .filter(|v| {
            let u = v.net.to_ascii_uppercase();
            u.contains("GND") || u.contains("VSS")
        })
        .collect();
    for v in &board.vias {
        if !allow_net(&v.net) {
            continue;
        }
        let u = v.net.to_ascii_uppercase();
        if u.contains("GND") || u.contains("VSS") || u.contains("VDD") || u.contains("VCC") || u.contains("PWR") {
            continue;
        }
        let nearest = gnd_vias
            .iter()
            .map(|gv| (gv.pos_mm[0] - v.pos_mm[0]).hypot(gv.pos_mm[1] - v.pos_mm[1]))
            .fold(f64::INFINITY, f64::min);
        if nearest > intent.max_stitch_via_dist_mm {
            rep.missing_stitching_vias += 1;
            rep.checks.push(L0CheckItem {
                rule_id: "stitching_via_dist".into(),
                target: v.net.clone(),
                value: if nearest.is_finite() { nearest } else { 999.0 },
                threshold: intent.max_stitch_via_dist_mm,
                unit: "mm".into(),
                passed: false,
                location_mm: Some(v.pos_mm),
                detail: format!(
                    "Signal via on '{}' has nearest GND stitching via at {:.2} mm (limit {:.2} mm).",
                    v.net,
                    if nearest.is_finite() { nearest } else { 999.0 },
                    intent.max_stitch_via_dist_mm
                ),
            });
        }
        // Check via stub resonance for through vias used by top/inner transitions.
        let total_h = board.stackup.total_thickness_mm().max(0.8);
        let stub_mm = if v.kind == super::board::ViaKind::Through {
            0.35 * total_h
        } else {
            0.0
        };
        let vp = via_parasitics(total_h, v.drill_mm, v.size_mm, v.effective_antipad_mm(), 4.2, stub_mm);
        rep.min_via_stub_ghz = rep.min_via_stub_ghz.min(vp.f_stub_ghz);
    }

    // 4. Trace impedance and ampacity checks per net.
    for net in &board.nets {
        if !allow_net(&net.name) || net.is_ground {
            continue;
        }
        let tracks: Vec<&Track> = board.tracks.iter().filter(|t| t.net == net.name).collect();
        if tracks.is_empty() {
            continue;
        }
        let tr0 = tracks[0];
        let layer_t = board
            .stackup
            .layers
            .iter()
            .find(|l| l.name == tr0.layer)
            .map(|l| l.thickness_mm)
            .unwrap_or(0.035);
        let is_ext = board.stackup.is_outer_copper(&tr0.layer);
        let ref_plane = board.stackup.adjacent_reference_plane(&tr0.layer);

        let nc_intent = intent
            .net_classes
            .iter()
            .find(|nc| nc.class_name == net.class);
        let i_op = nc_intent
            .map(|nc| nc.max_current_a)
            .unwrap_or(if net.is_power { 2.0 } else { 0.1 });

        let amp = trace_ampacity(
            &TraceAmpacityInput {
                width_mm: tr0.width_mm,
                thickness_mm: layer_t,
                is_external: is_ext,
                board_thickness_mm: board.stackup.total_thickness_mm().max(0.8),
                has_adjacent_plane: ref_plane.is_some(),
                ambient_c: intent.ambient_c,
            },
            i_op,
            intent.max_trace_dt_k,
            None,
        );
        rep.max_trace_dt_k = rep.max_trace_dt_k.max(amp.delta_t_k);
        if amp.delta_t_k > intent.max_trace_dt_k {
            rep.checks.push(L0CheckItem {
                rule_id: "trace_temp_rise".into(),
                target: net.name.clone(),
                value: amp.delta_t_k,
                threshold: intent.max_trace_dt_k,
                unit: "K".into(),
                passed: false,
                location_mm: Some(tr0.midpoint_mm()),
                detail: format!(
                    "Net '{}' (w={:.2} mm) at {:.2} A reaches ΔT = {:.1} K (limit {:.1} K).",
                    net.name, tr0.width_mm, i_op, amp.delta_t_k, intent.max_trace_dt_k
                ),
            });
        }

        // Impedance check for controlled-impedance nets.
        if let Some((_, h_mm, er, _)) = ref_plane
            && let Some(nci) = nc_intent
        {
            if let Some(target_zdiff) = nci.zdiff_ohm
                && let Some(partner) = &net.diff_pair_partner
                && net.name < *partner
            {
                let partner_tracks: Vec<&Track> =
                    board.tracks.iter().filter(|t| t.net == *partner && t.layer == tr0.layer).collect();
                if let Some(pt) = partner_tracks.first() {
                    let center_dist = segment_distance(tr0.start_mm, tr0.end_mm, pt.start_mm, pt.end_mm);
                    let edge_gap = (center_dist - 0.5 * (tr0.width_mm + pt.width_mm)).max(0.05);
                    let dp = if is_ext {
                        diff_microstrip_kirschning_jansen(tr0.width_mm, edge_gap, h_mm, layer_t, er, 1.0e9)
                    } else {
                        diff_stripline_cohn(tr0.width_mm, edge_gap, 2.0 * h_mm + layer_t, layer_t, er)
                    };
                    let err_pct = 100.0 * (dp.z_diff_ohm - target_zdiff).abs() / target_zdiff.max(1.0);
                    rep.max_impedance_error_pct = rep.max_impedance_error_pct.max(err_pct);
                    rep.checks.push(L0CheckItem {
                        rule_id: "trace_impedance_err".into(),
                        target: format!("{}/{}", net.name, partner),
                        value: err_pct,
                        threshold: nci.z_tol_pct,
                        unit: "%".into(),
                        passed: err_pct <= nci.z_tol_pct,
                        location_mm: Some(tr0.midpoint_mm()),
                        detail: format!(
                            "Diff pair {}/{}: Z_diff = {:.1} Ω vs target {:.1} Ω ({:.1}% error).",
                            net.name, partner, dp.z_diff_ohm, target_zdiff, err_pct
                        ),
                    });
                }
            } else if let Some(target_z0) = nci.z0_ohm
                && net.is_high_speed
            {
                let imp = if is_ext {
                    microstrip_hammerstad_jansen(tr0.width_mm, h_mm, layer_t, er, 1.0e9)
                } else {
                    stripline_wheeler(tr0.width_mm, 2.0 * h_mm + layer_t, layer_t, er)
                };
                let err_pct = 100.0 * (imp.z0_ohm - target_z0).abs() / target_z0.max(1.0);
                rep.max_impedance_error_pct = rep.max_impedance_error_pct.max(err_pct);
                rep.checks.push(L0CheckItem {
                    rule_id: "trace_impedance_err".into(),
                    target: net.name.clone(),
                    value: err_pct,
                    threshold: nci.z_tol_pct,
                    unit: "%".into(),
                    passed: err_pct <= nci.z_tol_pct,
                    location_mm: Some(tr0.midpoint_mm()),
                    detail: format!(
                        "Net '{}': Z_0 = {:.1} Ω vs target {:.1} Ω ({:.1}% error).",
                        net.name, imp.z0_ohm, target_z0, err_pct
                    ),
                });
            }
        }
    }

    // 5. Coupled-line crosstalk between distinct signal tracks on the same layer.
    for i in 0..board.tracks.len() {
        let a = &board.tracks[i];
        if a.net.is_empty() || !allow_net(&a.net) {
            continue;
        }
        let net_a = board.nets.iter().find(|n| n.name == a.net);
        if net_a.is_some_and(|n| n.is_ground || n.is_power) {
            continue;
        }
        for b in &board.tracks[(i + 1)..] {
            if b.layer != a.layer || b.net == a.net || b.net.is_empty() {
                continue;
            }
            if net_a.and_then(|n| n.diff_pair_partner.as_deref()) == Some(b.net.as_str()) {
                continue;
            }
            let dist = segment_distance(a.start_mm, a.end_mm, b.start_mm, b.end_mm);
            let gap = dist - 0.5 * (a.width_mm + b.width_mm);
            if gap > 3.0 || gap <= 0.01 {
                continue;
            }
            if let Some((_, h_mm, er, _)) = board.stackup.adjacent_reference_plane(&a.layer) {
                let is_ext = board.stackup.is_outer_copper(&a.layer);
                let w_avg = 0.5 * (a.width_mm + b.width_mm);
                let dp = if is_ext {
                    diff_microstrip_kirschning_jansen(w_avg, gap, h_mm, 0.035, er, 1.0e9)
                } else {
                    diff_stripline_cohn(w_avg, gap, 2.0 * h_mm + 0.035, 0.035, er)
                };
                let coupled_len = a.length_mm().min(b.length_mm());
                let xtalk = coupled_line_crosstalk(&dp, coupled_len, 0.5);
                let worst = xtalk.next_db.max(xtalk.fext_db);
                if worst > rep.worst_crosstalk_db {
                    rep.worst_crosstalk_db = worst;
                }
                if worst > -30.0 {
                    rep.checks.push(L0CheckItem {
                        rule_id: "crosstalk_max".into(),
                        target: format!("{}<->{}", a.net, b.net),
                        value: worst,
                        threshold: -30.0,
                        unit: "dB".into(),
                        passed: false,
                        location_mm: Some(a.midpoint_mm()),
                        detail: format!(
                            "Coupled tracks '{}' and '{}' (gap {:.2} mm, len {:.1} mm): NEXT {:.1} dB, FEXT {:.1} dB.",
                            a.net, b.net, gap, coupled_len, xtalk.next_db, xtalk.fext_db
                        ),
                    });
                }
            }
        }
    }

    // 6. Decoupling capacitor mounting inductance (capacitors `C*` connected to power + GND).
    let plane_depth = board
        .stackup
        .adjacent_reference_plane("F.Cu")
        .map(|(_, h, _, _)| h)
        .unwrap_or(0.2);
    for fp in &board.footprints {
        if !fp.refdes.starts_with('C') {
            continue;
        }
        let has_gnd = fp.pads.iter().any(|p| p.net.to_ascii_uppercase().contains("GND"));
        let has_pwr = fp.pads.iter().any(|p| {
            let u = p.net.to_ascii_uppercase();
            u.contains("VDD") || u.contains("VCC") || u.contains("3V3") || u.contains("5V") || u.contains("PWR")
        });
        if has_gnd && has_pwr {
            let mut max_dist = 0.0_f64;
            for pad in &fp.pads {
                let d_via = board
                    .vias
                    .iter()
                    .filter(|v| v.net == pad.net)
                    .map(|v| (v.pos_mm[0] - pad.pos_mm[0]).hypot(v.pos_mm[1] - pad.pos_mm[1]))
                    .fold(f64::INFINITY, f64::min);
                if d_via.is_finite() {
                    max_dist = max_dist.max(d_via);
                } else {
                    max_dist = max_dist.max(4.0);
                }
            }
            let l_mount = decap_mounting_inductance_nh(max_dist, 0.35, plane_depth, 0.3, 1.2);
            rep.worst_decap_mount_nh = rep.worst_decap_mount_nh.max(l_mount);
            if l_mount > intent.max_decap_mount_nh {
                rep.checks.push(L0CheckItem {
                    rule_id: "decap_mount_inductance".into(),
                    target: fp.refdes.clone(),
                    value: l_mount,
                    threshold: intent.max_decap_mount_nh,
                    unit: "nH".into(),
                    passed: false,
                    location_mm: Some(fp.pos_mm),
                    detail: format!(
                        "Decap '{}' mounting inductance {:.2} nH (pad-to-via {:.2} mm, limit {:.2} nH).",
                        fp.refdes, l_mount, max_dist, intent.max_decap_mount_nh
                    ),
                });
            }
        }
    }

    // 7. Switching hot-loop inductance estimate for power converter / VRM footprints.
    let mut power_pts: Vec<Point2> = Vec::new();
    for fp in &board.footprints {
        let u = fp.value.to_ascii_uppercase();
        if u.contains("BUCK") || u.contains("VRM") || u.contains("MOSFET") || u.contains("SW") {
            power_pts.push(fp.pos_mm);
        }
    }
    if let Some(p0) = power_pts.first() {
        let nearest_cap = board
            .footprints
            .iter()
            .filter(|fp| fp.refdes.starts_with('C'))
            .map(|fp| (fp.pos_mm[0] - p0[0]).hypot(fp.pos_mm[1] - p0[1]))
            .fold(f64::INFINITY, f64::min);
        let loop_span = if nearest_cap.is_finite() {
            nearest_cap.clamp(2.0, 40.0)
        } else {
            8.0
        };
        rep.hot_loop_inductance_nh =
            rectangular_loop_inductance_nh(loop_span, 0.5 * loop_span, 1.0, 0.035, Some(plane_depth));
        if rep.hot_loop_inductance_nh > intent.max_hot_loop_nh {
            rep.checks.push(L0CheckItem {
                rule_id: "hot_loop_inductance".into(),
                target: "switching_hot_loop".into(),
                value: rep.hot_loop_inductance_nh,
                threshold: intent.max_hot_loop_nh,
                unit: "nH".into(),
                passed: false,
                location_mm: Some(*p0),
                detail: format!(
                    "Switching hot-loop inductance ≈ {:.2} nH (span {:.1} mm, limit {:.1} nH).",
                    rep.hot_loop_inductance_nh, loop_span, intent.max_hot_loop_nh
                ),
            });
        }
    }

    // 8. Mixed-signal analog-to-digital separation check.
    let analog_tracks: Vec<&Track> = board
        .tracks
        .iter()
        .filter(|t| board.nets.iter().any(|n| n.name == t.net && n.is_analog))
        .collect();
    let hs_tracks: Vec<&Track> = board
        .tracks
        .iter()
        .filter(|t| board.nets.iter().any(|n| n.name == t.net && n.is_high_speed))
        .collect();
    let min_sep_req = intent
        .zones
        .iter()
        .find(|z| z.kind == FunctionalZoneKind::Analog)
        .map(|z| z.min_separation_mm)
        .unwrap_or(5.0);
    for at in &analog_tracks {
        for ht in &hs_tracks {
            let d = segment_distance(at.start_mm, at.end_mm, ht.start_mm, ht.end_mm)
                .min(point_to_segment_distance(at.midpoint_mm(), ht.start_mm, ht.end_mm));
            rep.min_analog_digital_sep_mm = rep.min_analog_digital_sep_mm.min(d);
            if d < min_sep_req {
                rep.checks.push(L0CheckItem {
                    rule_id: "mixed_signal_separation".into(),
                    target: format!("{}/{}", at.net, ht.net),
                    value: d,
                    threshold: min_sep_req,
                    unit: "mm".into(),
                    passed: false,
                    location_mm: Some(at.midpoint_mm()),
                    detail: format!(
                        "Analog net '{}' is {:.2} mm from high-speed net '{}' (minimum {:.1} mm).",
                        at.net, d, ht.net, min_sep_req
                    ),
                });
            }
        }
    }

    rep
}
