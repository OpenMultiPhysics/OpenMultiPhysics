//! Wankel rotary engine rotor kinematics, geometry, porting, and combustion helpers.
//!
//! Equations follow Kenichi Yamamoto, *Rotary Engine* (1981, Ch. 2–3), Heywood, *Internal
//! Combustion Engine Fundamentals* (2018), and Woschni (1967, SAE 670931) adapted for Wankel
//! chamber geometry.

use super::net::Comb;
use std::f64::consts::PI;

/// 8-point Gauss–Legendre nodes on `[-1, 1]`.
const GL_X: [f64; 8] = [
    -0.9602898564975363,
    -0.7966664774136267,
    -0.5255324099163290,
    -0.1834346424956498,
    0.1834346424956498,
    0.5255324099163290,
    0.7966664774136267,
    0.9602898564975363,
];

/// 8-point Gauss–Legendre weights on `[-1, 1]`.
const GL_W: [f64; 8] = [
    0.1012285362903763,
    0.2223810344533745,
    0.3137066458778873,
    0.3626837833783620,
    0.3626837833783620,
    0.3137066458778873,
    0.2223810344533745,
    0.1012285362903763,
];

/// Stationary 2-lobe peritrochoid housing contour `(u, v)` [m] for generating parameter `nu` in `[0, 2π)`.
///
/// Major axis along `u` (`±(R + e)`), minor axis pinches along `v` (`±(R - e)`).
#[inline]
pub fn epitrochoid_point(e: f64, r_gen: f64, nu: f64) -> [f64; 2] {
    [r_gen * nu.cos() + e * (3.0 * nu).cos(), r_gen * nu.sin() + e * (3.0 * nu).sin()]
}

/// Samples `n` CCW points along the stationary 2-lobe epitrochoid housing bore (`r_offset` radial clearance).
///
/// Maps `(u, v) -> (-v, u)` so the minor-axis combustion pinch sits at `-Y`, overlap pinch at `+Y`,
/// and major lobes along `±Z` (matches the 3D assembly coordinates).
pub fn epitrochoid_housing_points(e: f64, r_gen: f64, r_offset: f64, n: usize) -> Vec<[f64; 2]> {
    let n = n.max(24);
    (0..n)
        .map(|i| {
            let nu = 2.0 * PI * i as f64 / n as f64;
            let [u, v] = epitrochoid_point(e, r_gen + r_offset, nu);
            [-v, u]
        })
        .collect()
}

/// Exact Yamamoto inner-envelope rotor flank point in the rotor body frame (apexes at `0, 2π/3, 4π/3`).
///
/// `phi` in `[0, 2π]` sweeps all three flanks seamlessly (since `sin(3φ/2)` flips sign on flank 1/2,
/// we evaluate modulo `2π/3` and rotate by `2πk/3` for symmetry).
#[inline]
pub fn inner_envelope_point(e: f64, r_gen: f64, phi_total: f64) -> [f64; 2] {
    let third = 2.0 * PI / 3.0;
    let k = (phi_total / third).floor() as i32;
    let phi = phi_total - (k as f64) * third;
    let arg = (-(3.0 * e / r_gen) * (1.5 * phi).cos()).clamp(-1.0, 1.0);
    let beta = -0.5 * phi + arg.acos();
    let xr = r_gen * phi.cos() + e * (3.0 * phi + beta).cos() - e * beta.cos();
    let yr = r_gen * phi.sin() + e * (3.0 * phi + beta).sin() - e * beta.sin();
    let ang = (k as f64) * third;
    let (s, c) = ang.sin_cos();
    [c * xr - s * yr, s * xr + c * yr]
}

/// Samples `n` CCW points along the triangular Reuleaux rotor outer flank profile (with optional radial
/// shrinkage `clearance` for clean CAD visual clearance).
pub fn rotor_flank_points(e: f64, r_gen: f64, clearance: f64, n: usize) -> Vec<[f64; 2]> {
    let n_per_flank = (n / 3).max(8);
    let mut pts = Vec::with_capacity(3 * n_per_flank);
    let third = 2.0 * PI / 3.0;
    for k in 0..3 {
        let ang = (k as f64) * third;
        let (sa, ca) = ang.sin_cos();
        for i in 0..n_per_flank {
            let phi = third * (i as f64) / (n_per_flank as f64);
            let arg = (-(3.0 * e / r_gen) * (1.5 * phi).cos()).clamp(-1.0, 1.0);
            let beta = -0.5 * phi + arg.acos();
            let xr = r_gen * phi.cos() + e * (3.0 * phi + beta).cos() - e * beta.cos();
            let yr = r_gen * phi.sin() + e * (3.0 * phi + beta).sin() - e * beta.sin();
            let r = xr.hypot(yr).max(1e-9);
            let scale = ((r - clearance) / r).max(0.1);
            let (xs, ys) = (xr * scale, yr * scale);
            pts.push([ca * xs - sa * ys, sa * xs + ca * ys]);
        }
    }
    pts
}

/// Exact bare Yamamoto inner-envelope flank arc length [m] via 200-segment Simpson/trapezoidal sum.
pub fn compute_flank_length(e: f64, r_gen: f64) -> f64 {
    let n = 200usize;
    let third = 2.0 * PI / 3.0;
    let mut len = 0.0;
    let mut prev = inner_envelope_point(e, r_gen, 0.0);
    for i in 1..=n {
        let phi = third * (i as f64) / (n as f64);
        let cur = inner_envelope_point(e, r_gen, phi);
        len += (cur[0] - prev[0]).hypot(cur[1] - prev[1]);
        prev = cur;
    }
    len
}

/// Yamamoto Wankel rotor geometric parameters and exact kinematic/surface-area methods.
#[derive(Clone, Debug)]
pub struct RotaryGeom {
    /// Eccentricity `e` [m]
    pub e: f64,
    /// Generating radius `R` [m]
    pub r_gen: f64,
    /// Housing axial width `B` [m]
    pub width: f64,
    /// Geometric compression ratio `r_c` (> 1)
    pub rc: f64,
    /// Swept displacement per chamber face `V_d = 3 sqrt(3) e R B` [m³]
    pub vd: f64,
    /// Clearance volume `V_c = V_d / (r_c - 1)` [m³]
    pub vc: f64,
    /// Equivalent circular bore `sqrt(4 V_d / (pi B))` [m] for Woschni correlation
    pub d_eq: f64,
    /// Bare inner-envelope rotor flank arc length [m]
    pub l_flank: f64,
}

impl RotaryGeom {
    pub fn new(e: f64, r_gen: f64, width: f64, rc: f64) -> Self {
        let vd = 3.0 * 3.0_f64.sqrt() * e * r_gen * width;
        let vc = vd / (rc - 1.0);
        let d_eq = (4.0 * vd / (PI * width)).sqrt();
        let l_flank = compute_flank_length(e, r_gen);
        RotaryGeom { e, r_gen, width, rc, vd, vc, d_eq, l_flank }
    }

    /// Chamber volume `V(alpha)` [m³] and `dV/dtheta_e` [m³/rad] for local cycle angle `alpha_rad` [rad].
    #[inline]
    pub fn vol_dv(&self, alpha_rad: f64) -> (f64, f64) {
        let a23 = (2.0 / 3.0) * alpha_rad;
        let (s, c) = a23.sin_cos();
        let v = self.vc + 0.5 * self.vd * (1.0 - c);
        let dv_dth = (self.vd / 3.0) * s;
        (v, dv_dth)
    }

    /// Peripheral epitrochoid wall arc length [m] spanned by one chamber at `alpha_rad` via 8-pt Gauss–Legendre.
    #[inline]
    pub fn housing_arc_length(&self, alpha_rad: f64) -> f64 {
        let a0 = PI / 6.0 + alpha_rad / 3.0;
        let a1 = 5.0 * PI / 6.0 + alpha_rad / 3.0;
        let mid = 0.5 * (a0 + a1);
        let half = 0.5 * (a1 - a0);
        let c0 = self.r_gen * self.r_gen + 9.0 * self.e * self.e;
        let c1 = 6.0 * self.r_gen * self.e;
        let mut s = 0.0;
        for (&xi, &wi) in GL_X.iter().zip(GL_W.iter()) {
            let nu = mid + half * xi;
            s += wi * (c0 + c1 * (2.0 * nu).cos()).max(0.0).sqrt();
        }
        half * s
    }

    /// Total chamber heat-transfer surface area [m²] (two flat side plates + epitrochoid wall + rotor flank).
    #[inline]
    pub fn surface_area(&self, alpha_rad: f64, v_ch: f64) -> f64 {
        let l_h = self.housing_arc_length(alpha_rad);
        2.0 * v_ch / self.width + self.width * (l_h + self.l_flank)
    }
}

/// Intake or exhaust port geometry and timing over the `1080°` eccentric-shaft chamber cycle.
#[derive(Clone, Debug)]
pub struct PortDef {
    /// Opening angle in `[-540, 540)` [deg e-shaft]
    pub open: f64,
    /// Closing angle in `[-540, 540)` [deg e-shaft]
    pub close: f64,
    /// Maximum geometric port flow area [m²]
    pub area: f64,
    /// Discharge coefficient `C_d` [-]
    pub cd: f64,
    /// Raised-cosine apex-seal sweep ramp duration [deg e-shaft]
    pub ramp: f64,
}

impl PortDef {
    pub fn peripheral_intake(area: f64, cd: f64) -> Self {
        PortDef { open: 475.0, close: -195.0, area, cd, ramp: 30.0 }
    }
    pub fn peripheral_exhaust(area: f64, cd: f64) -> Self {
        PortDef { open: 195.0, close: -470.0, area, cd, ramp: 30.0 }
    }
    pub fn side_intake(area: f64, cd: f64) -> Self {
        PortDef { open: 528.0, close: -220.0, area, cd, ramp: 25.0 }
    }
    pub fn side_exhaust(area: f64, cd: f64) -> Self {
        PortDef { open: 205.0, close: -528.0, area, cd, ramp: 25.0 }
    }

    /// Dimensionless opening fraction `[0, 1]` at chamber cycle angle `alpha_deg` in `[-540, 540)`.
    #[inline]
    pub fn open_frac(&self, alpha_deg: f64) -> f64 {
        let dur = (self.close - self.open).rem_euclid(1080.0);
        let pos = (alpha_deg - self.open).rem_euclid(1080.0);
        if dur <= 0.0 || pos >= dur {
            return 0.0;
        }
        let r = self.ramp.min(0.45 * dur);
        if r > 0.0 && pos < r {
            0.5 * (1.0 - (PI * pos / r).cos())
        } else if r > 0.0 && pos > dur - r {
            0.5 * (1.0 - (PI * (dur - pos) / r).cos())
        } else {
            1.0
        }
    }

    /// Effective flow area `C_d * A(alpha)` [m²].
    #[inline]
    pub fn eff_area(&self, alpha_deg: f64) -> f64 {
        self.cd * self.area * self.open_frac(alpha_deg)
    }
}

/// Per-chamber thermodynamic and combustion state inside a [`RotaryRotor`].
#[derive(Clone, Debug)]
pub struct RotaryChamber {
    /// Index of this chamber's volume in `Runtime::vols`
    pub vol: usize,
    /// Local cycle angle [deg] in `[-540, 540)` from end of previous step
    pub alpha_prev: f64,
    /// Fuel species masses `(species_idx, m0)` latched at start of combustion
    pub burn: Vec<(usize, f64)>,
    /// Current burned mass fraction `x_b` in `[0, 1]`
    pub xb: f64,
    /// True while Wiebe combustion is active
    pub burning: bool,
    /// True once combustion has started in the current closed cycle (Woschni term)
    pub comb_seen: bool,
    /// Latched leading / trailing start-of-combustion angles [deg] for Spark ignition mode
    pub soc_l: Option<f64>,
    pub soc_t: Option<f64>,
    /// Burn duration [deg e-shaft] latched for current cycle
    pub dur_burn: f64,
    /// Closed reference `(p, V, T)` latched at intake port closing (IPC)
    pub ivc: Option<(f64, f64, f64)>,
    /// Instantaneous heat release rate [W]
    pub q_rate: f64,
    /// Instantaneous Woschni heat-transfer coefficient [W/(m²·K)]
    pub h_coef: f64,
    /// Instantaneous wall heat rate into gas [W]
    pub q_wall: f64,
    // ---- cycle integration accumulators
    pub cyc_work: f64,
    /// High-pressure (compression + expansion, `-270° <= alpha <= 270°`) indicated work [J]
    pub cyc_work_gross: f64,
    /// Gas-exchange (pumping, `|alpha| > 270°`) indicated work [J]
    pub cyc_work_pump: f64,
    pub cyc_fric: f64,
    pub cyc_fuel: f64,
    pub cyc_supplied: f64,
    pub cyc_pmax: (f64, f64),
    pub cyc_ca10: Option<f64>,
    pub cyc_ca50: Option<f64>,
    pub cyc_ca90: Option<f64>,
    /// Cumulative combustion heat release trace `(alpha_deg, Q_cum [J])` within current cycle
    pub cyc_q_trace: Vec<(f64, f64)>,
    /// Peak pressure rise rate `max(dp/dtheta)` [bar/deg] within current cycle
    pub cyc_dp_dtheta_max: f64,
    /// Previous `(alpha_deg, p [Pa])` sample for finite-difference `dp/dtheta`
    pub cyc_p_prev: Option<(f64, f64)>,
    pub cycles: usize,
}

impl RotaryChamber {
    pub fn new(vol: usize, alpha0: f64) -> Self {
        RotaryChamber {
            vol,
            alpha_prev: alpha0,
            burn: vec![],
            xb: 0.0,
            burning: false,
            comb_seen: false,
            soc_l: None,
            soc_t: None,
            dur_burn: 68.0,
            ivc: None,
            q_rate: 0.0,
            h_coef: 0.0,
            q_wall: 0.0,
            cyc_work: 0.0,
            cyc_work_gross: 0.0,
            cyc_work_pump: 0.0,
            cyc_fric: 0.0,
            cyc_fuel: 0.0,
            cyc_supplied: 0.0,
            cyc_pmax: (0.0, 0.0),
            cyc_ca10: None,
            cyc_ca50: None,
            cyc_ca90: None,
            cyc_q_trace: Vec::new(),
            cyc_dp_dtheta_max: 0.0,
            cyc_p_prev: None,
            cycles: 0,
        }
    }
}

/// Completed cycle statistics for a [`RotaryRotor`] (updated each time any chamber finishes a full 1080° cycle).
#[derive(Clone, Debug)]
pub struct RotaryStats {
    pub imep: f64,
    /// Gross (high-pressure compression + expansion loop) IMEP [Pa]
    pub imep_gross: f64,
    /// Pumping (gas-exchange loop) IMEP [Pa]
    pub imep_pump: f64,
    pub fmep: f64,
    pub bmep: f64,
    pub work: f64,
    pub ind_power: f64,
    pub fuel_energy: f64,
    pub fuel_supplied: f64,
    pub pmax: f64,
    pub pmax_deg: f64,
    pub ca10: f64,
    pub ca50: f64,
    pub ca90: f64,
    /// Burn duration `CA90 - CA10` [deg e-shaft]
    pub burn_dur: f64,
    /// Peak pressure rise rate `max(dp/dtheta)` [bar/deg]
    pub dp_dtheta_max: f64,
    pub period_s: f64,
}

/// Single-rotor Wankel engine unit with 3 simultaneous chambers, ports, apex-seal blowby,
/// dual-spark Wiebe combustion, Woschni wall heat transfer, and rotary FMEP.
pub struct RotaryRotor {
    pub comp: String,
    pub geom: RotaryGeom,
    /// Indices of `[ch0, ch1, ch2]` in `Runtime::vols`
    pub vols: [usize; 3],
    /// Rotor eccentric phase offset [rad]
    pub phase: f64,
    /// Index of eccentric shaft in `Runtime::shafts`
    pub shaft: usize,
    /// Housing / crankcase back pressure [Pa] (cancels identically across 3 chambers)
    pub p_cc: f64,
    /// `[intake, exhaust]` port definitions
    pub ports: [PortDef; 2],
    /// Apex-seal blowby leakage geometric area `apex_clearance * width` [m²] and `Cd`
    pub apex_area: f64,
    pub apex_cd: f64,
    /// Combustion model
    pub comb: Comb,
    /// Dual-spark leading-to-trailing split `θ_T − θ_L` [deg e-shaft]
    pub spark_split_deg: f64,
    /// Leading spark burn weight `w_L` in `[0, 1]`
    pub lead_frac: f64,
    /// Heat transfer `(model: 0=Adiabatic, 1=Woschni; t_wall [K]; ht_mult)`
    pub ht: (u8, f64, f64),
    /// Rotary FMEP correlation coefficients `[c0 (bar), cp (-), c1 (bar·s/m), c2 (bar·s²/m²)]`
    pub fmep_c: [f64; 4],
    // ---- runtime state
    /// Current eccentric shaft angle [rad] (before adding `phase`)
    pub theta: f64,
    /// Current eccentric shaft angular velocity [rad/s]
    pub omega: f64,
    /// 360° firing-cadence phase wrapped in `[-180, 180)` from end of previous step
    pub phi_prev: f64,
    /// Instantaneous indicated, friction, and net shaft torques [N·m]
    pub t_ind: f64,
    pub t_fric: f64,
    pub t_net: f64,
    /// Total instantaneous wall heat transfer into gas [W] and conductance [W/K] across 3 chambers
    pub q_wall_total: f64,
    pub ha_total: f64,
    /// Sum of absolute apex-seal blowby mass flow rates across the 3 seals [kg/s]
    pub blowby_flow: f64,
    /// Conductance `Σ |∂ṁ/∂p|` per chamber from apex-seal blowby [kg/(s·Pa)] for timestep control
    pub g_blowby: [f64; 3],
    /// Three working chambers
    pub ch: [RotaryChamber; 3],
    /// Optional Spark Plug state (`Spark ignition` mode)
    pub spark: Option<super::engine::Spark>,
    /// Statistics from last completed 1080° chamber cycle
    pub last: Option<RotaryStats>,
}

impl RotaryRotor {
    /// Wraps eccentric angle [rad] to local 1080° chamber cycle angle in `[-540, 540)` deg.
    #[inline]
    pub fn cycle_deg_1080(th_rad: f64) -> f64 {
        (th_rad.to_degrees() + 540.0).rem_euclid(1080.0) - 540.0
    }

    /// Wraps eccentric angle [rad] to 360° rotor firing cadence angle in `[-180, 180)` deg.
    #[inline]
    pub fn cycle_deg_360(th_rad: f64) -> f64 {
        (th_rad.to_degrees() + 180.0).rem_euclid(360.0) - 180.0
    }

    /// Superposed dual-spark Wiebe burned mass fraction `x_b(alpha)` in `[0, 1]`.
    #[inline]
    pub fn dual_wiebe(alpha: f64, soc_l: f64, soc_t: f64, dur: f64, a: f64, m: f64, w_l: f64) -> f64 {
        let single = |soc: f64| -> f64 {
            let pos = (alpha - soc).rem_euclid(1080.0);
            if pos > 540.0 { 0.0 } else { 1.0 - (-a * (pos / dur.max(1e-3)).powf(m + 1.0)).exp() }
        };
        let wl = w_l.clamp(0.0, 1.0);
        wl * single(soc_l) + (1.0 - wl) * single(soc_t)
    }

    /// Mean apex speed `v_apex = (1/3) R |omega_e|` [m/s].
    #[inline]
    pub fn apex_speed(&self) -> f64 {
        (1.0 / 3.0) * self.geom.r_gen * self.omega.abs()
    }

    /// Instantaneous FMEP [Pa] from peak pressure [bar] and mean apex speed [m/s].
    #[inline]
    pub fn fmep_pa(&self) -> f64 {
        let pmax_bar = self.last.as_ref().map(|s| s.pmax * 1e-5).unwrap_or(40.0);
        let va = self.apex_speed();
        let [c0, cp, c1, c2] = self.fmep_c;
        (c0 + cp * pmax_bar + c1 * va + c2 * va * va).max(0.0) * 1e5
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yamamoto_kinematics_and_pcc_cancellation() {
        let g = RotaryGeom::new(0.015, 0.105, 0.080, 10.0);
        let expected_vd = 3.0 * 3.0_f64.sqrt() * 0.015 * 0.105 * 0.080;
        assert!((g.vd - expected_vd).abs() < 1e-15);
        assert!((g.vd * 1e6 - 654.7152).abs() < 1e-3);
        assert!((g.vc - g.vd / 9.0).abs() < 1e-15);

        let eps = 1e-6;
        let mut max_fd_err = 0.0f64;
        let mut max_pcc_err = 0.0f64;
        for i in 0..360 {
            let th_deg = i as f64 * 3.0;
            let a_rad = RotaryRotor::cycle_deg_1080(th_deg.to_radians()).to_radians();
            let (vp, _) = g.vol_dv(a_rad + eps);
            let (vm, _) = g.vol_dv(a_rad - eps);
            let (_, dv) = g.vol_dv(a_rad);
            max_fd_err = max_fd_err.max(((vp - vm) / (2.0 * eps) - dv).abs());

            let sum_dv: f64 = (0..3)
                .map(|j| {
                    let aj = RotaryRotor::cycle_deg_1080((th_deg + 360.0 * j as f64).to_radians()).to_radians();
                    g.vol_dv(aj).1
                })
                .sum();
            max_pcc_err = max_pcc_err.max(sum_dv.abs());
        }
        assert!(max_fd_err < 1e-10, "FD mismatch {max_fd_err}");
        assert!(max_pcc_err < 1e-14, "p_cc non-cancellation {max_pcc_err}");
    }

    #[test]
    fn inner_envelope_clearance_nonnegative() {
        let (e, r) = (0.015, 0.105);
        let flank = rotor_flank_points(e, r, 0.0, 90);
        assert_eq!(flank.len(), 90);
        // Midpoint of flank 0 (at 60 deg) sits at R - 2e = 0.075 m
        let p_mid = inner_envelope_point(e, r, PI / 3.0);
        let r_mid = p_mid[0].hypot(p_mid[1]);
        assert!((r_mid - (r - 2.0 * e)).abs() < 1e-12);
    }

    #[test]
    fn port_timing_smooth_and_bounded() {
        let pin = PortDef::peripheral_intake(1.8e-3, 0.8);
        assert_eq!(pin.open_frac(0.0), 0.0);
        assert_eq!(pin.open_frac(475.0), 0.0);
        assert!((pin.open_frac(-300.0) - 1.0).abs() < 1e-12);
        assert_eq!(pin.open_frac(-195.0), 0.0);
        assert!(pin.open_frac(490.0) > 0.0 && pin.open_frac(490.0) < 1.0);
    }
}
