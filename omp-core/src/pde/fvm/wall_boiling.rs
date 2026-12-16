//! RPI wall boiling: the heat-flux partition of Kurul & Podowski (1990, Proc. 9th Int. Heat
//! Transfer Conf. 2:21–26; 1991, "On the modeling of multidimensional effects in boiling channels",
//! ANS Proc. 27th National Heat Transfer Conf.) with the closures listed below.
//!
//! The wall heat flux into a subcooled or saturated liquid splits into
//!
//! ```text
//!   q_w = q_c + q_q + q_e
//!   q_c = h_c (T_w − T_l)(1 − A_b)                                 single-phase convection
//!   q_q = 2 k_l / √(π λ_l t_w) · (T_w − T_l) A_b,  λ_l = k_l/(ρ_l c_pl), t_w = 0.8/f   quenching
//!   q_e = (π d_w³/6) ρ_v h_lv f N_w                                 evaporation
//! ```
//!
//! with the closures
//!
//! * bubble departure diameter (Tolubinsky & Kostanchuk 1970): d_w = min(0.6 mm · exp(−ΔT_sub/45 K), 1.4 mm);
//! * departure frequency (Cole 1960): f = √(4 g (ρ_l − ρ_v) / (3 ρ_l d_w));
//! * nucleation site density (Lemmert & Chawla 1977): N_w = (210 ΔT_sup)^1.805 [1/m²];
//! * area of influence A_b = min(1, K N_w π d_w²/4) with K = 4.8 exp(−Ja_sub/80) (Del Valle & Kenning
//!   1985), Ja_sub = ρ_l c_pl ΔT_sub / (ρ_v h_lv);
//! * evaporation mass flux ṁ'' = q_e / (h_lv + c_pl (T_sat − T_l)) [kg/(m²·s)] (the evaporated
//!   liquid is heated from T_l to saturation, so q_e is exactly the enthalpy rise of that mass).
//!
//! ΔT_sup = T_w − T_sat (no boiling below 0), ΔT_sub = T_sat − T_l (≥ 0). h_c is the single-phase
//! heat transfer coefficient of the wall (wall function or correlation).
//!
//! Coupling to the two-fluid model ([`super::multiphase::TwoFluid::mass_transfer`]): the
//! evaporation of a wall face, ṁ'' A_f, is a vapour source of its wall cell,
//! Γ = ṁ'' A_f / V_P [kg/(m³·s)], and q_c + q_q heats the liquid (q_e leaves as latent heat).
//! [`wall_cell_sources`] maps face values to cells.
//!
//! Bulk closures of subcooled boiling used by the two-fluid energy coupling:
//!
//! * mean bubble diameter from the local subcooling
//!   (linear between d_max = 1 mm at saturation and d_min = 0.15 mm at ΔT_sub = 13.5 K, after
//!   Kurul & Podowski 1991 and Anglart et al. 1997, Nucl. Eng. Des. 177:215; exponential decay
//!   above 13.5 K, floor 10 µm): [`bubble_diameter_subcooling`];
//! * interfacial heat transfer of a bubble, Ranz & Marshall (1952, Chem. Eng. Prog. 48(3):141):
//!   Nu = h d / k_l = 2 + 0.6 Re^½ Pr^⅓, Re = ρ_l |u_v − u_l| d / μ_l, Pr = c_pl μ_l / k_l:
//!   [`ranz_marshall_nusselt`].

/// Saturated properties of the boiling fluid (all SI).
#[derive(Clone, Copy, Debug)]
pub struct BoilingFluid {
    /// saturation temperature [K]
    pub t_sat: f64,
    /// liquid and vapour density [kg/m³]
    pub rho_l: f64,
    pub rho_v: f64,
    /// latent heat [J/kg]
    pub h_lv: f64,
    /// liquid specific heat [J/(kg·K)]
    pub cp_l: f64,
    /// liquid conductivity [W/(m·K)]
    pub k_l: f64,
    /// gravity magnitude [m/s²]
    pub g: f64,
}

/// Empirical parameters of the closures (defaults: the values of Kurul & Podowski 1991 and the closure papers cited above).
#[derive(Clone, Copy, Debug)]
pub struct RpiParams {
    /// Tolubinsky–Kostanchuk reference diameter [m], reference subcooling [K], maximum diameter [m]
    pub d_ref: f64,
    pub dt_ref: f64,
    pub d_max: f64,
    /// Lemmert–Chawla N_w = (m ΔT_sup)^n
    pub lc_m: f64,
    pub lc_n: f64,
    /// area-of-influence factor; None: Del Valle & Kenning K = 4.8 exp(−Ja/80)
    pub area_k: Option<f64>,
    /// waiting time t_w = factor / f
    pub wait_factor: f64,
}

impl Default for RpiParams {
    fn default() -> Self {
        RpiParams {
            d_ref: 0.6e-3,
            dt_ref: 45.0,
            d_max: 1.4e-3,
            lc_m: 210.0,
            lc_n: 1.805,
            area_k: None,
            wait_factor: 0.8,
        }
    }
}

/// Heat-flux partition at one wall face.
#[derive(Clone, Copy, Debug, Default)]
pub struct Partition {
    /// wall temperature [K]
    pub t_wall: f64,
    /// convective, quenching and evaporative heat flux [W/m²]
    pub q_conv: f64,
    pub q_quench: f64,
    pub q_evap: f64,
    /// bubble departure diameter [m], frequency [1/s], active site density [1/m²], area fraction [-]
    pub d_w: f64,
    pub freq: f64,
    pub n_sites: f64,
    pub area_bubble: f64,
    /// evaporation mass flux [kg/(m²·s)]
    pub mdot: f64,
}

impl Partition {
    pub fn total(&self) -> f64 {
        self.q_conv + self.q_quench + self.q_evap
    }
}

/// Bubble departure diameter of Tolubinsky & Kostanchuk [m].
pub fn departure_diameter(p: &RpiParams, dt_sub: f64) -> f64 {
    (p.d_ref * (-dt_sub.max(0.0) / p.dt_ref).exp()).min(p.d_max)
}

/// Cole's bubble departure frequency [1/s].
pub fn departure_frequency(fl: &BoilingFluid, d_w: f64) -> f64 {
    (4.0 * fl.g * (fl.rho_l - fl.rho_v) / (3.0 * fl.rho_l * d_w)).max(0.0).sqrt()
}

/// Lemmert–Chawla active nucleation site density [1/m²].
pub fn site_density(p: &RpiParams, dt_sup: f64) -> f64 {
    if dt_sup <= 0.0 { 0.0 } else { (p.lc_m * dt_sup).powf(p.lc_n) }
}

/// RPI partition for a given wall temperature `t_wall` [K], near-wall liquid temperature `t_l` [K]
/// and single-phase heat transfer coefficient `h_c` [W/(m²·K)].
pub fn partition(fl: &BoilingFluid, p: &RpiParams, t_wall: f64, t_l: f64, h_c: f64) -> Partition {
    let dt_sup = (t_wall - fl.t_sat).max(0.0);
    let dt_sub = (fl.t_sat - t_l).max(0.0);
    let d_w = departure_diameter(p, dt_sub);
    let f = departure_frequency(fl, d_w);
    let n_w = site_density(p, dt_sup);
    let ja = fl.rho_l * fl.cp_l * dt_sub / (fl.rho_v * fl.h_lv);
    let kk = p.area_k.unwrap_or(4.8 * (-ja / 80.0).exp());
    let ab = (kk * n_w * std::f64::consts::PI * d_w * d_w / 4.0).min(1.0);
    let lam = fl.k_l / (fl.rho_l * fl.cp_l);
    let t_wait = if f > 0.0 { p.wait_factor / f } else { f64::INFINITY };
    let hq = if t_wait.is_finite() { 2.0 * fl.k_l / (std::f64::consts::PI * lam * t_wait).sqrt() } else { 0.0 };
    let q_conv = h_c * (t_wall - t_l) * (1.0 - ab);
    let q_quench = hq * (t_wall - t_l) * ab;
    let q_evap = std::f64::consts::PI * d_w.powi(3) / 6.0 * fl.rho_v * fl.h_lv * f * n_w;
    // the evaporating liquid is brought from T_l to saturation (sensible heat released if T_l > T_sat)
    let mdot = q_evap / (fl.h_lv + fl.cp_l * (fl.t_sat - t_l));
    Partition { t_wall, q_conv, q_quench, q_evap, d_w, freq: f, n_sites: n_w, area_bubble: ab, mdot }
}

/// Wall temperature at which the partition carries the heat flux `q_w` [W/m²] (q_c + q_q + q_e is
/// increasing in T_w; bracketing bisection to 10⁻¹⁰ K). Returns the partition at that temperature.
pub fn solve_heat_flux(fl: &BoilingFluid, p: &RpiParams, q_w: f64, t_l: f64, h_c: f64) -> Partition {
    let total = |tw: f64| partition(fl, p, tw, t_l, h_c).total() - q_w;
    let mut lo = t_l.min(fl.t_sat) - 1.0;
    let mut hi = t_l.max(fl.t_sat) + 1.0;
    while total(lo) > 0.0 {
        lo -= 2.0 * (hi - lo);
    }
    while total(hi) < 0.0 {
        hi += 2.0 * (hi - lo);
    }
    for _ in 0..200 {
        let m = 0.5 * (lo + hi);
        if total(m) > 0.0 {
            hi = m;
        } else {
            lo = m;
        }
        if hi - lo < 1e-10 {
            break;
        }
    }
    partition(fl, p, 0.5 * (lo + hi), t_l, h_c)
}

/// Wall superheat of fully developed nucleate boiling of water from Thom et al. (1965, Proc. Inst.
/// Mech. Eng. 180(3C)): ΔT_sat = 22.65 √(q/10⁶) exp(−p/8.7·10⁶) [K] with q [W/m²], p [Pa].
pub fn thom_superheat(q_w: f64, p: f64) -> f64 {
    22.65 * (q_w / 1e6).sqrt() * (-p / 8.7e6).exp()
}

/// Jens & Lottes (1951) superheat: ΔT_sat = 25 (q/10⁶)^¼ exp(−p/6.2·10⁶) [K].
pub fn jens_lottes_superheat(q_w: f64, p: f64) -> f64 {
    25.0 * (q_w / 1e6).powf(0.25) * (-p / 6.2e6).exp()
}

/// Cell sources from per-face wall values: for wall faces `faces` with evaporation mass flux
/// `mdot[i]` [kg/(m²·s)] and liquid heat flux `q_liq[i]` = q_c + q_q [W/m²], returns per cell the
/// vapour mass source Γ [kg/(m³·s)] and the liquid heat source [W/m³].
pub fn wall_cell_sources(
    mesh: &super::mesh::Mesh,
    faces: &[usize],
    mdot: &[f64],
    q_liq: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let nc = mesh.n_cells();
    let mut g = vec![0.0; nc];
    let mut q = vec![0.0; nc];
    for (i, &f) in faces.iter().enumerate() {
        let o = mesh.owner[f];
        let a = mesh.mag_sf[f] / mesh.cell_volume[o];
        g[o] += mdot[i] * a;
        q[o] += q_liq[i] * a;
    }
    (g, q)
}

/// Mean bubble diameter [m] from the liquid subcooling ΔT_sub = T_sat − T_l [K] (Kurul & Podowski 1991; Anglart et al. 1997):
/// d = d_max − K ΔT_sub for ΔT_sub ≤ ΔT_max, d = max(10⁻⁵ m, d_min exp(−K (ΔT_sub − ΔT_max)/d_min))
/// above, K = (d_max − d_min)/ΔT_max. Defaults d_min = 0.15 mm, d_max = 1 mm, ΔT_max = 13.5 K. The
/// subcooling is limited to ≥ −5 K (superheated liquid) so that the diameter stays bounded.
pub fn bubble_diameter_subcooling(dt_sub: f64, d_min: f64, d_max: f64, dt_max: f64) -> f64 {
    let k = (d_max - d_min) / dt_max;
    let s = dt_sub.max(-5.0);
    if s > dt_max { (d_min * (-k * (s - dt_max) / d_min).exp()).max(1e-5) } else { d_max - k * s }
}

/// Ranz–Marshall Nusselt number of a sphere, Nu = 2 + 0.6 Re^½ Pr^⅓.
pub fn ranz_marshall_nusselt(re: f64, pr: f64) -> f64 {
    2.0 + 0.6 * re.max(0.0).sqrt() * pr.max(0.0).cbrt()
}
