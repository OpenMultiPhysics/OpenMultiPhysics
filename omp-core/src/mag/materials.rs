//! Magnetic materials: monotonic Fritsch–Carlson PCHIP $B(H)$ / $H(B)$ curves with $\mu_0$
//! asymptotic saturation slope, permanent magnet recoil & demagnetization models, and electrical
//! conductivity temperature laws.
//!
//! All quantities are in SI units: $B$ [T], $H$ [A/m], $M$ [A/m], $\nu$ [m/H], $\mu$ [H/m], $\sigma$ [S/m],
//! temperature in °C.

use super::{MU0, NU0};
use serde::{Deserialize, Serialize};

/// Monotonic $C^1$ magnetic constitutive relation $B(H)$ / $H(B)$ (odd symmetric around zero).
///
/// Linear curves evaluate in $O(1)$ without table lookup. Nonlinear curves use:
/// * Odd cubic $B(H) = \mu_{\text{init}} H + k_3 H^3$ on $[0, H_1]$ so $\nu(B^2)$ and $\nu'(B^2)$
///   are smooth and bounded at $B = 0$;
/// * Fritsch–Carlson monotonic piecewise cubic Hermite interpolation (PCHIP) on $[H_1, H_{\max}]$
///   with $B'(H_{\max}) = \mu_0$;
/// * Exact linear asymptotic tail $B(H) = B_{\max} + \mu_0 (H - H_{\max})$ above $H_{\max}$.
///
/// This guarantees $dB/dH > 0$ and $dH/dB = \nu + 2 B^2 \nu' \ge \nu_{\min} > 0$ globally, making
/// the Newton differential reluctivity tensor $\nu \mathbf{I} + 2\nu'\mathbf{B}\mathbf{B}^T$
/// strictly symmetric positive definite everywhere.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BhCurve {
    linear_mu: Option<f64>,
    h: Vec<f64>,
    b: Vec<f64>,
    m: Vec<f64>,
    mu_init: f64,
    k3: f64,
    co_prefix: Vec<f64>,
}

impl Default for BhCurve {
    fn default() -> Self {
        Self::linear(1.0)
    }
}

/// Knot table `(H [A/m], B [T])` of a class-typical analytic soft-magnetic curve
/// $B(H) = \mu_0 H + J(H)$ with the two-component saturating polarization
/// $J(H) = J_1\, x/(1 + x^q)^{1/q} + J_2\, H/(H + a_2)$, $x = H/a_1$.
///
/// The first term is the Fröhlich–Kennelly saturation law (Fröhlich 1881; Kennelly 1891) with a
/// knee-sharpness exponent $q$ ($q = 1$ is the plain Fröhlich–Kennelly curve): initial relative
/// permeability $J_1/(a_1 \mu_0)$, saturation $J_1$ at the knee. The second, slowly saturating
/// term ($a_2 \gg a_1$) represents the gradual approach to technical saturation. Parameters are
/// rounded, class-typical values chosen for the initial permeability, knee field and technical
/// saturation of the material class; they do not reproduce any manufacturer table.
/// `B` is strictly increasing with $dB/dH > \mu_0$ as `BhCurve::from_table` requires.
fn saturating_table(j1: f64, a1: f64, q: f64, j2: f64, a2: f64) -> Vec<[f64; 2]> {
    let polarization = |h: f64| {
        let x = h / a1;
        j1 * x / (1.0 + x.powf(q)).powf(1.0 / q) + j2 * h / (h + a2)
    };
    // Knots at 8 per decade (H = 10^(k/8) A/m, so 1 kA/m and 10 kA/m are knots) from 3.2 A/m.
    let mut tbl = vec![[0.0, 0.0]];
    for k in 4..=45 {
        let h = 10f64.powf(k as f64 / 8.0);
        tbl.push([h, MU0 * h + polarization(h)]);
    }
    tbl.push([5.0e5, MU0 * 5.0e5 + polarization(5.0e5)]);
    tbl
}

impl BhCurve {
    /// Linear isotropic curve $B = \mu_0 \mu_r H$.
    pub fn linear(mu_r: f64) -> Self {
        let mr = if mu_r.is_finite() && mu_r > 0.0 { mu_r.max(1e-12) } else { 1.0 };
        let mu = MU0 * mr;
        Self {
            linear_mu: Some(mu),
            h: vec![0.0, 1.0],
            b: vec![0.0, mu],
            m: vec![mu, mu],
            mu_init: mu,
            k3: 0.0,
            co_prefix: vec![0.0, 0.5 * mu],
        }
    }

    /// Constructs a monotonic $C^1$ PCHIP curve from $(H_k, B_k)$ table points ($H \ge 0$ [A/m], $B \ge 0$ [T]).
    ///
    /// Prepends $(0, 0)$ if the first point has $H > 0$. Rejects non-finite, negative, non-monotonic,
    /// or sub-vacuum-slope ($\Delta B / \Delta H < 0.99\,\mu_0$) tables.
    pub fn from_table(hb: Vec<[f64; 2]>) -> Result<Self, String> {
        if hb.is_empty() {
            return Err("B-H table cannot be empty".into());
        }
        for (idx, &[hi, bi]) in hb.iter().enumerate() {
            if !hi.is_finite() || !bi.is_finite() {
                return Err(format!("B-H table point {idx} is not finite"));
            }
            if hi < 0.0 || bi < 0.0 {
                return Err(format!("B-H table point {idx} must be non-negative (H={hi}, B={bi})"));
            }
        }
        let mut pts = hb;
        pts.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal));
        if pts[0][0] > 0.0 {
            pts.insert(0, [0.0, 0.0]);
        } else if pts[0][1].abs() > 1e-12 {
            return Err(format!("B-H curve must pass through (0, 0), got B(0) = {} T", pts[0][1]));
        } else {
            pts[0] = [0.0, 0.0];
        }
        if pts.len() < 2 {
            return Err("B-H table needs at least one point with H > 0".into());
        }

        let n = pts.len();
        let h: Vec<f64> = pts.iter().map(|p| p[0]).collect();
        let b: Vec<f64> = pts.iter().map(|p| p[1]).collect();
        let mut dh = Vec::with_capacity(n - 1);
        let mut db = Vec::with_capacity(n - 1);
        let mut delta = Vec::with_capacity(n - 1);
        for k in 0..n - 1 {
            let dhk = h[k + 1] - h[k];
            let dbk = b[k + 1] - b[k];
            if dhk <= 0.0 {
                return Err(format!("B-H table H values must strictly increase at index {k}"));
            }
            if dbk <= 0.0 {
                return Err(format!("B-H table B values must strictly increase at index {k}"));
            }
            let dk = dbk / dhk;
            if dk < 0.99 * MU0 {
                return Err(format!(
                    "B-H table slope dB/dH = {dk:.3e} H/m at segment {k} is below vacuum permeability mu0 ({MU0:.3e} H/m)"
                ));
            }
            dh.push(dhk);
            db.push(dbk);
            delta.push(dk);
        }

        // Fritsch-Carlson weighted harmonic mean slopes
        let mut m = vec![0.0; n];
        for k in 1..n - 1 {
            let w1 = 2.0 * dh[k] + dh[k - 1];
            let w2 = dh[k] + 2.0 * dh[k - 1];
            m[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k]);
        }
        m[n - 1] = MU0;

        // Clamp slopes to (0, 2.95 * delta] on both neighboring intervals so every segment is strictly monotonic
        for k in 1..n - 1 {
            m[k] = m[k].min(2.95 * delta[k - 1]).min(2.95 * delta[k]);
        }
        if n > 2 {
            m[1] = m[1].min(2.95 * delta[0]);
        }

        // First segment [0, H_1]: odd cubic B(H) = mu_init * H + k3 * H^3
        let beta0 = m[1] / delta[0];
        let mu_init = delta[0] * (3.0 - beta0) * 0.5;
        let k3 = delta[0] * (beta0 - 1.0) * 0.5 / (h[1] * h[1]);
        m[0] = mu_init;

        // Precompute exact co-energy W'(H_k) = int_0^{H_k} B(xi) dxi at knots
        let mut co_prefix = vec![0.0; n];
        co_prefix[1] = 0.5 * mu_init * h[1] * h[1] + 0.25 * k3 * h[1].powi(4);
        for k in 1..n - 1 {
            let hl = dh[k];
            let seg = hl * (0.5 * (b[k] + b[k + 1]) + hl * (m[k] - m[k + 1]) / 12.0);
            co_prefix[k + 1] = co_prefix[k] + seg;
        }

        Ok(Self { linear_mu: None, h, b, m, mu_init, k3, co_prefix })
    }

    /// Built-in material B-H curve presets.
    ///
    /// Supported names: `"Air"`, `"Non-oriented electrical steel (M19-class)"`, `"Non-oriented electrical steel (0.35 mm)"`,
    /// `"MnZn power ferrite"`, `"1018 Steel"`, `"Fe-49Co-2V alloy"`, `"Cast iron"`. Unknown names return `Air`.
    /// The earlier names `"Silicon steel M19"` (`"M19"`), `"M270-35A"`, `"Ferrite N87"` (`"N87"`) and `"Permendur 49"` are
    /// accepted as aliases, so saved models still load. The names identify a material class; the curves are
    /// class-typical analytic fits. Steel curves start with their typical maximum permeability (no low-field rise).
    pub fn preset(name: &str) -> Self {
        Self::try_preset(name).unwrap_or_else(|| Self::linear(1.0))
    }

    /// Canonical preset names.
    pub fn presets() -> &'static [&'static str] {
        &[
            "Air",
            "Non-oriented electrical steel (M19-class)",
            "Non-oriented electrical steel (0.35 mm)",
            "MnZn power ferrite",
            "1018 Steel",
            "Fe-49Co-2V alloy",
            "Cast iron",
        ]
    }

    /// Looks up a B-H curve preset by name (case-insensitive).
    pub fn try_preset(name: &str) -> Option<Self> {
        let key = name.trim().to_ascii_lowercase();
        let tbl: Vec<[f64; 2]> = match key.as_str() {
            "air" | "vacuum" | "copper" | "aluminum" | "aluminium" => return Some(Self::linear(1.0)),
            // Non-oriented silicon electrical steel (29-gauge, M19-class). Class-typical analytic
            // curve (see `saturating_table`), not a reproduction of a producer's table.
            "non-oriented electrical steel (m19-class)"
            | "silicon steel m19"
            | "m19"
            | "silicon steel"
            | "non-oriented electrical steel" => saturating_table(1.40, 180.0, 3.2, 0.70, 5000.0),
            // Non-oriented electrical steel, 0.35 mm (M270-35A-class, IEC 60404-8-4 grade class).
            // Class-typical analytic curve, slightly lower permeability than the M19 class.
            "non-oriented electrical steel (0.35 mm)" | "m270-35a" | "m270" => {
                saturating_table(1.40, 165.0, 3.2, 0.66, 5000.0)
            }
            // MnZn power ferrite at 25 degC: initial relative permeability mu_r = J1/(a1 mu0) = 2200 (the
            // `ferrite_n87` material preset, whose id is kept for saved models, and the circuit-level curve use the same value), B_sat ~ 0.5 T.
            // Class-typical analytic curve, not a producer's table.
            "mnzn power ferrite" | "ferrite n87" | "n87" | "ferrite" | "mnzn ferrite" => {
                saturating_table(0.41, 148.3, 6.5, 0.10, 1000.0)
            }
            // AISI 1018 low-carbon steel
            "1018 steel" | "1018" | "steel 1018" | "mild steel" => vec![
                [0.0, 0.0],
                [100.0, 0.08],
                [200.0, 0.25],
                [400.0, 0.65],
                [800.0, 1.12],
                [1500.0, 1.40],
                [3000.0, 1.58],
                [6000.0, 1.72],
                [12000.0, 1.85],
                [25000.0, 1.98],
                [50000.0, 2.08],
                [100000.0, 2.18],
                [200000.0, 2.31],
            ],
            // Fe-49Co-2V high-saturation soft magnetic alloy (Permendur-type class).
            // Class-typical analytic curve, J_s about 2.4 T.
            "fe-49co-2v alloy" | "permendur 49" | "permendur" | "fe-49co-2v" => {
                saturating_table(1.90, 220.0, 3.4, 0.50, 1000.0)
            }
            // Gray cast iron
            "cast iron" => vec![
                [0.0, 0.0],
                [200.0, 0.06],
                [500.0, 0.22],
                [1000.0, 0.48],
                [2000.0, 0.74],
                [4000.0, 0.94],
                [8000.0, 1.09],
                [16000.0, 1.22],
                [40000.0, 1.38],
                [100000.0, 1.52],
                [300000.0, 1.78],
            ],
            _ => return None,
        };
        Self::from_table(tbl).ok()
    }

    pub fn is_linear(&self) -> bool {
        self.linear_mu.is_some()
    }

    pub fn mu_r_init(&self) -> f64 {
        self.mu_init / MU0
    }

    /// Underlying $(H, B)$ knot points [A/m, T].
    pub fn points(&self) -> Vec<[f64; 2]> {
        self.h.iter().zip(&self.b).map(|(&h, &b)| [h, b]).collect()
    }

    #[inline]
    fn eval_seg(&self, k: usize, h_abs: f64) -> (f64, f64) {
        if k == 0 {
            let h2 = h_abs * h_abs;
            let b = h_abs * (self.mu_init + self.k3 * h2);
            let db = self.mu_init + 3.0 * self.k3 * h2;
            return (b, db);
        }
        let h_len = self.h[k + 1] - self.h[k];
        let t = (h_abs - self.h[k]) / h_len;
        let t2 = t * t;
        let t3 = t2 * t;
        let y0 = self.b[k];
        let y1 = self.b[k + 1];
        let m0 = self.m[k];
        let m1 = self.m[k + 1];
        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        let h10 = t3 - 2.0 * t2 + t;
        let h01 = -2.0 * t3 + 3.0 * t2;
        let h11 = t3 - t2;
        let b = h00 * y0 + h10 * h_len * m0 + h01 * y1 + h11 * h_len * m1;

        let dh00 = 6.0 * t2 - 6.0 * t;
        let dh10 = 3.0 * t2 - 4.0 * t + 1.0;
        let dh01 = -6.0 * t2 + 6.0 * t;
        let dh11 = 3.0 * t2 - 2.0 * t;
        let db = (dh00 * y0 + dh01 * y1) / h_len + dh10 * m0 + dh11 * m1;
        (b, db)
    }

    fn b_and_db_abs(&self, h_abs: f64) -> (f64, f64) {
        if let Some(mu) = self.linear_mu {
            return (mu * h_abs, mu);
        }
        let last = self.h.len() - 1;
        if h_abs >= self.h[last] {
            return (self.b[last] + MU0 * (h_abs - self.h[last]), MU0);
        }
        if h_abs <= self.h[1] {
            return self.eval_seg(0, h_abs);
        }
        let idx = self.h.partition_point(|&hk| hk <= h_abs).saturating_sub(1);
        let k = idx.clamp(1, last - 1);
        self.eval_seg(k, h_abs)
    }

    fn h_and_dh_abs(&self, b_abs: f64) -> (f64, f64) {
        if let Some(mu) = self.linear_mu {
            let nu = 1.0 / mu;
            return (nu * b_abs, nu);
        }
        let last = self.b.len() - 1;
        if b_abs >= self.b[last] {
            return (self.h[last] + NU0 * (b_abs - self.b[last]), NU0);
        }
        if b_abs <= 0.0 {
            return (0.0, 1.0 / self.mu_init);
        }
        let idx = self.b.partition_point(|&bk| bk <= b_abs).saturating_sub(1);
        let k = idx.min(last - 1);
        let mut lo = self.h[k];
        let mut hi = self.h[k + 1];
        let db_seg = self.b[k + 1] - self.b[k];
        let dh_seg = hi - lo;
        let mut h_val = lo + ((b_abs - self.b[k]) / db_seg) * dh_seg;
        for _ in 0..32 {
            let (bv, db) = self.eval_seg(k, h_val);
            let res = bv - b_abs;
            if res.abs() <= 1e-15 * b_abs.max(1e-30) {
                return (h_val, 1.0 / db);
            }
            if res < 0.0 {
                lo = lo.max(h_val);
            } else {
                hi = hi.min(h_val);
            }
            let mut h_new = h_val - res / db;
            if !(h_new > lo && h_new < hi) {
                h_new = 0.5 * (lo + hi);
            }
            if (h_new - h_val).abs() <= 1e-15 * h_val.max(1e-30) {
                let (_, db_f) = self.eval_seg(k, h_new);
                return (h_new, 1.0 / db_f);
            }
            h_val = h_new;
        }
        let (_, db) = self.eval_seg(k, h_val);
        (h_val, 1.0 / db)
    }

    /// Evaluates reluctivity $\nu(B^2)$ and $\frac{d\nu}{d(B^2)}$ at squared flux density $B^2$ [T²].
    pub fn eval_nu_dnu(&self, b2: f64) -> (f64, f64) {
        if let Some(mu) = self.linear_mu {
            return (1.0 / mu, 0.0);
        }
        let b2 = if b2 > 0.0 { b2 } else { 0.0 };
        let b_abs = b2.sqrt();
        if b_abs <= self.b[1] {
            let (h_abs, _) = self.h_and_dh_abs(b_abs);
            let h2 = h_abs * h_abs;
            let mu = self.mu_init + self.k3 * h2;
            let db = self.mu_init + 3.0 * self.k3 * h2;
            let nu = 1.0 / mu;
            let dnu = -self.k3 * nu / (mu * mu * db);
            return (nu, dnu);
        }
        let (h_abs, dh) = self.h_and_dh_abs(b_abs);
        let nu = h_abs / b_abs;
        let dnu = (dh - nu) / (2.0 * b2);
        (nu, dnu)
    }

    /// Evaluates permeability $\mu(H^2)$ and $\frac{d\mu}{d(H^2)}$ at squared field strength $H^2$ [A²/m²].
    pub fn eval_mu_dmu(&self, h2: f64) -> (f64, f64) {
        if let Some(mu) = self.linear_mu {
            return (mu, 0.0);
        }
        let h2 = if h2 > 0.0 { h2 } else { 0.0 };
        if h2 <= self.h[1] * self.h[1] {
            return (self.mu_init + self.k3 * h2, self.k3);
        }
        let h_abs = h2.sqrt();
        let (b_abs, db) = self.b_and_db_abs(h_abs);
        let mu = b_abs / h_abs;
        let dmu = (db - mu) / (2.0 * h2);
        (mu, dmu)
    }

    /// Magnetic field intensity $H(B)$ [A/m] (odd symmetric).
    pub fn h_of_b(&self, b: f64) -> f64 {
        let (h, _) = self.h_and_dh_abs(b.abs());
        if b < 0.0 { -h } else { h }
    }

    /// Magnetic flux density $B(H)$ [T] (odd symmetric).
    pub fn b_of_h(&self, h: f64) -> f64 {
        let (b, _) = self.b_and_db_abs(h.abs());
        if h < 0.0 { -b } else { b }
    }

    /// Incremental reluctance derivative $dH/dB$ [m/H] at signed flux density $B$ [T].
    pub fn dh_db(&self, b: f64) -> f64 {
        let (_, dh) = self.h_and_dh_abs(b.abs());
        dh
    }

    /// Differential permeability $dB/dH$ [H/m] at signed field $H$ [A/m].
    pub fn db_dh(&self, h: f64) -> f64 {
        let (_, db) = self.b_and_db_abs(h.abs());
        db
    }

    /// Magnetic energy density $w(B) = \int_0^{|B|} H(\xi)\,d\xi$ [J/m³].
    pub fn energy_density(&self, b: f64) -> f64 {
        if let Some(mu) = self.linear_mu {
            return 0.5 * b * b / mu;
        }
        let ba = b.abs();
        let last = self.b.len() - 1;
        if ba >= self.b[last] {
            let db = ba - self.b[last];
            let w_max = self.b[last] * self.h[last] - self.co_prefix[last];
            return w_max + self.h[last] * db + 0.5 * NU0 * db * db;
        }
        let (ha, _) = self.h_and_dh_abs(ba);
        (ba * ha - self.coenergy_density(ha)).max(0.0)
    }

    /// Magnetic co-energy density $w'(H) = \int_0^{|H|} B(\xi)\,d\xi$ [J/m³].
    pub fn coenergy_density(&self, h: f64) -> f64 {
        if let Some(mu) = self.linear_mu {
            return 0.5 * mu * h * h;
        }
        let ha = h.abs();
        let last = self.h.len() - 1;
        if ha >= self.h[last] {
            let dh = ha - self.h[last];
            return self.co_prefix[last] + self.b[last] * dh + 0.5 * MU0 * dh * dh;
        }
        if ha <= self.h[1] {
            let h2 = ha * ha;
            return 0.5 * self.mu_init * h2 + 0.25 * self.k3 * h2 * h2;
        }
        let idx = self.h.partition_point(|&hk| hk <= ha).saturating_sub(1);
        let k = idx.clamp(1, last - 1);
        let hl = self.h[k + 1] - self.h[k];
        let t = (ha - self.h[k]) / hl;
        let t2 = t * t;
        let t3 = t2 * t;
        let t4 = t3 * t;
        let i00 = 0.5 * t4 - t3 + t;
        let i10 = 0.25 * t4 - (2.0 / 3.0) * t3 + 0.5 * t2;
        let i01 = -0.5 * t4 + t3;
        let i11 = 0.25 * t4 - (1.0 / 3.0) * t3;
        self.co_prefix[k]
            + hl * (i00 * self.b[k] + i10 * hl * self.m[k] + i01 * self.b[k + 1] + i11 * hl * self.m[k + 1])
    }
}

/// Permanent magnet linear-recoil specification and temperature-dependent demagnetization model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PmSpec {
    /// Remanence $B_{r,0}$ at $T_{\text{ref}}$ [T].
    pub br0: f64,
    /// Relative recoil permeability $\mu_{\text{rec}}$ [-].
    pub mu_rec: f64,
    /// Intrinsic coercivity $H_{cJ,0}$ at $T_{\text{ref}}$ [A/m].
    pub hcj0: f64,
    /// Temperature coefficient of $B_r$: $B_r(T) = B_{r,0}[1 + \alpha_{Br}(T - T_{\text{ref}})]$ [1/K].
    pub alpha_br: f64,
    /// Temperature coefficient of $H_{cJ}$: $H_{cJ}(T) = H_{cJ,0}[1 + \alpha_{HcJ}(T - T_{\text{ref}})]$ [1/K].
    pub alpha_hcj: f64,
    /// Reference temperature [°C].
    pub t_ref: f64,
}

impl Default for PmSpec {
    fn default() -> Self {
        Self::preset("N42 NdFeB")
    }
}

impl PmSpec {
    /// Built-in permanent magnet grade presets (`"N42 NdFeB"`, `"SmCo"`, `"Ferrite Y30"`, `"Alnico 5"`).
    pub fn preset(name: &str) -> Self {
        Self::try_preset(name).unwrap_or(Self {
            br0: 1.28,
            mu_rec: 1.05,
            hcj0: 9.5e5,
            alpha_br: -0.0012,
            alpha_hcj: -0.0055,
            t_ref: 25.0,
        })
    }

    pub fn presets() -> &'static [&'static str] {
        &["N42 NdFeB", "SmCo", "Ferrite Y30", "Alnico 5"]
    }

    pub fn try_preset(name: &str) -> Option<Self> {
        let key = name.trim().to_ascii_lowercase();
        match key.as_str() {
            "n42 ndfeb" | "n42" | "ndfeb" => {
                Some(Self { br0: 1.28, mu_rec: 1.05, hcj0: 9.5e5, alpha_br: -0.0012, alpha_hcj: -0.0055, t_ref: 25.0 })
            }
            "smco" | "sm2co17" | "samarium cobalt" => Some(Self {
                br0: 1.08,
                mu_rec: 1.05,
                hcj0: 1.60e6,
                alpha_br: -0.00035,
                alpha_hcj: -0.0020,
                t_ref: 25.0,
            }),
            "ferrite y30" | "y30" | "hard ferrite" | "ceramic" => {
                Some(Self { br0: 0.39, mu_rec: 1.10, hcj0: 2.40e5, alpha_br: -0.0020, alpha_hcj: 0.0030, t_ref: 25.0 })
            }
            "alnico 5" | "alnico" => {
                Some(Self { br0: 1.25, mu_rec: 2.50, hcj0: 5.10e4, alpha_br: -0.0002, alpha_hcj: 0.0001, t_ref: 25.0 })
            }
            _ => None,
        }
    }

    /// Remanence $B_r(T)$ [T] at temperature `temp_c` [°C].
    pub fn br(&self, temp_c: f64) -> f64 {
        (self.br0 * (1.0 + self.alpha_br * (temp_c - self.t_ref))).max(0.0)
    }

    /// Intrinsic coercivity $H_{cJ}(T)$ [A/m] at temperature `temp_c` [°C].
    pub fn hcj(&self, temp_c: f64) -> f64 {
        (self.hcj0 * (1.0 + self.alpha_hcj * (temp_c - self.t_ref))).max(0.0)
    }

    /// Equivalent recoil magnetization $M_{\text{eq}}(T) = B_r(T) / (\mu_0 \mu_{\text{rec}})$ [A/m],
    /// consistent with $\mathbf{B} = \mu_0 \mu_{\text{rec}}(\mathbf{H} + \mathbf{M}_{\text{eq}})$
    /// and $\nabla\times(\nu_{\text{pm}}\nabla\times\mathbf{A}) = \mathbf{J}_s + \nabla\times\mathbf{M}_{\text{eq}}$.
    pub fn magnetization(&self, temp_c: f64) -> f64 {
        let mu_rec = self.mu_rec.max(1e-6);
        self.br(temp_c) / (MU0 * mu_rec)
    }

    /// Checks demagnetization margin against $H_{cJ}(T)$ given the field component $H_\parallel$ [A/m]
    /// along the magnet polarization direction.
    ///
    /// Returns `(margin_percent, is_demagnetized)` where `margin_percent = 100 * (1 + H_par / Hcj(T))`
    /// and `is_demagnetized = H_par < -Hcj(T)` (or `Hcj(T) <= 0`).
    pub fn demag_margin(&self, h_par: f64, temp_c: f64) -> (f64, bool) {
        let hcj = self.hcj(temp_c);
        if hcj <= 0.0 {
            return (0.0, true);
        }
        let margin_pct = 100.0 * (1.0 + h_par / hcj);
        let demag = h_par < -hcj;
        (margin_pct, demag)
    }
}

/// Complete magnetic material descriptor combining $B(H)$, electrical conductivity, stacking factor,
/// and optional permanent magnet recoil properties.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MagMaterial {
    pub name: String,
    pub bh: BhCurve,
    /// Electrical conductivity $\sigma_{\text{ref}}$ at `t_ref` [S/m].
    pub sigma: f64,
    /// Resistivity temperature coefficient $\alpha_r$ [1/K].
    pub alpha_r: f64,
    /// Reference temperature for $\sigma$ [°C].
    pub t_ref: f64,
    /// Lamination stacking factor $k_{\text{stack}} \in (0, 1]$ [-].
    pub k_stack: f64,
    /// Imaginary part of relative complex permeability $\mu_r'' \ge 0$ for time-harmonic hysteresis
    /// loss, defining $\tilde{\mu}_r = \mu_r' - j\mu_r''$ and complex reluctivity
    /// $\tilde{\nu} = \nu_0 / (\mu_r' - j\mu_r'')$. Defaults to `0.0` (lossless).
    #[serde(default)]
    pub mu_r_imag: f64,
    pub pm: Option<PmSpec>,
}

impl Default for MagMaterial {
    fn default() -> Self {
        Self::air()
    }
}

impl MagMaterial {
    pub fn air() -> Self {
        Self {
            name: "Air".into(),
            bh: BhCurve::linear(1.0),
            sigma: 0.0,
            alpha_r: 0.0,
            t_ref: 25.0,
            k_stack: 1.0,
            mu_r_imag: 0.0,
            pm: None,
        }
    }

    pub fn copper() -> Self {
        Self {
            name: "Copper".into(),
            bh: BhCurve::linear(1.0),
            sigma: 5.8e7,
            alpha_r: 0.00393,
            t_ref: 25.0,
            k_stack: 1.0,
            mu_r_imag: 0.0,
            pm: None,
        }
    }

    pub fn aluminum() -> Self {
        Self {
            name: "Aluminum".into(),
            bh: BhCurve::linear(1.0),
            sigma: 3.5e7,
            alpha_r: 0.0040,
            t_ref: 25.0,
            k_stack: 1.0,
            mu_r_imag: 0.0,
            pm: None,
        }
    }

    /// Material preset supporting soft cores, conductors, air, and permanent magnet grades.
    pub fn preset(name: &str) -> Self {
        let key = name.trim().to_ascii_lowercase();
        if let Some(pm) = PmSpec::try_preset(&key) {
            let sigma = match key.as_str() {
                "n42 ndfeb" | "n42" | "ndfeb" => 6.67e5,
                "smco" | "sm2co17" | "samarium cobalt" => 1.1e6,
                "ferrite y30" | "y30" | "hard ferrite" | "ceramic" => 1e-4,
                "alnico 5" | "alnico" => 2.0e6,
                _ => 0.0,
            };
            return Self {
                name: name.trim().to_string(),
                bh: BhCurve::linear(pm.mu_rec),
                sigma,
                alpha_r: 0.0,
                t_ref: pm.t_ref,
                k_stack: 1.0,
                mu_r_imag: 0.0,
                pm: Some(pm),
            };
        }
        match key.as_str() {
            "copper" | "cu" => Self::copper(),
            "aluminum" | "aluminium" | "al" => Self::aluminum(),
            "non-oriented electrical steel (m19-class)"
            | "silicon steel m19"
            | "m19"
            | "silicon steel"
            | "non-oriented electrical steel" => Self {
                name: "Non-oriented electrical steel (M19-class)".into(),
                bh: BhCurve::preset("Non-oriented electrical steel (M19-class)"),
                sigma: 2.13e6,
                alpha_r: 0.002,
                t_ref: 25.0,
                k_stack: 0.95,
                mu_r_imag: 0.0,
                pm: None,
            },
            "non-oriented electrical steel (0.35 mm)" | "m270-35a" | "m270" => Self {
                name: "Non-oriented electrical steel (0.35 mm)".into(),
                bh: BhCurve::preset("Non-oriented electrical steel (0.35 mm)"),
                sigma: 1.92e6,
                alpha_r: 0.002,
                t_ref: 25.0,
                k_stack: 0.96,
                mu_r_imag: 0.0,
                pm: None,
            },
            "mnzn power ferrite" | "ferrite n87" | "n87" | "ferrite" | "mnzn ferrite" => Self {
                name: "MnZn power ferrite".into(),
                bh: BhCurve::preset("MnZn power ferrite"),
                sigma: 0.5,
                alpha_r: 0.0,
                t_ref: 25.0,
                k_stack: 1.0,
                mu_r_imag: 0.0,
                pm: None,
            },
            "1018 steel" | "1018" | "steel 1018" | "mild steel" => Self {
                name: "1018 Steel".into(),
                bh: BhCurve::preset("1018 Steel"),
                sigma: 6.29e6,
                alpha_r: 0.004,
                t_ref: 25.0,
                k_stack: 1.0,
                mu_r_imag: 0.0,
                pm: None,
            },
            "fe-49co-2v alloy" | "permendur 49" | "permendur" | "fe-49co-2v" => Self {
                name: "Fe-49Co-2V alloy".into(),
                bh: BhCurve::preset("Fe-49Co-2V alloy"),
                sigma: 2.5e6,
                alpha_r: 0.002,
                t_ref: 25.0,
                k_stack: 0.95,
                mu_r_imag: 0.0,
                pm: None,
            },
            "cast iron" => Self {
                name: "Cast iron".into(),
                bh: BhCurve::preset("Cast iron"),
                sigma: 1.67e6,
                alpha_r: 0.003,
                t_ref: 25.0,
                k_stack: 1.0,
                mu_r_imag: 0.0,
                pm: None,
            },
            _ => Self::air(),
        }
    }

    /// Temperature-adjusted electrical conductivity $\sigma(T) = \sigma_{\text{ref}} / \max(0.05,\, 1 + \alpha_r (T - T_{\text{ref}}))$ [S/m].
    pub fn sigma_at(&self, temp_c: f64) -> f64 {
        if self.sigma <= 0.0 {
            return 0.0;
        }
        let factor = (1.0 + self.alpha_r * (temp_c - self.t_ref)).max(0.05);
        self.sigma / factor
    }

    /// Recoil reluctivity $\nu_{\text{pm}} = 1 / (\mu_0 \mu_{\text{rec}})$ [m/H] if this is a permanent magnet.
    pub fn nu_pm(&self) -> Option<f64> {
        self.pm.as_ref().map(|p| NU0 / p.mu_rec.max(1e-6))
    }

    /// Evaluates complex reluctivity $\tilde{\nu} = \nu_0 / (\mu_r' - j\mu_r'')$ [m/H]
    /// from an effective real reluctivity `nu_real` $= 1/(\mu_0 \mu_r')$ [m/H].
    ///
    /// For passive hysteresis lag ($\mu_r'' \ge 0$):
    /// $\operatorname{Re}(\tilde{\nu}) = \frac{\nu_0 \mu_r'}{\mu_r'^2 + \mu_r''^2} > 0$,
    /// $\operatorname{Im}(\tilde{\nu}) = \frac{\nu_0 \mu_r''}{\mu_r'^2 + \mu_r''^2} \ge 0$,
    /// giving time-averaged volumetric hysteresis loss density
    /// $p_h = \frac{1}{2}\omega \operatorname{Im}(\tilde{\nu}) |\tilde{\mathbf{B}}|^2 = \frac{1}{2}\omega \mu_0 \mu_r'' |\tilde{\mathbf{H}}|^2$ [W/m³].
    #[inline]
    pub fn complex_reluctivity_from_nu(&self, nu_real: f64) -> num_complex::Complex64 {
        let mu_i = if self.mu_r_imag.is_finite() { self.mu_r_imag.max(0.0) } else { 0.0 };
        if mu_i == 0.0 {
            return num_complex::Complex64::new(nu_real, 0.0);
        }
        let mu_r = (NU0 / nu_real.max(1e-30)).max(1e-12);
        let denom = mu_r * mu_r + mu_i * mu_i;
        num_complex::Complex64::new(NU0 * mu_r / denom, NU0 * mu_i / denom)
    }
}
