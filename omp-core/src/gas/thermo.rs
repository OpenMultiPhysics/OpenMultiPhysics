//! Ideal-gas mixture thermodynamics of the gas dynamics engine.
//!
//! The species data come straight from Cantera YAML mechanism files (`species:` entries with
//! NASA-7 or NASA-9 polynomials, the species list of a `phases:` entry), so the properties are
//! the ones Cantera computes for the same mechanism, with or without the Cantera library linked.
//! `gri30.yaml` and `h2o2.yaml` are embedded in the binary; other files are looked up in the
//! Cantera data directories.
//!
//! Mixture properties are evaluated fast: the temperature range of all species is split at the
//! union of their polynomial break points, and on each interval the mixture polynomial is the
//! mass-fraction weighted sum of the species polynomials (exact, it is linear in the mass
//! fractions). One mixture evaluation then costs the same as one species. All polynomials are
//! stored in the 9-coefficient NASA-9 form (NASA-7 data map to it with two leading zeros).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// Universal gas constant [J/(kmol·K)].
pub const RU: f64 = 8314.462618;
/// Reference pressure of the standard state [Pa].
pub const P_REF: f64 = 101325.0;
/// Largest number of temperature intervals of a mixture.
const MAX_INT: usize = 8;

/// Atomic weights [kg/kmol] (Cantera's values).
fn atomic_weight(e: &str) -> Option<f64> {
    Some(match e {
        "H" => 1.008,
        "D" => 2.014,
        "He" => 4.002602,
        "C" => 12.011,
        "N" => 14.007,
        "O" => 15.999,
        "F" => 18.998,
        "Ne" => 20.1797,
        "Na" => 22.98977,
        "Al" => 26.981538,
        "Si" => 28.085,
        "P" => 30.973762,
        "S" => 32.06,
        "Cl" => 35.45,
        "Ar" => 39.95,
        "K" => 39.0983,
        "Fe" => 55.845,
        "Br" => 79.904,
        "Kr" => 83.798,
        "Xe" => 131.293,
        "E" => 5.485799e-4,
        _ => return None,
    })
}

/// One temperature range of a species polynomial (NASA-9 form, see the module documentation).
#[derive(Clone, Debug)]
struct Range {
    tlo: f64,
    thi: f64,
    a: [f64; 9],
}

#[derive(Clone, Debug)]
pub struct Species {
    pub name: String,
    /// molar mass [kg/kmol]
    pub w: f64,
    /// atoms per molecule: (element, count)
    pub elems: Vec<(String, f64)>,
    ranges: Vec<Range>,
}

impl Species {
    pub fn atoms(&self, e: &str) -> f64 {
        self.elems.iter().find(|(x, _)| x == e).map(|x| x.1).unwrap_or(0.0)
    }
    fn range_at(&self, t: f64) -> &Range {
        self.ranges.iter().find(|r| t <= r.thi).unwrap_or_else(|| self.ranges.last().unwrap())
    }
    /// Molar standard-state h/(R·T) at T.
    pub fn h_rt(&self, t: f64) -> f64 {
        h_r(&self.range_at(t).a, t) / t
    }
    /// Molar standard-state entropy s°/R at T.
    pub fn s_r(&self, t: f64) -> f64 {
        s_r(&self.range_at(t).a, t)
    }
}

#[inline(always)]
fn cp_r(a: &[f64; 9], t: f64) -> f64 {
    let poly = a[2] + t * (a[3] + t * (a[4] + t * (a[5] + t * a[6])));
    if a[0] == 0.0 && a[1] == 0.0 { poly } else { a[0] / (t * t) + a[1] / t + poly }
}
#[inline(always)]
fn h_r(a: &[f64; 9], t: f64) -> f64 {
    let poly = t * (a[2] + t * (a[3] * 0.5 + t * (a[4] * (1.0 / 3.0) + t * (a[5] * 0.25 + t * a[6] * 0.2)))) + a[7];
    if a[0] == 0.0 && a[1] == 0.0 { poly } else { -a[0] / t + a[1] * t.ln() + poly }
}
#[inline(always)]
fn s_r(a: &[f64; 9], t: f64) -> f64 {
    let poly = a[2] * t.ln() + t * (a[3] + t * (a[4] * 0.5 + t * (a[5] * (1.0 / 3.0) + t * a[6] * 0.25))) + a[8];
    if a[0] == 0.0 && a[1] == 0.0 { poly } else { -a[0] / (2.0 * t * t) - a[1] / t + poly }
}

/// A gas mixture model: the species of a mechanism with their thermodynamic data.
#[derive(Debug)]
pub struct Mech {
    /// file and phase the data come from
    pub file: String,
    pub phase: String,
    pub species: Vec<Species>,
    index: HashMap<String, usize>,
    /// interior break points of the mixture intervals (ascending)
    breaks: Vec<f64>,
    /// species coefficients on every interval, divided by the molar mass: coef[interval][species]
    coef: Vec<Vec<[f64; 9]>>,
    /// 1 / W of every species
    inv_w: Vec<f64>,
    /// true when every species interval has a[0] == 0 && a[1] == 0 (NASA-7 / constant-cp)
    is_nasa7: bool,
    /// precomputed [C, H, O, N] atoms per kg of species k (= atoms / W_k) for allocation-free phi
    chon_w: Vec<[f64; 4]>,
    /// precomputed O atoms per kg for known unburned oxygenated fuels (0.0 otherwise)
    oxy_fuel_ow: Vec<f64>,
    /// original species count of the full mechanism before any active-species subsetting
    pub full_n: usize,
}

/// Mixture properties at a fixed composition (mass basis).
#[derive(Clone, Copy, Debug)]
pub struct Mix {
    n: usize,
    breaks: [f64; MAX_INT],
    c: [[f64; 9]; MAX_INT],
    /// specific gas constant [J/(kg·K)]
    pub r: f64,
}

impl Mix {
    #[inline(always)]
    fn at(&self, t: f64) -> &[f64; 9] {
        let mut i = 0;
        while i + 1 < self.n && t > self.breaks[i] {
            i += 1;
        }
        &self.c[i]
    }
    /// Specific heat at constant pressure [J/(kg·K)].
    #[inline]
    pub fn cp(&self, t: f64) -> f64 {
        RU * cp_r(self.at(t), t)
    }
    #[inline]
    pub fn cv(&self, t: f64) -> f64 {
        self.cp(t) - self.r
    }
    /// Specific internal energy and specific heat at constant pressure in one pass (one interval lookup);
    /// the values are those of [`Mix::e`] and [`Mix::cp`]. Then c_v = c_p − r and γ = c_p / (c_p − r).
    #[inline(always)]
    pub fn e_cp(&self, t: f64) -> (f64, f64) {
        let a = self.at(t);
        (RU * h_r(a, t) - self.r * t, RU * cp_r(a, t))
    }
    #[inline]
    pub fn gamma(&self, t: f64) -> f64 {
        let cp = self.cp(t);
        cp / (cp - self.r)
    }
    /// Specific enthalpy including formation [J/kg].
    #[inline]
    pub fn h(&self, t: f64) -> f64 {
        RU * h_r(self.at(t), t)
    }
    /// Specific internal energy [J/kg].
    #[inline]
    pub fn e(&self, t: f64) -> f64 {
        self.h(t) - self.r * t
    }
    /// Standard-state specific entropy without the pressure and mixing terms [J/(kg·K)]
    /// (differences at frozen composition are exact).
    #[inline]
    pub fn s0(&self, t: f64) -> f64 {
        RU * s_r(self.at(t), t)
    }
    /// Frozen speed of sound [m/s].
    #[inline]
    pub fn sound(&self, t: f64) -> f64 {
        (self.gamma(t) * self.r * t).max(1e-6).sqrt()
    }
    /// Temperature with internal energy `e` (Newton from `guess`).
    #[inline]
    pub fn t_from_e(&self, e: f64, guess: f64) -> f64 {
        let mut t = guess.clamp(150.0, 6000.0);
        for _ in 0..30 {
            let (e_t, cp_t) = self.e_cp(t);
            let f = e_t - e;
            let d = (cp_t - self.r).max(100.0);
            let dt = f / d;
            t = (t - dt).clamp(60.0, 9000.0);
            if dt.abs() < 1e-7 * t {
                break;
            }
        }
        t
    }
    /// Temperature, specific enthalpy, specific heat c_p, and γ at internal energy `e`
    /// in a single Newton solve without redundant polynomial evaluations.
    #[inline]
    pub fn state_from_e(&self, e: f64, guess: f64) -> (f64, f64, f64, f64) {
        let mut t = guess.clamp(150.0, 6000.0);
        let mut last_e_t = 0.0;
        let mut last_cp = 1005.0;
        let mut converged_exact = false;
        for _ in 0..30 {
            let (e_t, cp_t) = self.e_cp(t);
            let f = e_t - e;
            let d = (cp_t - self.r).max(100.0);
            let dt = f / d;
            let t_next = (t - dt).clamp(60.0, 9000.0);
            if dt.abs() < 1e-7 * t_next {
                // Linearized update of h and cp when |dt|/t < 1e-7 avoids an extra polynomial pass
                // unless t hit a clamp or crossed a breakpoint.
                let same_interval = self.n <= 1 || std::ptr::eq(self.at(t), self.at(t_next));
                t = t_next;
                if same_interval && (t > 60.0 && t < 9000.0) {
                    last_e_t = e_t - (cp_t - self.r) * dt;
                    last_cp = cp_t;
                    converged_exact = true;
                }
                break;
            }
            t = t_next;
        }
        let (e_t, cp) = if converged_exact { (last_e_t, last_cp) } else { self.e_cp(t) };
        let h = e_t + self.r * t;
        let gamma = cp / (cp - self.r);
        (t, h, cp, gamma)
    }
    /// Temperature with enthalpy `h`.
    #[inline]
    pub fn t_from_h(&self, h: f64, guess: f64) -> f64 {
        let mut t = guess.clamp(150.0, 6000.0);
        for _ in 0..30 {
            let (e_t, cp_t) = self.e_cp(t);
            let f = (e_t + self.r * t) - h;
            let dt = f / cp_t.max(100.0);
            t = (t - dt).clamp(60.0, 9000.0);
            if dt.abs() < 1e-7 * t {
                break;
            }
        }
        t
    }
    /// Temperature after a frozen isentropic change from (t1, p1) to p2.
    pub fn t_isentropic(&self, t1: f64, p1: f64, p2: f64) -> f64 {
        let target = self.s0(t1) + self.r * (p2 / p1).max(1e-12).ln();
        let mut t = t1 * (p2 / p1).max(1e-12).powf((self.gamma(t1) - 1.0) / self.gamma(t1));
        for _ in 0..30 {
            let f = self.s0(t) - target;
            let dt = f / (self.cp(t) / t).max(1e-3);
            t = (t - dt).clamp(30.0, 9000.0);
            if dt.abs() < 1e-8 * t {
                break;
            }
        }
        t
    }
}

/// Thermal properties of an ideal-gas mixture of a mechanism (mass fractions in species order).
impl Mech {
    pub fn n(&self) -> usize {
        self.species.len()
    }
    pub fn index(&self, name: &str) -> Option<usize> {
        self.index
            .get(name)
            .copied()
            .or_else(|| self.index.get(&name.to_uppercase()).copied())
            .or_else(|| self.species.iter().position(|s| s.name.eq_ignore_ascii_case(name)))
    }
    pub fn names(&self) -> Vec<String> {
        self.species.iter().map(|s| s.name.clone()).collect()
    }
    /// Mixture of mass fractions `y` (need not be normalized: they are used as given),
    /// written in place to avoid 656-byte struct zeroing and return copies.
    #[inline]
    pub fn mix_into(&self, y: &[f64], m: &mut Mix) {
        let n = self.coef.len();
        m.n = n;
        for (i, b) in self.breaks.iter().enumerate() {
            m.breaks[i] = *b;
        }
        for i in 0..n {
            m.c[i] = [0.0; 9];
        }
        let mut sum_w = 0.0;
        if self.is_nasa7 {
            for (k, &yk) in y.iter().enumerate() {
                if yk == 0.0 {
                    continue;
                }
                sum_w += yk * self.inv_w[k];
                for i in 0..n {
                    let a = &self.coef[i][k];
                    let c = &mut m.c[i];
                    c[2] += yk * a[2];
                    c[3] += yk * a[3];
                    c[4] += yk * a[4];
                    c[5] += yk * a[5];
                    c[6] += yk * a[6];
                    c[7] += yk * a[7];
                    c[8] += yk * a[8];
                }
            }
        } else {
            for (k, &yk) in y.iter().enumerate() {
                if yk == 0.0 {
                    continue;
                }
                sum_w += yk * self.inv_w[k];
                for i in 0..n {
                    let a = &self.coef[i][k];
                    let c = &mut m.c[i];
                    for j in 0..9 {
                        c[j] += yk * a[j];
                    }
                }
            }
        }
        m.r = RU * sum_w;
    }
    /// Mixture of mass fractions `y` (need not be normalized: they are used as given).
    pub fn mix(&self, y: &[f64]) -> Mix {
        let mut m = Mix { n: self.coef.len(), breaks: [f64::INFINITY; MAX_INT], c: [[0.0; 9]; MAX_INT], r: 0.0 };
        self.mix_into(y, &mut m);
        m
    }
    /// Compacted mechanism keeping only the species at `keep` (in order), recomputing the
    /// mixture breakpoints and tables for just those active species.
    pub fn subset(&self, keep: &[usize]) -> Arc<Mech> {
        let sp: Vec<Species> = keep.iter().map(|&k| self.species[k].clone()).collect();
        let mut m = Mech::new(&self.file, &self.phase, sp);
        m.full_n = self.full_n;
        Arc::new(m)
    }
    /// Thermodynamic state of the mixture of mass fractions `y` at density `rho` and pressure `p` without building
    /// the whole [`Mix`]: (R, T, e(T), γ(T)) with T = p / (ρ R). Only the polynomial of the temperature interval
    /// that contains T is summed over the species; the values are those of `mix(y)` with `e` and `gamma`.
    pub fn rp_state(&self, y: &[f64], rho: f64, p: f64) -> (f64, f64, f64, f64) {
        let mut sum_w = 0.0;
        for (k, yk) in y.iter().enumerate() {
            if *yk == 0.0 {
                continue;
            }
            sum_w += yk * self.inv_w[k];
        }
        let r = RU * sum_w;
        let t = p / (rho * r);
        let n = self.coef.len();
        let mut i = 0;
        while i + 1 < n && t > self.breaks[i] {
            i += 1;
        }
        let mut c = [0.0; 9];
        for (k, yk) in y.iter().enumerate() {
            if *yk == 0.0 {
                continue;
            }
            let a = &self.coef[i][k];
            for j in 0..9 {
                c[j] += yk * a[j];
            }
        }
        let cp = RU * cp_r(&c, t);
        (r, t, RU * h_r(&c, t) - r * t, cp / (cp - r))
    }
    /// The mixture tables as [`Mech::mix`] uses them (for exporting the thermodynamics to another solver): the
    /// interior break points of the temperature intervals (ascending; interval i holds T ≤ breaks[i], the last
    /// one everything above), the species coefficients per interval divided by the molar mass, coef[interval]
    /// [species] = a / W in the 9-coefficient form (c_p/R_u = a0/T² + a1/T + a2 + a3 T + a4 T² + a5 T³ + a6 T⁴,
    /// a7 enthalpy and a8 entropy constants), and 1/W of every species [kmol/kg].
    pub fn tables(&self) -> (&[f64], &[Vec<[f64; 9]>], &[f64]) {
        (&self.breaks, &self.coef, &self.inv_w)
    }
    /// Mean molar mass [kg/kmol].
    pub fn mean_w(&self, y: &[f64]) -> f64 {
        let s: f64 = y.iter().zip(&self.inv_w).map(|(a, b)| a * b).sum();
        if s > 0.0 { 1.0 / s } else { 28.96 }
    }
    pub fn x_to_y(&self, x: &[f64]) -> Vec<f64> {
        let m: Vec<f64> = x.iter().zip(&self.species).map(|(a, s)| a.max(0.0) * s.w).collect();
        normalize(m)
    }
    pub fn y_to_x(&self, y: &[f64]) -> Vec<f64> {
        let m: Vec<f64> = y.iter().zip(&self.inv_w).map(|(a, b)| a.max(0.0) * b).collect();
        normalize(m)
    }
    /// Amounts of a composition string "CH4:1, O2:2, N2:7.52" (or "CH4" for a pure species), in
    /// species order, not normalized.
    pub fn parse(&self, spec: &str) -> Result<Vec<f64>, String> {
        let mut v = vec![0.0; self.n()];
        let mut any = false;
        for tok in spec.split([',', ';']).flat_map(|t| t.split_whitespace()) {
            let tok = tok.trim();
            if tok.is_empty() {
                continue;
            }
            let (name, val) = match tok.rsplit_once(':') {
                Some((a, b)) => (
                    a.trim(),
                    b.trim().parse::<f64>().map_err(|_| format!("composition '{spec}': '{b}' is not a number"))?,
                ),
                None => (tok, 1.0),
            };
            let k = self.index(name).ok_or_else(|| {
                format!("species '{name}' is not in the mechanism {} (composition '{spec}')", self.file)
            })?;
            v[k] += val;
            any = true;
        }
        if !any {
            return Err(format!("empty composition '{spec}'"));
        }
        Ok(v)
    }
    /// Mass fractions of a mole-fraction string.
    pub fn y_of_x(&self, spec: &str) -> Result<Vec<f64>, String> {
        Ok(self.x_to_y(&self.parse(spec)?))
    }
    /// Mass fractions of a mass-fraction string.
    pub fn y_of_y(&self, spec: &str) -> Result<Vec<f64>, String> {
        Ok(normalize(self.parse(spec)?))
    }
    /// Element amounts [kmol of atoms per kg of mixture] of mass fractions `y`.
    pub fn elements(&self, y: &[f64]) -> HashMap<String, f64> {
        let mut e: HashMap<String, f64> = HashMap::new();
        for (k, s) in self.species.iter().enumerate() {
            let nk = y[k] * self.inv_w[k];
            if nk == 0.0 {
                continue;
            }
            for (el, c) in &s.elems {
                *e.entry(el.clone()).or_default() += nk * c;
            }
        }
        e
    }
    /// Equivalence ratio (fuel oxygen demand / oxygen supplied by the oxidizer) from the element amounts:
    /// φ = (2C + H/2 − O_fuel) / (O − O_fuel). Burned and unburned states of the same mixture give the same
    /// value. The oxygen bound in the fuel species present (alcohols, ethers) is not available to the
    /// oxidation and is taken out of both terms; the oxygen of a fuel that has already burned cannot be told
    /// from the oxidizer's, so for burned gas of an oxygenated fuel use [`Mech::phi_stream`].
    pub fn phi(&self, y: &[f64]) -> f64 {
        let (mut c, mut h, mut o, mut o_fuel) = (0.0, 0.0, 0.0, 0.0);
        for (k, &yk) in y.iter().enumerate() {
            if yk == 0.0 {
                continue;
            }
            let e = self.chon_w[k];
            c += yk * e[0];
            h += yk * e[1];
            o += yk * e[2];
            o_fuel += yk * self.oxy_fuel_ow[k];
        }
        Self::phi_from(2.0 * c + 0.5 * h, o, o_fuel)
    }
    /// Whether species `k` is a known unburned oxygenated fuel (alcohol / ether) whose bound oxygen
    /// belongs to the fuel molecule rather than the oxidizer or a combustion product/radical.
    fn is_oxygenated_fuel_species(s: &Species) -> bool {
        if s.atoms("O") <= 0.0 {
            return false;
        }
        matches!(
            s.name.to_ascii_uppercase().as_str(),
            "CH3OH" | "C2H5OH" | "CH3CH2OH" | "C3H7OH" | "C4H9OH" | "CH3OCH3" | "C2H5OC2H5" | "DME" | "MTBE" | "ETBE"
        )
    }
    /// Equivalence ratio of burned or unburned gas whose fuel has the composition `fuel` (mass fractions of the
    /// fuel stream): the fuel amount follows from the carbon (hydrogen for a carbon-free fuel) of the gas and the
    /// oxygen bound in that fuel is excluded from the oxidizer's, so it is exact for oxygenated fuels
    /// (methanol, ethanol) also after combustion. Assumes the carbon (hydrogen) of the gas comes from the fuel.
    pub fn phi_stream(&self, y: &[f64], fuel: &[f64]) -> f64 {
        let (mut c, mut h, mut o) = (0.0, 0.0, 0.0);
        for (k, &yk) in y.iter().enumerate() {
            if yk == 0.0 {
                continue;
            }
            let e = self.chon_w[k];
            c += yk * e[0];
            h += yk * e[1];
            o += yk * e[2];
        }
        let (mut cf, mut hf, mut of) = (0.0, 0.0, 0.0);
        for (k, &fk) in fuel.iter().enumerate() {
            if fk == 0.0 {
                continue;
            }
            let e = self.chon_w[k];
            cf += fk * e[0];
            hf += fk * e[1];
            of += fk * e[2];
        }
        let m_f = if cf > 0.0 {
            c / cf
        } else if hf > 0.0 {
            h / hf
        } else {
            return self.phi(y);
        };
        Self::phi_from(2.0 * c + 0.5 * h, o, m_f * of)
    }
    fn phi_from(demand: f64, o: f64, o_fuel: f64) -> f64 {
        let (num, den) = (demand - o_fuel, o - o_fuel);
        if den <= 1e-30 { if num > 1e-30 { f64::INFINITY } else { 0.0 } } else { (num / den).max(0.0) }
    }
    /// Whether species k burns (contains C or H and is not CO2 / H2O).
    pub fn is_fuel(&self, k: usize) -> bool {
        let s = &self.species[k];
        let (c, h, o) = (s.atoms("C"), s.atoms("H"), s.atoms("O"));
        (c > 0.0 || h > 0.0) && !(c == 1.0 && o == 2.0 && h == 0.0) && !(h == 2.0 && o == 1.0 && c == 0.0)
    }
    /// Mass fractions of a fuel–oxidizer mixture at equivalence ratio `phi` (both given as
    /// mole-fraction strings).
    pub fn fuel_air(&self, fuel: &str, oxidizer: &str, phi: f64) -> Result<Vec<f64>, String> {
        let xf = normalize(self.parse(fuel)?);
        let xo = normalize(self.parse(oxidizer)?);
        let atoms = |x: &[f64], e: &str| -> f64 { x.iter().zip(&self.species).map(|(a, s)| a * s.atoms(e)).sum() };
        // O atoms needed per mole of fuel, O atoms supplied per mole of oxidizer
        let need = 2.0 * atoms(&xf, "C") + 0.5 * atoms(&xf, "H") - atoms(&xf, "O");
        let have = atoms(&xo, "O") - 2.0 * atoms(&xo, "C") - 0.5 * atoms(&xo, "H");
        if have <= 0.0 {
            return Err(format!("the oxidizer '{oxidizer}' contains no oxygen"));
        }
        let n_ox = need / have / phi.max(1e-9);
        let x: Vec<f64> = xf.iter().zip(&xo).map(|(f, o)| f + n_ox * o).collect();
        Ok(self.x_to_y(&x))
    }
    /// Complete combustion of a mixture (fixed element amounts): C → CO2, H → H2O with the
    /// available oxygen (rich mixtures: CO and H2), N → N2; other elements stay in their species.
    pub fn complete_combustion(&self, y: &[f64]) -> Result<Vec<f64>, String> {
        let need =
            |n: &str| self.index(n).ok_or_else(|| format!("complete combustion needs species {n} in the mechanism"));
        let e = self.elements(y);
        let g = |k: &str| e.get(k).copied().unwrap_or(0.0);
        let (c, h, o, nn) = (g("C"), g("H"), g("O"), g("N"));
        let mut n = vec![0.0; self.n()];
        // species of other elements (Ar, He ...) stay
        for (k, s) in self.species.iter().enumerate() {
            if s.elems.iter().all(|(el, _)| !matches!(el.as_str(), "C" | "H" | "O" | "N")) {
                n[k] += y[k] * self.inv_w[k];
            }
        }
        let (mut co2, mut co, mut h2, mut o2) = (0.0, 0.0, 0.0, 0.0);
        let h2o;
        if o >= 2.0 * c + 0.5 * h {
            co2 = c;
            h2o = 0.5 * h;
            o2 = 0.5 * (o - 2.0 * c - 0.5 * h);
        } else {
            // rich: all carbon to CO first, hydrogen to water with what is left, then CO → CO2
            let mut left = o - c.min(o);
            co = c.min(o);
            h2o = (0.5 * h).min(left);
            left -= h2o;
            h2 = 0.5 * h - h2o;
            let shift = left.min(co);
            co -= shift;
            co2 += shift;
        }
        let mut put = |name: &str, v: f64| -> Result<(), String> {
            if v > 0.0 {
                n[need(name)?] += v;
            }
            Ok(())
        };
        put("CO2", co2)?;
        put("H2O", h2o)?;
        put("CO", co)?;
        put("H2", h2)?;
        put("O2", o2)?;
        put("N2", 0.5 * nn)?;
        let m: Vec<f64> = n.iter().zip(&self.species).map(|(a, s)| a * s.w).collect();
        Ok(normalize(m))
    }
    /// Lower heating value of species k [J/kg] (complete combustion with O2 at 298.15 K, water as vapor).
    pub fn lhv(&self, k: usize) -> f64 {
        let s = &self.species[k];
        let t = 298.15;
        let (c, h, o) = (s.atoms("C"), s.atoms("H"), s.atoms("O"));
        let hm = |name: &str| self.index(name).map(|i| self.species[i].h_rt(t) * RU * t);
        let hco2 = if c > 0.0 {
            match hm("CO2") {
                Some(v) => v,
                None => return 0.0,
            }
        } else {
            0.0
        };
        let hh2o = if h > 0.0 {
            match hm("H2O") {
                Some(v) => v,
                None => return 0.0,
            }
        } else {
            0.0
        };
        let Some(ho2) = hm("O2") else { return 0.0 };
        let o2 = c + h / 4.0 - o / 2.0;
        let dh = s.h_rt(t) * RU * t + o2 * ho2 - c * hco2 - h / 2.0 * hh2o;
        (dh / s.w).max(0.0)
    }
    /// Fuel energy of a mixture [J/kg of mixture]: Σ Y_k·LHV_k over the burnable species.
    pub fn fuel_energy(&self, y: &[f64]) -> f64 {
        (0..self.n()).filter(|k| self.is_fuel(*k)).map(|k| y[k] * self.lhv(k)).sum()
    }
}

pub fn normalize(mut v: Vec<f64>) -> Vec<f64> {
    let s: f64 = v.iter().map(|x| x.max(0.0)).sum();
    for x in v.iter_mut() {
        *x = if s > 0.0 { x.max(0.0) / s } else { 0.0 };
    }
    v
}

// ------------------------------------------------------------------------------------ loading

pub(crate) const GRI30: &str = include_str!(concat!(env!("OUT_DIR"), "/gri30.yaml"));
pub(crate) const H2O2: &str = include_str!(concat!(env!("OUT_DIR"), "/h2o2.yaml"));

/// Directories searched for mechanism files.
pub fn data_dirs() -> Vec<std::path::PathBuf> {
    let mut v: Vec<std::path::PathBuf> = vec![];
    let d = super::cantera::data_dir();
    if !d.is_empty() {
        v.push(d.into());
    }
    if let Some(d) = option_env!("OMP_CANTERA_DATA_DIR").filter(|d| !d.is_empty()) {
        v.push(d.into());
    }
    v.push(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../cantera/data"));
    v
}

/// Path of a mechanism file (a path, or a file name in the Cantera data directories); None when
/// only the embedded copy exists.
pub fn resolve(file: &str) -> Option<std::path::PathBuf> {
    let p = std::path::Path::new(file);
    if p.is_file() {
        return Some(p.to_path_buf());
    }
    data_dirs().into_iter().map(|d| d.join(file)).find(|p| p.is_file())
}

fn read_mech(file: &str) -> Result<String, String> {
    if let Some(p) = resolve(file) {
        return std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()));
    }
    match file {
        "gri30.yaml" if !GRI30.is_empty() => Ok(GRI30.to_string()),
        "h2o2.yaml" if !H2O2.is_empty() => Ok(H2O2.to_string()),
        _ => Err(format!(
            "mechanism file '{file}' not found (searched {})",
            data_dirs().iter().map(|d| d.display().to_string()).collect::<Vec<_>>().join(", ")
        )),
    }
}

fn num(v: &serde_yaml::Value) -> Option<f64> {
    match v {
        serde_yaml::Value::Number(n) => n.as_f64(),
        serde_yaml::Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

fn parse_species(v: &serde_yaml::Value) -> Result<Species, String> {
    let name = v
        .get("name")
        .and_then(|n| n.as_str().map(|s| s.to_string()).or_else(|| num(n).map(|x| x.to_string())))
        .ok_or("species without a name")?;
    let mut elems = vec![];
    let mut w = 0.0;
    if let Some(serde_yaml::Value::Mapping(m)) = v.get("composition") {
        for (k, c) in m {
            let e = k.as_str().ok_or("bad element")?.to_string();
            let c = num(c).ok_or_else(|| format!("{name}: bad element count"))?;
            w += c * atomic_weight(&e).ok_or_else(|| format!("{name}: unknown element {e}"))?;
            elems.push((e, c));
        }
    }
    let th = v.get("thermo").ok_or_else(|| format!("{name}: no thermo data"))?;
    let model = th.get("model").and_then(|m| m.as_str()).unwrap_or("");
    let tr: Vec<f64> = th
        .get("temperature-ranges")
        .and_then(|t| t.as_sequence())
        .map(|s| s.iter().filter_map(num).collect())
        .unwrap_or_default();
    let data: Vec<Vec<f64>> = th
        .get("data")
        .and_then(|d| d.as_sequence())
        .map(|s| {
            s.iter().map(|r| r.as_sequence().map(|x| x.iter().filter_map(num).collect()).unwrap_or_default()).collect()
        })
        .unwrap_or_default();
    let mut ranges = vec![];
    match model {
        "NASA7" => {
            if data.len() + 1 != tr.len() || data.iter().any(|d| d.len() != 7) {
                return Err(format!("{name}: malformed NASA7 data"));
            }
            for (i, d) in data.iter().enumerate() {
                ranges.push(Range {
                    tlo: tr[i],
                    thi: tr[i + 1],
                    a: [0.0, 0.0, d[0], d[1], d[2], d[3], d[4], d[5], d[6]],
                });
            }
        }
        "NASA9" => {
            if data.len() + 1 != tr.len() || data.iter().any(|d| d.len() != 9) {
                return Err(format!("{name}: malformed NASA9 data"));
            }
            for (i, d) in data.iter().enumerate() {
                let mut a = [0.0; 9];
                a.copy_from_slice(d);
                ranges.push(Range { tlo: tr[i], thi: tr[i + 1], a });
            }
        }
        "constant-cp" => {
            // h(T) = h0 + cp0 (T − T0), s(T) = s0 + cp0 ln(T/T0), molar values in J/mol(·K) (default units)
            // plain numbers only: a value with units ("-393.5 kJ/mol") would otherwise read as 0
            let g = |k: &str, d: f64| -> Result<f64, String> {
                match th.get(k) {
                    None => Ok(d),
                    Some(v) => num(v).ok_or_else(|| format!("{name}: constant-cp '{k}' = {v:?} is not a plain number (values with units are not supported: give it in J/mol, J/(mol·K), K)")),
                }
            };
            let (t0, h0, s0, cp0) =
                (g("T0", 298.15)?, g("h0", 0.0)? * 1e3 / RU, g("s0", 0.0)? * 1e3 / RU, g("cp0", 0.0)? * 1e3 / RU);
            ranges.push(Range {
                tlo: g("T-min", 200.0)?,
                thi: g("T-max", 5000.0)?,
                a: [0.0, 0.0, cp0, 0.0, 0.0, 0.0, 0.0, h0 - cp0 * t0, s0 - cp0 * t0.ln()],
            });
        }
        other => return Err(format!("{name}: thermo model '{other}' is not supported (NASA7, NASA9, constant-cp)")),
    }
    Ok(Species { name, w, elems, ranges })
}

fn build(file: &str, phase: &str) -> Result<Mech, String> {
    let text = read_mech(file)?;
    let doc: serde_yaml::Value = serde_yaml::from_str(&text).map_err(|e| format!("{file}: {e}"))?;
    let phases = doc.get("phases").and_then(|p| p.as_sequence()).cloned().unwrap_or_default();
    let ph = if phase.is_empty() {
        phases.first().cloned()
    } else {
        phases.iter().find(|p| p.get("name").and_then(|n| n.as_str()) == Some(phase)).cloned()
    };
    let ph = ph.ok_or_else(|| format!("{file}: phase '{phase}' not found"))?;
    let phase_name = ph.get("name").and_then(|n| n.as_str()).unwrap_or("").to_string();
    let local: Vec<Species> = doc
        .get("species")
        .and_then(|s| s.as_sequence())
        .map(|s| s.iter().map(parse_species).collect::<Result<Vec<_>, _>>())
        .transpose()?
        .unwrap_or_default();
    let from = |section: &str, names: Option<Vec<String>>| -> Result<Vec<Species>, String> {
        // "species" (this file) or "other.yaml/species"
        let pool: Vec<Species> = if section == "species" {
            local.clone()
        } else {
            let (f, sec) = section.rsplit_once('/').unwrap_or((section, "species"));
            let t = read_mech(f)?;
            let d: serde_yaml::Value = serde_yaml::from_str(&t).map_err(|e| format!("{f}: {e}"))?;
            d.get(sec)
                .and_then(|s| s.as_sequence())
                .map(|s| s.iter().map(parse_species).collect::<Result<Vec<_>, _>>())
                .transpose()?
                .unwrap_or_default()
        };
        match names {
            None => Ok(pool),
            Some(ns) => ns
                .iter()
                .map(|n| {
                    pool.iter().find(|s| &s.name == n).cloned().ok_or_else(|| format!("{file}: species {n} not found"))
                })
                .collect(),
        }
    };
    let names_of = |v: &serde_yaml::Value| -> Option<Vec<String>> {
        match v {
            serde_yaml::Value::String(s) if s == "all" => None,
            serde_yaml::Value::Sequence(s) => {
                Some(s.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect())
            }
            _ => None,
        }
    };
    let mut species: Vec<Species> = vec![];
    match ph.get("species") {
        None => species = local.clone(),
        Some(serde_yaml::Value::String(s)) if s == "all" => species = local.clone(),
        Some(serde_yaml::Value::Sequence(items)) => {
            let mut plain = vec![];
            for it in items {
                match it {
                    serde_yaml::Value::String(s) => plain.push(s.clone()),
                    serde_yaml::Value::Mapping(m) => {
                        for (k, v) in m {
                            species.extend(from(k.as_str().unwrap_or("species"), names_of(v))?);
                        }
                    }
                    _ => {}
                }
            }
            if !plain.is_empty() {
                species.extend(from("species", Some(plain))?);
            }
        }
        _ => return Err(format!("{file}: unsupported species list of phase {phase_name}")),
    }
    if species.is_empty() {
        return Err(format!("{file}: phase {phase_name} has no species"));
    }
    Ok(Mech::new(file, &phase_name, species))
}

impl Mech {
    fn new(file: &str, phase: &str, species: Vec<Species>) -> Mech {
        // break points with the number of species that have one there
        let mut raw: Vec<f64> = vec![];
        for s in &species {
            for r in &s.ranges[..s.ranges.len() - 1] {
                raw.push(r.thi);
            }
        }
        raw.sort_by(|x, y| x.partial_cmp(y).unwrap());
        let mut bc: Vec<(f64, usize)> = vec![];
        for t in raw {
            match bc.last_mut() {
                Some(l) if (t - l.0).abs() < 1e-9 => l.1 += 1,
                _ => bc.push((t, 1)),
            }
        }
        // too many distinct break points: drop the ones few species have (beyond MAX_INT a species uses its
        // polynomial of the interval mid point slightly outside its range: accurate to ~1e-4 for those few)
        while bc.len() > MAX_INT - 1 {
            let rare = bc.iter().enumerate().min_by_key(|(_, b)| b.1).map(|(i, _)| i).unwrap();
            bc.remove(rare);
        }
        let b: Vec<f64> = bc.iter().map(|x| x.0).collect();
        let mut edges = vec![0.0];
        edges.extend(b.iter().copied());
        edges.push(1e5);
        let coef: Vec<Vec<[f64; 9]>> = (0..edges.len() - 1)
            .map(|i| {
                let lo = edges[i].max(1.0);
                let hi = edges[i + 1].min(20000.0);
                let mid = if i == 0 {
                    hi - 1.0
                } else if i == edges.len() - 2 {
                    lo + 1.0
                } else {
                    0.5 * (lo + hi)
                };
                species
                    .iter()
                    .map(|s| {
                        let mut a = s.range_at(mid).a;
                        for x in a.iter_mut() {
                            *x /= s.w;
                        }
                        a
                    })
                    .collect()
            })
            .collect();
        let index = species.iter().enumerate().map(|(i, s)| (s.name.clone(), i)).collect();
        let inv_w: Vec<f64> = species.iter().map(|s| 1.0 / s.w).collect();
        let is_nasa7 = coef.iter().all(|iv| iv.iter().all(|a| a[0] == 0.0 && a[1] == 0.0));
        let chon_w: Vec<[f64; 4]> = species
            .iter()
            .zip(&inv_w)
            .map(|(s, &iw)| [s.atoms("C") * iw, s.atoms("H") * iw, s.atoms("O") * iw, s.atoms("N") * iw])
            .collect();
        let oxy_fuel_ow: Vec<f64> = species
            .iter()
            .zip(&inv_w)
            .map(|(s, &iw)| if Self::is_oxygenated_fuel_species(s) { s.atoms("O") * iw } else { 0.0 })
            .collect();
        let full_n = species.len();
        Mech {
            file: file.into(),
            phase: phase.into(),
            species,
            index,
            breaks: b,
            coef,
            inv_w,
            is_nasa7,
            chon_w,
            oxy_fuel_ow,
            full_n,
        }
    }

    /// Temperature range covered by all species polynomials.
    pub fn t_range(&self) -> (f64, f64) {
        let lo = self.species.iter().map(|s| s.ranges[0].tlo).fold(0.0, f64::max);
        let hi = self.species.iter().map(|s| s.ranges.last().unwrap().thi).fold(f64::INFINITY, f64::min);
        (lo, hi)
    }
}

/// Loads (and caches) the thermodynamic data of a mechanism phase ("" = first phase).
pub fn load(file: &str, phase: &str) -> Result<Arc<Mech>, String> {
    static CACHE: OnceLock<Mutex<HashMap<(String, String), Arc<Mech>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (file.to_string(), phase.to_string());
    if let Some(m) = cache.lock().unwrap().get(&key) {
        return Ok(m.clone());
    }
    let m = Arc::new(build(file, phase)?);
    cache.lock().unwrap().insert(key, m.clone());
    Ok(m)
}

/// Sutherland viscosity of air-like gases [Pa·s].
#[inline]
pub fn viscosity(t: f64) -> f64 {
    let r = (t / 273.15).max(0.0);
    1.716e-5 * r * r.sqrt() * (273.15 + 110.4) / (t + 110.4)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn air_properties() {
        let m = load("gri30.yaml", "").unwrap();
        let y = m.y_of_x("O2:1, N2:3.76").unwrap();
        let mix = m.mix(&y);
        assert!((mix.r - 288.4).abs() < 1.0);
        assert!((mix.gamma(300.0) - 1.40).abs() < 0.005);
        let t = mix.t_from_e(mix.e(1234.5), 300.0);
        assert!((t - 1234.5).abs() < 1e-6);
    }

    #[test]
    fn methane_lhv() {
        let m = load("gri30.yaml", "").unwrap();
        let k = m.index("CH4").unwrap();
        assert!((m.lhv(k) / 50.0e6 - 1.0).abs() < 0.01, "{}", m.lhv(k));
    }
}
