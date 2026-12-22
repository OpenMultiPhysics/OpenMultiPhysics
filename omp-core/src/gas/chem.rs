//! Chemistry of the gas dynamics engine: Cantera equilibrium and detailed kinetics (constant-volume
//! adiabatic reactors, operator-split from the flow), and global one-step kinetics (Westbrook &
//! Dryer 1981) usable everywhere and fast enough for reactive ducts with hundreds of cells. The
//! one-step rate can be calibrated to Cantera constant-volume ignition delays.
//!
//! Without the Cantera library, equilibrium falls back to complete combustion and detailed kinetics
//! to the global one-step model (with a log note).

use super::cantera;
use super::equil::{Equil, Warm};
use super::nozzle_fv::eqtab::EqTable;
use super::thermo::{Mech, Mix, RU};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// Chemistry model of a volume, cylinder or duct.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ChemKind {
    None,
    /// fast chemistry: the mixture is held at chemical equilibrium (instant burning)
    Equilibrium,
    /// detailed kinetics of the mechanism (Cantera reactor)
    Detailed,
    /// global one-step fuel oxidation: rate multiplier and activation energy override [J/kmol]
    OneStep {
        scale: f64,
        ea: Option<f64>,
    },
}

pub const CHEM_VOL: &[&str] = &[
    "None (frozen)",
    "Equilibrium (fast chemistry)",
    "Detailed kinetics (Cantera)",
    "Global one-step (Westbrook–Dryer)",
];
pub const CHEM_DUCT: &[&str] = &[
    "None (frozen)",
    "Global one-step (Westbrook–Dryer)",
    "Global one-step (calibrated to Cantera ignition delay)",
    "Detailed kinetics (Cantera)",
];

/// Westbrook–Dryer single-step data: A [(cm³/mol)^(a+b−1)/s], Ea [cal/mol], fuel and O2 exponents.
#[derive(Clone, Copy, Debug)]
pub struct Wd {
    pub a: f64,
    pub ea: f64,
    pub m: f64,
    pub n: f64,
}

/// Westbrook & Dryer (1981) Table 2 (hydrogen and CO: representative global rates).
pub fn wd_data(name: &str) -> Wd {
    let w = |a, ea, m, n| Wd { a, ea, m, n };
    match name.to_uppercase().as_str() {
        "CH4" => w(8.3e5, 30000.0, -0.3, 1.3),
        "C2H6" => w(1.1e12, 30000.0, 0.1, 1.65),
        "C2H4" => w(2.0e12, 30000.0, 0.1, 1.65),
        "C2H2" => w(6.5e12, 30000.0, 0.5, 1.25),
        "C3H8" => w(8.6e11, 30000.0, 0.1, 1.65),
        "C4H10" | "NC4H10" => w(7.4e11, 30000.0, 0.15, 1.6),
        "C7H16" | "NC7H16" | "N-C7H16" => w(5.1e11, 30000.0, 0.25, 1.5),
        "C8H18" | "IC8H18" | "I-C8H18" => w(4.6e11, 30000.0, 0.25, 1.5),
        "C10H22" | "NC10H22" | "C12H26" | "NC12H26" | "N-C12H26" => w(3.8e11, 30000.0, 0.25, 1.5),
        "CH3OH" => w(3.2e12, 30000.0, 0.25, 1.5),
        "C2H5OH" => w(1.5e12, 30000.0, 0.15, 1.6),
        "H2" => w(1.8e13, 35000.0, 1.0, 0.5),
        "CO" => w(2.24e12, 40700.0, 1.0, 0.25),
        "NH3" => w(4.0e11, 40000.0, 1.0, 1.0),
        _ => w(5.0e11, 30000.0, 0.25, 1.5),
    }
}

/// Largest number of sub-steps of the one-step chemistry within one call.
const MAX_SUBSTEPS: usize = 20_000;

/// Pure-Rust, thread-safe (`Sync`) global one-step kinetics data so reactive pipe cells can run in parallel
/// without touching the non-`Sync` Cantera [`cantera::Gas`] handle.
pub(crate) struct OneStepModel {
    /// burnable species and their global reaction CcHhOoNn + ν O2 → c CO2 + h/2 H2O + n/2 N2:
    /// (species, O2 per mol, CO2 per mol, H2O per mol, data, N2 per mol)
    fuels: Vec<(usize, f64, f64, f64, Wd, f64)>,
    io2: Option<usize>,
    ico2: Option<usize>,
    ih2o: Option<usize>,
    in2: Option<usize>,
}

impl OneStepModel {
    /// One-step kinetics whose Arrhenius rate is evaluated at the gas temperature plus `t_off`.
    pub(crate) fn one_step_off(
        &self,
        mech: &Mech,
        mut t: f64,
        t_off: f64,
        rho: f64,
        e: f64,
        y: &mut [f64],
        dt: f64,
        scale: f64,
        ea: Option<f64>,
    ) -> Result<f64, String> {
        let Some(io2) = self.io2 else { return Ok(t) };
        if self.fuels.is_empty() {
            return Ok(t);
        }
        let inv_rho = 1.0 / rho;
        let mut left = dt;
        let mut guard = 0;
        let mut rates_stack = [(0usize, 0.0f64); 32];
        let mut rates_spill: Vec<(usize, f64)> = Vec::new();
        let mut mix_opt: Option<Mix> = None;
        while left > 1e-12 * dt {
            guard += 1;
            if guard > MAX_SUBSTEPS {
                return Err(format!(
                    "global one-step chemistry needs more than {MAX_SUBSTEPS} sub-steps in a step of {dt:.3e} s (T = {t:.0} K)"
                ));
            }
            // rates [kmol/(m³·s)] of every fuel
            let c_o2 = rho * y[io2] / mech.species[io2].w;
            if c_o2 <= 1e-20 {
                break;
            }
            let mut n_rates = 0usize;
            rates_spill.clear();
            let mut h = left;
            let t_eff = (t + t_off).max(50.0);
            let inv_ru_t = -1.0 / (RU * t_eff);
            let c_o2_cgs = (c_o2 * 1e-3).max(1e-30);
            for (fi, f) in self.fuels.iter().enumerate() {
                let w = f.4;
                let cf = rho * y[f.0] / mech.species[f.0].w;
                if cf <= 1e-20 {
                    continue;
                }
                let ea_j = ea.unwrap_or(w.ea * 4184.0);
                // cgs concentrations [mol/cm³] = 1e-3 × [kmol/m³]
                let r =
                    scale * w.a * (ea_j * inv_ru_t).exp() * (cf * 1e-3).max(1e-30).powf(w.m) * c_o2_cgs.powf(w.n) * 1e3;
                if r <= 0.0 || !r.is_finite() {
                    continue;
                }
                let lim = (cf / r).min(c_o2 / (f.1 * r).max(1e-300));
                h = h.min(0.2 * lim);
                if n_rates < rates_stack.len() {
                    rates_stack[n_rates] = (fi, r);
                    n_rates += 1;
                } else {
                    rates_spill.push((fi, r));
                }
            }
            if n_rates == 0 && rates_spill.is_empty() {
                break;
            }
            h = h.min(left);
            for &(fi, r) in rates_stack[..n_rates].iter().chain(rates_spill.iter()) {
                let f = &self.fuels[fi];
                let cf = rho * y[f.0] / mech.species[f.0].w;
                let c_o2_cur = rho * y[io2] / mech.species[io2].w;
                let dn = (r * h).min(cf).min(c_o2_cur / f.1.max(1e-12)); // kmol/m³ of fuel burned
                let dn_ir = dn * inv_rho;
                y[f.0] -= dn_ir * mech.species[f.0].w;
                y[io2] -= dn_ir * f.1 * mech.species[io2].w;
                if let Some(i) = self.ico2 {
                    y[i] += dn_ir * f.2 * mech.species[i].w;
                }
                if let Some(i) = self.ih2o {
                    y[i] += dn_ir * f.3 * mech.species[i].w;
                }
                if let Some(i) = self.in2 {
                    y[i] += dn_ir * f.5 * mech.species[i].w;
                }
            }
            for v in y.iter_mut() {
                *v = v.max(0.0);
            }
            let mix = match &mut mix_opt {
                Some(m) => {
                    mech.mix_into(y, m);
                    m
                }
                None => mix_opt.insert(mech.mix(y)),
            };
            t = mix.t_from_e(e, t);
            left -= h;
        }
        Ok(t)
    }

    pub(crate) fn burn(&self, mech: &Mech, ms: &mut [f64], k: usize, dm: f64) -> f64 {
        let Some(f) = self.fuels.iter().find(|f| f.0 == k) else { return 0.0 };
        let Some(io2) = self.io2 else { return 0.0 };
        let w = |i: usize| mech.species[i].w;
        let n_f = (dm.min(ms[k]) / w(k)).max(0.0);
        let n = n_f.min(ms[io2] / w(io2) / f.1.max(1e-12)).max(0.0);
        ms[k] -= n * w(k);
        ms[io2] -= n * f.1 * w(io2);
        if let Some(i) = self.ico2 {
            ms[i] += n * f.2 * w(i);
        }
        if let Some(i) = self.ih2o {
            ms[i] += n * f.3 * w(i);
        }
        if let Some(i) = self.in2 {
            ms[i] += n * f.5 * w(i);
        }
        for v in ms.iter_mut() {
            *v = v.max(0.0);
        }
        n * w(k)
    }

    pub(crate) fn fuel_species(&self) -> Vec<usize> {
        self.fuels.iter().map(|f| f.0).collect()
    }
}

/// Checks whether an existing [`EqTable`] matches the reactive element composition of `y` to `1e-9`
/// (tight cache-lookup check so distinct O/F ratios never collide).
fn eq_table_exact_match(t: &EqTable, mech: &Mech, y: &[f64]) -> bool {
    let yi: f64 = t.inert.iter().map(|&k| y[k].max(0.0)).sum();
    let frac = 1.0 - yi;
    if frac < 1e-9 {
        return false;
    }
    let in_tab: f64 = t.tab.iter().map(|&k| y[k].max(0.0)).sum();
    if (in_tab - frac).abs() > 1e-9 * frac {
        return false;
    }
    let bmax = t.b.iter().copied().fold(0.0f64, f64::max);
    if bmax <= 0.0 {
        return false;
    }
    for (j, el) in t.elems.iter().enumerate() {
        let bj: f64 =
            t.tab.iter().map(|&k| y[k].max(0.0) * mech.species[k].atoms(el) / mech.species[k].w).sum::<f64>() / frac;
        if (bj - t.b[j]).abs() > 1e-9 * bmax {
            return false;
        }
    }
    true
}

/// Returns a cached (or newly built) shifting-equilibrium table for `(mech, y)`.
/// Thread-safe and shared across cases / optimization evaluations with the same propellant mixture.
pub fn cached_eq_table(mech: &Mech, y: &[f64]) -> Option<Arc<EqTable>> {
    static EQ_CACHE: OnceLock<Mutex<HashMap<(String, String, usize), Vec<Arc<EqTable>>>>> = OnceLock::new();
    let cache = EQ_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (mech.file.clone(), mech.phase.clone(), mech.n());
    {
        let guard = cache.lock().unwrap();
        if let Some(list) = guard.get(&key)
            && let Some(hit) = list.iter().find(|t| eq_table_exact_match(t, mech, y))
        {
            return Some(hit.clone());
        }
    }
    // Build outside the lock; avoid spawning a nested thread pool if already inside Rayon.
    let budget = crate::run::thread_budget();
    let built = if budget < rayon::current_num_threads() && rayon::current_thread_index().is_none() {
        match rayon::ThreadPoolBuilder::new().num_threads(budget).build() {
            Ok(pool) => pool.install(|| EqTable::build(mech, y)),
            Err(_) => EqTable::build(mech, y),
        }
    } else {
        EqTable::build(mech, y)
    }?;
    let arc = Arc::new(built);
    let mut guard = cache.lock().unwrap();
    let list = guard.entry(key).or_default();
    if let Some(hit) = list.iter().find(|t| eq_table_exact_match(t, mech, y)) {
        return Some(hit.clone());
    }
    if list.len() >= 32 {
        list.remove(0);
    }
    list.push(arc.clone());
    Some(arc)
}

/// Post-step state of the last Cantera `Detailed` `react_uv` call on a volume/cell key, so an
/// untouched closed adiabatic volume continues CVODE in BDF-5 with its cached Jacobian.
struct LastCt {
    key: (u8, usize, usize),
    e: f64,
    rho: f64,
    rtol: f64,
    atol: f64,
    y_post: Vec<f64>,
    t_ct: f64,
    y_ct: Vec<f64>,
}

/// Chemistry context of one run (one case): the mechanism, and the Cantera solution if linked.
pub struct Chem {
    pub mech: Arc<Mech>,
    gas: Option<cantera::Gas>,
    /// Cantera species index of every mechanism species (None: same order)
    map: Option<Vec<usize>>,
    one_step: OneStepModel,
    pub rtol: f64,
    pub atol: f64,
    /// notes for the run log (fallbacks)
    pub notes: Vec<String>,
    /// element-potential equilibrium solver (warm-started per volume / pipe cell), used before Cantera
    fast: Option<Equil>,
    /// previous equilibrium of every volume / pipe cell: (site 0 volume 1 pipe, index, cell)
    warm: HashMap<(u8, usize, usize), Warm>,
    last_ct: Option<LastCt>,
}

impl Chem {
    /// `want_cantera`: a model uses equilibrium or detailed kinetics.
    pub fn new(mech: Arc<Mech>, want_cantera: bool) -> Result<Chem, String> {
        let mut gas = None;
        let mut map = None;
        let mut notes = vec![];
        if want_cantera {
            if cantera::available() {
                let path =
                    super::thermo::resolve(&mech.file).map(|p| p.display().to_string()).unwrap_or(mech.file.clone());
                let g = cantera::Gas::new(&path, &mech.phase)?;
                let names = g.species_names();
                if names.len() != mech.n() {
                    return Err(format!(
                        "Cantera reports {} species in {} but the thermodynamic data has {}",
                        names.len(),
                        mech.file,
                        mech.n()
                    ));
                }
                if names != mech.names() {
                    let m: Vec<usize> = mech
                        .names()
                        .iter()
                        .map(|n| names.iter().position(|x| x == n).ok_or(format!("species {n} not found by Cantera")))
                        .collect::<Result<_, _>>()?;
                    map = Some(m);
                }
                gas = Some(g);
            } else {
                notes.push("Cantera is not linked (scripts/build_cantera.sh): equilibrium uses complete combustion and detailed kinetics the global one-step model".into());
            }
        }
        let io2 = mech.index("O2");
        let ico2 = mech.index("CO2");
        let ih2o = mech.index("H2O");
        let in2 = mech.index("N2");
        let mut fuels = vec![];
        for k in 0..mech.n() {
            let s = &mech.species[k];
            // only stable fuels (radicals are left to detailed kinetics)
            let stable = matches!(
                s.name.to_uppercase().as_str(),
                "CH4"
                    | "C2H6"
                    | "C2H4"
                    | "C2H2"
                    | "C3H8"
                    | "C4H10"
                    | "NC4H10"
                    | "C7H16"
                    | "NC7H16"
                    | "C8H18"
                    | "IC8H18"
                    | "C10H22"
                    | "NC10H22"
                    | "C12H26"
                    | "NC12H26"
                    | "CH3OH"
                    | "C2H5OH"
                    | "H2"
                    | "CO"
                    | "NH3"
            );
            if !mech.is_fuel(k) || !stable {
                continue;
            }
            let (c, h, o, n) = (s.atoms("C"), s.atoms("H"), s.atoms("O"), s.atoms("N"));
            // the global reaction must hold every element: a fuel whose product species is missing from the
            // mechanism would lose mass and atoms (e.g. the nitrogen of NH3), so it is left unburnt
            let missing = [
                (c > 0.0 && ico2.is_none(), "CO2"),
                (h > 0.0 && ih2o.is_none(), "H2O"),
                (n > 0.0 && in2.is_none(), "N2"),
            ]
            .into_iter()
            .find(|m| m.0)
            .map(|m| m.1);
            if let Some(sp) = missing {
                notes.push(format!(
                    "global one-step chemistry: fuel {} skipped, the mechanism has no {sp} among its species",
                    s.name
                ));
                continue;
            }
            fuels.push((k, c + h / 4.0 - o / 2.0, c, h / 2.0, wd_data(&s.name), n / 2.0));
        }
        let fast = Some(Equil::new(&mech)).filter(|e| e.ok && gas.is_some());
        let one_step = OneStepModel { fuels, io2, ico2, ih2o, in2 };
        Ok(Chem { mech, gas, map, one_step, rtol: 1e-7, atol: 1e-14, notes, fast, warm: HashMap::new(), last_ct: None })
    }

    pub fn has_cantera(&self) -> bool {
        self.gas.is_some()
    }

    pub fn has_fast_equil(&self) -> bool {
        self.fast.is_some()
    }

    pub(crate) fn fast_equil(&self) -> Option<&Equil> {
        self.fast.as_ref()
    }

    pub(crate) fn one_step_model(&self) -> &OneStepModel {
        &self.one_step
    }

    fn to_ct(&self, y: &[f64]) -> Vec<f64> {
        match &self.map {
            None => y.to_vec(),
            Some(m) => {
                let mut v = vec![0.0; y.len()];
                for (k, ck) in m.iter().enumerate() {
                    v[*ck] = y[k];
                }
                v
            }
        }
    }
    fn ct_into(&self, yc: &[f64], y: &mut [f64]) {
        match &self.map {
            None => y.copy_from_slice(yc),
            Some(m) => {
                for (k, ck) in m.iter().enumerate() {
                    y[k] = yc[*ck];
                }
            }
        }
    }

    /// Equilibrium at fixed internal energy and density (T is the current temperature).
    pub fn equilibrate_uv(&mut self, t: f64, rho: f64, y: &mut [f64]) -> Result<(), String> {
        self.last_ct = None;
        match &self.gas {
            Some(g) => {
                let (_, ye) = g.equilibrate("UV", t, rho, &self.to_ct(y))?;
                self.ct_into(&ye, y);
            }
            None => {
                let yc = self.mech.complete_combustion(y)?;
                y.copy_from_slice(&yc);
            }
        }
        Ok(())
    }

    /// Adiabatic, isobaric equilibrium products of a mixture at (t, p): (T_ad, Y).
    pub fn equilibrate_hp(&mut self, t: f64, p: f64, y: &[f64]) -> Result<(f64, Vec<f64>), String> {
        self.last_ct = None;
        match &self.gas {
            Some(g) => {
                let (te, ye) = g.equilibrate("HP", t, p, &self.to_ct(y))?;
                let mut out = vec![0.0; y.len()];
                self.ct_into(&ye, &mut out);
                Ok((te, out))
            }
            None => {
                let yc = self.mech.complete_combustion(y)?;
                let h = self.mech.mix(y).h(t);
                let te = self.mech.mix(&yc).t_from_h(h, 2000.0);
                Ok((te, yc))
            }
        }
    }

    /// [`Chem::react`] for the volume or pipe cell `key` (site: 0 volume, 1 pipe; index; cell). Equilibrium
    /// is solved by the element-potential method warm-started from the previous solution of the same
    /// volume or cell (the same Gibbs minimum as Cantera's, without its iterations near the polynomial
    /// range limits); Cantera is the fallback.
    pub fn react_at(
        &mut self,
        key: (u8, usize, usize),
        kind: ChemKind,
        t: f64,
        rho: f64,
        e: f64,
        y: &mut [f64],
        dt: f64,
    ) -> Result<f64, String> {
        if kind == ChemKind::Equilibrium
            && let Some(fast) = &self.fast
        {
            let w = self.warm.entry(key).or_default();
            if let Some((te, ye)) = fast.uv(&self.mech, rho, e, y, t, w) {
                y.copy_from_slice(&ye);
                return Ok(te);
            }
            self.warm.remove(&key);
            // a fresh mixture (fuel just mixed into cold air: C and H only in a trace of fuel) gives a poor first
            // guess of the element potentials; retry from its complete-combustion products, which hold every
            // element in a major species, before falling back to Cantera
            if let Ok(yc) = self.mech.complete_combustion(y) {
                let mut w = Warm::default();
                if let Some((te, ye)) = fast.uv(&self.mech, rho, e, &yc, t, &mut w) {
                    y.copy_from_slice(&ye);
                    self.warm.insert(key, w);
                    return Ok(te);
                }
                // Below 500 K, thermal dissociation of complete-combustion products is negligible (< 1e-25)
                // and below 300 K Cantera's NASA7 polynomials are out of range; complete combustion is exact.
                let t_cc = self.mech.mix(&yc).t_from_e(e, t);
                if t_cc < 500.0 {
                    y.copy_from_slice(&yc);
                    return Ok(t_cc);
                }
            }
        }
        if kind == ChemKind::Detailed && self.gas.is_some() {
            let (rtol, atol) = (self.rtol, self.atol);
            let cont = self.last_ct.as_ref().is_some_and(|lc| {
                lc.key == key
                    && lc.rtol == rtol
                    && lc.atol == atol
                    && (e - lc.e).abs() <= 1e-13 * lc.e.abs().max(1.0)
                    && (rho - lc.rho).abs() <= 1e-13 * lc.rho.max(1e-30)
                    && y.len() == lc.y_post.len()
                    && y.iter().zip(&lc.y_post).all(|(a, b)| (a - b).abs() <= 1e-13)
            });
            let (t_in, mut yc) = if cont {
                let lc = self.last_ct.take().unwrap();
                (lc.t_ct, lc.y_ct)
            } else {
                self.last_ct = None;
                (t, self.to_ct(y))
            };
            let t_ct = self.gas.as_mut().unwrap().react_uv(t_in, rho, &mut yc, dt, rtol, atol)?;
            self.ct_into(&yc, y);
            let s: f64 = y.iter().sum();
            if s > 0.0 {
                y.iter_mut().for_each(|v| *v = v.max(0.0) / s);
            }
            self.last_ct = Some(LastCt { key, e, rho, rtol, atol, y_post: y.to_vec(), t_ct, y_ct: yc });
            return Ok(self.mech.mix(y).t_from_e(e, t_ct));
        }
        self.react(kind, t, rho, e, y, dt)
    }

    /// Advances the composition of a closed, adiabatic, constant-volume gas parcel over `dt`
    /// (`e` = specific internal energy, kept). Returns the new temperature.
    pub fn react(&mut self, kind: ChemKind, t: f64, rho: f64, e: f64, y: &mut [f64], dt: f64) -> Result<f64, String> {
        match kind {
            ChemKind::None => Ok(t),
            ChemKind::Equilibrium => {
                if let Ok(yc) = self.mech.complete_combustion(y) {
                    let t_cc = self.mech.mix(&yc).t_from_e(e, t);
                    if t_cc < 500.0 {
                        y.copy_from_slice(&yc);
                        return Ok(t_cc);
                    }
                }
                self.equilibrate_uv(t, rho, y)?;
                Ok(self.mech.mix(y).t_from_e(e, t))
            }
            ChemKind::Detailed if self.gas.is_some() => {
                self.last_ct = None;
                let (rtol, atol) = (self.rtol, self.atol);
                let mut yc = self.to_ct(y);
                let g = self.gas.as_mut().unwrap();
                g.react_uv(t, rho, &mut yc, dt, rtol, atol)?;
                self.ct_into(&yc, y);
                let s: f64 = y.iter().sum();
                if s > 0.0 {
                    y.iter_mut().for_each(|v| *v = v.max(0.0) / s);
                }
                Ok(self.mech.mix(y).t_from_e(e, t))
            }
            ChemKind::Detailed => self.one_step(t, rho, e, y, dt, 1.0, None),
            ChemKind::OneStep { scale, ea } => self.one_step(t, rho, e, y, dt, scale, ea),
        }
    }

    /// Global one-step oxidation of every fuel species (fuel + ν O2 → c CO2 + h/2 H2O + n/2 N2), sub-stepped so
    /// that no step consumes more than 20 % of the limiting reactant (no lower bound on the sub-step: a stiff
    /// ignition is resolved, and an error is returned if it needs more than [`MAX_SUBSTEPS`] sub-steps).
    pub fn one_step(
        &self,
        t: f64,
        rho: f64,
        e: f64,
        y: &mut [f64],
        dt: f64,
        scale: f64,
        ea: Option<f64>,
    ) -> Result<f64, String> {
        self.one_step_off(t, 0.0, rho, e, y, dt, scale, ea)
    }

    /// One-step kinetics whose Arrhenius rate is evaluated at the gas temperature plus `t_off`
    /// (stratified fresh-layer model of fed reactive ducts: the layer temperature differs from the
    /// cell's mixed temperature, and rises with the heat released).
    pub fn one_step_off(
        &self,
        t: f64,
        t_off: f64,
        rho: f64,
        e: f64,
        y: &mut [f64],
        dt: f64,
        scale: f64,
        ea: Option<f64>,
    ) -> Result<f64, String> {
        self.one_step.one_step_off(&self.mech, t, t_off, rho, e, y, dt, scale, ea)
    }

    /// Constant-volume ignition delay [s] of the one-step model (time of the steepest temperature rise).
    pub fn one_step_delay(&self, t0: f64, p: f64, y0: &[f64], scale: f64, ea: f64, t_max: f64) -> Option<f64> {
        let mix = self.mech.mix(y0);
        let rho = p / (mix.r * t0);
        let e = mix.e(t0);
        let mut y = y0.to_vec();
        let mut t = t0;
        let n = 4000;
        let h = t_max / n as f64;
        let (mut best, mut at) = (0.0, None);
        for i in 0..n {
            let t1 = self.one_step(t, rho, e, &mut y, h, scale, Some(ea)).ok()?;
            let rate = (t1 - t) / h;
            if rate > best {
                best = rate;
                at = Some((i as f64 + 0.5) * h);
            }
            t = t1;
        }
        if t - t0 < 300.0 { None } else { at }
    }

    /// Calibrates the one-step rate (multiplier and activation energy) to Cantera constant-volume
    /// ignition delays of mixture `y` at pressure `p` and temperatures t1 < t2.
    pub fn calibrate(&mut self, y: &[f64], p: f64, t1: f64, t2: f64) -> Result<(f64, f64, f64, f64), String> {
        self.last_ct = None;
        let Some(g) = &self.gas else { return Err("calibration needs Cantera".into()) };
        let yc = self.to_ct(y);
        let tau1 = g.ignition_delay(t1, p, &yc, 0.1)?.ok_or(format!("no ignition at {t1} K within 0.1 s"))?;
        let tau2 = g.ignition_delay(t2, p, &yc, 0.1)?.ok_or(format!("no ignition at {t2} K within 0.1 s"))?;
        // the one-step delay scales exactly with 1/A: the activation energy follows from the ratio
        // of the two delays (bisection), the multiplier from the delay at t1
        // delay at rate multiplier 1 (τ ∝ 1/A: evaluated at a multiplier that makes it ignite in a
        // resolvable window, then scaled back)
        // The multiplier is searched in both directions: with a low trial activation energy the unscaled rate
        // ignites faster than the shortest window resolves, with a high one slower than the longest.
        let delay = |t: f64, ea: f64| -> Option<f64> {
            for k in 0..8 {
                let up = 1e4_f64.powi(k);
                for scale in if k == 0 { vec![1.0] } else { vec![up, 1.0 / up] } {
                    let mut tm = 1e-7;
                    while tm < 1e2 {
                        if let Some(d) = self.one_step_delay(t, p, y, scale, ea, tm)
                            && d > 0.02 * tm
                        {
                            return Some(d * scale);
                        }
                        tm *= 10.0;
                    }
                }
            }
            None
        };
        let target = (tau1 / tau2).ln();
        let g = |ea: f64| -> Option<f64> { Some((delay(t1, ea)? / delay(t2, ea)?).ln() - target) };
        let ea0 = (RU * target / (1.0 / t1 - 1.0 / t2)).max(1e7);
        let (mut lo, mut hi) = (0.2 * ea0, 3.0 * ea0);
        for _ in 0..30 {
            let mid = 0.5 * (lo + hi);
            match g(mid) {
                Some(v) if v > 0.0 => hi = mid,
                Some(_) => lo = mid,
                None => hi = mid,
            }
        }
        let ea = 0.5 * (lo + hi);
        let m1 = delay(t1, ea).ok_or("the one-step model does not ignite")?;
        Ok((m1 / tau1, ea, tau1, tau2))
    }

    pub fn flame_speed(&self, t: f64, p: f64, y: &[f64]) -> Result<f64, String> {
        let Some(g) = &self.gas else { return Err("the laminar flame speed needs Cantera".into()) };
        g.flame_speed(t, p, &self.to_ct(y), &crate::model::ChemSettings::default())
    }
}

/// Chapman–Jouguet detonation speed [m/s] of mixture `y` at (t0, p0), products of complete
/// combustion at frozen composition (Rayleigh line tangent to the product Hugoniot). Without the
/// dissociation of the products this is an upper bound (H2–air: ≈ 5 % above the equilibrium value);
/// [`Chem::cj_speed`] gives the equilibrium value with Cantera.
pub fn cj_speed(mech: &Mech, y: &[f64], t0: f64, p0: f64) -> Result<f64, String> {
    let m1 = mech.mix(y);
    let yb = mech.complete_combustion(y)?;
    let m2 = mech.mix(&yb);
    let rho1 = p0 / (m1.r * t0);
    let h1 = m1.h(t0);
    // for a density ratio r = ρ2/ρ1, the Hugoniot h2 − h1 = ½ (p2 − p1)(1/ρ1 + 1/ρ2) gives T2;
    // the Rayleigh line gives D² = (p2 − p1) / (ρ1 (1 − 1/r)); CJ = minimum D over r
    let d_of = |r: f64| -> Option<f64> {
        let rho2 = r * rho1;
        let mut t2 = 3000.0;
        for _ in 0..60 {
            let p2 = rho2 * m2.r * t2;
            let f = m2.h(t2) - h1 - 0.5 * (p2 - p0) * (1.0 / rho1 + 1.0 / rho2);
            let df = m2.cp(t2) - 0.5 * rho2 * m2.r * (1.0 / rho1 + 1.0 / rho2);
            let dt = f / df;
            t2 = (t2 - dt).clamp(300.0, 8000.0);
            if dt.abs() < 1e-6 {
                break;
            }
        }
        let p2 = rho2 * m2.r * t2;
        let d2 = (p2 - p0) / (rho1 * (1.0 - 1.0 / r));
        if d2 > 0.0 { Some(d2.sqrt()) } else { None }
    };
    let mut best = f64::INFINITY;
    let mut r = 1.05;
    while r < 3.0 {
        if let Some(d) = d_of(r) {
            best = best.min(d);
        }
        r += 0.005;
    }
    if best.is_finite() { Ok(best) } else { Err("no Chapman–Jouguet solution".into()) }
}

impl Chem {
    /// Chapman–Jouguet detonation speed [m/s] with products at chemical equilibrium (Cantera, dissociation
    /// included): for a density ratio r = ρ2/ρ1 the Hugoniot h2(T2, Y_eq(T2, ρ2)) − h1 = ½(p2 − p1)(1/ρ1 + 1/ρ2)
    /// gives T2, the Rayleigh line D² = (p2 − p1)/(ρ1(1 − 1/r)); CJ is the minimum of D over r.
    /// Without Cantera: the frozen complete-combustion value of [`cj_speed`] (an upper bound); the flag says
    /// whether the products were at equilibrium.
    pub fn cj_speed(&self, y: &[f64], t0: f64, p0: f64) -> Result<(f64, bool), String> {
        let Some(g) = &self.gas else { return cj_speed(&self.mech, y, t0, p0).map(|d| (d, false)) };
        let mech = &self.mech;
        let m1 = mech.mix(y);
        let rho1 = p0 / (m1.r * t0);
        let h1 = m1.h(t0);
        let yb = mech.complete_combustion(y)?;
        let yct = self.to_ct(&yb);
        let d_of = |r: f64| -> Option<f64> {
            let rho2 = r * rho1;
            // Hugoniot residual at T (increasing in T)
            let f = |t: f64| -> Option<(f64, f64)> {
                let (_, ye_ct) = g.equilibrate("TV", t, rho2, &yct).ok()?;
                let mut ye = vec![0.0; ye_ct.len()];
                self.ct_into(&ye_ct, &mut ye);
                let m2 = mech.mix(&ye);
                let p2 = rho2 * m2.r * t;
                Some((m2.h(t) - h1 - 0.5 * (p2 - p0) * (1.0 / rho1 + 1.0 / rho2), p2))
            };
            let (mut lo, mut hi) = (t0.max(300.0), 7000.0);
            let (flo, fhi) = (f(lo)?.0, f(hi)?.0);
            if flo > 0.0 || fhi < 0.0 {
                return None;
            }
            for _ in 0..40 {
                let m = 0.5 * (lo + hi);
                if f(m)?.0 < 0.0 {
                    lo = m
                } else {
                    hi = m
                }
                if hi - lo < 0.05 {
                    break;
                }
            }
            let (_, p2) = f(0.5 * (lo + hi))?;
            let d2 = (p2 - p0) / (rho1 * (1.0 - 1.0 / r));
            (d2 > 0.0).then(|| d2.sqrt())
        };
        // coarse scan, then golden-section refinement around the minimum
        let mut best = (f64::INFINITY, 0.0);
        let mut r = 1.2;
        while r <= 2.6 {
            if let Some(d) = d_of(r)
                && d < best.0
            {
                best = (d, r);
            }
            r += 0.05;
        }
        if !best.0.is_finite() {
            return Err("no Chapman–Jouguet solution with equilibrium products".into());
        }
        let gr = 0.5 * (5f64.sqrt() - 1.0);
        let (mut a, mut b) = (best.1 - 0.05, best.1 + 0.05);
        let mut c = b - gr * (b - a);
        let mut d = a + gr * (b - a);
        let (mut fc, mut fd) = (d_of(c).unwrap_or(f64::INFINITY), d_of(d).unwrap_or(f64::INFINITY));
        for _ in 0..25 {
            if fc < fd {
                b = d;
                d = c;
                fd = fc;
                c = b - gr * (b - a);
                fc = d_of(c).unwrap_or(f64::INFINITY);
            } else {
                a = c;
                c = d;
                fc = fd;
                d = a + gr * (b - a);
                fd = d_of(d).unwrap_or(f64::INFINITY);
            }
        }
        Ok((fc.min(fd).min(best.0), true))
    }

    /// Burns `dm` kg of fuel species `k` in a parcel of species masses `ms` with the global
    /// reaction fuel + ν O2 → c CO2 + h/2 H2O + n/2 N2 (limited by the fuel and oxygen present). Returns the mass burned.
    pub fn burn(&self, ms: &mut [f64], k: usize, dm: f64) -> f64 {
        self.one_step.burn(&self.mech, ms, k, dm)
    }
    /// Fuel species handled by the global reaction.
    pub fn fuel_species(&self) -> Vec<usize> {
        self.one_step.fuel_species()
    }
}
