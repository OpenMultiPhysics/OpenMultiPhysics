//! Reactions of the transported species in a CFD lattice: global one-step kinetics, one irreversible step per fuel
//! (F + ν O2 → a CO2 + b H2O + c N2 at the rate of Westbrook & Dryer 1981, or calibrated to Cantera ignition delays),
//! evaluated in every fluid cell by the `omp-lbm` helper (kernel `omp_ch_react`, command `REACT`, see
//! `lbm/PROTOCOL.md`) after each transport update of the scalars, over the same LBM steps (operator splitting).
//!
//! Model (rate law: Westbrook & Dryer 1981, Combust. Sci. Technol. 27:31–43; one-step chemistry with equal heat
//! capacities: Poinsot & Veynante 2005, Theoretical and Numerical Combustion, 2nd ed., ch. 1; operator splitting:
//! Strang 1968, SIAM J. Numer. Anal. 5:506–517):
//! * rates ω = A·exp(−Ta/T)·c_F^m·c_O^n [kmol/(m³·s)] with the concentrations c = ρ_g·Y/W of the ideal gas at the
//!   pressure of the Gas Setup and the temperature of the cell: the composition of a parcel follows the constant-pressure
//!   reactor of its own temperature, also where the lattice (constant density) does not expand it;
//! * energy: the lattice temperature is the enthalpy above T0 over the heat capacity of the domain fluid,
//!   θ = (h − h_Y(T0))/(c_p·T_scale) (the convention of the gas inlets: the formation enthalpy stays with the species);
//!   burning a unit fuel mass raises θ by q_F/(c_p·T_scale), q_F the heat of reaction at T0, so the lattice's energy
//!   balance holds exactly; the rates use the temperature at which the ambient mixture holds that enthalpy (table);
//! * integration per cell: exponential decay of the limiting reactant over a substep (bounded and positive at any
//!   stiffness) with the rates of the substep's midpoint (second order), substeps limited by a temperature rise.
//!
//! [`Table`] builds the helper's table from the mechanism of the Gas Setup; [`Table::react_cell`] is the same scheme in
//! double precision (reference for the tests and the examples' expected values).

use crate::gas::chem::wd_data;
use crate::gas::thermo::{Mech, RU};

/// Choices of the domain attribute `reaction`.
pub const REACTIONS: &[&str] = &[
    "None (frozen mixing)",
    "Global one-step (Westbrook–Dryer)",
    "Global one-step (calibrated to Cantera ignition delay)",
];
/// Reactions the helper holds per cell.
pub const MAX_REACTIONS: usize = 4;
/// Values of the temperature table T(θ).
pub const NT: usize = 64;
/// Substeps of a cell per update at most (the last one takes the rest of the time).
pub const MAX_SUBSTEPS: u32 = 256;

/// One global step: fuel + ν O2 → products, per unit fuel mass.
#[derive(Clone, Debug)]
pub struct Step {
    pub fuel: String,
    /// indices of the fuel and of O2 among the transported species
    pub i_f: usize,
    pub i_o: usize,
    /// ln of the rate constant (kmol, m³, s), activation temperature [K], orders of the fuel and of O2
    pub ln_a: f64,
    pub ta: f64,
    pub m: f64,
    pub n: f64,
    /// molar masses of the fuel and of O2 [kg/kmol], O2 mass per fuel mass
    pub w_f: f64,
    pub w_o: f64,
    pub s_o: f64,
    /// heat of reaction at T0 per unit fuel mass [J/kg] (products as gas)
    pub q: f64,
    /// lattice temperature rise per unit fuel mass fraction burned (0: no temperature field, isothermal kinetics)
    pub dth: f64,
    /// mass change of every transported species per unit fuel mass burned (products that are not transported join the rest)
    pub s: Vec<f64>,
}

/// The reactions of a domain: the helper's table and the bookkeeping of the host.
#[derive(Clone, Debug)]
pub struct Table {
    pub steps: Vec<Step>,
    /// temperature [K] at NT lattice temperatures from th_lo to th_hi
    pub t_tab: Vec<f64>,
    pub th_lo: f64,
    pub th_hi: f64,
    /// 1/W of the transported species and of the lumped rest [kmol/kg]
    pub winv: Vec<f64>,
    pub winv_rest: f64,
    /// pressure of the concentrations [Pa], seconds per LBM step, θ cap of a reaction per substep
    pub p: f64,
    pub dts: f64,
    pub cap: f64,
    /// heat capacity of the domain fluid [J/(kg·K)] and the temperature scale of the lattice [K]
    pub cp: f64,
    pub t_scale: f64,
    pub t0: f64,
}

/// Rate constants: Westbrook–Dryer of every fuel times `mult`, with the activation energy `ea` [J/kmol] instead of the
/// tabulated one when given.
#[derive(Clone, Copy, Debug)]
pub struct Rate {
    pub mult: f64,
    pub ea: Option<f64>,
}

/// Atoms of a fuel that the global step handles (C, H, O, N); an error for other elements.
fn chon(mech: &Mech, k: usize) -> Result<(f64, f64, f64, f64), String> {
    let s = &mech.species[k];
    if let Some((e, _)) = s.elems.iter().find(|(e, n)| *n > 0.0 && !matches!(e.as_str(), "C" | "H" | "O" | "N")) {
        return Err(format!(
            "{} contains {e}: the global one-step reaction handles fuels of C, H, O and N only",
            s.name
        ));
    }
    Ok((s.atoms("C"), s.atoms("H"), s.atoms("O"), s.atoms("N")))
}

/// The fuels that burn (mechanism indices): the names of `list` (comma separated), else every fuel species among the
/// transported ones (`transported`: mechanism indices).
pub fn fuels(mech: &Mech, list: &str, transported: &[usize]) -> Result<Vec<usize>, String> {
    let names: Vec<&str> = list.split([',', ';', ' ']).map(str::trim).filter(|s| !s.is_empty()).collect();
    let mut out = vec![];
    if names.is_empty() {
        out.extend(transported.iter().copied().filter(|k| mech.is_fuel(*k)));
        if out.is_empty() {
            return Err(
                "reactions in the flow need a fuel: list it in 'Fuels' or among the 'Transported species'".into()
            );
        }
    } else {
        for n in names {
            let k = mech
                .index(n)
                .ok_or_else(|| format!("fuel '{n}' is not in the mechanism {} of the Gas Setup", mech.file))?;
            if !mech.is_fuel(k) {
                return Err(format!(
                    "'{n}' does not burn (no C or H, or a product): it cannot be a fuel of the reactions"
                ));
            }
            if !out.contains(&k) {
                out.push(k);
            }
        }
    }
    if out.len() > MAX_REACTIONS {
        return Err(format!("at most {MAX_REACTIONS} fuels react in the flow ({} given)", out.len()));
    }
    for k in &out {
        chon(mech, *k)?;
    }
    Ok(out)
}

/// The species the reactions need transported (mechanism names): the fuels, O2 and the products CO2 and H2O they form.
pub fn species_needed(mech: &Mech, fuels: &[usize]) -> Result<Vec<String>, String> {
    let need = |n: &str| {
        mech.index(n)
            .map(|k| mech.species[k].name.clone())
            .ok_or_else(|| format!("reactions in the flow need {n} in the mechanism {} of the Gas Setup", mech.file))
    };
    let mut out: Vec<String> = fuels.iter().map(|k| mech.species[*k].name.clone()).collect();
    out.push(need("O2")?);
    let (mut c, mut h) = (false, false);
    for k in fuels {
        let (nc, nh, _, _) = chon(mech, *k)?;
        c |= nc > 0.0;
        h |= nh > 0.0;
    }
    if c {
        out.push(need("CO2")?);
    }
    if h {
        out.push(need("H2O")?);
    }
    Ok(out)
}

impl Table {
    /// Builds the reactions of the fuels `fuels` (mechanism indices) for the transported species `idx` (mechanism
    /// indices; they contain the fuels and O2), the ambient composition `y_amb` (all species, mass fractions) and the
    /// lumped rest of molar mass `w_rest`. `t0` [K], `cp` [J/(kg·K)], `t_scale` [K]: the fluid temperature, heat capacity and
    /// temperature scale of the domain; `heat`: the domain carries a temperature (else isothermal kinetics at T0);
    /// `p` [Pa]; `dts`: seconds per LBM step; `dt_cap`: temperature rise [K] of a reaction per chemistry substep.
    pub fn build(
        mech: &Mech,
        idx: &[usize],
        fuels: &[usize],
        y_amb: &[f64],
        w_rest: f64,
        rate: Rate,
        t0: f64,
        cp: f64,
        t_scale: f64,
        heat: bool,
        p: f64,
        dts: f64,
        dt_cap: f64,
    ) -> Result<Table, String> {
        let pos = |k: usize| idx.iter().position(|x| *x == k);
        let io2m = mech.index("O2").ok_or("reactions in the flow need O2 in the mechanism")?;
        let i_o = pos(io2m).ok_or("O2 must be a transported species")?;
        let h_k = |k: usize, t: f64| mech.species[k].h_rt(t) * RU * t; // J/kmol
        let mut steps = vec![];
        for &kf in fuels {
            let i_f = pos(kf).ok_or_else(|| format!("{} must be a transported species", mech.species[kf].name))?;
            let (c, h, o, n) = chon(mech, kf)?;
            let nu_o = c + h / 4.0 - o / 2.0;
            if nu_o <= 0.0 {
                return Err(format!("{} needs no oxygen to burn", mech.species[kf].name));
            }
            let w_f = mech.species[kf].w;
            let w_o = mech.species[io2m].w;
            let mut s = vec![0.0; idx.len()];
            s[i_f] = -1.0;
            s[i_o] = -nu_o * w_o / w_f;
            let mut dh = -h_k(kf, t0) - nu_o * h_k(io2m, t0); // J/kmol of fuel: products − reactants
            for (pn, nu) in [("CO2", c), ("H2O", h / 2.0), ("N2", n / 2.0)] {
                if nu <= 0.0 {
                    continue;
                }
                let kp = mech
                    .index(pn)
                    .ok_or_else(|| format!("reactions in the flow need {pn} in the mechanism {}", mech.file))?;
                dh += nu * h_k(kp, t0);
                if let Some(i) = pos(kp) {
                    s[i] += nu * mech.species[kp].w / w_f;
                }
            }
            let q = -dh / w_f;
            let wd = wd_data(&mech.species[kf].name);
            let ea = rate.ea.unwrap_or(wd.ea * 4184.0);
            // Westbrook–Dryer: A in (cm³/mol)^(m+n−1)/s with concentrations in mol/cm³ = 10⁻³ kmol/m³, ω in mol/(cm³·s) = 10³ kmol/(m³·s)
            let ln_a = (rate.mult.max(1e-300) * wd.a).ln() + 1e3f64.ln() + (wd.m + wd.n) * 1e-3f64.ln();
            steps.push(Step {
                fuel: mech.species[kf].name.clone(),
                i_f,
                i_o,
                ln_a,
                ta: ea / RU,
                m: wd.m,
                n: wd.n,
                w_f,
                w_o,
                s_o: nu_o * w_o / w_f,
                q,
                dth: if heat { q / (cp * t_scale) } else { 0.0 },
                s,
            });
        }
        // temperature of the lattice temperature: the ambient mixture at the enthalpy h(T0) + c_p·T_scale·θ
        let mix = mech.mix(y_amb);
        let (tlo_m, thi_m) = mech.t_range();
        let t_lo = (t0 - 300.0).max(tlo_m.max(200.0));
        let t_hi = thi_m.min(3500.0);
        if t_hi < t0 + 100.0 {
            return Err(format!(
                "the fluid temperature {t0} K is too close to the upper end of the mechanism's thermodynamic data ({t_hi} K)"
            ));
        }
        let h0 = mix.h(t0);
        let th = |t: f64| (mix.h(t) - h0) / (cp * t_scale);
        let (th_lo, th_hi) = (th(t_lo), th(t_hi));
        let mut t_tab = Vec::with_capacity(NT);
        let mut guess = t_lo;
        for j in 0..NT {
            let thj = th_lo + (th_hi - th_lo) * j as f64 / (NT - 1) as f64;
            guess = mix.t_from_h(h0 + thj * cp * t_scale, guess);
            t_tab.push(guess);
        }
        let winv = idx.iter().map(|k| 1.0 / mech.species[*k].w).collect();
        Ok(Table {
            steps,
            t_tab,
            th_lo,
            th_hi,
            winv,
            winv_rest: 1.0 / w_rest.max(1e-3),
            p,
            dts,
            cap: dt_cap * mix.cp(t0) / (cp * t_scale),
            cp,
            t_scale,
            t0,
        })
    }

    /// The REACT command line and its payload.
    pub fn command(&self) -> (String, Vec<f32>) {
        let line = format!(
            "REACT {} {:e} {:e} {:e} {:e} {:e} {:e} {}",
            self.steps.len(),
            self.p,
            self.dts,
            self.cap,
            self.th_lo,
            self.th_hi,
            self.winv_rest,
            MAX_SUBSTEPS
        );
        let mut pay: Vec<f32> = self.t_tab.iter().map(|v| *v as f32).collect();
        pay.extend(self.winv.iter().map(|v| *v as f32));
        for s in &self.steps {
            pay.extend(
                [s.ln_a, s.ta, s.m, s.n, s.i_f as f64, s.i_o as f64, s.w_f, s.w_o, s.s_o, s.dth]
                    .iter()
                    .map(|v| *v as f32),
            );
            pay.extend(s.s.iter().map(|v| *v as f32));
        }
        (line, pay)
    }

    /// Temperature [K] of the lattice temperature θ (the table, as the kernel reads it).
    pub fn temperature(&self, th: f64) -> f64 {
        let u = ((th - self.th_lo) / (self.th_hi - self.th_lo) * (NT - 1) as f64).clamp(0.0, (NT - 1) as f64 - 1e-3);
        let i = u as usize;
        let f = u - i as f64;
        self.t_tab[i] * (1.0 - f) + self.t_tab[i + 1] * f
    }

    /// Temperature rise [K, air-equivalent: heat release over the domain's c_p] of complete burning of the transported
    /// composition `y`, the reactions in turn on the O2 that is left.
    pub fn dt_ad(&self, y: &[f64]) -> f64 {
        let mut y = y.to_vec();
        let mut e = 0.0;
        for s in &self.steps {
            let z = y[s.i_f].min(y[s.i_o] / s.s_o).max(0.0);
            for (k, v) in y.iter_mut().enumerate() {
                *v += s.s[k] * z;
            }
            e += s.q * z;
        }
        e / self.cp
    }

    fn rho(&self, y: &[f64], t: f64) -> f64 {
        let rest = (1.0 - y.iter().sum::<f64>()).max(0.0);
        let inv: f64 = y.iter().zip(&self.winv).map(|(a, b)| a * b).sum::<f64>() + rest * self.winv_rest;
        self.p / (RU * t.max(50.0) * inv.max(1e-6))
    }

    fn lambda(s: &Step, y: &[f64], t: f64, rho: f64) -> f64 {
        let yf = y[s.i_f].max(1e-12);
        let yo = y[s.i_o].max(1e-12 * s.s_o);
        let z = yf.min(yo / s.s_o);
        let l = s.ln_a - s.ta / t.max(50.0)
            + s.m * (rho * yf / s.w_f).ln()
            + s.n * (rho * yo / s.w_o).ln()
            + (s.w_f / (rho * z)).ln();
        l.min(69.0).exp()
    }

    fn z(s: &Step, y: &[f64]) -> f64 {
        y[s.i_f].min(y[s.i_o] / s.s_o).max(0.0)
    }

    /// Applies the fuel burns `dz` of the reactions, all evaluated on the same state `y`, to `y` and `th` (kernel
    /// `omp_ch_apply`). Reactions that share a reactant (O2 of several fuels) may together demand more of it than `y`
    /// holds: every reactant whose total demand D_k = Σ_q max(−s_qk, 0)·dz_q exceeds y_k scales all reactions that
    /// consume it by y_k/D_k (each reaction by the smallest factor of its reactants; production within the substep is not
    /// counted). No species goes negative, every reaction keeps its stoichiometry (elements, mass and the heat dθ·dz stay
    /// balanced), and the result does not depend on the order of the reactions: the sums are formed before they are
    /// added to the state. `dz` returns the burns applied.
    fn apply(&self, y: &mut [f64], th: &mut f64, dz: &mut [f64]) {
        let mut a = vec![1.0f64; self.steps.len()];
        for (k, yk) in y.iter().enumerate() {
            let mut d = 0.0;
            for (q, s) in self.steps.iter().enumerate() {
                d += (-s.s[k]).max(0.0) * dz[q];
            }
            if d > *yk {
                let f = yk.max(0.0) / d;
                for (q, s) in self.steps.iter().enumerate() {
                    if s.s[k] < 0.0 {
                        a[q] = a[q].min(f);
                    }
                }
            }
        }
        for (v, f) in dz.iter_mut().zip(&a) {
            *v *= f;
        }
        for (k, v) in y.iter_mut().enumerate() {
            let mut d = 0.0;
            for (q, s) in self.steps.iter().enumerate() {
                d += s.s[k] * dz[q];
            }
            *v = (*v + d).max(0.0); // the bound acts on round-off only
        }
        let mut d = 0.0;
        for (q, s) in self.steps.iter().enumerate() {
            d += s.dth * dz[q];
        }
        *th += d;
    }

    /// The kernel's scheme in double precision: reacts the mass fractions `y` and the lattice temperature `th` of one
    /// cell over `dt` seconds, adds the fuel burned per reaction (mass fraction) to `b`, returns the substeps.
    pub fn react_cell(&self, y: &mut [f64], th: &mut f64, dt: f64, b: &mut [f64]) -> u32 {
        let nr = self.steps.len();
        let (mut lam, mut zz, mut dz) = (vec![0.0; nr], vec![0.0; nr], vec![0.0; nr]);
        let mut left = dt;
        let mut it = 0;
        while left > 0.0 && it < MAX_SUBSTEPS {
            it += 1;
            let t = self.temperature(*th);
            let rho = self.rho(y, t);
            let mut h = left;
            for (q, s) in self.steps.iter().enumerate() {
                lam[q] = Self::lambda(s, y, t, rho);
                zz[q] = Self::z(s, y);
                let qz = zz[q] * s.dth;
                if it < MAX_SUBSTEPS && qz > self.cap && lam[q] > 0.0 {
                    h = h.min(-(-self.cap / qz).ln_1p() / lam[q]);
                }
            }
            let mut yh = y.to_vec();
            let mut thh = *th;
            for (d, (z, l)) in dz.iter_mut().zip(zz.iter().zip(&lam)) {
                *d = z * (1.0 - (-l * 0.5 * h).exp());
            }
            self.apply(&mut yh, &mut thh, &mut dz); // predictor: the state at h/2
            let th_m = self.temperature(thh);
            let rho_m = self.rho(&yh, th_m);
            for (q, s) in self.steps.iter().enumerate() {
                // the rates of the midpoint on the limiting reactants of the present state
                dz[q] = zz[q] * (1.0 - (-Self::lambda(s, &yh, th_m, rho_m) * h).exp());
            }
            self.apply(y, th, &mut dz);
            for (bq, d) in b.iter_mut().zip(&dz) {
                *bq += d;
            }
            left -= h;
            if left < 1e-6 * dt {
                left = 0.0;
            }
        }
        it
    }

    /// Isothermal pseudo-first-order rate constant [1/s] of reaction `q` at the temperature `t` for the composition `y`
    /// (transported species): ω·W_F/(ρ_g·Z), the Damköhler number of a residence time τ is k·τ.
    pub fn rate_constant(&self, q: usize, y: &[f64], t: f64) -> f64 {
        Self::lambda(&self.steps[q], y, t, self.rho(y, t))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gas::thermo::load;

    /// Dilute hydrogen in air at 900 K (x_H2 = 0.01): H2, O2, H2O transported, rest N2.
    fn h2_table(heat: bool) -> (Table, Vec<f64>) {
        let m = load("gri30.yaml", "").unwrap();
        let y_amb = m.y_of_x("H2:0.01, O2:0.2079, N2:0.7821").unwrap();
        let idx: Vec<usize> = ["H2", "O2", "H2O"].iter().map(|n| m.index(n).unwrap()).collect();
        let fu = fuels(&m, "", &idx).unwrap();
        let tab = Table::build(
            &m,
            &idx,
            &fu,
            &y_amb,
            28.0134,
            Rate { mult: 1.0, ea: None },
            900.0,
            1121.0,
            1.0,
            heat,
            101325.0,
            2e-5,
            10.0,
        )
        .unwrap();
        let y: Vec<f64> = idx.iter().map(|k| y_amb[*k]).collect();
        (tab, y)
    }

    #[test]
    fn heat_of_reaction_and_table() {
        let (tab, y) = h2_table(true);
        let s = &tab.steps[0];
        // H2 + ½ O2 → H2O(g): 241.8 MJ/kmol at 298 K (≈ 245 MJ/kmol at 900 K) over 2.016 kg/kmol
        assert!((s.q / 1e6 - 122.6).abs() < 0.5, "q_F {}", s.q);
        assert!((s.s_o - 7.94).abs() < 0.01);
        // element balance of the step: Σ s_k = 0 (all products transported)
        assert!(s.s.iter().sum::<f64>().abs() < 1e-12);
        // the table inverts the enthalpy: θ = 0 at T0
        assert!((tab.temperature(0.0) - 900.0).abs() < 0.5);
        // adiabatic rise of the lattice: Y_H2·q_F/c_p ≈ 77 K
        assert!((tab.dt_ad(&y) - 77.1).abs() < 0.5, "{}", tab.dt_ad(&y));
    }

    /// 0D adiabatic batch: the burned fraction at 12 ms against a fine RK4 integration of the same rate law (independent
    /// Python integration: 0.9453), second order in the substep cap, and the exact energy closure θ = dθ·burned.
    #[test]
    fn batch_second_order() {
        let (tab, y0) = h2_table(true);
        let rk4 = {
            let s = &tab.steps[0];
            let f = |y: &[f64], th: f64| -> (Vec<f64>, f64) {
                let t = tab.temperature(th);
                let r = Table::lambda(s, y, t, tab.rho(y, t)) * Table::z(s, y);
                (s.s.iter().map(|v| v * r).collect(), s.dth * r)
            };
            let (mut y, mut th) = (y0.clone(), 0.0);
            let n = 20000;
            let h = 0.012 / n as f64;
            let ax = |a: &[f64], b: &[f64], c: f64| a.iter().zip(b).map(|(x, z)| x + c * z).collect::<Vec<f64>>();
            for _ in 0..n {
                let (a1, b1) = f(&y, th);
                let (a2, b2) = f(&ax(&y, &a1, 0.5 * h), th + 0.5 * h * b1);
                let (a3, b3) = f(&ax(&y, &a2, 0.5 * h), th + 0.5 * h * b2);
                let (a4, b4) = f(&ax(&y, &a3, h), th + h * b3);
                for k in 0..y.len() {
                    y[k] += h / 6.0 * (a1[k] + 2.0 * a2[k] + 2.0 * a3[k] + a4[k]);
                }
                th += h / 6.0 * (b1 + 2.0 * b2 + 2.0 * b3 + b4);
            }
            y[0]
        };
        assert!((1.0 - rk4 / y0[0] - 0.9453).abs() < 0.003, "burned {}", 1.0 - rk4 / y0[0]);
        let mut errs = vec![];
        for cap in [20.0, 10.0, 5.0] {
            let mut t2 = tab.clone();
            t2.cap = cap * tab.cap / 10.0;
            let (mut y, mut th, mut b) = (y0.clone(), 0.0, vec![0.0]);
            t2.react_cell(&mut y, &mut th, 0.012, &mut b);
            assert!((th - tab.steps[0].dth * b[0]).abs() < 1e-9);
            errs.push((y[0] - rk4).abs() / y0[0]);
        }
        // order ≈ 2 (Python replica: 4.7e-3, 9.6e-4, 2.0e-4)
        assert!(errs[0] / errs[1] > 3.0 && errs[1] / errs[2] > 3.0, "{errs:?}");
        assert!(errs[1] < 2e-3, "{errs:?}");
    }

    /// Stiff limit: a block much longer than the burn time stays bounded (substeps ≤ ΔT_ad/cap + 1) and burns everything.
    #[test]
    fn stiff_bounded() {
        let (tab, y0) = h2_table(true);
        let (mut y, mut th, mut b) = (y0.clone(), 0.0, vec![0.0]);
        let it = tab.react_cell(&mut y, &mut th, 10.0, &mut b);
        assert!(it <= 9, "substeps {it}");
        assert!(y[0] < 1e-9 && y.iter().all(|v| *v >= 0.0));
        assert!((th - tab.dt_ad(&y0)).abs() < 1e-6);
    }

    /// Two fuels (CH4, H2) competing for too little O2 (stoichiometric need 0.159 against Y_O2 = 0.05): the reactions
    /// share the O2 in proportion to their demand within a substep, so the result does not depend on the order of the
    /// fuels (bit for bit with two reactions), no species goes negative, the elements and the energy θ = Σ dθ·b close.
    /// Float32 replica of the kernel: the sequential update burned 9× more CH4 with CH4 listed first.
    #[test]
    fn competing_fuels_share_o2_independent_of_order() {
        let m = load("gri30.yaml", "").unwrap();
        let idx: Vec<usize> = ["CH4", "H2", "O2", "CO2", "H2O"].iter().map(|n| m.index(n).unwrap()).collect();
        let y_amb = m.y_of_x("O2:0.21, N2:0.79").unwrap();
        let y0 = [0.02, 0.01, 0.05, 0.0, 0.0];
        let atoms = |y: &[f64]| -> [f64; 3] {
            let mut e = [0.0; 3];
            for (k, mk) in idx.iter().enumerate() {
                let (c, h, o, _) = chon(&m, *mk).unwrap();
                let n = y[k] / m.species[*mk].w;
                e[0] += c * n;
                e[1] += h * n;
                e[2] += o * n;
            }
            e
        };
        let mut out = vec![];
        for list in ["CH4, H2", "H2, CH4"] {
            let fu = fuels(&m, list, &idx).unwrap();
            let tab = Table::build(
                &m,
                &idx,
                &fu,
                &y_amb,
                28.0134,
                Rate { mult: 1.0, ea: None },
                900.0,
                1121.0,
                1.0,
                true,
                101325.0,
                2e-5,
                10.0,
            )
            .unwrap();
            let (mut y, mut th, mut b) = (y0.to_vec(), 600.0, vec![0.0; 2]);
            let it = tab.react_cell(&mut y, &mut th, 10.0, &mut b);
            assert!(y.iter().all(|v| *v >= 0.0), "{list}: {y:?}");
            assert!(
                y[2] < 1e-12 && y[0] > 0.0 && y[1] > 0.0,
                "{list}: the O2 runs out first, both fuels are left: {y:?}"
            );
            for (j, (a0, a1)) in atoms(&y0[..]).iter().zip(atoms(&y)).enumerate() {
                assert!((a1 - a0).abs() < 1e-12 * a0.max(1e-3), "{list}: element {j} {a0} → {a1}");
            }
            let heat: f64 = tab.steps.iter().zip(&b).map(|(s, bq)| s.dth * bq).sum();
            assert!((th - 600.0 - heat).abs() < 1e-9 * heat, "{list}: θ rise {} vs Σ dθ·b {heat}", th - 600.0);
            let mut bf: Vec<(String, f64)> = tab.steps.iter().zip(&b).map(|(s, bq)| (s.fuel.clone(), *bq)).collect();
            bf.sort_by(|a, c| a.0.cmp(&c.0));
            assert!(bf.iter().all(|(_, v)| *v > 0.0), "{list}: both fuels burn {bf:?}");
            out.push((y, th, bf, it));
        }
        assert_eq!(out[0], out[1], "the result depends on the order of the fuels");
    }
}
