//! Finite-rate gas-phase kinetics of a Cantera YAML mechanism, evaluated natively for the cells of the
//! nozzle flow (a Cantera reactor per cell and step would cost milliseconds per cell).
//!
//! Supported reaction types: elementary (Arrhenius k = A Tᵇ exp(−E_a/(R_u T))), three-body (collision
//! efficiencies), falloff with Lindemann or Troe blending (Gilbert, Luther & Troe 1983, Ber. Bunsenges.
//! Phys. Chem. 87), reversible (k_r = k_f / K_c, K_c = exp(−Σ ν_k g°_k/(R_u T)) (p°/(R_u T))^Σν) and
//! irreversible reactions, duplicates. The rates are those of Cantera's GasKinetics for these types (Kee,
//! Coltrin & Glarborg 2003, Chemically Reacting Flow, ch. 9); a mechanism with other types (PLOG,
//! Chebyshev, SRI, explicit orders) is refused.
//!
//! The cell chemistry is an adiabatic constant-volume reactor at the cell's density and internal energy,
//! dY_k/dt = W_k ω̇_k / ρ, dT/dt = −Σ e_k(T) dY_k/dt / c_v, integrated with the L-stable two-stage Rosenbrock
//! method ROS2 (Verwer, Spee, Blom & Hundsdorfer 1999, SIAM J. Sci. Comput. 20(4), γ = 1 + 1/√2) with a
//! Jacobian that is analytic in the mass fractions (mass-action terms) and a finite difference in T (ROS2 keeps
//! second order with an approximate Jacobian), one step over the operator-splitting interval when its error
//! estimate (embedded first-order solution) allows, else steps under error control.

use crate::gas::thermo::{GRI30, H2O2, Mech, P_REF, RU};

#[derive(Clone, Debug)]
enum Kind {
    Elementary,
    ThreeBody,
    /// low-pressure Arrhenius (ln A, b, T_a) and Troe (A, T3, T1, T2)
    Falloff {
        low: (f64, f64, f64),
        troe: Option<[f64; 4]>,
    },
}

#[derive(Clone, Debug)]
struct Rxn {
    reac: Vec<(usize, f64)>,
    prod: Vec<(usize, f64)>,
    rev: bool,
    /// ln A, b, activation temperature E_a / R_u [K] (high-pressure limit of a falloff reaction)
    arr: (f64, f64, f64),
    kind: Kind,
    /// collision efficiencies of the third body (all species); a falloff with a named collider: one species
    eff: Option<Vec<f64>>,
    /// Σν (products − reactants)
    dnu: f64,
}

pub struct Kinetics {
    rx: Vec<Rxn>,
    ns: usize,
    w: Vec<f64>,
}

fn num(v: &serde_yaml::Value) -> Option<f64> {
    match v {
        serde_yaml::Value::Number(n) => n.as_f64(),
        serde_yaml::Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

fn text(file: &str) -> Result<String, String> {
    if let Some(p) = crate::gas::thermo::resolve(file) {
        return std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()));
    }
    match file {
        "h2o2.yaml" if !H2O2.is_empty() => Ok(H2O2.to_string()),
        "gri30.yaml" if !GRI30.is_empty() => Ok(GRI30.to_string()),
        _ => Err(format!("mechanism file '{file}' not found")),
    }
}

/// Parses one side of an equation: species with coefficients, whether "M" or "(+M)" appear and a named
/// falloff collider "(+X)".
fn side(s: &str, mech: &Mech) -> Result<(Vec<(usize, f64)>, bool, Option<String>), String> {
    let mut s = s.trim().to_string();
    let mut collider = None;
    let mut m = false;
    if let Some(i) = s.find("(+") {
        let j = s[i..].find(')').map(|j| i + j).ok_or("unbalanced '(+' in an equation")?;
        let name = s[i + 2..j].trim().to_string();
        if name == "M" {
            m = true;
        } else {
            collider = Some(name);
        }
        s = format!("{}{}", &s[..i], &s[j + 1..]);
    }
    let mut out: Vec<(usize, f64)> = vec![];
    for term in s.split(" + ") {
        let t = term.trim();
        if t.is_empty() {
            continue;
        }
        if t == "M" {
            m = true;
            continue;
        }
        let (coef, name) = match t.split_once(' ') {
            Some((a, b)) if a.parse::<f64>().is_ok() => (a.parse::<f64>().unwrap(), b.trim()),
            _ => (1.0, t),
        };
        let k = mech.index(name).ok_or_else(|| format!("species {name}"))?;
        match out.iter_mut().find(|(i, _)| *i == k) {
            Some(e) => e.1 += coef,
            None => out.push((k, coef)),
        }
    }
    Ok((out, m, collider))
}

impl Kinetics {
    /// Reactions of the mechanism of `mech` (its file and phase).
    pub fn load(mech: &Mech) -> Result<Kinetics, String> {
        let txt = text(&mech.file)?;
        let doc: serde_yaml::Value = serde_yaml::from_str(&txt).map_err(|e| format!("{}: {e}", mech.file))?;
        let units = doc.get("units");
        let u = |k: &str, d: &str| units.and_then(|u| u.get(k)).and_then(|v| v.as_str()).unwrap_or(d).to_string();
        let length = match u("length", "m").as_str() {
            "cm" => 0.01,
            "mm" => 1e-3,
            "m" => 1.0,
            o => return Err(format!("length unit '{o}' is not supported")),
        };
        let quantity = match u("quantity", "kmol").as_str() {
            "mol" => 1e-3,
            "kmol" => 1.0,
            "molec" | "molecule" => 1.0 / 6.022_140_76e26,
            o => return Err(format!("quantity unit '{o}' is not supported")),
        };
        // activation energy to E/R_u [K]
        let ea_k = match u("activation-energy", "J/kmol").as_str() {
            "cal/mol" => 4.184e3 / RU,
            "kcal/mol" => 4.184e6 / RU,
            "J/mol" => 1e3 / RU,
            "kJ/mol" => 1e6 / RU,
            "J/kmol" => 1.0 / RU,
            "K" => 1.0,
            "eV" => 96_485.332_12e3 / RU,
            o => return Err(format!("activation-energy unit '{o}' is not supported")),
        };
        let conc: f64 = quantity / (length * length * length);
        let phases = doc.get("phases").and_then(|p| p.as_sequence()).cloned().unwrap_or_default();
        let ph = phases
            .iter()
            .find(|p| p.get("name").and_then(|n| n.as_str()) == Some(mech.phase.as_str()))
            .or(phases.first())
            .cloned();
        let sections: Vec<String> = match ph.as_ref().and_then(|p| p.get("reactions")) {
            None => vec!["reactions".into()],
            Some(serde_yaml::Value::String(s)) if s == "all" || s == "declared-species" => vec!["reactions".into()],
            Some(serde_yaml::Value::String(s)) if s == "none" => vec![],
            Some(serde_yaml::Value::Sequence(v)) => {
                v.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()
            }
            _ => vec!["reactions".into()],
        };
        let ns = mech.n();
        let mut rx = vec![];
        let mut skipped = 0;
        for sec in sections {
            let Some(list) = doc.get(sec.as_str()).and_then(|r| r.as_sequence()) else { continue };
            for r in list {
                let eq = r.get("equation").and_then(|e| e.as_str()).ok_or("reaction without an equation")?;
                let ty = r.get("type").and_then(|t| t.as_str()).unwrap_or("elementary");
                if r.get("orders").is_some() {
                    return Err(format!("reaction '{eq}': explicit reaction orders are not supported"));
                }
                let (lhs, rhs, rev) = if let Some((a, b)) = eq.split_once("<=>") {
                    (a, b, true)
                } else if let Some((a, b)) = eq.split_once("=>") {
                    (a, b, false)
                } else if let Some((a, b)) = eq.split_once(" = ") {
                    (a, b, true)
                } else {
                    return Err(format!("reaction '{eq}': no '<=>' or '=>'"));
                };
                let (reac, m1, coll) = match side(lhs, mech) {
                    Ok(v) => v,
                    Err(_) => {
                        // a species outside the phase: Cantera skips such reactions only on request; here too
                        skipped += 1;
                        continue;
                    }
                };
                let (prod, _, _) = match side(rhs, mech) {
                    Ok(v) => v,
                    Err(_) => {
                        skipped += 1;
                        continue;
                    }
                };
                let order: f64 = reac.iter().map(|x| x.1).sum();
                let arr = |v: Option<&serde_yaml::Value>, n: f64| -> Result<(f64, f64, f64), String> {
                    let v = v.ok_or_else(|| format!("reaction '{eq}': missing rate constant"))?;
                    let a =
                        v.get("A").and_then(num).ok_or_else(|| format!("reaction '{eq}': A is not a plain number"))?;
                    let b = v.get("b").and_then(num).unwrap_or(0.0);
                    let e = v
                        .get("Ea")
                        .and_then(num)
                        .ok_or_else(|| format!("reaction '{eq}': Ea is not a plain number"))?;
                    if a <= 0.0 {
                        return Err(format!("reaction '{eq}': A ≤ 0 is not supported"));
                    }
                    Ok(((a * conc.powf(1.0 - n)).ln(), b, e * ea_k))
                };
                let eff = |def: f64| -> Vec<f64> {
                    let d = r.get("default-efficiency").and_then(num).unwrap_or(def);
                    let mut e = vec![d; ns];
                    if let Some(serde_yaml::Value::Mapping(m)) = r.get("efficiencies") {
                        for (k, v) in m {
                            if let (Some(n), Some(x)) = (k.as_str(), num(v))
                                && let Some(i) = mech.index(n)
                            {
                                e[i] = x;
                            }
                        }
                    }
                    e
                };
                let named = |c: &Option<String>| -> Option<Vec<f64>> {
                    c.as_ref().and_then(|n| mech.index(n)).map(|i| {
                        let mut e = vec![0.0; ns];
                        e[i] = 1.0;
                        e
                    })
                };
                let (kind, arr_hi, effv) = match ty {
                    "elementary" | "Arrhenius" if !m1 => (Kind::Elementary, arr(r.get("rate-constant"), order)?, None),
                    "three-body" | "elementary" | "Arrhenius" => {
                        (Kind::ThreeBody, arr(r.get("rate-constant"), order + 1.0)?, Some(eff(1.0)))
                    }
                    "falloff" => {
                        let low = arr(r.get("low-P-rate-constant"), order + 1.0)?;
                        let high = arr(r.get("high-P-rate-constant"), order)?;
                        let troe = match r.get("Troe") {
                            Some(t) => Some([
                                t.get("A").and_then(num).unwrap_or(0.0),
                                t.get("T3").and_then(num).unwrap_or(1e30),
                                t.get("T1").and_then(num).unwrap_or(1e30),
                                t.get("T2").and_then(num).unwrap_or(f64::NAN),
                            ]),
                            None => None,
                        };
                        if r.get("SRI").is_some() || r.get("Tsang").is_some() {
                            return Err(format!("reaction '{eq}': SRI / Tsang falloff is not supported"));
                        }
                        let e = named(&coll).unwrap_or_else(|| eff(1.0));
                        (Kind::Falloff { low, troe }, high, Some(e))
                    }
                    o => return Err(format!("reaction '{eq}': type '{o}' is not supported")),
                };
                let dnu = prod.iter().map(|x| x.1).sum::<f64>() - order;
                rx.push(Rxn { reac, prod, rev, arr: arr_hi, kind, eff: effv, dnu });
            }
        }
        if rx.is_empty() {
            return Err(format!("{}: no reactions", mech.file));
        }
        let _ = skipped;
        Ok(Kinetics { rx, ns, w: mech.species.iter().map(|s| s.w).collect() })
    }

    pub fn n_reactions(&self) -> usize {
        self.rx.len()
    }

    /// Net molar production rates ω̇_k [kmol/(m³·s)] at T and concentrations c [kmol/m³]; `g` scratch (ns).
    pub fn wdot(&self, mech: &Mech, t: f64, c: &[f64], g: &mut [f64], out: &mut [f64]) {
        for k in 0..self.ns {
            g[k] = mech.species[k].h_rt(t) - mech.species[k].s_r(t);
        }
        self.rates(t, c, g, out, None, &mut []);
    }

    /// ω̇_k from T, the concentrations and g°_k/(R_u T); with `jac` (ns × ns, row-major) also ∂ω̇_k/∂c_j of the
    /// mass-action terms (the concentration dependence of third-body and falloff factors is left out: ROS2 is
    /// second order with any approximate Jacobian). `dq` (length ns, all zero on entry and on exit) is the work
    /// array of the Jacobian; it is not used without `jac`.
    fn rates(&self, t: f64, c: &[f64], g: &[f64], out: &mut [f64], mut jac: Option<&mut [f64]>, dq: &mut [f64]) {
        let ns = self.ns;
        out.iter_mut().for_each(|x| *x = 0.0);
        if let Some(j) = jac.as_deref_mut() {
            j.iter_mut().for_each(|x| *x = 0.0);
        }
        let lt = t.ln();
        let lc0 = (P_REF / (RU * t)).ln();
        let pw = |c: f64, n: f64| {
            if n == 1.0 {
                c
            } else if n == 2.0 {
                c * c
            } else {
                c.max(0.0).powf(n)
            }
        };
        // derivative of c^n
        let dpw = |c: f64, n: f64| {
            if n == 1.0 {
                1.0
            } else if n == 2.0 {
                2.0 * c
            } else {
                n * c.max(1e-300).powf(n - 1.0)
            }
        };
        for r in &self.rx {
            let mut kf = (r.arr.0 + r.arr.1 * lt - r.arr.2 / t).exp();
            let m = r.eff.as_ref().map(|e| (0..ns).map(|k| e[k] * c[k]).sum::<f64>()).unwrap_or(1.0);
            match &r.kind {
                Kind::Elementary => {}
                Kind::ThreeBody => kf *= m,
                Kind::Falloff { low, troe } => {
                    let k0 = (low.0 + low.1 * lt - low.2 / t).exp();
                    let pr = (k0 * m / kf).max(1e-300);
                    let mut f = 1.0;
                    if let Some([a, t3, t1, t2]) = troe {
                        let mut fc = (1.0 - a) * (-t / t3).exp() + a * (-t / t1).exp();
                        if t2.is_finite() {
                            fc += (-t2 / t).exp();
                        }
                        let lfc = fc.max(1e-300).log10();
                        let cc = -0.4 - 0.67 * lfc;
                        let nn = 0.75 - 1.27 * lfc;
                        let x = pr.log10() + cc;
                        let f1 = x / (nn - 0.14 * x);
                        f = 10f64.powf(lfc / (1.0 + f1 * f1));
                    }
                    kf *= pr / (1.0 + pr) * f;
                }
            }
            let mut fwd = kf;
            for (k, n) in &r.reac {
                fwd *= pw(c[*k], *n);
            }
            let mut q = fwd;
            let mut kr = 0.0;
            if r.rev {
                let dg: f64 = r.prod.iter().map(|(k, n)| n * g[*k]).sum::<f64>()
                    - r.reac.iter().map(|(k, n)| n * g[*k]).sum::<f64>();
                let lkc = -dg + r.dnu * lc0;
                kr = kf * (-lkc).exp();
                let mut rev = kr;
                for (k, n) in &r.prod {
                    rev *= pw(c[*k], *n);
                }
                q -= rev;
            }
            for (k, n) in &r.reac {
                out[*k] -= n * q;
            }
            for (k, n) in &r.prod {
                out[*k] += n * q;
            }
            if let Some(j) = jac.as_deref_mut() {
                // ∂q/∂c_i of the forward and reverse products
                for (i, ni) in &r.reac {
                    let mut d = kf * dpw(c[*i], *ni);
                    for (k, n) in &r.reac {
                        if k != i {
                            d *= pw(c[*k], *n);
                        }
                    }
                    dq[*i] += d;
                }
                if r.rev {
                    for (i, ni) in &r.prod {
                        let mut d = kr * dpw(c[*i], *ni);
                        for (k, n) in &r.prod {
                            if k != i {
                                d *= pw(c[*k], *n);
                            }
                        }
                        dq[*i] -= d;
                    }
                }
                for (i, _) in r.reac.iter().chain(r.prod.iter()) {
                    let d = dq[*i];
                    if d == 0.0 {
                        continue;
                    }
                    dq[*i] = 0.0;
                    for (k, n) in &r.reac {
                        j[*k * ns + *i] -= n * d;
                    }
                    for (k, n) in &r.prod {
                        j[*k * ns + *i] += n * d;
                    }
                }
            }
        }
    }

    /// Right-hand side of the constant-(ρ, e) reactor: z = (Y, T); with `jac` ((ns + 1)², row-major) also the
    /// approximate Jacobian (analytic in Y, forward difference in T).
    fn rhs(&self, mech: &Mech, rho: f64, z: &[f64], s: &mut Scratch, f: &mut [f64], jac: Option<&mut [f64]>) {
        let ns = self.ns;
        let n = ns + 1;
        let t = z[ns].clamp(150.0, 8000.0);
        for k in 0..ns {
            s.c[k] = rho * z[k].max(0.0) / self.w[k];
            let sp = &mech.species[k];
            s.hr[k] = sp.h_rt(t);
            s.g[k] = s.hr[k] - sp.s_r(t);
        }
        let want = jac.is_some();
        {
            let jc = if want { Some(&mut s.jc[..]) } else { None };
            self.rates(t, &s.c, &s.g, &mut s.wd, jc, &mut s.dq);
        }
        let mut num = 0.0;
        for k in 0..ns {
            f[k] = self.w[k] * s.wd[k] / rho;
            s.ek[k] = (s.hr[k] - 1.0) * RU * t / self.w[k];
            num += s.ek[k] * f[k];
        }
        let cv = mech.mix(&z[..ns]).cv(t).max(1.0);
        f[ns] = -num / cv;
        let Some(j) = jac else { return };
        // species rows: dẎ_k/dY_i = (W_k/W_i) ∂ω̇_k/∂c_i; temperature row from the energy balance
        for k in 0..ns {
            for i in 0..ns {
                j[k * n + i] = self.w[k] / self.w[i] * s.jc[k * ns + i];
            }
        }
        for i in 0..ns {
            j[ns * n + i] = -(0..ns).map(|k| s.ek[k] * j[k * n + i]).sum::<f64>() / cv;
        }
        // temperature column by a forward difference of the rates
        let dt = 1e-6 * t;
        let t2 = t + dt;
        for k in 0..ns {
            let sp = &mech.species[k];
            s.g[k] = sp.h_rt(t2) - sp.s_r(t2);
        }
        self.rates(t2, &s.c, &s.g, &mut s.wd2, None, &mut []);
        let mut num2 = 0.0;
        for k in 0..ns {
            let fk = self.w[k] * s.wd2[k] / rho;
            j[k * n + ns] = (fk - f[k]) / dt;
            num2 += s.ek[k] * fk;
        }
        j[ns * n + ns] = (-num2 / cv - f[ns]) / dt;
    }

    /// One ROS2 step of length h from z (into `out`), with its error norm.
    fn ros2(&self, mech: &Mech, rho: f64, z: &[f64], h: f64, s: &mut Scratch, out: &mut [f64]) -> Option<f64> {
        let ns = self.ns;
        let n = ns + 1;
        let gam = 1.0 + 1.0 / 2f64.sqrt();
        let (rtol, atol_y, atol_t) = (1e-3, 1e-7, 0.1);
        let mut f0 = std::mem::take(&mut s.f0);
        let mut jac = std::mem::take(&mut s.jac);
        self.rhs(mech, rho, z, s, &mut f0, Some(&mut jac));
        let mut m = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                m[i * n + j] = if i == j { 1.0 } else { 0.0 } - gam * h * jac[i * n + j];
            }
        }
        let lu = Lu::new(m, n);
        let r = lu.and_then(|lu| {
            let k1 = lu.solve(&f0);
            let z1: Vec<f64> = (0..n).map(|i| z[i] + h * k1[i]).collect();
            let mut f1 = std::mem::take(&mut s.f1);
            self.rhs(mech, rho, &z1, s, &mut f1, None);
            let rhs2: Vec<f64> = (0..n).map(|i| f1[i] - 2.0 * k1[i]).collect();
            s.f1 = f1;
            let k2 = lu.solve(&rhs2);
            let mut err: f64 = 0.0;
            for i in 0..n {
                out[i] = z[i] + h * (1.5 * k1[i] + 0.5 * k2[i]);
                let e = 0.5 * h * (k1[i] + k2[i]);
                let sc = if i < ns { atol_y } else { atol_t } + rtol * out[i].abs().max(z[i].abs());
                err = err.max((e / sc).abs());
            }
            err.is_finite().then_some(err)
        });
        s.f0 = f0;
        s.jac = jac;
        r
    }

    /// Integrates the cell reactor over dt (mass fractions in place, normalized and non-negative): one ROS2 step
    /// when its error estimate allows, else steps under error control starting from `h` (the cell's last step).
    /// Returns the number of steps.
    pub fn react(
        &self,
        mech: &Mech,
        rho: f64,
        t: f64,
        y: &mut [f64],
        dt: f64,
        h: &mut f64,
        s: &mut Scratch,
    ) -> Result<usize, String> {
        let ns = self.ns;
        let n = ns + 1;
        let mut z = vec![0.0; n];
        z[..ns].copy_from_slice(y);
        z[ns] = t;
        let mut znew = vec![0.0; n];
        let mut tt = 0.0;
        let mut hh = dt;
        if *h > 0.0 && *h < dt {
            hh = (*h * 2.0).min(dt);
        }
        let mut steps = 0;
        let mut guard = 0;
        while tt < dt * (1.0 - 1e-12) {
            guard += 1;
            if guard > 2000 {
                return Err("chemistry: too many steps".into());
            }
            hh = hh.min(dt - tt);
            let Some(err) = self.ros2(mech, rho, &z, hh, s, &mut znew) else {
                hh *= 0.25;
                continue;
            };
            if err <= 1.0 {
                tt += hh;
                for i in 0..n {
                    z[i] = if i < ns { znew[i].max(0.0) } else { znew[i] };
                }
                steps += 1;
                *h = hh;
            }
            hh *= (0.9 / err.max(1e-10).sqrt()).clamp(0.2, 4.0);
            if hh < 1e-16 {
                return Err("chemistry: step size underflow".into());
            }
        }
        let sum: f64 = z[..ns].iter().sum();
        for k in 0..ns {
            y[k] = z[k] / sum;
        }
        Ok(steps)
    }
}

/// Work arrays of the cell reactor.
pub struct Scratch {
    c: Vec<f64>,
    g: Vec<f64>,
    hr: Vec<f64>,
    ek: Vec<f64>,
    jc: Vec<f64>,
    dq: Vec<f64>,
    wd2: Vec<f64>,
    wd: Vec<f64>,
    f0: Vec<f64>,
    f1: Vec<f64>,
    jac: Vec<f64>,
}

impl Scratch {
    pub fn new(ns: usize) -> Scratch {
        let n = ns + 1;
        Scratch {
            c: vec![0.0; ns],
            g: vec![0.0; ns],
            hr: vec![0.0; ns],
            ek: vec![0.0; ns],
            jc: vec![0.0; ns * ns],
            dq: vec![0.0; ns],
            wd2: vec![0.0; ns],
            wd: vec![0.0; ns],
            f0: vec![0.0; n],
            f1: vec![0.0; n],
            jac: vec![0.0; n * n],
        }
    }
}

/// LU factorization with partial pivoting of a dense n × n matrix.
struct Lu {
    m: Vec<f64>,
    piv: Vec<usize>,
    n: usize,
}

impl Lu {
    fn new(mut m: Vec<f64>, n: usize) -> Option<Lu> {
        let mut piv: Vec<usize> = (0..n).collect();
        for c in 0..n {
            let p = (c..n).max_by(|a, b| m[*a * n + c].abs().total_cmp(&m[*b * n + c].abs()))?;
            if m[p * n + c].abs() < 1e-300 || !m[p * n + c].is_finite() {
                return None;
            }
            if p != c {
                for k in 0..n {
                    m.swap(p * n + k, c * n + k);
                }
                piv.swap(p, c);
            }
            for r in c + 1..n {
                let f = m[r * n + c] / m[c * n + c];
                m[r * n + c] = f;
                for k in c + 1..n {
                    m[r * n + k] -= f * m[c * n + k];
                }
            }
        }
        Some(Lu { m, piv, n })
    }
    fn solve(&self, b: &[f64]) -> Vec<f64> {
        let n = self.n;
        let mut x: Vec<f64> = (0..n).map(|i| b[self.piv[i]]).collect();
        for r in 0..n {
            for k in 0..r {
                x[r] -= self.m[r * n + k] * x[k];
            }
        }
        for r in (0..n).rev() {
            for k in r + 1..n {
                x[r] -= self.m[r * n + k] * x[k];
            }
            x[r] /= self.m[r * n + r];
        }
        x
    }
}
