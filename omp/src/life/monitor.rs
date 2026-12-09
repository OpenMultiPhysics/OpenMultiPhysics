//! Evaluation of the life monitor components (`ctl_life_*`) on the result channels of a finished run,
//! and the channel-level post-processing API ([`analyze_stress_channel`]).

use crate::assemble::P;
use crate::life::bearing::{self, BearingKind};
use crate::life::battery::{self, FadeParams, FadeState};
use crate::life::rainflow::{self, Cycle};
use crate::life::sn::{BelowLimit, MeanStress, SnCurve};
use crate::life::spectral::{self, Steinberg};
use crate::life::thermal::{self, Bayerer, Lesit, NorrisLandzberg, SolderRef};
use crate::run::{CaseResult, ChannelMeta};

pub const SN_SOURCES: &[&str] = &["Basquin (σf', b)", "Two points (S1 at N1, S2 at N2)", "Material (E1 library)"];
pub const MEAN_RULES: &[&str] = &["None", "Goodman", "Gerber", "Soderberg", "Morrow", "Walker"];
pub const BELOW: &[&str] = &["Ignore (infinite life)", "Haibach (slope 2k-1)", "Elementary (no limit)"];
pub const METHODS: &[&str] = &[
    "Rainflow + S-N (time history)",
    "Spectral: Dirlik",
    "Spectral: narrow band",
    "Spectral: Tovo-Benasciutti",
    "Steinberg 3-band (random vibration)",
];
pub const SOLDER_PRESETS: &[&str] = &["Coffin-Manson (ΔT only)", "SnPb eutectic (Norris-Landzberg)", "SAC305 (Pan et al.)", "Custom (n, m, Ea/k)"];
pub const WIRE_MODELS: &[&str] = &["LESIT (Coffin-Manson-Arrhenius)", "Bayerer (CIPS 2008)"];
pub const AGING_MODELS: &[&str] = &["Arrhenius (insulation)", "10 K rule", "Electrolytic capacitor (10 K rule, voltage derated)"];
pub const BEARING_KINDS: &[&str] = &["Ball (deep groove, angular contact)", "Roller (cylindrical, tapered, spherical)"];
pub const LIFE_MODS: &[&str] = &["Basic L10", "Modified L10m (a1 · a_life)"];
pub const T_UNITS: &[&str] = &["Auto (from the channel unit)", "K", "°C"];

/// Result of one monitor: scalar metrics `(name, value, unit)`, the history channel (aligned with
/// the used samples starting at `offset`) and a log line.
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub metrics: Vec<(String, f64, String)>,
    pub hist_name: String,
    pub hist_unit: String,
    pub hist: Vec<f64>,
    pub offset: usize,
    pub note: String,
}

impl Report {
    fn m(&mut self, name: &str, v: f64, unit: &str) {
        if v.is_finite() {
            self.metrics.push((name.into(), v, unit.into()));
        }
    }
    /// Metric value by name.
    pub fn get(&self, name: &str) -> Option<f64> {
        self.metrics.iter().find(|m| m.0 == name).map(|m| m.1)
    }
}

/// Channel of `res` named by `spec` ('Component | channel', 'Component.channel', 'Component / channel' or
/// a unique channel name; the channel part may be shortened to a unique prefix / substring).
pub fn find_channel<'a>(res: &'a CaseResult, spec: &str) -> Result<(usize, &'a ChannelMeta, &'a [f64]), String> {
    let spec = spec.trim();
    if spec.is_empty() {
        return Err("no channel given ('Component | channel')".into());
    }
    let pair = spec.split_once('|').or_else(|| spec.split_once(" / "));
    let hit = |i: usize| -> Result<(usize, &'a ChannelMeta, &'a [f64]), String> {
        let d = res.data.get(i).ok_or_else(|| format!("channel '{spec}' has no data"))?;
        Ok((i, &res.channels[i], d.as_slice()))
    };
    if let Some((c, n)) = pair {
        let (c, n) = (c.trim(), n.trim());
        let of_comp: Vec<usize> = (0..res.channels.len()).filter(|&i| res.channels[i].comp.trim().eq_ignore_ascii_case(c)).collect();
        if let Some(&i) = of_comp.iter().find(|&&i| res.channels[i].name.trim().eq_ignore_ascii_case(n)) {
            return hit(i);
        }
        let nl = n.to_lowercase();
        let part: Vec<usize> = of_comp.iter().copied().filter(|&i| res.channels[i].name.to_lowercase().starts_with(&nl)).collect();
        let part = if part.len() == 1 { part } else { of_comp.iter().copied().filter(|&i| res.channels[i].name.to_lowercase().contains(&nl)).collect() };
        if part.len() == 1 {
            return hit(part[0]);
        }
        let names: Vec<String> = of_comp.iter().map(|&i| res.channels[i].name.clone()).collect();
        return Err(if of_comp.is_empty() { format!("no component '{c}' among the result channels") } else { format!("channel '{n}' of '{c}' not found or ambiguous (channels: {})", names.join(", ")) });
    }
    let all: Vec<usize> = (0..res.channels.len()).filter(|&i| res.channels[i].name.eq_ignore_ascii_case(spec)).collect();
    if all.len() == 1 {
        return hit(all[0]);
    }
    if let Some(i) = (0..res.channels.len()).find(|&i| format!("{}.{}", res.channels[i].comp, res.channels[i].name).eq_ignore_ascii_case(spec)) {
        return hit(i);
    }
    Err(format!("channel '{spec}' not found or ambiguous: write 'Component | channel'"))
}

/// Samples with `t >= t_skip` of a channel as `(offset, times, values)`; fails on fewer than two samples
/// or non-finite values.
pub fn series(time: &[f64], vals: &[f64], t_skip: f64) -> Result<(usize, Vec<f64>, Vec<f64>), String> {
    let n = time.len().min(vals.len());
    let off = (0..n).find(|&i| time[i] >= t_skip).unwrap_or(n);
    if n - off < 2 {
        return Err("fewer than two samples after the 'Ignore until' time".into());
    }
    let (t, y) = (time[off..n].to_vec(), vals[off..n].to_vec());
    if y.iter().any(|v| !v.is_finite()) || t.iter().any(|v| !v.is_finite()) {
        return Err("the channel contains non-finite samples".into());
    }
    Ok((off, t, y))
}

/// Temperature channel values in K by the unit attribute (`Auto` reads the channel unit).
pub fn to_kelvin(y: &[f64], channel_unit: &str, setting: &str) -> Vec<f64> {
    let celsius = if setting == T_UNITS[2] {
        true
    } else if setting == T_UNITS[1] {
        false
    } else {
        let u = channel_unit.trim();
        u.contains("°C") || u.eq_ignore_ascii_case("degc") || u.eq_ignore_ascii_case("c")
    };
    y.iter().map(|v| if celsius { v + 273.15 } else { *v }).collect()
}

/// Cumulative damage at every sample from cycles that closed at sample `end`.
fn cycle_history(n: usize, cycles: &[Cycle], dmg: impl Fn(&Cycle) -> f64) -> Vec<f64> {
    let mut h = vec![0.0; n];
    for c in cycles {
        if c.end < n {
            h[c.end] += dmg(c);
        }
    }
    for i in 1..n {
        h[i] += h[i - 1];
    }
    h
}

fn ramp(n: usize, total: f64) -> Vec<f64> {
    (0..n).map(|i| total * i as f64 / (n.max(2) - 1) as f64).collect()
}

fn life_metrics(r: &mut Report, damage: f64, span: f64) {
    r.m("damage", damage, "-");
    if damage > 0.0 && span > 0.0 {
        r.m("life", span / damage / 3600.0, "h");
        r.m("life (repeats of this run)", 1.0 / damage, "-");
    }
}

// ------------------------------------------------------------------ stress-life

/// S-N curve of a `ctl_life_fatigue` component.
pub fn sn_curve(p: &P) -> Result<(SnCurve, String), String> {
    let src = p.choice("sn_source");
    let mut note = String::new();
    let mut c = if src == SN_SOURCES[2] {
        let id = p.text("material");
        let m = p.project.material(id.trim()).ok_or_else(|| format!("material '{}' not found (E1 library)", id.trim()))?;
        let (c, n) = SnCurve::from_material(&m)?;
        note = n;
        c
    } else if src == SN_SOURCES[1] {
        let mut c = SnCurve::from_two_points(p.num("s1")?, p.num("n1")?, p.num("s2")?, p.num("n2")?)?;
        c.su = p.num("su")?;
        c.sy = p.num("sy")?;
        c.se = p.num("se")?;
        c
    } else {
        let (sf, b) = (p.num("sf")?, p.num("b")?);
        if !(sf > 0.0) || !(b < 0.0) {
            return Err("Basquin needs σf' > 0 and b < 0".into());
        }
        let mut c = SnCurve::basquin(sf, b);
        c.su = p.num("su")?;
        c.sy = p.num("sy")?;
        c.se = p.num("se")?;
        c
    };
    let below = p.choice("below_limit");
    c.below = if below == BELOW[1] {
        BelowLimit::Haibach
    } else if below == BELOW[2] {
        BelowLimit::Elementary
    } else {
        BelowLimit::Ignore
    };
    let mr = p.choice("mean_corr");
    c.mean = match mr.as_str() {
        "Goodman" => MeanStress::Goodman,
        "Gerber" => MeanStress::Gerber,
        "Soderberg" => MeanStress::Soderberg,
        "Morrow" => MeanStress::Morrow,
        "Walker" => MeanStress::Walker(p.num("walker_gamma")?.clamp(0.0, 1.0)),
        _ => MeanStress::None,
    };
    c.k_marin = ["k_surface", "k_size", "k_load", "k_temp", "k_rel", "k_misc"].iter().map(|k| p.num(k)).collect::<Result<Vec<f64>, String>>()?.iter().product();
    if !(c.k_marin > 0.0) {
        return Err("the Marin factors must be positive".into());
    }
    Ok((c, note))
}

/// Parameters of a stress-channel analysis.
#[derive(Clone, Debug)]
pub struct StressAnalysis {
    pub curve: SnCurve,
    /// rainflow gate [stress unit]
    pub gate: f64,
    /// PSD segments (0 = 8) and band limits [Hz] for the spectral methods
    pub nseg: usize,
    pub f_min: f64,
    pub f_max: f64,
    pub steinberg: Steinberg,
    /// natural frequency [Hz] for Steinberg (0 = from the PSD)
    pub fn_hz: f64,
}

/// Fatigue of a stress history `y` [Pa] sampled at `t` [s] by `method` (one of [`METHODS`]).
pub fn analyze_stress(t: &[f64], y: &[f64], method: &str, a: &StressAnalysis) -> Result<Report, String> {
    let n = t.len();
    let span = t[n - 1] - t[0];
    let mut r = Report { hist_name: "damage".into(), hist_unit: "-".into(), ..Default::default() };
    if method == METHODS[0] {
        let cycles = rainflow::rainflow(y, a.gate);
        let d = a.curve.miner(&cycles);
        r.hist = cycle_history(n, &cycles, |c| a.curve.damage_of(c));
        life_metrics(&mut r, d, span);
        r.m("cycles counted", rainflow::total_count(&cycles), "-");
        let rmax = cycles.iter().map(|c| c.range).fold(0.0, f64::max);
        r.m("max stress range", rmax, "Pa");
        r.m("max stress amplitude", 0.5 * rmax, "Pa");
        if let Some(big) = cycles.iter().max_by(|x, y| x.range.partial_cmp(&y.range).unwrap_or(std::cmp::Ordering::Equal)) {
            let nf = a.curve.life(big.amplitude(), big.mean);
            r.m("cycles to failure at the largest cycle", nf, "-");
        }
        return Ok(r);
    }
    // spectral methods: PSD of the zero-mean stress
    let dt = span / (n - 1) as f64;
    let max_dev = t.windows(2).map(|w| ((w[1] - w[0]) - dt).abs()).fold(0.0, f64::max);
    if max_dev > 0.01 * dt {
        r.note = format!("sampling is not uniform (deviation {:.1} %); the PSD assumes the mean step {dt:.3e} s", 100.0 * max_dev / dt);
    }
    let psd = spectral::welch_psd(y, dt, a.nseg)?;
    let m = spectral::psd_moments(&psd.f, &psd.g, a.f_min, a.f_max);
    if !(m.m0 > 0.0) || !(m.m2 > 0.0) || !(m.m4 > 0.0) {
        return Err("the PSD has no power in the band: no spectral damage".into());
    }
    let (k, kc) = (a.curve.k_exp(), a.curve.k_const());
    r.m("stress rms", m.sigma(), "Pa");
    r.m("zero crossing rate E[0]", m.e0(), "Hz");
    r.m("peak rate E[P]", m.ep(), "Hz");
    r.m("irregularity alpha2", m.alpha2(), "-");
    let d_nb = spectral::damage_narrow_band(&m, k, kc, span);
    let d_dk = spectral::damage_dirlik(&m, k, kc, span);
    let d_tb = spectral::damage_tovo_benasciutti(&m, k, kc, span);
    r.m("damage (narrow band)", d_nb, "-");
    r.m("damage (Dirlik)", d_dk, "-");
    r.m("damage (Tovo-Benasciutti)", d_tb, "-");
    let d = if method == METHODS[1] {
        d_dk
    } else if method == METHODS[2] {
        d_nb
    } else if method == METHODS[3] {
        d_tb
    } else {
        let fnat = if a.fn_hz > 0.0 { a.fn_hz } else { m.e0() };
        r.m("natural frequency", fnat, "Hz");
        a.steinberg.damage(fnat, m.sigma(), span)
    };
    r.hist = ramp(n, d);
    life_metrics(&mut r, d, span);
    Ok(r)
}

fn stress_analysis(p: &P) -> Result<(StressAnalysis, String), String> {
    let (curve, note) = sn_curve(p)?;
    Ok((
        StressAnalysis {
            curve,
            gate: p.num("gate")?.max(0.0),
            nseg: p.int("psd_segments")?.max(0) as usize,
            f_min: p.num("f_min")?,
            f_max: p.num("f_max")?,
            steinberg: Steinberg { z_allow: p.num("st_zallow")?, n_ref: p.num("st_nref")?, b: p.num("st_b")? },
            fn_hz: p.num("st_fn")?,
        },
        note,
    ))
}

fn fatigue(p: &P, res: &CaseResult) -> Result<Report, String> {
    let (_, meta, vals) = find_channel(res, &p.text("meas"))?;
    let (off, t, y) = series(&res.time, vals, p.num("t_skip")?)?;
    let (scale, offset) = (p.num("scale")?, p.num("offset")?);
    let s: Vec<f64> = y.iter().map(|v| v * scale + offset).collect();
    let (a, note) = stress_analysis(p)?;
    let method = p.choice("method");
    let mut r = analyze_stress(&t, &s, &method, &a)?;
    r.offset = off;
    r.note = [note, r.note.clone(), format!("{} [{}] × {:.4e} + {:.4e} Pa", meta.name, meta.unit, scale, offset)].into_iter().filter(|x| !x.is_empty()).collect::<Vec<_>>().join("; ");
    Ok(r)
}

// ------------------------------------------------------------------ thermal cycling

fn solder(p: &P, res: &CaseResult) -> Result<Report, String> {
    let (_, meta, vals) = find_channel(res, &p.text("meas"))?;
    let (off, t, y) = series(&res.time, vals, p.num("t_skip")?)?;
    let tk = to_kelvin(&y, &meta.unit, &p.choice("t_unit"));
    let span = t[t.len() - 1] - t[0];
    let preset = p.choice("preset");
    let nl = if preset == SOLDER_PRESETS[1] {
        NorrisLandzberg::SNPB
    } else if preset == SOLDER_PRESETS[2] {
        NorrisLandzberg::SAC
    } else if preset == SOLDER_PRESETS[3] {
        NorrisLandzberg { n_exp: p.num("n_exp")?, f_exp: p.num("f_exp")?, ea_k: p.num("ea_k")? }
    } else {
        NorrisLandzberg::coffin_manson(p.num("n_exp")?)
    };
    let sref = SolderRef { n_ref: p.num("n_ref")?, dt_ref: p.num("dt_ref")?, f_ref: p.num("f_ref")?, tmax_ref: p.num("tmax_ref")? };
    if !(sref.n_ref > 0.0 && sref.dt_ref > 0.0 && sref.f_ref > 0.0 && sref.tmax_ref > 0.0) {
        return Err("the reference life needs n_ref, ΔT_ref, f_ref and Tmax_ref > 0".into());
    }
    let gate = p.num("gate")?.max(0.0);
    let cycles: Vec<Cycle> = rainflow::rainflow(&tk, gate).into_iter().filter(|c| c.range > gate).collect();
    let total = rainflow::total_count(&cycles);
    let f_set = p.num("cycles_per_day")?;
    let f_cyc = if f_set > 0.0 { f_set } else if span > 0.0 { (total / (span / 86400.0)).max(1e-12) } else { sref.f_ref };
    let dmg = |c: &Cycle| {
        let n = sref.cycles(&nl, c.range, f_cyc, c.mean + 0.5 * c.range);
        if n.is_finite() && n > 0.0 { c.count / n } else { 0.0 }
    };
    let d: f64 = cycles.iter().map(|c| dmg(c)).sum();
    let mut r = Report { hist_name: "damage".into(), hist_unit: "-".into(), offset: off, ..Default::default() };
    r.hist = cycle_history(t.len(), &cycles, |c| dmg(c));
    life_metrics(&mut r, d, span);
    r.m("cycles counted", total, "-");
    let big = cycles.iter().cloned().fold(None, |a: Option<Cycle>, c| match a {
        Some(x) if x.range >= c.range => Some(x),
        _ => Some(c),
    });
    if let Some(b) = big {
        r.m("largest temperature swing", b.range, "K");
        r.m("cycles to failure at the largest swing", sref.cycles(&nl, b.range, f_cyc, b.mean + 0.5 * b.range), "-");
    }
    r.m("cycle frequency", f_cyc, "1/day");
    r.note = format!("{preset}: n = {:.3}, m = {:.3}, Ea/k = {:.0} K", nl.n_exp, nl.f_exp, nl.ea_k);
    Ok(r)
}

fn bondwire(p: &P, res: &CaseResult) -> Result<Report, String> {
    let (_, meta, vals) = find_channel(res, &p.text("meas"))?;
    let (off, t, y) = series(&res.time, vals, p.num("t_skip")?)?;
    let tk = to_kelvin(&y, &meta.unit, &p.choice("t_unit"));
    let span = t[t.len() - 1] - t[0];
    let gate = p.num("gate")?.max(0.0);
    let cycles: Vec<Cycle> = rainflow::rainflow(&tk, gate).into_iter().filter(|c| c.range > gate).collect();
    let model = p.choice("model");
    let lesit = Lesit { a: p.num("a")?, alpha: p.num("alpha")?, ea_ev: p.num("ea_ev")? };
    let bay = Bayerer { t_on: p.num("t_on")?, i_foot: p.num("i_foot")?, v_class: p.num("v_class")?, d_um: p.num("d_wire")? };
    let is_lesit = model == WIRE_MODELS[0];
    let nf = |range: f64, mean: f64| if is_lesit { lesit.cycles(range, mean) } else { bay.cycles(range, mean - 0.5 * range) };
    let dmg = |c: &Cycle| {
        let n = nf(c.range, c.mean);
        if n.is_finite() && n > 0.0 { c.count / n } else { 0.0 }
    };
    let d: f64 = cycles.iter().map(|c| dmg(c)).sum();
    let mut r = Report { hist_name: "damage".into(), hist_unit: "-".into(), offset: off, ..Default::default() };
    r.hist = cycle_history(t.len(), &cycles, |c| dmg(c));
    life_metrics(&mut r, d, span);
    r.m("cycles counted", rainflow::total_count(&cycles), "-");
    let big = cycles.iter().cloned().fold(None, |a: Option<Cycle>, c| match a {
        Some(x) if x.range >= c.range => Some(x),
        _ => Some(c),
    });
    if let Some(b) = big {
        r.m("largest junction temperature swing", b.range, "K");
        r.m("mean junction temperature of it", b.mean, "K");
        r.m("cycles to failure at the largest swing", nf(b.range, b.mean), "-");
    }
    r.note = model;
    Ok(r)
}

// ------------------------------------------------------------------ aging

fn aging(p: &P, res: &CaseResult) -> Result<Report, String> {
    let (_, meta, vals) = find_channel(res, &p.text("meas"))?;
    let (off, t, y) = series(&res.time, vals, p.num("t_skip")?)?;
    let tk = to_kelvin(&y, &meta.unit, &p.choice("t_unit"));
    let span = t[t.len() - 1] - t[0];
    let model = p.choice("model");
    let (l_ref_h, t_ref) = (p.num("l_ref")?, p.num("t_ref_c")? + 273.15);
    if !(l_ref_h > 0.0) {
        return Err("the reference life must be positive".into());
    }
    let (ea, dbl) = (p.num("ea_ev")?, p.num("doubling")?);
    let vfac = if model == AGING_MODELS[2] {
        let (v, n) = (p.num("v_ratio")?, p.num("v_exp")?);
        if !(v > 0.0) {
            return Err("the voltage ratio must be positive".into());
        }
        v.powf(-n)
    } else {
        1.0
    };
    let life_s = |tt: f64| {
        3600.0
            * vfac
            * if model == AGING_MODELS[0] { thermal::arrhenius_life(l_ref_h, t_ref, tt, ea) } else { thermal::ten_degree_life(l_ref_h, t_ref, tt, dbl) }
    };
    let (d, hist) = thermal::aging_damage(&t, &tk, life_s);
    let mut r = Report { hist_name: "damage".into(), hist_unit: "-".into(), offset: off, hist, ..Default::default() };
    life_metrics(&mut r, d, span);
    if span > 0.0 {
        r.m("mean aging acceleration", d * l_ref_h * 3600.0 / span, "-");
    }
    r.m("peak temperature", tk.iter().cloned().fold(f64::MIN, f64::max), "K");
    r.note = model;
    Ok(r)
}

// ------------------------------------------------------------------ bearing

fn bearing_life(p: &P, res: &CaseResult) -> Result<Report, String> {
    let (_, _, lv) = find_channel(res, &p.text("meas"))?;
    let (off, t, yl) = series(&res.time, lv, p.num("t_skip")?)?;
    let n = t.len();
    let (sc, of) = (p.num("scale")?, p.num("offset")?);
    let fr: Vec<f64> = yl.iter().map(|v| v * sc + of).collect();
    let ax_q = p.text("ax_meas");
    let fa: Vec<f64> = if ax_q.trim().is_empty() {
        vec![0.0; n]
    } else {
        let (_, _, av) = find_channel(res, &ax_q)?;
        let (_, _, ya) = series(&res.time, av, p.num("t_skip")?)?;
        let k = p.num("ax_scale")?;
        ya.iter().map(|v| v * k).collect()
    };
    let (x, y) = (p.num("x_fac")?, p.num("y_fac")?);
    let load: Vec<f64> = (0..n).map(|i| bearing::equivalent_load(fr[i], fa.get(i).copied().unwrap_or(0.0), x, y)).collect();
    let sp_q = p.text("speed_meas");
    let rpm: Vec<f64> = if sp_q.trim().is_empty() {
        vec![p.num("rpm")?; n]
    } else {
        let (_, _, sv) = find_channel(res, &sp_q)?;
        let (_, _, ys) = series(&res.time, sv, p.num("t_skip")?)?;
        let k = p.num("speed_scale")?;
        ys.iter().map(|v| v * k).collect()
    };
    let kind = if p.choice("type") == BEARING_KINDS[1] { BearingKind::Roller } else { BearingKind::Ball };
    let c = p.num("c_dyn")?;
    if !(c > 0.0) {
        return Err("the basic dynamic load rating C must be positive".into());
    }
    let (pm, nm, revs, cum) = bearing::varying_load(&t, &load, &rpm, kind);
    if !(pm > 0.0) || !(nm > 0.0) {
        return Err("no load or no rotation in the run: the bearing life is unlimited".into());
    }
    let l10 = bearing::l10_mrev(c, pm, kind);
    let mut r = Report { hist_name: "damage".into(), hist_unit: "-".into(), offset: off, ..Default::default() };
    r.m("equivalent load", pm, "N");
    r.m("mean speed", nm, "rpm");
    r.m("revolutions in the run", revs, "-");
    r.m("L10", l10, "Mrev");
    r.m("L10h", bearing::mrev_to_hours(l10, nm), "h");
    let mut factor = 1.0;
    if p.choice("life_mod") == LIFE_MODS[1] {
        let a1_user = p.num("a1_user")?;
        let a1 = if a1_user > 0.0 { a1_user } else { bearing::a1_weibull(p.num("reliability")?, p.num("weibull_e")?) };
        let a_life = p.num("a_life")?;
        if !(a_life > 0.0) {
            return Err("the life modification factor a_life must be positive".into());
        }
        factor = a1 * a_life;
        r.m("a1", a1, "-");
        r.m("a_life", a_life, "-");
        r.m("L10m", l10 * factor, "Mrev");
        r.m("L10mh", bearing::mrev_to_hours(l10 * factor, nm), "h");
    }
    let l_mrev = l10 * factor;
    let d = revs / (l_mrev * 1.0e6);
    let span = t[n - 1] - t[0];
    r.hist = cum.iter().map(|w| w / (factor * c.powf(kind.p()) * 1.0e6)).collect();
    r.m("damage", d, "-");
    r.m("life", bearing::mrev_to_hours(l_mrev, nm), "h");
    if d > 0.0 && span > 0.0 {
        r.m("life (repeats of this run)", 1.0 / d, "-");
    }
    r.note = format!("{} bearing, p = {:.3}", if kind == BearingKind::Ball { "ball" } else { "roller" }, kind.p());
    Ok(r)
}

// ------------------------------------------------------------------ battery

fn battery_fade(p: &P, res: &CaseResult) -> Result<Report, String> {
    let (_, _, iv) = find_channel(res, &p.text("meas"))?;
    let (off, t, i_a) = series(&res.time, iv, p.num("t_skip")?)?;
    let n = t.len();
    let t_unit = p.choice("t_unit");
    let t_q = p.text("t_meas");
    let tk: Vec<f64> = if t_q.trim().is_empty() {
        vec![p.num("t_cell")? + 273.15; n]
    } else {
        let (_, m, tv) = find_channel(res, &t_q)?;
        let (_, _, y) = series(&res.time, tv, p.num("t_skip")?)?;
        to_kelvin(&y, &m.unit, &t_unit)
    };
    let v_q = p.text("v_meas");
    let vv: Vec<f64> = if v_q.trim().is_empty() {
        vec![p.num("v_cal")?; n]
    } else {
        let (_, _, y) = series(&res.time, find_channel(res, &v_q)?.2, p.num("t_skip")?)?;
        y
    };
    let mut fp = FadeParams::new(p.num("cap_ah")?);
    if !(fp.cap_ah > 0.0) {
        return Err("the nominal capacity must be positive".into());
    }
    fp.cycle_scale = p.num("cycle_scale")?;
    fp.cal_scale = p.num("cal_scale")?;
    fp.calendar = p.boolean("calendar");
    let eol = p.num("eol")?;
    let mut st = FadeState::default();
    let mut hist = vec![0.0; n];
    for k in 1..n {
        let mid = |a: &[f64]| 0.5 * (a[k - 1] + a[k]);
        st.step(&fp, mid(&i_a), mid(&tk), mid(&vv), t[k] - t[k - 1]);
        hist[k] = st.loss();
    }
    let span = t[n - 1] - t[0];
    let mut r = Report { hist_name: "capacity loss".into(), hist_unit: "%".into(), offset: off, hist, ..Default::default() };
    r.m("capacity loss", st.loss(), "%");
    r.m("cycle loss", st.q_cyc, "%");
    r.m("calendar loss", st.q_cal, "%");
    r.m("charge throughput", st.ah_total, "Ah");
    r.m("remaining capacity", fp.cap_ah * (1.0 - st.loss() / 100.0), "Ah");
    r.m("damage", st.loss() / eol, "-");
    if let Some(rep) = battery::repeats_to_eol(st.q_cyc, st.q_cal, eol, fp.z_cyc, fp.z_cal) {
        r.m("repeats to end of life", rep, "-");
        r.m("life", rep * span / 3600.0, "h");
    }
    r.note = format!("end of life at {eol} % capacity loss; the life repeats this run at constant conditions");
    Ok(r)
}

/// Evaluates the monitor `p.comp` on a finished run.
pub fn evaluate(p: &P, res: &CaseResult) -> Result<Report, String> {
    match p.comp.kind.as_str() {
        "ctl_life_fatigue" => fatigue(p, res),
        "ctl_life_solder" => solder(p, res),
        "ctl_life_bondwire" => bondwire(p, res),
        "ctl_life_aging" => aging(p, res),
        "ctl_life_bearing" => bearing_life(p, res),
        "ctl_life_battery" => battery_fade(p, res),
        k => Err(format!("'{k}' is not a life monitor")),
    }
}

/// Post-processing API: fatigue damage of the stress channel `query` of a result by rainflow + the S-N
/// curve `curve`, or by a spectral method (any of [`METHODS`]); `scale` and `offset` convert the channel
/// to stress in Pa. Works on any result channel, with or without a monitor component in the model.
pub fn analyze_stress_channel(res: &CaseResult, query: &str, scale: f64, offset: f64, method: &str, a: &StressAnalysis, t_skip: f64) -> Result<Report, String> {
    let (_, _, vals) = find_channel(res, query)?;
    let (off, t, y) = series(&res.time, vals, t_skip)?;
    let s: Vec<f64> = y.iter().map(|v| v * scale + offset).collect();
    let mut r = analyze_stress(&t, &s, method, a)?;
    r.offset = off;
    Ok(r)
}

/// S-N curve of the tool arguments: Basquin `sf`, `b`, strengths `su` (also used as yield) and `se`, and a mean-stress rule by name.
pub fn curve_from_args(sf: f64, b: f64, su: f64, se: f64, mean: &str) -> SnCurve {
    let mut c = SnCurve::basquin(sf, b);
    c.su = su;
    c.sy = su;
    c.se = se;
    c.mean = match mean {
        "goodman" => MeanStress::Goodman,
        "gerber" => MeanStress::Gerber,
        "soderberg" => MeanStress::Soderberg,
        "morrow" => MeanStress::Morrow,
        _ => MeanStress::None,
    };
    c
}
