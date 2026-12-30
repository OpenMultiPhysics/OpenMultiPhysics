//! Evaluation of the life monitor components (`ctl_life_*`) on the result channels of a finished run,
//! and the channel-level post-processing API ([`analyze_stress_channel`]).

use super::{LifeBatteryParams, LifeBearingParams, LifeSolderParams};
use crate::life::alt;
use crate::life::battery::{self, BATTERY_CHEMISTRIES, FadeParams, FadeState, NmcFadeState};
use crate::life::bearing::{self, BearingKind};
use crate::life::capacitor;
use crate::life::domains;
use crate::life::mission;
use crate::life::power_module::{self, cycle_rms_current};
use crate::life::presets::{resolve_aging_preset, resolve_sn_preset};
use crate::life::project::{
    ProjectionSpec, emit_projection, project_from_life_h, project_life, project_startup_steady, project_window,
    select_window,
};
use crate::life::rainflow::{self, Cycle, TimedCycle};
use crate::life::semiconductor;
use crate::life::sn::{BelowLimit, LcfMeanCorr, MeanStress, SnCurve, StrainLife};
use crate::life::spectral::{self, Steinberg};
use crate::life::thermal::{self, Bayerer, Darveaux, Engelmaier, InsulationClass, Lesit, NorrisLandzberg, SolderRef};
use crate::params::P;
use crate::result::ChannelMeta;
use crate::run::CaseResult;

pub const SN_SOURCES: &[&str] = &["Basquin (σf', b)", "Two points (S1 at N1, S2 at N2)", "Material (E1 library)"];
pub const MEAN_RULES: &[&str] = &["None", "Goodman", "Gerber", "Soderberg", "Morrow", "Walker"];
pub const LCF_MEAN_RULES: &[&str] = &["None", "Morrow", "Smith-Watson-Topper (SWT)"];
pub const BELOW: &[&str] = &["Ignore (infinite life)", "Haibach (slope 2k-1)", "Elementary (no limit)"];
pub const METHODS: &[&str] = &[
    "Rainflow + S-N (time history)",
    "Spectral: Dirlik",
    "Spectral: narrow band",
    "Spectral: Tovo-Benasciutti",
    "Steinberg 3-band (random vibration)",
    "Strain-Life (LCF)",
];
pub const SOLDER_PRESETS: &[&str] = &[
    "Coffin-Manson (ΔT only)",
    "SnPb eutectic (Norris-Landzberg)",
    "SAC305 (Pan et al.)",
    "Custom (n, m, Ea/k)",
    "Engelmaier (shear strain)",
    "Darveaux (strain energy ΔW)",
];
pub const WIRE_MODELS: &[&str] =
    &["LESIT (Coffin-Manson-Arrhenius)", "Bayerer (CIPS 2008)", "SiC MOSFET (Al wire)", "Cu wire / Ag sinter"];
pub const AGING_MODELS: &[&str] = &[
    "Arrhenius (insulation)",
    "10 K rule",
    "Electrolytic capacitor (10 K rule, voltage derated)",
    "Insulation class (A/B/F/H/N + Simoni)",
    "Transformer cellulose (Emsley-Stevens DP)",
    "Elastomer O-ring (Gillen compression-set)",
    "High-T oxidation (Wagner parabolic)",
    "LED lumen decay (L70)",
];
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
    pub(crate) fn m(&mut self, name: &str, v: f64, unit: &str) {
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
        let of_comp: Vec<usize> =
            (0..res.channels.len()).filter(|&i| res.channels[i].comp.trim().eq_ignore_ascii_case(c)).collect();
        if let Some(&i) = of_comp.iter().find(|&&i| res.channels[i].name.trim().eq_ignore_ascii_case(n)) {
            return hit(i);
        }
        let nl = n.to_lowercase();
        let part: Vec<usize> =
            of_comp.iter().copied().filter(|&i| res.channels[i].name.to_lowercase().starts_with(&nl)).collect();
        let part = if part.len() == 1 {
            part
        } else {
            of_comp.iter().copied().filter(|&i| res.channels[i].name.to_lowercase().contains(&nl)).collect()
        };
        if part.len() == 1 {
            return hit(part[0]);
        }
        let names: Vec<String> = of_comp.iter().map(|&i| res.channels[i].name.clone()).collect();
        return Err(if of_comp.is_empty() {
            format!("no component '{c}' among the result channels")
        } else {
            format!("channel '{n}' of '{c}' not found or ambiguous (channels: {})", names.join(", "))
        });
    }
    let all: Vec<usize> =
        (0..res.channels.len()).filter(|&i| res.channels[i].name.eq_ignore_ascii_case(spec)).collect();
    if all.len() == 1 {
        return hit(all[0]);
    }
    if let Some(i) = (0..res.channels.len())
        .find(|&i| format!("{}.{}", res.channels[i].comp, res.channels[i].name).eq_ignore_ascii_case(spec))
    {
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

fn timed_cycle_history(n: usize, cycles: &[TimedCycle], dmg: impl Fn(&TimedCycle) -> f64) -> Vec<f64> {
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

fn life_metrics(r: &mut Report, damage: f64, span: f64, cycles: Option<f64>, spec: &ProjectionSpec) {
    let proj = project_life(damage, span, cycles, spec);
    emit_projection(r, &proj, span, true);
}

/// Like [`life_metrics`] for a window with an optional one-time startup damage `d_startup`
/// ($T = (1 - D_s)\,T_{ss}$, see [`project_window`]).
fn life_metrics_split(
    r: &mut Report,
    d_startup: Option<f64>,
    damage: f64,
    span: f64,
    cycles: Option<f64>,
    spec: &ProjectionSpec,
) {
    let proj = project_window(d_startup, damage, span, cycles, spec);
    emit_projection(r, &proj, span, true);
}

// ------------------------------------------------------------------ stress-life & strain-life

/// S-N curve of a `ctl_life_fatigue` component.
pub fn sn_curve(p: &P) -> Result<(SnCurve, String), String> {
    let src = p.choice("sn_source");
    let mut note = String::new();
    let up_name = p.get_opt("user_preset").map(|_| p.text("user_preset")).unwrap_or_default();
    let up_json = p.get_opt("preset_json").map(|_| p.text("preset_json")).unwrap_or_default();
    let user_sn = if !up_name.trim().is_empty() || !up_json.trim().is_empty() {
        resolve_sn_preset(&up_name, &up_json)
    } else {
        None
    };
    let mut c = if let Some(ref up) = user_sn {
        if !(up.sf > 0.0) || !(up.b < 0.0) {
            return Err("user S-N preset needs sf > 0 and b < 0".into());
        }
        let mut c = SnCurve::basquin(up.sf, up.b);
        c.su = up.su;
        c.sy = up.sy;
        c.se = up.se;
        note = format!("user S-N preset '{}'", if up.name.is_empty() { "inline JSON" } else { &up.name });
        c
    } else if src == SN_SOURCES[2] {
        let id = p.text("material");
        let m =
            p.project.material(id.trim()).ok_or_else(|| format!("material '{}' not found (E1 library)", id.trim()))?;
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
    c.k_marin = ["k_surface", "k_size", "k_load", "k_temp", "k_rel", "k_misc"]
        .iter()
        .map(|k| p.num(k))
        .collect::<Result<Vec<f64>, String>>()?
        .iter()
        .product();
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
    let spec = ProjectionSpec::with_defaults(3.0, 0.50);
    analyze_stress_with_spec(t, y, method, a, &spec)
}

fn analyze_stress_with_spec(
    t_all: &[f64],
    y_all: &[f64],
    method: &str,
    a: &StressAnalysis,
    spec: &ProjectionSpec,
) -> Result<Report, String> {
    let win = select_window(t_all, spec);
    let t = &t_all[win.start..win.end];
    let y = &y_all[win.start..win.end];
    let n = t.len();
    let span = t[n - 1] - t[0];
    let mut r = Report { hist_name: "damage".into(), hist_unit: "-".into(), offset: win.start, ..Default::default() };
    if method == METHODS[0] {
        let cycles = if win.periodic { rainflow::rainflow_periodic(y, a.gate) } else { rainflow::rainflow(y, a.gate) };
        let d = a.curve.miner(&cycles);
        let c_tot = rainflow::total_count(&cycles);
        r.hist = cycle_history(n, &cycles, |c| a.curve.damage_of(c));
        if let Some(split) = win.startup_split {
            let cyc0 = rainflow::rainflow(&y_all[..=split], a.gate);
            let d0 = a.curve.miner(&cyc0);
            let proj = project_startup_steady(d0, d, span, if c_tot > 0.0 { Some(c_tot) } else { None }, spec);
            emit_projection(&mut r, &proj, span, true);
        } else {
            life_metrics(&mut r, d, span, if c_tot > 0.0 { Some(c_tot) } else { None }, spec);
        }
        r.m("cycles counted", c_tot, "-");
        let rmax = cycles.iter().map(|c| c.range).fold(0.0, f64::max);
        r.m("max stress range", rmax, "Pa");
        r.m("max stress amplitude", 0.5 * rmax, "Pa");
        if let Some(big) =
            cycles.iter().max_by(|x, y| x.range.partial_cmp(&y.range).unwrap_or(std::cmp::Ordering::Equal))
        {
            let nf = a.curve.life(big.amplitude(), big.mean);
            r.m("cycles to failure at the largest cycle", nf, "-");
        }
        return Ok(r);
    }
    // spectral methods: PSD of the zero-mean stress
    let dt = span / (n - 1) as f64;
    let max_dev = t.windows(2).map(|w| ((w[1] - w[0]) - dt).abs()).fold(0.0, f64::max);
    if max_dev > 0.01 * dt {
        r.note = format!(
            "sampling is not uniform (deviation {:.1} %); the PSD assumes the mean step {dt:.3e} s",
            100.0 * max_dev / dt
        );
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
    let expected_cycles = if span > 0.0 { Some(m.ep() * span) } else { None };
    life_metrics(&mut r, d, span, expected_cycles, spec);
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
    let (off, t_all, y) = series(&res.time, vals, p.num("t_skip")?)?;
    let (scale, offset) = (p.num("scale")?, p.num("offset")?);
    let s_all: Vec<f64> = y.iter().map(|v| v * scale + offset).collect();
    let method = p.choice("method");
    let spec = ProjectionSpec::from_p(p, 3.0, 0.50);

    if method == METHODS[5] {
        // Strain-Life (LCF): Coffin-Manson-Basquin + Morrow/SWT + Neuber notch
        let lcf_mean = match p.choice("lcf_mean_corr").as_str() {
            "Morrow" => LcfMeanCorr::Morrow,
            "Smith-Watson-Topper (SWT)" => LcfMeanCorr::Swt,
            _ => LcfMeanCorr::None,
        };
        let up_name = p.get_opt("user_preset").map(|_| p.text("user_preset")).unwrap_or_default();
        let up_json = p.get_opt("preset_json").map(|_| p.text("preset_json")).unwrap_or_default();
        let user_sn = if !up_name.trim().is_empty() || !up_json.trim().is_empty() {
            resolve_sn_preset(&up_name, &up_json)
        } else {
            None
        };
        let mut sl = StrainLife {
            e_mod: p.num("e_mod")?,
            sf: p.num("sf")?,
            b: p.num("b")?,
            ef: p.num("ef")?,
            c: p.num("c_exp")?,
            k_prime: p.num("k_prime")?,
            n_prime: p.num("n_prime")?,
            kt: p.num("kt_notch")?.max(1.0),
            mean: lcf_mean,
        };
        if let Some(ref up) = user_sn {
            if up.sf > 0.0 {
                sl.sf = up.sf;
            }
            if up.b < 0.0 {
                sl.b = up.b;
            }
            if let Some(v) = up.e_mod {
                if v > 0.0 {
                    sl.e_mod = v;
                }
            }
            if let Some(v) = up.ef {
                if v > 0.0 {
                    sl.ef = v;
                }
            }
            if let Some(v) = up.c_exp {
                if v < 0.0 {
                    sl.c = v;
                }
            }
            if let Some(v) = up.k_prime {
                if v > 0.0 {
                    sl.k_prime = v;
                }
            }
            if let Some(v) = up.n_prime {
                if v > 0.0 {
                    sl.n_prime = v;
                }
            }
        }
        let gate = p.num("gate")?.max(0.0);
        let win = select_window(&t_all, &spec);
        let t = &t_all[win.start..win.end];
        let s = &s_all[win.start..win.end];
        let span = t[t.len() - 1] - t[0];
        let cycles = if win.periodic { rainflow::rainflow_periodic(s, gate) } else { rainflow::rainflow(s, gate) };
        let d = sl.miner(&cycles);
        let c_tot = rainflow::total_count(&cycles);
        let mut r = Report {
            hist_name: "damage".into(),
            hist_unit: "-".into(),
            offset: off + win.start,
            hist: cycle_history(t.len(), &cycles, |c| sl.damage_of(c)),
            ..Default::default()
        };
        if let Some(split) = win.startup_split {
            let cyc0 = rainflow::rainflow(&s_all[..=split], gate);
            let d0 = sl.miner(&cyc0);
            let proj = project_startup_steady(d0, d, span, if c_tot > 0.0 { Some(c_tot) } else { None }, &spec);
            emit_projection(&mut r, &proj, span, true);
        } else {
            life_metrics(&mut r, d, span, if c_tot > 0.0 { Some(c_tot) } else { None }, &spec);
        }
        r.m("cycles counted", c_tot, "-");
        let rmax = cycles.iter().map(|c| c.range).fold(0.0, f64::max);
        let (sig_loc, eps_loc) = sl.neuber_local(0.5 * rmax);
        r.m("max stress range", rmax, "Pa");
        r.m("max local notch stress amplitude", sig_loc, "Pa");
        r.m("max local notch strain amplitude", eps_loc, "-");
        if let Some(big) =
            cycles.iter().max_by(|x, y| x.range.partial_cmp(&y.range).unwrap_or(std::cmp::Ordering::Equal))
        {
            r.m("cycles to failure at the largest cycle", sl.life(big.amplitude(), big.mean), "-");
        }
        r.note = format!(
            "Strain-Life LCF (Kt = {:.2}, {}); {} [{}] × {:.4e} + {:.4e} Pa",
            sl.kt,
            p.choice("lcf_mean_corr"),
            meta.name,
            meta.unit,
            scale,
            offset
        );
        return Ok(r);
    }

    let (a, note) = stress_analysis(p)?;
    let mut r = analyze_stress_with_spec(&t_all, &s_all, &method, &a, &spec)?;
    r.offset += off;
    r.note = [note, r.note.clone(), format!("{} [{}] × {:.4e} + {:.4e} Pa", meta.name, meta.unit, scale, offset)]
        .into_iter()
        .filter(|x| !x.is_empty())
        .collect::<Vec<_>>()
        .join("; ");
    Ok(r)
}

// ------------------------------------------------------------------ thermal cycling

fn solder(p: &P, res: &CaseResult) -> Result<Report, String> {
    let sp = LifeSolderParams::try_read(p)?;
    let (_, meta, vals) = find_channel(res, &sp.meas)?;
    let (off, t_all, y) = series(&res.time, vals, sp.t_skip)?;
    let tk_all = to_kelvin(&y, &meta.unit, &sp.t_unit);
    let spec = ProjectionSpec::from_p(p, 3.5, 0.50);
    let win = select_window(&t_all, &spec);
    let t = &t_all[win.start..win.end];
    let tk = &tk_all[win.start..win.end];
    let span = t[t.len() - 1] - t[0];

    let preset = sp.preset;
    let nl = if preset == SOLDER_PRESETS[1] {
        NorrisLandzberg::SNPB
    } else if preset == SOLDER_PRESETS[2] {
        NorrisLandzberg::SAC
    } else if preset == SOLDER_PRESETS[3] {
        NorrisLandzberg { n_exp: sp.n_exp, f_exp: sp.f_exp, ea_k: sp.ea_k }
    } else {
        NorrisLandzberg::coffin_manson(sp.n_exp)
    };
    let sref = SolderRef { n_ref: sp.n_ref, dt_ref: sp.dt_ref, f_ref: sp.f_ref, tmax_ref: sp.tmax_ref };
    let is_engelmaier = preset == SOLDER_PRESETS[4];
    let is_darveaux = preset == SOLDER_PRESETS[5];
    if !is_engelmaier
        && !is_darveaux
        && !(sref.n_ref > 0.0 && sref.dt_ref > 0.0 && sref.f_ref > 0.0 && sref.tmax_ref > 0.0)
    {
        return Err("the reference life needs n_ref, ΔT_ref, f_ref and Tmax_ref > 0".into());
    }

    let dnp_m = sp.dnp_mm * 1e-3;
    let d_cte = sp.delta_cte_ppm * 1e-6;
    let thick_m = sp.solder_thick_mm * 1e-3;
    let crack_mm = sp.crack_len_mm;
    let eng = Engelmaier { dnp_m, delta_cte: d_cte, thickness_m: thick_m, f_factor: sp.eng_f, eps_f: sp.eng_eps_f };
    let darv = Darveaux::sac305(dnp_m, d_cte, thick_m, crack_mm);

    let gate = sp.gate.max(0.0);
    let cycles: Vec<Cycle> =
        if win.periodic { rainflow::rainflow_periodic(tk, gate) } else { rainflow::rainflow(tk, gate) }
            .into_iter()
            .filter(|c| c.range > gate)
            .collect();
    let total = rainflow::total_count(&cycles);

    // Explicit mission_cycles_per_day overrides cycles_per_day; both override run-inferred rate.
    let f_mission = sp.mission_cycles_per_day;
    let f_set = sp.cycles_per_day;
    let mut short_run_warn = "";
    let f_cyc = if f_mission > 0.0 {
        f_mission
    } else if f_set > 0.0 {
        f_set
    } else if span > 0.0 {
        if span < 3600.0 && total > 0.0 {
            short_run_warn = "; short transient span (< 1 h): f_cyc inferred from run — set mission_cycles_per_day for field frequency";
        }
        (total / (span / 86400.0)).max(1e-12)
    } else {
        sref.f_ref
    };

    let nf_of = |c: &Cycle| -> f64 {
        if is_engelmaier {
            eng.cycles(c.range, c.mean, f_cyc)
        } else if is_darveaux {
            darv.cycles(c.range, c.mean)
        } else {
            sref.cycles(&nl, c.range, f_cyc, c.mean + 0.5 * c.range)
        }
    };
    let dmg = |c: &Cycle| {
        let n = nf_of(c);
        if n.is_finite() && n > 0.0 { c.count / n } else { 0.0 }
    };
    let d: f64 = cycles.iter().map(&dmg).sum();
    let mut r =
        Report { hist_name: "damage".into(), hist_unit: "-".into(), offset: off + win.start, ..Default::default() };
    r.hist = cycle_history(t.len(), &cycles, &dmg);
    if let Some(split) = win.startup_split {
        let cyc0: Vec<Cycle> =
            rainflow::rainflow(&tk_all[..=split], gate).into_iter().filter(|c| c.range > gate).collect();
        let d0: f64 = cyc0.iter().map(&dmg).sum();
        let proj = project_startup_steady(d0, d, span, if total > 0.0 { Some(total) } else { None }, &spec);
        emit_projection(&mut r, &proj, span, true);
    } else {
        life_metrics(&mut r, d, span, if total > 0.0 { Some(total) } else { None }, &spec);
    }
    r.m("cycles counted", total, "-");
    let big = cycles.iter().cloned().fold(None, |a: Option<Cycle>, c| match a {
        Some(x) if x.range >= c.range => Some(x),
        _ => Some(c),
    });
    if let Some(b) = big {
        r.m("largest temperature swing", b.range, "K");
        r.m("cycles to failure at the largest swing", nf_of(&b), "-");
        if is_engelmaier {
            r.m("max shear strain range", eng.shear_strain_range(b.range), "-");
        } else if is_darveaux {
            r.m("max strain energy density ΔW", darv.delta_w_mpa(b.range, b.mean), "MPa");
        }
    }
    r.m("cycle frequency", f_cyc, "1/day");
    let base_note = if is_engelmaier {
        format!("{preset}: DNP = {:.2} mm, ΔCTE = {:.1} ppm/K, h = {:.2} mm", dnp_m * 1e3, d_cte * 1e6, thick_m * 1e3)
    } else if is_darveaux {
        format!("{preset}: a_crack = {crack_mm:.2} mm, DNP = {:.2} mm", dnp_m * 1e3)
    } else {
        format!("{preset}: n = {:.3}, m = {:.3}, Ea/k = {:.0} K", nl.n_exp, nl.f_exp, nl.ea_k)
    };
    r.note = format!("{base_note}{short_run_warn}");
    Ok(r)
}

fn bondwire(p: &P, res: &CaseResult) -> Result<Report, String> {
    let t_skip = p.num("t_skip")?;
    let (_, meta, vals) = find_channel(res, &p.text("meas"))?;
    let (off, t_all, y) = series(&res.time, vals, t_skip)?;
    let tk_all = to_kelvin(&y, &meta.unit, &p.choice("t_unit"));

    let i_q = p.get_opt("i_meas").map(|_| p.text("i_meas")).unwrap_or_default();
    let i_all: Option<Vec<f64>> = if !i_q.trim().is_empty() {
        let (_, _, iv) = find_channel(res, &i_q)?;
        let (_, _, yi) = series(&res.time, iv, t_skip)?;
        Some(yi)
    } else {
        None
    };

    let spec = ProjectionSpec::from_p(p, 3.0, 0.50);
    let win = select_window(&t_all, &spec);
    let t = &t_all[win.start..win.end];
    let tk = &tk_all[win.start..win.end];
    let i_win = i_all.as_ref().map(|v| &v[win.start..win.end]);
    let span = t[t.len() - 1] - t[0];

    let gate = p.num("gate")?.max(0.0);
    let cycles: Vec<TimedCycle> = if win.periodic {
        rainflow::rainflow_timed_periodic(t, tk, gate)
    } else {
        rainflow::rainflow_timed(t, tk, gate)
    }
    .into_iter()
    .filter(|c| c.range > gate)
    .collect();

    let model = p.choice("model");
    let lesit = Lesit { a: p.num("a")?, alpha: p.num("alpha")?, ea_ev: p.num("ea_ev")? };
    let t_on_set = p.num("t_on")?;
    let i_foot_set = p.num("i_foot")?;
    let v_class = p.num("v_class")?;
    let d_wire = p.num("d_wire")?;
    let n_wires = p.get_opt("n_wires").and_then(|_| p.int("n_wires").ok()).unwrap_or(1).max(1) as f64;
    let auto_ton = p.get_opt("auto_ton").map(|_| p.boolean("auto_ton")).unwrap_or(false);

    let is_lesit = model == WIRE_MODELS[0];
    let k_tech = if model == WIRE_MODELS[2] {
        Bayerer::K_SIC_AL_WIRE
    } else if model == WIRE_MODELS[3] {
        Bayerer::K_CU_AG_SINTER
    } else {
        Bayerer::K_SI_IGBT
    };

    let nf_cycle = |c: &TimedCycle, iv_opt: Option<&[f64]>| -> f64 {
        if is_lesit {
            lesit.cycles(c.range, c.mean)
        } else {
            let ton = if auto_ton && c.t_on_s > 0.0 {
                c.t_on_s.clamp(0.1, 60.0)
            } else if auto_ton && c.t_off_s > 0.0 {
                c.t_off_s.clamp(0.1, 60.0)
            } else {
                t_on_set
            };
            let i_foot = match iv_opt {
                Some(iv) => (cycle_rms_current(iv, c.start, c.end) / n_wires).max(0.1),
                None => i_foot_set,
            };
            let bay = Bayerer { t_on: ton, i_foot, v_class, d_um: d_wire };
            bay.cycles_scaled(c.range, c.min_val(), k_tech)
        }
    };
    let dmg = |c: &TimedCycle, iv_opt: Option<&[f64]>| {
        let n = nf_cycle(c, iv_opt);
        if n.is_finite() && n > 0.0 { c.count / n } else { 0.0 }
    };
    let d: f64 = cycles.iter().map(|c| dmg(c, i_win)).sum();
    let total = rainflow::total_timed_count(&cycles);
    let mut r =
        Report { hist_name: "damage".into(), hist_unit: "-".into(), offset: off + win.start, ..Default::default() };
    r.hist = timed_cycle_history(t.len(), &cycles, |c| dmg(c, i_win));
    if let Some(split) = win.startup_split {
        let cyc0: Vec<TimedCycle> = rainflow::rainflow_timed(&t_all[..=split], &tk_all[..=split], gate)
            .into_iter()
            .filter(|c| c.range > gate)
            .collect();
        let i_st = i_all.as_deref().map(|v| &v[..=split]);
        let d0: f64 = cyc0.iter().map(|c| dmg(c, i_st)).sum();
        let proj = project_startup_steady(d0, d, span, if total > 0.0 { Some(total) } else { None }, &spec);
        emit_projection(&mut r, &proj, span, true);
    } else {
        life_metrics(&mut r, d, span, if total > 0.0 { Some(total) } else { None }, &spec);
    }
    r.m("cycles counted", total, "-");
    let big = cycles.iter().cloned().fold(None, |a: Option<TimedCycle>, c| match a {
        Some(x) if x.range >= c.range => Some(x),
        _ => Some(c),
    });
    if let Some(b) = big {
        r.m("largest junction temperature swing", b.range, "K");
        r.m("mean junction temperature of it", b.mean, "K");
        r.m("cycles to failure at the largest swing", nf_cycle(&b, i_win), "-");
    }
    r.note = model;
    Ok(r)
}

// ------------------------------------------------------------------ aging

fn aging(p: &P, res: &CaseResult) -> Result<Report, String> {
    let (_, meta, vals) = find_channel(res, &p.text("meas"))?;
    let (off, t_all, y) = series(&res.time, vals, p.num("t_skip")?)?;
    let tk_all = to_kelvin(&y, &meta.unit, &p.choice("t_unit"));
    let spec = ProjectionSpec::from_p(p, 2.0, 0.50);
    let win = select_window(&t_all, &spec);
    let t = &t_all[win.start..win.end];
    let tk = &tk_all[win.start..win.end];
    let span = t[t.len() - 1] - t[0];

    let model = p.choice("model");
    let up_name = p.get_opt("user_preset").map(|_| p.text("user_preset")).unwrap_or_default();
    let up_json = p.get_opt("preset_json").map(|_| p.text("preset_json")).unwrap_or_default();
    let user_age = if !up_name.trim().is_empty() || !up_json.trim().is_empty() {
        resolve_aging_preset(&up_name, &up_json)
    } else {
        None
    };
    let (mut l_ref_h, mut t_ref) = (p.num("l_ref")?, p.num("t_ref_c")? + 273.15);
    let (mut ea, mut dbl) = (p.num("ea_ev")?, p.num("doubling")?);
    let mut v_exp_override: Option<f64> = None;
    if let Some(ref ua) = user_age {
        if ua.l_ref_h > 0.0 {
            l_ref_h = ua.l_ref_h;
        }
        t_ref = ua.t_ref_c + 273.15;
        ea = ua.ea_ev;
        if ua.doubling_k > 0.0 {
            dbl = ua.doubling_k;
        }
        if ua.v_exp != 0.0 {
            v_exp_override = Some(ua.v_exp);
        }
    }
    if !(l_ref_h > 0.0) && model != AGING_MODELS[4] && model != AGING_MODELS[6] {
        return Err("the reference life must be positive".into());
    }

    // Extended aging models (indices 3..=7)
    if model == AGING_MODELS[3] {
        // Motor / transformer insulation thermal class (A/B/F/H/N) + Simoni electro-thermal stress
        let cls = InsulationClass::from_choice(&p.choice("insul_class"));
        let t_class_k = cls.t_rated_k();
        let e_ratio = p.num("v_ratio")?;
        let n_e0 = p.num("v_exp")?;
        let b_t = p.num("simoni_bt")?;
        let life_s =
            |tt: f64| 3600.0 * thermal::simoni_electro_thermal_life(l_ref_h, t_class_k, tt, ea, e_ratio, n_e0, b_t);
        let (d, hist) = thermal::aging_damage(t, tk, &life_s);
        let d0 = win.startup_split.map(|s| thermal::aging_damage(&t_all[..=s], &tk_all[..=s], &life_s).0);
        let mut r = Report {
            hist_name: "damage".into(),
            hist_unit: "-".into(),
            offset: off + win.start,
            hist,
            ..Default::default()
        };
        life_metrics_split(&mut r, d0, d, span, None, &spec);
        if span > 0.0 {
            r.m("mean aging acceleration", d * l_ref_h * 3600.0 / span, "-");
        }
        r.m("peak temperature", tk.iter().cloned().fold(f64::MIN, f64::max), "K");
        r.note = format!(
            "{}: T_class = {:.0} °C, Ea = {ea:.2} eV, E/E_ref = {e_ratio:.2}",
            p.choice("insul_class"),
            t_class_k - 273.15
        );
        return Ok(r);
    }

    if model == AGING_MODELS[4] {
        // Transformer cellulose Kraft paper DP decay (Emsley & Stevens 1994)
        let dp0 = p.num("dp0")?.max(50.0);
        let dp_eol = p.num("dp_eol")?.max(50.0);
        let a_dp = p.num("dp_a_per_h")?;
        let (d, final_dp, hist) = thermal::cellulose_dp_damage(t, tk, dp0, dp_eol, a_dp, ea);
        let d0 = win
            .startup_split
            .map(|s| thermal::cellulose_dp_damage(&t_all[..=s], &tk_all[..=s], dp0, dp_eol, a_dp, ea).0);
        let mut r = Report {
            hist_name: "damage".into(),
            hist_unit: "-".into(),
            offset: off + win.start,
            hist,
            ..Default::default()
        };
        life_metrics_split(&mut r, d0, d, span, None, &spec);
        r.m("final cellulose DP", final_dp, "-");
        r.m("peak temperature", tk.iter().cloned().fold(f64::MIN, f64::max), "K");
        r.note = format!("Emsley-Stevens DP decay: DP0 = {dp0:.0}, DP_eol = {dp_eol:.0}, Ea = {ea:.2} eV");
        return Ok(r);
    }

    if model == AGING_MODELS[5] {
        // Elastomer / O-ring compression-set retention (Gillen et al. 2005)
        let cs_eol = p.num("cs_eol")?.clamp(0.05, 0.99);
        let life_s = |tt: f64| 3600.0 * thermal::arrhenius_life(l_ref_h, t_ref, tt, ea);
        let (d, hist) = thermal::aging_damage(t, tk, &life_s);
        let d0 = win.startup_split.map(|s| thermal::aging_damage(&t_all[..=s], &tk_all[..=s], &life_s).0);
        let cs_end = thermal::elastomer_compression_set(d, cs_eol);
        let mut r = Report {
            hist_name: "damage".into(),
            hist_unit: "-".into(),
            offset: off + win.start,
            hist,
            ..Default::default()
        };
        life_metrics_split(&mut r, d0, d, span, None, &spec);
        r.m("compression set", cs_end * 100.0, "%");
        r.m("peak temperature", tk.iter().cloned().fold(f64::MIN, f64::max), "K");
        r.note = format!("Elastomer compression-set (Gillen): CS_eol = {:.0}%, Ea = {ea:.2} eV", 100.0 * cs_eol);
        return Ok(r);
    }

    if model == AGING_MODELS[6] {
        // High-T parabolic oxidation (Wagner 1933)
        let x0 = p.num("ox_x0_m")?.max(0.0);
        let x_lim = p.num("ox_xlim_m")?;
        let kp_ref = p.num("ox_kp_ref")?;
        let (d, final_x, hist) = thermal::parabolic_oxidation(t, tk, x0, x_lim, kp_ref, t_ref, ea);
        let d0 = win
            .startup_split
            .map(|s| thermal::parabolic_oxidation(&t_all[..=s], &tk_all[..=s], x0, x_lim, kp_ref, t_ref, ea).0);
        let mut r = Report {
            hist_name: "damage".into(),
            hist_unit: "-".into(),
            offset: off + win.start,
            hist,
            ..Default::default()
        };
        life_metrics_split(&mut r, d0, d, span, None, &spec);
        r.m("oxide scale thickness", final_x, "m");
        r.m("peak temperature", tk.iter().cloned().fold(f64::MIN, f64::max), "K");
        r.note = format!("Parabolic oxidation (Wagner): x_lim = {x_lim:.2e} m, Ea = {ea:.2} eV");
        return Ok(r);
    }

    if model == AGING_MODELS[7] {
        // LED L70 lumen decay
        let lumen_eol = p.num("lumen_eol")?.clamp(0.1, 0.99);
        let life_s = |tt: f64| 3600.0 * thermal::arrhenius_life(l_ref_h, t_ref, tt, ea);
        let (d, hist) = thermal::aging_damage(t, tk, &life_s);
        let d0 = win.startup_split.map(|s| thermal::aging_damage(&t_all[..=s], &tk_all[..=s], &life_s).0);
        let maint = thermal::led_lumen_maintenance(d, lumen_eol);
        let mut r = Report {
            hist_name: "damage".into(),
            hist_unit: "-".into(),
            offset: off + win.start,
            hist,
            ..Default::default()
        };
        life_metrics_split(&mut r, d0, d, span, None, &spec);
        r.m("lumen maintenance", maint * 100.0, "%");
        r.m("peak temperature", tk.iter().cloned().fold(f64::MIN, f64::max), "K");
        r.note = format!(
            "LED lumen decay (L{:.0}): L_ref = {l_ref_h:.0} h at {:.0} °C, Ea = {ea:.2} eV",
            100.0 * lumen_eol,
            t_ref - 273.15
        );
        return Ok(r);
    }

    // Legacy models 0..=2 (Arrhenius, 10 K rule, Electrolytic capacitor)
    let vfac = if model == AGING_MODELS[2] {
        let (v, n) = (p.num("v_ratio")?, v_exp_override.unwrap_or(p.num("v_exp")?));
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
            * if model == AGING_MODELS[0] {
                thermal::arrhenius_life(l_ref_h, t_ref, tt, ea)
            } else {
                thermal::ten_degree_life(l_ref_h, t_ref, tt, dbl)
            }
    };
    let (d, hist) = thermal::aging_damage(t, tk, &life_s);
    let d0 = win.startup_split.map(|s| thermal::aging_damage(&t_all[..=s], &tk_all[..=s], &life_s).0);
    let mut r = Report {
        hist_name: "damage".into(),
        hist_unit: "-".into(),
        offset: off + win.start,
        hist,
        ..Default::default()
    };
    life_metrics_split(&mut r, d0, d, span, None, &spec);
    if span > 0.0 {
        r.m("mean aging acceleration", d * l_ref_h * 3600.0 / span, "-");
    }
    r.m("peak temperature", tk.iter().cloned().fold(f64::MIN, f64::max), "K");
    r.note = model;
    Ok(r)
}

// ------------------------------------------------------------------ bearing

fn bearing_life(p: &P, res: &CaseResult) -> Result<Report, String> {
    let bp = LifeBearingParams::try_read(p)?;
    let (_, _, lv) = find_channel(res, &bp.meas)?;
    let (off, t_all, yl) = series(&res.time, lv, bp.t_skip)?;
    let n_all = t_all.len();
    let (sc, of) = (bp.scale, bp.offset);
    let fr_all: Vec<f64> = yl.iter().map(|v| v * sc + of).collect();
    let ax_q = bp.ax_meas;
    let fa_all: Vec<f64> = if ax_q.trim().is_empty() {
        vec![0.0; n_all]
    } else {
        let (_, _, av) = find_channel(res, &ax_q)?;
        let (_, _, ya) = series(&res.time, av, bp.t_skip)?;
        let k = bp.ax_scale;
        ya.iter().map(|v| v * k).collect()
    };
    let (x, y) = (bp.x_fac, bp.y_fac);
    let load_all: Vec<f64> =
        (0..n_all).map(|i| bearing::equivalent_load(fr_all[i], fa_all.get(i).copied().unwrap_or(0.0), x, y)).collect();
    let sp_q = bp.speed_meas;
    let rpm_all: Vec<f64> = if sp_q.trim().is_empty() {
        vec![bp.rpm; n_all]
    } else {
        let (_, _, sv) = find_channel(res, &sp_q)?;
        let (_, _, ys) = series(&res.time, sv, bp.t_skip)?;
        let k = bp.speed_scale;
        ys.iter().map(|v| v * k).collect()
    };

    let spec = ProjectionSpec::from_p(p, bearing::WEIBULL_SLOPE, 0.10);
    let win = select_window(&t_all, &spec);
    let t = &t_all[win.start..win.end];
    let load = &load_all[win.start..win.end];
    let rpm = &rpm_all[win.start..win.end];
    let n = t.len();

    let kind = if bp.bearing_type == BEARING_KINDS[1] { BearingKind::Roller } else { BearingKind::Ball };
    let c = bp.c_dyn;
    if !(c > 0.0) {
        return Err("the basic dynamic load rating C must be positive".into());
    }
    let (pm, nm, revs, cum) = bearing::varying_load(t, load, rpm, kind);
    if !(pm > 0.0) || !(nm > 0.0) {
        return Err("no load or no rotation in the run: the bearing life is unlimited".into());
    }
    let l10 = bearing::l10_mrev(c, pm, kind);
    let mut r =
        Report { hist_name: "damage".into(), hist_unit: "-".into(), offset: off + win.start, ..Default::default() };
    r.m("equivalent load", pm, "N");
    r.m("mean speed", nm, "rpm");
    r.m("revolutions in the run", revs, "-");
    r.m("L10", l10, "Mrev");
    r.m("L10h", bearing::mrev_to_hours(l10, nm), "h");
    let mut factor = 1.0;
    if bp.life_mod == LIFE_MODS[1] {
        let a1_user = bp.a1_user;
        let a1 = if a1_user > 0.0 { a1_user } else { bearing::a1_weibull(bp.reliability, bp.weibull_e) };
        let a_life = bp.a_life;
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
    let l_h = bearing::mrev_to_hours(l_mrev, nm);
    let w_to_damage = 1.0 / (factor * c.powf(kind.p()) * 1.0e6);
    r.hist = cum.iter().map(|w| w * w_to_damage).collect();
    if let Some(split) = win.startup_split {
        // one-time startup part [0, t_split]: its Lundberg-Palmgren damage is spent once, the final period repeats
        let (_, _, _, cum0) = bearing::varying_load(&t_all[..=split], &load_all[..=split], &rpm_all[..=split], kind);
        let d0 = cum0.last().copied().unwrap_or(0.0) * w_to_damage;
        let budget = (1.0 - d0).max(0.0);
        r.m("damage", d0 + d, "-");
        r.m("life", budget * l_h, "h");
        if d > 0.0 && span > 0.0 {
            r.m("life (repeats of this run)", budget / d, "-");
        }
        let proj = project_startup_steady(d0, d, span, Some(revs), &spec);
        emit_projection(&mut r, &proj, span, false);
    } else {
        r.m("damage", d, "-");
        r.m("life", l_h, "h");
        if d > 0.0 && span > 0.0 {
            r.m("life (repeats of this run)", 1.0 / d, "-");
        }
        let proj = project_from_life_h(d, span, l_h, if d > 0.0 { 1.0 / d } else { f64::INFINITY }, Some(revs), &spec);
        emit_projection(&mut r, &proj, span, false);
    }
    r.note = format!("{} bearing, p = {:.3}", if kind == BearingKind::Ball { "ball" } else { "roller" }, kind.p());
    Ok(r)
}

// ------------------------------------------------------------------ battery

fn battery_fade(p: &P, res: &CaseResult) -> Result<Report, String> {
    let bp = LifeBatteryParams::try_read(p)?;
    let (_, _, iv) = find_channel(res, &bp.meas)?;
    let (off, t_all, i_all) = series(&res.time, iv, bp.t_skip)?;
    let n_all = t_all.len();
    let t_unit = bp.t_unit;
    let t_q = bp.t_meas;
    let tk_all: Vec<f64> = if t_q.trim().is_empty() {
        vec![bp.t_cell + 273.15; n_all]
    } else {
        let (_, m, tv) = find_channel(res, &t_q)?;
        let (_, _, y) = series(&res.time, tv, bp.t_skip)?;
        to_kelvin(&y, &m.unit, &t_unit)
    };
    let v_q = bp.v_meas;
    let vv_all: Vec<f64> = if v_q.trim().is_empty() {
        vec![bp.v_cal; n_all]
    } else {
        let (_, _, y) = series(&res.time, find_channel(res, &v_q)?.2, bp.t_skip)?;
        y
    };

    let spec = ProjectionSpec::from_p(p, 2.5, 0.50);
    let win = select_window(&t_all, &spec);
    let t = &t_all[win.start..win.end];
    let i_a = &i_all[win.start..win.end];
    let tk = &tk_all[win.start..win.end];
    let vv = &vv_all[win.start..win.end];
    let n = t.len();

    let mut fp = FadeParams::new(bp.cap_ah);
    if !(fp.cap_ah > 0.0) {
        return Err("the nominal capacity must be positive".into());
    }
    fp.cycle_scale = bp.cycle_scale;
    fp.cal_scale = bp.cal_scale;
    fp.calendar = bp.calendar;
    let eol = bp.eol;
    let chem = bp.chemistry;
    let soc0 = bp.soc0;
    let (mean_dod, soc_cycles, soc_span) = battery::rainflow_soc_dod(t, i_a, fp.cap_ah, soc0);
    let (plating_risk, plating_time_s) = battery::li_plating_risk(t, i_a, tk, fp.cap_ah);

    let span = t[n - 1] - t[0];
    let is_nmc = chem == BATTERY_CHEMISTRIES[1];

    if is_nmc {
        let mut st = NmcFadeState::default();
        if let Some(split) = win.startup_split {
            // one-time startup part [0, t_split]: advances the state once, the final period then continues from it
            let dod0 = battery::rainflow_soc_dod(&t_all[..=split], &i_all[..=split], fp.cap_ah, soc0).0;
            for k in 1..=split {
                let mid = |a: &[f64]| 0.5 * (a[k - 1] + a[k]);
                st.step(&fp, mid(&i_all), mid(&tk_all), mid(&vv_all), dod0, t_all[k] - t_all[k - 1]);
            }
        }
        let st0 = st;
        let mut hist = vec![0.0; n];
        for k in 1..n {
            let mid = |a: &[f64]| 0.5 * (a[k - 1] + a[k]);
            st.step(&fp, mid(i_a), mid(tk), mid(vv), mean_dod, t[k] - t[k - 1]);
            hist[k] = st.loss();
        }
        let mut r = Report {
            hist_name: "capacity loss".into(),
            hist_unit: "%".into(),
            offset: off + win.start,
            hist,
            ..Default::default()
        };
        r.m("capacity loss", st.loss(), "%");
        r.m("cycle loss", st.q_cyc, "%");
        r.m("calendar loss", st.q_cal, "%");
        r.m("resistance rise", st.resistance_rise_pct(), "%");
        r.m("charge throughput", st.ah_total, "Ah");
        r.m("remaining capacity", fp.cap_ah * (1.0 - st.loss() / 100.0), "Ah");
        r.m("mean DOD swing", mean_dod, "-");
        r.m("SOC excursion", soc_span, "-");
        r.m("Li-plating risk index", plating_risk, "-");
        r.m("charging time in plating zone", plating_time_s, "s");
        let dmg = st.loss() / eol;
        r.m("damage", dmg, "-");
        if let Some(rep) =
            battery::repeats_to_eol_after_startup((st0.q_cyc, st0.q_cal), (st.q_cyc, st.q_cal), eol, 0.5, 0.75)
        {
            let life_h = rep * span / 3600.0;
            r.m("repeats to end of life", rep, "-");
            r.m("life", life_h, "h");
            let proj = project_from_life_h(
                dmg,
                span,
                life_h,
                rep,
                if soc_cycles > 0.0 { Some(soc_cycles) } else { None },
                &spec,
            );
            emit_projection(&mut r, &proj, span, false);
        }
        r.note = format!(
            "NMC/NCA (Schmalstieg 2014): EOL at {eol}% capacity loss, mean DOD = {:.1}%, ΔR0/R0 = {:.3e}%, Li-plating risk = {:.2}",
            100.0 * mean_dod,
            st.resistance_rise_pct(),
            plating_risk
        );
        return Ok(r);
    }

    // Legacy LiFePO4 (Wang 2011 + Schmalstieg calendar)
    let mut st = FadeState::default();
    if let Some(split) = win.startup_split {
        // one-time startup part [0, t_split]: advances the state once, the final period then continues from it
        for k in 1..=split {
            let mid = |a: &[f64]| 0.5 * (a[k - 1] + a[k]);
            st.step(&fp, mid(&i_all), mid(&tk_all), mid(&vv_all), t_all[k] - t_all[k - 1]);
        }
    }
    let st0 = st;
    let mut hist = vec![0.0; n];
    for k in 1..n {
        let mid = |a: &[f64]| 0.5 * (a[k - 1] + a[k]);
        st.step(&fp, mid(i_a), mid(tk), mid(vv), t[k] - t[k - 1]);
        hist[k] = st.loss();
    }
    let mut r = Report {
        hist_name: "capacity loss".into(),
        hist_unit: "%".into(),
        offset: off + win.start,
        hist,
        ..Default::default()
    };
    r.m("capacity loss", st.loss(), "%");
    r.m("cycle loss", st.q_cyc, "%");
    r.m("calendar loss", st.q_cal, "%");
    r.m("charge throughput", st.ah_total, "Ah");
    r.m("remaining capacity", fp.cap_ah * (1.0 - st.loss() / 100.0), "Ah");
    r.m("mean DOD swing", mean_dod, "-");
    r.m("Li-plating risk index", plating_risk, "-");
    r.m("charging time in plating zone", plating_time_s, "s");
    let dmg = st.loss() / eol;
    r.m("damage", dmg, "-");
    if let Some(rep) =
        battery::repeats_to_eol_after_startup((st0.q_cyc, st0.q_cal), (st.q_cyc, st.q_cal), eol, fp.z_cyc, fp.z_cal)
    {
        let life_h = rep * span / 3600.0;
        r.m("repeats to end of life", rep, "-");
        r.m("life", life_h, "h");
        let proj =
            project_from_life_h(dmg, span, life_h, rep, if soc_cycles > 0.0 { Some(soc_cycles) } else { None }, &spec);
        emit_projection(&mut r, &proj, span, false);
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
        "ctl_life_alt" => alt::evaluate_alt(p, res),
        "ctl_life_power_module" => power_module::evaluate_power_module(p, res),
        "ctl_life_semiconductor" => semiconductor::evaluate_semiconductor(p, res),
        "ctl_life_capacitor" => capacitor::evaluate_capacitor(p, res),
        "ctl_life_creep" => domains::evaluate_creep(p, res),
        "ctl_life_crack" => domains::evaluate_crack(p, res),
        "ctl_life_gear" => domains::evaluate_gear(p, res),
        "ctl_life_wear" => domains::evaluate_wear(p, res),
        "ctl_life_mission" => mission::evaluate_mission_single(p, res),
        k => Err(format!("'{k}' is not a life monitor")),
    }
}

/// Post-processing API: fatigue damage of the stress channel `query` of a result by rainflow + the S-N
/// curve `curve`, or by a spectral method (any of [`METHODS`]); `scale` and `offset` convert the channel
/// to stress in Pa. Works on any result channel, with or without a monitor component in the model.
pub fn analyze_stress_channel(
    res: &CaseResult,
    query: &str,
    scale: f64,
    offset: f64,
    method: &str,
    a: &StressAnalysis,
    t_skip: f64,
) -> Result<Report, String> {
    let (_, _, vals) = find_channel(res, query)?;
    let (off, t, y) = series(&res.time, vals, t_skip)?;
    let s: Vec<f64> = y.iter().map(|v| v * scale + offset).collect();
    let mut r = analyze_stress(&t, &s, method, a)?;
    r.offset += off;
    Ok(r)
}

/// S-N curve of the tool arguments: Basquin `sf`, `b`, strengths `su` (also used as yield) and `se`, and a mean-stress rule by name.
pub fn curve_from_args(sf: f64, b: f64, su: f64, se: f64, mean: &str) -> SnCurve {
    curve_from_args_with_sy(sf, b, su, su, se, mean)
}

/// S-N curve of the tool arguments with an explicit yield strength `sy` (falling back to `su` when `sy <= 0` or non-finite).
pub fn curve_from_args_with_sy(sf: f64, b: f64, su: f64, sy: f64, se: f64, mean: &str) -> SnCurve {
    let mut c = SnCurve::basquin(sf, b);
    c.su = su;
    c.sy = if sy.is_finite() && sy > 0.0 { sy } else { su };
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
