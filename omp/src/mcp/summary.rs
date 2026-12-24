//! Compact text summaries of study results, small enough for a language model's context.

use crate::model::{StudyKind, fmt_num};
use crate::run::CaseResult;

/// Shortens `s` to `max` characters (on a character boundary), saying how much was cut.
pub fn clip(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let cut: String = s.chars().take(max).collect();
    format!("{cut}… [{} more characters]", s.chars().count() - max)
}

fn g(v: f64) -> String {
    if v.is_nan() {
        "nan".into()
    } else if v.is_infinite() {
        if v > 0.0 { "inf".into() } else { "-inf".into() }
    } else if v != 0.0 && (v.abs() >= 1e5 || v.abs() < 1e-3) {
        format!("{v:.4e}")
    } else {
        fmt_num(v)
    }
}

/// Up to `n` largest local maxima of `data` as (frequency, value).
fn peaks(freq: &[f64], data: &[f64], n: usize) -> Vec<(f64, f64)> {
    let mut p: Vec<(f64, f64)> = vec![];
    for i in 0..data.len().min(freq.len()) {
        let l = if i > 0 { data[i - 1] } else { f64::NEG_INFINITY };
        let r = if i + 1 < data.len() { data[i + 1] } else { f64::NEG_INFINITY };
        if data[i].is_finite() && data[i] >= l && data[i] >= r {
            p.push((freq[i], data[i]));
        }
    }
    p.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    p.truncate(n);
    p
}

/// Options of [`summarize`].
pub struct Opts {
    /// only channels whose component or name contains this (case-insensitive)
    pub query: String,
    pub max_channels: usize,
    pub log_tail: usize,
}

impl Default for Opts {
    fn default() -> Self {
        Opts { query: String::new(), max_channels: 24, log_tail: 6 }
    }
}

/// The channels to list when there are more than `max`: taken in turns from every component (so a
/// rigid body with its two dozen kinematic channels cannot crowd out the circuit, shaft and heat
/// channels), the primary quantities of a component before its derived ones (quaternions,
/// accelerations, contact reactions). The order of the model is kept in the output.
fn pick_channels(r: &CaseResult, idx: &[usize], max: usize) -> Vec<usize> {
    if idx.len() <= max {
        return idx.to_vec();
    }
    let derived = |i: usize| {
        let n = r.channels[i].name.as_str();
        n.contains("quaternion")
            || n.contains("acceleration")
            || n.starts_with("contact ")
            || n.contains("potential energy")
    };
    let mut comps: Vec<(&str, Vec<usize>)> = vec![];
    for &i in idx {
        let c = r.channels[i].comp.as_str();
        match comps.iter_mut().find(|x| x.0 == c) {
            Some(x) => x.1.push(i),
            None => comps.push((c, vec![i])),
        }
    }
    for (_, v) in comps.iter_mut() {
        v.sort_by_key(|i| derived(*i));
    }
    let mut chosen: Vec<usize> = vec![];
    let mut round = 0;
    while chosen.len() < max {
        let mut any = false;
        for (_, v) in &comps {
            if chosen.len() < max
                && let Some(i) = v.get(round)
            {
                chosen.push(*i);
                any = true;
            }
        }
        if !any {
            break;
        }
        round += 1;
    }
    chosen.sort_unstable();
    chosen
}

/// Summary of one case: status, channels (final / min / max), modes, spectra peaks, metrics,
/// error and log tail.
pub fn summarize_case(r: &CaseResult, o: &Opts) -> String {
    let mut s = String::new();
    let n_samples = r.sample_count();
    let last = n_samples.saturating_sub(1);
    let rt_suffix = match (r.solver_wall_time, r.realtime_speedup()) {
        (Some(sw), Some(sp)) => format!(" (solve: {sw:.2} s, {} real-time)", crate::run::format_realtime_speed(sp)),
        (None, Some(sp)) => format!(" ({} real-time)", crate::run::format_realtime_speed(sp)),
        (Some(sw), None) => format!(" (solve: {sw:.2} s)"),
        (None, None) => String::new(),
    };
    s += &format!(
        "case [{}] '{}' ({}): {} in {:.2} s wall{rt_suffix}; {} samples{}\n",
        r.case,
        r.case_name,
        r.kind.key(),
        if r.error.is_some() { "FAILED" } else { "ok" },
        r.wall_time,
        n_samples,
        if n_samples == 0 {
            String::new()
        } else {
            format!(", t = {} … {} s", g(r.time_at(0).unwrap_or(0.0)), g(r.time_at(last).unwrap_or(0.0)))
        }
    );
    if let Some(e) = &r.error {
        s += &format!("  error: {}\n", clip(e, 700));
    }
    if let Some(n) = super::checkpoint::partial_note(r) {
        s += &format!("  {n}\n");
    }
    let q = o.query.to_lowercase();
    let all: Vec<usize> = (0..r.channels.len())
        .filter(|i| r.channel_len(*i) > 0)
        .filter(|i| {
            q.is_empty()
                || r.channels[*i].comp.to_lowercase().contains(&q)
                || r.channels[*i].name.to_lowercase().contains(&q)
        })
        .collect();
    // channels that never change (unused coordinates, rest states) are counted, not listed, unless asked for
    let varies = |i: usize| {
        let Some(cs) = r.channel_summary(i) else { return false };
        if cs.finite_count == 0 {
            return false;
        }
        cs.max - cs.min > 1e-9 * cs.max.abs().max(cs.min.abs()).max(0.1)
    };
    let idx: Vec<usize> = if q.is_empty() { all.iter().copied().filter(|i| varies(*i)).collect() } else { all.clone() };
    if !idx.is_empty() || !all.is_empty() {
        s += &format!(
            "  channels ({} of {}{}): comp | name [unit]: final, min, max\n",
            idx.len().min(o.max_channels),
            idx.len(),
            if idx.len() < all.len() {
                format!(", {} constant ones not listed", all.len() - idx.len())
            } else {
                String::new()
            }
        );
    }
    for i in pick_channels(r, &idx, o.max_channels).iter() {
        let ch = &r.channels[*i];
        let n_ch = r.channel_len(*i);
        let (fin_v, mn, mx) = match r.channel_summary(*i) {
            Some(cs) if cs.finite_count > 0 => {
                (r.channel_at(*i, n_ch.saturating_sub(1)).unwrap_or(cs.final_val), cs.min, cs.max)
            }
            _ => (r.channel_at(*i, n_ch.saturating_sub(1)).unwrap_or(f64::NAN), f64::INFINITY, f64::NEG_INFINITY),
        };
        s += &format!("    {} | {} [{}]: {}, {}, {}\n", ch.comp, ch.name, ch.unit, g(fin_v), g(mn), g(mx));
    }
    if idx.len() > o.max_channels {
        s += &format!("    … {} more channels (get_results with a query narrows them)\n", idx.len() - o.max_channels);
    }
    if r.kind == StudyKind::Modal || r.kind == StudyKind::Buckling || !r.modes.is_empty() {
        // buckling: Mode::freq is the load factor λ (dimensionless), without damping
        let buck = r.kind == StudyKind::Buckling;
        let mut tot_eff = [0.0f64; 3];
        if !buck {
            for m in &r.modes {
                for k in 0..3 {
                    if m.eff_mass[k].is_finite() {
                        tot_eff[k] += m.eff_mass[k];
                    }
                }
            }
        }
        let has_eff = !buck && tot_eff.iter().any(|&v| v > 1e-12);
        if has_eff {
            s += &format!(
                "  modes ({}; ΣM_eff = [{}, {}, {}] kg):\n",
                r.modes.len(),
                g(tot_eff[0]),
                g(tot_eff[1]),
                g(tot_eff[2])
            );
            for (i, m) in r.modes.iter().take(12).enumerate() {
                let fx = if tot_eff[0] > 1e-12 { 100.0 * m.eff_mass[0] / tot_eff[0] } else { 0.0 };
                let fy = if tot_eff[1] > 1e-12 { 100.0 * m.eff_mass[1] / tot_eff[1] } else { 0.0 };
                let fz = if tot_eff[2] > 1e-12 { 100.0 * m.eff_mass[2] / tot_eff[2] } else { 0.0 };
                s += &format!(
                    "    #{} {} Hz (ζ={}), M_eff=[{}, {}, {}] kg (frac=[{:.1}%, {:.1}%, {:.1}%])\n",
                    i + 1,
                    g(m.freq),
                    g(m.damping),
                    g(m.eff_mass[0]),
                    g(m.eff_mass[1]),
                    g(m.eff_mass[2]),
                    fx,
                    fy,
                    fz
                );
            }
            if r.modes.len() > 12 {
                s += &format!("    … +{} more modes\n", r.modes.len() - 12);
            }
        } else {
            s += &format!("  {} ({}):", if buck { "buckling load factors λ" } else { "modes" }, r.modes.len());
            for (i, m) in r.modes.iter().take(12).enumerate() {
                if buck {
                    s += &format!(" #{} λ={}", i + 1, g(m.freq));
                } else {
                    s += &format!(" #{} {} Hz (ζ={})", i + 1, g(m.freq), g(m.damping));
                }
            }
            if r.modes.len() > 12 {
                s += &format!(" … +{}", r.modes.len() - 12);
            }
            s += "\n";
        }
    }
    if !r.spectra.is_empty() {
        s += &format!("  spectra ({}): comp | name [unit]: points, range, peaks (freq: value)\n", r.spectra.len());
    }
    for sp in r
        .spectra
        .iter()
        .filter(|sp| q.is_empty() || sp.comp.to_lowercase().contains(&q) || sp.name.to_lowercase().contains(&q))
        .take(16)
    {
        let pk = peaks(&sp.freq, &sp.data, 3);
        let (f0, f1) = (sp.freq.first().copied().unwrap_or(0.0), sp.freq.last().copied().unwrap_or(0.0));
        s += &format!(
            "    {} | {} [{}]: {} pts {}–{} Hz; peaks {}\n",
            sp.comp,
            sp.name,
            sp.unit,
            sp.freq.len(),
            g(f0),
            g(f1),
            pk.iter().map(|(f, v)| format!("{} Hz: {}", g(*f), g(*v))).collect::<Vec<_>>().join(", ")
        );
    }
    if r.spectra.len() > 16 {
        s += &format!("    … {} more spectra\n", r.spectra.len() - 16);
    }
    if !r.curves.is_empty() {
        s += &format!(
            "  curves ({}): comp | name [unit] over x [unit]: points, x range, y range, y at the ends\n",
            r.curves.len()
        );
    }
    for c in r
        .curves
        .iter()
        .filter(|c| q.is_empty() || c.comp.to_lowercase().contains(&q) || c.name.to_lowercase().contains(&q))
        .take(24)
    {
        let fin = |v: &[f64]| {
            v.iter()
                .copied()
                .filter(|x| x.is_finite())
                .fold((f64::INFINITY, f64::NEG_INFINITY), |a, x| (a.0.min(x), a.1.max(x)))
        };
        let (x0, x1, y0, y1) = (
            c.x.first().copied().unwrap_or(0.0),
            c.x.last().copied().unwrap_or(0.0),
            c.y.first().copied().unwrap_or(0.0),
            c.y.last().copied().unwrap_or(0.0),
        );
        let (lo, hi) = fin(&c.y);
        s += &format!(
            "    {} | {} [{}] over {} [{}]: {} pts, x {}…{}, y {}…{} (first {}, last {})\n",
            c.comp,
            c.name,
            c.unit,
            c.x_name,
            c.x_unit,
            c.x.len(),
            g(x0),
            g(x1),
            g(lo),
            g(hi),
            g(y0),
            g(y1)
        );
    }
    if r.curves.len() > 24 {
        s += &format!("    … {} more curves\n", r.curves.len() - 24);
    }
    if !r.metrics.is_empty() {
        s += "  metrics:\n";
        for (c, n, v, u) in r.metrics.iter().take(30) {
            s += &format!("    {c} | {n}: {} {u}\n", g(*v));
        }
        if r.metrics.len() > 30 {
            s += &format!("    … {} more metrics\n", r.metrics.len() - 30);
        }
    }
    if !r.fields.is_empty() {
        s += &format!("  {} field result(s) (view them in the Results tab)\n", r.fields.len());
    }
    if let Some(a) = &r.audit {
        s += &format!("  physics audit: {}\n", a.summary);
    }
    if o.log_tail > 0 && !r.log.is_empty() {
        // a failed run: the end of the log; otherwise only its warnings
        let (what, lines): (&str, Vec<&String>) = if r.error.is_some() {
            ("log tail", r.log.iter().rev().take(o.log_tail).rev().collect())
        } else {
            let w: Vec<&String> =
                r.log.iter().filter(|l| l.split_once("] ").map(|x| x.1).unwrap_or(l).starts_with("warning")).collect();
            ("warnings", w.into_iter().take(o.log_tail).collect())
        };
        if !lines.is_empty() {
            s += &format!("  {what}:\n");
            for l in lines {
                s += &format!("    {}\n", clip(l.trim(), 200));
            }
        }
    }
    s
}

pub fn summarize(rs: &[CaseResult], o: &Opts) -> String {
    rs.iter().map(|r| summarize_case(r, o)).collect::<Vec<_>>().join("")
}

/// `n` samples of a channel, evenly spread: "t=…: v".
pub fn series(r: &CaseResult, ch: usize, n: usize) -> String {
    let n_ch = r.channel_len(ch);
    if n_ch == 0 || r.sample_count() == 0 {
        return "(no samples)".into();
    }
    let n = n.clamp(2, 60).min(n_ch);
    (0..n)
        .map(|k| {
            let i = if n > 1 { k * (n_ch - 1) / (n - 1) } else { 0 };
            format!("{}: {}", g(r.time_at(i).unwrap_or(0.0)), g(r.channel_at(ch, i).unwrap_or(f64::NAN)))
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Returns `true` when `asset` matches the default geometry produced by
/// [`crate::geom::convert::default_asset_for`] for `comp.kind`, ignoring project-local `id`, `name`,
/// and monotonic `next_feature_id`.
pub fn is_default_asset_for(asset: &crate::geom::GeometryAsset, comp: &crate::model::Component) -> bool {
    let Some((def_asset, _)) = crate::geom::convert::default_asset_for(&comp.kind) else {
        return false;
    };
    asset.dim == def_asset.dim
        && asset.plane == def_asset.plane
        && asset.features == def_asset.features
        && asset.regions == def_asset.regions
        && asset.interfaces == def_asset.interfaces
        && asset.mesh_spec == def_asset.mesh_spec
        && asset.node_overrides == def_asset.node_overrides
}

/// Asset IDs that are untouched defaults bound to a single visible component (and not referenced by
/// any `ExtrudeTarget::Profile`), so `model_summary` can fold them onto their component line.
pub fn folded_default_assets(p: &crate::model::Project) -> std::collections::BTreeSet<u32> {
    let mut folded = std::collections::BTreeSet::new();
    for a in &p.geometries {
        let usage = p.geometry_usage(a.id);
        if usage.components.len() != 1 || !usage.profile_assets.is_empty() {
            continue;
        }
        let comp_id = usage.components[0].0;
        let Some(comp) = p.components.iter().take(150).find(|c| c.id == comp_id) else {
            continue;
        };
        let Some((_, def_profile)) = crate::geom::convert::default_asset_for(&comp.kind) else {
            continue;
        };
        let untouched_ref = comp
            .geom
            .as_ref()
            .is_some_and(|gr| gr.asset_id == a.id && gr.region.is_none() && gr.profile == def_profile);
        if untouched_ref && is_default_asset_for(a, comp) {
            folded.insert(a.id);
        }
    }
    folded
}

/// Compact `Geometries` section for `model_summary`: lists non-folded `project.geometries` and
/// which components bind each asset.
pub fn geometries_section(p: &crate::model::Project) -> String {
    if p.geometries.is_empty() {
        return String::new();
    }
    let folded = folded_default_assets(p);
    let shown: Vec<&crate::geom::GeometryAsset> = p.geometries.iter().filter(|a| !folded.contains(&a.id)).collect();
    if shown.is_empty() {
        return format!(
            "geometries ({} untouched default asset(s) folded inline onto component lines; list_geometries shows all)\n",
            folded.len()
        );
    }
    let mut s = if folded.is_empty() {
        format!("geometries ({}):\n", shown.len())
    } else {
        format!(
            "geometries ({}, {} untouched default asset(s) folded onto component lines):\n",
            shown.len(),
            folded.len()
        )
    };
    for a in shown.iter().take(60) {
        let dim = match a.dim {
            crate::geom::GeomDim::D1 => "1D",
            crate::geom::GeomDim::D2 => "2D",
            crate::geom::GeomDim::D3 => "3D",
        };
        let regs = a.effective_regions();
        let reg_str = if regs.len() > 1 || regs.first().is_some_and(|(_, n)| n != "default") {
            format!(", regions: {}", regs.iter().map(|(_, n)| n.as_str()).collect::<Vec<_>>().join(", "))
        } else {
            String::new()
        };
        let if_str = if a.interfaces.is_empty() {
            String::new()
        } else {
            let names: Vec<String> =
                a.interfaces.iter().take(8).map(|i| format!("{} ({:?})", i.name, i.entity_kind)).collect();
            let more = a.interfaces.len().saturating_sub(8);
            format!(", interfaces: {}{}", names.join(", "), if more > 0 { format!(" +{more}") } else { String::new() })
        };
        let mesh_str = match &a.mesh_spec {
            Some(ms) if ms.enabled => format!(
                ", mesh: {:?} size {} m{}",
                ms.shape,
                fmt_num(ms.size),
                if ms.ext.is_default() { "" } else { " + mesh options" }
            ),
            Some(_) => ", mesh: disabled".into(),
            None => String::new(),
        };
        let mut bound: Vec<String> = p
            .components
            .iter()
            .filter_map(|c| {
                let gr = c.geom.as_ref().filter(|g| g.asset_id == a.id)?;
                let mut tag = format!("#{} {}", c.id, c.name);
                if let Some(r) = &gr.region {
                    tag += &format!("(region={r})");
                }
                if let Some(pr) = &gr.profile {
                    tag += &format!("[profile={pr}]");
                }
                Some(tag)
            })
            .collect();
        for sub in &p.subs {
            for c in &sub.components {
                if c.geom.as_ref().is_some_and(|g| g.asset_id == a.id) {
                    bound.push(format!("{}:{}", sub.name, c.name));
                }
            }
        }
        let bound_str = if bound.is_empty() {
            "unbound".into()
        } else {
            let capped: Vec<&str> = bound.iter().take(6).map(String::as_str).collect();
            let more = bound.len().saturating_sub(6);
            if more > 0 {
                format!("bound by {}, … +{more}", capped.join(", "))
            } else {
                format!("bound by {}", capped.join(", "))
            }
        };
        s += &format!(
            "  #{} '{}' ({}, {} feature(s){}{}{}; {})\n",
            a.id,
            a.name,
            dim,
            a.features.len(),
            reg_str,
            if_str,
            mesh_str,
            bound_str
        );
    }
    if shown.len() > 60 {
        s += &format!("  … {} more\n", shown.len() - 60);
    }
    s
}
