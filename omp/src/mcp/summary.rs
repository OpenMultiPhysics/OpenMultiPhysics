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
        n.contains("quaternion") || n.contains("acceleration") || n.starts_with("contact ") || n.contains("potential energy")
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
    let last = r.time.len().saturating_sub(1);
    s += &format!(
        "case [{}] '{}' ({}): {} in {:.2} s wall; {} samples{}\n",
        r.case,
        r.case_name,
        r.kind.key(),
        if r.error.is_some() { "FAILED" } else { "ok" },
        r.wall_time,
        r.time.len(),
        if r.time.is_empty() { String::new() } else { format!(", t = {} … {} s", g(r.time[0]), g(r.time[last])) }
    );
    if let Some(e) = &r.error {
        s += &format!("  error: {}\n", clip(e, 700));
    }
    let q = o.query.to_lowercase();
    let all: Vec<usize> = (0..r.channels.len()).filter(|i| r.data.get(*i).is_some_and(|d| !d.is_empty())).filter(|i| q.is_empty() || r.channels[*i].comp.to_lowercase().contains(&q) || r.channels[*i].name.to_lowercase().contains(&q)).collect();
    // channels that never change (unused coordinates, rest states) are counted, not listed, unless asked for
    let varies = |i: usize| {
        let d = &r.data[i];
        let (mn, mx) = d.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |a, v| (a.0.min(*v), a.1.max(*v)));
        mx - mn > 1e-9 * mx.abs().max(mn.abs()).max(0.1)
    };
    let idx: Vec<usize> = if q.is_empty() { all.iter().copied().filter(|i| varies(*i)).collect() } else { all.clone() };
    if !idx.is_empty() || !all.is_empty() {
        s += &format!("  channels ({} of {}{}): comp | name [unit]: final, min, max\n", idx.len().min(o.max_channels), idx.len(), if idx.len() < all.len() { format!(", {} constant ones not listed", all.len() - idx.len()) } else { String::new() });
    }
    for i in pick_channels(r, &idx, o.max_channels).iter() {
        let (ch, d) = (&r.channels[*i], &r.data[*i]);
        let mn = d.iter().cloned().fold(f64::INFINITY, f64::min);
        let mx = d.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        s += &format!("    {} | {} [{}]: {}, {}, {}\n", ch.comp, ch.name, ch.unit, g(d[d.len() - 1]), g(mn), g(mx));
    }
    if idx.len() > o.max_channels {
        s += &format!("    … {} more channels (get_results with a query narrows them)\n", idx.len() - o.max_channels);
    }
    if r.kind == StudyKind::Modal || !r.modes.is_empty() {
        s += &format!("  modes ({}):", r.modes.len());
        for (i, m) in r.modes.iter().take(12).enumerate() {
            s += &format!(" #{} {} Hz (ζ={})", i + 1, g(m.freq), g(m.damping));
        }
        if r.modes.len() > 12 {
            s += &format!(" … +{}", r.modes.len() - 12);
        }
        s += "\n";
    }
    if !r.spectra.is_empty() {
        s += &format!("  spectra ({}): comp | name [unit]: points, range, peaks (freq: value)\n", r.spectra.len());
    }
    for sp in r.spectra.iter().filter(|sp| q.is_empty() || sp.comp.to_lowercase().contains(&q) || sp.name.to_lowercase().contains(&q)).take(16) {
        let pk = peaks(&sp.freq, &sp.data, 3);
        let (f0, f1) = (sp.freq.first().copied().unwrap_or(0.0), sp.freq.last().copied().unwrap_or(0.0));
        s += &format!("    {} | {} [{}]: {} pts {}–{} Hz; peaks {}\n", sp.comp, sp.name, sp.unit, sp.freq.len(), g(f0), g(f1), pk.iter().map(|(f, v)| format!("{} Hz: {}", g(*f), g(*v))).collect::<Vec<_>>().join(", "));
    }
    if r.spectra.len() > 16 {
        s += &format!("    … {} more spectra\n", r.spectra.len() - 16);
    }
    if !r.curves.is_empty() {
        s += &format!("  curves ({}): comp | name [unit] over x [unit]: points, x range, y range, y at the ends\n", r.curves.len());
    }
    for c in r.curves.iter().filter(|c| q.is_empty() || c.comp.to_lowercase().contains(&q) || c.name.to_lowercase().contains(&q)).take(24) {
        let fin = |v: &[f64]| v.iter().copied().filter(|x| x.is_finite()).fold((f64::INFINITY, f64::NEG_INFINITY), |a, x| (a.0.min(x), a.1.max(x)));
        let (x0, x1, y0, y1) = (c.x.first().copied().unwrap_or(0.0), c.x.last().copied().unwrap_or(0.0), c.y.first().copied().unwrap_or(0.0), c.y.last().copied().unwrap_or(0.0));
        let (lo, hi) = fin(&c.y);
        s += &format!("    {} | {} [{}] over {} [{}]: {} pts, x {}…{}, y {}…{} (first {}, last {})\n", c.comp, c.name, c.unit, c.x_name, c.x_unit, c.x.len(), g(x0), g(x1), g(lo), g(hi), g(y0), g(y1));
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
    if o.log_tail > 0 && !r.log.is_empty() {
        // a failed run: the end of the log; otherwise only its warnings
        let (what, lines): (&str, Vec<&String>) = if r.error.is_some() {
            ("log tail", r.log.iter().rev().take(o.log_tail).rev().collect())
        } else {
            let w: Vec<&String> = r.log.iter().filter(|l| l.split_once("] ").map(|x| x.1).unwrap_or(l).starts_with("warning")).collect();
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
    let d = &r.data[ch];
    if d.is_empty() || r.time.is_empty() {
        return "(no samples)".into();
    }
    let n = n.clamp(2, 60).min(d.len());
    (0..n)
        .map(|k| {
            let i = if n > 1 { k * (d.len() - 1) / (n - 1) } else { 0 };
            format!("{}: {}", g(r.time.get(i).copied().unwrap_or(0.0)), g(d[i]))
        })
        .collect::<Vec<_>>()
        .join(", ")
}
