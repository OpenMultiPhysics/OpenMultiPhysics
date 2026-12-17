//! Compact JSON views of run results for the worker and portal protocols: per-case summaries, the "light"
//! result (everything a study or KPI needs, without animation frames and field data), channel statistics
//! and decimated series.

use crate::run::CaseResult;
use serde_json::{Value as Json, json};

/// A copy of `r` without the heavy visualization data (animation frames, mode shapes, fields, schematics,
/// audio, flow-field frames): channels, time, data, spectra, curves, metrics, modes (frequency, damping),
/// the log and the audit stay, which is what optimisation / Monte Carlo KPIs and the portal read.
pub fn light(r: &CaseResult) -> CaseResult {
    let mut o = r.clone();
    if o.time.is_empty() && r.sample_count() > 0 {
        o.time = r.time_cow().into_owned();
    }
    if o.data.is_empty() && !r.channels.is_empty() && r.store.is_some() {
        o.data = (0..r.channels.len()).map(|i| r.channel_cow(i).into_owned()).collect();
    }
    o.store = None;
    o.frames.clear();
    for m in o.modes.iter_mut() {
        m.frames.clear();
    }
    o.visuals.clear();
    o.arrows.clear();
    o.fields.clear();
    o.flow = None;
    o.flow_frames.clear();
    o.audio.clear();
    o.pathways.clear();
    o.circ = None;
    o.mech = None;
    o.therm = None;
    o.vehicles.clear();
    o.cfd = None;
    o.nozzle_fields.clear();
    o.pde_fields.clear();
    o.mag = None;
    o.mag_3d = None;
    o.harmonics.clear();
    o.sensor_raw.clear();
    o.topopt = None;
    o
}

/// (final, min, max) of the finite samples of `d`; `final` is the last sample.
pub fn stats(d: &[f64]) -> (f64, f64, f64) {
    let last = d.last().copied().unwrap_or(f64::NAN);
    let mut mn = f64::INFINITY;
    let mut mx = f64::NEG_INFINITY;
    for &v in d {
        if v.is_finite() {
            mn = mn.min(v);
            mx = mx.max(v);
        }
    }
    if mn > mx { (last, f64::NAN, f64::NAN) } else { (last, mn, mx) }
}

/// Channel entries of one case: index, component, name, unit, final / min / max.
pub fn channels_json(r: &CaseResult, query: Option<&str>) -> Vec<Json> {
    let q = query.map(|s| s.to_lowercase()).filter(|s| !s.is_empty());
    r.channels
        .iter()
        .enumerate()
        .filter(|(_, c)| {
            q.as_ref().is_none_or(|q| c.comp.to_lowercase().contains(q) || c.name.to_lowercase().contains(q))
        })
        .map(|(i, c)| {
            let (f, mn, mx) = if let Some(d) = r.data.get(i).filter(|d| !d.is_empty()) {
                stats(d)
            } else {
                let n = r.channel_len(i);
                if n == 0 {
                    (f64::NAN, f64::NAN, f64::NAN)
                } else {
                    let last = r.channel_at(i, n - 1).unwrap_or(f64::NAN);
                    match r.channel_summary(i) {
                        Some(cs) if cs.finite_count > 0 => (last, cs.min, cs.max),
                        _ => (last, f64::NAN, f64::NAN),
                    }
                }
            };
            json!({"index": i, "component": c.comp, "name": c.name, "unit": c.unit, "final": f, "min": mn, "max": mx})
        })
        .collect()
}

/// Summary of one case: the object of the `/results` answers (case index and name, kind, wall time, sample count, end time, error, channel statistics, metrics, curves, spectra, modes).
pub fn case_summary(r: &CaseResult) -> Json {
    let n_samples = r.sample_count();
    let t_end = n_samples.checked_sub(1).and_then(|i| r.time_at(i)).unwrap_or(0.0);
    json!({
        "case": r.case,
        "name": r.case_name,
        "kind": format!("{:?}", r.kind),
        "wall_s": r.wall_time,
        "samples": n_samples,
        "t_end": t_end,
        "error": r.error,
        "channels": channels_json(r, None),
        "metrics": r.metrics.iter().map(|(c, n, v, u)| json!({"component": c, "name": n, "value": v, "unit": u})).collect::<Vec<_>>(),
        "curves": r.curves.iter().map(|c| json!({"component": c.comp, "name": c.name, "x_name": c.x_name, "x_unit": c.x_unit, "unit": c.unit, "points": c.x.len()})).collect::<Vec<_>>(),
        "spectra": r.spectra.iter().map(|s| json!({"component": s.comp, "name": s.name, "unit": s.unit, "points": s.freq.len()})).collect::<Vec<_>>(),
        "modes": r.modes.iter().map(|m| json!({"freq_hz": m.freq, "damping": m.damping})).collect::<Vec<_>>(),
        "audit": r.audit.as_ref().map(|a| json!({"status": a.status.label(), "summary": a.summary})),
    })
}

/// Index of the channel named by `spec`: a number, or `Component|name` (or just a unique name / `Component name`).
pub fn find_channel(r: &CaseResult, spec: &str) -> Option<usize> {
    if let Ok(i) = spec.trim().parse::<usize>() {
        return (i < r.channels.len()).then_some(i);
    }
    let s = spec.trim().to_lowercase();
    if let Some((c, n)) = s.split_once('|') {
        let (c, n) = (c.trim(), n.trim());
        return r.channels.iter().position(|ch| ch.comp.to_lowercase() == c && ch.name.to_lowercase() == n);
    }
    let by_name: Vec<usize> =
        r.channels.iter().enumerate().filter(|(_, c)| c.name.to_lowercase() == s).map(|(i, _)| i).collect();
    if by_name.len() == 1 {
        return Some(by_name[0]);
    }
    r.channels.iter().position(|c| format!("{} {}", c.comp, c.name).to_lowercase() == s)
}

/// Reduces `x` / `y` to about `max_points` points keeping the extremes of every bucket.
pub fn decimate(x: &[f64], y: &[f64], max_points: usize) -> (Vec<f64>, Vec<f64>) {
    let n = x.len().min(y.len());
    if max_points < 4 || n <= max_points {
        return (x[..n].to_vec(), y[..n].to_vec());
    }
    let buckets = (max_points / 2).max(1);
    let (mut ox, mut oy) = (Vec::with_capacity(max_points + 2), Vec::with_capacity(max_points + 2));
    ox.push(x[0]);
    oy.push(y[0]);
    for b in 0..buckets {
        let lo = 1 + b * (n - 2) / buckets;
        let hi = 1 + (b + 1) * (n - 2) / buckets;
        if lo >= hi {
            continue;
        }
        let (mut imin, mut imax) = (lo, lo);
        for i in lo..hi {
            if y[i].is_finite() && (!y[imin].is_finite() || y[i] < y[imin]) {
                imin = i;
            }
            if y[i].is_finite() && (!y[imax].is_finite() || y[i] > y[imax]) {
                imax = i;
            }
        }
        let (a, b2) = if imin <= imax { (imin, imax) } else { (imax, imin) };
        ox.push(x[a]);
        oy.push(y[a]);
        if b2 != a {
            ox.push(x[b2]);
            oy.push(y[b2]);
        }
    }
    ox.push(x[n - 1]);
    oy.push(y[n - 1]);
    (ox, oy)
}

/// The time series of `channels` (index or `Component|name`) of a case, decimated to `max_points`.
pub fn series_json(r: &CaseResult, channels: &[String], max_points: usize) -> Result<Json, String> {
    let mut series = vec![];
    let mut time_out: Vec<f64> = vec![];
    let time_all = r.time_cow();
    for spec in channels {
        let i = find_channel(r, spec).ok_or_else(|| format!("no channel '{spec}' in case {}", r.case))?;
        let has_data = r.data.get(i).is_some() || r.store.as_ref().is_some_and(|s| i < s.channel_count());
        if !has_data {
            return Err("channel has no data".into());
        }
        let d = r.channel_cow(i);
        let (t, y) = decimate(&time_all, &d, max_points);
        if time_out.is_empty() || t.len() > time_out.len() {
            time_out = t;
        }
        let ch = &r.channels[i];
        series.push(json!({"index": i, "component": ch.comp, "name": ch.name, "unit": ch.unit, "data": y}));
    }
    // series of different lengths (a rare mix of sampling rates) keep their own time axis
    let same = series.iter().all(|s| s["data"].as_array().map(|a| a.len()) == Some(time_out.len()));
    if same {
        Ok(json!({"time": time_out, "series": series}))
    } else {
        let mut with_t = vec![];
        for spec in channels {
            let i = find_channel(r, spec).ok_or("channel")?;
            let d = r.channel_cow(i);
            let (t, y) = decimate(&time_all, &d, max_points);
            let ch = &r.channels[i];
            with_t.push(
                json!({"index": i, "component": ch.comp, "name": ch.name, "unit": ch.unit, "time": t, "data": y}),
            );
        }
        Ok(json!({"time": null, "series": with_t}))
    }
}
