//! Check sets of the evidence packs: checkers that evaluate model results against stated criteria where
//! OpenMultiPhysics has the physics (UL 9540A thermal-runaway propagation, IPC-2152 / IPC-2221 trace heating,
//! EN 14825 SCOP, IEEE 1547 ride-through), plus the `basic` set (tool identification, physics audit, reproducibility)
//! that applies to every model.
//!
//! A checker reads the results of the model's cases and the options of the run (`--set key=value`), and returns a
//! [`CheckReport`]: a verdict per criterion ("meets criterion" / "outside criterion", never a regulatory verdict),
//! the numbers it is based on, the assumptions made and attachments for the pack. A criterion that the model cannot
//! answer is reported as `info` or `n/a`, never as a verdict.
//!
//! Tables of standards are not built in, except where the table is public legal text (the EN 14825 / Regulation (EU)
//! No 813/2013 average-climate bins). The ride-through regions of IEEE 1547 are supplied by the user.
//!
//! Further check sets can be registered at run time with [`register_check_set`] (for example by an extension crate
//! that is linked into the executable); they are listed and run like the built-in sets.

use crate::model::Project;
use crate::run::CaseResult;
use serde::{Deserialize, Serialize};
use serde_json::Value as Json;
use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

/// Verdict of a criterion or of a whole check against the stated criterion (a design or benchmark criterion of the
/// run, not a regulatory verdict).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Status {
    /// The criterion is met.
    #[serde(alias = "pass")]
    Meets,
    /// The result is outside the criterion.
    #[serde(alias = "fail")]
    Outside,
    /// Informational: numbers or evidence without a limit.
    Info,
    /// The model has no data for this check.
    #[serde(rename = "n/a")]
    NotApplicable,
}

impl Status {
    pub fn label(self) -> &'static str {
        match self {
            Status::Meets => "meets criterion",
            Status::Outside => "outside criterion",
            Status::Info => "info",
            Status::NotApplicable => "n/a",
        }
    }
}

/// One criterion of a check.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Item {
    pub name: String,
    pub status: Status,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub unit: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub limit: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub note: String,
}

/// One criterion row of a check report.
pub fn item(
    name: impl Into<String>,
    status: Status,
    value: Option<f64>,
    unit: &str,
    limit: impl Into<String>,
    note: impl Into<String>,
) -> Item {
    Item { name: name.into(), status, value, unit: unit.into(), limit: limit.into(), note: note.into() }
}

/// Result of one check set.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CheckReport {
    pub id: String,
    pub title: String,
    pub standard: String,
    pub status: Status,
    pub summary: String,
    pub items: Vec<Item>,
    pub assumptions: Vec<String>,
    /// Files the check produced for the pack (not serialized into the report; written under `checks/<id>/`).
    #[serde(skip)]
    pub attachments: Vec<(String, Vec<u8>)>,
}

impl CheckReport {
    pub fn new(id: &str, title: &str, standard: &str) -> CheckReport {
        CheckReport {
            id: id.into(),
            title: title.into(),
            standard: standard.into(),
            status: Status::NotApplicable,
            summary: String::new(),
            items: vec![],
            assumptions: vec![],
            attachments: vec![],
        }
    }

    /// Sets `status` from the items: any item outside its criterion makes the check outside, else any met criterion makes
    /// it met, else info if there is any item, else n/a.
    pub fn finish(mut self, summary: impl Into<String>) -> CheckReport {
        self.status = if self.items.iter().any(|i| i.status == Status::Outside) {
            Status::Outside
        } else if self.items.iter().any(|i| i.status == Status::Meets) {
            Status::Meets
        } else if self.items.iter().any(|i| i.status == Status::Info) {
            Status::Info
        } else {
            Status::NotApplicable
        };
        self.summary = summary.into();
        self
    }
}

/// `key=value` options of a run (`--set`, or an options JSON file with string / number / bool values).
#[derive(Clone, Debug, Default)]
pub struct CheckOpts(pub BTreeMap<String, String>);

impl CheckOpts {
    pub fn str(&self, k: &str) -> Option<&str> {
        self.0.get(k).map(|s| s.as_str()).filter(|s| !s.is_empty())
    }

    pub fn f64(&self, k: &str) -> Result<Option<f64>, String> {
        match self.str(k) {
            None => Ok(None),
            Some(s) => s.trim().parse().ok().map(Some).ok_or_else(|| format!("option {k}='{s}' is not a number")),
        }
    }

    pub fn f64_or(&self, k: &str, d: f64) -> Result<f64, String> {
        Ok(self.f64(k)?.unwrap_or(d))
    }

    pub fn flag(&self, k: &str) -> bool {
        matches!(self.str(k), Some("1" | "true" | "yes" | "on"))
    }

    pub fn from_json(v: &Json) -> Result<CheckOpts, String> {
        let o = v.as_object().ok_or("the options file must be a JSON object")?;
        Ok(CheckOpts(
            o.iter()
                .map(|(k, v)| (k.clone(), v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string())))
                .collect(),
        ))
    }
}

/// What a checker works on.
pub struct CheckInput<'a> {
    pub project: &'a Project,
    pub results: &'a [CaseResult],
    pub opts: &'a CheckOpts,
    /// Runs the model again (for the reproducibility evidence); `None` when the results came from a file.
    pub rerun: Option<&'a (dyn Fn() -> Vec<CaseResult> + Sync)>,
    /// Extra files supplied by the user (test logs, reports) with their SHA-256.
    pub evidence: &'a [(String, String)],
}

/// (id, standard, title) of the built-in check sets. [`check_sets`] also lists the registered ones.
pub const CHECKS: &[(&str, &str, &str)] = &[
    ("basic", "OpenMultiPhysics", "Tool identification, physics audit and reproducibility of the run"),
    ("ul9540a", "UL 9540A (ANSI/CAN/UL 9540A)", "Thermal runaway propagation (cell to cell)"),
    ("ipc2152", "IPC-2152 / IPC-2221", "PCB trace current and temperature rise"),
    ("en14825", "EN 14825", "Seasonal coefficient of performance (SCOP) of heat pumps"),
    ("ieee1547", "IEEE Std 1547-2018", "Voltage and frequency ride-through"),
];

/// Check set used when a caller does not name one (the requirements spec's `verification.check_set`): the `basic` set,
/// which needs no options and applies to every model.
pub const DEFAULT_CHECK_SET: &str = "basic";

/// A checker: reads the results and options of a run and reports on one standard's criteria.
pub type CheckFn = fn(&CheckInput) -> Result<CheckReport, String>;

struct Registered {
    id: String,
    standard: String,
    title: String,
    run: CheckFn,
}

fn registry() -> &'static Mutex<Vec<Registered>> {
    static R: OnceLock<Mutex<Vec<Registered>>> = OnceLock::new();
    R.get_or_init(|| Mutex::new(Vec::new()))
}

/// Registers an additional check set for this process, so that `omp-cli attest list`, `attest run --check <id>`, the
/// `all` set and the MCP tool `attest_model` find it. Extension crates call this once at start-up. Registering an
/// `id` again replaces the earlier registration; the id of a built-in set is refused.
pub fn register_check_set(id: &str, standard: &str, title: &str, run: CheckFn) -> Result<(), String> {
    if id.is_empty() || id == "all" || id.contains([',', ' ']) {
        return Err(format!("'{id}' is not a valid check set id"));
    }
    if CHECKS.iter().any(|c| c.0 == id) {
        return Err(format!("'{id}' is a built-in check set"));
    }
    let mut r = registry().lock().unwrap_or_else(|e| e.into_inner());
    r.retain(|c| c.id != id);
    r.push(Registered { id: id.into(), standard: standard.into(), title: title.into(), run });
    Ok(())
}

/// (id, standard, title) of every check set: the built-in ones, then the registered ones.
pub fn check_sets() -> Vec<(String, String, String)> {
    let mut v: Vec<(String, String, String)> =
        CHECKS.iter().map(|c| (c.0.to_string(), c.1.to_string(), c.2.to_string())).collect();
    let r = registry().lock().unwrap_or_else(|e| e.into_inner());
    v.extend(r.iter().map(|c| (c.id.clone(), c.standard.clone(), c.title.clone())));
    v
}

/// Runs the check set `id`.
pub fn run_check(id: &str, inp: &CheckInput) -> Result<CheckReport, String> {
    match id {
        "basic" => basic(inp),
        "ul9540a" => ul9540a(inp),
        "ipc2152" => ipc2152(inp),
        "en14825" => en14825(inp),
        "ieee1547" => ieee1547(inp),
        other => {
            let run =
                registry().lock().unwrap_or_else(|e| e.into_inner()).iter().find(|c| c.id == other).map(|c| c.run);
            match run {
                Some(f) => f(inp),
                None => Err(format!(
                    "unknown check set '{other}' (known: {})",
                    check_sets().iter().map(|c| c.0.as_str()).collect::<Vec<_>>().join(", ")
                )),
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------- helpers

/// The cases of the results that the option `case` selects (all by default).
pub fn cases<'a>(inp: &'a CheckInput) -> Result<Vec<&'a CaseResult>, String> {
    let want = inp.opts.f64("case")?.map(|c| c as usize);
    let v: Vec<&CaseResult> = inp.results.iter().filter(|r| want.is_none_or(|c| r.case == c)).collect();
    if v.is_empty() {
        return Err("no results: run the model (omit --no-run) or give a results file".into());
    }
    Ok(v)
}

/// The samples of the channel `spec` ('Component|name') of a case.
pub fn channel<'a>(r: &'a CaseResult, spec: &str) -> Result<&'a [f64], String> {
    crate::cloud::summary::find_channel(r, spec)
        .and_then(|i| r.data.get(i))
        .map(|d| d.as_slice())
        .ok_or_else(|| format!("case '{}' has no channel '{spec}' (use 'Component|name')", r.case_name))
}

fn finite_max(d: &[f64]) -> f64 {
    d.iter().copied().filter(|v| v.is_finite()).fold(f64::NEG_INFINITY, f64::max)
}

fn finite_min(d: &[f64]) -> f64 {
    d.iter().copied().filter(|v| v.is_finite()).fold(f64::INFINITY, f64::min)
}

/// Value of channel samples at the end of the run (mean of the last 5 % of the samples, a steady value).
fn tail_mean(d: &[f64]) -> f64 {
    let n = d.len();
    if n == 0 {
        return f64::NAN;
    }
    let k = (n / 20).max(1);
    let t = &d[n - k..];
    t.iter().sum::<f64>() / t.len() as f64
}

fn to_celsius(v: f64, unit: &str) -> f64 {
    match unit {
        "K" => v - 273.15,
        _ => v,
    }
}

/// First time at which `x` reaches `level` (linear interpolation), if ever.
fn first_crossing(t: &[f64], x: &[f64], level: f64) -> Option<f64> {
    for i in 1..t.len().min(x.len()) {
        if x[i - 1].is_finite() && x[i].is_finite() && x[i - 1] < level && x[i] >= level {
            let f = (level - x[i - 1]) / (x[i] - x[i - 1]);
            return Some(t[i - 1] + f * (t[i] - t[i - 1]));
        }
    }
    if x.first().is_some_and(|v| *v >= level) { t.first().copied() } else { None }
}

fn max_rate(t: &[f64], x: &[f64]) -> f64 {
    let mut m = 0.0f64;
    for i in 1..t.len().min(x.len()) {
        let dt = t[i] - t[i - 1];
        if dt > 0.0 && x[i].is_finite() && x[i - 1].is_finite() {
            m = m.max((x[i] - x[i - 1]) / dt);
        }
    }
    m
}

fn lin_interp(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    // xs ascending; clamped at the ends
    if xs.is_empty() {
        return f64::NAN;
    }
    if x <= xs[0] {
        return ys[0];
    }
    if x >= xs[xs.len() - 1] {
        return ys[xs.len() - 1];
    }
    let k = xs.partition_point(|v| *v <= x);
    let (x0, x1, y0, y1) = (xs[k - 1], xs[k], ys[k - 1], ys[k]);
    y0 + (y1 - y0) * (x - x0) / (x1 - x0)
}

// ---------------------------------------------------------------------------------------------- UL 9540A

/// Thermal runaway propagation (UL 9540A cell / module level), from the temperature channels of the cells.
///
/// A cell is in thermal runaway when its temperature reaches `tr_temp_c` (default 200 °C) with a peak self-heating
/// rate of at least `tr_rate_k_s` (default 10 K/s); the time it first reaches `tr_temp_c` is its runaway time. The
/// initiating cell is `initiator` (a substring of the component name) or the first cell in runaway. Propagation is
/// every other cell in runaway. UL 9540A is a test method and sets no limit by itself (NFPA 855 and the
/// authority having jurisdiction do); the criterion checked here is the usual design goal "no propagation beyond the
/// initiating cell".
fn ul9540a(inp: &CheckInput) -> Result<CheckReport, String> {
    let mut rep = CheckReport::new("ul9540a", "Thermal runaway propagation", "UL 9540A");
    let tr_t = inp.opts.f64_or("tr_temp_c", 200.0)?;
    let tr_rate = inp.opts.f64_or("tr_rate_k_s", 10.0)?;
    let pattern = inp.opts.str("cell_pattern").unwrap_or("").to_lowercase();
    let initiator = inp.opts.str("initiator").map(|s| s.to_lowercase());
    let encl = inp.opts.str("enclosure_pattern").map(|s| s.to_lowercase());
    let encl_lim = inp.opts.f64("enclosure_limit_c")?;
    let neighbour_lim = inp.opts.f64("neighbour_limit_c")?;
    let mut any_tr = false;
    for r in cases(inp)? {
        let tag = format!("case {} '{}'", r.case, r.case_name);
        let temps: Vec<(usize, &crate::run::ChannelMeta)> = r
            .channels
            .iter()
            .enumerate()
            .filter(|(i, c)| {
                c.name.to_lowercase().contains("temperature")
                    && matches!(c.unit.as_str(), "K" | "°C" | "degC" | "C")
                    && r.data.get(*i).is_some_and(|d| !d.is_empty())
                    && c.comp.to_lowercase().contains(&pattern)
            })
            .map(|(i, c)| (i, c))
            .collect();
        let cells: Vec<_> = temps
            .iter()
            .filter(|(_, c)| encl.as_ref().is_none_or(|e| !c.comp.to_lowercase().contains(e.as_str())))
            .collect();
        if cells.is_empty() {
            rep.items.push(item(
                format!("{tag}: cell temperature channels"),
                Status::NotApplicable,
                None,
                "",
                "",
                "no 'temperature' channel matches cell_pattern: the model has no thermal cells to evaluate",
            ));
            continue;
        }
        // (comp, peak °C, t_tr, in runaway)
        let mut rows: Vec<(String, f64, Option<f64>, bool)> = vec![];
        for (i, c) in cells.iter().map(|x| **x) {
            let d = &r.data[i];
            let dc: Vec<f64> = d.iter().map(|v| to_celsius(*v, &c.unit)).collect();
            let peak = finite_max(&dc);
            let rate = max_rate(&r.time, &dc);
            let t_cross = first_crossing(&r.time, &dc, tr_t);
            let tr = peak >= tr_t && rate >= tr_rate;
            rows.push((c.comp.clone(), peak, if tr { t_cross } else { None }, tr));
            rep.items.push(item(
                format!("{tag}: {} peak temperature", c.comp),
                Status::Info,
                Some(peak),
                "°C",
                format!("runaway if >= {tr_t} °C and >= {tr_rate} K/s"),
                format!("peak self-heating {rate:.3} K/s{}", if tr { ", in thermal runaway" } else { "" }),
            ));
        }
        let in_tr: Vec<&(String, f64, Option<f64>, bool)> = rows.iter().filter(|x| x.3).collect();
        if in_tr.is_empty() {
            rep.items.push(item(
                format!("{tag}: thermal runaway initiated"),
                Status::Info,
                None,
                "",
                "",
                "no cell reached runaway: the initiating event of the test did not trigger",
            ));
        } else {
            any_tr = true;
            let init = match &initiator {
                Some(s) => rows.iter().find(|x| x.0.to_lowercase().contains(s.as_str())).map(|x| x.0.clone()),
                None => in_tr
                    .iter()
                    .min_by(|a, b| a.2.unwrap_or(f64::INFINITY).total_cmp(&b.2.unwrap_or(f64::INFINITY)))
                    .map(|x| x.0.clone()),
            };
            let init = init.ok_or("the initiator matches no cell")?;
            let t0 = rows.iter().find(|x| x.0 == init).and_then(|x| x.2);
            let prop: Vec<&&(String, f64, Option<f64>, bool)> = in_tr.iter().filter(|x| x.0 != init).collect();
            let delays: Vec<String> = prop
                .iter()
                .map(|x| format!("{} (+{:.1} s)", x.0, x.2.zip(t0).map(|(a, b)| a - b).unwrap_or(f64::NAN)))
                .collect();
            rep.items.push(item(
                format!("{tag}: cells propagating beyond the initiating cell '{init}'"),
                if prop.is_empty() { Status::Meets } else { Status::Outside },
                Some(prop.len() as f64),
                "cells",
                "0",
                if prop.is_empty() {
                    "the runaway stayed in the initiating cell".to_string()
                } else {
                    format!("propagated to: {}", delays.join(", "))
                },
            ));
            if let Some(lim) = neighbour_lim {
                let worst = rows.iter().filter(|x| x.0 != init).map(|x| x.1).fold(f64::NEG_INFINITY, f64::max);
                rep.items.push(item(
                    format!("{tag}: hottest non-initiating cell"),
                    if worst <= lim { Status::Meets } else { Status::Outside },
                    Some(worst),
                    "°C",
                    format!("<= {lim} °C"),
                    "",
                ));
            }
        }
        if let (Some(p), Some(lim)) = (&encl, encl_lim) {
            let hot = temps
                .iter()
                .filter(|(_, c)| c.comp.to_lowercase().contains(p.as_str()))
                .map(|(i, c)| finite_max(&r.data[*i].iter().map(|v| to_celsius(*v, &c.unit)).collect::<Vec<_>>()))
                .fold(f64::NEG_INFINITY, f64::max);
            rep.items.push(item(
                format!("{tag}: enclosure surface temperature"),
                if hot.is_finite() && hot <= lim {
                    Status::Meets
                } else if hot.is_finite() {
                    Status::Outside
                } else {
                    Status::NotApplicable
                },
                hot.is_finite().then_some(hot),
                "°C",
                format!("<= {lim} °C"),
                "",
            ));
        }
    }
    rep.items.push(item(
        "gas venting, flaming and explosion hazard",
        Status::Info,
        None,
        "",
        "",
        "not modelled: attach the unit-level test report (gas composition, LFL, flame ejection) as evidence",
    ));
    rep.assumptions = vec![
        format!("thermal runaway: T >= {tr_t} °C and peak dT/dt >= {tr_rate} K/s (options tr_temp_c, tr_rate_k_s); runaway time = first crossing of {tr_t} °C"),
        "UL 9540A defines a test method, not limits: 'no propagation beyond the initiating cell' is the design criterion evaluated here".into(),
        "cells are the components with a 'temperature' channel (option cell_pattern filters by component name)".into(),
        "the simulation does not replace the physical test: cell abuse, venting and flame behaviour need test evidence".into(),
    ];
    let msg = if any_tr {
        "thermal runaway propagation evaluated from the cell temperatures"
    } else {
        "no cell went into thermal runaway in the results"
    };
    Ok(rep.finish(msg))
}

// ---------------------------------------------------------------------------------------------- IPC-2152

/// Conductor ampacity [A] from the IPC-2221 curve fit I = k * dT^0.44 * A^0.725 (A in mil^2, dT in K;
/// k = 0.048 external, 0.024 internal layers). IPC-2152 replaces the IPC-2221 charts by measured data and
/// adds modifiers (board thickness, copper planes, air); the fit is the conservative standalone-trace estimate.
pub fn ipc_ampacity(width_mm: f64, thickness_um: f64, external: bool, d_t: f64) -> f64 {
    let area_mil2 = (width_mm / 0.0254) * (thickness_um / 25.4);
    let k = if external { 0.048 } else { 0.024 };
    k * d_t.powf(0.44) * area_mil2.powf(0.725)
}

/// Temperature rise [K] of a trace carrying `i` amperes (inverse of [`ipc_ampacity`]).
pub fn ipc_rise(width_mm: f64, thickness_um: f64, external: bool, i: f64) -> f64 {
    let area_mil2 = (width_mm / 0.0254) * (thickness_um / 25.4);
    let k = if external { 0.048 } else { 0.024 };
    (i.abs() / (k * area_mil2.powf(0.725))).powf(1.0 / 0.44)
}

/// Trace current and temperature rise. Options: `width_mm` (required), `copper_oz` (1, = 34.8 µm) or `thickness_um`,
/// `layer` (`external` | `internal`), `dt_max_k` (10), and from the results `current_channel` ('Comp|name', amperes)
/// and `temp_channel` ('Comp|name', K or °C) with `ambient_c` (25), or `current_a` as a fixed value.
fn ipc2152(inp: &CheckInput) -> Result<CheckReport, String> {
    let mut rep = CheckReport::new("ipc2152", "PCB trace current and temperature rise", "IPC-2152 / IPC-2221");
    let w = inp.opts.f64("width_mm")?.ok_or("ipc2152 needs width_mm (trace width in mm), e.g. --set width_mm=0.5")?;
    let t_um = match inp.opts.f64("thickness_um")? {
        Some(t) => t,
        None => inp.opts.f64_or("copper_oz", 1.0)? * 34.8,
    };
    let external = inp.opts.str("layer").is_none_or(|l| l.eq_ignore_ascii_case("external"));
    let dt_max = inp.opts.f64_or("dt_max_k", 10.0)?;
    let amb = inp.opts.f64_or("ambient_c", 25.0)?;
    let i_allow = ipc_ampacity(w, t_um, external, dt_max);
    rep.items.push(item(
        "allowed current at the temperature-rise limit",
        Status::Info,
        Some(i_allow),
        "A",
        format!("dT = {dt_max} K, {w} mm x {t_um:.1} µm, {}", if external { "external" } else { "internal" }),
        "IPC-2221 fit; IPC-2152 charts give higher currents for traces with planes or thick boards",
    ));
    // (label, peak current, peak rise) per case
    let mut any = false;
    if inp.opts.str("current_channel").is_some()
        || inp.opts.str("current_a").is_some()
        || inp.opts.str("temp_channel").is_some()
    {
        for r in cases(inp)? {
            let tag = format!("case {} '{}'", r.case, r.case_name);
            let i_pk = match (inp.opts.str("current_channel"), inp.opts.f64("current_a")?) {
                (Some(c), _) => {
                    let d = channel(r, c)?;
                    Some(finite_max(&d.iter().map(|v| v.abs()).collect::<Vec<_>>()))
                }
                (None, Some(a)) => Some(a.abs()),
                _ => None,
            };
            if let Some(i) = i_pk {
                any = true;
                let rise = ipc_rise(w, t_um, external, i);
                rep.items.push(item(
                    format!("{tag}: predicted rise at the peak current {i:.3} A"),
                    if rise <= dt_max { Status::Meets } else { Status::Outside },
                    Some(rise),
                    "K",
                    format!("<= {dt_max} K"),
                    "from the IPC-2221 fit",
                ));
            }
            if let Some(tc) = inp.opts.str("temp_channel") {
                any = true;
                let idx = crate::cloud::summary::find_channel(r, tc).ok_or_else(|| format!("no channel '{tc}'"))?;
                let unit = r.channels[idx].unit.clone();
                let peak = to_celsius(finite_max(&r.data[idx]), &unit);
                let rise = peak - amb;
                rep.items.push(item(
                    format!("{tag}: simulated temperature rise ('{tc}')"),
                    if rise <= dt_max { Status::Meets } else { Status::Outside },
                    Some(rise),
                    "K",
                    format!("<= {dt_max} K above {amb} °C ambient"),
                    "",
                ));
            }
        }
    }
    rep.assumptions = vec![
        "ampacity from I = k·dT^0.44·A^0.725 (IPC-2221 curve fit; k = 0.048 external, 0.024 internal; A in mil²); IPC-2152 modifiers (planes, board thickness, still air) are not applied, so the result is conservative for most boards".into(),
        "the current is the peak of the current channel (or the fixed current_a); the thermal limit is the allowed rise dt_max_k above ambient".into(),
        "copper thickness: 1 oz = 34.8 µm".into(),
    ];
    let msg = if any {
        "trace heating evaluated against the temperature-rise limit"
    } else {
        "ampacity table only: give current_channel / current_a / temp_channel to evaluate a model"
    };
    Ok(rep.finish(msg))
}

// ---------------------------------------------------------------------------------------------- EN 14825

/// Heating bins of the European reference heating season under average climate conditions (outdoor temperature °C,
/// hours per season), total 4910 h: Commission Regulation (EU) No 813/2013, Annex III, Table 5 (bins 21 to 46; the bins
/// below -10 °C have no hours). Public EU legal text. Other climates and bin sets: `bins_file`.
pub const BINS_AVERAGE: [(f64, f64); 26] = [
    (-10.0, 1.0),
    (-9.0, 25.0),
    (-8.0, 23.0),
    (-7.0, 24.0),
    (-6.0, 27.0),
    (-5.0, 68.0),
    (-4.0, 91.0),
    (-3.0, 89.0),
    (-2.0, 165.0),
    (-1.0, 173.0),
    (0.0, 240.0),
    (1.0, 280.0),
    (2.0, 320.0),
    (3.0, 357.0),
    (4.0, 356.0),
    (5.0, 303.0),
    (6.0, 330.0),
    (7.0, 326.0),
    (8.0, 348.0),
    (9.0, 335.0),
    (10.0, 315.0),
    (11.0, 215.0),
    (12.0, 169.0),
    (13.0, 151.0),
    (14.0, 105.0),
    (15.0, 74.0),
];

/// Result of the bin method.
#[derive(Clone, Debug, Serialize)]
pub struct ScopResult {
    pub scop_on: f64,
    pub q_h_kwh: f64,
    pub q_e_kwh: f64,
    /// (Tj, hours, load kW, capacity kW, COP at part load, backup kW)
    pub bins: Vec<(f64, f64, f64, f64, f64, f64)>,
}

/// SCOP_on by the bin method (as in EN 14825 and Regulation (EU) No 813/2013): `load(Tj) = pdesignh * (Tj - 16) / (tdesignh - 16)`; the heat pump delivers
/// `min(load, capacity(Tj))` at `COP(Tj) * (1 - cd * (1 - CR))` with `CR = delivered / capacity`, an electric backup
/// heater (COP 1) covers the rest. `samples` are (Tj, capacity kW, COP) of the machine at full load, ascending in Tj;
/// `cd` = degradation coefficient (0 = none).
pub fn scop_on(bins: &[(f64, f64)], pdesignh: f64, tdesignh: f64, samples: &[(f64, f64, f64)], cd: f64) -> ScopResult {
    let xs: Vec<f64> = samples.iter().map(|s| s.0).collect();
    let caps: Vec<f64> = samples.iter().map(|s| s.1).collect();
    let cops: Vec<f64> = samples.iter().map(|s| s.2).collect();
    let (mut qh, mut qe) = (0.0, 0.0);
    let mut out = vec![];
    for &(tj, h) in bins {
        let load = (pdesignh * (tj - 16.0) / (tdesignh - 16.0)).max(0.0);
        let cap = if caps.iter().any(|c| c.is_finite()) { lin_interp(&xs, &caps, tj) } else { f64::INFINITY };
        let cop = lin_interp(&xs, &cops, tj);
        let delivered = load.min(cap);
        let backup = load - delivered;
        let cr = if cap.is_finite() && cap > 0.0 { delivered / cap } else { 1.0 };
        let cop_pl = (cop * (1.0 - cd * (1.0 - cr))).max(1e-9);
        qh += h * load;
        qe += h * (delivered / cop_pl + backup);
        out.push((tj, h, load, if cap.is_finite() { cap } else { f64::NAN }, cop_pl, backup));
    }
    ScopResult { scop_on: if qe > 0.0 { qh / qe } else { f64::NAN }, q_h_kwh: qh, q_e_kwh: qe, bins: out }
}

/// SCOP of a heat pump from a case sweep over the outdoor temperature. Options: `pdesignh_kw` (required),
/// `t_out_param` (case parameter holding the outdoor temperature; unit K or °C from the parameter's unit),
/// `cop_channel` ('Comp|name', COP at the end of each case), `capacity_channel` (optional, W), `tdesignh_c` (-10),
/// `cd` (0; 0.9 for fixed-speed machines), `min_scop` (verdict limit), `bins_file` (JSON `[[Tj, hours], ...]`) and
/// optional standby terms `p_off_w`, `h_off`, `p_sb_w`, `h_sb`, `p_to_w`, `h_to`, `p_ck_w`, `h_ck` for the full SCOP.
fn en14825(inp: &CheckInput) -> Result<CheckReport, String> {
    let mut rep = CheckReport::new("en14825", "Seasonal coefficient of performance", "EN 14825");
    let pdh = inp.opts.f64("pdesignh_kw")?.ok_or("en14825 needs pdesignh_kw (design heating load in kW)")?;
    let tdh = inp.opts.f64_or("tdesignh_c", -10.0)?;
    let cd = inp.opts.f64_or("cd", 0.0)?;
    let pname = inp
        .opts
        .str("t_out_param")
        .ok_or("en14825 needs t_out_param (the case parameter with the outdoor temperature)")?;
    let cop_ch = inp.opts.str("cop_channel").ok_or("en14825 needs cop_channel ('Component|name' of the COP result)")?;
    let bins: Vec<(f64, f64)> = match inp.opts.str("bins_file") {
        Some(f) => {
            let v: Vec<Vec<f64>> = serde_json::from_str(&std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?)
                .map_err(|e| format!("{f}: {e}"))?;
            v.iter().filter(|b| b.len() == 2).map(|b| (b[0], b[1])).collect()
        }
        None => BINS_AVERAGE.to_vec(),
    };
    let unit = inp
        .project
        .cases
        .params
        .iter()
        .find(|p| p.name == pname)
        .map(|p| p.unit.clone())
        .ok_or_else(|| format!("the model has no case parameter '{pname}'"))?;
    let kelvin = unit.trim() == "K";
    let mut samples: Vec<(f64, f64, f64)> = vec![];
    for r in inp.results.iter().filter(|r| r.error.is_none()) {
        let Some(tv) = inp.project.cases.value(pname, r.case) else { continue };
        let tj = if kelvin { tv - 273.15 } else { tv };
        let cop = tail_mean(channel(r, cop_ch)?);
        let cap = match inp.opts.str("capacity_channel") {
            Some(c) => tail_mean(channel(r, c)?) / 1000.0,
            None => f64::NAN,
        };
        if cop.is_finite() && cop > 0.0 {
            samples.push((tj, cap, cop));
        }
    }
    samples.sort_by(|a, b| a.0.total_cmp(&b.0));
    if samples.len() < 2 {
        return Err(format!(
            "en14825 needs at least two cases with a COP (found {}): sweep the outdoor temperature with the case parameter '{pname}'",
            samples.len()
        ));
    }
    let r = scop_on(&bins, pdh, tdh, &samples, cd);
    let t_lo = samples[0].0;
    let t_hi = samples[samples.len() - 1].0;
    rep.items.push(item(
        "SCOP_on (net, active mode)",
        match inp.opts.f64("min_scop")? {
            Some(m) if r.scop_on >= m => Status::Meets,
            Some(_) => Status::Outside,
            None => Status::Info,
        },
        Some(r.scop_on),
        "-",
        inp.opts.f64("min_scop")?.map(|m| format!(">= {m}")).unwrap_or_default(),
        format!("heat {:.0} kWh, electricity {:.0} kWh", r.q_h_kwh, r.q_e_kwh),
    ));
    // full SCOP with the other modes
    let aux =
        |p: &str, h: &str| -> Result<f64, String> { Ok(inp.opts.f64_or(p, 0.0)? * inp.opts.f64_or(h, 0.0)? / 1000.0) };
    let e_aux = aux("p_off_w", "h_off")? + aux("p_sb_w", "h_sb")? + aux("p_to_w", "h_to")? + aux("p_ck_w", "h_ck")?;
    if e_aux > 0.0 {
        let scop = r.q_h_kwh / (r.q_e_kwh + e_aux);
        rep.items.push(item(
            "SCOP (with off, standby, thermostat-off and crankcase heater energy)",
            match inp.opts.f64("min_scop")? {
                Some(m) if scop >= m => Status::Meets,
                Some(_) => Status::Outside,
                None => Status::Info,
            },
            Some(scop),
            "-",
            "",
            format!("auxiliary {e_aux:.1} kWh"),
        ));
    }
    rep.items.push(item(
        "outdoor temperature range of the sweep",
        if t_lo <= bins[0].0 + 0.5 && t_hi >= bins[bins.len() - 1].0 - 0.5 { Status::Info } else { Status::Info },
        Some(t_hi - t_lo),
        "K",
        format!("{t_lo:.1} to {t_hi:.1} °C"),
        if t_lo > bins[0].0 || t_hi < bins[bins.len() - 1].0 {
            "the bins outside the swept range use the nearest simulated point (constant extrapolation)"
        } else {
            "covers all bins"
        },
    ));
    let mut csv = String::from("Tj_C,hours,load_kW,capacity_kW,COP_part_load,backup_kW\n");
    for b in &r.bins {
        csv.push_str(&format!("{},{},{:.4},{:.4},{:.4},{:.4}\n", b.0, b.1, b.2, b.3, b.4, b.5));
    }
    rep.attachments.push(("scop_bins.csv".into(), csv.into_bytes()));
    rep.assumptions = vec![
        "average-climate bins 4910 h (Tj -10..+15 °C) from Commission Regulation (EU) No 813/2013, Annex III, Table 5, unless bins_file is given; load = Pdesignh·(Tj-16)/(Tdesignh-16), the linear part-load model between 16 °C and Tdesignh; use bins_file for the colder / warmer climates or other bins".into(),
        "COP and capacity at a bin are linear interpolations of the full-load results of the swept cases (clamped outside the sweep)".into(),
        format!("part-load COP = COP·(1 - Cd·(1 - CR)) with Cd = {cd}; an electric backup heater (COP 1) covers load above the capacity"),
        "SCOP_on excludes off / standby / thermostat-off / crankcase-heater energy unless their powers and hours are given; declared values of a heat pump are measured at fixed outdoor / indoor test conditions: confirm the sweep uses them".into(),
    ];
    Ok(rep.finish(format!("SCOP_on = {:.2} over {} outdoor temperature points", r.scop_on, samples.len())))
}

// ---------------------------------------------------------------------------------------------- IEEE 1547

/// Ride-through requirement of a region.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RtMode {
    /// continuous operation
    Continuous,
    /// must stay connected and keep injecting
    Mandatory,
    /// output may cease but the unit must stay connected and restore
    Momentary,
    /// may trip (after the stated time)
    Trip,
}

/// A region of the voltage (p.u.) or frequency deviation (Hz) axis: `lo < x <= hi` rides through for `t_s` seconds
/// of cumulative time.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct RtRegion {
    pub lo: f64,
    pub hi: f64,
    /// cumulative ride-through time in seconds (omitted: unlimited)
    #[serde(default = "inf_t")]
    pub t_s: f64,
    pub mode: RtMode,
}

fn inf_t() -> f64 {
    f64::INFINITY
}

/// Evaluates a signal against ride-through `regions`: returns (violations, seconds spent outside the continuous
/// region, cumulative seconds per region). `ceased[i]` tells that the unit has stopped injecting at sample `i`.
pub fn ride_through(
    t: &[f64],
    x: &[f64],
    ceased: &[bool],
    regions: &[RtRegion],
    restore_s: f64,
) -> (Vec<String>, f64, Vec<f64>) {
    let mut acc = vec![0.0; regions.len()];
    let mut viol: Vec<String> = vec![];
    let mut flagged = vec![false; regions.len()];
    let mut outside = 0.0;
    let mut cease_run = 0.0;
    let mut disturbed = false;
    let region_of = |v: f64| regions.iter().position(|g| v > g.lo && v <= g.hi);
    for i in 1..t.len().min(x.len()).min(ceased.len()) {
        let dt = (t[i] - t[i - 1]).max(0.0);
        let Some(k) = region_of(x[i]) else { continue };
        acc[k] += dt;
        let g = regions[k];
        if g.mode != RtMode::Continuous {
            outside += dt;
            disturbed = true;
        }
        if ceased[i] {
            let must = matches!(g.mode, RtMode::Mandatory) && acc[k] <= g.t_s;
            if must && !flagged[k] {
                flagged[k] = true;
                viol.push(format!("ceased to energize at t = {:.3} s with the signal at {:.4} in the {:?} region ({} .. {}] that must ride through {} s", t[i], x[i], g.mode, g.lo, g.hi, g.t_s));
            }
            if g.mode == RtMode::Continuous && disturbed {
                cease_run += dt;
                if cease_run > restore_s && !viol.iter().any(|v| v.starts_with("did not restore")) {
                    viol.push(format!("did not restore output within {restore_s} s after the signal returned to the continuous region (t = {:.3} s)", t[i]));
                }
            }
        } else {
            cease_run = 0.0;
        }
    }
    (viol, outside, acc)
}

/// Voltage and frequency ride-through. Options: `voltage_channel` ('Comp|name'; p.u., or volts with `v_base`),
/// `frequency_channel` (Hz, with `f_nom_hz` = 60), and one of `power_channel` / `current_channel` (cease when the
/// magnitude falls below `trip_frac` (0.1) of its pre-event value) or `connected_channel` (< 0.5 = disconnected);
/// `restore_s` (1.0), and `envelope` (required): a JSON file `{"voltage": [...], "frequency": [...]}` with the
/// ride-through regions of the grid code or interconnection category the user designs for. Each region is
/// `{"lo": .., "hi": .., "t_s": .., "mode": "continuous" | "mandatory" | "momentary" | "trip"}` (see [`RtRegion`]; voltage in
/// p.u., frequency as deviation from nominal in Hz; `t_s` omitted = unlimited). No table of the standard is built in.
fn ieee1547(inp: &CheckInput) -> Result<CheckReport, String> {
    let mut rep = CheckReport::new("ieee1547", "Voltage and frequency ride-through", "IEEE Std 1547-2018");
    let f = inp.opts.str("envelope").ok_or("ieee1547 needs envelope=<file.json>: the ride-through regions are not built in, supply those of your grid code or interconnection category as {\"voltage\": [{\"lo\": .., \"hi\": .., \"t_s\": .., \"mode\": \"continuous|mandatory|momentary|trip\"}, ...], \"frequency\": [...]} (voltage in p.u., frequency as deviation from nominal in Hz)")?;
    let env: Json = serde_json::from_str(&std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?)
        .map_err(|e| format!("{f}: {e}"))?;
    let regions = |key: &str| -> Result<Vec<RtRegion>, String> {
        match env.get(key) {
            Some(a) => serde_json::from_value(a.clone()).map_err(|e| format!("envelope {key}: {e}")),
            None => Ok(vec![]),
        }
    };
    let (vr, fr) = (regions("voltage")?, regions("frequency")?);
    if inp.opts.str("voltage_channel").is_some() && vr.is_empty() {
        return Err(format!("{f} has no \"voltage\" regions for the voltage_channel"));
    }
    if inp.opts.str("frequency_channel").is_some() && fr.is_empty() {
        return Err(format!("{f} has no \"frequency\" regions for the frequency_channel"));
    }
    let trip_frac = inp.opts.f64_or("trip_frac", 0.1)?;
    let restore = inp.opts.f64_or("restore_s", 1.0)?;
    let f_nom = inp.opts.f64_or("f_nom_hz", 60.0)?;
    if inp.opts.str("voltage_channel").is_none() && inp.opts.str("frequency_channel").is_none() {
        return Err("ieee1547 needs voltage_channel and/or frequency_channel (and power_channel, current_channel or connected_channel)".into());
    }
    for res in cases(inp)? {
        let tag = format!("case {} '{}'", res.case, res.case_name);
        let ceased: Vec<bool> = if let Some(c) = inp.opts.str("connected_channel") {
            channel(res, c)?.iter().map(|v| *v < 0.5).collect()
        } else if let Some(c) = inp.opts.str("power_channel").or(inp.opts.str("current_channel")) {
            let d = channel(res, c)?;
            let n0 = (d.len() / 20).max(1);
            let pre = d[..n0].iter().map(|v| v.abs()).fold(0.0, f64::max);
            d.iter().map(|v| v.abs() < trip_frac * pre).collect()
        } else {
            return Err("ieee1547 needs power_channel, current_channel or connected_channel to see whether the unit keeps injecting".into());
        };
        let mut do_signal = |label: &str, x: Vec<f64>, regions: &[RtRegion], unit: &str| {
            let (viol, outside, acc) = ride_through(&res.time, &x, &ceased, regions, restore);
            let (mn, mx) = (finite_min(&x), finite_max(&x));
            rep.items.push(item(format!("{tag}: {label} range"), Status::Info, Some(mx - mn), unit, "", format!("{mn:.4} .. {mx:.4} {unit}; {outside:.3} s outside the continuous region; cumulative time per region: {}", regions.iter().zip(&acc).filter(|(_, a)| **a > 0.0).map(|(g, a)| format!("({}, {}]: {a:.3} s", g.lo, g.hi)).collect::<Vec<_>>().join(", "))));
            let st = if outside <= 0.0 {
                Status::Info
            } else if viol.is_empty() {
                Status::Meets
            } else {
                Status::Outside
            };
            let note = if outside <= 0.0 {
                "the signal never left the continuous region: the test does not exercise ride-through".to_string()
            } else if viol.is_empty() {
                "stayed connected and injecting wherever ride-through is required".to_string()
            } else {
                viol.join("; ")
            };
            rep.items.push(item(
                format!("{tag}: {label} ride-through"),
                st,
                Some(viol.len() as f64),
                "violations",
                "0",
                note,
            ));
        };
        if let Some(c) = inp.opts.str("voltage_channel") {
            let v = channel(res, c)?;
            let base = match inp.opts.f64("v_base")? {
                Some(b) => b,
                None => {
                    let n0 = (v.len() / 20).max(1);
                    v[..n0].iter().sum::<f64>() / n0 as f64
                }
            };
            let pu: Vec<f64> = if inp.opts.f64("v_base")?.is_some() || base.abs() > 5.0 {
                v.iter().map(|x| x / base).collect()
            } else {
                v.to_vec()
            };
            do_signal("voltage", pu, &vr, "p.u.");
        }
        if let Some(c) = inp.opts.str("frequency_channel") {
            let f = channel(res, c)?;
            do_signal("frequency", f.iter().map(|x| x - f_nom).collect(), &fr, "Hz");
        }
    }
    rep.assumptions = vec![
        format!("the ride-through regions are those of the envelope file ({f}), supplied by the user: voltage in p.u., frequency as the deviation from {f_nom} Hz; the regions are not checked against any standard's text").into(),
        "'cumulative time' of a region is the total time the signal spent in it; a unit that ceases to inject while a mandatory-operation region is within its time is outside the criterion".into(),
        "momentary cessation is allowed in its regions provided output is restored within restore_s of the signal returning to the continuous region".into(),
        "cessation: |power or current| below trip_frac of its pre-event value (first 5 % of the samples), or the connected channel < 0.5".into(),
    ];
    Ok(rep.finish(
        "ride-through of the voltage / frequency waveform of the results evaluated against the supplied regions",
    ))
}

// ---------------------------------------------------------------------------------------------- basic

/// Evidence that applies to any model: the identification of the tool (version, platform, SHA-256 of the executable),
/// the physics audit of every case ([`crate::audit`]: conservation, bounds, numerical integrity), a repeat run of the
/// model to show determinism (option `repro_tol`, default 1e-9, relative to the channel's peak magnitude) and the SHA-256
/// of the evidence files the user attached. There is no external standard behind it: it documents what was run.
fn basic(inp: &CheckInput) -> Result<CheckReport, String> {
    let mut rep = CheckReport::new(
        "basic",
        "Tool identification, physics audit and reproducibility of the run",
        "OpenMultiPhysics",
    );
    // identification
    let versions = crate::versions::lines().join("\n");
    let exe = std::env::current_exe().ok();
    let exe_hash = exe.as_ref().and_then(|p| crate::hash::sha256_file(p).ok());
    rep.items.push(item(
        "tool identification",
        Status::Info,
        None,
        "",
        "",
        format!(
            "OpenMultiPhysics {} on {}-{}; executable SHA-256 {}",
            crate::VERSION,
            std::env::consts::OS,
            std::env::consts::ARCH,
            exe_hash.clone().unwrap_or_else(|| "n/a".into())
        ),
    ));
    rep.attachments.push((
        "tool_identification.txt".into(),
        format!(
            "{versions}\nos: {}\narch: {}\nexecutable: {}\nexecutable sha256: {}\n",
            std::env::consts::OS,
            std::env::consts::ARCH,
            exe.map(|p| p.display().to_string()).unwrap_or_default(),
            exe_hash.unwrap_or_default()
        )
        .into_bytes(),
    ));
    // physics audit
    for r in inp.results {
        match &r.audit {
            Some(a) => rep.items.push(item(
                format!("case {} '{}': physics audit (conservation, bounds, integrity)", r.case, r.case_name),
                match a.status.label() {
                    "PASS" => Status::Meets,
                    "WARN" => Status::Info,
                    _ => Status::Outside,
                },
                None,
                "",
                "",
                a.summary.clone(),
            )),
            None => rep.items.push(item(
                format!("case {} '{}': physics audit", r.case, r.case_name),
                if r.error.is_some() { Status::Outside } else { Status::Info },
                None,
                "",
                "",
                r.error.clone().unwrap_or_else(|| "no audit in the results".into()),
            )),
        }
    }
    // reproducibility
    if let Some(rerun) = inp.rerun {
        let again = rerun();
        let mut worst = 0.0f64;
        let mut same_shape = again.len() == inp.results.len();
        for (a, b) in inp.results.iter().zip(&again) {
            same_shape &= a.channels.len() == b.channels.len() && a.time.len() == b.time.len();
            if !same_shape {
                break;
            }
            for (k, (da, db)) in a.data.iter().zip(&b.data).enumerate() {
                if let Some(ch) = a.channels.get(k) {
                    let name_lc = ch.name.to_ascii_lowercase();
                    if name_lc == "performance"
                        || name_lc.contains("wall time")
                        || name_lc.contains("real-time factor")
                    {
                        continue;
                    }
                }
                let scale =
                    da.iter().chain(db).filter(|v| v.is_finite()).fold(0.0f64, |m, v| m.max(v.abs())).max(1e-300);
                for (x, y) in da.iter().zip(db) {
                    if x.is_finite() && y.is_finite() {
                        worst = worst.max((x - y).abs() / scale);
                    } else if x.is_finite() != y.is_finite() {
                        worst = f64::INFINITY;
                    }
                }
            }
        }
        let tol = inp.opts.f64_or("repro_tol", 1e-9)?;
        rep.items.push(item(
            "reproducibility: repeat run of the same model",
            if same_shape && worst <= tol { Status::Meets } else { Status::Outside },
            Some(worst),
            "relative",
            format!("<= {tol:e}"),
            "largest physical channel difference between two runs, relative to the channel's peak magnitude (wall-clock timing telemetry excluded)",
        ));
    } else {
        rep.items.push(item(
            "reproducibility: repeat run of the same model",
            Status::NotApplicable,
            None,
            "",
            "",
            "results came from a file: run without --no-run to repeat the model",
        ));
    }
    // user evidence
    for (name, sha) in inp.evidence {
        rep.items.push(item(format!("evidence file {name}"), Status::Info, None, "", "", format!("SHA-256 {sha}")));
    }
    rep.assumptions = vec![
        "the physics audit checks conservation, bounds and numerical integrity of the results; it does not validate the model against a physical system".into(),
        "the reproducibility test shows determinism of this model on this machine, not on other platforms or versions".into(),
    ];
    Ok(rep.finish("tool identification, physics audit and reproducibility evidence collected"))
}
