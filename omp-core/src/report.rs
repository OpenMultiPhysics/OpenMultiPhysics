//! Pointer-based auto-refresh report templates.
//!
//! A template is a Markdown text with **pointers** `{{ kind: body | options }}` to result channels, KPIs,
//! metrics, case parameters and plots. Rendering is a pure function of the template and the results, so the report
//! refreshes whenever it is rendered again after a new run (`omp-cli report`, MCP `render_report`): nothing in the
//! output is typed by hand. Outputs: Markdown (plots as PNG files next to it), a self-contained HTML page (plots as
//! inline SVG) and the plot images themselves. PDF is not produced (print the HTML).
//!
//! | Pointer | Meaning | Options |
//! |---|---|---|
//! | `{{kpi: max("Chip.temperature (°C)")}}` | KPI expression of [`crate::opt::kpi`] on the result | `fmt=.3f`, `unit=K`, `case=name` |
//! | `{{channel: Chip.temperature (°C)}}` | one statistic of a channel | `stat=final\|initial\|max\|min\|mean\|rms`, `fmt`, `unit` |
//! | `{{metric: Comp.name}}` | result metric | `fmt`, `unit` |
//! | `{{param: r_th}}` | case parameter value of the project | `fmt` |
//! | `{{value: wh_per_km}}` | named scalar of the context (calibration, drive cycle, ...) | `fmt`, `unit` |
//! | `{{info: name}}` | `name`, `description`, `case`, `kind`, `t_end`, `samples`, `version` | |
//! | `{{check: max("Chip.temperature (°C)") < 80 \| label=Junction limit}}` | PASS / FAIL gate (`<`, `<=`, `>`, `>=`, `==`) | `label`, `fmt` |
//! | `{{plot: A.x; B.y}}` | line plot of channels over time (SVG in HTML, PNG file for Markdown) | `title`, `xlabel`, `ylabel`, `x=Comp.channel`, `width`, `height`, `file` |
//! | `{{table: A.x; B.y}}` | channel values at times | `times=0,10,20` or `n=8`, `fmt` |
//! | `{{channels}}` / `{{metrics}}` | summary tables of all channels (min / max / final) / metrics | `filter=a,b` (or `quantities=a,b`) |
//! | `{{spectra}}` | Bode magnitude / phase & PSD summary table and plots from `CaseResult::spectra` | `filter`, `title`, `width`, `height`, `case` |
//! | `{{curves}}` | x–y curve summary table and plots (p-h, pipe profiles, directivity, electrolyte) | `filter`, `title`, `width`, `height`, `case` |
//! | `{{modes}}` | natural frequencies, damping ratios, effective modal masses and fractions table | `fmt`, `case` |
//! | `{{audit}}` | post-run physics verification summary table and V&V disclaimer banner | `case` |
//! | `{{# comment}}` | removed | |
//!
//! `\{{` writes a literal `{{`. Options are `key=value` pairs separated by blanks after a `|` (values with blanks in
//! double quotes). A pointer that cannot be resolved renders as `**[unresolved: ...]**` and adds a warning
//! (`strict` rendering turns it into an error).
//!
//! Every rendered report ends with the statement [`crate::attest::DISCLAIMER`]: a `check` gate is a model criterion,
//! not a regulatory verdict.
//!
//! Number format `fmt`: `.Nf` fixed, `.Ne` scientific, `.Ng` significant digits (default `.4g`), `d` integer.

use crate::model::Project;
use crate::opt::kpi::{eval_measurement, resolve_channel};
use crate::run::CaseResult;
use image::{ExtendedColorType, ImageEncoder};
use std::collections::BTreeMap;

/// Data a report is rendered from.
#[derive(Default)]
pub struct ReportContext<'a> {
    pub project: Option<&'a Project>,
    /// default result of `kpi` / `channel` / `plot` pointers
    pub result: Option<&'a CaseResult>,
    /// further results addressed with `case=name`
    pub named: Vec<(String, &'a CaseResult)>,
    /// scalars of studies (`{{value: name}}`)
    pub scalars: BTreeMap<String, f64>,
}

/// One rendered plot image.
#[derive(Clone, Debug)]
pub struct PlotArtifact {
    /// file base name (`plot_1`); the Markdown refers to `<name>.png`
    pub name: String,
    pub svg: String,
    pub png: Vec<u8>,
}

/// Rendered report.
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub markdown: String,
    pub html: String,
    pub plots: Vec<PlotArtifact>,
    pub warnings: Vec<String>,
    /// `check` pointers: (label, passed)
    pub checks: Vec<(String, bool)>,
}

impl Report {
    pub fn all_checks_passed(&self) -> bool {
        self.checks.iter().all(|c| c.1)
    }

    /// Writes `<base>.md`, `<base>.html` and the plot files (`.png`, `.svg`) into `dir`.
    pub fn write_to_dir(&self, dir: &std::path::Path, base: &str) -> Result<Vec<std::path::PathBuf>, String> {
        std::fs::create_dir_all(dir).map_err(|e| format!("cannot create '{}': {e}", dir.display()))?;
        let mut written = Vec::new();
        let mut put = |name: String, data: &[u8]| -> Result<(), String> {
            let p = dir.join(name);
            std::fs::write(&p, data).map_err(|e| format!("cannot write '{}': {e}", p.display()))?;
            written.push(p);
            Ok(())
        };
        put(format!("{base}.md"), self.markdown.as_bytes())?;
        put(format!("{base}.html"), self.html.as_bytes())?;
        for p in &self.plots {
            put(format!("{}.png", p.name), &p.png)?;
            put(format!("{}.svg", p.name), p.svg.as_bytes())?;
        }
        Ok(written)
    }
}

// ----------------------------------------------------------------------------------------- number format

/// Formats `v` with a format spec (`.3f`, `.2e`, `.4g`, `d`).
pub fn format_value(v: f64, fmt: &str) -> String {
    if v.is_nan() {
        return "NaN".into();
    }
    if v.is_infinite() {
        return if v > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let f = fmt.trim();
    if f == "d" {
        return format!("{}", v.round() as i64);
    }
    if let Some(rest) = f.strip_prefix('.') {
        let kind = rest.chars().last().unwrap_or('g');
        let digits: usize = rest[..rest.len().saturating_sub(1)].parse().unwrap_or(4);
        return match kind {
            'f' => format!("{:.*}", digits, v),
            'e' => format!("{:.*e}", digits, v),
            _ => sig_digits(v, digits.max(1)),
        };
    }
    sig_digits(v, 4)
}

fn sig_digits(v: f64, n: usize) -> String {
    if v == 0.0 {
        return "0".into();
    }
    let e = v.abs().log10().floor() as i32;
    if e < -4 || e >= n as i32 {
        let s = format!("{:.*e}", n - 1, v);
        // trim zeros of the mantissa
        if let Some((m, ex)) = s.split_once('e') {
            let m = if m.contains('.') { m.trim_end_matches('0').trim_end_matches('.') } else { m };
            return format!("{m}e{ex}");
        }
        return s;
    }
    let dec = (n as i32 - 1 - e).max(0) as usize;
    let s = format!("{:.*}", dec, v);
    if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s }
}

// ----------------------------------------------------------------------------------------- template parsing

struct Pointer {
    kind: String,
    body: String,
    opts: BTreeMap<String, String>,
}

/// Splits at top-level `|` (outside double quotes).
fn split_pipes(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quoted = false;
    for c in s.chars() {
        match c {
            '"' => {
                quoted = !quoted;
                cur.push(c);
            }
            '|' if !quoted => out.push(std::mem::take(&mut cur)),
            _ => cur.push(c),
        }
    }
    out.push(cur);
    out
}

fn parse_opts(s: &str) -> BTreeMap<String, String> {
    let mut m = BTreeMap::new();
    let ch: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < ch.len() {
        while i < ch.len() && ch[i].is_whitespace() {
            i += 1;
        }
        let ks = i;
        while i < ch.len() && ch[i] != '=' && !ch[i].is_whitespace() {
            i += 1;
        }
        let key: String = ch[ks..i].iter().collect();
        if i < ch.len() && ch[i] == '=' {
            i += 1;
            let mut val = String::new();
            if i < ch.len() && ch[i] == '"' {
                i += 1;
                while i < ch.len() && ch[i] != '"' {
                    val.push(ch[i]);
                    i += 1;
                }
                i += 1;
            } else {
                while i < ch.len() && !ch[i].is_whitespace() {
                    val.push(ch[i]);
                    i += 1;
                }
            }
            if !key.is_empty() {
                m.insert(key, val);
            }
        } else if !key.is_empty() {
            m.insert(key, String::new());
        }
    }
    m
}

fn parse_pointer(inner: &str) -> Pointer {
    let t = inner.trim();
    let (kind, rest) = match t.find(':') {
        Some(i) if t[..i].chars().all(|c| c.is_alphanumeric() || c == '_') && !t[..i].is_empty() => {
            (t[..i].to_lowercase(), t[i + 1..].trim().to_string())
        }
        _ => match t.find('|') {
            Some(i) => (t[..i].trim().to_lowercase(), t[i..].to_string()),
            None => (t.to_lowercase(), String::new()),
        },
    };
    let parts = split_pipes(&rest);
    let body = parts.first().cloned().unwrap_or_default().trim().to_string();
    let mut opts = BTreeMap::new();
    for p in parts.iter().skip(1) {
        opts.extend(parse_opts(p));
    }
    Pointer { kind, body, opts }
}

/// Options for [`render_report_with`].
#[derive(Clone, Debug, Default)]
pub struct ReportOptions {
    /// When `true`, an unresolved pointer returns an error instead of a warning.
    pub strict: bool,
    /// Optional case-insensitive filter list matched against `comp`, `name`, or `"comp.name"`
    /// when rendering `{{channels}}` and `{{metrics}}` summary tables (`None` or empty = all).
    pub quantities: Option<Vec<String>>,
}

fn matches_quantity_filter(filters: &[String], comp: &str, name: &str) -> bool {
    if filters.is_empty() {
        return true;
    }
    let comp_l = comp.to_ascii_lowercase();
    let name_l = name.to_ascii_lowercase();
    let dot_l = format!("{comp_l}.{name_l}");
    let colon_l = format!("{comp_l}: {name_l}");
    let pipe_l = format!("{comp_l} | {name_l}");
    filters.iter().any(|raw| {
        let q = raw.trim().to_ascii_lowercase();
        q.is_empty()
            || comp_l.contains(&q)
            || name_l.contains(&q)
            || dot_l.contains(&q)
            || colon_l.contains(&q)
            || pipe_l.contains(&q)
    })
}

fn pointer_filters<'a>(ptr_opts: &BTreeMap<String, String>, global: &'a Option<Vec<String>>) -> Vec<String> {
    if let Some(raw) = ptr_opts.get("filter").or_else(|| ptr_opts.get("quantities")) {
        let list: Vec<String> = raw.split([',', ';']).map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
        if !list.is_empty() {
            return list;
        }
    }
    global.clone().unwrap_or_default()
}

// ----------------------------------------------------------------------------------------- rendering

struct Renderer<'a, 'b> {
    ctx: &'b ReportContext<'a>,
    opts: &'b ReportOptions,
    out: Report,
    plot_no: usize,
}

impl<'a, 'b> Renderer<'a, 'b> {
    fn pick(&self, opts: &BTreeMap<String, String>) -> Result<&'a CaseResult, String> {
        if let Some(name) = opts.get("case") {
            return self
                .ctx
                .named
                .iter()
                .find(|(n, _)| n == name)
                .map(|(_, r)| *r)
                .ok_or_else(|| format!("no result named '{name}'"));
        }
        self.ctx.result.ok_or_else(|| "the report has no result".to_string())
    }

    fn fmt_num(&self, v: f64, opts: &BTreeMap<String, String>) -> String {
        let s = format_value(v, opts.get("fmt").map(|s| s.as_str()).unwrap_or(".4g"));
        match opts.get("unit") {
            Some(u) if !u.is_empty() => format!("{s} {u}"),
            _ => s,
        }
    }

    fn resolve(&mut self, p: &Pointer) -> Result<String, String> {
        match p.kind.as_str() {
            "kpi" => {
                let res = self.pick(&p.opts)?;
                let v = eval_measurement(&p.body, res, &[], "")?;
                Ok(self.fmt_num(v, &p.opts))
            }
            "channel" => {
                let res = self.pick(&p.opts)?;
                let stat = p.opts.get("stat").map(|s| s.as_str()).unwrap_or("final");
                if !matches!(stat, "final" | "initial" | "max" | "min" | "mean" | "rms") {
                    return Err(format!("unknown stat '{stat}'"));
                }
                let v = eval_measurement(&format!("{stat}(\"{}\")", p.body), res, &[], "")?;
                Ok(self.fmt_num(v, &p.opts))
            }
            "metric" => {
                let res = self.pick(&p.opts)?;
                let v = eval_measurement(&format!("metric(\"{}\")", p.body), res, &[], "")?;
                Ok(self.fmt_num(v, &p.opts))
            }
            "param" => {
                let proj = self.ctx.project.ok_or_else(|| "the report has no project".to_string())?;
                let cp = proj
                    .cases
                    .params
                    .iter()
                    .find(|c| c.name == p.body)
                    .ok_or_else(|| format!("no case parameter '{}'", p.body))?;
                let v = *cp.values.first().ok_or_else(|| format!("case parameter '{}' has no value", p.body))?;
                let mut o = p.opts.clone();
                if !o.contains_key("unit") && !cp.unit.is_empty() {
                    o.insert("unit".into(), cp.unit.clone());
                }
                Ok(self.fmt_num(v, &o))
            }
            "value" => {
                let v = *self.ctx.scalars.get(&p.body).ok_or_else(|| {
                    format!(
                        "no scalar '{}' (available: {})",
                        p.body,
                        self.ctx.scalars.keys().cloned().collect::<Vec<_>>().join(", ")
                    )
                })?;
                Ok(self.fmt_num(v, &p.opts))
            }
            "info" => {
                let res = self.ctx.result;
                match p.body.as_str() {
                    "name" => Ok(self.ctx.project.map(|p| p.name.clone()).unwrap_or_default()),
                    "description" => Ok(self.ctx.project.map(|p| p.description.clone()).unwrap_or_default()),
                    "case" => Ok(res.map(|r| r.case_name.clone()).unwrap_or_default()),
                    "kind" => Ok(res.map(|r| format!("{:?}", r.kind)).unwrap_or_default()),
                    "t_end" => Ok(res
                        .and_then(|r| r.sample_count().checked_sub(1).and_then(|i| r.time_at(i)))
                        .map(|t| format_value(t, ".4g"))
                        .unwrap_or_default()),
                    "samples" => Ok(res.map(|r| r.sample_count().to_string()).unwrap_or_default()),
                    "version" => Ok(crate::VERSION.to_string()),
                    other => Err(format!("unknown info '{other}'")),
                }
            }
            "check" => self.resolve_check(p),
            "plot" => self.resolve_plot(p),
            "table" => self.resolve_table(p),
            "channels" => {
                let res = self.pick(&p.opts)?;
                let filters = pointer_filters(&p.opts, &self.opts.quantities);
                let mut s = String::from("| Channel | Unit | Min | Max | Final |\n|---|---|---|---|---|\n");
                for (k, c) in res.channels.iter().enumerate() {
                    if !matches_quantity_filter(&filters, &c.comp, &c.name) {
                        continue;
                    }
                    let d = res.channel_cow(k);
                    let fin: Vec<f64> = d.iter().cloned().filter(|v| v.is_finite()).collect();
                    if fin.is_empty() {
                        continue;
                    }
                    let (mn, mx) =
                        fin.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |a, &v| (a.0.min(v), a.1.max(v)));
                    s.push_str(&format!(
                        "| {}.{} | {} | {} | {} | {} |\n",
                        c.comp,
                        c.name,
                        c.unit,
                        format_value(mn, ".4g"),
                        format_value(mx, ".4g"),
                        format_value(*fin.last().unwrap_or(&f64::NAN), ".4g")
                    ));
                }
                Ok(s)
            }
            "metrics" => {
                let res = self.pick(&p.opts)?;
                let filters = pointer_filters(&p.opts, &self.opts.quantities);
                let mut s = String::from("| Metric | Value | Unit |\n|---|---|---|\n");
                for (comp, name, v, unit) in &res.metrics {
                    if !matches_quantity_filter(&filters, comp, name) {
                        continue;
                    }
                    s.push_str(&format!("| {comp}.{name} | {} | {unit} |\n", format_value(*v, ".4g")));
                }
                Ok(s)
            }
            "spectra" => self.resolve_spectra(p),
            "curves" => self.resolve_curves(p),
            "modes" => self.resolve_modes(p),
            "audit" => self.resolve_audit(p),
            other => Err(format!("unknown pointer kind '{other}'")),
        }
    }

    fn resolve_check(&mut self, p: &Pointer) -> Result<String, String> {
        let res = self.pick(&p.opts)?;
        let body = &p.body;
        // find the comparison operator outside quotes
        let b: Vec<char> = body.chars().collect();
        let mut quoted = false;
        let mut found: Option<(usize, &str)> = None;
        let mut i = 0;
        while i < b.len() {
            if b[i] == '"' {
                quoted = !quoted;
            } else if !quoted {
                let two: String = b[i..(i + 2).min(b.len())].iter().collect();
                if two == "<=" || two == ">=" || two == "==" {
                    found = Some((
                        i,
                        if two == "<=" {
                            "<="
                        } else if two == ">=" {
                            ">="
                        } else {
                            "=="
                        },
                    ));
                    break;
                }
                if b[i] == '<' {
                    found = Some((i, "<"));
                    break;
                }
                if b[i] == '>' {
                    found = Some((i, ">"));
                    break;
                }
            }
            i += 1;
        }
        let (pos, op) = found.ok_or_else(|| format!("check '{body}' has no comparison (<, <=, >, >=, ==)"))?;
        let lhs: String = b[..pos].iter().collect();
        let rhs: String = b[pos + op.len()..].iter().collect();
        let l = eval_measurement(lhs.trim(), res, &[], "")?;
        let r = eval_measurement(rhs.trim(), res, &[], "")?;
        let ok = match op {
            "<" => l < r,
            "<=" => l <= r,
            ">" => l > r,
            ">=" => l >= r,
            _ => (l - r).abs() <= 1e-9 * r.abs().max(1.0),
        };
        let label = p.opts.get("label").cloned().unwrap_or_else(|| body.clone());
        self.out.checks.push((label.clone(), ok));
        let fmt = p.opts.get("fmt").map(|s| s.as_str()).unwrap_or(".4g");
        Ok(format!(
            "**{}** {label}: {} {op} {}",
            if ok { "PASS" } else { "FAIL" },
            format_value(l, fmt),
            format_value(r, fmt)
        ))
    }

    fn series_list(body: &str) -> Vec<String> {
        body.split(';').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect()
    }

    fn resolve_plot(&mut self, p: &Pointer) -> Result<String, String> {
        let res = self.pick(&p.opts)?;
        let names = Self::series_list(&p.body);
        if names.is_empty() {
            return Err("plot without channels".into());
        }
        let x_vals: Vec<f64>;
        let x_label: String;
        if let Some(xq) = p.opts.get("x") {
            let (_, meta, v) = resolve_channel(res, xq)?;
            x_vals = v.to_vec();
            x_label = format!("{} [{}]", meta.name, meta.unit);
        } else {
            x_vals = res.time_cow().into_owned();
            x_label = "time [s]".to_string();
        }
        let mut series = Vec::new();
        let mut y_unit = String::new();
        for q in &names {
            let (_, meta, v) = resolve_channel(res, q)?;
            if y_unit.is_empty() {
                y_unit = meta.unit.clone();
            }
            series.push(PlotSeries { label: format!("{}.{}", meta.comp, meta.name), x: x_vals.clone(), y: v.to_vec() });
        }
        self.plot_no += 1;
        let name = p.opts.get("file").cloned().unwrap_or_else(|| format!("plot_{}", self.plot_no));
        let spec = PlotSpec {
            title: p.opts.get("title").cloned().unwrap_or_default(),
            xlabel: p.opts.get("xlabel").cloned().unwrap_or(x_label),
            ylabel: p.opts.get("ylabel").cloned().unwrap_or(y_unit),
            series,
            width: p.opts.get("width").and_then(|s| s.parse().ok()).unwrap_or(720),
            height: p.opts.get("height").and_then(|s| s.parse().ok()).unwrap_or(400),
        };
        let svg = render_plot_svg(&spec);
        let png = render_plot_png(&spec)?;
        self.out.plots.push(PlotArtifact { name: name.clone(), svg, png });
        let alt = if spec.title.is_empty() { name.clone() } else { spec.title.clone() };
        Ok(format!("![{alt}]({name}.png)"))
    }

    fn resolve_table(&mut self, p: &Pointer) -> Result<String, String> {
        let res = self.pick(&p.opts)?;
        let names = Self::series_list(&p.body);
        let time = res.time_cow();
        if names.is_empty() || time.is_empty() {
            return Err("table without channels or samples".into());
        }
        let times: Vec<f64> = if let Some(t) = p.opts.get("times") {
            t.split(',').filter_map(|s| s.trim().parse::<f64>().ok()).collect()
        } else {
            let n: usize = p.opts.get("n").and_then(|s| s.parse().ok()).unwrap_or(6).max(2);
            let (t0, t1) = (time[0], time[time.len() - 1]);
            (0..n).map(|k| t0 + (t1 - t0) * k as f64 / (n - 1) as f64).collect()
        };
        let fmt = p.opts.get("fmt").map(|s| s.as_str()).unwrap_or(".4g").to_string();
        let mut cols = Vec::new();
        let mut head = String::from("| time [s] |");
        let mut sep = String::from("|---|");
        for q in &names {
            let (_, meta, v) = resolve_channel(res, q)?;
            head.push_str(&format!(" {}.{} [{}] |", meta.comp, meta.name, meta.unit));
            sep.push_str("---|");
            cols.push(crate::daq::resample_linear(&time, &v, &times));
        }
        let mut s = format!("{head}\n{sep}\n");
        for (i, t) in times.iter().enumerate() {
            s.push_str(&format!("| {} |", format_value(*t, ".4g")));
            for c in &cols {
                s.push_str(&format!(" {} |", format_value(c[i], &fmt)));
            }
            s.push('\n');
        }
        Ok(s)
    }

    fn body_or_opt_filters(&self, p: &Pointer) -> Vec<String> {
        let mut filters = pointer_filters(&p.opts, &self.opts.quantities);
        if !p.body.trim().is_empty() {
            let extra: Vec<String> =
                p.body.split([',', ';']).map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
            if !extra.is_empty() {
                filters = extra;
            }
        }
        filters
    }

    fn emit_plot_artifact(
        &mut self,
        file_opt: Option<&str>,
        title: String,
        xlabel: String,
        ylabel: String,
        series: Vec<PlotSeries>,
        opts: &BTreeMap<String, String>,
    ) -> Result<String, String> {
        self.plot_no += 1;
        let name = file_opt.map(str::to_string).unwrap_or_else(|| format!("plot_{}", self.plot_no));
        let spec = PlotSpec {
            title,
            xlabel,
            ylabel,
            series,
            width: opts.get("width").and_then(|s| s.parse().ok()).unwrap_or(720),
            height: opts.get("height").and_then(|s| s.parse().ok()).unwrap_or(400),
        };
        let svg = render_plot_svg(&spec);
        let png = render_plot_png(&spec)?;
        self.out.plots.push(PlotArtifact { name: name.clone(), svg, png });
        let alt = if spec.title.is_empty() { name.clone() } else { spec.title.clone() };
        Ok(format!("![{alt}]({name}.png)"))
    }

    fn resolve_spectra(&mut self, p: &Pointer) -> Result<String, String> {
        let res = self.pick(&p.opts)?;
        let filters = self.body_or_opt_filters(p);
        let fmt = p.opts.get("fmt").map(|s| s.as_str()).unwrap_or(".4g");
        let matched: Vec<&crate::wbm_link::Spectrum> = res
            .spectra
            .iter()
            .filter(|sp| !sp.freq.is_empty() && !sp.data.is_empty() && matches_quantity_filter(&filters, &sp.comp, &sp.name))
            .collect();
        if matched.is_empty() {
            return Ok("*(no matching spectra recorded)*\n".into());
        }

        let mut out = String::from(
            "| Spectrum | Unit | Points | f_min [Hz] | f_max [Hz] | Peak f [Hz] | Peak Value |\n|---|---|---|---|---|---|---|\n",
        );
        let mut mag_series: Vec<PlotSeries> = Vec::new();
        let mut phase_series: Vec<PlotSeries> = Vec::new();
        let mut mag_unit = String::new();
        let mut phase_unit = String::new();

        for sp in &matched {
            let n = sp.freq.len().min(sp.data.len());
            let f0 = sp.freq[0];
            let f1 = sp.freq[n - 1];
            let (pk_f, pk_v) = sp.freq[..n]
                .iter()
                .zip(&sp.data[..n])
                .filter(|(_, y)| y.is_finite())
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(&f, &v)| (f, v))
                .unwrap_or((f0, f64::NAN));
            out.push_str(&format!(
                "| {}.{} | {} | {n} | {} | {} | {} | {} |\n",
                sp.comp,
                sp.name,
                sp.unit,
                format_value(f0, fmt),
                format_value(f1, fmt),
                format_value(pk_f, fmt),
                format_value(pk_v, fmt),
            ));

            let is_phase = sp.name.to_ascii_lowercase().contains("phase")
                || matches!(sp.unit.trim().to_ascii_lowercase().as_str(), "deg" | "°" | "rad");
            let ser = PlotSeries {
                label: format!("{}.{}", sp.comp, sp.name),
                x: sp.freq[..n].to_vec(),
                y: sp.data[..n].to_vec(),
            };
            if is_phase {
                if phase_unit.is_empty() {
                    phase_unit = sp.unit.clone();
                }
                phase_series.push(ser);
            } else {
                if mag_unit.is_empty() {
                    mag_unit = sp.unit.clone();
                }
                mag_series.push(ser);
            }
        }

        let base_title = p.opts.get("title").cloned().unwrap_or_default();
        if !mag_series.is_empty() {
            let title = if base_title.is_empty() {
                if phase_series.is_empty() { "Spectra / PSD".into() } else { "Bode Magnitude / Spectra".into() }
            } else if phase_series.is_empty() {
                base_title.clone()
            } else {
                format!("{base_title} (Magnitude)")
            };
            let img = self.emit_plot_artifact(
                p.opts.get("file").map(String::as_str),
                title,
                "frequency [Hz]".into(),
                if mag_unit.is_empty() { "magnitude".into() } else { mag_unit },
                mag_series,
                &p.opts,
            )?;
            out.push('\n');
            out.push_str(&img);
            out.push('\n');
        }
        if !phase_series.is_empty() {
            let title = if base_title.is_empty() {
                "Bode Phase".into()
            } else {
                format!("{base_title} (Phase)")
            };
            let phase_file = p.opts.get("file").map(|f| format!("{f}_phase"));
            let img = self.emit_plot_artifact(
                phase_file.as_deref(),
                title,
                "frequency [Hz]".into(),
                if phase_unit.is_empty() { "phase [deg]".into() } else { phase_unit },
                phase_series,
                &p.opts,
            )?;
            out.push('\n');
            out.push_str(&img);
            out.push('\n');
        }
        Ok(out)
    }

    fn resolve_curves(&mut self, p: &Pointer) -> Result<String, String> {
        let res = self.pick(&p.opts)?;
        let filters = self.body_or_opt_filters(p);
        let fmt = p.opts.get("fmt").map(|s| s.as_str()).unwrap_or(".4g");
        let matched: Vec<&crate::result::Curve> = res
            .curves
            .iter()
            .filter(|cv| !cv.x.is_empty() && !cv.y.is_empty() && matches_quantity_filter(&filters, &cv.comp, &cv.name))
            .collect();
        if matched.is_empty() {
            return Ok("*(no matching curves recorded)*\n".into());
        }

        let mut out = String::from(
            "| Curve | X Axis | Points | X Range | Y Min | Y Max |\n|---|---|---|---|---|---|\n",
        );
        // Group curves sharing identical (x_name, x_unit, y_unit) onto one combined figure.
        let mut group_order: Vec<(String, String, String)> = Vec::new();
        let mut groups: BTreeMap<(String, String, String), Vec<PlotSeries>> = BTreeMap::new();

        for cv in &matched {
            let n = cv.x.len().min(cv.y.len());
            let (mut xlo, mut xhi) = (f64::INFINITY, f64::NEG_INFINITY);
            let (mut ylo, mut yhi) = (f64::INFINITY, f64::NEG_INFINITY);
            for (&xv, &yv) in cv.x[..n].iter().zip(&cv.y[..n]) {
                if xv.is_finite() {
                    xlo = xlo.min(xv);
                    xhi = xhi.max(xv);
                }
                if yv.is_finite() {
                    ylo = ylo.min(yv);
                    yhi = yhi.max(yv);
                }
            }
            let x_lbl = if cv.x_unit.is_empty() {
                cv.x_name.clone()
            } else {
                format!("{} [{}]", cv.x_name, cv.x_unit)
            };
            let y_lbl = if cv.unit.is_empty() { cv.name.clone() } else { format!("{} [{}]", cv.name, cv.unit) };
            out.push_str(&format!(
                "| {}.{} | {} | {n} | {} .. {} | {} | {} |\n",
                cv.comp,
                y_lbl,
                x_lbl,
                format_value(xlo, fmt),
                format_value(xhi, fmt),
                format_value(ylo, fmt),
                format_value(yhi, fmt),
            ));
            let key = (cv.x_name.clone(), cv.x_unit.clone(), cv.unit.clone());
            if !groups.contains_key(&key) {
                group_order.push(key.clone());
            }
            groups.entry(key).or_default().push(PlotSeries {
                label: format!("{}.{}", cv.comp, cv.name),
                x: cv.x[..n].to_vec(),
                y: cv.y[..n].to_vec(),
            });
        }

        let user_title = p.opts.get("title").cloned().unwrap_or_default();
        for (gi, key) in group_order.into_iter().enumerate() {
            let Some(series) = groups.remove(&key) else { continue };
            let (x_name, x_unit, y_unit) = key;
            let xlabel = if x_unit.is_empty() { x_name.clone() } else { format!("{x_name} [{x_unit}]") };
            let ylabel = if y_unit.is_empty() { "value".into() } else { y_unit.clone() };
            let title = if !user_title.is_empty() && gi == 0 {
                user_title.clone()
            } else if series.len() == 1 {
                format!("{} vs {}", series[0].label, x_name)
            } else {
                format!("Curves vs {x_name}")
            };
            let file_opt = if gi == 0 { p.opts.get("file").cloned() } else { p.opts.get("file").map(|f| format!("{f}_{}", gi + 1)) };
            let img = self.emit_plot_artifact(file_opt.as_deref(), title, xlabel, ylabel, series, &p.opts)?;
            out.push('\n');
            out.push_str(&img);
            out.push('\n');
        }
        Ok(out)
    }

    fn resolve_modes(&mut self, p: &Pointer) -> Result<String, String> {
        let res = self.pick(&p.opts)?;
        if res.modes.is_empty() {
            return Ok("*(no modal or buckling modes recorded)*\n".into());
        }
        let fmt = p.opts.get("fmt").map(|s| s.as_str()).unwrap_or(".4g");
        if res.kind == crate::model::StudyKind::Buckling {
            let mut s = String::from("| Mode | Load Factor λ |\n|---|---|\n");
            for (i, m) in res.modes.iter().enumerate() {
                s.push_str(&format!("| {} | {} |\n", i + 1, format_value(m.freq, fmt)));
            }
            return Ok(s);
        }

        let mut tot = [0.0f64; 3];
        for m in &res.modes {
            for a in 0..3 {
                if m.eff_mass[a].is_finite() && m.eff_mass[a] > 0.0 {
                    tot[a] += m.eff_mass[a];
                }
            }
        }
        let frac = |v: f64, sum: f64| if sum > 1e-15 && v.is_finite() { 100.0 * v / sum } else { 0.0 };

        let mut s = String::from(
            "| Mode | Frequency [Hz] | Damping ζ | M_eff,x [kg] | f_x [%] | M_eff,y [kg] | f_y [%] | M_eff,z [kg] | f_z [%] |\n|---|---|---|---|---|---|---|---|---|\n",
        );
        for (i, m) in res.modes.iter().enumerate() {
            s.push_str(&format!(
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
                i + 1,
                format_value(m.freq, fmt),
                format_value(m.damping, fmt),
                format_value(m.eff_mass[0], fmt),
                format_value(frac(m.eff_mass[0], tot[0]), ".2f"),
                format_value(m.eff_mass[1], fmt),
                format_value(frac(m.eff_mass[1], tot[1]), ".2f"),
                format_value(m.eff_mass[2], fmt),
                format_value(frac(m.eff_mass[2], tot[2]), ".2f"),
            ));
        }
        s.push_str(&format!(
            "| **Total** | — | — | **{}** | **{}** | **{}** | **{}** | **{}** | **{}** |\n",
            format_value(tot[0], fmt),
            if tot[0] > 1e-15 { "100.00" } else { "0.00" },
            format_value(tot[1], fmt),
            if tot[1] > 1e-15 { "100.00" } else { "0.00" },
            format_value(tot[2], fmt),
            if tot[2] > 1e-15 { "100.00" } else { "0.00" },
        ));
        Ok(s)
    }

    fn resolve_audit(&mut self, p: &Pointer) -> Result<String, String> {
        let res = self.pick(&p.opts)?;
        let computed;
        let audit = if let Some(a) = res.audit.as_ref() {
            Some(a)
        } else if let Some(proj) = self.ctx.project {
            computed = crate::audit::audit_case(proj, res);
            Some(&computed)
        } else {
            None
        };

        let mut s = String::new();
        if let Some(a) = audit {
            let outcome_lbl = |st: crate::audit::AuditStatus| match st {
                crate::audit::AuditStatus::Pass => "Meets criterion",
                crate::audit::AuditStatus::Warn => "Warning",
                crate::audit::AuditStatus::Fail => "Exceeds criterion",
            };
            s.push_str(&format!("**Physics verification summary:** {} ({})\n\n", outcome_lbl(a.status), a.summary));
            if !a.checks.is_empty() {
                s.push_str("| Category | Check | Outcome | Residual | Detail |\n|---|---|---|---|---|\n");
                for c in &a.checks {
                    let res_str = c.residual.map(|v| format_value(v, ".3e")).unwrap_or_else(|| "—".into());
                    s.push_str(&format!(
                        "| {} | {} | {} | {} | {} |\n",
                        c.category,
                        c.name,
                        outcome_lbl(c.status),
                        res_str,
                        c.detail.replace('|', "/")
                    ));
                }
            }
        } else {
            s.push_str("*(no post-run physics audit attached to this result)*\n");
        }
        s.push_str(&format!("\n> **V&V Disclaimer:** {}\n", crate::attest::DISCLAIMER));
        Ok(s)
    }

    fn run(&mut self, template: &str) -> Result<String, String> {
        let mut out = String::new();
        let mut rest = template;
        while let Some(i) = rest.find("{{") {
            if i > 0 && rest[..i].ends_with('\\') {
                out.push_str(&rest[..i - 1]);
                out.push_str("{{");
                rest = &rest[i + 2..];
                continue;
            }
            out.push_str(&rest[..i]);
            let after = &rest[i + 2..];
            let Some(j) = after.find("}}") else {
                return Err("unterminated '{{' in the template".into());
            };
            let inner = &after[..j];
            rest = &after[j + 2..];
            if inner.trim_start().starts_with('#') {
                continue;
            }
            let ptr = parse_pointer(inner);
            match self.resolve(&ptr) {
                Ok(s) => out.push_str(&s),
                Err(e) => {
                    if self.opts.strict {
                        return Err(format!("pointer '{{{{{}}}}}': {e}", inner.trim()));
                    }
                    self.out.warnings.push(format!("pointer '{}': {e}", inner.trim()));
                    out.push_str(&format!("**[unresolved: {}]**", inner.trim().replace('*', "")));
                }
            }
        }
        out.push_str(rest);
        Ok(out)
    }
}

/// Renders `template` into Markdown, HTML and plot images.
pub fn render_report(template: &str, ctx: &ReportContext) -> Result<Report, String> {
    render_report_with(template, ctx, &ReportOptions::default())
}

/// As [`render_report`]; with `strict` an unresolved pointer is an error.
pub fn render_report_opts(template: &str, ctx: &ReportContext, strict: bool) -> Result<Report, String> {
    render_report_with(template, ctx, &ReportOptions { strict, quantities: None })
}

/// Renders `template` with explicit [`ReportOptions`] (strict mode and optional quantity filtering
/// for `{{channels}}` and `{{metrics}}` summary tables).
pub fn render_report_with(template: &str, ctx: &ReportContext, opts: &ReportOptions) -> Result<Report, String> {
    let mut r = Renderer { ctx, opts, out: Report::default(), plot_no: 0 };
    let mut md = r.run(template)?;
    // a report that evaluates results against limits always carries the V&V statement
    md.push_str(&format!("\n\n---\n\n{}\n", crate::attest::DISCLAIMER));
    let mut report = r.out;
    report.html = markdown_to_html(&md, &report.plots);
    report.markdown = md;
    Ok(report)
}

// ----------------------------------------------------------------------------------------- Markdown to HTML

fn esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

fn inline(s: &str) -> String {
    let e = esc(s);
    let mut out = String::new();
    let ch: Vec<char> = e.chars().collect();
    let mut i = 0;
    while i < ch.len() {
        if ch[i] == '`'
            && let Some(j) = ch[i + 1..].iter().position(|&c| c == '`')
        {
            out.push_str("<code>");
            out.extend(ch[i + 1..i + 1 + j].iter());
            out.push_str("</code>");
            i += j + 2;
        } else if ch[i] == '*'
            && i + 1 < ch.len()
            && ch[i + 1] == '*'
            && let Some(j) = ch[i + 2..].windows(2).position(|w| w[0] == '*' && w[1] == '*')
        {
            out.push_str("<strong>");
            out.extend(ch[i + 2..i + 2 + j].iter());
            out.push_str("</strong>");
            i += j + 4;
        } else if ch[i] == '*'
            && let Some(j) = ch[i + 1..].iter().position(|&c| c == '*')
            && j > 0
        {
            out.push_str("<em>");
            out.extend(ch[i + 1..i + 1 + j].iter());
            out.push_str("</em>");
            i += j + 2;
        } else {
            out.push(ch[i]);
            i += 1;
        }
    }
    out
}

fn table_cells(line: &str) -> Vec<String> {
    let t = line.trim().trim_matches('|');
    t.split('|').map(|c| c.trim().to_string()).collect()
}

/// Minimal Markdown to HTML (headings, paragraphs, lists, tables, images, rules, bold / italic / code).
pub fn markdown_to_html(md: &str, plots: &[PlotArtifact]) -> String {
    let mut body = String::new();
    let lines: Vec<&str> = md.lines().collect();
    let mut i = 0;
    let mut para: Vec<String> = Vec::new();
    let flush = |para: &mut Vec<String>, body: &mut String| {
        if !para.is_empty() {
            body.push_str(&format!("<p>{}</p>\n", inline(&para.join(" "))));
            para.clear();
        }
    };
    while i < lines.len() {
        let l = lines[i].trim_end();
        let t = l.trim_start();
        if t.is_empty() {
            flush(&mut para, &mut body);
            i += 1;
        } else if let Some(level) = (1..=6).find(|&n| t.starts_with(&format!("{} ", "#".repeat(n)))) {
            flush(&mut para, &mut body);
            body.push_str(&format!("<h{level}>{}</h{level}>\n", inline(t[level + 1..].trim())));
            i += 1;
        } else if t == "---" || t == "***" {
            flush(&mut para, &mut body);
            body.push_str("<hr>\n");
            i += 1;
        } else if t.starts_with("![") && t.contains("](") && t.ends_with(')') {
            flush(&mut para, &mut body);
            let alt = &t[2..t.find("](").unwrap_or(2)];
            let src = &t[t.find("](").map(|p| p + 2).unwrap_or(0)..t.len() - 1];
            let name = src.trim_end_matches(".png");
            if let Some(p) = plots.iter().find(|p| p.name == name) {
                body.push_str(&format!("<figure>{}<figcaption>{}</figcaption></figure>\n", p.svg, esc(alt)));
            } else {
                body.push_str(&format!("<img src=\"{}\" alt=\"{}\">\n", esc(src), esc(alt)));
            }
            i += 1;
        } else if t.starts_with('|') {
            flush(&mut para, &mut body);
            let mut rows: Vec<&str> = Vec::new();
            while i < lines.len() && lines[i].trim_start().starts_with('|') {
                rows.push(lines[i]);
                i += 1;
            }
            body.push_str("<table>\n");
            for (k, r) in rows.iter().enumerate() {
                let cells = table_cells(r);
                if k == 1 && cells.iter().all(|c| c.chars().all(|ch| ch == '-' || ch == ':')) {
                    continue;
                }
                let tag = if k == 0 { "th" } else { "td" };
                body.push_str("<tr>");
                for c in cells {
                    body.push_str(&format!("<{tag}>{}</{tag}>", inline(&c)));
                }
                body.push_str("</tr>\n");
            }
            body.push_str("</table>\n");
        } else if t.starts_with("> ") {
            flush(&mut para, &mut body);
            let mut bq = Vec::new();
            while i < lines.len() && lines[i].trim_start().starts_with("> ") {
                bq.push(lines[i].trim_start()[2..].trim().to_string());
                i += 1;
            }
            body.push_str(&format!("<blockquote>{}</blockquote>\n", inline(&bq.join(" "))));
        } else if t.starts_with("- ") || t.starts_with("* ") {
            flush(&mut para, &mut body);
            body.push_str("<ul>\n");
            while i < lines.len()
                && (lines[i].trim_start().starts_with("- ") || lines[i].trim_start().starts_with("* "))
            {
                body.push_str(&format!("<li>{}</li>\n", inline(lines[i].trim_start()[2..].trim())));
                i += 1;
            }
            body.push_str("</ul>\n");
        } else {
            para.push(t.to_string());
            i += 1;
        }
    }
    flush(&mut para, &mut body);
    format!(
        "<!DOCTYPE html>\n<html><head><meta charset=\"utf-8\"><title>report</title>\n<style>body{{font-family:sans-serif;max-width:60em;margin:2em auto;line-height:1.45}}table{{border-collapse:collapse;margin:1em 0}}th,td{{border:1px solid #bbb;padding:.25em .6em;text-align:right}}th{{background:#eee}}figure{{margin:1em 0}}code{{background:#f3f3f3;padding:0 .2em}}</style></head>\n<body>\n{body}</body></html>\n"
    )
}

// ----------------------------------------------------------------------------------------- plots

/// One curve of a plot.
#[derive(Clone, Debug)]
pub struct PlotSeries {
    pub label: String,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
}

/// A line plot.
#[derive(Clone, Debug)]
pub struct PlotSpec {
    pub title: String,
    pub xlabel: String,
    pub ylabel: String,
    pub series: Vec<PlotSeries>,
    pub width: u32,
    pub height: u32,
}

const PALETTE: [(u8, u8, u8); 6] =
    [(31, 119, 180), (214, 39, 40), (44, 160, 44), (255, 127, 14), (148, 103, 189), (140, 86, 75)];

/// Round tick positions covering `[lo, hi]` (about 5 intervals).
fn nice_ticks(lo: f64, hi: f64) -> Vec<f64> {
    let span = (hi - lo).abs().max(1e-300);
    let raw = span / 5.0;
    let mag = 10f64.powf(raw.log10().floor());
    let step = [1.0, 2.0, 5.0, 10.0].iter().map(|m| m * mag).find(|s| *s >= raw).unwrap_or(10.0 * mag);
    let first = (lo / step).ceil() * step;
    let mut v = Vec::new();
    let mut t = first;
    while t <= hi + 1e-9 * step && v.len() < 40 {
        v.push(if t.abs() < 1e-12 * step { 0.0 } else { t });
        t += step;
    }
    v
}

struct Frame {
    xr: (f64, f64),
    yr: (f64, f64),
    xt: Vec<f64>,
    yt: Vec<f64>,
}

fn frame_of(spec: &PlotSpec) -> Frame {
    let (mut x0, mut x1, mut y0, mut y1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    for s in &spec.series {
        for (x, y) in s.x.iter().zip(s.y.iter()) {
            if x.is_finite() && y.is_finite() {
                x0 = x0.min(*x);
                x1 = x1.max(*x);
                y0 = y0.min(*y);
                y1 = y1.max(*y);
            }
        }
    }
    if !x0.is_finite() {
        (x0, x1, y0, y1) = (0.0, 1.0, 0.0, 1.0);
    }
    if x1 - x0 < 1e-300 {
        x0 -= 0.5;
        x1 += 0.5;
    }
    if y1 - y0 < 1e-300 {
        y0 -= 0.5 * y0.abs().max(1.0);
        y1 += 0.5 * y1.abs().max(1.0);
    } else {
        let pad = 0.04 * (y1 - y0);
        y0 -= pad;
        y1 += pad;
    }
    Frame { xt: nice_ticks(x0, x1), yt: nice_ticks(y0, y1), xr: (x0, x1), yr: (y0, y1) }
}

/// At most `max` points of a series (uniform stride).
fn thin(x: &[f64], y: &[f64], max: usize) -> Vec<(f64, f64)> {
    let n = x.len().min(y.len());
    let stride = n.div_ceil(max.max(1)).max(1);
    (0..n).step_by(stride).map(|i| (x[i], y[i])).filter(|(a, b)| a.is_finite() && b.is_finite()).collect()
}

/// SVG of a line plot with axes, ticks, labels and legend.
pub fn render_plot_svg(spec: &PlotSpec) -> String {
    let (w, h) = (spec.width.max(200) as f64, spec.height.max(150) as f64);
    let (ml, mr, mt, mb) = (62.0, 16.0, if spec.title.is_empty() { 14.0 } else { 30.0 }, 46.0);
    let f = frame_of(spec);
    let px = |x: f64| ml + (x - f.xr.0) / (f.xr.1 - f.xr.0) * (w - ml - mr);
    let py = |y: f64| h - mb - (y - f.yr.0) / (f.yr.1 - f.yr.0) * (h - mt - mb);
    let mut s = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}\" height=\"{h}\" viewBox=\"0 0 {w} {h}\" font-family=\"sans-serif\" font-size=\"11\">\n<rect width=\"{w}\" height=\"{h}\" fill=\"white\"/>\n"
    );
    if !spec.title.is_empty() {
        s.push_str(&format!(
            "<text x=\"{}\" y=\"18\" text-anchor=\"middle\" font-size=\"14\">{}</text>\n",
            w / 2.0,
            esc(&spec.title)
        ));
    }
    for t in &f.xt {
        let x = px(*t);
        s.push_str(&format!("<line x1=\"{x:.1}\" y1=\"{mt}\" x2=\"{x:.1}\" y2=\"{}\" stroke=\"#e0e0e0\"/><text x=\"{x:.1}\" y=\"{}\" text-anchor=\"middle\">{}</text>\n", h - mb, h - mb + 14.0, esc(&format_value(*t, ".4g"))));
    }
    for t in &f.yt {
        let y = py(*t);
        s.push_str(&format!("<line x1=\"{ml}\" y1=\"{y:.1}\" x2=\"{}\" y2=\"{y:.1}\" stroke=\"#e0e0e0\"/><text x=\"{}\" y=\"{:.1}\" text-anchor=\"end\">{}</text>\n", w - mr, ml - 5.0, y + 4.0, esc(&format_value(*t, ".4g"))));
    }
    s.push_str(&format!(
        "<rect x=\"{ml}\" y=\"{mt}\" width=\"{}\" height=\"{}\" fill=\"none\" stroke=\"#444\"/>\n",
        w - ml - mr,
        h - mt - mb
    ));
    for (k, ser) in spec.series.iter().enumerate() {
        let c = PALETTE[k % PALETTE.len()];
        let pts: Vec<String> =
            thin(&ser.x, &ser.y, 800).iter().map(|(x, y)| format!("{:.1},{:.1}", px(*x), py(*y))).collect();
        s.push_str(&format!(
            "<polyline fill=\"none\" stroke=\"rgb({},{},{})\" stroke-width=\"1.6\" points=\"{}\"/>\n",
            c.0,
            c.1,
            c.2,
            pts.join(" ")
        ));
        let ly = mt + 14.0 + 14.0 * k as f64;
        s.push_str(&format!("<line x1=\"{}\" y1=\"{ly}\" x2=\"{}\" y2=\"{ly}\" stroke=\"rgb({},{},{})\" stroke-width=\"2\"/><text x=\"{}\" y=\"{}\">{}</text>\n", ml + 8.0, ml + 26.0, c.0, c.1, c.2, ml + 30.0, ly + 4.0, esc(&ser.label)));
    }
    s.push_str(&format!(
        "<text x=\"{}\" y=\"{}\" text-anchor=\"middle\">{}</text>\n",
        ml + (w - ml - mr) / 2.0,
        h - 8.0,
        esc(&spec.xlabel)
    ));
    s.push_str(&format!(
        "<text transform=\"translate(14,{}) rotate(-90)\" text-anchor=\"middle\">{}</text>\n",
        mt + (h - mt - mb) / 2.0,
        esc(&spec.ylabel)
    ));
    s.push_str("</svg>\n");
    s
}

/// 5x7 bitmap font (bit 4 = left column) for digits, upper case letters and a few symbols.
fn glyph(c: char) -> [u8; 7] {
    match c.to_ascii_uppercase() {
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        '.' => [0, 0, 0, 0, 0, 0x0C, 0x0C],
        '-' => [0, 0, 0, 0x1F, 0, 0, 0],
        '+' => [0, 0x04, 0x04, 0x1F, 0x04, 0x04, 0],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '_' => [0, 0, 0, 0, 0, 0, 0x1F],
        ':' => [0, 0x0C, 0x0C, 0, 0x0C, 0x0C, 0],
        '%' => [0x19, 0x1A, 0x02, 0x04, 0x08, 0x0B, 0x13],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0A],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x11, 0x0A, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        _ => [0; 7],
    }
}

struct Canvas {
    w: usize,
    h: usize,
    px: Vec<u8>,
}

impl Canvas {
    fn new(w: usize, h: usize) -> Canvas {
        Canvas { w, h, px: vec![255; w * h * 3] }
    }

    fn set(&mut self, x: i64, y: i64, c: (u8, u8, u8)) {
        if x >= 0 && y >= 0 && (x as usize) < self.w && (y as usize) < self.h {
            let i = (y as usize * self.w + x as usize) * 3;
            self.px[i] = c.0;
            self.px[i + 1] = c.1;
            self.px[i + 2] = c.2;
        }
    }

    fn line(&mut self, x0: f64, y0: f64, x1: f64, y1: f64, c: (u8, u8, u8)) {
        let (mut x, mut y) = (x0.round() as i64, y0.round() as i64);
        let (xe, ye) = (x1.round() as i64, y1.round() as i64);
        let (dx, dy) = ((xe - x).abs(), -(ye - y).abs());
        let (sx, sy) = (if x < xe { 1 } else { -1 }, if y < ye { 1 } else { -1 });
        let mut err = dx + dy;
        for _ in 0..(dx.abs() + dy.abs() + 2) {
            self.set(x, y, c);
            if x == xe && y == ye {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x += sx;
            }
            if e2 <= dx {
                err += dx;
                y += sy;
            }
        }
    }

    fn rect(&mut self, x0: f64, y0: f64, x1: f64, y1: f64, c: (u8, u8, u8)) {
        self.line(x0, y0, x1, y0, c);
        self.line(x1, y0, x1, y1, c);
        self.line(x1, y1, x0, y1, c);
        self.line(x0, y1, x0, y0, c);
    }

    fn text(&mut self, x: i64, y: i64, s: &str, c: (u8, u8, u8)) {
        let mut cx = x;
        for ch in s.chars() {
            let g = glyph(ch);
            for (r, row) in g.iter().enumerate() {
                for col in 0..5 {
                    if row >> (4 - col) & 1 == 1 {
                        self.set(cx + col as i64, y + r as i64, c);
                    }
                }
            }
            cx += 6;
        }
    }

    fn text_width(s: &str) -> i64 {
        6 * s.chars().count() as i64
    }
}

/// PNG of a line plot (the same layout as the SVG; labels in the built-in 5x7 font, upper case).
pub fn render_plot_png(spec: &PlotSpec) -> Result<Vec<u8>, String> {
    let (w, h) = (spec.width.max(200) as usize, spec.height.max(150) as usize);
    let (ml, mr, mt, mb) = (62.0, 16.0, if spec.title.is_empty() { 14.0 } else { 30.0 }, 46.0);
    let (wf, hf) = (w as f64, h as f64);
    let f = frame_of(spec);
    let px = |x: f64| ml + (x - f.xr.0) / (f.xr.1 - f.xr.0) * (wf - ml - mr);
    let py = |y: f64| hf - mb - (y - f.yr.0) / (f.yr.1 - f.yr.0) * (hf - mt - mb);
    let mut cv = Canvas::new(w, h);
    let grid = (224, 224, 224);
    let ink = (60, 60, 60);
    for t in &f.xt {
        let x = px(*t);
        cv.line(x, mt, x, hf - mb, grid);
        let lab = format_value(*t, ".4g");
        cv.text(x as i64 - Canvas::text_width(&lab) / 2, (hf - mb) as i64 + 6, &lab, ink);
    }
    for t in &f.yt {
        let y = py(*t);
        cv.line(ml, y, wf - mr, y, grid);
        let lab = format_value(*t, ".4g");
        cv.text(ml as i64 - 4 - Canvas::text_width(&lab), y as i64 - 3, &lab, ink);
    }
    cv.rect(ml, mt, wf - mr, hf - mb, ink);
    for (k, ser) in spec.series.iter().enumerate() {
        let c = PALETTE[k % PALETTE.len()];
        let pts = thin(&ser.x, &ser.y, 2000);
        for win in pts.windows(2) {
            cv.line(px(win[0].0), py(win[0].1), px(win[1].0), py(win[1].1), c);
            cv.line(px(win[0].0), py(win[0].1) + 1.0, px(win[1].0), py(win[1].1) + 1.0, c);
        }
        let ly = mt + 12.0 + 12.0 * k as f64;
        cv.line(ml + 8.0, ly, ml + 26.0, ly, c);
        cv.text(ml as i64 + 30, ly as i64 - 3, &ser.label, ink);
    }
    cv.text(
        ml as i64 + ((wf - ml - mr) as i64 - Canvas::text_width(&spec.xlabel)) / 2,
        h as i64 - 14,
        &spec.xlabel,
        ink,
    );
    cv.text(4, 4, &spec.ylabel, ink);
    if !spec.title.is_empty() {
        cv.text((wf as i64 - Canvas::text_width(&spec.title)) / 2, 10, &spec.title, (0, 0, 0));
    }
    let mut png = Vec::new();
    image::codecs::png::PngEncoder::new(&mut png)
        .write_image(&cv.px, w as u32, h as u32, ExtendedColorType::Rgb8)
        .map_err(|e| format!("cannot encode the plot: {e}"))?;
    Ok(png)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit::{AuditCheck, AuditStatus, PhysicsAudit};
    use crate::model::{Project, StudyKind};
    use crate::result::{Curve, CurveDomain, Mode};
    use crate::wbm_link::Spectrum;

    #[test]
    fn report_renders_spectra_curves_modes_and_audit_blocks() {
        let mut proj = Project::default();
        proj.name = "Multiphysics Demo".into();
        let mut res = crate::run::empty_result(&proj, 0);
        res.case_name = "Nominal".into();
        res.kind = StudyKind::Modal;
        res.spectra = vec![
            Spectrum {
                comp: "Amp".into(),
                name: "gain amplitude".into(),
                unit: "dB".into(),
                freq: vec![10.0, 100.0, 1000.0],
                data: vec![0.0, -3.0, -20.0],
            },
            Spectrum {
                comp: "Amp".into(),
                name: "gain phase".into(),
                unit: "deg".into(),
                freq: vec![10.0, 100.0, 1000.0],
                data: vec![-5.0, -45.0, -84.0],
            },
        ];
        res.curves = vec![Curve {
            comp: "Pipe1".into(),
            name: "pressure".into(),
            x_name: "x".into(),
            x_unit: "m".into(),
            unit: "Pa".into(),
            x: vec![0.0, 0.5, 1.0],
            y: vec![120_000.0, 110_000.0, 101_325.0],
            log_x: false,
            log_y: false,
            domain: CurveDomain::Nozzle,
        }];
        res.modes = vec![
            Mode { freq: 12.5, damping: 0.01, eff_mass: [2.0, 0.5, 0.0], frames: vec![] },
            Mode { freq: 48.0, damping: 0.02, eff_mass: [0.5, 1.5, 0.0], frames: vec![] },
        ];
        res.audit = Some(PhysicsAudit {
            status: AuditStatus::Pass,
            checks: vec![AuditCheck {
                category: "Numerical".into(),
                name: "Finite samples".into(),
                status: AuditStatus::Pass,
                detail: "all samples finite".into(),
                residual: Some(0.0),
            }],
            summary: "PASS (1 checks)".into(),
        });

        let tpl = "\
# {{info: name}}

## Spectra
{{spectra | title=\"Bode Response\"}}

## Curves
{{curves}}

## Modes
{{modes}}

## Verification Audit
{{audit}}
";
        let ctx = ReportContext { project: Some(&proj), result: Some(&res), ..Default::default() };
        let rep = render_report_opts(tpl, &ctx, true).expect("report should render cleanly in strict mode");
        assert!(rep.warnings.is_empty(), "unexpected warnings: {:?}", rep.warnings);
        // Spectra produced both magnitude and phase plots + summary table
        assert!(rep.markdown.contains("Amp.gain amplitude"));
        assert!(rep.markdown.contains("Amp.gain phase"));
        // Curves table + plot
        assert!(rep.markdown.contains("Pipe1.pressure [Pa]"));
        assert_eq!(rep.plots.len(), 3, "expected Bode mag, Bode phase, and curve plots");
        assert!(rep.plots.iter().all(|p| p.svg.contains("<svg") && p.png.starts_with(b"\x89PNG\r\n\x1a\n")));
        // Modes table includes effective mass and fractions (80% and 20% in x)
        assert!(rep.markdown.contains("M_eff,x [kg]"));
        assert!(rep.markdown.contains("80.00"));
        assert!(rep.markdown.contains("20.00"));
        assert!(rep.markdown.contains("**Total**"));
        // Audit table + V&V disclaimer banner
        assert!(rep.markdown.contains("Finite samples"));
        assert!(rep.markdown.contains("V&V Disclaimer:"));
        assert!(rep.markdown.contains(crate::attest::DISCLAIMER));
        // HTML output contains rendered tables, inline SVGs, and blockquote disclaimer
        assert!(rep.html.contains("<table>"));
        assert!(rep.html.contains("<svg "));
        assert!(rep.html.contains("<blockquote>"));
    }
}
