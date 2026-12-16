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
                    "t_end" => {
                        Ok(res.and_then(|r| r.time.last().copied()).map(|t| format_value(t, ".4g")).unwrap_or_default())
                    }
                    "samples" => Ok(res.map(|r| r.time.len().to_string()).unwrap_or_default()),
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
                    let d = &res.data[k];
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
            x_vals = res.time.clone();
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
        if names.is_empty() || res.time.is_empty() {
            return Err("table without channels or samples".into());
        }
        let times: Vec<f64> = if let Some(t) = p.opts.get("times") {
            t.split(',').filter_map(|s| s.trim().parse::<f64>().ok()).collect()
        } else {
            let n: usize = p.opts.get("n").and_then(|s| s.parse().ok()).unwrap_or(6).max(2);
            let (t0, t1) = (res.time[0], res.time[res.time.len() - 1]);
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
            cols.push(crate::daq::resample_linear(&res.time, v, &times));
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
