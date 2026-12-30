//! Dedicated window for lookup tables and other tabular inputs (`TableAsset`, 1D / 2D / 3D): the list of the
//! model's tables, a grid editor (rows / columns, CSV paste / import / export), a plot or heat map preview,
//! axis names and units, the interpolation method. Opened from the toolbar and from the table dropdowns of
//! the attribute editor ([`table_field`]); other code reaches it through [`request_open`] / [`request_new`]
//! (egui memory), so no window state has to be threaded through the app.

use super::{detach, icons, materials_editor, numfield, theme, viewkit};
use eframe::egui::{self, RichText};
use egui_plot::{Line, PlotPoints, Points};
use omp::library::{self, ParamKind};
use omp::materials::{TableAsset, TableAxis, TableExtrap, TableInterp};
use omp::model::{Component, FnSpec, Project, Value};
use std::collections::BTreeSet;
use std::hash::{Hash, Hasher};

fn open_id() -> egui::Id {
    egui::Id::unique("omp_tables_window_open")
}

fn state_id(doc_id: u64) -> egui::Id {
    egui::Id::unique(("omp_tables_window_state", doc_id))
}

fn req_id() -> egui::Id {
    egui::Id::unique("omp_tables_window_request")
}

/// Requests made from other parts of the app, handled by [`show`] on the next frame.
#[derive(Clone, Default)]
struct Req {
    select: Option<String>,
    /// tables to create with default data: (name, dimension)
    create: Vec<(String, usize)>,
    /// pre-populated tables to add (for example promoted from inline component data)
    create_tables: Vec<TableAsset>,
}

/// Whether the Tables window is open.
pub fn is_open(ctx: &egui::Context) -> bool {
    viewkit::window_open(ctx, open_id())
}

pub fn set_open(ctx: &egui::Context, open: bool) {
    viewkit::set_window_open(ctx, open_id(), open);
}

/// Opens the window, optionally selecting the table `select`.
/// Opens the Tables window, optionally selecting the named table.
pub fn request_open(ctx: &egui::Context, select: Option<&str>) {
    ctx.data_mut(|d| {
        let r = d.get_temp_mut_or_default::<Req>(req_id());
        if let Some(s) = select {
            r.select = Some(s.to_string());
        }
    });
    set_open(ctx, true);
}

/// Queues selecting a table by name the next time the Tables editor renders, without opening a
/// detached native window (safe when opening the modal sheet).
pub fn request_select(ctx: &egui::Context, name: &str) {
    ctx.data_mut(|d| {
        let r = d.get_temp_mut_or_default::<Req>(req_id());
        r.select = Some(name.to_string());
    });
}

/// Creates a new `ndim`-dimensional table called `name` (made unique if needed), selects it and opens the window.
pub fn request_new(ctx: &egui::Context, name: &str, ndim: usize) {
    ctx.data_mut(|d| {
        let r = d.get_temp_mut_or_default::<Req>(req_id());
        r.create.push((name.to_string(), ndim.clamp(1, 3)));
        r.select = Some(name.to_string());
    });
    set_open(ctx, true);
}

/// Adds a pre-populated [`TableAsset`] to the project (if its name does not already exist), selects it and opens the window.
pub fn request_new_with_data(ctx: &egui::Context, table: TableAsset) {
    let sel = table.name.clone();
    ctx.data_mut(|d| {
        let r = d.get_temp_mut_or_default::<Req>(req_id());
        r.create_tables.push(table);
        r.select = Some(sel);
    });
    set_open(ctx, true);
}

/// Whether [`table_field`] renders a vertically stacked widget (table dropdown above an inline editor)
/// for this component attribute, so callers like the attribute grid can lay it out vertically.
pub fn is_stacked_table_field(comp_kind: &str, key: &str, kind: &ParamKind) -> bool {
    matches!(kind, ParamKind::Func(_, _))
        || (matches!(kind, ParamKind::Text)
            && ((comp_kind == "el_solenoid" && (key == "psi_lut" || key == "force_lut")) || key == "cap_hardening"))
}

/// Where an inline lookup table comes from on a component and how centralizing it links back.
#[derive(Clone, Debug, PartialEq, Eq)]
enum InlineTableKind {
    /// `Value::Func(FnSpec::Table { pts })` on a `ParamKind::Func` attribute; links via `comp.table_links`.
    FuncParam,
    /// `ctl_lut1d` (`inline_x`, `inline_y`); links via `table`.
    CtlLut1d,
    /// `ctl_lut2d` (`inline_x`, `inline_y`, `inline_z`); links via `table`.
    CtlLut2d,
    /// `ctl_lut3d` (`inline_json`); links via `table`.
    CtlLut3d,
    /// `ctl_pid_gs` (`sched_pts` + `kp_pts` / `ki_pts` / `kd_pts`); links via `kp_table` / `ki_table` / `kd_table`.
    CtlPidGs { table_key: &'static str },
    /// `el_solenoid` `psi_lut` / `force_lut` inline JSON; links by storing table name in the attribute.
    SolenoidLut,
    /// `cap_hardening` inline `alpha:p_b, ...` pairs; links by storing table name in `cap_hardening`.
    CapHardening,
}

/// One inline (non-centralized) lookup table discovered on a component of the model.
#[derive(Clone, Debug)]
struct InlineTableSite {
    comp_id: u32,
    comp_name: String,
    comp_kind: String,
    key: String,
    label: String,
    kind: InlineTableKind,
    suggested_base: String,
    preview: TableAsset,
}

#[derive(Clone)]
struct TablesUi {
    selected: Option<usize>,
    /// Selected inline model table site `(comp_id, key)` when previewing an inline lookup.
    selected_inline: Option<(u32, String)>,
    filter: String,
    status: Option<(viewkit::Severity, String)>,
    confirm_delete: Option<usize>,
    paste_text: String,
    paste_open: bool,
    /// dimension of a table created by the CSV import button
    import_dim: usize,
    slice: usize,
    query: [f64; 3],
    name_buf: String,
    name_for: Option<usize>,
    usage_cache: Option<(u64, Vec<String>)>,
    preview_cache: Option<(u64, Vec<[f64; 2]>, Vec<[f64; 2]>)>,
    inline_cache: Option<(u64, Vec<InlineTableSite>)>,
}

impl Default for TablesUi {
    fn default() -> Self {
        TablesUi {
            selected: None,
            selected_inline: None,
            filter: String::new(),
            status: None,
            confirm_delete: None,
            paste_text: String::new(),
            paste_open: false,
            import_dim: 1,
            slice: 0,
            query: [0.0; 3],
            name_buf: String::new(),
            name_for: None,
            usage_cache: None,
            preview_cache: None,
            inline_cache: None,
        }
    }
}

impl TablesUi {
    fn set_ok(&mut self, msg: impl Into<String>) {
        self.status = Some((viewkit::Severity::Success, msg.into()));
    }
    fn set_info(&mut self, msg: impl Into<String>) {
        self.status = Some((viewkit::Severity::Info, msg.into()));
    }
    fn set_err(&mut self, msg: impl Into<String>) {
        self.status = Some((viewkit::Severity::Error, msg.into()));
    }
}

fn is_table_text_param(comp_kind: &str, key: &str) -> bool {
    key == "table"
        || key.ends_with("_table")
        || key == "cap_hardening"
        || (comp_kind == "el_solenoid" && (key == "psi_lut" || key == "force_lut"))
}

fn hash_comp_table_refs(c: &Component, h: &mut impl Hasher) {
    c.id.hash(h);
    c.kind.hash(h);
    c.name.hash(h);
    c.table_links.len().hash(h);
    for (k, v) in &c.table_links {
        k.hash(h);
        v.hash(h);
    }
    for (k, v) in &c.params {
        if is_table_text_param(&c.kind, k) {
            k.hash(h);
            if let Value::Text(s) = v {
                s.hash(h);
            }
        }
    }
}

fn usage_fingerprint(project: &Project, table: &str) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    table.hash(&mut h);
    project.materials.len().hash(&mut h);
    for m in &project.materials {
        m.name.hash(&mut h);
        for t in m.referenced_tables() {
            t.hash(&mut h);
        }
    }
    project.components.len().hash(&mut h);
    for c in &project.components {
        hash_comp_table_refs(c, &mut h);
    }
    project.nav.len().hash(&mut h);
    for f in &project.nav {
        f.def.hash(&mut h);
        f.components.len().hash(&mut h);
        for c in &f.components {
            hash_comp_table_refs(c, &mut h);
        }
    }
    project.subs.len().hash(&mut h);
    for d in &project.subs {
        d.name.hash(&mut h);
        d.components.len().hash(&mut h);
        for c in &d.components {
            hash_comp_table_refs(c, &mut h);
        }
    }
    h.finish()
}

fn inline_sites_fingerprint(project: &Project) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    project.study.kind.key().hash(&mut h);
    project.tables.len().hash(&mut h);
    for t in &project.tables {
        t.name.hash(&mut h);
    }
    project.cases.choice_params.len().hash(&mut h);
    for cp in &project.cases.choice_params {
        cp.name.hash(&mut h);
        cp.values.hash(&mut h);
    }
    project.components.len().hash(&mut h);
    for c in &project.components {
        c.id.hash(&mut h);
        c.kind.hash(&mut h);
        c.name.hash(&mut h);
        c.table_links.len().hash(&mut h);
        for (k, v) in &c.table_links {
            k.hash(&mut h);
            v.hash(&mut h);
        }
        c.params.len().hash(&mut h);
        for (k, v) in &c.params {
            k.hash(&mut h);
            match v {
                Value::Text(s) | Value::Choice(s) | Value::Param(s) => {
                    1u8.hash(&mut h);
                    s.hash(&mut h);
                }
                Value::Bool(b) => {
                    2u8.hash(&mut h);
                    b.hash(&mut h);
                }
                Value::Func(FnSpec::Table { pts }) => {
                    3u8.hash(&mut h);
                    pts.len().hash(&mut h);
                    for p in pts {
                        p[0].to_bits().hash(&mut h);
                        p[1].to_bits().hash(&mut h);
                    }
                }
                Value::Func(f) => {
                    4u8.hash(&mut h);
                    f.variant_key().hash(&mut h);
                }
                _ => {
                    0u8.hash(&mut h);
                }
            }
        }
    }
    h.finish()
}

fn preview_fingerprint(t: &TableAsset) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    t.name.hash(&mut h);
    t.value_unit.hash(&mut h);
    t.interp.label().hash(&mut h);
    t.extrap.label().hash(&mut h);
    if let Some(ax) = t.axes.first() {
        ax.name.hash(&mut h);
        ax.unit.hash(&mut h);
        ax.coords.len().hash(&mut h);
        for &x in &ax.coords {
            x.to_bits().hash(&mut h);
        }
    }
    t.values.len().hash(&mut h);
    for &y in &t.values {
        y.to_bits().hash(&mut h);
    }
    h.finish()
}

// ---------------------------------------------------------------------------------------------
// Inline model lookup table parsing, discovery, and centralization
// ---------------------------------------------------------------------------------------------

fn split_label_unit(s: &str) -> (String, String) {
    let t = s.trim();
    if let Some(open) = t.rfind('[')
        && let Some(close) = t[open + 1..].find(']')
    {
        let name = t[..open].trim().to_string();
        let unit = t[open + 1..open + 1 + close].trim().to_string();
        return (name, if unit == "-" { String::new() } else { unit });
    }
    (t.to_string(), String::new())
}

fn parse_y_unit(s: &str) -> String {
    let t = s.trim();
    if t.is_empty() || t == "-" {
        return String::new();
    }
    let (_, u) = split_label_unit(t);
    if !u.is_empty() { u } else { t.to_string() }
}

fn parse_extrap(s: &str) -> TableExtrap {
    let l = s.trim().to_ascii_lowercase();
    if l.contains("linear") {
        TableExtrap::Linear
    } else if l.contains("error") {
        TableExtrap::Error
    } else {
        TableExtrap::Clamp
    }
}

fn sanitize_table_base(s: &str) -> String {
    let mut clean: String =
        s.trim().chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' }).collect();
    while clean.contains("__") {
        clean = clean.replace("__", "_");
    }
    let clean = clean.trim_matches('_');
    if clean.is_empty() { "table".into() } else { clean.to_string() }
}

fn parse_f64_list(text: &str) -> Option<Vec<f64>> {
    let s = text.trim();
    if s.is_empty() {
        return Some(Vec::new());
    }
    if s.starts_with('[') {
        let v = serde_json::from_str::<Vec<f64>>(s).ok()?;
        return v.iter().all(|x| x.is_finite()).then_some(v);
    }
    let mut out = Vec::new();
    for tok in s.split(|c: char| c == ',' || c == ';' || c.is_whitespace()).filter(|t| !t.is_empty()) {
        let v: f64 = tok.parse().ok()?;
        if !v.is_finite() {
            return None;
        }
        out.push(v);
    }
    Some(out)
}

fn parse_fn_table(name: &str, pts: &[[f64; 2]], x_label: &str, y_unit: &str) -> Option<TableAsset> {
    if pts.len() < 2 {
        return None;
    }
    let mut sorted = pts.to_vec();
    if sorted.iter().any(|p| !p[0].is_finite() || !p[1].is_finite()) {
        return None;
    }
    sorted.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let xs: Vec<f64> = sorted.iter().map(|p| p[0]).collect();
    let ys: Vec<f64> = sorted.iter().map(|p| p[1]).collect();
    let (ax_name_raw, ax_unit) = split_label_unit(x_label);
    let ax_name = if ax_name_raw.is_empty() { "x".to_string() } else { ax_name_raw };
    let val_unit = parse_y_unit(y_unit);
    TableAsset::new_1d(name, ax_name, ax_unit, xs, ys, val_unit, TableInterp::Linear, TableExtrap::Clamp).ok()
}

fn parse_solenoid_lut_table(name: &str, raw: &str, value_unit: &str) -> Option<TableAsset> {
    let trimmed = raw.trim();
    if !trimmed.starts_with('{') {
        return None;
    }
    #[derive(serde::Deserialize)]
    #[serde(untagged)]
    enum SolenoidVals {
        Flat(Vec<f64>),
        Nested(Vec<Vec<f64>>),
    }
    #[derive(serde::Deserialize)]
    struct SolenoidLutDoc {
        i_grid: Vec<f64>,
        x_grid: Vec<f64>,
        vals: SolenoidVals,
    }
    let doc: SolenoidLutDoc = serde_json::from_str(trimmed).ok()?;
    let vals = match doc.vals {
        SolenoidVals::Flat(v) => v,
        SolenoidVals::Nested(rows) => rows.into_iter().flatten().collect(),
    };
    TableAsset::new_2d(
        name,
        TableAxis { name: "i".into(), unit: "A".into(), coords: doc.i_grid },
        TableAxis { name: "x".into(), unit: "m".into(), coords: doc.x_grid },
        vals,
        value_unit,
        TableInterp::Linear,
        TableExtrap::Clamp,
    )
    .ok()
}

fn parse_cap_hardening_table(name: &str, raw: &str) -> Option<TableAsset> {
    let mut pairs: Vec<(f64, f64)> = Vec::new();
    for tok in raw.split(|c: char| c == ',' || c == ';' || c == '\n' || c.is_whitespace()).filter(|t| !t.is_empty()) {
        let (a, b) = tok.split_once(':')?;
        let a: f64 = a.trim().parse().ok()?;
        let b: f64 = b.trim().parse().ok()?;
        if !a.is_finite() || !b.is_finite() {
            return None;
        }
        pairs.push((a, b));
    }
    if pairs.len() < 2 {
        return None;
    }
    pairs.sort_by(|x, y| x.0.total_cmp(&y.0));
    let xs: Vec<f64> = pairs.iter().map(|p| p.0).collect();
    let ys: Vec<f64> = pairs.iter().map(|p| p.1).collect();
    TableAsset::new_1d(name, "alpha", "-", xs, ys, "Pa", TableInterp::Linear, TableExtrap::Linear).ok()
}

fn parse_ctl_lut3d_table(default_name: &str, raw: &str, extrap: TableExtrap) -> Option<TableAsset> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || !trimmed.starts_with('{') {
        return None;
    }
    #[derive(serde::Deserialize)]
    struct Lut3dDoc {
        #[serde(default)]
        name: String,
        axes: Vec<Vec<f64>>,
        values: Vec<f64>,
    }
    if let Ok(doc) = serde_json::from_str::<Lut3dDoc>(trimmed)
        && doc.axes.len() == 3
    {
        let name = if doc.name.trim().is_empty() { default_name.to_string() } else { doc.name.trim().to_string() };
        let ax0 = TableAxis { name: "x".into(), unit: String::new(), coords: doc.axes[0].clone() };
        let ax1 = TableAxis { name: "y".into(), unit: String::new(), coords: doc.axes[1].clone() };
        let ax2 = TableAxis { name: "z".into(), unit: String::new(), coords: doc.axes[2].clone() };
        if let Ok(t) = TableAsset::new_3d(name, ax0, ax1, ax2, doc.values, "", TableInterp::Linear, extrap) {
            return Some(t);
        }
    }
    if let Ok(mut t) = serde_json::from_str::<TableAsset>(trimmed)
        && t.ndim() == 3
        && t.validate().is_ok()
    {
        if t.name.trim().is_empty() {
            t.name = default_name.to_string();
        }
        t.extrap = extrap;
        return Some(t);
    }
    None
}

fn comp_text_param<'a>(c: &'a Component, def: Option<&'static library::CompDef>, key: &str) -> &'a str {
    let v = c.params.get(key).or_else(|| def.and_then(|d| d.param(key)).map(|p| &p.default));
    match v {
        Some(Value::Text(s)) | Some(Value::Choice(s)) => s.as_str(),
        _ => "",
    }
}

/// Scans `project.components` for inline (non-centralized) lookup tables that can be previewed and
/// promoted into `project.tables`.
fn discover_inline_tables(project: &Project) -> Vec<InlineTableSite> {
    let mut out = Vec::new();
    for c in &project.components {
        let def = library::def(&c.kind);
        let comp_slug = sanitize_table_base(&c.name);

        // 1. Any visible ParamKind::Func attribute carrying FnSpec::Table with >= 2 points (not yet in table_links)
        if let Some(d) = def {
            for pd in &d.params {
                let ParamKind::Func(x_label, y_unit) = pd.kind else { continue };
                if c.table_links.contains_key(pd.key) {
                    continue;
                }
                if !pd.visible_in_cases(c, Some(project.study.kind), Some(&project.cases)) {
                    continue;
                }
                let val = c.params.get(pd.key).unwrap_or(&pd.default);
                let Value::Func(FnSpec::Table { pts }) = val else { continue };
                let base = format!("{comp_slug}_{}", pd.key);
                if let Some(preview) = parse_fn_table(&base, pts, x_label, y_unit) {
                    out.push(InlineTableSite {
                        comp_id: c.id,
                        comp_name: c.name.clone(),
                        comp_kind: c.kind.clone(),
                        key: pd.key.to_string(),
                        label: pd.label.to_string(),
                        kind: InlineTableKind::FuncParam,
                        suggested_base: base,
                        preview,
                    });
                }
            }
        }

        // 2. Control lookup tables and gain-scheduled PID
        match c.kind.as_str() {
            "ctl_lut1d" => {
                let tname = comp_text_param(c, def, "table").trim();
                let linked = !tname.is_empty() && omp::materials::find_table(&project.tables, tname).is_some();
                if !linked {
                    let extrap = parse_extrap(comp_text_param(c, def, "extrap"));
                    if let (Some(xs), Some(ys)) = (
                        parse_f64_list(comp_text_param(c, def, "inline_x")),
                        parse_f64_list(comp_text_param(c, def, "inline_y")),
                    ) && xs.len() >= 2
                        && xs.len() == ys.len()
                        && let Ok(preview) =
                            TableAsset::new_1d(&comp_slug, "x", "", xs, ys, "", TableInterp::Linear, extrap)
                    {
                        out.push(InlineTableSite {
                            comp_id: c.id,
                            comp_name: c.name.clone(),
                            comp_kind: c.kind.clone(),
                            key: "table".into(),
                            label: "1D lookup".into(),
                            kind: InlineTableKind::CtlLut1d,
                            suggested_base: comp_slug.clone(),
                            preview,
                        });
                    }
                }
            }
            "ctl_lut2d" => {
                let tname = comp_text_param(c, def, "table").trim();
                let linked = !tname.is_empty() && omp::materials::find_table(&project.tables, tname).is_some();
                if !linked {
                    let extrap = parse_extrap(comp_text_param(c, def, "extrap"));
                    if let (Some(xs), Some(ys), Ok(zmat)) = (
                        parse_f64_list(comp_text_param(c, def, "inline_x")),
                        parse_f64_list(comp_text_param(c, def, "inline_y")),
                        omp::control_blocks::parse_matrix(comp_text_param(c, def, "inline_z")),
                    ) {
                        let zflat: Vec<f64> = zmat.into_iter().flatten().collect();
                        if !xs.is_empty()
                            && !ys.is_empty()
                            && xs.len() * ys.len() >= 2
                            && zflat.len() == xs.len() * ys.len()
                            && let Ok(preview) = TableAsset::new_2d(
                                &comp_slug,
                                TableAxis { name: "x".into(), unit: String::new(), coords: xs },
                                TableAxis { name: "y".into(), unit: String::new(), coords: ys },
                                zflat,
                                "",
                                TableInterp::Linear,
                                extrap,
                            )
                        {
                            out.push(InlineTableSite {
                                comp_id: c.id,
                                comp_name: c.name.clone(),
                                comp_kind: c.kind.clone(),
                                key: "table".into(),
                                label: "2D lookup".into(),
                                kind: InlineTableKind::CtlLut2d,
                                suggested_base: comp_slug.clone(),
                                preview,
                            });
                        }
                    }
                }
            }
            "ctl_lut3d" => {
                let tname = comp_text_param(c, def, "table").trim();
                let linked = !tname.is_empty() && omp::materials::find_table(&project.tables, tname).is_some();
                if !linked {
                    let extrap = parse_extrap(comp_text_param(c, def, "extrap"));
                    let raw = comp_text_param(c, def, "inline_json");
                    if let Some(preview) = parse_ctl_lut3d_table(&comp_slug, raw, extrap) {
                        let base = sanitize_table_base(&preview.name);
                        out.push(InlineTableSite {
                            comp_id: c.id,
                            comp_name: c.name.clone(),
                            comp_kind: c.kind.clone(),
                            key: "table".into(),
                            label: "3D lookup".into(),
                            kind: InlineTableKind::CtlLut3d,
                            suggested_base: base,
                            preview,
                        });
                    }
                }
            }
            "ctl_pid_gs" => {
                if let Some(sched) = parse_f64_list(comp_text_param(c, def, "sched_pts"))
                    && sched.len() >= 2
                {
                    for (table_key, pts_key, label, suffix) in [
                        ("kp_table", "kp_pts", "K_p(s) schedule", "kp"),
                        ("ki_table", "ki_pts", "K_i(s) schedule", "ki"),
                        ("kd_table", "kd_pts", "K_d(s) schedule", "kd"),
                    ] {
                        let tname = comp_text_param(c, def, table_key).trim();
                        let linked = !tname.is_empty() && omp::materials::find_table(&project.tables, tname).is_some();
                        if linked {
                            continue;
                        }
                        if let Some(vals) = parse_f64_list(comp_text_param(c, def, pts_key))
                            && vals.len() == sched.len()
                        {
                            let base = format!("{comp_slug}_{suffix}");
                            if let Ok(preview) = TableAsset::new_1d(
                                &base,
                                "sched",
                                "",
                                sched.clone(),
                                vals,
                                "",
                                TableInterp::Linear,
                                TableExtrap::Clamp,
                            ) {
                                out.push(InlineTableSite {
                                    comp_id: c.id,
                                    comp_name: c.name.clone(),
                                    comp_kind: c.kind.clone(),
                                    key: table_key.into(),
                                    label: label.into(),
                                    kind: InlineTableKind::CtlPidGs { table_key },
                                    suggested_base: base,
                                    preview,
                                });
                            }
                        }
                    }
                }
            }
            "el_solenoid" => {
                for (key, label, unit) in
                    [("psi_lut", "2D Flux LUT ψ(i, x)", "Wb"), ("force_lut", "2D Force LUT F(i, x)", "N")]
                {
                    let raw = comp_text_param(c, def, key).trim();
                    if raw.is_empty() || omp::materials::find_table(&project.tables, raw).is_some() {
                        continue;
                    }
                    let base = format!("{comp_slug}_{key}");
                    if let Some(preview) = parse_solenoid_lut_table(&base, raw, unit) {
                        out.push(InlineTableSite {
                            comp_id: c.id,
                            comp_name: c.name.clone(),
                            comp_kind: c.kind.clone(),
                            key: key.into(),
                            label: label.into(),
                            kind: InlineTableKind::SolenoidLut,
                            suggested_base: base,
                            preview,
                        });
                    }
                }
            }
            _ => {}
        }

        // 3. cap_hardening on any component that defines it
        if let Some(pd) = def.and_then(|d| d.param("cap_hardening")) {
            let plast_uses_cap = c.params.get("plasticity").is_some_and(|v| match v {
                Value::Choice(s) | Value::Text(s) => s.to_ascii_lowercase().contains("cap"),
                _ => false,
            });
            let is_non_default = c.params.get("cap_hardening").is_some_and(|v| v != &pd.default);
            let applies = pd.visible_in_cases(c, Some(project.study.kind), Some(&project.cases))
                || plast_uses_cap
                || is_non_default;
            if applies {
                let raw = comp_text_param(c, def, "cap_hardening").trim();
                if !raw.is_empty() && omp::materials::find_table(&project.tables, raw).is_none() {
                    let base = format!("{comp_slug}_cap_hardening");
                    if let Some(preview) = parse_cap_hardening_table(&base, raw) {
                        out.push(InlineTableSite {
                            comp_id: c.id,
                            comp_name: c.name.clone(),
                            comp_kind: c.kind.clone(),
                            key: "cap_hardening".into(),
                            label: pd.label.to_string(),
                            kind: InlineTableKind::CapHardening,
                            suggested_base: base,
                            preview,
                        });
                    }
                }
            }
        }
    }
    out.sort_by(|a, b| {
        a.comp_name
            .to_lowercase()
            .cmp(&b.comp_name.to_lowercase())
            .then_with(|| a.label.to_lowercase().cmp(&b.label.to_lowercase()))
            .then_with(|| a.key.cmp(&b.key))
    });
    out
}

fn cached_inline_sites(st: &mut TablesUi, project: &Project) -> Vec<InlineTableSite> {
    let fp = inline_sites_fingerprint(project);
    match &st.inline_cache {
        Some((k, list)) if *k == fp => list.clone(),
        _ => {
            let list = discover_inline_tables(project);
            st.inline_cache = Some((fp, list.clone()));
            list
        }
    }
}

/// Promotes one discovered inline table site into a centralized [`TableAsset`] in `project.tables`
/// and links the owning component to the newly created table.
fn centralize_inline_site(project: &mut Project, site: &InlineTableSite) -> Option<(usize, String)> {
    let ci = project.components.iter().position(|c| c.id == site.comp_id)?;
    let name = omp::materials::unique_table_name(&project.tables, &site.suggested_base);
    let mut table = site.preview.clone();
    table.name = name.clone();
    if table.description.trim().is_empty() {
        table.description = format!("Centralized from {} ({}.{})", site.comp_name, site.comp_kind, site.key);
    }
    let fn_copy = table.to_fn_spec_1d();
    project.tables.push(table);
    let idx = project.tables.len() - 1;
    let comp = &mut project.components[ci];
    match site.kind {
        InlineTableKind::FuncParam => {
            comp.table_links.insert(site.key.clone(), name.clone());
            if let Some(f) = fn_copy {
                comp.params.insert(site.key.clone(), Value::Func(f));
            }
        }
        InlineTableKind::CtlLut1d | InlineTableKind::CtlLut2d | InlineTableKind::CtlLut3d => {
            comp.params.insert("table".to_string(), Value::Text(name.clone()));
        }
        InlineTableKind::CtlPidGs { table_key } => {
            comp.params.insert(table_key.to_string(), Value::Text(name.clone()));
        }
        InlineTableKind::SolenoidLut => {
            comp.params.insert(site.key.clone(), Value::Text(name.clone()));
        }
        InlineTableKind::CapHardening => {
            comp.params.insert("cap_hardening".to_string(), Value::Text(name.clone()));
        }
    }
    Some((idx, name))
}

/// A new table with a small default content.
fn default_table(name: &str, ndim: usize) -> TableAsset {
    let ax = |n: &str| TableAxis { name: n.into(), unit: String::new(), coords: vec![0.0, 1.0] };
    let (axes, len) = match ndim {
        1 => (vec![ax("x")], 2),
        2 => (vec![ax("x"), ax("y")], 4),
        _ => (vec![ax("x"), ax("y"), ax("z")], 8),
    };
    let values = if ndim == 1 { vec![0.0, 1.0] } else { vec![0.0; len] };
    TableAsset {
        name: name.into(),
        description: String::new(),
        axes,
        values,
        value_unit: String::new(),
        interp: TableInterp::Linear,
        extrap: TableExtrap::Clamp,
    }
}

fn dims_text(t: &TableAsset) -> String {
    t.axes.iter().map(|a| a.coords.len().to_string()).collect::<Vec<_>>().join("×")
}

/// Inserts a slab after index `after` of `axis` (coordinate between the neighbours, values copied from `after`).
fn insert_along(t: &mut TableAsset, axis: usize, after: usize) {
    let n = t.axes[axis].coords.len();
    if n == 0 {
        return;
    }
    let after = after.min(n - 1);
    let inner: usize = t.axes[axis + 1..].iter().map(|a| a.coords.len()).product();
    let outer: usize = t.axes[..axis].iter().map(|a| a.coords.len()).product();
    let mut nv = Vec::with_capacity(outer * (n + 1) * inner);
    for o in 0..outer {
        for k in 0..=n {
            let src = if k <= after {
                k
            } else if k == after + 1 {
                after
            } else {
                k - 1
            };
            let base = (o * n + src) * inner;
            nv.extend_from_slice(&t.values[base..base + inner]);
        }
    }
    let c = &mut t.axes[axis].coords;
    let nc = if after + 1 < n {
        0.5 * (c[after] + c[after + 1])
    } else {
        c[n - 1] + if n > 1 { c[n - 1] - c[n - 2] } else { 1.0 }
    };
    c.insert(after + 1, nc);
    t.values = nv;
}

/// Removes slab `at` of `axis` (at least one stays).
fn remove_along(t: &mut TableAsset, axis: usize, at: usize) {
    let n = t.axes[axis].coords.len();
    if n <= 1 || at >= n {
        return;
    }
    let inner: usize = t.axes[axis + 1..].iter().map(|a| a.coords.len()).product();
    let outer: usize = t.axes[..axis].iter().map(|a| a.coords.len()).product();
    let mut nv = Vec::with_capacity(outer * (n - 1) * inner);
    for o in 0..outer {
        for k in 0..n {
            if k != at {
                let base = (o * n + k) * inner;
                nv.extend_from_slice(&t.values[base..base + inner]);
            }
        }
    }
    t.axes[axis].coords.remove(at);
    t.values = nv;
}

/// Parses CSV text into a table of dimension `ndim` (1: x, y columns; 2: matrix with the column axis in the first
/// row; 3: x, y, z, value columns).
fn parse_by_dim(name: &str, text: &str, ndim: usize, interp: TableInterp) -> Result<TableAsset, String> {
    match ndim {
        1 => TableAsset::from_csv_1d(name, text, 0, 1, interp),
        2 => TableAsset::from_csv_2d_grid(name, text, "x", "", "y", "", "", interp),
        _ => TableAsset::from_csv_scattered(name, text, &[0, 1, 2], 3, "", interp),
    }
}

/// Replaces the data of `t` by `new` keeping name, description, units, interpolation and the axis names that the
/// CSV did not name.
fn replace_data(t: &mut TableAsset, new: TableAsset) {
    let default_name = |n: &str| n.is_empty() || matches!(n, "x" | "y" | "z" | "x0" | "x1" | "x2");
    let old_axes = std::mem::take(&mut t.axes);
    t.axes = new.axes;
    for (k, ax) in t.axes.iter_mut().enumerate() {
        if let Some(o) = old_axes.get(k)
            && default_name(&ax.name)
        {
            ax.name = o.name.clone();
            if ax.unit.is_empty() {
                ax.unit = o.unit.clone();
            }
        }
    }
    t.values = new.values;
    if t.value_unit.is_empty() {
        t.value_unit = new.value_unit;
    }
}

/// Tables of the project sorted by name (indices).
fn sorted_indices(tables: &[TableAsset]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..tables.len()).collect();
    idx.sort_by_key(|&i| tables[i].name.to_lowercase());
    idx
}

fn comp_uses_table(c: &Component, table: &str) -> bool {
    c.table_links.values().any(|n| n.trim().eq_ignore_ascii_case(table))
        || c.params.iter().any(|(k, v)| {
            is_table_text_param(&c.kind, k) && matches!(v, Value::Text(s) if s.trim().eq_ignore_ascii_case(table))
        })
}

fn rename_table_in_comp(c: &mut Component, old: &str, new: &str) {
    for n in c.table_links.values_mut() {
        if n.trim().eq_ignore_ascii_case(old) {
            *n = new.to_string();
        }
    }
    for (k, v) in c.params.iter_mut() {
        if is_table_text_param(&c.kind, k)
            && let Value::Text(s) = v
            && s.trim().eq_ignore_ascii_case(old)
        {
            *s = new.to_string();
        }
    }
}

/// Where a table is used: material properties and attributes of components (including subassemblies).
fn usage(project: &Project, table: &str) -> Vec<String> {
    let mut out = Vec::new();
    for m in &project.materials {
        if m.referenced_tables().iter().any(|t| t.eq_ignore_ascii_case(table)) {
            out.push(format!("material {}", m.name));
        }
    }
    let open: BTreeSet<&str> = project.nav.iter().map(|f| f.def.as_str()).collect();
    for c in &project.components {
        if comp_uses_table(c, table) {
            out.push(format!("{} ({})", c.name, c.kind));
        }
    }
    for f in &project.nav {
        for c in &f.components {
            if comp_uses_table(c, table) {
                out.push(format!("{} ({})", c.name, c.kind));
            }
        }
    }
    for d in &project.subs {
        if !open.contains(d.name.as_str()) {
            for c in &d.components {
                if comp_uses_table(c, table) {
                    out.push(format!("{}/{} ({})", d.name, c.name, c.kind));
                }
            }
        }
    }
    out
}

/// Renames a table and every reference to it (material laws, B(H) table, component attributes, and subassemblies).
fn rename_table(project: &mut Project, old: &str, new: &str) {
    use omp::materials::PropLaw;
    fn fix(l: &mut PropLaw, old: &str, new: &str) {
        if let PropLaw::Table1D { table, .. } | PropLaw::Table2D { table, .. } = l
            && table.eq_ignore_ascii_case(old)
        {
            *table = new.to_string();
        }
    }
    for m in &mut project.materials {
        for s in m.property_slots_mut() {
            fix(s.law, old, new);
        }
        for l in [&mut m.yield_stress, &mut m.hardening_modulus, &mut m.br_remanence, &mut m.n_refractive]
            .into_iter()
            .flatten()
        {
            fix(l, old, new);
        }
        if let Some(a) = &mut m.k_th_ortho {
            for l in a.iter_mut() {
                fix(l, old, new);
            }
        }
        if let Some(o) = &mut m.orthotropic {
            for l in [
                &mut o.e1,
                &mut o.e2,
                &mut o.e3,
                &mut o.g12,
                &mut o.g23,
                &mut o.g13,
                &mut o.nu12,
                &mut o.nu23,
                &mut o.nu13,
            ] {
                fix(l, old, new);
            }
        }
        if let Some(t) = &mut m.bh_table
            && t.eq_ignore_ascii_case(old)
        {
            *t = new.to_string();
        }
    }
    for c in &mut project.components {
        rename_table_in_comp(c, old, new);
    }
    for f in &mut project.nav {
        for c in &mut f.components {
            rename_table_in_comp(c, old, new);
        }
    }
    for d in &mut project.subs {
        for c in &mut d.components {
            rename_table_in_comp(c, old, new);
        }
    }
    if let Some(t) = project.tables.iter_mut().find(|t| t.name.eq_ignore_ascii_case(old)) {
        t.name = new.to_string();
    }
}

fn apply_requests(ctx: &egui::Context, project: &mut Project, st: &mut TablesUi) -> bool {
    let mut changed = false;
    if let Some(r) = ctx.data_mut(|d| d.remove_temp::<Req>(req_id())) {
        for (name, ndim) in r.create {
            if omp::materials::find_table(&project.tables, &name).is_none() {
                project.tables.push(default_table(&name, ndim));
                st.inline_cache = None;
                st.usage_cache = None;
                changed = true;
            }
        }
        for t in r.create_tables {
            if omp::materials::find_table(&project.tables, &t.name).is_none() {
                project.tables.push(t);
                st.inline_cache = None;
                st.usage_cache = None;
                changed = true;
            }
        }
        if let Some(sel) = r.select
            && let Some(i) = project.tables.iter().position(|t| t.name.eq_ignore_ascii_case(&sel))
        {
            st.selected = Some(i);
            st.selected_inline = None;
            st.name_for = None;
            st.confirm_delete = None;
        }
    }
    changed
}

/// Renders the Tables editor inline (for modal sheets or embedded containers) and handles queued
/// [`request_open`] / [`request_new`] / [`request_new_with_data`] calls. True when the project changed.
pub fn show_contents(ui: &mut egui::Ui, doc_id: u64, project: &mut Project) -> bool {
    let sid = state_id(doc_id);
    let mut st = ui.ctx().data_mut(|d| d.remove_temp::<TablesUi>(sid)).unwrap_or_default();
    let mut changed = apply_requests(ui.ctx(), project, &mut st);
    changed |= window_body(ui, &mut st, project);
    ui.ctx().data_mut(|d| d.insert_temp(sid, st));
    changed
}

/// Draws the Tables window (a window of its own where the backend allows) and handles requests made through
/// [`request_open`] / [`request_new`] / [`request_new_with_data`]. True when the project changed.
pub fn show(ctx: &egui::Context, doc_id: u64, project: &mut Project) -> bool {
    let mut open = is_open(ctx);
    if !open {
        return false;
    }
    let mut changed = false;
    detach::native_window(
        ctx,
        "tables_window",
        "Tables — lookup tables and tabular inputs",
        [940.0, 640.0],
        &mut open,
        |ui| {
            changed |= show_contents(ui, doc_id, project);
        },
    );
    if open != is_open(ctx) {
        ctx.data_mut(|d| d.insert_temp(open_id(), open));
    }
    changed
}

fn ensure_table_selection(st: &mut TablesUi, project: &Project) {
    if let Some(i) = st.selected
        && i >= project.tables.len()
    {
        st.selected = None;
    }
    if let Some((cid, key)) = st.selected_inline.clone() {
        let sites = cached_inline_sites(st, project);
        if !sites.iter().any(|s| s.comp_id == cid && s.key == key) {
            st.selected_inline = None;
        }
    }
    if st.selected.is_none() && st.selected_inline.is_none() {
        let sorted = sorted_indices(&project.tables);
        if let Some(&first) = sorted.first() {
            st.selected = Some(first);
            st.name_for = None;
        } else {
            let sites = cached_inline_sites(st, project);
            if let Some(first) = sites.first() {
                st.selected_inline = Some((first.comp_id, first.key.clone()));
                st.slice = 0;
            }
        }
    }
}

fn window_body(ui: &mut egui::Ui, st: &mut TablesUi, project: &mut Project) -> bool {
    let mut changed = false;
    ensure_table_selection(st, project);
    egui::Panel::left("tables_win_list").default_size(270.0).resizable(true).show(ui, |ui| {
        changed |= list_panel(ui, st, project);
    });
    ensure_table_selection(st, project);
    egui::ScrollArea::vertical().id_salt("tables_win_editor").show(ui, |ui| {
        changed |= editor_panel(ui, st, project);
    });
    changed
}

fn list_panel(ui: &mut egui::Ui, st: &mut TablesUi, project: &mut Project) -> bool {
    let mut changed = false;
    let dark = ui.visuals().dark_mode;
    let inline_sites = cached_inline_sites(st, project);
    ui.label(RichText::new(format!("Tables ({})", project.tables.len())).strong());
    viewkit::search_box(ui, ui.scope_id().with("tables_filter"), &mut st.filter, "Filter by name…", None);
    ui.horizontal_wrapped(|ui| {
        for (n, label) in [(1usize, "+ 1D"), (2, "+ 2D"), (3, "+ 3D")] {
            if ui.button(label).on_hover_text(format!("New {n}D table")).clicked() {
                let name = omp::materials::unique_table_name(&project.tables, &format!("table_{n}d"));
                project.tables.push(default_table(&name, n));
                st.selected = Some(project.tables.len() - 1);
                st.selected_inline = None;
                st.name_for = None;
                st.confirm_delete = None;
                st.inline_cache = None;
                changed = true;
            }
        }
    });
    ui.horizontal_wrapped(|ui| {
        if ui.button("Import CSV…").on_hover_text("Create a table from a CSV / TSV file").clicked()
            && let Some(path) = rfd::FileDialog::new().add_filter("CSV", &["csv", "txt", "tsv", "dat"]).pick_file()
        {
            match std::fs::read_to_string(&path) {
                Ok(text) => {
                    let stem =
                        path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "imported".into());
                    let name = omp::materials::unique_table_name(&project.tables, &stem);
                    match parse_by_dim(&name, &text, st.import_dim, TableInterp::Linear) {
                        Ok(t) => {
                            st.set_ok(format!("Imported {}D table '{}' ({})", t.ndim(), t.name, dims_text(&t)));
                            project.tables.push(t);
                            st.selected = Some(project.tables.len() - 1);
                            st.selected_inline = None;
                            st.name_for = None;
                            st.confirm_delete = None;
                            st.inline_cache = None;
                            changed = true;
                        }
                        Err(e) => st.set_err(format!("CSV import error: {e}")),
                    }
                }
                Err(e) => st.set_err(format!("Cannot read file: {e}")),
            }
        }
        ui.label(RichText::new("as").small().weak());
        super::viewkit::segmented(ui, &mut st.import_dim, &[(1, "1D"), (2, "2D"), (3, "3D")]);
    });
    ui.label(
        RichText::new("1D: x,y columns · 2D: matrix, column axis in row 1 · 3D: x,y,z,value columns").small().weak(),
    );
    if let Some((sev, msg)) = &st.status
        && materials_editor::dismiss_banner(ui, *sev, msg)
    {
        st.status = None;
    }
    ui.separator();
    let q = st.filter.trim().to_lowercase();
    let mut remove: Option<usize> = None;
    let mut dup: Option<usize> = None;
    let mut centralize_all = false;
    let mut centralize_one: Option<(u32, String)> = None;
    let footer_h = if st.confirm_delete.is_some() { 86.0 } else { 34.0 };
    egui::ScrollArea::vertical().id_salt("tables_win_list_scroll").max_height((ui.available_height() - footer_h).max(60.0)).show(ui, |ui| {
        if project.tables.is_empty() {
            let msg = if inline_sites.is_empty() {
                "No tables yet. Create one with + 1D / 2D / 3D, import a CSV, or pick \"New table…\" in an attribute."
            } else {
                "No centralized tables yet. Centralize an inline table below or create one above."
            };
            ui.label(RichText::new(msg).small().weak());
        }
        for i in sorted_indices(&project.tables) {
            let t = &project.tables[i];
            if !q.is_empty() && !t.name.to_lowercase().contains(&q) {
                continue;
            }
            let sel = st.selected == Some(i);
            if ui.selectable_label(sel, format!("{}  [{}D {}]", t.name, t.ndim(), dims_text(t))).clicked() {
                st.selected = Some(i);
                st.selected_inline = None;
                st.name_for = None;
                st.confirm_delete = None;
                st.status = None;
            }
        }
        if !inline_sites.is_empty() {
            ui.add_space(6.0);
            ui.separator();
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(format!("Model inline tables ({})", inline_sites.len())).strong());
                if ui
                    .small_button("Centralize all")
                    .on_hover_text("Promote every inline lookup in this model into a centralized table and link its owning component")
                    .clicked()
                {
                    centralize_all = true;
                }
            });
            for site in &inline_sites {
                if !q.is_empty()
                    && !site.comp_name.to_lowercase().contains(&q)
                    && !site.label.to_lowercase().contains(&q)
                    && !site.key.to_lowercase().contains(&q)
                    && !site.comp_kind.to_lowercase().contains(&q)
                {
                    continue;
                }
                let sel = st.selected.is_none()
                    && st.selected_inline.as_ref().is_some_and(|(cid, k)| *cid == site.comp_id && k == &site.key);
                let text = format!("{} · {}  [{}D {}]", site.comp_name, site.label, site.preview.ndim(), dims_text(&site.preview));
                let tip = format!(
                    "{} ({}) · {} [{}D {}]\nClick to preview or Centralize to move into Tables.",
                    site.comp_name,
                    site.comp_kind,
                    site.label,
                    site.preview.ndim(),
                    dims_text(&site.preview)
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .small_button("Centralize")
                        .on_hover_text("Promote into Tables and link this component")
                        .clicked()
                    {
                        centralize_one = Some((site.comp_id, site.key.clone()));
                    }
                    ui.with_layout(egui::Layout::left_to_right(egui::Align::Center).with_main_wrap(false), |ui| {
                        let resp = ui.add(egui::Button::selectable(sel, text).truncate()).on_hover_text(tip);
                        if resp.clicked() {
                            st.selected = None;
                            st.selected_inline = Some((site.comp_id, site.key.clone()));
                            st.name_for = None;
                            st.confirm_delete = None;
                            st.status = None;
                            st.slice = 0;
                        }
                    });
                });
            }
        }
    });
    if let Some(ci) = st.confirm_delete {
        if ci < project.tables.len() {
            let refs = usage(project, &project.tables[ci].name);
            viewkit::status_banner(
                ui,
                viewkit::Severity::Warn,
                &format!("'{}' is referenced by {}. Delete anyway?", project.tables[ci].name, refs.join(", ")),
            );
            ui.horizontal_wrapped(|ui| {
                let err_bg = theme::solid_error_bg(dark);
                if ui
                    .add(egui::Button::new(RichText::new("Confirm delete").color(theme::on_solid(err_bg))).fill(err_bg))
                    .clicked()
                {
                    remove = Some(ci);
                    st.confirm_delete = None;
                }
                if ui.button("Cancel").clicked() {
                    st.confirm_delete = None;
                }
            });
        } else {
            st.confirm_delete = None;
        }
    }
    ui.horizontal_wrapped(|ui| {
        let has = st.selected.is_some();
        if ui.add_enabled(has, egui::Button::new("Duplicate")).on_disabled_hover_text("Select a table first").clicked()
        {
            dup = st.selected;
            st.confirm_delete = None;
        }
        if ui
            .add_enabled(has, egui::Button::new("Delete"))
            .on_hover_text("Delete the selected table")
            .on_disabled_hover_text("Select a table first")
            .clicked()
            && let Some(i) = st.selected
            && i < project.tables.len()
        {
            if usage(project, &project.tables[i].name).is_empty() {
                remove = Some(i);
            } else {
                st.confirm_delete = Some(i);
            }
        }
    });
    if centralize_all {
        let mut count = 0usize;
        let mut first_idx: Option<usize> = None;
        for site in &inline_sites {
            if let Some((idx, _)) = centralize_inline_site(project, site) {
                if first_idx.is_none() {
                    first_idx = Some(idx);
                }
                count += 1;
            }
        }
        if count > 0 {
            if let Some(idx) = first_idx {
                st.selected = Some(idx);
            }
            st.selected_inline = None;
            st.name_for = None;
            st.confirm_delete = None;
            st.usage_cache = None;
            st.inline_cache = None;
            st.set_ok(format!(
                "Centralized {count} inline table{} and linked their components",
                if count == 1 { "" } else { "s" }
            ));
            changed = true;
        }
    } else if let Some((cid, key)) = centralize_one
        && let Some(site) = inline_sites.iter().find(|s| s.comp_id == cid && s.key == key)
        && let Some((idx, name)) = centralize_inline_site(project, site)
    {
        st.selected = Some(idx);
        st.selected_inline = None;
        st.name_for = None;
        st.confirm_delete = None;
        st.usage_cache = None;
        st.inline_cache = None;
        st.set_ok(format!("Centralized '{name}' from {} ({})", site.comp_name, site.label));
        changed = true;
    }
    if let Some(i) = dup {
        let mut t = project.tables[i].clone();
        t.name = omp::materials::unique_table_name(&project.tables, &format!("{}_copy", t.name));
        project.tables.push(t);
        st.selected = Some(project.tables.len() - 1);
        st.selected_inline = None;
        st.name_for = None;
        st.usage_cache = None;
        st.inline_cache = None;
        changed = true;
    }
    if let Some(i) = remove {
        let name = project.tables[i].name.clone();
        project.tables.remove(i);
        st.selected = None;
        st.name_for = None;
        st.usage_cache = None;
        st.preview_cache = None;
        st.inline_cache = None;
        st.set_info(format!("Deleted table '{name}'"));
        changed = true;
    }
    changed
}

fn editor_panel(ui: &mut egui::Ui, st: &mut TablesUi, project: &mut Project) -> bool {
    let mut changed = false;
    let Some(ti) = st.selected.filter(|&i| i < project.tables.len()) else {
        if let Some((cid, key)) = st.selected_inline.clone() {
            let sites = cached_inline_sites(st, project);
            if let Some(site) = sites.into_iter().find(|s| s.comp_id == cid && s.key == key) {
                return inline_preview_panel(ui, st, project, &site);
            }
            st.selected_inline = None;
        }
        if viewkit::empty_state_cta(
            ui,
            icons::views::TABLE,
            "No tables in this model",
            "Create a 1D, 2D, or 3D lookup table or import CSV data to share across components and materials.",
            Some("+ Add 1D table"),
        ) {
            let name = omp::materials::unique_table_name(&project.tables, "table_1d");
            project.tables.push(default_table(&name, 1));
            st.selected = Some(project.tables.len() - 1);
            st.selected_inline = None;
            st.name_for = None;
            st.confirm_delete = None;
            st.inline_cache = None;
            return true;
        }
        return false;
    };
    let dark = ui.visuals().dark_mode;
    let u_fp = usage_fingerprint(project, &project.tables[ti].name);
    let used_by = match &st.usage_cache {
        Some((fp, list)) if *fp == u_fp => list.clone(),
        _ => {
            let list = usage(project, &project.tables[ti].name);
            st.usage_cache = Some((u_fp, list.clone()));
            list
        }
    };
    let mut rename: Option<(String, String)> = None;
    if st.name_for != Some(ti) {
        st.name_buf = project.tables[ti].name.clone();
        st.name_for = Some(ti);
        st.query = [0.0; 3];
        for (k, ax) in project.tables[ti].axes.iter().enumerate().take(3) {
            if let (Some(&lo), Some(&hi)) = (ax.coords.first(), ax.coords.last()) {
                st.query[k] = 0.5 * (lo + hi);
            }
        }
        st.slice = 0;
    }
    {
        let others_taken =
            |name: &str| project.tables.iter().enumerate().any(|(i, t)| i != ti && t.name.eq_ignore_ascii_case(name));
        ui.horizontal_wrapped(|ui| {
            ui.label("Name");
            let cur = project.tables[ti].name.clone();
            let id = ui.make_persistent_id(("tables_win_rename", ti));
            let (r, renamed) = viewkit::rename_field(ui, id, &mut st.name_buf, &cur, 200.0);
            if let Some(nb) = renamed {
                if nb.is_empty() || others_taken(&nb) {
                    st.set_err(format!("Name '{nb}' is empty or already used"));
                    st.name_buf = cur;
                } else {
                    rename = Some((cur, nb));
                }
            }
            r.on_hover_text("Press Enter to rename. References in materials and attributes follow.");
            if used_by.is_empty() {
                ui.label(RichText::new("not used").small().weak());
            } else {
                ui.label(RichText::new(format!("used by {}", used_by.join(", "))).small().weak());
            }
        });
    }
    if let Some((old, new)) = rename {
        rename_table(project, &old, &new);
        st.name_buf = new;
        st.usage_cache = None;
        st.inline_cache = None;
        changed = true;
    }
    let t = &mut project.tables[ti];
    ui.horizontal_wrapped(|ui| {
        ui.label("Description");
        let w = (ui.available_width() - 8.0).clamp(120.0, 380.0);
        changed |= ui.add(egui::TextEdit::singleline(&mut t.description).desired_width(w)).changed();
    });
    ui.horizontal_wrapped(|ui| {
        ui.label("Interpolation");
        let prev = t.interp;
        egui::ComboBox::from_id_salt("tables_win_interp").selected_text(t.interp.label()).show_ui(ui, |ui| {
            for m in TableInterp::ALL {
                ui.selectable_value(&mut t.interp, m, m.label());
            }
        });
        changed |= t.interp != prev;
        ui.label("Outside the axes");
        let prev = t.extrap;
        egui::ComboBox::from_id_salt("tables_win_extrap").selected_text(t.extrap.label()).show_ui(ui, |ui| {
            for e in TableExtrap::ALL {
                ui.selectable_value(&mut t.extrap, e, e.label());
            }
        });
        changed |= t.extrap != prev;
        ui.label("Value unit");
        changed |= ui.add(egui::TextEdit::singleline(&mut t.value_unit).desired_width(70.0)).changed();
    });
    egui::Grid::new("tables_win_axes").num_columns(4).spacing([8.0, 4.0]).show(ui, |ui| {
        for (k, ax) in t.axes.iter_mut().enumerate() {
            ui.label(RichText::new(format!("Axis {}", k + 1)).small());
            changed |=
                ui.add(egui::TextEdit::singleline(&mut ax.name).desired_width(110.0).hint_text("name")).changed();
            changed |= ui.add(egui::TextEdit::singleline(&mut ax.unit).desired_width(70.0).hint_text("unit")).changed();
            ui.label(RichText::new(format!("{} points", ax.coords.len())).small().weak());
            ui.end_row();
        }
    });
    match t.validate() {
        Ok(()) => {}
        Err(e) => {
            ui.colored_label(theme::error(dark), e);
        }
    }
    ui.separator();

    // data exchange
    ui.horizontal_wrapped(|ui| {
        if ui
            .button("Paste CSV…")
            .on_hover_text("Paste CSV text (for example copied from a spreadsheet) to replace the data")
            .clicked()
        {
            st.paste_open = !st.paste_open;
        }
        if ui.button("Import CSV…").on_hover_text("Replace the data with the contents of a CSV file").clicked()
            && let Some(path) = rfd::FileDialog::new().add_filter("CSV", &["csv", "txt", "tsv", "dat"]).pick_file()
        {
            match std::fs::read_to_string(&path) {
                Ok(text) => match parse_by_dim(&t.name, &text, t.ndim(), t.interp) {
                    Ok(new) => {
                        replace_data(t, new);
                        st.set_ok(format!("Imported {}", path.display()));
                        changed = true;
                    }
                    Err(e) => st.set_err(format!("CSV import error: {e}")),
                },
                Err(e) => st.set_err(format!("Cannot read file: {e}")),
            }
        }
        if ui.button("Export CSV…").clicked()
            && let Some(path) = viewkit::save_dialog("CSV", &["csv"], format!("{}.csv", t.name))
        {
            match std::fs::write(&path, t.to_csv()) {
                Ok(()) => st.set_ok(format!("Saved {}", path.display())),
                Err(e) => st.set_err(format!("Save failed: {e}")),
            }
        }
        if ui.button("Copy CSV").on_hover_text("Copy the table as CSV text to the clipboard").clicked() {
            ui.ctx().copy_text(t.to_csv());
            st.set_info("Copied to clipboard");
        }
    });
    if st.paste_open {
        let hint = format!("Paste the CSV here ({}+V), then press Apply.", super::viewkit::cmd_key());
        ui.label(RichText::new(hint).small().weak());
        ui.add(
            egui::TextEdit::multiline(&mut st.paste_text).code_editor().desired_rows(6).desired_width(f32::INFINITY),
        );
        ui.horizontal(|ui| {
            if ui.button("Apply").clicked() {
                match parse_by_dim(&t.name, &st.paste_text, t.ndim(), t.interp) {
                    Ok(new) => {
                        replace_data(t, new);
                        st.paste_open = false;
                        st.paste_text.clear();
                        st.set_ok("Data replaced from pasted text");
                        changed = true;
                    }
                    Err(e) => st.set_err(format!("Paste error: {e}")),
                }
            }
            if ui.button("Cancel").clicked() {
                st.paste_open = false;
            }
        });
    }
    ui.separator();

    // grid editor
    ui.label(RichText::new("Data").strong());
    match t.ndim() {
        1 => changed |= grid_1d(ui, t),
        2 => {
            let n1 = t.axes[1].coords.len();
            changed |= grid_2d(ui, t, 0, 1, 0, n1, 1);
        }
        _ => {
            let (n0, n1, n2) = (t.axes[0].coords.len(), t.axes[1].coords.len(), t.axes[2].coords.len());
            st.slice = st.slice.min(n0.saturating_sub(1));
            ui.horizontal_wrapped(|ui| {
                ui.label(format!("Slice along {} (axis 1):", t.axes[0].name));
                ui.add(egui::Slider::new(&mut st.slice, 0..=n0.saturating_sub(1)));
                ui.label(format!("{} = ", t.axes[0].name));
                changed |=
                    numfield::bounded_sci(ui, &mut t.axes[0].coords[st.slice], f64::NEG_INFINITY, f64::INFINITY, 0.01)
                        .changed();
                if viewkit::row_action(ui, icons::ui::PLUS, "Insert a slice after this one").clicked() {
                    insert_along(t, 0, st.slice);
                    st.slice += 1;
                    changed = true;
                } else if delete_action(ui, n0 > 1, "Delete this slice").clicked() {
                    remove_along(t, 0, st.slice);
                    changed = true;
                }
            });
            let n0_now = t.axes[0].coords.len();
            st.slice = st.slice.min(n0_now.saturating_sub(1));
            if t.axes[0].coords.len() == n0 && t.values.len() == n0 * n1 * n2 {
                changed |= grid_2d(ui, t, 1, 2, st.slice * n1 * n2, n2, 1);
            }
        }
    }
    ui.separator();

    // preview
    ui.label(RichText::new("Preview").strong());
    match t.ndim() {
        1 => preview_1d(ui, st, t),
        2 => heat_map(ui, t, 1, 2, 0, t.axes[1].coords.len(), 1, 0),
        _ => {
            let (n1, n2) = (t.axes[1].coords.len(), t.axes[2].coords.len());
            let sl = st.slice.min(t.axes[0].coords.len().saturating_sub(1));
            heat_map(ui, t, 1, 2, sl * n1 * n2, n2, 1, sl);
        }
    }
    ui.separator();

    // live query
    ui.label(RichText::new("Live query").strong());
    let nd = t.ndim().min(3);
    for k in 0..nd {
        let ax = &t.axes[k];
        let span =
            (ax.coords.last().copied().unwrap_or(1.0) - ax.coords.first().copied().unwrap_or(0.0)).abs().max(1e-6);
        ui.horizontal_wrapped(|ui| {
            ui.label(format!("{} [{}]", ax.name, ax.unit));
            numfield::bounded_sci(ui, &mut st.query[k], f64::NEG_INFINITY, f64::INFINITY, span * 0.01);
        });
    }
    match t.eval(&st.query[..nd]) {
        Ok(v) => {
            ui.label(
                RichText::new(format!("= {} {}", omp::model::fmt_sci(v), t.value_unit))
                    .strong()
                    .color(theme::success(dark)),
            );
            if let Ok(g) = t.grad(&st.query[..nd]) {
                let s: Vec<String> = g
                    .iter()
                    .enumerate()
                    .map(|(k, g)| format!("∂/∂{} = {}", t.axes[k].name, omp::model::fmt_sci(*g)))
                    .collect();
                ui.label(RichText::new(s.join(" · ")).small().monospace().weak());
            }
        }
        Err(e) => {
            ui.colored_label(theme::error(dark), e);
        }
    }
    changed
}

/// Delete button of a table row, column or slice; the last one cannot be removed.
fn delete_action(ui: &mut egui::Ui, enabled: bool, tip: &str) -> egui::Response {
    ui.add_enabled_ui(enabled, |ui| viewkit::row_action(ui, icons::ui::TRASH, tip))
        .inner
        .on_disabled_hover_text("A table keeps at least one entry along each axis")
}

/// Editable x / y list of a 1D table.
fn grid_1d(ui: &mut egui::Ui, t: &mut TableAsset) -> bool {
    let mut changed = false;
    let n = t.axes[0].coords.len();
    let mut ins: Option<usize> = None;
    let mut del: Option<usize> = None;
    let hx = format!("{} [{}]", t.axes[0].name, t.axes[0].unit);
    let hy = format!("value [{}]", t.value_unit);
    // Horizontal-only ScrollArea avoids trapping vertical wheel scroll inside the outer editor ScrollArea.
    egui::ScrollArea::horizontal().id_salt("tables_win_grid1d").show(ui, |ui| {
        egui::Grid::new("tables_win_grid1d_g").num_columns(4).striped(true).spacing([8.0, 3.0]).show(ui, |ui| {
            ui.label(RichText::new("#").small().weak());
            ui.label(RichText::new(hx).small().strong());
            ui.label(RichText::new(hy).small().strong());
            ui.label("");
            ui.end_row();
            for r in 0..n {
                ui.label(RichText::new(format!("{}", r + 1)).small().weak());
                let x = t.axes[0].coords[r];
                changed |= numfield::bounded_sci(
                    ui,
                    &mut t.axes[0].coords[r],
                    f64::NEG_INFINITY,
                    f64::INFINITY,
                    (x.abs() * 0.01).max(1e-4),
                )
                .changed();
                let v = t.values[r];
                changed |= numfield::bounded_sci(
                    ui,
                    &mut t.values[r],
                    f64::NEG_INFINITY,
                    f64::INFINITY,
                    (v.abs() * 0.01).max(1e-4),
                )
                .changed();
                ui.horizontal(|ui| {
                    if viewkit::row_action(ui, icons::ui::PLUS, "Insert a row after this one").clicked() {
                        ins = Some(r);
                    }
                    if delete_action(ui, n > 1, "Delete this row").clicked() {
                        del = Some(r);
                    }
                });
                ui.end_row();
            }
        });
    });
    if let Some(r) = ins {
        insert_along(t, 0, r);
        changed = true;
    } else if let Some(r) = del {
        remove_along(t, 0, r);
        changed = true;
    }
    changed
}

/// Editable matrix: rows follow axis `ra`, columns axis `ca`; the value of (r, c) is
/// `values[base + r * rs + c * cs]` (the whole table for 2D, one slice for 3D).
fn grid_2d(ui: &mut egui::Ui, t: &mut TableAsset, ra: usize, ca: usize, base: usize, rs: usize, cs: usize) -> bool {
    let mut changed = false;
    let (nr, nc) = (t.axes[ra].coords.len(), t.axes[ca].coords.len());
    let mut ins_r: Option<usize> = None;
    let mut del_r: Option<usize> = None;
    let mut ins_c: Option<usize> = None;
    let mut del_c: Option<usize> = None;
    let corner = format!("{} ↓ / {} →", t.axes[ra].name, t.axes[ca].name);
    // Horizontal-only ScrollArea prevents nested vertical wheel-scroll trap inside the editor ScrollArea.
    egui::ScrollArea::horizontal().id_salt(("tables_win_grid2d", ra)).show(ui, |ui| {
        egui::Grid::new(("tables_win_grid2d_g", ra)).striped(true).spacing([6.0, 3.0]).show(ui, |ui| {
            // column controls
            ui.label("");
            for c in 0..nc {
                ui.horizontal(|ui| {
                    if viewkit::row_action(ui, icons::ui::PLUS, "Insert a column after this one").clicked() {
                        ins_c = Some(c);
                    }
                    if delete_action(ui, nc > 1, "Delete this column").clicked() {
                        del_c = Some(c);
                    }
                });
            }
            ui.label("");
            ui.end_row();
            // column axis coordinates
            ui.label(RichText::new(corner).small().weak());
            for c in 0..nc {
                let x = t.axes[ca].coords[c];
                changed |= numfield::bounded_sci(
                    ui,
                    &mut t.axes[ca].coords[c],
                    f64::NEG_INFINITY,
                    f64::INFINITY,
                    (x.abs() * 0.01).max(1e-4),
                )
                .changed();
            }
            ui.label("");
            ui.end_row();
            for r in 0..nr {
                let x = t.axes[ra].coords[r];
                changed |= numfield::bounded_sci(
                    ui,
                    &mut t.axes[ra].coords[r],
                    f64::NEG_INFINITY,
                    f64::INFINITY,
                    (x.abs() * 0.01).max(1e-4),
                )
                .changed();
                for c in 0..nc {
                    let i = base + r * rs + c * cs;
                    if i < t.values.len() {
                        let v = t.values[i];
                        changed |= numfield::bounded_sci(
                            ui,
                            &mut t.values[i],
                            f64::NEG_INFINITY,
                            f64::INFINITY,
                            (v.abs() * 0.01).max(1e-4),
                        )
                        .changed();
                    } else {
                        ui.label("");
                    }
                }
                ui.horizontal(|ui| {
                    if viewkit::row_action(ui, icons::ui::PLUS, "Insert a row after this one").clicked() {
                        ins_r = Some(r);
                    }
                    if delete_action(ui, nr > 1, "Delete this row").clicked() {
                        del_r = Some(r);
                    }
                });
                ui.end_row();
            }
        });
    });
    if let Some(r) = ins_r {
        insert_along(t, ra, r);
        changed = true;
    } else if let Some(r) = del_r {
        remove_along(t, ra, r);
        changed = true;
    } else if let Some(c) = ins_c {
        insert_along(t, ca, c);
        changed = true;
    } else if let Some(c) = del_c {
        remove_along(t, ca, c);
        changed = true;
    }
    changed
}

/// Curve of a 1D table with its grid points (sampled points cached by table fingerprint).
fn preview_1d(ui: &mut egui::Ui, st: &mut TablesUi, t: &TableAsset) {
    let xs = &t.axes[0].coords;
    let (Some(&lo), Some(&hi)) = (xs.first(), xs.last()) else { return };
    if t.validate().is_err() {
        ui.label(RichText::new("Fix the data errors to see the preview.").small().weak());
        return;
    }
    let fp = preview_fingerprint(t);
    let (curve, pts) = match &st.preview_cache {
        Some((k, c, p)) if *k == fp => (c.clone(), p.clone()),
        _ => {
            let n = 160;
            let curve: Vec<[f64; 2]> = (0..=n)
                .filter_map(|k| {
                    let x = lo + (hi - lo) * k as f64 / n as f64;
                    t.eval_1d(x).ok().map(|y| [x, y])
                })
                .collect();
            let pts: Vec<[f64; 2]> = xs.iter().zip(&t.values).map(|(&x, &y)| [x, y]).collect();
            st.preview_cache = Some((fp, curve.clone(), pts.clone()));
            (curve, pts)
        }
    };
    let dark = ui.visuals().dark_mode;
    let name = t.name.clone();
    viewkit::plot(("tables_win_plot", t.name.as_str())).height(220.0).show(ui, |pu| {
        pu.line(Line::new(name.clone(), PlotPoints::from(curve)).color(theme::series_line(0, dark)).width(1.8));
        pu.points(
            Points::new(format!("{name} (grid)"), PlotPoints::from(pts)).color(theme::series_line(1, dark)).radius(3.0),
        );
    });
    ui.label(
        RichText::new(format!("x: {} [{}]   y: [{}]", t.axes[0].name, t.axes[0].unit, t.value_unit)).small().weak(),
    );
}

/// Heat map of the grid values of a 2D table (or one slice of a 3D table): one cell per grid node.
fn heat_map(ui: &mut egui::Ui, t: &TableAsset, ra: usize, ca: usize, base: usize, rs: usize, cs: usize, slice: usize) {
    // for 2D tables rows are axis 0 and columns axis 1 (the arguments say axis 1 / 2 for 3D slices)
    let (ra, ca) = if t.ndim() == 2 { (0, 1) } else { (ra, ca) };
    let (nr, nc) = (t.axes[ra].coords.len(), t.axes[ca].coords.len());
    let vals: Vec<f64> = (0..nr)
        .flat_map(|r| (0..nc).map(move |c| (r, c)))
        .filter_map(|(r, c)| t.values.get(base + r * rs + c * cs).copied())
        .collect();
    if vals.is_empty() {
        return;
    }
    let lo = vals.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let span = (hi - lo).max(1e-300);
    let w = ui.available_width().min(560.0).max(120.0);
    let h = 220.0f32;
    let (resp, painter) = ui.allocate_painter(egui::vec2(w, h), egui::Sense::hover());
    let rect = resp.rect;
    let (cw, ch) = (rect.width() / nc as f32, rect.height() / nr as f32);
    for r in 0..nr {
        for c in 0..nc {
            let Some(&v) = t.values.get(base + r * rs + c * cs) else { continue };
            let col = super::view3d::colormap(((v - lo) / span) as f32);
            // row 0 at the bottom, like a plot
            let min = egui::pos2(rect.left() + c as f32 * cw, rect.bottom() - (r + 1) as f32 * ch);
            painter.rect_filled(egui::Rect::from_min_size(min, egui::vec2(cw, ch)), 0.0, col);
        }
    }
    if let Some(p) = resp.hover_pos() {
        let c = (((p.x - rect.left()) / cw) as usize).min(nc - 1);
        let r = (((rect.bottom() - p.y) / ch) as usize).min(nr - 1);
        if let Some(&v) = t.values.get(base + r * rs + c * cs) {
            resp.on_hover_text(format!(
                "{} = {}, {} = {}: {} {}",
                t.axes[ra].name,
                omp::model::fmt_sci(t.axes[ra].coords[r]),
                t.axes[ca].name,
                omp::model::fmt_sci(t.axes[ca].coords[c]),
                omp::model::fmt_sci(v),
                t.value_unit
            ));
        }
    }
    let slice_txt = if t.ndim() == 3 {
        format!(
            " (slice {} of {} = {})",
            slice + 1,
            t.axes[0].name,
            omp::model::fmt_sci(t.axes[0].coords.get(slice).copied().unwrap_or(0.0))
        )
    } else {
        String::new()
    };
    ui.label(
        RichText::new(format!(
            "rows (up): {} [{}] · columns (right): {} [{}]{} · color: {} .. {} {}",
            t.axes[ra].name,
            t.axes[ra].unit,
            t.axes[ca].name,
            t.axes[ca].unit,
            slice_txt,
            omp::model::fmt_sci(lo),
            omp::model::fmt_sci(hi),
            t.value_unit
        ))
        .small()
        .weak(),
    );
}

/// Read-only preview of an inline component lookup table, with a prominent button to centralize it
/// into `project.tables` and link the owning component.
fn inline_preview_panel(ui: &mut egui::Ui, st: &mut TablesUi, project: &mut Project, site: &InlineTableSite) -> bool {
    let dark = ui.visuals().dark_mode;
    let t = &site.preview;
    let mut centralize_now = false;
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new(format!("{} · {}", site.comp_name, site.label)).strong().size(15.0));
        ui.label(
            RichText::new(format!("({}) · inline {}D [{}]", site.comp_kind, t.ndim(), dims_text(t))).small().weak(),
        );
    });
    ui.add_space(4.0);
    ui.horizontal_wrapped(|ui| {
        let acc = theme::solid_accent_bg(dark);
        if ui
            .add(
                egui::Button::new(RichText::new("Centralize into Tables").strong().color(theme::on_solid(acc)))
                    .fill(acc),
            )
            .on_hover_text(
                "Create a centralized TableAsset with this data, link the component to it, and open the grid editor",
            )
            .clicked()
        {
            centralize_now = true;
        }
        if ui.button("Copy CSV").on_hover_text("Copy this inline table as CSV text").clicked() {
            ui.ctx().copy_text(t.to_csv());
            st.set_info("Copied inline table CSV to clipboard");
        }
    });
    if centralize_now && let Some((idx, name)) = centralize_inline_site(project, site) {
        st.selected = Some(idx);
        st.selected_inline = None;
        st.name_for = None;
        st.confirm_delete = None;
        st.usage_cache = None;
        st.inline_cache = None;
        st.set_ok(format!("Centralized '{name}' and linked {}", site.comp_name));
        return true;
    }
    ui.add_space(4.0);
    viewkit::status_banner(
        ui,
        viewkit::Severity::Info,
        &format!(
            "Stored inline on '{}' ({}.{}). Centralize it into Tables to edit values in the grid, import/export CSV, or share it across components.",
            site.comp_name, site.comp_kind, site.key
        ),
    );
    ui.separator();

    // Metadata summary
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new(format!("Interpolation: {}", t.interp.label())).small());
        ui.label(RichText::new("·").small().weak());
        ui.label(RichText::new(format!("Extrapolation: {}", t.extrap.label())).small());
        if !t.value_unit.is_empty() {
            ui.label(RichText::new("·").small().weak());
            ui.label(RichText::new(format!("Value unit: {}", t.value_unit)).small());
        }
    });
    for (k, ax) in t.axes.iter().enumerate() {
        let u = if ax.unit.is_empty() { String::new() } else { format!(" [{}]", ax.unit) };
        let range = match (ax.coords.first(), ax.coords.last()) {
            (Some(&lo), Some(&hi)) => format!(" ({} .. {})", omp::model::fmt_sci(lo), omp::model::fmt_sci(hi)),
            _ => String::new(),
        };
        ui.label(
            RichText::new(format!("Axis {}: {}{} — {} points{}", k + 1, ax.name, u, ax.coords.len(), range))
                .small()
                .weak(),
        );
    }
    ui.separator();

    // Preview plot / heat map
    ui.label(RichText::new("Preview").strong());
    match t.ndim() {
        1 => preview_1d(ui, st, t),
        2 => heat_map(ui, t, 1, 2, 0, t.axes[1].coords.len(), 1, 0),
        _ => {
            let n0 = t.axes[0].coords.len();
            let (n1, n2) = (t.axes[1].coords.len(), t.axes[2].coords.len());
            st.slice = st.slice.min(n0.saturating_sub(1));
            ui.horizontal_wrapped(|ui| {
                ui.label(format!("Slice along {} (axis 1):", t.axes[0].name));
                ui.add(egui::Slider::new(&mut st.slice, 0..=n0.saturating_sub(1)));
                if let Some(&v0) = t.axes[0].coords.get(st.slice) {
                    ui.label(RichText::new(format!("{} = {}", t.axes[0].name, omp::model::fmt_sci(v0))).small().weak());
                }
            });
            heat_map(ui, t, 1, 2, st.slice * n1 * n2, n2, 1, st.slice);
        }
    }
    ui.separator();

    // Compact read-only data preview (bounded for large grids)
    ui.label(RichText::new("Data (read-only preview)").strong());
    const MAX_PREVIEW_ROWS: usize = 40;
    const MAX_PREVIEW_COLS: usize = 16;
    match t.ndim() {
        1 => {
            let n = t.axes[0].coords.len();
            let show_n = n.min(MAX_PREVIEW_ROWS);
            let hx = format!("{} [{}]", t.axes[0].name, t.axes[0].unit);
            let hy = format!("value [{}]", t.value_unit);
            egui::ScrollArea::horizontal().id_salt(("tables_inline_prev1d", site.comp_id, site.key.as_str())).show(
                ui,
                |ui| {
                    egui::Grid::new(("tables_inline_prev1d_g", site.comp_id, site.key.as_str()))
                        .num_columns(3)
                        .striped(true)
                        .spacing([12.0, 3.0])
                        .show(ui, |ui| {
                            ui.label(RichText::new("#").small().weak());
                            ui.label(RichText::new(hx).small().strong());
                            ui.label(RichText::new(hy).small().strong());
                            ui.end_row();
                            for r in 0..show_n {
                                ui.label(RichText::new(format!("{}", r + 1)).small().weak());
                                ui.label(RichText::new(omp::model::fmt_sci(t.axes[0].coords[r])).monospace().small());
                                ui.label(RichText::new(omp::model::fmt_sci(t.values[r])).monospace().small());
                                ui.end_row();
                            }
                        });
                },
            );
            if n > show_n {
                ui.label(
                    RichText::new(format!(
                        "Showing first {show_n} of {n} points. Centralize into Tables to view and edit all rows."
                    ))
                    .small()
                    .weak(),
                );
            }
        }
        2 | 3 => {
            let (ra, ca, base, rs) = if t.ndim() == 2 {
                (0, 1, 0, t.axes[1].coords.len())
            } else {
                let n1 = t.axes[1].coords.len();
                let n2 = t.axes[2].coords.len();
                let sl = st.slice.min(t.axes[0].coords.len().saturating_sub(1));
                (1, 2, sl * n1 * n2, n2)
            };
            let (nr, nc) = (t.axes[ra].coords.len(), t.axes[ca].coords.len());
            let show_r = nr.min(MAX_PREVIEW_ROWS);
            let show_c = nc.min(MAX_PREVIEW_COLS);
            let corner = format!("{} ↓ / {} →", t.axes[ra].name, t.axes[ca].name);
            egui::ScrollArea::horizontal().id_salt(("tables_inline_prev2d", site.comp_id, site.key.as_str())).show(
                ui,
                |ui| {
                    egui::Grid::new(("tables_inline_prev2d_g", site.comp_id, site.key.as_str()))
                        .striped(true)
                        .spacing([8.0, 3.0])
                        .show(ui, |ui| {
                            ui.label(RichText::new(corner).small().weak());
                            for c in 0..show_c {
                                ui.label(
                                    RichText::new(omp::model::fmt_sci(t.axes[ca].coords[c]))
                                        .small()
                                        .strong()
                                        .monospace(),
                                );
                            }
                            ui.end_row();
                            for r in 0..show_r {
                                ui.label(
                                    RichText::new(omp::model::fmt_sci(t.axes[ra].coords[r]))
                                        .small()
                                        .strong()
                                        .monospace(),
                                );
                                for c in 0..show_c {
                                    let txt = t
                                        .values
                                        .get(base + r * rs + c)
                                        .map(|&v| omp::model::fmt_sci(v))
                                        .unwrap_or_default();
                                    ui.label(RichText::new(txt).monospace().small());
                                }
                                ui.end_row();
                            }
                        });
                },
            );
            if nr > show_r || nc > show_c {
                ui.label(
                    RichText::new(format!(
                        "Showing {show_r}×{show_c} of {nr}×{nc} entries. Centralize into Tables to inspect and edit the full grid."
                    ))
                    .small()
                    .weak(),
                );
            }
        }
        _ => {}
    }
    false
}

/// Attribute widget for table-valued attributes of components: a dropdown of the compatible tables of the
/// project (matching dimension) with "New table…", optional "Centralize inline…", and an "Edit…" / "Tables…"
/// button. Handles the table-name text attributes of the lookup-table blocks (`table`, `*_table`) completely,
/// puts a table picker above the LUT text attributes of the solenoid (`psi_lut`, `force_lut`: 2D table or JSON),
/// above `cap_hardening` (1D table or `alpha:p_b` pairs), and above function attributes (the attribute follows
/// the table through `links`, see `Component::table_links`). Everything else is drawn by `plain`.
/// Returns true when the value or a link changed.
pub fn table_field(
    ui: &mut egui::Ui,
    id: &str,
    project: &mut Project,
    comp_kind: &str,
    key: &str,
    kind: &ParamKind,
    val: &mut Value,
    links: &mut std::collections::BTreeMap<String, String>,
    plain: impl FnOnce(&mut egui::Ui, &mut Value) -> bool,
) -> bool {
    let help = omp::docs::param_help(comp_kind, key);
    let is_name_field = matches!(kind, ParamKind::Text)
        && library::is_kind_family(comp_kind, "control")
        && (key == "table" || key.ends_with("_table"));
    if is_name_field {
        let ndim = match comp_kind {
            "ctl_lut2d" => 2,
            "ctl_lut3d" => 3,
            _ => 1,
        };
        return name_dropdown(ui, id, project, comp_kind, key, ndim, val, &help);
    }
    if matches!(kind, ParamKind::Text) && comp_kind == "el_solenoid" && (key == "psi_lut" || key == "force_lut") {
        let mut changed = false;
        ui.vertical(|ui| {
            changed |= name_dropdown(ui, id, project, comp_kind, key, 2, val, &help);
            let is_ref = matches!(&*val, Value::Text(s) if omp::materials::find_table(&project.tables, s).is_some());
            if !is_ref {
                changed |= plain(ui, val);
            }
        });
        return changed;
    }
    if matches!(kind, ParamKind::Text) && key == "cap_hardening" {
        let mut changed = false;
        ui.vertical(|ui| {
            changed |= name_dropdown(ui, id, project, comp_kind, key, 1, val, &help);
            let is_ref = matches!(&*val, Value::Text(s) if omp::materials::find_table(&project.tables, s).is_some());
            if !is_ref {
                changed |= plain(ui, val);
            }
        });
        return changed;
    }
    if let ParamKind::Func(x_label, y_unit) = kind
        && !matches!(val, Value::Param(_))
    {
        let mut changed = false;
        ui.vertical(|ui| {
            changed |= func_picker(ui, id, project, key, x_label, y_unit, val, links, &help);
            if !links.contains_key(key) {
                changed |= plain(ui, val);
            }
        });
        return changed;
    }
    plain(ui, val)
}

fn name_dropdown(
    ui: &mut egui::Ui,
    id: &str,
    project: &mut Project,
    comp_kind: &str,
    key: &str,
    ndim: usize,
    val: &mut Value,
    help: &str,
) -> bool {
    let text = match &*val {
        Value::Text(s) | Value::Choice(s) => s.trim().to_string(),
        _ => String::new(),
    };
    let is_existing_table = !text.is_empty() && omp::materials::find_table(&project.tables, &text).is_some();
    // Inline JSON (solenoid LUT) or inline x:y pairs (cap_hardening) count as "no table" rather than a missing name.
    let inline_json = !is_existing_table && (text.starts_with('{') || text.starts_with('['));
    let inline_cap = !is_existing_table
        && key == "cap_hardening"
        && (text.contains(':') || text.contains(',') || text.contains(';'));
    let has_inline = inline_json || inline_cap;
    let mut name = if has_inline { String::new() } else { text.clone() };
    let base = if key == "table" { format!("lut_{ndim}d") } else { key.to_string() };
    let build_inline = || -> Option<TableAsset> {
        if comp_kind == "el_solenoid" && (key == "psi_lut" || key == "force_lut") && inline_json {
            let unit = if key == "psi_lut" { "Wb" } else { "N" };
            parse_solenoid_lut_table(&base, &text, unit)
        } else if key == "cap_hardening" && inline_cap {
            parse_cap_hardening_table(&base, &text)
        } else {
            None
        }
    };
    if table_picker_inner(
        ui,
        id,
        TablesRef::Mut(&mut project.tables),
        ndim,
        &base,
        true,
        &mut name,
        has_inline,
        help,
        build_inline,
    ) {
        if name.is_empty() && has_inline {
            return false;
        }
        *val = Value::Text(name);
        return true;
    }
    false
}

/// Dropdown of the tables of dimension `ndim` (sorted by name) with "New table…" (a table called after `base` is
/// created and the Tables window opens) and an "Edit…" / "Tables…" button so the Tables window is always reachable.
/// `name` is the selected table name; with `allow_none` an empty name ("no table: inline values") can be chosen.
/// True when `name` changed.
enum TablesRef<'a> {
    Ro(&'a [TableAsset]),
    Mut(&'a mut Vec<TableAsset>),
}

impl TablesRef<'_> {
    fn as_slice(&self) -> &[TableAsset] {
        match self {
            TablesRef::Ro(s) => s,
            TablesRef::Mut(v) => v.as_slice(),
        }
    }
}

pub fn table_picker(
    ui: &mut egui::Ui,
    id: &str,
    tables: &[TableAsset],
    ndim: usize,
    base: &str,
    allow_none: bool,
    name: &mut String,
) -> bool {
    table_picker_inner(ui, id, TablesRef::Ro(tables), ndim, base, allow_none, name, false, "", || None)
}

fn table_picker_inner(
    ui: &mut egui::Ui,
    id: &str,
    mut tables_ref: TablesRef<'_>,
    ndim: usize,
    base: &str,
    allow_none: bool,
    name: &mut String,
    may_centralize_inline: bool,
    help: &str,
    build_inline: impl FnOnce() -> Option<TableAsset>,
) -> bool {
    let mut changed = false;
    let cur = name.trim().to_string();
    let found = omp::materials::find_table(tables_ref.as_slice(), &cur).is_some();
    let none_label = if allow_none { "(none: inline values)" } else { "(select a table)" };
    let shown = if cur.is_empty() {
        none_label.to_string()
    } else if found {
        cur.clone()
    } else {
        format!("{cur} (missing)")
    };
    let mut open_edit = false;
    let mut open_tables = false;
    let mut new_table = false;
    let mut centralize_asset: Option<TableAsset> = None;
    let mut build_inline = Some(build_inline);
    ui.horizontal_wrapped(|ui| {
        let w = (ui.available_width() - 62.0).clamp(90.0, 200.0);
        let tip = if help.is_empty() {
            format!(
                "Select a centralized {ndim}D table asset from the Tables window (or leave empty to use inline values)."
            )
        } else {
            help.to_string()
        };
        let combo = egui::ComboBox::from_id_salt(format!("{id}_tbl")).selected_text(shown).width(w).show_ui(ui, |ui| {
            if allow_none && ui.selectable_label(cur.is_empty(), none_label).clicked() {
                name.clear();
                changed = true;
            }
            let mut list: Vec<&TableAsset> = tables_ref.as_slice().iter().filter(|t| t.ndim() == ndim).collect();
            list.sort_by_key(|t| t.name.to_lowercase());
            if list.is_empty() {
                ui.label(RichText::new(format!("No {ndim}D tables in this model")).small().weak());
            }
            for t in list {
                if ui
                    .selectable_label(t.name.eq_ignore_ascii_case(&cur), format!("{}  [{}]", t.name, dims_text(t)))
                    .clicked()
                {
                    *name = t.name.clone();
                    changed = true;
                }
            }
            ui.separator();
            if may_centralize_inline
                && let Some(builder) = build_inline.take()
                && let Some(asset) = builder()
                && ui
                    .button("Centralize inline…")
                    .on_hover_text("Promote the current inline table data into Tables and open the Tables window")
                    .clicked()
            {
                centralize_asset = Some(asset);
                ui.close();
            }
            if ui.button("New table…").on_hover_text("Create a table and open the Tables window").clicked() {
                new_table = true;
                ui.close();
            }
        });
        super::props::attach_help(combo.response, &tip);
        if found {
            if ui.small_button("Edit…").on_hover_text("Open this table in the Tables window").clicked() {
                open_edit = true;
            }
        } else if ui.small_button("Tables…").on_hover_text("Open the Tables window").clicked() {
            open_tables = true;
        }
    });
    if let Some(mut asset) = centralize_asset {
        let n = omp::materials::unique_table_name(tables_ref.as_slice(), base);
        asset.name = n.clone();
        match &mut tables_ref {
            TablesRef::Mut(tmut) => {
                tmut.push(asset);
                request_open(ui.ctx(), Some(&n));
            }
            TablesRef::Ro(_) => {
                request_new_with_data(ui.ctx(), asset);
            }
        }
        *name = n;
        changed = true;
    } else if new_table {
        let n = omp::materials::unique_table_name(tables_ref.as_slice(), base);
        match &mut tables_ref {
            TablesRef::Mut(tmut) => {
                tmut.push(default_table(&n, ndim));
                request_open(ui.ctx(), Some(&n));
            }
            TablesRef::Ro(_) => {
                request_new(ui.ctx(), &n, ndim);
            }
        }
        *name = n;
        changed = true;
    }
    if open_edit {
        request_open(ui.ctx(), Some(cur.as_str()));
    } else if open_tables {
        request_open(ui.ctx(), None);
    }
    changed
}

/// Table picker above a function attribute: the attribute follows the chosen 1D table (`links`) or is an inline curve.
fn func_picker(
    ui: &mut egui::Ui,
    id: &str,
    project: &mut Project,
    key: &str,
    x_label: &str,
    y_unit: &str,
    val: &mut Value,
    links: &mut std::collections::BTreeMap<String, String>,
    help: &str,
) -> bool {
    let mut changed = false;
    let mut new_table = false;
    let mut centralize_asset: Option<TableAsset> = None;
    let mut open_edit: Option<String> = None;
    let mut open_tables = false;
    let linked = links.get(key).cloned();
    let found = linked.as_ref().is_some_and(|n| omp::materials::find_table(&project.tables, n).is_some());
    let link_tip = if help.is_empty() {
        "Keep this curve as an editable inline function, or link it to a centralized 1D table asset so table edits update this attribute automatically.".to_string()
    } else {
        format!("{help}\n\nKeep this curve as an editable inline function, or link it to a centralized 1D table asset.")
    };
    ui.horizontal_wrapped(|ui| {
        let lbl = ui.label(RichText::new("table").small().weak());
        super::props::attach_help(lbl, &link_tip);
        let shown = match &linked {
            Some(n) if found => format!("linked: {n}"),
            Some(n) => format!("linked: {n} (missing)"),
            None => "inline curve".to_string(),
        };
        let w = (ui.available_width() - 62.0).clamp(90.0, 170.0);
        let combo =
            egui::ComboBox::from_id_salt(format!("{id}_fromtbl")).selected_text(shown).width(w).show_ui(ui, |ui| {
                if ui
                    .selectable_label(linked.is_none(), "inline curve")
                    .on_hover_text("Keep the current points as an editable curve of this component")
                    .clicked()
                    && linked.is_some()
                {
                    links.remove(key);
                    changed = true;
                }
                let mut ones: Vec<&TableAsset> = project.tables.iter().filter(|t| t.ndim() == 1).collect();
                ones.sort_by_key(|t| t.name.to_lowercase());
                if ones.is_empty() {
                    ui.label(RichText::new("No 1D tables in this model").small().weak());
                }
                for t in ones {
                    if ui
                        .selectable_label(linked.as_deref().is_some_and(|n| n.eq_ignore_ascii_case(&t.name)), &t.name)
                        .on_hover_text("Follow this table: later edits of the table apply to this attribute")
                        .clicked()
                        && let Some(f) = t.to_fn_spec_1d()
                    {
                        links.insert(key.to_string(), t.name.clone());
                        *val = Value::Func(f);
                        changed = true;
                    }
                }
                ui.separator();
                if linked.is_none()
                    && let Value::Func(FnSpec::Table { pts }) = &*val
                    && pts.len() >= 2
                    && let Some(asset) = parse_fn_table(key, pts, x_label, y_unit)
                    && ui
                        .button("Centralize inline…")
                        .on_hover_text(
                            "Promote these inline table points into a centralized 1D table and open the Tables window",
                        )
                        .clicked()
                {
                    centralize_asset = Some(asset);
                    ui.close();
                }
                if ui
                    .button("New table…")
                    .on_hover_text("Create a 1D table (opens the Tables window) and follow it")
                    .clicked()
                {
                    new_table = true;
                    ui.close();
                }
            });
        super::props::attach_help(combo.response, &link_tip);
        if found {
            if let Some(n) = &linked
                && ui.small_button("Edit…").on_hover_text("Open this table in the Tables window").clicked()
            {
                open_edit = Some(n.clone());
            }
        } else if ui.small_button("Tables…").on_hover_text("Open the Tables window").clicked() {
            open_tables = true;
        }
    });
    if let Some(n) = &linked
        && found
    {
        if let Some(t) = omp::materials::find_table(&project.tables, n)
            && let Some(f) = t.to_fn_spec_1d()
            && Value::Func(f.clone()) != *val
        {
            // keep the shown copy in step with the table
            *val = Value::Func(f);
            changed = true;
        }
        ui.label(
            RichText::new(format!("follows table '{n}' ({} points); edit it in the Tables window", val_points(val)))
                .small()
                .weak(),
        );
    }
    if let Some(mut asset) = centralize_asset {
        let name = omp::materials::unique_table_name(&project.tables, key);
        asset.name = name.clone();
        project.tables.push(asset);
        request_open(ui.ctx(), Some(&name));
        links.insert(key.to_string(), name);
        changed = true;
    } else if new_table {
        let name = omp::materials::unique_table_name(&project.tables, key);
        project.tables.push(default_table(&name, 1));
        request_open(ui.ctx(), Some(&name));
        links.insert(key.to_string(), name);
        changed = true;
    }
    if let Some(n) = open_edit {
        request_open(ui.ctx(), Some(n.as_str()));
    } else if open_tables {
        request_open(ui.ctx(), None);
    }
    changed
}

fn val_points(v: &Value) -> usize {
    match v {
        Value::Func(omp::model::FnSpec::Table { pts }) => pts.len(),
        _ => 0,
    }
}
