//! Dedicated window for lookup tables and other tabular inputs (`TableAsset`, 1D / 2D / 3D): the list of the
//! model's tables, a grid editor (rows / columns, CSV paste / import / export), a plot or heat map preview,
//! axis names and units, the interpolation method. Opened from the toolbar and from the table dropdowns of
//! the attribute editor ([`table_field`]); other code reaches it through [`request_open`] / [`request_new`]
//! (egui memory), so no window state has to be threaded through the app.

use super::{detach, numfield, theme, viewkit};
use eframe::egui::{self, RichText};
use egui_plot::{Line, PlotPoints, Points};
use omp::library::ParamKind;
use omp::materials::{TableAsset, TableAxis, TableExtrap, TableInterp};
use omp::model::{Project, Value};
use std::hash::{Hash, Hasher};

fn open_id() -> egui::Id {
    egui::Id::unique("omp_tables_window_open")
}

fn state_id(project: &Project) -> egui::Id {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    project.name.hash(&mut h);
    project.components.len().hash(&mut h);
    for c in project.components.iter().take(4) {
        c.id.hash(&mut h);
        c.kind.hash(&mut h);
    }
    egui::Id::unique(("omp_tables_window_state", h.finish()))
}

fn req_id() -> egui::Id {
    egui::Id::unique("omp_tables_window_request")
}

/// Requests made from other parts of the app, handled by [`show`] on the next frame.
#[derive(Clone, Default)]
struct Req {
    select: Option<String>,
    /// tables to create: (name, dimension)
    create: Vec<(String, usize)>,
}

/// Whether the Tables window is open.
pub fn is_open(ctx: &egui::Context) -> bool {
    ctx.data(|d| d.get_temp::<bool>(open_id())).unwrap_or(false)
}

pub fn set_open(ctx: &egui::Context, open: bool) {
    ctx.data_mut(|d| d.insert_temp(open_id(), open));
    ctx.request_repaint();
}

/// Opens the window, optionally selecting the table `select`.
pub fn request_open(ctx: &egui::Context, select: Option<&str>) {
    ctx.data_mut(|d| {
        let r = d.get_temp_mut_or_default::<Req>(req_id());
        if let Some(s) = select {
            r.select = Some(s.to_string());
        }
    });
    set_open(ctx, true);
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

#[derive(Clone)]
struct TablesUi {
    selected: Option<usize>,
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
}

impl Default for TablesUi {
    fn default() -> Self {
        TablesUi {
            selected: None,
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

fn usage_fingerprint(project: &Project, table: &str) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    table.hash(&mut h);
    project.materials.len().hash(&mut h);
    for m in &project.materials {
        m.name.hash(&mut h);
        m.bh_table.hash(&mut h);
    }
    project.components.len().hash(&mut h);
    for c in &project.components {
        c.id.hash(&mut h);
        c.name.hash(&mut h);
        for (k, v) in &c.params {
            if k == "table" || k.ends_with("_table") {
                k.hash(&mut h);
                if let Value::Text(s) = v {
                    s.hash(&mut h);
                }
            }
        }
    }
    h.finish()
}

fn preview_fingerprint(t: &TableAsset) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    t.name.hash(&mut h);
    t.interp.label().hash(&mut h);
    t.extrap.label().hash(&mut h);
    if let Some(ax) = t.axes.first() {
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

/// A new table with a small default content.
fn default_table(name: &str, ndim: usize) -> TableAsset {
    let ax = |n: &str| TableAxis { name: n.into(), unit: String::new(), coords: vec![0.0, 1.0] };
    let (axes, len) = match ndim {
        1 => (vec![ax("x")], 2),
        2 => (vec![ax("x"), ax("y")], 4),
        _ => (vec![ax("x"), ax("y"), ax("z")], 8),
    };
    let values = if ndim == 1 { vec![0.0, 1.0] } else { vec![0.0; len] };
    TableAsset { name: name.into(), description: String::new(), axes, values, value_unit: String::new(), interp: TableInterp::Linear, extrap: TableExtrap::Clamp }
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

/// Where a table is used: material properties and attributes of components (`name (kind)`).
fn usage(project: &Project, table: &str) -> Vec<String> {
    let mut out = Vec::new();
    for m in &project.materials {
        if m.referenced_tables().iter().any(|t| t.eq_ignore_ascii_case(table)) {
            out.push(format!("material {}", m.name));
        }
    }
    for c in &project.components {
        let uses = c.params.iter().any(|(k, v)| (k == "table" || k.ends_with("_table")) && matches!(v, Value::Text(s) if s.trim().eq_ignore_ascii_case(table)));
        if uses {
            out.push(format!("{} ({})", c.name, c.kind));
        }
    }
    out
}

/// Renames a table and every reference to it (material laws, B(H) table, component attributes).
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
        for l in [&mut m.yield_stress, &mut m.hardening_modulus, &mut m.br_remanence, &mut m.n_refractive].into_iter().flatten() {
            fix(l, old, new);
        }
        if let Some(a) = &mut m.k_th_ortho {
            for l in a.iter_mut() {
                fix(l, old, new);
            }
        }
        if let Some(o) = &mut m.orthotropic {
            for l in [&mut o.e1, &mut o.e2, &mut o.e3, &mut o.g12, &mut o.g23, &mut o.g13, &mut o.nu12, &mut o.nu23, &mut o.nu13] {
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
        for (k, v) in c.params.iter_mut() {
            if (k == "table" || k.ends_with("_table"))
                && let Value::Text(s) = v
                && s.trim().eq_ignore_ascii_case(old)
            {
                *s = new.to_string();
            }
        }
    }
    if let Some(t) = project.tables.iter_mut().find(|t| t.name == old) {
        t.name = new.to_string();
    }
}

/// Draws the Tables window (a window of its own where the backend allows) and handles requests made through
/// [`request_open`] / [`request_new`]. True when the project changed.
pub fn show(ctx: &egui::Context, project: &mut Project) -> bool {
    let mut changed = false;
    // requests from the attribute editor
    let req = ctx.data_mut(|d| d.remove_temp::<Req>(req_id()));
    let sid = state_id(project);
    let mut st = ctx.data_mut(|d| d.remove_temp::<TablesUi>(sid)).unwrap_or_default();
    if let Some(r) = req {
        for (name, ndim) in r.create {
            if omp::materials::find_table(&project.tables, &name).is_none() {
                project.tables.push(default_table(&name, ndim));
                changed = true;
            }
        }
        if let Some(sel) = r.select
            && let Some(i) = project.tables.iter().position(|t| t.name == sel)
        {
            st.selected = Some(i);
            st.name_for = None;
            st.confirm_delete = None;
        }
    }
    let mut open = is_open(ctx);
    if open {
        detach::native_window(ctx, "tables_window", "Tables — lookup tables and tabular inputs", [940.0, 640.0], &mut open, |ui| {
            changed |= window_body(ui, &mut st, &mut *project);
        });
        if open != is_open(ctx) {
            ctx.data_mut(|d| d.insert_temp(open_id(), open));
        }
    }
    ctx.data_mut(|d| d.insert_temp(sid, st));
    changed
}

fn window_body(ui: &mut egui::Ui, st: &mut TablesUi, project: &mut Project) -> bool {
    let mut changed = false;
    if let Some(i) = st.selected
        && i >= project.tables.len()
    {
        st.selected = None;
    }
    egui::Panel::left("tables_win_list").default_size(250.0).resizable(true).show(ui, |ui| {
        changed |= list_panel(ui, st, project);
    });
    egui::ScrollArea::vertical().id_salt("tables_win_editor").show(ui, |ui| {
        changed |= editor_panel(ui, st, project);
    });
    changed
}

fn list_panel(ui: &mut egui::Ui, st: &mut TablesUi, project: &mut Project) -> bool {
    let mut changed = false;
    let dark = ui.visuals().dark_mode;
    ui.label(RichText::new(format!("Tables ({})", project.tables.len())).strong());
    viewkit::search_box(ui, ui.scope_id().with("tables_filter"), &mut st.filter, "Filter by name…", None);
    ui.horizontal_wrapped(|ui| {
        for (n, label) in [(1usize, "+ 1D"), (2, "+ 2D"), (3, "+ 3D")] {
            if ui.button(label).on_hover_text(format!("New {n}D table")).clicked() {
                let name = omp::materials::unique_table_name(&project.tables, &format!("table_{n}d"));
                project.tables.push(default_table(&name, n));
                st.selected = Some(project.tables.len() - 1);
                st.name_for = None;
                st.confirm_delete = None;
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
                    let stem = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "imported".into());
                    let name = omp::materials::unique_table_name(&project.tables, &stem);
                    match parse_by_dim(&name, &text, st.import_dim, TableInterp::Linear) {
                        Ok(t) => {
                            st.set_ok(format!("Imported {}D table '{}' ({})", t.ndim(), t.name, dims_text(&t)));
                            project.tables.push(t);
                            st.selected = Some(project.tables.len() - 1);
                            st.name_for = None;
                            st.confirm_delete = None;
                            changed = true;
                        }
                        Err(e) => st.set_err(format!("CSV import error: {e}")),
                    }
                }
                Err(e) => st.set_err(format!("Cannot read file: {e}")),
            }
        }
        ui.label(RichText::new("as").small().weak());
        for n in 1..=3usize {
            ui.selectable_value(&mut st.import_dim, n, format!("{n}D"));
        }
    });
    ui.label(RichText::new("1D: x,y columns · 2D: matrix, column axis in row 1 · 3D: x,y,z,value columns").small().weak());
    if let Some((sev, msg)) = &st.status {
        viewkit::status_banner(ui, *sev, msg);
    }
    ui.separator();
    let q = st.filter.trim().to_lowercase();
    let mut remove: Option<usize> = None;
    let mut dup: Option<usize> = None;
    let footer_h = if st.confirm_delete.is_some() { 86.0 } else { 34.0 };
    egui::ScrollArea::vertical().id_salt("tables_win_list_scroll").max_height((ui.available_height() - footer_h).max(60.0)).show(ui, |ui| {
        if project.tables.is_empty() {
            ui.label(RichText::new("No tables yet. Create one with + 1D / 2D / 3D, import a CSV, or pick \"New table…\" in an attribute.").small().weak());
        }
        for i in sorted_indices(&project.tables) {
            let t = &project.tables[i];
            if !q.is_empty() && !t.name.to_lowercase().contains(&q) {
                continue;
            }
            let sel = st.selected == Some(i);
            if ui.selectable_label(sel, format!("{}  [{}D {}]", t.name, t.ndim(), dims_text(t))).clicked() {
                st.selected = Some(i);
                st.name_for = None;
                st.confirm_delete = None;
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
        if ui.add_enabled(has, egui::Button::new("Duplicate")).clicked() {
            dup = st.selected;
            st.confirm_delete = None;
        }
        if ui.add_enabled(has, egui::Button::new("Delete")).on_hover_text("Delete the selected table").clicked()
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
    if let Some(i) = dup {
        let mut t = project.tables[i].clone();
        t.name = omp::materials::unique_table_name(&project.tables, &format!("{}_copy", t.name));
        project.tables.push(t);
        st.selected = Some(project.tables.len() - 1);
        st.name_for = None;
        st.usage_cache = None;
        changed = true;
    }
    if let Some(i) = remove {
        let name = project.tables[i].name.clone();
        project.tables.remove(i);
        st.selected = None;
        st.name_for = None;
        st.usage_cache = None;
        st.preview_cache = None;
        st.set_info(format!("Deleted table '{name}'"));
        changed = true;
    }
    changed
}

fn editor_panel(ui: &mut egui::Ui, st: &mut TablesUi, project: &mut Project) -> bool {
    let mut changed = false;
    let Some(ti) = st.selected.filter(|&i| i < project.tables.len()) else {
        ui.label(RichText::new("Select a table on the left, or create one.").weak());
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
        let others_taken = |name: &str| project.tables.iter().enumerate().any(|(i, t)| i != ti && t.name.eq_ignore_ascii_case(name));
        ui.horizontal_wrapped(|ui| {
            ui.label("Name");
            let r = ui.add(egui::TextEdit::singleline(&mut st.name_buf).desired_width(200.0));
            let cur = project.tables[ti].name.clone();
            let nb = st.name_buf.trim().to_string();
            if r.lost_focus() && nb != cur {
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
            changed |= ui.add(egui::TextEdit::singleline(&mut ax.name).desired_width(110.0).hint_text("name")).changed();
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
        if ui.button("Paste CSV…").on_hover_text("Paste CSV text (for example copied from a spreadsheet) to replace the data").clicked() {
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
            && let Some(path) = rfd::FileDialog::new().add_filter("CSV", &["csv"]).set_file_name(format!("{}.csv", t.name)).save_file()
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
        ui.label(RichText::new("Paste the CSV here (Ctrl/Cmd+V), then press Apply.").small().weak());
        ui.add(egui::TextEdit::multiline(&mut st.paste_text).code_editor().desired_rows(6).desired_width(f32::INFINITY));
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
                changed |= numfield::bounded_sci(ui, &mut t.axes[0].coords[st.slice], f64::NEG_INFINITY, f64::INFINITY, 0.01).changed();
                if ui.small_button("+ slice").on_hover_text("Insert a slice after this one").clicked() {
                    insert_along(t, 0, st.slice);
                    st.slice += 1;
                    changed = true;
                } else if ui.small_button("× slice").on_hover_text("Delete this slice").clicked() {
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
        let span = (ax.coords.last().copied().unwrap_or(1.0) - ax.coords.first().copied().unwrap_or(0.0)).abs().max(1e-6);
        ui.horizontal_wrapped(|ui| {
            ui.label(format!("{} [{}]", ax.name, ax.unit));
            numfield::bounded_sci(ui, &mut st.query[k], f64::NEG_INFINITY, f64::INFINITY, span * 0.01);
        });
    }
    match t.eval(&st.query[..nd]) {
        Ok(v) => {
            ui.label(RichText::new(format!("= {} {}", omp::model::fmt_sci(v), t.value_unit)).strong().color(theme::success(dark)));
            if let Ok(g) = t.grad(&st.query[..nd]) {
                let s: Vec<String> = g.iter().enumerate().map(|(k, g)| format!("∂/∂{} = {}", t.axes[k].name, omp::model::fmt_sci(*g))).collect();
                ui.label(RichText::new(s.join(" · ")).small().monospace().weak());
            }
        }
        Err(e) => {
            ui.colored_label(theme::error(dark), e);
        }
    }
    changed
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
                changed |= numfield::bounded_sci(ui, &mut t.axes[0].coords[r], f64::NEG_INFINITY, f64::INFINITY, (x.abs() * 0.01).max(1e-4)).changed();
                let v = t.values[r];
                changed |= numfield::bounded_sci(ui, &mut t.values[r], f64::NEG_INFINITY, f64::INFINITY, (v.abs() * 0.01).max(1e-4)).changed();
                ui.horizontal(|ui| {
                    if ui.small_button("+").on_hover_text("Insert a row after this one").clicked() {
                        ins = Some(r);
                    }
                    if ui.add_enabled(n > 1, egui::Button::new("×").small()).on_hover_text("Delete this row").clicked() {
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
                    if ui.small_button("+").on_hover_text("Insert a column after this one").clicked() {
                        ins_c = Some(c);
                    }
                    if ui.add_enabled(nc > 1, egui::Button::new("×").small()).on_hover_text("Delete this column").clicked() {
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
                changed |= numfield::bounded_sci(ui, &mut t.axes[ca].coords[c], f64::NEG_INFINITY, f64::INFINITY, (x.abs() * 0.01).max(1e-4)).changed();
            }
            ui.label("");
            ui.end_row();
            for r in 0..nr {
                let x = t.axes[ra].coords[r];
                changed |= numfield::bounded_sci(ui, &mut t.axes[ra].coords[r], f64::NEG_INFINITY, f64::INFINITY, (x.abs() * 0.01).max(1e-4)).changed();
                for c in 0..nc {
                    let i = base + r * rs + c * cs;
                    if i < t.values.len() {
                        let v = t.values[i];
                        changed |= numfield::bounded_sci(ui, &mut t.values[i], f64::NEG_INFINITY, f64::INFINITY, (v.abs() * 0.01).max(1e-4)).changed();
                    } else {
                        ui.label("");
                    }
                }
                ui.horizontal(|ui| {
                    if ui.small_button("+").on_hover_text("Insert a row after this one").clicked() {
                        ins_r = Some(r);
                    }
                    if ui.add_enabled(nr > 1, egui::Button::new("×").small()).on_hover_text("Delete this row").clicked() {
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
        pu.points(Points::new(format!("{name} (grid)"), PlotPoints::from(pts)).color(theme::series_line(1, dark)).radius(3.0));
    });
    ui.label(RichText::new(format!("x: {} [{}]   y: [{}]", t.axes[0].name, t.axes[0].unit, t.value_unit)).small().weak());
}

/// Heat map of the grid values of a 2D table (or one slice of a 3D table): one cell per grid node.
#[allow(clippy::too_many_arguments)]
fn heat_map(ui: &mut egui::Ui, t: &TableAsset, ra: usize, ca: usize, base: usize, rs: usize, cs: usize, slice: usize) {
    // for 2D tables rows are axis 0 and columns axis 1 (the arguments say axis 1 / 2 for 3D slices)
    let (ra, ca) = if t.ndim() == 2 { (0, 1) } else { (ra, ca) };
    let (nr, nc) = (t.axes[ra].coords.len(), t.axes[ca].coords.len());
    let vals: Vec<f64> = (0..nr).flat_map(|r| (0..nc).map(move |c| (r, c))).filter_map(|(r, c)| t.values.get(base + r * rs + c * cs).copied()).collect();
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
    let slice_txt = if t.ndim() == 3 { format!(" (slice {} of {} = {})", slice + 1, t.axes[0].name, omp::model::fmt_sci(t.axes[0].coords.get(slice).copied().unwrap_or(0.0))) } else { String::new() };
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

/// Attribute widget for table-valued attributes of components: a dropdown of the compatible tables of the
/// project (matching dimension) with "New table…" and "Edit…". Handles the table-name text attributes of the
/// lookup-table blocks (`table`, `*_table`) completely, puts a table picker above the LUT text attributes of
/// the solenoid (`psi_lut`, `force_lut`: 2D table or JSON) and above function attributes (the attribute follows the
/// table through `links`, see `Component::table_links`). Everything else is drawn by `plain`.
/// Returns true when the value or a link changed.
#[allow(clippy::too_many_arguments)]
pub fn table_field(
    ui: &mut egui::Ui,
    id: &str,
    project: &Project,
    comp_kind: &str,
    key: &str,
    kind: &ParamKind,
    val: &mut Value,
    links: &mut std::collections::BTreeMap<String, String>,
    plain: impl FnOnce(&mut egui::Ui, &mut Value) -> bool,
) -> bool {
    let is_name_field = matches!(kind, ParamKind::Text) && comp_kind.starts_with("ctl_") && (key == "table" || key.ends_with("_table"));
    if is_name_field {
        let ndim = match comp_kind {
            "ctl_lut2d" => 2,
            "ctl_lut3d" => 3,
            _ => 1,
        };
        return name_dropdown(ui, id, project, key, ndim, val);
    }
    if matches!(kind, ParamKind::Text) && comp_kind == "el_solenoid" && (key == "psi_lut" || key == "force_lut") {
        let mut changed = false;
        ui.vertical(|ui| {
            changed |= name_dropdown(ui, id, project, key, 2, val);
            let is_ref = matches!(&*val, Value::Text(s) if omp::materials::find_table(&project.tables, s).is_some());
            if !is_ref {
                changed |= plain(ui, val);
            }
        });
        return changed;
    }
    if let ParamKind::Func(_, _) = kind
        && !matches!(val, Value::Param(_))
    {
        let mut changed = false;
        ui.vertical(|ui| {
            changed |= func_picker(ui, id, project, key, val, links);
            if !links.contains_key(key) {
                changed |= plain(ui, val);
            }
        });
        return changed;
    }
    plain(ui, val)
}

fn name_dropdown(ui: &mut egui::Ui, id: &str, project: &Project, key: &str, ndim: usize, val: &mut Value) -> bool {
    let text = match &*val {
        Value::Text(s) | Value::Choice(s) => s.trim().to_string(),
        _ => String::new(),
    };
    // inline JSON in a LUT attribute counts as "no table"
    let inline_json = text.starts_with('{') || text.starts_with('[');
    let mut name = if inline_json { String::new() } else { text };
    let base = if key == "table" { format!("lut_{ndim}d") } else { key.to_string() };
    if table_picker(ui, id, &project.tables, ndim, &base, true, &mut name) {
        if name.is_empty() && inline_json {
            return false;
        }
        *val = Value::Text(name);
        return true;
    }
    false
}

/// Dropdown of the tables of dimension `ndim` (sorted by name) with "New table…" (a table called after `base` is
/// created and the Tables window opens) and an "Edit…" button. `name` is the selected table name; with
/// `allow_none` an empty name ("no table: inline values") can be chosen. True when `name` changed.
pub fn table_picker(ui: &mut egui::Ui, id: &str, tables: &[TableAsset], ndim: usize, base: &str, allow_none: bool, name: &mut String) -> bool {
    let mut changed = false;
    let cur = name.trim().to_string();
    let found = omp::materials::find_table(tables, &cur).is_some();
    let none_label = if allow_none { "(none: inline values)" } else { "(select a table)" };
    let shown = if cur.is_empty() {
        none_label.to_string()
    } else if found {
        cur.clone()
    } else {
        format!("{cur} (missing)")
    };
    let mut open_edit = false;
    let mut new_table = false;
    ui.horizontal_wrapped(|ui| {
        let w = (ui.available_width() - 56.0).clamp(90.0, 200.0);
        egui::ComboBox::from_id_salt(format!("{id}_tbl")).selected_text(shown).width(w).show_ui(ui, |ui| {
            if allow_none && ui.selectable_label(cur.is_empty(), none_label).clicked() {
                name.clear();
                changed = true;
            }
            let mut list: Vec<&TableAsset> = tables.iter().filter(|t| t.ndim() == ndim).collect();
            list.sort_by_key(|t| t.name.to_lowercase());
            if list.is_empty() {
                ui.label(RichText::new(format!("No {ndim}D tables in this model")).small().weak());
            }
            for t in list {
                if ui.selectable_label(t.name == cur, format!("{}  [{}]", t.name, dims_text(t))).clicked() {
                    *name = t.name.clone();
                    changed = true;
                }
            }
            ui.separator();
            if ui.button("New table…").on_hover_text("Create a table and open the Tables window").clicked() {
                new_table = true;
                ui.close();
            }
        });
        if ui.add_enabled(found, egui::Button::new("Edit…").small()).on_hover_text("Open this table in the Tables window").clicked() {
            open_edit = true;
        }
    });
    if new_table {
        let n = omp::materials::unique_table_name(tables, base);
        request_new(ui.ctx(), &n, ndim);
        *name = n;
        changed = true;
    }
    if open_edit {
        request_open(ui.ctx(), Some(cur.as_str()));
    }
    changed
}

/// Table picker above a function attribute: the attribute follows the chosen 1D table (`links`) or is an inline curve.
fn func_picker(ui: &mut egui::Ui, id: &str, project: &Project, key: &str, val: &mut Value, links: &mut std::collections::BTreeMap<String, String>) -> bool {
    let mut changed = false;
    let mut new_table = false;
    let mut open_edit: Option<String> = None;
    let linked = links.get(key).cloned();
    let found = linked.as_ref().is_some_and(|n| omp::materials::find_table(&project.tables, n).is_some());
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new("table").small().weak());
        let shown = match &linked {
            Some(n) if found => format!("linked: {n}"),
            Some(n) => format!("linked: {n} (missing)"),
            None => "inline curve".to_string(),
        };
        let w = (ui.available_width() - 62.0).clamp(90.0, 170.0);
        egui::ComboBox::from_id_salt(format!("{id}_fromtbl")).selected_text(shown).width(w).show_ui(ui, |ui| {
            if ui.selectable_label(linked.is_none(), "inline curve").on_hover_text("Keep the current points as an editable curve of this component").clicked() && linked.is_some() {
                links.remove(key);
                changed = true;
            }
            let mut ones: Vec<&TableAsset> = project.tables.iter().filter(|t| t.ndim() == 1).collect();
            ones.sort_by_key(|t| t.name.to_lowercase());
            if ones.is_empty() {
                ui.label(RichText::new("No 1D tables in this model").small().weak());
            }
            for t in ones {
                if ui.selectable_label(linked.as_deref() == Some(t.name.as_str()), &t.name).on_hover_text("Follow this table: later edits of the table apply to this attribute").clicked()
                    && let Some(f) = t.to_fn_spec_1d()
                {
                    links.insert(key.to_string(), t.name.clone());
                    *val = Value::Func(f);
                    changed = true;
                }
            }
            ui.separator();
            if ui.button("New table…").on_hover_text("Create a 1D table (opens the Tables window) and follow it").clicked() {
                new_table = true;
                ui.close();
            }
        });
        if let Some(n) = &linked
            && ui.add_enabled(found, egui::Button::new("Edit…").small()).on_hover_text("Open this table in the Tables window").clicked()
        {
            open_edit = Some(n.clone());
        }
        if linked.is_none() && ui.small_button("Tables…").on_hover_text("Open the Tables window").clicked() {
            request_open(ui.ctx(), None);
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
        ui.label(RichText::new(format!("follows table '{n}' ({} points); edit it in the Tables window", val_points(val))).small().weak());
    }
    if new_table {
        let name = omp::materials::unique_table_name(&project.tables, key);
        request_new(ui.ctx(), &name, 1);
        links.insert(key.to_string(), name);
        changed = true;
    }
    if let Some(n) = open_edit {
        request_open(ui.ctx(), Some(n.as_str()));
    }
    changed
}

fn val_points(v: &Value) -> usize {
    match v {
        Value::Func(omp::model::FnSpec::Table { pts }) => pts.len(),
        _ => 0,
    }
}
