//! Dedicated window for centralized PLC programs, code scripts, JSON payloads, math/weak-form
//! expressions, finite-state machines, and structured long-form text inputs (`ScriptAsset`).
//!
//! Features:
//! - Project-wide list of centralized scripts (`project.scripts`) with search, language badges,
//!   line/reference counts, duplication, import/export, and usage-checked deletion.
//! - Automatic discovery and one-click centralization of inline PLC/code/script inputs from
//!   components (`omp::scripts::inline_script_sites`).
//! - Built-in multi-language syntax-highlighted code editor with line-number gutter and live
//!   syntax checks (Structured Text, Ladder Logic, SFC, JSON, Math/Weak Form, State Machine,
//!   Plain Text) tuned for both light and dark themes.
//! - Component inspector dropdown widget ([`script_field`]) for linking parameters to centralized
//!   scripts, centralizing inline text, or jumping directly into the editor.

use super::{detach, icons, theme, viewkit};
use eframe::egui::{self, Align2, Color32, FontId, RichText, Stroke, pos2, vec2};
use egui::text::{LayoutJob, TextFormat};
use omp::model::{Component, Project, Value};
use omp::scripts::{
    InlineScriptSite, ScriptAsset, ScriptLang, centralize_all_inline_scripts, centralize_inline_script, find_script,
    inline_script_sites, make_script_ref, rename_script, script_field_lang, script_ref, script_usage,
    unique_script_name,
};
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

fn open_id() -> egui::Id {
    egui::Id::unique("omp_code_editor_open")
}

fn state_id(doc_id: u64) -> egui::Id {
    egui::Id::unique(("omp_code_editor_state", doc_id))
}

fn req_id() -> egui::Id {
    egui::Id::unique("omp_code_editor_request")
}

/// Requests made from other parts of the app, handled by [`show`] on the next frame.
#[derive(Clone, Default)]
struct Req {
    select: Option<String>,
    /// Scripts to create: `(name, lang, optional initial source)`.
    create: Vec<(String, ScriptLang, Option<String>)>,
}

/// Whether the PLC / Code editor window is open.
pub fn is_open(ctx: &egui::Context) -> bool {
    viewkit::window_open(ctx, open_id())
}

/// Opens or closes the PLC / Code editor window.
pub fn set_open(ctx: &egui::Context, open: bool) {
    viewkit::set_window_open(ctx, open_id(), open);
}

/// Opens the PLC / Code editor window, optionally selecting the script `select`.
pub fn request_open(ctx: &egui::Context, select: Option<&str>) {
    ctx.data_mut(|d| {
        let r = d.get_temp_mut_or_default::<Req>(req_id());
        if let Some(s) = select {
            r.select = Some(s.to_string());
        }
    });
    set_open(ctx, true);
}

/// Queues selecting a script by name the next time the PLC / Code editor renders, without opening
/// a detached native window (safe when opening the modal sheet).
pub fn request_select(ctx: &egui::Context, name: &str) {
    ctx.data_mut(|d| {
        let r = d.get_temp_mut_or_default::<Req>(req_id());
        r.select = Some(name.to_string());
    });
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
enum Selection {
    #[default]
    None,
    Asset(usize),
    Inline {
        comp_id: u32,
        key: String,
    },
}

#[derive(Clone)]
struct TokCache {
    lang: ScriptLang,
    len: usize,
    hash: u64,
    spans: Arc<Vec<(usize, usize, TokKind)>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DiagKind {
    Ok,
    Warn,
    Error,
    Info,
}

#[derive(Clone, Debug)]
struct SyntaxDiag {
    kind: DiagKind,
    summary: String,
    details: Vec<String>,
    can_format_json: bool,
}

#[derive(Clone, Default)]
struct CodeEditorUi {
    selected: Selection,
    filter: String,
    status: Option<(viewkit::Severity, String)>,
    confirm_delete: Option<usize>,
    name_buf: String,
    name_for: Option<usize>,
    usage_cache: Option<(u64, HashMap<String, Vec<String>>)>,
    diag_cache: Option<(ScriptLang, u64, usize, SyntaxDiag)>,
    tok_cache: Option<TokCache>,
}

impl CodeEditorUi {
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

fn hash_str(s: &str) -> u64 {
    viewkit::hash_value(s)
}

fn line_count(s: &str) -> usize {
    if s.is_empty() { 1 } else { s.bytes().filter(|&b| b == b'\n').count() + 1 }
}

fn default_stem(lang: ScriptLang) -> &'static str {
    match lang {
        ScriptLang::StructuredText => "plc_main",
        ScriptLang::Ladder => "plc_ladder",
        ScriptLang::Sfc => "plc_sfc",
        ScriptLang::Json => "config_json",
        ScriptLang::Expression => "expr",
        ScriptLang::StateMachine => "fsm",
        ScriptLang::PlainText => "text_data",
    }
}

fn sorted_indices(scripts: &[ScriptAsset]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..scripts.len()).collect();
    idx.sort_by_key(|&i| scripts[i].name.to_lowercase());
    idx
}

fn usage_map_fingerprint(project: &Project) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    project.scripts.len().hash(&mut h);
    for s in &project.scripts {
        s.name.hash(&mut h);
    }
    project.components.len().hash(&mut h);
    for c in &project.components {
        c.id.hash(&mut h);
        c.name.hash(&mut h);
        for (k, v) in &c.params {
            if let Value::Text(s) = v
                && script_ref(s).is_some()
            {
                k.hash(&mut h);
                s.hash(&mut h);
            }
        }
    }
    project.subs.len().hash(&mut h);
    for sub in &project.subs {
        sub.name.hash(&mut h);
        for c in &sub.components {
            c.id.hash(&mut h);
            c.name.hash(&mut h);
            for (k, v) in &c.params {
                if let Value::Text(s) = v
                    && script_ref(s).is_some()
                {
                    k.hash(&mut h);
                    s.hash(&mut h);
                }
            }
        }
    }
    h.finish()
}

fn build_usage_map(project: &Project) -> HashMap<String, Vec<String>> {
    let mut map: HashMap<String, Vec<String>> = HashMap::new();
    for c in &project.components {
        for (k, v) in &c.params {
            if let Value::Text(s) = v
                && let Some(name) = script_ref(s)
            {
                map.entry(name.to_ascii_lowercase()).or_default().push(format!("{}.{k}", c.name));
            }
        }
    }
    for sub in &project.subs {
        for c in &sub.components {
            for (k, v) in &c.params {
                if let Value::Text(s) = v
                    && let Some(name) = script_ref(s)
                {
                    map.entry(name.to_ascii_lowercase()).or_default().push(format!("{}/{}.{k}", sub.name, c.name));
                }
            }
        }
    }
    map
}

fn cached_usage_map<'a>(st: &'a mut CodeEditorUi, project: &Project) -> &'a HashMap<String, Vec<String>> {
    let fp = usage_map_fingerprint(project);
    let stale = match &st.usage_cache {
        Some((old_fp, _)) => *old_fp != fp,
        None => true,
    };
    if stale {
        st.usage_cache = Some((fp, build_usage_map(project)));
    }
    &st.usage_cache.as_ref().expect("usage_cache initialized").1
}

fn apply_requests(ctx: &egui::Context, project: &mut Project, st: &mut CodeEditorUi) -> bool {
    let mut changed = false;
    if let Some(r) = ctx.data_mut(|d| d.remove_temp::<Req>(req_id())) {
        for (name, lang, source) in r.create {
            if find_script(&project.scripts, &name).is_none() {
                let body = source.unwrap_or_else(|| lang.default_source().to_string());
                project.scripts.push(ScriptAsset::new(name, lang, body));
                st.usage_cache = None;
                changed = true;
            }
        }
        if let Some(sel) = r.select
            && let Some(i) = project.scripts.iter().position(|s| s.name.eq_ignore_ascii_case(&sel))
        {
            st.selected = Selection::Asset(i);
            st.name_for = None;
            st.confirm_delete = None;
        }
    }
    changed
}

/// Renders the PLC / Code editor inline (for modal sheets or embedded containers) and processes
/// any queued [`request_open`] calls. Returns `true` when `project` was mutated.
pub fn show_contents(ui: &mut egui::Ui, doc_id: u64, project: &mut Project) -> bool {
    let sid = state_id(doc_id);
    let mut st = ui.ctx().data_mut(|d| d.remove_temp::<CodeEditorUi>(sid)).unwrap_or_default();
    let mut changed = apply_requests(ui.ctx(), project, &mut st);
    changed |= window_body(ui, &mut st, project);
    ui.ctx().data_mut(|d| d.insert_temp(sid, st));
    changed
}

/// Draws the PLC / Code editor window (native detached window where supported) and processes any
/// queued [`request_open`] calls. Returns `true` when `project` was mutated.
pub fn show(ctx: &egui::Context, doc_id: u64, project: &mut Project) -> bool {
    let mut open = is_open(ctx);
    if !open {
        return false;
    }
    let mut changed = false;
    detach::native_window(
        ctx,
        "code_editor",
        "PLC / Code — scripts, PLC programs and text inputs",
        [980.0, 660.0],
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

fn ensure_code_selection(st: &mut CodeEditorUi, project: &Project) {
    match &st.selected {
        Selection::Asset(i) if *i >= project.scripts.len() => st.selected = Selection::None,
        Selection::Inline { comp_id, key } => {
            let exists = inline_script_sites(project).iter().any(|s| s.comp_id == *comp_id && &s.key == key);
            if !exists {
                st.selected = Selection::None;
            }
        }
        _ => {}
    }
    if st.selected == Selection::None {
        let sorted = sorted_indices(&project.scripts);
        if let Some(&first) = sorted.first() {
            st.selected = Selection::Asset(first);
            st.name_for = None;
        } else {
            let mut sites = inline_script_sites(project);
            sites.sort_by(|a, b| {
                a.comp_name
                    .to_lowercase()
                    .cmp(&b.comp_name.to_lowercase())
                    .then_with(|| a.label.to_lowercase().cmp(&b.label.to_lowercase()))
            });
            if let Some(first) = sites.first() {
                st.selected = Selection::Inline { comp_id: first.comp_id, key: first.key.clone() };
            }
        }
    }
}

fn window_body(ui: &mut egui::Ui, st: &mut CodeEditorUi, project: &mut Project) -> bool {
    let mut changed = false;
    ensure_code_selection(st, project);

    egui::Panel::left("code_editor_list").default_size(260.0).min_size(210.0).resizable(true).show(ui, |ui| {
        changed |= list_panel(ui, st, project);
    });

    ensure_code_selection(st, project);

    egui::CentralPanel::default()
        .frame(egui::Frame::NONE.inner_margin(egui::Margin { left: 8, right: 0, top: 0, bottom: 0 }))
        .show(ui, |ui| {
            changed |= editor_panel(ui, st, project);
        });
    changed
}

// ------------------------------------------------------------------------ language badge colors

fn lang_badge_colors(lang: ScriptLang, dark: bool) -> (Color32, Color32) {
    match (lang, dark) {
        (ScriptLang::StructuredText, true) => (Color32::from_rgb(30, 56, 94), Color32::from_rgb(138, 194, 255)),
        (ScriptLang::StructuredText, false) => (Color32::from_rgb(218, 234, 254), Color32::from_rgb(20, 74, 158)),
        (ScriptLang::Ladder, true) => (Color32::from_rgb(22, 62, 68), Color32::from_rgb(112, 218, 226)),
        (ScriptLang::Ladder, false) => (Color32::from_rgb(214, 242, 244), Color32::from_rgb(14, 102, 114)),
        (ScriptLang::Sfc, true) => (Color32::from_rgb(56, 36, 86), Color32::from_rgb(198, 156, 252)),
        (ScriptLang::Sfc, false) => (Color32::from_rgb(236, 224, 252), Color32::from_rgb(104, 46, 168)),
        (ScriptLang::Json, true) => (Color32::from_rgb(66, 50, 22), Color32::from_rgb(244, 194, 96)),
        (ScriptLang::Json, false) => (Color32::from_rgb(252, 240, 212), Color32::from_rgb(140, 82, 8)),
        (ScriptLang::Expression, true) => (Color32::from_rgb(24, 58, 36), Color32::from_rgb(114, 218, 140)),
        (ScriptLang::Expression, false) => (Color32::from_rgb(220, 244, 226), Color32::from_rgb(18, 108, 46)),
        (ScriptLang::StateMachine, true) => (Color32::from_rgb(70, 38, 28), Color32::from_rgb(246, 156, 118)),
        (ScriptLang::StateMachine, false) => (Color32::from_rgb(252, 228, 218), Color32::from_rgb(162, 58, 22)),
        (ScriptLang::PlainText, true) => (Color32::from_gray(48), Color32::from_gray(196)),
        (ScriptLang::PlainText, false) => (Color32::from_gray(228), Color32::from_gray(68)),
    }
}

fn lang_badge(ui: &mut egui::Ui, lang: ScriptLang, dark: bool) {
    let (bg, fg) = lang_badge_colors(lang, dark);
    egui::Frame::NONE.fill(bg).corner_radius(theme::R_SM).inner_margin(egui::Margin::symmetric(5, 1)).show(ui, |ui| {
        ui.label(RichText::new(lang.short()).font(FontId::monospace(11.0)).strong().color(fg));
    });
}

// ------------------------------------------------------------------------ left list panel

fn list_panel(ui: &mut egui::Ui, st: &mut CodeEditorUi, project: &mut Project) -> bool {
    let mut changed = false;
    let dark = ui.visuals().dark_mode;

    ui.label(RichText::new(format!("PLC / Code ({})", project.scripts.len())).strong());
    viewkit::search_box(
        ui,
        ui.scope_id().with("code_editor_filter"),
        &mut st.filter,
        "Filter by name, language or text…",
        None,
    );

    // Creation bar
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 4.0);
        for (lang, btn_label) in [
            (ScriptLang::StructuredText, "+ ST"),
            (ScriptLang::Ladder, "+ LD"),
            (ScriptLang::Sfc, "+ SFC"),
            (ScriptLang::Json, "+ JSON"),
            (ScriptLang::Expression, "+ Expr"),
            (ScriptLang::StateMachine, "+ FSM"),
            (ScriptLang::PlainText, "+ Text"),
        ] {
            if ui.small_button(btn_label).on_hover_text(format!("New {}", lang.label())).clicked() {
                let name = unique_script_name(&project.scripts, default_stem(lang));
                project.scripts.push(ScriptAsset::new(name, lang, lang.default_source()));
                st.selected = Selection::Asset(project.scripts.len() - 1);
                st.name_for = None;
                st.confirm_delete = None;
                st.usage_cache = None;
                changed = true;
            }
        }
        if ui
            .small_button("Import…")
            .on_hover_text("Import a script, PLC program, JSON, or text file from disk")
            .clicked()
            && let Some(path) = rfd::FileDialog::new()
                .add_filter(
                    "PLC / Code / Text",
                    &["st", "scl", "iec", "ld", "lad", "sfc", "json", "expr", "math", "fsm", "txt", "csv"],
                )
                .pick_file()
        {
            match std::fs::read_to_string(&path) {
                Ok(text) => {
                    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
                    let lang = ScriptLang::from_extension(ext);
                    let stem =
                        path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "imported".into());
                    let name = unique_script_name(&project.scripts, &stem);
                    let mut asset = ScriptAsset::new(name.clone(), lang, text);
                    asset.description =
                        format!("Imported from {}", path.file_name().map(|n| n.to_string_lossy()).unwrap_or_default());
                    project.scripts.push(asset);
                    st.selected = Selection::Asset(project.scripts.len() - 1);
                    st.name_for = None;
                    st.confirm_delete = None;
                    st.usage_cache = None;
                    st.set_ok(format!("Imported '{}' as {}", name, lang.label()));
                    changed = true;
                }
                Err(e) => st.set_err(format!("Cannot read file: {e}")),
            }
        }
    });

    if let Some((sev, msg)) = &st.status
        && super::materials_editor::dismiss_banner(ui, *sev, msg)
    {
        st.status = None;
    }
    ui.separator();

    let q = st.filter.trim().to_lowercase();
    let usage_counts: HashMap<String, usize> =
        cached_usage_map(st, project).iter().map(|(k, v)| (k.clone(), v.len())).collect();
    let mut inline_sites = inline_script_sites(project);
    inline_sites.sort_by(|a, b| {
        a.comp_name
            .to_lowercase()
            .cmp(&b.comp_name.to_lowercase())
            .then_with(|| a.label.to_lowercase().cmp(&b.label.to_lowercase()))
    });

    let mut remove: Option<usize> = None;
    let mut dup: Option<usize> = None;
    let mut centralize_one: Option<(u32, String)> = None;
    let mut centralize_all = false;

    let footer_h = if st.confirm_delete.is_some() { 94.0 } else { 34.0 };
    egui::ScrollArea::vertical()
        .id_salt("code_editor_list_scroll")
        .max_height((ui.available_height() - footer_h).max(80.0))
        .show(ui, |ui| {
            // Centralized scripts
            if project.scripts.is_empty() {
                ui.label(
                    RichText::new(
                        "No centralized scripts yet. Create one above, import a file, or centralize inline scripts below.",
                    )
                    .small()
                    .weak(),
                );
            }
            for i in sorted_indices(&project.scripts) {
                let s = &project.scripts[i];
                if !q.is_empty() {
                    let hit = s.name.to_lowercase().contains(&q)
                        || s.lang.short().to_lowercase().contains(&q)
                        || s.lang.label().to_lowercase().contains(&q)
                        || s.description.to_lowercase().contains(&q)
                        || s.source.to_lowercase().contains(&q);
                    if !hit {
                        continue;
                    }
                }
                let sel = st.selected == Selection::Asset(i);
                let lines = line_count(&s.source);
                let refs = usage_counts.get(&s.name.to_ascii_lowercase()).copied().unwrap_or(0);
                let meta = if refs > 0 {
                    format!("{lines}L · {}", viewkit::plural(refs, "ref"))
                } else {
                    format!("{lines}L")
                };
                ui.horizontal(|ui| {
                    lang_badge(ui, s.lang, dark);
                    let resp = ui.selectable_label(sel, format!("{}  ({meta})", s.name));
                    if resp.clicked() {
                        st.selected = Selection::Asset(i);
                        st.name_for = None;
                        st.confirm_delete = None;
                        st.status = None;
                    }
                    if !s.description.is_empty() {
                        resp.on_hover_text(&s.description);
                    }
                });
            }

            // Model inline PLC & scripts
            if !inline_sites.is_empty() {
                ui.add_space(8.0);
                ui.separator();
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!("Model inline scripts ({})", inline_sites.len()))
                            .strong(),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .small_button("Centralize all")
                            .on_hover_text(
                                "Promote every inline script into centralized PLC/Code assets and link the components",
                            )
                            .clicked()
                        {
                            centralize_all = true;
                        }
                    });
                });
                for site in &inline_sites {
                    if !q.is_empty() {
                        let hit = site.comp_name.to_lowercase().contains(&q)
                            || site.label.to_lowercase().contains(&q)
                            || site.key.to_lowercase().contains(&q)
                            || site.lang.short().to_lowercase().contains(&q)
                            || site.lang.label().to_lowercase().contains(&q)
                            || site.source.to_lowercase().contains(&q);
                        if !hit {
                            continue;
                        }
                    }
                    let sel = matches!(
                        &st.selected,
                        Selection::Inline { comp_id, key } if *comp_id == site.comp_id && key == &site.key
                    );
                    ui.horizontal(|ui| {
                        lang_badge(ui, site.lang, dark);
                        let row_label = format!("{} · {}", site.comp_name, site.label);
                        if ui
                            .selectable_label(sel, row_label)
                            .on_hover_text("Click to preview inline code")
                            .clicked()
                        {
                            st.selected = Selection::Inline {
                                comp_id: site.comp_id,
                                key: site.key.clone(),
                            };
                            st.confirm_delete = None;
                            st.status = None;
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .small_button("Centralize")
                                .on_hover_text("Move into centralized PLC/Code and link this component")
                                .clicked()
                            {
                                centralize_one = Some((site.comp_id, site.key.clone()));
                            }
                        });
                    });
                }
            }
        });

    // Inline delete confirmation
    if let Some(ci) = st.confirm_delete {
        if ci < project.scripts.len() {
            let refs = script_usage(project, &project.scripts[ci].name);
            viewkit::status_banner(
                ui,
                viewkit::Severity::Warn,
                &format!("'{}' is referenced by {}. Delete anyway?", project.scripts[ci].name, refs.join(", ")),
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

    // Footer actions
    ui.separator();
    ui.horizontal_wrapped(|ui| {
        let asset_idx = match st.selected {
            Selection::Asset(i) if i < project.scripts.len() => Some(i),
            _ => None,
        };
        let has = asset_idx.is_some();
        if ui
            .add_enabled(has, egui::Button::new("Duplicate"))
            .on_hover_text("Duplicate the selected centralized script")
            .on_disabled_hover_text("Select a centralized script first")
            .clicked()
        {
            dup = asset_idx;
            st.confirm_delete = None;
        }
        if ui
            .add_enabled(has, egui::Button::new("Delete"))
            .on_hover_text("Delete the selected centralized script")
            .on_disabled_hover_text("Select a centralized script first")
            .clicked()
            && let Some(i) = asset_idx
        {
            if script_usage(project, &project.scripts[i].name).is_empty() {
                remove = Some(i);
            } else {
                st.confirm_delete = Some(i);
            }
        }
    });

    if centralize_all {
        let before = project.scripts.len();
        let n = centralize_all_inline_scripts(project);
        if n > 0 {
            if before < project.scripts.len() {
                st.selected = Selection::Asset(before);
                st.name_for = None;
            }
            st.confirm_delete = None;
            st.usage_cache = None;
            st.set_ok(format!("Centralized {}", viewkit::plural(n, "inline script")));
            changed = true;
        }
    } else if let Some((comp_id, key)) = centralize_one
        && let Some(name) = centralize_inline_script(project, comp_id, &key)
    {
        if let Some(idx) = project.scripts.iter().position(|s| s.name.eq_ignore_ascii_case(&name)) {
            st.selected = Selection::Asset(idx);
            st.name_for = None;
        }
        st.confirm_delete = None;
        st.usage_cache = None;
        st.set_ok(format!("Centralized into '{name}'"));
        changed = true;
    }

    if let Some(i) = dup {
        let mut s = project.scripts[i].clone();
        s.name = unique_script_name(&project.scripts, &format!("{}_copy", s.name));
        project.scripts.push(s);
        st.selected = Selection::Asset(project.scripts.len() - 1);
        st.name_for = None;
        st.usage_cache = None;
        changed = true;
    }

    if let Some(i) = remove {
        let name = project.scripts[i].name.clone();
        project.scripts.remove(i);
        st.selected = Selection::None;
        st.name_for = None;
        st.usage_cache = None;
        st.diag_cache = None;
        st.set_info(format!("Deleted script '{name}'"));
        changed = true;
    }

    changed
}

// ------------------------------------------------------------------------ right editor panel

fn editor_panel(ui: &mut egui::Ui, st: &mut CodeEditorUi, project: &mut Project) -> bool {
    let dark = ui.visuals().dark_mode;
    match st.selected.clone() {
        Selection::None => {
            if viewkit::empty_state_cta(
                ui,
                icons::ui::EDIT,
                "No scripts in this model",
                "Create a Structured Text, Ladder, SFC, JSON, expression, or state machine script, or import one from disk.",
                Some("+ Add script"),
            ) {
                let lang = ScriptLang::StructuredText;
                let name = unique_script_name(&project.scripts, default_stem(lang));
                project.scripts.push(ScriptAsset::new(name, lang, lang.default_source()));
                st.selected = Selection::Asset(project.scripts.len() - 1);
                st.name_for = None;
                st.confirm_delete = None;
                st.usage_cache = None;
                return true;
            }
            false
        }
        Selection::Inline { comp_id, key } => {
            let site = inline_script_sites(project).into_iter().find(|s| s.comp_id == comp_id && s.key == key);
            let Some(site) = site else {
                st.selected = Selection::None;
                return false;
            };
            inline_preview_panel(ui, st, project, &site, dark)
        }
        Selection::Asset(si) if si < project.scripts.len() => asset_editor_panel(ui, st, project, si, dark),
        Selection::Asset(_) => {
            st.selected = Selection::None;
            false
        }
    }
}

fn inline_preview_panel(
    ui: &mut egui::Ui,
    st: &mut CodeEditorUi,
    project: &mut Project,
    site: &InlineScriptSite,
    dark: bool,
) -> bool {
    let mut changed = false;
    let mut do_centralize = false;

    ui.horizontal_wrapped(|ui| {
        lang_badge(ui, site.lang, dark);
        ui.label(RichText::new(format!("{} · {}", site.comp_name, site.label)).strong());
        ui.label(RichText::new(format!("({}.{})", site.comp_kind, site.key)).small().monospace().weak());
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let accent_bg = theme::solid_accent_bg(dark);
            if ui
                .add(
                    egui::Button::new(RichText::new("Centralize into PLC/Code").color(theme::on_solid(accent_bg)))
                        .fill(accent_bg),
                )
                .on_hover_text("Create a centralized ScriptAsset from this inline code and link the component")
                .clicked()
            {
                do_centralize = true;
            }
            if ui.button("Copy").on_hover_text("Copy code to clipboard").clicked() {
                ui.ctx().copy_text(site.source.clone());
                st.set_info("Copied inline code to clipboard");
            }
        });
    });

    viewkit::status_banner(
        ui,
        viewkit::Severity::Info,
        &format!(
            "Read-only preview of inline text stored on '{}'. Click \"Centralize into PLC/Code\" to edit and share it across components.",
            site.comp_name
        ),
    );
    ui.add_space(4.0);

    let diag = cached_syntax_diag(st, site.lang, &site.source);
    syntax_status_bar(ui, site.lang, &site.source, &diag, false, dark);
    ui.add_space(4.0);

    let mut ro: &str = site.source.as_str();
    code_editor_widget(
        ui,
        egui::Id::unique(("code_editor_inline_preview", site.comp_id, site.key.as_str())),
        ("code_editor_inline_scroll", site.comp_id, site.key.as_str()),
        &mut ro,
        site.lang,
        dark,
        &mut st.tok_cache,
    );

    if do_centralize && let Some(name) = centralize_inline_script(project, site.comp_id, &site.key) {
        if let Some(idx) = project.scripts.iter().position(|s| s.name.eq_ignore_ascii_case(&name)) {
            st.selected = Selection::Asset(idx);
            st.name_for = None;
        }
        st.usage_cache = None;
        st.set_ok(format!("Centralized into '{name}' and linked {}", site.comp_name));
        changed = true;
    }

    changed
}

fn asset_editor_panel(ui: &mut egui::Ui, st: &mut CodeEditorUi, project: &mut Project, si: usize, dark: bool) -> bool {
    let mut changed = false;

    if st.name_for != Some(si) {
        st.name_buf = project.scripts[si].name.clone();
        st.name_for = Some(si);
    }

    let used_by =
        cached_usage_map(st, project).get(&project.scripts[si].name.to_ascii_lowercase()).cloned().unwrap_or_default();

    // Row 1: Name, Language, Copy, Export
    let mut rename: Option<(String, String)> = None;
    ui.horizontal_wrapped(|ui| {
        ui.label("Name");
        let cur = project.scripts[si].name.clone();
        let id = ui.make_persistent_id(("code_editor_name", si));
        let (r, renamed) = viewkit::rename_field(ui, id, &mut st.name_buf, &cur, 190.0);
        if let Some(nb) = renamed {
            let taken = project.scripts.iter().enumerate().any(|(i, s)| i != si && s.name.eq_ignore_ascii_case(&nb));
            if taken {
                st.set_err(format!("The name '{nb}' is already used"));
                st.name_buf = cur;
            } else {
                rename = Some((cur, nb));
            }
        }
        r.on_hover_text(
            "Enter or clicking elsewhere renames, Esc keeps the old name. Linked component parameters follow.",
        );

        ui.label("Language");
        let prev_lang = project.scripts[si].lang;
        egui::ComboBox::from_id_salt("code_editor_lang")
            .selected_text(project.scripts[si].lang.label())
            .width(190.0)
            .show_ui(ui, |ui| {
                for lang in ScriptLang::ALL {
                    ui.selectable_value(&mut project.scripts[si].lang, lang, lang.label());
                }
            });
        if project.scripts[si].lang != prev_lang {
            st.diag_cache = None;
            changed = true;
        }

        if ui.button("Copy").on_hover_text("Copy source text to clipboard").clicked() {
            ui.ctx().copy_text(project.scripts[si].source.clone());
            st.set_info("Copied to clipboard");
        }
        if ui.button("Export…").on_hover_text("Save source text to a file").clicked() {
            let s = &project.scripts[si];
            let ext = s.lang.extension();
            if let Some(path) = viewkit::save_dialog(s.lang.label(), &[ext, "txt"], format!("{}.{ext}", s.name))
            {
                match std::fs::write(&path, &s.source) {
                    Ok(()) => st.set_ok(format!("Saved {}", path.display())),
                    Err(e) => st.set_err(format!("Save failed: {e}")),
                }
            }
        }
    });

    if let Some((old, new)) = rename {
        rename_script(project, &old, &new);
        st.name_buf = new;
        st.usage_cache = None;
        changed = true;
    }

    // Row 2: Description + Used by badge
    ui.horizontal_wrapped(|ui| {
        ui.label("Description");
        let w = (ui.available_width() - 220.0).clamp(140.0, 380.0);
        changed |= ui
            .add(
                egui::TextEdit::singleline(&mut project.scripts[si].description)
                    .desired_width(w)
                    .hint_text("Optional note…"),
            )
            .changed();
        if used_by.is_empty() {
            ui.label(RichText::new("Used by: (none)").small().weak());
            let script_name = project.scripts[si].name.clone();
            let script_lang = project.scripts[si].lang;
            let mut link_target: Option<(u32, String, String)> = None;
            let btn = ui
                .small_button("Link to component…")
                .on_hover_text("Link this script to a compatible parameter on a component in the model");
            egui::Popup::menu(&btn).show(|ui| {
                let mut matching: Vec<(u32, String, &'static str, ScriptLang)> = Vec::new();
                let mut others: Vec<(u32, String, &'static str, ScriptLang)> = Vec::new();
                for c in &project.components {
                    let Some(def) = omp::library::def(&c.kind) else { continue };
                    for p in &def.params {
                        if let Some(fl) = script_field_lang(&c.kind, p.key, Some(c)) {
                            let entry = (c.id, c.name.clone(), p.key, fl);
                            if fl == script_lang {
                                matching.push(entry);
                            } else {
                                others.push(entry);
                            }
                        }
                    }
                }
                matching.sort_by(|a, b| a.1.to_lowercase().cmp(&b.1.to_lowercase()).then_with(|| a.2.cmp(b.2)));
                others.sort_by(|a, b| a.1.to_lowercase().cmp(&b.1.to_lowercase()).then_with(|| a.2.cmp(b.2)));
                if matching.is_empty() && others.is_empty() {
                    ui.label(RichText::new("No components with script parameters in this model").small().weak());
                } else {
                    for (cid, cname, pkey, fl) in matching {
                        let lbl = format!("{cname}.{pkey}  [{}]", fl.short());
                        if ui.button(lbl).clicked() {
                            link_target = Some((cid, cname, pkey.to_string()));
                            ui.close();
                        }
                    }
                    if !others.is_empty() {
                        ui.separator();
                        ui.label(RichText::new("Other languages").small().weak());
                        for (cid, cname, pkey, fl) in others {
                            let lbl = format!("{cname}.{pkey}  [{}]", fl.short());
                            if ui.button(lbl).clicked() {
                                link_target = Some((cid, cname, pkey.to_string()));
                                ui.close();
                            }
                        }
                    }
                }
            });
            if let Some((cid, cname, pkey)) = link_target
                && let Some(c) = project.comp_mut(cid)
            {
                c.params.insert(pkey.clone(), Value::Text(make_script_ref(&script_name)));
                st.usage_cache = None;
                st.set_ok(format!("Linked '{script_name}' to {cname}.{pkey}"));
                changed = true;
            }
        } else {
            let summary = if used_by.len() <= 3 {
                used_by.join(", ")
            } else {
                format!("{}, +{} more", used_by[..3].join(", "), used_by.len() - 3)
            };
            ui.label(RichText::new(format!("Used by: {summary}")).small().color(theme::info(dark)))
                .on_hover_text(used_by.join("\n"));
        }
    });

    ui.add_space(4.0);

    // Live syntax status bar
    let lang = project.scripts[si].lang;
    let diag = cached_syntax_diag(st, lang, &project.scripts[si].source);
    let format_json = syntax_status_bar(ui, lang, &project.scripts[si].source, &diag, true, dark);
    if format_json
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(&project.scripts[si].source)
        && let Ok(mut pretty) = serde_json::to_string_pretty(&val)
    {
        pretty.push('\n');
        project.scripts[si].source = pretty;
        st.diag_cache = None;
        st.set_ok("Formatted JSON");
        changed = true;
    }

    ui.add_space(4.0);

    // Syntax-highlighted code editor with line numbers
    let editor_changed = code_editor_widget(
        ui,
        egui::Id::unique(("code_editor_text", si, project.scripts[si].name.as_str())),
        ("code_editor_scroll", si),
        &mut project.scripts[si].source,
        lang,
        dark,
        &mut st.tok_cache,
    );
    if editor_changed {
        changed = true;
    }

    changed
}

/// Compact single-line live syntax status bar. Returns `true` when the user clicked "Format JSON".
fn syntax_status_bar(
    ui: &mut egui::Ui,
    lang: ScriptLang,
    source: &str,
    diag: &SyntaxDiag,
    allow_format: bool,
    dark: bool,
) -> bool {
    let mut format_clicked = false;
    let lines = line_count(source);
    let chars = source.chars().count();
    let strip_bg = theme::panel_alt_fill(dark);

    egui::Frame::NONE
        .fill(strip_bg)
        .stroke(Stroke::new(1.0, theme::border_subtle(dark)))
        .corner_radius(theme::R_SM)
        .inner_margin(egui::Margin::symmetric(8, 4))
        .show(ui, |ui| {
            ui.set_min_width((ui.available_width() - 2.0).max(0.0));
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(format!("{lines} lines · {chars} chars · {}", lang.label())).small().weak());
                ui.label(RichText::new("│").small().weak());

                let col = match diag.kind {
                    DiagKind::Ok => theme::success(dark),
                    DiagKind::Warn => theme::warn(dark),
                    DiagKind::Error => theme::error(dark),
                    DiagKind::Info => ui.visuals().weak_text_color(),
                };
                let resp = ui.label(RichText::new(&diag.summary).small().strong().color(col));
                if diag.details.len() > 1 {
                    resp.on_hover_text(diag.details.join("\n"));
                }

                if allow_format && diag.can_format_json {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .small_button("Format JSON")
                            .on_hover_text("Pretty-print valid JSON with 2-space indentation")
                            .clicked()
                        {
                            format_clicked = true;
                        }
                    });
                }
            });
        });

    format_clicked
}

/// Scrollable syntax-highlighted code editor with a synchronized line-number gutter.
/// Works for both mutable `&mut String` and read-only `&mut &str` buffers.
fn code_editor_widget<T: egui::TextBuffer>(
    ui: &mut egui::Ui,
    editor_id: egui::Id,
    scroll_salt: impl egui::AsIdSalt,
    buf: &mut T,
    lang: ScriptLang,
    dark: bool,
    tok_cache: &mut Option<TokCache>,
) -> bool {
    let editor_bg = theme::canvas_fill(dark);
    let gutter_bg = theme::panel_alt_fill(dark);
    let gutter_fg = ui.visuals().weak_text_color();
    let active_gutter_bg = theme::well_fill(dark);
    let active_gutter_fg = theme::accent(dark);
    let font = FontId::monospace(12.5);
    let gutter_font = FontId::monospace(11.5);

    let mut changed = false;

    egui::Frame::NONE
        .fill(editor_bg)
        .stroke(Stroke::new(1.0, theme::border_default(dark)))
        .corner_radius(theme::R_SM)
        .show(ui, |ui| {
            let min_h = ui.available_height().max(200.0);
            egui::ScrollArea::vertical().id_salt(scroll_salt).auto_shrink([false, false]).max_height(min_h).show(
                ui,
                |ui| {
                    ui.horizontal_top(|ui| {
                        ui.spacing_mut().item_spacing.x = 0.0;

                        let total_lines = line_count(buf.as_str());
                        let digits = ((total_lines.max(1) as f32).log10().floor() as usize + 1).max(3);
                        let gutter_w = (digits as f32 * 7.8 + 16.0).max(40.0);
                        let gutter_left = ui.cursor().left();
                        ui.add_space(gutter_w);

                        let mut layouter = |ui: &egui::Ui, text: &dyn egui::TextBuffer, wrap_width: f32| {
                            highlight_galley(ui, text.as_str(), lang, wrap_width, dark, &font, tok_cache)
                        };

                        let avail_w = ui.available_width().max(120.0);
                        let out = egui::TextEdit::multiline(buf)
                            .id(editor_id)
                            .code_editor()
                            .font(font.clone())
                            .frame(egui::Frame::NONE)
                            .margin(egui::Margin::symmetric(8, 6))
                            .desired_width(f32::INFINITY)
                            .desired_rows(26)
                            .min_size(vec2(avail_w, (min_h - 4.0).max(160.0)))
                            .lock_focus(true)
                            .layouter(&mut layouter)
                            .show(ui);

                        changed = out.response.changed();

                        // Paint synchronized line-number gutter alongside the galley
                        let te_rect = out.response.rect;
                        let gutter_rect = egui::Rect::from_min_max(
                            pos2(gutter_left, te_rect.top()),
                            pos2(gutter_left + gutter_w, te_rect.bottom()),
                        );
                        let painter = ui.painter();
                        painter.rect_filled(gutter_rect, 0.0, gutter_bg);
                        painter.line_segment(
                            [
                                pos2(gutter_rect.right(), gutter_rect.top()),
                                pos2(gutter_rect.right(), gutter_rect.bottom()),
                            ],
                            Stroke::new(1.0, theme::border_subtle(dark)),
                        );

                        let active_line = if out.response.has_focus() {
                            out.cursor_range.map(|cr| {
                                buf.as_str().chars().take(cr.primary.index.into()).filter(|&c| c == '\n').count() + 1
                            })
                        } else {
                            None
                        };

                        let clip = ui.clip_rect();
                        let mut logical_line = 1usize;
                        let mut show_num = true;
                        for placed_row in &out.galley.rows {
                            let y = out.galley_pos.y + placed_row.pos.y;
                            let row_h = placed_row.row.size.y.max(12.0);
                            if show_num && y + row_h >= clip.top() - 4.0 && y <= clip.bottom() + 4.0 {
                                let is_active = active_line == Some(logical_line);
                                if is_active {
                                    let hi = egui::Rect::from_min_max(
                                        pos2(gutter_rect.left(), y),
                                        pos2(gutter_rect.right() - 1.0, y + row_h),
                                    );
                                    painter.rect_filled(hi, 0.0, active_gutter_bg);
                                }
                                let col = if is_active { active_gutter_fg } else { gutter_fg };
                                painter.text(
                                    pos2(gutter_rect.right() - 8.0, y + 1.0),
                                    Align2::RIGHT_TOP,
                                    logical_line.to_string(),
                                    gutter_font.clone(),
                                    col,
                                );
                            }
                            if placed_row.ends_with_newline {
                                logical_line += 1;
                                show_num = true;
                            } else {
                                show_num = false;
                            }
                        }
                    });
                },
            );
        });

    changed
}

// ------------------------------------------------------------------------ component inspector dropdown

/// Component properties dropdown widget for parameters that support centralized PLC / Code assets.
///
/// If [`omp::scripts::script_field_lang`] returns `None`, delegates directly to `plain(ui, val)`.
/// Otherwise draws a script selector dropdown (`(inline text)`, matching-language scripts, other
/// scripts, `New script…`, and `Centralize inline text…` when non-empty inline text is present)
/// paired with an `Edit…` / `PLC/Code…` button and either a linked preview or inline editor.
pub fn script_field(
    ui: &mut egui::Ui,
    id: &str,
    project: &mut Project,
    comp_kind: &str,
    comp: &Component,
    key: &str,
    val: &mut Value,
    plain: impl FnOnce(&mut egui::Ui, &mut Value) -> bool,
) -> bool {
    let Some(lang) = script_field_lang(comp_kind, key, Some(comp)) else {
        return plain(ui, val);
    };

    let dark = ui.visuals().dark_mode;
    let raw_text = match &*val {
        Value::Text(s) => s.clone(),
        _ => String::new(),
    };
    let linked: Option<String> = script_ref(&raw_text).map(str::to_string);
    let linked_meta: Option<(String, String, String)> = linked
        .as_deref()
        .and_then(|n| find_script(&project.scripts, n))
        .map(|a| (a.name.clone(), a.lang.short().to_string(), a.source.clone()));
    let inline_non_empty = linked.is_none() && !raw_text.trim().is_empty();

    let mut changed = false;
    let mut create_new: Option<Option<String>> = None;
    let mut open_editor: Option<Option<String>> = None;

    ui.vertical(|ui| {
        ui.horizontal_wrapped(|ui| {
            let shown = match (&linked, &linked_meta) {
                (_, Some((name, short, _))) => format!("{name}  [{short}]"),
                (Some(ref_name), None) => format!("{ref_name} (missing)"),
                (None, None) => "(inline text)".to_string(),
            };
            let w = (ui.available_width() - 78.0).clamp(90.0, 200.0);
            egui::ComboBox::from_id_salt(format!("{id}_script")).selected_text(shown).width(w).show_ui(ui, |ui| {
                if ui
                    .selectable_label(linked.is_none(), "(inline text)")
                    .on_hover_text("Store editable text directly on this component")
                    .clicked()
                    && linked.is_some()
                {
                    let copied = linked_meta.as_ref().map(|(_, _, src)| src.clone()).unwrap_or_default();
                    *val = Value::Text(copied);
                    changed = true;
                }

                let mut matching: Vec<&ScriptAsset> = project.scripts.iter().filter(|s| s.lang == lang).collect();
                matching.sort_by_key(|s| s.name.to_lowercase());

                let mut others: Vec<&ScriptAsset> = project.scripts.iter().filter(|s| s.lang != lang).collect();
                others.sort_by_key(|s| s.name.to_lowercase());

                if matching.is_empty() && others.is_empty() {
                    ui.label(RichText::new("No scripts in PLC/Code yet").small().weak());
                }

                for s in matching {
                    let is_sel = linked.as_deref().is_some_and(|n| n.eq_ignore_ascii_case(&s.name));
                    let item_txt = format!("{}  [{} · {}L]", s.name, s.lang.short(), line_count(&s.source));
                    if ui.selectable_label(is_sel, item_txt).clicked() {
                        *val = Value::Text(make_script_ref(&s.name));
                        changed = true;
                    }
                }

                if !others.is_empty() {
                    ui.separator();
                    ui.label(RichText::new("Other languages").small().weak());
                    for s in others {
                        let is_sel = linked.as_deref().is_some_and(|n| n.eq_ignore_ascii_case(&s.name));
                        let item_txt = format!("{}  [{} · {}L]", s.name, s.lang.short(), line_count(&s.source));
                        if ui.selectable_label(is_sel, item_txt).clicked() {
                            *val = Value::Text(make_script_ref(&s.name));
                            changed = true;
                        }
                    }
                }

                ui.separator();
                if ui
                    .button("New script")
                    .on_hover_text("Create a new script in PLC/Code and link this parameter")
                    .clicked()
                {
                    create_new = Some(None);
                    ui.close();
                }
                if inline_non_empty
                    && ui
                        .button("Centralize inline text")
                        .on_hover_text("Move the current inline text into PLC/Code and link this parameter")
                        .clicked()
                {
                    create_new = Some(Some(raw_text.clone()));
                    ui.close();
                }
            });

            if linked_meta.is_some() {
                if ui.small_button("Edit…").on_hover_text("Open this script in the PLC / Code editor").clicked() {
                    open_editor = Some(linked.clone());
                }
            } else if ui.small_button("PLC/Code…").on_hover_text("Open the PLC / Code editor window").clicked() {
                open_editor = Some(None);
            }
        });

        if let Some(init_src) = create_new {
            let base = format!("{}_{key}", comp.name);
            let name = unique_script_name(&project.scripts, &base);
            let body = init_src.unwrap_or_else(|| lang.default_source().to_string());
            project.scripts.push(ScriptAsset::new(name.clone(), lang, body));
            request_open(ui.ctx(), Some(&name));
            *val = Value::Text(make_script_ref(&name));
            changed = true;
            return;
        }
        if let Some(sel) = open_editor {
            request_open(ui.ctx(), sel.as_deref());
        }

        let cur_linked: Option<String> = match &*val {
            Value::Text(s) => script_ref(s).map(str::to_string),
            _ => None,
        };
        let cur_asset = cur_linked.as_deref().and_then(|n| find_script(&project.scripts, n));

        if let Some(asset) = cur_asset {
            // Compact 3-line syntax-highlighted monospace preview
            let preview_w = (ui.available_width() - 16.0).clamp(110.0, 260.0);
            let preview_text = preview_snippet(&asset.source, 3, 64);
            let preview_font = FontId::monospace(theme::FONT_MIN);
            let preview_job = build_highlight_job(
                &preview_text,
                asset.lang,
                preview_w,
                dark,
                &preview_font,
                ui.visuals().text_color(),
            );
            egui::Frame::NONE
                .fill(theme::canvas_fill(dark))
                .stroke(Stroke::new(1.0, theme::border_subtle(dark)))
                .corner_radius(theme::R_SM)
                .inner_margin(egui::Margin::symmetric(6, 4))
                .show(ui, |ui| {
                    ui.set_min_width(preview_w);
                    ui.add(egui::Label::new(preview_job));
                });
            ui.label(
                RichText::new(format!(
                    "follows '{}' ({} lines, {}) — edit in PLC/Code",
                    asset.name,
                    line_count(&asset.source),
                    asset.lang.short()
                ))
                .small()
                .weak(),
            );
        } else if let Some(ref_name) = &cur_linked {
            ui.colored_label(theme::warn(dark), format!("script '{ref_name}' not found in PLC/Code"));
        } else {
            let use_multiline = match &*val {
                Value::Text(s) => (comp_kind == "ctl_plc" && key == "program") || s.contains('\n'),
                _ => false,
            };
            if use_multiline && let Value::Text(s) = val {
                let inline_font = FontId::monospace(theme::FONT_MIN);
                let mut layouter = |ui: &egui::Ui, buf: &dyn egui::TextBuffer, wrap: f32| {
                    let job =
                        build_highlight_job(buf.as_str(), lang, wrap, dark, &inline_font, ui.visuals().text_color());
                    ui.fonts_mut(|f| f.layout_job(job))
                };
                egui::ScrollArea::vertical().id_salt(format!("{id}_inline_script")).max_height(110.0).show(ui, |ui| {
                    let w = (ui.available_width() - 4.0).max(120.0);
                    if ui
                        .add(
                            egui::TextEdit::multiline(s)
                                .code_editor()
                                .font(inline_font.clone())
                                .desired_rows(4)
                                .desired_width(w)
                                .lock_focus(true)
                                .layouter(&mut layouter),
                        )
                        .changed()
                    {
                        changed = true;
                    }
                });
            } else {
                changed |= plain(ui, val);
            }
        }
    });

    changed
}

fn preview_snippet(src: &str, max_lines: usize, max_chars_per_line: usize) -> String {
    let mut out = Vec::new();
    let mut total = 0usize;
    for line in src.lines() {
        total += 1;
        if out.len() < max_lines {
            let trimmed: String = line.chars().take(max_chars_per_line).collect();
            if line.chars().count() > max_chars_per_line {
                out.push(format!("{trimmed}…"));
            } else {
                out.push(trimmed);
            }
        }
    }
    if out.is_empty() {
        return "(empty)".to_string();
    }
    if total > max_lines
        && let Some(last) = out.last_mut()
    {
        last.push_str("  …");
    }
    out.join("\n")
}

// ------------------------------------------------------------------------ live syntax validation

fn cached_syntax_diag(st: &mut CodeEditorUi, lang: ScriptLang, src: &str) -> SyntaxDiag {
    let h = hash_str(src);
    let len = src.len();
    if let Some((cl, ch, clen, diag)) = &st.diag_cache
        && *cl == lang
        && *ch == h
        && *clen == len
    {
        return diag.clone();
    }
    let diag = check_syntax(lang, src);
    st.diag_cache = Some((lang, h, len, diag.clone()));
    diag
}

fn check_syntax(lang: ScriptLang, src: &str) -> SyntaxDiag {
    let trimmed = src.trim();
    match lang {
        ScriptLang::Json => check_json_syntax(trimmed),
        ScriptLang::StructuredText => check_st_syntax(src),
        ScriptLang::Ladder | ScriptLang::Sfc => {
            if trimmed.is_empty() {
                SyntaxDiag {
                    kind: DiagKind::Warn,
                    summary: "Program is empty".into(),
                    details: vec![],
                    can_format_json: false,
                }
            } else if trimmed.starts_with('{') || trimmed.starts_with('[') {
                check_json_syntax(trimmed)
            } else {
                check_delimiters_only(src, true)
            }
        }
        ScriptLang::Expression | ScriptLang::StateMachine => {
            if trimmed.is_empty() {
                SyntaxDiag { kind: DiagKind::Info, summary: "Empty".into(), details: vec![], can_format_json: false }
            } else {
                check_delimiters_only(src, false)
            }
        }
        ScriptLang::PlainText => SyntaxDiag {
            kind: if trimmed.is_empty() { DiagKind::Info } else { DiagKind::Ok },
            summary: if trimmed.is_empty() { "Empty".into() } else { "Plain text".into() },
            details: vec![],
            can_format_json: false,
        },
    }
}

fn check_json_syntax(trimmed: &str) -> SyntaxDiag {
    if trimmed.is_empty() {
        return SyntaxDiag {
            kind: DiagKind::Info,
            summary: "Empty JSON".into(),
            details: vec![],
            can_format_json: false,
        };
    }
    match serde_json::from_str::<serde_json::Value>(trimmed) {
        Ok(v) => {
            let detail = match &v {
                serde_json::Value::Array(a) => {
                    format!("Valid JSON ({} item{})", a.len(), if a.len() == 1 { "" } else { "s" })
                }
                serde_json::Value::Object(m) => {
                    format!("Valid JSON ({} key{})", m.len(), if m.len() == 1 { "" } else { "s" })
                }
                _ => "Valid JSON".to_string(),
            };
            SyntaxDiag { kind: DiagKind::Ok, summary: detail, details: vec![], can_format_json: true }
        }
        Err(e) => {
            let msg = format!("JSON error: {e}");
            SyntaxDiag { kind: DiagKind::Error, summary: msg.clone(), details: vec![msg], can_format_json: false }
        }
    }
}

fn check_delimiters_only(src: &str, iec_comments: bool) -> SyntaxDiag {
    let mut warnings = Vec::new();
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut paren_stack: Vec<(char, usize)> = Vec::new();

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\n' {
            line += 1;
            i += 1;
            continue;
        }
        if iec_comments && b == b'(' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            let start_line = line;
            i += 2;
            let mut closed = false;
            while i < bytes.len() {
                if bytes[i] == b'\n' {
                    line += 1;
                    i += 1;
                } else if bytes[i] == b'*' && i + 1 < bytes.len() && bytes[i + 1] == b')' {
                    i += 2;
                    closed = true;
                    break;
                } else {
                    i += 1;
                }
            }
            if !closed {
                warnings.push(format!("Unclosed block comment (* started on line {start_line}"));
            }
            continue;
        }
        if iec_comments && b == b'*' && i + 1 < bytes.len() && bytes[i + 1] == b')' {
            warnings.push(format!("Unexpected *) on line {line}"));
            i += 2;
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'\'' || b == b'"' {
            let quote = b;
            i += 1;
            while i < bytes.len() && bytes[i] != b'\n' {
                if (bytes[i] == b'\\' || bytes[i] == b'$') && i + 1 < bytes.len() {
                    i += 2;
                    continue;
                }
                if bytes[i] == quote {
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }
        if b == b'(' || b == b'[' {
            paren_stack.push((b as char, line));
        } else if b == b')' || b == b']' {
            let want = if b == b')' { '(' } else { '[' };
            match paren_stack.pop() {
                Some((c, _)) if c == want => {}
                Some((c, open_line)) => {
                    warnings.push(format!(
                        "Mismatched '{}' on line {line} (expected closing for '{c}' from line {open_line})",
                        b as char
                    ));
                }
                None => {
                    warnings.push(format!("Unmatched '{}' on line {line}", b as char));
                }
            }
        }
        i += 1;
    }

    for (c, open_line) in paren_stack {
        warnings.push(format!("Unclosed '{c}' opened on line {open_line}"));
    }

    if warnings.is_empty() {
        SyntaxDiag { kind: DiagKind::Ok, summary: "Syntax OK".into(), details: vec![], can_format_json: false }
    } else {
        let summary = if warnings.len() == 1 {
            warnings[0].clone()
        } else {
            format!("{} (+{} more)", warnings[0], warnings.len() - 1)
        };
        SyntaxDiag { kind: DiagKind::Warn, summary, details: warnings, can_format_json: false }
    }
}

fn check_st_syntax(src: &str) -> SyntaxDiag {
    if src.trim().is_empty() {
        return SyntaxDiag {
            kind: DiagKind::Info,
            summary: "Empty ST program".into(),
            details: vec![],
            can_format_json: false,
        };
    }

    let mut warnings = Vec::new();
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut paren_stack: Vec<(char, usize)> = Vec::new();
    let mut block_stack: Vec<(&'static str, usize)> = Vec::new();
    let mut prev_was_dot = false;

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\n' {
            line += 1;
            i += 1;
            prev_was_dot = false;
            continue;
        }
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Block comment (* ... *)
        if b == b'(' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            let start_line = line;
            i += 2;
            let mut closed = false;
            while i < bytes.len() {
                if bytes[i] == b'\n' {
                    line += 1;
                    i += 1;
                } else if bytes[i] == b'*' && i + 1 < bytes.len() && bytes[i + 1] == b')' {
                    i += 2;
                    closed = true;
                    break;
                } else {
                    i += 1;
                }
            }
            if !closed {
                warnings.push(format!("Unclosed comment (* started on line {start_line}"));
            }
            continue;
        }
        if b == b'*' && i + 1 < bytes.len() && bytes[i + 1] == b')' {
            warnings.push(format!("Stray comment close *) on line {line}"));
            i += 2;
            prev_was_dot = false;
            continue;
        }
        // Line comment // ...
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // String literals '...' or "..."
        if b == b'\'' || b == b'"' {
            let quote = b;
            let start_line = line;
            i += 1;
            let mut closed = false;
            while i < bytes.len() && bytes[i] != b'\n' {
                if (bytes[i] == b'$' || bytes[i] == b'\\') && i + 1 < bytes.len() {
                    i += 2;
                    continue;
                }
                if bytes[i] == quote {
                    i += 1;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if !closed {
                warnings.push(format!("Unclosed string literal on line {start_line}"));
            }
            prev_was_dot = false;
            continue;
        }
        if b == b'(' || b == b'[' {
            paren_stack.push((b as char, line));
            i += 1;
            prev_was_dot = false;
            continue;
        }
        if b == b')' || b == b']' {
            let want = if b == b')' { '(' } else { '[' };
            match paren_stack.pop() {
                Some((c, _)) if c == want => {}
                Some((c, open_line)) => {
                    warnings
                        .push(format!("Mismatched '{}' on line {line} (open '{c}' on line {open_line})", b as char));
                }
                None => warnings.push(format!("Unmatched '{}' on line {line}", b as char)),
            }
            i += 1;
            prev_was_dot = false;
            continue;
        }
        if b == b'.' {
            prev_was_dot = true;
            i += 1;
            continue;
        }
        // Identifier / keyword
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            if !prev_was_dot {
                let word = &src[start..i];
                let up = word.to_ascii_uppercase();
                match up.as_str() {
                    "PROGRAM" => block_stack.push(("PROGRAM", line)),
                    "FUNCTION" => block_stack.push(("FUNCTION", line)),
                    "FUNCTION_BLOCK" => block_stack.push(("FUNCTION_BLOCK", line)),
                    "VAR" | "VAR_INPUT" | "VAR_OUTPUT" | "VAR_IN_OUT" | "VAR_TEMP" | "VAR_GLOBAL" | "VAR_EXTERNAL" => {
                        block_stack.push(("VAR", line));
                    }
                    "IF" => block_stack.push(("IF", line)),
                    "CASE" => block_stack.push(("CASE", line)),
                    "FOR" => block_stack.push(("FOR", line)),
                    "WHILE" => block_stack.push(("WHILE", line)),
                    "REPEAT" => block_stack.push(("REPEAT", line)),
                    "END_PROGRAM" => pop_st_block(&mut block_stack, "PROGRAM", "END_PROGRAM", line, &mut warnings),
                    "END_FUNCTION" => pop_st_block(&mut block_stack, "FUNCTION", "END_FUNCTION", line, &mut warnings),
                    "END_FUNCTION_BLOCK" => {
                        pop_st_block(&mut block_stack, "FUNCTION_BLOCK", "END_FUNCTION_BLOCK", line, &mut warnings)
                    }
                    "END_VAR" => pop_st_block(&mut block_stack, "VAR", "END_VAR", line, &mut warnings),
                    "END_IF" => pop_st_block(&mut block_stack, "IF", "END_IF", line, &mut warnings),
                    "END_CASE" => pop_st_block(&mut block_stack, "CASE", "END_CASE", line, &mut warnings),
                    "END_FOR" => pop_st_block(&mut block_stack, "FOR", "END_FOR", line, &mut warnings),
                    "END_WHILE" => pop_st_block(&mut block_stack, "WHILE", "END_WHILE", line, &mut warnings),
                    "END_REPEAT" => pop_st_block(&mut block_stack, "REPEAT", "END_REPEAT", line, &mut warnings),
                    _ => {}
                }
            }
            prev_was_dot = false;
            continue;
        }
        prev_was_dot = false;
        if b < 0x80 {
            i += 1;
        } else {
            i += src[i..].chars().next().map_or(1, char::len_utf8);
        }
    }

    for (c, open_line) in paren_stack {
        warnings.push(format!("Unclosed '{c}' opened on line {open_line}"));
    }
    for (kw, open_line) in block_stack {
        warnings.push(format!("Missing END_{kw} for {kw} on line {open_line}"));
    }

    if warnings.is_empty() {
        SyntaxDiag { kind: DiagKind::Ok, summary: "Syntax OK".into(), details: vec![], can_format_json: false }
    } else {
        let summary = if warnings.len() == 1 {
            warnings[0].clone()
        } else {
            format!("{} (+{} more)", warnings[0], warnings.len() - 1)
        };
        SyntaxDiag { kind: DiagKind::Warn, summary, details: warnings, can_format_json: false }
    }
}

fn pop_st_block(
    stack: &mut Vec<(&'static str, usize)>,
    expected: &'static str,
    closer: &str,
    line: usize,
    warnings: &mut Vec<String>,
) {
    if let Some(pos) = stack.iter().rposition(|(kw, _)| *kw == expected) {
        if pos + 1 < stack.len() {
            let (inner, inner_line) = stack[pos + 1];
            warnings.push(format!("{closer} on line {line} before closing {inner} from line {inner_line}"));
        }
        stack.remove(pos);
    } else {
        warnings.push(format!("Unexpected {closer} on line {line} without matching {expected}"));
    }
}

// ------------------------------------------------------------------------ multi-language syntax highlighter

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TokKind {
    Plain,
    Keyword,
    Type,
    Builtin,
    Bool,
    Number,
    String,
    Comment,
    Operator,
    Punct,
    Key,
    Variable,
}

fn tok_color(kind: TokKind, dark: bool, base: Color32) -> Color32 {
    if dark {
        match kind {
            TokKind::Plain => base,
            TokKind::Keyword => Color32::from_rgb(198, 134, 248),
            TokKind::Type => Color32::from_rgb(92, 198, 238),
            TokKind::Builtin => Color32::from_rgb(104, 176, 252),
            TokKind::Bool => Color32::from_rgb(242, 162, 92),
            TokKind::Number => Color32::from_rgb(242, 190, 108),
            TokKind::String => Color32::from_rgb(138, 214, 132),
            TokKind::Comment => Color32::from_rgb(124, 134, 148),
            TokKind::Operator => Color32::from_rgb(240, 132, 148),
            TokKind::Punct => Color32::from_rgb(156, 164, 178),
            TokKind::Key => Color32::from_rgb(112, 196, 248),
            TokKind::Variable => Color32::from_rgb(232, 206, 138),
        }
    } else {
        match kind {
            TokKind::Plain => base,
            TokKind::Keyword => Color32::from_rgb(136, 36, 178),
            TokKind::Type => Color32::from_rgb(10, 114, 148),
            TokKind::Builtin => Color32::from_rgb(18, 84, 182),
            TokKind::Bool => Color32::from_rgb(176, 76, 12),
            TokKind::Number => Color32::from_rgb(164, 88, 12),
            TokKind::String => Color32::from_rgb(22, 118, 52),
            TokKind::Comment => Color32::from_rgb(112, 120, 132),
            TokKind::Operator => Color32::from_rgb(174, 42, 68),
            TokKind::Punct => Color32::from_rgb(96, 104, 116),
            TokKind::Key => Color32::from_rgb(14, 88, 164),
            TokKind::Variable => Color32::from_rgb(132, 82, 16),
        }
    }
}

fn highlight_galley(
    ui: &egui::Ui,
    src: &str,
    lang: ScriptLang,
    wrap_width: f32,
    dark: bool,
    font: &FontId,
    tok_cache: &mut Option<TokCache>,
) -> Arc<egui::Galley> {
    let h = hash_str(src);
    let len = src.len();
    let spans = match tok_cache {
        Some(c) if c.lang == lang && c.len == len && c.hash == h => Arc::clone(&c.spans),
        _ => {
            let s = Arc::new(tokenize(src, lang));
            *tok_cache = Some(TokCache { lang, len, hash: h, spans: Arc::clone(&s) });
            s
        }
    };
    let job = spans_to_layout_job(src, &spans, wrap_width, dark, font, ui.visuals().text_color());
    ui.fonts_mut(|f| f.layout_job(job))
}

fn build_highlight_job(
    src: &str,
    lang: ScriptLang,
    wrap_width: f32,
    dark: bool,
    font: &FontId,
    base: Color32,
) -> LayoutJob {
    let spans = tokenize(src, lang);
    spans_to_layout_job(src, &spans, wrap_width, dark, font, base)
}

fn spans_to_layout_job(
    src: &str,
    spans: &[(usize, usize, TokKind)],
    wrap_width: f32,
    dark: bool,
    font: &FontId,
    base: Color32,
) -> LayoutJob {
    let mut job = LayoutJob::default();
    job.wrap.max_width = wrap_width;
    for &(a, b, kind) in spans {
        if a >= b || b > src.len() {
            continue;
        }
        let color = tok_color(kind, dark, base);
        let italics = kind == TokKind::Comment;
        job.append(&src[a..b], 0.0, TextFormat { font_id: font.clone(), color, italics, ..Default::default() });
    }
    job
}

#[inline]
fn push_span(out: &mut Vec<(usize, usize, TokKind)>, a: usize, b: usize, kind: TokKind) {
    if a >= b {
        return;
    }
    if let Some(last) = out.last_mut()
        && last.1 == a
        && last.2 == kind
    {
        last.1 = b;
    } else {
        out.push((a, b, kind));
    }
}

fn tokenize(src: &str, lang: ScriptLang) -> Vec<(usize, usize, TokKind)> {
    match lang {
        ScriptLang::StructuredText => tokenize_st(src),
        ScriptLang::Ladder => {
            let t = src.trim_start();
            if t.starts_with('{') || t.starts_with('[') { tokenize_json(src) } else { tokenize_ladder(src) }
        }
        ScriptLang::Sfc => {
            let t = src.trim_start();
            if t.starts_with('{') || t.starts_with('[') { tokenize_json(src) } else { tokenize_sfc(src) }
        }
        ScriptLang::Json => tokenize_json(src),
        ScriptLang::Expression => tokenize_expr(src),
        ScriptLang::StateMachine => tokenize_fsm(src),
        ScriptLang::PlainText => tokenize_plain(src),
    }
}

fn scan_line_comment(bytes: &[u8], i: usize) -> usize {
    let mut j = i;
    while j < bytes.len() && bytes[j] != b'\n' {
        j += 1;
    }
    j
}

fn scan_iec_block_comment(bytes: &[u8], i: usize) -> usize {
    let mut j = i + 2;
    while j < bytes.len() {
        if bytes[j] == b'*' && j + 1 < bytes.len() && bytes[j + 1] == b')' {
            return j + 2;
        }
        j += 1;
    }
    bytes.len()
}

fn scan_string(bytes: &[u8], i: usize, iec_escape: bool) -> usize {
    let quote = bytes[i];
    let mut j = i + 1;
    while j < bytes.len() && bytes[j] != b'\n' {
        if (bytes[j] == b'\\' || (iec_escape && bytes[j] == b'$')) && j + 1 < bytes.len() {
            j += 2;
            continue;
        }
        if bytes[j] == quote {
            return j + 1;
        }
        j += 1;
    }
    j
}

fn scan_number(bytes: &[u8], i: usize, allow_iec_base: bool) -> usize {
    let mut j = i;
    while j < bytes.len() && (bytes[j].is_ascii_digit() || bytes[j] == b'_') {
        j += 1;
    }
    if allow_iec_base && j < bytes.len() && bytes[j] == b'#' {
        j += 1;
        while j < bytes.len() && (bytes[j].is_ascii_hexdigit() || bytes[j] == b'_') {
            j += 1;
        }
        return j;
    }
    if j + 1 < bytes.len() && bytes[j] == b'.' && bytes[j + 1].is_ascii_digit() {
        j += 1;
        while j < bytes.len() && (bytes[j].is_ascii_digit() || bytes[j] == b'_') {
            j += 1;
        }
    }
    if j < bytes.len() && (bytes[j] == b'e' || bytes[j] == b'E') {
        let mut k = j + 1;
        if k < bytes.len() && (bytes[k] == b'+' || bytes[k] == b'-') {
            k += 1;
        }
        if k < bytes.len() && bytes[k].is_ascii_digit() {
            j = k + 1;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
        }
    }
    j
}

fn scan_time_literal(src: &str, i: usize) -> Option<usize> {
    let rest = &src[i..];
    let prefix_len = if rest.len() >= 2 && rest.as_bytes()[1] == b'#' && matches!(rest.as_bytes()[0], b'T' | b't') {
        2
    } else if rest.len() >= 3 && rest.as_bytes()[2] == b'#' && rest[..2].eq_ignore_ascii_case("LT") {
        3
    } else if rest.len() >= 5 && rest.as_bytes()[4] == b'#' && rest[..4].eq_ignore_ascii_case("TIME") {
        5
    } else if rest.len() >= 6 && rest.as_bytes()[5] == b'#' && rest[..5].eq_ignore_ascii_case("LTIME") {
        6
    } else {
        return None;
    };
    let bytes = src.as_bytes();
    let mut j = i + prefix_len;
    while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || matches!(bytes[j], b'.' | b'_' | b'-')) {
        j += 1;
    }
    Some(j)
}

#[inline]
fn next_char_end(src: &str, i: usize) -> usize {
    let b = src.as_bytes()[i];
    if b < 0x80 { i + 1 } else { i + src[i..].chars().next().map_or(1, char::len_utf8) }
}

fn tokenize_st(src: &str) -> Vec<(usize, usize, TokKind)> {
    let bytes = src.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'(' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            let end = scan_iec_block_comment(bytes, i);
            push_span(&mut out, i, end, TokKind::Comment);
            i = end;
        } else if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            let end = scan_line_comment(bytes, i);
            push_span(&mut out, i, end, TokKind::Comment);
            i = end;
        } else if b == b'\'' || b == b'"' {
            let end = scan_string(bytes, i, true);
            push_span(&mut out, i, end, TokKind::String);
            i = end;
        } else if let Some(end) = scan_time_literal(src, i) {
            push_span(&mut out, i, end, TokKind::Number);
            i = end;
        } else if b.is_ascii_digit() {
            let end = scan_number(bytes, i, true);
            push_span(&mut out, i, end, TokKind::Number);
            i = end;
        } else if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let kind = classify_st_word(&src[start..i]);
            push_span(&mut out, start, i, kind);
        } else if i + 1 < bytes.len() && matches!(&bytes[i..i + 2], b":=" | b"<=" | b">=" | b"<>" | b"=>" | b"**") {
            push_span(&mut out, i, i + 2, TokKind::Operator);
            i += 2;
        } else if matches!(b, b'=' | b'<' | b'>' | b'+' | b'-' | b'*' | b'/') {
            push_span(&mut out, i, i + 1, TokKind::Operator);
            i += 1;
        } else if matches!(b, b'(' | b')' | b'[' | b']' | b';' | b',' | b':' | b'.') {
            push_span(&mut out, i, i + 1, TokKind::Punct);
            i += 1;
        } else {
            let end = next_char_end(src, i);
            push_span(&mut out, i, end, TokKind::Plain);
            i = end;
        }
    }
    out
}

fn classify_st_word(word: &str) -> TokKind {
    let up = word.to_ascii_uppercase();
    match up.as_str() {
        "PROGRAM" | "END_PROGRAM" | "FUNCTION" | "END_FUNCTION" | "FUNCTION_BLOCK" | "END_FUNCTION_BLOCK" | "VAR"
        | "VAR_INPUT" | "VAR_OUTPUT" | "VAR_IN_OUT" | "VAR_TEMP" | "VAR_GLOBAL" | "VAR_EXTERNAL" | "CONSTANT"
        | "RETAIN" | "END_VAR" | "TYPE" | "END_TYPE" | "STRUCT" | "END_STRUCT" | "ARRAY" | "IF" | "THEN" | "ELSIF"
        | "ELSE" | "END_IF" | "CASE" | "OF" | "END_CASE" | "FOR" | "TO" | "BY" | "DO" | "END_FOR" | "WHILE"
        | "END_WHILE" | "REPEAT" | "UNTIL" | "END_REPEAT" | "RETURN" | "EXIT" | "CONTINUE" | "AND" | "OR" | "XOR"
        | "NOT" | "MOD" => TokKind::Keyword,
        "TRUE" | "FALSE" => TokKind::Bool,
        "BOOL" | "SINT" | "USINT" | "INT" | "UINT" | "DINT" | "UDINT" | "LINT" | "ULINT" | "REAL" | "LREAL"
        | "TIME" | "LTIME" | "DATE" | "STRING" | "WSTRING" | "BYTE" | "WORD" | "DWORD" | "LWORD" => TokKind::Type,
        "TON" | "TOF" | "TP" | "CTU" | "CTD" | "CTUD" | "R_TRIG" | "F_TRIG" | "SR" | "RS" | "SAFETYRELAY" | "PID"
        | "RAMP" | "SEL" | "MUX" | "LIMIT" | "MIN" | "MAX" | "ABS" | "SQRT" | "SIN" | "COS" | "TAN" => TokKind::Builtin,
        _ => TokKind::Plain,
    }
}

fn tokenize_ladder(src: &str) -> Vec<(usize, usize, TokKind)> {
    let bytes = src.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'(' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            let end = scan_iec_block_comment(bytes, i);
            push_span(&mut out, i, end, TokKind::Comment);
            i = end;
        } else if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            let end = scan_line_comment(bytes, i);
            push_span(&mut out, i, end, TokKind::Comment);
            i = end;
        } else if b == b'\'' || b == b'"' {
            let end = scan_string(bytes, i, true);
            push_span(&mut out, i, end, TokKind::String);
            i = end;
        } else if let Some(end) = scan_time_literal(src, i) {
            push_span(&mut out, i, end, TokKind::Number);
            i = end;
        } else if b.is_ascii_digit() {
            let end = scan_number(bytes, i, true);
            push_span(&mut out, i, end, TokKind::Number);
            i = end;
        } else if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let up = src[start..i].to_ascii_uppercase();
            let kind = match up.as_str() {
                "RUNG" | "NETWORK" | "END_NETWORK" | "AND" | "OR" | "NOT" | "XOR" | "SET" | "RESET" | "JMP" | "RET" => {
                    TokKind::Keyword
                }
                "TON" | "TOF" | "TP" | "CTU" | "CTD" | "CTUD" | "SR" | "RS" | "R_TRIG" | "F_TRIG" | "PID"
                | "SAFETYRELAY" | "RAMP" => TokKind::Builtin,
                "TRUE" | "FALSE" => TokKind::Bool,
                _ => TokKind::Plain,
            };
            push_span(&mut out, start, i, kind);
        } else if i + 1 < bytes.len() && matches!(&bytes[i..i + 2], b"->" | b"--" | b":=" | b"<=" | b">=" | b"<>") {
            push_span(&mut out, i, i + 2, TokKind::Operator);
            i += 2;
        } else if matches!(b, b'[' | b']' | b'(' | b')' | b'|' | b'/' | b'-' | b'=') {
            push_span(&mut out, i, i + 1, TokKind::Operator);
            i += 1;
        } else if matches!(b, b';' | b',' | b':') {
            push_span(&mut out, i, i + 1, TokKind::Punct);
            i += 1;
        } else {
            let end = next_char_end(src, i);
            push_span(&mut out, i, end, TokKind::Plain);
            i = end;
        }
    }
    out
}

fn tokenize_sfc(src: &str) -> Vec<(usize, usize, TokKind)> {
    let bytes = src.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'(' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            let end = scan_iec_block_comment(bytes, i);
            push_span(&mut out, i, end, TokKind::Comment);
            i = end;
        } else if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            let end = scan_line_comment(bytes, i);
            push_span(&mut out, i, end, TokKind::Comment);
            i = end;
        } else if b == b'\'' || b == b'"' {
            let end = scan_string(bytes, i, true);
            push_span(&mut out, i, end, TokKind::String);
            i = end;
        } else if let Some(end) = scan_time_literal(src, i) {
            push_span(&mut out, i, end, TokKind::Number);
            i = end;
        } else if b.is_ascii_digit() {
            let end = scan_number(bytes, i, true);
            push_span(&mut out, i, end, TokKind::Number);
            i = end;
        } else if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let raw = &src[start..i];
            let up = raw.to_ascii_uppercase();
            let kind = match up.as_str() {
                "STEP" | "INITIAL" | "INITIAL_STEP" | "END_STEP" | "TRANS" | "TRANSITION" | "FROM" | "TO"
                | "END_TRANSITION" | "ACTION" | "END_ACTION" | "WHEN" | "DO" | "AND" | "OR" | "NOT" | "SFC"
                | "END_SFC" => TokKind::Keyword,
                "TRUE" | "FALSE" => TokKind::Bool,
                "TON" | "TOF" | "TP" | "CTU" | "CTD" => TokKind::Builtin,
                _ if matches!(raw, "N" | "R" | "S" | "L" | "D" | "P" | "P0" | "P1" | "SD" | "DS" | "SL") => {
                    TokKind::Type
                }
                _ => TokKind::Plain,
            };
            push_span(&mut out, start, i, kind);
        } else if i + 1 < bytes.len() && matches!(&bytes[i..i + 2], b"->" | b":=" | b"<=" | b">=" | b"<>") {
            push_span(&mut out, i, i + 2, TokKind::Operator);
            i += 2;
        } else if matches!(b, b'=' | b'<' | b'>' | b'+' | b'-' | b'*' | b'/') {
            push_span(&mut out, i, i + 1, TokKind::Operator);
            i += 1;
        } else if matches!(b, b'(' | b')' | b'[' | b']' | b';' | b',' | b':') {
            push_span(&mut out, i, i + 1, TokKind::Punct);
            i += 1;
        } else {
            let end = next_char_end(src, i);
            push_span(&mut out, i, end, TokKind::Plain);
            i = end;
        }
    }
    out
}

fn tokenize_json(src: &str) -> Vec<(usize, usize, TokKind)> {
    let bytes = src.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' {
            let end = scan_string(bytes, i, false);
            let mut k = end;
            while k < bytes.len() && bytes[k].is_ascii_whitespace() {
                k += 1;
            }
            let kind = if k < bytes.len() && bytes[k] == b':' { TokKind::Key } else { TokKind::String };
            push_span(&mut out, i, end, kind);
            i = end;
        } else if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            let end = scan_line_comment(bytes, i);
            push_span(&mut out, i, end, TokKind::Comment);
            i = end;
        } else if b.is_ascii_digit() || (b == b'-' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit()) {
            let start = i;
            if b == b'-' {
                i += 1;
            }
            let end = scan_number(bytes, i, false);
            push_span(&mut out, start, end, TokKind::Number);
            i = end;
        } else if b.is_ascii_alphabetic() {
            let start = i;
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                i += 1;
            }
            let kind = match &src[start..i] {
                "true" | "false" | "null" => TokKind::Bool,
                _ => TokKind::Plain,
            };
            push_span(&mut out, start, i, kind);
        } else if matches!(b, b'{' | b'}' | b'[' | b']' | b':' | b',') {
            push_span(&mut out, i, i + 1, TokKind::Punct);
            i += 1;
        } else {
            let end = next_char_end(src, i);
            push_span(&mut out, i, end, TokKind::Plain);
            i = end;
        }
    }
    out
}

fn tokenize_expr(src: &str) -> Vec<(usize, usize, TokKind)> {
    let bytes = src.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if (b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/') || b == b'#' {
            let end = scan_line_comment(bytes, i);
            push_span(&mut out, i, end, TokKind::Comment);
            i = end;
        } else if b == b'(' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            let end = scan_iec_block_comment(bytes, i);
            push_span(&mut out, i, end, TokKind::Comment);
            i = end;
        } else if b == b'\'' || b == b'"' {
            let end = scan_string(bytes, i, false);
            push_span(&mut out, i, end, TokKind::String);
            i = end;
        } else if b.is_ascii_digit() || (b == b'.' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit()) {
            let start = i;
            if b == b'.' {
                i += 1;
            }
            let end = scan_number(bytes, i, false);
            push_span(&mut out, start, end, TokKind::Number);
            i = end;
        } else if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let low = src[start..i].to_ascii_lowercase();
            let kind = match low.as_str() {
                "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "atan2" | "sinh" | "cosh" | "tanh" | "exp"
                | "ln" | "log" | "log10" | "sqrt" | "abs" | "floor" | "ceil" | "round" | "sign" | "min" | "max"
                | "pow" | "hypot" | "clamp" | "step" | "ramp" | "if" | "eq" | "ne" | "lt" | "gt" | "le" | "ge"
                | "table" | "mat" | "grad" | "div" | "dot" | "curl" | "dx" | "dy" | "dz" | "dt" => TokKind::Builtin,
                "pi" | "e" | "tau" | "true" | "false" => TokKind::Bool,
                "x" | "y" | "z" | "t" | "u" | "u1" | "u2" | "u3" | "v" | "ux" | "uy" | "uz" | "vx" | "vy" | "vz" => {
                    TokKind::Variable
                }
                _ => TokKind::Plain,
            };
            push_span(&mut out, start, i, kind);
        } else if i + 1 < bytes.len()
            && matches!(&bytes[i..i + 2], b"<=" | b">=" | b"==" | b"!=" | b"<>" | b"&&" | b"||" | b":=" | b"**")
        {
            push_span(&mut out, i, i + 2, TokKind::Operator);
            i += 2;
        } else if matches!(b, b'+' | b'-' | b'*' | b'/' | b'^' | b'%' | b'<' | b'>' | b'=' | b'!') {
            push_span(&mut out, i, i + 1, TokKind::Operator);
            i += 1;
        } else if matches!(b, b'(' | b')' | b'[' | b']' | b',' | b';' | b':') {
            push_span(&mut out, i, i + 1, TokKind::Punct);
            i += 1;
        } else {
            let end = next_char_end(src, i);
            push_span(&mut out, i, end, TokKind::Plain);
            i = end;
        }
    }
    out
}

fn tokenize_fsm(src: &str) -> Vec<(usize, usize, TokKind)> {
    let bytes = src.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if (b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/') || b == b'#' {
            let end = scan_line_comment(bytes, i);
            push_span(&mut out, i, end, TokKind::Comment);
            i = end;
        } else if b == b'(' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            let end = scan_iec_block_comment(bytes, i);
            push_span(&mut out, i, end, TokKind::Comment);
            i = end;
        } else if b == b'\'' || b == b'"' {
            let end = scan_string(bytes, i, false);
            push_span(&mut out, i, end, TokKind::String);
            i = end;
        } else if b.is_ascii_digit() {
            let end = scan_number(bytes, i, false);
            push_span(&mut out, i, end, TokKind::Number);
            i = end;
        } else if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let low = src[start..i].to_ascii_lowercase();
            let kind = match low.as_str() {
                "when" | "and" | "or" | "not" | "dwell" => TokKind::Keyword,
                "u1" | "u2" | "u3" | "u4" | "t" => TokKind::Variable,
                "true" | "false" => TokKind::Bool,
                _ => TokKind::Plain,
            };
            push_span(&mut out, start, i, kind);
        } else if i + 1 < bytes.len() && matches!(&bytes[i..i + 2], b"->" | b"<=" | b">=" | b"==" | b"!=" | b"<>") {
            push_span(&mut out, i, i + 2, TokKind::Operator);
            i += 2;
        } else if matches!(b, b'=' | b'<' | b'>' | b'+' | b'-' | b'*' | b'/') {
            push_span(&mut out, i, i + 1, TokKind::Operator);
            i += 1;
        } else if matches!(b, b';' | b',' | b'(' | b')' | b'[' | b']' | b':') {
            push_span(&mut out, i, i + 1, TokKind::Punct);
            i += 1;
        } else {
            let end = next_char_end(src, i);
            push_span(&mut out, i, end, TokKind::Plain);
            i = end;
        }
    }
    out
}

fn tokenize_plain(src: &str) -> Vec<(usize, usize, TokKind)> {
    let bytes = src.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'#' || (b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/') {
            let end = scan_line_comment(bytes, i);
            push_span(&mut out, i, end, TokKind::Comment);
            i = end;
        } else if b == b'"' || b == b'\'' {
            let end = scan_string(bytes, i, false);
            push_span(&mut out, i, end, TokKind::String);
            i = end;
        } else if b.is_ascii_digit() || (b == b'-' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit()) {
            let start = i;
            if b == b'-' {
                i += 1;
            }
            let end = scan_number(bytes, i, false);
            push_span(&mut out, start, end, TokKind::Number);
            i = end;
        } else if matches!(b, b';' | b',' | b':') {
            push_span(&mut out, i, i + 1, TokKind::Punct);
            i += 1;
        } else {
            let end = next_char_end(src, i);
            push_span(&mut out, i, end, TokKind::Plain);
            i = end;
        }
    }
    out
}
