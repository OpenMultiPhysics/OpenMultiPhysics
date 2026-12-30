//! Materials editor: one place for all materials of a model. Library tab: the model's own (user) materials and
//! the global library (built-in presets and the materials of installed material packages) grouped by type, filters by physics (which properties a material defines), the full
//! property table with temperature-dependent laws, duplicate / delete / new, import / export of material files
//! and backup / restore of the user library. Assignments tab: every component of the map that has material
//! fields, with the material it currently carries and a multi-select assignment.
//!
//! A component does not store a material name: assigning copies the material's properties into the
//! component's attributes ([`omp::materials::apply_material_to_component_params`]). The material of a
//! component is recognized again by comparing those attributes with every known material.
//! Other code reaches the window through [`request_open`] / [`request_new`] (egui memory).

use super::{detach, icons, numfield, props, tables_window, theme, viewkit};
use eframe::egui::{self, RichText};
use omp::library::Domain;
use omp::materials::{
    self, MaterialAppearance, MaterialCategory, MaterialDef, MaterialLibraryFile, MaterialState, PhysicsDomain,
    PropLaw, TableInterp, UvMode,
};
use omp::model::{Component, Project, Value};
use std::collections::{BTreeMap, HashMap};
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, OnceLock};

fn open_id() -> egui::Id {
    egui::Id::unique("omp_materials_editor_open")
}

fn state_id(doc_id: u64) -> egui::Id {
    egui::Id::unique(("omp_materials_editor_state", doc_id))
}

fn req_id() -> egui::Id {
    egui::Id::unique("omp_materials_editor_request")
}

#[derive(Clone, Default)]
struct Req {
    select: Option<String>,
    create: bool,
}

/// The global material library: the built-in presets and the materials of installed material packages (cached, see
/// [`omp::materials::library_materials`]).
fn library() -> Arc<materials::LibraryMaterials> {
    materials::library_materials()
}

/// `tables` plus the tables a package material refers to that `tables` lacks (borrowed when nothing is missing).
fn tables_for<'a>(
    m: &MaterialDef,
    tables: &'a [materials::TableAsset],
) -> std::borrow::Cow<'a, [materials::TableAsset]> {
    if m.referenced_tables().iter().any(|n| materials::find_table(tables, n).is_none()) {
        let mut t = tables.to_vec();
        materials::import_library_tables(m, &mut t);
        std::borrow::Cow::Owned(t)
    } else {
        std::borrow::Cow::Borrowed(tables)
    }
}

pub fn is_open(ctx: &egui::Context) -> bool {
    viewkit::window_open(ctx, open_id())
}

pub fn set_open(ctx: &egui::Context, open: bool) {
    viewkit::set_window_open(ctx, open_id(), open);
}

/// Opens the editor, optionally selecting a material by id or name.
pub fn request_open(ctx: &egui::Context, select: Option<&str>) {
    ctx.data_mut(|d| {
        let r = d.get_temp_mut_or_default::<Req>(req_id());
        if let Some(s) = select {
            r.select = Some(s.to_string());
        }
    });
    set_open(ctx, true);
}

/// Queues selecting a material by id or name the next time the Materials editor renders,
/// without opening a detached native window (safe when opening the modal sheet).
pub fn request_open_material(ctx: &egui::Context, id_or_name: &str) {
    ctx.data_mut(|d| {
        let r = d.get_temp_mut_or_default::<Req>(req_id());
        r.select = Some(id_or_name.to_string());
    });
}

/// Creates a new user material in the model, selects it and opens the editor.
pub fn request_new(ctx: &egui::Context) {
    ctx.data_mut(|d| d.get_temp_mut_or_default::<Req>(req_id()).create = true);
    set_open(ctx, true);
}

/// Component kinds with material fields (the kinds [`omp::materials::apply_material_to_component_params`] fills).
pub fn accepts_material(kind: &str) -> bool {
    matches!(
        kind,
        "body"
            | "fe_solid"
            | "fe_shell"
            | "fe_line"
            | "peri_solid"
            | "dielectric_region"
            | "th_mass"
            | "th_conduction"
            | "th_radiation"
            | "radiation_bc"
            | "mag_core"
            | "mag_pm"
            | "mag_magnet"
            | "mag_winding"
    )
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum Tab {
    #[default]
    Library,
    Assignments,
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum Source {
    #[default]
    All,
    Mine,
    Presets,
}

#[derive(Clone, PartialEq, Default)]
enum Sel {
    #[default]
    None,
    Preset(String),
    User(usize),
}

#[derive(Clone)]
struct MatUi {
    tab: Tab,
    search: String,
    cat: Option<MaterialCategory>,
    phys: [bool; 7],
    source: Source,
    sel: Sel,
    temp_k: f64,
    status: Option<(viewkit::Severity, String)>,
    overwrite: bool,
    pending_restore: Option<MaterialLibraryFile>,
    asg_sel: Vec<u32>,
    asg_pick: Option<String>,
    asg_filter: String,
    asg_inspect: Option<u32>,
}

impl Default for MatUi {
    fn default() -> Self {
        MatUi {
            tab: Tab::Library,
            search: String::new(),
            cat: None,
            phys: [false; 7],
            source: Source::All,
            sel: Sel::None,
            temp_k: materials::T_REF_K,
            status: None,
            overwrite: false,
            pending_restore: None,
            asg_sel: Vec::new(),
            asg_pick: None,
            asg_filter: String::new(),
            asg_inspect: None,
        }
    }
}

impl MatUi {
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

/// File of the user's own material library (shared by all models of this user).
fn user_library_path() -> std::path::PathBuf {
    omp::mcp::config::config_dir().join("user_materials.json")
}

/// The user library `old` with the model's materials merged in by id: an entry with the same id is replaced, the
/// others are kept. Returns the merged library and the `(added, replaced, kept)` material counts.
fn merge_user_library(
    mut old: MaterialLibraryFile,
    mats: &[MaterialDef],
    tables: &[materials::TableAsset],
) -> (MaterialLibraryFile, (usize, usize, usize)) {
    let used: Vec<String> = mats.iter().flat_map(|m| m.referenced_tables()).collect();
    let incoming = MaterialLibraryFile {
        materials: mats.to_vec(),
        tables: tables.iter().filter(|t| used.iter().any(|u| u.eq_ignore_ascii_case(&t.name))).cloned().collect(),
        ..Default::default()
    };
    let before = old.materials.len();
    let (added, replaced) = materials::merge_library(&mut old.materials, &mut old.tables, incoming, true);
    (old, (added, replaced, before.saturating_sub(replaced)))
}

/// Saves the model's materials into the user library file. The previous file is copied to `<name>.json.bak`,
/// the new one is written beside it and renamed over it. A file that cannot be read is left alone.
fn save_user_library(
    path: &std::path::Path,
    mats: &[MaterialDef],
    tables: &[materials::TableAsset],
) -> Result<(usize, usize, usize), String> {
    let at = |p: &std::path::Path, e: std::io::Error| format!("{}: {e}", p.display());
    let old = if path.exists() {
        let text = std::fs::read_to_string(path).map_err(|e| at(path, e))?;
        match materials::parse_library_json(&text) {
            Ok(file) => file,
            // a library saved without any material is valid, though not importable
            Err(e) => serde_json::from_str::<MaterialLibraryFile>(&text)
                .ok()
                .filter(|f| f.kind == "omp-material-library" && f.materials.is_empty() && f.tables.is_empty())
                .ok_or_else(|| format!("{} is not a readable material library ({e})", path.display()))?,
        }
    } else {
        MaterialLibraryFile::default()
    };
    let (merged, counts) = merge_user_library(old, mats, tables);
    let text = materials::export_library_json(&merged.materials, &merged.tables, true);
    if path.exists() {
        let bak = path.with_extension("json.bak");
        std::fs::copy(path, &bak).map_err(|e| at(&bak, e))?;
    }
    let tmp = path.with_extension("json.tmp");
    write_file(&tmp, &text)?;
    std::fs::rename(&tmp, path).map_err(|e| at(path, e))?;
    Ok(counts)
}

/// Status banner with a close button. True when it was dismissed.
pub(super) fn dismiss_banner(ui: &mut egui::Ui, sev: viewkit::Severity, msg: &str) -> bool {
    ui.horizontal_top(|ui| {
        let close = viewkit::row_action(ui, icons::ui::CLOSE, "Dismiss").clicked();
        viewkit::status_banner(ui, sev, msg);
        close
    })
    .inner
}

fn apply_requests(ctx: &egui::Context, project: &mut Project, st: &mut MatUi) -> bool {
    let mut changed = false;
    if let Some(r) = ctx.data_mut(|d| d.remove_temp::<Req>(req_id())) {
        st.tab = Tab::Library;
        st.status = None;
        if r.create {
            let m = materials::new_user_material(&project.materials);
            project.materials.push(m);
            st.sel = Sel::User(project.materials.len() - 1);
            changed = true;
        } else if let Some(q) = r.select {
            let q = q.trim().to_lowercase();
            if let Some(i) =
                project.materials.iter().position(|m| m.id.to_lowercase() == q || m.name.to_lowercase() == q)
            {
                st.sel = Sel::User(i);
            } else if let Some(m) = library().iter().find(|m| m.id.to_lowercase() == q || m.name.to_lowercase() == q) {
                st.sel = Sel::Preset(m.id.clone());
            }
        }
    }
    changed
}

/// Renders the Materials editor body inline (for modal sheets or embedded containers) and handles
/// queued [`request_open`] / [`request_new`] calls. Returns `true` when `project` changed.
pub fn show_contents(ui: &mut egui::Ui, doc_id: u64, project: &mut Project) -> bool {
    let sid = state_id(doc_id);
    let mut st = ui.ctx().data_mut(|d| d.remove_temp::<MatUi>(sid)).unwrap_or_default();
    let mut changed = apply_requests(ui.ctx(), project, &mut st);
    changed |= window_body(ui, &mut st, project);
    ui.ctx().data_mut(|d| d.insert_temp(sid, st));
    changed
}

/// Draws the Materials editor window and handles requests made through [`request_open`] / [`request_new`].
/// True when the project changed.
pub fn show(ctx: &egui::Context, doc_id: u64, project: &mut Project) -> bool {
    let mut open = is_open(ctx);
    if !open {
        return false;
    }
    let mut changed = false;
    detach::native_window(ctx, "materials_editor", "Materials editor", [1000.0, 700.0], &mut open, |ui| {
        changed |= show_contents(ui, doc_id, project);
    });
    if open != is_open(ctx) {
        ctx.data_mut(|d| d.insert_temp(open_id(), open));
    }
    changed
}

fn json_dialog() -> rfd::FileDialog {
    rfd::FileDialog::new().add_filter("Material library (JSON)", &["json"])
}

/// Save dialog of the material library file type.
fn save_json(name: impl Into<String>) -> Option<std::path::PathBuf> {
    viewkit::save_dialog("Material library (JSON)", &["json"], name)
}

fn write_file(path: &std::path::Path, text: &str) -> Result<(), String> {
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
}

fn read_library(path: &std::path::Path) -> Result<MaterialLibraryFile, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    materials::parse_library_json(&text)
}

fn window_body(ui: &mut egui::Ui, st: &mut MatUi, project: &mut Project) -> bool {
    let mut changed = false;
    ui.horizontal_wrapped(|ui| {
        ui.selectable_value(
            &mut st.tab,
            Tab::Library,
            RichText::new(format!(
                "Library ({} mine, {} in the library)",
                project.materials.len(),
                library().entries.len()
            ))
            .strong(),
        );
        ui.selectable_value(&mut st.tab, Tab::Assignments, RichText::new("Assignments").strong());
        ui.separator();
        if ui
            .button("Import…")
            .on_hover_text("Add the materials (and tables) of a material file, a JSON array or a single material")
            .clicked()
            && let Some(path) = json_dialog().pick_file()
        {
            match read_library(&path) {
                Ok(file) => {
                    let (added, replaced) =
                        materials::merge_library(&mut project.materials, &mut project.tables, file, st.overwrite);
                    st.set_ok(format!("Imported {added} new, {replaced} replaced from {}", path.display()));
                    changed = true;
                }
                Err(e) => st.set_err(format!("Import failed: {e}")),
            }
        }
        ui.checkbox(&mut st.overwrite, "overwrite same id").on_hover_text(
            "Import and restore replace materials and tables that already exist instead of adding copies",
        );
        if ui
            .button("Export all…")
            .on_hover_text("Write all materials of this model (with the tables they use) to a file")
            .clicked()
            && let Some(path) = save_json("materials.json")
        {
            let text = materials::export_library_json(&project.materials, &project.tables, false);
            match write_file(&path, &text) {
                Ok(()) => {
                    let n = viewkit::plural(project.materials.len(), "material");
                    st.set_ok(format!("Exported {n} to {}", path.display()));
                }
                Err(e) => st.set_err(format!("Export failed: {e}")),
            }
        }
        ui.menu_button("Backup / restore", |ui| {
            if ui
                .button("Back up user library…")
                .on_hover_text("All materials and all tables of this model in one file")
                .clicked()
            {
                if let Some(path) = save_json("omp_materials_backup.json") {
                    let text = materials::export_library_json(&project.materials, &project.tables, true);
                    match write_file(&path, &text) {
                        Ok(()) => st.set_ok(format!("Backup written to {}", path.display())),
                        Err(e) => st.set_err(format!("Backup failed: {e}")),
                    }
                }
                ui.close();
            }
            if ui.button("Restore: merge from backup…").clicked() {
                if let Some(path) = json_dialog().pick_file() {
                    match read_library(&path) {
                        Ok(file) => {
                            let (added, replaced) = materials::merge_library(
                                &mut project.materials,
                                &mut project.tables,
                                file,
                                st.overwrite,
                            );
                            st.set_ok(format!("Restored {added} new, {replaced} replaced from {}", path.display()));
                            changed = true;
                        }
                        Err(e) => st.set_err(format!("Restore failed: {e}")),
                    }
                }
                ui.close();
            }
            if ui
                .button("Restore: replace all…")
                .on_hover_text(
                    "Replaces the materials and tables of this model by the contents of a backup (asks to confirm)",
                )
                .clicked()
            {
                if let Some(path) = json_dialog().pick_file() {
                    match read_library(&path) {
                        Ok(file) => st.pending_restore = Some(file),
                        Err(e) => st.set_err(format!("Restore failed: {e}")),
                    }
                }
                ui.close();
            }
            ui.separator();
            let p = user_library_path();
            if ui
                .add_enabled(!project.materials.is_empty(), egui::Button::new("Save my materials to the user library"))
                .on_hover_text(format!("Adds or replaces them by id in {}; other entries are kept", p.display()))
                .on_disabled_hover_text("The model has no materials of its own to save")
                .clicked()
            {
                match save_user_library(&p, &project.materials, &project.tables) {
                    Ok((added, replaced, kept)) => st.set_ok(format!(
                        "Saved to the user library: {added} added, {replaced} replaced, {kept} kept ({})",
                        p.display()
                    )),
                    Err(e) => st.set_err(format!("Save failed: {e}")),
                }
                ui.close();
            }
            if ui
                .add_enabled(p.exists(), egui::Button::new("Load the user library into this model"))
                .on_hover_text("Adds the materials saved in the user library to this model")
                .on_disabled_hover_text("No user library has been saved yet")
                .clicked()
            {
                match read_library(&p) {
                    Ok(file) => {
                        let (added, replaced) =
                            materials::merge_library(&mut project.materials, &mut project.tables, file, st.overwrite);
                        st.set_ok(format!("Loaded {added} new, {replaced} replaced from the user library"));
                        changed = true;
                    }
                    Err(e) => st.set_err(format!("Load failed: {e}")),
                }
                ui.close();
            }
        });
    });
    if let Some(file) = st.pending_restore.clone() {
        let dark = ui.visuals().dark_mode;
        viewkit::status_banner(
            ui,
            viewkit::Severity::Warn,
            &format!(
                "Replace all {} materials and {} tables of this model by {} materials and {} tables from the backup?",
                project.materials.len(),
                project.tables.len(),
                file.materials.len(),
                file.tables.len()
            ),
        );
        ui.horizontal_wrapped(|ui| {
            let err_bg = theme::solid_error_bg(dark);
            if ui
                .add(egui::Button::new(RichText::new("Replace all").color(theme::on_solid(err_bg))).fill(err_bg))
                .clicked()
            {
                project.materials = file.materials.clone();
                project.tables = file.tables.clone();
                st.sel = Sel::None;
                st.pending_restore = None;
                st.set_ok("Model materials and tables replaced from the backup");
                changed = true;
            }
            if ui.button("Cancel").clicked() {
                st.pending_restore = None;
            }
        });
    }
    if let Some((sev, msg)) = &st.status
        && dismiss_banner(ui, *sev, msg)
    {
        st.status = None;
    }
    ui.separator();
    match st.tab {
        Tab::Library => changed |= library_tab(ui, st, project),
        Tab::Assignments => changed |= assignments_tab(ui, st, project),
    }
    changed
}

fn passes(st: &MatUi, m: &MaterialDef) -> bool {
    if let Some(c) = st.cat
        && m.category != c
    {
        return false;
    }
    let q = st.search.trim().to_lowercase();
    if !q.is_empty()
        && !(m.name.to_lowercase().contains(&q)
            || m.id.to_lowercase().contains(&q)
            || m.description.to_lowercase().contains(&q)
            || m.category.label().to_lowercase().contains(&q))
    {
        return false;
    }
    if st.phys.iter().any(|&b| b) {
        let ph = m.physics();
        for (i, d) in PhysicsDomain::ALL.iter().enumerate() {
            if st.phys[i] && !ph.contains(d) {
                return false;
            }
        }
    }
    true
}

/// Distinct domain color for physics tags from the shared theme palette (WCAG AA text contrast).
fn physics_color(d: PhysicsDomain, dark: bool) -> egui::Color32 {
    let base = match d {
        PhysicsDomain::Mechanical => theme::domain_color(Domain::Mech, dark),
        PhysicsDomain::Thermal => theme::domain_color(Domain::Heat, dark),
        PhysicsDomain::Electrical => theme::domain_color(Domain::Electric, dark),
        PhysicsDomain::Magnetic => theme::domain_color(Domain::Magnetic, dark),
        PhysicsDomain::Fluid => theme::domain_color(Domain::Fluid, dark),
        PhysicsDomain::Acoustic => theme::domain_color(Domain::Acoustic, dark),
        PhysicsDomain::Optical => return theme::series_text(4, dark),
    };
    theme::adapt_text_for_theme(base, dark)
}

/// Render color-coded short physics tags (`M`, `T`, `E`, `Mg`, `F`, `A`, `O`) next to a material.
fn physics_tags(ui: &mut egui::Ui, m: &MaterialDef) {
    let dark = ui.visuals().dark_mode;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 3.0;
        for d in m.physics() {
            ui.label(RichText::new(d.tag()).small().color(physics_color(d, dark))).on_hover_text(d.label());
        }
    });
}

/// Draws a small rounded color swatch dot using the material's effective appearance.
fn paint_swatch_dot(ui: &mut egui::Ui, app: &MaterialAppearance) {
    let size = egui::vec2(12.0, 12.0);
    let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
    let painter = ui.painter();
    let center = rect.center();
    let r = 5.0;
    let alpha = ((app.opacity.clamp(0.0, 1.0) * 255.0).round() as u8).min(app.color[3]);
    if alpha < 245 {
        // Subtle 2x2 checkerboard behind translucent swatches.
        let half = r * 0.7;
        let q = [
            egui::Rect::from_min_max(center - egui::vec2(half, half), center),
            egui::Rect::from_min_max(center, center + egui::vec2(half, half)),
            egui::Rect::from_min_max(egui::pos2(center.x, center.y - half), egui::pos2(center.x + half, center.y)),
            egui::Rect::from_min_max(egui::pos2(center.x - half, center.y), egui::pos2(center.x, center.y + half)),
        ];
        painter.rect_filled(q[0], 0.0, egui::Color32::from_gray(195));
        painter.rect_filled(q[1], 0.0, egui::Color32::from_gray(195));
        painter.rect_filled(q[2], 0.0, egui::Color32::from_gray(135));
        painter.rect_filled(q[3], 0.0, egui::Color32::from_gray(135));
    }
    let fill = egui::Color32::from_rgba_unmultiplied(app.color[0], app.color[1], app.color[2], alpha.max(60));
    painter.circle_filled(center, r, fill);
    let border = if ui.visuals().dark_mode {
        egui::Color32::from_rgba_unmultiplied(255, 255, 255, 55)
    } else {
        egui::Color32::from_rgba_unmultiplied(0, 0, 0, 55)
    };
    painter.circle_stroke(center, r, egui::Stroke::new(1.0, border));
}

// ---- appearance preview (path-traced sphere on a worker thread) ------------------------------------------------------------

const PREVIEW_PX: u32 = 160;
const PREVIEW_SPP: u32 = 64;
const PREVIEW_DEBOUNCE: std::time::Duration = std::time::Duration::from_millis(300);

type PreviewMsg = (u64, Result<Vec<u8>, String>);

struct Preview {
    /// appearance the sphere should show, and when it last changed
    want: Option<MaterialAppearance>,
    want_base: Option<std::path::PathBuf>,
    want_at: std::time::Instant,
    /// appearance of the request that was sent last
    sent: Option<MaterialAppearance>,
    /// generation of the last request; results of older ones are dropped
    generation: u64,
    in_flight: bool,
    tex: Option<egui::TextureHandle>,
    err: Option<String>,
    tx: std::sync::mpsc::Sender<PreviewMsg>,
    rx: std::sync::mpsc::Receiver<PreviewMsg>,
}

fn preview_state() -> &'static Mutex<Preview> {
    static S: OnceLock<Mutex<Preview>> = OnceLock::new();
    S.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel();
        Mutex::new(Preview {
            want: None,
            want_base: None,
            want_at: std::time::Instant::now(),
            sent: None,
            generation: 0,
            in_flight: false,
            tex: None,
            err: None,
            tx,
            rx,
        })
    })
}

fn model_dir_id() -> egui::Id {
    egui::Id::unique("mat_ed_model_dir")
}

/// Tells the Materials editor the folder of the open model: texture paths inside it are stored relative to it, and relative
/// paths are resolved against it. `None` for a model that was not saved yet (paths are then stored absolute).
pub fn set_model_dir(ctx: &egui::Context, dir: Option<std::path::PathBuf>) {
    ctx.data_mut(|d| match dir {
        Some(p) => {
            d.insert_temp(model_dir_id(), p);
        }
        None => {
            d.remove_temp::<std::path::PathBuf>(model_dir_id());
        }
    });
}

fn model_dir(ctx: &egui::Context) -> Option<std::path::PathBuf> {
    ctx.data(|d| d.get_temp::<std::path::PathBuf>(model_dir_id()))
}

/// Shaded sphere of `app` traced on the GPU by a worker thread (debounced, stale results dropped). Falls back to the flat swatch
/// sphere while there is no image and when the renderer is unavailable.
fn appearance_preview(ui: &mut egui::Ui, app: &MaterialAppearance, size: f32) {
    let ctx = ui.ctx().clone();
    let base = model_dir(&ctx);
    let busy;
    let mut tex = None;
    let mut err = None;
    {
        let Ok(mut st) = preview_state().lock() else {
            paint_appearance_sphere(ui, app, size);
            return;
        };
        while let Ok((g, res)) = st.rx.try_recv() {
            if g != st.generation {
                continue;
            }
            st.in_flight = false;
            match res {
                Ok(px) if px.len() == (PREVIEW_PX * PREVIEW_PX * 4) as usize => {
                    let img = egui::ColorImage::from_rgba_unmultiplied([PREVIEW_PX as usize, PREVIEW_PX as usize], &px);
                    match &mut st.tex {
                        Some(t) => t.set(img, egui::TextureOptions::LINEAR),
                        None => st.tex = Some(ctx.load_texture("mat_ed_preview", img, egui::TextureOptions::LINEAR)),
                    }
                    st.err = None;
                }
                Ok(_) => st.err = Some("preview has the wrong size".into()),
                Err(e) => st.err = Some(e),
            }
        }
        if st.want.as_ref() != Some(app) || st.want_base != base {
            st.want = Some(app.clone());
            st.want_base = base.clone();
            st.want_at = std::time::Instant::now();
        }
        let pending = st.sent.as_ref() != Some(app);
        if pending && !st.in_flight {
            let waited = st.want_at.elapsed();
            if waited >= PREVIEW_DEBOUNCE {
                st.generation += 1;
                st.in_flight = true;
                st.sent = Some(app.clone());
                let (gen_, tx, a, b, c2) = (st.generation, st.tx.clone(), app.clone(), base.clone(), ctx.clone());
                std::thread::spawn(move || {
                    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        omp::render::preview::material_preview(&a, b.as_deref(), PREVIEW_PX, PREVIEW_SPP)
                    }))
                    .unwrap_or_else(|_| Err("preview renderer failed".into()));
                    let _ = tx.send((gen_, r));
                    c2.request_repaint();
                });
            } else {
                ctx.request_repaint_after(PREVIEW_DEBOUNCE - waited);
            }
        }
        busy = st.in_flight || pending;
        // a failed render keeps the flat sphere; the error is shown until the appearance changes
        if st.err.is_none() || pending {
            tex = st.tex.clone();
        }
        if !pending {
            err = st.err.clone();
        }
    }
    let show_tex = tex.filter(|_| err.is_none());
    match show_tex {
        Some(t) => {
            let (rect, _) = ui.allocate_exact_size(egui::vec2(size, size), egui::Sense::hover());
            let dark = ui.visuals().dark_mode;
            ui.painter().rect_filled(rect, theme::r_md() as f32, theme::well_fill(dark));
            ui.painter().image(
                t.id(),
                rect.shrink(1.0),
                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                egui::Color32::WHITE,
            );
            if busy {
                egui::Spinner::new().size(14.0).paint_at(
                    ui,
                    egui::Rect::from_center_size(rect.right_top() + egui::vec2(-12.0, 12.0), egui::vec2(14.0, 14.0)),
                );
            }
        }
        None => {
            paint_appearance_sphere(ui, app, size);
            if busy && err.is_none() {
                let r = ui.min_rect();
                egui::Spinner::new().size(14.0).paint_at(
                    ui,
                    egui::Rect::from_center_size(egui::pos2(r.right() - 12.0, r.top() + 12.0), egui::vec2(14.0, 14.0)),
                );
            }
        }
    }
    if busy {
        ctx.request_repaint_after(std::time::Duration::from_millis(100));
    }
    if let Some(e) = err {
        let short: String = e.chars().take(80).collect();
        ui.label(RichText::new(format!("preview unavailable: {short}")).small().weak()).on_hover_text(e);
    }
}

fn uv_label(m: UvMode) -> &'static str {
    match m {
        UvMode::Auto => "Auto",
        UvMode::Triplanar => "Triplanar",
        UvMode::Uv => "Mesh UVs",
    }
}

/// One texture-map row: file name with a warning when the file cannot be found, a pick and a clear button. True when changed.
fn texture_row(ui: &mut egui::Ui, label: &str, slot: &mut Option<String>, base: Option<&std::path::Path>) -> bool {
    let mut changed = false;
    let dark = ui.visuals().dark_mode;
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new(label).small());
        if ui.small_button("Choose…").clicked()
            && let Some(p) = rfd::FileDialog::new()
                .set_title(format!("{label} texture"))
                .add_filter("Images", &["png", "jpg", "jpeg", "hdr", "exr"])
                .pick_file()
        {
            let stored = match base.and_then(|b| p.strip_prefix(b).ok()) {
                Some(rel) => rel.to_string_lossy().into_owned(),
                None => p.to_string_lossy().into_owned(),
            };
            *slot = Some(stored);
            changed = true;
        }
        if let Some(path) = slot.clone() {
            let name = std::path::Path::new(&path)
                .file_name()
                .map_or_else(|| path.clone(), |f| f.to_string_lossy().into_owned());
            ui.label(RichText::new(name).small().monospace()).on_hover_text(&path);
            if materials::resolve_texture(&path, base).is_none() {
                ui.label(RichText::new("⚠").color(theme::warn(dark))).on_hover_text("File not found");
            }
            if icons::tool_button(ui, icons::ui::CLOSE, 12.0, "Clear").clicked() {
                *slot = None;
                changed = true;
            }
        } else {
            ui.label(RichText::new("none").small().weak());
        }
    });
    changed
}

/// Controls of the physically based fields beyond color, metallic, roughness and opacity. True when `app` changed.
fn pbr_controls(ui: &mut egui::Ui, app: &mut MaterialAppearance, base: Option<&std::path::Path>) -> bool {
    let mut ed = false;
    ed |= ui
        .add(egui::Slider::new(&mut app.transmission, 0.0..=1.0).text("Transmission").max_decimals(2))
        .on_hover_text("Fraction of light passing through (glass, water, plastics)")
        .changed();
    ui.horizontal_wrapped(|ui| {
        ui.label("IOR");
        ed |= numfield::bounded_drag(ui, &mut app.ior, 1.0, 3.0, |dv| dv.speed(0.005).max_decimals(3)).changed();
        egui::ComboBox::from_id_salt("mat_ed_ior_presets").selected_text("preset").width(90.0).show_ui(ui, |ui| {
            for (n, v) in [
                ("Glass 1.5", 1.5f32),
                ("Water 1.333", 1.333),
                ("PMMA 1.49", 1.49),
                ("PC 1.585", 1.585),
                ("Diamond 2.42", 2.42),
            ] {
                if ui.selectable_label((app.ior - v).abs() < 1e-4, n).clicked() {
                    app.ior = v;
                    ed = true;
                }
            }
        });
    });
    ui.horizontal_wrapped(|ui| {
        ui.label("Emissive");
        ed |= ui.color_edit_button_srgb(&mut app.emissive).changed();
        ed |= numfield::bounded_drag(ui, &mut app.emissive_strength, 0.0, 1000.0, |dv| {
            dv.speed(0.05).prefix("strength ")
        })
        .changed();
    });
    ui.label(RichText::new("Texture maps").small().strong());
    ed |= texture_row(ui, "Base color", &mut app.maps.base_color, base);
    ed |= texture_row(ui, "Normal", &mut app.maps.normal, base);
    ed |= texture_row(ui, "Roughness / metallic", &mut app.maps.roughness_metallic, base);
    ed |= texture_row(ui, "Opacity", &mut app.maps.opacity, base);
    ui.horizontal_wrapped(|ui| {
        ui.label("UV mapping");
        egui::ComboBox::from_id_salt("mat_ed_uv_mode").selected_text(uv_label(app.uv_mode)).show_ui(ui, |ui| {
            for m in [UvMode::Auto, UvMode::Triplanar, UvMode::Uv] {
                ed |= ui.selectable_value(&mut app.uv_mode, m, uv_label(m)).changed();
            }
        });
        ui.add_enabled_ui(app.uv_mode != UvMode::Uv, |ui| {
            ed |= numfield::bounded_drag(ui, &mut app.uv_scale, 0.001, 1000.0, |dv| dv.speed(0.01).suffix(" m"))
                .on_hover_text("Size of one texture tile in meters (triplanar mapping)")
                .on_disabled_hover_text("Unused with mesh UV mapping")
                .changed();
        });
    });
    ed
}

/// Draws a live shaded sphere preview of a [`MaterialAppearance`] (base color, metallic sheen,
/// roughness highlight, and opacity over a checkerboard when translucent).
fn paint_appearance_sphere(ui: &mut egui::Ui, app: &MaterialAppearance, size: f32) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(size, size), egui::Sense::hover());
    let painter = ui.painter();
    let dark = ui.visuals().dark_mode;
    let bg = theme::well_fill(dark);
    let border = theme::border_default(dark);
    painter.rect(rect, theme::r_md() as f32, bg, egui::Stroke::new(1.0, border), egui::StrokeKind::Inside);

    let opacity = app.opacity.clamp(0.05, 1.0);
    if opacity < 0.99 {
        let cell = 8.0;
        let inner = rect.shrink(2.0);
        let nx = (inner.width() / cell).ceil() as usize;
        let ny = (inner.height() / cell).ceil() as usize;
        let c0 = if dark { egui::Color32::from_gray(52) } else { egui::Color32::from_gray(215) };
        let c1 = if dark { egui::Color32::from_gray(76) } else { egui::Color32::from_gray(180) };
        for iy in 0..ny {
            for ix in 0..nx {
                let x0 = inner.min.x + ix as f32 * cell;
                let y0 = inner.min.y + iy as f32 * cell;
                let tile = egui::Rect::from_min_max(
                    egui::pos2(x0, y0),
                    egui::pos2((x0 + cell).min(inner.max.x), (y0 + cell).min(inner.max.y)),
                );
                painter.rect_filled(tile, 0.0, if (ix + iy) % 2 == 0 { c0 } else { c1 });
            }
        }
    }

    let center = rect.center();
    let rad = size * 0.39;
    let br = app.color[0] as f32 / 255.0;
    let bg_c = app.color[1] as f32 / 255.0;
    let bb = app.color[2] as f32 / 255.0;
    let metallic = app.metallic.clamp(0.0, 1.0);
    let roughness = app.roughness.clamp(0.02, 1.0);
    let alpha = (opacity * 255.0).round().clamp(12.0, 255.0) as u8;

    // Soft drop shadow on the backing card.
    painter.circle_filled(
        center + egui::vec2(2.0, 3.0),
        rad * 0.96,
        egui::Color32::from_rgba_unmultiplied(0, 0, 0, (48.0 * opacity) as u8),
    );

    // Concentric lit rings offset toward the upper-left key light.
    let light_off = egui::vec2(-rad * 0.34, -rad * 0.34);
    let steps = 16usize;
    for i in 0..steps {
        let t = i as f32 / (steps - 1) as f32; // 0 = outer limb, 1 = light pole
        let cur_r = rad * (1.0 - t * 0.88);
        let cur_c = center + light_off * (t * 0.92);
        // Diffuse + ambient + metallic contrast.
        let amb = 0.24 - 0.12 * metallic;
        let diff = (0.20 + 0.80 * t.powf(0.85)) * (1.0 - 0.25 * metallic) + 0.35 * metallic * t.powf(1.4);
        let k = (amb + diff).clamp(0.08, 1.25);
        // Subtle cool rim on low-roughness / translucent materials.
        let rim = if i == 0 { (1.0 - roughness) * 0.18 + (1.0 - opacity) * 0.22 } else { 0.0 };
        let r = ((br * k + rim * 0.6) * 255.0).clamp(0.0, 255.0) as u8;
        let g = ((bg_c * k + rim * 0.7) * 255.0).clamp(0.0, 255.0) as u8;
        let b = ((bb * k + rim * 0.85) * 255.0).clamp(0.0, 255.0) as u8;
        let ring_a = if i == 0 && opacity < 0.99 { (alpha as f32 * 1.25).min(255.0) as u8 } else { alpha };
        painter.circle_filled(cur_c, cur_r, egui::Color32::from_rgba_unmultiplied(r, g, b, ring_a));
    }

    // Specular highlight lobe driven by roughness & metallic.
    let gloss = 1.0 - roughness;
    let spec_strength = (0.12 + 0.82 * gloss.powf(1.5)) * (0.55 + 0.45 * metallic);
    let spec_r = rad * (0.08 + 0.34 * roughness);
    let spec_pos = center + light_off * 0.95;
    // Metallic tints specular toward base color; dielectric stays near white.
    let sr = (1.0 - metallic) + metallic * (0.45 + 0.55 * br);
    let sg = (1.0 - metallic) + metallic * (0.45 + 0.55 * bg_c);
    let sb = (1.0 - metallic) + metallic * (0.45 + 0.55 * bb);
    for ring in [1.0f32, 0.55, 0.25] {
        let a = (spec_strength * (1.15 - 0.7 * ring) * 230.0).clamp(0.0, 240.0) as u8;
        painter.circle_filled(
            spec_pos,
            (spec_r * ring).max(1.5),
            egui::Color32::from_rgba_unmultiplied((sr * 255.0) as u8, (sg * 255.0) as u8, (sb * 255.0) as u8, a),
        );
    }

    // Crisp Fresnel outline.
    let stroke_col = egui::Color32::from_rgba_unmultiplied(
        (br * 120.0 + 60.0).clamp(0.0, 255.0) as u8,
        (bg_c * 120.0 + 60.0).clamp(0.0, 255.0) as u8,
        (bb * 120.0 + 60.0).clamp(0.0, 255.0) as u8,
        (110.0 + 80.0 * (1.0 - roughness)) as u8,
    );
    painter.circle_stroke(center, rad, egui::Stroke::new(1.0, stroke_col));
}

/// List rows of `items` grouped by collapsible category (alphabetical inside a group), only those passing the filters.
fn list_group(
    ui: &mut egui::Ui,
    st: &MatUi,
    scope: &str,
    items: &[(Sel, &MaterialDef, Option<&str>)],
    clicked: &mut Option<Sel>,
) {
    for cat in MaterialCategory::ALL {
        let mut v: Vec<&(Sel, &MaterialDef, Option<&str>)> =
            items.iter().filter(|(_, m, _)| m.category == cat && passes(st, m)).collect();
        if v.is_empty() {
            continue;
        }
        v.sort_by_key(|(_, m, _)| m.name.to_lowercase());
        egui::CollapsingHeader::new(RichText::new(format!("{} ({})", cat.label(), v.len())).small())
            .id_salt(("mat_ed_cat_grp", scope, cat.label()))
            .default_open(true)
            .show(ui, |ui| {
                for (sel, m, pkg) in v {
                    ui.horizontal_wrapped(|ui| {
                        paint_swatch_dot(ui, &m.effective_appearance());
                        let label = match pkg {
                            Some(p) => format!("{} [{p}]", m.name),
                            None => m.name.clone(),
                        };
                        if ui.selectable_label(st.sel == *sel, label).clicked() {
                            *clicked = Some(sel.clone());
                        }
                        physics_tags(ui, m);
                    });
                }
            });
    }
}

fn first_visible_material(st: &MatUi, project: &Project) -> Sel {
    if st.source != Source::Presets {
        for cat in MaterialCategory::ALL {
            let mut v: Vec<(usize, &MaterialDef)> = project
                .materials
                .iter()
                .enumerate()
                .filter(|(_, m)| m.category == cat && passes(st, m))
                .collect();
            if !v.is_empty() {
                v.sort_by_key(|(_, m)| m.name.to_lowercase());
                return Sel::User(v[0].0);
            }
        }
    }
    if st.source != Source::Mine {
        let lib = library();
        for cat in MaterialCategory::ALL {
            let mut v: Vec<&MaterialDef> = lib
                .entries
                .iter()
                .map(|e| &e.material)
                .filter(|m| m.category == cat && passes(st, m))
                .collect();
            if !v.is_empty() {
                v.sort_by_key(|m| m.name.to_lowercase());
                return Sel::Preset(v[0].id.clone());
            }
        }
    }
    Sel::None
}

fn library_tab(ui: &mut egui::Ui, st: &mut MatUi, project: &mut Project) -> bool {
    let mut changed = false;
    match &st.sel {
        Sel::User(i) if *i >= project.materials.len() => st.sel = Sel::None,
        Sel::Preset(id) if !library().entries.iter().any(|e| e.material.id == *id) => st.sel = Sel::None,
        _ => {}
    }
    if st.sel == Sel::None {
        st.sel = first_visible_material(st, project);
    }
    egui::Panel::left("mat_ed_list").default_size(300.0).resizable(true).show(ui, |ui| {
        viewkit::search_box(ui, ui.scope_id().with("mat_ed_search"), &mut st.search, "Search name, id, type…", None);
        ui.horizontal_wrapped(|ui| {
            egui::ComboBox::from_id_salt("mat_ed_cat")
                .selected_text(st.cat.map(|c| c.label()).unwrap_or("All types"))
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut st.cat, None, "All types");
                    for c in MaterialCategory::ALL {
                        ui.selectable_value(&mut st.cat, Some(c), c.label());
                    }
                });
            egui::ComboBox::from_id_salt("mat_ed_src")
                .selected_text(match st.source {
                    Source::All => "Mine + library",
                    Source::Mine => "Mine only",
                    Source::Presets => "Library only",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut st.source, Source::All, "Mine + library");
                    ui.selectable_value(&mut st.source, Source::Mine, "Mine only");
                    ui.selectable_value(&mut st.source, Source::Presets, "Library only");
                });
        });
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("has properties for").small().weak());
            for (i, d) in PhysicsDomain::ALL.iter().enumerate() {
                ui.toggle_value(&mut st.phys[i], d.label())
                    .on_hover_text("Show only materials that define properties for every selected physics");
            }
        });
        let key: Vec<String> =
            PhysicsDomain::ALL.iter().map(|d| format!("{} {}", d.tag(), d.label().to_lowercase())).collect();
        ui.label(RichText::new(format!("Tags: {}", key.join(" · "))).small().weak());
        if ui.button("+ New material").on_hover_text("A new user material (copy of the first preset) to edit").clicked()
        {
            let m = materials::new_user_material(&project.materials);
            project.materials.push(m);
            st.sel = Sel::User(project.materials.len() - 1);
            changed = true;
        }
        ui.separator();
        let mut clicked: Option<Sel> = None;
        egui::ScrollArea::vertical().id_salt("mat_ed_list_scroll").show(ui, |ui| {
            if st.source != Source::Presets {
                ui.label(RichText::new(format!("My materials ({})", project.materials.len())).strong());
                if project.materials.is_empty() {
                    ui.label(RichText::new("none yet: duplicate a preset or create a new material").small().weak());
                }
                let items: Vec<(Sel, &MaterialDef, Option<&str>)> =
                    project.materials.iter().enumerate().map(|(i, m)| (Sel::User(i), m, None)).collect();
                list_group(ui, st, "mine", &items, &mut clicked);
                ui.add_space(6.0);
            }
            if st.source != Source::Mine {
                let lib = library();
                ui.label(
                    RichText::new(format!("Library: presets and installed packages ({})", lib.entries.len())).strong(),
                );
                let items: Vec<(Sel, &MaterialDef, Option<&str>)> = lib
                    .entries
                    .iter()
                    .map(|e| (Sel::Preset(e.material.id.clone()), &e.material, e.package.as_deref()))
                    .collect();
                list_group(ui, st, "presets", &items, &mut clicked);
            }
        });
        if let Some(s) = clicked {
            st.sel = s;
            st.status = None;
        }
    });
    egui::ScrollArea::vertical().id_salt("mat_ed_detail").show(ui, |ui| {
        changed |= detail(ui, st, project);
    });
    changed
}

fn detail(ui: &mut egui::Ui, st: &mut MatUi, project: &mut Project) -> bool {
    let mut changed = false;
    match st.sel.clone() {
        Sel::User(i) if i < project.materials.len() => {
            let (mut dup, mut del, mut exp) = (false, false, false);
            ui.horizontal_wrapped(|ui| {
                dup = ui.button("Duplicate").clicked();
                exp = ui.button("Export…").clicked();
                del = viewkit::confirm_action(
                    ui,
                    egui::Id::unique(("mat_ed_delete", &project.materials[i].id)),
                    Some(icons::ui::TRASH),
                    "Delete",
                    "Delete material",
                    "Remove this material from the model (components keep the values they were given)",
                );
            });
            let other_names: Vec<String> = project
                .materials
                .iter()
                .enumerate()
                .filter(|(idx, _)| *idx != i)
                .map(|(_, om)| om.name.trim().to_lowercase())
                .collect();
            let tables = &project.tables;
            let m = &mut project.materials[i];
            changed |= material_form(ui, st, m, tables, true, &other_names);
            if exp
                && let Some(path) = save_json(format!("{}.json", project.materials[i].id))
            {
                let text =
                    materials::export_library_json(std::slice::from_ref(&project.materials[i]), &project.tables, false);
                match write_file(&path, &text) {
                    Ok(()) => st.set_ok(format!("Exported to {}", path.display())),
                    Err(e) => st.set_err(format!("Export failed: {e}")),
                }
            }
            if dup {
                let d = project.materials[i].duplicate(&project.materials);
                project.materials.push(d);
                st.sel = Sel::User(project.materials.len() - 1);
                changed = true;
            } else if del {
                let name = project.materials[i].name.clone();
                project.materials.remove(i);
                st.sel = Sel::None;
                st.set_info(format!("Deleted material '{name}'"));
                changed = true;
            }
        }
        Sel::Preset(id) => {
            let lib = library();
            if let Some(entry) = lib.entries.iter().find(|e| e.material.id == id) {
                let base = &entry.material;
                let (mut dup, mut add, mut exp) = (false, false, false);
                ui.horizontal_wrapped(|ui| {
                    dup = ui.button("Duplicate to my materials").on_hover_text("Creates an editable user material from this library material (with the tables it refers to)").clicked();
                    if entry.package.is_some() {
                        add = ui.button("Add to my materials").on_hover_text("Adds the material under its own id, with the tables it refers to (nothing happens when the model has that id)").clicked();
                    }
                    exp = ui.button("Export…").clicked();
                    match &entry.package {
                        Some(p) => ui.label(RichText::new(format!("package {p} (read-only)")).small().weak()),
                        None => ui.label(RichText::new("preset (read-only)").small().weak()),
                    };
                });
                let mut tmp = base.clone();
                {
                    let tabs = tables_for(base, &project.tables);
                    material_form(ui, st, &mut tmp, &tabs, false, &[]);
                }
                if exp && let Some(path) = save_json(format!("{}.json", base.id)) {
                    let text = materials::export_library_json(std::slice::from_ref(base), &entry.tables, false);
                    match write_file(&path, &text) {
                        Ok(()) => st.set_ok(format!("Exported to {}", path.display())),
                        Err(e) => st.set_err(format!("Export failed: {e}")),
                    }
                }
                if add {
                    if materials::adopt_library_material(&mut project.materials, &mut project.tables, base) {
                        st.sel = Sel::User(
                            project.materials.iter().position(|m| m.id.eq_ignore_ascii_case(&base.id)).unwrap_or(0),
                        );
                        changed = true;
                    } else {
                        st.set_info(format!("The model already has a material '{}'", base.id));
                    }
                }
                if dup {
                    // the copy gets a new id, so its tables are taken from the library entry of the original
                    materials::import_library_tables(base, &mut project.tables);
                    let d = base.duplicate(&project.materials);
                    project.materials.push(d);
                    st.sel = Sel::User(project.materials.len() - 1);
                    changed = true;
                }
            } else {
                st.sel = Sel::None;
            }
        }
        _ => {
            let (icon, headline, detail_msg) = if st.source == Source::Mine && project.materials.is_empty() {
                (
                    icons::ui::BRUSH,
                    "No custom materials yet",
                    "Create a custom material for this model, or switch the filter to browse library presets.",
                )
            } else {
                (
                    icons::ui::SEARCH,
                    "No matching materials",
                    "Adjust the search or physics filters on the left, or add a new custom material.",
                )
            };
            if viewkit::empty_state_cta(ui, icon, headline, detail_msg, Some("+ Add material")) {
                let m = materials::new_user_material(&project.materials);
                project.materials.push(m);
                st.search.clear();
                st.cat = None;
                st.phys = [false; 7];
                st.sel = Sel::User(project.materials.len() - 1);
                changed = true;
            }
        }
    }
    changed
}

/// All properties of one material. `editable` false for presets (shown, not changed).
fn material_form(
    ui: &mut egui::Ui,
    st: &mut MatUi,
    m: &mut MaterialDef,
    tables: &[materials::TableAsset],
    editable: bool,
    other_names_lc: &[String],
) -> bool {
    let mut changed = false;
    let state = MaterialState::at_temp_k(st.temp_k);
    ui.add_enabled_ui(editable, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label("Name");
            let prev_name = m.name.clone();
            let resp = ui.add(egui::TextEdit::singleline(&mut m.name).desired_width(220.0));
            if resp.changed() {
                let trimmed_lc = m.name.trim().to_lowercase();
                if trimmed_lc.is_empty() {
                    st.status = Some((viewkit::Severity::Warn, "Material name cannot be empty".into()));
                } else if other_names_lc.iter().any(|n| n == &trimmed_lc) {
                    st.status = Some((
                        viewkit::Severity::Warn,
                        format!("Another material is already named '{}'", m.name.trim()),
                    ));
                } else if prev_name != m.name {
                    st.status = None;
                }
                changed = true;
            }
            ui.label(RichText::new(format!("id: {}", m.id)).small().monospace().weak());
        });
        if editable {
            let trimmed_lc = m.name.trim().to_lowercase();
            let dark = ui.visuals().dark_mode;
            if trimmed_lc.is_empty() {
                ui.label(RichText::new("Name cannot be empty.").small().color(theme::warn(dark)));
            } else if other_names_lc.iter().any(|n| n == &trimmed_lc) {
                ui.label(RichText::new("Duplicate user material name.").small().color(theme::warn(dark)));
            }
        }
        ui.horizontal_wrapped(|ui| {
            ui.label("Type");
            egui::ComboBox::from_id_salt("mat_ed_form_cat").selected_text(m.category.label()).show_ui(ui, |ui| {
                for c in MaterialCategory::ALL {
                    changed |= ui.selectable_value(&mut m.category, c, c.label()).changed();
                }
            });
        });
        ui.horizontal_wrapped(|ui| {
            ui.label("Description");
            let w = (ui.available_width() - 8.0).clamp(120.0, 380.0);
            changed |= ui.add(egui::TextEdit::singleline(&mut m.description).desired_width(w)).changed();
        });
    });
    egui::CollapsingHeader::new(RichText::new("Appearance in CAD and animations").strong())
        .id_salt("mat_ed_appearance")
        .default_open(true)
        .show(ui, |ui| {
            let mut app = m.effective_appearance();
            let mut app_edited = false;
            let mut reset_default = false;
            ui.horizontal(|ui| {
                ui.vertical(|ui| appearance_preview(ui, &app, 96.0));
                ui.add_space(6.0);
                ui.vertical(|ui| {
                    ui.add_enabled_ui(editable, |ui| {
                        ui.horizontal(|ui| {
                            ui.label("Color");
                            let mut col = egui::Color32::from_rgba_unmultiplied(
                                app.color[0],
                                app.color[1],
                                app.color[2],
                                app.color[3],
                            );
                            if ui.color_edit_button_srgba(&mut col).changed() {
                                let [r, g, b, a] = col.to_srgba_unmultiplied();
                                app.color = [r, g, b, a];
                                app.opacity = (a as f32 / 255.0).clamp(0.05, 1.0);
                                app_edited = true;
                            }
                            ui.label(
                                RichText::new(format!("#{:02X}{:02X}{:02X}", app.color[0], app.color[1], app.color[2]))
                                    .small()
                                    .monospace()
                                    .weak(),
                            );
                            if m.appearance.is_none() {
                                ui.label(RichText::new("(default)").small().weak());
                            }
                        });
                        if ui
                            .add(egui::Slider::new(&mut app.metallic, 0.0..=1.0).text("Metallic").max_decimals(2))
                            .changed()
                        {
                            app_edited = true;
                        }
                        if ui
                            .add(egui::Slider::new(&mut app.roughness, 0.0..=1.0).text("Roughness").max_decimals(2))
                            .changed()
                        {
                            app_edited = true;
                        }
                        if ui
                            .add(egui::Slider::new(&mut app.opacity, 0.05..=1.0).text("Opacity").max_decimals(2))
                            .changed()
                        {
                            app.color[3] = (app.opacity.clamp(0.05, 1.0) * 255.0).round() as u8;
                            app_edited = true;
                        }
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new("Finish:").small().weak());
                            for (label, met, rough, opac) in [
                                ("Matte", 0.0f32, 0.85f32, 1.0f32),
                                ("Satin", 0.15, 0.45, 1.0),
                                ("Brushed Metal", 0.88, 0.34, 1.0),
                                ("Polished", 0.95, 0.08, 1.0),
                                ("Glass", 0.05, 0.05, 0.38),
                            ] {
                                if ui.small_button(label).clicked() {
                                    app.metallic = met;
                                    app.roughness = rough;
                                    app.opacity = opac;
                                    app.color[3] = (opac * 255.0).round() as u8;
                                    app_edited = true;
                                }
                            }
                            if ui
                                .add_enabled(m.appearance.is_some(), egui::Button::new("Reset default").small())
                                .on_hover_text("Restore the default appearance for this material")
                                .on_disabled_hover_text("This material already uses the default appearance")
                                .clicked()
                            {
                                reset_default = true;
                            }
                        });
                    });
                });
            });
            ui.add_enabled_ui(editable, |ui| {
                let base = model_dir(ui.ctx());
                if pbr_controls(ui, &mut app, base.as_deref()) {
                    app_edited = true;
                }
            });
            if editable {
                if reset_default {
                    m.appearance = None;
                    m.color = m.effective_appearance().color;
                    changed = true;
                } else if app_edited {
                    app.color[3] = (app.opacity.clamp(0.05, 1.0) * 255.0).round() as u8;
                    m.color = app.color;
                    m.appearance = Some(app);
                    changed = true;
                }
            }
        });
    let ph = m.physics();
    ui.label(
        RichText::new(format!(
            "Defines properties for: {}",
            if ph.is_empty() {
                "nothing".to_string()
            } else {
                ph.iter().map(|d| d.label()).collect::<Vec<_>>().join(", ")
            }
        ))
        .small()
        .weak(),
    );
    ui.horizontal_wrapped(|ui| {
        ui.label("Evaluate at T =");
        numfield::bounded_drag(ui, &mut st.temp_k, 1.0, 5000.0, |dv| dv.speed(1.0).suffix(" K"));
        ui.label(RichText::new(format!("({:.1} °C)", st.temp_k - 273.15)).small().weak());
        if ui.small_button("20 °C").clicked() {
            st.temp_k = materials::T_REF_K;
        }
    });
    ui.separator();
    ui.add_enabled_ui(editable, |ui| {
        let mut slots = m.property_slots_mut();
        for g in ["Mechanical", "Thermal", "Electrical", "Magnetic"] {
            egui::CollapsingHeader::new(RichText::new(g).strong()).id_salt(("mat_ed_grp", g)).default_open(true).show(
                ui,
                |ui| {
                    egui::Grid::new(("mat_ed_grid", g)).num_columns(2).spacing([10.0, 6.0]).striped(true).show(
                        ui,
                        |ui| {
                            for slot in slots.iter_mut().filter(|s| s.group == g) {
                                ui.label(RichText::new(format!("{} [{}]", slot.label, slot.unit)).small());
                                ui.vertical(|ui| {
                                    changed |= law_edit(
                                        ui,
                                        &format!("mp_{}", slot.label),
                                        slot.law,
                                        slot.unit,
                                        &state,
                                        tables,
                                    );
                                });
                                ui.end_row();
                            }
                        },
                    );
                },
            );
        }
        egui::CollapsingHeader::new(RichText::new("Optional properties").strong())
            .id_salt("mat_ed_opt")
            .default_open(true)
            .show(ui, |ui| {
                changed |= opt_law(ui, "mp_yield", "Yield stress σy", "Pa", &mut m.yield_stress, &state, tables);
                changed |= opt_law(ui, "mp_hard", "Hardening modulus", "Pa", &mut m.hardening_modulus, &state, tables);
                changed |= opt_law(ui, "mp_br", "Remanence Br", "T", &mut m.br_remanence, &state, tables);
                changed |= opt_law(ui, "mp_n", "Refractive index n", "-", &mut m.n_refractive, &state, tables);
                changed |= opt_f64(ui, "Curie temperature", "K", &mut m.curie_temp, 1043.0);
                changed |= opt_f64(ui, "Thermo-optic dn/dT", "1/K", &mut m.dn_dt, 1e-6);
                changed |= opt_array(
                    ui,
                    "Steinmetz core loss [ks, α, β]",
                    &["ks", "α", "β"],
                    &mut m.steinmetz,
                    [1.0, 1.5, 2.0],
                );
                changed |= opt_array(
                    ui,
                    "Sellmeier [B1 B2 B3 C1 C2 C3]",
                    &["B1", "B2", "B3", "C1", "C2", "C3"],
                    &mut m.sellmeier,
                    [0.0; 6],
                );
                // B(H) curve: a project table by name
                ui.horizontal(|ui| {
                    let mut on = m.bh_table.is_some();
                    if ui.checkbox(&mut on, "B(H) table").changed() {
                        m.bh_table = if on { Some(String::new()) } else { None };
                        changed = true;
                    }
                    if let Some(name) = &mut m.bh_table {
                        changed |= tables_window::table_picker(ui, "mp_bh", tables, 1, "bh_curve", false, name);
                    }
                });
                if let Some(p) = &m.bh_inline {
                    ui.label(
                        RichText::new(format!(
                            "Inline B(H) curve: {} points (used when no B(H) table is set)",
                            p.len()
                        ))
                        .small()
                        .weak(),
                    );
                }
            });
        let mut extra = Vec::new();
        if m.orthotropic.is_some() {
            extra.push("orthotropic elastic constants");
        }
        if m.k_th_ortho.is_some() {
            extra.push("orthotropic conductivity");
        }
        if m.constitutive.is_some() {
            extra.push("constitutive model (plasticity / superelastic)");
        }
        if m.pcm.is_some() {
            extra.push("phase-change (latent heat) parameters");
        }
        if !extra.is_empty() {
            ui.label(
                RichText::new(format!("Also defined (edit through export / import of the JSON): {}", extra.join(", ")))
                    .small()
                    .weak(),
            );
        }
    });
    changed
}

fn opt_f64(ui: &mut egui::Ui, label: &str, unit: &str, v: &mut Option<f64>, default: f64) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        let mut on = v.is_some();
        if ui.checkbox(&mut on, format!("{label} [{unit}]")).changed() {
            *v = if on { Some(default) } else { None };
            changed = true;
        }
        if let Some(x) = v {
            let sp = (x.abs() * 0.01).max(1e-9);
            changed |= numfield::bounded_sci(ui, x, f64::NEG_INFINITY, f64::INFINITY, sp).changed();
        }
    });
    changed
}

fn opt_array<const N: usize>(
    ui: &mut egui::Ui,
    label: &str,
    names: &[&str; N],
    v: &mut Option<[f64; N]>,
    default: [f64; N],
) -> bool {
    let mut changed = false;
    ui.horizontal_wrapped(|ui| {
        let mut on = v.is_some();
        if ui.checkbox(&mut on, label).changed() {
            *v = if on { Some(default) } else { None };
            changed = true;
        }
        if let Some(a) = v {
            for (k, x) in a.iter_mut().enumerate() {
                ui.label(RichText::new(names[k]).small().weak());
                let sp = (x.abs() * 0.01).max(1e-9);
                changed |= numfield::bounded_sci(ui, x, f64::NEG_INFINITY, f64::INFINITY, sp).changed();
            }
        }
    });
    changed
}

fn opt_law(
    ui: &mut egui::Ui,
    id: &str,
    label: &str,
    unit: &str,
    opt: &mut Option<PropLaw>,
    state: &MaterialState,
    tables: &[materials::TableAsset],
) -> bool {
    let mut changed = false;
    let mut on = opt.is_some();
    if ui.checkbox(&mut on, format!("{label} [{unit}]")).changed() {
        *opt = if on { Some(PropLaw::Const(0.0)) } else { None };
        changed = true;
    }
    if let Some(l) = opt {
        ui.indent(id, |ui| {
            changed |= law_edit(ui, id, l, unit, state, tables);
        });
    }
    changed
}

const LAW_KINDS: [&str; 8] = [
    "Constant",
    "Expression",
    "Inline T curve",
    "Table (1D)",
    "Polynomial in T",
    "Arrhenius",
    "Table (2D)",
    "User code (WASM)",
];

fn law_index(l: &PropLaw) -> usize {
    match l {
        PropLaw::Const(_) => 0,
        PropLaw::Expr { .. } => 1,
        PropLaw::Inline1D { .. } => 2,
        PropLaw::Table1D { .. } => 3,
        PropLaw::Poly { .. } => 4,
        PropLaw::Arrhenius { .. } => 5,
        PropLaw::Table2D { .. } => 6,
        PropLaw::UserCode { .. } => 7,
    }
}

/// A law of kind `idx` that starts at the value `cur`.
fn law_of_kind(idx: usize, cur: f64, tables: &[materials::TableAsset]) -> PropLaw {
    let first = |nd: usize| tables.iter().filter(|t| t.ndim() == nd).map(|t| t.name.clone()).min().unwrap_or_default();
    match idx {
        0 => PropLaw::Const(cur),
        1 => PropLaw::Expr { expr: format!("{cur}"), unit: String::new() },
        2 => PropLaw::Inline1D { pts: vec![[250.0, cur], [400.0, cur]], interp: TableInterp::MonotonicCubic },
        3 => PropLaw::Table1D { table: first(1), var: "T".into() },
        4 => PropLaw::Poly { coeffs: vec![cur, 0.0], t_ref: materials::T_REF_K },
        5 => PropLaw::Arrhenius { pre: cur, ea_over_r: 0.0 },
        7 => PropLaw::UserCode { module: "builtin:physics".into(), params: vec![] },
        _ => PropLaw::Table2D { table: first(2), var_x: "T".into(), var_y: "f".into() },
    }
}

fn sci(ui: &mut egui::Ui, v: &mut f64) -> bool {
    let sp = (v.abs() * 0.01).max(1e-9);
    numfield::bounded_sci(ui, v, f64::NEG_INFINITY, f64::INFINITY, sp).changed()
}

/// Editor of one property law: kind dropdown, the fields of the kind and the value at the evaluation state.
fn law_edit(
    ui: &mut egui::Ui,
    id: &str,
    law: &mut PropLaw,
    unit: &str,
    state: &MaterialState,
    tables: &[materials::TableAsset],
) -> bool {
    let mut changed = false;
    let dark = ui.visuals().dark_mode;
    let cur = law.eval(state, tables);
    let cur = if cur.is_finite() { cur } else { 0.0 };
    let idx = law_index(law);
    ui.horizontal_wrapped(|ui| {
        let mut sel = idx;
        egui::ComboBox::from_id_salt(format!("{id}_kind")).selected_text(LAW_KINDS[idx]).width(130.0).show_ui(
            ui,
            |ui| {
                for (i, k) in LAW_KINDS.iter().enumerate() {
                    ui.selectable_value(&mut sel, i, *k);
                }
            },
        );
        if sel != idx {
            *law = law_of_kind(sel, cur, tables);
            changed = true;
        }
        match law.eval_checked(state, tables) {
            Ok(v) => {
                ui.label(RichText::new(format!("= {} {}", omp::model::fmt_sci(v), unit)).small().weak());
            }
            Err(e) => {
                ui.label(RichText::new(e).small().color(theme::error(dark)));
            }
        }
    });
    match law {
        PropLaw::Const(v) => changed |= sci(ui, v),
        PropLaw::Expr { expr, .. } => {
            changed |= ui
                .add(
                    egui::TextEdit::singleline(expr)
                        .desired_width(280.0)
                        .hint_text("e.g. 7850 * (1 - 3.6e-5 * (T - 293.15))"),
                )
                .changed();
            ui.label(
                RichText::new("variables: T [K], T_C, f [Hz], H [A/m], strain, strain_rate, lambda [nm]")
                    .small()
                    .weak(),
            );
        }
        PropLaw::Inline1D { pts, interp } => {
            let mut del: Option<usize> = None;
            egui::CollapsingHeader::new(RichText::new(format!("{} points (T [K], value)", pts.len())).small())
                .id_salt(format!("{id}_pts"))
                .show(ui, |ui| {
                    let can_del = pts.len() > 1;
                    for (k, p) in pts.iter_mut().enumerate() {
                        ui.horizontal(|ui| {
                            changed |= sci(ui, &mut p[0]);
                            changed |= sci(ui, &mut p[1]);
                            if ui
                                .add_enabled_ui(can_del, |ui| {
                                    viewkit::row_action(ui, icons::ui::TRASH, "Delete the point")
                                })
                                .inner
                                .on_disabled_hover_text("A curve needs at least one point")
                                .clicked()
                            {
                                del = Some(k);
                            }
                        });
                    }
                    ui.horizontal(|ui| {
                        if ui.small_button("+ point").clicked() {
                            let last = pts.last().copied().unwrap_or([293.15, 0.0]);
                            pts.push([last[0] + 50.0, last[1]]);
                            changed = true;
                        }
                        if ui.small_button("sort by T").clicked() {
                            pts.sort_by(|a, b| a[0].total_cmp(&b[0]));
                            changed = true;
                        }
                    });
                });
            if let Some(k) = del
                && pts.len() > 1
            {
                pts.remove(k);
                changed = true;
            }
            let prev = *interp;
            egui::ComboBox::from_id_salt(format!("{id}_interp")).selected_text(interp.label()).show_ui(ui, |ui| {
                for m in TableInterp::ALL {
                    ui.selectable_value(interp, m, m.label());
                }
            });
            changed |= *interp != prev;
        }
        PropLaw::Table1D { table, var } => {
            changed |= tables_window::table_picker(ui, id, tables, 1, "property_curve", false, table);
            ui.horizontal(|ui| {
                ui.label(RichText::new("as a function of").small().weak());
                changed |= ui
                    .add(egui::TextEdit::singleline(var).desired_width(60.0))
                    .on_hover_text("State variable: T, T_C, f, H, strain, lambda")
                    .changed();
            });
        }
        PropLaw::Table2D { table, var_x, var_y } => {
            changed |= tables_window::table_picker(ui, id, tables, 2, "property_map", false, table);
            ui.horizontal(|ui| {
                ui.label(RichText::new("axis 1").small().weak());
                changed |= ui.add(egui::TextEdit::singleline(var_x).desired_width(50.0)).changed();
                ui.label(RichText::new("axis 2").small().weak());
                changed |= ui.add(egui::TextEdit::singleline(var_y).desired_width(50.0)).changed();
            });
        }
        PropLaw::Poly { coeffs, t_ref } => {
            ui.horizontal_wrapped(|ui| {
                for (k, c) in coeffs.iter_mut().enumerate() {
                    ui.label(RichText::new(format!("c{k}")).small().weak());
                    changed |= sci(ui, c);
                }
                if viewkit::row_action(ui, icons::ui::PLUS, "Add a coefficient").clicked() {
                    coeffs.push(0.0);
                    changed = true;
                }
                if ui
                    .add_enabled_ui(coeffs.len() > 1, |ui| {
                        viewkit::row_action(ui, icons::ui::MINUS, "Remove the last coefficient")
                    })
                    .inner
                    .on_disabled_hover_text("A polynomial needs at least one coefficient")
                    .clicked()
                {
                    coeffs.pop();
                    changed = true;
                }
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("T_ref [K]").small().weak());
                changed |= sci(ui, t_ref);
                ui.label(RichText::new("Σ c_k (T − T_ref)^k").small().weak());
            });
        }
        PropLaw::Arrhenius { pre, ea_over_r } => {
            ui.horizontal(|ui| {
                ui.label(RichText::new("A").small().weak());
                changed |= sci(ui, pre);
                ui.label(RichText::new("Ea/R [K]").small().weak());
                changed |= sci(ui, ea_over_r);
            });
        }
        PropLaw::UserCode { module, params } => {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("module").small().weak());
                changed |= ui.text_edit_singleline(module).changed();
            });
            // Keep a focus-aware text buffer so partial edits (e.g. "1, ") are not erased mid-typing.
            let buf_id = ui.scope_id().with((id, "omp_init_buf"));
            let err_id = ui.scope_id().with((id, "omp_init_err"));
            let canonical = params.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(", ");
            let mut txt = ui.data(|d| d.get_temp::<String>(buf_id)).unwrap_or_else(|| canonical.clone());
            let mut parse_err = ui.data(|d| d.get_temp::<Option<String>>(err_id)).flatten();
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("omp_init").small().weak());
                let resp = ui.add(egui::TextEdit::singleline(&mut txt).hint_text("comma-separated numbers"));
                if resp.changed() {
                    match omp::usercode::parse_params(&txt) {
                        Ok(v) => {
                            *params = v;
                            parse_err = None;
                            changed = true;
                        }
                        Err(e) => {
                            parse_err = Some(e);
                        }
                    }
                    ui.data_mut(|d| {
                        d.insert_temp(buf_id, txt.clone());
                        d.insert_temp(err_id, parse_err.clone());
                    });
                } else if !resp.has_focus() && parse_err.is_none() {
                    if txt != canonical {
                        ui.data_mut(|d| d.remove_temp::<String>(buf_id));
                    }
                } else if resp.lost_focus() && parse_err.is_none() {
                    ui.data_mut(|d| d.remove_temp::<String>(buf_id));
                }
            });
            if let Some(e) = &parse_err {
                ui.label(RichText::new(e).small().color(theme::error(dark)));
            }
        }
    }
    changed
}

/// Dropdown entries for choosing a material: the model's own materials, then the library (presets and installed
/// packages) by type, package materials marked with `[name@version]`. The chosen material, if any.
pub fn material_menu(ui: &mut egui::Ui, user: &[MaterialDef]) -> Option<MaterialDef> {
    let mut chosen = None;
    egui::ScrollArea::vertical().max_height(380.0).show(ui, |ui| {
        if !user.is_empty() {
            ui.label(RichText::new("My materials").small().weak());
            let mut v: Vec<&MaterialDef> = user.iter().collect();
            v.sort_by_key(|m| m.name.to_lowercase());
            for m in v {
                if ui.selectable_label(false, &m.name).clicked() {
                    chosen = Some(m.clone());
                }
            }
            ui.separator();
        }
        let lib = library();
        for cat in MaterialCategory::ALL {
            let mut v: Vec<&materials::LibraryEntry> =
                lib.entries.iter().filter(|e| e.material.category == cat).collect();
            if v.is_empty() {
                continue;
            }
            v.sort_by_key(|e| e.material.name.to_lowercase());
            ui.label(RichText::new(cat.label()).small().weak());
            for e in v {
                if ui.selectable_label(false, e.label()).clicked() {
                    chosen = Some(e.material.clone());
                }
            }
        }
    });
    chosen
}

fn value_eq(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Num(x), Value::Num(y)) => (x - y).abs() <= 1e-9 * x.abs().max(y.abs()).max(1e-30),
        _ => a == b,
    }
}

/// Whether `params` carry all the properties `m` applies to a component of kind `kind`.
fn params_match(m: &MaterialDef, kind: &str, params: &BTreeMap<String, Value>, project: &Project) -> bool {
    let mut applied = BTreeMap::new();
    let tables = tables_for(m, &project.tables);
    materials::apply_material_to_component_params(m, &MaterialState::default(), &tables, kind, &mut applied);
    !applied.is_empty() && applied.iter().all(|(k, v)| params.get(k).is_some_and(|c| value_eq(v, c)))
}

fn mat_match_fingerprint(
    kind: &str,
    params: &BTreeMap<String, Value>,
    material: &Option<String>,
    project: &Project,
) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    kind.hash(&mut h);
    material.hash(&mut h);
    for &k in material_param_keys(kind) {
        if let Some(v) = params.get(k) {
            k.hash(&mut h);
            match v {
                Value::Num(x) => {
                    0u8.hash(&mut h);
                    x.to_bits().hash(&mut h);
                }
                Value::Int(i) => {
                    1u8.hash(&mut h);
                    i.hash(&mut h);
                }
                Value::Bool(b) => {
                    2u8.hash(&mut h);
                    b.hash(&mut h);
                }
                Value::Choice(s) | Value::Text(s) | Value::Param(s) => {
                    3u8.hash(&mut h);
                    s.hash(&mut h);
                }
                _ => {
                    4u8.hash(&mut h);
                }
            }
        }
    }
    project.materials.len().hash(&mut h);
    for m in &project.materials {
        m.id.hash(&mut h);
        m.name.hash(&mut h);
        m.rho.eval(&MaterialState::default(), &project.tables).to_bits().hash(&mut h);
        m.youngs.eval(&MaterialState::default(), &project.tables).to_bits().hash(&mut h);
        m.k_th.eval(&MaterialState::default(), &project.tables).to_bits().hash(&mut h);
        m.cp.eval(&MaterialState::default(), &project.tables).to_bits().hash(&mut h);
        m.sigma_el.eval(&MaterialState::default(), &project.tables).to_bits().hash(&mut h);
    }
    project.tables.len().hash(&mut h);
    h.finish()
}

/// Name of the material of a component (cached across frames by parameter/library fingerprint).
fn current_material_name(
    kind: &str,
    params: &BTreeMap<String, Value>,
    material: &Option<String>,
    project: &Project,
) -> Option<String> {
    static CACHE: OnceLock<Mutex<HashMap<u64, Option<String>>>> = OnceLock::new();
    let fp = mat_match_fingerprint(kind, params, material, project);
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(map) = cache.lock()
        && let Some(hit) = map.get(&fp)
    {
        return hit.clone();
    }
    let res = if let Some(id) = material {
        materials::find_material(&project.materials, id)
            .filter(|m| params_match(m, kind, params, project))
            .map(|m| m.name)
    } else {
        project
            .materials
            .iter()
            .chain(library().iter())
            .find(|m| params_match(m, kind, params, project))
            .map(|m| m.name.clone())
    };
    if let Ok(mut map) = cache.lock() {
        if map.len() > 2048 {
            map.clear();
        }
        map.insert(fp, res.clone());
    }
    res
}

/// Material dropdown of the attribute editor for components with material fields: lists the model's materials and
/// the presets, "New material…" and "Edit…" (opens the Materials editor). Choosing a material copies its
/// properties (at 293.15 K) into the component's attributes. True when the component changed.
pub fn material_field(ui: &mut egui::Ui, id: u32, project: &mut Project, comp: &mut Component) -> bool {
    if !accepts_material(&comp.kind) {
        return false;
    }
    let mut changed = false;
    let cur = current_material_name(&comp.kind, &comp.params, &comp.material, project);
    const MATERIAL_HELP: &str = "Fills the physical attributes of this component from a material of the model or a built-in preset (at 293.15 K). The material is recognized again while the attributes still match it.";
    let layout = egui::Layout::left_to_right(egui::Align::Center)
        .with_main_align(egui::Align::LEFT)
        .with_main_wrap(true);
    ui.allocate_ui_with_layout(
        egui::vec2(ui.available_size_before_wrap().x, ui.spacing().interact_size.y),
        layout,
        |ui| {
        props::attach_help(ui.label(RichText::new("Material").small().strong()), MATERIAL_HELP);
        props::info(ui, MATERIAL_HELP);
        let mut chosen: Option<MaterialDef> = None;
        let mut new_mat = false;
        let w = (ui.available_width() - 56.0).clamp(90.0, 190.0);
        let cb = egui::ComboBox::from_id_salt(("e1_mat_combo", id))
            .selected_text(cur.clone().unwrap_or_else(|| "Select material…".into()))
            .width(w)
            .show_ui(ui, |ui| {
                chosen = material_menu(ui, &project.materials);
                ui.separator();
                if ui
                    .button("New material…")
                    .on_hover_text("Create a user material and open the Materials editor")
                    .clicked()
                {
                    new_mat = true;
                    ui.close();
                }
            });
        props::attach_help(cb.response, MATERIAL_HELP);
        if ui.small_button("Edit…").on_hover_text("Open the Materials editor").clicked() {
            request_open(ui.ctx(), cur.as_deref());
        }
        if let Some(m) = chosen {
            materials::adopt_package_material(&mut project.materials, &mut project.tables, &m.id);
            let tables = tables_for(&m, &project.tables);
            materials::apply_material_to_component_params(
                &m,
                &MaterialState::default(),
                &tables,
                &comp.kind,
                &mut comp.params,
            );
            comp.material = Some(m.id.clone());
            changed = true;
        }
        if new_mat {
            request_new(ui.ctx());
        }
    });
    changed
}

/// Material-relevant parameter keys for each component kind accepted by [`accepts_material`].
fn material_param_keys(kind: &str) -> &'static [&'static str] {
    match kind {
        "body" => &["density", "young", "friction", "restitution", "rolling_friction", "spinning_friction"],
        "peri_solid" => {
            &["material", "density", "E", "nu", "young", "damping", "max_stretch", "k", "r", "viscosity", "pstiff"]
        }
        "fe_line" => &["E", "nu", "rho", "alpha", "beta", "damping"],
        "fe_shell" => &["material", "E", "nu", "Ex", "Ey", "nuxy", "Gxy", "Gxz", "Gyz", "rho", "beta", "damping"],
        "fe_solid" => &[
            "E",
            "nu",
            "rho",
            "k",
            "cp",
            "alpha",
            "eps",
            "sigma",
            "yield",
            "hardening_slope",
            "beta",
            "ray_alpha",
            "sy",
            "h_iso",
            "sigma_inf",
            "voce_delta",
            "h_kin",
            "c10",
            "c01",
            "kappa",
            "ogden_mu1",
            "ogden_a1",
            "ogden_mu2",
            "ogden_a2",
            "ogden_mu3",
            "ogden_a3",
        ],
        "dielectric_region" => &["eps", "sigma"],
        "th_mass" => &["cp"],
        "th_conduction" => &["k"],
        "th_radiation" | "radiation_bc" => &["emissivity"],
        "mag_core" => &["material", "bh_curve", "loss_model", "ks", "alpha", "beta"],
        "mag_pm" | "mag_magnet" => &["grade", "Br", "mu_rec"],
        "mag_winding" => &["sigma"],
        _ => &[],
    }
}

/// Creates a new user [`MaterialDef`] seeded from `comp`'s current custom material attributes.
fn material_from_component(comp: &Component, project: &Project) -> MaterialDef {
    let mut m = comp
        .material
        .as_deref()
        .and_then(|id| materials::find_material(&project.materials, id))
        .map(|base| base.duplicate(&project.materials))
        .unwrap_or_else(|| materials::new_user_material(&project.materials));
    let base_name = format!("{} material", comp.name.trim());
    let mut name = base_name.clone();
    let mut k = 2usize;
    while project.materials.iter().any(|x| x.name.eq_ignore_ascii_case(&name)) {
        name = format!("{base_name} ({k})");
        k += 1;
    }
    m.name = name;
    m.description = format!("Custom material extracted from component '{}'.", comp.name);
    let num = |key: &str| match comp.params.get(key) {
        Some(Value::Num(v)) if v.is_finite() => Some(*v),
        _ => None,
    };
    if let Some(v) = num("rho").or_else(|| num("density")) {
        m.rho = PropLaw::Const(v);
    }
    if let Some(v) = num("E").or_else(|| num("young")) {
        m.youngs = PropLaw::Const(v);
    }
    if let Some(v) = num("nu") {
        m.poisson = PropLaw::Const(v);
    }
    if let Some(v) = num("k") {
        m.k_th = PropLaw::Const(v);
    }
    if let Some(v) = num("cp") {
        m.cp = PropLaw::Const(v);
    }
    if comp.kind != "fe_line"
        && comp.kind != "mag_core"
        && let Some(v) = num("alpha")
    {
        m.alpha_cte = PropLaw::Const(v);
    }
    if let Some(v) = num("emissivity") {
        m.emissivity = PropLaw::Const(v);
    }
    if let Some(v) = num("sigma") {
        m.sigma_el = PropLaw::Const(v);
    }
    if let Some(v) = num("eps") {
        m.eps_r = PropLaw::Const((v / materials::EPS0).max(1e-12));
    }
    if let Some(v) = num("yield").or_else(|| num("sy")) {
        m.yield_stress = Some(PropLaw::Const(v));
    }
    if let Some(v) = num("hardening_slope").or_else(|| num("h_iso")) {
        m.hardening_modulus = Some(PropLaw::Const(v));
    }
    if let Some(v) = num("Br") {
        m.br_remanence = Some(PropLaw::Const(v));
    }
    if let Some(v) = num("mu_rec") {
        m.mu_r = PropLaw::Const(v);
    }
    if comp.kind == "mag_core"
        && let (Some(ks), Some(alpha), Some(beta)) = (num("ks"), num("alpha"), num("beta"))
    {
        m.steinmetz = Some([ks, alpha, beta]);
    }
    if comp.kind == "mag_core"
        && let Some(Value::Func(omp::model::FnSpec::Table { pts })) = comp.params.get("bh_curve")
        && pts.len() >= 2
    {
        m.bh_inline = Some(pts.clone());
        m.bh_table = None;
    }
    if comp.kind == "fe_shell"
        && matches!(comp.params.get("material"), Some(Value::Choice(s)) if s == "Orthotropic")
        && let (Some(e1), Some(e2), Some(nu12), Some(g12)) = (num("Ex"), num("Ey"), num("nuxy"), num("Gxy"))
    {
        let g13 = num("Gxz").unwrap_or(g12);
        let g23 = num("Gyz").unwrap_or(g12);
        m.orthotropic = Some(materials::OrthotropicMech {
            e1: PropLaw::Const(e1),
            e2: PropLaw::Const(e2),
            e3: PropLaw::Const(e2),
            nu12: PropLaw::Const(nu12),
            nu13: PropLaw::Const(nu12),
            nu23: PropLaw::Const(nu12),
            g12: PropLaw::Const(g12),
            g13: PropLaw::Const(g13),
            g23: PropLaw::Const(g23),
        });
    }
    m
}

/// Physical bounds `(lo, hi)` for material-related parameters edited in the Assignments tab.
fn material_param_bounds(key: &str) -> (f64, f64) {
    match key {
        "density" | "rho" | "E" | "young" | "Ex" | "Ey" | "Gxy" | "Gxz" | "Gyz" | "cp" | "kappa" | "mu_rec" => {
            (1e-12, f64::INFINITY)
        }
        "nu" | "nuxy" => (-0.999, 0.4999),
        "emissivity" | "restitution" => (0.0, 1.0),
        "k" | "eps" | "sigma" | "yield" | "sy" | "sigma_inf" | "hardening_slope" | "h_iso" | "h_kin" | "damping"
        | "beta" | "ray_alpha" | "friction" | "rolling_friction" | "spinning_friction" | "ks" | "Br"
        | "max_stretch" | "viscosity" => (0.0, f64::INFINITY),
        _ => (f64::NEG_INFINITY, f64::INFINITY),
    }
}

/// Renders one editable material parameter row on a component assignment. Returns true when modified.
fn edit_assignment_param(
    ui: &mut egui::Ui,
    comp_id: u32,
    p: &omp::library::ParamDef,
    comp: &mut Component,
    inactive_note: Option<&str>,
) -> bool {
    use omp::library::ParamKind;
    use omp::model::FnSpec;
    let mut changed = false;

    let mut tip = omp::docs::param_help(&comp.kind, p.key);
    if let Some(note) = inactive_note {
        if !tip.is_empty() {
            tip.push_str("\n\n");
        }
        tip.push_str(note);
    }
    props::label_info(ui, p.label, &tip);

    let cur = comp.params.get(p.key).cloned().unwrap_or_else(|| p.default.clone());
    match &p.kind {
        ParamKind::Num(unit) => {
            let (lo, hi) = material_param_bounds(p.key);
            let mut disp_unit = comp.units.get(p.key).cloned().unwrap_or_default();
            let (a, b) = props::display_affine(unit, &disp_unit);
            let shown_u = props::shown_unit(unit, &disp_unit);
            ui.horizontal(|ui| match cur {
                Value::Param(mut expr) => {
                    let te =
                        ui.add(egui::TextEdit::singleline(&mut expr).desired_width(130.0).hint_text("parameter name"));
                    if props::attach_help(te, &tip).changed() {
                        comp.params.insert(p.key.to_string(), Value::Param(expr));
                        changed = true;
                    }
                    if ui.small_button("123").on_hover_text("Switch to a constant number").clicked() {
                        let v = match &p.default {
                            Value::Num(d) => *d,
                            _ => 0.0,
                        };
                        comp.params.insert(p.key.to_string(), Value::Num(v));
                        changed = true;
                    }
                }
                Value::Num(mut v) => {
                    let r = numfield::checked_aff_unit(ui, &mut v, a, b, 1e-9, lo, hi, false, &shown_u);
                    if props::attach_help(r, &tip).changed() {
                        comp.params.insert(p.key.to_string(), Value::Num(v));
                        changed = true;
                    }
                    if ui.small_button("fx").on_hover_text("Bind to a model parameter / expression").clicked() {
                        comp.params.insert(p.key.to_string(), Value::Param(String::new()));
                        changed = true;
                    }
                }
                _ => {
                    let mut v = match &p.default {
                        Value::Num(d) => *d,
                        _ => 0.0,
                    };
                    let r = numfield::checked_aff_unit(ui, &mut v, a, b, 1e-9, lo, hi, false, &shown_u);
                    if props::attach_help(r, &tip).changed() {
                        comp.params.insert(p.key.to_string(), Value::Num(v));
                        changed = true;
                    }
                }
            });
            ui.horizontal(|ui| {
                if !unit.is_empty() && *unit != "-" {
                    if props::unit_selector(ui, ("mat_asg_u", comp_id, p.key), unit, &mut disp_unit) {
                        if disp_unit.is_empty() {
                            comp.units.remove(p.key);
                        } else {
                            comp.units.insert(p.key.to_string(), disp_unit);
                        }
                        changed = true;
                    }
                }
                if let Some(note) = inactive_note {
                    ui.label(RichText::new("(inactive)").small().weak()).on_hover_text(note);
                }
            });
        }
        ParamKind::Int => {
            let mut v = match cur {
                Value::Int(i) => i,
                _ => match &p.default {
                    Value::Int(d) => *d,
                    _ => 0,
                },
            };
            let r = numfield::bounded_drag(ui, &mut v, i64::MIN as f64, i64::MAX as f64, |dv| dv.speed(1.0));
            if props::attach_help(r, &tip).changed() {
                comp.params.insert(p.key.to_string(), Value::Int(v));
                changed = true;
            }
            ui.label("");
        }
        ParamKind::Bool => {
            let mut b = match cur {
                Value::Bool(v) => v,
                _ => match &p.default {
                    Value::Bool(d) => *d,
                    _ => false,
                },
            };
            if props::attach_help(ui.checkbox(&mut b, ""), &tip).changed() {
                comp.params.insert(p.key.to_string(), Value::Bool(b));
                changed = true;
            }
            ui.label("");
        }
        ParamKind::Choice(_) | ParamKind::DynChoice(_) => {
            let opts = p.kind.choice_options().unwrap_or_default();
            let mut s = match cur {
                Value::Choice(v) | Value::Text(v) => v,
                _ => match &p.default {
                    Value::Choice(d) | Value::Text(d) => d.clone(),
                    _ => String::new(),
                },
            };
            let prev = s.clone();
            let cb = egui::ComboBox::from_id_salt(("mat_asg_choice", comp_id, p.key))
                .selected_text(&s)
                .width(175.0)
                .show_ui(ui, |ui| {
                    for opt in &opts {
                        ui.selectable_value(&mut s, (*opt).to_string(), *opt);
                    }
                });
            props::attach_help(cb.response, &tip);
            if s != prev {
                comp.params.insert(p.key.to_string(), Value::Choice(s));
                changed = true;
            }
            ui.label("");
        }
        ParamKind::Func(x_lbl, y_lbl) => {
            let mut spec = match cur {
                Value::Func(f) => f,
                _ => match &p.default {
                    Value::Func(d) => d.clone(),
                    _ => FnSpec::Const { v: 0.0 },
                },
            };
            match &mut spec {
                FnSpec::Table { pts } => {
                    let mut del: Option<usize> = None;
                    let mut ed = false;
                    egui::CollapsingHeader::new(
                        RichText::new(format!("{} points ({x_lbl}, {y_lbl})", pts.len())).small(),
                    )
                    .id_salt(("mat_asg_tbl", comp_id, p.key))
                    .show(ui, |ui| {
                        let can_del = pts.len() > 2;
                        for (k, pt) in pts.iter_mut().enumerate() {
                            ui.horizontal(|ui| {
                                let sp0 = (pt[0].abs() * 0.01).max(1e-9);
                                let r0 = numfield::bounded_sci(ui, &mut pt[0], f64::NEG_INFINITY, f64::INFINITY, sp0);
                                ed |= props::attach_help(r0, &format!("Table abscissa ({x_lbl})")).changed();
                                let sp1 = (pt[1].abs() * 0.01).max(1e-9);
                                let r1 = numfield::bounded_sci(ui, &mut pt[1], f64::NEG_INFINITY, f64::INFINITY, sp1);
                                ed |= props::attach_help(r1, &format!("Table value ({y_lbl})")).changed();
                                if ui
                                    .add_enabled_ui(can_del, |ui| {
                                        viewkit::row_action(ui, icons::ui::TRASH, "Delete this table point")
                                    })
                                    .inner
                                    .on_disabled_hover_text("A table needs at least 2 points")
                                    .clicked()
                                {
                                    del = Some(k);
                                }
                            });
                        }
                        ui.horizontal(|ui| {
                            if ui.small_button("+ point").on_hover_text("Append a new point to the table").clicked() {
                                let last = pts.last().copied().unwrap_or([0.0, 0.0]);
                                pts.push([last[0] + 100.0, last[1]]);
                                ed = true;
                            }
                            if ui
                                .small_button("sort")
                                .on_hover_text("Sort table points in ascending order of the independent variable")
                                .clicked()
                            {
                                pts.sort_by(|a, b| a[0].total_cmp(&b[0]));
                                ed = true;
                            }
                        });
                    });
                    if let Some(k) = del
                        && pts.len() > 2
                    {
                        pts.remove(k);
                        ed = true;
                    }
                    if ed {
                        comp.params.insert(p.key.to_string(), Value::Func(spec));
                        changed = true;
                    }
                }
                FnSpec::Const { v } => {
                    let sp = (v.abs() * 0.01).max(1e-9);
                    let r = numfield::bounded_sci(ui, v, f64::NEG_INFINITY, f64::INFINITY, sp);
                    if props::attach_help(r, &tip).changed() {
                        comp.params.insert(p.key.to_string(), Value::Func(spec));
                        changed = true;
                    }
                }
                _ => {
                    ui.label(RichText::new("defined in component properties").small().weak());
                }
            }
            ui.label(RichText::new(*y_lbl).small().weak());
        }
        ParamKind::Text => {
            let mut s = match cur {
                Value::Text(v) | Value::Choice(v) => v,
                _ => String::new(),
            };
            let te = ui.add(egui::TextEdit::singleline(&mut s).desired_width(160.0));
            if props::attach_help(te, &tip).changed() {
                comp.params.insert(p.key.to_string(), Value::Text(s));
                changed = true;
            }
            ui.label("");
        }
        _ => {
            ui.label(RichText::new("edit in component properties").small().weak());
            ui.label("");
        }
    }
    ui.end_row();
    changed
}

/// Detail panel on the right of the Assignments tab: edits custom material properties directly on one component.
fn assignment_detail(
    ui: &mut egui::Ui,
    st: &mut MatUi,
    project: &mut Project,
    comp_id: u32,
    row_apply: &mut Option<(u32, MaterialDef)>,
) -> bool {
    let mut changed = false;
    let Some(idx) = project.components.iter().position(|c| c.id == comp_id) else {
        ui.label(RichText::new("Select a component on the left to inspect or edit its material properties.").weak());
        return false;
    };
    let comp_name = project.components[idx].name.clone();
    let comp_kind = project.components[idx].kind.clone();
    let kind_label = omp::library::def(&comp_kind).map(|d| d.name).unwrap_or(comp_kind.as_str());
    let matched_mat =
        current_material_name(&comp_kind, &project.components[idx].params, &project.components[idx].material, project);
    let base_mat =
        project.components[idx].material.as_deref().and_then(|id| materials::find_material(&project.materials, id));

    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new(&comp_name).strong().size(15.0));
        ui.label(RichText::new(kind_label).small().weak());
    });
    ui.horizontal_wrapped(|ui| {
        if let Some(m) = &base_mat {
            paint_swatch_dot(ui, &m.effective_appearance());
        }
        match (&matched_mat, &base_mat) {
            (Some(name), _) => {
                ui.label(RichText::new(format!("Assigned: {name}")).small());
                if ui.small_button("Open in library").clicked() {
                    let q = base_mat.as_ref().map(|b| b.id.as_str()).unwrap_or(name.as_str());
                    let ql = q.to_lowercase();
                    st.tab = Tab::Library;
                    if let Some(i) = project
                        .materials
                        .iter()
                        .position(|m| m.id.to_lowercase() == ql || m.name.to_lowercase() == ql)
                    {
                        st.sel = Sel::User(i);
                    } else if let Some(m) = library()
                        .iter()
                        .find(|m| m.id.to_lowercase() == ql || m.name.to_lowercase() == ql)
                    {
                        st.sel = Sel::Preset(m.id.clone());
                    }
                }
            }
            (None, Some(base)) => {
                ui.label(RichText::new(format!("Custom values (modified from {})", base.name)).small().strong());
                if ui
                    .small_button(format!("Reset to {}", base.name))
                    .on_hover_text("Re-apply the material's values to this component")
                    .clicked()
                {
                    *row_apply = Some((comp_id, base.clone()));
                }
                if ui.small_button("Open in library").clicked() {
                    let ql = base.id.to_lowercase();
                    st.tab = Tab::Library;
                    if let Some(i) = project
                        .materials
                        .iter()
                        .position(|m| m.id.to_lowercase() == ql || m.name.to_lowercase() == base.name.to_lowercase())
                    {
                        st.sel = Sel::User(i);
                    } else {
                        st.sel = Sel::Preset(base.id.clone());
                    }
                }
            }
            (None, None) => {
                ui.label(RichText::new("Custom values").small().strong());
            }
        }
    });
    ui.add_space(4.0);
    ui.horizontal_wrapped(|ui| {
        let pick_text = matched_mat.clone().unwrap_or_else(|| "(custom values)".into());
        egui::ComboBox::from_id_salt(("mat_ed_asg_detail_pick", comp_id))
            .selected_text(pick_text)
            .width(190.0)
            .show_ui(ui, |ui| {
                if let Some(m) = material_menu(ui, &project.materials) {
                    *row_apply = Some((comp_id, m));
                }
            });
        if ui
            .button("Save as new material")
            .on_hover_text("Create a reusable user material in the Library from this component's current property values")
            .clicked()
        {
            let m = material_from_component(&project.components[idx], project);
            let new_id = m.id.clone();
            let new_name = m.name.clone();
            project.materials.push(m);
            project.components[idx].material = Some(new_id);
            st.sel = Sel::User(project.materials.len() - 1);
            st.set_ok(format!("Saved '{new_name}' to My materials from '{comp_name}'"));
            changed = true;
        }
        let other_sel: Vec<u32> = st.asg_sel.iter().copied().filter(|&id| id != comp_id).collect();
        if !other_sel.is_empty()
            && ui
                .button(format!("Copy values to {} selected", other_sel.len()))
                .on_hover_text("Copy these custom material property values onto every other checked component that shares the same property keys")
                .clicked()
        {
            let keys = material_param_keys(&comp_kind);
            let src_vals: Vec<(String, Value)> = keys
                .iter()
                .filter_map(|&k| project.components[idx].params.get(k).map(|v| (k.to_string(), v.clone())))
                .collect();
            let src_mat = project.components[idx].material.clone();
            let mut n_updated = 0usize;
            for target_id in other_sel {
                if let Some(tc) = project.components.iter_mut().find(|c| c.id == target_id) {
                    let tkeys = material_param_keys(&tc.kind);
                    let mut touched = false;
                    for (k, v) in &src_vals {
                        if tkeys.contains(&k.as_str()) {
                            tc.params.insert(k.clone(), v.clone());
                            touched = true;
                        }
                    }
                    if touched {
                        tc.material = src_mat.clone();
                        n_updated += 1;
                    }
                }
            }
            if n_updated > 0 {
                st.set_ok(format!("Copied custom material properties to {n_updated} component(s)"));
                changed = true;
            }
        }
    });
    ui.separator();
    ui.label(
        RichText::new("Material properties (editing directly sets custom values on this component)").small().weak(),
    );
    ui.add_space(4.0);

    let Some(def) = omp::library::def(&comp_kind) else {
        ui.label(RichText::new("Unknown component type.").weak());
        return changed;
    };
    let keys = material_param_keys(&comp_kind);
    let study_kind = project.study.kind;
    let cases = &project.cases;
    let comp = &mut project.components[idx];
    let mut shown_any = false;
    egui::Grid::new(("mat_ed_asg_props", comp_id)).num_columns(3).striped(true).spacing([10.0, 5.0]).show(ui, |ui| {
        ui.label(RichText::new("Property").small().strong());
        ui.label(RichText::new("Value").small().strong());
        ui.label(RichText::new("Unit").small().strong());
        ui.end_row();
        for p in &def.params {
            let is_mat = keys.contains(&p.key) || (p.group == "Material" && p.key != "gravity");
            if !is_mat {
                continue;
            }
            let vis = p.visible_in_cases(comp, Some(study_kind), Some(cases));
            let inactive_note = if vis {
                None
            } else if comp_kind == "body" && p.key == "density" {
                Some("Mass properties mode is not 'From density'; density is stored on the body and used when Mass properties is set to 'From density'.")
            } else if comp_kind == "body" && p.key == "young" {
                Some("Contact is currently off on this body; Young's modulus is stored and used when Contact is enabled.")
            } else {
                continue;
            };
            shown_any = true;
            changed |= edit_assignment_param(ui, comp_id, p, comp, inactive_note);
        }
    });
    if !shown_any {
        ui.label(
            RichText::new("No editable material properties are active for this component's current mode.")
                .small()
                .weak(),
        );
    }
    changed
}

fn assignments_tab(ui: &mut egui::Ui, st: &mut MatUi, project: &mut Project) -> bool {
    let mut changed = false;
    // rows: components with material fields, by name
    struct Row {
        id: u32,
        name: String,
        kind: String,
        material: Option<String>,
    }
    let mut rows: Vec<Row> = project
        .components
        .iter()
        .filter(|c| accepts_material(&c.kind))
        .map(|c| Row {
            id: c.id,
            name: c.name.clone(),
            kind: omp::library::def(&c.kind).map(|d| d.name.to_string()).unwrap_or_else(|| c.kind.clone()),
            material: current_material_name(&c.kind, &c.params, &c.material, project),
        })
        .collect();
    rows.sort_by_key(|r| (r.name.to_lowercase(), r.id));
    let q = st.asg_filter.trim().to_lowercase();
    let shown: Vec<&Row> = rows
        .iter()
        .filter(|r| {
            q.is_empty()
                || r.name.to_lowercase().contains(&q)
                || r.kind.to_lowercase().contains(&q)
                || r.material.as_deref().unwrap_or("").to_lowercase().contains(&q)
        })
        .collect();

    if st.asg_inspect.is_none_or(|id| !project.components.iter().any(|c| c.id == id && accepts_material(&c.kind))) {
        st.asg_inspect = shown.first().map(|r| r.id);
    }

    let mut apply: Option<MaterialDef> = None;
    let mut row_apply: Option<(u32, MaterialDef)> = None;

    egui::Panel::left("mat_ed_asg_list").default_size(450.0).min_size(240.0).resizable(true).show(ui, |ui| {
        ui.label(RichText::new("Components with material fields. Select a component to edit its properties directly, or assign a library material.").small().weak());
        ui.horizontal_wrapped(|ui| {
            viewkit::search_box(ui, ui.scope_id().with("mat_ed_asg_filter"), &mut st.asg_filter, "Filter components…", None);
            if ui.button("Select all shown").clicked() {
                for r in &shown {
                    if !st.asg_sel.contains(&r.id) {
                        st.asg_sel.push(r.id);
                    }
                }
            }
            if ui.button("Clear selection").clicked() {
                st.asg_sel.clear();
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.label("Assign");
            let label = st
                .asg_pick
                .as_deref()
                .and_then(|id| materials::find_material(&project.materials, id))
                .map(|m| m.name)
                .unwrap_or_else(|| "choose material…".into());
            egui::ComboBox::from_id_salt("mat_ed_asg_pick").selected_text(label).width(190.0).show_ui(ui, |ui| {
                if let Some(m) = material_menu(ui, &project.materials) {
                    st.asg_pick = Some(m.id.clone());
                }
            });
            let n_sel = st.asg_sel.len();
            let can = n_sel > 0 && st.asg_pick.is_some();
            if ui
                .add_enabled(can, egui::Button::new(format!("to {n_sel} selected")))
                .on_disabled_hover_text("Select components in the list and choose a material first")
                .clicked()
                && let Some(mat_id) = &st.asg_pick
            {
                apply = materials::find_material(&project.materials, mat_id);
            }
        });
        ui.separator();
        egui::ScrollArea::both().id_salt("mat_ed_asg_scroll").show(ui, |ui| {
            if shown.is_empty() {
                ui.label(RichText::new("No component with material fields on the map (solid bodies, FE parts, thermal masses and conductions, magnetic cores and magnets, dielectric regions …).").small().weak());
            }
            egui::Grid::new("mat_ed_asg_grid").num_columns(4).striped(true).spacing([10.0, 4.0]).show(ui, |ui| {
                ui.label("");
                ui.label(RichText::new("Component").small().strong());
                ui.label(RichText::new("Type").small().strong());
                ui.label(RichText::new("Material").small().strong());
                ui.end_row();
                for r in &shown {
                    let mut on = st.asg_sel.contains(&r.id);
                    if ui.checkbox(&mut on, "").changed() {
                        if on {
                            st.asg_sel.push(r.id);
                        } else {
                            st.asg_sel.retain(|&x| x != r.id);
                        }
                    }
                    if ui.selectable_label(st.asg_inspect == Some(r.id), &r.name).on_hover_text("Inspect and edit this component's material properties").clicked() {
                        st.asg_inspect = Some(r.id);
                        st.status = None;
                    }
                    ui.label(RichText::new(&r.kind).small().weak());
                    ui.horizontal(|ui| {
                        let text = r.material.clone().unwrap_or_else(|| "(custom values)".into());
                        egui::ComboBox::from_id_salt(("mat_ed_asg_row", r.id)).selected_text(text).width(165.0).show_ui(ui, |ui| {
                            if let Some(m) = material_menu(ui, &project.materials) {
                                row_apply = Some((r.id, m));
                            }
                        });
                        if ui.small_button("Edit").on_hover_text("Edit this component's material properties directly").clicked() {
                            st.asg_inspect = Some(r.id);
                        }
                    });
                    ui.end_row();
                }
            });
        });
    });

    let inspect_id = st.asg_inspect;
    egui::ScrollArea::vertical().id_salt("mat_ed_asg_detail").show(ui, |ui| {
        if let Some(cid) = inspect_id {
            changed |= assignment_detail(ui, st, project, cid, &mut row_apply);
        } else {
            ui.label(RichText::new("Select a component on the left to edit its material properties.").weak());
        }
    });

    let mut targets: Vec<(u32, MaterialDef)> = Vec::new();
    if let Some(m) = apply {
        for &id in &st.asg_sel {
            targets.push((id, m.clone()));
        }
    }
    if let Some(t) = row_apply {
        targets.push(t);
    }
    if !targets.is_empty() {
        let state = MaterialState::default();
        let n = targets.len();
        for (id, m) in targets {
            // a material of an installed package joins the model with the tables it refers to
            materials::adopt_package_material(&mut project.materials, &mut project.tables, &m.id);
            if let Some(c) = project.components.iter_mut().find(|c| c.id == id) {
                materials::apply_material_to_component_params(&m, &state, &project.tables, &c.kind, &mut c.params);
                c.material = Some(m.id.clone());
            }
        }
        st.set_ok(format!("Assigned material to {}", viewkit::plural(n, "component")));
        changed = true;
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mat(id: &str, name: &str) -> MaterialDef {
        let mut m = materials::new_user_material(&[]);
        m.id = id.into();
        m.name = name.into();
        m
    }

    #[test]
    fn saving_to_the_user_library_merges_by_id() {
        let old = MaterialLibraryFile { materials: vec![mat("a", "old a"), mat("b", "b")], ..Default::default() };
        let (lib, counts) = merge_user_library(old, &[mat("a", "new a"), mat("c", "c")], &[]);
        assert_eq!(counts, (1, 1, 1));
        let names: Vec<&str> = lib.materials.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names, ["new a", "b", "c"]);
    }

    #[test]
    fn user_library_file_keeps_other_entries_and_a_backup() {
        let dir = std::env::temp_dir().join(format!("omp_user_materials_{}", std::process::id()));
        let path = dir.join("user_materials.json");
        save_user_library(&path, &[mat("a", "a")], &[]).unwrap();
        let counts = save_user_library(&path, &[mat("b", "b")], &[]).unwrap();
        assert_eq!(counts, (1, 0, 1));
        assert_eq!(read_library(&path).unwrap().materials.len(), 2);
        assert_eq!(read_library(&path.with_extension("json.bak")).unwrap().materials.len(), 1);
        std::fs::write(&path, "not json").unwrap();
        assert!(save_user_library(&path, &[mat("c", "c")], &[]).is_err());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "not json");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
