//! Render settings of the 3D views: the preset selector (Raster / Enhanced / Path traced) with its settings popover and
//! status line, and the volume transfer-function editor of the CFD and magnetics panels.
//!
//! The settings are [`LiveSettings`] of the live renderer (`omp::render::live`); the 3D view draws the selector over its
//! viewport ([`super::view3d::View3D::show`]). The volume section builds the scalar volume the path tracer draws
//! ([`MediaInput`]); the raster keeps showing slices and isosurfaces as before.

use super::view3d::colormap;
use eframe::egui::{self, Color32, Pos2, Rect, RichText, Sense, Stroke, Vec2};
use omp::render::env::{EnvPreset, EnvSettings, GroundMode, bundled_hdris};
use omp::render::export::{VolumeChoice, VolumeSetting};
use omp::render::live::{LivePreset, LiveSettings, LiveStatus};
use omp::render::pt::ColorMode;
use omp::render::volume::{MediumVolume, SceneMedia, TfShape, TransferFunction, VolumeGrid};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

// ---- remembered settings --------------------------------------------------------------------------------------------

static PREFS: OnceLock<Mutex<LiveSettings>> = OnceLock::new();
static PREFS_DIRTY: AtomicBool = AtomicBool::new(false);
/// Time (ms since the epoch) at which some 3D view last drew a traced preset (0: never).
static VOLUME_MS: AtomicU64 = AtomicU64::new(0);

fn prefs_path() -> std::path::PathBuf {
    omp::mcp::config::config_dir().join("render_live.json")
}

fn prefs() -> &'static Mutex<LiveSettings> {
    PREFS.get_or_init(|| {
        let s: LiveSettings = std::fs::read_to_string(prefs_path()).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
        Mutex::new(s)
    })
}

/// The render settings a new 3D view starts with: the ones last chosen (also in earlier sessions).
pub fn default_settings() -> LiveSettings {
    prefs().lock().map(|s| s.clone()).unwrap_or_default()
}

/// Remembers `s` as the default of new views; written to the configuration directory once the pointer is released.
fn remember(s: &LiveSettings) {
    let mut keep = s.clone();
    // the volume belongs to the result that is shown, not to the user's defaults
    keep.volume = VolumeSetting::default();
    if let Ok(mut p) = prefs().lock() {
        *p = keep;
    }
    PREFS_DIRTY.store(true, Ordering::Relaxed);
}

fn flush_prefs(ctx: &egui::Context) {
    if PREFS_DIRTY.load(Ordering::Relaxed) && !ctx.input(|i| i.pointer.any_down()) {
        PREFS_DIRTY.store(false, Ordering::Relaxed);
        let text = prefs().lock().ok().and_then(|s| serde_json::to_string_pretty(&*s).ok());
        if let Some(text) = text {
            let path = prefs_path();
            if let Some(dir) = path.parent() {
                let _ = std::fs::create_dir_all(dir);
            }
            let _ = std::fs::write(path, text);
        }
    }
}

fn now_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

/// A 3D view draws a traced preset right now: the CFD / magnetics panels build the scalar volume (from the next frame on).
pub fn want_volume() {
    VOLUME_MS.store(now_ms(), Ordering::Relaxed);
}

/// Whether some view drew a traced preset in the last moments.
pub fn volume_wanted() -> bool {
    let last = VOLUME_MS.load(Ordering::Relaxed);
    last != 0 && now_ms().saturating_sub(last) < 600
}

// ---- the selector -----------------------------------------------------------------------------------------------------

pub fn preset_name(p: LivePreset) -> &'static str {
    match p {
        LivePreset::Raster => "Raster",
        LivePreset::Enhanced => "Enhanced",
        LivePreset::Pt => "Path traced",
    }
}

fn preset_help(p: LivePreset) -> &'static str {
    match p {
        LivePreset::Raster => "The standard viewer: shaded surfaces with slices and isosurfaces",
        LivePreset::Enhanced => "Ray traced shadows, ambient occlusion and reflections with a denoiser; a volume of the CFD / magnetics panel",
        LivePreset::Pt => "Progressive path tracing: soft shadows and reflections that refine while the camera rests; a volume of the CFD / magnetics panel",
    }
}

/// What the selector shows next to the controls.
pub struct PanelInfo<'a> {
    pub status: Option<&'a LiveStatus>,
    /// why the live path is off (an error of the renderer): the view then draws with the raster
    pub note: Option<&'a str>,
}

/// One line about the running preset: preset, tracing tier, geometry path, samples, frame time, convergence.
pub fn status_line(preset: LivePreset, s: &LiveStatus) -> String {
    let mut parts = vec![preset_name(preset).to_string()];
    if !s.tier.is_empty() {
        parts.push(s.tier.clone());
    }
    if !s.geometry_path.is_empty() {
        parts.push(s.geometry_path.clone());
    }
    parts.push(format!("{} spp", s.spp));
    parts.push(format!("{:.1} ms", s.frame_ms));
    if s.resolution_scale < 0.995 {
        parts.push(format!("{:.0}% res", s.resolution_scale * 100.0));
    }
    if s.converged {
        parts.push("converged".into());
    }
    parts.join(" · ")
}

/// The compact controls: the preset dropdown and a gear that opens the settings. True when something changed.
pub fn selector(ui: &mut egui::Ui, st: &mut LiveSettings, salt: &str) -> bool {
    let before = st.clone();
    ui.horizontal(|ui| {
        egui::ComboBox::from_id_salt((salt, "preset")).selected_text(preset_name(st.preset)).width(104.0).show_ui(ui, |ui| {
            for p in [LivePreset::Raster, LivePreset::Enhanced, LivePreset::Pt] {
                ui.selectable_value(&mut st.preset, p, preset_name(p)).on_hover_text(preset_help(p));
            }
        });
        let menu = egui::containers::menu::MenuButton::new("⚙").config(egui::containers::menu::MenuConfig::new().close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside));
        let (btn, _) = menu.ui(ui, |ui| settings(ui, st));
        btn.on_hover_text("Render settings");
    });
    let changed = *st != before;
    if changed {
        remember(st);
    }
    flush_prefs(ui.ctx());
    changed
}

fn settings(ui: &mut egui::Ui, st: &mut LiveSettings) {
    ui.set_min_width(260.0);
    ui.label(RichText::new("Render settings").strong());
    if st.preset == LivePreset::Raster {
        ui.label(RichText::new("The raster path has no settings; choose Enhanced or Path traced.").small().weak());
    }
    ui.checkbox(&mut st.adaptive, "adaptive quality").on_hover_text("Hold the target frame time while the camera moves: the resolution and the samples follow, then refine at rest");
    if st.adaptive {
        ui.horizontal(|ui| {
            ui.label("target frame time");
            ui.add(egui::DragValue::new(&mut st.target_frame_ms).range(4.0..=200.0).speed(0.5).suffix(" ms"));
        });
    }
    ui.add(egui::Slider::new(&mut st.resolution_scale, 0.25..=1.0).text("resolution scale").max_decimals(2)).on_hover_text("Fraction of the window resolution the image is traced at (the adaptive mode lowers it while moving)");
    ui.add(egui::Slider::new(&mut st.max_spp, 1..=4096).logarithmic(true).text("max samples / px")).on_hover_text("The image stops refining here");
    ui.checkbox(&mut st.denoise, "denoise");
    ui.horizontal(|ui| {
        ui.label("colors");
        let name = |m: ColorMode| match m {
            ColorMode::DataFaithful => "data (legend colors, shaded)",
            ColorMode::DataFlat => "flat (legend colors, unshaded)",
            ColorMode::Cinematic => "cinematic (AgX)",
        };
        egui::ComboBox::from_id_salt("live_color_mode").selected_text(name(st.color_mode)).width(190.0).show_ui(ui, |ui| {
            for m in [ColorMode::DataFaithful, ColorMode::DataFlat, ColorMode::Cinematic] {
                ui.selectable_value(&mut st.color_mode, m, name(m));
            }
        });
    });
    if st.color_mode == ColorMode::Cinematic {
        ui.add(egui::Slider::new(&mut st.exposure_ev, -4.0..=4.0).text("exposure (EV)").max_decimals(1));
    } else {
        ui.label(RichText::new("Data modes keep the colors of the legend; cinematic colors are not calibrated to it.").small().weak());
    }
    ui.separator();
    ui.checkbox(&mut st.shadows, "shadows");
    ui.checkbox(&mut st.ao, "ambient occlusion");
    ui.checkbox(&mut st.reflections, "reflections");
    ui.separator();
    if st.preset == LivePreset::Raster {
        ui.label(RichText::new("Environment (HDRI, sun, ground) applies to the Enhanced and Path traced presets.").small().weak());
    } else {
        egui::CollapsingHeader::new(RichText::new("Environment").strong()).id_salt("live_env").default_open(false).show(ui, |ui| {
            env_controls(ui, &mut st.env, "live_env");
        });
    }
    ui.separator();
    ui.label(RichText::new("Volumes and liquid optical clarity are set in the CFD and magnetics panels. Labels, legends, value tags and axes are never traced.").small().weak());
}

fn env_label(p: &EnvPreset) -> String {
    match p {
        EnvPreset::Default => "Default".into(),
        EnvPreset::Studio => "Studio".into(),
        EnvPreset::Hdri(id) => match bundled_hdris().iter().find(|(i, _)| i == id) {
            Some((_, label)) => (*label).to_string(),
            None => std::path::Path::new(id).file_name().map_or_else(|| id.clone(), |f| f.to_string_lossy().into_owned()),
        },
    }
}

fn ground_label(g: GroundMode) -> &'static str {
    match g {
        GroundMode::None => "None",
        GroundMode::Plane => "Plane",
        GroundMode::ShadowCatcher => "Shadow catcher",
    }
}

/// Environment controls of the traced presets (preset, intensity, rotation, sun, ground); shared by the render settings and the
/// export dialog. True when something changed.
pub fn env_controls(ui: &mut egui::Ui, env: &mut EnvSettings, salt: &str) -> bool {
    let before = env.clone();
    ui.horizontal(|ui| {
        ui.label("lighting");
        egui::ComboBox::from_id_salt((salt, "env_preset")).selected_text(env_label(&env.preset)).width(170.0).show_ui(ui, |ui| {
            ui.selectable_value(&mut env.preset, EnvPreset::Default, "Default");
            ui.selectable_value(&mut env.preset, EnvPreset::Studio, "Studio");
            for (id, label) in bundled_hdris() {
                let cur = matches!(&env.preset, EnvPreset::Hdri(c) if c == id);
                if ui.selectable_label(cur, *label).clicked() {
                    env.preset = EnvPreset::Hdri((*id).to_string());
                }
            }
            ui.separator();
            if ui.selectable_label(false, "HDRI file…").clicked()
                && let Some(path) = rfd::FileDialog::new().set_title("HDRI environment").add_filter("HDR image", &["hdr", "exr"]).pick_file()
            {
                env.preset = EnvPreset::Hdri(path.to_string_lossy().into_owned());
            }
        });
    });
    let hdri = matches!(env.preset, EnvPreset::Hdri(_));
    ui.add(egui::Slider::new(&mut env.intensity, 0.0..=10.0).text("intensity").max_decimals(2));
    ui.add_enabled(hdri, egui::Slider::new(&mut env.rotation_deg, 0.0..=360.0).text("rotation").suffix("°").max_decimals(0)).on_disabled_hover_text("Rotation applies to HDRI environments");
    ui.checkbox(&mut env.sun, "sun").on_hover_text("Add a directional sun light to the environment");
    ui.horizontal(|ui| {
        ui.label("ground");
        egui::ComboBox::from_id_salt((salt, "env_ground")).selected_text(ground_label(env.ground)).show_ui(ui, |ui| {
            for g in [GroundMode::None, GroundMode::Plane, GroundMode::ShadowCatcher] {
                ui.selectable_value(&mut env.ground, g, ground_label(g));
            }
        });
    });
    *env != before
}

/// The controls drawn at the top right of a 3D viewport: selector and status line.
pub fn overlay(ui: &mut egui::Ui, st: &mut LiveSettings, info: PanelInfo, salt: &str) -> bool {
    let changed = selector(ui, st, salt);
    let text = match (info.note, info.status) {
        (Some(n), _) => Some(RichText::new(format!("raster: {n}")).small().color(Color32::from_rgb(220, 150, 60))),
        (None, Some(s)) if st.preset != LivePreset::Raster => Some(RichText::new(status_line(st.preset, s)).small().weak()),
        _ => None,
    };
    if let Some(t) = text {
        ui.label(t);
    }
    changed
}

// ---- volume ---------------------------------------------------------------------------------------------------------------

/// What the 3D view needs of a scalar volume: the media of the scene, the setting it was built from and a key that changes
/// with either (the scene revision).
#[derive(Clone)]
pub struct MediaInput {
    pub media: Arc<SceneMedia>,
    pub setting: VolumeSetting,
    pub key: u64,
}

/// User settings of one volume: colormap, value range, opacity curve and scale. The quantity is chosen by the panel that owns it.
#[derive(Clone, PartialEq, Debug)]
pub struct VolumeUi {
    /// draw the volume in the Enhanced and Path traced presets
    pub on: bool,
    pub colormap: String,
    /// the range from the data (percentiles, see [`TransferFunction::auto_range`])
    pub auto_range: bool,
    pub range: [f32; 2],
    /// opacity curve: (u, alpha) control points
    pub opacity: Vec<[f32; 2]>,
    /// factor on the extinction
    pub scale: f32,
    /// multiplier on free-surface liquid Beer-Lambert absorption in Enhanced and Path traced modes (1.0 = physical preset)
    pub liquid_absorption: f32,
    pub shadows: bool,
    /// shape the curve was made for (the curve follows the quantity until the user edits it)
    shape: Option<TfShape>,
    edited: bool,
}

impl Default for VolumeUi {
    fn default() -> Self {
        VolumeUi { on: false, colormap: "auto".into(), auto_range: true, range: [0.0, 1.0], opacity: TransferFunction::default().opacity, scale: 1.0, liquid_absorption: 1.0, shadows: false, shape: None, edited: false }
    }
}

const COLORMAPS: [(&str, &str); 6] = [("auto", "auto (viridis; diverging for signed)"), ("default", "blue-red"), ("viridis", "viridis"), ("turbo", "turbo"), ("diverging", "diverging"), ("phase", "phase")];

impl VolumeUi {
    /// Follows the shape of the quantity: an unedited curve takes the default of the shape.
    pub fn follow(&mut self, shape: TfShape) {
        if self.shape != Some(shape) {
            if !self.edited {
                self.opacity = TransferFunction::default_for(shape).opacity;
            }
            self.shape = Some(shape);
        }
    }

    /// The transfer function of this setting.
    pub fn tf(&self, shape: TfShape) -> TransferFunction {
        let mut pts = self.opacity.clone();
        pts.sort_by(|a, b| a[0].total_cmp(&b[0]));
        TransferFunction { colormap: self.colormap.clone(), range: (!self.auto_range && self.range[1] > self.range[0]).then_some(self.range), opacity: pts, ..TransferFunction::default_for(shape) }
    }

    /// The setting of the live renderer for `choice`.
    pub fn setting(&self, choice: VolumeChoice, shape: TfShape) -> VolumeSetting {
        let liq_abs = if self.liquid_absorption.is_finite() { self.liquid_absorption.max(0.0) } else { 1.0 };
        VolumeSetting { choice, opacity: self.scale, tf: Some(self.tf(shape)), liquid: None, liquid_absorption: liq_abs, shadows: self.shadows }
    }

    /// Hash of everything that changes the volume (not its data).
    pub fn key(&self, shape: TfShape) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.colormap.hash(&mut h);
        (self.auto_range, self.shadows, shape as u8).hash(&mut h);
        let scalars = [self.scale, self.liquid_absorption];
        for x in self.range.iter().chain(scalars.iter()).chain(self.opacity.iter().flatten()) {
            x.to_bits().hash(&mut h);
        }
        h.finish()
    }

    /// The colormap of the setting, as a function of `u` in [0, 1].
    fn color_fn(&self, shape: TfShape) -> Box<dyn Fn(f32) -> Color32> {
        let signed = matches!(shape, TfShape::Signed | TfShape::PositiveHalf);
        match self.tf(shape).colormap(signed) {
            Ok(Some(c)) => Box::new(move |t| {
                let x = c.eval(t as f64);
                Color32::from_rgb(x[0], x[1], x[2])
            }),
            _ => Box::new(colormap),
        }
    }

    /// The controls (after the panel's quantity selector). `unit` labels the range. True when something changed.
    pub fn ui(&mut self, ui: &mut egui::Ui, salt: &str, shape: TfShape, unit: &str) -> bool {
        let before = self.clone();
        self.follow(shape);
        ui.checkbox(&mut self.on, "volume rendering").on_hover_text("Draw the quantity as a translucent volume with the Enhanced and Path traced presets. The Raster preset shows the slices, isosurfaces and point clouds of this panel as before.");
        if !self.on {
            return *self != before;
        }
        ui.horizontal(|ui| {
            ui.label("colormap");
            let cur = COLORMAPS.iter().find(|c| c.0 == self.colormap).map_or(self.colormap.as_str(), |c| c.1);
            egui::ComboBox::from_id_salt((salt, "vol_cmap")).selected_text(cur).width(190.0).show_ui(ui, |ui| {
                for (k, label) in COLORMAPS {
                    ui.selectable_value(&mut self.colormap, k.to_string(), label);
                }
            });
        });
        ui.checkbox(&mut self.auto_range, "range: auto (percentile)").on_hover_text("From the data: magnitudes from 0 to the 99.5th percentile, signed quantities symmetric about zero, fractions 0 to 1");
        if !self.auto_range {
            ui.horizontal(|ui| {
                let speed = 0.01 * (self.range[1] - self.range[0]).abs().max(1e-3) as f64;
                ui.label("range");
                ui.add(egui::DragValue::new(&mut self.range[0]).speed(speed));
                ui.label("to");
                ui.add(egui::DragValue::new(&mut self.range[1]).speed(speed));
                if !unit.is_empty() {
                    ui.label(unit);
                }
            });
        }
        ui.label(RichText::new("opacity over the range (drag the points; double-click adds, right-click removes)").small().weak());
        let cm = self.color_fn(shape);
        if curve_editor(ui, egui::Id::unique((salt, "vol_curve")), &mut self.opacity, &*cm) {
            self.edited = true;
        }
        ui.horizontal(|ui| {
            if ui.small_button("reset curve").clicked() {
                self.opacity = TransferFunction::default_for(shape).opacity;
                self.edited = false;
            }
        });
        ui.add(egui::Slider::new(&mut self.scale, 0.1..=10.0).logarithmic(true).text("opacity scale")).on_hover_text("Factor on the density of the volume");
        if salt.starts_with("cfd") || shape == TfShape::Fraction {
            liquid_absorption_ui(ui, &mut self.liquid_absorption);
        }
        ui.checkbox(&mut self.shadows, "volume casts shadows");
        *self != before
    }
}

/// Compact control for tuning the Beer-Lambert optical absorption multiplier of free-surface liquids
/// (water, oil, coolant, etc.) in Enhanced and Path traced modes. Returns `true` when changed.
pub fn liquid_absorption_ui(ui: &mut egui::Ui, scale: &mut f32) -> bool {
    let before = *scale;
    ui.horizontal(|ui| {
        ui.add(
            egui::Slider::new(scale, 0.05..=10.0)
                .logarithmic(true)
                .max_decimals(2)
                .text("liquid absorption"),
        )
        .on_hover_text("Multiplier on Beer-Lambert optical absorption for free-surface liquids in Enhanced and Path traced modes (lower = clearer, higher = deeper tint)");
        if (*scale - 1.0).abs() > 1e-3 && ui.small_button("1×").on_hover_text("Reset liquid absorption to physical preset (1.0×)").clicked() {
            *scale = 1.0;
        }
    });
    *scale != before
}

/// A small plot of the opacity curve with draggable control points over the colormap strip. True when the curve changed.
fn curve_editor(ui: &mut egui::Ui, id: egui::Id, pts: &mut Vec<[f32; 2]>, cm: &dyn Fn(f32) -> Color32) -> bool {
    const TOP: f32 = 1.0;
    let w = ui.available_width().clamp(170.0, 280.0);
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 104.0), Sense::click());
    let plot = Rect::from_min_max(rect.min, Pos2::new(rect.max.x, rect.max.y - 12.0));
    let strip = Rect::from_min_max(Pos2::new(rect.min.x, rect.max.y - 9.0), rect.max);
    let painter = ui.painter_at(rect.expand(4.0));
    let vis = ui.visuals();
    painter.rect_filled(plot, 2.0, vis.extreme_bg_color);
    painter.rect_stroke(plot, 2.0, vis.widgets.noninteractive.bg_stroke, egui::StrokeKind::Inside);
    for k in 1..4 {
        let y = plot.bottom() - plot.height() * k as f32 / 4.0;
        painter.line_segment([Pos2::new(plot.left(), y), Pos2::new(plot.right(), y)], Stroke::new(1.0, vis.widgets.noninteractive.bg_stroke.color.gamma_multiply(0.4)));
    }
    let n_seg = 48;
    for i in 0..n_seg {
        let (a, b) = (i as f32 / n_seg as f32, (i + 1) as f32 / n_seg as f32);
        painter.rect_filled(Rect::from_min_max(Pos2::new(strip.left() + a * strip.width(), strip.top()), Pos2::new(strip.left() + b * strip.width() + 0.5, strip.bottom())), 0.0, cm((a + b) * 0.5));
    }
    let to_screen = |p: [f32; 2]| Pos2::new(plot.left() + p[0].clamp(0.0, 1.0) * plot.width(), plot.bottom() - (p[1] / TOP).clamp(0.0, 1.0) * plot.height());
    let mut changed = false;
    if pts.len() < 2 {
        *pts = TransferFunction::default().opacity;
        changed = true;
    }
    let line: Vec<Pos2> = std::iter::once(Pos2::new(plot.left(), to_screen(pts[0]).y)).chain(pts.iter().map(|p| to_screen(*p))).chain(std::iter::once(Pos2::new(plot.right(), to_screen(pts[pts.len() - 1]).y))).collect();
    let accent = vis.selection.bg_fill;
    // the area under the curve as one convex trapezoid per segment
    for w in line.windows(2) {
        painter.add(egui::Shape::convex_polygon(vec![w[0], w[1], Pos2::new(w[1].x, plot.bottom()), Pos2::new(w[0].x, plot.bottom())], accent.gamma_multiply(0.18), Stroke::NONE));
    }
    painter.add(egui::Shape::line(line, Stroke::new(1.5, accent)));
    let n = pts.len();
    let mut remove = None;
    let mut handle_hit = false;
    for i in 0..n {
        let c = to_screen(pts[i]);
        let r = ui.interact(Rect::from_center_size(c, Vec2::splat(14.0)), id.with(i), Sense::click_and_drag());
        handle_hit |= r.hovered() || r.dragged();
        if r.dragged() {
            let d = r.drag_delta();
            let (lo, hi) = if i == 0 || i == n - 1 { (pts[i][0], pts[i][0]) } else { (pts[i - 1][0], pts[i + 1][0]) };
            pts[i][0] = (pts[i][0] + d.x / plot.width()).clamp(lo, hi);
            pts[i][1] = (pts[i][1] - d.y / plot.height() * TOP).clamp(0.0, 0.999);
            changed = true;
        }
        if (r.secondary_clicked() || r.double_clicked()) && i != 0 && i != n - 1 {
            remove = Some(i);
        }
        let hot = r.hovered() || r.dragged();
        painter.circle_filled(c, if hot { 5.5 } else { 4.0 }, accent);
        painter.circle_stroke(c, if hot { 5.5 } else { 4.0 }, Stroke::new(1.0, vis.strong_text_color()));
        if hot {
            r.on_hover_text(format!("u {:.2}, opacity {:.2}", pts[i][0], pts[i][1]));
        }
    }
    if let Some(i) = remove {
        pts.remove(i);
        changed = true;
    } else if resp.double_clicked()
        && !handle_hit
        && let Some(p) = resp.interact_pointer_pos().or(resp.hover_pos())
        && plot.contains(p)
    {
        let u = ((p.x - plot.left()) / plot.width()).clamp(0.0, 1.0);
        let a = ((plot.bottom() - p.y) / plot.height() * TOP).clamp(0.0, 0.999);
        let k = pts.iter().position(|q| q[0] > u).unwrap_or(pts.len());
        pts.insert(k, [u, a]);
        changed = true;
    }
    changed
}

/// The scene media of a grid with the transfer function of `setting` (as `omp-cli render --volume` builds it).
pub fn media_from_grid(grid: VolumeGrid, shape: TfShape, setting: &VolumeSetting) -> Result<SceneMedia, String> {
    let mut tf = setting.tf.clone().unwrap_or_else(|| TransferFunction::default_for(shape));
    tf.density_scale *= setting.opacity;
    let signed = matches!(shape, TfShape::Signed | TfShape::PositiveHalf);
    let cmap = tf.colormap(signed)?;
    let range = tf.auto_range(&grid, shape);
    let vol = MediumVolume { grid: Arc::new(grid), tf, range, cmap, shadows: setting.shadows };
    let scale = if setting.liquid_absorption.is_finite() { setting.liquid_absorption.max(0.0) } else { 1.0 };
    Ok(SceneMedia {
        volume: Some(vol),
        liquid_ior: omp::render::volume::WATER_IOR,
        liquid_absorption: omp::render::volume::WATER_ABSORPTION.map(|a| a * scale),
        liquid_absorption_scale: scale,
        ..Default::default()
    })
}

/// Scene media without a volume (the carrier of liquid surfaces).
pub fn empty_media() -> SceneMedia {
    SceneMedia {
        liquid_ior: omp::render::volume::WATER_IOR,
        liquid_absorption: omp::render::volume::WATER_ABSORPTION,
        liquid_absorption_scale: 1.0,
        ..Default::default()
    }
}
