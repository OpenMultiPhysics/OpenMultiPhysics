//! Render settings of the 3D views: the preset selector (Raster / Enhanced / Path traced) with its settings popover and
//! status line, and the volume transfer-function editor of the CFD and magnetics panels.
//!
//! The settings are [`LiveSettings`] of the live renderer (`omp::render::live`); the 3D view draws the selector over its
//! viewport ([`super::view3d::View3D::show`]). The volume section builds the scalar volume the path tracer draws
//! ([`MediaInput`]); the raster keeps showing slices and isosurfaces as before.

use super::icons;
use super::numfield;
use super::theme;
use super::view3d::colormap;
use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, RichText, Sense, Stroke, Vec2};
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
/// True once at least one Enhanced / Path traced frame has completed cleanly in this session.
/// Until confirmed, `render_live.json` is never written with a traced preset so a GPU driver crash
/// or hang cannot trap subsequent launches in a startup crash-loop.
static TRACED_CONFIRMED: AtomicBool = AtomicBool::new(false);
/// Time (ms since the epoch) at which some 3D view last drew a traced preset (0: never).
static VOLUME_MS: AtomicU64 = AtomicU64::new(0);

fn prefs_path() -> std::path::PathBuf {
    omp::mcp::config::config_dir().join("render_live.json")
}

fn prefs() -> &'static Mutex<LiveSettings> {
    PREFS.get_or_init(|| {
        let s: LiveSettings =
            std::fs::read_to_string(prefs_path()).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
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

/// Records that a traced preset (`Enhanced` / `Path traced`) has completed at least one GPU frame
/// cleanly, allowing that preset to be persisted to `render_live.json`.
pub fn confirm_traced_frame(s: &LiveSettings) {
    if s.preset == LivePreset::Raster {
        return;
    }
    let was_confirmed = TRACED_CONFIRMED.swap(true, Ordering::Relaxed);
    let mut keep = s.clone();
    keep.volume = VolumeSetting::default();
    let changed = if let Ok(mut p) = prefs().lock() {
        let diff = *p != keep;
        *p = keep;
        diff
    } else {
        false
    };
    if !was_confirmed || changed {
        PREFS_DIRTY.store(true, Ordering::Relaxed);
    }
}

/// Clears traced-preset confirmation after a live GPU error and downgrades the persisted default
/// back to `Raster` so future app launches cannot crash-loop.
pub fn clear_traced_confirmation() {
    TRACED_CONFIRMED.store(false, Ordering::Relaxed);
    if let Ok(mut p) = prefs().lock()
        && p.preset != LivePreset::Raster
    {
        p.preset = LivePreset::Raster;
        PREFS_DIRTY.store(true, Ordering::Relaxed);
    }
}

fn flush_prefs(ctx: &egui::Context) {
    if PREFS_DIRTY.load(Ordering::Relaxed) && !ctx.input(|i| i.pointer.any_down()) {
        PREFS_DIRTY.store(false, Ordering::Relaxed);
        let text = prefs().lock().ok().and_then(|s| {
            let mut to_disk = s.clone();
            if to_disk.preset != LivePreset::Raster && !TRACED_CONFIRMED.load(Ordering::Relaxed) {
                to_disk.preset = LivePreset::Raster;
            }
            serde_json::to_string_pretty(&to_disk).ok()
        });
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

/// "Range" row of a fixed color range: the two bounds and their unit (empty: none). Returns true on a change.
pub fn range_row(ui: &mut egui::Ui, lo: &mut f64, hi: &mut f64, unit: &str) -> bool {
    ui.horizontal_wrapped(|ui| {
        let speed = 0.01 * (*hi - *lo).abs().max(1e-9);
        ui.label("Range");
        let changed = numfield::bounded_range_pair(ui, lo, hi, f64::NEG_INFINITY, f64::INFINITY, speed);
        if !unit.is_empty() {
            ui.label(unit);
        }
        changed
    })
    .inner
}

pub fn preset_name(p: LivePreset) -> &'static str {
    match p {
        LivePreset::Raster => "Raster",
        LivePreset::Enhanced => "Enhanced",
        LivePreset::Pt => "Path traced",
        LivePreset::Pbr => "Physically Based",
    }
}

fn preset_help(p: LivePreset) -> &'static str {
    match p {
        LivePreset::Raster => "The standard viewer: shaded surfaces with slices and isosurfaces",
        LivePreset::Enhanced => {
            "Ray traced shadows, ambient occlusion and reflections with a denoiser; a volume of the CFD / magnetics panel"
        }
        LivePreset::Pt => {
            "Progressive path tracing: soft shadows and reflections that refine while the camera rests; a volume of the CFD / magnetics panel"
        }
        LivePreset::Pbr => {
            "Physically based spectral path tracing with ISO 12232:2019 camera exposure and radiometric lighting"
        }
    }
}

/// What the selector shows next to the controls.
pub struct PanelInfo<'a> {
    pub status: Option<&'a LiveStatus>,
    /// why the live path is off (an error of the renderer): the view then draws with the raster
    pub note: Option<&'a str>,
}

/// Fixed-column status line for the running preset (monospace-aligned so rapidly updating values
/// never shift neighboring fields horizontally).
pub fn status_line(preset: LivePreset, s: &LiveStatus) -> String {
    let preset_col = format!("{:<11}", preset_name(preset));
    let tier_col = format!("{:<2}", s.tier);
    let geom_col = if s.geometry_path.len() > 16 {
        let mut end = 16;
        while end > 0 && !s.geometry_path.is_char_boundary(end) {
            end -= 1;
        }
        format!("{:<16}", &s.geometry_path[..end])
    } else {
        format!("{:<16}", s.geometry_path)
    };
    let spp_col = format!("{:>4} spp", s.spp);
    let ms_col = format!("{:>5.1} ms", s.frame_ms);
    let res_col = format!("{:>3.0}% res", (s.resolution_scale * 100.0).clamp(1.0, 100.0));
    let conv_col = if s.converged { "converged" } else { "refining " };
    format!("{preset_col} | {tier_col} | {geom_col} | {spp_col} | {ms_col} | {res_col} | {conv_col}")
}

/// Unified user-facing label for a [`ColorMode`] shared across live render settings and render export.
pub fn is_solar_env(p: &EnvPreset) -> bool {
    matches!(p, EnvPreset::SolarVacuum { .. } | EnvPreset::PhysicalSky { .. })
}

pub fn color_mode_label(m: ColorMode) -> &'static str {
    match m {
        ColorMode::DataFaithful => "Data-faithful",
        ColorMode::DataFlat => "Data-flat (unshaded)",
        ColorMode::Cinematic => "Cinematic (AgX)",
        ColorMode::PhysicalSensor => "Physical sensor (ISO)",
    }
}

/// The compact controls: the preset dropdown and a settings button that opens the settings popover. True when something changed.
pub fn selector(ui: &mut egui::Ui, st: &mut LiveSettings, salt: &str) -> bool {
    let before = st.clone();
    ui.horizontal(|ui| {
        egui::ComboBox::from_id_salt((salt, "preset")).selected_text(preset_name(st.preset)).width(104.0).show_ui(
            ui,
            |ui| {
                for p in [LivePreset::Raster, LivePreset::Enhanced, LivePreset::Pt, LivePreset::Pbr] {
                    if ui.selectable_value(&mut st.preset, p, preset_name(p)).on_hover_text(preset_help(p)).changed() {
                        if p == LivePreset::Pbr {
                            st.color_mode = ColorMode::PhysicalSensor;
                            st.spectral = true;
                            if !is_solar_env(&st.env.preset) && st.phys_cam.is_solar_daylight() {
                                let keep_fl = st.phys_cam.focal_length_mm;
                                st.phys_cam = omp::render::pt::PhysicalCameraSettings::studio_indoor();
                                st.phys_cam.focal_length_mm = keep_fl;
                            }
                        } else if st.color_mode == ColorMode::PhysicalSensor {
                            st.color_mode = ColorMode::DataFaithful;
                            st.spectral = false;
                        }
                    }
                }
            },
        );
        let popup_id = ui.make_persistent_id((salt, "render_settings_popup"));
        let is_open = egui::Popup::is_id_open(ui.ctx(), popup_id);
        let btn = ui
            .add(egui::Button::new(icons::atom(icons::ui::SETTINGS)).selected(is_open))
            .on_hover_text("Render settings");
        // IgnoreClicks prevents nested ComboBox popups (f-stop, shutter, ISO, focal length,
        // lighting, ground, color mode) from dismissing the parent settings popover on click.
        let mut close_now = false;
        let pop_resp = egui::Popup::from_toggle_button_response(&btn)
            .id(popup_id)
            .close_behavior(egui::PopupCloseBehavior::IgnoreClicks)
            .show(|ui| {
                if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                    close_now = true;
                }
                if settings(ui, st, salt) {
                    close_now = true;
                }
            });
        // Dismiss when the user clicks outside all foreground popups/ComboBoxes.
        if is_open
            && !btn.clicked()
            && ui.input(|i| i.pointer.primary_clicked())
            && let Some(pos) = ui.input(|i| i.pointer.interact_pos())
            && ui.ctx().layer_id_at(pos).is_none_or(|l| l.order < egui::Order::Foreground)
        {
            close_now = true;
        }
        if close_now && pop_resp.is_some() {
            egui::Popup::close_id(ui.ctx(), popup_id);
        }
    });
    let changed = *st != before;
    if changed {
        remember(st);
    }
    flush_prefs(ui.ctx());
    changed
}

fn settings(ui: &mut egui::Ui, st: &mut LiveSettings, salt: &str) -> bool {
    let mut close = false;
    ui.set_min_width(276.0);
    let traced = st.preset != LivePreset::Raster;
    ui.horizontal(|ui| {
        ui.label(RichText::new("Render settings").strong());
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui
                .add(egui::Button::new(icons::atom_sized(icons::ui::CLOSE, 11.0)).frame_when_inactive(false))
                .on_hover_text("Close render settings")
                .clicked()
            {
                close = true;
            }
        });
    });
    egui::ScrollArea::vertical()
        .id_salt((salt, "live_render_settings_scroll"))
        .max_height(460.0)
        .show(ui, |ui| {
            if !traced {
                ui.label(RichText::new("Raster uses standard shaded rendering; choose Enhanced, Path traced, or Physically Based to enable raytracing controls.").small().weak());
            }
            ui.add_enabled_ui(traced, |ui| settings_body(ui, st, salt));
            ui.separator();
            ui.label(RichText::new("Volumes and liquid optical clarity are set in the CFD and magnetics panels. Labels, legends, value tags and axes are never traced.").small().weak());
        });
    close
}

fn settings_body(ui: &mut egui::Ui, st: &mut LiveSettings, salt: &str) {
    let traced = st.preset != LivePreset::Raster;
    ui.checkbox(&mut st.adaptive, "Adaptive quality").on_hover_text("Hold the target frame time while the camera moves: the resolution and the samples follow, then refine at rest");
    if st.adaptive {
        ui.horizontal(|ui| {
            ui.label("Target frame time");
            numfield::bounded_drag(ui, &mut st.target_frame_ms, 4.0, 200.0, |dv| dv.speed(0.5).suffix(" ms"));
        });
    }
    ui.add(egui::Slider::new(&mut st.resolution_scale, 0.25..=1.0).text("Resolution scale").max_decimals(2))
        .on_hover_text("Fraction of the window resolution the image is traced at (the adaptive mode lowers it while moving)");
    ui.add(egui::Slider::new(&mut st.max_spp, 1..=4096).logarithmic(true).text("Max samples / px"))
        .on_hover_text("The image stops refining here");
    ui.checkbox(&mut st.denoise, "Denoise");
    let is_pbr = st.preset == LivePreset::Pbr;
    if is_pbr {
        st.color_mode = ColorMode::PhysicalSensor;
        st.spectral = true;
    }
    ui.add_enabled_ui(!is_pbr, |ui| {
        ui.horizontal(|ui| {
            ui.label("Colors");
            egui::ComboBox::from_id_salt((salt, "color_mode"))
                .selected_text(color_mode_label(st.color_mode))
                .width(165.0)
                .show_ui(ui, |ui| {
                    for m in [
                        ColorMode::DataFaithful,
                        ColorMode::DataFlat,
                        ColorMode::Cinematic,
                        ColorMode::PhysicalSensor,
                    ] {
                        ui.selectable_value(&mut st.color_mode, m, color_mode_label(m));
                    }
                });
        });
        ui.checkbox(&mut st.spectral, "Spectral 380–780 nm")
            .on_hover_text("Enable 4-wavelength stratified hero spectral transport across 380–780 nm");
    });
    if st.color_mode == ColorMode::Cinematic && !is_pbr {
        ui.add(egui::Slider::new(&mut st.exposure_ev, -4.0..=4.0).text("Exposure (EV)").max_decimals(1));
    } else if st.color_mode == ColorMode::PhysicalSensor || is_pbr {
        phys_cam_controls(ui, &mut st.phys_cam, salt);
    } else {
        ui.label(RichText::new("Data modes keep the colors of the legend; cinematic colors are not calibrated to it.").small().weak());
    }
    ui.separator();
    ui.checkbox(&mut st.shadows, "Shadows");
    ui.checkbox(&mut st.ao, "Ambient occlusion");
    ui.checkbox(&mut st.reflections, "Reflections");
    ui.separator();
    let env_before = st.env.preset.clone();
    if !traced {
        ui.label(RichText::new("Environment (HDRI, sun, ground) applies to the Enhanced and Path traced presets.").small().weak());
    } else {
        egui::CollapsingHeader::new(RichText::new("Environment").strong()).id_salt((salt, "env")).default_open(false).show(ui, |ui| {
            env_controls(ui, &mut st.env, salt);
        });
    }
    if st.env.preset != env_before {
        let was_solar = is_solar_env(&env_before);
        let now_solar = is_solar_env(&st.env.preset);
        if !was_solar && now_solar && st.phys_cam.is_studio_indoor() {
            let keep_fl = st.phys_cam.focal_length_mm;
            st.phys_cam = omp::render::pt::PhysicalCameraSettings::solar_daylight();
            st.phys_cam.focal_length_mm = keep_fl;
        } else if was_solar && !now_solar && st.phys_cam.is_solar_daylight() {
            let keep_fl = st.phys_cam.focal_length_mm;
            st.phys_cam = omp::render::pt::PhysicalCameraSettings::studio_indoor();
            st.phys_cam.focal_length_mm = keep_fl;
        }
    }
}

/// Physical camera exposure controls (ISO 12232:2019 aperture / shutter / ISO stop pickers, vignetting, noise, HUD).
pub fn phys_cam_controls(
    ui: &mut egui::Ui,
    cam: &mut omp::render::pt::PhysicalCameraSettings,
    salt: &str,
) -> bool {
    let before = *cam;
    const F_STOPS: [f32; 9] = [1.4, 2.0, 2.8, 4.0, 5.6, 8.0, 11.0, 16.0, 22.0];
    const SHUTTERS: [(&str, f32); 9] = [
        ("1/4000 s", 1.0 / 4000.0),
        ("1/2000 s", 1.0 / 2000.0),
        ("1/1000 s", 1.0 / 1000.0),
        ("1/500 s", 1.0 / 500.0),
        ("1/250 s", 1.0 / 250.0),
        ("1/125 s", 1.0 / 125.0),
        ("1/60 s", 1.0 / 60.0),
        ("1/30 s", 1.0 / 30.0),
        ("1/15 s", 1.0 / 15.0),
    ];
    const ISOS: [f32; 7] = [100.0, 200.0, 400.0, 800.0, 1600.0, 3200.0, 6400.0];
    const FOCALS: [f32; 8] = [18.0, 24.0, 28.0, 35.0, 50.0, 85.0, 135.0, 200.0];
    ui.horizontal_wrapped(|ui| {
        egui::ComboBox::from_id_salt((salt, "fstop"))
            .selected_text(format!("f/{:.1}", cam.aperture_f_stop).trim_end_matches(".0").to_string())
            .width(64.0)
            .show_ui(ui, |ui| {
                for f in F_STOPS {
                    let lbl = if (f - f.round()).abs() < 0.05 { format!("f/{:.0}", f) } else { format!("f/{f:.1}") };
                    ui.selectable_value(&mut cam.aperture_f_stop, f, lbl);
                }
            });
        let cur_shutter = SHUTTERS
            .iter()
            .min_by(|a, b| (a.1 - cam.shutter_s).abs().total_cmp(&(b.1 - cam.shutter_s).abs()))
            .map_or("1/250 s", |(l, _)| *l);
        egui::ComboBox::from_id_salt((salt, "shutter"))
            .selected_text(cur_shutter)
            .width(78.0)
            .show_ui(ui, |ui| {
                for (lbl, t) in SHUTTERS {
                    ui.selectable_value(&mut cam.shutter_s, t, lbl);
                }
            });
        egui::ComboBox::from_id_salt((salt, "iso"))
            .selected_text(format!("ISO {:.0}", cam.iso))
            .width(76.0)
            .show_ui(ui, |ui| {
                for iso in ISOS {
                    ui.selectable_value(&mut cam.iso, iso, format!("ISO {iso:.0}"));
                }
            });
    });
    ui.horizontal(|ui| {
        ui.label("Focal length");
        egui::ComboBox::from_id_salt((salt, "focal_mm"))
            .selected_text(format!("{:.0} mm", cam.focal_length_mm))
            .width(68.0)
            .show_ui(ui, |ui| {
                for fl in FOCALS {
                    ui.selectable_value(&mut cam.focal_length_mm, fl, format!("{fl:.0} mm"));
                }
            });
        ui.add(
            egui::Slider::new(&mut cam.focal_length_mm, 12.0..=200.0)
                .suffix(" mm")
                .max_decimals(0)
                .show_value(false),
        )
        .on_hover_text("Lens focal length in mm (36 mm full-frame sensor)");
    });
    ui.horizontal(|ui| {
        ui.checkbox(&mut cam.sensor_noise, "Sensor noise");
        ui.checkbox(&mut cam.show_hud, "Exposure HUD");
        ui.separator();
        if ui
            .small_button("Studio")
            .on_hover_text("f/2 | 1/60 s | ISO 400 — calibrated for normalized studio / HDRI lighting")
            .clicked()
        {
            let keep_noise = cam.sensor_noise;
            let keep_hud = cam.show_hud;
            let keep_fl = cam.focal_length_mm;
            *cam = omp::render::pt::PhysicalCameraSettings::studio_indoor();
            cam.sensor_noise = keep_noise;
            cam.show_hud = keep_hud;
            cam.focal_length_mm = keep_fl;
        }
        if ui
            .small_button("Solar")
            .on_hover_text("f/8 | 1/250 s | ISO 100 — calibrated for 1361 W/m² direct sunlight / vacuum")
            .clicked()
        {
            let keep_noise = cam.sensor_noise;
            let keep_hud = cam.show_hud;
            let keep_fl = cam.focal_length_mm;
            *cam = omp::render::pt::PhysicalCameraSettings::solar_daylight();
            cam.sensor_noise = keep_noise;
            cam.show_hud = keep_hud;
            cam.focal_length_mm = keep_fl;
        }
    });
    *cam != before
}

fn env_label(p: &EnvPreset) -> String {
    match p {
        EnvPreset::Default => "Default".into(),
        EnvPreset::Studio => "Studio".into(),
        EnvPreset::SolarVacuum { .. } => "Solar vacuum".into(),
        EnvPreset::PhysicalSky { .. } => "Physical sky".into(),
        EnvPreset::Hdri(id) => match bundled_hdris().iter().find(|(i, _)| i == id) {
            Some((_, label)) => (*label).to_string(),
            None => {
                std::path::Path::new(id).file_name().map_or_else(|| id.clone(), |f| f.to_string_lossy().into_owned())
            }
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
        ui.label("Lighting");
        egui::ComboBox::from_id_salt((salt, "env_preset")).selected_text(env_label(&env.preset)).width(170.0).show_ui(
            ui,
            |ui| {
                ui.selectable_value(&mut env.preset, EnvPreset::Default, "Default");
                ui.selectable_value(&mut env.preset, EnvPreset::Studio, "Studio");
                let is_vac = matches!(env.preset, EnvPreset::SolarVacuum { .. });
                if ui.selectable_label(is_vac, "Solar vacuum (AM0)").clicked() {
                    env.preset = EnvPreset::SolarVacuum {
                        elevation_deg: 25.0,
                        azimuth_deg: 35.0,
                        irradiance_w_m2: 1361.0,
                        angular_diam_deg: 0.533,
                    };
                }
                let is_sky = matches!(env.preset, EnvPreset::PhysicalSky { .. });
                if ui.selectable_label(is_sky, "Physical sky (Rayleigh/Mie)").clicked() {
                    env.preset = EnvPreset::PhysicalSky {
                        elevation_deg: 35.0,
                        azimuth_deg: 35.0,
                        turbidity: 2.5,
                        ground_albedo: 0.25,
                    };
                }
                for (id, label) in bundled_hdris() {
                    let cur = matches!(&env.preset, EnvPreset::Hdri(c) if c == id);
                    if ui.selectable_label(cur, *label).clicked() {
                        env.preset = EnvPreset::Hdri((*id).to_string());
                    }
                }
                ui.separator();
                if ui.selectable_label(false, "HDRI file…").clicked()
                    && let Some(path) = rfd::FileDialog::new()
                        .set_title("HDRI environment")
                        .add_filter("HDR image", &["hdr", "exr"])
                        .pick_file()
                {
                    env.preset = EnvPreset::Hdri(path.to_string_lossy().into_owned());
                }
            },
        );
    });
    let hdri = matches!(env.preset, EnvPreset::Hdri(_) | EnvPreset::PhysicalSky { .. } | EnvPreset::SolarVacuum { .. });
    match &mut env.preset {
        EnvPreset::SolarVacuum { elevation_deg, azimuth_deg, irradiance_w_m2, angular_diam_deg } => {
            ui.add(egui::Slider::new(elevation_deg, -10.0..=89.0).text("Sun elevation").suffix("°").max_decimals(1));
            ui.add(egui::Slider::new(azimuth_deg, 0.0..=360.0).text("Sun azimuth").suffix("°").max_decimals(0));
            ui.add(egui::Slider::new(irradiance_w_m2, 0.0..=2500.0).text("Irradiance").suffix(" W/m²").max_decimals(0));
            ui.add(egui::Slider::new(angular_diam_deg, 0.1..=5.0).text("Sun diameter").suffix("°").max_decimals(3));
        }
        EnvPreset::PhysicalSky { elevation_deg, azimuth_deg, turbidity, ground_albedo } => {
            ui.add(egui::Slider::new(elevation_deg, 0.0..=89.0).text("Sun elevation").suffix("°").max_decimals(1));
            ui.add(egui::Slider::new(azimuth_deg, 0.0..=360.0).text("Sun azimuth").suffix("°").max_decimals(0));
            ui.add(egui::Slider::new(turbidity, 1.0..=10.0).text("Turbidity").max_decimals(1));
            ui.add(egui::Slider::new(ground_albedo, 0.0..=1.0).text("Ground albedo").max_decimals(2));
        }
        _ => {}
    }
    ui.add(egui::Slider::new(&mut env.intensity, 0.0..=10.0).text("Intensity").max_decimals(2));
    ui.add_enabled(
        hdri,
        egui::Slider::new(&mut env.rotation_deg, 0.0..=360.0).text("Rotation").suffix("°").max_decimals(0),
    )
    .on_disabled_hover_text("Rotation applies to HDRI environments");
    ui.checkbox(&mut env.sun, "Sun").on_hover_text("Add a directional sun light to the environment");
    ui.horizontal(|ui| {
        ui.label("Ground");
        egui::ComboBox::from_id_salt((salt, "env_ground")).selected_text(ground_label(env.ground)).show_ui(ui, |ui| {
            for g in [GroundMode::None, GroundMode::Plane, GroundMode::ShadowCatcher] {
                ui.selectable_value(&mut env.ground, g, ground_label(g));
            }
        });
    });
    *env != before
}

/// The controls drawn at the top right of a 3D viewport: selector and status line.
/// Compact render-controls overlay (preset selector + settings popover only, fixed width).
/// Performance/status details are rendered separately at the bottom-right via [`status_text`].
pub fn overlay(ui: &mut egui::Ui, st: &mut LiveSettings, _info: PanelInfo, salt: &str) -> bool {
    selector(ui, st, salt)
}

/// Optional rendering performance/status readout (or fallback error note) shown at the bottom-right
/// of a 3D viewport so it never resizes the render controls box.
pub fn status_text(st: &LiveSettings, info: PanelInfo, dark: bool) -> Option<(String, Color32)> {
    match (info.note, info.status) {
        (Some(n), _) => Some((format!("raster: {n}"), theme::warn(dark))),
        (None, Some(s)) if st.preset != LivePreset::Raster && s.preparing => {
            let weak = theme::ink_muted(dark);
            let msg = if s.note.is_empty() { "Preparing GPU renderer…".to_string() } else { s.note.clone() };
            Some((msg, weak))
        }
        (None, Some(s)) if st.preset != LivePreset::Raster => {
            let weak = theme::ink_muted(dark);
            Some((status_line(st.preset, s), weak))
        }
        _ => None,
    }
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
        VolumeUi {
            on: false,
            colormap: "auto".into(),
            auto_range: true,
            range: [0.0, 1.0],
            opacity: TransferFunction::default().opacity,
            scale: 1.0,
            liquid_absorption: 1.0,
            shadows: false,
            shape: None,
            edited: false,
        }
    }
}

const COLORMAPS: [(&str, &str); 6] = [
    ("auto", "Auto (viridis; diverging for signed)"),
    ("default", "Blue-red"),
    ("viridis", "Viridis"),
    ("turbo", "Turbo"),
    ("diverging", "Diverging"),
    ("phase", "Phase"),
];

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
        TransferFunction {
            colormap: self.colormap.clone(),
            range: (!self.auto_range && self.range[1] > self.range[0]).then_some(self.range),
            opacity: pts,
            ..TransferFunction::default_for(shape)
        }
    }

    /// The setting of the live renderer for `choice`.
    pub fn setting(&self, choice: VolumeChoice, shape: TfShape) -> VolumeSetting {
        let liq_abs = if self.liquid_absorption.is_finite() { self.liquid_absorption.max(0.0) } else { 1.0 };
        VolumeSetting {
            choice,
            opacity: self.scale,
            tf: Some(self.tf(shape)),
            liquid: None,
            liquid_absorption: liq_abs,
            shadows: self.shadows,
        }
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
        self.ui_with_liquid(ui, salt, shape, unit, shape == TfShape::Fraction)
    }

    /// As [`Self::ui`], with explicit control over whether the free-surface liquid absorption slider is shown
    /// (displayed even when scalar volume rendering is off).
    pub fn ui_with_liquid(
        &mut self,
        ui: &mut egui::Ui,
        salt: &str,
        shape: TfShape,
        unit: &str,
        show_liquid_abs: bool,
    ) -> bool {
        let before = self.clone();
        self.follow(shape);
        if show_liquid_abs {
            liquid_absorption_ui(ui, &mut self.liquid_absorption);
        }
        ui.checkbox(&mut self.on, "Volume rendering").on_hover_text("Draw the quantity as a translucent volume with the Enhanced and Path traced presets. The Raster preset shows the slices, isosurfaces and point clouds of this panel as before.");
        if !self.on {
            return *self != before;
        }
        ui.horizontal(|ui| {
            ui.label("Colormap");
            let cur = COLORMAPS.iter().find(|c| c.0 == self.colormap).map_or(self.colormap.as_str(), |c| c.1);
            egui::ComboBox::from_id_salt((salt, "vol_cmap")).selected_text(cur).width(190.0).show_ui(ui, |ui| {
                for (k, label) in COLORMAPS {
                    ui.selectable_value(&mut self.colormap, k.to_string(), label);
                }
            });
        });
        ui.checkbox(&mut self.auto_range, "Range: auto (percentile)").on_hover_text("From the data: magnitudes from 0 to the 99.5th percentile, signed quantities symmetric about zero, fractions 0 to 1");
        if !self.auto_range {
            let (mut lo, mut hi) = (self.range[0] as f64, self.range[1] as f64);
            if range_row(ui, &mut lo, &mut hi, &unit) {
                self.range = [lo as f32, hi as f32];
            }
        }
        ui.label(
            RichText::new("opacity over the range (drag the points; double-click adds, right-click removes)")
                .small()
                .weak(),
        );
        let cm = self.color_fn(shape);
        if curve_editor(ui, egui::Id::unique((salt, "vol_curve")), &mut self.opacity, &*cm) {
            self.edited = true;
        }
        ui.horizontal(|ui| {
            if ui.small_button("Reset curve").clicked() {
                self.opacity = TransferFunction::default_for(shape).opacity;
                self.edited = false;
            }
        });
        ui.add(egui::Slider::new(&mut self.scale, 0.1..=10.0).logarithmic(true).text("Opacity scale"))
            .on_hover_text("Factor on the density of the volume");
        ui.checkbox(&mut self.shadows, "Volume casts shadows");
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
                .text("Liquid absorption"),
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
    let w = ui.available_width().clamp(180.0, 290.0);
    let y_axis_w = 24.0;
    let x_tick_h = 14.0;
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 120.0), Sense::click());
    let plot = Rect::from_min_max(
        Pos2::new(rect.min.x + y_axis_w, rect.min.y + 4.0),
        Pos2::new(rect.max.x - 4.0, rect.max.y - 12.0 - x_tick_h),
    );
    let strip =
        Rect::from_min_max(Pos2::new(plot.left(), plot.bottom() + 3.0), Pos2::new(plot.right(), plot.bottom() + 11.0));
    let painter = ui.painter_at(rect.expand(4.0));
    let vis = ui.visuals();
    let dark = vis.dark_mode;
    let tick_font = FontId::proportional(theme::FONT_MIN);
    let tick_col = vis.weak_text_color();

    painter.rect_filled(plot, 2.0, vis.extreme_bg_color);
    painter.rect_stroke(plot, 2.0, vis.widgets.noninteractive.bg_stroke, egui::StrokeKind::Inside);
    for k in 1..4 {
        let y = plot.bottom() - plot.height() * k as f32 / 4.0;
        painter.line_segment(
            [Pos2::new(plot.left(), y), Pos2::new(plot.right(), y)],
            Stroke::new(1.0, vis.widgets.noninteractive.bg_stroke.color.gamma_multiply(0.4)),
        );
    }
    // Y-axis opacity ticks (0, 0.5, 1)
    for (frac, lbl) in [(0.0, "0"), (0.5, "0.5"), (1.0, "1")] {
        let y = plot.bottom() - plot.height() * frac;
        painter.text(Pos2::new(plot.left() - 3.0, y), Align2::RIGHT_CENTER, lbl, tick_font.clone(), tick_col);
    }
    let n_seg = 48;
    for i in 0..n_seg {
        let (a, b) = (i as f32 / n_seg as f32, (i + 1) as f32 / n_seg as f32);
        painter.rect_filled(
            Rect::from_min_max(
                Pos2::new(strip.left() + a * strip.width(), strip.top()),
                Pos2::new(strip.left() + b * strip.width() + 0.5, strip.bottom()),
            ),
            0.0,
            cm((a + b) * 0.5),
        );
    }
    // X-axis normalized value ticks (0, 0.5, 1)
    painter.text(Pos2::new(strip.left(), strip.bottom() + 2.0), Align2::LEFT_TOP, "0", tick_font.clone(), tick_col);
    painter.text(
        Pos2::new(strip.center().x, strip.bottom() + 2.0),
        Align2::CENTER_TOP,
        "0.5",
        tick_font.clone(),
        tick_col,
    );
    painter.text(Pos2::new(strip.right(), strip.bottom() + 2.0), Align2::RIGHT_TOP, "1", tick_font, tick_col);

    let to_screen = |p: [f32; 2]| {
        Pos2::new(
            plot.left() + p[0].clamp(0.0, 1.0) * plot.width(),
            plot.bottom() - (p[1] / TOP).clamp(0.0, 1.0) * plot.height(),
        )
    };
    let mut changed = false;
    if pts.len() < 2 {
        *pts = TransferFunction::default().opacity;
        changed = true;
    }
    let line: Vec<Pos2> = std::iter::once(Pos2::new(plot.left(), to_screen(pts[0]).y))
        .chain(pts.iter().map(|p| to_screen(*p)))
        .chain(std::iter::once(Pos2::new(plot.right(), to_screen(pts[pts.len() - 1]).y)))
        .collect();
    let accent = theme::accent(dark);
    // the area under the curve as one convex trapezoid per segment
    for w in line.windows(2) {
        painter.add(egui::Shape::convex_polygon(
            vec![w[0], w[1], Pos2::new(w[1].x, plot.bottom()), Pos2::new(w[0].x, plot.bottom())],
            accent.gamma_multiply(0.18),
            Stroke::NONE,
        ));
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
        // Only right-click removes interior points (matches hint; double-click adds on empty plot)
        if r.secondary_clicked() && i != 0 && i != n - 1 {
            remove = Some(i);
        }
        let hot = r.hovered() || r.dragged();
        painter.circle_filled(c, if hot { 5.5 } else { 4.0 }, accent);
        painter.circle_stroke(c, if hot { 5.5 } else { 4.0 }, Stroke::new(1.0, vis.strong_text_color()));
        if hot {
            r.on_hover_text(format!("u {:.2}, opacity {:.2} (right-click to remove)", pts[i][0], pts[i][1]));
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

/// Scene media without a volume (the carrier of liquid surfaces), applying `liquid_absorption` scale.
pub fn empty_media(liquid_absorption: f32) -> SceneMedia {
    let scale = if liquid_absorption.is_finite() { liquid_absorption.max(0.0) } else { 1.0 };
    SceneMedia {
        liquid_ior: omp::render::volume::WATER_IOR,
        liquid_absorption: omp::render::volume::WATER_ABSORPTION.map(|a| a * scale),
        liquid_absorption_scale: scale,
        ..Default::default()
    }
}
