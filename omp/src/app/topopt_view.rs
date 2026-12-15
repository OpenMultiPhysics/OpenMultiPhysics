//! Interactive Topology & Pareto Morph Inspector (`TopOptInspectorView`).
//!
//! Designed to embed cleanly as a tab or panel inside [`super::opt_view::DesignSpaceView`] and
//! [`super::results::ResultsView`] whenever an [`omp::topopt::TopOptStudyResult`] is present.
//!
//! # Layout
//! * **Top KPI & Telemetry Strip:** problem summary, evaluation & Pareto counts, lights-out
//!   rebuild reliability badge, generic baseline-vs-best objective deltas, optional Tier-3 UQ
//!   reliability badge, and stage cascade funnel summary.
//! * **Left Pane (~52% width):** live 2D topology morph viewport rendering the selected
//!   candidate's [`TopologySnapshot`] scalar heatmap (`primary_field` or any key in
//!   `overlay_fields`) with a vertical color-bar legend, region-colored [`ContourPoly`] overlays,
//!   physical coordinate hover probe, scale bar, and morph timeline scrubber with Play/Pause
//!   playback.
//! * **Right Pane (~48% width):** synchronized multi-objective decision dashboard combining an
//!   interactive Pareto scatter plot (click any candidate to update the morph viewport), a
//!   convergence history plot with dashed baseline reference line, active/binding constraint
//!   margin bars sorted most-binding first, and an export / high-fidelity verification action bar.

use std::collections::BTreeMap;
use std::sync::Arc;

use super::icons;
use super::numfield;
use super::theme;
use super::viewkit::{self, ColorScaleCfg, fmt2, fmt_length, fmt_time, fmt_unit, nice_length};
use eframe::egui::{
    self, Align2, Color32, ColorImage, CornerRadius, FontId, Pos2, Rect, RichText, Shape, Stroke,
    StrokeKind, TextureHandle, TextureOptions, Vec2, epaint::PathShape,
};
use egui_plot::{Line, LineStyle, MarkerShape, PlotPoint, PlotPoints, Points};
use omp::geom::export_implicit::{SdfGrid3D, extract_surface_3d_from_grid};
use omp::topopt::{
    ConstraintMargin, ContourPoly, SurfaceMeshPreview, ToleranceUqReport, TopOptAnnotation2D,
    TopOptAnnotation3D, TopOptCandidate, TopOptStudyResult, TopologySnapshot, VolumeField3D,
    build_surface_mesh_preview_multi,
};
use wbm::render::Colormap;

/// User actions emitted from the Topology & Pareto Morph Inspector action bar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TopOptViewAction {
    /// Export the selected candidate's B-Rep geometry to STEP.
    ExportStep(usize),
    /// Export the selected candidate's 2D contour geometry to DXF.
    ExportDxf(usize),
    /// Export the selected candidate's 3D/extruded surface mesh to binary STL.
    ExportStl(usize),
    /// Export the selected candidate's 3D/extruded surface mesh to OPC-ZIP 3MF.
    Export3mf(usize),
    /// Export the selected candidate's 3D/extruded surface mesh to binary glTF (GLB).
    ExportGlb(usize),
    /// Export the selected candidate's multiphysics field snapshot to VTU.
    ExportVtu(usize),
    /// Promote the selected candidate into a CAD assembly asset in the active project.
    PromoteToCad(usize),
    /// Run quantitative geometry, DFM, and high-fidelity verification for the selected candidate.
    RunHighFidelity(usize),
}

/// Color ramp selection for 2D scalar field heatmaps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum ColorRamp {
    /// Automatically selects Coolwarm for signed / temperature / margin fields, Plasma for
    /// magnitude fields (stress, flux density, velocity), and Viridis otherwise.
    #[default]
    Auto,
    Viridis,
    Plasma,
    Coolwarm,
}

#[allow(dead_code)]
impl ColorRamp {
    const ALL: [ColorRamp; 4] = [
        ColorRamp::Auto,
        ColorRamp::Viridis,
        ColorRamp::Plasma,
        ColorRamp::Coolwarm,
    ];

    fn label(self) -> &'static str {
        match self {
            ColorRamp::Auto => "Auto",
            ColorRamp::Viridis => "Viridis",
            ColorRamp::Plasma => "Plasma",
            ColorRamp::Coolwarm => "Coolwarm",
        }
    }

    fn resolve(self, field_key: &str) -> ResolvedRamp {
        match self {
            ColorRamp::Viridis => ResolvedRamp::Viridis,
            ColorRamp::Plasma => ResolvedRamp::Plasma,
            ColorRamp::Coolwarm => ResolvedRamp::Coolwarm,
            ColorRamp::Auto => auto_ramp_for_field(field_key),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ResolvedRamp {
    Viridis,
    Plasma,
    Coolwarm,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct TexCacheKey {
    study_ptr: usize,
    cand_idx: usize,
    cand_id: usize,
    overlay_key: String,
    cmap: Colormap,
    log_scale: bool,
    smooth_texture: bool,
    lo_bits: u64,
    hi_bits: u64,
    nx: usize,
    ny: usize,
    len: usize,
    first_bits: u64,
    last_bits: u64,
}

impl TexCacheKey {
    #[allow(clippy::too_many_arguments)]
    fn matches(
        &self,
        study_ptr: usize,
        cand_idx: usize,
        cand_id: usize,
        overlay_key: &str,
        cmap: Colormap,
        log_scale: bool,
        smooth_texture: bool,
        lo_bits: u64,
        hi_bits: u64,
        nx: usize,
        ny: usize,
        len: usize,
        first_bits: u64,
        last_bits: u64,
    ) -> bool {
        self.study_ptr == study_ptr
            && self.cand_idx == cand_idx
            && self.cand_id == cand_id
            && self.cmap == cmap
            && self.log_scale == log_scale
            && self.smooth_texture == smooth_texture
            && self.lo_bits == lo_bits
            && self.hi_bits == hi_bits
            && self.nx == nx
            && self.ny == ny
            && self.len == len
            && self.first_bits == first_bits
            && self.last_bits == last_bits
            && self.overlay_key == overlay_key
    }
}

struct SnapshotTexCache {
    key: TexCacheKey,
    tex: TextureHandle,
    lo: f64,
    hi: f64,
}

/// Clip-plane axis selector for the 3D topology inspector viewport.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum ClipAxis3D {
    X,
    Y,
    #[default]
    Z,
}

impl ClipAxis3D {
    #[inline]
    pub fn index(self) -> usize {
        match self {
            ClipAxis3D::X => 0,
            ClipAxis3D::Y => 1,
            ClipAxis3D::Z => 2,
        }
    }

    #[inline]
    pub fn label(self) -> &'static str {
        match self {
            ClipAxis3D::X => "X",
            ClipAxis3D::Y => "Y",
            ClipAxis3D::Z => "Z",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MeshBoundsKey {
    study_ptr: usize,
    cand_idx: usize,
    cand_id: usize,
    n_verts: usize,
    n_tris: usize,
    n_vnormals: usize,
    n_vscalars: usize,
    scalar_field_hash: u64,
    first_bits: [u32; 3],
    last_bits: [u32; 3],
}

#[derive(Clone, Debug)]
struct MeshBoundsCache {
    key: MeshBoundsKey,
    center: [f32; 3],
    radius: f32,
    bbox_min: [f32; 3],
    bbox_max: [f32; 3],
    scalar_min: f32,
    scalar_max: f32,
    /// Precomputed unit face normals aligned 1:1 with `mesh.tris`; `[0.0; 3]` marks invalid or degenerate triangles.
    face_normals: Vec<[f32; 3]>,
    /// Deduplicated undirected mesh edges `[min_idx, max_idx]` across valid triangles.
    unique_edges: Vec<[u32; 2]>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MeshRenderKey {
    bounds_key: MeshBoundsKey,
    color: [u8; 4],
    yaw_bits: u32,
    pitch_bits: u32,
    zoom_bits: u32,
    rect_bits: [u32; 4],
    dark: bool,
    show_scalars: bool,
    clip_axis: ClipAxis3D,
    clip_flip: bool,
    clip_z_bits: u32,
}

struct MeshRenderCache {
    key: MeshRenderKey,
    mesh: Arc<egui::Mesh>,
    visible_tris: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct IsoMeshKey3D {
    study_ptr: usize,
    cand_idx: usize,
    cand_id: usize,
    iso_bits: u32,
    nx: usize,
    ny: usize,
    nz: usize,
    first_bits: u32,
    last_bits: u32,
}

struct IsoMeshCache3D {
    key: IsoMeshKey3D,
    preview: SurfaceMeshPreview,
}

const DEFAULT_YAW: f32 = 0.65;
const DEFAULT_PITCH: f32 = 0.42;
const DEFAULT_ZOOM: f32 = 1.0;

/// Interactive Topology & Pareto Morph Inspector.
pub struct TopOptInspectorView {
    /// Currently selected candidate index into `study.candidates`.
    pub selected_idx: Option<usize>,
    /// True while morph timeline playback is advancing.
    pub playing: bool,
    /// Morph animation playback rate in frames (candidates) per second.
    pub play_fps: f32,
    /// Last egui input time `[s]` at which playback stepped to the next candidate.
    pub last_step_t: f64,
    /// `"Primary"` or any key from `snapshot.overlay_fields`.
    pub overlay_mode: String,
    /// Draw extracted 2D region contours over the scalar field.
    pub show_contours: bool,
    /// Show infeasible candidates in the Pareto scatter plot.
    pub show_infeasible: bool,
    /// Restrict timeline scrubbing / playback to Pareto-optimal candidates only.
    pub show_only_pareto: bool,
    /// Objective index plotted on the Pareto scatter X axis.
    pub x_obj: usize,
    /// Objective index plotted on the Pareto scatter Y axis.
    pub y_obj: usize,
    /// Display interactive 3D surface mesh when `snapshot.mesh_3d` is available.
    pub view_3d: bool,
    /// 3D orbit camera azimuth angle [rad].
    pub yaw: f32,
    /// 3D orbit camera elevation angle [rad].
    pub pitch: f32,
    /// 3D orbit camera zoom factor.
    pub zoom: f32,
    /// Overlay subtle triangle wireframe strokes in 3D view.
    pub show_wireframe: bool,
    /// Color 3D mesh faces by active 3D scalar field (`vertex_fields` or `vertex_scalars`) through Turbo colormap.
    pub show_3d_scalars: bool,
    /// Active key selected in `mesh.vertex_fields` (`""` = auto-select primary field).
    pub active_3d_field: String,
    /// Interactive section clipping axis (`X`, `Y`, or `Z`).
    pub clip_axis: ClipAxis3D,
    /// Reverse clip-plane keep side (`false` = keep `<= thresh`, `true` = keep `>= thresh`).
    pub clip_flip: bool,
    /// Interactive section clipping fraction in `0.05..=1.0` (`1.0` = unclipped).
    pub clip_z_frac: f32,
    /// Live 3D iso-threshold in `[0.1, 0.9]` when `snapshot.volume_field_3d` is available.
    pub iso_threshold_3d: f32,
    /// Overlay engineering 2D/3D annotations (fixtures, forces, pin holes, keep zones, cylinder axes).
    pub show_annotations: bool,
    /// Bilinear texture filtering in 2D slice view (`false` = crisp nearest-neighbor cells).
    pub smooth_texture: bool,
    /// Wrap playback to the first candidate after reaching the end.
    looping: bool,
    /// Unified colormap / range / log-scale configuration for the 2D scalar field viewport.
    color_scale: ColorScaleCfg,
    /// 2D slice pan offset in screen pixels relative to fitted center.
    slice_pan: Vec2,
    /// 2D slice zoom multiplier (1.0 = fit to viewport).
    slice_zoom: f32,
    /// One-shot plot bounds reset triggered by `reset_views` or local reset buttons.
    reset_plots: bool,
    reset_pareto: bool,
    reset_conv: bool,
    /// Pointer of the last rendered study for automatic state synchronization on case/study switch.
    last_study_ptr: usize,
    /// Cached GPU texture for the currently displayed snapshot field.
    tex_cache: Option<SnapshotTexCache>,
    /// Cached bounding sphere, unit face normals, and deduplicated edges for the active candidate's 3D preview mesh.
    mesh_bounds_cache: Option<MeshBoundsCache>,
    /// Cached projected/sorted/shaded triangle mesh for zero-work idle frames.
    mesh_render_cache: Option<MeshRenderCache>,
    /// Cached live re-extracted 3D isosurface when `iso_threshold_3d` is scrubbed on `volume_field_3d`.
    iso_mesh_cache: Option<IsoMeshCache3D>,
    /// Reusable vertex projection scratch buffer `[screen_x, screen_y, z_cam]` (kept synced with `mesh_render_cache`).
    proj_verts: Vec<[f32; 3]>,
    /// Reusable depth-sorted triangle buffer `(z_cam, tri_idx, per_vertex_colors)`.
    tri_order: Vec<(f32, usize, [Color32; 3])>,
    /// Reusable O(1) Pareto membership lookup mask indexed by candidate index.
    pareto_mask: Vec<bool>,
    /// Reusable plotted candidate coordinates for allocation-free Pareto hover picking.
    pareto_plotted: Vec<(usize, [f64; 2])>,
}

impl Default for TopOptInspectorView {
    fn default() -> Self {
        Self {
            selected_idx: None,
            playing: false,
            play_fps: 4.0,
            last_step_t: 0.0,
            overlay_mode: "Primary".to_string(),
            show_contours: true,
            show_infeasible: true,
            show_only_pareto: false,
            x_obj: 0,
            y_obj: 1,
            view_3d: false,
            yaw: DEFAULT_YAW,
            pitch: DEFAULT_PITCH,
            zoom: DEFAULT_ZOOM,
            show_wireframe: false,
            show_3d_scalars: true,
            active_3d_field: String::new(),
            clip_axis: ClipAxis3D::Z,
            clip_flip: false,
            clip_z_frac: 1.0,
            iso_threshold_3d: 0.5,
            show_annotations: true,
            smooth_texture: true,
            looping: true,
            color_scale: ColorScaleCfg {
                cmap: Colormap::Viridis,
                auto_cmap: true,
                ..Default::default()
            },
            slice_pan: Vec2::ZERO,
            slice_zoom: 1.0,
            reset_plots: false,
            reset_pareto: false,
            reset_conv: false,
            last_study_ptr: 0,
            tex_cache: None,
            mesh_bounds_cache: None,
            mesh_render_cache: None,
            iso_mesh_cache: None,
            proj_verts: Vec::new(),
            tri_order: Vec::new(),
            pareto_mask: Vec::new(),
            pareto_plotted: Vec::new(),
        }
    }
}

impl TopOptInspectorView {
    /// Resets the bounds of the Pareto and convergence plots (and the 3D/2D camera) back to defaults.
    pub fn reset_views(&mut self) {
        self.reset_plots = true;
        self.reset_pareto = true;
        self.reset_conv = true;
        self.yaw = DEFAULT_YAW;
        self.pitch = DEFAULT_PITCH;
        self.zoom = DEFAULT_ZOOM;
        self.clip_axis = ClipAxis3D::Z;
        self.clip_flip = false;
        self.clip_z_frac = 1.0;
        self.iso_threshold_3d = 0.5;
        self.slice_pan = Vec2::ZERO;
        self.slice_zoom = 1.0;
    }

    /// Synchronizes selection, 2D/3D view mode, and axis state when a new [`TopOptStudyResult`] is loaded.
    pub fn sync_study(&mut self, study: Option<&TopOptStudyResult>) {
        self.playing = false;
        self.last_step_t = 0.0;
        self.tex_cache = None;
        self.mesh_bounds_cache = None;
        self.mesh_render_cache = None;
        self.iso_mesh_cache = None;
        self.proj_verts.clear();
        self.tri_order.clear();
        self.pareto_mask.clear();
        self.pareto_plotted.clear();
        self.overlay_mode = "Primary".to_string();
        self.active_3d_field.clear();
        self.yaw = DEFAULT_YAW;
        self.pitch = DEFAULT_PITCH;
        self.zoom = DEFAULT_ZOOM;
        self.clip_axis = ClipAxis3D::Z;
        self.clip_flip = false;
        self.clip_z_frac = 1.0;
        self.iso_threshold_3d = 0.5;
        self.show_3d_scalars = true;
        self.slice_pan = Vec2::ZERO;
        self.slice_zoom = 1.0;
        let Some(study) = study else {
            self.selected_idx = None;
            self.view_3d = false;
            self.last_study_ptr = 0;
            return;
        };
        self.last_study_ptr = study as *const TopOptStudyResult as usize;
        self.selected_idx = default_candidate_index(study);
        self.view_3d = study_prefers_3d(study, self.selected_idx);
        self.x_obj = 0;
        self.y_obj = if study.objective_specs.len() >= 2 { 1 } else { 0 };
        self.reset_plots = true;
    }

    /// Stops morph timeline playback (e.g. when leaving the Results view).
    pub fn pause(&mut self) {
        self.playing = false;
    }

    /// Renders the interactive Topology & Pareto Morph Inspector.
    pub fn show(
        &mut self,
        ui: &mut egui::Ui,
        study: &TopOptStudyResult,
    ) -> Option<TopOptViewAction> {
        let study_ptr = study as *const TopOptStudyResult as usize;
        if self.last_study_ptr != study_ptr {
            self.sync_study(Some(study));
        }
        if study.candidates.is_empty() {
            viewkit::empty_state(
                ui,
                icons::ui::CHART,
                "No Topology Optimization Candidates",
                "Run a Topology Optimization study to inspect morph evolution, Pareto trade-offs, and constraint margins.",
            );
            return None;
        }

        // Clamp / initialize selected candidate index safely.
        let n_cands = study.candidates.len();
        let sel_idx = match self.selected_idx {
            Some(i) if i < n_cands => i,
            _ => default_candidate_index(study).unwrap_or(n_cands - 1),
        };
        self.selected_idx = Some(sel_idx);

        let n_obj = study.objective_specs.len();
        if n_obj == 0 {
            self.x_obj = 0;
            self.y_obj = 0;
        } else if n_obj == 1 {
            self.x_obj = 0;
            // Index 1 serves as a synthetic "Max violation" axis for single-objective studies.
            self.y_obj = self.y_obj.min(1);
        } else {
            self.x_obj = self.x_obj.min(n_obj - 1);
            self.y_obj = self.y_obj.min(n_obj - 1);
        }

        // Handle Spacebar toggle, Left/Right candidate stepping, and playback stepping before painting.
        let seq = self.timeline_sequence(study);
        if seq.len() < 2 {
            self.playing = false;
        }
        if viewkit::playback_space_pressed(ui) && seq.len() >= 2 {
            self.playing = !self.playing;
            self.last_step_t = ui.input(|i| i.time);
        }
        if seq.len() >= 2
            && !ui.ctx().egui_wants_keyboard_input()
            && !egui::Popup::is_any_open(ui.ctx())
        {
            let (step_prev, step_next) = ui.ctx().input_mut(|i| {
                (
                    i.consume_key(egui::Modifiers::NONE, egui::Key::ArrowLeft),
                    i.consume_key(egui::Modifiers::NONE, egui::Key::ArrowRight),
                )
            });
            if step_prev || step_next {
                self.playing = false;
                let cur_pos = seq.iter().position(|&idx| idx == sel_idx).unwrap_or(0);
                let next_pos = if step_prev {
                    cur_pos.saturating_sub(1)
                } else {
                    (cur_pos + 1).min(seq.len() - 1)
                };
                self.selected_idx = Some(seq[next_pos]);
            }
        }
        if self.playing && seq.len() >= 2 {
            let now = ui.input(|i| i.time);
            let fps = self.play_fps.clamp(0.5, 30.0) as f64;
            let dt = 1.0 / fps;
            if self.last_step_t <= 0.0 || now < self.last_step_t {
                self.last_step_t = now;
            } else if now - self.last_step_t >= dt {
                let cur_pos = seq
                    .iter()
                    .position(|&idx| idx == sel_idx)
                    .unwrap_or(0);
                let next_pos = if cur_pos + 1 < seq.len() {
                    cur_pos + 1
                } else if self.looping {
                    0
                } else {
                    self.playing = false;
                    cur_pos
                };
                self.selected_idx = Some(seq[next_pos]);
                self.last_step_t = now;
            }
            if self.playing {
                let rem = (dt - (now - self.last_step_t)).clamp(0.016, 0.25);
                ui.ctx()
                    .request_repaint_after(std::time::Duration::from_secs_f64(rem));
            }
        }

        let active_idx = self.selected_idx.unwrap_or(0).min(n_cands - 1);

        // 1. Top KPI & Telemetry Strip.
        self.show_kpi_strip(ui, study);
        ui.add_space(6.0);

        // 2. Responsive 2-Pane Split (~52% Left Viewport | ~48% Right Dashboard), both scrollable.
        let mut action: Option<TopOptViewAction> = None;
        let avail = ui.available_size();
        let gap = 10.0_f32;
        if avail.x >= 680.0 {
            let left_w = ((avail.x - gap) * 0.52).max(280.0);
            let right_w = (avail.x - gap - left_w).max(260.0);
            let pane_h = avail.y.max(300.0);
            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = gap;
                ui.allocate_ui_with_layout(
                    Vec2::new(left_w, pane_h),
                    egui::Layout::top_down(egui::Align::Min),
                    |ui| {
                        egui::ScrollArea::vertical()
                            .id_salt("topopt_left_pane_scroll")
                            .auto_shrink([false, false])
                            .show(ui, |ui| {
                                self.show_left_morph_pane(ui, study, active_idx, &seq);
                            });
                    },
                );
                ui.allocate_ui_with_layout(
                    Vec2::new(right_w, pane_h),
                    egui::Layout::top_down(egui::Align::Min),
                    |ui| {
                        egui::ScrollArea::vertical()
                            .id_salt("topopt_right_pane_scroll")
                            .auto_shrink([false, false])
                            .show(ui, |ui| {
                                action = self.show_right_dashboard_pane(ui, study, active_idx);
                            });
                    },
                );
            });
        } else {
            // Narrow-window fallback: stack vertically inside a scroll area.
            egui::ScrollArea::vertical()
                .id_salt("topopt_narrow_scroll")
                .show(ui, |ui| {
                    self.show_left_morph_pane(ui, study, active_idx, &seq);
                    ui.add_space(8.0);
                    ui.separator();
                    ui.add_space(6.0);
                    action = self.show_right_dashboard_pane(ui, study, active_idx);
                });
        }

        self.reset_plots = false;
        self.reset_pareto = false;
        self.reset_conv = false;
        action
    }

    fn timeline_sequence(&self, study: &TopOptStudyResult) -> Vec<usize> {
        if self.show_only_pareto && !study.pareto_indices.is_empty() {
            study
                .pareto_indices
                .iter()
                .copied()
                .filter(|&i| i < study.candidates.len())
                .collect()
        } else {
            (0..study.candidates.len()).collect()
        }
    }

    // =========================================================================
    // Top KPI & Telemetry Strip
    // =========================================================================

    fn show_kpi_strip(&self, ui: &mut egui::Ui, study: &TopOptStudyResult) {
        let dark = ui.visuals().dark_mode;
        let fill = theme::card_fill(dark, false);
        let stroke = theme::card_stroke(dark);

        let n_total = study.total_evals.max(study.candidates.len());
        let n_feas = study.candidates.iter().filter(|c| c.feasible).count();
        let n_pareto = study.pareto_indices.len();
        let rebuild_pct = if n_total > 0 {
            100.0 * (study.rebuild_success_count.min(n_total) as f64) / (n_total as f64)
        } else {
            0.0
        };
        let rebuild_col = if rebuild_pct >= 99.95 {
            theme::success(dark)
        } else if rebuild_pct >= 95.0 {
            theme::warn(dark)
        } else {
            theme::error(dark)
        };

        egui::Frame::NONE
            .fill(fill)
            .stroke(Stroke::new(1.0, stroke))
            .corner_radius(CornerRadius::same(6))
            .inner_margin(egui::Margin::symmetric(10, 7))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    let title = if study.problem_name.trim().is_empty() {
                        "Topology Optimization Study"
                    } else {
                        study.problem_name.as_str()
                    };
                    ui.label(RichText::new(title).strong());
                    ui.separator();

                    // Evaluations, feasible count, Pareto count.
                    let wall_suffix = if study.total_elapsed_ms > 0.0 {
                        format!(" ({})", fmt_time(study.total_elapsed_ms * 1e-3))
                    } else {
                        String::new()
                    };
                    kpi_pill(
                        ui,
                        dark,
                        &format!("Evals: {n_total}{wall_suffix}"),
                        None,
                        "Total cascade evaluations completed and elapsed wall-clock time",
                    );
                    kpi_pill(
                        ui,
                        dark,
                        &format!("Feasible: {n_feas} / {}", study.candidates.len()),
                        Some(if n_feas > 0 {
                            theme::success(dark)
                        } else {
                            theme::warn(dark)
                        }),
                        "Candidates satisfying all physics and manufacturing constraints",
                    );
                    kpi_pill(
                        ui,
                        dark,
                        &format!("Pareto: {n_pareto}"),
                        Some(theme::order_line(dark)),
                        "Non-dominated feasible designs on the Pareto frontier",
                    );

                    // Lights-Out Rebuild Reliability badge.
                    let rebuild_txt = format!(
                        "Exact builds: {} / {} ({}%)",
                        study.rebuild_success_count,
                        n_total,
                        fmt2(rebuild_pct)
                    );
                    kpi_pill(
                        ui,
                        dark,
                        &rebuild_txt,
                        Some(rebuild_col),
                        "Lights-out geometry rebuild reliability across evaluated designs (Stage 0 exact_build)",
                    );

                    // Baseline-vs-Best objective delta pills (one pill per objective so horizontal_wrapped wraps cleanly).
                    if let (Some(base), Some(best)) = (
                        study.baseline_candidate.as_ref(),
                        study
                            .best_feasible_index
                            .and_then(|i| study.candidates.get(i)),
                    ) {
                        for d in format_study_deltas(study, base, best) {
                            let col = match d.improved {
                                Some(true) => theme::success(dark),
                                Some(false) => theme::warn(dark),
                                None => theme::info(dark),
                            };
                            kpi_pill(
                                ui,
                                dark,
                                &d.text,
                                Some(col),
                                "Baseline vs best feasible design delta",
                            );
                        }
                    }

                    // Optional Tier-3 Manufacturing Tolerance UQ badge.
                    if let Some(uq) = &study.uq_report {
                        let uq_col = if uq.feasible_rate >= 0.95 {
                            theme::success(dark)
                        } else if uq.feasible_rate >= 0.80 {
                            theme::warn(dark)
                        } else {
                            theme::error(dark)
                        };
                        let uq_txt = format!(
                            "UQ P_feas = {}%, β = {}",
                            fmt2(uq.feasible_rate * 100.0),
                            fmt2(uq.reliability_beta)
                        );
                        let tip = format_uq_tooltip(study, uq);
                        kpi_pill(ui, dark, &uq_txt, Some(uq_col), &tip);
                    }
                });

                // Stage cascade funnel summary strip.
                if !study.stage_eval_counts.is_empty() {
                    ui.add_space(4.0);
                    let funnel = format_stage_cascade_funnel(
                        &study.stage_eval_counts,
                        &study.stage_pass_counts,
                    );
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new("Cascade funnel:").small().strong().weak());
                        ui.label(RichText::new(funnel).small().weak());
                    });
                }
            });
    }

    // =========================================================================
    // Left Pane (~52%): Live 2D Topology Morph Viewport + Timeline Scrubber
    // =========================================================================

    fn show_left_morph_pane(
        &mut self,
        ui: &mut egui::Ui,
        study: &TopOptStudyResult,
        active_idx: usize,
        seq: &[usize],
    ) {
        let dark = ui.visuals().dark_mode;
        let cand = &study.candidates[active_idx];
        let is_pareto = study.pareto_indices.contains(&active_idx);
        let has_vol_3d = cand
            .snapshot
            .as_ref()
            .and_then(|s| s.volume_field_3d.as_ref())
            .is_some_and(volume_field_is_valid);
        let has_stored_mesh_3d = cand
            .snapshot
            .as_ref()
            .and_then(|s| s.mesh_3d.as_ref())
            .is_some_and(|m| !m.verts.is_empty() && !m.tris.is_empty());
        let has_mesh_3d = has_stored_mesh_3d || has_vol_3d;
        let use_live_iso = has_vol_3d
            && (!has_stored_mesh_3d || (self.iso_threshold_3d - 0.5).abs() > 1e-3);

        // Refresh cached live 3D iso-surface preview when needed before inspecting scalar fields.
        if use_live_iso
            && let Some(snap) = cand.snapshot.as_ref()
            && let Some(vf) = snap.volume_field_3d.as_ref()
        {
            self.ensure_iso_mesh_3d(study, active_idx, cand.id, vf, snap.mesh_3d.as_ref());
        }

        let active_mesh_fields: Vec<String> = {
            let mesh_ref = if use_live_iso {
                self.iso_mesh_cache.as_ref().map(|c| &c.preview)
            } else {
                cand.snapshot.as_ref().and_then(|s| s.mesh_3d.as_ref())
            };
            mesh_ref
                .map(|m| {
                    m.vertex_fields
                        .iter()
                        .filter(|(_, (vals, _))| vals.len() == m.verts.len() && !vals.is_empty())
                        .map(|(k, _)| k.clone())
                        .collect()
                })
                .unwrap_or_default()
        };
        let has_3d_scalars = {
            let mesh_ref = if use_live_iso {
                self.iso_mesh_cache.as_ref().map(|c| &c.preview)
            } else {
                cand.snapshot.as_ref().and_then(|s| s.mesh_3d.as_ref())
            };
            mesh_ref.is_some_and(|m| resolve_active_3d_scalars(m, &self.active_3d_field).is_some())
        };
        let has_annotations = cand
            .snapshot
            .as_ref()
            .is_some_and(|s| !s.annotations_2d.is_empty());
        let has_annotations_3d = cand
            .snapshot
            .as_ref()
            .is_some_and(|s| !s.annotations_3d.is_empty());
        let active_3d = has_mesh_3d && self.view_3d;

        // Viewport toolbar: [3D Geometry | 2D Slice] toggle (when 3D mesh exists), view controls, candidate badge.
        ui.horizontal_wrapped(|ui| {
            if has_mesh_3d {
                ui.selectable_value(&mut self.view_3d, true, "3D Geometry")
                    .on_hover_text("Interactive 3D shaded orbit view of the optimized surface mesh");
                ui.selectable_value(&mut self.view_3d, false, "2D Slice")
                    .on_hover_text("2D scalar field slice and extracted contour preview");
                ui.separator();
            }

            if active_3d {
                if has_3d_scalars {
                    ui.checkbox(&mut self.show_3d_scalars, "Scalars")
                        .on_hover_text("Color the 3D surface mesh by the selected physics scalar field (Turbo colormap)");
                    if active_mesh_fields.len() > 1 {
                        let cur_label = if !self.active_3d_field.is_empty()
                            && active_mesh_fields.iter().any(|k| k == &self.active_3d_field)
                        {
                            self.active_3d_field.as_str()
                        } else {
                            active_mesh_fields[0].as_str()
                        };
                        egui::ComboBox::from_id_salt("topopt_3d_scalar_field")
                            .selected_text(cur_label)
                            .width(126.0)
                            .show_ui(ui, |ui| {
                                for k in &active_mesh_fields {
                                    ui.selectable_value(&mut self.active_3d_field, k.clone(), k);
                                }
                            });
                    }
                }
                ui.checkbox(&mut self.show_wireframe, "Wireframe")
                    .on_hover_text("Overlay triangle edges on the 3D surface mesh");
                if has_annotations_3d {
                    ui.checkbox(&mut self.show_annotations, "Annotations")
                        .on_hover_text("Overlay 3D engineering loads, fixed supports, keep zones, and shaft axes");
                }

                // X / Y / Z clip-plane axis selector + position slider + flip toggle.
                ui.label(RichText::new("Clip:").small().weak());
                for ax in [ClipAxis3D::X, ClipAxis3D::Y, ClipAxis3D::Z] {
                    ui.selectable_value(&mut self.clip_axis, ax, ax.label())
                        .on_hover_text(format!("Section-clip along the {} axis", ax.label()));
                }
                let prev_sw = ui.spacing().slider_width;
                ui.spacing_mut().slider_width = 68.0;
                ui.add(
                    egui::Slider::new(&mut self.clip_z_frac, 0.05..=1.0)
                        .custom_formatter(|v, _| format!("{:.0}%", v * 100.0)),
                )
                .on_hover_text("Slice open the 3D geometry along the selected axis to inspect internal ribs, channels, or lattice cores");
                ui.toggle_value(&mut self.clip_flip, "Flip")
                    .on_hover_text("Flip the kept side of the 3D section clip plane");

                if has_vol_3d {
                    ui.label(RichText::new("Iso:").small().weak());
                    ui.spacing_mut().slider_width = 62.0;
                    ui.add(
                        egui::Slider::new(&mut self.iso_threshold_3d, 0.10..=0.90)
                            .step_by(0.05)
                            .custom_formatter(|v, _| format!("{v:.2}")),
                    )
                    .on_hover_text("Live 3D density iso-threshold (re-extracts the preview isosurface from VolumeField3D)");
                }
                ui.spacing_mut().slider_width = prev_sw;

                if ui
                    .button("Reset Cam")
                    .on_hover_text("Reset 3D orbit orientation, zoom, clip plane, and iso-threshold")
                    .clicked()
                {
                    self.yaw = DEFAULT_YAW;
                    self.pitch = DEFAULT_PITCH;
                    self.zoom = DEFAULT_ZOOM;
                    self.clip_axis = ClipAxis3D::Z;
                    self.clip_flip = false;
                    self.clip_z_frac = 1.0;
                    self.iso_threshold_3d = 0.5;
                }
            } else {
                ui.label(RichText::new("Field:").small().weak());
                let snap_primary_label = cand
                    .snapshot
                    .as_ref()
                    .map(|s| s.primary_label.as_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or("Primary");
                let selected_overlay_text = if self.overlay_mode == "Primary" {
                    format!("Primary ({snap_primary_label})")
                } else {
                    self.overlay_mode.clone()
                };

                // Collect all overlay keys available on the selected candidate (sorted alphabetically
                // via BTreeMap) so switching candidates preserves selection smoothly.
                let overlay_keys: Vec<String> = cand
                    .snapshot
                    .as_ref()
                    .map(|s| s.overlay_fields.keys().cloned().collect())
                    .unwrap_or_default();

                egui::ComboBox::from_id_salt("topopt_overlay_mode")
                    .selected_text(selected_overlay_text)
                    .width(165.0)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(
                            &mut self.overlay_mode,
                            "Primary".to_string(),
                            format!("Primary ({snap_primary_label})"),
                        );
                        for k in &overlay_keys {
                            ui.selectable_value(&mut self.overlay_mode, k.clone(), k);
                        }
                    });

                ui.label(RichText::new("Colormap:").small().weak());
                let cmap_name = if self.color_scale.auto_cmap {
                    "Auto"
                } else {
                    self.color_scale.cmap.name()
                };
                egui::ComboBox::from_id_salt("topopt_color_ramp")
                    .selected_text(cmap_name)
                    .width(96.0)
                    .show_ui(ui, |ui| {
                        if ui.selectable_label(self.color_scale.auto_cmap, "Auto").clicked() {
                            self.color_scale.auto_cmap = true;
                        }
                        for c in Colormap::ALL {
                            if ui
                                .selectable_label(!self.color_scale.auto_cmap && self.color_scale.cmap == c, c.name())
                                .clicked()
                            {
                                self.color_scale.auto_cmap = false;
                                self.color_scale.cmap = c;
                            }
                        }
                    });

                ui.checkbox(&mut self.show_contours, "Contours")
                    .on_hover_text(
                        "Overlay extracted 2D region contours color-coded by material/region",
                    );
                if has_annotations {
                    ui.checkbox(&mut self.show_annotations, "Annotations")
                        .on_hover_text("Overlay engineering fixtures, loads, pin holes, symmetry axes, and ports");
                }
                ui.checkbox(&mut self.smooth_texture, "Smooth")
                    .on_hover_text("Bilinear field smoothing (uncheck for crisp cell-by-cell grid)");
                if (self.slice_zoom - 1.0).abs() > 1e-3 || self.slice_pan.length_sq() > 1.0 {
                    if ui.small_button("Fit 2D").on_hover_text("Reset 2D slice pan and zoom (or double-click canvas)").clicked() {
                        self.slice_pan = Vec2::ZERO;
                        self.slice_zoom = 1.0;
                    }
                }
            }

            ui.separator();
            ui.label(RichText::new(format!("#{}", cand.id)).strong());
            if cand.feasible {
                ui.colored_label(theme::success(dark), RichText::new("Feasible").small());
            } else {
                ui.colored_label(
                    theme::error(dark),
                    RichText::new(format!("Viol {}", fmt2(cand.max_violation))).small(),
                );
            }
            if is_pareto {
                ui.colored_label(theme::order_line(dark), RichText::new("★ Pareto").small());
            }
            ui.label(
                RichText::new(format!("Stage {}", cand.highest_stage_reached))
                    .small()
                    .weak(),
            );
        });

        ui.add_space(4.0);

        // Main Topology Morph Canvas (3D Orbit Mesh or interactive pan/zoom 2D Scalar/Contour Viewport).
        let canvas_w = ui.available_width().max(240.0);
        // Dynamic timeline height allowance (wider toolbars take 1 row; narrow panes wrap to 2 rows).
        let timeline_reserve = if canvas_w < 460.0 { 104.0_f32 } else { 78.0_f32 };
        let canvas_h = (ui.available_height() - timeline_reserve).max(240.0);
        let (rect, resp) = ui.allocate_exact_size(Vec2::new(canvas_w, canvas_h), egui::Sense::click_and_drag());

        if active_3d
            && let Some(snap) = cand.snapshot.as_ref()
        {
            if use_live_iso
                && let Some(vf) = snap.volume_field_3d.as_ref()
            {
                self.ensure_iso_mesh_3d(study, active_idx, cand.id, vf, snap.mesh_3d.as_ref());
            }
            let live_preview = if use_live_iso {
                self.iso_mesh_cache.as_ref().map(|c| c.preview.clone())
            } else {
                None
            };
            let mesh_opt: Option<&SurfaceMeshPreview> = live_preview
                .as_ref()
                .or(snap.mesh_3d.as_ref());
            if let Some(mesh) = mesh_opt {
                self.paint_topology_3d_canvas(ui, study, active_idx, cand, snap, mesh, rect, &resp);
            } else {
                self.paint_topology_canvas(ui, study, active_idx, cand, rect, &resp);
            }
        } else {
            self.paint_topology_canvas(ui, study, active_idx, cand, rect, &resp);
        }

        ui.add_space(6.0);

        // Bottom Morph Timeline Scrubber & Playback Bar.
        self.show_timeline_bar(ui, study, active_idx, seq);
    }

    /// Re-extracts and caches a live 3D isosurface preview from `vf` at `self.iso_threshold_3d`.
    fn ensure_iso_mesh_3d(
        &mut self,
        study: &TopOptStudyResult,
        cand_idx: usize,
        cand_id: usize,
        vf: &VolumeField3D,
        base_mesh: Option<&SurfaceMeshPreview>,
    ) {
        let iso = self.iso_threshold_3d.clamp(0.10, 0.90);
        let key = IsoMeshKey3D {
            study_ptr: study as *const TopOptStudyResult as usize,
            cand_idx,
            cand_id,
            iso_bits: iso.to_bits(),
            nx: vf.nx,
            ny: vf.ny,
            nz: vf.nz,
            first_bits: vf.density.first().copied().unwrap_or(0.0).to_bits(),
            last_bits: vf.density.last().copied().unwrap_or(0.0).to_bits(),
        };
        if self.iso_mesh_cache.as_ref().is_some_and(|c| c.key == key) {
            return;
        }
        if let Some(preview) = extract_preview_from_volume_field_3d(vf, iso, base_mesh) {
            self.iso_mesh_cache = Some(IsoMeshCache3D { key, preview });
            self.mesh_bounds_cache = None;
            self.mesh_render_cache = None;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn paint_topology_3d_canvas(
        &mut self,
        ui: &mut egui::Ui,
        study: &TopOptStudyResult,
        cand_idx: usize,
        cand: &TopOptCandidate,
        snap: &TopologySnapshot,
        mesh: &SurfaceMeshPreview,
        rect: Rect,
        resp: &egui::Response,
    ) {
        let dark = ui.visuals().dark_mode;
        let (bg, tc, wall) = viewkit::theme(dark);
        let painter = ui.painter_at(rect);

        // Orbit with primary mouse drag, zoom with scroll wheel or +/-, double-click to reset.
        if resp.dragged_by(egui::PointerButton::Primary) {
            let delta = resp.drag_delta();
            self.yaw += delta.x * 0.01;
            self.pitch = (self.pitch + delta.y * 0.01).clamp(-1.45, 1.45);
        }
        if resp.hovered() {
            let scroll_y = ui.input(|i| i.smooth_scroll_delta.y + (i.zoom_delta() - 1.0) * 200.0);
            if scroll_y.abs() > 0.0 {
                let factor = (1.0 + scroll_y * 0.002).clamp(0.5, 2.0);
                self.zoom = (self.zoom * factor).clamp(0.25, 6.0);
            }
            if !ui.ctx().egui_wants_keyboard_input() {
                if ui.input(|i| i.key_pressed(egui::Key::Plus) || i.key_pressed(egui::Key::Equals)) {
                    self.zoom = (self.zoom * 1.12).clamp(0.25, 6.0);
                }
                if ui.input(|i| i.key_pressed(egui::Key::Minus)) {
                    self.zoom = (self.zoom / 1.12).clamp(0.25, 6.0);
                }
            }
        }
        if resp.double_clicked() {
            self.yaw = DEFAULT_YAW;
            self.pitch = DEFAULT_PITCH;
            self.zoom = DEFAULT_ZOOM;
        }

        painter.rect_filled(rect, CornerRadius::same(6), bg);
        painter.rect_stroke(
            rect,
            CornerRadius::same(6),
            Stroke::new(1.0, wall.gamma_multiply(0.35)),
            StrokeKind::Inside,
        );

        let nv = mesh.verts.len();
        let nt = mesh.tris.len();
        if nv == 0 || nt == 0 {
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                "3D surface mesh is empty for this candidate",
                FontId::proportional(12.5),
                ui.visuals().weak_text_color(),
            );
            return;
        }

        // Cache mesh bounding sphere, AABB range, scalar range, unit face normals, and deduplicated edges
        // per candidate so orbiting and idle frames avoid redundant geometry scans.
        let first_v = mesh.verts[0];
        let last_v = mesh.verts[nv - 1];
        let has_vnormals = mesh.vertex_normals.len() == nv;
        let resolved_scalars = resolve_active_3d_scalars(mesh, &self.active_3d_field);
        let use_scalars = self.show_3d_scalars && resolved_scalars.is_some();
        let (active_scalars, active_scalar_label, active_scalar_unit) =
            resolved_scalars.unwrap_or((&[], "", ""));
        let scalar_field_hash = hash_field_key(active_scalar_label, active_scalars);
        let clip_axis = self.clip_axis;
        let clip_flip = self.clip_flip;
        let clip_frac = self.clip_z_frac.clamp(0.05, 1.0);
        let clip_active = clip_frac < 0.999;

        let bkey = MeshBoundsKey {
            study_ptr: study as *const TopOptStudyResult as usize,
            cand_idx,
            cand_id: cand.id,
            n_verts: nv,
            n_tris: nt,
            n_vnormals: mesh.vertex_normals.len(),
            n_vscalars: active_scalars.len(),
            scalar_field_hash,
            first_bits: [first_v[0].to_bits(), first_v[1].to_bits(), first_v[2].to_bits()],
            last_bits: [last_v[0].to_bits(), last_v[1].to_bits(), last_v[2].to_bits()],
        };
        let bounds_hit = self
            .mesh_bounds_cache
            .as_ref()
            .is_some_and(|c| c.key == bkey);
        if !bounds_hit {
            let (center, radius) = compute_mesh_bounds(&mesh.verts);
            let (bbox_min, bbox_max) = compute_mesh_aabb(&mesh.verts);
            let (scalar_min, scalar_max) = field_min_max_f32(active_scalars);
            let (face_normals, unique_edges) = precompute_mesh_topology(&mesh.verts, &mesh.tris);
            self.mesh_bounds_cache = Some(MeshBoundsCache {
                key: bkey,
                center,
                radius,
                bbox_min,
                bbox_max,
                scalar_min,
                scalar_max,
                face_normals,
                unique_edges,
            });
            self.mesh_render_cache = None;
        }
        let bounds_cache = self.mesh_bounds_cache.as_ref().unwrap();
        let ax_idx = clip_axis.index();
        let clip_thresh = axis_clip_threshold(
            bounds_cache.bbox_min[ax_idx],
            bounds_cache.bbox_max[ax_idx],
            clip_frac,
        );

        let cam = OrbitCam3D {
            yaw: self.yaw,
            pitch: self.pitch,
            zoom: self.zoom,
        };
        let basis = cam.basis();
        let right_pad = if use_scalars { 94.0 } else { 12.0 };
        let draw_rect = Rect::from_min_max(
            Pos2::new(rect.left() + 12.0, rect.top() + 22.0),
            Pos2::new(
                (rect.right() - right_pad).max(rect.left() + 40.0),
                (rect.bottom() - 22.0).max(rect.top() + 40.0),
            ),
        );
        let center = bounds_cache.center;
        let radius = bounds_cache.radius;
        let inv_r = 1.0 / radius.max(1e-6);
        let half = 0.42 * draw_rect.width().min(draw_rect.height()).max(1.0);
        let half_zoom = half * cam.zoom.max(0.05);
        let proj = viewkit::OrbitProjection::perspective(
            cam.yaw,
            cam.pitch,
            center,
            inv_r,
            3.2,
            half_zoom,
            draw_rect.center(),
        );
        let rect_bits = [
            draw_rect.min.x.to_bits(),
            draw_rect.min.y.to_bits(),
            draw_rect.max.x.to_bits(),
            draw_rect.max.y.to_bits(),
        ];
        let rkey = MeshRenderKey {
            bounds_key: bkey,
            color: mesh.color,
            yaw_bits: self.yaw.to_bits(),
            pitch_bits: self.pitch.to_bits(),
            zoom_bits: self.zoom.to_bits(),
            rect_bits,
            dark,
            show_scalars: use_scalars,
            clip_axis,
            clip_flip,
            clip_z_bits: clip_frac.to_bits(),
        };

        // Reuse the cached projected/sorted/shaded egui::Mesh on idle frames (zero projection,
        // shading, or depth sorting while hovering panels or UI controls).
        let cached_mesh = self
            .mesh_render_cache
            .as_ref()
            .filter(|c| c.key == rkey)
            .map(|c| (Arc::clone(&c.mesh), c.visible_tris));
        let (render_mesh, visible_tris) = if let Some(hit) = cached_mesh {
            hit
        } else {
            // Project all vertices once into reusable scratch buffer using the shared orbit helper.
            self.proj_verts.clear();
            self.proj_verts.reserve(nv);
            for &v in &mesh.verts {
                self.proj_verts.push(proj.project_clamped(v, 0.25));
            }

            let base_alpha = if mesh.color[3] == 0 { 255u8 } else { mesh.color[3] };
            let s_min = bounds_cache.scalar_min;
            let s_max = bounds_cache.scalar_max;

            // Shade and collect visible triangles using smooth vertex normals (when present) and
            // optional Turbo physics-scalar coloring with X/Y/Z section clipping.
            self.tri_order.clear();
            self.tri_order.reserve(nt);
            for (ti, tri) in mesh.tris.iter().enumerate() {
                let face_n = bounds_cache.face_normals[ti];
                if face_n == [0.0, 0.0, 0.0] {
                    continue;
                }
                if clip_active && !is_tri_kept_by_clip(&mesh.verts, *tri, clip_axis, clip_thresh, clip_flip) {
                    continue;
                }
                let i0 = tri[0] as usize;
                let i1 = tri[1] as usize;
                let i2 = tri[2] as usize;
                let p0 = self.proj_verts[i0];
                let p1 = self.proj_verts[i1];
                let p2 = self.proj_verts[i2];
                if !p0[0].is_finite()
                    || !p0[1].is_finite()
                    || !p1[0].is_finite()
                    || !p1[1].is_finite()
                    || !p2[0].is_finite()
                    || !p2[1].is_finite()
                {
                    continue;
                }
                let z_cam = (p0[2] + p1[2] + p2[2]) * (1.0 / 3.0);
                let base_rgba = if use_scalars {
                    let s_avg = tri_average_scalar(active_scalars, *tri);
                    scalar_to_turbo_rgba(s_avg, s_min, s_max, base_alpha)
                } else {
                    mesh.color
                };
                let cols = if has_vnormals {
                    let avg_n = resolve_tri_normal_3d(face_n, *tri, &mesh.vertex_normals);
                    let flip = dot3_f32(avg_n, basis.2) < 0.0;
                    let n0 = resolve_vert_normal_3d(i0, avg_n, &mesh.vertex_normals);
                    let n1 = resolve_vert_normal_3d(i1, avg_n, &mesh.vertex_normals);
                    let n2 = resolve_vert_normal_3d(i2, avg_n, &mesh.vertex_normals);
                    [
                        shade_unit_normal_signed_3d(n0, flip, base_rgba, basis),
                        shade_unit_normal_signed_3d(n1, flip, base_rgba, basis),
                        shade_unit_normal_signed_3d(n2, flip, base_rgba, basis),
                    ]
                } else {
                    let c = shade_unit_normal_3d(face_n, base_rgba, basis);
                    [c, c, c]
                };
                self.tri_order.push((z_cam, ti, cols));
            }

            // Sort farthest first (smaller z_cam) to closest last (larger z_cam).
            self.tri_order.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            let vis_tris = self.tri_order.len();

            // Single-batch egui::Mesh keeps 5k-20k+ triangles at smooth 60 FPS with zero seams.
            let mut egui_mesh = egui::Mesh::default();
            egui_mesh.vertices.reserve(vis_tris * 3);
            egui_mesh.indices.reserve(vis_tris * 3);
            for &(_, ti, cols) in &self.tri_order {
                let tri = mesh.tris[ti];
                let p0 = self.proj_verts[tri[0] as usize];
                let p1 = self.proj_verts[tri[1] as usize];
                let p2 = self.proj_verts[tri[2] as usize];
                let base = egui_mesh.vertices.len() as u32;
                egui_mesh.colored_vertex(Pos2::new(p0[0], p0[1]), cols[0]);
                egui_mesh.colored_vertex(Pos2::new(p1[0], p1[1]), cols[1]);
                egui_mesh.colored_vertex(Pos2::new(p2[0], p2[1]), cols[2]);
                egui_mesh.add_triangle(base, base + 1, base + 2);
            }

            let arc_mesh = Arc::new(egui_mesh);
            self.mesh_render_cache = Some(MeshRenderCache {
                key: rkey,
                mesh: Arc::clone(&arc_mesh),
                visible_tris: vis_tris,
            });
            (arc_mesh, vis_tris)
        };

        let clip_painter = ui.painter_at(rect.shrink(1.0));
        clip_painter.add(Shape::mesh(render_mesh));

        if self.show_wireframe {
            let wire_col = if dark {
                Color32::from_rgba_unmultiplied(18, 22, 30, 85)
            } else {
                Color32::from_rgba_unmultiplied(24, 30, 42, 80)
            };
            let wire = Stroke::new(0.55, wire_col);
            for &[ia, ib] in &bounds_cache.unique_edges {
                if clip_active {
                    let (Some(&va), Some(&vb)) =
                        (mesh.verts.get(ia as usize), mesh.verts.get(ib as usize))
                    else {
                        continue;
                    };
                    let mid_c = 0.5 * (va[ax_idx] + vb[ax_idx]);
                    let keep = if clip_flip {
                        mid_c >= clip_thresh
                    } else {
                        mid_c <= clip_thresh
                    };
                    if !keep {
                        continue;
                    }
                }
                if let (Some(&pa), Some(&pb)) = (
                    self.proj_verts.get(ia as usize),
                    self.proj_verts.get(ib as usize),
                ) && pa[0].is_finite()
                    && pa[1].is_finite()
                    && pb[0].is_finite()
                    && pb[1].is_finite()
                {
                    clip_painter.line_segment(
                        [Pos2::new(pa[0], pa[1]), Pos2::new(pb[0], pb[1])],
                        wire,
                    );
                }
            }
        }

        // Overlay 3D engineering annotations (force arrows, fixed supports, keep zones, cylinder axes).
        if self.show_annotations && !snap.annotations_3d.is_empty() {
            paint_annotations_3d(&clip_painter, &snap.annotations_3d, &proj, radius, dark);
        }

        // Compact vertical Turbo colorbar legend when 3D physics scalar overlay is active.
        if use_scalars {
            let legend_title = format_3d_scalar_title(active_scalar_label, active_scalar_unit);
            let s_min = bounds_cache.scalar_min;
            let s_max = bounds_cache.scalar_max;
            viewkit::legend(
                &painter,
                rect,
                &legend_title,
                s_min,
                s_max,
                tc,
                &|v| {
                    let c = scalar_to_turbo_rgba(v, s_min, s_max, 255);
                    Color32::from_rgb(c[0], c[1], c[2])
                },
            );
        }

        // Top-left label & vertex/triangle count readout.
        let title = if !mesh.label.trim().is_empty() {
            mesh.label.as_str()
        } else if !snap.primary_label.trim().is_empty() {
            snap.primary_label.as_str()
        } else {
            "3D Surface Mesh"
        };
        let mesh_info = if clip_active {
            let op = if clip_flip { "≥" } else { "≤" };
            format!(
                "{title}  ({nv} verts · {visible_tris}/{nt} tris · {} {op} {:.0}%)",
                clip_axis.label(),
                clip_frac * 100.0
            )
        } else {
            format!("{title}  ({nv} verts · {nt} tris)")
        };
        painter.text(
            Pos2::new(rect.left() + 12.0, rect.top() + 12.0),
            Align2::LEFT_TOP,
            mesh_info,
            FontId::proportional(11.5),
            tc.gamma_multiply(0.9),
        );

        // Generic tri-axis orientation gizmo in the bottom-left corner.
        paint_tri_axis_gizmo(
            &painter,
            Pos2::new(rect.left() + 36.0, rect.bottom() - 36.0),
            21.0,
            basis,
            dark,
        );

        // Bottom-right summary metrics and compact orbit hint (measured so they never collide with tri-axis gizmo).
        let gizmo_right = rect.left() + 70.0;
        let max_bottom_w = (rect.right() - 10.0 - gizmo_right - 12.0).max(0.0);
        if max_bottom_w >= 80.0 {
            let font_b = FontId::proportional(theme::FONT_MIN);
            let weak_col = ui.visuals().weak_text_color();
            let mut bottom_parts: Vec<String> = snap
                .summary_metrics
                .iter()
                .take(3)
                .map(|(k, v)| format!("{k}: {}", fmt2(*v)))
                .collect();
            bottom_parts.push("Drag: orbit · Scroll/±: zoom".to_string());
            let mut chosen = String::new();
            while !bottom_parts.is_empty() {
                let cand_txt = bottom_parts.join(" · ");
                let g = painter.layout_no_wrap(cand_txt.clone(), font_b.clone(), weak_col);
                if g.size().x <= max_bottom_w {
                    chosen = cand_txt;
                    break;
                }
                bottom_parts.pop();
            }
            if !chosen.is_empty() {
                painter.text(
                    Pos2::new(rect.right() - 10.0, rect.bottom() - 12.0),
                    Align2::RIGHT_CENTER,
                    chosen,
                    font_b,
                    weak_col,
                );
            }
        }
    }

    fn paint_topology_canvas(
        &mut self,
        ui: &mut egui::Ui,
        study: &TopOptStudyResult,
        cand_idx: usize,
        cand: &TopOptCandidate,
        rect: Rect,
        resp: &egui::Response,
    ) {
        let dark = ui.visuals().dark_mode;
        let (bg, tc, wall) = viewkit::theme(dark);
        let painter = ui.painter_at(rect);

        painter.rect_filled(rect, CornerRadius::same(6), bg);
        painter.rect_stroke(
            rect,
            CornerRadius::same(6),
            Stroke::new(1.0, wall.gamma_multiply(0.35)),
            StrokeKind::Inside,
        );

        let Some(snap) = cand.snapshot.as_ref() else {
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                format!(
                    "No 2D topology snapshot stored for Candidate #{}\n(short-circuited at Stage {} or snapshots disabled)",
                    cand.id, cand.highest_stage_reached
                ),
                FontId::proportional(12.5),
                ui.visuals().weak_text_color(),
            );
            return;
        };

        // Resolve which scalar field to display (overlay key or primary fallback).
        let (active_key, active_label, active_field, fallback_note): (&str, &str, &[f64], bool) =
            if self.overlay_mode != "Primary" {
                if let Some(ov) = snap.overlay_fields.get(&self.overlay_mode) {
                    (
                        self.overlay_mode.as_str(),
                        self.overlay_mode.as_str(),
                        ov.as_slice(),
                        false,
                    )
                } else {
                    let lbl = if snap.primary_label.is_empty() {
                        "Primary"
                    } else {
                        snap.primary_label.as_str()
                    };
                    ("Primary", lbl, snap.primary_field.as_slice(), true)
                }
            } else {
                let lbl = if snap.primary_label.is_empty() {
                    "Primary"
                } else {
                    snap.primary_label.as_str()
                };
                ("Primary", lbl, snap.primary_field.as_slice(), false)
            };

        let nx = snap.grid_nx;
        let ny = snap.grid_ny;
        let has_grid = nx >= 2 && ny >= 2 && active_field.len() == nx * ny;
        let resolved_cmap = if self.color_scale.auto_cmap {
            match auto_ramp_for_field(active_label) {
                ResolvedRamp::Coolwarm => Colormap::Diverging,
                ResolvedRamp::Plasma => Colormap::Turbo,
                ResolvedRamp::Viridis => Colormap::Viridis,
            }
        } else {
            self.color_scale.cmap
        };

        // Compute world bounding box (preferring snap.bbox_2d, falling back to contour extents).
        let (bmin, bmax) = effective_bbox(snap);
        let wx = (bmax[0] - bmin[0]).abs().max(1e-9);
        let wy = (bmax[1] - bmin[1]).abs().max(1e-9);

        let pad_l = 16.0_f32;
        let pad_r = if has_grid { 92.0_f32 } else { 16.0_f32 };
        let pad_t = 30.0_f32;
        let pad_b = 32.0_f32;
        let avail_rect = Rect::from_min_max(
            Pos2::new(rect.left() + pad_l, rect.top() + pad_t),
            Pos2::new(
                (rect.right() - pad_r).max(rect.left() + pad_l + 20.0),
                (rect.bottom() - pad_b).max(rect.top() + pad_t + 20.0),
            ),
        );

        // 2D slice pan/zoom interaction (drag to pan, scroll/pinch to zoom around pointer, double-click to fit)
        if resp.double_clicked() {
            self.slice_pan = Vec2::ZERO;
            self.slice_zoom = 1.0;
        }
        if resp.dragged_by(egui::PointerButton::Primary) || resp.dragged_by(egui::PointerButton::Middle) {
            self.slice_pan += resp.drag_delta();
        }
        if resp.hovered() && let Some(p) = resp.hover_pos() && avail_rect.contains(p) {
            let (scroll_y, zd) = ui.input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
            let zf = if (zd - 1.0).abs() > 1e-4 {
                zd
            } else if scroll_y.abs() > 0.0 {
                (scroll_y * 0.0025).exp()
            } else {
                1.0
            };
            if (zf - 1.0).abs() > 1e-4 {
                let new_z = (self.slice_zoom * zf).clamp(0.4, 20.0);
                let ratio = new_z / self.slice_zoom.max(1e-6);
                let rel = p - (avail_rect.center() + self.slice_pan);
                self.slice_pan += rel * (1.0 - ratio);
                self.slice_zoom = new_z;
            }
        }

        let base_scale = ((avail_rect.width() as f64) / wx)
            .min((avail_rect.height() as f64) / wy)
            .max(1e-9);
        let scale = base_scale * (self.slice_zoom as f64);
        let draw_w = (wx * scale) as f32;
        let draw_h = (wy * scale) as f32;
        let draw_rect = Rect::from_center_size(avail_rect.center() + self.slice_pan, Vec2::new(draw_w, draw_h));
        let slice_clip = ui.painter_at(avail_rect);

        let world_to_screen = |x: f64, y: f64| -> Pos2 {
            let u = ((x - bmin[0]) / wx) as f32;
            let v = ((y - bmin[1]) / wy) as f32;
            Pos2::new(
                draw_rect.left() + u * draw_rect.width(),
                draw_rect.bottom() - v * draw_rect.height(),
            )
        };

        let eval_cmap = |cmap: Colormap, v: f64, lo: f64, hi: f64, log_scale: bool| -> Color32 {
            let t = if log_scale {
                let a = lo.abs().max(1e-30).ln();
                let b = hi.abs().max(1e-30).ln();
                let span = (b - a).abs();
                if span > 1e-12 {
                    ((v.abs().max(1e-30).ln() - a) / (b - a)).clamp(0.0, 1.0)
                } else {
                    0.5
                }
            } else {
                let span = (hi - lo).abs();
                if span > 1e-15 {
                    ((v - lo) / (hi - lo)).clamp(0.0, 1.0)
                } else {
                    0.5
                }
            };
            let c = cmap.eval(t);
            Color32::from_rgb(c[0], c[1], c[2])
        };

        // 1. Render scalar field heatmap via cached TextureHandle.
        let mut field_range: Option<(f64, f64)> = None;
        if has_grid {
            let study_ptr = study as *const TopOptStudyResult as usize;
            let field_len = active_field.len();
            let first_bits = active_field.first().copied().unwrap_or(0.0).to_bits();
            let last_bits = active_field.last().copied().unwrap_or(0.0).to_bits();
            let (eff_lo, eff_hi) = if self.color_scale.manual
                && self.color_scale.min.is_finite()
                && self.color_scale.max.is_finite()
                && self.color_scale.max > self.color_scale.min
            {
                (self.color_scale.min, self.color_scale.max)
            } else {
                field_min_max(active_field)
            };
            let lo_bits = eff_lo.to_bits();
            let hi_bits = eff_hi.to_bits();
            let log_scale = self.color_scale.log_scale;
            let smooth_texture = self.smooth_texture;
            let need_rebuild = !self.tex_cache.as_ref().is_some_and(|c| {
                c.key.matches(
                    study_ptr,
                    cand_idx,
                    cand.id,
                    active_key,
                    resolved_cmap,
                    log_scale,
                    smooth_texture,
                    lo_bits,
                    hi_bits,
                    nx,
                    ny,
                    field_len,
                    first_bits,
                    last_bits,
                )
            });
            if need_rebuild {
                let key = TexCacheKey {
                    study_ptr,
                    cand_idx,
                    cand_id: cand.id,
                    overlay_key: active_key.to_string(),
                    cmap: resolved_cmap,
                    log_scale,
                    smooth_texture,
                    lo_bits,
                    hi_bits,
                    nx,
                    ny,
                    len: field_len,
                    first_bits,
                    last_bits,
                };
                let mut rgba = vec![0u8; nx * ny * 4];
                for j in 0..ny {
                    // Snapshot row j=0 is y_min (bottom); ColorImage row 0 is top.
                    let img_row = ny - 1 - j;
                    for i in 0..nx {
                        let v = active_field[j * nx + i];
                        let off = (img_row * nx + i) * 4;
                        if v.is_finite() {
                            let c = eval_cmap(resolved_cmap, v, eff_lo, eff_hi, log_scale);
                            rgba[off] = c.r();
                            rgba[off + 1] = c.g();
                            rgba[off + 2] = c.b();
                            rgba[off + 3] = 255;
                        } else {
                            rgba[off] = 0;
                            rgba[off + 1] = 0;
                            rgba[off + 2] = 0;
                            rgba[off + 3] = 0;
                        }
                    }
                }
                let ci = ColorImage::from_rgba_unmultiplied([nx, ny], &rgba);
                let tex_opts = if smooth_texture {
                    TextureOptions::LINEAR
                } else {
                    TextureOptions::NEAREST
                };
                let tex = ui.ctx().load_texture("omp_topopt_morph_field", ci, tex_opts);
                self.tex_cache = Some(SnapshotTexCache { key, tex, lo: eff_lo, hi: eff_hi });
            }

            if let Some(cache) = &self.tex_cache {
                field_range = Some((cache.lo, cache.hi));
                slice_clip.image(
                    cache.tex.id(),
                    draw_rect,
                    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );
                slice_clip.rect_stroke(
                    draw_rect,
                    0.0,
                    Stroke::new(1.0, wall.gamma_multiply(0.45)),
                    StrokeKind::Outside,
                );
            }
        } else {
            // Subtle frame around contour-only geometry.
            slice_clip.rect_stroke(
                draw_rect,
                CornerRadius::same(2),
                Stroke::new(1.0, wall.gamma_multiply(0.3)),
                StrokeKind::Outside,
            );
        }

        // 2. Overlay smooth extracted 2D contours color-coded by region name (clipped to viewport).
        if self.show_contours && !snap.contours.is_empty() {
            for poly in &snap.contours {
                paint_contour_poly(&slice_clip, poly, has_grid, dark, &world_to_screen);
            }
        }

        // 2b. Overlay 2D engineering context annotations (fixtures, loads, pin holes, symmetry axes, ports).
        if self.show_annotations && !snap.annotations_2d.is_empty() {
            for ann in &snap.annotations_2d {
                paint_annotation_2d(
                    &slice_clip,
                    ann,
                    draw_rect,
                    scale,
                    wx,
                    wy,
                    dark,
                    &world_to_screen,
                );
            }
        }

        // 3. Interactive vertical colorbar legend on the right edge when a scalar field is drawn.
        if let Some((lo, hi)) = field_range {
            let log_scale = self.color_scale.log_scale;
            let legend_id = ui.make_persistent_id("topopt_cmap_legend");
            viewkit::legend_interactive(
                ui,
                &painter,
                rect,
                legend_id,
                active_label,
                lo as f32,
                hi as f32,
                &mut self.color_scale,
                &|v| eval_cmap(resolved_cmap, v as f64, lo, hi, log_scale),
            );
        }

        // 4. Region contour legend pill (top-left, sorted alphabetically).
        let note_max_right = (rect.right() - pad_r - 12.0).max(rect.left() + 80.0);
        if self.show_contours && !snap.contours.is_empty() {
            let mut regions: Vec<&str> = snap.contours.iter().map(|c| c.region.as_str()).collect();
            regions.sort_unstable();
            regions.dedup();
            let mut x_cursor = rect.left() + 10.0;
            let y_center = rect.top() + 14.0;
            for region in regions.into_iter().take(6) {
                let st = contour_region_style(region, dark);
                let g = painter.layout_no_wrap(
                    region.to_string(),
                    FontId::proportional(theme::FONT_MIN),
                    tc.gamma_multiply(0.9),
                );
                let gw = g.size().x;
                if x_cursor + 24.0 + gw > note_max_right {
                    break;
                }
                painter.line_segment(
                    [
                        Pos2::new(x_cursor, y_center),
                        Pos2::new(x_cursor + 12.0, y_center),
                    ],
                    Stroke::new(2.4, st.stroke),
                );
                painter.galley(Pos2::new(x_cursor + 16.0, y_center - g.size().y * 0.5), g, tc);
                x_cursor += 24.0 + gw;
            }
        }

        if fallback_note {
            let note_clip = painter.with_clip_rect(Rect::from_min_max(
                Pos2::new(rect.left() + 8.0, rect.top() + 24.0),
                Pos2::new(note_max_right, rect.top() + 48.0),
            ));
            let msg = format!(
                "'{}' unavailable on #{} — showing Primary",
                self.overlay_mode, cand.id
            );
            let g = note_clip.layout_no_wrap(msg, FontId::proportional(theme::FONT_MIN), theme::warn(dark));
            let pill = Rect::from_min_size(Pos2::new(rect.left() + 10.0, rect.top() + 26.0), g.size() + Vec2::new(10.0, 4.0));
            note_clip.rect_filled(pill, CornerRadius::same(theme::R_SM), theme::scrim_fill(dark));
            note_clip.galley(pill.min + Vec2::new(5.0, 2.0), g, theme::warn(dark));
        }

        // 5. Physical scale bar (bottom-left) + compact summary metrics (bottom-right, collision-checked).
        let target_px = (avail_rect.width() * 0.25).clamp(42.0, 110.0) as f64;
        let bar_world = nice_length(target_px / scale);
        let bar_px = (bar_world * scale) as f32;
        let mut scale_bar_right = rect.left() + 14.0;
        if bar_px.is_finite() && bar_px >= 16.0 && bar_px <= avail_rect.width() * 0.7 {
            let y_bar = rect.bottom() - 12.0;
            let x0 = rect.left() + 14.0;
            let x1 = x0 + bar_px;
            let bar_stroke = Stroke::new(2.0, tc.gamma_multiply(0.8));
            painter.line_segment([Pos2::new(x0, y_bar), Pos2::new(x1, y_bar)], bar_stroke);
            painter.line_segment(
                [Pos2::new(x0, y_bar - 3.5), Pos2::new(x0, y_bar + 3.5)],
                bar_stroke,
            );
            painter.line_segment(
                [Pos2::new(x1, y_bar - 3.5), Pos2::new(x1, y_bar + 3.5)],
                bar_stroke,
            );
            let lbl = fmt_length(bar_world);
            let g_len = painter.layout_no_wrap(lbl, FontId::proportional(theme::FONT_MIN), tc.gamma_multiply(0.85));
            scale_bar_right = x1 + 6.0 + g_len.size().x;
            painter.galley(Pos2::new(x1 + 6.0, y_bar - 0.5 * g_len.size().y), g_len, tc);
        }

        if !snap.summary_metrics.is_empty() {
            let max_sum_w = (rect.right() - 10.0 - scale_bar_right - 14.0).max(0.0);
            if max_sum_w >= 64.0 {
                let font_m = FontId::proportional(theme::FONT_MIN);
                let weak_col = ui.visuals().weak_text_color();
                let mut parts: Vec<String> = snap
                    .summary_metrics
                    .iter()
                    .take(3)
                    .map(|(k, v)| format!("{k}: {}", fmt2(*v)))
                    .collect();
                while !parts.is_empty() {
                    let txt = parts.join(" · ");
                    let g = painter.layout_no_wrap(txt.clone(), font_m.clone(), weak_col);
                    if g.size().x <= max_sum_w {
                        painter.text(
                            Pos2::new(rect.right() - 10.0, rect.bottom() - 12.0),
                            Align2::RIGHT_CENTER,
                            txt,
                            font_m,
                            weak_col,
                        );
                        break;
                    }
                    parts.pop();
                }
            }
        }

        // 6. Interactive hover probe showing physical (x, y) and sampled scalar value.
        if let Some(p) = resp.hover_pos()
            && avail_rect.contains(p)
            && draw_rect.contains(p)
        {
            let u = ((p.x - draw_rect.left()) / draw_rect.width()).clamp(0.0, 1.0) as f64;
            let v = ((draw_rect.bottom() - p.y) / draw_rect.height()).clamp(0.0, 1.0) as f64;
            let x_m = bmin[0] + u * wx;
            let y_m = bmin[1] + v * wy;
            let mut tip_lines = vec![format!("x = {},  y = {}", fmt_length(x_m), fmt_length(y_m))];
            if has_grid {
                let ix = ((u * (nx - 1) as f64).round() as usize).min(nx - 1);
                let iy = ((v * (ny - 1) as f64).round() as usize).min(ny - 1);
                let val = active_field[iy * nx + ix];
                tip_lines.push(format!("{active_label} = {}", fmt2(val)));
            }
            painter.circle_stroke(p, 4.0, Stroke::new(1.2, tc));
            viewkit::tip(&painter, rect, p, &tip_lines.join("\n"), dark);
        }
    }

    fn show_timeline_bar(
        &mut self,
        ui: &mut egui::Ui,
        study: &TopOptStudyResult,
        active_idx: usize,
        seq: &[usize],
    ) {
        let dark = ui.visuals().dark_mode;
        let fill = theme::card_fill(dark, false);
        let stroke = theme::card_stroke(dark);

        egui::Frame::NONE
            .fill(fill)
            .stroke(Stroke::new(1.0, stroke))
            .corner_radius(CornerRadius::same(6))
            .inner_margin(egui::Margin::symmetric(8, 5))
            .show(ui, |ui| {
                let seq_len = seq.len().max(1);
                let mut pos = seq
                    .iter()
                    .position(|&idx| idx == active_idx)
                    .unwrap_or(0);

                ui.horizontal_wrapped(|ui| {
                    // Skip to start.
                    if ui
                        .add_enabled(
                            seq_len > 1,
                            egui::Button::new(icons::atom(icons::views::SKIP_START)),
                        )
                        .on_hover_text("Jump to first candidate in timeline")
                        .clicked()
                    {
                        self.playing = false;
                        if let Some(&first) = seq.first() {
                            self.selected_idx = Some(first);
                        }
                    }

                    // Step back.
                    if ui
                        .add_enabled(pos > 0, egui::Button::new(icons::atom(icons::ui::CHEVRON_LEFT)))
                        .on_hover_text("Previous candidate")
                        .clicked()
                    {
                        self.playing = false;
                        self.selected_idx = Some(seq[pos - 1]);
                    }

                    // Play / Pause button.
                    let play_icon = if self.playing {
                        icons::ui::PAUSE
                    } else {
                        icons::ui::PLAY
                    };
                    let play_tip = if self.playing {
                        "Pause topology morph playback (Space)"
                    } else {
                        "Animate topology morphing across optimization iterations (Space)"
                    };
                    if ui
                        .add_enabled(seq_len > 1, egui::Button::new(icons::atom(play_icon)))
                        .on_hover_text(play_tip)
                        .clicked()
                    {
                        self.playing = !self.playing;
                        self.last_step_t = ui.input(|i| i.time);
                    }

                    // Step forward.
                    if ui
                        .add_enabled(
                            pos + 1 < seq_len,
                            egui::Button::new(icons::atom(icons::ui::CHEVRON_RIGHT)),
                        )
                        .on_hover_text("Next candidate")
                        .clicked()
                    {
                        self.playing = false;
                        self.selected_idx = Some(seq[pos + 1]);
                    }

                    viewkit::loop_toggle(ui, &mut self.looping);

                    ui.separator();

                    // Morph timeline scrubber slider.
                    let max_pos = seq_len.saturating_sub(1);
                    let cand_id = study.candidates[active_idx].id;
                    let slider_w = (ui.available_width() - 230.0).clamp(90.0, 320.0);
                    ui.spacing_mut().slider_width = slider_w;
                    let slider_resp = ui.add_enabled(
                        seq_len > 1,
                        egui::Slider::new(&mut pos, 0..=max_pos)
                            .show_value(false),
                    );
                    if slider_resp.changed() {
                        self.playing = false;
                        if let Some(&new_idx) = seq.get(pos) {
                            self.selected_idx = Some(new_idx);
                        }
                    }
                    ui.label(
                        RichText::new(format!("{}/{seq_len} (#{cand_id})", pos + 1))
                            .monospace()
                            .small(),
                    );

                    ui.separator();

                    // Playback FPS control.
                    ui.label(RichText::new("FPS:").small().weak());
                    numfield::bounded_drag(ui, &mut self.play_fps, 0.5, 20.0, |dv| {
                        dv.speed(0.25).max_decimals(1)
                    })
                    .on_hover_text("Morph animation playback rate (candidates per second)");

                    // Pareto-only timeline filter toggle.
                    let has_pareto = !study.pareto_indices.is_empty();
                    let pareto_cb = ui
                        .add_enabled(
                            has_pareto,
                            egui::Checkbox::new(&mut self.show_only_pareto, "Pareto Only"),
                        )
                        .on_hover_text(
                            "Scrub and animate strictly along the non-dominated Pareto front",
                        )
                        .on_disabled_hover_text("No feasible Pareto candidates available");
                    if pareto_cb.changed()
                        && self.show_only_pareto
                        && !study.pareto_indices.contains(&active_idx)
                        && let Some(&first_p) = study.pareto_indices.first()
                    {
                        self.selected_idx = Some(first_p);
                    }
                });
            });
    }

    // =========================================================================
    // Right Pane (~48%): Synchronized Multi-Objective Decision Dashboard
    // =========================================================================

    fn show_right_dashboard_pane(
        &mut self,
        ui: &mut egui::Ui,
        study: &TopOptStudyResult,
        active_idx: usize,
    ) -> Option<TopOptViewAction> {
        let total_h = ui.available_height().max(420.0);
        let pareto_h = (total_h * 0.37).clamp(155.0, 290.0);
        let conv_h = (total_h * 0.25).clamp(120.0, 200.0);

        // Top Chart: Interactive Pareto Scatter Plot.
        self.show_pareto_plot(ui, study, active_idx, pareto_h);
        ui.add_space(6.0);

        // Middle Chart: Optimization Convergence Curve with dashed baseline reference.
        self.show_convergence_plot(ui, study, active_idx, conv_h);
        ui.add_space(6.0);

        // Bottom Panel: Active / Binding Constraint Margin Bars + Export Action Bar.
        self.show_constraints_and_actions(ui, study, active_idx)
    }

    fn show_pareto_plot(
        &mut self,
        ui: &mut egui::Ui,
        study: &TopOptStudyResult,
        active_idx: usize,
        plot_h: f32,
    ) {
        let dark = ui.visuals().dark_mode;
        let n_obj = study.objective_specs.len();

        let axis_info = |idx: usize| -> (&str, &str) {
            if let Some((name, _min, unit)) = study.objective_specs.get(idx) {
                (name.as_str(), unit.as_str())
            } else {
                ("Max violation", "")
            }
        };
        let axis_val = |c: &TopOptCandidate, idx: usize| -> f64 {
            if idx < n_obj {
                c.objectives.get(idx).copied().unwrap_or(f64::NAN)
            } else {
                c.max_violation
            }
        };

        // Compact header & axis selectors.
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Pareto Front").strong());
            if n_obj >= 2 {
                let axis_lbl = |i: usize| {
                    let (n, u) = axis_info(i);
                    if u.is_empty() {
                        n.to_string()
                    } else {
                        format!("{n} [{u}]")
                    }
                };
                ui.label(RichText::new("X:").small().weak());
                egui::ComboBox::from_id_salt("topopt_pareto_x")
                    .selected_text(axis_lbl(self.x_obj))
                    .width(115.0)
                    .show_ui(ui, |ui| {
                        for i in 0..n_obj {
                            ui.selectable_value(&mut self.x_obj, i, axis_lbl(i));
                        }
                    });
                ui.label(RichText::new("Y:").small().weak());
                egui::ComboBox::from_id_salt("topopt_pareto_y")
                    .selected_text(axis_lbl(self.y_obj))
                    .width(115.0)
                    .show_ui(ui, |ui| {
                        for i in 0..n_obj {
                            ui.selectable_value(&mut self.y_obj, i, axis_lbl(i));
                        }
                    });
            }
            ui.checkbox(&mut self.show_infeasible, "Infeasible")
                .on_hover_text("Show infeasible candidates as muted gray points");
            if icons::tool_button(ui, icons::ui::RESET, 13.0, "Reset Pareto plot zoom").clicked() {
                self.reset_pareto = true;
            }
            ui.label(RichText::new("Click point to morph").small().weak());
        });

        let (x_name, x_unit) = axis_info(self.x_obj);
        let (y_name, y_unit) = axis_info(self.y_obj);
        let xs = viewkit::UnitSel::get(ui.ctx(), x_unit);
        let ys = viewkit::UnitSel::get(ui.ctx(), y_unit);

        // Single-pass O(N + P) Pareto mask into reusable scratch buffer.
        self.pareto_mask.clear();
        self.pareto_mask.resize(study.candidates.len(), false);
        for &pi in &study.pareto_indices {
            if let Some(slot) = self.pareto_mask.get_mut(pi) {
                *slot = true;
            }
        }

        self.pareto_plotted.clear();
        let mut infeas_pts: Vec<[f64; 2]> = Vec::new();
        let mut feas_dom_pts: Vec<[f64; 2]> = Vec::new();
        let mut pareto_pts: Vec<[f64; 2]> = Vec::with_capacity(study.pareto_indices.len());
        for (i, c) in study.candidates.iter().enumerate() {
            if !self.show_infeasible && !c.feasible {
                continue;
            }
            let rx = axis_val(c, self.x_obj);
            let ry = axis_val(c, self.y_obj);
            if !rx.is_finite() || !ry.is_finite() {
                continue;
            }
            let pt = [xs.v(rx), ys.v(ry)];
            self.pareto_plotted.push((i, pt));
            if !c.feasible {
                infeas_pts.push(pt);
            }
            if self.pareto_mask[i] {
                pareto_pts.push(pt);
            } else if c.feasible {
                feas_dom_pts.push(pt);
            }
        }
        pareto_pts.sort_unstable_by(|a, b| a[0].total_cmp(&b[0]));

        let base_pt: Vec<[f64; 2]> = study
            .baseline_candidate
            .as_ref()
            .and_then(|b| {
                let rx = axis_val(b, self.x_obj);
                let ry = axis_val(b, self.y_obj);
                (rx.is_finite() && ry.is_finite()).then_some(vec![[xs.v(rx), ys.v(ry)]])
            })
            .unwrap_or_default();

        let sel_pt: Vec<[f64; 2]> = study
            .candidates
            .get(active_idx)
            .and_then(|c| {
                let rx = axis_val(c, self.x_obj);
                let ry = axis_val(c, self.y_obj);
                (rx.is_finite() && ry.is_finite()).then_some(vec![[xs.v(rx), ys.v(ry)]])
            })
            .unwrap_or_default();

        // Theme-aware marker colors unified with DesignSpaceView::show_pareto.
        let infeas_col = Color32::from_gray(if dark { 115 } else { 135 });
        let feas_dom_col = theme::accent(dark);
        let pareto_line_col = theme::order_line(dark);
        let pareto_dot_col = theme::order_line(dark);
        let base_col = theme::subassembly(dark);
        let sel_col = theme::error(dark);

        let mut plot = viewkit::with_legend(
            ui,
            viewkit::plot(("topopt_pareto_plot", self.x_obj, self.y_obj, &xs.shown, &ys.shown))
                .height(plot_h),
        );
        if self.reset_plots || self.reset_pareto {
            plot = plot.reset();
        }

        let resp = plot.show(ui, |pu| {
            viewkit::axis_input(pu, [true, true]);
            if !infeas_pts.is_empty() {
                pu.points(
                    Points::new("Infeasible", infeas_pts)
                        .shape(MarkerShape::Circle)
                        .radius(3.4)
                        .color(infeas_col),
                );
            }
            if !feas_dom_pts.is_empty() {
                pu.points(
                    Points::new("Feasible", feas_dom_pts)
                        .shape(MarkerShape::Circle)
                        .radius(4.2)
                        .color(feas_dom_col),
                );
            }
            if pareto_pts.len() >= 2 {
                pu.line(
                    Line::new("Pareto front", pareto_pts.clone())
                        .color(pareto_line_col)
                        .width(2.0),
                );
            }
            if !pareto_pts.is_empty() {
                pu.points(
                    Points::new("Pareto optimal", pareto_pts)
                        .shape(MarkerShape::Circle)
                        .radius(5.4)
                        .color(pareto_dot_col),
                );
            }
            if !base_pt.is_empty() {
                pu.points(
                    Points::new("Baseline", base_pt)
                        .shape(MarkerShape::Asterisk)
                        .radius(7.5)
                        .color(base_col),
                );
            }
            if !sel_pt.is_empty() {
                pu.points(
                    Points::new("Selected", sel_pt)
                        .shape(MarkerShape::Diamond)
                        .radius(8.2)
                        .color(sel_col),
                );
            }
        });

        let frame = *resp.transform.frame();
        // Paint crisp halo around selected candidate so it stands out in dense clouds.
        if let Some(c) = study.candidates.get(active_idx) {
            let rx = axis_val(c, self.x_obj);
            let ry = axis_val(c, self.y_obj);
            if rx.is_finite() && ry.is_finite() {
                let s = resp
                    .transform
                    .position_from_point(&PlotPoint::new(xs.v(rx), ys.v(ry)));
                if frame.contains(s) {
                    ui.painter_at(frame)
                        .circle_stroke(s, 9.5, Stroke::new(1.8, sel_col));
                }
            }
        }

        // Synchronized click-to-select & hover tooltip (single allocation-free pass).
        let ptr = resp.response.hover_pos().filter(|p| frame.contains(*p));
        let nearest = ptr.and_then(|p| {
            pick_nearest_screen_point_iter(
                [p.x, p.y],
                self.pareto_plotted.iter().map(|&(idx, pt)| {
                    let s = resp
                        .transform
                        .position_from_point(&PlotPoint::new(pt[0], pt[1]));
                    (idx, [s.x, s.y])
                }),
                18.0,
            )
        });

        if resp.response.clicked()
            && !resp.response.dragged()
            && let Some(idx) = nearest
        {
            self.selected_idx = Some(idx);
            self.playing = false;
        }

        if let Some(idx) = nearest
            && let Some(p) = ptr
            && let Some(c) = study.candidates.get(idx)
        {
            let is_pareto = self.pareto_mask.get(idx).copied().unwrap_or(false);
            let txt = format_candidate_tooltip(ui.ctx(), study, is_pareto, c);
            viewkit::tip(
                &ui.painter_at(frame.expand(200.0)),
                ui.ctx().content_rect(),
                p,
                &txt,
                dark,
            );
        }

        viewkit::axis_chips(
            ui,
            &resp.response,
            &resp.transform,
            Some((x_name, x_unit)),
            Some((y_name, y_unit)),
        );
    }

    fn show_convergence_plot(
        &mut self,
        ui: &mut egui::Ui,
        study: &TopOptStudyResult,
        active_idx: usize,
        plot_h: f32,
    ) {
        let dark = ui.visuals().dark_mode;
        let (obj0_name, obj0_unit) = study
            .objective_specs
            .first()
            .map(|(n, _, u)| (n.as_str(), u.as_str()))
            .unwrap_or(("Primary objective", ""));

        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Optimization Convergence").strong());
            ui.label(RichText::new(format!("({obj0_name})")).small().weak());
            if icons::tool_button(ui, icons::ui::RESET, 13.0, "Reset convergence plot zoom").clicked() {
                self.reset_conv = true;
            }
        });

        let ys = viewkit::UnitSel::get(ui.ctx(), obj0_unit);
        let pts: Vec<[f64; 2]> = study
            .convergence_best_obj0
            .iter()
            .filter(|(_, y)| y.is_finite())
            .map(|&(ev, y)| [ev as f64, ys.v(y)])
            .collect();

        let base_y = study
            .baseline_candidate
            .as_ref()
            .and_then(|b| b.objectives.first().copied())
            .filter(|v| v.is_finite())
            .map(|v| ys.v(v));

        if pts.is_empty() && base_y.is_none() {
            ui.label(
                RichText::new("No feasible convergence history recorded yet.").weak(),
            );
            return;
        }

        let x_lo = pts
            .first()
            .map(|p| p[0])
            .unwrap_or(1.0)
            .min(1.0);
        let x_hi = pts
            .last()
            .map(|p| p[0])
            .unwrap_or(study.candidates.len().max(1) as f64)
            .max(study.candidates.len().max(1) as f64)
            .max(x_lo + 1.0);

        let curve_col = theme::accent(dark);
        let base_col = theme::subassembly(dark);

        let mut plot = viewkit::with_legend(
            ui,
            viewkit::plot(("topopt_conv_plot", &ys.shown)).height(plot_h),
        );
        if self.reset_plots || self.reset_conv {
            plot = plot.reset();
        }

        let resp = plot.show(ui, |pu| {
            let mut hv = viewkit::Hover::begin(pu, None);
            if let Some(by) = base_y {
                pu.line(
                    Line::new("Baseline", PlotPoints::from(vec![[x_lo, by], [x_hi, by]]))
                        .color(base_col)
                        .width(1.5)
                        .style(LineStyle::dashed_dense()),
                );
            }
            if !pts.is_empty() {
                hv.line(
                    pu,
                    "Best feasible",
                    curve_col,
                    2.2,
                    LineStyle::Solid,
                    &ys.shown,
                    pts.clone(),
                );
                pu.points(Points::new("Improvements", pts).radius(3.2).color(curve_col));
            }
            hv
        });

        // Paint themed vertical marker showing where the selected candidate sits along eval count.
        viewkit::now_line_themed(ui, &resp.transform, (active_idx + 1) as f64);
        resp.inner.paint(ui, &resp.transform, "Evaluation", "");
        viewkit::axis_chips(
            ui,
            &resp.response,
            &resp.transform,
            Some(("Evaluation", "")),
            Some((obj0_name, obj0_unit)),
        );
    }

    fn show_constraints_and_actions(
        &mut self,
        ui: &mut egui::Ui,
        study: &TopOptStudyResult,
        active_idx: usize,
    ) -> Option<TopOptViewAction> {
        let dark = ui.visuals().dark_mode;
        let cand = &study.candidates[active_idx];
        let mut action: Option<TopOptViewAction> = None;

        let n_viol = cand.constraints.iter().filter(|c| !c.is_feasible()).count();
        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new(format!("Constraint Margins (Candidate #{})", cand.id)).strong(),
            );
            if cand.constraints.is_empty() {
                ui.label(RichText::new("unconstrained").small().weak());
            } else if n_viol == 0 {
                ui.colored_label(
                    theme::success(dark),
                    RichText::new(format!("all {} satisfied", cand.constraints.len())).small(),
                );
            } else {
                ui.colored_label(
                    theme::error(dark),
                    RichText::new(format!("{n_viol} / {} violated", cand.constraints.len())).small(),
                );
            }
        });

        let order = sorted_constraint_indices(&cand.constraints);
        let max_scroll_h = (ui.available_height() - 42.0).clamp(64.0, 155.0);
        egui::Frame::NONE
            .fill(theme::card_fill(dark, false))
            .stroke(Stroke::new(1.0, theme::card_stroke(dark)))
            .corner_radius(CornerRadius::same(6))
            .inner_margin(egui::Margin::symmetric(8, 6))
            .show(ui, |ui| {
                if order.is_empty() {
                    ui.label(RichText::new("No scalar constraints recorded for this candidate.").small().weak());
                } else {
                    egui::ScrollArea::vertical()
                        .id_salt("topopt_constraint_scroll")
                        .max_height(max_scroll_h)
                        .show(ui, |ui| {
                            for ci in order {
                                draw_constraint_margin_row(ui, &cand.constraints[ci], dark);
                            }
                        });
                }
            });

        ui.add_space(6.0);

        // Compact Export, CAD Promotion, and Verification Action Bar.
        let snap = cand.snapshot.as_ref();
        let has_snap = snap.is_some();
        let has_grid = snap.is_some_and(|s| {
            s.grid_nx >= 2 && s.grid_ny >= 2 && s.primary_field.len() == s.grid_nx * s.grid_ny
        });
        let can_export_3d = snap.is_some_and(|s| {
            s.mesh_3d
                .as_ref()
                .is_some_and(|m| !m.verts.is_empty() && !m.tris.is_empty())
                || !s.contours.is_empty()
                || has_grid
        });
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 5.0;
            if ui
                .add_enabled(has_snap, egui::Button::new("STEP"))
                .on_hover_text("Export exact B-Rep CAD geometry to STEP (AP214/AP242)")
                .clicked()
            {
                action = Some(TopOptViewAction::ExportStep(active_idx));
            }
            if ui
                .add_enabled(can_export_3d, egui::Button::new("STL"))
                .on_hover_text("Export 3D or extruded 2D surface mesh to binary STL")
                .clicked()
            {
                action = Some(TopOptViewAction::ExportStl(active_idx));
            }
            if ui
                .add_enabled(can_export_3d, egui::Button::new("3MF"))
                .on_hover_text("Export 3D or extruded 2D surface mesh to OPC-ZIP 3MF (mm)")
                .clicked()
            {
                action = Some(TopOptViewAction::Export3mf(active_idx));
            }
            if ui
                .add_enabled(can_export_3d, egui::Button::new("GLB"))
                .on_hover_text("Export 3D or extruded 2D mesh (with scalar colors when present) to binary glTF (GLB)")
                .clicked()
            {
                action = Some(TopOptViewAction::ExportGlb(active_idx));
            }
            if ui
                .add_enabled(has_snap, egui::Button::new("DXF"))
                .on_hover_text("Export cleaned 2D contour profile to millimeter DXF")
                .clicked()
            {
                action = Some(TopOptViewAction::ExportDxf(active_idx));
            }
            if ui
                .add_enabled(has_grid, egui::Button::new("VTU"))
                .on_hover_text("Export 2D multiphysics scalar field snapshot to VTU")
                .clicked()
            {
                action = Some(TopOptViewAction::ExportVtu(active_idx));
            }
            ui.separator();
            if ui
                .add_enabled(can_export_3d, egui::Button::new("Send to CAD"))
                .on_hover_text("Promote this topology candidate into a CAD assembly in the active project")
                .clicked()
            {
                action = Some(TopOptViewAction::PromoteToCad(active_idx));
            }
            let acc_bg = theme::solid_accent_bg(dark);
            let acc_ink = theme::on_solid(acc_bg);
            let hf_btn = egui::Button::new((
                icons::atom_colored(icons::ui::PLAY, 14.0, acc_ink),
                RichText::new("Verify Hi-Fi").color(acc_ink).strong(),
            ))
            .fill(acc_bg);
            if ui
                .add(hf_btn)
                .on_hover_text(
                    "Run quantitative geometry, wall-thickness DFM, CAD physics, and high-fidelity verification",
                )
                .clicked()
            {
                action = Some(TopOptViewAction::RunHighFidelity(active_idx));
            }
        });

        action
    }
}

// =============================================================================
// Pure-Rust Helpers (UI Widgets, Color Ramps, Contour Styling, Picking, Deltas)
// =============================================================================

fn paint_contour_poly(
    painter: &egui::Painter,
    poly: &ContourPoly,
    has_grid: bool,
    dark: bool,
    world_to_screen: &impl Fn(f64, f64) -> Pos2,
) {
    if poly.pts.len() < 2 {
        return;
    }
    let style = contour_region_style(&poly.region, dark);
    let mut screen_pts = Vec::with_capacity(poly.pts.len());
    for p in &poly.pts {
        if p[0].is_finite() && p[1].is_finite() {
            screen_pts.push(world_to_screen(p[0], p[1]));
        }
    }
    if screen_pts.len() < 2 {
        return;
    }
    // Contrast halo behind thin contour lines when drawn over bright heatmaps.
    // Paint halo segments directly to avoid cloning `screen_pts` per contour every frame.
    if has_grid {
        let halo_col = if dark {
            Color32::from_rgba_unmultiplied(10, 12, 16, 150)
        } else {
            Color32::from_rgba_unmultiplied(255, 255, 255, 165)
        };
        let halo_stroke = Stroke::new(style.width + 1.8, halo_col);
        for seg in screen_pts.windows(2) {
            painter.line_segment([seg[0], seg[1]], halo_stroke);
        }
        if poly.closed && screen_pts.len() >= 3 {
            painter.line_segment(
                [screen_pts[screen_pts.len() - 1], screen_pts[0]],
                halo_stroke,
            );
        }
    }
    let stroke = Stroke::new(style.width, style.stroke);
    painter.add(if poly.closed {
        PathShape::closed_line(screen_pts, stroke)
    } else {
        PathShape::line(screen_pts, stroke)
    });
}

#[allow(clippy::too_many_arguments)]
fn paint_annotation_2d(
    painter: &egui::Painter,
    ann: &TopOptAnnotation2D,
    draw_rect: Rect,
    scale: f64,
    wx: f64,
    wy: f64,
    dark: bool,
    world_to_screen: &impl Fn(f64, f64) -> Pos2,
) {
    let (_, tc, _) = viewkit::theme(dark);
    let halo_col = if dark {
        Color32::from_rgba_unmultiplied(12, 15, 20, 175)
    } else {
        Color32::from_rgba_unmultiplied(255, 255, 255, 190)
    };
    let paint_label_pill = |pos: Pos2, align: Align2, text: &str, col: Color32| {
        if text.trim().is_empty() {
            return;
        }
        let g = painter.layout_no_wrap(text.to_string(), FontId::proportional(theme::FONT_MIN), col);
        let size = g.size() + Vec2::new(8.0, 3.0);
        let min = match align {
            Align2::CENTER_CENTER => pos - size * 0.5,
            Align2::LEFT_CENTER => Pos2::new(pos.x, pos.y - size.y * 0.5),
            Align2::RIGHT_CENTER => Pos2::new(pos.x - size.x, pos.y - size.y * 0.5),
            Align2::CENTER_BOTTOM => Pos2::new(pos.x - size.x * 0.5, pos.y - size.y),
            Align2::CENTER_TOP => Pos2::new(pos.x - size.x * 0.5, pos.y),
            _ => pos,
        };
        let pill = Rect::from_min_size(min, size);
        painter.rect_filled(pill, CornerRadius::same(3), theme::scrim_fill(dark));
        painter.galley(pill.min + Vec2::new(4.0, 1.5), g, col);
    };

    match ann {
        TopOptAnnotation2D::FixedEdge { a, b, label } => {
            if !a[0].is_finite() || !a[1].is_finite() || !b[0].is_finite() || !b[1].is_finite() {
                return;
            }
            let pa = world_to_screen(a[0], a[1]);
            let pb = world_to_screen(b[0], b[1]);
            let d = pb - pa;
            let len = d.length();
            if len < 1.0 {
                return;
            }
            let col = if dark {
                Color32::from_rgb(80, 165, 245)
            } else {
                Color32::from_rgb(24, 92, 185)
            };
            painter.line_segment([pa, pb], Stroke::new(4.4, halo_col));
            painter.line_segment([pa, pb], Stroke::new(2.6, col));

            // Hatched structural ground ticks along the edge.
            let t_dir = d / len;
            let mut n_dir = Vec2::new(-t_dir.y, t_dir.x);
            let mid = pa + d * 0.5;
            if (mid + n_dir - draw_rect.center()).length_sq()
                < (mid - n_dir - draw_rect.center()).length_sq()
            {
                n_dir = -n_dir;
            }
            let hatch_dir = (n_dir * 0.78 - t_dir * 0.62).normalized() * 7.5;
            let n_ticks = ((len / 7.5).floor() as usize).clamp(2, 32);
            for k in 0..=n_ticks {
                let frac = k as f32 / n_ticks as f32;
                let base = pa + d * frac;
                painter.line_segment([base, base + hatch_dir], Stroke::new(1.4, col));
            }
            paint_label_pill(mid + n_dir * 14.0, Align2::CENTER_CENTER, label, col);
        }
        TopOptAnnotation2D::ForceArrow { origin, dir, label } => {
            if !origin[0].is_finite()
                || !origin[1].is_finite()
                || !dir[0].is_finite()
                || !dir[1].is_finite()
            {
                return;
            }
            let p0 = world_to_screen(origin[0], origin[1]);
            let s_dx = (dir[0] / wx) as f32 * draw_rect.width();
            let s_dy = -(dir[1] / wy) as f32 * draw_rect.height();
            let s_vec = Vec2::new(s_dx, s_dy);
            let s_len = s_vec.length();
            if s_len < 1e-6 {
                return;
            }
            let u = s_vec / s_len;
            let arrow_len = s_len.clamp(28.0, 48.0);
            let tip = p0 + u * arrow_len;
            let col = if dark {
                Color32::from_rgb(255, 108, 66)
            } else {
                Color32::from_rgb(208, 52, 22)
            };
            painter.circle_filled(p0, 3.4, halo_col);
            painter.circle_filled(p0, 2.3, col);
            painter.line_segment([p0, tip - u * 5.0], Stroke::new(4.2, halo_col));
            viewkit::arrow(painter, p0, tip, col, 2.5, 9.5);
            let lbl_pos = tip + u * 10.0;
            paint_label_pill(lbl_pos, Align2::CENTER_CENTER, label, col);
        }
        TopOptAnnotation2D::PinHole {
            center,
            radius,
            keep_in_radius,
            label,
        } => {
            if !center[0].is_finite() || !center[1].is_finite() || !radius.is_finite() || *radius <= 0.0 {
                return;
            }
            let pc = world_to_screen(center[0], center[1]);
            let r_px = (*radius * scale) as f32;
            let hole_col = tc.gamma_multiply(0.92);
            paint_dashed_circle(painter, pc, r_px.max(3.0), Stroke::new(1.6, hole_col));
            if let Some(kr) = keep_in_radius.filter(|v| v.is_finite() && *v > *radius) {
                let kr_px = (kr * scale) as f32;
                let keep_col = theme::success(dark);
                painter.circle_stroke(pc, kr_px, Stroke::new(1.8, keep_col));
            }
            let ch = (r_px * 0.65).clamp(4.5, 9.0);
            let ch_stroke = Stroke::new(1.1, hole_col.gamma_multiply(0.8));
            painter.line_segment([Pos2::new(pc.x - ch, pc.y), Pos2::new(pc.x + ch, pc.y)], ch_stroke);
            painter.line_segment([Pos2::new(pc.x, pc.y - ch), Pos2::new(pc.x, pc.y + ch)], ch_stroke);
            let lbl_r = keep_in_radius
                .filter(|v| v.is_finite() && *v > *radius)
                .map(|v| (v * scale) as f32)
                .unwrap_or(r_px);
            paint_label_pill(
                Pos2::new(pc.x, pc.y - lbl_r.max(6.0) - 8.0),
                Align2::CENTER_BOTTOM,
                label,
                hole_col,
            );
        }
        TopOptAnnotation2D::SymmetryAxis { a, b, label } => {
            if !a[0].is_finite() || !a[1].is_finite() || !b[0].is_finite() || !b[1].is_finite() {
                return;
            }
            let pa = world_to_screen(a[0], a[1]);
            let pb = world_to_screen(b[0], b[1]);
            let col = if dark {
                Color32::from_rgb(125, 208, 238)
            } else {
                Color32::from_rgb(32, 112, 148)
            };
            paint_dash_dot_line(painter, pa, pb, Stroke::new(1.5, col));
            let mid = pa + (pb - pa) * 0.5;
            paint_label_pill(mid + Vec2::new(0.0, -8.0), Align2::CENTER_BOTTOM, label, col);
        }
        TopOptAnnotation2D::PortZone {
            min,
            max,
            label,
            color,
        } => {
            if !min[0].is_finite() || !min[1].is_finite() || !max[0].is_finite() || !max[1].is_finite() {
                return;
            }
            let p0 = world_to_screen(min[0], max[1]);
            let p1 = world_to_screen(max[0], min[1]);
            let zone = Rect::from_two_pos(p0, p1);
            let base = if color[3] == 0 {
                theme::info(dark)
            } else {
                Color32::from_rgb(color[0], color[1], color[2])
            };
            let fill_alpha = if color[3] == 0 {
                55u8
            } else {
                color[3].clamp(36, 95)
            };
            let fill = Color32::from_rgba_unmultiplied(base.r(), base.g(), base.b(), fill_alpha);
            painter.rect_filled(zone, CornerRadius::same(2), fill);
            painter.rect_stroke(
                zone,
                CornerRadius::same(2),
                Stroke::new(1.6, base),
                StrokeKind::Inside,
            );
            paint_label_pill(zone.center(), Align2::CENTER_CENTER, label, base);
        }
    }
}

fn paint_dashed_circle(painter: &egui::Painter, center: Pos2, radius: f32, stroke: Stroke) {
    let n_seg = ((radius * 0.85).round() as usize).clamp(16, 48);
    let step = std::f32::consts::TAU / n_seg as f32;
    for k in (0..n_seg).step_by(2) {
        let a0 = k as f32 * step;
        let a1 = (k as f32 + 1.0) * step;
        let p0 = Pos2::new(center.x + radius * a0.cos(), center.y + radius * a0.sin());
        let p1 = Pos2::new(center.x + radius * a1.cos(), center.y + radius * a1.sin());
        painter.line_segment([p0, p1], stroke);
    }
}

fn paint_dash_dot_line(painter: &egui::Painter, a: Pos2, b: Pos2, stroke: Stroke) {
    let d = b - a;
    let len = d.length();
    if len < 1.0 {
        return;
    }
    let u = d / len;
    let mut s = 0.0_f32;
    while s < len {
        let dash_end = (s + 10.0).min(len);
        painter.line_segment([a + u * s, a + u * dash_end], stroke);
        let dot_start = dash_end + 4.0;
        if dot_start >= len {
            break;
        }
        let dot_end = (dot_start + 2.2).min(len);
        painter.line_segment([a + u * dot_start, a + u * dot_end], stroke);
        s = dot_end + 4.0;
    }
}

fn volume_field_is_valid(vf: &VolumeField3D) -> bool {
    vf.nx >= 3
        && vf.ny >= 3
        && vf.nz >= 3
        && vf.density.len() == vf.nx.saturating_mul(vf.ny).saturating_mul(vf.nz)
        && vf.spacing.iter().all(|&s| s.is_finite() && s.abs() > 1e-9)
}

fn trilinear_sample_vol_field(vf: &VolumeField3D, vals: &[f32], p: [f64; 3]) -> f32 {
    let sx = (vf.spacing[0] as f64).abs().max(1e-9);
    let sy = (vf.spacing[1] as f64).abs().max(1e-9);
    let sz = (vf.spacing[2] as f64).abs().max(1e-9);
    let fx = ((p[0] - vf.origin[0] as f64) / sx).clamp(0.0, (vf.nx - 1) as f64);
    let fy = ((p[1] - vf.origin[1] as f64) / sy).clamp(0.0, (vf.ny - 1) as f64);
    let fz = ((p[2] - vf.origin[2] as f64) / sz).clamp(0.0, (vf.nz - 1) as f64);
    let ix = (fx.floor() as usize).min(vf.nx - 2);
    let iy = (fy.floor() as usize).min(vf.ny - 2);
    let iz = (fz.floor() as usize).min(vf.nz - 2);
    let tx = (fx - ix as f64) as f32;
    let ty = (fy - iy as f64) as f32;
    let tz = (fz - iz as f64) as f32;
    let idx = |i: usize, j: usize, k: usize| (i * vf.ny + j) * vf.nz + k;
    let c00 = vals[idx(ix, iy, iz)] * (1.0 - tx) + vals[idx(ix + 1, iy, iz)] * tx;
    let c10 = vals[idx(ix, iy + 1, iz)] * (1.0 - tx) + vals[idx(ix + 1, iy + 1, iz)] * tx;
    let c01 = vals[idx(ix, iy, iz + 1)] * (1.0 - tx) + vals[idx(ix + 1, iy, iz + 1)] * tx;
    let c11 = vals[idx(ix, iy + 1, iz + 1)] * (1.0 - tx) + vals[idx(ix + 1, iy + 1, iz + 1)] * tx;
    let c0 = c00 * (1.0 - ty) + c10 * ty;
    let c1 = c01 * (1.0 - ty) + c11 * ty;
    c0 * (1.0 - tz) + c1 * tz
}

/// Extracts a watertight [`SurfaceMeshPreview`] from a 3D [`VolumeField3D`] at iso-threshold
/// `iso` using Marching Tetrahedra ([`extract_surface_3d_from_grid`]) on a 1-voxel exterior-padded
/// [`SdfGrid3D`], mapping any `extra_fields` trilinearly onto the extracted surface vertices.
pub(crate) fn extract_preview_from_volume_field_3d(
    vf: &VolumeField3D,
    iso: f32,
    base_mesh: Option<&SurfaceMeshPreview>,
) -> Option<SurfaceMeshPreview> {
    if !volume_field_is_valid(vf) {
        return None;
    }
    let dx = (vf.spacing[0] as f64).abs();
    let dy = (vf.spacing[1] as f64).abs();
    let dz = (vf.spacing[2] as f64).abs();
    let pnx = vf.nx + 2;
    let pny = vf.ny + 2;
    let pnz = vf.nz + 2;
    let iso64 = iso.clamp(0.05, 0.95) as f64;
    let halo_phi = iso64.max(0.25);
    let mut phi = vec![halo_phi; pnx * pny * pnz];
    for i in 0..vf.nx {
        for j in 0..vf.ny {
            for k in 0..vf.nz {
                let d = vf.density[(i * vf.ny + j) * vf.nz + k];
                let val = if d.is_finite() { iso64 - d as f64 } else { halo_phi };
                phi[((i + 1) * pny + (j + 1)) * pnz + (k + 1)] = val;
            }
        }
    }
    let o = [
        vf.origin[0] as f64 - dx,
        vf.origin[1] as f64 - dy,
        vf.origin[2] as f64 - dz,
    ];
    let grid = SdfGrid3D {
        bbox: [
            o,
            [
                o[0] + (pnx - 1) as f64 * dx,
                o[1] + (pny - 1) as f64 * dy,
                o[2] + (pnz - 1) as f64 * dz,
            ],
        ],
        nx: pnx,
        ny: pny,
        nz: pnz,
        dx,
        dy,
        dz,
        phi,
    };
    let surf = extract_surface_3d_from_grid(&grid, None, 0.0, 0);
    if surf.verts.is_empty() || surf.tris.is_empty() {
        return None;
    }

    let mut fields: BTreeMap<String, (Vec<f32>, String)> = BTreeMap::new();
    for (fname, (vals, unit)) in &vf.extra_fields {
        if vals.len() != vf.density.len() {
            continue;
        }
        let sampled: Vec<f32> = surf
            .verts
            .iter()
            .map(|&p| trilinear_sample_vol_field(vf, vals, p))
            .collect();
        fields.insert(fname.clone(), (sampled, unit.clone()));
    }
    let color = base_mesh.map(|m| m.color).unwrap_or([168, 184, 204, 255]);
    let base_lbl = base_mesh
        .map(|m| m.label.as_str())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("3D Iso-Surface");
    let label = format!("{base_lbl} (iso={iso:.2})");
    Some(build_surface_mesh_preview_multi(&surf, color, label, fields, None))
}

/// Resolves the active 3D per-vertex scalar field `(values, label, unit)` from `mesh.vertex_fields`
/// (matching `selected`, `mesh.scalar_label`, or the first valid entry), gracefully falling back to
/// legacy `mesh.vertex_scalars`.
pub(crate) fn resolve_active_3d_scalars<'a>(
    mesh: &'a SurfaceMeshPreview,
    selected: &str,
) -> Option<(&'a [f32], &'a str, &'a str)> {
    let nv = mesh.verts.len();
    if nv == 0 {
        return None;
    }
    if !mesh.vertex_fields.is_empty() {
        if !selected.is_empty()
            && let Some((k, (vals, unit))) = mesh.vertex_fields.get_key_value(selected)
            && vals.len() == nv
        {
            return Some((vals.as_slice(), k.as_str(), unit.as_str()));
        }
        if !mesh.scalar_label.is_empty()
            && let Some((k, (vals, unit))) = mesh.vertex_fields.get_key_value(&mesh.scalar_label)
            && vals.len() == nv
        {
            return Some((vals.as_slice(), k.as_str(), unit.as_str()));
        }
        if let Some((k, (vals, unit))) = mesh
            .vertex_fields
            .iter()
            .find(|(_, (vals, _))| vals.len() == nv && !vals.is_empty())
        {
            return Some((vals.as_slice(), k.as_str(), unit.as_str()));
        }
    }
    if !mesh.vertex_scalars.is_empty() && mesh.vertex_scalars.len() == nv {
        return Some((
            mesh.vertex_scalars.as_slice(),
            mesh.scalar_label.as_str(),
            mesh.scalar_unit.as_str(),
        ));
    }
    None
}

fn hash_field_key(label: &str, vals: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in label.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h ^= (vals.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    if let Some(&f) = vals.first() {
        h ^= f.to_bits() as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    if let Some(&l) = vals.last() {
        h ^= l.to_bits() as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn paint_wire_box_3d(
    painter: &egui::Painter,
    proj: &viewkit::OrbitProjection,
    center: [f32; 3],
    half_extents: [f32; 3],
    stroke: Stroke,
) -> Option<Pos2> {
    let hx = half_extents[0].abs();
    let hy = half_extents[1].abs();
    let hz = half_extents[2].abs();
    let corners = [
        [center[0] - hx, center[1] - hy, center[2] - hz],
        [center[0] + hx, center[1] - hy, center[2] - hz],
        [center[0] + hx, center[1] + hy, center[2] - hz],
        [center[0] - hx, center[1] + hy, center[2] - hz],
        [center[0] - hx, center[1] - hy, center[2] + hz],
        [center[0] + hx, center[1] - hy, center[2] + hz],
        [center[0] + hx, center[1] + hy, center[2] + hz],
        [center[0] - hx, center[1] + hy, center[2] + hz],
    ];
    let p: [Pos2; 8] = corners.map(|c| {
        let pr = proj.project_clamped(c, 0.25);
        Pos2::new(pr[0], pr[1])
    });
    const EDGES: [(usize, usize); 12] = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ];
    let mut top_pt: Option<Pos2> = None;
    for &(a, b) in &EDGES {
        if p[a].x.is_finite() && p[a].y.is_finite() && p[b].x.is_finite() && p[b].y.is_finite() {
            painter.line_segment([p[a], p[b]], stroke);
            if top_pt.is_none_or(|t| p[a].y < t.y) {
                top_pt = Some(p[a]);
            }
            if top_pt.is_none_or(|t| p[b].y < t.y) {
                top_pt = Some(p[b]);
            }
        }
    }
    top_pt
}

fn paint_annotations_3d(
    painter: &egui::Painter,
    annotations: &[TopOptAnnotation3D],
    proj: &viewkit::OrbitProjection,
    mesh_radius: f32,
    dark: bool,
) {
    let font = FontId::proportional(theme::FONT_MIN);
    let scrim = theme::scrim_fill(dark);
    let halo_col = if dark {
        Color32::from_rgba_unmultiplied(12, 14, 18, 170)
    } else {
        Color32::from_rgba_unmultiplied(250, 250, 252, 195)
    };
    let paint_label = |pos: Pos2, label: &str, col: Color32| {
        if label.trim().is_empty() || !pos.x.is_finite() || !pos.y.is_finite() {
            return;
        }
        let g = painter.layout_no_wrap(label.to_string(), font.clone(), col);
        let size = g.size() + Vec2::new(8.0, 3.0);
        let pill = Rect::from_center_size(pos, size);
        painter.rect_filled(pill, CornerRadius::same(theme::R_SM), scrim);
        painter.galley(pill.min + Vec2::new(4.0, 1.5), g, col);
    };

    let arrow_world_len = (0.30 * mesh_radius).max(1e-4);
    for ann in annotations {
        match ann {
            TopOptAnnotation3D::ForceArrow { origin, dir, label } => {
                let d_unit = normalize3_f32(*dir);
                let tip_w = [
                    origin[0] + d_unit[0] * arrow_world_len,
                    origin[1] + d_unit[1] * arrow_world_len,
                    origin[2] + d_unit[2] * arrow_world_len,
                ];
                let p0 = proj.project_clamped(*origin, 0.25);
                let p1 = proj.project_clamped(tip_w, 0.25);
                let a = Pos2::new(p0[0], p0[1]);
                let b = Pos2::new(p1[0], p1[1]);
                if !a.x.is_finite() || !a.y.is_finite() || !b.x.is_finite() || !b.y.is_finite() {
                    continue;
                }
                let col = if dark {
                    Color32::from_rgb(252, 92, 82)
                } else {
                    Color32::from_rgb(208, 36, 28)
                };
                painter.circle_filled(a, 3.4, halo_col);
                painter.circle_filled(a, 2.3, col);
                painter.line_segment([a, b], Stroke::new(4.0, halo_col));
                viewkit::arrow(painter, a, b, col, 2.4, 9.5);
                let u = (b - a).normalized();
                paint_label(b + u * 12.0, label, col);
            }
            TopOptAnnotation3D::FixedSupport {
                center,
                half_extents,
                label,
            } => {
                let col = if dark {
                    Color32::from_rgb(86, 172, 255)
                } else {
                    Color32::from_rgb(24, 98, 210)
                };
                if let Some(top) =
                    paint_wire_box_3d(painter, proj, *center, *half_extents, Stroke::new(1.5, col))
                {
                    paint_label(top + Vec2::new(0.0, -10.0), label, col);
                }
            }
            TopOptAnnotation3D::KeepZone {
                center,
                half_extents,
                is_void,
                label,
            } => {
                let col = if *is_void {
                    if dark {
                        Color32::from_rgb(248, 178, 64)
                    } else {
                        Color32::from_rgb(186, 108, 12)
                    }
                } else if dark {
                    Color32::from_rgb(84, 218, 132)
                } else {
                    Color32::from_rgb(24, 142, 68)
                };
                if let Some(top) =
                    paint_wire_box_3d(painter, proj, *center, *half_extents, Stroke::new(1.4, col))
                {
                    paint_label(top + Vec2::new(0.0, -10.0), label, col);
                }
            }
            TopOptAnnotation3D::CylinderAxis {
                origin,
                axis,
                radius,
                length,
                label,
            } => {
                let u = normalize3_f32(*axis);
                let hl = 0.5 * length.abs().max(1e-4);
                let a_w = [
                    origin[0] - u[0] * hl,
                    origin[1] - u[1] * hl,
                    origin[2] - u[2] * hl,
                ];
                let b_w = [
                    origin[0] + u[0] * hl,
                    origin[1] + u[1] * hl,
                    origin[2] + u[2] * hl,
                ];
                let pa_p = proj.project_clamped(a_w, 0.25);
                let pb_p = proj.project_clamped(b_w, 0.25);
                let pa = Pos2::new(pa_p[0], pa_p[1]);
                let pb = Pos2::new(pb_p[0], pb_p[1]);
                let col = if dark {
                    Color32::from_rgb(72, 224, 240)
                } else {
                    Color32::from_rgb(10, 144, 168)
                };
                if pa.x.is_finite() && pa.y.is_finite() && pb.x.is_finite() && pb.y.is_finite() {
                    paint_dash_dot_line(painter, pa, pb, Stroke::new(1.6, col));
                }
                let r = radius.abs();
                if r > 1e-6 {
                    // Construct orthonormal frame (e1, e2) perpendicular to cylinder axis `u`.
                    let ref_v = if u[2].abs() < 0.9 {
                        [0.0_f32, 0.0, 1.0]
                    } else {
                        [1.0_f32, 0.0, 0.0]
                    };
                    let e1 = normalize3_f32(cross3_f32(u, ref_v));
                    let e2 = normalize3_f32(cross3_f32(u, e1));
                    const N_SEG: usize = 24;
                    let ring_stroke = Stroke::new(1.2, col.gamma_multiply(0.85));
                    for end_c in [a_w, b_w] {
                        let mut prev: Option<Pos2> = None;
                        let mut first: Option<Pos2> = None;
                        for s in 0..N_SEG {
                            let ang = std::f32::consts::TAU * (s as f32) / (N_SEG as f32);
                            let (sa, ca) = ang.sin_cos();
                            let pt = [
                                end_c[0] + r * (ca * e1[0] + sa * e2[0]),
                                end_c[1] + r * (ca * e1[1] + sa * e2[1]),
                                end_c[2] + r * (ca * e1[2] + sa * e2[2]),
                            ];
                            let pr = proj.project_clamped(pt, 0.25);
                            let pos = Pos2::new(pr[0], pr[1]);
                            if let Some(p_prev) = prev {
                                painter.line_segment([p_prev, pos], ring_stroke);
                            } else {
                                first = Some(pos);
                            }
                            prev = Some(pos);
                        }
                        if let (Some(p_last), Some(p_first)) = (prev, first) {
                            painter.line_segment([p_last, p_first], ring_stroke);
                        }
                    }
                }
                let mid = pa + (pb - pa) * 0.5;
                paint_label(mid + Vec2::new(0.0, -10.0), label, col);
            }
        }
    }
}

fn study_prefers_3d(study: &TopOptStudyResult, selected_idx: Option<usize>) -> bool {
    let snap_has_3d = |s: &TopologySnapshot| {
        s.mesh_3d
            .as_ref()
            .is_some_and(|m| !m.verts.is_empty() && !m.tris.is_empty())
            || s.volume_field_3d.as_ref().is_some_and(volume_field_is_valid)
    };
    let selected_has = selected_idx
        .and_then(|i| study.candidates.get(i))
        .and_then(|c| c.snapshot.as_ref())
        .is_some_and(snap_has_3d);
    selected_has
        || study
            .candidates
            .iter()
            .any(|c| c.snapshot.as_ref().is_some_and(snap_has_3d))
}

/// 3D orbit camera state for inspecting [`SurfaceMeshPreview`] geometry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct OrbitCam3D {
    pub yaw: f32,
    pub pitch: f32,
    pub zoom: f32,
}

impl OrbitCam3D {
    /// Returns orthonormal right-handed camera basis `(right, up, eye_dir)` in Z-up world coordinates,
    /// where `eye_dir` points from the model origin toward the camera (`right × up = eye_dir`).
    pub(crate) fn basis(&self) -> ([f32; 3], [f32; 3], [f32; 3]) {
        viewkit::orbit_basis(self.yaw, self.pitch)
    }
}

#[inline]
fn dot3_f32(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3_f32(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn normalize3_f32(v: [f32; 3]) -> [f32; 3] {
    let l = dot3_f32(v, v).sqrt();
    if l > 1e-12 && l.is_finite() {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// Computes an axis-aligned bounding-box center and enclosing sphere radius for a 3D mesh.
pub(crate) fn compute_mesh_bounds(verts: &[[f32; 3]]) -> ([f32; 3], f32) {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for &v in verts {
        if v[0].is_finite() && v[1].is_finite() && v[2].is_finite() {
            for k in 0..3 {
                lo[k] = lo[k].min(v[k]);
                hi[k] = hi[k].max(v[k]);
            }
        }
    }
    if !lo[0].is_finite() {
        return ([0.0, 0.0, 0.0], 1.0);
    }
    let center = [
        0.5 * (lo[0] + hi[0]),
        0.5 * (lo[1] + hi[1]),
        0.5 * (lo[2] + hi[2]),
    ];
    let mut r2 = 0.0_f32;
    for &v in verts {
        if v[0].is_finite() && v[1].is_finite() && v[2].is_finite() {
            let dx = v[0] - center[0];
            let dy = v[1] - center[1];
            let dz = v[2] - center[2];
            r2 = r2.max(dx * dx + dy * dy + dz * dz);
        }
    }
    (center, r2.sqrt().max(1e-6))
}

/// Computes the finite `(bbox_min, bbox_max)` axis-aligned extents of 3D mesh vertices.
pub(crate) fn compute_mesh_aabb(verts: &[[f32; 3]]) -> ([f32; 3], [f32; 3]) {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for &v in verts {
        if v[0].is_finite() && v[1].is_finite() && v[2].is_finite() {
            for k in 0..3 {
                lo[k] = lo[k].min(v[k]);
                hi[k] = hi[k].max(v[k]);
            }
        }
    }
    if !lo[0].is_finite() || !hi[0].is_finite() {
        ([0.0; 3], [1.0; 3])
    } else {
        (lo, hi)
    }
}

/// Computes the finite `(z_min, z_max)` span of 3D mesh vertices.
#[cfg(test)]
pub(crate) fn compute_mesh_z_range(verts: &[[f32; 3]]) -> (f32, f32) {
    let mut z_min = f32::INFINITY;
    let mut z_max = f32::NEG_INFINITY;
    for &v in verts {
        if v[2].is_finite() {
            z_min = z_min.min(v[2]);
            z_max = z_max.max(v[2]);
        }
    }
    if !z_min.is_finite() || !z_max.is_finite() {
        (0.0, 1.0)
    } else {
        (z_min, z_max)
    }
}

/// Computes the section clipping cut coordinate `c_min + frac * (c_max - c_min)` along any axis.
#[inline]
pub(crate) fn axis_clip_threshold(c_min: f32, c_max: f32, frac: f32) -> f32 {
    let f = frac.clamp(0.05, 1.0);
    if f >= 1.0 - 1e-6 {
        return f32::INFINITY;
    }
    c_min + f * (c_max - c_min).max(0.0)
}

/// Returns `true` when triangle `tri`'s centroid along `axis` satisfies the clip plane predicate
/// (`coord <= thresh` when `!flip`, or `coord >= thresh` when `flip`).
#[inline]
pub(crate) fn is_tri_kept_by_clip(
    verts: &[[f32; 3]],
    tri: [u32; 3],
    axis: ClipAxis3D,
    thresh: f32,
    flip: bool,
) -> bool {
    if !thresh.is_finite() {
        return true;
    }
    let (Some(&v0), Some(&v1), Some(&v2)) = (
        verts.get(tri[0] as usize),
        verts.get(tri[1] as usize),
        verts.get(tri[2] as usize),
    ) else {
        return false;
    };
    let ax = axis.index();
    let c = (v0[ax] + v1[ax] + v2[ax]) * (1.0 / 3.0);
    if !c.is_finite() {
        return false;
    }
    if flip { c >= thresh } else { c <= thresh }
}

/// Computes the Z-section clipping cut plane `z_min + clip_z_frac * (z_max - z_min)`.
/// At full extent (`clip_z_frac >= 1.0 - 1e-6`), returns `f32::INFINITY` so top-cap triangles at
/// `z = z_max` are never culled by 1-ULP `f32` rounding.
#[cfg(test)]
#[inline]
pub(crate) fn z_clip_threshold(z_min: f32, z_max: f32, clip_z_frac: f32) -> f32 {
    axis_clip_threshold(z_min, z_max, clip_z_frac)
}

/// Returns `true` when triangle `tri`'s Z-centroid lies at or below `z_clip`.
#[cfg(test)]
#[inline]
pub(crate) fn is_tri_below_z_clip(verts: &[[f32; 3]], tri: [u32; 3], z_clip: f32) -> bool {
    is_tri_kept_by_clip(verts, tri, ClipAxis3D::Z, z_clip, false)
}

fn field_min_max_f32(vals: &[f32]) -> (f32, f32) {
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for &v in vals {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    if !lo.is_finite() || !hi.is_finite() {
        (0.0, 1.0)
    } else {
        (lo, hi)
    }
}

/// Averages the finite vertex scalar values at triangle `tri`'s three vertices.
#[inline]
pub(crate) fn tri_average_scalar(vertex_scalars: &[f32], tri: [u32; 3]) -> f32 {
    let mut sum = 0.0_f32;
    let mut cnt = 0.0_f32;
    for idx in tri {
        if let Some(&s) = vertex_scalars.get(idx as usize)
            && s.is_finite()
        {
            sum += s;
            cnt += 1.0;
        }
    }
    if cnt > 0.0 { sum / cnt } else { 0.0 }
}

/// Evaluates the Turbo colormap in sRGB for a scalar value normalized to `[s_min, s_max]`.
#[inline]
pub(crate) fn scalar_to_turbo_rgba(val: f32, s_min: f32, s_max: f32, alpha: u8) -> [u8; 4] {
    let span = s_max - s_min;
    let t = if val.is_finite() && span.abs() > 1e-12 {
        ((val - s_min) / span).clamp(0.0, 1.0)
    } else {
        0.5
    };
    let rgb = omp::colormap::eval_srgb(omp::colormap::Colormap::Turbo, t as f64);
    [
        (rgb[0] * 255.0).round().clamp(0.0, 255.0) as u8,
        (rgb[1] * 255.0).round().clamp(0.0, 255.0) as u8,
        (rgb[2] * 255.0).round().clamp(0.0, 255.0) as u8,
        alpha,
    ]
}

fn format_3d_scalar_title(label: &str, unit: &str) -> String {
    let l = label.trim();
    let u = unit.trim();
    match (l.is_empty(), u.is_empty()) {
        (false, false) => format!("{l} [{u}]"),
        (false, true) => l.to_string(),
        (true, false) => format!("Field [{u}]"),
        (true, true) => "Field".to_string(),
    }
}

/// Averages `vertex_normals` across triangle `tri`'s 3 vertices when valid, falling back to `face_normal`.
pub(crate) fn resolve_tri_normal_3d(
    face_normal: [f32; 3],
    tri: [u32; 3],
    vertex_normals: &[[f32; 3]],
) -> [f32; 3] {
    let mut sum = [0.0_f32; 3];
    let mut valid = 0usize;
    for idx in tri {
        if let Some(&vn) = vertex_normals.get(idx as usize)
            && vn[0].is_finite()
            && vn[1].is_finite()
            && vn[2].is_finite()
            && dot3_f32(vn, vn) > 1e-12
        {
            sum[0] += vn[0];
            sum[1] += vn[1];
            sum[2] += vn[2];
            valid += 1;
        }
    }
    if valid > 0 && dot3_f32(sum, sum) > 1e-12 {
        normalize3_f32(sum)
    } else {
        face_normal
    }
}

#[inline]
fn resolve_vert_normal_3d(
    v_idx: usize,
    fallback: [f32; 3],
    vertex_normals: &[[f32; 3]],
) -> [f32; 3] {
    if let Some(&vn) = vertex_normals.get(v_idx)
        && vn[0].is_finite()
        && vn[1].is_finite()
        && vn[2].is_finite()
    {
        let n2 = dot3_f32(vn, vn);
        if n2 > 1e-12 {
            let inv = 1.0 / n2.sqrt();
            return [vn[0] * inv, vn[1] * inv, vn[2] * inv];
        }
    }
    fallback
}

/// Pre-normalized camera-space key light direction (`normalize([0.45, 0.55, 0.70])`).
const KEY_DIR: [f32; 3] = [0.451_129_23, 0.551_380_2, 0.701_756_6];
/// Pre-normalized camera-space fill light direction (`normalize([-0.65, -0.25, 0.55])`).
const FILL_DIR: [f32; 3] = [-0.732_467, -0.281_718_08, 0.619_779_8];

/// Precomputes unit face normals (aligned 1:1 with `tris`; `[0.0; 3]` for invalid/degenerate faces)
/// and deduplicated canonical undirected mesh edges `[min_idx, max_idx]`.
fn precompute_mesh_topology(
    verts: &[[f32; 3]],
    tris: &[[u32; 3]],
) -> (Vec<[f32; 3]>, Vec<[u32; 2]>) {
    let nv = verts.len();
    let mut face_normals = Vec::with_capacity(tris.len());
    let mut edges = Vec::with_capacity(tris.len() * 3);
    for tri in tris {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        if i0 >= nv || i1 >= nv || i2 >= nv {
            face_normals.push([0.0, 0.0, 0.0]);
            continue;
        }
        let v0 = verts[i0];
        let v1 = verts[i1];
        let v2 = verts[i2];
        let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
        let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
        let n = cross3_f32(e1, e2);
        let n2 = dot3_f32(n, n);
        if n2 <= 1e-24 || !n2.is_finite() {
            face_normals.push([0.0, 0.0, 0.0]);
            continue;
        }
        let inv_l = 1.0 / n2.sqrt();
        face_normals.push([n[0] * inv_l, n[1] * inv_l, n[2] * inv_l]);

        let [a, b, c] = *tri;
        edges.push(if a <= b { [a, b] } else { [b, a] });
        edges.push(if b <= c { [b, c] } else { [c, b] });
        edges.push(if c <= a { [c, a] } else { [a, c] });
    }
    edges.sort_unstable();
    edges.dedup();
    edges.shrink_to_fit();
    (face_normals, edges)
}

/// Projects a world-space 3D vertex into viewport screen coordinates `[screen_x, screen_y, z_cam]`,
/// where larger `z_cam` is closer to the camera for painter's-algorithm depth sorting.
#[cfg(test)]
pub(crate) fn project_point_3d(
    p: [f32; 3],
    center: [f32; 3],
    radius: f32,
    cam: &OrbitCam3D,
    viewport: Rect,
) -> [f32; 3] {
    let inv_r = 1.0 / radius.max(1e-6);
    let half = 0.42 * viewport.width().min(viewport.height()).max(1.0);
    let half_zoom = half * cam.zoom.max(0.05);
    viewkit::OrbitProjection::perspective(
        cam.yaw,
        cam.pitch,
        center,
        inv_r,
        3.2,
        half_zoom,
        viewport.center(),
    )
    .project_clamped(p, 0.25)
}

#[inline]
fn shade_unit_normal_signed_3d(
    unit_normal_world: [f32; 3],
    flip: bool,
    base_rgba: [u8; 4],
    basis: ([f32; 3], [f32; 3], [f32; 3]),
) -> Color32 {
    let (right, up, eye_dir) = basis;
    let s = if flip { -1.0_f32 } else { 1.0_f32 };
    let n_cam = [
        dot3_f32(unit_normal_world, right) * s,
        dot3_f32(unit_normal_world, up) * s,
        dot3_f32(unit_normal_world, eye_dir) * s,
    ];
    let key = dot3_f32(n_cam, KEY_DIR).max(0.0);
    let fill = dot3_f32(n_cam, FILL_DIR).max(0.0);
    let rim = (1.0 - n_cam[2].clamp(0.0, 1.0)).powi(2) * 0.12;
    let lit = (0.22 + 0.68 * key + 0.25 * fill + rim).clamp(0.0, 1.35);

    let (r0, g0, b0, a0) = if base_rgba[3] == 0 {
        (145u8, 175u8, 205u8, 255u8)
    } else {
        (base_rgba[0], base_rgba[1], base_rgba[2], base_rgba[3])
    };
    let scale_c = |c: u8| ((c as f32 * lit).round().clamp(0.0, 255.0)) as u8;
    Color32::from_rgba_unmultiplied(scale_c(r0), scale_c(g0), scale_c(b0), a0)
}

#[inline]
fn shade_unit_normal_3d(
    unit_normal_world: [f32; 3],
    base_rgba: [u8; 4],
    basis: ([f32; 3], [f32; 3], [f32; 3]),
) -> Color32 {
    let flip = dot3_f32(unit_normal_world, basis.2) < 0.0;
    shade_unit_normal_signed_3d(unit_normal_world, flip, base_rgba, basis)
}

/// Computes two-sided Lambert + key/fill/rim shaded color for a triangle face normal in world space.
#[cfg(test)]
pub(crate) fn shade_triangle_3d(
    normal_world: [f32; 3],
    base_rgba: [u8; 4],
    cam: &OrbitCam3D,
) -> Color32 {
    shade_unit_normal_3d(normalize3_f32(normal_world), base_rgba, cam.basis())
}

fn paint_tri_axis_gizmo(
    painter: &egui::Painter,
    origin: Pos2,
    arm_len: f32,
    basis: ([f32; 3], [f32; 3], [f32; 3]),
    dark: bool,
) {
    let disc_fill = theme::scrim_fill(dark);
    let disc_stroke = theme::popover_stroke(dark);
    painter.circle_filled(origin, arm_len + 8.0, disc_fill);
    painter.circle_stroke(origin, arm_len + 8.0, Stroke::new(1.0, disc_stroke));

    let (right, up, eye_dir) = basis;
    let axes = [
        ([1.0_f32, 0.0, 0.0], "X", theme::vp_axis(0, dark)),
        ([0.0_f32, 1.0, 0.0], "Y", theme::vp_axis(1, dark)),
        ([0.0_f32, 0.0, 1.0], "Z", theme::vp_axis(2, dark)),
    ];
    let mut drawn = axes.map(|(axis, lbl, col)| {
        let x = dot3_f32(axis, right);
        let y = dot3_f32(axis, up);
        let z = dot3_f32(axis, eye_dir);
        let tip = Pos2::new(origin.x + x * arm_len, origin.y - y * arm_len);
        (z, tip, lbl, col)
    });
    drawn.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

    for (z, tip, lbl, col) in drawn {
        let alpha_col = if z < -0.15 {
            col.gamma_multiply(0.55)
        } else {
            col
        };
        painter.line_segment([origin, tip], Stroke::new(1.8, alpha_col));
        painter.circle_filled(tip, 2.3, alpha_col);
        let dir = (tip - origin).normalized();
        let lbl_pos = tip + dir * 7.5;
        painter.text(
            lbl_pos,
            Align2::CENTER_CENTER,
            lbl,
            FontId::proportional(theme::FONT_MIN),
            alpha_col,
        );
    }
}

fn default_candidate_index(study: &TopOptStudyResult) -> Option<usize> {
    if study.candidates.is_empty() {
        return None;
    }
    study
        .best_feasible_index
        .filter(|&i| i < study.candidates.len())
        .or_else(|| {
            study
                .pareto_indices
                .first()
                .copied()
                .filter(|&i| i < study.candidates.len())
        })
        .or_else(|| study.candidates.len().checked_sub(1))
}

fn kpi_pill(ui: &mut egui::Ui, dark: bool, text: &str, color: Option<Color32>, hover: &str) {
    let base_fill = if dark {
        Color32::from_gray(42)
    } else {
        Color32::from_gray(238)
    };
    let stroke_col = color
        .map(|c| c.gamma_multiply(0.55))
        .unwrap_or_else(|| theme::card_stroke(dark));
    let resp = egui::Frame::NONE
        .fill(base_fill)
        .stroke(Stroke::new(1.0, stroke_col))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(egui::Margin::symmetric(7, 3))
        .show(ui, |ui| {
            let mut rt = RichText::new(text).small();
            if let Some(c) = color {
                rt = rt.color(c).strong();
            }
            ui.label(rt);
        })
        .response;
    if !hover.is_empty() {
        resp.on_hover_text(hover);
    }
}

fn draw_constraint_margin_row(ui: &mut egui::Ui, c: &ConstraintMargin, dark: bool) {
    let feasible = c.is_feasible();
    let bar_col = if feasible {
        theme::success(dark)
    } else {
        theme::error(dark)
    };
    let frac = constraint_bar_fraction(c);

    ui.horizontal_wrapped(|ui| {
        let avail_w = ui.available_width();
        let name_w = (avail_w * 0.34).clamp(84.0, 160.0);
        ui.allocate_ui_with_layout(
            Vec2::new(name_w, 18.0),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.add(egui::Label::new(RichText::new(&c.name).small().strong()).truncate())
                    .on_hover_text(format!(
                        "{}: measured {} vs limit {} (violation {})",
                        c.name,
                        fmt_unit(c.measured, &c.unit),
                        fmt_unit(c.limit, &c.unit),
                        fmt_unit(c.violation, &c.unit)
                    ));
            },
        );

        // Compact horizontal margin / violation bar.
        let bar_w = (avail_w - name_w - 155.0).clamp(56.0, 160.0);
        let (bar_rect, _) = ui.allocate_exact_size(Vec2::new(bar_w, 12.0), egui::Sense::hover());
        let p = ui.painter_at(bar_rect);
        let track_col = if dark {
            Color32::from_gray(46)
        } else {
            Color32::from_gray(225)
        };
        p.rect_filled(bar_rect, CornerRadius::same(3), track_col);
        let fill_w = (bar_rect.width() * frac).clamp(3.0, bar_rect.width());
        let fill_rect = Rect::from_min_size(bar_rect.min, Vec2::new(fill_w, bar_rect.height()));
        p.rect_filled(fill_rect, CornerRadius::same(3), bar_col);
        p.rect_stroke(
            bar_rect,
            CornerRadius::same(3),
            Stroke::new(0.8, theme::card_stroke(dark)),
            StrokeKind::Inside,
        );

        let status_txt = if feasible {
            format!(
                "{} / {} (+{})",
                fmt_unit(c.measured, &c.unit),
                fmt_unit(c.limit, &c.unit),
                fmt_unit(-c.violation, &c.unit)
            )
        } else {
            format!(
                "{} / {} (viol +{})",
                fmt_unit(c.measured, &c.unit),
                fmt_unit(c.limit, &c.unit),
                fmt_unit(c.violation, &c.unit)
            )
        };
        ui.label(RichText::new(status_txt).small().color(bar_col));
    });
}

/// Computes normalized fill fraction `[0.06, 1.0]` for a [`ConstraintMargin`] bar.
///
/// Feasible bars represent relative headroom `(-violation) / scale`; violated bars represent
/// relative violation severity `violation / scale`.
pub(crate) fn constraint_bar_fraction(c: &ConstraintMargin) -> f32 {
    if !c.violation.is_finite() {
        return 1.0;
    }
    let scale = c
        .limit
        .abs()
        .max(c.measured.abs())
        .max(c.violation.abs())
        .max(1e-6);
    if c.is_feasible() {
        let headroom = (-c.violation / scale).clamp(0.0, 1.0) as f32;
        (0.08 + 0.92 * headroom).clamp(0.08, 1.0)
    } else {
        let sev = (c.violation / scale).clamp(0.0, 1.0) as f32;
        (0.15 + 0.85 * sev).clamp(0.15, 1.0)
    }
}

/// Returns indices into `constraints` sorted most-binding first:
/// highest positive violation first, then tightest feasible constraints (violation nearest `0`),
/// breaking ties alphabetically by constraint name.
pub(crate) fn sorted_constraint_indices(constraints: &[ConstraintMargin]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..constraints.len()).collect();
    order.sort_by(|&a, &b| {
        let va = constraints[a].violation;
        let vb = constraints[b].violation;
        let ka = if va.is_finite() { va } else { f64::INFINITY };
        let kb = if vb.is_finite() { vb } else { f64::INFINITY };
        kb.total_cmp(&ka)
            .then_with(|| constraints[a].name.cmp(&constraints[b].name))
    });
    order
}

/// Formatted single-objective baseline-vs-best comparison pill segment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ObjectiveDelta {
    pub text: String,
    /// `Some(true)` = improved, `Some(false)` = regressed, `None` = unchanged or non-finite.
    pub improved: Option<bool>,
}

/// Formats a single baseline-vs-best objective comparison string.
///
/// * Percentage units (`"%"`) report signed percentage-point deltas (`+0.6 pp`).
/// * All other units report relative percent change (`-13.6%`) when `|base| > 1e-12`, or an
///   absolute signed delta otherwise.
pub(crate) fn format_objective_delta(
    name: &str,
    unit: &str,
    minimize: bool,
    base: f64,
    best: f64,
) -> ObjectiveDelta {
    if !base.is_finite() || !best.is_finite() {
        return ObjectiveDelta {
            text: format!("{name}: –"),
            improved: None,
        };
    }
    let diff = best - base;
    let improved = if diff.abs() <= 1e-12 * base.abs().max(1.0) {
        None
    } else if minimize {
        Some(diff < 0.0)
    } else {
        Some(diff > 0.0)
    };

    let sign = if diff > 0.0 { "+" } else { "" };
    let u_trim = unit.trim();
    let delta_str = if u_trim == "%" {
        format!("{sign}{} pp", fmt2(diff))
    } else if base.abs() > 1e-12 {
        let rel_pct = 100.0 * diff / base.abs();
        let rsign = if rel_pct > 0.0 { "+" } else { "" };
        format!("{rsign}{}%", fmt2(rel_pct))
    } else {
        format!("{sign}{}", fmt_unit(diff, unit))
    };

    let base_str = fmt_unit(base, unit);
    let best_str = fmt_unit(best, unit);
    let text = format!("{name}: {base_str} -> {best_str} ({delta_str})");
    ObjectiveDelta { text, improved }
}

fn format_study_deltas(
    study: &TopOptStudyResult,
    base: &TopOptCandidate,
    best: &TopOptCandidate,
) -> Vec<ObjectiveDelta> {
    study
        .objective_specs
        .iter()
        .enumerate()
        .filter_map(|(k, (name, minimize, unit))| {
            let b0 = base.objectives.get(k).copied()?;
            let b1 = best.objectives.get(k).copied()?;
            (b0.is_finite() && b1.is_finite())
                .then(|| format_objective_delta(name, unit, *minimize, b0, b1))
        })
        .collect()
}

/// Formats the stage cascade funnel telemetry line showing early-exit compute savings.
pub(crate) fn format_stage_cascade_funnel(eval_counts: &[usize], pass_counts: &[usize]) -> String {
    if eval_counts.is_empty() {
        return String::new();
    }
    let parts: Vec<String> = eval_counts
        .iter()
        .enumerate()
        .map(|(s, &n)| {
            if let Some(&p) = pass_counts.get(s) {
                format!("Stage {s}: {n} ({p} pass)")
            } else {
                format!("Stage {s}: {n}")
            }
        })
        .collect();
    let mut line = parts.join("  →  ");
    if eval_counts.len() >= 2 && eval_counts[0] > 0 {
        let first = eval_counts[0] as f64;
        let last = *eval_counts.last().unwrap_or(&0) as f64;
        let saved_pct = ((1.0 - last / first) * 100.0).clamp(0.0, 100.0);
        if saved_pct > 0.05 {
            line.push_str(&format!("  ({}% gated before final stage)", fmt2(saved_pct)));
        }
    }
    line
}

fn format_uq_tooltip(study: &TopOptStudyResult, uq: &ToleranceUqReport) -> String {
    let mut lines = vec![
        format!("Tier-3 Manufacturing Tolerance UQ ({} LHS samples)", uq.n_samples),
        format!(
            "Feasibility rate P_feas = {}%  (reliability β = {})",
            fmt2(uq.feasible_rate * 100.0),
            fmt2(uq.reliability_beta)
        ),
    ];
    for (k, (name, _, unit)) in study.objective_specs.iter().enumerate() {
        if let (Some(&m), Some(&s), Some(&p95)) = (
            uq.obj_mean.get(k),
            uq.obj_std.get(k),
            uq.obj_p95.get(k),
        ) {
            lines.push(format!(
                "  {name}: {} ± {} (P95 = {})",
                fmt_unit(m, unit),
                fmt2(s),
                fmt_unit(p95, unit)
            ));
        }
    }
    if !uq.worst_constraint.is_empty() {
        lines.push(format!(
            "  Tightest P95 constraint: {} (viol = {})",
            uq.worst_constraint,
            fmt2(uq.worst_p95_violation)
        ));
    }
    lines.join("\n")
}

fn format_candidate_tooltip(
    ctx: &egui::Context,
    study: &TopOptStudyResult,
    is_pareto: bool,
    c: &TopOptCandidate,
) -> String {
    let mut lines = Vec::new();
    let tag = if is_pareto { " ★ Pareto" } else { "" };
    let feas = if c.feasible { "feasible" } else { "infeasible" };
    lines.push(format!(
        "Candidate #{} ({feas}{tag}, Stage {})",
        c.id, c.highest_stage_reached
    ));
    for (k, (name, _, unit)) in study.objective_specs.iter().enumerate() {
        if let Some(&v) = c.objectives.get(k)
            && v.is_finite()
        {
            let us = viewkit::UnitSel::get(ctx, unit);
            lines.push(format!("  {name}: {}", fmt_unit(us.v(v), &us.shown)));
        }
    }
    if !c.feasible {
        lines.push(format!("  max violation: {}", fmt2(c.max_violation)));
    }
    if c.elapsed_ms > 0.0 {
        lines.push(format!("  eval time: {}", fmt_time(c.elapsed_ms * 1e-3)));
    }
    lines.join("\n")
}

/// Single-pass allocation-free nearest-point picker over any iterator of `(idx, [screen_x, screen_y])`.
fn pick_nearest_screen_point_iter(
    cursor_px: [f32; 2],
    screen_pts: impl IntoIterator<Item = (usize, [f32; 2])>,
    max_dist_px: f32,
) -> Option<usize> {
    if !cursor_px[0].is_finite() || !cursor_px[1].is_finite() || max_dist_px < 0.0 {
        return None;
    }
    let max_d2 = max_dist_px * max_dist_px;
    let mut best: Option<(usize, f32)> = None;
    for (idx, pt) in screen_pts {
        if !pt[0].is_finite() || !pt[1].is_finite() {
            continue;
        }
        let dx = pt[0] - cursor_px[0];
        let dy = pt[1] - cursor_px[1];
        let d2 = dx * dx + dy * dy;
        if d2 <= max_d2 && best.is_none_or(|(_, bd2)| d2 < bd2) {
            best = Some((idx, d2));
        }
    }
    best.map(|(idx, _)| idx)
}

/// Picks the candidate index whose projected screen position is closest to `cursor_px`
/// within `max_dist_px`. Returns `None` if no finite point lies within the radius.
#[cfg(test)]
pub(crate) fn pick_nearest_screen_point(
    cursor_px: [f32; 2],
    screen_pts: &[(usize, [f32; 2])],
    max_dist_px: f32,
) -> Option<usize> {
    pick_nearest_screen_point_iter(cursor_px, screen_pts.iter().copied(), max_dist_px)
}

/// Case-insensitive ASCII substring check with zero heap allocation (`needle_lower` must be lowercase ASCII).
#[inline]
fn contains_ascii_ci(haystack: &str, needle_lower: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle_lower.as_bytes();
    if n.is_empty() {
        return true;
    }
    if n.len() > h.len() {
        return false;
    }
    h.windows(n.len())
        .any(|w| w.iter().zip(n).all(|(&a, &b)| a.to_ascii_lowercase() == b))
}

/// Auto-selects a perceptually suitable color ramp based on the field's name.
pub(crate) fn auto_ramp_for_field(field_key: &str) -> ResolvedRamp {
    if contains_ascii_ci(field_key, "sdf")
        || contains_ascii_ci(field_key, "temp")
        || contains_ascii_ci(field_key, "margin")
        || contains_ascii_ci(field_key, "phi")
        || contains_ascii_ci(field_key, "pressure")
    {
        ResolvedRamp::Coolwarm
    } else if contains_ascii_ci(field_key, "stress")
        || contains_ascii_ci(field_key, "mises")
        || contains_ascii_ci(field_key, "b_mag")
        || contains_ascii_ci(field_key, "flux")
        || contains_ascii_ci(field_key, "vel")
        || contains_ascii_ci(field_key, "loss")
    {
        ResolvedRamp::Plasma
    } else {
        ResolvedRamp::Viridis
    }
}

/// Samples a Viridis, Plasma, or Coolwarm color ramp at normalized `t in [0, 1]`,
/// delegating to the shared [`omp::colormap`] LUTs.
#[allow(dead_code)]
pub(crate) fn sample_ramp(ramp: ResolvedRamp, t: f32) -> Color32 {
    let cmap = match ramp {
        ResolvedRamp::Viridis => omp::colormap::Colormap::Viridis,
        ResolvedRamp::Plasma => omp::colormap::Colormap::Plasma,
        ResolvedRamp::Coolwarm => omp::colormap::Colormap::Coolwarm,
    };
    let [r, g, b] = omp::colormap::eval_rgb(cmap, t as f64);
    Color32::from_rgb(r, g, b)
}

/// Visual stroke styling for an extracted [`ContourPoly`] region.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ContourStyle {
    pub stroke: Color32,
    pub width: f32,
}

/// Maps a semantic region name (case-insensitive substring match) to a crisp contour color.
pub(crate) fn contour_region_style(region: &str, dark: bool) -> ContourStyle {
    if contains_ascii_ci(region, "magnet")
        || region.eq_ignore_ascii_case("pm")
        || contains_ascii_ci(region, "_pm")
    {
        // Violet / magenta for permanent magnets.
        ContourStyle {
            stroke: if dark {
                Color32::from_rgb(225, 95, 245)
            } else {
                Color32::from_rgb(165, 30, 190)
            },
            width: 2.2,
        }
    } else if contains_ascii_ci(region, "rotor")
        || contains_ascii_ci(region, "iron")
        || contains_ascii_ci(region, "steel")
        || contains_ascii_ci(region, "stator")
    {
        // Steel blue-gray for electrical steel / iron laminations.
        ContourStyle {
            stroke: if dark {
                Color32::from_rgb(145, 185, 225)
            } else {
                Color32::from_rgb(55, 90, 130)
            },
            width: 2.0,
        }
    } else if contains_ascii_ci(region, "air")
        || contains_ascii_ci(region, "pocket")
        || contains_ascii_ci(region, "barrier")
        || contains_ascii_ci(region, "void")
    {
        // Dark navy cutout for air pockets & flux barriers.
        ContourStyle {
            stroke: if dark {
                Color32::from_rgb(75, 110, 175)
            } else {
                Color32::from_rgb(20, 38, 82)
            },
            width: 1.8,
        }
    } else if contains_ascii_ci(region, "fluid")
        || contains_ascii_ci(region, "channel")
        || contains_ascii_ci(region, "coolant")
        || contains_ascii_ci(region, "flow")
    {
        // Bright cyan for fluid / cooling channels.
        ContourStyle {
            stroke: if dark {
                Color32::from_rgb(65, 225, 240)
            } else {
                Color32::from_rgb(10, 145, 165)
            },
            width: 2.1,
        }
    } else if contains_ascii_ci(region, "housing")
        || contains_ascii_ci(region, "aluminum")
        || contains_ascii_ci(region, "casing")
        || contains_ascii_ci(region, "gearbox")
    {
        // Aluminum silver for housings / structural shells.
        ContourStyle {
            stroke: if dark {
                Color32::from_rgb(205, 212, 222)
            } else {
                Color32::from_rgb(95, 105, 120)
            },
            width: 2.0,
        }
    } else if contains_ascii_ci(region, "copper")
        || contains_ascii_ci(region, "winding")
        || contains_ascii_ci(region, "coil")
    {
        // Warm copper for windings / coils.
        ContourStyle {
            stroke: if dark {
                Color32::from_rgb(235, 150, 85)
            } else {
                Color32::from_rgb(175, 85, 25)
            },
            width: 2.0,
        }
    } else {
        // Deterministic theme-aware palette fallback for custom regions.
        let hash = region.bytes().fold(0usize, |acc, b| {
            acc.wrapping_mul(31)
                .wrapping_add(b.to_ascii_lowercase() as usize)
        });
        ContourStyle {
            stroke: theme::iface_palette(hash, dark),
            width: 1.9,
        }
    }
}

fn field_min_max(field: &[f64]) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in field {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    if !lo.is_finite() || !hi.is_finite() {
        (0.0, 1.0)
    } else {
        (lo, hi)
    }
}

fn effective_bbox(snap: &TopologySnapshot) -> ([f64; 2], [f64; 2]) {
    let (a, b) = snap.bbox_2d;
    let valid = a[0].is_finite()
        && a[1].is_finite()
        && b[0].is_finite()
        && b[1].is_finite()
        && (b[0] - a[0]).abs() > 1e-12
        && (b[1] - a[1]).abs() > 1e-12;
    if valid {
        (
            [a[0].min(b[0]), a[1].min(b[1])],
            [a[0].max(b[0]), a[1].max(b[1])],
        )
    } else {
        let mut lo = [f64::INFINITY, f64::INFINITY];
        let mut hi = [f64::NEG_INFINITY, f64::NEG_INFINITY];
        for c in &snap.contours {
            for p in &c.pts {
                if p[0].is_finite() && p[1].is_finite() {
                    lo[0] = lo[0].min(p[0]);
                    lo[1] = lo[1].min(p[1]);
                    hi[0] = hi[0].max(p[0]);
                    hi[1] = hi[1].max(p[1]);
                }
            }
        }
        if lo[0].is_finite() && hi[0] > lo[0] && hi[1] > lo[1] {
            (lo, hi)
        } else {
            ([0.0, 0.0], [1.0, 1.0])
        }
    }
}

// =============================================================================
// Unit Tests (Pure-Rust Helpers)
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn color_ramps_clamp_and_produce_distinct_endpoints() {
        for ramp in [
            ResolvedRamp::Viridis,
            ResolvedRamp::Plasma,
            ResolvedRamp::Coolwarm,
        ] {
            let c0 = sample_ramp(ramp, 0.0);
            let cm = sample_ramp(ramp, 0.5);
            let c1 = sample_ramp(ramp, 1.0);
            assert_eq!(sample_ramp(ramp, -2.5), c0);
            assert_eq!(sample_ramp(ramp, 3.0), c1);
            assert_eq!(sample_ramp(ramp, f32::NAN), c0);
            assert_ne!(c0, c1);
            assert_ne!(c0, cm);
        }
        // Coolwarm midpoint should be neutral light gray (R ~= G ~= B).
        let mid = sample_ramp(ResolvedRamp::Coolwarm, 0.5);
        assert!((mid.r() as i32 - mid.g() as i32).abs() <= 2);
        assert!((mid.g() as i32 - mid.b() as i32).abs() <= 2);

        // Auto ramp dispatch covers stress, SDF, and density keys cleanly.
        assert_eq!(auto_ramp_for_field("rotor_sdf_m"), ResolvedRamp::Coolwarm);
        assert_eq!(auto_ramp_for_field("temp_k"), ResolvedRamp::Coolwarm);
        assert_eq!(auto_ramp_for_field("von_mises_mpa"), ResolvedRamp::Plasma);
        assert_eq!(auto_ramp_for_field("b_mag_t"), ResolvedRamp::Plasma);
        assert_eq!(auto_ramp_for_field("fluid_density"), ResolvedRamp::Viridis);
    }

    #[test]
    fn contour_region_colors_distinguish_materials() {
        let iron = contour_region_style("rotor_iron", true);
        let mag = contour_region_style("magnets", true);
        let air = contour_region_style("air_pocket", true);
        let fluid = contour_region_style("cooling_channel", true);
        let housing = contour_region_style("gearbox_housing", true);

        assert_ne!(iron.stroke, mag.stroke);
        assert_ne!(mag.stroke, air.stroke);
        assert_ne!(fluid.stroke, housing.stroke);
        // Magnet should have strong red+blue (violet/magenta), fluid strong green+blue (cyan).
        assert!(mag.stroke.r() > 180 && mag.stroke.b() > 200);
        assert!(fluid.stroke.g() > 180 && fluid.stroke.b() > 200);
    }

    #[test]
    fn pareto_nearest_point_picking_handles_radius_and_nan() {
        let pts = vec![
            (0, [10.0_f32, 20.0]),
            (1, [50.0, 50.0]),
            (2, [54.0, 53.0]),
            (3, [f32::NAN, 50.0]),
        ];
        // Empty input returns None.
        assert_eq!(pick_nearest_screen_point([50.0, 50.0], &[], 18.0), None);
        // Picks exact/closest candidate within 18 px radius.
        assert_eq!(pick_nearest_screen_point([53.0, 52.5], &pts, 18.0), Some(2));
        assert_eq!(pick_nearest_screen_point([49.0, 49.0], &pts, 18.0), Some(1));
        // Returns None when cursor is farther than max_dist_px.
        assert_eq!(pick_nearest_screen_point([200.0, 200.0], &pts, 18.0), None);
        // Non-finite cursor returns None.
        assert_eq!(pick_nearest_screen_point([f32::NAN, 20.0], &pts, 18.0), None);
    }

    #[test]
    fn objective_delta_formatting_handles_percent_and_units() {
        // Minimize mass: 1.62 kg -> 1.4 kg (-13.58%) is an improvement.
        let mass = format_objective_delta("Magnet mass", "kg", true, 1.62, 1.40);
        assert_eq!(mass.improved, Some(true));
        assert!(mass.text.contains("Magnet mass: 1.62 kg -> 1.4 kg"));
        assert!(mass.text.contains("-13.58%"));

        // Maximize efficiency [%]: 95 % -> 95.6 % (+0.6 pp) is an improvement.
        let eff = format_objective_delta("WLTC eff", "%", false, 95.0, 95.6);
        assert_eq!(eff.improved, Some(true));
        assert_eq!(eff.text, "WLTC eff: 95 % -> 95.6 % (+0.6 pp)");

        // Regressing a minimize objective marks improved = Some(false).
        let worse = format_objective_delta("Loss", "W", true, 100.0, 112.0);
        assert_eq!(worse.improved, Some(false));
        assert!(worse.text.contains("+12%"));

        // Zero baseline falls back cleanly to signed absolute delta.
        let zero = format_objective_delta("Residual", "N", true, 0.0, 2.5);
        assert_eq!(zero.improved, Some(false));
        assert!(zero.text.contains("+2.5 N"));
    }

    #[test]
    fn constraints_sort_most_binding_first_and_scale_bars() {
        let cons = vec![
            ConstraintMargin::le("stress_mpa", 240.0, 400.0, "MPa"), // viol = -160 (headroom)
            ConstraintMargin::le("ripple_pct", 8.5, 5.0, "%"),       // viol = +3.5 (violated)
            ConstraintMargin::ge("demag_pct", 11.0, 10.0, "%"),      // viol = -1.0 (tight feasible)
            ConstraintMargin::le("temp_c", 165.0, 150.0, "°C"),      // viol = +15.0 (most violated)
        ];
        let order = sorted_constraint_indices(&cons);
        assert_eq!(order, vec![3, 1, 2, 0]);
        for c in &cons {
            let f = constraint_bar_fraction(c);
            assert!((0.05..=1.0).contains(&f));
        }
    }

    #[test]
    fn stage_cascade_funnel_reports_early_exit_savings() {
        let s = format_stage_cascade_funnel(&[48, 22, 12], &[22, 12, 9]);
        assert!(s.contains("Stage 0: 48 (22 pass)"));
        assert!(s.contains("Stage 1: 22 (12 pass)"));
        assert!(s.contains("Stage 2: 12 (9 pass)"));
        assert!(s.contains("75% gated before final stage"));
    }

    #[test]
    fn orbit_cam_basis_and_projection_preserve_orthonormality_and_depth() {
        let cam = OrbitCam3D {
            yaw: DEFAULT_YAW,
            pitch: DEFAULT_PITCH,
            zoom: 1.0,
        };
        let (r, u, e) = cam.basis();
        assert!((dot3_f32(r, r) - 1.0).abs() < 1e-5);
        assert!((dot3_f32(u, u) - 1.0).abs() < 1e-5);
        assert!((dot3_f32(e, e) - 1.0).abs() < 1e-5);
        assert!(dot3_f32(r, u).abs() < 1e-5);
        assert!(dot3_f32(r, e).abs() < 1e-5);
        assert!(dot3_f32(u, e).abs() < 1e-5);
        // Right-handed frame: right x up == eye_dir.
        let rxu = cross3_f32(r, u);
        for k in 0..3 {
            assert!((rxu[k] - e[k]).abs() < 1e-5);
        }

        let vp = Rect::from_min_size(Pos2::new(0.0, 0.0), Vec2::new(400.0, 300.0));
        // Mesh center projects exactly to viewport center with z_cam = 0.
        let pc = project_point_3d([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], 2.0, &cam, vp);
        assert!((pc[0] - 200.0).abs() < 1e-4);
        assert!((pc[1] - 150.0).abs() < 1e-4);
        assert!(pc[2].abs() < 1e-5);

        // A point shifted toward eye_dir has larger z_cam (closer) than one shifted away.
        let p_near = project_point_3d(
            [1.0 + e[0], 2.0 + e[1], 3.0 + e[2]],
            [1.0, 2.0, 3.0],
            2.0,
            &cam,
            vp,
        );
        let p_far = project_point_3d(
            [1.0 - e[0], 2.0 - e[1], 3.0 - e[2]],
            [1.0, 2.0, 3.0],
            2.0,
            &cam,
            vp,
        );
        assert!(p_near[2] > p_far[2]);

        // Zooming in moves an off-center point further from the viewport center.
        let cam_zoomed = OrbitCam3D { zoom: 2.0, ..cam };
        let p1 = project_point_3d([2.0, 2.0, 3.0], [1.0, 2.0, 3.0], 2.0, &cam, vp);
        let p2 = project_point_3d([2.0, 2.0, 3.0], [1.0, 2.0, 3.0], 2.0, &cam_zoomed, vp);
        let d1 = (p1[0] - 200.0).hypot(p1[1] - 150.0);
        let d2 = (p2[0] - 200.0).hypot(p2[1] - 150.0);
        assert!((d2 / d1 - 2.0).abs() < 1e-4);

        // Mesh bounds auto-center and compute positive radius.
        let (ctr, rad) = compute_mesh_bounds(&[[-1.0, 0.0, 0.0], [3.0, 0.0, 0.0]]);
        assert!((ctr[0] - 1.0).abs() < 1e-5);
        assert!((rad - 2.0).abs() < 1e-5);
    }

    #[test]
    fn triangle_3d_shading_is_two_sided_and_directional() {
        let cam = OrbitCam3D {
            yaw: 0.0,
            pitch: 0.0,
            zoom: 1.0,
        };
        let (right, up, eye) = cam.basis();
        let base = [180u8, 180, 180, 255];
        // Normal pointing directly toward the key light in camera space is brightest.
        let key_cam = normalize3_f32([0.45, 0.55, 0.70]);
        let key_world = [
            key_cam[0] * right[0] + key_cam[1] * up[0] + key_cam[2] * eye[0],
            key_cam[0] * right[1] + key_cam[1] * up[1] + key_cam[2] * eye[1],
            key_cam[0] * right[2] + key_cam[1] * up[2] + key_cam[2] * eye[2],
        ];
        let dark_side_world = [
            -right[0] * 0.1 - up[0] * 0.99,
            -right[1] * 0.1 - up[1] * 0.99,
            -right[2] * 0.1 - up[2] * 0.99,
        ];
        let c_key = shade_triangle_3d(key_world, base, &cam);
        let c_grazing = shade_triangle_3d(dark_side_world, base, &cam);
        assert!(c_key.r() > c_grazing.r());
        // Two-sided illumination: flipping the normal produces the identical shaded color.
        let c_flip = shade_triangle_3d([-key_world[0], -key_world[1], -key_world[2]], base, &cam);
        assert_eq!(c_key, c_flip);
        // Zero-alpha fallback produces a visible non-black metallic tone.
        let c_fallback = shade_triangle_3d(key_world, [0, 0, 0, 0], &cam);
        assert!(c_fallback.a() == 255 && c_fallback.b() > 100);
    }

    #[test]
    fn precomputed_mesh_topology_dedups_edges_and_skips_degenerate_faces() {
        // Unit square split into two triangles sharing diagonal (0, 2), plus one degenerate and one OOB tri.
        let verts = [
            [0.0_f32, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let tris = [
            [0, 1, 2],
            [0, 2, 3],
            [0, 0, 1],  // degenerate
            [0, 1, 99], // out-of-bounds
        ];
        let (normals, edges) = precompute_mesh_topology(&verts, &tris);
        assert_eq!(normals.len(), 4);
        assert!((normals[0][2] - 1.0).abs() < 1e-6);
        assert!((normals[1][2] - 1.0).abs() < 1e-6);
        assert_eq!(normals[2], [0.0, 0.0, 0.0]);
        assert_eq!(normals[3], [0.0, 0.0, 0.0]);
        // Two triangles sharing 1 interior diagonal have 5 unique edges (not 6).
        assert_eq!(edges, vec![[0, 1], [0, 2], [0, 3], [1, 2], [2, 3]]);
    }

    #[test]
    fn hoisted_light_constants_and_ci_helpers_match_reference() {
        let key_ref = normalize3_f32([0.45, 0.55, 0.70]);
        let fill_ref = normalize3_f32([-0.65, -0.25, 0.55]);
        for k in 0..3 {
            assert!((KEY_DIR[k] - key_ref[k]).abs() < 1e-6);
            assert!((FILL_DIR[k] - fill_ref[k]).abs() < 1e-6);
        }

        assert!(contains_ascii_ci("Rotor_Iron", "iron"));
        assert!(contains_ascii_ci("VON_MISES_MPa", "mises"));
        assert!(!contains_ascii_ci("PM", "magnet"));
        assert_eq!(
            contour_region_style("PM", true),
            contour_region_style("pm", true)
        );
        assert_eq!(
            contour_region_style("CustomRegion", false),
            contour_region_style("customregion", false)
        );

        let key = TexCacheKey {
            study_ptr: 42,
            cand_idx: 3,
            cand_id: 7,
            overlay_key: "Primary".to_string(),
            cmap: Colormap::Viridis,
            log_scale: false,
            smooth_texture: true,
            lo_bits: 0.0_f64.to_bits(),
            hi_bits: 1.0_f64.to_bits(),
            nx: 16,
            ny: 16,
            len: 256,
            first_bits: 1,
            last_bits: 2,
        };
        assert!(key.matches(
            42,
            3,
            7,
            "Primary",
            Colormap::Viridis,
            false,
            true,
            0.0_f64.to_bits(),
            1.0_f64.to_bits(),
            16,
            16,
            256,
            1,
            2
        ));
        assert!(!key.matches(
            42,
            3,
            7,
            "Primary",
            Colormap::Viridis,
            false,
            false,
            0.0_f64.to_bits(),
            1.0_f64.to_bits(),
            16,
            16,
            256,
            1,
            2
        ));
        assert!(!key.matches(
            42,
            3,
            7,
            "stress",
            Colormap::Viridis,
            false,
            true,
            0.0_f64.to_bits(),
            1.0_f64.to_bits(),
            16,
            16,
            256,
            1,
            2
        ));
    }

    #[test]
    fn scalar_3d_coloring_smooth_normals_and_z_clipping_behave_consistently() {
        // Two stacked horizontal triangles at z = 0.2 and z = 0.8.
        let verts = [
            [0.0_f32, 0.0, 0.2],
            [1.0, 0.0, 0.2],
            [0.0, 1.0, 0.2],
            [0.0, 0.0, 0.8],
            [1.0, 0.0, 0.8],
            [0.0, 1.0, 0.8],
        ];
        let tri_low = [0u32, 1, 2];
        let tri_high = [3u32, 4, 5];

        let (z_min, z_max) = compute_mesh_z_range(&verts);
        assert!((z_min - 0.2).abs() < 1e-6);
        assert!((z_max - 0.8).abs() < 1e-6);

        // Unclipped (1.0) keeps both triangles; 50% clip (z <= 0.5) culls only the upper triangle.
        let z_full = z_clip_threshold(z_min, z_max, 1.0);
        assert!(is_tri_below_z_clip(&verts, tri_low, z_full));
        assert!(is_tri_below_z_clip(&verts, tri_high, z_full));
        let z_half = z_clip_threshold(z_min, z_max, 0.5);
        assert!((z_half - 0.5).abs() < 1e-6);
        assert!(is_tri_below_z_clip(&verts, tri_low, z_half));
        assert!(!is_tri_below_z_clip(&verts, tri_high, z_half));

        // Smooth vertex-normal averaging overrides flat face normal when present, and falls back when empty.
        let flat_n = [0.0_f32, 0.0, 1.0];
        let vnormals = [
            [0.0_f32, 0.6, 0.8],
            [0.0, 0.6, 0.8],
            [0.0, 0.6, 0.8],
        ];
        let resolved = resolve_tri_normal_3d(flat_n, tri_low, &vnormals);
        assert!((resolved[1] - 0.6).abs() < 1e-5 && (resolved[2] - 0.8).abs() < 1e-5);
        assert_eq!(resolve_tri_normal_3d(flat_n, tri_low, &[]), flat_n);

        // Physics scalar averaging + Turbo colormap shading distinguishes low, mid, and high values.
        let scalars = [10.0_f32, 20.0, 30.0, 180.0, 200.0, 220.0];
        let s_low = tri_average_scalar(&scalars, tri_low);
        let s_high = tri_average_scalar(&scalars, tri_high);
        assert!((s_low - 20.0).abs() < 1e-5);
        assert!((s_high - 200.0).abs() < 1e-5);
        let rgba_low = scalar_to_turbo_rgba(s_low, 10.0, 220.0, 255);
        let rgba_mid = scalar_to_turbo_rgba(115.0, 10.0, 220.0, 255);
        let rgba_high = scalar_to_turbo_rgba(s_high, 10.0, 220.0, 255);
        assert_ne!(rgba_low, rgba_high);
        assert_ne!(rgba_low, rgba_mid);
        // Turbo low is cool blue-dominant; high is warm red-dominant.
        assert!(rgba_low[2] > rgba_low[0]);
        assert!(rgba_high[0] > rgba_high[2]);
        // Shaded scalar color remains visible and respects lighting direction.
        let cam = OrbitCam3D {
            yaw: DEFAULT_YAW,
            pitch: DEFAULT_PITCH,
            zoom: 1.0,
        };
        let shaded_high = shade_triangle_3d(resolved, rgba_high, &cam);
        assert!(shaded_high.r() > shaded_high.b() && shaded_high.a() == 255);
        assert_eq!(format_3d_scalar_title("von Mises", "MPa"), "von Mises [MPa]");
        assert_eq!(format_3d_scalar_title("Density", ""), "Density");
    }

    #[test]
    fn xyz_clip_flip_multifield_switcher_and_live_iso_extraction() {
        // 1. X/Y/Z axis clipping + flip toggle
        let verts = [
            [0.1_f32, 0.2, 0.2],
            [0.2, 0.2, 0.2],
            [0.1, 0.3, 0.2],
            [0.8, 0.8, 0.8],
            [0.9, 0.8, 0.8],
            [0.8, 0.9, 0.8],
        ];
        let (lo, hi) = compute_mesh_aabb(&verts);
        let tx = axis_clip_threshold(lo[0], hi[0], 0.5);
        assert!(is_tri_kept_by_clip(&verts, [0, 1, 2], ClipAxis3D::X, tx, false));
        assert!(!is_tri_kept_by_clip(&verts, [3, 4, 5], ClipAxis3D::X, tx, false));
        assert!(!is_tri_kept_by_clip(&verts, [0, 1, 2], ClipAxis3D::X, tx, true));
        assert!(is_tri_kept_by_clip(&verts, [3, 4, 5], ClipAxis3D::X, tx, true));

        // 2. Multi-field vertex_fields switcher with legacy fallback
        let mut fields = BTreeMap::new();
        fields.insert("Von Mises Stress".to_string(), (vec![100.0; 6], "MPa".to_string()));
        fields.insert("Displacement".to_string(), (vec![0.25; 6], "mm".to_string()));
        let preview = SurfaceMeshPreview {
            verts: verts.to_vec(),
            tris: vec![[0, 1, 2], [3, 4, 5]],
            color: [180, 190, 200, 255],
            label: "Test".to_string(),
            vertex_normals: Vec::new(),
            vertex_scalars: vec![100.0; 6],
            scalar_label: "Von Mises Stress".to_string(),
            scalar_unit: "MPa".to_string(),
            vertex_fields: fields,
        };
        let (vals, lbl, unit) = resolve_active_3d_scalars(&preview, "Displacement").unwrap();
        assert_eq!(lbl, "Displacement");
        assert_eq!(unit, "mm");
        assert!((vals[0] - 0.25).abs() < 1e-6);

        // 3. Live 3D iso-surface extraction from VolumeField3D
        let mut density = vec![0.0_f32; 5 * 5 * 5];
        for i in 1..4 {
            for j in 1..4 {
                for k in 1..4 {
                    density[(i * 5 + j) * 5 + k] = 0.9;
                }
            }
        }
        let mut extra = BTreeMap::new();
        extra.insert("Temperature".to_string(), (vec![320.0_f32; 125], "K".to_string()));
        let vf = VolumeField3D {
            nx: 5,
            ny: 5,
            nz: 5,
            origin: [0.0; 3],
            spacing: [0.01; 3],
            density,
            extra_fields: extra,
        };
        let iso_prev = extract_preview_from_volume_field_3d(&vf, 0.5, None)
            .expect("live iso-surface extraction should produce mesh");
        assert!(!iso_prev.verts.is_empty() && !iso_prev.tris.is_empty());
        assert!(iso_prev.vertex_fields.contains_key("Temperature"));
    }
}
