//! Dedicated Magnetics Viewer (`RTab::Magnetics`) covering all magnetics tiers and study types:
//!
//! * **Tier 0 (0D Reluctance Networks):** Interactive pan/zoom schematic on `MagNetLayout` with
//!   flux-colored routed wires, animated flux dots, recognizable magnetic symbols (`mag_mmf`,
//!   `mag_core`, `mag_reluctance`, `mag_pm`, `mag_flux_probe`, `mag_ground`), live readouts, hover
//!   tooltips, click-to-select, and island branch tables.
//! * **Tier 1 (2D Planar & Axisymmetric FE):** Triangle colormap (linear or log scale), exact
//!   marching-triangles iso-A / iso-(r·A_φ) flux lines, B/H vector arrows, sliding-band rotor /
//!   mover motion, harmonic AC phase animation, probes, hover readout, interactive line profile
//!   cut, and air-gap B_r(θ)/B_θ(θ) + spatial harmonic FFT with THD.
//! * **Tier 2 (3D FE Domains):** Interactive X/Y/Z cross-section cut-plane slicer with exact
//!   tet-plane intersection triangles, in-plane B/H vectors, projected 3D coils and 3D probes,
//!   hover field readout, and 3D spatial line profiles.
//! * **Circuit-Native Magnetic Devices:** Animated cross-sections and live callouts for
//!   `el_solenoid`, `el_saturable_inductor`, `el_transformer`, `el_coupled_inductors`,
//!   `el_inductor`, `el_voice_coil`, and electric machines, plus multi-device summary table.
//! * **Post-Processing Sub-Panels:** Top KPI strip, study-aware `Traces` (Transient / Realtime /
//!   Frequency / DC Sweep / Static / Modal), structured `Quantities` (energy & loss bar breakdown,
//!   windings, regions/branches, forces & torques, magnets, 2D & 3D probes, devices, spectra peaks,
//!   metrics), `B-H & ψ-i` (core hysteresis loop with area + `ψ(i)` and `L_diff(i)`), and
//!   `Profile / Air-Gap`.

use super::icons;
use super::theme as app_theme;
use super::viewkit::{
    self, fmt2, legend_interactive, theme, tip, Cam, ColorScaleCfg, Hover, QSel, Qty, StatRow,
    Trace, UnitSel,
};
use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontId, Margin, Mesh, Pos2, Rect, RichText, Sense, Shape,
    Stroke, StrokeKind, Vec2,
};
use egui_plot::{Bar, BarChart, LineStyle, PlotPoints, Points};
use omp::cfd::viz::QField;
use omp::mag::link::{summarize_case_result, MagCaseFieldSummary};
use omp::mag::viz::{
    BhOperatingSample, CoreBhViz, Mag3dDomainViz, Mag3dFrame, Mag3dViz, MagCoil3dViz,
    MagDeviceFrame, MagDeviceViz, MagDomainViz, MagFrame, MagNetComp, MagRegionKind, MagViz,
    ReluctanceBranchViz,
};
use omp::model::StudyKind;
use omp::run::CaseResult;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::f64::consts::{PI, TAU};
use wbm::render::Colormap;

const MU0: f64 = 4.0 * PI * 1e-7;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum MagField {
    BMag,
    Bx,
    By,
    HMag,
    Hx,
    Hy,
    Az,
    JMag,
    Loss,
    Energy,
}

impl MagField {
    pub const ALL: [MagField; 10] = [
        MagField::BMag,
        MagField::Bx,
        MagField::By,
        MagField::HMag,
        MagField::Hx,
        MagField::Hy,
        MagField::Az,
        MagField::JMag,
        MagField::Loss,
        MagField::Energy,
    ];

    pub fn name(self, axi: bool) -> &'static str {
        match self {
            MagField::BMag => "flux density |B|",
            MagField::Bx => if axi { "radial B_r" } else { "flux density B_x" },
            MagField::By => if axi { "axial B_z" } else { "flux density B_y" },
            MagField::HMag => "magnetic field |H|",
            MagField::Hx => if axi { "radial H_r" } else { "magnetic field H_x" },
            MagField::Hy => if axi { "axial H_z" } else { "magnetic field H_y" },
            MagField::Az => if axi { "flux function r·A_φ" } else { "vector potential A_z" },
            MagField::JMag => if axi { "current density |J_φ|" } else { "current density |J_z|" },
            MagField::Loss => "eddy / core loss density",
            MagField::Energy => "magnetic energy density",
        }
    }

    pub fn unit(self, axi: bool) -> &'static str {
        match self {
            MagField::BMag | MagField::Bx | MagField::By => "T",
            MagField::HMag | MagField::Hx | MagField::Hy => "A/m",
            MagField::Az => if axi { "Wb/(2π)" } else { "Wb/m" },
            MagField::JMag => "A/m²",
            MagField::Loss => "W/m³",
            MagField::Energy => "J/m³",
        }
    }

    pub fn signed(self) -> bool {
        matches!(
            self,
            MagField::Bx | MagField::By | MagField::Hx | MagField::Hy | MagField::Az
        )
    }

    pub fn available(self, fr: &MagFrame) -> bool {
        match self {
            MagField::BMag => !fr.b_mag.is_empty() || (!fr.bx.is_empty() && !fr.by.is_empty()),
            MagField::Bx => !fr.bx.is_empty(),
            MagField::By => !fr.by.is_empty(),
            MagField::HMag => !fr.hx.is_empty() && !fr.hy.is_empty(),
            MagField::Hx => !fr.hx.is_empty(),
            MagField::Hy => !fr.hy.is_empty(),
            MagField::Az => !fr.potential.is_empty(),
            MagField::JMag => !fr.j_mag.is_empty(),
            MagField::Loss => !fr.loss_density.is_empty(),
            MagField::Energy => !fr.energy_density.is_empty(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
enum Mag3dSliceField {
    BMag,
    Bx,
    By,
    Bz,
    HMag,
    Hx,
    Hy,
    Hz,
    JMag,
    Loss,
    Energy,
    Phi,
}

impl Mag3dSliceField {
    const ALL: [Mag3dSliceField; 12] = [
        Mag3dSliceField::BMag,
        Mag3dSliceField::Bx,
        Mag3dSliceField::By,
        Mag3dSliceField::Bz,
        Mag3dSliceField::HMag,
        Mag3dSliceField::Hx,
        Mag3dSliceField::Hy,
        Mag3dSliceField::Hz,
        Mag3dSliceField::JMag,
        Mag3dSliceField::Loss,
        Mag3dSliceField::Energy,
        Mag3dSliceField::Phi,
    ];

    fn name(self) -> &'static str {
        match self {
            Mag3dSliceField::BMag => "flux density |B|",
            Mag3dSliceField::Bx => "flux density B_x",
            Mag3dSliceField::By => "flux density B_y",
            Mag3dSliceField::Bz => "flux density B_z",
            Mag3dSliceField::HMag => "magnetic field |H|",
            Mag3dSliceField::Hx => "magnetic field H_x",
            Mag3dSliceField::Hy => "magnetic field H_y",
            Mag3dSliceField::Hz => "magnetic field H_z",
            Mag3dSliceField::JMag => "current density |J|",
            Mag3dSliceField::Loss => "loss density",
            Mag3dSliceField::Energy => "energy density w_m",
            Mag3dSliceField::Phi => "scalar potential φ",
        }
    }

    fn unit(self) -> &'static str {
        match self {
            Mag3dSliceField::BMag | Mag3dSliceField::Bx | Mag3dSliceField::By | Mag3dSliceField::Bz => "T",
            Mag3dSliceField::HMag | Mag3dSliceField::Hx | Mag3dSliceField::Hy | Mag3dSliceField::Hz => "A/m",
            Mag3dSliceField::JMag => "A/m²",
            Mag3dSliceField::Loss => "W/m³",
            Mag3dSliceField::Energy => "J/m³",
            Mag3dSliceField::Phi => "A",
        }
    }

    fn signed(self) -> bool {
        matches!(
            self,
            Mag3dSliceField::Bx
                | Mag3dSliceField::By
                | Mag3dSliceField::Bz
                | Mag3dSliceField::Hx
                | Mag3dSliceField::Hy
                | Mag3dSliceField::Hz
                | Mag3dSliceField::Phi
        )
    }

    fn qfield(self, fr: &Mag3dFrame) -> &QField {
        match self {
            Mag3dSliceField::BMag => &fr.b_mag,
            Mag3dSliceField::Bx => &fr.bx,
            Mag3dSliceField::By => &fr.by,
            Mag3dSliceField::Bz => &fr.bz,
            Mag3dSliceField::HMag => &fr.h_mag,
            Mag3dSliceField::Hx => &fr.hx,
            Mag3dSliceField::Hy => &fr.hy,
            Mag3dSliceField::Hz => &fr.hz,
            Mag3dSliceField::JMag => &fr.j_mag,
            Mag3dSliceField::Loss => &fr.loss_density,
            Mag3dSliceField::Energy => &fr.energy_density,
            Mag3dSliceField::Phi => &fr.phi,
        }
    }

    fn available(self, fr: &Mag3dFrame) -> bool {
        !self.qfield(fr).is_empty()
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum CanvasMode {
    Field2d,
    Slice3d,
    Net0d,
    Devices,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SubPanel {
    Traces,
    Quantities,
    BhPsi,
    Profile,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum CutOrientation {
    Horizontal,
    Vertical,
    Radial,
    Custom,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum NetColorBy {
    BField,
    Flux,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum BhViewMode {
    BhCurve,
    PsiI,
    Both,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ProfileSubMode {
    AirGap,
    LineCut,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ProfileQty {
    BComp,
    BMag,
    HMag,
    JMag,
}

/// Logical domain entry: either a single `MagDomainViz` or a paired `(stator, rotor)` sliding-band pair.
struct DomainGroup<'a> {
    label: String,
    members: Vec<&'a MagDomainViz>,
    axisymmetric: bool,
}

fn build_groups(mag: &MagViz) -> Vec<DomainGroup<'_>> {
    let mut used = vec![false; mag.domains.len()];
    let mut out = Vec::new();
    for (i, d) in mag.domains.iter().enumerate() {
        if used[i] || d.frames.is_empty() {
            continue;
        }
        used[i] = true;
        if let Some(prefix) = d.comp.strip_suffix(" (stator)") {
            let r_name = format!("{prefix} (rotor)");
            if let Some(j) = mag.domains.iter().position(|x| x.comp == r_name && !x.frames.is_empty()) {
                used[j] = true;
                out.push(DomainGroup {
                    label: prefix.to_string(),
                    members: vec![d, &mag.domains[j]],
                    axisymmetric: d.axisymmetric,
                });
                continue;
            }
        }
        out.push(DomainGroup {
            label: d.comp.clone(),
            members: vec![d],
            axisymmetric: d.axisymmetric,
        });
    }
    out
}

/// Cached world-space contour segments `[[x0, y0], [x1, y1]]` per domain member at one frame.
struct ContourCache {
    key: (usize, usize, usize, usize),
    per_member: Vec<Vec<[[f32; 2]; 2]>>,
}

/// Cached triangle bounding boxes & centroids for fast hover & air-gap sampling.
struct GeomCache {
    key: (usize, usize),
    lo: [f32; 2],
    hi: [f32; 2],
    /// Per member: element centroids `[x, y]` in local coordinates.
    centroids: Vec<Vec<[f32; 2]>>,
    default_gap_r: f64,
}

/// One triangle produced by intersecting a 3D tetrahedron with an axis-aligned cut plane.
struct SliceTri {
    pts: [[f32; 2]; 3],
    val: f32,
    v_vals: Option<[f32; 3]>,
    rid: u32,
    b3: [f32; 3],
    h3: [f32; 3],
    b_mag: f32,
    h_mag: f32,
    j_mag: f32,
    loss: f32,
    energy: f32,
}

/// Cached exact 3D tet-plane intersection triangles and bounds for one slice state.
struct Slice3dCache {
    key: (usize, usize, usize, usize, i32, Mag3dSliceField),
    plane_val: f32,
    u_axis: usize,
    v_axis: usize,
    lo_2d: [f32; 2],
    hi_2d: [f32; 2],
    axis_lo: f32,
    axis_hi: f32,
    tris: Vec<SliceTri>,
    val_lo: f32,
    val_hi: f32,
}

/// Cached `MagCaseFieldSummary` to avoid walking all elements on every frame repaint.
struct SummaryCache {
    key: (usize, usize, usize, usize),
    summary: Option<MagCaseFieldSummary>,
}

/// Compact KPI strip figures at the active frame.
struct KpiData {
    stamp: String,
    peak_b_t: f64,
    stored_energy_j: f64,
    core_loss_w: f64,
    eddy_loss_w: f64,
    copper_loss_w: f64,
    peak_force_n: f64,
    peak_torque_nm: f64,
    min_demag_margin_pct: Option<f64>,
    demagnetized: bool,
}

/// Flux-linkage vs current operating series for the `B-H & ψ-i` panel.
struct PsiISeries {
    comp: String,
    t: Vec<f64>,
    i: Vec<f64>,
    psi: Vec<f64>,
    l_diff: Vec<f64>,
}

pub struct MagView {
    // Active canvas mode & selections
    mode: CanvasMode,
    pub domain: usize,
    domain_3d: usize,
    device_idx: usize,
    selected_comp: Option<String>,

    // 2D field display controls
    pub field: MagField,
    pub cmap: Option<Colormap>,
    pub fixed_range: bool,
    log_scale: bool,
    scale_2d: ColorScaleCfg,
    pub contours: bool,
    pub n_contours: usize,
    pub vectors: bool,
    pub vector_h: bool,
    pub vector_density: usize,
    pub animate_harmonic: bool,
    pub wireframe: bool,
    pub boundaries: bool,
    pub probes: bool,

    // 3D slice display controls
    slice_axis: usize,
    slice_pos: f32,
    slice_field: Mag3dSliceField,
    slice_vectors: bool,
    slice_vector_h: bool,
    slice_vector_density: usize,
    slice_coils: bool,
    slice_probes: bool,
    slice_fixed_range: bool,
    slice_log_scale: bool,
    scale_3d: ColorScaleCfg,

    // 0D schematic controls
    net_color_by: NetColorBy,
    net_dots: bool,
    net_labels: bool,
    net_values: bool,
    scale_0d: ColorScaleCfg,
    cam_0d: Cam,

    // Interactive line profile cut (shared 2D / 3D)
    cut_on: bool,
    cut_orient: CutOrientation,
    cut_frac: f32,
    cut_start: [f32; 2],
    cut_end: [f32; 2],
    cut_init: Option<(usize, usize)>,
    cut_dragging: Option<u8>, // 0 = start, 1 = end
    profile_mode: ProfileSubMode,
    profile_qty: ProfileQty,
    cut3d_horiz: bool,
    cut3d_frac: f32,
    cut3d_custom: bool,
    cut3d_start: [f32; 2],
    cut3d_end: [f32; 2],
    cut3d_dragging: Option<u8>,

    // Bottom sub-panels & pop-out window
    sub_panel: SubPanel,
    quantities_popout: bool,
    pub core_idx: usize,
    psi_idx: usize,
    bh_view_mode: BhViewMode,
    pub gap_radius: f64,
    pub gap_radius_init: Option<(usize, usize)>,
    pub gap_n_pts: usize,

    // Cameras (2D world y-up & 3D slice world y-up)
    pan: Vec2,
    zoom: f32,
    fitted: bool,
    pan_3d: Vec2,
    zoom_3d: f32,
    fitted_3d: bool,

    // Tree selection & caches
    qs: QSel,
    init: Option<(usize, usize)>,
    range_cache: Option<((usize, usize, MagField), (f32, f32))>,
    range3d_cache: Option<((usize, usize, Mag3dSliceField), (f32, f32))>,
    contour_cache: Option<ContourCache>,
    geom_cache: Option<GeomCache>,
    slice3d_cache: Option<Slice3dCache>,
    summary_cache: Option<SummaryCache>,
}

impl Default for MagView {
    fn default() -> Self {
        Self {
            mode: CanvasMode::Field2d,
            domain: 0,
            domain_3d: 0,
            device_idx: 0,
            selected_comp: None,
            field: MagField::BMag,
            cmap: None,
            fixed_range: true,
            log_scale: false,
            scale_2d: ColorScaleCfg { global_range: true, ..ColorScaleCfg::default() },
            contours: true,
            n_contours: 16,
            vectors: true,
            vector_h: false,
            vector_density: 18,
            animate_harmonic: false,
            wireframe: false,
            boundaries: true,
            probes: true,
            slice_axis: 1, // Y-cut (X-Z plane) shows axial Z & radial X nicely (e.g. Helmholtz/solenoids)
            slice_pos: 0.5,
            slice_field: Mag3dSliceField::BMag,
            slice_vectors: true,
            slice_vector_h: false,
            slice_vector_density: 16,
            slice_coils: true,
            slice_probes: true,
            slice_fixed_range: true,
            slice_log_scale: false,
            scale_3d: ColorScaleCfg { global_range: true, ..ColorScaleCfg::default() },
            net_color_by: NetColorBy::BField,
            net_dots: true,
            net_labels: true,
            net_values: true,
            scale_0d: ColorScaleCfg::default(),
            cam_0d: Cam::default(),
            cut_on: false,
            cut_orient: CutOrientation::Horizontal,
            cut_frac: 0.5,
            cut_start: [-0.02, 0.0],
            cut_end: [0.02, 0.0],
            cut_init: None,
            cut_dragging: None,
            profile_mode: ProfileSubMode::AirGap,
            profile_qty: ProfileQty::BComp,
            cut3d_horiz: false, // Vertical on X-Z plane = Z-axis centerline
            cut3d_frac: 0.5,
            cut3d_custom: false,
            cut3d_start: [-0.02, 0.0],
            cut3d_end: [0.02, 0.0],
            cut3d_dragging: None,
            sub_panel: SubPanel::Traces,
            quantities_popout: false,
            core_idx: 0,
            psi_idx: 0,
            bh_view_mode: BhViewMode::Both,
            gap_radius: 0.03,
            gap_radius_init: None,
            gap_n_pts: 180,
            pan: Vec2::ZERO,
            zoom: 1.0,
            fitted: false,
            pan_3d: Vec2::ZERO,
            zoom_3d: 1.0,
            fitted_3d: false,
            qs: QSel::default(),
            init: None,
            range_cache: None,
            range3d_cache: None,
            contour_cache: None,
            geom_cache: None,
            slice3d_cache: None,
            summary_cache: None,
        }
    }
}

pub fn has_data(r: &CaseResult) -> bool {
    omp::mag::viz::has_mag_frames(&r.mag) || omp::mag::viz::has_mag3d_frames(&r.mag_3d)
}

fn frame_axis_times(pts: Vec<(f64, Option<f64>)>) -> Vec<f64> {
    let n = pts.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![pts[0].0];
    }
    if pts[0].1.is_some() {
        return (0..n).map(|i| i as f64).collect();
    }
    let strictly_inc = pts
        .windows(2)
        .all(|w| w[0].0.is_finite() && w[1].0.is_finite() && w[1].0 > w[0].0);
    if strictly_inc {
        pts.into_iter().map(|(t, _)| t).collect()
    } else {
        (0..n).map(|i| i as f64).collect()
    }
}

pub fn times(r: &CaseResult) -> Vec<f64> {
    if let Some(m) = &r.mag {
        if let Some(d) = m.domains.iter().find(|d| !d.frames.is_empty()) {
            return frame_axis_times(d.frames.iter().map(|f| (f.t, f.freq)).collect());
        }
        if let Some(isl) = m.islands.iter().find(|isl| !isl.frames.is_empty()) {
            return frame_axis_times(isl.frames.iter().map(|f| (f.t, f.freq)).collect());
        }
        if let Some(c) = m.cores.iter().find(|c| !c.history.is_empty()) {
            return frame_axis_times(c.history.iter().map(|s| (s.t, None)).collect());
        }
        if let Some(dev) = m.devices.iter().find(|d| !d.frames.is_empty()) {
            return frame_axis_times(dev.frames.iter().map(|f| (f.t, f.freq)).collect());
        }
    }
    if let Some(m3) = &r.mag_3d
        && let Some(d) = m3.domains.iter().find(|d| !d.frames.is_empty())
    {
        return frame_axis_times(d.frames.iter().map(|f| (f.t, f.freq)).collect());
    }
    r.time.clone()
}

fn sweep_axis(r: &CaseResult) -> Option<(String, String)> {
    if let Some(m) = &r.mag
        && !m.sweep_name.is_empty()
    {
        return Some((m.sweep_name.clone(), m.sweep_unit.clone()));
    }
    if let Some(m3) = &r.mag_3d
        && !m3.sweep_name.is_empty()
    {
        return Some((m3.sweep_name.clone(), m3.sweep_unit.clone()));
    }
    if r.kind == StudyKind::DcSweep {
        if let Some(cv) = r.curves.first() {
            return Some((
                if cv.x_name.is_empty() { "sweep".into() } else { cv.x_name.clone() },
                cv.x_unit.clone(),
            ));
        }
        return Some(("sweep".into(), String::new()));
    }
    None
}

fn known_mag_comps(r: &CaseResult) -> BTreeSet<String> {
    let mut set = BTreeSet::new();
    if let Some(m) = &r.mag {
        for d in &m.domains {
            let base = d
                .comp
                .strip_suffix(" (stator)")
                .or_else(|| d.comp.strip_suffix(" (rotor)"))
                .unwrap_or(&d.comp);
            set.insert(base.to_string());
            set.insert(d.comp.clone());
            for pr in &d.probes {
                set.insert(pr.name.clone());
            }
        }
        for c in &m.cores {
            set.insert(c.comp.clone());
        }
        for isl in &m.islands {
            set.insert(isl.name.clone());
            for fr in &isl.frames {
                for br in &fr.branches {
                    set.insert(br.comp.clone());
                }
            }
        }
        if let Some(lay) = &m.layout {
            for c in &lay.comps {
                set.insert(c.name.clone());
            }
        }
        for dev in &m.devices {
            set.insert(dev.comp.clone());
        }
    }
    if let Some(m3) = &r.mag_3d {
        for d in &m3.domains {
            set.insert(d.comp.clone());
            for pr in &d.probes {
                set.insert(pr.name.clone());
            }
            for c in &d.coils {
                set.insert(c.name.clone());
            }
        }
    }
    set
}

fn is_mag_channel(comp: &str, name: &str) -> bool {
    let lc = comp.to_ascii_lowercase();
    let ln = name.to_ascii_lowercase();
    lc.starts_with("mag")
        || lc.contains("magnet")
        || lc.contains("coil")
        || lc.contains("winding")
        || lc.contains("core")
        || lc.contains("reluctance")
        || lc.contains("solenoid")
        || lc.contains("inductor")
        || lc.contains("transformer")
        || lc.contains("helmholtz")
        || lc.contains("stator")
        || lc.contains("rotor")
        || ln.contains("flux")
        || ln.contains("torque")
        || ln.contains("force")
        || ln.contains("energy")
        || ln.contains("co-energy")
        || ln.contains("loss")
        || ln.contains("inductance")
        || ln.contains("demag")
        || ln.contains("mmf")
        || ln.contains("reluctance")
        || ln.contains("back-emf")
        || ln.contains("|b|")
        || ln.contains("|h|")
        || ln.contains("bx")
        || ln.contains("by")
        || ln.contains("bz")
        || ln.contains("br")
        || ln.contains("airgap")
        || ln.contains("air-gap")
        || ln.contains("plunger")
        || ln.contains("gap")
}

fn is_primary_qty_name(name: &str) -> bool {
    let ln = name.to_ascii_lowercase();
    ln.contains("|b|")
        || ln.contains("flux")
        || ln.contains("force |f|")
        || ln == "force"
        || ln.contains("torque")
        || ln == "current"
        || ln.contains("stored energy")
        || ln.contains("eddy loss")
        || ln.contains("core loss")
        || ln.contains("inductance")
        || ln.contains("demag margin")
        || ln == "bz"
        || ln == "br"
}

/// Builds component-grouped quantity lists sorted alphabetically by component name.
fn mag_comp_groups(r: &CaseResult) -> Vec<(String, Vec<Qty>)> {
    let comps = known_mag_comps(r);
    let mut map: BTreeMap<String, Vec<Qty>> = BTreeMap::new();

    if r.kind == StudyKind::Frequency && !r.spectra.is_empty() {
        let mut matched = false;
        for (i, sp) in r.spectra.iter().enumerate() {
            if comps.contains(&sp.comp) || is_mag_channel(&sp.comp, &sp.name) {
                matched = true;
                let mut q = Qty::new(format!("sp:{i}"), sp.name.clone(), sp.unit.clone())
                    .near_zero(viewkit::is_near_zero_slice(&sp.data));
                if is_primary_qty_name(&sp.name) {
                    q = q.primary();
                }
                map.entry(sp.comp.clone()).or_default().push(q);
            }
        }
        if !matched {
            for (i, sp) in r.spectra.iter().enumerate() {
                let mut q = Qty::new(format!("sp:{i}"), sp.name.clone(), sp.unit.clone())
                    .near_zero(viewkit::is_near_zero_slice(&sp.data));
                if is_primary_qty_name(&sp.name) {
                    q = q.primary();
                }
                map.entry(sp.comp.clone()).or_default().push(q);
            }
        }
    } else {
        if sweep_axis(r).is_some() && !r.curves.is_empty() {
            for (i, cv) in r.curves.iter().enumerate() {
                if comps.contains(&cv.comp) || is_mag_channel(&cv.comp, &cv.name) {
                    let mut q = Qty::new(format!("cv:{i}"), cv.name.clone(), cv.unit.clone())
                        .near_zero(viewkit::is_near_zero_slice(&cv.y));
                    if is_primary_qty_name(&cv.name) {
                        q = q.primary();
                    }
                    map.entry(cv.comp.clone()).or_default().push(q);
                }
            }
        }
        for (i, ch) in r.channels.iter().enumerate() {
            if comps.contains(&ch.comp) || is_mag_channel(&ch.comp, &ch.name) {
                let nz = r.data.get(i).is_some_and(|d| viewkit::is_near_zero_slice(d));
                let mut q = Qty::new(format!("ch:{i}"), ch.name.clone(), ch.unit.clone()).near_zero(nz);
                if is_primary_qty_name(&ch.name) {
                    q = q.primary();
                }
                map.entry(ch.comp.clone()).or_default().push(q);
            }
        }
        // Synthesize virtual device channels if a device has frames but no recorded channels/curves yet.
        if let Some(mag) = &r.mag {
            for (di, dev) in mag.devices.iter().enumerate() {
                if dev.frames.is_empty() || map.contains_key(&dev.comp) {
                    continue;
                }
                let mut vq = Vec::new();
                let mut add_dev = |tag: &str, name: &str, unit: &str, prim: bool, vals: Vec<f64>| {
                    let nz = viewkit::is_near_zero_slice(&vals);
                    let mut q = Qty::new(format!("dev:{di}:{tag}"), name, unit).near_zero(nz);
                    if prim {
                        q = q.primary();
                    }
                    vq.push(q);
                };
                add_dev("i", "current", "A", true, dev.frames.iter().map(|f| f.current_a).collect());
                add_dev("psi", "flux linkage ψ", "Wb", true, dev.frames.iter().map(|f| f.flux_wb).collect());
                add_dev("b", "flux density B", "T", false, dev.frames.iter().map(|f| f.b_t).collect());
                add_dev("h", "field intensity H", "A/m", false, dev.frames.iter().map(|f| f.h_am).collect());
                add_dev("l", "inductance L", "H", false, dev.frames.iter().map(|f| f.inductance_h).collect());
                add_dev("f", "EM force", "N", false, dev.frames.iter().map(|f| f.force_n).collect());
                add_dev("trq", "EM torque", "N·m", false, dev.frames.iter().map(|f| f.torque_nm).collect());
                add_dev("e", "stored energy", "J", false, dev.frames.iter().map(|f| f.energy_j).collect());
                add_dev("gap", "air gap", "m", false, dev.frames.iter().map(|f| f.gap_m).collect());
                if !vq.is_empty() {
                    map.insert(dev.comp.clone(), vq);
                }
            }
        }
        if map.is_empty() {
            for (i, ch) in r.channels.iter().enumerate() {
                let nz = r.data.get(i).is_some_and(|d| viewkit::is_near_zero_slice(d));
                let mut q = Qty::new(format!("ch:{i}"), ch.name.clone(), ch.unit.clone()).near_zero(nz);
                if is_primary_qty_name(&ch.name) {
                    q = q.primary();
                }
                map.entry(ch.comp.clone()).or_default().push(q);
            }
        }
    }

    // Ensure every component group has at least 1-2 primary quantities if none matched heuristic.
    for qs in map.values_mut() {
        if !qs.iter().any(|q| q.primary) {
            let mut marked = 0usize;
            for q in qs.iter_mut() {
                if !q.near_zero && marked < 2 {
                    q.primary = true;
                    marked += 1;
                }
            }
            if marked == 0
                && let Some(q) = qs.first_mut()
            {
                q.primary = true;
            }
        }
    }

    map.into_iter().collect()
}

fn eval_dev_series(dev: &MagDeviceViz, tag: &str) -> Vec<[f64; 2]> {
    dev.frames
        .iter()
        .map(|f| {
            let y = match tag {
                "i" => f.current_a,
                "v" => f.voltage_v,
                "psi" => f.flux_wb,
                "b" => f.b_t,
                "h" => f.h_am,
                "l" => f.inductance_h,
                "f" => f.force_n,
                "trq" => f.torque_nm,
                "e" => f.energy_j,
                "gap" => f.gap_m,
                _ => 0.0,
            };
            [f.t, y]
        })
        .collect()
}

#[inline]
fn qget(qf: &QField, i: usize) -> f32 {
    if i < qf.len() {
        qf.get(i)
    } else {
        0.0
    }
}

fn map_color(cmap: Colormap, val: f32, lo: f32, hi: f32, log_scale: bool, signed: bool) -> Color32 {
    let t = if log_scale && !signed && hi > 0.0 {
        let floor = (hi * 1e-4).max(lo.max(1e-12));
        let l0 = floor.log10();
        let l1 = hi.max(floor * 1.01).log10();
        ((val.max(floor).log10() - l0) / (l1 - l0).max(1e-12)).clamp(0.0, 1.0)
    } else {
        ((val - lo) / (hi - lo).max(1e-12)).clamp(0.0, 1.0)
    };
    let rgb = cmap.eval(t as f64);
    Color32::from_rgb(rgb[0], rgb[1], rgb[2])
}

/// Place a label rectangle inside `bounds`, nudging vertically if it overlaps any already-placed label.
fn place_label_rect(desired: Rect, bounds: Rect, placed: &mut Vec<Rect>) -> Rect {
    let mut r = desired;
    let pad = 4.0;
    if r.right() > bounds.right() - pad {
        r = r.translate(Vec2::new((bounds.right() - pad) - r.right(), 0.0));
    }
    if r.left() < bounds.left() + pad {
        r = r.translate(Vec2::new((bounds.left() + pad) - r.left(), 0.0));
    }
    if r.bottom() > bounds.bottom() - pad {
        r = r.translate(Vec2::new(0.0, (bounds.bottom() - pad) - r.bottom()));
    }
    if r.top() < bounds.top() + pad {
        r = r.translate(Vec2::new(0.0, (bounds.top() + pad) - r.top()));
    }
    let step = (r.height() + 4.0).max(15.0);
    for attempt in 0..8 {
        if !placed.iter().any(|p| p.expand(2.0).intersects(r)) {
            break;
        }
        let dir = if attempt % 2 == 0 { 1.0 } else { -1.0 };
        let mag = ((attempt / 2) + 1) as f32 * step;
        let cand = desired.translate(Vec2::new(0.0, dir * mag));
        let mut clamped = cand;
        if clamped.right() > bounds.right() - pad {
            clamped = clamped.translate(Vec2::new((bounds.right() - pad) - clamped.right(), 0.0));
        }
        if clamped.left() < bounds.left() + pad {
            clamped = clamped.translate(Vec2::new((bounds.left() + pad) - clamped.left(), 0.0));
        }
        if clamped.top() >= bounds.top() + pad && clamped.bottom() <= bounds.bottom() - pad {
            r = clamped;
        }
    }
    placed.push(r);
    r
}

/// Apply manual `[min, max]` override from `ColorScaleCfg` (in native units) if enabled.
fn apply_scale_bounds(cfg: &ColorScaleCfg, auto_lo: f32, auto_hi: f32, unit_sel: &UnitSel) -> (f32, f32) {
    if cfg.manual && cfg.min.is_finite() && cfg.max.is_finite() && cfg.max > cfg.min {
        // `ColorScaleCfg::min/max` are stored in display (`unit_sel`) units; convert back to native.
        let s = unit_sel.v(1.0);
        let inv = if s.is_finite() && s.abs() > 1e-30 { 1.0 / s } else { 1.0 };
        let lo = (cfg.min * inv) as f32;
        let hi = (cfg.max * inv) as f32;
        if lo.is_finite() && hi.is_finite() && hi > lo {
            return (lo, hi);
        }
    }
    (auto_lo, auto_hi)
}

fn dashed_segment(painter: &egui::Painter, a: Pos2, b: Pos2, stroke: Stroke, dash: f32, gap: f32) {
    let d = b - a;
    let len = d.length();
    if len < 0.5 {
        return;
    }
    let dir = d / len;
    let step = (dash + gap).max(2.0);
    let mut s = 0.0f32;
    while s < len {
        let e = (s + dash).min(len);
        painter.line_segment([a + dir * s, a + dir * e], stroke);
        s += step;
    }
}

fn is_moving_elem(d: &MagDomainViz, ei: usize, is_sliding_rotor: bool) -> bool {
    if is_sliding_rotor {
        return true;
    }
    let rid = d.elem_region.get(ei).copied().unwrap_or(0) as usize;
    d.region_names.get(rid).is_some_and(|n| {
        let ln = n.to_ascii_lowercase();
        ln.contains("rotor") || ln.contains("mover") || ln.contains("plunger") || ln.contains("armature")
    })
}

fn transform_pt(p: [f32; 2], fr: &MagFrame, moving: bool) -> [f32; 2] {
    if !moving {
        return p;
    }
    let ang = fr.rotor_angle as f32;
    let dx = fr.translation as f32;
    if ang == 0.0 && dx == 0.0 {
        return p;
    }
    if ang.abs() > 1e-12 {
        let (s, c) = ang.sin_cos();
        [p[0] * c - p[1] * s + dx, p[0] * s + p[1] * c]
    } else {
        [p[0] + dx, p[1]]
    }
}

fn transform_vec(v: [f32; 2], fr: &MagFrame, moving: bool) -> [f32; 2] {
    if !moving {
        return v;
    }
    let ang = fr.rotor_angle as f32;
    if ang.abs() > 1e-12 {
        let (s, c) = ang.sin_cos();
        [v[0] * c - v[1] * s, v[0] * s + v[1] * c]
    } else {
        v
    }
}

fn phasor_eval(re: &[f32], im: &[f32], idx: usize, phase: Option<(f32, f32)>) -> f32 {
    let r = re.get(idx).copied().unwrap_or(0.0);
    if let Some((sin_t, cos_t)) = phase
        && let Some(&imv) = im.get(idx)
    {
        r * cos_t - imv * sin_t
    } else {
        r
    }
}

fn elem_val(f: MagField, fr: &MagFrame, ei: usize, phase: Option<(f32, f32)>) -> f32 {
    match f {
        MagField::BMag => {
            if phase.is_none() && !fr.b_mag.is_empty() {
                fr.b_mag.get(ei).copied().unwrap_or(0.0)
            } else {
                let bx = phasor_eval(&fr.bx, &fr.bx_im, ei, phase);
                let by = phasor_eval(&fr.by, &fr.by_im, ei, phase);
                bx.hypot(by)
            }
        }
        MagField::Bx => phasor_eval(&fr.bx, &fr.bx_im, ei, phase),
        MagField::By => phasor_eval(&fr.by, &fr.by_im, ei, phase),
        MagField::HMag => {
            let hx = phasor_eval(&fr.hx, &fr.hx_im, ei, phase);
            let hy = phasor_eval(&fr.hy, &fr.hy_im, ei, phase);
            hx.hypot(hy)
        }
        MagField::Hx => phasor_eval(&fr.hx, &fr.hx_im, ei, phase),
        MagField::Hy => phasor_eval(&fr.hy, &fr.hy_im, ei, phase),
        MagField::JMag => fr.j_mag.get(ei).copied().unwrap_or(0.0),
        MagField::Loss => fr.loss_density.get(ei).copied().unwrap_or(0.0),
        MagField::Energy => fr.energy_density.get(ei).copied().unwrap_or(0.0),
        MagField::Az => 0.0,
    }
}

fn frame_range(d: &MagDomainViz, fr: &MagFrame, f: MagField) -> (f32, f32) {
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    if f == MagField::Az {
        for (ni, &v) in fr.potential.iter().enumerate() {
            let im = fr.potential_im.get(ni).copied().unwrap_or(0.0);
            let amp = if im != 0.0 { v.hypot(im) } else { v };
            if amp.is_finite() {
                lo = lo.min(if im != 0.0 { -amp } else { amp });
                hi = hi.max(amp);
            }
        }
    } else if f == MagField::BMag && !fr.b_mag.is_empty() {
        for &v in &fr.b_mag {
            if v.is_finite() {
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
    } else if matches!(f, MagField::Bx | MagField::By | MagField::Hx | MagField::Hy)
        && (!fr.bx_im.is_empty() || !fr.by_im.is_empty() || !fr.hx_im.is_empty() || !fr.hy_im.is_empty())
    {
        let (re, im) = match f {
            MagField::Bx => (&fr.bx, &fr.bx_im),
            MagField::By => (&fr.by, &fr.by_im),
            MagField::Hx => (&fr.hx, &fr.hx_im),
            _ => (&fr.hy, &fr.hy_im),
        };
        for ei in 0..d.tris.len() {
            let amp = re.get(ei).copied().unwrap_or(0.0).hypot(im.get(ei).copied().unwrap_or(0.0));
            if amp.is_finite() {
                lo = lo.min(-amp);
                hi = hi.max(amp);
            }
        }
    } else {
        for ei in 0..d.tris.len() {
            let v = elem_val(f, fr, ei, None);
            if v.is_finite() {
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
    }
    if !lo.is_finite() {
        return (0.0, 1.0);
    }
    if f.signed() {
        let m = lo.abs().max(hi.abs()).max(1e-12);
        (-m, m)
    } else if hi - lo < 1e-12 {
        (lo, lo + 1.0)
    } else {
        (lo, hi)
    }
}

/// Exact marching-triangles iso-contour segments on nodal `potential`.
fn iso_contours(
    d: &MagDomainViz,
    fr: &MagFrame,
    is_sliding_rotor: bool,
    levels: &[f32],
    phase: Option<(f32, f32)>,
) -> Vec<[[f32; 2]; 2]> {
    let mut segs = Vec::new();
    if fr.potential.len() < d.nodes.len() || levels.is_empty() {
        return segs;
    }
    for (ei, tri) in d.tris.iter().enumerate() {
        let moving = is_moving_elem(d, ei, is_sliding_rotor);
        let n = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        let p = [
            transform_pt(d.nodes[n[0]], fr, moving),
            transform_pt(d.nodes[n[1]], fr, moving),
            transform_pt(d.nodes[n[2]], fr, moving),
        ];
        let v = [
            phasor_eval(&fr.potential, &fr.potential_im, n[0], phase),
            phasor_eval(&fr.potential, &fr.potential_im, n[1], phase),
            phasor_eval(&fr.potential, &fr.potential_im, n[2], phase),
        ];
        let vmin = v[0].min(v[1]).min(v[2]);
        let vmax = v[0].max(v[1]).max(v[2]);
        if vmax - vmin < 1e-20 {
            continue;
        }
        let i0 = levels.partition_point(|&lv| lv < vmin);
        let i1 = levels.partition_point(|&lv| lv <= vmax);
        for &lv in &levels[i0..i1] {
            let mut hits = [[0.0f32; 2]; 2];
            let mut nh = 0usize;
            for &(a, b) in &[(0usize, 1usize), (1, 2), (2, 0)] {
                let va = v[a] - lv;
                let vb = v[b] - lv;
                if (va <= 0.0 && vb > 0.0) || (va > 0.0 && vb <= 0.0) {
                    let denom = v[b] - v[a];
                    if denom.abs() > 1e-30 {
                        let t = ((lv - v[a]) / denom).clamp(0.0, 1.0);
                        if nh < 2 {
                            hits[nh] = [
                                p[a][0] + t * (p[b][0] - p[a][0]),
                                p[a][1] + t * (p[b][1] - p[a][1]),
                            ];
                            nh += 1;
                        }
                    }
                }
            }
            if nh == 2 {
                segs.push([hits[0], hits[1]]);
            }
        }
    }
    segs
}

/// Point-in-triangle check with barycentric coordinates `(w0, w1, w2)`.
fn barycentric(pt: [f32; 2], a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> Option<[f32; 3]> {
    let v0x = b[0] - a[0];
    let v0y = b[1] - a[1];
    let v1x = c[0] - a[0];
    let v1y = c[1] - a[1];
    let v2x = pt[0] - a[0];
    let v2y = pt[1] - a[1];
    let den = v0x * v1y - v1x * v0y;
    if den.abs() < 1e-24 {
        return None;
    }
    let inv = 1.0 / den;
    let w1 = (v2x * v1y - v1x * v2y) * inv;
    let w2 = (v0x * v2y - v2x * v0y) * inv;
    let w0 = 1.0 - w1 - w2;
    let eps = -1e-4;
    if w0 >= eps && w1 >= eps && w2 >= eps {
        Some([w0, w1, w2])
    } else {
        None
    }
}

struct HitSample<'a> {
    region: &'a str,
    kind: MagRegionKind,
    bx: f32,
    by: f32,
    b_mag_override: Option<f32>,
    hx: f32,
    hy: f32,
    jz: f32,
    az: f32,
    loss: Option<f32>,
    energy: Option<f32>,
}

fn sample_at_point<'a>(
    members: &[&'a MagDomainViz],
    frames: &[&MagFrame],
    world_pt: [f32; 2],
    phase: Option<(f32, f32)>,
) -> Option<HitSample<'a>> {
    for (mi, (&d, &fr)) in members.iter().zip(frames.iter()).enumerate() {
        let is_sliding_rotor = mi > 0 || d.comp.ends_with(" (rotor)");
        let ang = fr.rotor_angle as f32;
        let dx = fr.translation as f32;
        let has_xform = ang != 0.0 || dx != 0.0;
        let q_moved = if has_xform {
            let px = world_pt[0] - dx;
            let py = world_pt[1];
            let (s, c) = (-ang).sin_cos();
            [px * c - py * s, px * s + py * c]
        } else {
            world_pt
        };
        for (ei, tri) in d.tris.iter().enumerate() {
            let moving = has_xform && is_moving_elem(d, ei, is_sliding_rotor);
            let q = if moving { q_moved } else { world_pt };
            let n = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
            let (a, b, c) = (d.nodes[n[0]], d.nodes[n[1]], d.nodes[n[2]]);
            let min_x = a[0].min(b[0]).min(c[0]);
            let max_x = a[0].max(b[0]).max(c[0]);
            let min_y = a[1].min(b[1]).min(c[1]);
            let max_y = a[1].max(b[1]).max(c[1]);
            if q[0] < min_x || q[0] > max_x || q[1] < min_y || q[1] > max_y {
                continue;
            }
            if let Some(w) = barycentric(q, a, b, c) {
                let rid = d.elem_region.get(ei).copied().unwrap_or(0) as usize;
                let region = d.region_names.get(rid).map(|s| s.as_str()).unwrap_or("region");
                let kind = d.region_kinds.get(rid).copied().unwrap_or(MagRegionKind::Air);
                let bv = transform_vec(
                    [
                        phasor_eval(&fr.bx, &fr.bx_im, ei, phase),
                        phasor_eval(&fr.by, &fr.by_im, ei, phase),
                    ],
                    fr,
                    moving,
                );
                let hv = transform_vec(
                    [
                        phasor_eval(&fr.hx, &fr.hx_im, ei, phase),
                        phasor_eval(&fr.hy, &fr.hy_im, ei, phase),
                    ],
                    fr,
                    moving,
                );
                let b_mag_override = if phase.is_none() && !fr.b_mag.is_empty() {
                    fr.b_mag.get(ei).copied()
                } else {
                    None
                };
                let jz = fr.j_mag.get(ei).copied().unwrap_or(0.0);
                let az = if fr.potential.len() == d.nodes.len() {
                    w[0] * phasor_eval(&fr.potential, &fr.potential_im, n[0], phase)
                        + w[1] * phasor_eval(&fr.potential, &fr.potential_im, n[1], phase)
                        + w[2] * phasor_eval(&fr.potential, &fr.potential_im, n[2], phase)
                } else {
                    0.0
                };
                let loss = if fr.loss_density.is_empty() { None } else { fr.loss_density.get(ei).copied() };
                let energy = if fr.energy_density.is_empty() { None } else { fr.energy_density.get(ei).copied() };
                return Some(HitSample {
                    region,
                    kind,
                    bx: bv[0],
                    by: bv[1],
                    b_mag_override,
                    hx: hv[0],
                    hy: hv[1],
                    jz,
                    az,
                    loss,
                    energy,
                });
            }
        }
    }
    None
}

// =================================================================================================
// 3D Tet-Plane Slicer & 3D Point Sampler
// =================================================================================================

fn slice_plane_axes(axis: usize) -> (usize, usize) {
    match axis {
        0 => (1, 2), // X cut -> (Y, Z)
        1 => (0, 2), // Y cut -> (X, Z)
        _ => (0, 1), // Z cut -> (X, Y)
    }
}

fn axis_name(a: usize) -> &'static str {
    match a {
        0 => "x",
        1 => "y",
        _ => "z",
    }
}

fn build_slice3d(
    key: (usize, usize, usize, usize, i32, Mag3dSliceField),
    dom: &Mag3dDomainViz,
    fr: &Mag3dFrame,
    axis: usize,
    slice_pos: f32,
    field: Mag3dSliceField,
) -> Slice3dCache {
    let (ua, va) = slice_plane_axes(axis);
    let mut mn = [f32::INFINITY; 3];
    let mut mx = [f32::NEG_INFINITY; 3];
    for p in &dom.verts {
        for a in 0..3 {
            mn[a] = mn[a].min(p[a]);
            mx[a] = mx[a].max(p[a]);
        }
    }
    if !mn[0].is_finite() {
        mn = [-0.05; 3];
        mx = [0.05; 3];
    }
    let axis_lo = mn[axis];
    let axis_hi = mx[axis];
    let plane_val = axis_lo + slice_pos.clamp(0.005, 0.995) * (axis_hi - axis_lo);
    let nodal_phi = field == Mag3dSliceField::Phi && fr.phi.len() == dom.verts.len() && !dom.verts.is_empty();

    let mut tris = Vec::new();
    let mut val_lo = f32::INFINITY;
    let mut val_hi = f32::NEG_INFINITY;

    for (ei, tet) in dom.tets.iter().enumerate() {
        let vi = [tet[0] as usize, tet[1] as usize, tet[2] as usize, tet[3] as usize];
        if vi.iter().any(|&idx| idx >= dom.verts.len()) {
            continue;
        }
        let d = [
            dom.verts[vi[0]][axis] - plane_val,
            dom.verts[vi[1]][axis] - plane_val,
            dom.verts[vi[2]][axis] - plane_val,
            dom.verts[vi[3]][axis] - plane_val,
        ];
        let mut neg = [0usize; 4];
        let mut n_neg = 0usize;
        let mut pos = [0usize; 4];
        let mut n_pos = 0usize;
        for i in 0..4 {
            if d[i] < 0.0 {
                neg[n_neg] = i;
                n_neg += 1;
            } else {
                pos[n_pos] = i;
                n_pos += 1;
            }
        }
        if n_neg == 0 || n_pos == 0 {
            continue;
        }

        let mut ipts = [[0.0f32; 2]; 4];
        let mut iphi = [0.0f32; 4];
        let mut np = 0usize;
        for &ia in &neg[..n_neg] {
            for &ib in &pos[..n_pos] {
                let da = d[ia];
                let db = d[ib];
                let denom = db - da;
                let t = if denom.abs() > 1e-24 { (-da / denom).clamp(0.0, 1.0) } else { 0.5 };
                let pa = dom.verts[vi[ia]];
                let pb = dom.verts[vi[ib]];
                if np < 4 {
                    ipts[np] = [pa[ua] + t * (pb[ua] - pa[ua]), pa[va] + t * (pb[va] - pa[va])];
                    if nodal_phi {
                        let fa = qget(&fr.phi, vi[ia]);
                        let fb = qget(&fr.phi, vi[ib]);
                        iphi[np] = fa + t * (fb - fa);
                    }
                    np += 1;
                }
            }
        }
        if np < 3 {
            continue;
        }

        let bx = qget(&fr.bx, ei);
        let by = qget(&fr.by, ei);
        let bz = qget(&fr.bz, ei);
        let b_mag = if !fr.b_mag.is_empty() {
            qget(&fr.b_mag, ei)
        } else {
            (bx * bx + by * by + bz * bz).sqrt()
        };
        let hx = qget(&fr.hx, ei);
        let hy = qget(&fr.hy, ei);
        let hz = qget(&fr.hz, ei);
        let h_mag = if !fr.h_mag.is_empty() {
            qget(&fr.h_mag, ei)
        } else {
            (hx * hx + hy * hy + hz * hz).sqrt()
        };
        let j_mag = qget(&fr.j_mag, ei);
        let loss = qget(&fr.loss_density, ei);
        let energy = qget(&fr.energy_density, ei);
        let rid = dom.elem_region.get(ei).copied().unwrap_or(0);

        let elem_v = match field {
            Mag3dSliceField::BMag => b_mag,
            Mag3dSliceField::Bx => bx,
            Mag3dSliceField::By => by,
            Mag3dSliceField::Bz => bz,
            Mag3dSliceField::HMag => h_mag,
            Mag3dSliceField::Hx => hx,
            Mag3dSliceField::Hy => hy,
            Mag3dSliceField::Hz => hz,
            Mag3dSliceField::JMag => j_mag,
            Mag3dSliceField::Loss => loss,
            Mag3dSliceField::Energy => energy,
            Mag3dSliceField::Phi => {
                if nodal_phi {
                    0.0
                } else {
                    qget(&fr.phi, ei)
                }
            }
        };

        if np == 3 {
            let v_vals = nodal_phi.then_some([iphi[0], iphi[1], iphi[2]]);
            if let Some(vv) = v_vals {
                for &v in &vv {
                    if v.is_finite() {
                        val_lo = val_lo.min(v);
                        val_hi = val_hi.max(v);
                    }
                }
            } else if elem_v.is_finite() {
                val_lo = val_lo.min(elem_v);
                val_hi = val_hi.max(elem_v);
            }
            tris.push(SliceTri {
                pts: [ipts[0], ipts[1], ipts[2]],
                val: elem_v,
                v_vals,
                rid,
                b3: [bx, by, bz],
                h3: [hx, hy, hz],
                b_mag,
                h_mag,
                j_mag,
                loss,
                energy,
            });
        } else {
            // 4 points (2-vs-2 intersection): order cyclically around centroid
            let cx = 0.25 * (ipts[0][0] + ipts[1][0] + ipts[2][0] + ipts[3][0]);
            let cy = 0.25 * (ipts[0][1] + ipts[1][1] + ipts[2][1] + ipts[3][1]);
            let mut order = [0usize, 1, 2, 3];
            order.sort_by(|&a, &b| {
                let aa = (ipts[a][1] - cy).atan2(ipts[a][0] - cx);
                let ab = (ipts[b][1] - cy).atan2(ipts[b][0] - cx);
                aa.partial_cmp(&ab).unwrap_or(std::cmp::Ordering::Equal)
            });
            for &(k0, k1, k2) in &[(order[0], order[1], order[2]), (order[0], order[2], order[3])] {
                let v_vals = nodal_phi.then_some([iphi[k0], iphi[k1], iphi[k2]]);
                if let Some(vv) = v_vals {
                    for &v in &vv {
                        if v.is_finite() {
                            val_lo = val_lo.min(v);
                            val_hi = val_hi.max(v);
                        }
                    }
                } else if elem_v.is_finite() {
                    val_lo = val_lo.min(elem_v);
                    val_hi = val_hi.max(elem_v);
                }
                tris.push(SliceTri {
                    pts: [ipts[k0], ipts[k1], ipts[k2]],
                    val: elem_v,
                    v_vals,
                    rid,
                    b3: [bx, by, bz],
                    h3: [hx, hy, hz],
                    b_mag,
                    h_mag,
                    j_mag,
                    loss,
                    energy,
                });
            }
        }
    }

    if !val_lo.is_finite() {
        val_lo = 0.0;
        val_hi = 1.0;
    } else if field.signed() {
        let m = val_lo.abs().max(val_hi.abs()).max(1e-12);
        val_lo = -m;
        val_hi = m;
    } else if val_hi - val_lo < 1e-12 {
        val_hi = val_lo + 1.0;
    }

    Slice3dCache {
        key,
        plane_val,
        u_axis: ua,
        v_axis: va,
        lo_2d: [mn[ua], mn[va]],
        hi_2d: [mx[ua], mx[va]],
        axis_lo,
        axis_hi,
        tris,
        val_lo,
        val_hi,
    }
}

fn sample_slice3d(cache: &Slice3dCache, pt: [f32; 2]) -> Option<(&SliceTri, [f32; 3])> {
    for t in &cache.tris {
        let (a, b, c) = (t.pts[0], t.pts[1], t.pts[2]);
        let min_x = a[0].min(b[0]).min(c[0]);
        let max_x = a[0].max(b[0]).max(c[0]);
        let min_y = a[1].min(b[1]).min(c[1]);
        let max_y = a[1].max(b[1]).max(c[1]);
        if pt[0] < min_x || pt[0] > max_x || pt[1] < min_y || pt[1] > max_y {
            continue;
        }
        if let Some(w) = barycentric(pt, a, b, c) {
            return Some((t, w));
        }
    }
    None
}

fn det3(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
}

/// Samples a 3D point inside a 3D tet mesh (`O(n_tets)` with AABB reject; zero `QField` decode).
/// Returns `(B [T], |B| [T], |H| [A/m], |J| [A/m²])`.
fn sample_3d_point(dom: &Mag3dDomainViz, fr: &Mag3dFrame, pos: [f64; 3]) -> Option<([f64; 3], f64, f64, f64)> {
    let mut best_near: Option<(f64, usize)> = None;
    for (ei, tet) in dom.tets.iter().enumerate() {
        let i0 = tet[0] as usize;
        let i1 = tet[1] as usize;
        let i2 = tet[2] as usize;
        let i3 = tet[3] as usize;
        if i0 >= dom.verts.len() || i1 >= dom.verts.len() || i2 >= dom.verts.len() || i3 >= dom.verts.len() {
            continue;
        }
        let p0 = dom.verts[i0];
        let p1 = dom.verts[i1];
        let p2 = dom.verts[i2];
        let p3 = dom.verts[i3];
        let mut inside_box = true;
        for a in 0..3 {
            let lo = p0[a].min(p1[a]).min(p2[a]).min(p3[a]) as f64 - 1e-6;
            let hi = p0[a].max(p1[a]).max(p2[a]).max(p3[a]) as f64 + 1e-6;
            if pos[a] < lo || pos[a] > hi {
                inside_box = false;
                break;
            }
        }
        if !inside_box {
            let cx = 0.25 * (p0[0] + p1[0] + p2[0] + p3[0]) as f64;
            let cy = 0.25 * (p0[1] + p1[1] + p2[1] + p3[1]) as f64;
            let cz = 0.25 * (p0[2] + p1[2] + p2[2] + p3[2]) as f64;
            let d2 = (pos[0] - cx).powi(2) + (pos[1] - cy).powi(2) + (pos[2] - cz).powi(2);
            if best_near.is_none_or(|(bd, _)| d2 < bd) {
                best_near = Some((d2, ei));
            }
            continue;
        }
        let v0 = [(p1[0] - p0[0]) as f64, (p1[1] - p0[1]) as f64, (p1[2] - p0[2]) as f64];
        let v1 = [(p2[0] - p0[0]) as f64, (p2[1] - p0[1]) as f64, (p2[2] - p0[2]) as f64];
        let v2 = [(p3[0] - p0[0]) as f64, (p3[1] - p0[1]) as f64, (p3[2] - p0[2]) as f64];
        let vp = [pos[0] - p0[0] as f64, pos[1] - p0[1] as f64, pos[2] - p0[2] as f64];
        let vol6 = det3(v0, v1, v2);
        if vol6.abs() < 1e-24 {
            continue;
        }
        let w1 = det3(vp, v1, v2) / vol6;
        let w2 = det3(v0, vp, v2) / vol6;
        let w3 = det3(v0, v1, vp) / vol6;
        let w0 = 1.0 - w1 - w2 - w3;
        if w0 >= -1e-3 && w1 >= -1e-3 && w2 >= -1e-3 && w3 >= -1e-3 {
            let bx = qget(&fr.bx, ei) as f64;
            let by = qget(&fr.by, ei) as f64;
            let bz = qget(&fr.bz, ei) as f64;
            let bm = if !fr.b_mag.is_empty() { qget(&fr.b_mag, ei) as f64 } else { (bx * bx + by * by + bz * bz).sqrt() };
            let hm = if !fr.h_mag.is_empty() {
                qget(&fr.h_mag, ei) as f64
            } else if !fr.hx.is_empty() {
                let hx = qget(&fr.hx, ei) as f64;
                let hy = qget(&fr.hy, ei) as f64;
                let hz = qget(&fr.hz, ei) as f64;
                (hx * hx + hy * hy + hz * hz).sqrt()
            } else {
                0.0
            };
            let jm = qget(&fr.j_mag, ei) as f64;
            return Some(([bx, by, bz], bm, hm, jm));
        }
    }
    if let Some((_, ei)) = best_near {
        let bx = qget(&fr.bx, ei) as f64;
        let by = qget(&fr.by, ei) as f64;
        let bz = qget(&fr.bz, ei) as f64;
        let bm = if !fr.b_mag.is_empty() { qget(&fr.b_mag, ei) as f64 } else { (bx * bx + by * by + bz * bz).sqrt() };
        let hm = if !fr.h_mag.is_empty() { qget(&fr.h_mag, ei) as f64 } else { 0.0 };
        let jm = qget(&fr.j_mag, ei) as f64;
        return Some(([bx, by, bz], bm, hm, jm));
    }
    None
}

// =================================================================================================
// Hysteresis Area & Psi-i Builders
// =================================================================================================

/// Computes enclosed B-H hysteresis loop area `|∮ H dB|` [J/m³] via trapezoidal integration.
fn bh_loop_area(pts: &[[f64; 2]]) -> Option<f64> {
    if pts.len() < 4 {
        return None;
    }
    let mut area = 0.0f64;
    for w in pts.windows(2) {
        area += 0.5 * (w[0][0] + w[1][0]) * (w[1][1] - w[0][1]);
    }
    // Close back to first point only if trajectory looped near start
    let first = pts[0];
    let last = *pts.last().unwrap();
    let h_span = pts.iter().map(|p| p[0]).fold(0.0f64, |a, v| a.max(v.abs())).max(1e-12);
    let b_span = pts.iter().map(|p| p[1]).fold(0.0f64, |a, v| a.max(v.abs())).max(1e-12);
    let closed_gap = ((last[0] - first[0]) / h_span).hypot((last[1] - first[1]) / b_span);
    if closed_gap < 0.35 {
        area += 0.5 * (last[0] + first[0]) * (first[1] - last[1]);
    }
    let val = area.abs();
    (val.is_finite() && val > 1e-6 * h_span * b_span).then_some(val)
}

fn collect_bh_cores(mag: &MagViz) -> Vec<CoreBhViz> {
    let mut out = mag.cores.clone();
    let existing: BTreeSet<String> = out.iter().map(|c| c.comp.clone()).collect();
    for dev in &mag.devices {
        if existing.contains(&dev.comp) || dev.frames.is_empty() {
            continue;
        }
        let has_bh = dev.frames.iter().any(|f| f.h_am.abs() > 1e-9 && f.b_t.abs() > 1e-9);
        if !has_bh {
            continue;
        }
        let history = dev
            .frames
            .iter()
            .map(|f| BhOperatingSample { t: f.t, h: f.h_am, b: f.b_t })
            .collect();
        out.push(CoreBhViz {
            comp: dev.comp.clone(),
            curve: Vec::new(),
            history,
        });
    }
    out
}

fn active_series_idx(ts: &[f64], k: usize, cur_t: f64) -> usize {
    let n = ts.len();
    if n <= 1 {
        return 0;
    }
    let inc = ts.windows(2).all(|w| w[0].is_finite() && w[1].is_finite() && w[1] > w[0]);
    if inc {
        ts.partition_point(|&v| v <= cur_t + 1e-12).saturating_sub(1).min(n - 1)
    } else {
        k.min(n - 1)
    }
}

fn collect_psi_i_series(r: &CaseResult, mag: &MagViz) -> Vec<PsiISeries> {
    let mut out = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();

    for dev in &mag.devices {
        if dev.frames.len() < 2 {
            continue;
        }
        let has_i = dev.frames.iter().any(|f| f.current_a.abs() > 1e-12);
        let has_psi = dev.frames.iter().any(|f| f.flux_wb.abs() > 1e-15);
        if !has_i && !has_psi {
            continue;
        }
        let t: Vec<f64> = dev.frames.iter().map(|f| f.t).collect();
        let i: Vec<f64> = dev.frames.iter().map(|f| f.current_a).collect();
        let psi: Vec<f64> = dev.frames.iter().map(|f| f.flux_wb).collect();
        let has_l = dev.frames.iter().any(|f| f.inductance_h.abs() > 1e-15);
        let l_diff = if has_l {
            dev.frames.iter().map(|f| f.inductance_h).collect()
        } else {
            diff_inductance(&i, &psi)
        };
        seen.insert(dev.comp.clone());
        out.push(PsiISeries { comp: dev.comp.clone(), t, i, psi, l_diff });
    }

    // Winding channels with both current and flux linkage
    let mut comp_i: BTreeMap<String, usize> = BTreeMap::new();
    let mut comp_psi: BTreeMap<String, usize> = BTreeMap::new();
    let mut comp_l: BTreeMap<String, usize> = BTreeMap::new();
    for (idx, ch) in r.channels.iter().enumerate() {
        let ln = ch.name.to_ascii_lowercase();
        if ln == "current" {
            comp_i.entry(ch.comp.clone()).or_insert(idx);
        } else if ln.contains("flux linkage") || ln == "psi" || ln == "ψ" {
            comp_psi.entry(ch.comp.clone()).or_insert(idx);
        } else if ln.contains("inductance") {
            comp_l.entry(ch.comp.clone()).or_insert(idx);
        }
    }
    for (comp, ii) in comp_i {
        if seen.contains(&comp) {
            continue;
        }
        let Some(&pi) = comp_psi.get(&comp) else { continue };
        let (Some(iv), Some(pv)) = (r.data.get(ii), r.data.get(pi)) else { continue };
        let n = iv.len().min(pv.len()).min(r.time.len());
        if n < 2 {
            continue;
        }
        let i = iv[..n].to_vec();
        let psi = pv[..n].to_vec();
        let t = r.time[..n].to_vec();
        let l_diff = comp_l
            .get(&comp)
            .and_then(|&li| r.data.get(li))
            .filter(|lv| lv.len() >= n && lv.iter().any(|&v| v.abs() > 1e-15))
            .map(|lv| lv[..n].to_vec())
            .unwrap_or_else(|| diff_inductance(&i, &psi));
        out.push(PsiISeries { comp, t, i, psi, l_diff });
    }
    out
}

fn diff_inductance(i: &[f64], psi: &[f64]) -> Vec<f64> {
    let n = i.len().min(psi.len());
    let mut out = vec![0.0; n];
    if n < 2 {
        return out;
    }
    let i_scale = i.iter().fold(0.0f64, |a, &v| a.max(v.abs())).max(1e-9);
    let min_di = i_scale * 1e-4;
    for k in 0..n {
        let (a, b) = if k == 0 {
            (0, 1)
        } else if k + 1 == n {
            (n - 2, n - 1)
        } else {
            (k - 1, k + 1)
        };
        let di = i[b] - i[a];
        if di.abs() > min_di {
            out[k] = ((psi[b] - psi[a]) / di).max(0.0);
        } else if k > 0 {
            out[k] = out[k - 1];
        }
    }
    out
}

fn has_bh_or_psi(r: &CaseResult, mag: &MagViz) -> bool {
    if !mag.cores.is_empty() || !mag.devices.is_empty() {
        return true;
    }
    // Quick check if any component has both current and flux linkage channels
    let mut has_i: BTreeSet<&str> = BTreeSet::new();
    for ch in &r.channels {
        if ch.name.eq_ignore_ascii_case("current") {
            has_i.insert(&ch.comp);
        }
    }
    r.channels.iter().any(|ch| {
        let ln = ch.name.to_ascii_lowercase();
        (ln.contains("flux linkage") || ln == "psi" || ln == "ψ") && has_i.contains(ch.comp.as_str())
    })
}

// =================================================================================================
// KPI Summary Strip
// =================================================================================================

fn compute_kpi(
    r: &CaseResult,
    summary: Option<&MagCaseFieldSummary>,
    mag: &MagViz,
    k: usize,
    cur_t: f64,
    cur_freq: Option<f64>,
) -> KpiData {
    let stamp = if let Some(f) = cur_freq {
        format!("f = {}", viewkit::fmt_unit(f, "Hz"))
    } else if let Some((sname, sunit)) = sweep_axis(r) {
        format!("{sname} = {}", viewkit::fmt_unit(cur_t, &sunit))
    } else if r.kind == StudyKind::Static {
        if k == 0 {
            "Static · initial".into()
        } else {
            "Static · equilibrium".into()
        }
    } else if r.kind == StudyKind::Modal {
        "Modal · base state".into()
    } else {
        format!("t = {}", viewkit::fmt_time(cur_t))
    };

    let mut peak_b_t = summary.map_or(0.0, |s| s.peak_b_t);
    let mut stored_energy_j = summary.map_or(0.0, |s| s.total_stored_energy_j);
    let mut core_loss_w = summary.map_or(0.0, |s| s.total_core_loss_w);
    let eddy_loss_w = summary.map_or(0.0, |s| s.total_eddy_loss_w);
    let mut copper_loss_w = summary.map_or(0.0, |s| s.total_copper_loss_w);
    let mut peak_force_n = 0.0f64;
    let mut peak_torque_nm = 0.0f64;
    let min_demag_margin_pct = summary.and_then(|s| s.min_demag_margin_pct);
    let demagnetized = summary.is_some_and(|s| s.demagnetized);

    if let Some(s) = summary {
        for m in &s.motions {
            peak_force_n = peak_force_n.max(m.force_mag_n);
            peak_torque_nm = peak_torque_nm.max(m.torque_mag_nm);
        }
        for d in &s.domains {
            for br in &d.branches {
                peak_force_n = peak_force_n.max(br.force_n.abs());
            }
        }
    }

    let has_domain_or_island = summary.is_some_and(|s| !s.domains.is_empty());
    let mut dev_energy = 0.0f64;
    let mut dev_core = 0.0f64;
    let mut dev_cu = 0.0f64;
    for dev in &mag.devices {
        if let Some(fr) = dev.frames.get(k).or_else(|| dev.frames.last()) {
            peak_b_t = peak_b_t.max(fr.b_t.abs());
            peak_force_n = peak_force_n.max(fr.force_n.abs());
            peak_torque_nm = peak_torque_nm.max(fr.torque_nm.abs());
            dev_energy += fr.energy_j.max(0.0);
            dev_core += fr.core_loss_w.max(0.0);
            dev_cu += fr.copper_loss_w.max(0.0);
        }
    }
    if !has_domain_or_island {
        stored_energy_j += dev_energy;
        core_loss_w += dev_core;
        copper_loss_w += dev_cu;
    } else if stored_energy_j == 0.0 {
        stored_energy_j = dev_energy;
    }

    KpiData {
        stamp,
        peak_b_t,
        stored_energy_j,
        core_loss_w,
        eddy_loss_w,
        copper_loss_w,
        peak_force_n,
        peak_torque_nm,
        min_demag_margin_pct,
        demagnetized,
    }
}

fn kpi_chip(ui: &mut egui::Ui, label: &str, value: &str, accent: Option<Color32>, dark: bool) {
    let (_, tc, _) = theme(dark);
    let (bg, border, val_col) = if let Some(c) = accent {
        (
            c.gamma_multiply(if dark { 0.20 } else { 0.12 }),
            c.gamma_multiply(if dark { 0.72 } else { 0.60 }),
            c,
        )
    } else {
        (app_theme::card_fill(dark, false), app_theme::card_stroke(dark), tc)
    };
    egui::Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0, border))
        .corner_radius(app_theme::R_SM)
        .inner_margin(Margin::symmetric(6, 2))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                if !label.is_empty() {
                    ui.label(RichText::new(label).small().weak());
                }
                ui.label(RichText::new(value).small().strong().color(val_col));
            });
        });
}

fn paint_kpi_strip(ui: &mut egui::Ui, kpi: &KpiData, dark: bool) {
    let ctx = ui.ctx().clone();
    let u_b = UnitSel::get(&ctx, "T");
    let u_e = UnitSel::get(&ctx, "J");
    let u_w = UnitSel::get(&ctx, "W");
    let u_f = UnitSel::get(&ctx, "N");
    let u_t = UnitSel::get(&ctx, "N·m");
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
        kpi_chip(ui, "", &kpi.stamp, Some(app_theme::accent(dark)), dark);
        if kpi.peak_b_t > 0.0 || kpi.peak_b_t.is_finite() {
            kpi_chip(ui, "Peak |B|", &viewkit::fmt_unit(u_b.v(kpi.peak_b_t), &u_b.shown), None, dark);
        }
        if kpi.stored_energy_j > 0.0 {
            kpi_chip(ui, "W_m", &viewkit::fmt_unit(u_e.v(kpi.stored_energy_j), &u_e.shown), None, dark);
        }
        let tot_loss = kpi.core_loss_w + kpi.eddy_loss_w + kpi.copper_loss_w;
        if tot_loss > 0.0 {
            let mut parts = Vec::new();
            if kpi.core_loss_w > 0.0 {
                parts.push(format!("core {}", viewkit::fmt_unit(u_w.v(kpi.core_loss_w), &u_w.shown)));
            }
            if kpi.eddy_loss_w > 0.0 {
                parts.push(format!("eddy {}", viewkit::fmt_unit(u_w.v(kpi.eddy_loss_w), &u_w.shown)));
            }
            if kpi.copper_loss_w > 0.0 {
                parts.push(format!("Cu {}", viewkit::fmt_unit(u_w.v(kpi.copper_loss_w), &u_w.shown)));
            }
            kpi_chip(ui, "Loss", &parts.join(" · "), None, dark);
        }
        if kpi.peak_force_n > 1e-12 {
            kpi_chip(ui, "|F|", &viewkit::fmt_unit(u_f.v(kpi.peak_force_n), &u_f.shown), None, dark);
        }
        if kpi.peak_torque_nm > 1e-12 {
            kpi_chip(ui, "|T|", &viewkit::fmt_unit(u_t.v(kpi.peak_torque_nm), &u_t.shown), None, dark);
        }
        if kpi.demagnetized {
            let txt = match kpi.min_demag_margin_pct {
                Some(m) if m.is_finite() => format!("DEMAGNETIZED ({}%)", fmt2(m)),
                _ => "DEMAGNETIZED".into(),
            };
            kpi_chip(ui, "", &txt, Some(app_theme::error(dark)), dark);
        } else if let Some(m) = kpi.min_demag_margin_pct
            && m.is_finite()
            && m < 1000.0
        {
            let col = if m < 20.0 {
                app_theme::warn(dark)
            } else {
                app_theme::success(dark)
            };
            kpi_chip(ui, "Demag", &viewkit::fmt_pct(m), Some(col), dark);
        }
    });
}

// =================================================================================================
// MagView Core Methods
// =================================================================================================

impl MagView {
    pub fn refit(&mut self) {
        self.fitted = false;
        self.fitted_3d = false;
        self.cam_0d.fitted = false;
        self.init = None;
        self.range_cache = None;
        self.range3d_cache = None;
        self.contour_cache = None;
        self.geom_cache = None;
        self.slice3d_cache = None;
        self.summary_cache = None;
        self.gap_radius_init = None;
        self.cut_init = None;
        self.cut3d_custom = false;
        self.cut3d_dragging = None;
        self.selected_comp = None;
        self.qs.reset();
    }

    #[allow(dead_code)]
    pub fn refit_view(&mut self) {
        self.fitted = false;
        self.fitted_3d = false;
        self.cam_0d.fitted = false;
    }

    fn available_modes(r: &CaseResult) -> (bool, bool, bool, bool) {
        let has_2d = r.mag.as_ref().is_some_and(|m| m.domains.iter().any(|d| !d.frames.is_empty()));
        let has_3d = omp::mag::viz::has_mag3d_frames(&r.mag_3d);
        let has_0d = r.mag.as_ref().is_some_and(|m| m.layout.is_some() || !m.islands.is_empty());
        let has_dev = r.mag.as_ref().is_some_and(|m| m.devices.iter().any(|d| !d.frames.is_empty()));
        (has_2d, has_3d, has_0d, has_dev)
    }

    fn validate_mode_and_panel(&mut self, r: &CaseResult) {
        let (has_2d, has_3d, has_0d, has_dev) = Self::available_modes(r);
        let mode_ok = match self.mode {
            CanvasMode::Field2d => has_2d,
            CanvasMode::Slice3d => has_3d,
            CanvasMode::Net0d => has_0d,
            CanvasMode::Devices => has_dev,
        };
        if !mode_ok {
            self.mode = if has_2d {
                CanvasMode::Field2d
            } else if has_3d {
                CanvasMode::Slice3d
            } else if has_0d {
                CanvasMode::Net0d
            } else if has_dev {
                CanvasMode::Devices
            } else {
                CanvasMode::Field2d
            };
        }

        let empty_mag = MagViz::default();
        let mag = r.mag.as_ref().unwrap_or(&empty_mag);
        let has_bh = has_bh_or_psi(r, mag);
        match self.sub_panel {
            SubPanel::BhPsi if !has_bh => self.sub_panel = SubPanel::Traces,
            SubPanel::Profile if !(has_2d || has_3d) => self.sub_panel = SubPanel::Traces,
            _ => {}
        }

        // Default profile sub-mode based on active domain
        if self.mode == CanvasMode::Slice3d {
            self.profile_mode = ProfileSubMode::LineCut;
        } else if let Some(m) = &r.mag {
            let groups = build_groups(m);
            if groups.get(self.domain).is_some_and(|g| g.axisymmetric) {
                self.profile_mode = ProfileSubMode::LineCut;
            }
        }
    }

    fn ensure_init(&mut self, case: usize, r: &CaseResult) {
        let n_dom = r.mag.as_ref().map(|m| m.domains.len()).unwrap_or(0);
        let n_core = r.mag.as_ref().map(|m| m.cores.len()).unwrap_or(0);
        let n_isl = r.mag.as_ref().map(|m| m.islands.len()).unwrap_or(0);
        let n_dev = r.mag.as_ref().map(|m| m.devices.len()).unwrap_or(0);
        let n_3d = r.mag_3d.as_ref().map(|m| m.domains.len()).unwrap_or(0);
        let key = (case, n_dom * 100_000 + n_core * 1_000 + n_isl * 100 + n_dev * 10 + n_3d);
        if self.init == Some(key) {
            return;
        }
        self.init = Some(key);
        self.domain = 0;
        self.domain_3d = 0;
        self.device_idx = 0;
        self.core_idx = 0;
        self.psi_idx = 0;
        self.selected_comp = None;
        self.fitted = false;
        self.fitted_3d = false;
        self.cam_0d.fitted = false;
        self.range_cache = None;
        self.range3d_cache = None;
        self.contour_cache = None;
        self.geom_cache = None;
        self.slice3d_cache = None;
        self.summary_cache = None;
        self.cut_init = None;
        self.cut3d_custom = false;
        self.cut3d_dragging = None;
        self.qs.reset();

        let (has_2d, has_3d, has_0d, has_dev) = Self::available_modes(r);
        self.mode = if has_2d {
            CanvasMode::Field2d
        } else if has_3d {
            CanvasMode::Slice3d
        } else if has_0d {
            CanvasMode::Net0d
        } else if has_dev {
            CanvasMode::Devices
        } else {
            CanvasMode::Field2d
        };

        // Pick sensible default channels across first 1-2 non-zero component groups
        let comp_groups = mag_comp_groups(r);
        let mut total_picked = 0usize;
        for (ci, (_, qs)) in comp_groups.iter().enumerate() {
            if total_picked >= 3 {
                break;
            }
            if qs.iter().any(|q| !q.near_zero) {
                self.qs.ensure_defaults(ci, qs);
                total_picked += self.qs.count(ci);
            }
        }
        if total_picked == 0
            && let Some((_, qs)) = comp_groups.first()
        {
            self.qs.ensure_defaults(0, qs);
        }

        if let Some(m) = &r.mag {
            if !has_2d && !has_3d && !has_0d && !has_dev && !m.cores.is_empty() {
                self.sub_panel = SubPanel::BhPsi;
            } else {
                self.sub_panel = SubPanel::Traces;
            }
        } else {
            self.sub_panel = SubPanel::Traces;
        }
        self.validate_mode_and_panel(r);
    }

    fn ensure_summary_cache(&mut self, r: &CaseResult, k: usize) {
        let fp = r.time.len()
            ^ (r.spectra.len() << 8)
            ^ (r.channels.len() << 16)
            ^ (r.metrics.len() << 24);
        let key = (r.case, k, fp, r.curves.len());
        if self.summary_cache.as_ref().is_some_and(|c| c.key == key) {
            return;
        }
        let summary = summarize_case_result(r, None, Some(k));
        self.summary_cache = Some(SummaryCache { key, summary });
    }

    fn ensure_geom_cache(&mut self, case: usize, group_idx: usize, members: &[&MagDomainViz]) {
        let key = (case, group_idx);
        if self.geom_cache.as_ref().is_some_and(|g| g.key == key) {
            return;
        }
        let mut lo = [f32::INFINITY; 2];
        let mut hi = [f32::NEG_INFINITY; 2];
        let mut centroids = Vec::with_capacity(members.len());
        let mut air_r_sum = 0.0f64;
        let mut air_r_cnt = 0usize;
        let mut r_all_max = 0.0f64;

        for &d in members {
            for &p in &d.nodes {
                lo[0] = lo[0].min(p[0]);
                lo[1] = lo[1].min(p[1]);
                hi[0] = hi[0].max(p[0]);
                hi[1] = hi[1].max(p[1]);
                r_all_max = r_all_max.max((p[0] as f64).hypot(p[1] as f64));
            }
            let mut cs = Vec::with_capacity(d.tris.len());
            for (ei, tri) in d.tris.iter().enumerate() {
                let p0 = d.nodes[tri[0] as usize];
                let p1 = d.nodes[tri[1] as usize];
                let p2 = d.nodes[tri[2] as usize];
                let cx = (p0[0] + p1[0] + p2[0]) / 3.0;
                let cy = (p0[1] + p1[1] + p2[1]) / 3.0;
                cs.push([cx, cy]);
                let rid = d.elem_region.get(ei).copied().unwrap_or(0) as usize;
                let is_gap = d.region_names.get(rid).is_some_and(|n| {
                    let ln = n.to_ascii_lowercase();
                    ln.contains("gap") || ln.contains("air")
                }) || d.region_kinds.get(rid).copied() == Some(MagRegionKind::Air);
                if is_gap && !d.axisymmetric {
                    let r = (cx as f64).hypot(cy as f64);
                    if r > 1e-5 && r < 0.85 * r_all_max.max(1e-4) {
                        air_r_sum += r;
                        air_r_cnt += 1;
                    }
                }
            }
            centroids.push(cs);
        }
        if !lo[0].is_finite() {
            lo = [-0.05, -0.05];
            hi = [0.05, 0.05];
        }
        let default_gap_r = if air_r_cnt > 0 {
            air_r_sum / air_r_cnt as f64
        } else {
            (0.25 * r_all_max).max(1e-3)
        };
        if self.gap_radius_init != Some(key) {
            self.gap_radius = default_gap_r;
            self.gap_radius_init = Some(key);
        }
        if self.cut_init != Some(key) {
            let cy = 0.5 * (lo[1] + hi[1]);
            self.cut_start = [lo[0], cy];
            self.cut_end = [hi[0], cy];
            self.cut_init = Some(key);
        }
        self.geom_cache = Some(GeomCache {
            key,
            lo,
            hi,
            centroids,
            default_gap_r,
        });
    }

    fn active_cut_endpoints(&self, wlo: [f32; 2], whi: [f32; 2], axi: bool) -> ([f32; 2], [f32; 2]) {
        let f = self.cut_frac.clamp(0.02, 0.98);
        match self.cut_orient {
            CutOrientation::Horizontal => {
                let y = wlo[1] + f * (whi[1] - wlo[1]);
                ([wlo[0], y], [whi[0], y])
            }
            CutOrientation::Vertical => {
                let x = wlo[0] + f * (whi[0] - wlo[0]);
                ([x, wlo[1]], [x, whi[1]])
            }
            CutOrientation::Radial => {
                if axi {
                    let z = wlo[1] + f * (whi[1] - wlo[1]);
                    ([wlo[0].max(0.0), z], [whi[0], z])
                } else {
                    let cx = 0.5 * (wlo[0] + whi[0]);
                    let cy = 0.5 * (wlo[1] + whi[1]);
                    let rad = 0.5 * (whi[0] - wlo[0]).max(whi[1] - wlo[1]);
                    let ang = f * std::f32::consts::TAU;
                    let (s, c) = ang.sin_cos();
                    ([cx, cy], [cx + rad * c, cy + rad * s])
                }
            }
            CutOrientation::Custom => (self.cut_start, self.cut_end),
        }
    }

    fn group_range(&mut self, case: usize, group_idx: usize, members: &[&MagDomainViz], fi: usize) -> (f32, f32) {
        if self.fixed_range {
            let key = (case, group_idx, self.field);
            if let Some((k, r)) = self.range_cache && k == key {
                return r;
            }
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for &d in members {
                for fr in &d.frames {
                    let (a, b) = frame_range(d, fr, self.field);
                    lo = lo.min(a);
                    hi = hi.max(b);
                }
            }
            let r = if !lo.is_finite() {
                (0.0, 1.0)
            } else if self.field.signed() {
                let m = lo.abs().max(hi.abs()).max(1e-12);
                (-m, m)
            } else if hi - lo < 1e-12 {
                (lo, lo + 1.0)
            } else {
                (lo, hi)
            };
            self.range_cache = Some((key, r));
            r
        } else {
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for &d in members {
                if let Some(fr) = d.frames.get(fi).or_else(|| d.frames.last()) {
                    let (a, b) = frame_range(d, fr, self.field);
                    lo = lo.min(a);
                    hi = hi.max(b);
                }
            }
            if !lo.is_finite() {
                (0.0, 1.0)
            } else if self.field.signed() {
                let m = lo.abs().max(hi.abs()).max(1e-12);
                (-m, m)
            } else if hi - lo < 1e-12 {
                (lo, lo + 1.0)
            } else {
                (lo, hi)
            }
        }
    }

    fn range_3d(&mut self, case: usize, dom_idx: usize, dom: &Mag3dDomainViz) -> (f32, f32) {
        let key = (case, dom_idx, self.slice_field);
        if let Some((k, r)) = self.range3d_cache && k == key {
            return r;
        }
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for fr in &dom.frames {
            let qf = self.slice_field.qfield(fr);
            if !qf.is_empty() {
                lo = lo.min(qf.lo);
                hi = hi.max(qf.hi);
            }
        }
        let r = if !lo.is_finite() {
            (0.0, 1.0)
        } else if self.slice_field.signed() {
            let m = lo.abs().max(hi.abs()).max(1e-12);
            (-m, m)
        } else if hi - lo < 1e-12 {
            (lo, lo + 1.0)
        } else {
            (lo, hi)
        };
        self.range3d_cache = Some((key, r));
        r
    }

    fn ensure_slice3d_cache(&mut self, case: usize, dom_idx: usize, dom: &Mag3dDomainViz, k: usize) {
        let fi = k.min(dom.frames.len().saturating_sub(1));
        let Some(fr) = dom.frames.get(fi) else { return };
        if !self.slice_field.available(fr) {
            self.slice_field = Mag3dSliceField::BMag;
        }
        let pos_q = (self.slice_pos * 1000.0).round() as i32;
        let key = (case, dom_idx, fi, self.slice_axis, pos_q, self.slice_field);
        if self.slice3d_cache.as_ref().is_some_and(|c| c.key == key) {
            return;
        }
        self.slice3d_cache = Some(build_slice3d(key, dom, fr, self.slice_axis, self.slice_pos, self.slice_field));
    }

    // =============================================================================================
    // Left Sidebar Tree
    // =============================================================================================

    pub fn tree(&mut self, ui: &mut egui::Ui, r: &CaseResult) {
        self.ensure_init(r.case, r);
        if !has_data(r) {
            ui.label(RichText::new("No magnetics data in this case.").weak());
            return;
        }
        self.validate_mode_and_panel(r);

        // Active-mode display controls (Tier switcher & 3D Slice axis/pos live in the canvas toolbar;
        // colormap/range/log live in the interactive colorbar legend; cut & density params live in
        // the "Overlays & Cut…" toolbar popover.)
        match self.mode {
            CanvasMode::Field2d => {
                if let Some(mag) = &r.mag {
                    let groups = build_groups(mag);
                    if groups.len() > 1 {
                        ui.label(RichText::new("2D Magnetic Domain").strong());
                        for (i, g) in groups.iter().enumerate() {
                            if ui.radio(self.domain == i, &g.label).clicked() {
                                self.domain = i;
                                self.fitted = false;
                                self.range_cache = None;
                                self.contour_cache = None;
                                self.geom_cache = None;
                                self.cut_init = None;
                                self.validate_mode_and_panel(r);
                            }
                        }
                        ui.separator();
                    } else {
                        self.domain = 0;
                    }

                    if let Some(g) = groups.get(self.domain)
                        && let Some(fr0) = g.members.first().and_then(|d| d.frames.first())
                    {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new("Field").strong());
                            egui::ComboBox::from_id_salt("mag_field_2d")
                                .selected_text(self.field.name(g.axisymmetric))
                                .width(150.0)
                                .show_ui(ui, |ui| {
                                    for f in MagField::ALL {
                                        if f.available(fr0) {
                                            if ui.selectable_value(&mut self.field, f, f.name(g.axisymmetric)).changed() {
                                                self.range_cache = None;
                                            }
                                        }
                                    }
                                });
                        });
                        ui.separator();

                        ui.label(RichText::new("Overlays").strong());
                        if fr0.freq.is_some()
                            && (!fr0.potential_im.is_empty() || !fr0.bx_im.is_empty() || !fr0.by_im.is_empty())
                        {
                            ui.checkbox(&mut self.animate_harmonic, "animate harmonic phase (AC)");
                        }
                        ui.checkbox(&mut self.contours, "iso-potential flux lines");
                        ui.checkbox(&mut self.vectors, "field vector arrows");
                        ui.checkbox(&mut self.boundaries, "region outlines");
                        ui.checkbox(&mut self.wireframe, "triangle mesh");
                        ui.checkbox(&mut self.probes, "field probes");
                    }
                }
            }
            CanvasMode::Slice3d => {
                if let Some(m3d) = &r.mag_3d && !m3d.domains.is_empty() {
                    if m3d.domains.len() > 1 {
                        ui.label(RichText::new("3D Magnetic Domain").strong());
                        for (i, d) in m3d.domains.iter().enumerate() {
                            if ui.radio(self.domain_3d == i, format!("{} ({} tets)", d.comp, d.tets.len())).clicked() {
                                self.domain_3d = i;
                                self.fitted_3d = false;
                                self.slice3d_cache = None;
                                self.range3d_cache = None;
                                self.cut3d_custom = false;
                            }
                        }
                        ui.separator();
                    } else {
                        self.domain_3d = 0;
                    }
                    self.domain_3d = self.domain_3d.min(m3d.domains.len() - 1);
                    let dom = &m3d.domains[self.domain_3d];
                    if let Some(fr0) = dom.frames.first() {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new("3D Field").strong());
                            egui::ComboBox::from_id_salt("mag_field_3d")
                                .selected_text(self.slice_field.name())
                                .width(150.0)
                                .show_ui(ui, |ui| {
                                    for f in Mag3dSliceField::ALL {
                                        if f.available(fr0)
                                            && ui.selectable_label(self.slice_field == f, f.name()).clicked()
                                        {
                                            self.slice_field = f;
                                            self.slice3d_cache = None;
                                            self.range3d_cache = None;
                                        }
                                    }
                                });
                        });
                        ui.separator();
                    }
                    ui.label(RichText::new("Overlays").strong());
                    ui.checkbox(&mut self.slice_vectors, "in-plane vector arrows");
                    if !dom.coils.is_empty() {
                        ui.checkbox(&mut self.slice_coils, "3D coils projection");
                    }
                    if !dom.probes.is_empty() {
                        ui.checkbox(&mut self.slice_probes, "3D probes projection");
                    }
                }
            }
            CanvasMode::Net0d => {
                ui.label(RichText::new("0D Schematic Display").strong());
                ui.horizontal_wrapped(|ui| {
                    ui.label("Color by");
                    ui.selectable_value(&mut self.net_color_by, NetColorBy::BField, "|B|");
                    ui.selectable_value(&mut self.net_color_by, NetColorBy::Flux, "|Φ|");
                });
                ui.checkbox(&mut self.net_dots, "animate flux dots");
                ui.checkbox(&mut self.net_labels, "component names");
                ui.checkbox(&mut self.net_values, "live value readouts");
            }
            CanvasMode::Devices => {
                if let Some(mag) = &r.mag && !mag.devices.is_empty() {
                    ui.label(RichText::new("Magnetic Devices").strong());
                    for (i, d) in mag.devices.iter().enumerate() {
                        let lbl = format!("{} ({})", d.comp, d.kind.trim_start_matches("el_"));
                        if ui.radio(self.device_idx == i, lbl).clicked() {
                            self.device_idx = i;
                            self.selected_comp = Some(d.comp.clone());
                        }
                    }
                }
            }
        }

        if let Some(mag) = &r.mag && mag.cores.len() > 1 {
            ui.separator();
            ui.label(RichText::new("Cores (B-H)").strong());
            for (i, c) in mag.cores.iter().enumerate() {
                ui.radio_value(&mut self.core_idx, i, &c.comp);
            }
        }

        // Component-grouped collapsible quantity tree
        let comp_groups = mag_comp_groups(r);
        if !comp_groups.is_empty() {
            ui.separator();
            let hdr = if r.kind == StudyKind::Frequency && !r.spectra.is_empty() {
                "Spectra by Component"
            } else if sweep_axis(r).is_some() {
                "Sweep Curves by Component"
            } else {
                "Quantities by Component"
            };
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(hdr).strong());
                if !self.qs.items().is_empty()
                    && ui.small_button("Clear").on_hover_text("Clear all selected traces").clicked()
                {
                    self.qs.clear_all();
                }
            });
            let n_samples = r
                .time
                .len()
                .max(r.spectra.first().map_or(0, |s| s.data.len()))
                .max(r.curves.first().map_or(0, |c| c.y.len()))
                .max(
                    r.mag
                        .as_ref()
                        .and_then(|m| m.devices.first())
                        .map_or(0, |d| d.frames.len()),
                );
            let sel_idx = self
                .selected_comp
                .as_deref()
                .and_then(|sc| comp_groups.iter().position(|(name, _)| name == sc));
            self.qs.begin_tree(n_samples);
            self.qs.track(sel_idx);
            let mut newly_selected: Option<(usize, String)> = None;
            for (ci, (comp_name, qs)) in comp_groups.iter().enumerate() {
                let is_sel = sel_idx == Some(ci);
                if self.qs.node(ui, ci, comp_name, is_sel, &|| qs.clone()) {
                    newly_selected = Some((ci, comp_name.clone()));
                }
            }
            if let Some(zci) = self.qs.zero_section(ui)
                && let Some((cname, _)) = comp_groups.get(zci)
            {
                newly_selected = Some((zci, cname.clone()));
            }
            if let Some((ci, cname)) = newly_selected {
                self.selected_comp = Some(cname.clone());
                if let Some((_, qs)) = comp_groups.get(ci) {
                    self.qs.ensure_defaults(ci, qs);
                }
                if let Some(mag) = &r.mag
                    && let Some(di) = mag.devices.iter().position(|d| d.comp == cname)
                {
                    self.device_idx = di;
                }
            }
        }
    }

    // =============================================================================================
    // Main View (`show`)
    // =============================================================================================

    pub fn show(&mut self, ui: &mut egui::Ui, case: usize, r: &CaseResult, k: usize) {
        if !has_data(r) {
            viewkit::empty_state(
                ui,
                icons::ui::PHYS_MAGNETIC,
                "No magnetics data",
                "Run a case with 0D reluctance, 2D/3D FE magnetics, or circuit-native magnetic devices.",
            );
            return;
        }
        self.ensure_init(r.case, r);
        self.validate_mode_and_panel(r);
        self.ensure_summary_cache(r, k);
        let _ = case;

        let empty_mag = MagViz::default();
        let mag = r.mag.as_ref().unwrap_or(&empty_mag);
        let groups = build_groups(mag);
        let (has_2d, has_3d, has_0d, has_dev) = Self::available_modes(r);
        let n_modes = (has_2d as usize) + (has_3d as usize) + (has_0d as usize) + (has_dev as usize);
        let dark = ui.visuals().dark_mode;

        // Resolve active timestamp / frequency / sweep value
        let (cur_t, cur_freq) = self.resolve_stamp(r, mag, &groups, k);

        // 1. Top KPI Summary Strip
        let kpi = compute_kpi(
            r,
            self.summary_cache.as_ref().and_then(|c| c.summary.as_ref()),
            mag,
            k,
            cur_t,
            cur_freq,
        );
        paint_kpi_strip(ui, &kpi, dark);
        ui.add_space(3.0);

        // 2. Top Toolbar (Tier switcher + Fit + Slice controls + Overlays & Cut popover + Sub-panel tabs + Pop-out)
        let has_bh_tab = has_bh_or_psi(r, mag);
        ui.horizontal_wrapped(|ui| {
            if n_modes > 1 {
                if has_2d && ui.selectable_label(self.mode == CanvasMode::Field2d, "2D Field").clicked() {
                    self.mode = CanvasMode::Field2d;
                    self.validate_mode_and_panel(r);
                }
                if has_3d && ui.selectable_label(self.mode == CanvasMode::Slice3d, "3D Slice").clicked() {
                    self.mode = CanvasMode::Slice3d;
                    self.validate_mode_and_panel(r);
                }
                if has_0d && ui.selectable_label(self.mode == CanvasMode::Net0d, "0D Schematic").clicked() {
                    self.mode = CanvasMode::Net0d;
                    self.validate_mode_and_panel(r);
                }
                if has_dev && ui.selectable_label(self.mode == CanvasMode::Devices, "Devices").clicked() {
                    self.mode = CanvasMode::Devices;
                    self.validate_mode_and_panel(r);
                }
                ui.separator();
            }

            if matches!(self.mode, CanvasMode::Field2d | CanvasMode::Slice3d | CanvasMode::Net0d)
                && (has_2d || has_3d || has_0d)
                && ui.button("Fit").on_hover_text("Fit canvas view (or double-click canvas)").clicked()
            {
                match self.mode {
                    CanvasMode::Field2d => self.fitted = false,
                    CanvasMode::Slice3d => self.fitted_3d = false,
                    CanvasMode::Net0d => self.cam_0d.fitted = false,
                    CanvasMode::Devices => {}
                }
            }

            if self.mode == CanvasMode::Slice3d && has_3d {
                ui.separator();
                for (ax, lbl) in [(0usize, "X"), (1, "Y"), (2, "Z")] {
                    if ui.selectable_label(self.slice_axis == ax, lbl).clicked() {
                        self.slice_axis = ax;
                        self.fitted_3d = false;
                        self.slice3d_cache = None;
                        self.cut3d_custom = false;
                    }
                }
                if ui
                    .add(egui::Slider::new(&mut self.slice_pos, 0.02..=0.98).max_decimals(2).show_value(false))
                    .on_hover_text("3D cut-plane position")
                    .changed()
                {
                    self.slice3d_cache = None;
                }
                if let Some(sc) = &self.slice3d_cache {
                    ui.label(
                        RichText::new(format!("{}={}", axis_name(self.slice_axis), viewkit::fmt_length(sc.plane_val as f64)))
                            .small()
                            .weak(),
                    );
                }
            }

            if (self.mode == CanvasMode::Field2d && has_2d) || (self.mode == CanvasMode::Slice3d && has_3d) {
                ui.separator();
                if ui
                    .selectable_label(self.cut_on, "Cut Line")
                    .on_hover_text("Toggle spatial line profile cut on the field canvas")
                    .clicked()
                {
                    self.cut_on = !self.cut_on;
                    if self.cut_on {
                        self.profile_mode = ProfileSubMode::LineCut;
                        self.sub_panel = SubPanel::Profile;
                    }
                }

                let pop_btn = ui
                    .add(icons::button(icons::ui::SLIDERS, "Overlays & Cut…"))
                    .on_hover_text("Configure contour levels, vector density, air-gap radius, and cut-line coordinates");
                egui::Popup::from_toggle_button_response(&pop_btn)
                    .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                    .show(|ui| {
                        ui.set_min_width(250.0);
                        match self.mode {
                            CanvasMode::Field2d => {
                                let axi = groups.get(self.domain).is_some_and(|g| g.axisymmetric);
                                ui.label(RichText::new("2D Overlays").strong());
                                ui.horizontal_wrapped(|ui| {
                                    ui.checkbox(&mut self.contours, "Contours");
                                    if self.contours {
                                        ui.label("Levels");
                                        super::numfield::bounded_drag(ui, &mut self.n_contours, 4.0, 48.0, |dv| dv);
                                    }
                                });
                                ui.horizontal_wrapped(|ui| {
                                    ui.checkbox(&mut self.vectors, "Vectors");
                                    if self.vectors {
                                        ui.radio_value(&mut self.vector_h, false, "B");
                                        ui.radio_value(&mut self.vector_h, true, "H");
                                        ui.label("Grid");
                                        super::numfield::bounded_drag(ui, &mut self.vector_density, 6.0, 40.0, |dv| dv);
                                    }
                                });
                                if !axi {
                                    let max_r = self
                                        .geom_cache
                                        .as_ref()
                                        .map(|gc| (gc.hi[0].abs().max(gc.lo[0].abs())).hypot(gc.hi[1].abs().max(gc.lo[1].abs())) as f64)
                                        .unwrap_or(0.2)
                                        .max(1e-3);
                                    ui.horizontal_wrapped(|ui| {
                                        ui.label("Air-gap r_gap [m]");
                                        super::numfield::bounded_drag(ui, &mut self.gap_radius, 1e-5, max_r, |dv| dv.speed(max_r * 0.005));
                                        if let Some(gc) = &self.geom_cache && ui.small_button("auto").clicked() {
                                            self.gap_radius = gc.default_gap_r;
                                        }
                                    });
                                }
                                ui.separator();
                                ui.label(RichText::new("Line Profile Cut").strong());
                                ui.checkbox(&mut self.cut_on, "Show cut line on canvas");
                                ui.horizontal_wrapped(|ui| {
                                    ui.selectable_value(&mut self.cut_orient, CutOrientation::Horizontal, if axi { "Radial (r)" } else { "Horizontal" });
                                    ui.selectable_value(&mut self.cut_orient, CutOrientation::Vertical, if axi { "Axial (z)" } else { "Vertical" });
                                    if !axi {
                                        ui.selectable_value(&mut self.cut_orient, CutOrientation::Radial, "Radial");
                                    }
                                    ui.selectable_value(&mut self.cut_orient, CutOrientation::Custom, "Custom");
                                });
                                if self.cut_orient != CutOrientation::Custom {
                                    let lbl = match self.cut_orient {
                                        CutOrientation::Radial if !axi => "Angle",
                                        _ => "Position",
                                    };
                                    ui.add(egui::Slider::new(&mut self.cut_frac, 0.02..=0.98).text(lbl).max_decimals(2));
                                } else {
                                    let (wlo, whi) = self.geom_cache.as_ref().map(|g| (g.lo, g.hi)).unwrap_or(([-1.0, -1.0], [1.0, 1.0]));
                                    let pad_x = ((whi[0] - wlo[0]).abs() * 0.5).max(0.1) as f64;
                                    let pad_y = ((whi[1] - wlo[1]).abs() * 0.5).max(0.1) as f64;
                                    let spd = ((whi[0] - wlo[0]).abs().max((whi[1] - wlo[1]).abs()) * 0.005).max(1e-5) as f64;
                                    ui.horizontal(|ui| {
                                        ui.label("A [m]");
                                        super::numfield::bounded_drag(ui, &mut self.cut_start[0], wlo[0] as f64 - pad_x, whi[0] as f64 + pad_x, |dv| dv.speed(spd));
                                        super::numfield::bounded_drag(ui, &mut self.cut_start[1], wlo[1] as f64 - pad_y, whi[1] as f64 + pad_y, |dv| dv.speed(spd));
                                    });
                                    ui.horizontal(|ui| {
                                        ui.label("B [m]");
                                        super::numfield::bounded_drag(ui, &mut self.cut_end[0], wlo[0] as f64 - pad_x, whi[0] as f64 + pad_x, |dv| dv.speed(spd));
                                        super::numfield::bounded_drag(ui, &mut self.cut_end[1], wlo[1] as f64 - pad_y, whi[1] as f64 + pad_y, |dv| dv.speed(spd));
                                    });
                                }
                            }
                            CanvasMode::Slice3d => {
                                let (ua, va) = slice_plane_axes(self.slice_axis);
                                ui.label(RichText::new("3D Slice Overlays").strong());
                                ui.horizontal_wrapped(|ui| {
                                    ui.checkbox(&mut self.slice_vectors, "Vectors");
                                    if self.slice_vectors {
                                        ui.radio_value(&mut self.slice_vector_h, false, "B");
                                        ui.radio_value(&mut self.slice_vector_h, true, "H");
                                        ui.label("Grid");
                                        super::numfield::bounded_drag(ui, &mut self.slice_vector_density, 6.0, 36.0, |dv| dv);
                                    }
                                });
                                ui.separator();
                                ui.label(RichText::new("3D Line Profile Cut").strong());
                                ui.checkbox(&mut self.cut_on, "Show cut line on canvas");
                                ui.horizontal_wrapped(|ui| {
                                    if ui.selectable_label(!self.cut3d_custom && self.cut3d_horiz, format!("Along {}", axis_name(ua).to_uppercase())).clicked() {
                                        self.cut3d_custom = false;
                                        self.cut3d_horiz = true;
                                    }
                                    if ui.selectable_label(!self.cut3d_custom && !self.cut3d_horiz, format!("Along {}", axis_name(va).to_uppercase())).clicked() {
                                        self.cut3d_custom = false;
                                        self.cut3d_horiz = false;
                                    }
                                    if ui.selectable_label(self.cut3d_custom, "Custom").clicked() {
                                        if !self.cut3d_custom && let Some(sc) = &self.slice3d_cache {
                                            let (a, b) = self.active_3d_cut_endpoints(sc.lo_2d, sc.hi_2d);
                                            self.cut3d_start = a;
                                            self.cut3d_end = b;
                                        }
                                        self.cut3d_custom = true;
                                    }
                                });
                                if !self.cut3d_custom {
                                    ui.add(egui::Slider::new(&mut self.cut3d_frac, 0.05..=0.95).text("Offset").max_decimals(2));
                                } else if let Some(sc) = &self.slice3d_cache {
                                    let (wlo, whi) = (sc.lo_2d, sc.hi_2d);
                                    let pad_u = ((whi[0] - wlo[0]).abs() * 0.5).max(0.1) as f64;
                                    let pad_v = ((whi[1] - wlo[1]).abs() * 0.5).max(0.1) as f64;
                                    let spd = ((whi[0] - wlo[0]).abs().max((whi[1] - wlo[1]).abs()) * 0.005).max(1e-5) as f64;
                                    ui.horizontal(|ui| {
                                        ui.label("A [m]");
                                        super::numfield::bounded_drag(ui, &mut self.cut3d_start[0], wlo[0] as f64 - pad_u, whi[0] as f64 + pad_u, |dv| dv.speed(spd));
                                        super::numfield::bounded_drag(ui, &mut self.cut3d_start[1], wlo[1] as f64 - pad_v, whi[1] as f64 + pad_v, |dv| dv.speed(spd));
                                    });
                                    ui.horizontal(|ui| {
                                        ui.label("B [m]");
                                        super::numfield::bounded_drag(ui, &mut self.cut3d_end[0], wlo[0] as f64 - pad_u, whi[0] as f64 + pad_u, |dv| dv.speed(spd));
                                        super::numfield::bounded_drag(ui, &mut self.cut3d_end[1], wlo[1] as f64 - pad_v, whi[1] as f64 + pad_v, |dv| dv.speed(spd));
                                    });
                                }
                            }
                            _ => {}
                        }
                    });
            }

            ui.separator();
            ui.selectable_value(&mut self.sub_panel, SubPanel::Traces, "Traces");
            ui.selectable_value(&mut self.sub_panel, SubPanel::Quantities, "Quantities");
            if has_bh_tab {
                ui.selectable_value(&mut self.sub_panel, SubPanel::BhPsi, "B-H & ψ-i");
            }
            if has_2d || has_3d {
                ui.selectable_value(&mut self.sub_panel, SubPanel::Profile, "Profile / Air-Gap");
            }

            ui.separator();
            if ui
                .add(icons::button(icons::ui::POP_OUT, "Pop out Quantities…"))
                .on_hover_text("Open all magnetics tables (energy, windings, regions, forces, magnets, probes, devices) in a detached window")
                .clicked()
            {
                self.quantities_popout = true;
            }
        });

        let has_any_canvas = has_2d || has_3d || has_0d || has_dev;
        let bottom_h = if has_any_canvas {
            (ui.available_height() * 0.37).clamp(165.0, 310.0)
        } else {
            ui.available_height().max(240.0)
        };
        let canvas_h = (ui.available_height() - bottom_h - 8.0).max(200.0);

        // 3. Primary Visual Canvas
        if has_any_canvas {
            match self.mode {
                CanvasMode::Field2d if has_2d => {
                    self.show_2d_canvas(ui, r, &groups, k, canvas_h);
                    ui.add_space(6.0);
                }
                CanvasMode::Slice3d if has_3d => {
                    if let Some(m3d) = &r.mag_3d {
                        self.show_3d_slice_canvas(ui, r, m3d, k, canvas_h, &kpi.stamp);
                        ui.add_space(6.0);
                    }
                }
                CanvasMode::Net0d if has_0d => {
                    self.show_0d_canvas(ui, r, mag, k, canvas_h, &kpi.stamp);
                    ui.add_space(6.0);
                }
                CanvasMode::Devices if has_dev => {
                    self.show_devices_canvas(ui, mag, k, canvas_h, &kpi.stamp);
                    ui.add_space(6.0);
                }
                _ => {}
            }
        }

        // 4. Bottom Post-Processing Sub-Panel
        match self.sub_panel {
            SubPanel::Traces => self.show_traces(ui, r, mag, cur_t, cur_freq, bottom_h),
            SubPanel::Quantities => self.show_quantities(ui, r, mag, k, bottom_h),
            SubPanel::BhPsi => self.show_bh_psi(ui, r, mag, k, cur_t, bottom_h),
            SubPanel::Profile => self.show_profile_airgap(ui, r, mag, k, bottom_h),
        }

        // 5. Detached Quantities Window
        if self.quantities_popout {
            let mut open = self.quantities_popout;
            let title = format!("Magnetics Quantities · {} · {}", r.case_name, kpi.stamp);
            super::detach::native_window(ui.ctx(), "mag_quantities_popout", &title, [920.0, 620.0], &mut open, |ui| {
                egui::ScrollArea::both().id_salt("mag_quantities_popout_scroll").show(ui, |ui| {
                    self.show_quantities_contents(ui, r, mag, k, "pop");
                });
            });
            self.quantities_popout = open;
        }
    }

    fn active_3d_cut_endpoints(&self, wlo: [f32; 2], whi: [f32; 2]) -> ([f32; 2], [f32; 2]) {
        if self.cut3d_custom {
            return (self.cut3d_start, self.cut3d_end);
        }
        let f = self.cut3d_frac.clamp(0.05, 0.95);
        if self.cut3d_horiz {
            let v = wlo[1] + f * (whi[1] - wlo[1]);
            ([wlo[0], v], [whi[0], v])
        } else {
            let u = wlo[0] + f * (whi[0] - wlo[0]);
            ([u, wlo[1]], [u, whi[1]])
        }
    }

    fn resolve_stamp(&self, r: &CaseResult, mag: &MagViz, groups: &[DomainGroup<'_>], k: usize) -> (f64, Option<f64>) {
        if self.mode == CanvasMode::Field2d
            && let Some(g) = groups.get(self.domain).or_else(|| groups.first())
            && let Some(fr) = g.members.first().and_then(|d| d.frames.get(k).or_else(|| d.frames.last()))
        {
            return (fr.t, fr.freq);
        }
        if self.mode == CanvasMode::Slice3d
            && let Some(m3d) = &r.mag_3d
            && let Some(d) = m3d.domains.get(self.domain_3d).or_else(|| m3d.domains.first())
            && let Some(fr) = d.frames.get(k).or_else(|| d.frames.last())
        {
            return (fr.t, fr.freq);
        }
        if let Some(fr) = mag.islands.first().and_then(|isl| isl.frames.get(k).or_else(|| isl.frames.last())) {
            return (fr.t, fr.freq);
        }
        if let Some(fr) = mag
            .devices
            .get(self.device_idx)
            .or_else(|| mag.devices.first())
            .and_then(|d| d.frames.get(k).or_else(|| d.frames.last()))
        {
            return (fr.t, fr.freq);
        }
        if let Some(s) = mag
            .cores
            .get(self.core_idx)
            .or_else(|| mag.cores.first())
            .and_then(|c| c.history.get(k).or_else(|| c.history.last()))
        {
            return (s.t, None);
        }
        if let Some(fr) = groups.first().and_then(|g| g.members.first()).and_then(|d| d.frames.get(k).or_else(|| d.frames.last())) {
            return (fr.t, fr.freq);
        }
        if let Some(m3d) = &r.mag_3d
            && let Some(fr) = m3d.domains.first().and_then(|d| d.frames.get(k).or_else(|| d.frames.last()))
        {
            return (fr.t, fr.freq);
        }
        (r.time.get(k).copied().unwrap_or(0.0), None)
    }

    // =============================================================================================
    // Canvas 2A: 2D Planar & Axisymmetric FE
    // =============================================================================================

    fn show_2d_canvas(&mut self, ui: &mut egui::Ui, r: &CaseResult, groups: &[DomainGroup<'_>], k: usize, canvas_h: f32) {
        let dark = ui.visuals().dark_mode;
        let (bg, tc, _wall) = theme(dark);
        let pill_bg = app_theme::scrim_fill(dark);

        self.domain = self.domain.min(groups.len() - 1);
        let group_label = groups[self.domain].label.clone();
        let axi = groups[self.domain].axisymmetric;
        let members: Vec<&MagDomainViz> = groups[self.domain].members.clone();
        let frames: Vec<&MagFrame> = members
            .iter()
            .filter_map(|d| d.frames.get(k).or_else(|| d.frames.last()))
            .collect();
        let mut harm_phase: Option<(f32, f32)> = None;
        if let Some(fr0) = frames.first() {
            if !self.field.available(fr0) {
                self.field = MagField::BMag;
            }
            if self.animate_harmonic
                && fr0.freq.is_some()
                && (!fr0.potential_im.is_empty() || !fr0.bx_im.is_empty() || !fr0.by_im.is_empty())
            {
                ui.ctx().request_repaint();
                let theta = ui.input(|i| i.time) as f32 * std::f32::consts::TAU * 0.35;
                harm_phase = Some(theta.sin_cos());
            }
        }
        self.ensure_geom_cache(r.case, self.domain, &members);

        // Sync ColorScaleCfg with public fields
        self.scale_2d.global_range = self.fixed_range;
        self.scale_2d.log_scale = self.log_scale;
        if let Some(c) = self.cmap {
            self.scale_2d.auto_cmap = false;
            self.scale_2d.cmap = c;
        } else {
            self.scale_2d.auto_cmap = true;
        }

        let ctx = ui.ctx().clone();
        let unit = self.field.unit(axi);
        let u_field = UnitSel::get(&ctx, unit);
        let (auto_lo, auto_hi) = self.group_range(r.case, self.domain, &members, k);
        let (lo_v, hi_v) = apply_scale_bounds(&self.scale_2d, auto_lo, auto_hi, &u_field);
        let signed = self.field.signed();
        let cmap = if self.scale_2d.auto_cmap {
            if signed { Colormap::Diverging } else { Colormap::Turbo }
        } else {
            self.scale_2d.cmap
        };
        let log_on = self.scale_2d.log_scale && !signed;
        let cm = |val: f32| -> Color32 { map_color(cmap, val, lo_v, hi_v, log_on, signed) };

        let canvas_sz = Vec2::new(ui.available_width(), canvas_h);
        let (resp, painter) = ui.allocate_painter(canvas_sz, Sense::click_and_drag());
        let rect = resp.rect;
        painter.rect_filled(rect, 0.0, bg);
        let painter = painter.with_clip_rect(rect);

        let (wlo, whi) = self
            .geom_cache
            .as_ref()
            .map(|g| (g.lo, g.hi))
            .unwrap_or(([-0.05, -0.05], [0.05, 0.05]));

        // Handle interactive endpoint dragging & cursor feedback on cut line before panning camera
        let mut dragged_cut = false;
        if self.cut_on && self.fitted {
            let to_scr = |w: [f32; 2]| -> Pos2 {
                Pos2::new(rect.left() + self.pan.x + w[0] * self.zoom, rect.top() + self.pan.y - w[1] * self.zoom)
            };
            let to_wld = |s: Pos2| -> [f32; 2] {
                [(s.x - rect.left() - self.pan.x) / self.zoom, -(s.y - rect.top() - self.pan.y) / self.zoom]
            };
            let (ca, cb) = self.active_cut_endpoints(wlo, whi, axi);
            let sa = to_scr(ca);
            let sb = to_scr(cb);
            if let Some(hp) = resp.hover_pos()
                && (hp.distance(sa) < 14.0 || hp.distance(sb) < 14.0)
            {
                ui.ctx().set_cursor_icon(if self.cut_dragging.is_some() {
                    egui::CursorIcon::Grabbing
                } else {
                    egui::CursorIcon::Grab
                });
            }
            if resp.drag_started()
                && let Some(p) = resp.interact_pointer_pos()
            {
                if p.distance(sa) < 14.0 {
                    self.cut_start = ca;
                    self.cut_end = cb;
                    self.cut_orient = CutOrientation::Custom;
                    self.cut_dragging = Some(0);
                } else if p.distance(sb) < 14.0 {
                    self.cut_start = ca;
                    self.cut_end = cb;
                    self.cut_orient = CutOrientation::Custom;
                    self.cut_dragging = Some(1);
                }
            }
            if let Some(which) = self.cut_dragging {
                if resp.dragged()
                    && let Some(p) = resp.interact_pointer_pos()
                {
                    let wp = to_wld(p);
                    if which == 0 {
                        self.cut_start = wp;
                    } else {
                        self.cut_end = wp;
                    }
                    ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
                    dragged_cut = true;
                } else if !resp.dragged() {
                    self.cut_dragging = None;
                }
            }
        } else {
            self.cut_dragging = None;
        }

        if !dragged_cut {
            Self::handle_world_cam(&mut self.pan, &mut self.zoom, &mut self.fitted, ui, &resp, wlo, whi, 128.0);
        }

        let to_screen = |w: [f32; 2]| -> Pos2 {
            Pos2::new(rect.left() + self.pan.x + w[0] * self.zoom, rect.top() + self.pan.y - w[1] * self.zoom)
        };
        let to_world = |s: Pos2| -> [f32; 2] {
            [(s.x - rect.left() - self.pan.x) / self.zoom, -(s.y - rect.top() - self.pan.y) / self.zoom]
        };

        if frames.len() == members.len() {
            // 1. Colored triangle mesh
            for (mi, (&d, &fr)) in members.iter().zip(frames.iter()).enumerate() {
                let is_sliding_rotor = mi > 0 || d.comp.ends_with(" (rotor)");
                let has_motion = fr.rotor_angle.abs() > 1e-12 || fr.translation.abs() > 1e-12;
                let mut mesh = Mesh::default();
                if self.field == MagField::Az && fr.potential.len() == d.nodes.len() {
                    if !has_motion && harm_phase.is_none() {
                        for (ni, &nd) in d.nodes.iter().enumerate() {
                            mesh.colored_vertex(to_screen(nd), cm(fr.potential[ni]));
                        }
                        for tri in &d.tris {
                            mesh.add_triangle(tri[0], tri[1], tri[2]);
                        }
                    } else {
                        for (ei, tri) in d.tris.iter().enumerate() {
                            let moving = has_motion && is_moving_elem(d, ei, is_sliding_rotor);
                            let base = mesh.vertices.len() as u32;
                            for &ni in tri {
                                let idx = ni as usize;
                                let wp = transform_pt(d.nodes[idx], fr, moving);
                                let val = phasor_eval(&fr.potential, &fr.potential_im, idx, harm_phase);
                                mesh.colored_vertex(to_screen(wp), cm(val));
                            }
                            mesh.add_triangle(base, base + 1, base + 2);
                        }
                    }
                } else {
                    for (ei, tri) in d.tris.iter().enumerate() {
                        let moving = has_motion && is_moving_elem(d, ei, is_sliding_rotor);
                        let col = cm(elem_val(self.field, fr, ei, harm_phase));
                        let base = mesh.vertices.len() as u32;
                        for &ni in tri {
                            let wp = transform_pt(d.nodes[ni as usize], fr, moving);
                            mesh.colored_vertex(to_screen(wp), col);
                        }
                        mesh.add_triangle(base, base + 1, base + 2);
                    }
                }
                painter.add(Shape::mesh(mesh));
            }

            // 2. Wireframe overlay
            if self.wireframe {
                let wstroke = Stroke::new(0.6, tc.gamma_multiply(0.22));
                for (mi, (&d, &fr)) in members.iter().zip(frames.iter()).enumerate() {
                    let is_sliding_rotor = mi > 0 || d.comp.ends_with(" (rotor)");
                    let has_motion = fr.rotor_angle.abs() > 1e-12 || fr.translation.abs() > 1e-12;
                    for (ei, tri) in d.tris.iter().enumerate() {
                        let moving = has_motion && is_moving_elem(d, ei, is_sliding_rotor);
                        let p0 = to_screen(transform_pt(d.nodes[tri[0] as usize], fr, moving));
                        let p1 = to_screen(transform_pt(d.nodes[tri[1] as usize], fr, moving));
                        let p2 = to_screen(transform_pt(d.nodes[tri[2] as usize], fr, moving));
                        painter.line_segment([p0, p1], wstroke);
                        painter.line_segment([p1, p2], wstroke);
                        painter.line_segment([p2, p0], wstroke);
                    }
                }
            }

            // 3. Iso-potential flux lines
            if self.contours {
                let phase_q = harm_phase
                    .map(|(s, c)| ((s.atan2(c) * 180.0 / std::f32::consts::PI).round() as i32) as usize)
                    .unwrap_or(usize::MAX);
                let ckey = (r.case, self.domain, k, self.n_contours ^ (phase_q << 10));
                if harm_phase.is_some() || self.contour_cache.as_ref().is_none_or(|c| c.key != ckey) {
                    let (mut alo, mut ahi) = (f32::INFINITY, f32::NEG_INFINITY);
                    for &fr in &frames {
                        for (ni, &v) in fr.potential.iter().enumerate() {
                            let val = if harm_phase.is_some() {
                                v.hypot(fr.potential_im.get(ni).copied().unwrap_or(0.0))
                            } else {
                                v
                            };
                            if val.is_finite() {
                                if harm_phase.is_some() {
                                    alo = alo.min(-val);
                                    ahi = ahi.max(val);
                                } else {
                                    alo = alo.min(val);
                                    ahi = ahi.max(val);
                                }
                            }
                        }
                    }
                    let levels: Vec<f32> = if alo.is_finite() && ahi - alo > 1e-20 {
                        (1..=self.n_contours)
                            .map(|i| alo + (i as f32) * (ahi - alo) / ((self.n_contours + 1) as f32))
                            .collect()
                    } else {
                        Vec::new()
                    };
                    let per_member: Vec<Vec<[[f32; 2]; 2]>> = members
                        .iter()
                        .zip(frames.iter())
                        .enumerate()
                        .map(|(mi, (&d, &fr))| {
                            let is_sliding_rotor = mi > 0 || d.comp.ends_with(" (rotor)");
                            iso_contours(d, fr, is_sliding_rotor, &levels, harm_phase)
                        })
                        .collect();
                    if harm_phase.is_none() {
                        self.contour_cache = Some(ContourCache { key: ckey, per_member });
                    } else {
                        let lcol = if dark { Color32::from_white_alpha(190) } else { Color32::from_black_alpha(180) };
                        let lstroke = Stroke::new(1.0, lcol);
                        for segs in &per_member {
                            for &[a, b] in segs {
                                painter.line_segment([to_screen(a), to_screen(b)], lstroke);
                            }
                        }
                    }
                }
                if harm_phase.is_none() && let Some(cc) = &self.contour_cache {
                    let lcol = if dark { Color32::from_white_alpha(190) } else { Color32::from_black_alpha(180) };
                    let lstroke = Stroke::new(1.0, lcol);
                    for segs in &cc.per_member {
                        for &[a, b] in segs {
                            painter.line_segment([to_screen(a), to_screen(b)], lstroke);
                        }
                    }
                }
            }

            // 4. Region boundaries
            if self.boundaries {
                let bcol = if dark { Color32::from_rgb(245, 245, 250) } else { Color32::from_rgb(25, 28, 36) };
                let bstroke = Stroke::new(1.3, bcol.gamma_multiply(0.85));
                for (mi, (&d, &fr)) in members.iter().zip(frames.iter()).enumerate() {
                    let is_sliding_rotor = mi > 0 || d.comp.ends_with(" (rotor)");
                    for &[a, b] in &d.boundary_edges {
                        let pa = to_screen(transform_pt(a, fr, is_sliding_rotor));
                        let pb = to_screen(transform_pt(b, fr, is_sliding_rotor));
                        painter.line_segment([pa, pb], bstroke);
                    }
                }
            }

            // 5. B or H vector arrows
            if self.vectors {
                let nx = self.vector_density.max(6);
                let span_x = (whi[0] - wlo[0]).max(1e-6);
                let span_y = (whi[1] - wlo[1]).max(1e-6);
                let cell = (span_x / nx as f32).max(span_y / nx as f32);
                let mut occ: BTreeSet<(i32, i32)> = BTreeSet::new();
                let mut vmax = 1e-12f32;
                for (&d, &fr) in members.iter().zip(frames.iter()) {
                    let (vx_re, vx_im, vy_re, vy_im) = if self.vector_h {
                        (&fr.hx, &fr.hx_im, &fr.hy, &fr.hy_im)
                    } else {
                        (&fr.bx, &fr.bx_im, &fr.by, &fr.by_im)
                    };
                    for ei in 0..d.tris.len() {
                        let vm = phasor_eval(vx_re, vx_im, ei, harm_phase).hypot(phasor_eval(vy_re, vy_im, ei, harm_phase));
                        vmax = vmax.max(vm);
                    }
                }
                let arrow_len_px = (rect.width().min(rect.height()) / nx as f32 * 0.72).clamp(8.0, 26.0);
                let acol = if self.vector_h {
                    app_theme::info(dark)
                } else if dark {
                    Color32::from_rgb(255, 245, 200)
                } else {
                    Color32::from_rgb(20, 20, 30)
                };
                if let Some(gc) = &self.geom_cache {
                    for (mi, (&d, &fr)) in members.iter().zip(frames.iter()).enumerate() {
                        let is_sliding_rotor = mi > 0 || d.comp.ends_with(" (rotor)");
                        let has_motion = fr.rotor_angle.abs() > 1e-12 || fr.translation.abs() > 1e-12;
                        let (vx_re, vx_im, vy_re, vy_im) = if self.vector_h {
                            (&fr.hx, &fr.hx_im, &fr.hy, &fr.hy_im)
                        } else {
                            (&fr.bx, &fr.bx_im, &fr.by, &fr.by_im)
                        };
                        let Some(cents) = gc.centroids.get(mi) else { continue };
                        for (ei, &lc) in cents.iter().enumerate() {
                            let moving = has_motion && is_moving_elem(d, ei, is_sliding_rotor);
                            let wc = transform_pt(lc, fr, moving);
                            let gx = ((wc[0] - wlo[0]) / cell).floor() as i32;
                            let gy = ((wc[1] - wlo[1]) / cell).floor() as i32;
                            if !occ.insert((gx, gy)) {
                                continue;
                            }
                            let fv = transform_vec(
                                [phasor_eval(vx_re, vx_im, ei, harm_phase), phasor_eval(vy_re, vy_im, ei, harm_phase)],
                                fr,
                                moving,
                            );
                            let fm = fv[0].hypot(fv[1]);
                            if fm < 1e-4 * vmax {
                                continue;
                            }
                            let dir = Vec2::new(fv[0] / fm, -fv[1] / fm);
                            let sc = (0.35 + 0.65 * (fm / vmax).sqrt()) * arrow_len_px;
                            let p0 = to_screen(wc);
                            let p1 = p0 + dir * sc;
                            viewkit::arrow(&painter, p0, p1, acol.gamma_multiply(0.9), 1.2, 4.5);
                        }
                    }
                }
            }

            // 6. Probes (de-overlapped labels)
            if self.probes
                && let Some(d0) = members.first()
            {
                let mut placed_labels: Vec<Rect> = Vec::new();
                let p_dot = app_theme::iface_active(dark);
                for pr in &d0.probes {
                    let sp = to_screen([pr.pos[0] as f32, pr.pos[1] as f32]);
                    painter.circle_stroke(sp, 5.5, Stroke::new(1.5, app_theme::contrast_ink(p_dot)));
                    painter.circle_filled(sp, 3.0, p_dot);
                    let g = painter.layout_no_wrap(pr.name.clone(), FontId::proportional(app_theme::FONT_MIN), tc);
                    let desired = Rect::from_min_size(Pos2::new(sp.x + 7.0, sp.y - 7.0 - g.size().y), g.size());
                    let pr_rect = place_label_rect(desired, rect, &mut placed_labels);
                    painter.rect_filled(pr_rect.expand2(Vec2::new(4.0, 2.0)), CornerRadius::same(app_theme::R_SM), pill_bg);
                    painter.galley(pr_rect.min, g, tc);
                }
            }

            // 7. Axisymmetric axis line (r = 0)
            if axi {
                let a0 = to_screen([0.0, wlo[1]]);
                let a1 = to_screen([0.0, whi[1]]);
                painter.line_segment([a0, a1], Stroke::new(1.2, app_theme::info(dark).gamma_multiply(0.75)));
            }

            // 8. Interactive Line Profile Cut overlay
            if self.cut_on {
                let (ca, cb) = self.active_cut_endpoints(wlo, whi, axi);
                let sa = to_screen(ca);
                let sb = to_screen(cb);
                let cut_col = app_theme::iface_active(dark);
                let cut_ink = app_theme::contrast_ink(cut_col);
                dashed_segment(&painter, sa, sb, Stroke::new(2.2, cut_col), 8.0, 5.0);
                for (pt, lbl) in [(sa, "A"), (sb, "B")] {
                    painter.circle_filled(pt, 5.0, cut_col);
                    painter.circle_stroke(pt, 5.5, Stroke::new(1.2, cut_ink));
                    let g = painter.layout_no_wrap(lbl.to_string(), FontId::proportional(app_theme::FONT_MIN), cut_col);
                    let lr = Rect::from_min_size(pt + Vec2::new(7.0, -7.0 - g.size().y), g.size());
                    painter.rect_filled(lr.expand2(Vec2::new(3.0, 1.0)), CornerRadius::same(app_theme::R_SM), pill_bg);
                    painter.galley(lr.min, g, cut_col);
                }
            }

            // 9. Hover readout (UnitSel-aware)
            if let Some(pos) = resp.hover_pos() && rect.contains(pos) {
                let wp = to_world(pos);
                if let Some(hit) = sample_at_point(&members, &frames, wp, harm_phase) {
                    let u_m = UnitSel::get(&ctx, "m");
                    let u_b = UnitSel::get(&ctx, "T");
                    let u_h = UnitSel::get(&ctx, "A/m");
                    let u_j = UnitSel::get(&ctx, "A/m²");
                    let u_l = UnitSel::get(&ctx, "W/m³");
                    let u_e = UnitSel::get(&ctx, "J/m³");
                    let bmag = hit.b_mag_override.unwrap_or_else(|| hit.bx.hypot(hit.by));
                    let hmag = hit.hx.hypot(hit.hy);
                    let mur = if hmag > 1e-6 { (bmag as f64) / (MU0 * hmag as f64) } else { 1.0 };
                    let (ax_a, ax_b) = if axi { ("r", "z") } else { ("x", "y") };
                    let pot_lbl = if axi { "r·A_φ" } else { "A_z" };
                    let mut txt = format!(
                        "{} ({:?})\n({ax_a}, {ax_b}) = ({}, {}) {}\n|B| = {}  (B_{ax_a}={}, B_{ax_b}={})\n|H| = {}  (H_{ax_a}={}, H_{ax_b}={}, μ_r ≈ {})\n{pot_lbl} = {} {}  |J| = {}",
                        hit.region,
                        hit.kind,
                        fmt2(u_m.v(wp[0] as f64)),
                        fmt2(u_m.v(wp[1] as f64)),
                        u_m.shown,
                        viewkit::fmt_unit(u_b.v(bmag as f64), &u_b.shown),
                        fmt2(u_b.v(hit.bx as f64)),
                        fmt2(u_b.v(hit.by as f64)),
                        viewkit::fmt_unit(u_h.v(hmag as f64), &u_h.shown),
                        fmt2(u_h.v(hit.hx as f64)),
                        fmt2(u_h.v(hit.hy as f64)),
                        fmt2(mur),
                        fmt2(hit.az as f64),
                        if axi { "Wb/(2π)" } else { "Wb/m" },
                        viewkit::fmt_unit(u_j.v(hit.jz as f64), &u_j.shown),
                    );
                    if let Some(p_loss) = hit.loss {
                        txt.push_str(&format!("\nloss density = {}", viewkit::fmt_unit(u_l.v(p_loss as f64), &u_l.shown)));
                    }
                    if let Some(w_m) = hit.energy {
                        txt.push_str(&format!("\nenergy density = {}", viewkit::fmt_unit(u_e.v(w_m as f64), &u_e.shown)));
                    }
                    tip(&painter, rect, pos, &txt, dark);
                }
            }
        }

        // Interactive plated legend & title pill
        let lbl = if log_on {
            format!("{} [{}] (log)", self.field.name(axi), u_field.shown)
        } else {
            format!("{} [{}]", self.field.name(axi), u_field.shown)
        };
        let lo_disp = u_field.v(lo_v as f64) as f32;
        let hi_disp = u_field.v(hi_v as f64) as f32;
        let s_scale = u_field.v(1.0);
        let inv_scale = if s_scale.is_finite() && s_scale.abs() > 1e-30 { 1.0 / s_scale } else { 1.0 };
        let cm_disp = |disp_val: f32| cm((disp_val as f64 * inv_scale) as f32);
        if legend_interactive(
            ui,
            &painter,
            rect,
            ui.scope_id().with("mag_legend_2d"),
            &lbl,
            lo_disp,
            hi_disp,
            &mut self.scale_2d,
            &cm_disp,
        ) {
            self.fixed_range = self.scale_2d.global_range;
            self.log_scale = self.scale_2d.log_scale;
            self.cmap = if self.scale_2d.auto_cmap { None } else { Some(self.scale_2d.cmap) };
            self.range_cache = None;
        }

        let mut title = format!("{} · {}", r.case_name, group_label);
        if let Some(fr_r) = frames.get(1).or(frames.first()) {
            if fr_r.rotor_angle.abs() > 1e-6 {
                title.push_str(&format!(" · θ = {}°", fmt2(fr_r.rotor_angle.to_degrees())));
            }
            if fr_r.translation.abs() > 1e-9 {
                title.push_str(&format!(" · Δx = {}", viewkit::fmt_length(fr_r.translation)));
            }
        }
        let tg = painter.layout_no_wrap(title, FontId::proportional(13.0), tc);
        let trect = Rect::from_min_size(rect.left_top() + Vec2::new(10.0, 8.0), tg.size());
        painter.rect_filled(trect.expand2(Vec2::new(6.0, 3.0)), CornerRadius::same(app_theme::R_SM), pill_bg);
        painter.galley(trect.min, tg, tc);
    }

    // =============================================================================================
    // Canvas 2B: 3D Magnetic Domain Cross-Section Cut-Plane
    // =============================================================================================

    fn show_3d_slice_canvas(
        &mut self,
        ui: &mut egui::Ui,
        r: &CaseResult,
        m3d: &Mag3dViz,
        k: usize,
        canvas_h: f32,
        stamp: &str,
    ) {
        if m3d.domains.is_empty() {
            return;
        }
        self.domain_3d = self.domain_3d.min(m3d.domains.len() - 1);
        let dom = &m3d.domains[self.domain_3d];
        self.ensure_slice3d_cache(r.case, self.domain_3d, dom, k);

        // Sync ColorScaleCfg with 3D slice fields
        self.scale_3d.global_range = self.slice_fixed_range;
        self.scale_3d.log_scale = self.slice_log_scale;
        if let Some(c) = self.cmap {
            self.scale_3d.auto_cmap = false;
            self.scale_3d.cmap = c;
        } else {
            self.scale_3d.auto_cmap = true;
        }

        let ctx = ui.ctx().clone();
        let u_field = UnitSel::get(&ctx, self.slice_field.unit());
        let (auto_lo, auto_hi) = if self.slice_fixed_range {
            self.range_3d(r.case, self.domain_3d, dom)
        } else if let Some(sc) = &self.slice3d_cache {
            (sc.val_lo, sc.val_hi)
        } else {
            (0.0, 1.0)
        };
        let (lo_v, hi_v) = apply_scale_bounds(&self.scale_3d, auto_lo, auto_hi, &u_field);

        let dark = ui.visuals().dark_mode;
        let (bg, tc, _wall) = theme(dark);
        let pill_bg = app_theme::scrim_fill(dark);

        let signed = self.slice_field.signed();
        let log_on = self.scale_3d.log_scale && !signed;
        let cmap = if self.scale_3d.auto_cmap {
            if signed { Colormap::Diverging } else { Colormap::Turbo }
        } else {
            self.scale_3d.cmap
        };
        let cm = |val: f32| map_color(cmap, val, lo_v, hi_v, log_on, signed);

        let canvas_sz = Vec2::new(ui.available_width(), canvas_h);
        let (resp, painter) = ui.allocate_painter(canvas_sz, Sense::click_and_drag());
        let rect = resp.rect;
        painter.rect_filled(rect, 0.0, bg);
        let painter = painter.with_clip_rect(rect);

        let (wlo, whi, plane_val, ua, va, axis_span) = if let Some(sc) = &self.slice3d_cache {
            (sc.lo_2d, sc.hi_2d, sc.plane_val, sc.u_axis, sc.v_axis, (sc.axis_hi - sc.axis_lo).max(1e-6))
        } else {
            ([-0.05, -0.05], [0.05, 0.05], 0.0, 0, 2, 0.1)
        };

        // Interactive 3D cut line endpoint dragging + cursor feedback before panning camera
        let mut dragged_cut = false;
        if self.cut_on && self.fitted_3d {
            let to_scr = |w: [f32; 2]| -> Pos2 {
                Pos2::new(rect.left() + self.pan_3d.x + w[0] * self.zoom_3d, rect.top() + self.pan_3d.y - w[1] * self.zoom_3d)
            };
            let to_wld = |s: Pos2| -> [f32; 2] {
                [(s.x - rect.left() - self.pan_3d.x) / self.zoom_3d, -(s.y - rect.top() - self.pan_3d.y) / self.zoom_3d]
            };
            let (ca, cb) = self.active_3d_cut_endpoints(wlo, whi);
            let sa = to_scr(ca);
            let sb = to_scr(cb);
            if let Some(hp) = resp.hover_pos()
                && (hp.distance(sa) < 14.0 || hp.distance(sb) < 14.0)
            {
                ui.ctx().set_cursor_icon(if self.cut3d_dragging.is_some() {
                    egui::CursorIcon::Grabbing
                } else {
                    egui::CursorIcon::Grab
                });
            }
            if resp.drag_started()
                && let Some(p) = resp.interact_pointer_pos()
            {
                if p.distance(sa) < 14.0 {
                    self.cut3d_start = ca;
                    self.cut3d_end = cb;
                    self.cut3d_custom = true;
                    self.cut3d_dragging = Some(0);
                } else if p.distance(sb) < 14.0 {
                    self.cut3d_start = ca;
                    self.cut3d_end = cb;
                    self.cut3d_custom = true;
                    self.cut3d_dragging = Some(1);
                }
            }
            if let Some(which) = self.cut3d_dragging {
                if resp.dragged()
                    && let Some(p) = resp.interact_pointer_pos()
                {
                    let wp = to_wld(p);
                    if which == 0 {
                        self.cut3d_start = wp;
                    } else {
                        self.cut3d_end = wp;
                    }
                    ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
                    dragged_cut = true;
                } else if !resp.dragged() {
                    self.cut3d_dragging = None;
                }
            }
        } else {
            self.cut3d_dragging = None;
        }

        if !dragged_cut {
            Self::handle_world_cam(&mut self.pan_3d, &mut self.zoom_3d, &mut self.fitted_3d, ui, &resp, wlo, whi, 128.0);
        }
        let to_screen = |w: [f32; 2]| -> Pos2 {
            Pos2::new(rect.left() + self.pan_3d.x + w[0] * self.zoom_3d, rect.top() + self.pan_3d.y - w[1] * self.zoom_3d)
        };
        let to_world = |s: Pos2| -> [f32; 2] {
            [(s.x - rect.left() - self.pan_3d.x) / self.zoom_3d, -(s.y - rect.top() - self.pan_3d.y) / self.zoom_3d]
        };

        if let Some(sc) = &self.slice3d_cache {
            // 1. Exact tet-plane intersection triangles
            let mut mesh = Mesh::default();
            for st in &sc.tris {
                let base = mesh.vertices.len() as u32;
                if let Some(vv) = st.v_vals {
                    for i in 0..3 {
                        mesh.colored_vertex(to_screen(st.pts[i]), cm(vv[i]));
                    }
                } else {
                    let col = cm(st.val);
                    for i in 0..3 {
                        mesh.colored_vertex(to_screen(st.pts[i]), col);
                    }
                }
                mesh.add_triangle(base, base + 1, base + 2);
            }
            painter.add(Shape::mesh(mesh));

            // 2. In-plane B or H vector arrows
            if self.slice_vectors && !sc.tris.is_empty() {
                let nx = self.slice_vector_density.max(6);
                let span_u = (whi[0] - wlo[0]).max(1e-6);
                let span_v = (whi[1] - wlo[1]).max(1e-6);
                let cell = (span_u / nx as f32).max(span_v / nx as f32);
                let mut occ: BTreeSet<(i32, i32)> = BTreeSet::new();
                let mut vmax = 1e-12f32;
                for st in &sc.tris {
                    let vec3 = if self.slice_vector_h { st.h3 } else { st.b3 };
                    vmax = vmax.max(vec3[ua].hypot(vec3[va]));
                }
                let arrow_len_px = (rect.width().min(rect.height()) / nx as f32 * 0.72).clamp(8.0, 26.0);
                let acol = if self.slice_vector_h {
                    app_theme::info(dark)
                } else if dark {
                    Color32::from_rgb(255, 245, 200)
                } else {
                    Color32::from_rgb(20, 20, 30)
                };
                for st in &sc.tris {
                    let cu = (st.pts[0][0] + st.pts[1][0] + st.pts[2][0]) / 3.0;
                    let cv = (st.pts[0][1] + st.pts[1][1] + st.pts[2][1]) / 3.0;
                    let gx = ((cu - wlo[0]) / cell).floor() as i32;
                    let gy = ((cv - wlo[1]) / cell).floor() as i32;
                    if !occ.insert((gx, gy)) {
                        continue;
                    }
                    let vec3 = if self.slice_vector_h { st.h3 } else { st.b3 };
                    let (fu, fv) = (vec3[ua], vec3[va]);
                    let fm = fu.hypot(fv);
                    if fm < 1e-4 * vmax {
                        continue;
                    }
                    let dir = Vec2::new(fu / fm, -fv / fm);
                    let len = (0.35 + 0.65 * (fm / vmax).sqrt()) * arrow_len_px;
                    let p0 = to_screen([cu, cv]);
                    viewkit::arrow(&painter, p0, p0 + dir * len, acol.gamma_multiply(0.9), 1.2, 4.5);
                }
            }

            let mut placed_labels: Vec<Rect> = Vec::new();

            // 3. Projected 3D coils onto the cut plane
            if self.slice_coils {
                for coil in &dom.coils {
                    paint_projected_coil3d(&painter, rect, coil, self.slice_axis, ua, va, plane_val, axis_span, self.zoom_3d, &to_screen, dark, pill_bg, tc, &mut placed_labels);
                }
            }

            // 4. Projected 3D probes onto the cut plane (de-overlapped)
            if self.slice_probes {
                let p_dot = app_theme::iface_active(dark);
                let p_ink = app_theme::contrast_ink(p_dot);
                for pr in &dom.probes {
                    let dist = (pr.pos[self.slice_axis] as f32 - plane_val).abs();
                    let near = dist <= 0.14 * axis_span;
                    let sp = to_screen([pr.pos[ua] as f32, pr.pos[va] as f32]);
                    let col = if near { p_dot } else { p_dot.gamma_multiply(0.45) };
                    painter.circle_stroke(sp, 5.5, Stroke::new(if near { 1.5 } else { 1.0 }, p_ink.gamma_multiply(if near { 0.9 } else { 0.45 })));
                    if near {
                        painter.circle_filled(sp, 3.0, col);
                    }
                    let lbl = if near {
                        pr.name.clone()
                    } else {
                        format!("{} (Δ{}={})", pr.name, axis_name(self.slice_axis), viewkit::fmt_length(dist as f64))
                    };
                    let lcol = tc.gamma_multiply(if near { 1.0 } else { 0.72 });
                    let g = painter.layout_no_wrap(lbl, FontId::proportional(app_theme::FONT_MIN), lcol);
                    let desired = Rect::from_min_size(Pos2::new(sp.x + 7.0, sp.y - 7.0 - g.size().y), g.size());
                    let pr_rect = place_label_rect(desired, rect, &mut placed_labels);
                    painter.rect_filled(pr_rect.expand2(Vec2::new(3.0, 1.5)), CornerRadius::same(app_theme::R_SM), pill_bg);
                    painter.galley(pr_rect.min, g, lcol);
                }
            }

            // 5. Cut line overlay for 3D line profile (draggable A/B handles)
            if self.cut_on {
                let (ca, cb) = self.active_3d_cut_endpoints(wlo, whi);
                let sa = to_screen(ca);
                let sb = to_screen(cb);
                let cut_col = app_theme::iface_active(dark);
                let cut_ink = app_theme::contrast_ink(cut_col);
                dashed_segment(&painter, sa, sb, Stroke::new(2.0, cut_col), 8.0, 5.0);
                for (pt, lbl) in [(sa, "A"), (sb, "B")] {
                    painter.circle_filled(pt, 5.0, cut_col);
                    painter.circle_stroke(pt, 5.5, Stroke::new(1.2, cut_ink));
                    let g = painter.layout_no_wrap(lbl.to_string(), FontId::proportional(app_theme::FONT_MIN), cut_col);
                    let lr = Rect::from_min_size(pt + Vec2::new(7.0, -7.0 - g.size().y), g.size());
                    painter.rect_filled(lr.expand2(Vec2::new(3.0, 1.0)), CornerRadius::same(app_theme::R_SM), pill_bg);
                    painter.galley(lr.min, g, cut_col);
                }
            }

            // 6. Hover readout (UnitSel-aware)
            if let Some(pos) = resp.hover_pos() && rect.contains(pos) {
                let wp = to_world(pos);
                if let Some((st, _)) = sample_slice3d(sc, wp) {
                    let u_m = UnitSel::get(&ctx, "m");
                    let u_b = UnitSel::get(&ctx, "T");
                    let u_h = UnitSel::get(&ctx, "A/m");
                    let u_j = UnitSel::get(&ctx, "A/m²");
                    let u_l = UnitSel::get(&ctx, "W/m³");
                    let u_e = UnitSel::get(&ctx, "J/m³");
                    let mut p3 = [0.0f32; 3];
                    p3[self.slice_axis] = plane_val;
                    p3[ua] = wp[0];
                    p3[va] = wp[1];
                    let reg = dom.region_names.get(st.rid as usize).map(|s| s.as_str()).unwrap_or("region");
                    let mut txt = format!(
                        "{reg}\n(x, y, z) = ({}, {}, {}) {}\n|B| = {}  (Bx={}, By={}, Bz={})",
                        fmt2(u_m.v(p3[0] as f64)),
                        fmt2(u_m.v(p3[1] as f64)),
                        fmt2(u_m.v(p3[2] as f64)),
                        u_m.shown,
                        viewkit::fmt_unit(u_b.v(st.b_mag as f64), &u_b.shown),
                        fmt2(u_b.v(st.b3[0] as f64)),
                        fmt2(u_b.v(st.b3[1] as f64)),
                        fmt2(u_b.v(st.b3[2] as f64)),
                    );
                    if st.h_mag > 0.0 {
                        txt.push_str(&format!("\n|H| = {}", viewkit::fmt_unit(u_h.v(st.h_mag as f64), &u_h.shown)));
                    }
                    if st.j_mag > 0.0 {
                        txt.push_str(&format!("  |J| = {}", viewkit::fmt_unit(u_j.v(st.j_mag as f64), &u_j.shown)));
                    }
                    if st.energy > 0.0 {
                        txt.push_str(&format!("\nw_m = {}", viewkit::fmt_unit(u_e.v(st.energy as f64), &u_e.shown)));
                    }
                    if st.loss > 0.0 {
                        txt.push_str(&format!("  loss = {}", viewkit::fmt_unit(u_l.v(st.loss as f64), &u_l.shown)));
                    }
                    tip(&painter, rect, pos, &txt, dark);
                }
            }
        }

        // Axis indicator in bottom-left
        let ax_o = Pos2::new(rect.left() + 22.0, rect.bottom() - 22.0);
        let ax_col = tc.gamma_multiply(0.75);
        viewkit::arrow(&painter, ax_o, ax_o + Vec2::new(26.0, 0.0), ax_col, 1.3, 5.0);
        viewkit::arrow(&painter, ax_o, ax_o + Vec2::new(0.0, -26.0), ax_col, 1.3, 5.0);
        painter.text(ax_o + Vec2::new(30.0, 0.0), Align2::LEFT_CENTER, axis_name(ua), FontId::proportional(app_theme::FONT_MIN), ax_col);
        painter.text(ax_o + Vec2::new(0.0, -30.0), Align2::CENTER_BOTTOM, axis_name(va), FontId::proportional(app_theme::FONT_MIN), ax_col);

        let lbl = if log_on {
            format!("{} [{}] (log)", self.slice_field.name(), u_field.shown)
        } else {
            format!("{} [{}]", self.slice_field.name(), u_field.shown)
        };
        let lo_disp = u_field.v(lo_v as f64) as f32;
        let hi_disp = u_field.v(hi_v as f64) as f32;
        let s_scale = u_field.v(1.0);
        let inv_scale = if s_scale.is_finite() && s_scale.abs() > 1e-30 { 1.0 / s_scale } else { 1.0 };
        let cm_disp = |disp_val: f32| cm((disp_val as f64 * inv_scale) as f32);
        if legend_interactive(
            ui,
            &painter,
            rect,
            ui.scope_id().with("mag_legend_3d"),
            &lbl,
            lo_disp,
            hi_disp,
            &mut self.scale_3d,
            &cm_disp,
        ) {
            self.slice_fixed_range = self.scale_3d.global_range;
            self.slice_log_scale = self.scale_3d.log_scale;
            self.cmap = if self.scale_3d.auto_cmap { None } else { Some(self.scale_3d.cmap) };
            self.range3d_cache = None;
        }

        let title = format!(
            "{} · {} · {} = {} · {}",
            r.case_name,
            dom.comp,
            axis_name(self.slice_axis),
            viewkit::fmt_length(plane_val as f64),
            stamp
        );
        let tg = painter.layout_no_wrap(title, FontId::proportional(13.0), tc);
        let trect = Rect::from_min_size(rect.left_top() + Vec2::new(10.0, 8.0), tg.size());
        painter.rect_filled(trect.expand2(Vec2::new(6.0, 3.0)), CornerRadius::same(app_theme::R_SM), pill_bg);
        painter.galley(trect.min, tg, tc);
    }

    // =============================================================================================
    // Canvas 2C: 0D Reluctance Network Interactive Schematic
    // =============================================================================================

    fn show_0d_canvas(&mut self, ui: &mut egui::Ui, r: &CaseResult, mag: &MagViz, k: usize, canvas_h: f32, stamp: &str) {
        let Some(layout) = &mag.layout else {
            self.show_islands_table(ui, mag, k, canvas_h);
            return;
        };

        let dark = ui.visuals().dark_mode;
        let (bg, tc, wall) = theme(dark);
        let pill_bg = app_theme::scrim_fill(dark);
        let ctx = ui.ctx().clone();
        let u_b = UnitSel::get(&ctx, "T");
        let u_wb = UnitSel::get(&ctx, "Wb");
        let u_h = UnitSel::get(&ctx, "A/m");
        let u_f = UnitSel::get(&ctx, "N");

        // Gather live branch states across all islands at frame k
        let mut branch_map: HashMap<&str, &ReluctanceBranchViz> = HashMap::new();
        let mut max_b = 1e-6f64;
        let mut max_flux = 1e-12f64;
        let mut any_nonzero_flux = false;
        for isl in &mag.islands {
            if let Some(fr) = isl.frames.get(k).or_else(|| isl.frames.last()) {
                for br in &fr.branches {
                    branch_map.insert(br.comp.as_str(), br);
                    max_b = max_b.max(br.b_t.abs());
                    let fm = br.flux_wb.hypot(br.flux_im_wb);
                    max_flux = max_flux.max(fm);
                    if fm > 1e-12 {
                        any_nonzero_flux = true;
                    }
                }
            }
        }

        if let Some(c) = self.cmap {
            self.scale_0d.auto_cmap = false;
            self.scale_0d.cmap = c;
        } else {
            self.scale_0d.auto_cmap = true;
        }
        let cmap = if self.scale_0d.auto_cmap { Colormap::Turbo } else { self.scale_0d.cmap };
        let (auto_lo, auto_hi, u_scale, scale_prefix) = match self.net_color_by {
            NetColorBy::BField => (0.0f32, max_b as f32, &u_b, "|B|"),
            NetColorBy::Flux => (0.0f32, max_flux as f32, &u_wb, "|Φ|"),
        };
        let (scale_lo, scale_hi) = apply_scale_bounds(&self.scale_0d, auto_lo, auto_hi, u_scale);
        let log_0d = self.scale_0d.log_scale;
        let cm = |val: f32| map_color(cmap, val, scale_lo, scale_hi, log_0d, false);

        let canvas_sz = Vec2::new(ui.available_width(), canvas_h);
        let (resp, painter) = ui.allocate_painter(canvas_sz, Sense::click_and_drag());
        let rect = resp.rect;
        painter.rect_filled(rect, 0.0, bg);
        let painter = painter.with_clip_rect(rect);

        self.cam_0d.handle(ui, &resp, layout.lo, layout.hi, 110.0);
        let zoom = self.cam_0d.zoom;
        let pan = self.cam_0d.pan;
        let to_scr = |p: [f32; 2]| -> Pos2 { rect.min + pan + Vec2::new(p[0], p[1]) * zoom };

        let dot_phase_of = |comp: &str| -> f32 {
            for isl in &mag.islands {
                let end = k.min(isl.frames.len().saturating_sub(1));
                if !isl.frames.get(end).is_some_and(|f| f.branches.iter().any(|b| b.comp == comp)) {
                    continue;
                }
                let n_frames = isl.frames.len().max(1) as f32;
                let travel_per_step = 180.0 / n_frames.max(12.0);
                let mut acc = 0.0f32;
                for j in 0..=end {
                    if let Some(br) = isl.frames[j].branches.iter().find(|b| b.comp == comp) {
                        acc += (br.flux_wb / max_flux).clamp(-1.0, 1.0) as f32 * travel_per_step;
                    }
                }
                return acc;
            }
            0.0
        };
        let _ = any_nonzero_flux;
        let any_ac_freq = mag
            .islands
            .iter()
            .any(|isl| isl.frames.get(k).or_else(|| isl.frames.last()).is_some_and(|f| f.freq.is_some()));
        let harm_sc = if self.animate_harmonic && any_ac_freq {
            ui.ctx().request_repaint();
            Some((ui.input(|i| i.time) as f32 * std::f32::consts::TAU * 0.35).sin_cos())
        } else {
            None
        };

        let mut hover_tip: Option<(Pos2, String)> = None;
        let hover_pos = resp.hover_pos().filter(|p| rect.contains(*p));

        // 1. Routed magnetic wires + frame-driven flux dots
        for link in &layout.links {
            let br = link
                .branch_comp
                .as_deref()
                .and_then(|n| branch_map.get(n).copied())
                .or_else(|| layout.comps.get(link.a.0).and_then(|c| branch_map.get(c.name.as_str()).copied()))
                .or_else(|| layout.comps.get(link.b.0).and_then(|c| branch_map.get(c.name.as_str()).copied()));

            let spts: Vec<Pos2> = link.pts.iter().map(|&p| to_scr(p)).collect();
            if spts.len() < 2 {
                continue;
            }
            let (metric_val, flux_val, flux_mag) = if let Some(b) = br {
                let fm = b.flux_wb.hypot(b.flux_im_wb);
                let mv = match self.net_color_by {
                    NetColorBy::BField => b.b_t.abs() as f32,
                    NetColorBy::Flux => fm as f32,
                };
                let inst_flux = if let Some((s, c)) = harm_sc
                    && b.flux_im_wb.abs() > 1e-18
                {
                    b.flux_wb * c as f64 - b.flux_im_wb * s as f64
                } else {
                    b.flux_wb
                };
                (mv, inst_flux, fm)
            } else {
                (0.0, 0.0, 0.0)
            };

            let col = if br.is_some() { cm(metric_val) } else { wall };
            let frac = (flux_mag / max_flux).clamp(0.0, 1.0) as f32;
            let width = (1.8 + 2.2 * frac) * zoom.clamp(0.65, 1.5);
            for w in spts.windows(2) {
                painter.line_segment([w[0], w[1]], Stroke::new(width, col));
            }

            // Flux dots along wire (advance with frame index k, stationary when paused)
            if self.net_dots && flux_mag > 1e-12 {
                let total_len = viewkit::poly_len(&spts);
                if total_len > 14.0 {
                    let spacing = 30.0f32;
                    let phase = br
                        .map(|b| dot_phase_of(&b.comp).rem_euclid(spacing))
                        .unwrap_or(0.0);
                    let mut d = phase;
                    let dot_col = if dark { Color32::WHITE } else { Color32::from_gray(20) };
                    while d < total_len {
                        let (pos, tang) = viewkit::along(&spts, d);
                        painter.circle_filled(pos, (2.6 + 1.0 * frac).min(4.0), dot_col.gamma_multiply(0.92));
                        let dir = if flux_val >= 0.0 { tang } else { -tang };
                        let nrm = viewkit::rot(dir);
                        let tip_p = pos + dir * 4.5;
                        painter.add(Shape::convex_polygon(
                            vec![tip_p, pos - dir * 2.0 + nrm * 2.8, pos - dir * 2.0 - nrm * 2.8],
                            col,
                            Stroke::NONE,
                        ));
                        d += spacing;
                    }
                }
            }

            // Wire hover check
            if let Some(hp) = hover_pos
                && hover_tip.is_none()
                && viewkit::poly_dist(hp, &spts) < 7.0
                && let Some(b) = br
            {
                hover_tip = Some((hp, format_branch_tip(&ctx, b)));
            }
        }

        // 2. Magnetic component symbols
        let mut clicked_comp: Option<String> = None;
        for c in &layout.comps {
            let center = to_scr(c.pos);
            let sz = Vec2::new((c.size[0] * zoom).max(26.0), (c.size[1] * zoom).max(22.0));
            let crect = Rect::from_center_size(center, sz);
            let br = branch_map.get(c.name.as_str()).copied();
            let selected = self.selected_comp.as_deref() == Some(c.name.as_str());

            paint_mag_net_symbol(&painter, c, crect, br, &cm, dark, selected, zoom);

            // Pins
            for pin in &c.pins {
                let pp = to_scr(pin.pos);
                painter.circle_filled(pp, (3.0 * zoom.clamp(0.7, 1.3)).max(2.0), wall);
            }

            // Labels & live readouts
            if self.net_labels {
                let g = painter.layout_no_wrap(c.name.clone(), FontId::proportional(11.0), tc);
                let lpos = Pos2::new(crect.center().x - 0.5 * g.size().x, crect.top() - g.size().y - 4.0);
                let lrect = Rect::from_min_size(lpos, g.size());
                painter.rect_filled(lrect.expand2(Vec2::new(3.0, 1.0)), CornerRadius::same(3), pill_bg);
                painter.galley(lpos, g, tc);
            }
            if self.net_values && let Some(b) = br {
                let readout = match c.kind.as_str() {
                    "mag_reluctance" => {
                        if b.force_n.abs() > 1e-6 {
                            format!(
                                "B={} · F={}",
                                viewkit::fmt_unit(u_b.v(b.b_t), &u_b.shown),
                                viewkit::fmt_unit(u_f.v(b.force_n), &u_f.shown)
                            )
                        } else {
                            format!(
                                "B={} · Φ={}",
                                viewkit::fmt_unit(u_b.v(b.b_t), &u_b.shown),
                                viewkit::fmt_unit(u_wb.v(b.flux_wb), &u_wb.shown)
                            )
                        }
                    }
                    "mag_core" => format!(
                        "B={} · H={}",
                        viewkit::fmt_unit(u_b.v(b.b_t), &u_b.shown),
                        viewkit::fmt_unit(u_h.v(b.h_am), &u_h.shown)
                    ),
                    "mag_pm" => {
                        if b.demagnetized {
                            format!("B={} · DEMAG!", viewkit::fmt_unit(u_b.v(b.b_t), &u_b.shown))
                        } else {
                            format!("B={} · m={}%", viewkit::fmt_unit(u_b.v(b.b_t), &u_b.shown), fmt2(b.demag_margin_pct))
                        }
                    }
                    _ => format!(
                        "Φ={} · B={}",
                        viewkit::fmt_unit(u_wb.v(b.flux_wb), &u_wb.shown),
                        viewkit::fmt_unit(u_b.v(b.b_t), &u_b.shown)
                    ),
                };
                let rcol = if b.demagnetized { app_theme::error(dark) } else { tc };
                let g = painter.layout_no_wrap(readout, FontId::proportional(app_theme::FONT_MIN), rcol);
                let rpos = Pos2::new(crect.center().x - 0.5 * g.size().x, crect.bottom() + 3.0);
                let rrect = Rect::from_min_size(rpos, g.size());
                painter.rect_filled(rrect.expand2(Vec2::new(3.0, 1.0)), CornerRadius::same(app_theme::R_SM), pill_bg);
                painter.galley(rpos, g, rcol);
            }

            if let Some(hp) = hover_pos && crect.expand(4.0).contains(hp) {
                let txt = if let Some(b) = br {
                    format_branch_tip(&ctx, b)
                } else {
                    format!("{} ({})", c.name, c.kind)
                };
                hover_tip = Some((hp, txt));
            }
            if resp.clicked()
                && let Some(cp) = resp.interact_pointer_pos()
                && crect.expand(4.0).contains(cp)
            {
                clicked_comp = Some(c.name.clone());
            }
        }
        if let Some(cname) = clicked_comp {
            self.selected_comp = Some(cname);
        }

        if let Some((hp, txt)) = hover_tip {
            tip(&painter, rect, hp, &txt, dark);
        }

        let scale_lbl = if log_0d {
            format!("{scale_prefix} [{}] (log)", u_scale.shown)
        } else {
            format!("{scale_prefix} [{}]", u_scale.shown)
        };
        let lo_disp = u_scale.v(scale_lo as f64) as f32;
        let hi_disp = u_scale.v(scale_hi as f64) as f32;
        let s_sc = u_scale.v(1.0);
        let inv_sc = if s_sc.is_finite() && s_sc.abs() > 1e-30 { 1.0 / s_sc } else { 1.0 };
        let cm_disp = |disp_val: f32| cm((disp_val as f64 * inv_sc) as f32);
        if legend_interactive(
            ui,
            &painter,
            rect,
            ui.scope_id().with("mag_legend_0d"),
            &scale_lbl,
            lo_disp,
            hi_disp,
            &mut self.scale_0d,
            &cm_disp,
        ) {
            self.cmap = if self.scale_0d.auto_cmap { None } else { Some(self.scale_0d.cmap) };
        }

        let title = format!("{} · 0D Reluctance Network · {stamp}", r.case_name);
        let tg = painter.layout_no_wrap(title, FontId::proportional(13.0), tc);
        let trect = Rect::from_min_size(rect.left_top() + Vec2::new(10.0, 8.0), tg.size());
        painter.rect_filled(trect.expand2(Vec2::new(6.0, 3.0)), CornerRadius::same(app_theme::R_SM), pill_bg);
        painter.galley(trect.min, tg, tc);
    }

    fn show_islands_table(&self, ui: &mut egui::Ui, mag: &MagViz, k: usize, h: f32) {
        egui::ScrollArea::both().id_salt("mag_islands_fallback").max_height(h).show(ui, |ui| {
            for (ii, isl) in mag.islands.iter().enumerate() {
                let Some(fr) = isl.frames.get(k).or_else(|| isl.frames.last()) else { continue };
                ui.group(|ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new(&isl.name).strong());
                        ui.label(format!("W_m = {}", viewkit::fmt_unit(fr.stored_energy_j, "J")));
                        ui.label(format!("B_peak = {}", viewkit::fmt_unit(fr.peak_b_t, "T")));
                    });
                    if !fr.branches.is_empty() {
                        egui::Grid::new(("mag_isl_fb_tbl", ii)).striped(true).num_columns(7).show(ui, |ui| {
                            for hdr in ["Branch", "Kind", "Flux Φ", "|B| [T]", "|H| [A/m]", "Force [N]", "Energy [J]"] {
                                ui.label(RichText::new(hdr).strong());
                            }
                            ui.end_row();
                            for br in &fr.branches {
                                ui.label(&br.comp);
                                ui.label(&br.kind);
                                let flux_txt = if br.flux_im_wb.abs() > 1e-18 {
                                    viewkit::phasor_text([br.flux_wb as f32, br.flux_im_wb as f32], "Wb")
                                } else {
                                    viewkit::fmt_unit(br.flux_wb, "Wb")
                                };
                                ui.label(flux_txt);
                                ui.label(fmt2(br.b_t));
                                ui.label(fmt2(br.h_am));
                                ui.label(fmt2(br.force_n));
                                ui.label(fmt2(br.energy_j));
                                ui.end_row();
                            }
                        });
                    }
                });
            }
        });
    }

    // =============================================================================================
    // Canvas 2D: Circuit-Native Magnetic Devices View
    // =============================================================================================

    fn show_devices_canvas(&mut self, ui: &mut egui::Ui, mag: &MagViz, k: usize, canvas_h: f32, stamp: &str) {
        if mag.devices.is_empty() {
            return;
        }
        self.device_idx = self.device_idx.min(mag.devices.len() - 1);
        let dark = ui.visuals().dark_mode;
        let total_w = ui.available_width();
        let left_w = (total_w * 0.58).min((total_w - 180.0).max(160.0)).max(160.0);
        let right_w = (total_w - left_w - 8.0).max(140.0);

        ui.horizontal_top(|ui| {
            // Left: Animated cross-section schematic of selected device with hover readout
            let ctx = ui.ctx().clone();
            let dev = &mag.devices[self.device_idx];
            let fr = dev.frames.get(k).or_else(|| dev.frames.last()).cloned().unwrap_or_default();
            let (resp, painter) = ui.allocate_painter(Vec2::new(left_w, canvas_h), Sense::hover());
            paint_device_schematic(&ctx, &painter, resp.rect, dev, &fr, stamp, dark);
            if let Some(hp) = resp.hover_pos() && resp.rect.contains(hp) {
                let txt = format_device_tip(&ctx, dev, &fr);
                tip(&painter, resp.rect, hp, &txt, dark);
            }

            // Right: All magnetic devices summary table (click row to select)
            ui.allocate_ui_with_layout(Vec2::new(right_w, canvas_h), egui::Layout::top_down(egui::Align::LEFT), |ui| {
                ui.label(RichText::new("Magnetic Devices Summary").strong());
                ui.add_space(4.0);
                egui::ScrollArea::both().id_salt("mag_dev_summary_scroll").max_height((canvas_h - 26.0).max(100.0)).show(ui, |ui| {
                    egui::Grid::new("mag_dev_summary_grid").striped(true).spacing([8.0, 3.0]).show(ui, |ui| {
                        for hdr in ["Device", "Kind", "I [A]", "ψ [Wb]", "|B| [T]", "L [H]", "F / T", "W_m [J]"] {
                            ui.label(RichText::new(hdr).strong().small());
                        }
                        ui.end_row();
                        let mut picked = None;
                        for (di, d) in mag.devices.iter().enumerate() {
                            let f = d.frames.get(k).or_else(|| d.frames.last());
                            if ui.selectable_label(self.device_idx == di, &d.comp).clicked() {
                                picked = Some(di);
                            }
                            ui.label(RichText::new(d.kind.trim_start_matches("el_")).small().weak());
                            if let Some(f) = f {
                                ui.label(fmt2(f.current_a));
                                ui.label(fmt2(f.flux_wb));
                                ui.label(fmt2(f.b_t));
                                ui.label(fmt2(f.inductance_h));
                                let ft = if f.torque_nm.abs() > 1e-12 {
                                    viewkit::fmt_unit(f.torque_nm, "N·m")
                                } else if f.force_n.abs() > 1e-12 {
                                    viewkit::fmt_unit(f.force_n, "N")
                                } else {
                                    "–".into()
                                };
                                ui.label(ft);
                                ui.label(fmt2(f.energy_j));
                            } else {
                                for _ in 0..6 {
                                    ui.label("–");
                                }
                            }
                            ui.end_row();
                        }
                        if let Some(di) = picked {
                            self.device_idx = di;
                            self.selected_comp = Some(mag.devices[di].comp.clone());
                        }
                    });
                });
            });
        });
    }

    fn handle_world_cam(
        pan: &mut Vec2,
        zoom: &mut f32,
        fitted: &mut bool,
        ui: &egui::Ui,
        resp: &egui::Response,
        lo: [f32; 2],
        hi: [f32; 2],
        margin_r: f32,
    ) {
        let rect = resp.rect;
        if !*fitted {
            let sx = (hi[0] - lo[0]).max(1e-4);
            let sy = (hi[1] - lo[1]).max(1e-4);
            let free_w = (rect.width() - margin_r - 24.0).max(80.0);
            let free_h = (rect.height() - 36.0).max(80.0);
            *zoom = (free_w / sx).min(free_h / sy).clamp(1.0, 1e6) * 0.92;
            let cx = 0.5 * (lo[0] + hi[0]);
            let cy = 0.5 * (lo[1] + hi[1]);
            *pan = Vec2::new(free_w * 0.5 + 12.0 - cx * *zoom, rect.height() * 0.5 + cy * *zoom);
            *fitted = true;
        }
        if resp.dragged() {
            *pan += resp.drag_delta();
        }
        if resp.hovered() {
            let (scroll, zd) = ui.input(|i| (i.smooth_scroll_delta, i.zoom_delta()));
            let z = if zd != 1.0 { zd } else { (scroll.y * 0.003).exp() };
            if z != 1.0 && let Some(p) = resp.hover_pos() {
                let wx = (p.x - rect.left() - pan.x) / *zoom;
                let wy = -(p.y - rect.top() - pan.y) / *zoom;
                *zoom = (*zoom * z).clamp(0.5, 5e6);
                *pan = Vec2::new(p.x - rect.left() - wx * *zoom, p.y - rect.top() + wy * *zoom);
            }
        }
        if resp.double_clicked() {
            *fitted = false;
        }
    }

    // =============================================================================================
    // Sub-Panel 4A: Traces (All Study Types)
    // =============================================================================================

    fn show_traces(&self, ui: &mut egui::Ui, r: &CaseResult, mag: &MagViz, cur_t: f64, cur_freq: Option<f64>, h: f32) {
        let dark = ui.visuals().dark_mode;
        let comp_groups = mag_comp_groups(r);
        let items = self.qs.items();

        let lookup_qty = |ci: usize, key: &str| -> Option<(&str, &Qty)> {
            let (cname, qs) = comp_groups.get(ci)?;
            let q = qs.iter().find(|q| q.key == key)?;
            Some((cname.as_str(), q))
        };

        if r.kind == StudyKind::Frequency && !r.spectra.is_empty() {
            let traces: Vec<Trace> = items
                .iter()
                .enumerate()
                .filter_map(|(n, (ci, key))| {
                    let (cname, q) = lookup_qty(*ci, key)?;
                    let idx: usize = key.strip_prefix("sp:")?.parse().ok()?;
                    let sp = r.spectra.get(idx)?;
                    let pts: Vec<[f64; 2]> = sp.freq.iter().zip(&sp.data).map(|(&f, &y)| [f, y]).collect();
                    Some(Trace {
                        label: format!("{cname}: {}", q.name),
                        unit: q.unit.clone(),
                        pts,
                        color: viewkit::pal_for(n, dark),
                    })
                })
                .collect();
            viewkit::trace_plots(ui, "mag_freq_trace", &traces, ("frequency", "Hz"), cur_freq, h);
            return;
        }

        if let Some((sname, sunit)) = sweep_axis(r) {
            let traces: Vec<Trace> = items
                .iter()
                .enumerate()
                .filter_map(|(n, (ci, key))| {
                    let (cname, q) = lookup_qty(*ci, key)?;
                    let pts = if let Some(s) = key.strip_prefix("cv:") {
                        let idx: usize = s.parse().ok()?;
                        let cv = r.curves.get(idx)?;
                        cv.x.iter().zip(&cv.y).map(|(&x, &y)| [x, y]).collect()
                    } else if let Some(s) = key.strip_prefix("ch:") {
                        let idx: usize = s.parse().ok()?;
                        r.time.iter().zip(r.data.get(idx)?).map(|(&x, &y)| [x, y]).collect()
                    } else if let Some(rest) = key.strip_prefix("dev:") {
                        let (di_s, tag) = rest.split_once(':')?;
                        let di: usize = di_s.parse().ok()?;
                        let dev = mag.devices.get(di)?;
                        eval_dev_series(dev, tag)
                    } else {
                        return None;
                    };
                    Some(Trace {
                        label: format!("{cname}: {}", q.name),
                        unit: q.unit.clone(),
                        pts,
                        color: viewkit::pal_for(n, dark),
                    })
                })
                .collect();
            viewkit::trace_plots(ui, "mag_dc_trace", &traces, (&sname, &sunit), Some(cur_t), h);
            return;
        }

        let is_single_state = r.kind == StudyKind::Static || (r.kind == StudyKind::Modal && r.time.len() <= 2);
        if is_single_state {
            let rows: Vec<StatRow> = items
                .iter()
                .enumerate()
                .filter_map(|(n, (ci, key))| {
                    let (cname, q) = lookup_qty(*ci, key)?;
                    let vals = if let Some(s) = key.strip_prefix("ch:") {
                        let idx: usize = s.parse().ok()?;
                        r.data.get(idx)?.clone()
                    } else if let Some(rest) = key.strip_prefix("dev:") {
                        let (di_s, tag) = rest.split_once(':')?;
                        let di: usize = di_s.parse().ok()?;
                        let dev = mag.devices.get(di)?;
                        eval_dev_series(dev, tag).into_iter().map(|p| p[1]).collect()
                    } else {
                        return None;
                    };
                    Some(StatRow {
                        label: format!("{cname}: {}", q.name),
                        unit: q.unit.clone(),
                        vals,
                        color: viewkit::pal_for(n, dark),
                    })
                })
                .collect();
            let n_cols = rows.iter().map(|row| row.vals.len()).max().unwrap_or(1);
            let cols: Vec<&str> = if n_cols == 2 { vec!["initial", "equilibrium"] } else { vec!["value"] };
            viewkit::static_panel(ui, "mag_static", &cols, &rows, h);
            return;
        }

        let traces: Vec<Trace> = items
            .iter()
            .enumerate()
            .filter_map(|(n, (ci, key))| {
                let (cname, q) = lookup_qty(*ci, key)?;
                let pts = if let Some(s) = key.strip_prefix("ch:") {
                    let idx: usize = s.parse().ok()?;
                    r.time.iter().zip(r.data.get(idx)?).map(|(&t, &y)| [t, y]).collect()
                } else if let Some(rest) = key.strip_prefix("dev:") {
                    let (di_s, tag) = rest.split_once(':')?;
                    let di: usize = di_s.parse().ok()?;
                    let dev = mag.devices.get(di)?;
                    eval_dev_series(dev, tag)
                } else {
                    return None;
                };
                Some(Trace {
                    label: format!("{cname}: {}", q.name),
                    unit: q.unit.clone(),
                    pts,
                    color: viewkit::pal_for(n, dark),
                })
            })
            .collect();
        viewkit::trace_plots(ui, "mag_trace", &traces, ("time", "s"), Some(cur_t), h);
    }

    // =============================================================================================
    // Sub-Panel 4B: Dedicated Magnetic Quantities Breakdown
    // =============================================================================================

    fn show_quantities(&self, ui: &mut egui::Ui, r: &CaseResult, mag: &MagViz, k: usize, h: f32) {
        egui::ScrollArea::both().id_salt("mag_quantities_scroll").max_height(h).show(ui, |ui| {
            self.show_quantities_contents(ui, r, mag, k, "tab");
        });
    }

    fn show_quantities_contents(&self, ui: &mut egui::Ui, r: &CaseResult, mag: &MagViz, k: usize, salt: &str) {
        let summary = self.summary_cache.as_ref().and_then(|c| c.summary.as_ref());
        let dark = ui.visuals().dark_mode;

            // 1. Energy & Loss Horizontal Bar Breakdown (natural height, stacks below 420 px)
            let mut tot_e = summary.map_or(0.0, |s| s.total_stored_energy_j);
            let tot_co = summary.map_or(0.0, |s| s.total_coenergy_j);
            let mut p_core = summary.map_or(0.0, |s| s.total_core_loss_w);
            let p_eddy = summary.map_or(0.0, |s| s.total_eddy_loss_w);
            let mut p_cu = summary.map_or(0.0, |s| s.total_copper_loss_w);
            if summary.is_none_or(|s| s.domains.is_empty()) {
                for d in &mag.devices {
                    if let Some(fr) = d.frames.get(k).or_else(|| d.frames.last()) {
                        tot_e += fr.energy_j.max(0.0);
                        p_core += fr.core_loss_w.max(0.0);
                        p_cu += fr.copper_loss_w.max(0.0);
                    }
                }
            }
            let tot_loss = p_core + p_eddy + p_cu;
            if tot_e > 0.0 || tot_loss > 0.0 {
                let avail_w = ui.available_width();
                let side_by_side = tot_e > 0.0 && tot_loss > 0.0 && avail_w >= 420.0;
                let col_w = if side_by_side { (avail_w * 0.5 - 8.0).max(180.0) } else { avail_w.max(180.0) };
                let paint_energy = |ui: &mut egui::Ui| {
                    ui.vertical(|ui| {
                        ui.set_max_width(col_w);
                        ui.label(RichText::new("Magnetic Energy Balance").strong().small());
                        let mut segs: Vec<(String, f64, Color32, Color32)> = Vec::new();
                        if let Some(s) = summary {
                            for (di, dom) in s.domains.iter().enumerate() {
                                if dom.stored_energy_j > 0.0 {
                                    segs.push((dom.comp.clone(), dom.stored_energy_j, viewkit::pal_for(di, dark), viewkit::pal_text(di, dark)));
                                }
                            }
                        }
                        if segs.is_empty() {
                            for (di, d) in mag.devices.iter().enumerate() {
                                if let Some(fr) = d.frames.get(k).or_else(|| d.frames.last())
                                    && fr.energy_j > 0.0
                                {
                                    segs.push((d.comp.clone(), fr.energy_j, viewkit::pal_for(di, dark), viewkit::pal_text(di, dark)));
                                }
                            }
                        }
                        paint_stacked_bar(ui, &segs, "J", dark);
                        if (tot_co - tot_e).abs() > 1e-9 * tot_e.max(1e-12) {
                            ui.label(
                                RichText::new(format!(
                                    "Stored W_m = {} · Co-energy W'_m = {}",
                                    viewkit::fmt_unit(tot_e, "J"),
                                    viewkit::fmt_unit(tot_co, "J")
                                ))
                                .small()
                                .weak(),
                            );
                        }
                    });
                };
                let paint_loss = |ui: &mut egui::Ui| {
                    ui.vertical(|ui| {
                        ui.set_max_width(col_w);
                        ui.label(RichText::new(format!("Loss Breakdown ({})", viewkit::fmt_unit(tot_loss, "W"))).strong().small());
                        let mut segs = Vec::new();
                        if p_core > 0.0 {
                            let c = app_theme::warn(dark);
                            segs.push(("Core".into(), p_core, c, c));
                        }
                        if p_eddy > 0.0 {
                            let c = app_theme::error(dark);
                            segs.push(("Eddy".into(), p_eddy, c, c));
                        }
                        if p_cu > 0.0 {
                            let c = app_theme::info(dark);
                            segs.push(("Copper".into(), p_cu, c, c));
                        }
                        paint_stacked_bar(ui, &segs, "W", dark);
                    });
                };
                if side_by_side {
                    ui.horizontal_top(|ui| {
                        paint_energy(ui);
                        paint_loss(ui);
                    });
                } else {
                    if tot_e > 0.0 {
                        paint_energy(ui);
                    }
                    if tot_loss > 0.0 {
                        paint_loss(ui);
                    }
                }
                ui.add_space(4.0);
            }

            // 2. Windings
            if let Some(s) = summary && !s.windings.is_empty() {
                ui.label(RichText::new("Windings").strong());
                egui::Grid::new(("mag_qty_windings", salt)).striped(true).spacing([10.0, 2.0]).show(ui, |ui| {
                    for hdr in ["Winding", "I [A]", "V [V]", "Ψ [Wb]", "L [H]", "Back-EMF [V]", "P_cu [W]", "P_eddy [W]"] {
                        ui.label(RichText::new(hdr).strong().small());
                    }
                    ui.end_row();
                    for w in &s.windings {
                        ui.label(&w.comp);
                        ui.label(fmt2(w.current_a));
                        ui.label(fmt2(w.voltage_v));
                        ui.label(fmt2(w.flux_linkage_wb));
                        ui.label(fmt2(w.inductance_h));
                        ui.label(fmt2(w.back_emf_v));
                        ui.label(fmt2(w.copper_loss_w));
                        ui.label(fmt2(w.eddy_loss_w));
                        ui.end_row();
                    }
                });
                ui.add_space(6.0);
            }

            // 3. Per-Region FE Stats & 0D Branches
            if let Some(s) = summary && !s.domains.is_empty() {
                let has_regions = s.domains.iter().any(|d| !d.regions.is_empty());
                if has_regions {
                    ui.label(RichText::new("FE Region Field Statistics").strong());
                    egui::Grid::new(("mag_qty_regions", salt)).striped(true).spacing([10.0, 2.0]).show(ui, |ui| {
                        for hdr in ["Domain / Region", "Elems", "Mean |B| [T]", "Peak |B| [T]", "Mean |H| [A/m]", "Peak |J| [A/m²]", "Energy [J]", "Loss [W]"] {
                            ui.label(RichText::new(hdr).strong().small());
                        }
                        ui.end_row();
                        for dom in &s.domains {
                            for reg in &dom.regions {
                                ui.label(format!("{} · {}", dom.comp, reg.region));
                                ui.label(reg.elem_count.to_string());
                                ui.label(fmt2(reg.mean_b_t));
                                ui.label(fmt2(reg.peak_b_t));
                                ui.label(reg.mean_h_am.map(fmt2).unwrap_or_else(|| "–".into()));
                                ui.label(reg.peak_j_am2.map(fmt2).unwrap_or_else(|| "–".into()));
                                ui.label(reg.stored_energy_j.map(fmt2).unwrap_or_else(|| "–".into()));
                                ui.label(reg.loss_w.map(fmt2).unwrap_or_else(|| "–".into()));
                                ui.end_row();
                            }
                        }
                    });
                    ui.add_space(6.0);
                }

                let has_branches = s.domains.iter().any(|d| !d.branches.is_empty());
                if has_branches {
                    ui.label(RichText::new("0D Reluctance Network Branches").strong());
                    egui::Grid::new(("mag_qty_branches", salt)).striped(true).spacing([10.0, 2.0]).show(ui, |ui| {
                        for hdr in ["Branch", "Kind", "Flux Φ", "|B| [T]", "|H| [A/m]", "Force [N]", "Energy [J]"] {
                            ui.label(RichText::new(hdr).strong().small());
                        }
                        ui.end_row();
                        for dom in &s.domains {
                            for br in &dom.branches {
                                ui.label(&br.comp);
                                ui.label(&br.kind);
                                let flux_txt = if br.flux_im_wb.abs() > 1e-18 {
                                    viewkit::phasor_text([br.flux_wb as f32, br.flux_im_wb as f32], "Wb")
                                } else {
                                    viewkit::fmt_unit(br.flux_wb, "Wb")
                                };
                                ui.label(flux_txt);
                                ui.label(fmt2(br.b_t));
                                ui.label(fmt2(br.h_am));
                                ui.label(fmt2(br.force_n));
                                ui.label(fmt2(br.energy_j));
                                ui.end_row();
                            }
                        }
                    });
                    ui.add_space(6.0);
                }

                // Inductance matrix entries if present
                let ind_rows: Vec<_> = s
                    .domains
                    .iter()
                    .flat_map(|d| d.inductances_h.iter().map(move |(k, v)| (d.comp.as_str(), k.as_str(), *v)))
                    .collect();
                if !ind_rows.is_empty() {
                    ui.label(RichText::new("Inductance Matrix").strong());
                    egui::Grid::new(("mag_qty_ind", salt)).striped(true).spacing([10.0, 2.0]).show(ui, |ui| {
                        for hdr in ["Domain", "Entry", "Value"] {
                            ui.label(RichText::new(hdr).strong().small());
                        }
                        ui.end_row();
                        for (dc, kname, val) in ind_rows {
                            ui.label(dc);
                            ui.label(kname);
                            ui.label(viewkit::fmt_unit(val, "H"));
                            ui.end_row();
                        }
                    });
                    ui.add_space(6.0);
                }
            }

            // 4. Electromagnetic Forces & Torques
            let has_motions = summary.is_some_and(|s| !s.motions.is_empty());
            if has_motions && let Some(s) = summary {
                ui.label(RichText::new("Electromagnetic Forces & Torques").strong());
                egui::Grid::new(("mag_qty_motions", salt)).striped(true).spacing([10.0, 2.0]).show(ui, |ui| {
                    for hdr in ["Component", "F (x, y, z) [N]", "|F| [N]", "T (x, y, z) [N·m]", "|T| [N·m]", "Disp", "Vel"] {
                        ui.label(RichText::new(hdr).strong().small());
                    }
                    ui.end_row();
                    for m in &s.motions {
                        ui.label(&m.comp);
                        ui.label(format!("({}, {}, {})", fmt2(m.force_n[0]), fmt2(m.force_n[1]), fmt2(m.force_n[2])));
                        ui.label(fmt2(m.force_mag_n));
                        ui.label(format!("({}, {}, {})", fmt2(m.torque_nm[0]), fmt2(m.torque_nm[1]), fmt2(m.torque_nm[2])));
                        ui.label(fmt2(m.torque_mag_nm));
                        ui.label(m.displacement.map(fmt2).unwrap_or_else(|| "–".into()));
                        ui.label(m.velocity.map(fmt2).unwrap_or_else(|| "–".into()));
                        ui.end_row();
                    }
                });
                ui.add_space(6.0);
            }

            // 5. Permanent Magnets & Demag Status
            let pm_branches: Vec<&ReluctanceBranchViz> = summary
                .map(|s| {
                    s.domains
                        .iter()
                        .flat_map(|d| d.branches.iter())
                        .filter(|b| b.kind == "mag_pm")
                        .collect()
                })
                .unwrap_or_default();
            let has_fe_mags = summary.is_some_and(|s| !s.magnets.is_empty());
            if has_fe_mags || !pm_branches.is_empty() {
                ui.label(RichText::new("Permanent Magnets & Demagnetization").strong());
                egui::Grid::new(("mag_qty_magnets", salt)).striped(true).spacing([10.0, 2.0]).show(ui, |ui| {
                    for hdr in ["Magnet", "Mean |B| [T]", "Min H_∥ [A/m]", "Demag Margin", "Status"] {
                        ui.label(RichText::new(hdr).strong().small());
                    }
                    ui.end_row();
                    if let Some(s) = summary {
                        for m in &s.magnets {
                            ui.label(&m.comp);
                            ui.label(fmt2(m.mean_b_t));
                            ui.label(fmt2(m.min_h_parallel_am));
                            ui.label(viewkit::fmt_pct(m.demag_margin_pct));
                            paint_demag_status(ui, m.demagnetized, m.demag_margin_pct, dark);
                            ui.end_row();
                        }
                    }
                    for b in pm_branches {
                        ui.label(&b.comp);
                        ui.label(fmt2(b.b_t.abs()));
                        ui.label(fmt2(b.h_am));
                        ui.label(viewkit::fmt_pct(b.demag_margin_pct));
                        paint_demag_status(ui, b.demagnetized, b.demag_margin_pct, dark);
                        ui.end_row();
                    }
                });
                ui.add_space(6.0);
            }

            // 6. Spatial Probes (2D + 3D + channel probes)
            let groups = build_groups(mag);
            let has_2d_probes = groups.iter().any(|g| g.members.first().is_some_and(|d| !d.probes.is_empty()));
            let has_3d_probes = r.mag_3d.as_ref().is_some_and(|m3| m3.domains.iter().any(|d| !d.probes.is_empty()));
            let has_ch_probes = summary.is_some_and(|s| !s.probes.is_empty());
            if has_2d_probes || has_3d_probes || has_ch_probes {
                ui.label(RichText::new("Spatial Field Probes").strong());
                egui::Grid::new(("mag_qty_probes", salt)).striped(true).spacing([10.0, 2.0]).show(ui, |ui| {
                    for hdr in ["Probe", "Position [m]", "|B| [T]", "B Components [T]", "|H| [A/m]", "|J| [A/m²]"] {
                        ui.label(RichText::new(hdr).strong().small());
                    }
                    ui.end_row();
                    let mut shown_names: BTreeSet<String> = BTreeSet::new();
                    for g in &groups {
                        let frames: Vec<&MagFrame> = g.members.iter().filter_map(|d| d.frames.get(k).or_else(|| d.frames.last())).collect();
                        if frames.len() == g.members.len() && let Some(d0) = g.members.first() {
                            for pr in &d0.probes {
                                shown_names.insert(pr.name.clone());
                                ui.label(&pr.name);
                                ui.label(format!("({}, {})", fmt2(pr.pos[0]), fmt2(pr.pos[1])));
                                if let Some(hit) = sample_at_point(&g.members, &frames, [pr.pos[0] as f32, pr.pos[1] as f32], None) {
                                    let bmag = hit.b_mag_override.unwrap_or_else(|| hit.bx.hypot(hit.by));
                                    ui.label(fmt2(bmag as f64));
                                    ui.label(format!("({}, {})", fmt2(hit.bx as f64), fmt2(hit.by as f64)));
                                    ui.label(fmt2(hit.hx.hypot(hit.hy) as f64));
                                    ui.label(fmt2(hit.jz as f64));
                                } else {
                                    for _ in 0..4 {
                                        ui.label("–");
                                    }
                                }
                                ui.end_row();
                            }
                        }
                    }
                    if let Some(m3d) = &r.mag_3d {
                        for dom in &m3d.domains {
                            let Some(fr) = dom.frames.get(k).or_else(|| dom.frames.last()) else { continue };
                            for pr in &dom.probes {
                                shown_names.insert(pr.name.clone());
                                ui.label(&pr.name);
                                ui.label(format!("({}, {}, {})", fmt2(pr.pos[0]), fmt2(pr.pos[1]), fmt2(pr.pos[2])));
                                if let Some((b3, bm, hm, jm)) = sample_3d_point(dom, fr, pr.pos) {
                                    ui.label(fmt2(bm));
                                    ui.label(format!("({}, {}, {})", fmt2(b3[0]), fmt2(b3[1]), fmt2(b3[2])));
                                    ui.label(if hm > 0.0 { fmt2(hm) } else { "–".into() });
                                    ui.label(if jm > 0.0 { fmt2(jm) } else { "–".into() });
                                } else {
                                    for _ in 0..4 {
                                        ui.label("–");
                                    }
                                }
                                ui.end_row();
                            }
                        }
                    }
                    if let Some(s) = summary {
                        for pr in &s.probes {
                            if shown_names.contains(&pr.comp) {
                                continue;
                            }
                            ui.label(&pr.comp);
                            ui.label("–");
                            ui.label(fmt2(pr.b_mag_t));
                            ui.label(format!("({}, {}, {})", fmt2(pr.b_t[0]), fmt2(pr.b_t[1]), fmt2(pr.b_t[2])));
                            ui.label(fmt2(pr.h_mag_am));
                            ui.label(fmt2(pr.jz_am2));
                            ui.end_row();
                        }
                    }
                });
                ui.add_space(6.0);
            }

            // 7. Circuit-Native Magnetic Devices
            if !mag.devices.is_empty() {
                ui.label(RichText::new("Magnetic Devices").strong());
                egui::Grid::new(("mag_qty_devices", salt)).striped(true).spacing([10.0, 2.0]).show(ui, |ui| {
                    for hdr in ["Device", "Kind", "I [A]", "V [V]", "ψ [Wb]", "|B| [T]", "L [H]", "F [N]", "T [N·m]", "W_m [J]"] {
                        ui.label(RichText::new(hdr).strong().small());
                    }
                    ui.end_row();
                    for d in &mag.devices {
                        let Some(f) = d.frames.get(k).or_else(|| d.frames.last()) else { continue };
                        ui.label(&d.comp);
                        ui.label(d.kind.trim_start_matches("el_"));
                        ui.label(fmt2(f.current_a));
                        ui.label(fmt2(f.voltage_v));
                        ui.label(fmt2(f.flux_wb));
                        ui.label(fmt2(f.b_t));
                        ui.label(fmt2(f.inductance_h));
                        ui.label(fmt2(f.force_n));
                        ui.label(fmt2(f.torque_nm));
                        ui.label(fmt2(f.energy_j));
                        ui.end_row();
                    }
                });
                ui.add_space(6.0);
            }

            // 8. Harmonic Spectra Peaks & Summary Metrics
            if let Some(s) = summary && !s.spectra_peaks.is_empty() {
                ui.label(RichText::new("Harmonic Spectra Peaks").strong());
                egui::Grid::new(("mag_qty_spec_peaks", salt)).striped(true).spacing([10.0, 2.0]).show(ui, |ui| {
                    for hdr in ["Component", "Quantity", "Peak Value", "At Frequency"] {
                        ui.label(RichText::new(hdr).strong().small());
                    }
                    ui.end_row();
                    for sp in &s.spectra_peaks {
                        ui.label(&sp.comp);
                        ui.label(&sp.name);
                        ui.label(viewkit::fmt_unit(sp.peak_value, &sp.unit));
                        ui.label(viewkit::fmt_unit(sp.peak_freq_hz, "Hz"));
                        ui.end_row();
                    }
                });
                ui.add_space(6.0);
            }

            let comps = known_mag_comps(r);
            let mag_metrics: Vec<_> = r
                .metrics
                .iter()
                .filter(|(c, n, _, _)| comps.contains(c) || is_mag_channel(c, n))
                .collect();
            if !mag_metrics.is_empty() {
                ui.label(RichText::new("Summary Metrics").strong());
                egui::Grid::new(("mag_qty_metrics", salt)).striped(true).spacing([10.0, 2.0]).show(ui, |ui| {
                    for hdr in ["Component", "Metric", "Value"] {
                        ui.label(RichText::new(hdr).strong().small());
                    }
                    ui.end_row();
                    for (c, n, v, u) in mag_metrics {
                        ui.label(c);
                        ui.label(n);
                        ui.label(viewkit::fmt_unit(*v, u));
                        ui.end_row();
                    }
                });
            }
    }

    // =============================================================================================
    // Sub-Panel 4C: B-H Hysteresis Loop & ψ(i) / L_diff(i)
    // =============================================================================================

    fn show_bh_psi(&mut self, ui: &mut egui::Ui, r: &CaseResult, mag: &MagViz, k: usize, cur_t: f64, h: f32) {
        let cores = collect_bh_cores(mag);
        let psi_list = collect_psi_i_series(r, mag);
        let has_bh = !cores.is_empty();
        let has_psi = !psi_list.is_empty();
        if !has_bh && !has_psi {
            ui.label(RichText::new("No core B-H or winding ψ(i) data available in this case.").weak());
            return;
        }
        if has_bh && !has_psi {
            self.bh_view_mode = BhViewMode::BhCurve;
        } else if !has_bh && has_psi {
            self.bh_view_mode = BhViewMode::PsiI;
        }

        // Controls header
        ui.horizontal_wrapped(|ui| {
            if has_bh && has_psi {
                ui.selectable_value(&mut self.bh_view_mode, BhViewMode::Both, "B-H & ψ-i");
                ui.selectable_value(&mut self.bh_view_mode, BhViewMode::BhCurve, "B-H Loop");
                ui.selectable_value(&mut self.bh_view_mode, BhViewMode::PsiI, "ψ(i) & L_diff(i)");
                ui.separator();
            }
            if has_bh && self.bh_view_mode != BhViewMode::PsiI && cores.len() > 1 {
                self.core_idx = self.core_idx.min(cores.len() - 1);
                egui::ComboBox::from_id_salt("mag_bh_core_sel")
                    .selected_text(&cores[self.core_idx].comp)
                    .show_ui(ui, |ui| {
                        for (i, c) in cores.iter().enumerate() {
                            ui.selectable_value(&mut self.core_idx, i, &c.comp);
                        }
                    });
            }
            if has_psi && self.bh_view_mode != BhViewMode::BhCurve && psi_list.len() > 1 {
                self.psi_idx = self.psi_idx.min(psi_list.len() - 1);
                egui::ComboBox::from_id_salt("mag_psi_sel")
                    .selected_text(&psi_list[self.psi_idx].comp)
                    .show_ui(ui, |ui| {
                        for (i, s) in psi_list.iter().enumerate() {
                            ui.selectable_value(&mut self.psi_idx, i, &s.comp);
                        }
                    });
            }
        });

        let ph = (h - 32.0).max(120.0);
        let avail_w = ui.available_width();
        let stack = avail_w < 360.0;
        match self.bh_view_mode {
            BhViewMode::BhCurve if has_bh => {
                self.core_idx = self.core_idx.min(cores.len() - 1);
                paint_bh_plot(ui, &cores[self.core_idx], k, cur_t, avail_w, ph);
            }
            BhViewMode::PsiI if has_psi => {
                self.psi_idx = self.psi_idx.min(psi_list.len() - 1);
                let s = &psi_list[self.psi_idx];
                if stack {
                    egui::ScrollArea::vertical().id_salt("mag_psi_stack").max_height(ph).show(ui, |ui| {
                        let w = ui.available_width().max(150.0);
                        paint_psi_i_plot(ui, s, k, cur_t, w, ph.max(140.0));
                        ui.add_space(6.0);
                        paint_l_diff_plot(ui, s, k, cur_t, w, ph.max(140.0));
                    });
                } else {
                    let half_w = (avail_w * 0.5 - 6.0).max(150.0);
                    ui.horizontal_top(|ui| {
                        paint_psi_i_plot(ui, s, k, cur_t, half_w, ph);
                        paint_l_diff_plot(ui, s, k, cur_t, half_w, ph);
                    });
                }
            }
            _ => {
                if stack && has_bh && has_psi {
                    egui::ScrollArea::vertical().id_salt("mag_bh_stack").max_height(ph).show(ui, |ui| {
                        let w = ui.available_width().max(150.0);
                        self.core_idx = self.core_idx.min(cores.len() - 1);
                        paint_bh_plot(ui, &cores[self.core_idx], k, cur_t, w, ph.max(140.0));
                        ui.add_space(6.0);
                        self.psi_idx = self.psi_idx.min(psi_list.len() - 1);
                        paint_psi_i_plot(ui, &psi_list[self.psi_idx], k, cur_t, w, ph.max(140.0));
                    });
                } else {
                    let half_w = if has_bh && has_psi { (avail_w * 0.5 - 6.0).max(150.0) } else { avail_w.max(150.0) };
                    ui.horizontal_top(|ui| {
                        if has_bh {
                            self.core_idx = self.core_idx.min(cores.len() - 1);
                            paint_bh_plot(ui, &cores[self.core_idx], k, cur_t, half_w, ph);
                        }
                        if has_psi {
                            self.psi_idx = self.psi_idx.min(psi_list.len() - 1);
                            paint_psi_i_plot(ui, &psi_list[self.psi_idx], k, cur_t, half_w, ph);
                        }
                    });
                }
            }
        }
    }

    // =============================================================================================
    // Sub-Panel 4D: Spatial Line Profile Cut & Air-Gap Br/Bθ + FFT (with THD)
    // =============================================================================================

    fn show_profile_airgap(&mut self, ui: &mut egui::Ui, r: &CaseResult, mag: &MagViz, k: usize, h: f32) {
        let groups = build_groups(mag);
        let is_3d = self.mode == CanvasMode::Slice3d && omp::mag::viz::has_mag3d_frames(&r.mag_3d);
        let is_2d_planar = !is_3d && groups.get(self.domain).is_some_and(|g| !g.axisymmetric);

        if is_3d {
            self.show_3d_line_profile(ui, r, h);
            return;
        }
        if !is_2d_planar {
            self.profile_mode = ProfileSubMode::LineCut;
        }

        ui.horizontal_wrapped(|ui| {
            if is_2d_planar {
                ui.selectable_value(&mut self.profile_mode, ProfileSubMode::AirGap, "Air-Gap Br/Bθ & FFT");
                ui.selectable_value(&mut self.profile_mode, ProfileSubMode::LineCut, "Line Profile Cut");
                ui.separator();
            }
            if self.profile_mode == ProfileSubMode::LineCut {
                if !self.cut_on && ui.small_button("Show cut on canvas").clicked() {
                    self.cut_on = true;
                }
                let axi = groups.get(self.domain).is_some_and(|g| g.axisymmetric);
                ui.selectable_value(&mut self.cut_orient, CutOrientation::Horizontal, if axi { "Radial (r)" } else { "Horizontal" });
                ui.selectable_value(&mut self.cut_orient, CutOrientation::Vertical, if axi { "Axial (z)" } else { "Vertical" });
                if !axi {
                    ui.selectable_value(&mut self.cut_orient, CutOrientation::Radial, "Radial");
                }
                ui.selectable_value(&mut self.cut_orient, CutOrientation::Custom, "Custom");
                if self.cut_orient != CutOrientation::Custom {
                    ui.add(egui::Slider::new(&mut self.cut_frac, 0.02..=0.98).max_decimals(2).show_value(false));
                }
                ui.separator();
                ui.selectable_value(&mut self.profile_qty, ProfileQty::BComp, "B components");
                ui.selectable_value(&mut self.profile_qty, ProfileQty::BMag, "|B|");
                ui.selectable_value(&mut self.profile_qty, ProfileQty::HMag, "|H|");
                ui.selectable_value(&mut self.profile_qty, ProfileQty::JMag, "|J|");
            }
        });

        let ph = (h - 32.0).max(120.0);
        match self.profile_mode {
            ProfileSubMode::AirGap if is_2d_planar => self.show_air_gap_plot(ui, &groups, k, ph),
            _ => self.show_2d_line_profile(ui, &groups, k, ph),
        }
    }

    fn show_2d_line_profile(&self, ui: &mut egui::Ui, groups: &[DomainGroup<'_>], k: usize, h: f32) {
        let Some(g) = groups.get(self.domain) else { return };
        let frames: Vec<&MagFrame> = g.members.iter().filter_map(|d| d.frames.get(k).or_else(|| d.frames.last())).collect();
        if frames.len() != g.members.len() {
            return;
        }
        let (wlo, whi) = self.geom_cache.as_ref().map(|gc| (gc.lo, gc.hi)).unwrap_or(([-0.05, -0.05], [0.05, 0.05]));
        let (ca, cb) = self.active_cut_endpoints(wlo, whi, g.axisymmetric);
        let total_len = ((cb[0] - ca[0]) as f64).hypot((cb[1] - ca[1]) as f64);
        if total_len < 1e-12 {
            ui.label(RichText::new("Zero-length cut line.").weak());
            return;
        }

        let n = 160usize;
        let mut s_bmag = Vec::with_capacity(n);
        let mut s_bx = Vec::with_capacity(n);
        let mut s_by = Vec::with_capacity(n);
        let mut s_hmag = Vec::with_capacity(n);
        let mut s_jmag = Vec::with_capacity(n);

        // Use actual coordinate on X-axis when aligned with horizontal/vertical cut
        let (x_lbl, coord_mode) = match self.cut_orient {
            CutOrientation::Horizontal => (if g.axisymmetric { "r" } else { "x" }, 1u8),
            CutOrientation::Vertical => (if g.axisymmetric { "z" } else { "y" }, 2u8),
            CutOrientation::Radial if g.axisymmetric => ("r", 1u8),
            _ => ("distance s", 0u8),
        };

        for i in 0..n {
            let f = i as f32 / (n - 1) as f32;
            let wp = [ca[0] + f * (cb[0] - ca[0]), ca[1] + f * (cb[1] - ca[1])];
            let xval = match coord_mode {
                1 => wp[0] as f64,
                2 => wp[1] as f64,
                _ => f as f64 * total_len,
            };
            if let Some(hit) = sample_at_point(&g.members, &frames, wp, None) {
                let bm = hit.b_mag_override.unwrap_or_else(|| hit.bx.hypot(hit.by)) as f64;
                s_bmag.push((xval, bm));
                s_bx.push((xval, hit.bx as f64));
                s_by.push((xval, hit.by as f64));
                s_hmag.push((xval, hit.hx.hypot(hit.hy) as f64));
                s_jmag.push((xval, hit.jz as f64));
            }
        }

        let ctx = ui.ctx().clone();
        let xs = UnitSel::get(&ctx, "m");
        let y_native = match self.profile_qty {
            ProfileQty::BComp | ProfileQty::BMag => "T",
            ProfileQty::HMag => "A/m",
            ProfileQty::JMag => "A/m²",
        };
        let ys = UnitSel::get(&ctx, y_native);

        let dark = ui.visuals().dark_mode;
        let resp = viewkit::with_legend(
            ui,
            viewkit::plot(("mag_2d_profile", &xs.shown, &ys.shown, self.profile_qty as u8)).height(h),
        )
        .show(ui, |pu| {
            let mut hv = Hover::begin(pu, None);
            match self.profile_qty {
                ProfileQty::BComp => {
                    let (la, lb) = if g.axisymmetric { ("B_r", "B_z") } else { ("B_x", "B_y") };
                    hv.line(pu, "|B|", viewkit::pal_for(0, dark), 2.0, LineStyle::Solid, &ys.shown, ys.xy(&xs, s_bmag.iter().copied()));
                    hv.line(pu, la, viewkit::pal_for(1, dark), 1.5, LineStyle::Solid, &ys.shown, ys.xy(&xs, s_bx.iter().copied()));
                    hv.line(pu, lb, viewkit::pal_for(2, dark), 1.5, LineStyle::Solid, &ys.shown, ys.xy(&xs, s_by.iter().copied()));
                }
                ProfileQty::BMag => {
                    hv.line(pu, "|B|", viewkit::pal_for(0, dark), 2.0, LineStyle::Solid, &ys.shown, ys.xy(&xs, s_bmag.iter().copied()));
                }
                ProfileQty::HMag => {
                    hv.line(pu, "|H|", viewkit::pal_for(5, dark), 2.0, LineStyle::Solid, &ys.shown, ys.xy(&xs, s_hmag.iter().copied()));
                }
                ProfileQty::JMag => {
                    hv.line(pu, "|J|", viewkit::pal_for(1, dark), 2.0, LineStyle::Solid, &ys.shown, ys.xy(&xs, s_jmag.iter().copied()));
                }
            }
            hv
        });
        resp.inner.paint(ui, &resp.transform, x_lbl, &xs.shown);
        viewkit::axis_chips(ui, &resp.response, &resp.transform, Some((x_lbl, "m")), Some(("", y_native)));
    }

    fn show_3d_line_profile(&mut self, ui: &mut egui::Ui, _r: &CaseResult, h: f32) {
        let dark = ui.visuals().dark_mode;
        let (ua, va) = slice_plane_axes(self.slice_axis);
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("3D Line Profile:").strong());
            if !self.cut_on && ui.small_button("Show cut on canvas").clicked() {
                self.cut_on = true;
            }
            if ui.selectable_label(!self.cut3d_custom && self.cut3d_horiz, format!("Along {}", axis_name(ua).to_uppercase())).clicked() {
                self.cut3d_custom = false;
                self.cut3d_horiz = true;
            }
            if ui.selectable_label(!self.cut3d_custom && !self.cut3d_horiz, format!("Along {}", axis_name(va).to_uppercase())).clicked() {
                self.cut3d_custom = false;
                self.cut3d_horiz = false;
            }
            if ui.selectable_label(self.cut3d_custom, "Custom").clicked() {
                if !self.cut3d_custom && let Some(sc) = &self.slice3d_cache {
                    let (a, b) = self.active_3d_cut_endpoints(sc.lo_2d, sc.hi_2d);
                    self.cut3d_start = a;
                    self.cut3d_end = b;
                }
                self.cut3d_custom = true;
            }
            if !self.cut3d_custom {
                ui.add(egui::Slider::new(&mut self.cut3d_frac, 0.05..=0.95).max_decimals(2).text("offset"));
            }
            ui.separator();
            ui.selectable_value(&mut self.profile_qty, ProfileQty::BComp, "Bx/By/Bz");
            ui.selectable_value(&mut self.profile_qty, ProfileQty::BMag, "|B|");
            ui.selectable_value(&mut self.profile_qty, ProfileQty::HMag, "|H|");
            ui.selectable_value(&mut self.profile_qty, ProfileQty::JMag, "|J|");
        });

        let Some(sc) = &self.slice3d_cache else {
            ui.label(RichText::new("No 3D slice available for profiling.").weak());
            return;
        };
        let (ca, cb) = self.active_3d_cut_endpoints(sc.lo_2d, sc.hi_2d);
        let total_len = ((cb[0] - ca[0]) as f64).hypot((cb[1] - ca[1]) as f64);
        let x_lbl = if self.cut3d_custom {
            "distance s"
        } else if self.cut3d_horiz {
            axis_name(ua)
        } else {
            axis_name(va)
        };

        let n = 140usize;
        let mut s_bm = Vec::with_capacity(n);
        let mut s_bx = Vec::with_capacity(n);
        let mut s_by = Vec::with_capacity(n);
        let mut s_bz = Vec::with_capacity(n);
        let mut s_hm = Vec::with_capacity(n);
        let mut s_jm = Vec::with_capacity(n);

        for i in 0..n {
            let t = i as f32 / (n - 1) as f32;
            let pt = [ca[0] + t * (cb[0] - ca[0]), ca[1] + t * (cb[1] - ca[1])];
            let xval = if self.cut3d_custom {
                t as f64 * total_len
            } else if self.cut3d_horiz {
                pt[0] as f64
            } else {
                pt[1] as f64
            };
            if let Some((st, _)) = sample_slice3d(sc, pt) {
                s_bm.push((xval, st.b_mag as f64));
                s_bx.push((xval, st.b3[0] as f64));
                s_by.push((xval, st.b3[1] as f64));
                s_bz.push((xval, st.b3[2] as f64));
                s_hm.push((xval, st.h_mag as f64));
                s_jm.push((xval, st.j_mag as f64));
            }
        }

        let ctx = ui.ctx().clone();
        let xs = UnitSel::get(&ctx, "m");
        let y_native = match self.profile_qty {
            ProfileQty::BComp | ProfileQty::BMag => "T",
            ProfileQty::HMag => "A/m",
            ProfileQty::JMag => "A/m²",
        };
        let ys = UnitSel::get(&ctx, y_native);
        let ph = (h - 32.0).max(120.0);

        let resp = viewkit::with_legend(
            ui,
            viewkit::plot(("mag_3d_profile", &xs.shown, &ys.shown, self.profile_qty as u8)).height(ph),
        )
        .show(ui, |pu| {
            let mut hv = Hover::begin(pu, None);
            match self.profile_qty {
                ProfileQty::BComp => {
                    hv.line(pu, "|B|", viewkit::pal_for(0, dark), 2.0, LineStyle::Solid, &ys.shown, ys.xy(&xs, s_bm.iter().copied()));
                    hv.line(pu, "B_x", viewkit::pal_for(1, dark), 1.4, LineStyle::Solid, &ys.shown, ys.xy(&xs, s_bx.iter().copied()));
                    hv.line(pu, "B_y", viewkit::pal_for(2, dark), 1.4, LineStyle::Solid, &ys.shown, ys.xy(&xs, s_by.iter().copied()));
                    hv.line(pu, "B_z", viewkit::pal_for(3, dark), 1.6, LineStyle::Solid, &ys.shown, ys.xy(&xs, s_bz.iter().copied()));
                }
                ProfileQty::BMag => {
                    hv.line(pu, "|B|", viewkit::pal_for(0, dark), 2.0, LineStyle::Solid, &ys.shown, ys.xy(&xs, s_bm.iter().copied()));
                }
                ProfileQty::HMag => {
                    hv.line(pu, "|H|", viewkit::pal_for(5, dark), 2.0, LineStyle::Solid, &ys.shown, ys.xy(&xs, s_hm.iter().copied()));
                }
                ProfileQty::JMag => {
                    hv.line(pu, "|J|", viewkit::pal_for(1, dark), 2.0, LineStyle::Solid, &ys.shown, ys.xy(&xs, s_jm.iter().copied()));
                }
            }
            hv
        });
        resp.inner.paint(ui, &resp.transform, x_lbl, &xs.shown);
        viewkit::axis_chips(ui, &resp.response, &resp.transform, Some((x_lbl, "m")), Some(("", y_native)));
    }

    fn show_air_gap_plot(&mut self, ui: &mut egui::Ui, groups: &[DomainGroup<'_>], k: usize, h: f32) {
        let Some(g) = groups.get(self.domain) else { return };
        let members = &g.members;
        let frames: Vec<&MagFrame> = members
            .iter()
            .filter_map(|d| d.frames.get(k).or_else(|| d.frames.last()))
            .collect();
        if frames.len() != members.len() {
            return;
        }
        let max_r = self
            .geom_cache
            .as_ref()
            .map(|gc| (gc.hi[0].abs().max(gc.lo[0].abs())).hypot(gc.hi[1].abs().max(gc.lo[1].abs())) as f64)
            .unwrap_or(0.2)
            .max(1e-3);

        let n = self.gap_n_pts.max(36);
        let mut br_pts = Vec::with_capacity(n);
        let mut bt_pts = Vec::with_capacity(n);
        let mut br_vals = Vec::with_capacity(n);
        for i in 0..n {
            let th = (i as f64) * TAU / (n as f64);
            let (s, c) = th.sin_cos();
            let wp = [(self.gap_radius * c) as f32, (self.gap_radius * s) as f32];
            let (bx, by) = sample_at_point(members, &frames, wp, None)
                .map(|hit| (hit.bx as f64, hit.by as f64))
                .unwrap_or((0.0, 0.0));
            let br = bx * c + by * s;
            let bt = -bx * s + by * c;
            let deg = th.to_degrees();
            br_pts.push([deg, br]);
            bt_pts.push([deg, bt]);
            br_vals.push(br);
        }

        // Spatial harmonic spectrum of B_r(θ) up to harmonic 24 + THD computation
        let nh = 24usize.min(n / 2);
        let mut amps = Vec::with_capacity(nh + 1);
        for m in 0..=nh {
            let (mut re, mut im) = (0.0, 0.0);
            for (i, &val) in br_vals.iter().enumerate() {
                let ang = (m as f64) * (i as f64) * TAU / (n as f64);
                re += val * ang.cos();
                im -= val * ang.sin();
            }
            let scale = if m == 0 { 1.0 } else { 2.0 } / (n as f64);
            amps.push((re * re + im * im).sqrt() * scale);
        }
        let mut fund_m = 1usize;
        let mut fund_a = 0.0f64;
        for (m, &a) in amps.iter().enumerate().skip(1) {
            if a > fund_a {
                fund_a = a;
                fund_m = m;
            }
        }
        let thd_pct = if fund_a > 1e-12 {
            let harm_sq: f64 = amps
                .iter()
                .enumerate()
                .skip(1)
                .filter(|(m, _)| *m != fund_m)
                .map(|(_, &a)| a * a)
                .sum();
            Some(100.0 * harm_sq.sqrt() / fund_a)
        } else {
            None
        };

        ui.horizontal_wrapped(|ui| {
            ui.label("r_gap [m]");
            super::numfield::bounded_drag(ui, &mut self.gap_radius, (1e-5) as f64, (max_r) as f64, |dv| dv.speed(max_r * 0.005));
            if let Some(gc) = &self.geom_cache && ui.small_button("auto").clicked() {
                self.gap_radius = gc.default_gap_r;
            }
            if let Some(thd) = thd_pct {
                ui.separator();
                ui.label(
                    RichText::new(format!(
                        "Fundamental: order {fund_m} ({}) · Spatial THD = {}",
                        viewkit::fmt_unit(fund_a, "T"),
                        viewkit::fmt_pct(thd)
                    ))
                    .small()
                    .strong(),
                );
            }
        });

        let dark = ui.visuals().dark_mode;
        let ctx = ui.ctx().clone();
        let xs_deg = UnitSel::get(&ctx, "deg");
        let ys_b = UnitSel::get(&ctx, "T");
        let bar_pts: Vec<[f64; 2]> = amps.iter().enumerate().map(|(m, &a)| [m as f64, ys_b.v(a)]).collect();
        let bars: Vec<Bar> = bar_pts.iter().map(|&[x, y]| Bar::new(x, y).width(0.65)).collect();
        let bar_col = viewkit::pal_for(5, dark);

        let ph = (h - 26.0).max(110.0);
        let avail_w = ui.available_width();
        let stack = avail_w < 360.0;
        let paint_wave = |ui: &mut egui::Ui, w: f32, height: f32| {
            let w_resp = viewkit::with_legend(
                ui,
                viewkit::plot(("mag_gap_wave", &xs_deg.shown, &ys_b.shown)).width(w).height(height),
            )
            .show(ui, |pu| {
                let mut hv = Hover::begin(pu, None);
                hv.line(
                    pu,
                    "B_r(θ)",
                    viewkit::pal_for(0, dark),
                    1.8,
                    LineStyle::Solid,
                    &ys_b.shown,
                    ys_b.xy(&xs_deg, br_pts.iter().map(|p| (p[0], p[1]))),
                );
                hv.line(
                    pu,
                    "B_θ(θ)",
                    viewkit::pal_for(1, dark),
                    1.5,
                    LineStyle::Solid,
                    &ys_b.shown,
                    ys_b.xy(&xs_deg, bt_pts.iter().map(|p| (p[0], p[1]))),
                );
                hv
            });
            w_resp.inner.paint(ui, &w_resp.transform, "θ", &xs_deg.shown);
            viewkit::axis_chips(ui, &w_resp.response, &w_resp.transform, Some(("θ", "deg")), Some(("B", "T")));
        };
        let paint_fft = |ui: &mut egui::Ui, w: f32, height: f32| {
            let f_resp = viewkit::with_legend(
                ui,
                viewkit::plot(("mag_gap_fft", &ys_b.shown)).width(w).height(height),
            )
            .show(ui, |pu| {
                let mut hv = Hover::begin(pu, None);
                hv.track(pu, "Spatial FFT |B_r|", bar_col, &ys_b.shown, &bar_pts);
                pu.bar_chart(BarChart::new("Spatial FFT |B_r|", bars.clone()).color(bar_col));
                hv
            });
            f_resp.inner.paint(ui, &f_resp.transform, "order n", "");
            viewkit::axis_chips(ui, &f_resp.response, &f_resp.transform, Some(("harmonic order n", "")), Some(("|B_r,n|", "T")));
        };
        if stack {
            egui::ScrollArea::vertical().id_salt("mag_gap_stack").max_height(ph).show(ui, |ui| {
                let w = ui.available_width().max(150.0);
                paint_wave(ui, w, ph.max(130.0));
                ui.add_space(6.0);
                paint_fft(ui, w, ph.max(130.0));
            });
        } else {
            let half_w = (avail_w * 0.5 - 8.0).max(150.0);
            ui.horizontal_top(|ui| {
                paint_wave(ui, half_w, ph);
                paint_fft(ui, half_w, ph);
            });
        }
    }
}

// =================================================================================================
// Painting Helpers: 3D Coils, 0D Symbols, Device Cross-Sections, B-H / ψ-i Plots, Breakdown Bars
// =================================================================================================

#[allow(clippy::too_many_arguments)]
fn paint_projected_coil3d(
    painter: &egui::Painter,
    bounds: Rect,
    coil: &MagCoil3dViz,
    na: usize,
    ua: usize,
    va: usize,
    plane_val: f32,
    axis_span: f32,
    zoom: f32,
    to_screen: &dyn Fn([f32; 2]) -> Pos2,
    dark: bool,
    pill_bg: Color32,
    tc: Color32,
    placed_labels: &mut Vec<Rect>,
) {
    let ax_n = (coil.axis[0] * coil.axis[0] + coil.axis[1] * coil.axis[1] + coil.axis[2] * coil.axis[2]).sqrt().max(1e-12);
    let ax = [coil.axis[0] / ax_n, coil.axis[1] / ax_n, coil.axis[2] / ax_n];
    let r_in = coil.radius.max(1e-4) as f32;
    let r_out = coil.r_outer.max(coil.radius * 1.12).max(r_in as f64 + 1e-4) as f32;
    let half_l = (0.5 * coil.length.max(coil.radius * 0.25)) as f32;
    let cu_stroke = app_theme::warn(dark);
    let cu_fill = cu_stroke.gamma_multiply(if dark { 0.48 } else { 0.35 });

    let cu = coil.center[ua] as f32;
    let cv = coil.center[va] as f32;
    let cn = coil.center[na] as f32;

    if ax[na].abs() > 0.72 {
        // Cut plane is roughly perpendicular to coil axis -> concentric rings
        let dist = (plane_val - cn).abs();
        let near = dist <= half_l + 0.15 * axis_span;
        let alpha = if near { 1.0 } else { 0.4 };
        let sp = to_screen([cu, cv]);
        painter.circle_stroke(sp, r_in * zoom, Stroke::new(1.8, cu_stroke.gamma_multiply(alpha)));
        painter.circle_stroke(sp, r_out * zoom, Stroke::new(1.8, cu_stroke.gamma_multiply(alpha)));
        let lcol = cu_stroke.gamma_multiply(alpha);
        let g = painter.layout_no_wrap(coil.name.clone(), FontId::proportional(app_theme::FONT_MIN), lcol);
        let desired = Rect::from_min_size(Pos2::new(sp.x + r_out * zoom + 4.0, sp.y - 0.5 * g.size().y), g.size());
        let lr = place_label_rect(desired, bounds, placed_labels);
        painter.rect_filled(lr.expand2(Vec2::new(3.0, 1.5)), CornerRadius::same(app_theme::R_SM), pill_bg);
        painter.galley(lr.min, g, lcol);
    } else {
        // Cut plane cuts across coil sides -> two copper cross-section blocks with ⊗ / ⊙
        let dist = (plane_val - cn).abs();
        if dist > r_out + 0.2 * axis_span {
            return;
        }
        let au = ax[ua] as f32;
        let av = ax[va] as f32;
        let alen = au.hypot(av).max(1e-6);
        let dir = [au / alen, av / alen];
        let perp = [-dir[1], dir[0]];
        for (side, sym) in [(-1.0f32, "⊗"), (1.0f32, "⊙")] {
            let corners = [
                [cu + perp[0] * side * r_in - dir[0] * half_l, cv + perp[1] * side * r_in - dir[1] * half_l],
                [cu + perp[0] * side * r_out - dir[0] * half_l, cv + perp[1] * side * r_out - dir[1] * half_l],
                [cu + perp[0] * side * r_out + dir[0] * half_l, cv + perp[1] * side * r_out + dir[1] * half_l],
                [cu + perp[0] * side * r_in + dir[0] * half_l, cv + perp[1] * side * r_in + dir[1] * half_l],
            ];
            let spts: Vec<Pos2> = corners.iter().map(|&p| to_screen(p)).collect();
            painter.add(Shape::convex_polygon(spts.clone(), cu_fill, Stroke::new(1.3, cu_stroke)));
            let mid = to_screen([cu + perp[0] * side * 0.5 * (r_in + r_out), cv + perp[1] * side * 0.5 * (r_in + r_out)]);
            painter.text(mid, Align2::CENTER_CENTER, sym, FontId::proportional(app_theme::FONT_MIN), tc);
        }
        let lbl_p = to_screen([cu + perp[0] * r_out, cv + perp[1] * r_out + dir[1] * half_l]);
        let g = painter.layout_no_wrap(coil.name.clone(), FontId::proportional(app_theme::FONT_MIN), cu_stroke);
        let desired = Rect::from_min_size(lbl_p + Vec2::new(4.0, -g.size().y), g.size());
        let lr = place_label_rect(desired, bounds, placed_labels);
        painter.rect_filled(lr.expand2(Vec2::new(3.0, 1.5)), CornerRadius::same(app_theme::R_SM), pill_bg);
        painter.galley(lr.min, g, cu_stroke);
    }
}

fn format_branch_tip(ctx: &egui::Context, b: &ReluctanceBranchViz) -> String {
    let u_wb = UnitSel::get(ctx, "Wb");
    let u_b = UnitSel::get(ctx, "T");
    let u_h = UnitSel::get(ctx, "A/m");
    let u_e = UnitSel::get(ctx, "J");
    let u_f = UnitSel::get(ctx, "N");
    let flux_txt = if b.flux_im_wb.abs() > 1e-18 {
        viewkit::phasor_text([u_wb.v(b.flux_wb) as f32, u_wb.v(b.flux_im_wb) as f32], &u_wb.shown)
    } else {
        viewkit::fmt_unit(u_wb.v(b.flux_wb), &u_wb.shown)
    };
    let mut s = format!(
        "{} ({})\nΦ = {flux_txt}\nB = {} · H = {}\nW_m = {}",
        b.comp,
        b.kind,
        viewkit::fmt_unit(u_b.v(b.b_t), &u_b.shown),
        viewkit::fmt_unit(u_h.v(b.h_am), &u_h.shown),
        viewkit::fmt_unit(u_e.v(b.energy_j), &u_e.shown),
    );
    if b.force_n.abs() > 1e-9 {
        s.push_str(&format!("\nForce = {}", viewkit::fmt_unit(u_f.v(b.force_n), &u_f.shown)));
    }
    if b.kind == "mag_pm" || b.demagnetized {
        s.push_str(&format!(
            "\nDemag margin = {}{}",
            viewkit::fmt_pct(b.demag_margin_pct),
            if b.demagnetized { "  [DEMAGNETIZED]" } else { "" }
        ));
    }
    s
}

fn format_device_tip(ctx: &egui::Context, dev: &MagDeviceViz, fr: &MagDeviceFrame) -> String {
    let u_i = UnitSel::get(ctx, "A");
    let u_v = UnitSel::get(ctx, "V");
    let u_wb = UnitSel::get(ctx, "Wb");
    let u_b = UnitSel::get(ctx, "T");
    let u_h = UnitSel::get(ctx, "A/m");
    let u_l = UnitSel::get(ctx, "H");
    let u_f = UnitSel::get(ctx, "N");
    let u_t = UnitSel::get(ctx, "N·m");
    let u_e = UnitSel::get(ctx, "J");
    let u_w = UnitSel::get(ctx, "W");
    let mut s = format!(
        "{} ({})\nI = {} · V = {}\nψ = {} · |B| = {}\nH = {} · L = {}\nW_m = {}",
        dev.comp,
        dev.kind.trim_start_matches("el_"),
        viewkit::fmt_unit(u_i.v(fr.current_a), &u_i.shown),
        viewkit::fmt_unit(u_v.v(fr.voltage_v), &u_v.shown),
        viewkit::fmt_unit(u_wb.v(fr.flux_wb), &u_wb.shown),
        viewkit::fmt_unit(u_b.v(fr.b_t.abs()), &u_b.shown),
        viewkit::fmt_unit(u_h.v(fr.h_am), &u_h.shown),
        viewkit::fmt_unit(u_l.v(fr.inductance_h), &u_l.shown),
        viewkit::fmt_unit(u_e.v(fr.energy_j), &u_e.shown),
    );
    if fr.force_n.abs() > 1e-9 {
        s.push_str(&format!("\nForce = {}", viewkit::fmt_unit(u_f.v(fr.force_n), &u_f.shown)));
    }
    if fr.torque_nm.abs() > 1e-9 {
        s.push_str(&format!("\nTorque = {}", viewkit::fmt_unit(u_t.v(fr.torque_nm), &u_t.shown)));
    }
    if fr.gap_m > 0.0 {
        s.push_str(&format!("\nAir gap = {}", viewkit::fmt_length(fr.gap_m)));
    }
    if fr.core_loss_w > 0.0 || fr.copper_loss_w > 0.0 {
        s.push_str(&format!(
            "\nLosses: core {} · Cu {}",
            viewkit::fmt_unit(u_w.v(fr.core_loss_w), &u_w.shown),
            viewkit::fmt_unit(u_w.v(fr.copper_loss_w), &u_w.shown),
        ));
    }
    s
}

#[allow(clippy::too_many_arguments)]
fn paint_mag_net_symbol(
    painter: &egui::Painter,
    c: &MagNetComp,
    r: Rect,
    br: Option<&ReluctanceBranchViz>,
    cm: &dyn Fn(f32) -> Color32,
    dark: bool,
    selected: bool,
    zoom: f32,
) {
    let (_, tc, wall) = theme(dark);
    let fill_base = if dark { Color32::from_gray(41) } else { Color32::from_rgb(238, 241, 246) };
    let border_col = if selected {
        app_theme::accent(dark)
    } else if br.is_some_and(|b| b.demagnetized) {
        app_theme::error(dark)
    } else {
        wall
    };
    let border_w = if selected { 2.4 } else { 1.4 };

    match c.kind.as_str() {
        "mag_mmf" => {
            painter.rect_filled(r, CornerRadius::same(6), fill_base);
            painter.rect_stroke(r, CornerRadius::same(6), Stroke::new(border_w, border_col), StrokeKind::Inside);
            // Coil winding loops + MMF arrow
            let cu = app_theme::warn(dark);
            let n_loops = 4;
            let x0 = r.left() + r.width() * 0.18;
            let x1 = r.right() - r.width() * 0.18;
            let step = (x1 - x0) / n_loops as f32;
            let rad = (step * 0.55).min(r.height() * 0.34);
            for i in 0..n_loops {
                let cx = x0 + (i as f32 + 0.5) * step;
                painter.circle_stroke(Pos2::new(cx, r.center().y - r.height() * 0.08), rad, Stroke::new(1.8, cu));
            }
            viewkit::arrow(
                painter,
                Pos2::new(x0, r.bottom() - r.height() * 0.2),
                Pos2::new(x1, r.bottom() - r.height() * 0.2),
                cu,
                1.5,
                5.0,
            );
            painter.text(
                Pos2::new(r.center().x, r.top() + 4.0),
                Align2::CENTER_TOP,
                "ℱ",
                FontId::proportional((11.0 * zoom.clamp(0.95, 1.3)).max(app_theme::FONT_MIN)),
                cu,
            );
        }
        "mag_core" => {
            let b_abs = br.map_or(0.0, |b| b.b_t.abs() as f32);
            let sat = (b_abs / 1.8).clamp(0.0, 1.0);
            let glow = viewkit::mix(fill_base, cm(b_abs), 0.25 + 0.45 * sat);
            painter.rect_filled(r, CornerRadius::same(3), glow);
            painter.rect_stroke(r, CornerRadius::same(3), Stroke::new(border_w, border_col), StrokeKind::Inside);
            // 3 parallel lamination bars
            let lam_col = app_theme::contrast_ink(glow).gamma_multiply(0.65);
            for f in [0.28f32, 0.50, 0.72] {
                let y = r.top() + f * r.height();
                painter.line_segment(
                    [Pos2::new(r.left() + 5.0, y), Pos2::new(r.right() - 5.0, y)],
                    Stroke::new(1.5, lam_col),
                );
            }
        }
        "mag_reluctance" => {
            painter.rect_filled(r, CornerRadius::same(4), fill_base.gamma_multiply(0.7));
            painter.rect_stroke(r, CornerRadius::same(4), Stroke::new(border_w, border_col), StrokeKind::Inside);
            // Two opposing pole faces separated by an air gap
            let pole_w = r.width() * 0.26;
            let pole_col = if dark { Color32::from_rgb(105, 118, 138) } else { Color32::from_rgb(120, 132, 150) };
            let left_pole = Rect::from_min_max(
                Pos2::new(r.left() + 4.0, r.top() + 5.0),
                Pos2::new(r.left() + 4.0 + pole_w, r.bottom() - 5.0),
            );
            let right_pole = Rect::from_min_max(
                Pos2::new(r.right() - 4.0 - pole_w, r.top() + 5.0),
                Pos2::new(r.right() - 4.0, r.bottom() - 5.0),
            );
            painter.rect_filled(left_pole, CornerRadius::same(2), pole_col);
            painter.rect_filled(right_pole, CornerRadius::same(2), pole_col);
            // Dashed flux lines across the air gap
            let gap_col = br.map(|b| cm(b.b_t.abs() as f32)).unwrap_or(tc);
            for f in [0.3f32, 0.5, 0.7] {
                let y = r.top() + f * r.height();
                dashed_segment(
                    painter,
                    Pos2::new(left_pole.right() + 2.0, y),
                    Pos2::new(right_pole.left() - 2.0, y),
                    Stroke::new(1.3, gap_col),
                    4.0,
                    3.0,
                );
            }
            if let Some(b) = br && b.force_n.abs() > 1e-6 {
                let fy = r.center().y;
                viewkit::arrow(
                    painter,
                    Pos2::new(right_pole.center().x, fy),
                    Pos2::new(left_pole.right() + 3.0, fy),
                    app_theme::iface_active(dark),
                    1.8,
                    5.5,
                );
            }
        }
        "mag_pm" => {
            let mid_x = r.center().x;
            let n_rect = Rect::from_min_max(r.left_top(), Pos2::new(mid_x, r.bottom()));
            let s_rect = Rect::from_min_max(Pos2::new(mid_x, r.top()), r.right_bottom());
            let n_col = Color32::from_rgb(195, 58, 58);
            let s_col = Color32::from_rgb(52, 108, 198);
            painter.rect_filled(n_rect, CornerRadius::same(3), n_col);
            painter.rect_filled(s_rect, CornerRadius::same(3), s_col);
            painter.rect_stroke(r, CornerRadius::same(3), Stroke::new(border_w, border_col), StrokeKind::Inside);
            let fnt = FontId::proportional((11.0 * zoom.clamp(0.95, 1.3)).max(app_theme::FONT_MIN));
            painter.text(n_rect.center(), Align2::CENTER_CENTER, "N", fnt.clone(), app_theme::on_solid(n_col));
            painter.text(s_rect.center(), Align2::CENTER_CENTER, "S", fnt, app_theme::on_solid(s_col));
            if let Some(b) = br && (b.demagnetized || b.demag_margin_pct < 20.0) {
                let badge_col = if b.demagnetized { app_theme::error(dark) } else { app_theme::warn(dark) };
                let bp = Pos2::new(r.right() - 2.0, r.top() + 2.0);
                painter.circle_filled(bp, 7.5, badge_col);
                painter.text(bp, Align2::CENTER_CENTER, "!", FontId::proportional(app_theme::FONT_MIN), app_theme::on_solid(badge_col));
            }
        }
        "mag_flux_probe" => {
            let c0 = r.center();
            let rad = (r.width().min(r.height()) * 0.44).max(10.0);
            painter.circle_filled(c0, rad, fill_base);
            painter.circle_stroke(c0, rad, Stroke::new(border_w, border_col));
            painter.circle_stroke(c0, rad * 0.55, Stroke::new(1.2, app_theme::info(dark)));
            painter.line_segment([c0 - Vec2::new(rad * 0.75, 0.0), c0 + Vec2::new(rad * 0.75, 0.0)], Stroke::new(1.0, tc.gamma_multiply(0.5)));
            painter.line_segment([c0 - Vec2::new(0.0, rad * 0.75), c0 + Vec2::new(0.0, rad * 0.75)], Stroke::new(1.0, tc.gamma_multiply(0.5)));
            painter.circle_filled(c0, 3.0, app_theme::iface_active(dark));
        }
        "mag_ground" => {
            let c0 = r.center();
            let top = Pos2::new(c0.x, r.top() + 3.0);
            let bar_y = c0.y;
            let s = Stroke::new(border_w.max(1.8), border_col);
            painter.line_segment([top, Pos2::new(c0.x, bar_y)], s);
            let hw = r.width() * 0.38;
            painter.line_segment([Pos2::new(c0.x - hw, bar_y), Pos2::new(c0.x + hw, bar_y)], s);
            painter.line_segment([Pos2::new(c0.x - hw * 0.65, bar_y + 5.0), Pos2::new(c0.x + hw * 0.65, bar_y + 5.0)], s);
            painter.line_segment([Pos2::new(c0.x - hw * 0.30, bar_y + 10.0), Pos2::new(c0.x + hw * 0.30, bar_y + 10.0)], s);
        }
        _ => {
            painter.rect_filled(r, CornerRadius::same(4), fill_base);
            painter.rect_stroke(r, CornerRadius::same(4), Stroke::new(border_w, border_col), StrokeKind::Inside);
        }
    }
}

fn paint_device_schematic(
    ctx: &egui::Context,
    painter: &egui::Painter,
    rect: Rect,
    dev: &MagDeviceViz,
    fr: &MagDeviceFrame,
    stamp: &str,
    dark: bool,
) {
    let (bg, tc, wall) = theme(dark);
    let pill_bg = app_theme::scrim_fill(dark);
    painter.rect_filled(rect, 4.0, bg);
    painter.rect_stroke(rect, 4.0, Stroke::new(1.0, wall.gamma_multiply(0.4)), StrokeKind::Inside);
    let painter = painter.with_clip_rect(rect);

    // Compute peak scaling values across device history
    let max_b = dev.frames.iter().map(|f| f.b_t.abs()).fold(1e-3f64, f64::max);
    let max_i = dev.frames.iter().map(|f| f.current_a.abs()).fold(1e-3f64, f64::max);
    let max_f = dev.frames.iter().map(|f| f.force_n.abs()).fold(1e-3f64, f64::max);
    let max_t = dev.frames.iter().map(|f| f.torque_nm.abs()).fold(1e-3f64, f64::max);
    let (min_gap, max_gap) = dev.frames.iter().fold((f64::INFINITY, 0.0f64), |(lo, hi), f| {
        if f.gap_m > 0.0 { (lo.min(f.gap_m), hi.max(f.gap_m)) } else { (lo, hi) }
    });
    let b_frac = (fr.b_t.abs() / max_b).clamp(0.0, 1.0) as f32;
    let i_frac = (fr.current_a.abs() / max_i).clamp(0.0, 1.0) as f32;
    let rgb = Colormap::Turbo.eval(b_frac as f64);
    let b_col = Color32::from_rgb(rgb[0], rgb[1], rgb[2]);
    let iron_base = if dark { Color32::from_gray(86) } else { Color32::from_rgb(138, 148, 164) };
    let iron_col = viewkit::mix(iron_base, b_col, 0.18 + 0.52 * b_frac);
    let cu_col = viewkit::mix(Color32::from_rgb(170, 96, 40), app_theme::warn(dark), i_frac);
    let cu_ink = app_theme::on_solid(cu_col);
    let force_col = app_theme::iface_active(dark);
    let gap_info_col = app_theme::info(dark);

    // Header title
    let title = format!("{} ({}) · {stamp}", dev.comp, dev.kind.trim_start_matches("el_"));
    painter.text(rect.left_top() + Vec2::new(10.0, 8.0), Align2::LEFT_TOP, title, FontId::proportional(13.0), tc);

    // Schematic area (left) and live callouts column (right, widened so labels/values never collide)
    let info_w = (rect.width() * 0.40).clamp(145.0, (rect.width() * 0.52).max(145.0));
    let draw_right = (rect.right() - info_w - 18.0).max(rect.left() + 110.0);
    let draw_r = Rect::from_min_max(
        Pos2::new(rect.left() + 10.0, rect.top() + 30.0),
        Pos2::new(draw_right, rect.bottom() - 10.0),
    );
    let info_r = Rect::from_min_max(
        Pos2::new(draw_r.right() + 10.0, rect.top() + 30.0),
        Pos2::new(rect.right() - 10.0, rect.bottom() - 10.0),
    );

    let draw_p = painter.with_clip_rect(draw_r);
    let u_b = UnitSel::get(ctx, "T");
    let u_f = UnitSel::get(ctx, "N");
    let u_t = UnitSel::get(ctx, "N·m");

    match dev.kind.as_str() {
        "el_solenoid" => {
            // Keep C-frame + plunger + force arrow comfortably inside draw_r
            let w = (draw_r.width() * 0.72).min(draw_r.height() * 1.45 * 0.80).max(60.0);
            let h = w * 0.62;
            let cx = draw_r.left() + draw_r.width() * 0.44;
            let cy = draw_r.center().y;
            let frame_r = Rect::from_center_size(Pos2::new(cx, cy), Vec2::new(w, h));
            let wall_t = (h * 0.16).max(10.0);

            // C-frame housing (top, bottom, left back-stop)
            let top_bar = Rect::from_min_max(frame_r.left_top(), Pos2::new(frame_r.right(), frame_r.top() + wall_t));
            let bot_bar = Rect::from_min_max(Pos2::new(frame_r.left(), frame_r.bottom() - wall_t), frame_r.right_bottom());
            let left_bar = Rect::from_min_max(frame_r.left_top(), Pos2::new(frame_r.left() + wall_t * 1.15, frame_r.bottom()));
            for bar in [top_bar, bot_bar, left_bar] {
                draw_p.rect_filled(bar, CornerRadius::same(2), iron_col);
                draw_p.rect_stroke(bar, CornerRadius::same(2), Stroke::new(1.2, wall), StrokeKind::Inside);
            }

            // Energizing coil windings (upper & lower blocks)
            let coil_h = (h * 0.17).max(11.0);
            let coil_l = left_bar.right() + 6.0;
            let coil_r = (frame_r.right() - 10.0).max(coil_l + 20.0);
            let top_coil = Rect::from_min_max(Pos2::new(coil_l, top_bar.bottom() + 3.0), Pos2::new(coil_r, top_bar.bottom() + 3.0 + coil_h));
            let bot_coil = Rect::from_min_max(Pos2::new(coil_l, bot_bar.top() - 3.0 - coil_h), Pos2::new(coil_r, bot_bar.top() - 3.0));
            for (cr, sym) in [(top_coil, "⊗"), (bot_coil, "⊙")] {
                draw_p.rect_filled(cr, CornerRadius::same(2), cu_col);
                draw_p.rect_stroke(cr, CornerRadius::same(2), Stroke::new(1.1, wall), StrokeKind::Inside);
                let n_turns = 5;
                let dx = cr.width() / n_turns as f32;
                for i in 0..n_turns {
                    draw_p.text(Pos2::new(cr.left() + (i as f32 + 0.5) * dx, cr.center().y), Align2::CENTER_CENTER, sym, FontId::proportional(app_theme::FONT_MIN), cu_ink);
                }
            }

            // Sliding ferromagnetic plunger constrained strictly inside draw_r
            let gap_frac = if max_gap > min_gap + 1e-9 && fr.gap_m > 0.0 {
                ((fr.gap_m - min_gap) / (max_gap - min_gap)).clamp(0.0, 1.0) as f32
            } else if max_gap > 1e-9 {
                (fr.gap_m / max_gap).clamp(0.15, 1.0) as f32
            } else {
                0.5
            };
            let max_gap_px = (w * 0.22).max(14.0);
            let gap_px = 6.0 + gap_frac * max_gap_px;
            let pl_l = (left_bar.right() + gap_px).min(draw_r.right() - 48.0);
            let pl_r = (frame_r.right() + w * 0.10).min(draw_r.right() - 8.0).max(pl_l + 30.0);
            let pl_h = (bot_coil.top() - top_coil.bottom() - 8.0).max(16.0);
            let plunger = Rect::from_min_max(Pos2::new(pl_l, cy - 0.5 * pl_h), Pos2::new(pl_r, cy + 0.5 * pl_h));
            draw_p.rect_filled(plunger, CornerRadius::same(3), iron_col);
            draw_p.rect_stroke(plunger, CornerRadius::same(3), Stroke::new(1.5, tc.gamma_multiply(0.8)), StrokeKind::Inside);
            draw_p.text(plunger.center(), Align2::CENTER_CENTER, "Plunger", FontId::proportional(app_theme::FONT_MIN), app_theme::contrast_ink(iron_col));

            // Air gap dimension bracket
            let gy = cy - 0.5 * pl_h - 4.0;
            draw_p.line_segment([Pos2::new(left_bar.right(), gy), Pos2::new(pl_l, gy)], Stroke::new(1.3, gap_info_col));
            if fr.gap_m > 0.0 {
                let gtxt = format!("g={}", viewkit::fmt_length(fr.gap_m));
                let gg = draw_p.layout_no_wrap(gtxt, FontId::proportional(app_theme::FONT_MIN), gap_info_col);
                let gpos = Pos2::new((0.5 * (left_bar.right() + pl_l) - 0.5 * gg.size().x).clamp(draw_r.left() + 4.0, draw_r.right() - gg.size().x - 4.0), (gy - gg.size().y - 2.0).max(draw_r.top() + 2.0));
                let gr = Rect::from_min_size(gpos, gg.size());
                draw_p.rect_filled(gr.expand2(Vec2::new(3.0, 1.0)), CornerRadius::same(app_theme::R_SM), pill_bg);
                draw_p.galley(gpos, gg, gap_info_col);
            }

            // Flux loop arrows scaled by |B|
            if b_frac > 0.02 {
                let fc = b_col;
                let fw = 1.4 + 1.8 * b_frac;
                let top_y = top_bar.center().y;
                let bot_y = bot_bar.center().y;
                viewkit::arrow(&draw_p, Pos2::new(coil_l, top_y), Pos2::new(coil_r, top_y), fc, fw, 6.0);
                viewkit::arrow(&draw_p, Pos2::new(coil_r, bot_y), Pos2::new(coil_l, bot_y), fc, fw, 6.0);
                viewkit::arrow(&draw_p, Pos2::new(pl_l + 14.0, cy), Pos2::new(left_bar.right() - 2.0, cy), fc, fw, 6.0);
            }

            // EM pull force arrow — placed below frame inside draw_r so it never overflows into info_r
            if fr.force_n.abs() > 1e-6 {
                let f_frac = (fr.force_n.abs() / max_f).clamp(0.25, 1.0) as f32;
                let max_arrow = (draw_r.width() * 0.34).max(20.0);
                let flen = (18.0 + 34.0 * f_frac).min(max_arrow);
                let dir = if fr.force_n >= 0.0 { -1.0 } else { 1.0 };
                let fy = (frame_r.bottom() + 14.0).min(draw_r.bottom() - 12.0);
                let mid_x = plunger.center().x.clamp(draw_r.left() + flen * 0.5 + 8.0, draw_r.right() - flen * 0.5 - 8.0);
                let a = Pos2::new(mid_x - dir * flen * 0.5, fy);
                let b = Pos2::new(mid_x + dir * flen * 0.5, fy);
                viewkit::arrow(&draw_p, a, b, force_col, 2.4, 7.0);
                let ftxt = format!("F = {}", viewkit::fmt_unit(u_f.v(fr.force_n), &u_f.shown));
                let fg = draw_p.layout_no_wrap(ftxt, FontId::proportional(app_theme::FONT_MIN), force_col);
                let fpos = Pos2::new(
                    (mid_x - 0.5 * fg.size().x).clamp(draw_r.left() + 4.0, (draw_r.right() - fg.size().x - 4.0).max(draw_r.left() + 4.0)),
                    (fy - fg.size().y - 5.0).max(draw_r.top() + 2.0),
                );
                let fr_box = Rect::from_min_size(fpos, fg.size());
                draw_p.rect_filled(fr_box.expand2(Vec2::new(3.0, 1.0)), CornerRadius::same(app_theme::R_SM), pill_bg);
                draw_p.galley(fpos, fg, force_col);
            }
        }
        "el_saturable_inductor" | "el_transformer" | "el_coupled_inductors" | "el_inductor" => {
            let is_xfmr = matches!(dev.kind.as_str(), "el_transformer" | "el_coupled_inductors");
            let cx = draw_r.center().x;
            let cy = draw_r.center().y;
            let w = draw_r.width().min(draw_r.height() * 1.4) * 0.78;
            let h = w * 0.72;
            let core_r = Rect::from_center_size(Pos2::new(cx, cy), Vec2::new(w, h));
            let leg = (w * 0.22).max(14.0);
            let win_r = core_r.shrink(leg);

            // Outer core frame with hollow center window
            draw_p.rect_filled(core_r, CornerRadius::same(4), iron_col);
            draw_p.rect_stroke(core_r, CornerRadius::same(4), Stroke::new(1.4, wall), StrokeKind::Inside);
            draw_p.rect_filled(win_r, CornerRadius::same(2), bg);
            draw_p.rect_stroke(win_r, CornerRadius::same(2), Stroke::new(1.2, wall), StrokeKind::Inside);

            // Primary winding on left leg
            let w1 = Rect::from_min_max(
                Pos2::new(core_r.left() - 6.0, win_r.top() + 4.0),
                Pos2::new(win_r.left() + 6.0, win_r.bottom() - 4.0),
            );
            draw_p.rect_filled(w1, CornerRadius::same(3), cu_col);
            draw_p.rect_stroke(w1, CornerRadius::same(3), Stroke::new(1.2, wall), StrokeKind::Inside);
            for i in 1..=4 {
                let y = w1.top() + i as f32 * w1.height() / 5.0;
                draw_p.line_segment([Pos2::new(w1.left() + 2.0, y), Pos2::new(w1.right() - 2.0, y)], Stroke::new(1.0, Color32::from_black_alpha(120)));
            }
            draw_p.circle_filled(Pos2::new(w1.left() - 6.0, w1.top() + 5.0), 3.0, tc);

            // Secondary winding on right leg for transformers / coupled inductors
            if is_xfmr {
                let w2 = Rect::from_min_max(
                    Pos2::new(win_r.right() - 6.0, win_r.top() + 4.0),
                    Pos2::new(core_r.right() + 6.0, win_r.bottom() - 4.0),
                );
                let cu2 = app_theme::info(dark);
                draw_p.rect_filled(w2, CornerRadius::same(3), cu2);
                draw_p.rect_stroke(w2, CornerRadius::same(3), Stroke::new(1.2, wall), StrokeKind::Inside);
                for i in 1..=4 {
                    let y = w2.top() + i as f32 * w2.height() / 5.0;
                    draw_p.line_segment([Pos2::new(w2.left() + 2.0, y), Pos2::new(w2.right() - 2.0, y)], Stroke::new(1.0, Color32::from_black_alpha(120)));
                }
                draw_p.circle_filled(Pos2::new(w2.right() + 6.0, w2.top() + 5.0), 3.0, tc);
            }

            // Circulating flux loop arrows inside core legs
            if b_frac > 0.02 {
                let fw = 1.5 + 1.8 * b_frac;
                let ty = 0.5 * (core_r.top() + win_r.top());
                let by = 0.5 * (core_r.bottom() + win_r.bottom());
                let rx = 0.5 * (win_r.right() + core_r.right());
                viewkit::arrow(&draw_p, Pos2::new(win_r.left(), ty), Pos2::new(win_r.right(), ty), b_col, fw, 6.0);
                viewkit::arrow(&draw_p, Pos2::new(win_r.right(), by), Pos2::new(win_r.left(), by), b_col, fw, 6.0);
                if !is_xfmr {
                    viewkit::arrow(&draw_p, Pos2::new(rx, win_r.top()), Pos2::new(rx, win_r.bottom()), b_col, fw, 6.0);
                }
            }
            draw_p.text(
                win_r.center(),
                Align2::CENTER_CENTER,
                format!("|B|={}", viewkit::fmt_unit(u_b.v(fr.b_t.abs()), &u_b.shown)),
                FontId::proportional(app_theme::FONT_MIN),
                tc,
            );
        }
        "el_voice_coil" => {
            let cx = draw_r.center().x;
            let cy = draw_r.center().y;
            let w = draw_r.width().min(draw_r.height() * 1.5) * 0.80;
            let h = w * 0.62;
            let box_r = Rect::from_center_size(Pos2::new(cx, cy), Vec2::new(w, h));
            // Permanent magnet N / S outer poles
            let pm_h = h * 0.24;
            let top_pm = Rect::from_min_max(box_r.left_top(), Pos2::new(box_r.right(), box_r.top() + pm_h));
            let bot_pm = Rect::from_min_max(Pos2::new(box_r.left(), box_r.bottom() - pm_h), box_r.right_bottom());
            let n_col = Color32::from_rgb(195, 58, 58);
            let s_col = Color32::from_rgb(52, 108, 198);
            draw_p.rect_filled(top_pm, CornerRadius::same(3), n_col);
            draw_p.rect_filled(bot_pm, CornerRadius::same(3), s_col);
            draw_p.text(top_pm.center(), Align2::CENTER_CENTER, "N", FontId::proportional(app_theme::FONT_MIN), app_theme::on_solid(n_col));
            draw_p.text(bot_pm.center(), Align2::CENTER_CENTER, "S", FontId::proportional(app_theme::FONT_MIN), app_theme::on_solid(s_col));
            // Air-gap vertical flux arrows
            for f in [0.25f32, 0.5, 0.75] {
                let x = box_r.left() + f * box_r.width();
                viewkit::arrow(&draw_p, Pos2::new(x, top_pm.bottom() + 3.0), Pos2::new(x, bot_pm.top() - 3.0), b_col, 1.4, 5.0);
            }
            // Moving voice-coil bobbin
            let max_pos = dev.frames.iter().map(|f| f.position_m.abs()).fold(1e-3f64, f64::max);
            let dx = ((fr.position_m / max_pos).clamp(-1.0, 1.0) as f32) * (w * 0.16);
            let coil_r = Rect::from_center_size(Pos2::new(cx + dx, cy), Vec2::new(w * 0.44, h * 0.32));
            draw_p.rect_filled(coil_r, CornerRadius::same(3), cu_col);
            draw_p.rect_stroke(coil_r, CornerRadius::same(3), Stroke::new(1.3, wall), StrokeKind::Inside);
            draw_p.text(coil_r.center(), Align2::CENTER_CENTER, "Voice Coil", FontId::proportional(app_theme::FONT_MIN), cu_ink);
            if fr.force_n.abs() > 1e-6 {
                let f_frac = (fr.force_n.abs() / max_f).clamp(0.25, 1.0) as f32;
                let flen = 18.0 + 30.0 * f_frac;
                let dir = if fr.force_n >= 0.0 { 1.0 } else { -1.0 };
                let a = Pos2::new(coil_r.center().x, coil_r.center().y);
                let b = Pos2::new(a.x + dir * flen, a.y);
                viewkit::arrow(&draw_p, a, b, force_col, 2.4, 7.0);
            }
        }
        _ => {
            // Rotating machine / generic magnetic gauge visual
            let c0 = draw_r.center();
            let rad = (draw_r.width().min(draw_r.height()) * 0.36).max(28.0);
            draw_p.circle_filled(c0, rad, iron_col);
            draw_p.circle_stroke(c0, rad, Stroke::new(1.5, wall));
            draw_p.circle_filled(c0, rad * 0.68, bg);
            draw_p.circle_stroke(c0, rad * 0.68, Stroke::new(1.2, wall));
            draw_p.circle_filled(c0, rad * 0.56, iron_base);
            draw_p.circle_stroke(c0, rad * 0.56, Stroke::new(1.2, tc.gamma_multiply(0.6)));
            // Flux vector arrow
            let ang = (fr.t * 4.0) as f32;
            let flen = rad * (0.25 + 0.65 * b_frac);
            let tip_p = c0 + Vec2::new(ang.cos(), -ang.sin()) * flen;
            viewkit::arrow(&draw_p, c0, tip_p, b_col, 2.4, 7.0);
            // Torque arc indicator
            if fr.torque_nm.abs() > 1e-9 {
                let t_frac = (fr.torque_nm.abs() / max_t).clamp(0.15, 1.0) as f32;
                let r_arc = rad * 1.12;
                let a0 = -0.7f32;
                let sweep = (1.4 * t_frac) * if fr.torque_nm >= 0.0 { 1.0 } else { -1.0 };
                let segs = 16;
                for i in 0..segs {
                    let t0 = a0 + sweep * (i as f32 / segs as f32);
                    let t1 = a0 + sweep * ((i + 1) as f32 / segs as f32);
                    draw_p.line_segment(
                        [c0 + Vec2::new(t0.cos(), -t0.sin()) * r_arc, c0 + Vec2::new(t1.cos(), -t1.sin()) * r_arc],
                        Stroke::new(2.4, force_col),
                    );
                }
                let ttxt = format!("T_em = {}", viewkit::fmt_unit(u_t.v(fr.torque_nm), &u_t.shown));
                let tg = draw_p.layout_no_wrap(ttxt, FontId::proportional(app_theme::FONT_MIN), force_col);
                let tpos = Pos2::new(c0.x - 0.5 * tg.size().x, (c0.y + rad + 6.0).min(draw_r.bottom() - tg.size().y - 2.0));
                let tr = Rect::from_min_size(tpos, tg.size());
                draw_p.rect_filled(tr.expand2(Vec2::new(3.0, 1.0)), CornerRadius::same(app_theme::R_SM), pill_bg);
                draw_p.galley(tpos, tg, force_col);
            }
        }
    }

    // Live callout table on right side of schematic card (UnitSel-aware, wraps when narrow)
    let u_i = UnitSel::get(ctx, "A");
    let u_v = UnitSel::get(ctx, "V");
    let u_wb = UnitSel::get(ctx, "Wb");
    let u_h = UnitSel::get(ctx, "A/m");
    let u_l = UnitSel::get(ctx, "H");
    let u_e = UnitSel::get(ctx, "J");
    let u_w = UnitSel::get(ctx, "W");
    let rows: Vec<(&str, String)> = vec![
        ("Current I", viewkit::fmt_unit(u_i.v(fr.current_a), &u_i.shown)),
        ("Voltage V", viewkit::fmt_unit(u_v.v(fr.voltage_v), &u_v.shown)),
        ("Flux ψ", viewkit::fmt_unit(u_wb.v(fr.flux_wb), &u_wb.shown)),
        ("Field B", viewkit::fmt_unit(u_b.v(fr.b_t), &u_b.shown)),
        ("Field H", viewkit::fmt_unit(u_h.v(fr.h_am), &u_h.shown)),
        ("Inductance L", viewkit::fmt_unit(u_l.v(fr.inductance_h), &u_l.shown)),
        ("Force F", viewkit::fmt_unit(u_f.v(fr.force_n), &u_f.shown)),
        ("Torque T", viewkit::fmt_unit(u_t.v(fr.torque_nm), &u_t.shown)),
        ("Energy W_m", viewkit::fmt_unit(u_e.v(fr.energy_j), &u_e.shown)),
        ("Core Loss", viewkit::fmt_unit(u_w.v(fr.core_loss_w), &u_w.shown)),
        ("Copper Loss", viewkit::fmt_unit(u_w.v(fr.copper_loss_w), &u_w.shown)),
        ("Air Gap", if fr.gap_m > 0.0 { viewkit::fmt_length(fr.gap_m) } else { "–".into() }),
    ];
    let info_p = painter.with_clip_rect(info_r);
    let font = FontId::proportional(app_theme::FONT_MIN);
    let mut y = info_r.top() + 2.0;
    let lh = 16.0f32;
    for (lbl, val) in rows {
        if val == "–" {
            continue;
        }
        let gl = info_p.layout_no_wrap(lbl.to_string(), font.clone(), tc.gamma_multiply(0.72));
        let gv = info_p.layout_no_wrap(val, font.clone(), tc);
        let fits_one_line = gl.size().x + gv.size().x + 8.0 <= info_r.width();
        let row_h = if fits_one_line { lh } else { lh * 1.85 };
        if y + row_h > info_r.bottom() {
            break;
        }
        info_p.galley(Pos2::new(info_r.left(), y), gl, tc.gamma_multiply(0.72));
        if fits_one_line {
            info_p.galley(Pos2::new(info_r.right() - gv.size().x, y), gv, tc);
        } else {
            info_p.galley(Pos2::new(info_r.left() + 6.0, y + lh * 0.85), gv, tc);
        }
        y += row_h;
    }
}

fn paint_stacked_bar(ui: &mut egui::Ui, segs: &[(String, f64, Color32, Color32)], unit: &str, dark: bool) {
    let total: f64 = segs.iter().map(|(_, v, _, _)| (*v).max(0.0)).sum();
    if total <= 0.0 {
        return;
    }
    let w = ui.available_width().max(120.0);
    let (resp, painter) = ui.allocate_painter(Vec2::new(w, 18.0), Sense::hover());
    let r = resp.rect;
    let bg = if dark { Color32::from_gray(42) } else { Color32::from_gray(224) };
    painter.rect_filled(r, CornerRadius::same(3), bg);
    let mut x = r.left();
    for (_, v, col, _) in segs {
        let frac = ((*v).max(0.0) / total) as f32;
        let sw = frac * r.width();
        if sw > 0.5 {
            let sr = Rect::from_min_max(Pos2::new(x, r.top()), Pos2::new((x + sw).min(r.right()), r.bottom()));
            painter.rect_filled(sr, CornerRadius::same(2), *col);
            x += sw;
        }
    }
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 8.0;
        for (lbl, v, _, txt_col) in segs {
            let pct = 100.0 * (*v).max(0.0) / total;
            ui.label(
                RichText::new(format!("■ {lbl}: {} ({}%)", viewkit::fmt_unit(*v, unit), fmt2(pct)))
                    .small()
                    .color(*txt_col),
            );
        }
    });
}

fn paint_demag_status(ui: &mut egui::Ui, demag: bool, margin_pct: f64, dark: bool) {
    if demag {
        ui.label(RichText::new("DEMAGNETIZED").strong().color(app_theme::error(dark)));
    } else if margin_pct < 20.0 {
        ui.label(RichText::new("Low Margin").strong().color(app_theme::warn(dark)));
    } else {
        ui.label(RichText::new("OK").strong().color(app_theme::success(dark)));
    }
}

fn paint_bh_plot(ui: &mut egui::Ui, core: &CoreBhViz, k: usize, cur_t: f64, w: f32, h: f32) {
    let dark = ui.visuals().dark_mode;
    let ts: Vec<f64> = core.history.iter().map(|s| s.t).collect();
    let end_idx = active_series_idx(&ts, k, cur_t);
    let mut cur_pt: Option<[f64; 2]> = None;
    let mut traj: Vec<[f64; 2]> = Vec::new();
    if !core.history.is_empty() {
        for s in &core.history[..=end_idx] {
            traj.push([s.h, s.b]);
            cur_pt = Some([s.h, s.b]);
        }
    }
    let full_pts: Vec<[f64; 2]> = core.history.iter().map(|s| [s.h, s.b]).collect();
    let loop_area = bh_loop_area(&full_pts);

    let ctx = ui.ctx().clone();
    let xs = UnitSel::get(&ctx, "A/m");
    let ys = UnitSel::get(&ctx, "T");

    ui.allocate_ui(Vec2::new(w, h), |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(format!("B-H: {}", core.comp)).strong().small());
            if let Some([hv, bv]) = cur_pt {
                ui.label(
                    RichText::new(format!(
                        "H={}, B={}",
                        viewkit::fmt_unit(xs.v(hv), &xs.shown),
                        viewkit::fmt_unit(ys.v(bv), &ys.shown),
                    ))
                    .small(),
                );
            }
            if let Some(area) = loop_area {
                ui.label(
                    RichText::new(format!("· ∮ H dB ≈ {} J/m³", fmt2(area)))
                        .small()
                        .weak(),
                );
            }
        });
        let resp = viewkit::with_legend(
            ui,
            viewkit::plot(("mag_bh_plot", &core.comp, &xs.shown, &ys.shown))
                .width(w)
                .height((h - 22.0).max(100.0)),
        )
        .show(ui, |pu| {
            let mut hv = Hover::begin(pu, None);
            if !core.curve.is_empty() {
                let ref_pts = ys.xy(&xs, core.curve.iter().map(|p| (p[0] as f64, p[1] as f64)));
                hv.line(pu, "Material B-H", viewkit::pal_for(7, dark), 1.6, LineStyle::dashed_dense(), &ys.shown, ref_pts);
            }
            if !traj.is_empty() {
                let tr_pts = ys.xy(&xs, traj.iter().map(|p| (p[0], p[1])));
                hv.line(pu, "Trajectory", viewkit::pal_for(0, dark), 2.0, LineStyle::Solid, &ys.shown, tr_pts);
            }
            if let Some(pt) = cur_pt {
                pu.points(
                    Points::new("Current (H, B)", PlotPoints::from(vec![[xs.v(pt[0]), ys.v(pt[1])]]))
                        .color(app_theme::warn(dark))
                        .radius(5.5),
                );
            }
            hv
        });
        resp.inner.paint(ui, &resp.transform, "H", &xs.shown);
        viewkit::axis_chips(ui, &resp.response, &resp.transform, Some(("H", "A/m")), Some(("B", "T")));
    });
}

fn paint_psi_i_plot(ui: &mut egui::Ui, s: &PsiISeries, k: usize, cur_t: f64, w: f32, h: f32) {
    let dark = ui.visuals().dark_mode;
    let ctx = ui.ctx().clone();
    let xs = UnitSel::get(&ctx, "A");
    let ys = UnitSel::get(&ctx, "Wb");
    let idx = active_series_idx(&s.t, k, cur_t).min(s.i.len().saturating_sub(1));
    let cur_pt = (idx < s.i.len()).then(|| [s.i[idx], s.psi[idx]]);

    ui.allocate_ui(Vec2::new(w, h), |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(format!("ψ(i): {}", s.comp)).strong().small());
            if let Some([iv, pv]) = cur_pt {
                ui.label(
                    RichText::new(format!(
                        "i={}, ψ={}",
                        viewkit::fmt_unit(xs.v(iv), &xs.shown),
                        viewkit::fmt_unit(ys.v(pv), &ys.shown),
                    ))
                    .small(),
                );
            }
        });
        let resp = viewkit::with_legend(
            ui,
            viewkit::plot(("mag_psi_i_plot", &s.comp, &xs.shown, &ys.shown))
                .width(w)
                .height((h - 22.0).max(100.0)),
        )
        .show(ui, |pu| {
            let mut hv = Hover::begin(pu, None);
            let pts = ys.xy(&xs, s.i.iter().copied().zip(s.psi.iter().copied()));
            hv.line(pu, "ψ(i)", viewkit::pal_for(2, dark), 2.0, LineStyle::Solid, &ys.shown, pts);
            if let Some(pt) = cur_pt {
                pu.points(
                    Points::new("Current (i, ψ)", PlotPoints::from(vec![[xs.v(pt[0]), ys.v(pt[1])]]))
                        .color(app_theme::warn(dark))
                        .radius(5.5),
                );
            }
            hv
        });
        resp.inner.paint(ui, &resp.transform, "i", &xs.shown);
        viewkit::axis_chips(ui, &resp.response, &resp.transform, Some(("i", "A")), Some(("ψ", "Wb")));
    });
}

fn paint_l_diff_plot(ui: &mut egui::Ui, s: &PsiISeries, k: usize, cur_t: f64, w: f32, h: f32) {
    let dark = ui.visuals().dark_mode;
    let ctx = ui.ctx().clone();
    let xs = UnitSel::get(&ctx, "A");
    let ys = UnitSel::get(&ctx, "H");
    let idx = active_series_idx(&s.t, k, cur_t).min(s.i.len().saturating_sub(1));
    let cur_pt = (idx < s.i.len()).then(|| [s.i[idx], s.l_diff[idx]]);

    ui.allocate_ui(Vec2::new(w, h), |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(format!("L_diff(i): {}", s.comp)).strong().small());
            if let Some([iv, lv]) = cur_pt {
                ui.label(
                    RichText::new(format!(
                        "i={}, L={}",
                        viewkit::fmt_unit(xs.v(iv), &xs.shown),
                        viewkit::fmt_unit(ys.v(lv), &ys.shown),
                    ))
                    .small(),
                );
            }
        });
        let resp = viewkit::with_legend(
            ui,
            viewkit::plot(("mag_ldiff_plot", &s.comp, &xs.shown, &ys.shown))
                .width(w)
                .height((h - 22.0).max(100.0)),
        )
        .show(ui, |pu| {
            let mut hv = Hover::begin(pu, None);
            let pts = ys.xy(&xs, s.i.iter().copied().zip(s.l_diff.iter().copied()));
            hv.line(pu, "L_diff(i)", viewkit::pal_for(3, dark), 2.0, LineStyle::Solid, &ys.shown, pts);
            if let Some(pt) = cur_pt {
                pu.points(
                    Points::new("Current (i, L)", PlotPoints::from(vec![[xs.v(pt[0]), ys.v(pt[1])]]))
                        .color(app_theme::warn(dark))
                        .radius(5.5),
                );
            }
            hv
        });
        resp.inner.paint(ui, &resp.transform, "i", &xs.shown);
        viewkit::axis_chips(ui, &resp.response, &resp.transform, Some(("i", "A")), Some(("L_diff", "H")));
    });
}
