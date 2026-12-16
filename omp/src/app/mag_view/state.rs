//! Pure magnetics viewer state, caches, field/slice math, and KPI builders.

use crate::app::viewkit::{self, Cam, ColorScaleCfg, QSel, Qty, UnitSel};
use eframe::egui::{Color32, Rect, Vec2};
use omp::cfd::viz::QField;
use omp::mag::link::{MagCaseFieldSummary, summarize_case_result};
use omp::mag::viz::{
    BhOperatingSample, CoreBhViz, Mag3dDomainViz, Mag3dFrame, MagDeviceViz, MagDomainViz, MagFrame, MagRegionKind,
    MagViz,
};
use omp::model::StudyKind;
use omp::run::CaseResult;
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;
use wbm::render::Colormap;

pub(super) const MU0: f64 = 4.0 * PI * 1e-7;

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
            MagField::Bx => {
                if axi {
                    "radial B_r"
                } else {
                    "flux density B_x"
                }
            }
            MagField::By => {
                if axi {
                    "axial B_z"
                } else {
                    "flux density B_y"
                }
            }
            MagField::HMag => "magnetic field |H|",
            MagField::Hx => {
                if axi {
                    "radial H_r"
                } else {
                    "magnetic field H_x"
                }
            }
            MagField::Hy => {
                if axi {
                    "axial H_z"
                } else {
                    "magnetic field H_y"
                }
            }
            MagField::Az => {
                if axi {
                    "flux function r·A_φ"
                } else {
                    "vector potential A_z"
                }
            }
            MagField::JMag => {
                if axi {
                    "current density |J_φ|"
                } else {
                    "current density |J_z|"
                }
            }
            MagField::Loss => "eddy / core loss density",
            MagField::Energy => "magnetic energy density",
        }
    }

    pub fn unit(self, axi: bool) -> &'static str {
        match self {
            MagField::BMag | MagField::Bx | MagField::By => "T",
            MagField::HMag | MagField::Hx | MagField::Hy => "A/m",
            MagField::Az => {
                if axi {
                    "Wb/(2π)"
                } else {
                    "Wb/m"
                }
            }
            MagField::JMag => "A/m²",
            MagField::Loss => "W/m³",
            MagField::Energy => "J/m³",
        }
    }

    pub fn signed(self) -> bool {
        matches!(self, MagField::Bx | MagField::By | MagField::Hx | MagField::Hy | MagField::Az)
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
pub(super) enum Mag3dSliceField {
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
    pub(super) const ALL: [Mag3dSliceField; 12] = [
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

    pub(super) fn name(self) -> &'static str {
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

    pub(super) fn unit(self) -> &'static str {
        match self {
            Mag3dSliceField::BMag | Mag3dSliceField::Bx | Mag3dSliceField::By | Mag3dSliceField::Bz => "T",
            Mag3dSliceField::HMag | Mag3dSliceField::Hx | Mag3dSliceField::Hy | Mag3dSliceField::Hz => "A/m",
            Mag3dSliceField::JMag => "A/m²",
            Mag3dSliceField::Loss => "W/m³",
            Mag3dSliceField::Energy => "J/m³",
            Mag3dSliceField::Phi => "A",
        }
    }

    pub(super) fn signed(self) -> bool {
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

    pub(super) fn qfield(self, fr: &Mag3dFrame) -> &QField {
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

    pub(super) fn available(self, fr: &Mag3dFrame) -> bool {
        !self.qfield(fr).is_empty()
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum CanvasMode {
    Field2d,
    Slice3d,
    Net0d,
    Devices,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum SubPanel {
    Traces,
    Quantities,
    BhPsi,
    Profile,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum CutOrientation {
    Horizontal,
    Vertical,
    Radial,
    Custom,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum NetColorBy {
    BField,
    Flux,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum BhViewMode {
    BhCurve,
    PsiI,
    Both,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum ProfileSubMode {
    AirGap,
    LineCut,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum ProfileQty {
    BComp,
    BMag,
    HMag,
    JMag,
}

/// Logical domain entry: either a single `MagDomainViz` or a paired `(stator, rotor)` sliding-band pair.
pub(super) struct DomainGroup<'a> {
    pub(super) label: String,
    pub(super) members: Vec<&'a MagDomainViz>,
    pub(super) axisymmetric: bool,
}

pub(super) fn build_groups(mag: &MagViz) -> Vec<DomainGroup<'_>> {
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
        out.push(DomainGroup { label: d.comp.clone(), members: vec![d], axisymmetric: d.axisymmetric });
    }
    out
}

/// Cached world-space contour segments `[[x0, y0], [x1, y1]]` per domain member at one frame.
pub(super) struct ContourCache {
    pub(super) key: (usize, usize, usize, usize),
    pub(super) per_member: Vec<Vec<[[f32; 2]; 2]>>,
}

/// Cached triangle bounding boxes & centroids for fast hover & air-gap sampling.
pub(super) struct GeomCache {
    pub(super) key: (usize, usize),
    pub(super) lo: [f32; 2],
    pub(super) hi: [f32; 2],
    /// Per member: element centroids `[x, y]` in local coordinates.
    pub(super) centroids: Vec<Vec<[f32; 2]>>,
    pub(super) default_gap_r: f64,
}

/// One triangle produced by intersecting a 3D tetrahedron with an axis-aligned cut plane.
pub(super) struct SliceTri {
    pub(super) pts: [[f32; 2]; 3],
    pub(super) val: f32,
    pub(super) v_vals: Option<[f32; 3]>,
    pub(super) rid: u32,
    pub(super) b3: [f32; 3],
    pub(super) h3: [f32; 3],
    pub(super) b_mag: f32,
    pub(super) h_mag: f32,
    pub(super) j_mag: f32,
    pub(super) loss: f32,
    pub(super) energy: f32,
}

/// Cached exact 3D tet-plane intersection triangles and bounds for one slice state.
pub(super) struct Slice3dCache {
    pub(super) key: (usize, usize, usize, usize, i32, Mag3dSliceField),
    pub(super) plane_val: f32,
    pub(super) u_axis: usize,
    pub(super) v_axis: usize,
    pub(super) lo_2d: [f32; 2],
    pub(super) hi_2d: [f32; 2],
    pub(super) axis_lo: f32,
    pub(super) axis_hi: f32,
    pub(super) tris: Vec<SliceTri>,
    pub(super) val_lo: f32,
    pub(super) val_hi: f32,
}

/// Cached `MagCaseFieldSummary` to avoid walking all elements on every frame repaint.
pub(super) struct SummaryCache {
    pub(super) key: (usize, usize, usize, usize),
    pub(super) summary: Option<MagCaseFieldSummary>,
}

/// Compact KPI strip figures at the active frame.
pub(super) struct KpiData {
    pub(super) stamp: String,
    pub(super) peak_b_t: f64,
    pub(super) stored_energy_j: f64,
    pub(super) core_loss_w: f64,
    pub(super) eddy_loss_w: f64,
    pub(super) copper_loss_w: f64,
    pub(super) peak_force_n: f64,
    pub(super) peak_torque_nm: f64,
    pub(super) min_demag_margin_pct: Option<f64>,
    pub(super) demagnetized: bool,
}

/// Flux-linkage vs current operating series for the `B-H & ψ-i` panel.
pub(super) struct PsiISeries {
    pub(super) comp: String,
    pub(super) t: Vec<f64>,
    pub(super) i: Vec<f64>,
    pub(super) psi: Vec<f64>,
    pub(super) l_diff: Vec<f64>,
}

pub struct MagView {
    // Active canvas mode & selections
    pub(super) mode: CanvasMode,
    pub domain: usize,
    pub(super) domain_3d: usize,
    pub(super) device_idx: usize,
    pub(super) selected_comp: Option<String>,

    // 2D field display controls
    pub field: MagField,
    pub cmap: Option<Colormap>,
    pub fixed_range: bool,
    pub(super) log_scale: bool,
    pub(super) scale_2d: ColorScaleCfg,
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
    pub(super) slice_axis: usize,
    pub(super) slice_pos: f32,
    pub(super) slice_field: Mag3dSliceField,
    pub(super) slice_vectors: bool,
    pub(super) slice_vector_h: bool,
    pub(super) slice_vector_density: usize,
    pub(super) slice_coils: bool,
    pub(super) slice_probes: bool,
    pub(super) slice_fixed_range: bool,
    pub(super) slice_log_scale: bool,
    pub(super) scale_3d: ColorScaleCfg,

    // 0D schematic controls
    pub(super) net_color_by: NetColorBy,
    pub(super) net_dots: bool,
    pub(super) net_labels: bool,
    pub(super) net_values: bool,
    pub(super) scale_0d: ColorScaleCfg,
    pub(super) cam_0d: Cam,

    // Interactive line profile cut (shared 2D / 3D)
    pub(super) cut_on: bool,
    pub(super) cut_orient: CutOrientation,
    pub(super) cut_frac: f32,
    pub(super) cut_start: [f32; 2],
    pub(super) cut_end: [f32; 2],
    pub(super) cut_init: Option<(usize, usize)>,
    pub(super) cut_dragging: Option<u8>, // 0 = start, 1 = end
    pub(super) profile_mode: ProfileSubMode,
    pub(super) profile_qty: ProfileQty,
    pub(super) cut3d_horiz: bool,
    pub(super) cut3d_frac: f32,
    pub(super) cut3d_custom: bool,
    pub(super) cut3d_start: [f32; 2],
    pub(super) cut3d_end: [f32; 2],
    pub(super) cut3d_dragging: Option<u8>,

    // Bottom sub-panels & pop-out window
    pub(super) sub_panel: SubPanel,
    pub(super) quantities_popout: bool,
    pub core_idx: usize,
    pub(super) psi_idx: usize,
    pub(super) bh_view_mode: BhViewMode,
    pub gap_radius: f64,
    pub gap_radius_init: Option<(usize, usize)>,
    pub gap_n_pts: usize,

    // Cameras (2D world y-up & 3D slice world y-up)
    pub(super) pan: Vec2,
    pub(super) zoom: f32,
    pub(super) fitted: bool,
    pub(super) pan_3d: Vec2,
    pub(super) zoom_3d: f32,
    pub(super) fitted_3d: bool,

    // Tree selection & caches
    pub(super) qs: QSel,
    pub(super) init: Option<(usize, usize)>,
    pub(super) range_cache: Option<((usize, usize, MagField), (f32, f32))>,
    pub(super) range3d_cache: Option<((usize, usize, Mag3dSliceField), (f32, f32))>,
    pub(super) contour_cache: Option<ContourCache>,
    pub(super) geom_cache: Option<GeomCache>,
    pub(super) slice3d_cache: Option<Slice3dCache>,
    pub(super) summary_cache: Option<SummaryCache>,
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

pub(super) fn frame_axis_times(pts: Vec<(f64, Option<f64>)>) -> Vec<f64> {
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
    let strictly_inc = pts.windows(2).all(|w| w[0].0.is_finite() && w[1].0.is_finite() && w[1].0 > w[0].0);
    if strictly_inc { pts.into_iter().map(|(t, _)| t).collect() } else { (0..n).map(|i| i as f64).collect() }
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

pub(super) fn sweep_axis(r: &CaseResult) -> Option<(String, String)> {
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
            return Some((if cv.x_name.is_empty() { "sweep".into() } else { cv.x_name.clone() }, cv.x_unit.clone()));
        }
        return Some(("sweep".into(), String::new()));
    }
    None
}

pub(super) fn known_mag_comps(r: &CaseResult) -> BTreeSet<String> {
    let mut set = BTreeSet::new();
    if let Some(m) = &r.mag {
        for d in &m.domains {
            let base = d.comp.strip_suffix(" (stator)").or_else(|| d.comp.strip_suffix(" (rotor)")).unwrap_or(&d.comp);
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

pub(super) fn is_mag_channel(comp: &str, name: &str) -> bool {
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

pub(super) fn is_primary_qty_name(name: &str) -> bool {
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
pub(super) fn mag_comp_groups(r: &CaseResult) -> Vec<(String, Vec<Qty>)> {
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

pub(super) fn eval_dev_series(dev: &MagDeviceViz, tag: &str) -> Vec<[f64; 2]> {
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
pub(super) fn qget(qf: &QField, i: usize) -> f32 {
    if i < qf.len() { qf.get(i) } else { 0.0 }
}

pub(super) fn map_color(cmap: Colormap, val: f32, lo: f32, hi: f32, log_scale: bool, signed: bool) -> Color32 {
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
pub(super) fn place_label_rect(desired: Rect, bounds: Rect, placed: &mut Vec<Rect>) -> Rect {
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
pub(super) fn apply_scale_bounds(cfg: &ColorScaleCfg, auto_lo: f32, auto_hi: f32, unit_sel: &UnitSel) -> (f32, f32) {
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

pub(super) fn is_moving_elem(d: &MagDomainViz, ei: usize, is_sliding_rotor: bool) -> bool {
    if is_sliding_rotor {
        return true;
    }
    let rid = d.elem_region.get(ei).copied().unwrap_or(0) as usize;
    d.region_names.get(rid).is_some_and(|n| {
        let ln = n.to_ascii_lowercase();
        ln.contains("rotor") || ln.contains("mover") || ln.contains("plunger") || ln.contains("armature")
    })
}

pub(super) fn transform_pt(p: [f32; 2], fr: &MagFrame, moving: bool) -> [f32; 2] {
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

pub(super) fn transform_vec(v: [f32; 2], fr: &MagFrame, moving: bool) -> [f32; 2] {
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

pub(super) fn phasor_eval(re: &[f32], im: &[f32], idx: usize, phase: Option<(f32, f32)>) -> f32 {
    let r = re.get(idx).copied().unwrap_or(0.0);
    if let Some((sin_t, cos_t)) = phase
        && let Some(&imv) = im.get(idx)
    {
        r * cos_t - imv * sin_t
    } else {
        r
    }
}

pub(super) fn elem_val(f: MagField, fr: &MagFrame, ei: usize, phase: Option<(f32, f32)>) -> f32 {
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

pub(super) fn frame_range(d: &MagDomainViz, fr: &MagFrame, f: MagField) -> (f32, f32) {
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
pub(super) fn iso_contours(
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
                            hits[nh] = [p[a][0] + t * (p[b][0] - p[a][0]), p[a][1] + t * (p[b][1] - p[a][1])];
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
pub(super) fn barycentric(pt: [f32; 2], a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> Option<[f32; 3]> {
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
    if w0 >= eps && w1 >= eps && w2 >= eps { Some([w0, w1, w2]) } else { None }
}

pub(super) struct HitSample<'a> {
    pub(super) region: &'a str,
    pub(super) kind: MagRegionKind,
    pub(super) bx: f32,
    pub(super) by: f32,
    pub(super) b_mag_override: Option<f32>,
    pub(super) hx: f32,
    pub(super) hy: f32,
    pub(super) jz: f32,
    pub(super) az: f32,
    pub(super) loss: Option<f32>,
    pub(super) energy: Option<f32>,
}

pub(super) fn sample_at_point<'a>(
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
                    [phasor_eval(&fr.bx, &fr.bx_im, ei, phase), phasor_eval(&fr.by, &fr.by_im, ei, phase)],
                    fr,
                    moving,
                );
                let hv = transform_vec(
                    [phasor_eval(&fr.hx, &fr.hx_im, ei, phase), phasor_eval(&fr.hy, &fr.hy_im, ei, phase)],
                    fr,
                    moving,
                );
                let b_mag_override =
                    if phase.is_none() && !fr.b_mag.is_empty() { fr.b_mag.get(ei).copied() } else { None };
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

pub(super) fn slice_plane_axes(axis: usize) -> (usize, usize) {
    match axis {
        0 => (1, 2), // X cut -> (Y, Z)
        1 => (0, 2), // Y cut -> (X, Z)
        _ => (0, 1), // Z cut -> (X, Y)
    }
}

pub(super) fn axis_name(a: usize) -> &'static str {
    match a {
        0 => "x",
        1 => "y",
        _ => "z",
    }
}

pub(super) fn build_slice3d(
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
        let b_mag = if !fr.b_mag.is_empty() { qget(&fr.b_mag, ei) } else { (bx * bx + by * by + bz * bz).sqrt() };
        let hx = qget(&fr.hx, ei);
        let hy = qget(&fr.hy, ei);
        let hz = qget(&fr.hz, ei);
        let h_mag = if !fr.h_mag.is_empty() { qget(&fr.h_mag, ei) } else { (hx * hx + hy * hy + hz * hz).sqrt() };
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

pub(super) fn sample_slice3d(cache: &Slice3dCache, pt: [f32; 2]) -> Option<(&SliceTri, [f32; 3])> {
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

pub(super) fn det3(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])
}

/// Samples a 3D point inside a 3D tet mesh (`O(n_tets)` with AABB reject; zero `QField` decode).
/// Returns `(B [T], |B| [T], |H| [A/m], |J| [A/m²])`.
pub(super) fn sample_3d_point(
    dom: &Mag3dDomainViz,
    fr: &Mag3dFrame,
    pos: [f64; 3],
) -> Option<([f64; 3], f64, f64, f64)> {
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
            let bm =
                if !fr.b_mag.is_empty() { qget(&fr.b_mag, ei) as f64 } else { (bx * bx + by * by + bz * bz).sqrt() };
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
pub(super) fn bh_loop_area(pts: &[[f64; 2]]) -> Option<f64> {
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

pub(super) fn collect_bh_cores(mag: &MagViz) -> Vec<CoreBhViz> {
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
        let history = dev.frames.iter().map(|f| BhOperatingSample { t: f.t, h: f.h_am, b: f.b_t }).collect();
        out.push(CoreBhViz { comp: dev.comp.clone(), curve: Vec::new(), history });
    }
    out
}

pub(super) fn active_series_idx(ts: &[f64], k: usize, cur_t: f64) -> usize {
    let n = ts.len();
    if n <= 1 {
        return 0;
    }
    let inc = ts.windows(2).all(|w| w[0].is_finite() && w[1].is_finite() && w[1] > w[0]);
    if inc { ts.partition_point(|&v| v <= cur_t + 1e-12).saturating_sub(1).min(n - 1) } else { k.min(n - 1) }
}

pub(super) fn collect_psi_i_series(r: &CaseResult, mag: &MagViz) -> Vec<PsiISeries> {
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
        let l_diff =
            if has_l { dev.frames.iter().map(|f| f.inductance_h).collect() } else { diff_inductance(&i, &psi) };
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

pub(super) fn diff_inductance(i: &[f64], psi: &[f64]) -> Vec<f64> {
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

pub(super) fn has_bh_or_psi(r: &CaseResult, mag: &MagViz) -> bool {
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

pub(super) fn compute_kpi(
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
        if k == 0 { "Static · initial".into() } else { "Static · equilibrium".into() }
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

    pub(super) fn available_modes(r: &CaseResult) -> (bool, bool, bool, bool) {
        let has_2d = r.mag.as_ref().is_some_and(|m| m.domains.iter().any(|d| !d.frames.is_empty()));
        let has_3d = omp::mag::viz::has_mag3d_frames(&r.mag_3d);
        let has_0d = r.mag.as_ref().is_some_and(|m| m.layout.is_some() || !m.islands.is_empty());
        let has_dev = r.mag.as_ref().is_some_and(|m| m.devices.iter().any(|d| !d.frames.is_empty()));
        (has_2d, has_3d, has_0d, has_dev)
    }

    pub(super) fn validate_mode_and_panel(&mut self, r: &CaseResult) {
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

    pub(super) fn ensure_init(&mut self, case: usize, r: &CaseResult) {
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

    pub(super) fn ensure_summary_cache(&mut self, r: &CaseResult, k: usize) {
        let fp = r.time.len() ^ (r.spectra.len() << 8) ^ (r.channels.len() << 16) ^ (r.metrics.len() << 24);
        let key = (r.case, k, fp, r.curves.len());
        if self.summary_cache.as_ref().is_some_and(|c| c.key == key) {
            return;
        }
        let summary = summarize_case_result(r, None, Some(k));
        self.summary_cache = Some(SummaryCache { key, summary });
    }

    pub(super) fn ensure_geom_cache(&mut self, case: usize, group_idx: usize, members: &[&MagDomainViz]) {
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
        let default_gap_r = if air_r_cnt > 0 { air_r_sum / air_r_cnt as f64 } else { (0.25 * r_all_max).max(1e-3) };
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
        self.geom_cache = Some(GeomCache { key, lo, hi, centroids, default_gap_r });
    }

    pub(super) fn active_cut_endpoints(&self, wlo: [f32; 2], whi: [f32; 2], axi: bool) -> ([f32; 2], [f32; 2]) {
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

    pub(super) fn group_range(
        &mut self,
        case: usize,
        group_idx: usize,
        members: &[&MagDomainViz],
        fi: usize,
    ) -> (f32, f32) {
        if self.fixed_range {
            let key = (case, group_idx, self.field);
            if let Some((k, r)) = self.range_cache
                && k == key
            {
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

    pub(super) fn range_3d(&mut self, case: usize, dom_idx: usize, dom: &Mag3dDomainViz) -> (f32, f32) {
        let key = (case, dom_idx, self.slice_field);
        if let Some((k, r)) = self.range3d_cache
            && k == key
        {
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

    pub(super) fn ensure_slice3d_cache(&mut self, case: usize, dom_idx: usize, dom: &Mag3dDomainViz, k: usize) {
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

    pub(super) fn active_3d_cut_endpoints(&self, wlo: [f32; 2], whi: [f32; 2]) -> ([f32; 2], [f32; 2]) {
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

    pub(super) fn resolve_stamp(
        &self,
        r: &CaseResult,
        mag: &MagViz,
        groups: &[DomainGroup<'_>],
        k: usize,
    ) -> (f64, Option<f64>) {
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
        if let Some(fr) =
            groups.first().and_then(|g| g.members.first()).and_then(|d| d.frames.get(k).or_else(|| d.frames.last()))
        {
            return (fr.t, fr.freq);
        }
        if let Some(m3d) = &r.mag_3d
            && let Some(fr) = m3d.domains.first().and_then(|d| d.frames.get(k).or_else(|| d.frames.last()))
        {
            return (fr.t, fr.freq);
        }
        (r.time.get(k).copied().unwrap_or(0.0), None)
    }
}
