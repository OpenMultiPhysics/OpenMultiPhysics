//! 3D Animation & Real-Time 3D magnetics overlay (`MagOverlay3d`):
//!
//! Renders magnetics results directly inside `View3D`:
//! * **2D planar FE domains** (`MagDomainViz`, `!axisymmetric`): field slice plane, marching-triangles
//!   iso-flux contours, B/H vector arrows, region outlines, probes, and extruded 3D region geometry
//!   across `[-depth/2, +depth/2]`.
//! * **2D axisymmetric FE domains** (`MagDomainViz`, `axisymmetric`): full diametral meridional field
//!   plane `(±r, 0, z)`, mirrored iso-flux contours & B/H arrows, probes, and a 270° engineering
//!   cutaway surface of revolution (`45°..315°`) for non-air regions with smooth vertex normals.
//! * **3D FE domain coils & probes** (`Mag3dViz`): copper 3D excitation coils (`Circular loop`,
//!   `Coaxial solenoid`, `Rect loop`) with current-direction arrowheads, plus gold 3D probe markers.
//! * **3D-anchored lumped magnetic actuators** (`el_solenoid`, `el_voice_coil`): live plunger/body
//!   tracking from `Visual::Body` + `Snapshot::bodies`, glowing excitation coil rings, 3D schematic
//!   flux loops colored by `|B|`, and electromagnetic force arrows.
//! * **Panel cards**: `field_card_ui` (quantity, range, log scale, harmonic animation) and
//!   `filters_cards_ui` (field plane, flux lines, regions and mesh, vectors, streamlines, iso-surface,
//!   coils / probes / actuators, rendered volume) are drawn in the Results 3D scene panel.
//! * **3D hover field readout**: point-in-tet lookup for 3D FE domains and projected point-in-triangle
//!   lookup for 2D planar & axisymmetric domains.

use super::cfd3d::{CardAction, card_actions};
use super::render_panel::{self, MediaInput, VolumeUi};
use super::theme;
use super::view3d::{Mag3dField, Mag3dOpts};
use super::icons::views;
use super::viewkit::{self, UnitSel, fmt_unit, fmt2};
use eframe::egui::{self, Color32, RichText};
use omp::assemble::Visual;
use omp::cfd::viz::QField;
use omp::mag::viz::{
    Mag3dDomainViz, Mag3dFrame, Mag3dViz, MagCoil3dViz, MagDevice3dMeta, MagDeviceFrame, MagDeviceViz, MagDomainViz,
    MagFrame, MagRegionKind, MagViz,
};
use omp::render::export::VolumeChoice;
use omp::render::volume::{self, MagQuantity, TfShape};
use omp::run::Snapshot;
use std::collections::HashMap;
use std::f64::consts::{FRAC_PI_4, PI, TAU};
use std::sync::Mutex;
use omp_core::math::{v3_add as add, v3_cross as cross, v3_dot as dot, v3_norm as len, v3_scale as scale, v3_sub as sub};

/// Geometry and overlays contributed by magnetics to `View3D::DrawOpts`.
#[derive(Default)]
pub struct Mag3dOutput {
    pub surfaces: Vec<(Vec<[f64; 3]>, Vec<[u32; 3]>, Vec<Color32>, bool)>,
    pub meshes: Vec<(Vec<[f64; 3]>, Vec<[u32; 3]>, Vec<Color32>, Vec<[f64; 3]>)>,
    pub lines3d: Vec<([f64; 3], [f64; 3], Color32)>,
    pub polylines: Vec<(Vec<[f64; 3]>, Color32, f32)>,
    pub dots: Vec<([f64; 3], Color32, f32)>,
    pub arrows: Vec<([f64; 3], [f64; 3], Color32, bool)>,
    pub legend: Option<(String, f32, f32)>,
    pub bounds: Option<([f64; 3], [f64; 3])>,
    pub animating_harmonic: bool,
    /// scalar volume of the 3D domains for the Enhanced and Path traced presets
    pub media: Option<MediaInput>,
}

/// Scalar field displayed on 2D planar and 2D axisymmetric magnetic domains inside the 3D view.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug, Hash)]
pub enum Mag2dField3d {
    #[default]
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

impl Mag2dField3d {
    pub const ALL: [Mag2dField3d; 10] = [
        Mag2dField3d::BMag,
        Mag2dField3d::Bx,
        Mag2dField3d::By,
        Mag2dField3d::HMag,
        Mag2dField3d::Hx,
        Mag2dField3d::Hy,
        Mag2dField3d::Az,
        Mag2dField3d::JMag,
        Mag2dField3d::Loss,
        Mag2dField3d::Energy,
    ];

    pub fn name(self, axi: bool) -> &'static str {
        match self {
            Mag2dField3d::BMag => "flux density |B|",
            Mag2dField3d::Bx => {
                if axi {
                    "radial B_r"
                } else {
                    "flux density B_x"
                }
            }
            Mag2dField3d::By => {
                if axi {
                    "axial B_z"
                } else {
                    "flux density B_y"
                }
            }
            Mag2dField3d::HMag => "magnetic field |H|",
            Mag2dField3d::Hx => {
                if axi {
                    "radial H_r"
                } else {
                    "magnetic field H_x"
                }
            }
            Mag2dField3d::Hy => {
                if axi {
                    "axial H_z"
                } else {
                    "magnetic field H_y"
                }
            }
            Mag2dField3d::Az => {
                if axi {
                    "flux function r·A_φ"
                } else {
                    "vector potential A_z"
                }
            }
            Mag2dField3d::JMag => {
                if axi {
                    "current density |J_φ|"
                } else {
                    "current density |J_z|"
                }
            }
            Mag2dField3d::Loss => "loss density",
            Mag2dField3d::Energy => "energy density",
        }
    }

    pub fn unit(self, axi: bool) -> &'static str {
        match self {
            Mag2dField3d::BMag | Mag2dField3d::Bx | Mag2dField3d::By => "T",
            Mag2dField3d::HMag | Mag2dField3d::Hx | Mag2dField3d::Hy => "A/m",
            Mag2dField3d::Az => {
                if axi {
                    "Wb/(2π)"
                } else {
                    "Wb/m"
                }
            }
            Mag2dField3d::JMag => "A/m²",
            Mag2dField3d::Loss => "W/m³",
            Mag2dField3d::Energy => "J/m³",
        }
    }

    pub fn label(self, axi: bool) -> String {
        format!("{} [{}]", self.name(axi), self.unit(axi))
    }

    pub fn signed(self) -> bool {
        matches!(self, Mag2dField3d::Bx | Mag2dField3d::By | Mag2dField3d::Hx | Mag2dField3d::Hy | Mag2dField3d::Az)
    }

    pub fn tol(self) -> f64 {
        match self {
            Mag2dField3d::BMag | Mag2dField3d::Bx | Mag2dField3d::By | Mag2dField3d::Az | Mag2dField3d::Energy => 1e-12,
            Mag2dField3d::HMag | Mag2dField3d::Hx | Mag2dField3d::Hy | Mag2dField3d::JMag | Mag2dField3d::Loss => 1e-9,
        }
    }

    pub fn available(self, fr: &MagFrame) -> bool {
        match self {
            Mag2dField3d::BMag => !fr.b_mag.is_empty() || (!fr.bx.is_empty() && !fr.by.is_empty()),
            Mag2dField3d::Bx => !fr.bx.is_empty(),
            Mag2dField3d::By => !fr.by.is_empty(),
            Mag2dField3d::HMag => !fr.hx.is_empty() && !fr.hy.is_empty(),
            Mag2dField3d::Hx => !fr.hx.is_empty(),
            Mag2dField3d::Hy => !fr.hy.is_empty(),
            Mag2dField3d::Az => !fr.potential.is_empty(),
            Mag2dField3d::JMag => !fr.j_mag.is_empty(),
            Mag2dField3d::Loss => !fr.loss_density.is_empty(),
            Mag2dField3d::Energy => !fr.energy_density.is_empty(),
        }
    }
}

/// Magnetic quantity visualized on a 3D-anchored magnetic actuator/device (`el_solenoid`, `el_voice_coil`).
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug, Hash)]
pub enum MagDeviceQty3d {
    #[default]
    BMag,
    HMag,
    Flux,
    Current,
    Inductance,
    Force,
    Torque,
    Energy,
    CoreLoss,
    CopperLoss,
}

impl MagDeviceQty3d {
    pub const ALL: [MagDeviceQty3d; 10] = [
        MagDeviceQty3d::BMag,
        MagDeviceQty3d::HMag,
        MagDeviceQty3d::Flux,
        MagDeviceQty3d::Current,
        MagDeviceQty3d::Inductance,
        MagDeviceQty3d::Force,
        MagDeviceQty3d::Torque,
        MagDeviceQty3d::Energy,
        MagDeviceQty3d::CoreLoss,
        MagDeviceQty3d::CopperLoss,
    ];

    pub fn name(self) -> &'static str {
        match self {
            MagDeviceQty3d::BMag => "flux density |B|",
            MagDeviceQty3d::HMag => "magnetic field |H|",
            MagDeviceQty3d::Flux => "flux linkage ψ",
            MagDeviceQty3d::Current => "winding current I",
            MagDeviceQty3d::Inductance => "inductance L_d",
            MagDeviceQty3d::Force => "EM force F_em",
            MagDeviceQty3d::Torque => "EM torque T_em",
            MagDeviceQty3d::Energy => "magnetic energy W_m",
            MagDeviceQty3d::CoreLoss => "core loss P_core",
            MagDeviceQty3d::CopperLoss => "copper loss P_cu",
        }
    }

    pub fn unit(self) -> &'static str {
        match self {
            MagDeviceQty3d::BMag => "T",
            MagDeviceQty3d::HMag => "A/m",
            MagDeviceQty3d::Flux => "Wb",
            MagDeviceQty3d::Current => "A",
            MagDeviceQty3d::Inductance => "H",
            MagDeviceQty3d::Force => "N",
            MagDeviceQty3d::Torque => "N·m",
            MagDeviceQty3d::Energy => "J",
            MagDeviceQty3d::CoreLoss | MagDeviceQty3d::CopperLoss => "W",
        }
    }

    pub fn label(self) -> String {
        format!("{} [{}]", self.name(), self.unit())
    }

    pub fn signed(self) -> bool {
        matches!(self, MagDeviceQty3d::Flux | MagDeviceQty3d::Current | MagDeviceQty3d::Force | MagDeviceQty3d::Torque)
    }

    pub fn tol(self) -> f64 {
        match self {
            MagDeviceQty3d::BMag | MagDeviceQty3d::Flux | MagDeviceQty3d::Inductance | MagDeviceQty3d::Energy => 1e-12,
            MagDeviceQty3d::HMag
            | MagDeviceQty3d::Current
            | MagDeviceQty3d::Force
            | MagDeviceQty3d::Torque
            | MagDeviceQty3d::CoreLoss
            | MagDeviceQty3d::CopperLoss => 1e-9,
        }
    }

    pub fn eval(self, fr: &MagDeviceFrame) -> f64 {
        match self {
            MagDeviceQty3d::BMag => fr.b_t.abs(),
            MagDeviceQty3d::HMag => fr.h_am.abs(),
            MagDeviceQty3d::Flux => fr.flux_wb,
            MagDeviceQty3d::Current => fr.current_a,
            MagDeviceQty3d::Inductance => fr.inductance_h,
            MagDeviceQty3d::Force => fr.force_n,
            MagDeviceQty3d::Torque => fr.torque_nm,
            MagDeviceQty3d::Energy => fr.energy_j,
            MagDeviceQty3d::CoreLoss => fr.core_loss_w,
            MagDeviceQty3d::CopperLoss => fr.copper_loss_w,
        }
    }
}

/// Active magnetic `(component, quantity)` selected in the 3D Animation magnetics layer dropdown.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Mag3dSelection {
    Domain3d { comp: String, dom_idx: usize, field: Mag3dField },
    Domain2d { comp: String, axi: bool, field: Mag2dField3d },
    Device { comp: String, dev_idx: usize, qty: MagDeviceQty3d },
}

impl Mag3dSelection {
    fn comp(&self) -> &str {
        match self {
            Mag3dSelection::Domain3d { comp, .. }
            | Mag3dSelection::Domain2d { comp, .. }
            | Mag3dSelection::Device { comp, .. } => comp,
        }
    }

    fn short_label(&self) -> String {
        match self {
            Mag3dSelection::Domain3d { comp, field, .. } => format!("{comp} · {}", field.label()),
            Mag3dSelection::Domain2d { comp, axi, field } => format!("{comp} · {}", field.label(*axi)),
            Mag3dSelection::Device { comp, qty, .. } => format!("{comp} · {}", qty.label()),
        }
    }
}

#[derive(Clone)]
struct CatalogItem {
    sel: Mag3dSelection,
    label: String,
    unit: &'static str,
    peak: f64,
}

#[derive(Clone)]
struct CatalogComp {
    name: String,
    tag: &'static str,
    items: Vec<CatalogItem>,
}

struct MagCatalogCache {
    key: (usize, usize, usize, usize, usize, u64),
    comps: Vec<CatalogComp>,
}

/// Extracted boundary edge of a non-air region for 3D extrusion / revolution.
#[derive(Clone, Copy)]
struct NonAirEdge {
    n0: u32,
    n1: u32,
    elem: usize,
    kind: MagRegionKind,
    /// Owning element centroid in local 2D coordinates (for outward normal orientation).
    centroid: [f32; 2],
}

/// Per-domain cached topology derived once per result load.
struct DomainGeomCache {
    non_air_edges: Vec<NonAirEdge>,
    /// Boundary edges between any distinct regions (or outer boundary), with owning element index.
    all_boundary_edges: Vec<(u32, u32, usize)>,
    lo: [f32; 2],
    hi: [f32; 2],
}

/// Cached 3D tetrahedral mesh acceleration structure (domain AABB, per-tet AABBs, 8×8×8 spatial grid).
struct TetAccel {
    dlo: [f64; 3],
    dhi: [f64; 3],
    diag: f64,
    tet_aabb: Vec<[f32; 6]>,
    cells: Vec<Vec<u32>>,
}

const TET_GRID_N: usize = 8;

struct TetAccelCache {
    key: (usize, usize),
    domains: Vec<TetAccel>,
}

/// Persistent settings and derived caches for the 3D magnetics overlay.
pub struct MagOverlay3d {
    pub enabled: bool,
    pub field: Mag2dField3d,
    pub device_qty: MagDeviceQty3d,
    pub selection: Option<Mag3dSelection>,
    pub global_range: bool,
    pub show_plane: bool,
    pub plane_alpha: f32,
    pub hide_air: bool,
    pub show_contours: bool,
    pub n_contours: usize,
    pub show_vectors: bool,
    pub vector_h: bool,
    /// arrows across the longer side of a 2D domain (6 to 40)
    pub vector_density: usize,
    /// colour the field on a logarithmic scale (not for signed fields)
    pub log_scale: bool,
    /// fixed colour range in native units instead of the automatic one
    pub range_manual: bool,
    pub range_min: f64,
    pub range_max: f64,
    /// outlines of the regions of 2D domains
    pub show_outlines: bool,
    /// triangle edges of 2D domains
    pub show_mesh: bool,
    pub show_3d_geom: bool,
    pub animate_harmonic: bool,
    pub show_3d_coils: bool,
    pub show_3d_probes: bool,
    pub show_devices: bool,
    /// quantity of the volume drawn by the Enhanced and Path traced presets, and its transfer function
    pub live_q: MagQuantity,
    pub volume: VolumeUi,
    /// filter cards in the list, one bit per [`MagFilter`]
    added: u16,

    media_cache: Option<(u64, Option<MediaInput>)>,
    range_cache: Option<((usize, usize, Mag2dField3d), (f32, f32))>,
    pot_range_cache: Option<((usize, usize), (f32, f32))>,
    geom_cache: Option<((usize, usize), Vec<DomainGeomCache>)>,
    device_peak_cache: Option<((usize, usize), Vec<(f64, f64, f64)>)>,
    catalog_cache: Option<MagCatalogCache>,
    tet_accel_cache: Mutex<Option<TetAccelCache>>,
}

impl Default for MagOverlay3d {
    fn default() -> Self {
        Self {
            enabled: true,
            field: Mag2dField3d::BMag,
            device_qty: MagDeviceQty3d::BMag,
            selection: None,
            global_range: true,
            show_plane: true,
            plane_alpha: 0.85,
            hide_air: false,
            show_contours: true,
            n_contours: 14,
            show_vectors: false,
            vector_h: false,
            vector_density: 14,
            log_scale: false,
            range_manual: false,
            range_min: 0.0,
            range_max: 1.0,
            show_outlines: true,
            show_mesh: false,
            show_3d_geom: true,
            animate_harmonic: false,
            show_3d_coils: true,
            show_3d_probes: true,
            show_devices: true,
            live_q: MagQuantity::BMag,
            volume: VolumeUi::default(),
            added: 0,
            media_cache: None,
            range_cache: None,
            pot_range_cache: None,
            geom_cache: None,
            device_peak_cache: None,
            catalog_cache: None,
            tet_accel_cache: Mutex::new(None),
        }
    }
}

/// A magnetics filter that has its own card in the results inspector.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum MagFilter {
    Plane,
    Flux,
    Regions,
    Surface,
    Vectors,
    Streamlines,
    Iso,
    Devices,
    Volume,
}

impl MagFilter {
    const ALL: [MagFilter; 9] = [
        MagFilter::Plane,
        MagFilter::Flux,
        MagFilter::Regions,
        MagFilter::Surface,
        MagFilter::Vectors,
        MagFilter::Streamlines,
        MagFilter::Iso,
        MagFilter::Devices,
        MagFilter::Volume,
    ];

    fn label(self) -> &'static str {
        match self {
            MagFilter::Plane => "Field plane",
            MagFilter::Flux => "Flux lines",
            MagFilter::Regions => "Regions and mesh",
            MagFilter::Surface => "Surface heatmap",
            MagFilter::Vectors => "Magnetic vectors",
            MagFilter::Streamlines => "Flux streamlines",
            MagFilter::Iso => "Iso-surface |B|",
            MagFilter::Devices => "Coils, probes and actuators",
            MagFilter::Volume => "Rendered volume",
        }
    }

    fn salt(self) -> &'static str {
        match self {
            MagFilter::Plane => "r3d_mag_plane",
            MagFilter::Flux => "r3d_mag_flux",
            MagFilter::Regions => "r3d_mag_outline",
            MagFilter::Surface => "r3d_mag_surface",
            MagFilter::Vectors => "r3d_mag_vectors",
            MagFilter::Streamlines => "r3d_mag_stream",
            MagFilter::Iso => "r3d_mag_iso",
            MagFilter::Devices => "r3d_mag_devs",
            MagFilter::Volume => "r3d_mag_volume",
        }
    }
}

/// Which magnetics data a result has.
#[derive(Clone, Copy)]
struct MagOffers {
    planar: bool,
    solid: bool,
    devices: bool,
}

impl MagOffers {
    fn has(self, f: MagFilter) -> bool {
        match f {
            MagFilter::Plane | MagFilter::Flux | MagFilter::Regions => self.planar,
            MagFilter::Surface | MagFilter::Streamlines | MagFilter::Iso | MagFilter::Volume => self.solid,
            MagFilter::Vectors => self.planar || self.solid,
            MagFilter::Devices => self.devices,
        }
    }
}

/// Axis and position of a section plane (also used by the Geometry mesh view).
pub fn section_plane_ui(ui: &mut egui::Ui, axis: &mut usize, pos: &mut f32) {
    ui.horizontal(|ui| {
        ui.label("Axis");
        ui.selectable_value(axis, 0, "X");
        ui.selectable_value(axis, 1, "Y");
        ui.selectable_value(axis, 2, "Z");
    });
    ui.add(egui::Slider::new(pos, 0.02..=0.98).text("Position").max_decimals(2));
}

impl MagOverlay3d {
    /// Clears cached ranges and derived topology (call when switching case or model).
    pub fn reset(&mut self) {
        self.selection = None;
        self.range_cache = None;
        self.pot_range_cache = None;
        self.geom_cache = None;
        self.device_peak_cache = None;
        self.catalog_cache = None;
        self.media_cache = None;
        if let Ok(mut guard) = self.tet_accel_cache.lock() {
            *guard = None;
        }
    }

    /// True when the case has any magnetics overlay data (2D/axi FE domains, 3D FE domains,
    /// or 3D-anchored lumped magnetic actuators).
    pub fn has_data(mag: Option<&MagViz>, mag_3d: Option<&Mag3dViz>) -> bool {
        let has_3d = mag_3d.is_some_and(|m| m.domains.iter().any(|d| !d.frames.is_empty()));
        let has_2d_or_dev = mag.is_some_and(|m| {
            m.domains.iter().any(|d| !d.frames.is_empty())
                || m.devices.iter().any(|d| d.anchor_3d.is_some() && !d.frames.is_empty())
        });
        has_3d || has_2d_or_dev
    }

    /// True when a 3D FE domain quantity is the active selection (so `View3D::append_mag3d`
    /// owns the primary magnetic colorbar legend).
    pub fn prefers_3d_legend(&self) -> bool {
        matches!(self.selection, Some(Mag3dSelection::Domain3d { .. }))
    }

    /// Ensures the nonzero component/quantity catalog is up to date and reconciles `self.selection`.
    fn sync_catalog(&mut self, mag: Option<&MagViz>, mag_3d: Option<&Mag3dViz>, mut m3d_opts: Option<&mut Mag3dOpts>) {
        let key = catalog_key(mag, mag_3d);
        if self.catalog_cache.as_ref().is_none_or(|c| c.key != key) {
            let comps = build_catalog(mag, mag_3d);
            self.catalog_cache = Some(MagCatalogCache { key, comps });
        }
        let comps = &self.catalog_cache.as_ref().unwrap().comps;
        let valid =
            self.selection.as_ref().is_some_and(|sel| comps.iter().any(|c| c.items.iter().any(|it| &it.sel == sel)));
        if !valid {
            // Prefer |B| on the first available component, else the first nonzero quantity
            let pick = comps
                .iter()
                .flat_map(|c| c.items.iter())
                .find(|it| {
                    matches!(
                        it.sel,
                        Mag3dSelection::Domain3d { field: Mag3dField::BMag, .. }
                            | Mag3dSelection::Domain2d { field: Mag2dField3d::BMag, .. }
                            | Mag3dSelection::Device { qty: MagDeviceQty3d::BMag, .. }
                    )
                })
                .or_else(|| comps.iter().flat_map(|c| c.items.iter()).next())
                .map(|it| it.sel.clone());
            self.selection = pick;
        }
        if let Some(sel) = &self.selection {
            match sel {
                Mag3dSelection::Domain3d { dom_idx, field, .. } => {
                    if let Some(opts) = m3d_opts.as_deref_mut() {
                        opts.field = *field;
                        opts.active_domain = Some(*dom_idx);
                    }
                }
                Mag3dSelection::Domain2d { field, .. } => {
                    self.field = *field;
                }
                Mag3dSelection::Device { qty, .. } => {
                    self.device_qty = *qty;
                }
            }
        }
    }

    /// Main magnetics card of the 3D scene panel: the layer switch, the quantity (component and
    /// field), harmonic animation and the color scale of the 2D domains (range, log scale).
    /// `salt` is the card's id; `open` (the panel's pending focus) opens the card.
    pub fn field_card_ui(
        &mut self,
        ui: &mut egui::Ui,
        mag: Option<&MagViz>,
        mag_3d: Option<&Mag3dViz>,
        m3d_opts: &mut Mag3dOpts,
        salt: &str,
        open: bool,
    ) {
        if !Self::has_data(mag, mag_3d) {
            return;
        }
        if open {
            self.enabled = true;
            let oid = ui.make_persistent_id(salt).with("open");
            ui.ctx().data_mut(|d| d.insert_temp(oid, true));
        }
        self.sync_catalog(mag, mag_3d, Some(m3d_opts));
        let mut on = self.enabled;
        viewkit::filter_card(ui, salt, views::MAGNET, "Magnetic field", &mut on, true, |ui| {
            self.field_card_body(ui, mag, mag_3d, m3d_opts);
        });
        self.enabled = on;
    }

    fn field_card_body(
        &mut self,
        ui: &mut egui::Ui,
        mag: Option<&MagViz>,
        mag_3d: Option<&Mag3dViz>,
        m3d_opts: &mut Mag3dOpts,
    ) {
        // Nested menu: component, then its nonzero quantities
        let comps = self.catalog_cache.as_ref().map(|c| c.comps.clone()).unwrap_or_default();
        if !comps.is_empty() {
            let btn_text = self
                .selection
                .as_ref()
                .map(|s| format!("{} ▾", s.short_label()))
                .unwrap_or_else(|| "Select quantity ▾".into());
            let mut picked: Option<Mag3dSelection> = None;
            let ctx = ui.ctx().clone();
            ui.horizontal_wrapped(|ui| {
                ui.label("Color by");
                ui.menu_button(btn_text, |ui| {
                    ui.set_min_width(190.0);
                    for comp in &comps {
                        let comp_active = self.selection.as_ref().is_some_and(|s| s.comp() == comp.name);
                        let comp_lbl = if comp_active {
                            RichText::new(format!("● {} ({})", comp.name, comp.tag)).strong()
                        } else {
                            RichText::new(format!("{} ({})", comp.name, comp.tag))
                        };
                        ui.menu_button(comp_lbl, |ui| {
                            ui.set_min_width(185.0);
                            for item in &comp.items {
                                let active = self.selection.as_ref() == Some(&item.sel);
                                let us = UnitSel::get(&ctx, item.unit);
                                let tip = format!("peak {}", fmt_unit(us.v(item.peak), &us.shown));
                                if ui.selectable_label(active, &item.label).on_hover_text(tip).clicked() {
                                    picked = Some(item.sel.clone());
                                    ui.close();
                                }
                            }
                        });
                    }
                });
            });
            if let Some(sel) = picked {
                match &sel {
                    Mag3dSelection::Domain3d { dom_idx, field, .. } => {
                        m3d_opts.field = *field;
                        m3d_opts.active_domain = Some(*dom_idx);
                    }
                    Mag3dSelection::Domain2d { field, .. } => self.field = *field,
                    Mag3dSelection::Device { qty, .. } => self.device_qty = *qty,
                }
                if self.selection.as_ref() != Some(&sel) {
                    self.range_manual = false;
                }
                self.selection = Some(sel);
            }
        }

        let has_3d = mag_3d.is_some_and(|m| m.domains.iter().any(|d| !d.frames.is_empty()));
        let has_2d = mag.is_some_and(|m| m.domains.iter().any(|d| !d.frames.is_empty()));
        if !(has_3d || has_2d) {
            return;
        }

        ui.checkbox(&mut self.global_range, "Global color range")
            .on_hover_text("Fix the field color scale across all frames instead of auto-ranging per frame");
        m3d_opts.global_range = self.global_range;

        let fr0_3d = mag_3d
            .and_then(|m| m3d_opts.active_domain.and_then(|i| m.domains.get(i)).or_else(|| m.domains.first()))
            .and_then(|d| d.frames.first());
        let has_harm_3d = fr0_3d.is_some_and(|fr| {
            fr.freq.is_some() && (!fr.bx_im.is_empty() || !fr.by_im.is_empty() || !fr.bz_im.is_empty())
        });
        if has_harm_3d || mag.is_some_and(has_harmonic_2d) {
            ui.checkbox(&mut self.animate_harmonic, "Animate harmonic phase (AC)");
        }
        m3d_opts.animate_harmonic = self.animate_harmonic;

        // Color scale of the 2D domains: logarithmic and fixed range
        let sel_2d = match &self.selection {
            Some(Mag3dSelection::Domain2d { field, axi, .. }) => Some((*field, *axi)),
            _ => None,
        };
        if let Some((field, axi)) = sel_2d {
            if !field.signed() {
                ui.checkbox(&mut self.log_scale, "Logarithmic scale")
                    .on_hover_text("Color the field on a logarithmic scale, from 1e-4 of the maximum");
            }
            let peak = self
                .catalog_cache
                .as_ref()
                .and_then(|c| c.comps.iter().flat_map(|c| c.items.iter()).find(|it| Some(&it.sel) == self.selection.as_ref()))
                .map(|it| it.peak)
                .unwrap_or(1.0);
            if ui.checkbox(&mut self.range_manual, "Fixed color range").changed()
                && self.range_manual
                && self.range_max <= self.range_min
            {
                self.range_min = if field.signed() { -peak } else { 0.0 };
                self.range_max = peak;
            }
            if self.range_manual {
                let us = UnitSel::get(ui.ctx(), field.unit(axi));
                let scale = us.v(1.0);
                let scale = if scale.is_finite() && scale.abs() > 1e-30 { scale } else { 1.0 };
                let (mut lo, mut hi) = (self.range_min * scale, self.range_max * scale);
                render_panel::range_row(ui, &mut lo, &mut hi, &us.shown);
                self.range_min = lo / scale;
                self.range_max = hi / scale;
            }
        }
    }

    /// Section cut card for 3D FE domains (slice plane axis, position and opacity); shown only
    /// when the case has 3D magnetics frames. `open` opens the card.
    pub fn section_card_ui(
        &mut self,
        ui: &mut egui::Ui,
        _mag: Option<&MagViz>,
        mag_3d: Option<&Mag3dViz>,
        m3d_opts: &mut Mag3dOpts,
        open: bool,
    ) {
        if !mag_3d.is_some_and(|m| m.domains.iter().any(|d| !d.frames.is_empty())) {
            return;
        }
        let salt = "r3d_card_section";
        if open {
            let oid = ui.make_persistent_id(salt).with("open");
            ui.ctx().data_mut(|d| d.insert_temp(oid, true));
        }
        let mut on = m3d_opts.show_slice;
        viewkit::filter_card(ui, salt, views::SECTION, "Section cut", &mut on, false, |ui| {
            section_plane_ui(ui, &mut m3d_opts.slice_axis, &mut m3d_opts.slice_pos);
            viewkit::opacity_slider(ui, &mut m3d_opts.slice_alpha, "Opacity");
        });
        m3d_opts.show_slice = on;
    }

    /// Whether the filter draws something now.
    fn filter_active(&self, f: MagFilter, m3d: &Mag3dOpts, offers: MagOffers) -> bool {
        match f {
            MagFilter::Plane => self.show_plane,
            MagFilter::Flux => self.show_contours,
            MagFilter::Regions => self.show_outlines || self.show_mesh,
            MagFilter::Surface => m3d.show_surface,
            MagFilter::Vectors if offers.solid => m3d.show_vectors,
            MagFilter::Vectors => self.show_vectors,
            MagFilter::Streamlines => m3d.show_streamlines,
            MagFilter::Iso => m3d.show_isosurface,
            MagFilter::Devices => self.show_3d_coils || self.show_3d_probes || self.show_devices,
            MagFilter::Volume => self.volume.on,
        }
    }

    /// Switches a filter on or off without changing its settings.
    fn set_filter(&mut self, f: MagFilter, on: bool, m3d: &mut Mag3dOpts) {
        match f {
            MagFilter::Plane => self.show_plane = on,
            MagFilter::Flux => self.show_contours = on,
            MagFilter::Regions => {
                self.show_outlines = on;
                self.show_mesh = false;
            }
            MagFilter::Surface => m3d.show_surface = on,
            MagFilter::Vectors => {
                self.show_vectors = on;
                m3d.show_vectors = on;
            }
            MagFilter::Streamlines => m3d.show_streamlines = on,
            MagFilter::Iso => m3d.show_isosurface = on,
            MagFilter::Devices => {
                self.show_3d_coils = on;
                self.show_3d_probes = on;
                self.show_devices = on;
            }
            MagFilter::Volume => self.volume.on = on,
        }
    }

    /// Default settings of one filter; whether it is on stays as it is.
    fn reset_filter(&mut self, f: MagFilter, m3d: &mut Mag3dOpts) {
        let d = MagOverlay3d::default();
        let o = Mag3dOpts::default();
        match f {
            MagFilter::Plane => {
                self.plane_alpha = d.plane_alpha;
                self.hide_air = d.hide_air;
                self.show_3d_geom = d.show_3d_geom;
            }
            MagFilter::Flux => self.n_contours = d.n_contours,
            MagFilter::Regions | MagFilter::Devices => {}
            MagFilter::Surface => m3d.skip_air_surface = o.skip_air_surface,
            MagFilter::Vectors => {
                self.vector_h = d.vector_h;
                self.vector_density = d.vector_density;
                m3d.vector_h = o.vector_h;
                m3d.max_vectors = o.max_vectors;
            }
            MagFilter::Streamlines => m3d.n_streamlines = o.n_streamlines,
            MagFilter::Iso => {
                m3d.iso_levels = o.iso_levels;
                m3d.iso_alpha = o.iso_alpha;
            }
            MagFilter::Volume => {
                let on = self.volume.on;
                self.volume = d.volume;
                self.volume.on = on;
                self.live_q = d.live_q;
            }
        }
    }

    /// Whether the card of a filter is listed: added from the menu or drawing something.
    fn card_listed(&mut self, f: MagFilter, m3d: &Mag3dOpts, offers: MagOffers) -> bool {
        if self.filter_active(f, m3d, offers) {
            self.added |= 1 << f as u16;
        }
        self.added & (1 << f as u16) != 0
    }

    fn apply_card_action(&mut self, f: MagFilter, action: Option<CardAction>, m3d: &mut Mag3dOpts) {
        match action {
            Some(CardAction::Reset) => self.reset_filter(f, m3d),
            Some(CardAction::Remove) => {
                self.set_filter(f, false, m3d);
                self.reset_filter(f, m3d);
                self.added &= !(1 << f as u16);
            }
            None => {}
        }
    }

    /// "Add filter" menu listing the magnetics filters of this result that have no card yet.
    fn add_filter_menu(&mut self, ui: &mut egui::Ui, m3d: &mut Mag3dOpts, offers: MagOffers) {
        let missing: Vec<MagFilter> = MagFilter::ALL
            .into_iter()
            .filter(|f| offers.has(*f) && !self.card_listed(*f, m3d, offers))
            .collect();
        let mut chosen = None;
        ui.add_enabled_ui(!missing.is_empty(), |ui| {
            ui.menu_button("+ Add magnetics filter", |ui| {
                for f in &missing {
                    if ui.button(f.label()).clicked() {
                        chosen = Some(*f);
                        ui.close();
                    }
                }
            })
            .response
            .on_disabled_hover_text("Every magnetics filter of this result is already listed");
        });
        if let Some(f) = chosen {
            self.added |= 1 << f as u16;
            self.set_filter(f, true, m3d);
            let oid = ui.make_persistent_id(f.salt()).with("open");
            ui.ctx().data_mut(|d| d.insert_temp(oid, true));
        }
    }

    /// Filter cards for the magnetics layer of the 3D scene panel: field plane or surface, flux
    /// lines, vectors, region outlines and mesh, streamlines, iso-surface, coils, probes and
    /// actuators, and the rendered volume. The slice plane of 3D domains is the panel's section cut.
    pub fn filters_cards_ui(
        &mut self,
        ui: &mut egui::Ui,
        mag: Option<&MagViz>,
        mag_3d: Option<&Mag3dViz>,
        m3d_opts: &mut Mag3dOpts,
        card_gap: f32,
    ) {
        if !Self::has_data(mag, mag_3d) || !self.enabled {
            return;
        }
        let has_3d = mag_3d.is_some_and(|m| m.domains.iter().any(|d| !d.frames.is_empty()));
        let has_2d = mag.is_some_and(|m| m.domains.iter().any(|d| !d.frames.is_empty()));
        let has_devs = mag.is_some_and(|m| m.devices.iter().any(|d| d.anchor_3d.is_some() && !d.frames.is_empty()));
        let has_coils = mag_3d.is_some_and(|m3| m3.domains.iter().any(|d| !d.coils.is_empty()));
        let has_probes = mag_3d.is_some_and(|m3| m3.domains.iter().any(|d| !d.probes.is_empty()))
            || mag.is_some_and(|m| m.domains.iter().any(|d| !d.probes.is_empty()));

        let offers = MagOffers { planar: has_2d, solid: has_3d, devices: has_coils || has_probes || has_devs };
        self.add_filter_menu(ui, m3d_opts, offers);
        ui.add_space(card_gap);

        if has_2d && self.card_listed(MagFilter::Plane, m3d_opts, offers) {
            let mut action = None;
            let mut on = self.show_plane;
            viewkit::filter_card(ui, "r3d_mag_plane", views::SLICE_SQUARE, "Field plane", &mut on, false, |ui| {
                card_actions(ui, &mut action);
                viewkit::opacity_slider(ui, &mut self.plane_alpha, "Opacity");
                ui.checkbox(&mut self.hide_air, "Hide air region");
                ui.checkbox(&mut self.show_3d_geom, "3D region geometry").on_hover_text(
                    "Extrude 2D planar regions along depth, or revolve axisymmetric regions into a 270° cutaway shell",
                );
            });
            self.show_plane = on;
            self.apply_card_action(MagFilter::Plane, action, m3d_opts);
            ui.add_space(card_gap);
        }

        if has_2d && self.card_listed(MagFilter::Flux, m3d_opts, offers) {
            let mut action = None;
            let mut on = self.show_contours;
            viewkit::filter_card(ui, "r3d_mag_flux", views::ISO, "Flux lines", &mut on, false, |ui| {
                card_actions(ui, &mut action);
                ui.add(egui::Slider::new(&mut self.n_contours, 4..=48).text("Levels"));
            });
            self.show_contours = on;
            self.apply_card_action(MagFilter::Flux, action, m3d_opts);
            ui.add_space(card_gap);
        }

        if has_2d && self.card_listed(MagFilter::Regions, m3d_opts, offers) {
            let mut action = None;
            let mut on = self.show_outlines || self.show_mesh;
            if viewkit::filter_card(ui, "r3d_mag_outline", views::SURFACE, "Regions and mesh", &mut on, false, |ui| {
                card_actions(ui, &mut action);
                ui.checkbox(&mut self.show_outlines, "Region outlines");
                ui.checkbox(&mut self.show_mesh, "Triangle mesh");
            }) {
                self.show_outlines = on;
                self.show_mesh = false;
            }
            self.apply_card_action(MagFilter::Regions, action, m3d_opts);
            ui.add_space(card_gap);
        }

        if has_3d && self.card_listed(MagFilter::Surface, m3d_opts, offers) {
            let mut action = None;
            let mut on = m3d_opts.show_surface;
            viewkit::filter_card(ui, "r3d_mag_surface", views::SURFACE, "Surface heatmap", &mut on, false, |ui| {
                card_actions(ui, &mut action);
                ui.checkbox(&mut m3d_opts.skip_air_surface, "Hide outer air boundary");
            });
            m3d_opts.show_surface = on;
            self.apply_card_action(MagFilter::Surface, action, m3d_opts);
            ui.add_space(card_gap);
        }

        if (has_2d || has_3d) && self.card_listed(MagFilter::Vectors, m3d_opts, offers) {
            let mut action = None;
            let mut on = if has_3d { m3d_opts.show_vectors } else { self.show_vectors };
            viewkit::filter_card(ui, "r3d_mag_vectors", views::VECTOR, "Magnetic vectors", &mut on, false, |ui| {
                card_actions(ui, &mut action);
                ui.horizontal(|ui| {
                    ui.label("Vector");
                    ui.selectable_value(&mut self.vector_h, false, "B");
                    ui.selectable_value(&mut self.vector_h, true, "H");
                });
                if has_2d {
                    ui.add(egui::Slider::new(&mut self.vector_density, 6..=40).text("Density (2D)"));
                }
                if has_3d {
                    ui.add(egui::Slider::new(&mut m3d_opts.max_vectors, 10..=400).text("Arrows (3D)"));
                }
            });
            self.show_vectors = on;
            m3d_opts.show_vectors = self.show_vectors;
            m3d_opts.vector_h = self.vector_h;
            self.apply_card_action(MagFilter::Vectors, action, m3d_opts);
            ui.add_space(card_gap);
        }

        if has_3d && self.card_listed(MagFilter::Streamlines, m3d_opts, offers) {
            let mut action = None;
            let mut on = m3d_opts.show_streamlines;
            viewkit::filter_card(ui, "r3d_mag_stream", views::STREAM, "Flux streamlines", &mut on, false, |ui| {
                card_actions(ui, &mut action);
                ui.add(egui::Slider::new(&mut m3d_opts.n_streamlines, 6..=96).text("Seeds"));
            });
            m3d_opts.show_streamlines = on;
            self.apply_card_action(MagFilter::Streamlines, action, m3d_opts);
            ui.add_space(card_gap);
        }

        if has_3d && self.card_listed(MagFilter::Iso, m3d_opts, offers) {
            let mut action = None;
            let mut on = m3d_opts.show_isosurface;
            viewkit::filter_card(ui, "r3d_mag_iso", views::ISO, "Iso-surface |B|", &mut on, false, |ui| {
                card_actions(ui, &mut action);
                ui.add(egui::Slider::new(&mut m3d_opts.iso_levels, 2..=10).text("Levels"))
                    .on_hover_text("Number of nested |B| contour surfaces colored by field value");
                viewkit::opacity_slider(ui, &mut m3d_opts.iso_alpha, "Opacity");
            });
            m3d_opts.show_isosurface = on;
            self.apply_card_action(MagFilter::Iso, action, m3d_opts);
            ui.add_space(card_gap);
        }

        if offers.devices && self.card_listed(MagFilter::Devices, m3d_opts, offers) {
            let mut action = None;
            let mut on = (has_coils && self.show_3d_coils)
                || (has_probes && self.show_3d_probes)
                || (has_devs && self.show_devices);
            if viewkit::filter_card(ui, "r3d_mag_devs", views::TARGET, "Coils, probes and actuators", &mut on, false, |ui| {
                card_actions(ui, &mut action);
                if has_coils {
                    ui.checkbox(&mut self.show_3d_coils, "Coils");
                }
                if has_probes {
                    ui.checkbox(&mut self.show_3d_probes, "Field probes");
                }
                if has_devs {
                    ui.checkbox(&mut self.show_devices, "Actuators (coil, flux, force)");
                }
            }) {
                self.show_3d_coils = on;
                self.show_3d_probes = on;
                self.show_devices = on;
            }
            self.apply_card_action(MagFilter::Devices, action, m3d_opts);
            ui.add_space(card_gap);
        }

        if has_3d && self.card_listed(MagFilter::Volume, m3d_opts, offers) {
            let mut action = None;
            let mut on = self.volume.on;
            let toggled = viewkit::filter_card(ui, "r3d_mag_volume", views::FIELD, "Rendered volume", &mut on, false, |ui| {
                card_actions(ui, &mut action);
                ui.label(RichText::new("Translucent volume for the Enhanced and Path traced presets.").small().weak());
                ui.horizontal_wrapped(|ui| {
                    ui.label("Field");
                    egui::ComboBox::from_id_salt("mag3d_live_q")
                        .selected_text(self.live_q.label())
                        .width(130.0)
                        .show_ui(ui, |ui| {
                            for q in [MagQuantity::BMag, MagQuantity::HMag, MagQuantity::JMag] {
                                ui.selectable_value(&mut self.live_q, q, q.label());
                            }
                        });
                });
                let unit = self
                    .live_q
                    .label()
                    .split_once('[')
                    .map(|(_, u)| u.trim_end_matches(']').to_string())
                    .unwrap_or_default();
                self.volume.ui(ui, "mag3d_tf", TfShape::Magnitude, &unit);
            });
            if toggled {
                self.volume.on = on;
            }
            self.apply_card_action(MagFilter::Volume, action, m3d_opts);
            ui.add_space(card_gap);
        }
    }

    /// Generates all 3D magnetics surfaces, revolved meshes, contours, vectors, coils, probes,
    /// actuator overlays, legend, and scene bounds for `frame_idx`.
    pub fn frame(
        &mut self,
        mag: Option<&MagViz>,
        mag_3d: Option<&Mag3dViz>,
        frame_idx: usize,
        visuals: &[Visual],
        snap: &Snapshot,
        cm: &dyn Fn(f32) -> Color32,
        dark: bool,
        ui_time: f64,
    ) -> Mag3dOutput {
        let mut out = Mag3dOutput::default();
        if !self.enabled || !Self::has_data(mag, mag_3d) {
            return out;
        }
        self.sync_catalog(mag, mag_3d, None);
        let prefer_3d_legend = self.prefers_3d_legend();
        let prefer_dev_legend = matches!(self.selection, Some(Mag3dSelection::Device { .. }));

        let has_chrono_visuals = visuals.iter().any(|v| matches!(v, Visual::Body { .. } | Visual::Mesh { .. }));

        // 1 & 2. 2D planar and 2D axisymmetric FE domains
        if let Some(m) = mag
            && m.domains.iter().any(|d| !d.frames.is_empty())
        {
            self.ensure_geom_cache(m);
            let active_field = m
                .domains
                .iter()
                .find_map(|d| d.frames.get(frame_idx).or_else(|| d.frames.last()))
                .map(|fr| if self.field.available(fr) { self.field } else { Mag2dField3d::BMag })
                .unwrap_or(Mag2dField3d::BMag);
            let (lo, hi) = self.domain_range(m, active_field, frame_idx);
            let sel_is_2d = matches!(self.selection, Some(Mag3dSelection::Domain2d { .. }));
            let (lo, hi) = if sel_is_2d && self.range_manual && self.range_max > self.range_min {
                (self.range_min as f32, self.range_max as f32)
            } else {
                (lo, hi)
            };
            let (p_lo, p_hi) = self.potential_range(m, frame_idx);
            let any_axi = m.domains.iter().any(|d| d.axisymmetric && !d.frames.is_empty());

            for (di, d) in m.domains.iter().enumerate() {
                let Some(fr) = d.frames.get(frame_idx).or_else(|| d.frames.last()) else {
                    continue;
                };
                if d.nodes.is_empty() || d.tris.is_empty() {
                    continue;
                }
                let phase = harmonic_phase(fr, self.animate_harmonic, ui_time);
                if phase.is_some() {
                    out.animating_harmonic = true;
                }
                let gc = self.geom_cache.as_ref().and_then(|(_, v)| v.get(di));
                if d.axisymmetric {
                    self.emit_axi_domain(&mut out, d, fr, gc, active_field, (lo, hi), (p_lo, p_hi), phase, cm, dark);
                } else {
                    self.emit_planar_domain(
                        &mut out,
                        d,
                        fr,
                        gc,
                        active_field,
                        (lo, hi),
                        (p_lo, p_hi),
                        phase,
                        has_chrono_visuals,
                        cm,
                        dark,
                    );
                }
            }

            if !prefer_3d_legend && !prefer_dev_legend && out.legend.is_none() && (self.show_plane || self.show_3d_geom)
            {
                let lbl = if let Some(Mag3dSelection::Domain2d { comp, axi, field }) = &self.selection {
                    format!("{comp} · {}", field.label(*axi))
                } else {
                    active_field.label(any_axi)
                };
                out.legend = Some((lbl, lo, hi));
            }
        }

        // 3. 3D FE domain coils & probes
        if let Some(m3) = mag_3d {
            for dom in &m3.domains {
                if self.show_3d_coils {
                    for coil in &dom.coils {
                        emit_3d_coil(&mut out, coil, dark);
                    }
                }
                if self.show_3d_probes && !dom.probes.is_empty() {
                    let diag = domain_3d_diag(dom);
                    let s = (0.025 * diag).clamp(1e-3, 0.2);
                    let gold = theme::vp_select(dark);
                    let cross_col = theme::iface_active(dark);
                    for pr in &dom.probes {
                        let p = pr.pos;
                        out.dots.push((p, gold, 8.0));
                        out.lines3d.push(([p[0] - s, p[1], p[2]], [p[0] + s, p[1], p[2]], cross_col));
                        out.lines3d.push(([p[0], p[1] - s, p[2]], [p[0], p[1] + s, p[2]], cross_col));
                        out.lines3d.push(([p[0], p[1], p[2] - s], [p[0], p[1], p[2] + s], cross_col));
                        expand_bounds(&mut out.bounds, p);
                    }
                }
            }
        }

        // 4. 3D-anchored lumped magnetic actuators (solenoids, voice coils)
        if self.show_devices
            && let Some(m) = mag
        {
            let has_anchored = m.devices.iter().any(|d| d.anchor_3d.is_some() && !d.frames.is_empty());
            if has_anchored {
                self.ensure_device_peaks(m);
                let active_dev_idx = match &self.selection {
                    Some(Mag3dSelection::Device { dev_idx, .. }) => Some(*dev_idx),
                    _ => None,
                };
                let qty = self.device_qty;
                let mut legend_dev: Option<(String, f32, f32)> = None;
                for (di, dev) in m.devices.iter().enumerate() {
                    let Some(meta) = &dev.anchor_3d else { continue };
                    let Some(fr) = dev.frames.get(frame_idx).or_else(|| dev.frames.last()) else {
                        continue;
                    };
                    let peaks = self.device_peak_cache.as_ref().and_then(|(_, v)| v.get(di).copied()).unwrap_or((
                        fr.b_t.abs(),
                        fr.current_a.abs(),
                        fr.force_n.abs(),
                    ));
                    let (q_lo, q_hi) = device_qty_range(dev, qty);
                    emit_anchored_device(&mut out, dev, meta, fr, peaks, qty, (q_lo, q_hi), visuals, snap, cm, dark);
                    if (active_dev_idx == Some(di) || (active_dev_idx.is_none() && legend_dev.is_none()))
                        && (q_hi - q_lo) > 1e-12
                    {
                        legend_dev = Some((format!("{} · {}", dev.comp, qty.label()), q_lo as f32, q_hi as f32));
                    }
                }
                if !prefer_3d_legend && (prefer_dev_legend || out.legend.is_none()) && legend_dev.is_some() {
                    out.legend = legend_dev;
                }
            }
        }

        if has_3d_media(mag_3d) && self.volume.on && render_panel::volume_wanted() {
            out.media = mag_3d.and_then(|m| self.volume_media(m, frame_idx));
        } else {
            self.media_cache = None;
        }
        out
    }

    /// The scalar volume of the 3D domains in frame `frame_idx` for the traced presets (rebuilt when the frame, the quantity or
    /// the transfer function change).
    fn volume_media(&mut self, viz: &Mag3dViz, frame_idx: usize) -> Option<MediaInput> {
        let shape = TfShape::Magnitude;
        self.volume.follow(shape);
        let key = super::viewkit::hash_value(&(
            viz.domains.as_ptr() as usize,
            viz.domains.len(),
            frame_idx,
            self.live_q as u8,
            self.volume.key(shape),
        ));
        if let Some((k, m)) = &self.media_cache
            && *k == key
        {
            return m.clone();
        }
        let setting = self.volume.setting(VolumeChoice::Mag(self.live_q), shape);
        let media = volume::mag_volume(viz, frame_idx, self.live_q, 128)
            .and_then(|g| render_panel::media_from_grid(g, shape, &setting).ok());
        let out = media.map(|m| MediaInput { media: std::sync::Arc::new(m), setting, key });
        self.media_cache = Some((key, out.clone()));
        out
    }

    /// Hover field readout for a 3D world point across 3D FE domains and 2D planar / axisymmetric domains.
    pub fn readout(
        &self,
        mag: Option<&MagViz>,
        mag_3d: Option<&Mag3dViz>,
        frame_idx: usize,
        world_pt: [f64; 3],
        ui_time: f64,
    ) -> Option<String> {
        if !self.enabled || !world_pt.iter().all(|v| v.is_finite()) {
            return None;
        }

        // 1. 3D tetrahedral FE domains (using cached domain AABB + spatial grid to avoid O(N_tet) per hover)
        if let Some(m3) = mag_3d {
            let key = (m3.domains.as_ptr() as usize, m3.domains.len());
            if let Ok(mut guard) = self.tet_accel_cache.lock() {
                if guard.as_ref().is_none_or(|c| c.key != key) {
                    let domains = m3.domains.iter().map(build_tet_accel).collect();
                    *guard = Some(TetAccelCache { key, domains });
                }
                if let Some(cache) = guard.as_ref() {
                    for (dom, accel) in m3.domains.iter().zip(&cache.domains) {
                        if let Some(text) =
                            readout_3d_domain(dom, accel, frame_idx, world_pt, self.animate_harmonic, ui_time)
                        {
                            return Some(text);
                        }
                    }
                }
            }
        }

        // 2. 2D planar & axisymmetric FE domains
        if let Some(m) = mag {
            // Prefer exact planar hit closest to the plane, or axisymmetric hit
            let mut best: Option<(f64, String)> = None;
            for d in &m.domains {
                if let Some((dist, text)) = readout_2d_domain(d, frame_idx, world_pt, self.animate_harmonic, ui_time)
                    && best.as_ref().is_none_or(|(bd, _)| dist < *bd)
                {
                    best = Some((dist, text));
                }
            }
            if let Some((_, text)) = best {
                return Some(text);
            }
        }

        None
    }

    // ---- caches ---------------------------------------------------------------------------------

    fn ensure_geom_cache(&mut self, mag: &MagViz) {
        let key = (mag.domains.as_ptr() as usize, mag.domains.len());
        if self.geom_cache.as_ref().is_some_and(|(k, _)| *k == key) {
            return;
        }
        let mut per_dom = Vec::with_capacity(mag.domains.len());
        for d in &mag.domains {
            per_dom.push(build_domain_geom_cache(d));
        }
        self.geom_cache = Some((key, per_dom));
    }

    fn ensure_device_peaks(&mut self, mag: &MagViz) {
        let key = (mag.devices.as_ptr() as usize, mag.devices.len());
        if self.device_peak_cache.as_ref().is_some_and(|(k, _)| *k == key) {
            return;
        }
        let peaks: Vec<(f64, f64, f64)> = mag
            .devices
            .iter()
            .map(|dev| {
                let (mut mb, mut mi, mut mf) = (0.0f64, 0.0f64, 0.0f64);
                for fr in &dev.frames {
                    if fr.b_t.is_finite() {
                        mb = mb.max(fr.b_t.abs());
                    }
                    if fr.current_a.is_finite() {
                        mi = mi.max(fr.current_a.abs());
                    }
                    if fr.force_n.is_finite() {
                        mf = mf.max(fr.force_n.abs());
                    }
                }
                (mb, mi, mf)
            })
            .collect();
        self.device_peak_cache = Some((key, peaks));
    }

    fn domain_range(&mut self, mag: &MagViz, field: Mag2dField3d, frame_idx: usize) -> (f32, f32) {
        if self.global_range {
            let key = (mag.domains.as_ptr() as usize, mag.domains.len(), field);
            if let Some((k, rng)) = self.range_cache
                && k == key
            {
                return rng;
            }
            let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
            for d in &mag.domains {
                for fr in &d.frames {
                    let (a, b) = frame_field_range(d, fr, field);
                    lo = lo.min(a);
                    hi = hi.max(b);
                }
            }
            let rng = finalize_range(lo, hi, field.signed());
            self.range_cache = Some((key, rng));
            rng
        } else {
            let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
            for d in &mag.domains {
                if let Some(fr) = d.frames.get(frame_idx).or_else(|| d.frames.last()) {
                    let (a, b) = frame_field_range(d, fr, field);
                    lo = lo.min(a);
                    hi = hi.max(b);
                }
            }
            finalize_range(lo, hi, field.signed())
        }
    }

    fn potential_range(&mut self, mag: &MagViz, frame_idx: usize) -> (f32, f32) {
        if self.global_range {
            let key = (mag.domains.as_ptr() as usize, mag.domains.len());
            if let Some((k, rng)) = self.pot_range_cache
                && k == key
            {
                return rng;
            }
            let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
            for d in &mag.domains {
                for fr in &d.frames {
                    let (a, b) = frame_field_range(d, fr, Mag2dField3d::Az);
                    lo = lo.min(a);
                    hi = hi.max(b);
                }
            }
            let rng = if lo.is_finite() && hi > lo { (lo, hi) } else { (-1.0, 1.0) };
            self.pot_range_cache = Some((key, rng));
            rng
        } else {
            let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
            for d in &mag.domains {
                if let Some(fr) = d.frames.get(frame_idx).or_else(|| d.frames.last()) {
                    let (a, b) = frame_field_range(d, fr, Mag2dField3d::Az);
                    lo = lo.min(a);
                    hi = hi.max(b);
                }
            }
            if lo.is_finite() && hi > lo { (lo, hi) } else { (-1.0, 1.0) }
        }
    }

    // ---- 2D Planar domain -----------------------------------------------------------------------

    fn emit_planar_domain(
        &self,
        out: &mut Mag3dOutput,
        d: &MagDomainViz,
        fr: &MagFrame,
        gc: Option<&DomainGeomCache>,
        field: Mag2dField3d,
        (lo, hi): (f32, f32),
        (p_lo, p_hi): (f32, f32),
        phase: Option<(f32, f32)>,
        has_chrono_visuals: bool,
        cm: &dyn Fn(f32) -> Color32,
        dark: bool,
    ) {
        let (u, v, w) = ortho_basis(d.axis);
        let origin = d.origin;
        let mdir = motion_dir_2d(d);
        let has_motion = fr.rotor_angle.abs() > 1e-12 || fr.translation.abs() > 1e-12;
        let map_p = |p: [f32; 2], z_off: f64| -> [f64; 3] {
            let x = p[0] as f64;
            let y = p[1] as f64;
            [
                origin[0] + x * u[0] + y * v[0] + z_off * w[0],
                origin[1] + x * u[1] + y * v[1] + z_off * w[1],
                origin[2] + x * u[2] + y * v[2] + z_off * w[2],
            ]
        };

        let (dlo, dhi) = gc.map(|g| (g.lo, g.hi)).unwrap_or_else(|| nodes_bbox(&d.nodes));
        let ext = ((dhi[0] - dlo[0]).max(dhi[1] - dlo[1]) as f64).max(1e-4);
        let hz = if self.show_3d_geom && d.depth > 1e-6 { 0.5 * d.depth } else { 0.0 };

        // Bounds (include extruded depth and any linear mover translation)
        for &sx in &[dlo[0], dhi[0]] {
            for &sy in &[dlo[1], dhi[1]] {
                expand_bounds(&mut out.bounds, map_p([sx, sy], -hz));
                expand_bounds(&mut out.bounds, map_p([sx, sy], hz));
                if has_motion && fr.translation.abs() > 1e-12 {
                    let tx = sx + (fr.translation as f32) * mdir[0];
                    let ty = sy + (fr.translation as f32) * mdir[1];
                    expand_bounds(&mut out.bounds, map_p([tx, ty], -hz));
                    expand_bounds(&mut out.bounds, map_p([tx, ty], hz));
                }
            }
        }

        let log_on = self.log_scale && !field.signed();
        let alpha_u8 = (self.plane_alpha.clamp(0.05, 1.0) * 255.0).round() as u8;
        let cm_a = |val: f32, a: u8| -> Color32 {
            let t = if val.is_finite() { scale_t(val, lo, hi, log_on) } else { 0.0 };
            with_alpha(cm(t), a)
        };

        // 1. Field slice plane
        if self.show_plane {
            let mut verts = Vec::with_capacity(d.tris.len() * 3);
            let mut tris = Vec::with_capacity(d.tris.len());
            let mut cols = Vec::with_capacity(d.tris.len() * 3);
            let nodal_az = field == Mag2dField3d::Az && fr.potential.len() >= d.nodes.len();

            for (ei, tri) in d.tris.iter().enumerate() {
                let rid = d.elem_region.get(ei).copied().unwrap_or(0) as usize;
                let kind = d.region_kinds.get(rid).copied().unwrap_or(MagRegionKind::Air);
                if self.hide_air && kind == MagRegionKind::Air {
                    continue;
                }
                let n = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
                if n.iter().any(|&i| i >= d.nodes.len()) {
                    continue;
                }
                let moving = has_motion && is_moving_elem(d, ei);
                let base = verts.len() as u32;
                let c_elem =
                    if nodal_az { Color32::TRANSPARENT } else { cm_a(elem_val(field, fr, ei, phase), alpha_u8) };
                for &ni in &n {
                    let p2 = transform_pt_2d(d.nodes[ni], fr, moving, mdir);
                    verts.push(map_p(p2, 0.0));
                    if nodal_az {
                        let pv = phasor_eval(&fr.potential, &fr.potential_im, ni, phase);
                        cols.push(cm_a(pv, alpha_u8));
                    } else {
                        cols.push(c_elem);
                    }
                }
                tris.push([base, base + 1, base + 2]);
            }
            if !tris.is_empty() {
                out.surfaces.push((verts, tris, cols, false));
            }
        }

        // Line z-offset to prevent z-fighting if the plane is fully opaque
        let line_z = if self.show_plane && alpha_u8 == 255 { 4e-4 * ext } else { 0.0 };

        // 2. Exact marching-triangles iso-flux contours (chained into polylines)
        if self.show_contours && fr.potential.len() >= d.nodes.len() && p_hi - p_lo > 1e-20 {
            let levels = contour_levels(p_lo, p_hi, self.n_contours);
            let segs = iso_contour_segments(d, fr, mdir, &levels, phase);
            let chains = chain_segments_2d(&segs, (ext as f32) * 1e-4);
            let col = with_alpha(theme::ink_primary(dark), if dark { 195 } else { 190 });
            for ch in chains {
                if ch.len() >= 2 {
                    let pts: Vec<[f64; 3]> = ch.into_iter().map(|p| map_p(p, line_z)).collect();
                    out.polylines.push((pts, col, 1.3));
                }
            }
        }

        // 3. Subsampled B / H vector arrows
        if self.show_vectors {
            emit_2d_vectors_planar(out, d, fr, mdir, (dlo, dhi), self.vector_h, self.vector_density, self.hide_air, phase, dark, &|p| {
                map_p(p, line_z)
            });
        }

        // 4. Region boundary outlines on the mid-plane
        let outline_col = with_alpha(theme::ink_secondary(dark), if dark { 200 } else { 205 });
        if !self.show_outlines {
        } else if has_motion && let Some(g) = gc {
            for &(n0, n1, ei) in &g.all_boundary_edges {
                let moving = is_moving_elem(d, ei);
                let p0 = transform_pt_2d(d.nodes[n0 as usize], fr, moving, mdir);
                let p1 = transform_pt_2d(d.nodes[n1 as usize], fr, moving, mdir);
                out.lines3d.push((map_p(p0, line_z), map_p(p1, line_z), outline_col));
            }
        } else if !d.boundary_edges.is_empty() {
            let all_move = has_motion && d.comp.ends_with(" (rotor)");
            for e in &d.boundary_edges {
                let p0 = transform_pt_2d(e[0], fr, all_move, mdir);
                let p1 = transform_pt_2d(e[1], fr, all_move, mdir);
                out.lines3d.push((map_p(p0, line_z), map_p(p1, line_z), outline_col));
            }
        }

        // Triangle edges
        if self.show_mesh {
            let mesh_col = with_alpha(theme::ink_secondary(dark), 80);
            let stride = (d.tris.len() / 40_000).max(1);
            for (ei, tri) in d.tris.iter().enumerate().step_by(stride) {
                let n = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
                if n.iter().any(|&i| i >= d.nodes.len()) {
                    continue;
                }
                let moving = has_motion && is_moving_elem(d, ei);
                let q = n.map(|i| map_p(transform_pt_2d(d.nodes[i], fr, moving, mdir), line_z));
                out.lines3d.push((q[0], q[1], mesh_col));
                out.lines3d.push((q[1], q[2], mesh_col));
                out.lines3d.push((q[2], q[0], mesh_col));
            }
        }

        // 5. Probe markers
        let probe_dot = theme::vp_select(dark);
        let ps = (0.018 * ext).clamp(5e-4, 0.05) as f32;
        for pr in d.probes.iter().filter(|_| self.show_3d_probes) {
            let p = [pr.pos[0] as f32, pr.pos[1] as f32];
            out.dots.push((map_p(p, line_z), probe_dot, 7.0));
            out.lines3d.push((map_p([p[0] - ps, p[1]], line_z), map_p([p[0] + ps, p[1]], line_z), probe_dot));
            out.lines3d.push((map_p([p[0], p[1] - ps], line_z), map_p([p[0], p[1] + ps], line_z), probe_dot));
        }

        // 6. 3D extruded region geometry along [-depth/2, +depth/2]
        if self.show_3d_geom
            && d.depth > 1e-6
            && let Some(g) = gc
            && !g.non_air_edges.is_empty()
        {
            let mut wall_v: Vec<[f64; 3]> = Vec::new();
            let mut wall_t: Vec<[u32; 3]> = Vec::new();
            let mut wall_c: Vec<Color32> = Vec::new();

            // Track vertex incident edge directions to draw vertical prism posts only at corners
            // (or sparsely on curved silhouettes).
            let post_stride = (g.non_air_edges.len() / 36).max(1);

            for (idx, edge) in g.non_air_edges.iter().enumerate() {
                let moving = has_motion && is_moving_elem(d, edge.elem);
                let p0 = transform_pt_2d(d.nodes[edge.n0 as usize], fr, moving, mdir);
                let p1 = transform_pt_2d(d.nodes[edge.n1 as usize], fr, moving, mdir);

                let a_lo = map_p(p0, -hz);
                let b_lo = map_p(p1, -hz);
                let a_hi = map_p(p0, hz);
                let b_hi = map_p(p1, hz);

                let edge_col = region_edge_color(edge.kind, dark);
                out.lines3d.push((a_lo, b_lo, edge_col));
                out.lines3d.push((a_hi, b_hi, edge_col));
                if idx % post_stride == 0 {
                    out.lines3d.push((a_lo, a_hi, with_alpha(edge_col, 150)));
                }

                // Translucent vertical side walls when no Chrono 3D bodies occupy the volume
                if !has_chrono_visuals {
                    let fval = elem_val(field, fr, edge.elem, phase);
                    let fcol = cm_a(fval, 255);
                    let tint = region_tint(edge.kind, fcol, 0.30, fr, edge.elem, phase);
                    let wc = with_alpha(tint, 72);
                    let base = wall_v.len() as u32;
                    wall_v.extend_from_slice(&[a_lo, b_lo, b_hi, a_hi]);
                    wall_c.extend_from_slice(&[wc; 4]);
                    wall_t.push([base, base + 1, base + 2]);
                    wall_t.push([base, base + 2, base + 3]);
                }
            }
            if !wall_t.is_empty() {
                out.surfaces.push((wall_v, wall_t, wall_c, true));
            }
        }
    }

    // ---- 2D Axisymmetric domain -----------------------------------------------------------------

    fn emit_axi_domain(
        &self,
        out: &mut Mag3dOutput,
        d: &MagDomainViz,
        fr: &MagFrame,
        gc: Option<&DomainGeomCache>,
        field: Mag2dField3d,
        (lo, hi): (f32, f32),
        (p_lo, p_hi): (f32, f32),
        phase: Option<(f32, f32)>,
        cm: &dyn Fn(f32) -> Color32,
        dark: bool,
    ) {
        let (u, v, w) = ortho_basis(d.axis);
        let origin = d.origin;
        let map_plane = |r: f64, z: f64, sgn: f64| -> [f64; 3] {
            let sr = sgn * r;
            [origin[0] + sr * u[0] + z * w[0], origin[1] + sr * u[1] + z * w[1], origin[2] + sr * u[2] + z * w[2]]
        };
        let map_rev = |r: f64, z: f64, cs: f64, sn: f64| -> [f64; 3] {
            let rc = r * cs;
            let rs = r * sn;
            [
                origin[0] + rc * u[0] + rs * v[0] + z * w[0],
                origin[1] + rc * u[1] + rs * v[1] + z * w[1],
                origin[2] + rc * u[2] + rs * v[2] + z * w[2],
            ]
        };

        let (dlo, dhi) = gc.map(|g| (g.lo, g.hi)).unwrap_or_else(|| nodes_bbox(&d.nodes));
        let r_max = (dhi[0].abs().max(dlo[0].abs()) as f64).max(1e-4);
        let z_lo = dlo[1] as f64;
        let z_hi = dhi[1] as f64;
        let ext = (2.0 * r_max).max(z_hi - z_lo).max(1e-4);

        // 3D bounds covering [-r_max..r_max, -r_max..r_max, z_lo..z_hi]
        for &sx in &[-r_max, r_max] {
            for &sy in &[-r_max, r_max] {
                for &sz in &[z_lo, z_hi] {
                    let pt = [
                        origin[0] + sx * u[0] + sy * v[0] + sz * w[0],
                        origin[1] + sx * u[1] + sy * v[1] + sz * w[1],
                        origin[2] + sx * u[2] + sy * v[2] + sz * w[2],
                    ];
                    expand_bounds(&mut out.bounds, pt);
                }
            }
        }

        let log_on = self.log_scale && !field.signed();
        let alpha_u8 = (self.plane_alpha.clamp(0.05, 1.0) * 255.0).round() as u8;
        let cm_a = |val: f32, a: u8| -> Color32 {
            let t = if val.is_finite() { scale_t(val, lo, hi, log_on) } else { 0.0 };
            with_alpha(cm(t), a)
        };

        // 1. Full diametral meridional field plane: (+r, 0, z) and (-r, 0, z)
        if self.show_plane {
            let mut verts = Vec::with_capacity(d.tris.len() * 6);
            let mut tris = Vec::with_capacity(d.tris.len() * 2);
            let mut cols = Vec::with_capacity(d.tris.len() * 6);
            let nodal_az = field == Mag2dField3d::Az && fr.potential.len() >= d.nodes.len();

            for (ei, tri) in d.tris.iter().enumerate() {
                let rid = d.elem_region.get(ei).copied().unwrap_or(0) as usize;
                let kind = d.region_kinds.get(rid).copied().unwrap_or(MagRegionKind::Air);
                if self.hide_air && kind == MagRegionKind::Air {
                    continue;
                }
                let n = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
                if n.iter().any(|&i| i >= d.nodes.len()) {
                    continue;
                }
                let c_elem =
                    if nodal_az { Color32::TRANSPARENT } else { cm_a(elem_val(field, fr, ei, phase), alpha_u8) };
                let c_nodes = if nodal_az {
                    [
                        cm_a(phasor_eval(&fr.potential, &fr.potential_im, n[0], phase), alpha_u8),
                        cm_a(phasor_eval(&fr.potential, &fr.potential_im, n[1], phase), alpha_u8),
                        cm_a(phasor_eval(&fr.potential, &fr.potential_im, n[2], phase), alpha_u8),
                    ]
                } else {
                    [c_elem; 3]
                };

                for sgn in [1.0f64, -1.0f64] {
                    let base = verts.len() as u32;
                    for k in 0..3 {
                        let p = d.nodes[n[k]];
                        verts.push(map_plane(p[0] as f64, p[1] as f64, sgn));
                        cols.push(c_nodes[k]);
                    }
                    if sgn > 0.0 {
                        tris.push([base, base + 1, base + 2]);
                    } else {
                        tris.push([base, base + 2, base + 1]);
                    }
                }
            }
            if !tris.is_empty() {
                out.surfaces.push((verts, tris, cols, false));
            }
        }

        // 2. Mirrored iso-flux contour polylines
        if self.show_contours && fr.potential.len() >= d.nodes.len() && p_hi - p_lo > 1e-20 {
            let levels = contour_levels(p_lo, p_hi, self.n_contours);
            let segs = iso_contour_segments(d, fr, [1.0, 0.0], &levels, phase);
            let chains = chain_segments_2d(&segs, (ext as f32) * 1e-4);
            let col = with_alpha(theme::ink_primary(dark), if dark { 195 } else { 190 });
            for ch in chains {
                if ch.len() >= 2 {
                    for sgn in [1.0f64, -1.0f64] {
                        let pts: Vec<[f64; 3]> = ch.iter().map(|p| map_plane(p[0] as f64, p[1] as f64, sgn)).collect();
                        out.polylines.push((pts, col, 1.3));
                    }
                }
            }
        }

        // 3. Meridional B / H vector arrows (mirrored on +r and -r)
        if self.show_vectors {
            emit_2d_vectors_axi(out, d, fr, (dlo, dhi), self.vector_h, self.vector_density, self.hide_air, phase, dark, &map_plane);
        }

        // 4. Meridional region outlines & symmetry axis
        let outline_col = with_alpha(theme::ink_secondary(dark), if dark { 185 } else { 190 });
        for e in d.boundary_edges.iter().filter(|_| self.show_outlines) {
            for sgn in [1.0f64, -1.0f64] {
                let a = map_plane(e[0][0] as f64, e[0][1] as f64, sgn);
                let b = map_plane(e[1][0] as f64, e[1][1] as f64, sgn);
                out.lines3d.push((a, b, outline_col));
            }
        }
        // Subtle symmetry axis line
        let axis_col = with_alpha(theme::accent(dark), if dark { 130 } else { 140 });
        out.lines3d.push((map_plane(0.0, z_lo, 1.0), map_plane(0.0, z_hi, 1.0), axis_col));

        // Triangle edges
        if self.show_mesh {
            let mesh_col = with_alpha(theme::ink_secondary(dark), 80);
            let stride = (d.tris.len() / 20_000).max(1);
            for tri in d.tris.iter().step_by(stride) {
                let n = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
                if n.iter().any(|&i| i >= d.nodes.len()) {
                    continue;
                }
                for sgn in [1.0f64, -1.0f64] {
                    let q = n.map(|i| map_plane(d.nodes[i][0] as f64, d.nodes[i][1] as f64, sgn));
                    out.lines3d.push((q[0], q[1], mesh_col));
                    out.lines3d.push((q[1], q[2], mesh_col));
                    out.lines3d.push((q[2], q[0], mesh_col));
                }
            }
        }

        // 5. Probe markers
        let probe_dot = theme::vp_select(dark);
        let ps = (0.018 * ext).clamp(5e-4, 0.05);
        for pr in d.probes.iter().filter(|_| self.show_3d_probes) {
            let (r, z) = (pr.pos[0], pr.pos[1]);
            let p3 = map_plane(r, z, 1.0);
            out.dots.push((p3, probe_dot, 7.0));
            out.lines3d.push((map_plane(r - ps, z, 1.0), map_plane(r + ps, z, 1.0), probe_dot));
            out.lines3d.push((map_plane(r, z - ps, 1.0), map_plane(r, z + ps, 1.0), probe_dot));
        }

        // 6. 270° cutaway surface of revolution (45°..315°) for non-air regions into `out.meshes`
        if self.show_3d_geom
            && let Some(g) = gc
            && !g.non_air_edges.is_empty()
        {
            const N_SEG: usize = 36;
            const TH_START: f64 = FRAC_PI_4;
            const TH_SPAN: f64 = 1.5 * PI; // 270° (45°..315°)

            let mut cos_tab = [0.0f64; N_SEG + 1];
            let mut sin_tab = [0.0f64; N_SEG + 1];
            for k in 0..=N_SEG {
                let th = TH_START + TH_SPAN * (k as f64 / N_SEG as f64);
                (sin_tab[k], cos_tab[k]) = th.sin_cos();
            }

            let mut verts: Vec<[f64; 3]> = Vec::with_capacity(g.non_air_edges.len() * (N_SEG + 1) * 2);
            let mut tris: Vec<[u32; 3]> = Vec::with_capacity(g.non_air_edges.len() * N_SEG * 2);
            let mut cols: Vec<Color32> = Vec::with_capacity(verts.capacity());
            let mut nrms: Vec<[f64; 3]> = Vec::with_capacity(verts.capacity());

            let cut_col = with_alpha(theme::ink_primary(dark), 210);

            for edge in &g.non_air_edges {
                let p0 = d.nodes[edge.n0 as usize];
                let p1 = d.nodes[edge.n1 as usize];
                let (r0, z0) = ((p0[0] as f64).max(0.0), p0[1] as f64);
                let (r1, z1) = ((p1[0] as f64).max(0.0), p1[1] as f64);
                // Skip edges lying entirely on the symmetry axis r == 0
                if r0 < 1e-7 && r1 < 1e-7 {
                    continue;
                }
                let dr = r1 - r0;
                let dz = z1 - z0;
                let elen = dr.hypot(dz);
                if elen < 1e-10 {
                    continue;
                }
                // Outward meridional normal pointing away from the owning element's centroid
                let mut nr = dz / elen;
                let mut nz = -dr / elen;
                let rm = 0.5 * (r0 + r1) - edge.centroid[0] as f64;
                let zm = 0.5 * (z0 + z1) - edge.centroid[1] as f64;
                if nr * rm + nz * zm < 0.0 {
                    nr = -nr;
                    nz = -nz;
                }

                // Region material tint blended with local surface field
                let fval = elem_val(field, fr, edge.elem, phase);
                let fcol = cm_a(fval, 255);
                let blend_w = match edge.kind {
                    MagRegionKind::Core => 0.45,
                    MagRegionKind::Conductor => 0.35,
                    MagRegionKind::Magnet => 0.25,
                    MagRegionKind::Winding => 0.20,
                    MagRegionKind::Air => 0.50,
                };
                let vcol = region_tint(edge.kind, fcol, blend_w, fr, edge.elem, phase);

                let base = verts.len() as u32;
                for k in 0..=N_SEG {
                    let cs = cos_tab[k];
                    let sn = sin_tab[k];
                    let n3 = [
                        nr * cs * u[0] + nr * sn * v[0] + nz * w[0],
                        nr * cs * u[1] + nr * sn * v[1] + nz * w[1],
                        nr * cs * u[2] + nr * sn * v[2] + nz * w[2],
                    ];
                    verts.push(map_rev(r0, z0, cs, sn));
                    nrms.push(n3);
                    cols.push(vcol);

                    verts.push(map_rev(r1, z1, cs, sn));
                    nrms.push(n3);
                    cols.push(vcol);
                }

                // Determine consistent outward triangle winding once for this strip,
                // picking a non-degenerate triangle even when r0 or r1 lies on the axis.
                let flip = if r0 > 1e-7 {
                    let q0 = verts[base as usize];
                    let q1 = verts[(base + 1) as usize];
                    let q2 = verts[(base + 2) as usize];
                    let fnrm = cross(sub(q1, q0), sub(q2, q0));
                    dot(fnrm, nrms[base as usize]) < 0.0
                } else {
                    let q1 = verts[(base + 1) as usize];
                    let q2 = verts[(base + 2) as usize];
                    let q3 = verts[(base + 3) as usize];
                    let fnrm = cross(sub(q3, q1), sub(q2, q1));
                    dot(fnrm, nrms[(base + 1) as usize]) < 0.0
                };

                for k in 0..N_SEG as u32 {
                    let i0 = base + 2 * k;
                    let i1 = i0 + 1;
                    let i2 = i0 + 2;
                    let i3 = i0 + 3;
                    if flip {
                        if r0 > 1e-7 {
                            tris.push([i0, i2, i1]);
                        }
                        if r1 > 1e-7 {
                            tris.push([i1, i2, i3]);
                        }
                    } else {
                        if r0 > 1e-7 {
                            tris.push([i0, i1, i2]);
                        }
                        if r1 > 1e-7 {
                            tris.push([i1, i3, i2]);
                        }
                    }
                }

                // Crisp cutaway section edge lines at 45° and 315°
                let e_start_0 = map_rev(r0, z0, cos_tab[0], sin_tab[0]);
                let e_start_1 = map_rev(r1, z1, cos_tab[0], sin_tab[0]);
                let e_end_0 = map_rev(r0, z0, cos_tab[N_SEG], sin_tab[N_SEG]);
                let e_end_1 = map_rev(r1, z1, cos_tab[N_SEG], sin_tab[N_SEG]);
                out.lines3d.push((e_start_0, e_start_1, cut_col));
                out.lines3d.push((e_end_0, e_end_1, cut_col));
            }

            if !tris.is_empty() {
                out.meshes.push((verts, tris, cols, nrms));
            }
        }
    }
}

// ---- 3D Coil visualization ----------------------------------------------------------------------

fn emit_3d_coil(out: &mut Mag3dOutput, coil: &MagCoil3dViz, dark: bool) {
    let copper = if dark { Color32::from_rgb(235, 152, 82) } else { Color32::from_rgb(192, 108, 42) };
    let arrow_col = if dark { Color32::from_rgb(255, 214, 128) } else { Color32::from_rgb(142, 68, 16) };
    let cage_col = with_alpha(copper, 145);

    let (u, v, w) = ortho_basis(coil.axis);
    let c = coil.center;
    let r = coil.radius.abs().max(1e-5);
    let shape = coil.shape.trim().to_ascii_lowercase();

    let pt_cyl = |rad: f64, th: f64, z: f64| -> [f64; 3] {
        let (sn, cs) = th.sin_cos();
        let rc = rad * cs;
        let rs = rad * sn;
        [
            c[0] + rc * u[0] + rs * v[0] + z * w[0],
            c[1] + rc * u[1] + rs * v[1] + z * w[1],
            c[2] + rc * u[2] + rs * v[2] + z * w[2],
        ]
    };

    if shape.contains("solenoid") || shape.contains("helix") {
        let r_out = if coil.r_outer > r { coil.r_outer } else { r };
        let r_mid = 0.5 * (r + r_out);
        let len = coil.length.abs().max(0.15 * r);
        let n_turns = (coil.turns.abs().round() as usize).clamp(5, 14);
        let segs_per_turn = 24usize;
        let total = n_turns * segs_per_turn;
        let mut pts = Vec::with_capacity(total + 1);
        for i in 0..=total {
            let s = i as f64 / total as f64;
            let th = TAU * (n_turns as f64) * s;
            let z = (s - 0.5) * len;
            let p = pt_cyl(r_mid, th, z);
            expand_bounds(&mut out.bounds, p);
            pts.push(p);
        }
        out.polylines.push((pts, copper, 2.2));

        // Current-sense arrowheads at 4 positions along the helix
        let ah = (0.14 * r_mid).clamp(1e-4, 0.06);
        for k in 0..4 {
            let s = (k as f64 + 0.5) / 4.0;
            let th = TAU * (n_turns as f64) * s;
            let z = (s - 0.5) * len;
            let (sn, cs) = th.sin_cos();
            let pos = pt_cyl(r_mid, th, z);
            let tan = norm_or(add(scale(u, -sn), scale(v, cs)), v);
            let rad_dir = norm_or(add(scale(u, cs), scale(v, sn)), u);
            emit_chevron(out, pos, tan, rad_dir, ah, arrow_col);
        }

        // Outer envelope rings and longitudinal bars when solenoid has radial thickness
        if r_out > r * 1.04 {
            for &z in &[-0.5 * len, 0.5 * len] {
                let mut ring = Vec::with_capacity(37);
                for k in 0..=36 {
                    let th = TAU * (k as f64 / 36.0);
                    let p = pt_cyl(r_out, th, z);
                    expand_bounds(&mut out.bounds, p);
                    ring.push(p);
                }
                out.polylines.push((ring, cage_col, 1.3));
            }
            for k in 0..4 {
                let th = TAU * (k as f64 / 4.0);
                out.lines3d.push((pt_cyl(r_out, th, -0.5 * len), pt_cyl(r_out, th, 0.5 * len), cage_col));
            }
        }
    } else if shape.contains("rect") {
        let hw = r;
        let hh = if coil.r_outer > 1e-5 { coil.r_outer } else { r };
        let z_vals: &[f64] =
            if coil.length.abs() > 1e-5 { &[-0.5 * coil.length.abs(), 0.5 * coil.length.abs()] } else { &[0.0] };
        let corners_2d = [[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]];
        let ah = (0.14 * hw.min(hh)).clamp(1e-4, 0.06);
        for &z in z_vals {
            let mut pts = Vec::with_capacity(5);
            for &[x, y] in &corners_2d {
                let p = [
                    c[0] + x * u[0] + y * v[0] + z * w[0],
                    c[1] + x * u[1] + y * v[1] + z * w[1],
                    c[2] + x * u[2] + y * v[2] + z * w[2],
                ];
                expand_bounds(&mut out.bounds, p);
                pts.push(p);
            }
            pts.push(pts[0]);
            // Directional current arrowheads at side midpoints (CCW around +axis)
            for s in 0..4 {
                let a = pts[s];
                let b = pts[s + 1];
                let mid = scale(add(a, b), 0.5);
                let tan = norm_or(sub(b, a), u);
                let side = norm_or(cross(tan, w), v);
                emit_chevron(out, mid, tan, side, ah, arrow_col);
            }
            out.polylines.push((pts, copper, 2.5));
        }
        if z_vals.len() == 2 {
            for &[x, y] in &corners_2d {
                let lo_p = [
                    c[0] + x * u[0] + y * v[0] + z_vals[0] * w[0],
                    c[1] + x * u[1] + y * v[1] + z_vals[0] * w[1],
                    c[2] + x * u[2] + y * v[2] + z_vals[0] * w[2],
                ];
                let hi_p = [
                    c[0] + x * u[0] + y * v[0] + z_vals[1] * w[0],
                    c[1] + x * u[1] + y * v[1] + z_vals[1] * w[1],
                    c[2] + x * u[2] + y * v[2] + z_vals[1] * w[2],
                ];
                out.lines3d.push((lo_p, hi_p, cage_col));
            }
        }
    } else {
        // Circular loop (default)
        const N_RING: usize = 48;
        let mut pts = Vec::with_capacity(N_RING + 1);
        for k in 0..=N_RING {
            let th = TAU * (k as f64 / N_RING as f64);
            let p = pt_cyl(r, th, 0.0);
            expand_bounds(&mut out.bounds, p);
            pts.push(p);
        }
        out.polylines.push((pts, copper, 2.6));

        // 4 directional current-sense arrowheads around the circular loop
        let ah = (0.14 * r).clamp(1e-4, 0.06);
        for k in 0..4 {
            let th = TAU * (k as f64 / 4.0);
            let (sn, cs) = th.sin_cos();
            let pos = pt_cyl(r, th, 0.0);
            let tan = norm_or(add(scale(u, -sn), scale(v, cs)), v);
            let rad_dir = norm_or(add(scale(u, cs), scale(v, sn)), u);
            emit_chevron(out, pos, tan, rad_dir, ah, arrow_col);
        }
    }
}

/// Emits a small 3D arrowhead chevron centered at `pos` pointing along unit `tan` with wings in `±side`.
fn emit_chevron(out: &mut Mag3dOutput, pos: [f64; 3], tan: [f64; 3], side: [f64; 3], size: f64, col: Color32) {
    let tip = add(pos, scale(tan, 0.5 * size));
    let back = sub(pos, scale(tan, 0.5 * size));
    let w1 = add(back, scale(side, 0.42 * size));
    let w2 = sub(back, scale(side, 0.42 * size));
    out.lines3d.push((tip, w1, col));
    out.lines3d.push((tip, w2, col));
}

// ---- 3D-anchored magnetic actuators (el_solenoid, el_voice_coil) --------------------------------

fn emit_anchored_device(
    out: &mut Mag3dOutput,
    _dev: &MagDeviceViz,
    meta: &MagDevice3dMeta,
    fr: &MagDeviceFrame,
    peaks: (f64, f64, f64),
    qty: MagDeviceQty3d,
    qty_range: (f64, f64),
    visuals: &[Visual],
    snap: &Snapshot,
    cm: &dyn Fn(f32) -> Color32,
    dark: bool,
) {
    let (max_b, max_i, max_f) = peaks;
    let (u, v, w) = ortho_basis(meta.axis);
    let housing = meta.origin;
    let r_base = if meta.radius.is_finite() { meta.radius.abs().max(4e-3) } else { 1e-2 };
    let r_coil = r_base * 1.35;
    let raw_len = if meta.length.is_finite() { meta.length.abs() } else { 0.0 };
    let coil_len = raw_len.max(2.0 * r_base).max(1e-2);

    // Locate live plunger/body world position from Chrono visuals + Snapshot, else meta.origin + axis * pos
    let pos_m = if fr.position_m.is_finite() { fr.position_m } else { 0.0 };
    let plunger =
        find_body_pos(meta.body_comp.as_deref(), visuals, snap).unwrap_or_else(|| add(housing, scale(w, pos_m)));

    let pt_housing = |rad: f64, th: f64, z: f64| -> [f64; 3] {
        let (sn, cs) = th.sin_cos();
        let rc = rad * cs;
        let rs = rad * sn;
        [
            housing[0] + rc * u[0] + rs * v[0] + z * w[0],
            housing[1] + rc * u[1] + rs * v[1] + z * w[1],
            housing[2] + rc * u[2] + rs * v[2] + z * w[2],
        ]
    };

    // Normalized excitation level [0, 1] for warm coil glow
    let b_norm = if max_b > 1e-9 { (fr.b_t.abs() / max_b).clamp(0.0, 1.0) as f32 } else { 0.0 };
    let i_norm = if max_i > 1e-9 { (fr.current_a.abs() / max_i).clamp(0.0, 1.0) as f32 } else { 0.0 };
    let ex = b_norm.max(i_norm);

    let copper_idle = if dark { Color32::from_rgb(190, 118, 62) } else { Color32::from_rgb(168, 96, 40) };
    let copper_hot = theme::iface_active(dark);
    let ring_col = mix_rgb(copper_idle, copper_hot, 0.65 * ex, (185.0 + 65.0 * ex) as u8);

    // 1. Coil rings + subtle translucent cylindrical coil sleeve
    let n_rings = (meta.n_turns.abs().sqrt().round() as usize).clamp(5, 9);
    const N_RING: usize = 32;
    for k in 0..n_rings {
        let s = if n_rings > 1 { k as f64 / (n_rings - 1) as f64 - 0.5 } else { 0.0 };
        let z = s * coil_len;
        let mut pts = Vec::with_capacity(N_RING + 1);
        for j in 0..=N_RING {
            let th = TAU * (j as f64 / N_RING as f64);
            let p = pt_housing(r_coil, th, z);
            expand_bounds(&mut out.bounds, p);
            pts.push(p);
        }
        out.polylines.push((pts, ring_col, 2.2));
    }

    // Translucent coil housing cylinder
    {
        let sleeve_col = mix_rgb(copper_idle, copper_hot, 0.45 * ex, (42.0 + 48.0 * ex) as u8);
        let mut sv = Vec::with_capacity((N_RING + 1) * 2);
        let mut st = Vec::with_capacity(N_RING * 2);
        let mut sc = Vec::with_capacity((N_RING + 1) * 2);
        for j in 0..=N_RING {
            let th = TAU * (j as f64 / N_RING as f64);
            sv.push(pt_housing(r_coil, th, -0.5 * coil_len));
            sv.push(pt_housing(r_coil, th, 0.5 * coil_len));
            sc.push(sleeve_col);
            sc.push(sleeve_col);
        }
        for j in 0..N_RING as u32 {
            let a = 2 * j;
            st.push([a, a + 2, a + 3]);
            st.push([a, a + 3, a + 1]);
        }
        out.surfaces.push((sv, st, sc, true));
    }

    // 2. 6 schematic 3D magnetic flux loop polylines looping around coil & across air gap
    let q_val = qty.eval(fr);
    let (q_lo, q_hi) = qty_range;
    let q_t = if (q_hi - q_lo) > 1e-15 && q_val.is_finite() {
        ((q_val - q_lo) / (q_hi - q_lo)).clamp(0.0, 1.0) as f32
    } else {
        b_norm
    };
    let flux_alpha = if ex > 0.02 || q_val.abs() > qty.tol() { (130.0 + 110.0 * ex.max(q_t)) as u8 } else { 85 };
    let flux_rgb = if qty.signed() {
        let rgb = omp::colormap::eval_rgb(omp::colormap::Colormap::Coolwarm, 0.08 + 0.84 * q_t as f64);
        Color32::from_rgb(rgb[0], rgb[1], rgb[2])
    } else {
        cm(q_t)
    };
    let flux_col = with_alpha(flux_rgb, flux_alpha);
    let flux_sign = if fr.flux_wb.abs() > 1e-12 {
        fr.flux_wb.signum()
    } else if fr.b_t.abs() > 1e-12 {
        fr.b_t.signum()
    } else if fr.current_a.abs() > 1e-12 {
        fr.current_a.signum()
    } else {
        1.0
    };

    // Axial extent of flux loops spans housing coil and reaches toward the plunger air gap
    let plunger_z = dot(sub(plunger, housing), w);
    let gap_reach = (plunger_z.abs() + meta.g0.abs()).min(1.2 * coil_len);
    let z_lo = (-0.58 * coil_len).min(plunger_z.min(0.0) - 0.15 * coil_len);
    let z_hi = (0.58 * coil_len).max(plunger_z.max(0.0) + 0.15 * coil_len).max(0.58 * coil_len + 0.25 * gap_reach);
    let z_mid = 0.5 * (z_lo + z_hi);
    let z_half = 0.5 * (z_hi - z_lo);

    let r_inner = 0.18 * r_coil;
    let r_outer = 1.48 * r_coil;
    let r_mid = 0.5 * (r_inner + r_outer);
    let r_half = 0.5 * (r_outer - r_inner);

    const N_LOOPS: usize = 6;
    const N_LOOP_PTS: usize = 28;
    let ah = (0.14 * r_coil).clamp(1e-4, 0.05);
    for l in 0..N_LOOPS {
        let phi = TAU * (l as f64 / N_LOOPS as f64);
        let (sn_p, cs_p) = phi.sin_cos();
        let rad_dir = add(scale(u, cs_p), scale(v, sn_p));
        let mut pts = Vec::with_capacity(N_LOOP_PTS + 1);
        for k in 0..=N_LOOP_PTS {
            let a = TAU * (k as f64 / N_LOOP_PTS as f64);
            // Smooth rounded rectangle (superellipse-like) in (r, z) half-plane
            let ca = a.cos();
            let sa = a.sin();
            let rc = r_mid + r_half * ca.signum() * ca.abs().powf(0.75);
            let zc = z_mid + z_half * sa.signum() * sa.abs().powf(0.75);
            let p = add(add(housing, scale(rad_dir, rc)), scale(w, zc));
            expand_bounds(&mut out.bounds, p);
            pts.push(p);
        }
        out.polylines.push((pts, flux_col, 1.7));

        // Flux direction chevron on the outer leg of each loop (opposite to core leg)
        let arrow_pos = add(add(housing, scale(rad_dir, r_outer)), scale(w, z_mid));
        let tan = scale(w, -flux_sign);
        emit_chevron(out, arrow_pos, tan, rad_dir, ah, flux_col);
    }

    // 3. Electromagnetic force vector arrow at the plunger along meta.axis * sign(force_n)
    if fr.force_n.abs() > 1e-6 && fr.force_n.is_finite() {
        let f_norm = if max_f > 1e-9 { (fr.force_n.abs() / max_f).clamp(0.15, 1.0) } else { 0.5 };
        let arrow_len = coil_len * (0.45 + 0.75 * f_norm);
        let f_vec = scale(w, fr.force_n.signum() * arrow_len);
        let f_col = theme::error(dark);
        out.arrows.push((plunger, f_vec, f_col, false));
        expand_bounds(&mut out.bounds, plunger);
        expand_bounds(&mut out.bounds, add(plunger, f_vec));
    }
}

fn find_body_pos(body_comp: Option<&str>, visuals: &[Visual], snap: &Snapshot) -> Option<[f64; 3]> {
    let target = body_comp?;
    for vis in visuals {
        if let Visual::Body { id, name, .. } = vis
            && name == target
            && *id >= 0
            && let Some(pose) = snap.bodies.get(*id as usize)
        {
            return Some([pose[0], pose[1], pose[2]]);
        }
    }
    None
}

// ---- Hover readouts -----------------------------------------------------------------------------

fn build_tet_accel(dom: &Mag3dDomainViz) -> TetAccel {
    let (mut dlo, mut dhi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in &dom.verts {
        for k in 0..3 {
            dlo[k] = dlo[k].min(p[k] as f64);
            dhi[k] = dhi[k].max(p[k] as f64);
        }
    }
    if !dlo[0].is_finite() {
        return TetAccel { dlo: [0.0; 3], dhi: [0.0; 3], diag: 0.0, tet_aabb: vec![], cells: vec![] };
    }
    let diag = len(sub(dhi, dlo)).max(1e-4);
    let span = [(dhi[0] - dlo[0]).max(1e-9), (dhi[1] - dlo[1]).max(1e-9), (dhi[2] - dlo[2]).max(1e-9)];
    let n_grid = TET_GRID_N;
    let mut cells: Vec<Vec<u32>> = vec![Vec::new(); n_grid * n_grid * n_grid];
    let mut tet_aabb = Vec::with_capacity(dom.tets.len());
    for (ti, t) in dom.tets.iter().enumerate() {
        let idx = [t[0] as usize, t[1] as usize, t[2] as usize, t[3] as usize];
        if idx.iter().any(|&i| i >= dom.verts.len()) {
            tet_aabb.push([
                f32::INFINITY,
                f32::INFINITY,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
            ]);
            continue;
        }
        let mut mn = [f32::INFINITY; 3];
        let mut mx = [f32::NEG_INFINITY; 3];
        for i in idx {
            let p = dom.verts[i];
            for k in 0..3 {
                mn[k] = mn[k].min(p[k]);
                mx[k] = mx[k].max(p[k]);
            }
        }
        tet_aabb.push([mn[0], mn[1], mn[2], mx[0], mx[1], mx[2]]);
        let cell_of = |v: f64, k: usize| -> usize {
            (((v - dlo[k]) / span[k]) * n_grid as f64).floor().clamp(0.0, (n_grid - 1) as f64) as usize
        };
        let (x0, x1) = (cell_of(mn[0] as f64, 0), cell_of(mx[0] as f64, 0));
        let (y0, y1) = (cell_of(mn[1] as f64, 1), cell_of(mx[1] as f64, 1));
        let (z0, z1) = (cell_of(mn[2] as f64, 2), cell_of(mx[2] as f64, 2));
        for ix in x0..=x1 {
            for iy in y0..=y1 {
                for iz in z0..=z1 {
                    cells[(ix * n_grid + iy) * n_grid + iz].push(ti as u32);
                }
            }
        }
    }
    TetAccel { dlo, dhi, diag, tet_aabb, cells }
}

fn readout_3d_domain(
    dom: &Mag3dDomainViz,
    accel: &TetAccel,
    frame_idx: usize,
    world_pt: [f64; 3],
    animate_harmonic: bool,
    ui_time: f64,
) -> Option<String> {
    let fr = dom.frames.get(frame_idx).or_else(|| dom.frames.last())?;
    if dom.verts.is_empty() || dom.tets.is_empty() || accel.cells.is_empty() {
        return None;
    }

    // O(1) cached domain AABB pre-check
    let pad = 1e-3 * accel.diag;
    for k in 0..3 {
        if world_pt[k] < accel.dlo[k] - pad || world_pt[k] > accel.dhi[k] + pad {
            return None;
        }
    }

    // Look up spatial grid cell containing world_pt
    let n_grid = TET_GRID_N;
    let cell_idx = |k: usize| -> usize {
        let sp = (accel.dhi[k] - accel.dlo[k]).max(1e-9);
        (((world_pt[k] - accel.dlo[k]) / sp) * n_grid as f64).floor().clamp(0.0, (n_grid - 1) as f64) as usize
    };
    let cid = (cell_idx(0) * n_grid + cell_idx(1)) * n_grid + cell_idx(2);
    let cand = &accel.cells[cid];
    if cand.is_empty() {
        return None;
    }

    // Find containing tetrahedron among cell candidates using cached per-tet AABBs
    let tet_eps = 1e-4 * accel.diag;
    let mut best_hit: Option<(usize, f64)> = None;
    for &ti_u32 in cand {
        let ti = ti_u32 as usize;
        let bb = accel.tet_aabb[ti];
        if world_pt[0] < bb[0] as f64 - tet_eps
            || world_pt[0] > bb[3] as f64 + tet_eps
            || world_pt[1] < bb[1] as f64 - tet_eps
            || world_pt[1] > bb[4] as f64 + tet_eps
            || world_pt[2] < bb[2] as f64 - tet_eps
            || world_pt[2] > bb[5] as f64 + tet_eps
        {
            continue;
        }
        let t = dom.tets[ti];
        let v = [t[0] as usize, t[1] as usize, t[2] as usize, t[3] as usize].map(|i| {
            let p = dom.verts[i];
            [p[0] as f64, p[1] as f64, p[2] as f64]
        });
        if let Some(w) = tet_barycentric(world_pt, v[0], v[1], v[2], v[3]) {
            let min_w = w[0].min(w[1]).min(w[2]).min(w[3]);
            if min_w >= 0.0 {
                best_hit = Some((ti, min_w));
                break;
            }
            if best_hit.is_none_or(|(_, bw)| min_w > bw) {
                best_hit = Some((ti, min_w));
            }
        }
    }

    let (ti, _) = best_hit?;
    let rid = dom.elem_region.get(ti).copied().unwrap_or(0) as usize;
    let region = dom.region_names.get(rid).map(|s| s.as_str()).unwrap_or("region");

    let phase = harmonic_phase_3d(fr, animate_harmonic, ui_time);
    let bx = qf_phasor(&fr.bx, &fr.bx_im, ti, phase);
    let by = qf_phasor(&fr.by, &fr.by_im, ti, phase);
    let bz = qf_phasor(&fr.bz, &fr.bz_im, ti, phase);
    let b_mag = if phase.is_none()
        && let Some(bm) = qf_get(&fr.b_mag, ti)
    {
        bm as f64
    } else {
        (bx * bx + by * by + bz * bz).sqrt()
    };

    let mut lines = vec![
        format!("{} · {}", dom.comp, region),
        format!("({}, {}, {}) m", fmt2(world_pt[0]), fmt2(world_pt[1]), fmt2(world_pt[2])),
        format!("|B| = {} T  (Bx = {}, By = {}, Bz = {} T)", fmt2(b_mag), fmt2(bx), fmt2(by), fmt2(bz)),
    ];

    if let Some(hm) = qf_get(&fr.h_mag, ti)
        && hm.is_finite()
    {
        lines.push(format!("|H| = {} A/m", fmt2(hm as f64)));
    } else if !fr.hx.is_empty() && !fr.hy.is_empty() && !fr.hz.is_empty() {
        let hx = qf_get(&fr.hx, ti).unwrap_or(0.0) as f64;
        let hy = qf_get(&fr.hy, ti).unwrap_or(0.0) as f64;
        let hz = qf_get(&fr.hz, ti).unwrap_or(0.0) as f64;
        lines.push(format!("|H| = {} A/m", fmt2((hx * hx + hy * hy + hz * hz).sqrt())));
    }
    if let Some(jm) = qf_get(&fr.j_mag, ti)
        && jm.is_finite()
        && jm.abs() > 0.0
    {
        lines.push(format!("|J| = {} A/m²", fmt2(jm as f64)));
    }
    if let Some(wm) = qf_get(&fr.energy_density, ti)
        && wm.is_finite()
    {
        lines.push(format!("w_m = {} J/m³", fmt2(wm as f64)));
    }
    if let Some(pl) = qf_get(&fr.loss_density, ti)
        && pl.is_finite()
        && pl.abs() > 0.0
    {
        lines.push(format!("p_loss = {} W/m³", fmt2(pl as f64)));
    }
    Some(lines.join("\n"))
}

fn readout_2d_domain(
    d: &MagDomainViz,
    frame_idx: usize,
    world_pt: [f64; 3],
    animate_harmonic: bool,
    ui_time: f64,
) -> Option<(f64, String)> {
    let fr = d.frames.get(frame_idx).or_else(|| d.frames.last())?;
    if d.nodes.is_empty() || d.tris.is_empty() {
        return None;
    }

    let (u, v, w) = ortho_basis(d.axis);
    let rel = sub(world_pt, d.origin);
    let (dlo, dhi) = nodes_bbox(&d.nodes);
    let ext = ((dhi[0] - dlo[0]).max(dhi[1] - dlo[1]) as f64).max(1e-4);

    let (q2d, plane_dist) = if d.axisymmetric {
        let rx = dot(rel, u);
        let ry = dot(rel, v);
        let z = dot(rel, w);
        let r = rx.hypot(ry);
        ([r as f32, z as f32], 0.0)
    } else {
        let x = dot(rel, u);
        let y = dot(rel, v);
        let z_off = dot(rel, w).abs();
        let max_z = (0.5 * d.depth).max(0.15 * ext) + 1e-3;
        if z_off > max_z {
            return None;
        }
        ([x as f32, y as f32], z_off)
    };

    let mdir = motion_dir_2d(d);
    let has_motion = !d.axisymmetric && (fr.rotor_angle.abs() > 1e-12 || fr.translation.abs() > 1e-12);
    let q_moved = if has_motion { inv_transform_pt_2d(q2d, fr, true, mdir) } else { q2d };

    let phase = harmonic_phase(fr, animate_harmonic, ui_time);
    for (ei, tri) in d.tris.iter().enumerate() {
        let moving = has_motion && is_moving_elem(d, ei);
        let q = if moving { q_moved } else { q2d };
        let n = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        if n.iter().any(|&i| i >= d.nodes.len()) {
            continue;
        }
        let (a, b, c) = (d.nodes[n[0]], d.nodes[n[1]], d.nodes[n[2]]);
        let min_x = a[0].min(b[0]).min(c[0]);
        let max_x = a[0].max(b[0]).max(c[0]);
        let min_y = a[1].min(b[1]).min(c[1]);
        let max_y = a[1].max(b[1]).max(c[1]);
        if q[0] < min_x || q[0] > max_x || q[1] < min_y || q[1] > max_y {
            continue;
        }
        if let Some(bw) = tri_barycentric(q, a, b, c) {
            let rid = d.elem_region.get(ei).copied().unwrap_or(0) as usize;
            let region = d.region_names.get(rid).map(|s| s.as_str()).unwrap_or("region");
            let bv = transform_vec_2d(
                [phasor_eval(&fr.bx, &fr.bx_im, ei, phase), phasor_eval(&fr.by, &fr.by_im, ei, phase)],
                fr,
                moving,
            );
            let b_mag = if phase.is_none() && !fr.b_mag.is_empty() {
                fr.b_mag.get(ei).copied().unwrap_or_else(|| bv[0].hypot(bv[1])) as f64
            } else {
                bv[0].hypot(bv[1]) as f64
            };

            let mut lines = Vec::with_capacity(7);
            lines.push(format!("{} · {}", d.comp, region));
            if d.axisymmetric {
                lines.push(format!("r = {} m, z = {} m", fmt2(q2d[0] as f64), fmt2(q2d[1] as f64)));
                lines.push(format!(
                    "|B| = {} T  (Br = {}, Bz = {} T)",
                    fmt2(b_mag),
                    fmt2(bv[0] as f64),
                    fmt2(bv[1] as f64)
                ));
            } else {
                lines.push(format!("x = {} m, y = {} m", fmt2(q2d[0] as f64), fmt2(q2d[1] as f64)));
                lines.push(format!(
                    "|B| = {} T  (Bx = {}, By = {} T)",
                    fmt2(b_mag),
                    fmt2(bv[0] as f64),
                    fmt2(bv[1] as f64)
                ));
            }

            if !fr.hx.is_empty() && !fr.hy.is_empty() {
                let hv = transform_vec_2d(
                    [phasor_eval(&fr.hx, &fr.hx_im, ei, phase), phasor_eval(&fr.hy, &fr.hy_im, ei, phase)],
                    fr,
                    moving,
                );
                lines.push(format!("|H| = {} A/m", fmt2(hv[0].hypot(hv[1]) as f64)));
            }
            if fr.potential.len() >= d.nodes.len() {
                let az = bw[0] * phasor_eval(&fr.potential, &fr.potential_im, n[0], phase)
                    + bw[1] * phasor_eval(&fr.potential, &fr.potential_im, n[1], phase)
                    + bw[2] * phasor_eval(&fr.potential, &fr.potential_im, n[2], phase);
                if d.axisymmetric {
                    lines.push(format!("r·A_φ = {} Wb/(2π)", fmt2(az as f64)));
                } else {
                    lines.push(format!("A_z = {} Wb/m", fmt2(az as f64)));
                }
            }
            if let Some(&jz) = fr.j_mag.get(ei)
                && jz.is_finite()
                && jz.abs() > 0.0
            {
                let j_lbl = if d.axisymmetric { "|J_φ|" } else { "|J_z|" };
                lines.push(format!("{j_lbl} = {} A/m²", fmt2(jz as f64)));
            }
            if let Some(&wm) = fr.energy_density.get(ei)
                && wm.is_finite()
            {
                lines.push(format!("w_m = {} J/m³", fmt2(wm as f64)));
            }
            if let Some(&pl) = fr.loss_density.get(ei)
                && pl.is_finite()
                && pl.abs() > 0.0
            {
                lines.push(format!("p_loss = {} W/m³", fmt2(pl as f64)));
            }
            return Some((plane_dist, lines.join("\n")));
        }
    }
    None
}

// ---- 2D field evaluation, contours, vectors & topology ------------------------------------------

fn has_harmonic_2d(mag: &MagViz) -> bool {
    mag.domains.iter().any(|d| {
        d.frames.iter().any(|fr| {
            fr.freq.is_some()
                && (!fr.potential_im.is_empty()
                    || !fr.bx_im.is_empty()
                    || !fr.by_im.is_empty()
                    || !fr.hx_im.is_empty()
                    || !fr.hy_im.is_empty())
        })
    })
}

fn harmonic_phase(fr: &MagFrame, animate: bool, ui_time: f64) -> Option<(f32, f32)> {
    if !animate || fr.freq.is_none() {
        return None;
    }
    if fr.potential_im.is_empty()
        && fr.bx_im.is_empty()
        && fr.by_im.is_empty()
        && fr.hx_im.is_empty()
        && fr.hy_im.is_empty()
    {
        return None;
    }
    let ang = ((ui_time * 0.5 * TAU) % TAU) as f32;
    Some(ang.sin_cos())
}

fn harmonic_phase_3d(fr: &Mag3dFrame, animate: bool, ui_time: f64) -> Option<(f32, f32)> {
    if !animate || fr.freq.is_none() {
        return None;
    }
    if fr.bx_im.is_empty() && fr.by_im.is_empty() && fr.bz_im.is_empty() {
        return None;
    }
    let ang = ((ui_time * 0.5 * TAU) % TAU) as f32;
    Some(ang.sin_cos())
}

#[inline]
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

#[inline]
fn qf_get(qf: &QField, idx: usize) -> Option<f32> {
    (idx < qf.len()).then(|| qf.get(idx))
}

#[inline]
fn qf_phasor(re: &QField, im: &QField, idx: usize, phase: Option<(f32, f32)>) -> f64 {
    let r = qf_get(re, idx).unwrap_or(0.0) as f64;
    if let Some((sin_t, cos_t)) = phase
        && let Some(imv) = qf_get(im, idx)
    {
        r * (cos_t as f64) - (imv as f64) * (sin_t as f64)
    } else {
        r
    }
}

fn elem_val(f: Mag2dField3d, fr: &MagFrame, ei: usize, phase: Option<(f32, f32)>) -> f32 {
    match f {
        Mag2dField3d::BMag => {
            if phase.is_none() && !fr.b_mag.is_empty() {
                fr.b_mag.get(ei).copied().unwrap_or(0.0)
            } else {
                let bx = phasor_eval(&fr.bx, &fr.bx_im, ei, phase);
                let by = phasor_eval(&fr.by, &fr.by_im, ei, phase);
                bx.hypot(by)
            }
        }
        Mag2dField3d::Bx => phasor_eval(&fr.bx, &fr.bx_im, ei, phase),
        Mag2dField3d::By => phasor_eval(&fr.by, &fr.by_im, ei, phase),
        Mag2dField3d::HMag => {
            let hx = phasor_eval(&fr.hx, &fr.hx_im, ei, phase);
            let hy = phasor_eval(&fr.hy, &fr.hy_im, ei, phase);
            hx.hypot(hy)
        }
        Mag2dField3d::Hx => phasor_eval(&fr.hx, &fr.hx_im, ei, phase),
        Mag2dField3d::Hy => phasor_eval(&fr.hy, &fr.hy_im, ei, phase),
        Mag2dField3d::JMag => fr.j_mag.get(ei).copied().unwrap_or(0.0),
        Mag2dField3d::Loss => fr.loss_density.get(ei).copied().unwrap_or(0.0),
        Mag2dField3d::Energy => fr.energy_density.get(ei).copied().unwrap_or(0.0),
        Mag2dField3d::Az => 0.0,
    }
}

fn frame_field_range(d: &MagDomainViz, fr: &MagFrame, f: Mag2dField3d) -> (f32, f32) {
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    if f == Mag2dField3d::Az {
        for (ni, &v) in fr.potential.iter().enumerate() {
            let im = fr.potential_im.get(ni).copied().unwrap_or(0.0);
            let amp = if im != 0.0 { v.hypot(im) } else { v };
            if amp.is_finite() {
                lo = lo.min(if im != 0.0 { -amp } else { amp });
                hi = hi.max(amp);
            }
        }
    } else if f == Mag2dField3d::BMag && !fr.b_mag.is_empty() {
        for &v in &fr.b_mag {
            if v.is_finite() {
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
    } else if matches!(f, Mag2dField3d::Bx | Mag2dField3d::By | Mag2dField3d::Hx | Mag2dField3d::Hy)
        && (!fr.bx_im.is_empty() || !fr.by_im.is_empty() || !fr.hx_im.is_empty() || !fr.hy_im.is_empty())
    {
        let (re, im) = match f {
            Mag2dField3d::Bx => (&fr.bx, &fr.bx_im),
            Mag2dField3d::By => (&fr.by, &fr.by_im),
            Mag2dField3d::Hx => (&fr.hx, &fr.hx_im),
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
    (lo, hi)
}

fn device_qty_range(dev: &MagDeviceViz, qty: MagDeviceQty3d) -> (f64, f64) {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for fr in &dev.frames {
        let v = qty.eval(fr);
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    if !lo.is_finite() || !hi.is_finite() {
        return (0.0, 1.0);
    }
    if qty.signed() {
        let m = lo.abs().max(hi.abs()).max(1e-12);
        (-m, m)
    } else {
        let lo = lo.min(0.0);
        let hi = hi.max(lo + 1e-12);
        (lo, hi)
    }
}

fn qfield_of_3d(fr: &Mag3dFrame, f: Mag3dField) -> &QField {
    match f {
        Mag3dField::BMag => &fr.b_mag,
        Mag3dField::Bx => &fr.bx,
        Mag3dField::By => &fr.by,
        Mag3dField::Bz => &fr.bz,
        Mag3dField::HMag => &fr.h_mag,
        Mag3dField::Hx => &fr.hx,
        Mag3dField::Hy => &fr.hy,
        Mag3dField::Hz => &fr.hz,
        Mag3dField::JMag => &fr.j_mag,
        Mag3dField::LossDensity => &fr.loss_density,
        Mag3dField::EnergyDensity => &fr.energy_density,
        Mag3dField::Phi => &fr.phi,
    }
}

fn mag3d_field_tol(f: Mag3dField) -> f64 {
    match f {
        Mag3dField::BMag | Mag3dField::Bx | Mag3dField::By | Mag3dField::Bz | Mag3dField::EnergyDensity => 1e-12,
        Mag3dField::HMag
        | Mag3dField::Hx
        | Mag3dField::Hy
        | Mag3dField::Hz
        | Mag3dField::JMag
        | Mag3dField::LossDensity
        | Mag3dField::Phi => 1e-9,
    }
}

fn mag3d_field_unit(f: Mag3dField) -> &'static str {
    match f {
        Mag3dField::BMag | Mag3dField::Bx | Mag3dField::By | Mag3dField::Bz => "T",
        Mag3dField::HMag | Mag3dField::Hx | Mag3dField::Hy | Mag3dField::Hz => "A/m",
        Mag3dField::JMag => "A/m²",
        Mag3dField::LossDensity => "W/m³",
        Mag3dField::EnergyDensity => "J/m³",
        Mag3dField::Phi => "A",
    }
}

fn catalog_key(mag: Option<&MagViz>, mag_3d: Option<&Mag3dViz>) -> (usize, usize, usize, usize, usize, u64) {
    let p2 = mag.map_or(0, |m| m.domains.as_ptr() as usize);
    let n2 = mag.map_or(0, |m| m.domains.len());
    let pd = mag.map_or(0, |m| m.devices.as_ptr() as usize);
    let p3 = mag_3d.map_or(0, |m| m.domains.as_ptr() as usize);
    let mut nfr = 0usize;
    let mut stamp = 0u64;
    if let Some(m) = mag {
        for d in &m.domains {
            nfr = nfr.wrapping_add(d.frames.len());
            if let Some(f) = d.frames.last() {
                stamp ^= f.t.to_bits();
            }
        }
        for d in &m.devices {
            if d.anchor_3d.is_some() {
                nfr = nfr.wrapping_add(d.frames.len());
                if let Some(f) = d.frames.last() {
                    stamp ^= f.t.to_bits().rotate_left(7);
                }
            }
        }
    }
    if let Some(m3) = mag_3d {
        for d in &m3.domains {
            nfr = nfr.wrapping_add(d.frames.len());
            if let Some(f) = d.frames.last() {
                stamp ^= f.t.to_bits().rotate_left(13) ^ (f.b_mag.hi.to_bits() as u64);
            }
        }
    }
    (p2, n2, pd, p3, nfr, stamp)
}

fn build_catalog(mag: Option<&MagViz>, mag_3d: Option<&Mag3dViz>) -> Vec<CatalogComp> {
    let mut out = Vec::new();

    // 1. 3D FE domains
    if let Some(m3) = mag_3d {
        for (di, dom) in m3.domains.iter().enumerate() {
            if dom.frames.is_empty() {
                continue;
            }
            let mut items = Vec::new();
            for &f in &Mag3dField::ALL {
                let mut peak = 0.0f64;
                for fr in &dom.frames {
                    let qf = qfield_of_3d(fr, f);
                    if !qf.is_empty() {
                        let a = (qf.lo as f64).abs().max((qf.hi as f64).abs());
                        if a.is_finite() {
                            peak = peak.max(a);
                        }
                    }
                }
                if peak > mag3d_field_tol(f) {
                    items.push(CatalogItem {
                        sel: Mag3dSelection::Domain3d { comp: dom.comp.clone(), dom_idx: di, field: f },
                        label: f.label().to_string(),
                        unit: mag3d_field_unit(f),
                        peak,
                    });
                }
            }
            if !items.is_empty() {
                out.push(CatalogComp { name: dom.comp.clone(), tag: "3D FE", items });
            }
        }
    }

    // 2. 2D planar & axisymmetric FE domains (grouping "(stator)" + "(rotor)" sliding-band pairs)
    if let Some(m) = mag {
        let mut group_order: Vec<(String, bool, Vec<usize>)> = Vec::new();
        for (di, d) in m.domains.iter().enumerate() {
            if d.frames.is_empty() {
                continue;
            }
            let base = d
                .comp
                .strip_suffix(" (stator)")
                .or_else(|| d.comp.strip_suffix(" (rotor)"))
                .unwrap_or(&d.comp)
                .to_string();
            if let Some(g) = group_order.iter_mut().find(|g| g.0 == base) {
                g.2.push(di);
            } else {
                group_order.push((base, d.axisymmetric, vec![di]));
            }
        }
        for (base, axi, idxs) in group_order {
            let mut items = Vec::new();
            for &f in &Mag2dField3d::ALL {
                let mut peak = 0.0f64;
                for &di in &idxs {
                    let d = &m.domains[di];
                    for fr in &d.frames {
                        if !f.available(fr) {
                            continue;
                        }
                        let (lo, hi) = frame_field_range(d, fr, f);
                        if lo.is_finite() {
                            peak = peak.max((lo as f64).abs());
                        }
                        if hi.is_finite() {
                            peak = peak.max((hi as f64).abs());
                        }
                    }
                }
                if peak > f.tol() {
                    items.push(CatalogItem {
                        sel: Mag3dSelection::Domain2d { comp: base.clone(), axi, field: f },
                        label: f.label(axi),
                        unit: f.unit(axi),
                        peak,
                    });
                }
            }
            if !items.is_empty() {
                out.push(CatalogComp { name: base, tag: if axi { "2D axi" } else { "2D FE" }, items });
            }
        }

        // 3. 3D-anchored lumped magnetic actuators / devices
        for (di, dev) in m.devices.iter().enumerate() {
            if dev.anchor_3d.is_none() || dev.frames.is_empty() {
                continue;
            }
            let mut items = Vec::new();
            for &qty in &MagDeviceQty3d::ALL {
                let mut peak = 0.0f64;
                for fr in &dev.frames {
                    let v = qty.eval(fr);
                    if v.is_finite() {
                        peak = peak.max(v.abs());
                    }
                }
                if peak > qty.tol() {
                    items.push(CatalogItem {
                        sel: Mag3dSelection::Device { comp: dev.comp.clone(), dev_idx: di, qty },
                        label: qty.label(),
                        unit: qty.unit(),
                        peak,
                    });
                }
            }
            if !items.is_empty() {
                out.push(CatalogComp { name: dev.comp.clone(), tag: "actuator", items });
            }
        }
    }

    out
}

fn finalize_range(lo: f32, hi: f32, signed: bool) -> (f32, f32) {
    if !lo.is_finite() || !hi.is_finite() {
        return (0.0, 1.0);
    }
    if signed {
        let m = lo.abs().max(hi.abs()).max(1e-12);
        (-m, m)
    } else if hi - lo < 1e-12 {
        (lo, lo + 1.0)
    } else {
        (lo, hi)
    }
}

fn is_moving_elem(d: &MagDomainViz, ei: usize) -> bool {
    if d.comp.ends_with(" (rotor)") {
        return true;
    }
    let rid = d.elem_region.get(ei).copied().unwrap_or(0) as usize;
    d.region_names.get(rid).is_some_and(|n| {
        let ln = n.to_ascii_lowercase();
        ln.contains("rotor") || ln.contains("mover") || ln.contains("plunger") || ln.contains("armature")
    })
}

fn motion_dir_2d(d: &MagDomainViz) -> [f32; 2] {
    let mx = d.motion_axis[0] as f32;
    let my = d.motion_axis[1] as f32;
    let l = mx.hypot(my);
    if l > 1e-9 { [mx / l, my / l] } else { [1.0, 0.0] }
}

#[inline]
fn transform_pt_2d(p: [f32; 2], fr: &MagFrame, moving: bool, mdir: [f32; 2]) -> [f32; 2] {
    if !moving {
        return p;
    }
    let ang = fr.rotor_angle as f32;
    let tr = fr.translation as f32;
    if ang == 0.0 && tr == 0.0 {
        return p;
    }
    let (rx, ry) = if ang.abs() > 1e-12 {
        let (s, c) = ang.sin_cos();
        (p[0] * c - p[1] * s, p[0] * s + p[1] * c)
    } else {
        (p[0], p[1])
    };
    [rx + tr * mdir[0], ry + tr * mdir[1]]
}

#[inline]
fn inv_transform_pt_2d(p: [f32; 2], fr: &MagFrame, moving: bool, mdir: [f32; 2]) -> [f32; 2] {
    if !moving {
        return p;
    }
    let ang = fr.rotor_angle as f32;
    let tr = fr.translation as f32;
    let px = p[0] - tr * mdir[0];
    let py = p[1] - tr * mdir[1];
    if ang.abs() > 1e-12 {
        let (s, c) = (-ang).sin_cos();
        [px * c - py * s, px * s + py * c]
    } else {
        [px, py]
    }
}

#[inline]
fn transform_vec_2d(v: [f32; 2], fr: &MagFrame, moving: bool) -> [f32; 2] {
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

fn contour_levels(lo: f32, hi: f32, n: usize) -> Vec<f32> {
    let n = n.clamp(2, 48);
    let mut lv = Vec::with_capacity(n);
    for i in 1..=n {
        let s = i as f32 / (n + 1) as f32;
        lv.push(lo + s * (hi - lo));
    }
    lv
}

fn iso_contour_segments(
    d: &MagDomainViz,
    fr: &MagFrame,
    mdir: [f32; 2],
    levels: &[f32],
    phase: Option<(f32, f32)>,
) -> Vec<[[f32; 2]; 2]> {
    let mut segs = Vec::new();
    if fr.potential.len() < d.nodes.len() || levels.is_empty() {
        return segs;
    }
    let has_motion = !d.axisymmetric && (fr.rotor_angle.abs() > 1e-12 || fr.translation.abs() > 1e-12);
    for (ei, tri) in d.tris.iter().enumerate() {
        let n = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        if n.iter().any(|&i| i >= d.nodes.len()) {
            continue;
        }
        let moving = has_motion && is_moving_elem(d, ei);
        let p = [
            transform_pt_2d(d.nodes[n[0]], fr, moving, mdir),
            transform_pt_2d(d.nodes[n[1]], fr, moving, mdir),
            transform_pt_2d(d.nodes[n[2]], fr, moving, mdir),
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

/// Chains disconnected marching-triangles segments into continuous 2D polylines.
fn chain_segments_2d(segs: &[[[f32; 2]; 2]], tol: f32) -> Vec<Vec<[f32; 2]>> {
    if segs.is_empty() {
        return Vec::new();
    }
    let inv_tol = 1.0 / tol.max(1e-7);
    let qkey = |p: [f32; 2]| -> (i64, i64) { ((p[0] * inv_tol).round() as i64, (p[1] * inv_tol).round() as i64) };
    let mut adj: HashMap<(i64, i64), Vec<(usize, u8)>> = HashMap::with_capacity(segs.len());
    for (si, s) in segs.iter().enumerate() {
        adj.entry(qkey(s[0])).or_default().push((si, 0));
        adj.entry(qkey(s[1])).or_default().push((si, 1));
    }

    let mut used = vec![false; segs.len()];
    let mut chains = Vec::new();
    for start in 0..segs.len() {
        if used[start] {
            continue;
        }
        used[start] = true;
        let mut pts = vec![segs[start][0], segs[start][1]];

        // Extend forward from pts.last()
        loop {
            let cur = *pts.last().unwrap();
            let next = adj.get(&qkey(cur)).and_then(|list| list.iter().copied().find(|&(si, _)| !used[si]));
            let Some((si, end_idx)) = next else { break };
            used[si] = true;
            let other = segs[si][if end_idx == 0 { 1 } else { 0 }];
            pts.push(other);
        }

        // Extend backward from pts[0]
        let mut prefix = Vec::new();
        let mut head = pts[0];
        loop {
            let next = adj.get(&qkey(head)).and_then(|list| list.iter().copied().find(|&(si, _)| !used[si]));
            let Some((si, end_idx)) = next else { break };
            used[si] = true;
            let other = segs[si][if end_idx == 0 { 1 } else { 0 }];
            prefix.push(other);
            head = other;
        }
        if !prefix.is_empty() {
            prefix.reverse();
            prefix.extend(pts);
            pts = prefix;
        }
        chains.push(pts);
    }
    chains
}

fn emit_2d_vectors_planar(
    out: &mut Mag3dOutput,
    d: &MagDomainViz,
    fr: &MagFrame,
    mdir: [f32; 2],
    (dlo, dhi): ([f32; 2], [f32; 2]),
    use_h: bool,
    density: usize,
    hide_air: bool,
    phase: Option<(f32, f32)>,
    dark: bool,
    map_p: &dyn Fn([f32; 2]) -> [f64; 3],
) {
    let (vx_re, vx_im, vy_re, vy_im) =
        if use_h { (&fr.hx, &fr.hx_im, &fr.hy, &fr.hy_im) } else { (&fr.bx, &fr.bx_im, &fr.by, &fr.by_im) };
    if vx_re.is_empty() || vy_re.is_empty() {
        return;
    }

    let w = (dhi[0] - dlo[0]).max(1e-6);
    let h = (dhi[1] - dlo[1]).max(1e-6);
    let nx = density.clamp(6, 40);
    let ny = ((nx as f32 * (h / w)).round() as usize).clamp(6, 60);
    let cell = (w / nx as f32).min(h / ny as f32);
    let has_motion = fr.rotor_angle.abs() > 1e-12 || fr.translation.abs() > 1e-12;

    // Pick element closest to each grid cell center
    let mut best: Vec<Option<(usize, f32, [f32; 2], [f32; 2])>> = vec![None; nx * ny];
    let mut v_max = 0.0f32;
    for (ei, tri) in d.tris.iter().enumerate() {
        let rid = d.elem_region.get(ei).copied().unwrap_or(0) as usize;
        if hide_air && d.region_kinds.get(rid).copied().unwrap_or(MagRegionKind::Air) == MagRegionKind::Air {
            continue;
        }
        let n = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        if n.iter().any(|&i| i >= d.nodes.len()) {
            continue;
        }
        let moving = has_motion && is_moving_elem(d, ei);
        let c0 = [
            (d.nodes[n[0]][0] + d.nodes[n[1]][0] + d.nodes[n[2]][0]) / 3.0,
            (d.nodes[n[0]][1] + d.nodes[n[1]][1] + d.nodes[n[2]][1]) / 3.0,
        ];
        let c = transform_pt_2d(c0, fr, moving, mdir);
        let ix = (((c[0] - dlo[0]) / w) * nx as f32).floor() as isize;
        let iy = (((c[1] - dlo[1]) / h) * ny as f32).floor() as isize;
        if ix < 0 || iy < 0 || ix >= nx as isize || iy >= ny as isize {
            continue;
        }
        let gx = dlo[0] + (ix as f32 + 0.5) * (w / nx as f32);
        let gy = dlo[1] + (iy as f32 + 0.5) * (h / ny as f32);
        let d2 = (c[0] - gx).powi(2) + (c[1] - gy).powi(2);
        let vec =
            transform_vec_2d([phasor_eval(vx_re, vx_im, ei, phase), phasor_eval(vy_re, vy_im, ei, phase)], fr, moving);
        let vm = vec[0].hypot(vec[1]);
        if vm.is_finite() {
            v_max = v_max.max(vm);
        }
        let slot = &mut best[iy as usize * nx + ix as usize];
        if slot.is_none_or(|(_, bd2, _, _)| d2 < bd2) {
            *slot = Some((ei, d2, c, vec));
        }
    }

    if v_max < 1e-18 {
        return;
    }
    let col = with_alpha(theme::ink_primary(dark), 225);
    for entry in best.into_iter().flatten() {
        let (_, _, c, vec) = entry;
        let vm = vec[0].hypot(vec[1]);
        if !vm.is_finite() || vm < 1e-3 * v_max {
            continue;
        }
        let dx = vec[0] / vm;
        let dy = vec[1] / vm;
        let alen = cell * (0.30 + 0.55 * (vm / v_max).sqrt());
        let p0 = [c[0] - 0.5 * alen * dx, c[1] - 0.5 * alen * dy];
        let p1 = [c[0] + 0.5 * alen * dx, c[1] + 0.5 * alen * dy];
        let hlen = 0.30 * alen;
        let px = -dy;
        let py = dx;
        let w1 = [p1[0] - hlen * dx + 0.45 * hlen * px, p1[1] - hlen * dy + 0.45 * hlen * py];
        let w2 = [p1[0] - hlen * dx - 0.45 * hlen * px, p1[1] - hlen * dy - 0.45 * hlen * py];
        let a = map_p(p0);
        let b = map_p(p1);
        out.lines3d.push((a, b, col));
        out.lines3d.push((b, map_p(w1), col));
        out.lines3d.push((b, map_p(w2), col));
    }
}

fn emit_2d_vectors_axi(
    out: &mut Mag3dOutput,
    d: &MagDomainViz,
    fr: &MagFrame,
    (dlo, dhi): ([f32; 2], [f32; 2]),
    use_h: bool,
    density: usize,
    hide_air: bool,
    phase: Option<(f32, f32)>,
    dark: bool,
    map_plane: &dyn Fn(f64, f64, f64) -> [f64; 3],
) {
    let (vx_re, vx_im, vy_re, vy_im) =
        if use_h { (&fr.hx, &fr.hx_im, &fr.hy, &fr.hy_im) } else { (&fr.bx, &fr.bx_im, &fr.by, &fr.by_im) };
    if vx_re.is_empty() || vy_re.is_empty() {
        return;
    }

    let w = (dhi[0] - dlo[0]).max(1e-6);
    let h = (dhi[1] - dlo[1]).max(1e-6);
    let nr = (density * 5 / 7).clamp(5, 30);
    let nz = ((nr as f32 * (h / w)).round() as usize).clamp(6, 45);
    let cell = (w / nr as f32).min(h / nz as f32);

    let mut best: Vec<Option<(f32, [f32; 2], [f32; 2])>> = vec![None; nr * nz];
    let mut v_max = 0.0f32;
    for (ei, tri) in d.tris.iter().enumerate() {
        let rid = d.elem_region.get(ei).copied().unwrap_or(0) as usize;
        if hide_air && d.region_kinds.get(rid).copied().unwrap_or(MagRegionKind::Air) == MagRegionKind::Air {
            continue;
        }
        let n = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        if n.iter().any(|&i| i >= d.nodes.len()) {
            continue;
        }
        let c = [
            (d.nodes[n[0]][0] + d.nodes[n[1]][0] + d.nodes[n[2]][0]) / 3.0,
            (d.nodes[n[0]][1] + d.nodes[n[1]][1] + d.nodes[n[2]][1]) / 3.0,
        ];
        let ir = (((c[0] - dlo[0]) / w) * nr as f32).floor() as isize;
        let iz = (((c[1] - dlo[1]) / h) * nz as f32).floor() as isize;
        if ir < 0 || iz < 0 || ir >= nr as isize || iz >= nz as isize {
            continue;
        }
        let gr = dlo[0] + (ir as f32 + 0.5) * (w / nr as f32);
        let gz = dlo[1] + (iz as f32 + 0.5) * (h / nz as f32);
        let d2 = (c[0] - gr).powi(2) + (c[1] - gz).powi(2);
        let vec = [phasor_eval(vx_re, vx_im, ei, phase), phasor_eval(vy_re, vy_im, ei, phase)];
        let vm = vec[0].hypot(vec[1]);
        if vm.is_finite() {
            v_max = v_max.max(vm);
        }
        let slot = &mut best[iz as usize * nr + ir as usize];
        if slot.is_none_or(|(bd2, _, _)| d2 < bd2) {
            *slot = Some((d2, c, vec));
        }
    }

    if v_max < 1e-18 {
        return;
    }
    let col = with_alpha(theme::ink_primary(dark), 220);
    for (_, c, vec) in best.into_iter().flatten() {
        let vm = vec[0].hypot(vec[1]);
        if !vm.is_finite() || vm < 1e-3 * v_max {
            continue;
        }
        let dr = vec[0] / vm;
        let dz = vec[1] / vm;
        let alen = cell * (0.30 + 0.55 * (vm / v_max).sqrt());
        let p0 = [c[0] - 0.5 * alen * dr, c[1] - 0.5 * alen * dz];
        let p1 = [c[0] + 0.5 * alen * dr, c[1] + 0.5 * alen * dz];
        let hlen = 0.30 * alen;
        let pr = -dz;
        let pz = dr;
        let w1 = [p1[0] - hlen * dr + 0.45 * hlen * pr, p1[1] - hlen * dz + 0.45 * hlen * pz];
        let w2 = [p1[0] - hlen * dr - 0.45 * hlen * pr, p1[1] - hlen * dz - 0.45 * hlen * pz];
        for sgn in [1.0f64, -1.0f64] {
            let a = map_plane(p0[0] as f64, p0[1] as f64, sgn);
            let b = map_plane(p1[0] as f64, p1[1] as f64, sgn);
            out.lines3d.push((a, b, col));
            out.lines3d.push((b, map_plane(w1[0] as f64, w1[1] as f64, sgn), col));
            out.lines3d.push((b, map_plane(w2[0] as f64, w2[1] as f64, sgn), col));
        }
    }
}

fn build_domain_geom_cache(d: &MagDomainViz) -> DomainGeomCache {
    let (lo, hi) = nodes_bbox(&d.nodes);
    // Map undirected edge (min_n, max_n) -> list of adjacent (elem_idx, region_id)
    let mut edge_adj: HashMap<(u32, u32), Vec<(usize, u32)>> = HashMap::with_capacity(d.tris.len() * 2);
    for (ei, tri) in d.tris.iter().enumerate() {
        if tri.iter().any(|&ni| (ni as usize) >= d.nodes.len()) {
            continue;
        }
        let rid = d.elem_region.get(ei).copied().unwrap_or(0);
        for &(a, b) in &[(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
            let key = if a < b { (a, b) } else { (b, a) };
            edge_adj.entry(key).or_default().push((ei, rid));
        }
    }

    let mut non_air_edges = Vec::new();
    let mut all_boundary_edges = Vec::new();
    for ((n0, n1), adj) in edge_adj {
        let is_boundary = adj.len() == 1 || adj.windows(2).any(|w| w[0].1 != w[1].1);
        if !is_boundary {
            continue;
        }
        if let Some(&(ei0, _)) = adj.first() {
            all_boundary_edges.push((n0, n1, ei0));
        }
        for &(ei, rid) in &adj {
            let kind = d.region_kinds.get(rid as usize).copied().unwrap_or(MagRegionKind::Air);
            if kind == MagRegionKind::Air {
                continue;
            }
            let tri = d.tris[ei];
            let p0 = d.nodes.get(tri[0] as usize).copied().unwrap_or([0.0; 2]);
            let p1 = d.nodes.get(tri[1] as usize).copied().unwrap_or([0.0; 2]);
            let p2 = d.nodes.get(tri[2] as usize).copied().unwrap_or([0.0; 2]);
            let centroid = [(p0[0] + p1[0] + p2[0]) / 3.0, (p0[1] + p1[1] + p2[1]) / 3.0];
            non_air_edges.push(NonAirEdge { n0, n1, elem: ei, kind, centroid });
        }
    }

    DomainGeomCache { non_air_edges, all_boundary_edges, lo, hi }
}

// ---- Coloring & material tints ------------------------------------------------------------------

fn region_edge_color(kind: MagRegionKind, dark: bool) -> Color32 {
    match kind {
        MagRegionKind::Winding => {
            if dark {
                Color32::from_rgb(236, 156, 86)
            } else {
                Color32::from_rgb(185, 102, 38)
            }
        }
        MagRegionKind::Core => {
            if dark {
                Color32::from_rgb(175, 192, 214)
            } else {
                Color32::from_rgb(78, 92, 112)
            }
        }
        MagRegionKind::Magnet => {
            if dark {
                Color32::from_rgb(235, 108, 96)
            } else {
                Color32::from_rgb(188, 56, 48)
            }
        }
        MagRegionKind::Conductor => {
            if dark {
                Color32::from_rgb(196, 184, 134)
            } else {
                Color32::from_rgb(126, 114, 68)
            }
        }
        MagRegionKind::Air => theme::ink_muted(dark),
    }
}

fn region_tint(
    kind: MagRegionKind,
    field_col: Color32,
    field_weight: f32,
    fr: &MagFrame,
    elem: usize,
    phase: Option<(f32, f32)>,
) -> Color32 {
    let base = match kind {
        MagRegionKind::Winding => Color32::from_rgb(198, 122, 66),
        MagRegionKind::Core => Color32::from_rgb(132, 144, 160),
        MagRegionKind::Conductor => Color32::from_rgb(158, 146, 114),
        MagRegionKind::Magnet => {
            // Polarity tint: warm crimson for positive axial/vertical flux, steel blue for negative
            let bz = phasor_eval(&fr.by, &fr.by_im, elem, phase);
            if bz >= 0.0 { Color32::from_rgb(198, 72, 68) } else { Color32::from_rgb(66, 118, 202) }
        }
        MagRegionKind::Air => Color32::from_rgb(150, 160, 175),
    };
    mix_rgb(base, field_col, field_weight, 255)
}

/// Position of `val` on the colour bar `[lo, hi]`, linear or logarithmic (floor at 1e-4 of the maximum).
#[inline]
fn scale_t(val: f32, lo: f32, hi: f32, log: bool) -> f32 {
    if log && hi > 0.0 {
        let floor = (hi * 1e-4).max(lo.max(1e-12));
        let l0 = floor.log10();
        let l1 = hi.max(floor * 1.01).log10();
        ((val.max(floor).log10() - l0) / (l1 - l0).max(1e-12)).clamp(0.0, 1.0)
    } else {
        ((val - lo) / (hi - lo).max(1e-30)).clamp(0.0, 1.0)
    }
}

#[inline]
fn with_alpha(c: Color32, a: u8) -> Color32 {
    let [r, g, b, _] = c.to_srgba_unmultiplied();
    Color32::from_rgba_unmultiplied(r, g, b, a)
}

#[inline]
fn mix_rgb(a: Color32, b: Color32, t: f32, alpha: u8) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let [ar, ag, ab, _] = a.to_srgba_unmultiplied();
    let [br, bg, bb, _] = b.to_srgba_unmultiplied();
    let lerp = |x: u8, y: u8| -> u8 { (x as f32 + (y as f32 - x as f32) * t).round().clamp(0.0, 255.0) as u8 };
    Color32::from_rgba_unmultiplied(lerp(ar, br), lerp(ag, bg), lerp(ab, bb), alpha)
}

// ---- Geometry & linear-algebra helpers ----------------------------------------------------------

fn norm_or(a: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let l = len(a);
    if l > 1e-12 && l.is_finite() { scale(a, 1.0 / l) } else { fallback }
}

/// Right-handed orthonormal basis `(u, v, w)` with `w` aligned to `axis` (exact identity for `+Z`).
fn ortho_basis(axis: [f64; 3]) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let w = norm_or(axis, [0.0, 0.0, 1.0]);
    if w[0].abs() < 0.9 {
        let v = norm_or(cross(w, [1.0, 0.0, 0.0]), [0.0, 1.0, 0.0]);
        let u = cross(v, w);
        (u, v, w)
    } else {
        let u = norm_or(cross([0.0, 1.0, 0.0], w), [0.0, 0.0, -1.0]);
        let v = cross(w, u);
        (u, v, w)
    }
}

fn expand_bounds(bounds: &mut Option<([f64; 3], [f64; 3])>, p: [f64; 3]) {
    if !p.iter().all(|v| v.is_finite()) {
        return;
    }
    match bounds {
        Some((lo, hi)) => {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        None => *bounds = Some((p, p)),
    }
}

fn nodes_bbox(nodes: &[[f32; 2]]) -> ([f32; 2], [f32; 2]) {
    let (mut lo, mut hi) = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);
    for &p in nodes {
        lo[0] = lo[0].min(p[0]);
        lo[1] = lo[1].min(p[1]);
        hi[0] = hi[0].max(p[0]);
        hi[1] = hi[1].max(p[1]);
    }
    if !lo[0].is_finite() { ([-0.05, -0.05], [0.05, 0.05]) } else { (lo, hi) }
}

fn domain_3d_diag(dom: &Mag3dDomainViz) -> f64 {
    if dom.verts.is_empty() {
        return 0.2;
    }
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in &dom.verts {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k] as f64);
            hi[k] = hi[k].max(p[k] as f64);
        }
    }
    len(sub(hi, lo)).max(1e-4)
}

fn tri_barycentric(pt: [f32; 2], a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> Option<[f32; 3]> {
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

fn tet_barycentric(p: [f64; 3], v0: [f64; 3], v1: [f64; 3], v2: [f64; 3], v3: [f64; 3]) -> Option<[f64; 4]> {
    let d0 = sub(v1, v0);
    let d1 = sub(v2, v0);
    let d2 = sub(v3, v0);
    let dp = sub(p, v0);
    let vol6 = dot(d0, cross(d1, d2));
    if vol6.abs() < 1e-30 {
        return None;
    }
    let inv = 1.0 / vol6;
    let w1 = dot(dp, cross(d1, d2)) * inv;
    let w2 = dot(d0, cross(dp, d2)) * inv;
    let w3 = dot(d0, cross(d1, dp)) * inv;
    let w0 = 1.0 - w1 - w2 - w3;
    let eps = -1e-3;
    if w0 >= eps && w1 >= eps && w2 >= eps && w3 >= eps { Some([w0, w1, w2, w3]) } else { None }
}

/// Whether the result has 3D magnetics domains with frames (the source of the volume).
fn has_3d_media(m: Option<&Mag3dViz>) -> bool {
    m.is_some_and(|m| m.domains.iter().any(|d| !d.frames.is_empty()))
}
