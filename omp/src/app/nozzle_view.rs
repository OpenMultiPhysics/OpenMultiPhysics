//! Nozzle view: the fields of the 2D axisymmetric and 3D finite-volume rocket nozzles (`CaseResult::nozzle_fields`,
//! `omp::gas::nozzle_fv::FieldViz`). Two displays share one selection (nozzle, field, colors):
//!
//! * the Nozzle tab: what has no place on the geometry, the key figures of the nozzle and its axial profiles
//!   (centerline and wall values along the axis);
//! * the 3D Animation: the nozzle as a surface of revolution of its wall (colored by the wall pressure) with the
//!   meridional plane inside (any stored or derived field, the sonic line, the throat) and a cross-section across the
//!   axis, placed on the mount body of the nozzle. [`NozzleView::card_ui`] holds its controls.
//!
//! Cells are indexed as in `FieldViz`: slab `i`, ring `j`, azimuth cell `k`; slabs beyond the exit (external region)
//! have `nj + nj_ext` rings. The upper half of the meridional plane shows the cells at azimuth `az_deg`, the lower half
//! those at azimuth `az_deg + π` (the same cell of an axisymmetric result).

use super::icons;
use super::viewer_layout;
use super::theme;
use super::viewkit::{self, Hover, KpiItem, UnitSel, fmt2};
use eframe::egui::{self, Color32, RichText, Vec2};
use egui_plot::LineStyle;
use omp::gas::nozzle_fv::FieldViz;
use omp::run::{CaseResult, Curve, CurveDomain, Snapshot};
use std::collections::HashMap;
use std::f64::consts::TAU;
use omp::colormap::Colormap;

type V3 = [f64; 3];
/// Triangle surface for the 3D view: vertices, triangles, per-vertex colors, shaded.
pub type Surf3 = (Vec<V3>, Vec<[u32; 3]>, Vec<Color32>, bool);

/// Domains or quasi-1D nozzle curves that the Nozzle view can show.
pub fn has_data(r: &CaseResult) -> bool {
    has_fields(r) || has_curves(r)
}

fn has_fields(r: &CaseResult) -> bool {
    r.nozzle_fields.iter().any(usable)
}

fn has_curves(r: &CaseResult) -> bool {
    r.curves.iter().any(|c| c.domain == CurveDomain::Nozzle)
}

fn usable(f: &FieldViz) -> bool {
    !f.frames.is_empty()
        && !f.fields.is_empty()
        && f.x.len() >= 2
        && f.r_wall.len() == f.x.len()
        && f.eta.len() == f.nj + f.nj_ext + 1
        && f.ni + f.ni_ext + 1 == f.x.len()
        && f.nth.len() >= f.nj
        && f.nj > 0
        && f.ni > 0
}

/// Times of the shared slider: nozzle field frame times (matches `field_every` cadence), else result
/// frames, else a single state for quasi-1D curve-only results.
pub fn times(r: &CaseResult) -> Vec<f64> {
    if let Some(f) = r.nozzle_fields.iter().filter(|f| usable(f)).max_by_key(|f| f.frames.len()) {
        return f.frames.iter().map(|x| x.t).collect();
    }
    if r.frame_count() > 0 {
        return r.frame_times();
    }
    if has_curves(r) {
        let n = r.sample_count();
        return vec![n.checked_sub(1).and_then(|i| r.time_at(i)).unwrap_or(0.0)];
    }
    vec![]
}

/// Field selected in the Nozzle view: stored from `FieldViz` or derived on the fly.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum NField {
    Stored(usize),
    Speed,
    Ur,
    Utheta,
    Schlieren,
    P0,
    T0,
}

impl NField {
    fn name(self, f: &FieldViz) -> String {
        match self {
            NField::Stored(i) => f.fields.get(i).map(|m| m.name.clone()).unwrap_or_default(),
            NField::Speed => "speed |u|".into(),
            NField::Ur => "radial velocity u_r".into(),
            NField::Utheta => "azimuthal velocity u_θ".into(),
            NField::Schlieren => "numerical schlieren |∇ρ|".into(),
            NField::P0 => "total pressure p0".into(),
            NField::T0 => "total temperature T0".into(),
        }
    }
    fn unit(self, f: &FieldViz) -> String {
        match self {
            NField::Stored(i) => f.fields.get(i).map(|m| m.unit.clone()).unwrap_or_default(),
            NField::Speed | NField::Ur | NField::Utheta => "m/s".into(),
            NField::Schlieren => "kg/m⁴".into(),
            NField::P0 => "Pa".into(),
            NField::T0 => "K".into(),
        }
    }
    fn signed(self, f: &FieldViz) -> bool {
        match self {
            NField::Stored(i) => f.fields.get(i).is_some_and(|m| m.signed),
            NField::Ur | NField::Utheta => true,
            _ => false,
        }
    }
    fn available(self, f: &FieldViz) -> bool {
        match self {
            NField::Stored(i) => i < f.fields.len(),
            NField::Speed => field_named(f, "axial velocity").is_some(),
            NField::Ur => field_named(f, "velocity y").is_some(),
            NField::Utheta => f.dim3 && field_named(f, "velocity z").is_some(),
            NField::Schlieren => field_named(f, "density").is_some(),
            NField::P0 => field_named(f, "pressure").is_some() && field_named(f, "mach").is_some(),
            NField::T0 => field_named(f, "temperature").is_some() && field_named(f, "mach").is_some(),
        }
    }
}

/// Computes all cell values of field `nf` for frame `fi` of `f`.
fn eval_field(f: &FieldViz, lay: &Layout, fi: usize, nf: NField) -> Option<Vec<f32>> {
    let fr = f.frames.get(fi)?;
    if let NField::Stored(idx) = nf {
        let q = fr.v.get(idx).filter(|q| q.len() == lay.nc)?;
        return Some((0..lay.nc).map(|c| q.get(c)).collect());
    }
    let get = |key: &str| field_named(f, key).and_then(|i| fr.v.get(i)).filter(|q| q.len() == lay.nc);
    match nf {
        NField::Stored(_) => unreachable!(),
        NField::Speed => {
            let ux = get("axial velocity")?;
            let uy = get("velocity y");
            let uz = get("velocity z");
            Some(
                (0..lay.nc)
                    .map(|c| {
                        let a = ux.get(c);
                        let b = uy.map_or(0.0, |q| q.get(c));
                        let d = uz.map_or(0.0, |q| q.get(c));
                        (a * a + b * b + d * d).sqrt()
                    })
                    .collect(),
            )
        }
        NField::Ur | NField::Utheta => {
            let uy = get("velocity y")?;
            let uz = get("velocity z");
            let mut out = vec![0.0f32; lay.nc];
            for i in 0..f.ni + f.ni_ext {
                for j in 0..Layout::rings(f, i) {
                    let nk = lay.nth(j);
                    for k in 0..nk {
                        let c = lay.base[i] + lay.off[j] + k;
                        let th = if f.dim3 { TAU * (k as f64 + 0.5) / nk as f64 } else { 0.0 };
                        let (vy, vz) = (uy.get(c) as f64, uz.map_or(0.0, |q| q.get(c) as f64));
                        out[c] = if nf == NField::Ur {
                            (vy * th.cos() + vz * th.sin()) as f32
                        } else {
                            (-vy * th.sin() + vz * th.cos()) as f32
                        };
                    }
                }
            }
            Some(out)
        }
        NField::Schlieren => {
            let rho = get("density")?;
            let mut out = vec![0.0f32; lay.nc];
            let xc = |i: usize| 0.5 * (f.x[i] + f.x[i + 1]) as f64;
            let rc = |i: usize, j: usize| {
                0.5 * (f.eta[j] + f.eta[j + 1]) as f64 * 0.5 * (f.r_wall[i] + f.r_wall[i + 1]) as f64
            };
            for i in 0..f.ni + f.ni_ext {
                let nr = Layout::rings(f, i);
                for j in 0..nr {
                    let nk = lay.nth(j);
                    for k in 0..nk {
                        let c = lay.base[i] + lay.off[j] + k;
                        let kc = |ii: usize, jj: usize| {
                            let n2 = lay.nth(jj);
                            let kk = (k * n2 / nk).min(n2 - 1);
                            lay.base[ii] + lay.off[jj] + kk
                        };
                        let i0 = if i > 0 && j < Layout::rings(f, i - 1) { i - 1 } else { i };
                        let i1 = if i + 1 < f.ni + f.ni_ext && j < Layout::rings(f, i + 1) { i + 1 } else { i };
                        let drdx = if i1 > i0 {
                            (rho.get(kc(i1, j)) - rho.get(kc(i0, j))) as f64 / (xc(i1) - xc(i0)).abs().max(1e-12)
                        } else {
                            0.0
                        };
                        let j0 = j.saturating_sub(1);
                        let j1 = (j + 1).min(nr - 1);
                        let drdr = if j1 > j0 {
                            (rho.get(kc(i, j1)) - rho.get(kc(i, j0))) as f64 / (rc(i, j1) - rc(i, j0)).abs().max(1e-12)
                        } else {
                            0.0
                        };
                        out[c] = (drdx * drdx + drdr * drdr).sqrt() as f32;
                    }
                }
            }
            Some(out)
        }
        NField::P0 | NField::T0 => {
            let p = get("pressure");
            let t = get("temperature");
            let rho = get("density");
            let mach = get("mach")?;
            let ux = get("axial velocity");
            let uy = get("velocity y");
            let uz = get("velocity z");
            if (nf == NField::P0 && p.is_none()) || (nf == NField::T0 && t.is_none()) {
                return None;
            }
            Some(
                (0..lay.nc)
                    .map(|c| {
                        let m = (mach.get(c) as f64).max(0.0);
                        let pv = p.map_or(0.0, |q| q.get(c) as f64);
                        let tv = t.map_or(0.0, |q| q.get(c) as f64);
                        let gamma = if let (Some(rq), Some(uxq)) = (rho, ux)
                            && m > 1e-3
                            && pv > 0.0
                        {
                            let u2 = (uxq.get(c) as f64).powi(2)
                                + uy.map_or(0.0, |q| q.get(c) as f64).powi(2)
                                + uz.map_or(0.0, |q| q.get(c) as f64).powi(2);
                            let a2 = u2 / (m * m);
                            (rq.get(c) as f64 * a2 / pv).clamp(1.05, 1.67)
                        } else {
                            1.4
                        };
                        let tau = 1.0 + 0.5 * (gamma - 1.0) * m * m;
                        if nf == NField::T0 { (tv * tau) as f32 } else { (pv * tau.powf(gamma / (gamma - 1.0))) as f32 }
                    })
                    .collect(),
            )
        }
    }
}

/// Robust range of a field: 0.5 … 99.5 % quantiles (or full min/max when `full`), symmetric for signed fields.
fn range_from_vals(vals: &[f32], signed: bool, full: bool) -> (f32, f32) {
    if !full && vals.len() >= 16 {
        let stride = (vals.len() / 200_000).max(1);
        let mut s: Vec<f32> = vals.iter().step_by(stride).copied().filter(|x| x.is_finite()).collect();
        if s.len() >= 8 {
            s.sort_by(|a, b| a.total_cmp(b));
            let at = |p: f64| s[((s.len() - 1) as f64 * p).round() as usize];
            let (lo, hi) = (at(0.005), at(0.995));
            if hi - lo >= 1e-12 * lo.abs().max(hi.abs()).max(1e-30) {
                return if signed {
                    let m = lo.abs().max(hi.abs());
                    (-m, m)
                } else {
                    (lo, hi)
                };
            }
        }
    }
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for &x in vals {
        if x.is_finite() {
            lo = lo.min(x);
            hi = hi.max(x);
        }
    }
    if !lo.is_finite() {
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

/// Cell numbering of a grid.
struct Layout {
    /// cells before the ring `j` of a slab (length rings + 1)
    off: Vec<usize>,
    /// first cell of every slab
    base: Vec<usize>,
    /// all cells
    nc: usize,
}

impl Layout {
    fn new(f: &FieldViz) -> Layout {
        let rings = f.nj + f.nj_ext;
        let nth = |j: usize| f.nth.get(j).or(f.nth.last()).copied().unwrap_or(1).max(1);
        let mut off = vec![0usize];
        for j in 0..rings {
            off.push(off[j] + nth(j));
        }
        let mut base = vec![];
        let mut s = 0;
        for i in 0..f.ni + f.ni_ext {
            base.push(s);
            s += off[Self::rings(f, i)];
        }
        Layout { off, base, nc: s }
    }
    fn rings(f: &FieldViz, i: usize) -> usize {
        if i < f.ni { f.nj } else { f.nj + f.nj_ext }
    }
    fn nth(&self, j: usize) -> usize {
        self.off[j + 1] - self.off[j]
    }
    /// Cell of the meridional plane at `az_deg` (upper) or `az_deg + 180°` (lower).
    fn cell_az(&self, f: &FieldViz, i: usize, j: usize, az_deg: f64, upper: bool) -> usize {
        let nk = self.nth(j);
        let k = if !f.dim3 || nk <= 1 {
            0
        } else {
            let deg = (az_deg + if upper { 0.0 } else { 180.0 }).rem_euclid(360.0);
            ((deg / 360.0) * nk as f64).floor() as usize % nk
        };
        self.base[i] + self.off[j] + k
    }
    /// Cell of the upper (azimuth 0) or lower (azimuth π) half of the meridional plane.
    #[allow(dead_code)]
    fn cell(&self, f: &FieldViz, i: usize, j: usize, upper: bool) -> usize {
        self.cell_az(f, i, j, 0.0, upper)
    }
}

fn frame_at(f: &FieldViz, t: f64) -> usize {
    let i = f.frames.partition_point(|x| x.t < t);
    if i == 0 {
        0
    } else if i >= f.frames.len() {
        f.frames.len() - 1
    } else if (f.frames[i].t - t).abs() < (t - f.frames[i - 1].t).abs() {
        i
    } else {
        i - 1
    }
}

fn field_named(f: &FieldViz, key: &str) -> Option<usize> {
    f.fields.iter().position(|m| m.name.to_lowercase().contains(key))
}

/// Body whose frame the nozzle frame refers to; None: the model frame.
fn mount_body(f: &FieldViz) -> Option<usize> {
    f.body.and_then(|b| usize::try_from(b).ok())
}

pub struct NozzleView {
    pub domain: usize,
    pub field: NField,
    /// color scale over the whole run (else per frame)
    pub fixed: bool,
    pub log_color: bool,
    /// azimuth angle [deg] of the upper half of the meridional plane (the lower half is +180°); also the cells of the
    /// axial profiles
    pub az_deg: f64,
    /// axial position fraction (0..1) of the (r, θ) cross-section
    pub slice_x: f64,
    /// 3D animation: show the (r, θ) cross-section of a 3D nozzle at `slice_x`
    pub cross3: bool,
    /// show 1D axial profiles and performance KPIs below the field
    pub show_profiles: bool,
    /// overlay wall (j = nj - 1) profiles alongside centerline in live 1D axial view
    pub wall_profile: bool,
    /// 3D animation: M = 1 sonic line in the meridional plane
    pub show_sonic: bool,
    /// 3D animation: the throat as a circle
    pub show_throat: bool,
    /// 3D animation: show the nozzle, color its wall by the pressure, show the meridional plane
    pub show3: bool,
    pub wall_p: bool,
    pub plane3: bool,
    /// the plane also in the external region (plume), translucent
    pub plane_ext: bool,
    /// full minimum-maximum range instead of the 0.5 … 99.5 % quantiles
    pub full: bool,
    last_dark: bool,
    ranges: HashMap<(usize, usize, usize, usize, NField, Option<usize>, bool), (f32, f32)>,
    init: Option<(usize, usize, usize, usize, usize)>,
    cache3: Option<(Key3, Vec<Surf3>, Vec<Line3>)>,
    /// pose of the mount body (position, quaternion) the nozzle was last placed at, for the read-out
    pose: ([f64; 3], [f64; 4]),
    /// cell values of the plane's field for the read-out: (domain, frame, field, frames ptr)
    probe: Option<((usize, usize, NField, usize), Vec<f32>)>,
}

/// A line of the nozzle in its own frame: end points and kind (0: sonic line, 1: throat).
type Line3 = (V3, V3, u8);

#[derive(Clone, Copy, PartialEq, Eq)]
struct Key3 {
    case: usize,
    domain: usize,
    fi: usize,
    field: NField,
    ptr: usize,
    len: usize,
    wall_p: bool,
    plane3: bool,
    fixed: bool,
    plane_ext: bool,
    full: bool,
    log_color: bool,
    /// the scene colormap probed at three points (the colors are cached)
    cm_probe: [[u8; 4]; 3],
    az_bits: u64,
    cross3: bool,
    sonic3: bool,
    throat3: bool,
    slice_bits: u64,
}

impl Default for NozzleView {
    fn default() -> Self {
        NozzleView {
            domain: 0,
            field: NField::Stored(0),
            fixed: true,
            log_color: false,
            az_deg: 0.0,
            slice_x: 0.85,
            cross3: false,
            show_profiles: true,
            wall_profile: false,
            show_sonic: true,
            show_throat: true,
            show3: true,
            wall_p: true,
            plane3: true,
            plane_ext: false,
            full: false,
            last_dark: true,
            ranges: Default::default(),
            init: None,
            cache3: None,
            pose: ([0.0; 3], [1.0, 0.0, 0.0, 0.0]),
            probe: None,
        }
    }
}

impl NozzleView {
    pub fn reset(&mut self) {
        self.init = None;
        self.cache3 = None;
        self.probe = None;
        self.ranges.clear();
        self.domain = 0;
        self.field = NField::Stored(0);
    }

    fn dom<'a>(&mut self, r: &'a CaseResult) -> Option<&'a FieldViz> {
        let ok: Vec<usize> = (0..r.nozzle_fields.len()).filter(|i| usable(&r.nozzle_fields[*i])).collect();
        let d = if ok.contains(&self.domain) { self.domain } else { *ok.first()? };
        self.domain = d;
        let f = &r.nozzle_fields[d];
        if !self.field.available(f) {
            self.field = NField::Stored(0);
        }
        Some(f)
    }

    /// Defaults for a result shown for the first time: Mach number.
    fn ensure_init(&mut self, case: usize, r: &CaseResult) {
        let key = (
            case,
            r.nozzle_fields.as_ptr() as usize,
            r.nozzle_fields.len(),
            r.curves.as_ptr() as usize,
            r.curves.len(),
        );
        if self.init == Some(key) {
            return;
        }
        self.init = Some(key);
        self.cache3 = None;
        self.probe = None;
        self.ranges.clear();
        if let Some(f) = self.dom(r) {
            if let Some(m) = field_named(f, "mach").or_else(|| field_named(f, "pressure")) {
                self.field = NField::Stored(m);
            }
        }
    }

    /// Color range of field `nf`: over the whole run (`frame` None) or of one frame; robust unless `full`.
    fn rng(&mut self, case: usize, f: &FieldViz, nf: NField, frame: Option<usize>) -> (f32, f32) {
        let key = (case, self.domain, f.frames.as_ptr() as usize, f.frames.len(), nf, frame, self.full);
        if let Some(r) = self.ranges.get(&key) {
            return *r;
        }
        let lay = Layout::new(f);
        let signed = nf.signed(f);
        let rg = match frame {
            Some(fi) => {
                eval_field(f, &lay, fi, nf).map(|v| range_from_vals(&v, signed, self.full)).unwrap_or((0.0, 1.0))
            }
            None => {
                let nframes = f.frames.len();
                let step = (nframes / 24).max(1);
                let mut sample = Vec::new();
                for fi in (0..nframes).step_by(step) {
                    if let Some(v) = eval_field(f, &lay, fi, nf) {
                        let s = (v.len() / 20_000).max(1);
                        sample.extend(v.into_iter().step_by(s).filter(|x| x.is_finite()));
                    }
                }
                if nframes > 1
                    && !(nframes - 1).is_multiple_of(step)
                    && let Some(v) = eval_field(f, &lay, nframes - 1, nf)
                {
                    let s = (v.len() / 20_000).max(1);
                    sample.extend(v.into_iter().step_by(s).filter(|x| x.is_finite()));
                }
                range_from_vals(&sample, signed, self.full)
            }
        };
        self.ranges.insert(key, rg);
        rg
    }

    fn all_fields(f: &FieldViz) -> Vec<NField> {
        let mut out: Vec<NField> = (0..f.fields.len()).map(NField::Stored).collect();
        for d in [NField::Speed, NField::Ur, NField::Utheta, NField::Schlieren, NField::P0, NField::T0] {
            if d.available(f) {
                out.push(d);
            }
        }
        out
    }

    fn domain_list(&mut self, ui: &mut egui::Ui, r: &CaseResult) {
        let ids: Vec<usize> = (0..r.nozzle_fields.len()).filter(|i| usable(&r.nozzle_fields[*i])).collect();
        if ids.len() > 1 {
            ui.label(RichText::new("Nozzle").strong());
            for i in ids {
                let f = &r.nozzle_fields[i];
                if ui
                    .radio(self.domain == i, &f.comp)
                    .on_hover_text(format!(
                        "{} grid {} × {} cells{}, {} frames",
                        if f.dim3 { "3D" } else { "axisymmetric" },
                        f.ni,
                        f.nj,
                        if f.ni_ext > 0 { " + external region" } else { "" },
                        f.frames.len()
                    ))
                    .clicked()
                {
                    self.domain = i;
                }
            }
            ui.separator();
        }
    }

    /// Selector of the Nozzle tab.
    pub fn tree(&mut self, ui: &mut egui::Ui, r: &CaseResult) {
        let dark = ui.visuals().dark_mode;
        self.last_dark = dark;
        self.domain_list(ui, r);
        let Some(dim3) = self.dom(r).map(|f| f.dim3) else {
            if has_curves(r) {
                viewkit::section_header(ui, "Quasi-1D nozzle", None);
                ui.label(
                    RichText::new(
                        "Showing 1D axial profiles and performance metrics from the steady / quasi-1D nozzle solution.",
                    )
                    .small()
                    .weak(),
                );
            }
            return;
        };
        viewkit::section_header(ui, "Axial profiles", None);
        ui.checkbox(&mut self.show_profiles, "1D axial profiles & KPIs");
        if self.show_profiles {
            ui.checkbox(&mut self.wall_profile, "Include wall profile in 1D plots")
                .on_hover_text("Overlay wall-ring (r = r_wall) values alongside centerline values in live 1D profiles");
            if dim3 {
                ui.add(egui::Slider::new(&mut self.az_deg, 0.0..=360.0).suffix("°").text("azimuth"))
                    .on_hover_text("Azimuth angle θ of the cells of the profiles");
            }
        }
        ui.add_space(4.0);
        ui.label(
            RichText::new("The field in the meridional plane is shown on the nozzle in the 3D scene.")
                .small()
                .weak(),
        );
    }

    /// A colormap that suits the field of the plane (diverging for a signed one); the caller applies it only while
    /// the user has not picked a colormap.
    pub fn suggested_colormap(&mut self, r: &CaseResult) -> Option<Colormap> {
        let f = self.dom(r)?;
        self.field.signed(f).then_some(Colormap::Coolwarm)
    }

    /// The nozzle card of the 3D scene's filters: the nozzle on or off, its field in the meridional plane (sonic
    /// line, throat), a cross-section across the axis, the wall pressure and the colors. `force_open` opens it.
    pub fn card_ui(&mut self, ui: &mut egui::Ui, r: &CaseResult, force_open: bool) {
        self.last_dark = ui.visuals().dark_mode;
        if !has_fields(r) {
            return;
        }
        let salt = "r3d_card_nozzle";
        if force_open {
            let oid = ui.make_persistent_id(salt).with("open");
            ui.ctx().data_mut(|d| d.insert_temp(oid, true));
            // a chip asks to see the nozzle: switch the layer on
            self.show3 = true;
        }
        let mut on = self.show3;
        viewkit::filter_card(ui, salt, icons::views::NOZZLE, "Nozzle flow", &mut on, false, |ui| {
            self.domain_list(ui, r);
            let Some(f) = self.dom(r).cloned() else { return };
            ui.horizontal_wrapped(|ui| {
                ui.label("Field");
                egui::ComboBox::from_id_salt("noz3_field").selected_text(self.field.name(&f)).width(170.0).show_ui(
                    ui,
                    |ui| {
                        egui::ScrollArea::vertical().max_height(320.0).show(ui, |ui| {
                            for nf in Self::all_fields(&f) {
                                let u = UnitSel::get(ui.ctx(), &nf.unit(&f));
                                let lbl = if u.shown.is_empty() || u.shown == "-" {
                                    nf.name(&f)
                                } else {
                                    format!("{} [{}]", nf.name(&f), u.shown)
                                };
                                ui.selectable_value(&mut self.field, nf, lbl);
                            }
                        });
                    },
                );
            });
            ui.checkbox(&mut self.plane3, "Meridional plane inside")
                .on_hover_text("The field on the plane through the axis (upper half at the azimuth, lower half opposite)");
            if self.plane3 {
                if f.ni_ext > 0 && f.nj_ext > 0 {
                    ui.checkbox(&mut self.plane_ext, "Also in the external region (translucent)");
                }
                if field_named(&f, "mach").is_some() {
                    ui.checkbox(&mut self.show_sonic, "Sonic line (M = 1)")
                        .on_hover_text("The Mach = 1 contour in the meridional plane");
                }
            }
            if f.dim3 {
                ui.add(egui::Slider::new(&mut self.az_deg, 0.0..=360.0).suffix("°").text("Azimuth"))
                    .on_hover_text("Azimuth angle θ of the upper half of the plane (the lower half is θ + 180°)");
            }
            ui.checkbox(&mut self.show_throat, "Throat circle");
            if f.dim3 {
                ui.checkbox(&mut self.cross3, "Cross-section (r–θ)")
                    .on_hover_text("The field on a plane across the axis, at the axial station below");
                if self.cross3 {
                    let x0 = f.x[0] as f64;
                    let x1 = *f.x.last().unwrap() as f64;
                    let x_phys = x0 + self.slice_x.clamp(0.0, 1.0) * (x1 - x0);
                    let u_len = UnitSel::get(ui.ctx(), "m");
                    ui.horizontal_wrapped(|ui| {
                        ui.add(egui::Slider::new(&mut self.slice_x, 0.0..=1.0).max_decimals(2).text("Station"))
                            .on_hover_text("Axial station along the nozzle (0: inlet, 1: exit or end)");
                        ui.label(RichText::new(format!("x = {} {}", fmt2(u_len.v(x_phys)), u_len.shown)).small().weak());
                    });
                }
            }
            ui.separator();
            ui.checkbox(&mut self.wall_p, "Color the wall by the pressure");
            ui.checkbox(&mut self.log_color, "Logarithmic color scale")
                .on_hover_text("Logarithmic color mapping for positive fields (pressure, density, schlieren)");
            ui.checkbox(&mut self.fixed, "One color scale for the whole run");
            ui.checkbox(&mut self.full, "Full min–max color range").on_hover_text(
                "Off: 0.5 … 99.5 % of the cell values (a few floor-limited cells do not set the scale; values beyond are clamped)",
            );
        });
        self.show3 = on;
    }

    /// The Nozzle tab: the key figures and the axial profiles. The field of the meridional plane is shown on the
    /// nozzle in the 3D scene.
    pub fn show(&mut self, ui: &mut egui::Ui, case: usize, r: &CaseResult, t: f64) {
        self.last_dark = ui.visuals().dark_mode;
        self.ensure_init(case, r);
        if !has_fields(r) {
            self.show_quasi_1d(ui, r, t);
            return;
        }
        let Some(f) = self.dom(r).cloned() else { return };
        let lay = Layout::new(&f);
        let fi = frame_at(&f, t);
        let fr_t = f.frames[fi].t;
        let comp_name = f.comp.clone();
        let dark = ui.visuals().dark_mode;
        egui::Frame::new().fill(theme::page_fill(dark)).inner_margin(egui::Margin::same(12)).show(ui, |ui| {
            egui::ScrollArea::vertical().id_salt("nozzle_dash_scroll").auto_shrink([false, false]).show(ui, |ui| {
                viewkit::in_3d_row(ui, &[("Nozzle flow", "nozzle")]);
                ui.add_space(6.0);
                self.render_kpi_strip(ui, r, Some((&f, fi, &lay)), &comp_name, fr_t);
                let vis_prof = viewer_layout::is_visible(ui.ctx(), "nozzle", "profiles", true);
                if self.show_profiles && vis_prof {
                    ui.add_space(10.0);
                    self.profiles_grid(ui, r, Some((&f, fi, &lay)), &comp_name);
                } else if !vis_prof {
                    ui.add_space(6.0);
                    ui.label(RichText::new("Nozzle profiles are hidden — use Layout ▾ to restore.").small().weak());
                }
            });
        });
    }

    /// Quasi-1D nozzle view: KPI summary strip + 2-column 1D axial profile cards.
    fn show_quasi_1d(&mut self, ui: &mut egui::Ui, r: &CaseResult, t: f64) {
        let dark = ui.visuals().dark_mode;
        let comp =
            r.curves.iter().find(|c| c.domain == CurveDomain::Nozzle).map(|c| c.comp.clone()).unwrap_or_default();
        egui::Frame::new()
            .fill(theme::page_fill(dark))
            .inner_margin(egui::Margin::same(12))
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .id_salt("nozzle_q1d_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        self.render_kpi_strip(ui, r, None, &comp, t);
                        if viewer_layout::is_visible(ui.ctx(), "nozzle", "profiles", true) {
                            self.profiles_grid(ui, r, None, &comp);
                        } else {
                            ui.add_space(6.0);
                            ui.label(RichText::new("Nozzle profiles are hidden — use Layout ▾ to restore.").small().weak());
                        }
                    });
            });
    }

    /// Equal-width top KPI strip drawn from available nozzle channels, metrics, and field values.
    fn render_kpi_strip(
        &self,
        ui: &mut egui::Ui,
        r: &CaseResult,
        fv: Option<(&FieldViz, usize, &Layout)>,
        comp: &str,
        t: f64,
    ) {
        let base_comp = comp.split(" (").next().unwrap_or(comp);
        let time = r.time_cow();
        let chan_val = |name: &str| -> Option<(f64, String)> {
            let idx = r.channels.iter().position(|c| (c.comp == comp || c.comp == base_comp) && c.name == name)?;
            let d = r.channel_cow(idx);
            if d.is_empty() {
                return None;
            }
            let k = time.partition_point(|x| *x < t).min(d.len() - 1);
            let v = d[k];
            v.is_finite().then(|| (v, r.channels[idx].unit.clone()))
        };
        let metric_val = |keys: &[&str]| -> Option<(f64, String)> {
            for k in keys {
                if let Some(m) = r.metrics.iter().find(|m| (m.0 == comp || m.0 == base_comp) && m.1.contains(k)) {
                    if m.2.is_finite() {
                        return Some((m.2, m.3.clone()));
                    }
                }
            }
            None
        };
        // Exit Mach from channel, metric, or centerline exit cell of FieldViz
        let exit_mach = chan_val("exit Mach")
            .or_else(|| metric_val(&["exit Mach", "Mach (exit)"]))
            .or_else(|| {
                let (f, fi, lay) = fv?;
                let idx = field_named(f, "mach")?;
                let q = f.frames[fi].v.get(idx).filter(|q| q.len() == lay.nc)?;
                let v = q.get(lay.cell_az(f, f.ni.saturating_sub(1), 0, self.az_deg, true)) as f64;
                v.is_finite().then(|| (v, String::new()))
            });
        // Chamber / inlet pressure fallback from FieldViz when channel/metric absent
        let p_ch = chan_val("chamber pressure")
            .or_else(|| metric_val(&["chamber pressure", "stagnation pressure"]))
            .or_else(|| {
                let (f, fi, lay) = fv?;
                let idx = field_named(f, "pressure")?;
                let q = f.frames[fi].v.get(idx).filter(|q| q.len() == lay.nc)?;
                let v = q.get(lay.cell_az(f, 0, 0, self.az_deg, true)) as f64;
                v.is_finite().then(|| (v, f.fields[idx].unit.clone()))
            });

        let candidates: [(&str, Option<(f64, String)>); 7] = [
            ("Exit Mach", exit_mach),
            ("Thrust", chan_val("thrust").or_else(|| metric_val(&["thrust (final", "thrust"]))),
            (
                "Specific impulse",
                chan_val("specific impulse")
                    .or_else(|| metric_val(&["specific impulse", "Isp (back pressure)", "Isp (vacuum)"])),
            ),
            ("Mass flow", chan_val("mass flow").or_else(|| metric_val(&["mass flow"]))),
            ("Chamber pressure", p_ch),
            (
                "Thrust coeff. C_F",
                chan_val("thrust coefficient")
                    .or_else(|| metric_val(&["thrust coefficient", "C_F (back pressure)", "C_F (vacuum)"])),
            ),
            ("Shock x", chan_val("shock position (from throat)").or_else(|| metric_val(&["shock position"]))),
        ];

        // largest recorded value of a channel with a time history (its figure then reads "now")
        let run_peak = |name: &str| -> Option<f64> {
            let idx = r.channels.iter().position(|c| (c.comp == comp || c.comp == base_comp) && c.name == name)?;
            let d = r.channel_cow(idx);
            (d.len() > 1).then(|| d.iter().copied().filter(|v| v.is_finite()).reduce(f64::max))?
        };

        // Collect up to 5 populated KPI tiles with owned formatted strings
        let mut owned: Vec<(String, String, String, Option<String>)> = Vec::with_capacity(5);
        for (label, val) in candidates {
            if owned.len() >= 5 {
                break;
            }
            if let Some((v, u)) = val {
                let u_nat = if u == "-" { "" } else { u.as_str() };
                let sel = UnitSel::get(ui.ctx(), u_nat);
                let peak = match label {
                    "Thrust" => run_peak("thrust"),
                    "Specific impulse" => run_peak("specific impulse"),
                    "Mass flow" => run_peak("mass flow"),
                    "Chamber pressure" => run_peak("chamber pressure"),
                    _ => None,
                };
                let title = if peak.is_some() { format!("{label} now") } else { label.to_string() };
                let note = peak.map(|p| format!("run peak {}", fmt2(sel.v(p))));
                owned.push((title, fmt2(sel.v(v)), sel.shown, note));
            }
        }
        if !owned.is_empty() {
            let items: Vec<KpiItem<'_>> = owned
                .iter()
                .map(|(l, v, u, note)| {
                    let item = KpiItem::new(l, v.as_str(), u.as_str());
                    match note {
                        Some(n) => item.with_note(n, None),
                        None => item,
                    }
                })
                .collect();
            viewkit::kpi_strip(ui, &items);
            ui.add_space(4.0);
        }
    }

    fn profiles_grid(
        &mut self,
        ui: &mut egui::Ui,
        r: &CaseResult,
        fv: Option<(&FieldViz, usize, &Layout)>,
        comp: &str,
    ) {
        let dark = ui.visuals().dark_mode;
        let mut curves: Vec<&Curve> = r.curves.iter().filter(|c| c.domain == CurveDomain::Nozzle).collect();
        let using_live = curves.is_empty() && fv.is_some();
        // Fallback live axial centerline (and optional wall) profiles from FieldViz if no CurveDomain::Nozzle curves were stored
        let mut live_curves: Vec<Curve> = vec![];
        if curves.is_empty()
            && let Some((f, fi, lay)) = fv
        {
            let xs: Vec<f64> =
                (0..f.ni + f.ni_ext).map(|i| 0.5 * (f.x[i] + f.x[i + 1]) as f64 - f.x[0] as f64).collect();
            let xs_wall: Vec<f64> = (0..f.ni).map(|i| 0.5 * (f.x[i] + f.x[i + 1]) as f64 - f.x[0] as f64).collect();
            for (key, nm, unit, log_y) in [
                ("mach", "axis Mach number", "-", false),
                ("pressure", "axis pressure", "Pa", true),
                ("temperature", "axis temperature", "K", false),
            ] {
                if let Some(idx) = field_named(f, key)
                    && let Some(q) = f.frames[fi].v.get(idx).filter(|q| q.len() == lay.nc)
                {
                    let y: Vec<f64> =
                        (0..f.ni + f.ni_ext).map(|i| q.get(lay.cell_az(f, i, 0, self.az_deg, true)) as f64).collect();
                    live_curves.push(Curve {
                        comp: f.comp.clone(),
                        name: nm.into(),
                        x_name: "x from nozzle inlet".into(),
                        x_unit: "m".into(),
                        unit: unit.into(),
                        x: xs.clone(),
                        y,
                        log_x: false,
                        log_y,
                        domain: CurveDomain::Nozzle,
                    });
                    if self.wall_profile && f.nj > 1 {
                        let yw: Vec<f64> = (0..f.ni)
                            .map(|i| q.get(lay.cell_az(f, i, f.nj - 1, self.az_deg, true)) as f64)
                            .collect();
                        live_curves.push(Curve {
                            comp: f.comp.clone(),
                            name: nm.replace("axis ", "wall "),
                            x_name: "x from nozzle inlet".into(),
                            x_unit: "m".into(),
                            unit: unit.into(),
                            x: xs_wall.clone(),
                            y: yw,
                            log_x: false,
                            log_y,
                            domain: CurveDomain::Nozzle,
                        });
                    }
                }
            }
        }
        let src: Vec<&Curve> =
            if curves.is_empty() { live_curves.iter().collect() } else { curves.drain(..).collect() };
        if src.is_empty() {
            return;
        }
        let nozzle_comps: Vec<&str> = src.iter().map(|c| c.comp.as_str()).collect();
        // Group by (y unit, log_y)
        let mut groups: Vec<(String, bool)> = vec![];
        for c in &src {
            let g = (c.unit.clone(), c.log_y);
            if !groups.contains(&g) {
                groups.push(g);
            }
        }
        let shown_t = fv.filter(|_| using_live).map(|(f, fi, _)| f.frames[fi].t);
        let shock = self.shock_x(r, fv.map(|(f, _, _)| f), comp, shown_t);
        let ctx = ui.ctx().clone();
        let avail = ui.available_width().max(220.0);
        let gap = 10.0;
        let cols = viewer_layout::grid_columns(&ctx, "nozzle", groups.len(), avail, 740.0);
        let col_w = ((avail - gap * (cols.saturating_sub(1) as f32)) / cols as f32).max(200.0);
        let base_ph = if fv.is_some() { 195.0 } else { 240.0 };
        let ph = viewer_layout::scaled_height(&ctx, "nozzle", "profiles", base_ph, 120.0, 600.0);
        let link = egui::Id::unique(("noz_axial_link", comp));
        let mut card_idx = 0usize;
        for row in groups.chunks(cols) {
            let row_w = if row.len() == 1 && cols > 1 { avail } else { col_w };
            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = gap;
                for (unit, log_y) in row {
                    let is_first = card_idx == 0;
                    card_idx += 1;
                    let members: Vec<&Curve> =
                        src.iter().copied().filter(|c| &c.unit == unit && c.log_y == *log_y).collect();
                    let ynat = if unit == "-" { "" } else { unit.as_str() };
                    let (xs, ys) = (UnitSel::get(ui.ctx(), "m"), UnitSel::get(ui.ctx(), ynat));
                    let ly = *log_y;
                    let card_title = if unit == "-" {
                        "Axial Mach & ratio"
                    } else if unit == "Pa" {
                        if ly { "Axial pressure (log)" } else { "Axial pressure" }
                    } else if unit == "K" {
                        "Axial temperature"
                    } else if ly {
                        "Axial profile (log)"
                    } else {
                        "Axial profile"
                    };
                    ui.allocate_ui(Vec2::new(row_w, ph + 44.0), |ui| {
                        viewkit::chart_card(
                            ui,
                            card_title,
                            Some(&ys.shown),
                            |ui| {
                                viewkit::chart_menu(ui, card_title, ("x from inlet", &xs.shown), || {
                                    members
                                        .iter()
                                        .map(|c| viewkit::ChartSeries {
                                            name: series_label(&c.name, &c.comp, &nozzle_comps),
                                            unit: ys.shown.clone(),
                                            pts: std::sync::Arc::new(
                                                c.x.iter().zip(&c.y).map(|(x, y)| [xs.v(*x), ys.v(*y)]).collect(),
                                            ),
                                        })
                                        .collect()
                                });
                                if is_first && using_live {
                                    viewkit::toggle_chip(
                                        ui,
                                        &mut self.wall_profile,
                                        "Wall profile",
                                        "Overlay wall-ring values (r = r_wall) on the axial plots",
                                    );
                                }
                            },
                            |ui| {
                                let mut plot = viewkit::with_legend(
                                    ui,
                                    viewkit::plot(("noz_prof", unit, ly, &xs.shown, &ys.shown))
                                        .width((row_w - 22.0).max(160.0))
                                        .height(ph)
                                        .link_axis(link, [true, false]),
                                );
                                if ly {
                                    let spacer = |i: egui_plot::GridInput| {
                                        if i.bounds.1 - i.bounds.0 < 3.0 {
                                            [0.1, 0.5, 1.0]
                                        } else {
                                            [1.0, 2.0, 10.0]
                                        }
                                    };
                                    plot = plot
                                        .y_grid_spacer(egui_plot::uniform_grid_spacer(spacer))
                                        .y_axis_formatter(|m, _| viewkit::log_tick(m.value));
                                }
                                let resp = plot.show(ui, |pu| {
                                    let mut hv = Hover::begin_scaled(pu, Some(link), [true, !ly]);
                                    for (ci, c) in members.iter().enumerate() {
                                        let pts: Vec<[f64; 2]> = c
                                            .x
                                            .iter()
                                            .zip(&c.y)
                                            .filter_map(|(x, y)| {
                                                if !x.is_finite() || !y.is_finite() {
                                                    return None;
                                                }
                                                let yv = ys.v(*y);
                                                if ly && !(yv > 0.0) {
                                                    return None;
                                                }
                                                Some([xs.v(*x), if ly { yv.log10() } else { yv }])
                                            })
                                            .collect();
                                        hv.line(
                                            pu,
                                            series_label(&c.name, &c.comp, &nozzle_comps),
                                            viewkit::pal_for(ci, dark),
                                            1.8,
                                            LineStyle::Solid,
                                            &ys.shown,
                                            pts,
                                        );
                                    }
                                    hv
                                });
                                if let Some(sx) = shock {
                                    let col = theme::warn(dark);
                                    viewkit::now_line(ui, &resp.transform, xs.v(sx), col);
                                    let px = resp.transform.position_from_point_x(xs.v(sx));
                                    let frame = *resp.transform.frame();
                                    if frame.x_range().contains(px) {
                                        ui.painter_at(frame).text(
                                            egui::pos2(px + 3.0, frame.top() + 2.0),
                                            egui::Align2::LEFT_TOP,
                                            "shock",
                                            egui::FontId::proportional(theme::FONT_MIN),
                                            col,
                                        );
                                    }
                                }
                                resp.inner.paint_with(ui, &resp.transform, "x", &xs.shown, &|x| x, &move |y| {
                                    if ly { 10f64.powf(y) } else { y }
                                });
                                viewkit::axis_chips(
                                    ui,
                                    &resp.response,
                                    &resp.transform,
                                    Some(("x from inlet", "m")),
                                    Some((
                                        if unit == "-" {
                                            "Mach / ratio"
                                        } else if ly {
                                            "log scale"
                                        } else {
                                            ""
                                        },
                                        ynat,
                                    )),
                                );
                            },
                        );
                    });
                }
            });
            ui.add_space(gap);
        }
        viewer_layout::resize_height_handle(ui, "nozzle", "profiles", ph, base_ph, 120.0, 600.0);
    }

    /// The nozzle for the 3D Animation at the time of `snap`: translucent wall (colored by the wall pressure), the
    /// meridional plane inside, the contour lines and the bounds. `cm` is the colormap of the view.
    pub fn frame3(&mut self, case: usize, r: &CaseResult, snap: &Snapshot, cm: &dyn Fn(f32) -> Color32) -> Nozzle3 {
        let mut out = Nozzle3::default();
        if !self.show3 || !has_fields(r) {
            return out;
        }
        self.ensure_init(case, r);
        let (domain, wall_p, plane3) = (self.domain, self.wall_p, self.plane3);
        let Some(f) = self.dom(r).cloned() else { return out };
        let lay = Layout::new(&f);
        let fi = frame_at(&f, snap.t);
        let field = if self.field.available(&f) { self.field } else { NField::Stored(0) };
        let (plane_ext, full, fixed, log_color) = (self.plane_ext, self.full, self.fixed, self.log_color);
        let (cross3, sonic3, throat3) = (self.cross3 && f.dim3, self.show_sonic, self.show_throat);
        let key = Key3 {
            case,
            domain,
            fi,
            field,
            ptr: f.frames.as_ptr() as usize,
            len: f.frames.len(),
            wall_p,
            plane3,
            fixed,
            plane_ext,
            full,
            log_color,
            cm_probe: [cm(0.0), cm(0.5), cm(1.0)].map(|c| c.to_array()),
            az_bits: self.az_deg.to_bits(),
            cross3,
            sonic3,
            throat3,
            slice_bits: self.slice_x.to_bits(),
        };
        if self.cache3.as_ref().is_none_or(|(k, _, _)| *k != key) {
            let mut surfs: Vec<Surf3> = vec![];
            let mut lines3: Vec<Line3> = vec![];
            let eval_col = |t01: f32| -> Color32 { cm(t01.clamp(0.0, 1.0)) };
            let vals_opt = if plane3 || cross3 { eval_field(&f, &lay, fi, field) } else { None };
            if let Some(vals) = &vals_opt {
                let (lo, hi) = self.rng(case, &f, field, if fixed { None } else { Some(fi) });
                let use_log = log_color && !field.signed(&f) && hi > 0.0;
                let (c_lo, c_hi) = if use_log {
                    let lhi = hi.max(1e-30).log10();
                    let llo = lo.max(hi * 1e-6).max(1e-30).log10().min(lhi - 0.1);
                    (llo, lhi)
                } else {
                    (lo, hi)
                };
                let color_of = |raw: f32, ext: bool| -> Color32 {
                    let mv = if use_log { raw.max(1e-30).log10() } else { raw };
                    let col = eval_col(((mv - c_lo) / (c_hi - c_lo).max(1e-30)).clamp(0.0, 1.0));
                    // the external region (plume) is translucent
                    if ext { Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 80) } else { col }
                };
                if plane3 {
                    let (mut v, mut t, mut c) = (vec![], vec![], vec![]);
                    for i in 0..(if plane_ext { f.ni + f.ni_ext } else { f.ni }) {
                        let (xa, xb, ra, rb) =
                            (f.x[i] as f64, f.x[i + 1] as f64, f.r_wall[i] as f64, f.r_wall[i + 1] as f64);
                        for j in 0..Layout::rings(&f, i) {
                            let (ea, eb) = (f.eta[j] as f64, f.eta[j + 1] as f64);
                            for upper in [true, false] {
                                let raw = vals[lay.cell_az(&f, i, j, self.az_deg, upper)];
                                let col = color_of(raw, i >= f.ni);
                                let sgn = if upper { 1.0 } else { -1.0 };
                                let n = v.len() as u32;
                                for (x, y) in [(xa, ea * ra), (xb, ea * rb), (xb, eb * rb), (xa, eb * ra)] {
                                    v.push([x, sgn * y, 0.0]);
                                    c.push(col);
                                }
                                t.push([n, n + 1, n + 2]);
                                t.push([n, n + 2, n + 3]);
                            }
                        }
                    }
                    surfs.push((v, t, c, false));
                }
                if cross3 {
                    // (r, θ) cross-section at the slab nearest to the axial station
                    let x0 = f.x[0] as f64;
                    let x1 = *f.x.last().unwrap() as f64;
                    let x_target = x0 + self.slice_x.clamp(0.0, 1.0) * (x1 - x0);
                    let centre = |i: usize| 0.5 * (f.x[i] + f.x[i + 1]) as f64;
                    let i = (0..f.ni + f.ni_ext)
                        .min_by(|a, b| {
                            (centre(*a) - x_target)
                                .abs()
                                .partial_cmp(&(centre(*b) - x_target).abs())
                                .unwrap_or(std::cmp::Ordering::Equal)
                        })
                        .unwrap_or(0);
                    let rw = 0.5 * (f.r_wall[i] + f.r_wall[i + 1]) as f64;
                    let xc = centre(i);
                    let (mut v, mut t, mut c) = (vec![], vec![], vec![]);
                    for j in 0..Layout::rings(&f, i) {
                        let (ra, rb) = (f.eta[j] as f64 * rw, f.eta[j + 1] as f64 * rw);
                        let nk = lay.nth(j);
                        for k in 0..nk {
                            let col = color_of(vals[lay.base[i] + lay.off[j] + k], i >= f.ni);
                            let (ta, tb) = (TAU * k as f64 / nk as f64, TAU * (k + 1) as f64 / nk as f64);
                            let n = v.len() as u32;
                            for (rr, th) in [(ra, ta), (rb, ta), (rb, tb), (ra, tb)] {
                                v.push([xc, rr * th.cos(), rr * th.sin()]);
                                c.push(col);
                            }
                            t.push([n, n + 1, n + 2]);
                            t.push([n, n + 2, n + 3]);
                        }
                    }
                    surfs.push((v, t, c, false));
                }
            }
            // M = 1 sonic line of the meridional plane: the first crossing along every ring, joined ring to ring
            if sonic3
                && plane3
                && let Some(mi) = field_named(&f, "mach")
                && let Some(q) = f.frames[fi].v.get(mi).filter(|q| q.len() == lay.nc)
            {
                let mut prev: Option<V3> = None;
                for j in 0..f.nj {
                    let mut hit: Option<V3> = None;
                    for i in 0..f.ni.saturating_sub(1) {
                        let a = q.get(lay.cell_az(&f, i, j, self.az_deg, true)) as f64;
                        let b = q.get(lay.cell_az(&f, i + 1, j, self.az_deg, true)) as f64;
                        if (a - 1.0) * (b - 1.0) < 0.0 {
                            let u = (1.0 - a) / (b - a);
                            let (xa, xb) = (0.5 * (f.x[i] + f.x[i + 1]) as f64, 0.5 * (f.x[i + 1] + f.x[i + 2]) as f64);
                            let (wa, wb) = (
                                0.5 * (f.r_wall[i] + f.r_wall[i + 1]) as f64,
                                0.5 * (f.r_wall[i + 1] + f.r_wall[i + 2]) as f64,
                            );
                            let eta = 0.5 * (f.eta[j] + f.eta[j + 1]) as f64;
                            hit = Some([xa + u * (xb - xa), eta * (wa + u * (wb - wa)), 0.0]);
                            break;
                        }
                    }
                    if let (Some(p0), Some(p1)) = (prev, hit) {
                        for sgn in [1.0, -1.0] {
                            lines3.push(([p0[0], sgn * p0[1], 0.0], [p1[0], sgn * p1[1], 0.0], 0));
                        }
                    }
                    prev = hit;
                }
            }
            if throat3 {
                let (xt, rt) = (f.x_throat as f64, f.r_throat as f64);
                let n = 48;
                for a in 0..n {
                    let (t0, t1) = (TAU * a as f64 / n as f64, TAU * (a + 1) as f64 / n as f64);
                    lines3.push(([xt, rt * t0.cos(), rt * t0.sin()], [xt, rt * t1.cos(), rt * t1.sin()], 1));
                }
            }
            // wall: surface of revolution about the nozzle axis
            let naz = 48usize;
            let pf = field_named(&f, "pressure").filter(|_| wall_p);
            let pfield = pf.map(NField::Stored);
            let prange = pfield.map(|p| self.rng(case, &f, p, if fixed { None } else { Some(fi) }));
            let (mut v, mut t, mut c) = (vec![], vec![], vec![]);
            let alpha = if plane3 { 70 } else { 255 };
            let base_solid = theme::geom_solid_preview(self.last_dark);
            let grey = if wall_p && pf.is_some() {
                None
            } else {
                Some(Color32::from_rgba_unmultiplied(base_solid.r(), base_solid.g(), base_solid.b(), alpha))
            };
            let jw = f.nj - 1;
            let fr = &f.frames[fi];
            for i in 0..=f.ni {
                for a in 0..naz {
                    let th = TAU * a as f64 / naz as f64;
                    let rw = f.r_wall[i] as f64;
                    v.push([f.x[i] as f64, rw * th.cos(), rw * th.sin()]);
                    let col = match (grey, pf) {
                        (Some(g), _) => g,
                        (None, Some(p)) => {
                            let ic = i.min(f.ni - 1);
                            let k = if f.dim3 { ((a * lay.nth(jw)) / naz).min(lay.nth(jw) - 1) } else { 0 };
                            let cell = lay.base[ic] + lay.off[jw] + k;
                            let (lo, hi) = prange.unwrap_or((0.0, 1.0));
                            match fr.v.get(p).filter(|q| q.len() == lay.nc) {
                                Some(q) => {
                                    let cc = cm(((q.get(cell) - lo) / (hi - lo).max(1e-30)).clamp(0.0, 1.0));
                                    Color32::from_rgba_unmultiplied(cc.r(), cc.g(), cc.b(), alpha)
                                }
                                None => base_solid,
                            }
                        }
                        _ => base_solid,
                    };
                    c.push(col);
                }
            }
            for i in 0..f.ni {
                for a in 0..naz {
                    let (a0, a1) = (a as u32, ((a + 1) % naz) as u32);
                    let (r0, r1) = ((i * naz) as u32, ((i + 1) * naz) as u32);
                    t.push([r0 + a0, r1 + a0, r1 + a1]);
                    t.push([r0 + a0, r1 + a1, r0 + a1]);
                }
            }
            surfs.push((v, t, c, true));
            self.cache3 = Some((key, surfs, lines3));
        }
        // place the nozzle: nozzle frame → body frame → world
        let ax = f.axis.map(|x| x as f64);
        let ry = f.ref_dir.map(|x| x as f64);
        let nz = [ax[1] * ry[2] - ax[2] * ry[1], ax[2] * ry[0] - ax[0] * ry[2], ax[0] * ry[1] - ax[1] * ry[0]];
        let tp = f.throat_pos.map(|x| x as f64);
        let xt = f.x_throat as f64;
        let (bp, bq) = match mount_body(&f).and_then(|b| snap.bodies.get(b)) {
            Some(p) => ([p[0], p[1], p[2]], [p[3], p[4], p[5], p[6]]),
            None => ([0.0; 3], [1.0, 0.0, 0.0, 0.0]),
        };
        self.pose = (bp, bq);
        let place = |p: V3| -> V3 {
            let b = [0, 1, 2].map(|k| tp[k] + ax[k] * (p[0] - xt) + ry[k] * p[1] + nz[k] * p[2]);
            let w = omp::assemble::qrot(bq, b);
            [bp[0] + w[0], bp[1] + w[1], bp[2] + w[2]]
        };
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        if let Some((_, surfs, _)) = &self.cache3 {
            for (v, t, c, sh) in surfs {
                let pv: Vec<V3> = v.iter().map(|p| place(*p)).collect();
                for p in &pv {
                    for k in 0..3 {
                        lo[k] = lo[k].min(p[k]);
                        hi[k] = hi[k].max(p[k]);
                    }
                }
                out.surfaces.push((pv, t.clone(), c.clone(), *sh));
            }
        }
        // wall contour in the meridional plane (theme-aware)
        let line_c = theme::ink_primary(self.last_dark);
        for sgn in [1.0, -1.0] {
            for i in 0..f.ni {
                out.lines.push((
                    place([f.x[i] as f64, sgn * f.r_wall[i] as f64, 0.0]),
                    place([f.x[i + 1] as f64, sgn * f.r_wall[i + 1] as f64, 0.0]),
                    line_c,
                ));
            }
        }
        if let Some((_, _, lines3)) = &self.cache3 {
            let sonic_c = theme::warn(self.last_dark);
            for (a, b, kind) in lines3 {
                out.lines.push((place(*a), place(*b), if *kind == 0 { sonic_c } else { line_c }));
            }
        }
        if lo[0].is_finite() {
            out.bounds = Some((lo, hi));
        }
        if let Some(p) = field_named(&f, "pressure").filter(|_| wall_p) {
            let (a, b) = self.rng(case, &f, NField::Stored(p), if fixed { None } else { Some(fi) });
            out.legend = Some((format!("{} [{}]", f.fields[p].name, f.fields[p].unit), a, b));
        }
        if (plane3 || cross3) && !(wall_p && field_named(&f, "pressure").map(NField::Stored) == Some(field)) {
            let (a, b) = self.rng(case, &f, field, if fixed { None } else { Some(fi) });
            out.legend_plane = Some((format!("{} [{}]", field.name(&f), field.unit(&f)), a, b));
        }
        out
    }

    /// Value of the plane's field (and of the cross-section) at the world point `p` under the pointer, for the
    /// frame last drawn by [`NozzleView::frame3`]; `None` away from those surfaces.
    pub fn readout(&mut self, ctx: &egui::Context, r: &CaseResult, p: [f64; 3]) -> Option<String> {
        if !self.show3 || !(self.plane3 || self.cross3) {
            return None;
        }
        let (key, _, _) = self.cache3.as_ref()?;
        let (domain, fi, field) = (key.domain, key.fi, key.field);
        let f = r.nozzle_fields.get(domain).filter(|f| usable(f))?;
        let lay = Layout::new(f);
        // world → body → nozzle frame (the inverse of the placement in `frame3`)
        let (bp, bq) = self.pose;
        let b = omp::assemble::qrot([bq[0], -bq[1], -bq[2], -bq[3]], [0, 1, 2].map(|k| p[k] - bp[k]));
        let ax = f.axis.map(|x| x as f64);
        let ry = f.ref_dir.map(|x| x as f64);
        let nz = [ax[1] * ry[2] - ax[2] * ry[1], ax[2] * ry[0] - ax[0] * ry[2], ax[0] * ry[1] - ax[1] * ry[0]];
        let d = [0, 1, 2].map(|k| b[k] - f.throat_pos[k] as f64);
        let dot = |u: V3| u[0] * d[0] + u[1] * d[1] + u[2] * d[2];
        let q = [dot(ax) + f.x_throat as f64, dot(ry), dot(nz)];
        let (x0, x1) = (f.x[0] as f64, *f.x.last()? as f64);
        let tol = 2e-3 * (x1 - x0).abs().max(1e-9);
        let n_slabs = f.ni + f.ni_ext;
        let slab = |x: f64| (0..n_slabs).find(|&i| x >= f.x[i] as f64 && x <= f.x[i + 1] as f64);
        let station = x0 + self.slice_x.clamp(0.0, 1.0) * (x1 - x0);
        let centre = |i: usize| 0.5 * (f.x[i] + f.x[i + 1]) as f64;
        let cut = (0..n_slabs).min_by(|a, b| (centre(*a) - station).abs().total_cmp(&(centre(*b) - station).abs()));
        // (slab, radius, azimuth [deg]) on the meridional plane, else on the cross-section
        let on_cross = self.cross3 && f.dim3 && cut.is_some_and(|i| (q[0] - centre(i)).abs() < tol);
        let (i, rad, az) = if self.plane3 && q[2].abs() < tol {
            let az = if q[1] >= 0.0 { self.az_deg } else { self.az_deg + 180.0 };
            (slab(q[0])?, q[1].abs(), az)
        } else if on_cross {
            (cut?, q[1].hypot(q[2]), q[2].atan2(q[1]).to_degrees())
        } else {
            return None;
        };
        let t = ((q[0] - f.x[i] as f64) / (f.x[i + 1] - f.x[i]).max(f32::MIN_POSITIVE) as f64).clamp(0.0, 1.0);
        let wall = f.r_wall[i] as f64 + t * (f.r_wall[i + 1] - f.r_wall[i]) as f64;
        let eta = rad / wall.max(1e-12);
        let j = (0..Layout::rings(f, i)).find(|&j| eta >= f.eta[j] as f64 && eta <= f.eta[j + 1] as f64)?;
        let cell = lay.cell_az(f, i, j, az, true);
        let pkey = (domain, fi, field, f.frames.as_ptr() as usize);
        if self.probe.as_ref().is_none_or(|(k, _)| *k != pkey) {
            self.probe = Some((pkey, eval_field(f, &lay, fi, field)?));
        }
        let v = *self.probe.as_ref()?.1.get(cell)? as f64;
        let unit = field.unit(f);
        let u = UnitSel::get(ctx, if unit == "-" { "" } else { unit.as_str() });
        let len = UnitSel::get(ctx, "m");
        Some(format!(
            "{} · x = {} {}, r = {} {}\n{} = {} {}",
            f.comp,
            fmt2(len.v(q[0] - x0)),
            len.shown,
            fmt2(len.v(rad)),
            len.shown,
            field.name(f),
            fmt2(u.v(v)),
            u.shown
        ))
    }

    /// Axial position of the normal shock from the nozzle inlet [m] at time `t`, from the recorded shock
    /// position channel (at `t`) or metric (end of the run); `None` without a shock downstream of the throat.
    fn shock_x(&self, r: &CaseResult, fv: Option<&FieldViz>, comp: &str, t: Option<f64>) -> Option<f64> {
        const NAME: &str = "shock position (from throat)";
        let base = comp.split(" (").next().unwrap_or(comp);
        let is_comp = |c: &str| c == comp || c == base;
        let at_time = t.and_then(|t| {
            let i = r.channels.iter().position(|c| is_comp(&c.comp) && c.name == NAME)?;
            let k = r.time_cow().partition_point(|x| *x < t).min(r.sample_count().checked_sub(1)?);
            r.channel_at(i, k)
        });
        let pos = at_time.or_else(|| r.metrics.iter().find(|m| is_comp(&m.0) && m.1 == NAME).map(|m| m.2))?;
        let throat = match fv {
            Some(f) => (f.x_throat - f.x.first()?) as f64,
            None => r.flow.as_ref()?.pipes.iter().find(|p| is_comp(&p.comp))?.outline.as_ref()?.throat? as f64,
        };
        (pos.is_finite() && pos > 0.0).then_some(throat + pos)
    }
}

/// What the nozzle adds to the 3D Animation.
#[derive(Default)]
pub struct Nozzle3 {
    pub surfaces: Vec<Surf3>,
    pub lines: Vec<(V3, V3, Color32)>,
    pub bounds: Option<(V3, V3)>,
    /// wall pressure and the plane's field (when it is another one): label, lo, hi
    pub legend: Option<(String, f32, f32)>,
    pub legend_plane: Option<(String, f32, f32)>,
}

/// Legend name of an axial curve among the curves of `comps`: the quantity alone for one model of one
/// nozzle, else with a short form of the component ("2D", "quasi-1D", or the nozzle and its model).
fn series_label(name: &str, comp: &str, comps: &[&str]) -> String {
    fn split(c: &str) -> (&str, &str) {
        c.split_once(" (").map_or((c, ""), |(base, model)| (base, model.split([' ', ',', ')']).next().unwrap_or("")))
    }
    if comps.iter().all(|c| *c == comp) {
        return name.to_string();
    }
    let (base, model) = split(comp);
    let one_nozzle = comps.iter().all(|c| split(c).0 == base);
    match (one_nozzle, model) {
        (true, "") => format!("{name} ({base})"),
        (true, _) => format!("{name} ({model})"),
        (false, "") => format!("{name} ({base})"),
        (false, _) => format!("{name} ({base}, {model})"),
    }
}

#[cfg(test)]
mod series_tests {
    use super::series_label;

    #[test]
    fn series_names_drop_what_the_curves_share() {
        let two = "Nozzle (2D axisymmetric)";
        let one = "Nozzle (quasi-1D steady)";
        assert_eq!(series_label("pressure", two, &[two, two]), "pressure");
        assert_eq!(series_label("pressure", two, &[two, one]), "pressure (2D)");
        assert_eq!(series_label("pressure", one, &[two, "B"]), "pressure (Nozzle, quasi-1D)");
    }
}
