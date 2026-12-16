//! Nozzle view: the fields of the 2D axisymmetric and 3D finite-volume rocket nozzles (`CaseResult::nozzle_fields`,
//! `omp::gas::nozzle_fv::FieldViz`). Two displays share one selection (nozzle, field, colors):
//!
//! * the Nozzle tab: the meridional plane colored by the chosen field (pressure, temperature, Mach number, ...) with
//!   the wall contour, the throat, the engine base and the external region, a color bar and a read-out under the pointer;
//! * the 3D Animation: the nozzle as a surface of revolution of its wall (colored by the wall pressure) with the
//!   meridional plane inside, placed on the mount body of the nozzle.
//!
//! Cells are indexed as in `FieldViz`: slab `i`, ring `j`, azimuth cell `k`; slabs beyond the exit (external region)
//! have `nj + nj_ext` rings. The upper half of the meridional plane shows the cells at azimuth 0 (cell 0), the lower half
//! those at azimuth π (the same cell of an axisymmetric result).

use super::icons::{self, ui as ui_icons};
use super::theme;
use super::viewkit::{self, Cam, ColorScaleCfg, Hover, UnitSel, fmt2};
use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, Vec2,
};
use egui_plot::LineStyle;
use omp::gas::nozzle_fv::FieldViz;
use omp::run::{CaseResult, Curve, CurveDomain, Snapshot};
use std::collections::HashMap;
use std::f64::consts::TAU;
use wbm::render::Colormap;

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
    if !r.frames.is_empty() {
        return r.frames.iter().map(|s| s.t).collect();
    }
    if has_curves(r) {
        return vec![r.time.last().copied().unwrap_or(0.0)];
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

/// Largest relative radius of the grid times the radius scale: half height of the meridional plane.
fn half_height(f: &FieldViz) -> f64 {
    let top = f.eta.last().copied().unwrap_or(1.0).max(1.0) as f64;
    let ext = f.ni_ext > 0 && f.nj_ext > 0;
    let rmax = f.r_wall.iter().copied().fold(0.0f32, f32::max) as f64;
    if ext { top * f.r_wall[f.ni.min(f.r_wall.len() - 1)] as f64 } else { rmax }
}

/// Body whose frame the nozzle frame refers to; None: the model frame.
fn mount_body(f: &FieldViz) -> Option<usize> {
    f.body.and_then(|b| usize::try_from(b).ok())
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SliceMode {
    Meridional,
    CrossSection,
}

pub struct NozzleView {
    pub domain: usize,
    pub field: NField,
    /// color scale over the whole run (else per frame)
    pub fixed: bool,
    /// equal scale of both axes (else the plane fills the area)
    pub equal: bool,
    pub log_color: bool,
    pub cmap: Option<Colormap>,
    /// 3D azimuth angle [deg] for meridional slice upper half (lower half is +180°)
    pub az_deg: f64,
    slice_mode: SliceMode,
    /// axial position fraction (0..1) of the (r, θ) cross-section slice
    pub slice_x: f64,
    /// show 1D axial profiles and performance KPIs below the field
    pub show_profiles: bool,
    /// overlay wall (j = nj - 1) profiles alongside centerline in live 1D axial view
    pub wall_profile: bool,
    /// show M = 1 sonic line and shock marker on 2D meridional view
    pub show_sonic: bool,
    /// 3D animation: show the nozzle, color its wall by the pressure, show the meridional plane
    pub show3: bool,
    pub wall_p: bool,
    pub plane3: bool,
    /// the plane also in the external region (plume), translucent
    pub plane_ext: bool,
    /// full minimum-maximum range instead of the 0.5 … 99.5 % quantiles
    pub full: bool,
    scale: ColorScaleCfg,
    last_dark: bool,
    cam: Cam,
    ranges: HashMap<(usize, usize, usize, usize, NField, Option<usize>, bool), (f32, f32)>,
    init: Option<(usize, usize, usize, usize, usize)>,
    cache3: Option<(Key3, Vec<Surf3>)>,
}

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
    cmap: Option<Colormap>,
    az_bits: u64,
}

impl Default for NozzleView {
    fn default() -> Self {
        NozzleView {
            domain: 0,
            field: NField::Stored(0),
            fixed: true,
            equal: true,
            log_color: false,
            cmap: None,
            az_deg: 0.0,
            slice_mode: SliceMode::Meridional,
            slice_x: 0.85,
            show_profiles: true,
            wall_profile: false,
            show_sonic: true,
            show3: true,
            wall_p: true,
            plane3: true,
            plane_ext: false,
            full: false,
            scale: ColorScaleCfg { global_range: true, ..ColorScaleCfg::default() },
            last_dark: true,
            cam: Cam::default(),
            ranges: Default::default(),
            init: None,
            cache3: None,
        }
    }
}

impl NozzleView {
    pub fn reset(&mut self) {
        self.init = None;
        self.cache3 = None;
        self.ranges.clear();
        self.cam.fitted = false;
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
        self.ranges.clear();
        self.cam.fitted = false;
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

    fn field_list(&mut self, ui: &mut egui::Ui, f: &FieldViz) {
        let mut group = String::new();
        let mut species: Vec<usize> = vec![];
        for (i, m) in f.fields.iter().enumerate() {
            let is_species = m.group.to_lowercase().contains("species")
                || m.name.starts_with("Y_")
                || m.name.starts_with("X_")
                || m.name.starts_with("mass fraction ")
                || m.name.starts_with("mole fraction ");
            if is_species {
                species.push(i);
                continue;
            }
            if m.group != group {
                group = m.group.clone();
                if !group.is_empty() {
                    ui.label(RichText::new(&group).small().weak());
                }
            }
            let u_sel = UnitSel::get(ui.ctx(), &m.unit);
            let label = if u_sel.shown.is_empty() { m.name.clone() } else { format!("{} [{}]", m.name, u_sel.shown) };
            if ui.radio(self.field == NField::Stored(i), label).clicked() {
                self.field = NField::Stored(i);
                self.scale.manual = false;
            }
        }
        if !species.is_empty() {
            let selected_in = species.iter().any(|&i| self.field == NField::Stored(i));
            egui::CollapsingHeader::new(RichText::new(format!("Species ({})", species.len())).small().weak())
                .id_salt("noz_species_group")
                .default_open(selected_in || species.len() <= 4)
                .show(ui, |ui| {
                    for i in species {
                        let m = &f.fields[i];
                        let label = if m.unit.is_empty() { m.name.clone() } else { format!("{} [{}]", m.name, m.unit) };
                        if ui.radio(self.field == NField::Stored(i), label).clicked() {
                            self.field = NField::Stored(i);
                            self.scale.manual = false;
                        }
                    }
                });
        }
        let derived: Vec<NField> =
            [NField::Speed, NField::Ur, NField::Utheta, NField::Schlieren, NField::P0, NField::T0]
                .into_iter()
                .filter(|d| d.available(f))
                .collect();
        if !derived.is_empty() {
            ui.label(RichText::new("Derived").small().weak());
            for d in derived {
                let u = d.unit(f);
                let u_sel = UnitSel::get(ui.ctx(), &u);
                let label = if u_sel.shown.is_empty() { d.name(f) } else { format!("{} [{}]", d.name(f), u_sel.shown) };
                if ui.radio(self.field == d, label).clicked() {
                    self.field = d;
                    self.scale.manual = false;
                }
            }
        }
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
                    self.cam.fitted = false;
                }
            }
            ui.separator();
        }
    }

    /// Selector of the Nozzle tab.
    pub fn tree(&mut self, ui: &mut egui::Ui, r: &CaseResult) {
        self.last_dark = ui.visuals().dark_mode;
        self.domain_list(ui, r);
        let Some(f) = self.dom(r).cloned() else {
            if has_curves(r) {
                ui.label(RichText::new("Quasi-1D Nozzle").strong());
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
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Field").strong());
            icons::tool_button(
                ui,
                ui_icons::HELP,
                14.0,
                "Drag to pan, scroll / pinch to zoom, double-click to fit.\nHover the meridional or cross-section plane for cell values.\nClick the colorbar to change colormap, range mode, manual bounds or log scale.",
            );
        });
        self.field_list(ui, &f);
        ui.separator();
        ui.label(RichText::new("Display").strong());
        ui.horizontal_wrapped(|ui| {
            ui.label("Colormap");
            let cur = self.cmap.map(|c| c.name()).unwrap_or("Default");
            egui::ComboBox::from_id_salt("noz_cmap").selected_text(cur).width(110.0).show_ui(ui, |ui| {
                if ui.selectable_value(&mut self.cmap, None, "Default").clicked() {
                    self.scale.auto_cmap = true;
                }
                for c in Colormap::ALL {
                    if ui.selectable_value(&mut self.cmap, Some(c), c.name()).clicked() {
                        self.scale.auto_cmap = false;
                        self.scale.cmap = c;
                    }
                }
            });
        });
        if ui
            .checkbox(&mut self.log_color, "logarithmic color scale")
            .on_hover_text("Logarithmic color mapping for positive fields (pressure, density, schlieren)")
            .changed()
        {
            self.scale.log_scale = self.log_color;
        }
        if ui.checkbox(&mut self.fixed, "one color scale for the whole run").changed() {
            self.scale.global_range = self.fixed;
            self.scale.manual = false;
        }
        ui.checkbox(&mut self.full, "full min–max color range").on_hover_text("Off: 0.5 … 99.5 % of the cell values (a few floor-limited cells do not set the scale; values beyond are clamped)");
        if ui
            .checkbox(&mut self.equal, "equal scale of x and y")
            .on_hover_text("Off: the plane fills the area (a long nozzle is stretched across)")
            .changed()
        {
            self.cam.fitted = false;
        }
        ui.checkbox(&mut self.show_sonic, "sonic line (M = 1) & shock marker")
            .on_hover_text("Overlay the Mach = 1 contour and detected normal-shock station on the 2D meridional view");
        if f.dim3 {
            ui.separator();
            ui.label(RichText::new("Slice").strong());
            ui.horizontal_wrapped(|ui| {
                if ui.selectable_value(&mut self.slice_mode, SliceMode::Meridional, "Meridional (x–r)").changed() {
                    self.cam.fitted = false;
                }
                if ui.selectable_value(&mut self.slice_mode, SliceMode::CrossSection, "Cross-section (r–θ)").changed()
                {
                    self.cam.fitted = false;
                }
            });
            match self.slice_mode {
                SliceMode::Meridional => {
                    ui.add(egui::Slider::new(&mut self.az_deg, 0.0..=360.0).suffix("°").text("azimuth"))
                        .on_hover_text("Azimuth angle θ of the upper half (lower half is θ + 180°)");
                }
                SliceMode::CrossSection => {
                    let x0 = f.x[0] as f64;
                    let x1 = *f.x.last().unwrap() as f64;
                    let x_phys = x0 + self.slice_x.clamp(0.0, 1.0) * (x1 - x0);
                    let u_len = UnitSel::get(ui.ctx(), "m");
                    ui.add(egui::Slider::new(&mut self.slice_x, 0.0..=1.0).max_decimals(2).text("x station"))
                        .on_hover_text("Axial station along the nozzle (0: inlet, 1: exit/end)");
                    ui.label(RichText::new(format!("x = {} {}", fmt2(u_len.v(x_phys)), u_len.shown)).small().weak());
                }
            }
        }
        ui.separator();
        ui.checkbox(&mut self.show_profiles, "1D axial profiles & KPIs");
        if self.show_profiles {
            ui.checkbox(&mut self.wall_profile, "include wall profile in 1D plots")
                .on_hover_text("Overlay wall-ring (r = r_wall) values alongside centerline values in live 1D profiles");
        }
    }

    /// Controls of the nozzle in the 3D Animation tree.
    pub fn anim_tree(&mut self, ui: &mut egui::Ui, r: &CaseResult) {
        self.last_dark = ui.visuals().dark_mode;
        if !has_fields(r) {
            return;
        }
        ui.separator();
        egui::CollapsingHeader::new(RichText::new("Rocket nozzle").strong())
            .id_salt("anim_sec_nozzle")
            .default_open(false)
            .show(ui, |ui| {
                ui.checkbox(&mut self.show3, "nozzle wall and field plane");
                if !self.show3 {
                    return;
                }
                self.domain_list(ui, r);
                ui.checkbox(&mut self.wall_p, "color the wall by the pressure");
                ui.checkbox(&mut self.plane3, "meridional plane inside");
                if self.plane3 {
                    ui.checkbox(&mut self.plane_ext, "also in the external region (translucent)");
                    ui.checkbox(&mut self.full, "full min–max color range");
                    if ui.checkbox(&mut self.log_color, "logarithmic color scale").changed() {
                        self.scale.log_scale = self.log_color;
                    }
                    ui.horizontal_wrapped(|ui| {
                        ui.label("Colormap");
                        let cur = self.cmap.map(|c| c.name()).unwrap_or("Default");
                        egui::ComboBox::from_id_salt("noz3_cmap").selected_text(cur).width(110.0).show_ui(ui, |ui| {
                            if ui.selectable_value(&mut self.cmap, None, "Default").clicked() {
                                self.scale.auto_cmap = true;
                            }
                            for c in Colormap::ALL {
                                if ui.selectable_value(&mut self.cmap, Some(c), c.name()).clicked() {
                                    self.scale.auto_cmap = false;
                                    self.scale.cmap = c;
                                }
                            }
                        });
                    });
                    if let Some(f) = self.dom(r).cloned() {
                        if f.dim3 {
                            ui.add(egui::Slider::new(&mut self.az_deg, 0.0..=360.0).suffix("°").text("azimuth"));
                        }
                        egui::ComboBox::from_id_salt("noz3_field")
                            .selected_text(self.field.name(&f))
                            .width(150.0)
                            .show_ui(ui, |ui| {
                                for nf in Self::all_fields(&f) {
                                    ui.selectable_value(&mut self.field, nf, nf.name(&f));
                                }
                            });
                    }
                }
            });
    }

    pub fn show(&mut self, ui: &mut egui::Ui, case: usize, r: &CaseResult, t: f64) {
        self.last_dark = ui.visuals().dark_mode;
        self.ensure_init(case, r);
        if !has_fields(r) {
            self.show_quasi_1d(ui, r, t);
            return;
        }
        let Some(f) = self.dom(r).cloned() else { return };
        let field = if self.field.available(&f) { self.field } else { NField::Stored(0) };
        let lay = Layout::new(&f);
        let fi = frame_at(&f, t);
        let fr = &f.frames[fi];
        let Some(vals) = eval_field(&f, &lay, fi, field) else {
            viewkit::empty_state(
                ui,
                ui_icons::WARNING,
                "Nozzle field grid mismatch",
                "The stored frames for this nozzle do not match its grid dimensions.",
            );
            return;
        };
        let u_field = UnitSel::get(ui.ctx(), &field.unit(&f));
        let u_len = UnitSel::get(ui.ctx(), "m");
        // Keep ColorScaleCfg synchronized with sidebar fields
        self.scale.global_range = self.fixed;
        self.scale.log_scale = self.log_color;
        self.scale.auto_cmap = self.cmap.is_none();
        if let Some(c) = self.cmap {
            self.scale.cmap = c;
        }
        let (auto_lo, auto_hi) = self.rng(case, &f, field, if self.scale.global_range { None } else { Some(fi) });
        let (disp_auto_lo, disp_auto_hi) = {
            let a = u_field.v(auto_lo as f64) as f32;
            let b = u_field.v(auto_hi as f64) as f32;
            if a <= b { (a, b) } else { (b, a) }
        };
        let (lo_d, hi_d) = if self.scale.manual
            && self.scale.min.is_finite()
            && self.scale.max.is_finite()
            && self.scale.min < self.scale.max
        {
            (self.scale.min as f32, self.scale.max as f32)
        } else {
            (disp_auto_lo, disp_auto_hi)
        };
        let signed = field.signed(&f);
        let log_scale = self.scale.log_scale && !signed && hi_d > 0.0;
        let (c_lo, c_hi) = if log_scale {
            let lhi = hi_d.max(1e-30).log10();
            let llo = lo_d.max(hi_d * 1e-6).max(1e-30).log10().min(lhi - 0.1);
            (llo, lhi)
        } else {
            (lo_d, hi_d)
        };
        let cmap = if self.scale.auto_cmap {
            if signed { Colormap::Diverging } else { Colormap::Turbo }
        } else {
            self.scale.cmap
        };
        let map_t_disp = |vd: f32| -> f32 {
            let mv = if log_scale { vd.max(1e-30).log10() } else { vd };
            ((mv - c_lo) / (c_hi - c_lo).max(1e-30)).clamp(0.0, 1.0)
        };
        let col_disp = |vd: f32| {
            let c = cmap.eval(map_t_disp(vd) as f64);
            Color32::from_rgb(c[0], c[1], c[2])
        };
        let col = |v_native: f32| col_disp(u_field.v(v_native as f64) as f32);

        let comp_name = f.comp.clone();
        ui.horizontal_wrapped(|ui| {
            if ui.small_button("Fit").on_hover_text("Reset zoom and center").clicked() {
                self.cam.fitted = false;
            }
            let x_station_m = f.x[0] as f64 + self.slice_x * (*f.x.last().unwrap() as f64 - f.x[0] as f64);
            ui.label(
                RichText::new(format!(
                    "{} — {} [{}], t = {}, throat r = {} {}{}",
                    f.comp,
                    field.name(&f),
                    u_field.shown,
                    viewkit::fmt_time(fr.t),
                    fmt2(u_len.v(f.r_throat as f64)),
                    u_len.shown,
                    if f.dim3 {
                        match self.slice_mode {
                            SliceMode::Meridional => format!(
                                "  (3D: θ = {}° / {}°)",
                                fmt2(self.az_deg),
                                fmt2((self.az_deg + 180.0).rem_euclid(360.0))
                            ),
                            SliceMode::CrossSection => {
                                format!("  (3D: cross-section at x = {} {})", fmt2(u_len.v(x_station_m)), u_len.shown)
                            }
                        }
                    } else {
                        "  (axisymmetric)".into()
                    }
                ))
                .small()
                .weak(),
            );
        });

        let has_prof = self.show_profiles;
        let prof_h = if has_prof { (ui.available_height() * 0.36).clamp(170.0, 320.0) } else { 0.0 };
        let avail_h = (ui.available_height() - prof_h - if has_prof { 6.0 } else { 0.0 }).max(160.0);
        let dark = ui.visuals().dark_mode;
        let (ground, tc, _) = viewkit::theme(dark);
        let (resp, painter) = ui.allocate_painter(Vec2::new(ui.available_width(), avail_h), Sense::click_and_drag());
        let rect = resp.rect;
        painter.rect_filled(rect, 0.0, ground);

        let cross = f.dim3 && self.slice_mode == SliceMode::CrossSection;
        if cross {
            // (r, theta) cross-section at axial station slice_x
            let x0 = f.x[0] as f64;
            let x1 = *f.x.last().unwrap() as f64;
            let x_target = x0 + self.slice_x.clamp(0.0, 1.0) * (x1 - x0);
            let i = (0..f.ni + f.ni_ext)
                .min_by(|a, b| {
                    let ca = 0.5 * (f.x[*a] + f.x[*a + 1]) as f64;
                    let cb = 0.5 * (f.x[*b] + f.x[*b + 1]) as f64;
                    (ca - x_target).abs().partial_cmp(&(cb - x_target).abs()).unwrap_or(std::cmp::Ordering::Equal)
                })
                .unwrap_or(0);
            let nr = Layout::rings(&f, i);
            let rw = 0.5 * (f.r_wall[i] + f.r_wall[i + 1]) as f64;
            let r_max = (f.eta[nr] as f64 * rw).max(1e-9);
            let cw = 420.0_f32;
            self.cam.handle(ui, &resp, [0.0, 0.0], [cw, cw], 110.0);
            let cp = painter.with_clip_rect(rect);
            let plane = Rect::from_min_size(rect.min + self.cam.pan, Vec2::splat(cw * self.cam.zoom));
            let center = plane.center();
            let rad_px = 0.5 * plane.width();
            let to_pt = |r: f64, th: f64| {
                Pos2::new(
                    center.x + (r / r_max * th.cos()) as f32 * rad_px,
                    center.y - (r / r_max * th.sin()) as f32 * rad_px,
                )
            };
            let mut mesh = egui::Mesh::default();
            for j in 0..nr {
                let (ra, rb) = (f.eta[j] as f64 * rw, f.eta[j + 1] as f64 * rw);
                let nk = lay.nth(j);
                for k in 0..nk {
                    let c = col(vals[lay.base[i] + lay.off[j] + k]);
                    let (ta, tb) = (TAU * k as f64 / nk as f64, TAU * (k + 1) as f64 / nk as f64);
                    let n = mesh.vertices.len() as u32;
                    for (r, th) in [(ra, ta), (rb, ta), (rb, tb), (ra, tb)] {
                        mesh.colored_vertex(to_pt(r, th), c);
                    }
                    mesh.add_triangle(n, n + 1, n + 2);
                    mesh.add_triangle(n, n + 2, n + 3);
                }
            }
            cp.add(egui::Shape::mesh(mesh));
            let wall_c = if dark { Color32::from_gray(235) } else { Color32::from_gray(25) };
            let nseg = 72;
            let ring_pts: Vec<Pos2> = (0..=nseg).map(|s| to_pt(rw, TAU * s as f64 / nseg as f64)).collect();
            cp.add(egui::Shape::line(ring_pts, Stroke::new(2.0, wall_c)));
            cp.text(
                plane.left_bottom() + Vec2::new(0.0, 4.0),
                Align2::LEFT_TOP,
                format!("r = {} {} (wall {} {})", fmt2(u_len.v(r_max)), u_len.shown, fmt2(u_len.v(rw)), u_len.shown),
                FontId::proportional(theme::FONT_MIN),
                tc,
            );

            if let Some(p) = resp.hover_pos().filter(|p| rect.contains(*p)) {
                let dx = (p.x - center.x) as f64 / rad_px as f64 * r_max;
                let dy = (center.y - p.y) as f64 / rad_px as f64 * r_max;
                let rr = dx.hypot(dy);
                let th = dy.atan2(dx).rem_euclid(TAU);
                let eta = rr / rw.max(1e-12);
                let j = f.eta.partition_point(|e| (*e as f64) <= eta).saturating_sub(1);
                if j < nr && eta <= f.eta[nr] as f64 {
                    let nk = lay.nth(j);
                    let k = ((th / TAU) * nk as f64).floor() as usize % nk;
                    let c = lay.base[i] + lay.off[j] + k;
                    let xc = 0.5 * (f.x[i] + f.x[i + 1]) as f64;
                    let mut text = format!(
                        "x = {} {}, r = {} {}, θ = {}° (cell {i}, {j}, {k})\n{} = {} {}",
                        fmt2(u_len.v(xc)),
                        u_len.shown,
                        fmt2(u_len.v(rr)),
                        u_len.shown,
                        fmt2(th.to_degrees()),
                        field.name(&f),
                        fmt2(u_field.v(vals[c] as f64)),
                        u_field.shown,
                    );
                    for (m, q) in f.fields.iter().zip(&fr.v) {
                        if q.len() == lay.nc {
                            let um = UnitSel::get(ui.ctx(), &m.unit);
                            text += &format!("\n{} = {} {}", m.name, fmt2(um.v(q.get(c) as f64)), um.shown);
                        }
                    }
                    viewkit::tip(&painter, rect, p, &text, dark);
                }
            }
        } else {
            // Meridional (x, r) plane with pan/zoom Cam
            let (x0, x1) = (f.x[0] as f64, *f.x.last().unwrap() as f64);
            let hh = half_height(&f);
            let (wx, wy) = ((x1 - x0).max(1e-9), (2.0 * hh).max(1e-9));
            let cw = 560.0_f32;
            let ch = if self.equal { (cw * (wy / wx) as f32).clamp(90.0, 560.0) } else { 320.0 };
            self.cam.handle(ui, &resp, [0.0, 0.0], [cw, ch], 110.0);
            let cp = painter.with_clip_rect(rect);
            let plane = Rect::from_min_size(rect.min + self.cam.pan, Vec2::new(cw, ch) * self.cam.zoom);
            let (sx, sy) = (plane.width() as f64 / wx, plane.height() as f64 / wy);
            let to_screen =
                |x: f64, y: f64| Pos2::new(plane.left() + ((x - x0) * sx) as f32, plane.center().y - (y * sy) as f32);

            let mut mesh = egui::Mesh::default();
            for i in 0..f.ni + f.ni_ext {
                let (xa, xb, ra, rb) = (f.x[i] as f64, f.x[i + 1] as f64, f.r_wall[i] as f64, f.r_wall[i + 1] as f64);
                for j in 0..Layout::rings(&f, i) {
                    let (ea, eb) = (f.eta[j] as f64, f.eta[j + 1] as f64);
                    for upper in [true, false] {
                        let c = col(vals[lay.cell_az(&f, i, j, self.az_deg, upper)]);
                        let sgn = if upper { 1.0 } else { -1.0 };
                        let n = mesh.vertices.len() as u32;
                        for (x, y) in [(xa, ea * ra), (xb, ea * rb), (xb, eb * rb), (xa, eb * ra)] {
                            mesh.colored_vertex(to_screen(x, sgn * y), c);
                        }
                        mesh.add_triangle(n, n + 1, n + 2);
                        mesh.add_triangle(n, n + 2, n + 3);
                    }
                }
            }
            cp.add(egui::Shape::mesh(mesh));
            cp.rect_stroke(plane, 0.0, Stroke::new(1.0, tc.gamma_multiply(0.4)), StrokeKind::Outside);
            let wall_c = if dark { Color32::from_gray(235) } else { Color32::from_gray(25) };
            for sgn in [1.0, -1.0] {
                let pts: Vec<Pos2> = (0..=f.ni).map(|i| to_screen(f.x[i] as f64, sgn * f.r_wall[i] as f64)).collect();
                cp.add(egui::Shape::line(pts, Stroke::new(2.2, wall_c)));
            }
            cp.line_segment([to_screen(x0, 0.0), to_screen(x1, 0.0)], Stroke::new(1.0, tc.gamma_multiply(0.35)));
            let tp = to_screen(f.x_throat as f64, f.r_throat as f64);
            cp.circle_filled(tp, 3.0, wall_c);

            // Overlay M = 1 sonic-line contour & normal-shock position marker
            if self.show_sonic
                && let Some(m_idx) = field_named(&f, "mach")
                && let Some(mq) = fr.v.get(m_idx).filter(|q| q.len() == lay.nc)
            {
                let sonic_halo = if dark { Color32::from_black_alpha(180) } else { Color32::from_white_alpha(200) };
                let sonic_col = if dark { Color32::WHITE } else { Color32::from_gray(16) };
                let mut sonic_label_pt: Option<Pos2> = None;
                let mut shock_x: Option<f64> = None;
                for upper in [true, false] {
                    let sgn = if upper { 1.0 } else { -1.0 };
                    for j in 0..f.nj {
                        let em = 0.5 * (f.eta[j] + f.eta[j + 1]) as f64;
                        let mut prev_pt: Option<Pos2> = None;
                        for i in 0..f.ni.saturating_sub(1) {
                            let m0 = mq.get(lay.cell_az(&f, i, j, self.az_deg, upper)) as f64;
                            let m1 = mq.get(lay.cell_az(&f, i + 1, j, self.az_deg, upper)) as f64;
                            let xc0 = 0.5 * (f.x[i] + f.x[i + 1]) as f64;
                            let xc1 = 0.5 * (f.x[i + 1] + f.x[i + 2]) as f64;
                            let rc0 = 0.5 * (f.r_wall[i] + f.r_wall[i + 1]) as f64 * em;
                            let rc1 = 0.5 * (f.r_wall[i + 1] + f.r_wall[i + 2]) as f64 * em;
                            // Detect shock on centerline (supersonic -> subsonic jump downstream of throat)
                            if upper && j == 0 && shock_x.is_none() && xc0 > f.x_throat as f64 && m0 > 1.15 && m1 < 0.95
                            {
                                let frac = ((1.0 - m0) / (m1 - m0)).clamp(0.0, 1.0);
                                shock_x = Some(xc0 + frac * (xc1 - xc0));
                            }
                            if (m0 - 1.0) * (m1 - 1.0) <= 0.0 && (m1 - m0).abs() > 1e-6 {
                                let frac = ((1.0 - m0) / (m1 - m0)).clamp(0.0, 1.0);
                                let xs_p = xc0 + frac * (xc1 - xc0);
                                let rs_p = rc0 + frac * (rc1 - rc0);
                                let pt = to_screen(xs_p, sgn * rs_p);
                                // Only connect sonic points that are spatially close (sonic throat vs shock)
                                if let Some(pp) = prev_pt
                                    && pp.distance(pt) < 28.0
                                {
                                    cp.line_segment([pp, pt], Stroke::new(3.2, sonic_halo));
                                    cp.line_segment([pp, pt], Stroke::new(1.6, sonic_col));
                                } else {
                                    // Draw a tiny transverse tick across the ring
                                    let p_lo = to_screen(
                                        xs_p,
                                        sgn * (f.eta[j] as f64) * (rc0 + frac * (rc1 - rc0)) / em.max(1e-6),
                                    );
                                    let p_hi = to_screen(
                                        xs_p,
                                        sgn * (f.eta[j + 1] as f64) * (rc0 + frac * (rc1 - rc0)) / em.max(1e-6),
                                    );
                                    cp.line_segment([p_lo, p_hi], Stroke::new(3.2, sonic_halo));
                                    cp.line_segment([p_lo, p_hi], Stroke::new(1.6, sonic_col));
                                }
                                if upper && j + 1 == f.nj && sonic_label_pt.is_none() {
                                    sonic_label_pt = Some(pt);
                                }
                                prev_pt = Some(pt);
                            }
                        }
                    }
                }
                if let Some(sp) = sonic_label_pt {
                    let g = cp.layout_no_wrap("M = 1".into(), FontId::proportional(theme::FONT_MIN), tc);
                    let pos = Pos2::new(sp.x - g.size().x * 0.5, sp.y - g.size().y - 8.0);
                    let pill = Rect::from_min_size(pos - Vec2::new(4.0, 2.0), g.size() + Vec2::new(8.0, 4.0));
                    cp.rect_filled(pill, CornerRadius::same(theme::R_SM), theme::scrim_fill(dark));
                    cp.rect_stroke(
                        pill,
                        CornerRadius::same(theme::R_SM),
                        Stroke::new(1.0, theme::popover_stroke(dark)),
                        StrokeKind::Inside,
                    );
                    cp.galley(pos, g, tc);
                }
                // Check stored shock position metric/channel fallback
                let base_comp = f.comp.split(" (").next().unwrap_or(&f.comp);
                let shock_x = shock_x.or_else(|| {
                    r.metrics
                        .iter()
                        .find(|m| {
                            (m.0 == f.comp || m.0 == base_comp) && m.1.contains("shock position") && m.2.is_finite()
                        })
                        .map(|m| f.x_throat as f64 + m.2)
                });
                if let Some(sx_m) = shock_x
                    && sx_m >= x0
                    && sx_m <= x1
                {
                    let rw_s = {
                        let i =
                            f.x.partition_point(|x| (*x as f64) <= sx_m).saturating_sub(1).min(f.ni.saturating_sub(1));
                        let frac = ((sx_m - f.x[i] as f64) / (f.x[i + 1] - f.x[i]).max(1e-12) as f64).clamp(0.0, 1.0);
                        f.r_wall[i] as f64 + frac * (f.r_wall[i + 1] - f.r_wall[i]) as f64
                    };
                    let sc = theme::error(dark);
                    let p_top = to_screen(sx_m, rw_s);
                    let p_bot = to_screen(sx_m, -rw_s);
                    cp.line_segment([p_top, p_bot], Stroke::new(2.0, sc));
                    let g = cp.layout_no_wrap(
                        format!("shock ({} {})", fmt2(u_len.v(sx_m)), u_len.shown),
                        FontId::proportional(theme::FONT_MIN),
                        sc,
                    );
                    let pos = Pos2::new(p_bot.x + 4.0, p_bot.y + 4.0);
                    let pill = Rect::from_min_size(pos - Vec2::new(4.0, 2.0), g.size() + Vec2::new(8.0, 4.0));
                    cp.rect_filled(pill, CornerRadius::same(theme::R_SM), theme::scrim_fill(dark));
                    cp.rect_stroke(
                        pill,
                        CornerRadius::same(theme::R_SM),
                        Stroke::new(1.0, sc.gamma_multiply(0.6)),
                        StrokeKind::Inside,
                    );
                    cp.galley(pos, g, sc);
                }
            }

            if f.ni_ext > 0 && f.nj_ext > 0 {
                let xe = f.x[f.ni] as f64;
                let re = f.r_wall[f.ni] as f64;
                let top = f.eta[f.nj + f.nj_ext] as f64 * re;
                let base_c = theme::warn(dark);
                for sgn in [1.0, -1.0] {
                    cp.line_segment([to_screen(xe, sgn * re), to_screen(xe, sgn * top)], Stroke::new(2.5, base_c));
                }
                let g = cp.layout_no_wrap("engine base".into(), FontId::proportional(theme::FONT_MIN), base_c);
                let lpos = to_screen(xe, top) + Vec2::new(6.0, 4.0);
                let pill = Rect::from_min_size(lpos - Vec2::new(4.0, 2.0), g.size() + Vec2::new(8.0, 4.0));
                cp.rect_filled(pill, CornerRadius::same(theme::R_SM), theme::scrim_fill(dark));
                cp.rect_stroke(
                    pill,
                    CornerRadius::same(theme::R_SM),
                    Stroke::new(1.0, theme::popover_stroke(dark)),
                    StrokeKind::Inside,
                );
                cp.galley(lpos, g, base_c);
            }
            cp.text(
                plane.left_bottom() + Vec2::new(0.0, 4.0),
                Align2::LEFT_TOP,
                format!("x = {} {}", fmt2(u_len.v(x0)), u_len.shown),
                FontId::proportional(theme::FONT_MIN),
                tc,
            );
            cp.text(
                plane.right_bottom() + Vec2::new(0.0, 4.0),
                Align2::RIGHT_TOP,
                format!("{} {}", fmt2(u_len.v(x1)), u_len.shown),
                FontId::proportional(theme::FONT_MIN),
                tc,
            );
            cp.text(
                plane.left_top() + Vec2::new(-4.0, 0.0),
                Align2::RIGHT_TOP,
                format!("r = {} {}", fmt2(u_len.v(hh)), u_len.shown),
                FontId::proportional(theme::FONT_MIN),
                tc,
            );

            if let Some(p) = resp.hover_pos().filter(|p| rect.contains(*p) && plane.contains(*p)) {
                let xw = x0 + ((p.x - plane.left()) as f64) / sx;
                let yw = ((plane.center().y - p.y) as f64) / sy;
                let i = (f.x.partition_point(|x| (*x as f64) <= xw)).saturating_sub(1).min(f.ni + f.ni_ext - 1);
                let t = ((xw - f.x[i] as f64) / (f.x[i + 1] - f.x[i]).max(1e-12) as f64).clamp(0.0, 1.0);
                let rw = f.r_wall[i] as f64 + t * (f.r_wall[i + 1] - f.r_wall[i]) as f64;
                let eta = yw.abs() / rw.max(1e-12);
                let j = f.eta.partition_point(|e| (*e as f64) <= eta).saturating_sub(1);
                if j < Layout::rings(&f, i) && eta <= *f.eta.last().unwrap() as f64 {
                    let c = lay.cell_az(&f, i, j, self.az_deg, yw >= 0.0);
                    let mut text = format!(
                        "x = {} {}, r = {} {} (cell {i}, {j})\n{} = {} {}",
                        fmt2(u_len.v(xw)),
                        u_len.shown,
                        fmt2(u_len.v(yw.abs())),
                        u_len.shown,
                        field.name(&f),
                        fmt2(u_field.v(vals[c] as f64)),
                        u_field.shown,
                    );
                    for (m, q) in f.fields.iter().zip(&fr.v) {
                        if q.len() == lay.nc {
                            let um = UnitSel::get(ui.ctx(), &m.unit);
                            text += &format!("\n{} = {} {}", m.name, fmt2(um.v(q.get(c) as f64)), um.shown);
                        }
                    }
                    viewkit::tip(&painter, rect, p, &text, dark);
                } else if eta < 1.0 + 1e-9 || j >= Layout::rings(&f, i) {
                    viewkit::tip(&painter, rect, p, "outside the grid (wall or engine base)", dark);
                }
            }
        }

        // Interactive plated colorbar with click-to-configure popover
        let legend_title = if u_field.shown.is_empty() {
            if log_scale { format!("{} (log)", field.name(&f)) } else { field.name(&f) }
        } else if log_scale {
            format!("{} [{}] (log)", field.name(&f), u_field.shown)
        } else {
            format!("{} [{}]", field.name(&f), u_field.shown)
        };
        let (leg_lo, leg_hi) = if log_scale { (10f32.powf(c_lo), 10f32.powf(c_hi)) } else { (lo_d, hi_d) };
        if viewkit::legend_interactive(
            ui,
            &painter,
            rect,
            ui.scope_id().with(("noz_legend", self.domain)),
            &legend_title,
            leg_lo,
            leg_hi,
            &mut self.scale,
            &col_disp,
        ) {
            self.fixed = self.scale.global_range;
            self.log_color = self.scale.log_scale;
            self.cmap = if self.scale.auto_cmap { None } else { Some(self.scale.cmap) };
        }

        if has_prof {
            ui.add_space(6.0);
            self.profiles_and_kpis(ui, r, Some((&f, fi, &lay)), &comp_name, fr.t, prof_h);
        }
    }

    /// Quasi-1D nozzle view: KPI summary strip + 1D axial profile plots.
    fn show_quasi_1d(&mut self, ui: &mut egui::Ui, r: &CaseResult, t: f64) {
        let comp =
            r.curves.iter().find(|c| c.domain == CurveDomain::Nozzle).map(|c| c.comp.clone()).unwrap_or_default();
        self.profiles_and_kpis(ui, r, None, &comp, t, ui.available_height());
    }

    fn profiles_and_kpis(
        &mut self,
        ui: &mut egui::Ui,
        r: &CaseResult,
        fv: Option<(&FieldViz, usize, &Layout)>,
        comp: &str,
        t: f64,
        h: f32,
    ) {
        let dark = ui.visuals().dark_mode;
        let base_comp = comp.split(" (").next().unwrap_or(comp);
        let chan_val = |name: &str| -> Option<(f64, String)> {
            let idx = r.channels.iter().position(|c| (c.comp == comp || c.comp == base_comp) && c.name == name)?;
            let d = r.data.get(idx)?;
            if d.is_empty() {
                return None;
            }
            let k = r.time.partition_point(|x| *x < t).min(d.len() - 1);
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
        let kpis = [
            ("Thrust", chan_val("thrust").or_else(|| metric_val(&["thrust (final", "thrust"]))),
            (
                "Isp",
                chan_val("specific impulse")
                    .or_else(|| metric_val(&["specific impulse", "Isp (back pressure)", "Isp (vacuum)"])),
            ),
            ("c*", chan_val("characteristic velocity c*").or_else(|| metric_val(&["characteristic velocity", "c*"]))),
            (
                "C_F",
                chan_val("thrust coefficient")
                    .or_else(|| metric_val(&["thrust coefficient", "C_F (back pressure)", "C_F (vacuum)"])),
            ),
            ("Shock x", chan_val("shock position (from throat)").or_else(|| metric_val(&["shock position"]))),
        ];
        egui::ScrollArea::vertical().id_salt("nozzle_prof_scroll").max_height(h).auto_shrink([false, false]).show(
            ui,
            |ui| {
                if kpis.iter().any(|(_, v)| v.is_some()) {
                    ui.horizontal_wrapped(|ui| {
                        for (label, val) in &kpis {
                            if let Some((v, u)) = val {
                                let sel = UnitSel::get(ui.ctx(), u);
                                let txt = if sel.shown.is_empty() || sel.shown == "-" {
                                    fmt2(sel.v(*v))
                                } else {
                                    format!("{} {}", fmt2(sel.v(*v)), sel.shown)
                                };
                                ui.group(|ui| {
                                    ui.horizontal(|ui| {
                                        ui.label(RichText::new(*label).small().weak());
                                        ui.label(RichText::new(txt).strong());
                                    });
                                });
                            }
                        }
                    });
                    ui.add_space(4.0);
                }
                let mut curves: Vec<&Curve> = r.curves.iter().filter(|c| c.domain == CurveDomain::Nozzle).collect();
                // fallback live axial centerline (and optional wall) profiles from FieldViz if no CurveDomain::Nozzle curves were stored
                let mut live_curves: Vec<Curve> = vec![];
                if curves.is_empty()
                    && let Some((f, fi, lay)) = fv
                {
                    ui.horizontal_wrapped(|ui| {
                        ui.checkbox(&mut self.wall_profile, "Wall profile")
                            .on_hover_text("Overlay wall-ring values (r = r_wall) on the 1D axial plots");
                    });
                    let xs: Vec<f64> =
                        (0..f.ni + f.ni_ext).map(|i| 0.5 * (f.x[i] + f.x[i + 1]) as f64 - f.x[0] as f64).collect();
                    let xs_wall: Vec<f64> =
                        (0..f.ni).map(|i| 0.5 * (f.x[i] + f.x[i + 1]) as f64 - f.x[0] as f64).collect();
                    for (key, nm, unit, log_y) in [
                        ("mach", "axis Mach number", "-", false),
                        ("pressure", "axis pressure", "Pa", true),
                        ("temperature", "axis temperature", "K", false),
                    ] {
                        if let Some(idx) = field_named(f, key)
                            && let Some(q) = f.frames[fi].v.get(idx).filter(|q| q.len() == lay.nc)
                        {
                            let y: Vec<f64> = (0..f.ni + f.ni_ext)
                                .map(|i| q.get(lay.cell_az(f, i, 0, self.az_deg, true)) as f64)
                                .collect();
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
                // group by (y unit, log_y)
                let mut groups: Vec<(String, bool)> = vec![];
                for c in &src {
                    let g = (c.unit.clone(), c.log_y);
                    if !groups.contains(&g) {
                        groups.push(g);
                    }
                }
                let avail = (ui.available_width() - 8.0).max(200.0);
                let cols = ((avail / 300.0).floor() as usize).clamp(1, groups.len().min(3));
                let gap = ui.spacing().item_spacing.x;
                let w = ((avail - gap * (cols as f32 - 1.0)) / cols as f32).max(180.0);
                let ph = if fv.is_some() { 160.0 } else { 240.0 };
                let link = egui::Id::unique(("noz_axial_link", comp));
                for row in groups.chunks(cols) {
                    ui.horizontal_top(|ui| {
                        for (unit, log_y) in row {
                            let members: Vec<&Curve> =
                                src.iter().copied().filter(|c| &c.unit == unit && c.log_y == *log_y).collect();
                            let ynat = if unit == "-" { "" } else { unit.as_str() };
                            let (xs, ys) = (UnitSel::get(ui.ctx(), "m"), UnitSel::get(ui.ctx(), ynat));
                            let ly = *log_y;
                            let mut plot = viewkit::with_legend(
                                ui,
                                viewkit::plot(("noz_prof", unit, ly, &xs.shown, &ys.shown))
                                    .width(w)
                                    .height(ph)
                                    .link_axis(link, [true, false]),
                            );
                            if ly {
                                let spacer = |i: egui_plot::GridInput| {
                                    if i.bounds.1 - i.bounds.0 < 3.0 { [0.1, 0.5, 1.0] } else { [1.0, 2.0, 10.0] }
                                };
                                plot = plot
                                    .y_grid_spacer(egui_plot::uniform_grid_spacer(spacer))
                                    .y_axis_formatter(|m, _| viewkit::log_tick(m.value));
                            }
                            let resp = plot.show(ui, |pu| {
                                let mut hv = Hover::begin_scaled(pu, Some(link), [true, !ly]);
                                for (ci, c) in members.iter().enumerate() {
                                    let pts: Vec<[f64; 2]> =
                                        c.x.iter()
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
                                        format!("{} ({})", c.name, c.comp),
                                        viewkit::pal_for(ci, dark),
                                        1.8,
                                        LineStyle::Solid,
                                        &ys.shown,
                                        pts,
                                    );
                                }
                                hv
                            });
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
                        }
                    });
                    ui.add_space(4.0);
                }
            },
        );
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
        let (plane_ext, full, fixed, log_color, cmap_opt) =
            (self.plane_ext, self.full, self.fixed, self.log_color, self.cmap);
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
            cmap: cmap_opt,
            az_bits: self.az_deg.to_bits(),
        };
        if self.cache3.as_ref().is_none_or(|(k, _)| *k != key) {
            let mut surfs: Vec<Surf3> = vec![];
            let eval_col = |t01: f32| -> Color32 {
                if let Some(c) = cmap_opt {
                    let rgb = c.eval(t01.clamp(0.0, 1.0) as f64);
                    Color32::from_rgb(rgb[0], rgb[1], rgb[2])
                } else {
                    cm(t01.clamp(0.0, 1.0))
                }
            };
            if plane3 {
                if let Some(vals) = eval_field(&f, &lay, fi, field) {
                    let (lo, hi) = self.rng(case, &f, field, if fixed { None } else { Some(fi) });
                    let use_log = log_color && !field.signed(&f) && hi > 0.0;
                    let (c_lo, c_hi) = if use_log {
                        let lhi = hi.max(1e-30).log10();
                        let llo = lo.max(hi * 1e-6).max(1e-30).log10().min(lhi - 0.1);
                        (llo, lhi)
                    } else {
                        (lo, hi)
                    };
                    let (mut v, mut t, mut c) = (vec![], vec![], vec![]);
                    for i in 0..(if plane_ext { f.ni + f.ni_ext } else { f.ni }) {
                        let (xa, xb, ra, rb) =
                            (f.x[i] as f64, f.x[i + 1] as f64, f.r_wall[i] as f64, f.r_wall[i + 1] as f64);
                        for j in 0..Layout::rings(&f, i) {
                            let (ea, eb) = (f.eta[j] as f64, f.eta[j + 1] as f64);
                            for upper in [true, false] {
                                let raw = vals[lay.cell_az(&f, i, j, self.az_deg, upper)];
                                let mv = if use_log { raw.max(1e-30).log10() } else { raw };
                                let col = eval_col(((mv - c_lo) / (c_hi - c_lo).max(1e-30)).clamp(0.0, 1.0));
                                // the external region (plume) is translucent
                                let col = if i >= f.ni {
                                    Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 80)
                                } else {
                                    col
                                };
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
            }
            // wall: surface of revolution about the nozzle axis
            let naz = 48usize;
            let pf = field_named(&f, "pressure").filter(|_| wall_p);
            let pfield = pf.map(NField::Stored);
            let prange = pfield.map(|p| self.rng(case, &f, p, if fixed { None } else { Some(fi) }));
            let (mut v, mut t, mut c) = (vec![], vec![], vec![]);
            let alpha = if plane3 { 70 } else { 255 };
            let grey =
                if wall_p && pf.is_some() { None } else { Some(Color32::from_rgba_unmultiplied(170, 175, 185, alpha)) };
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
                                None => Color32::from_gray(150),
                            }
                        }
                        _ => Color32::from_gray(150),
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
            self.cache3 = Some((key, surfs));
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
        let place = |p: V3| -> V3 {
            let b = [0, 1, 2].map(|k| tp[k] + ax[k] * (p[0] - xt) + ry[k] * p[1] + nz[k] * p[2]);
            let w = omp::assemble::qrot(bq, b);
            [bp[0] + w[0], bp[1] + w[1], bp[2] + w[2]]
        };
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        if let Some((_, surfs)) = &self.cache3 {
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
        let line_c = if self.last_dark { Color32::from_gray(215) } else { Color32::from_gray(42) };
        for sgn in [1.0, -1.0] {
            for i in 0..f.ni {
                out.lines.push((
                    place([f.x[i] as f64, sgn * f.r_wall[i] as f64, 0.0]),
                    place([f.x[i + 1] as f64, sgn * f.r_wall[i + 1] as f64, 0.0]),
                    line_c,
                ));
            }
        }
        if lo[0].is_finite() {
            out.bounds = Some((lo, hi));
        }
        if let Some(p) = field_named(&f, "pressure").filter(|_| wall_p) {
            let (a, b) = self.rng(case, &f, NField::Stored(p), if fixed { None } else { Some(fi) });
            out.legend = Some((format!("{} [{}]", f.fields[p].name, f.fields[p].unit), a, b));
        }
        if plane3 && !(wall_p && field_named(&f, "pressure").map(NField::Stored) == Some(field)) {
            let (a, b) = self.rng(case, &f, field, if fixed { None } else { Some(fi) });
            out.legend_plane = Some((format!("{} [{}]", field.name(&f), field.unit(&f)), a, b));
        }
        out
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
