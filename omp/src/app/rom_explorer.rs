//! Live interactive Design-Space Explorer:
//! - **Optimization / DOE surrogate mode**: fits a Matérn-5/2 ARD Gaussian Process to any completed
//!   [`OptimizationResult`], letting you drag sliders for all design parameters to morph and re-color
//!   a live 3D response surface (mean + prediction uncertainty) while reading predicted KPIs across
//!   all objectives and the nearest evaluated candidate.
//! - **3D field surrogate (ROM) mode**: accepts any [`FieldSurrogate`] (POD / DMD / operator inference,
//!   GP field model, or the built-in synthetic heated-block demo) via [`submit`] and re-colors its
//!   3D surface mesh at interactive rate with an optional uncertainty overlay.
//!
//! The view reads predictions only; it never recomputes physics. The 3D scene is drawn by [`View3D`]
//! so camera, colormaps and the GPU / software rasterizer match the other 3D result views.

use super::detach;
use super::icons;
use super::numfield;
use super::theme;
use super::view3d::{self, DrawOpts, Field, View3D};
use super::viewkit::{self, fmt_unit, fmt2};
use eframe::egui::{self, Color32, CornerRadius, Margin, RichText, Stroke};
use omp::opt::gp::{GaussianProcess, MeanKind};
use omp::opt::inverse::{InteractivePdePlayground, eval_interactive_playground};
use omp::opt::schema::{Candidate, EvalStatus, OptimizationResult};
use omp::run::Snapshot;
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Triangulated surface a surrogate's field lives on.
#[derive(Clone, Default)]
pub struct SurfaceMesh {
    pub nodes: Vec<[f64; 3]>,
    pub tris: Vec<[u32; 3]>,
}

/// A trained surrogate over design parameters that predicts a scalar field on a fixed surface mesh.
pub trait FieldSurrogate {
    /// Names of the design parameters (slider labels), in the order `predict` takes them.
    fn param_names(&self) -> &[String];
    /// `(lower, upper)` of every parameter (the trained range).
    fn bounds(&self) -> Vec<(f64, f64)>;
    /// Field for one parameter vector and, when the model provides it, the standard deviation of the
    /// prediction (same length and location as the field).
    fn predict(&self, params: &[f64]) -> (Vec<f64>, Option<Vec<f64>>);
    /// The surface the field is shown on (asked once, when the surrogate is loaded).
    fn mesh(&self) -> SurfaceMesh;
    /// Name of the field for the legend ("von Mises stress", "T", ...).
    fn field_label(&self) -> String {
        "field".into()
    }
    /// Unit of the field, shown after the label (empty: none).
    fn field_unit(&self) -> String {
        String::new()
    }
    /// The field has one value per triangle instead of one per node.
    fn on_elements(&self) -> bool {
        false
    }
    /// Slider start values (default: the middle of every range).
    fn defaults(&self) -> Option<Vec<f64>> {
        None
    }
    /// Writes the surrogate as a `.omprom` file; `None` when it cannot be saved (the demo block).
    fn save_rom(&self, _path: &std::path::Path) -> Option<Result<(), String>> {
        None
    }
}

/// Parametric field ROMs of `omp::rom` (POD + one regressor per mode) shown in the explorer.
impl FieldSurrogate for omp::rom::FieldRom {
    fn param_names(&self) -> &[String] {
        omp::rom::FieldRom::param_names(self)
    }
    fn bounds(&self) -> Vec<(f64, f64)> {
        omp::rom::FieldRom::bounds(self).to_vec()
    }
    fn predict(&self, p: &[f64]) -> (Vec<f64>, Option<Vec<f64>>) {
        omp::rom::FieldRom::predict(self, p)
    }
    fn mesh(&self) -> SurfaceMesh {
        omp::rom::FieldRom::mesh(self)
            .map(|m| SurfaceMesh { nodes: m.nodes.clone(), tris: m.tris.clone() })
            .unwrap_or_default()
    }
    fn field_label(&self) -> String {
        self.meta().name.clone()
    }
    fn field_unit(&self) -> String {
        self.meta().unit.clone()
    }
    fn on_elements(&self) -> bool {
        self.meta().location == omp::rom::FieldLocation::Elements
    }
    fn defaults(&self) -> Option<Vec<f64>> {
        Some(omp::rom::FieldRom::defaults(self))
    }
    fn save_rom(&self, path: &std::path::Path) -> Option<Result<(), String>> {
        Some(omp::rom::FieldRom::save(self, path))
    }
}

/// Physics-Informed Neural Operator (PINO) field models shown in the explorer.
impl FieldSurrogate for omp::rom::PinoModel {
    fn param_names(&self) -> &[String] {
        omp::rom::PinoModel::param_names(self)
    }
    fn bounds(&self) -> Vec<(f64, f64)> {
        omp::rom::PinoModel::bounds(self).to_vec()
    }
    fn predict(&self, p: &[f64]) -> (Vec<f64>, Option<Vec<f64>>) {
        let (raw, std) = omp::rom::PinoModel::predict_from_params(self, p);
        let oc = self.config().out_channels.max(1);
        let (vals, s0) = if oc > 1 {
            (raw.iter().step_by(oc).copied().collect(), std.map(|v| v.iter().step_by(oc).copied().collect()))
        } else {
            (raw, std)
        };
        if self.meta().mesh.is_none()
            && let omp::rom::PinoGrid::Grid1d { n, .. } = *self.grid()
            && n >= 2
            && vals.len() == n
        {
            let mut strip = Vec::with_capacity(n * 4);
            for &v in &vals {
                strip.extend([v, v, v, v]);
            }
            let s_strip = s0.map(|sv| {
                let mut out = Vec::with_capacity(sv.len() * 4);
                for &v in &sv {
                    out.extend([v, v, v, v]);
                }
                out
            });
            return (strip, s_strip);
        }
        (vals, s0)
    }
    fn mesh(&self) -> SurfaceMesh {
        if let Some(m) = &self.meta().mesh {
            return SurfaceMesh { nodes: m.nodes.clone(), tris: m.tris.clone() };
        }
        // Synthesize a flat 2D grid or 1D ribbon surface when the PINO model lives on a grid without an explicit 3D mesh.
        match *self.grid() {
            omp::rom::PinoGrid::Grid2d { nx, ny, .. } if nx >= 2 && ny >= 2 => {
                let xs = self.grid().coords_x();
                let ys = self.grid().coords_y();
                let mut nodes = Vec::with_capacity(nx * ny);
                for &x in &xs {
                    for &y in &ys {
                        nodes.push([x, y, 0.0]);
                    }
                }
                let mut tris = Vec::with_capacity(2 * (nx - 1) * (ny - 1));
                for ix in 0..(nx - 1) {
                    for iy in 0..(ny - 1) {
                        let p00 = (ix * ny + iy) as u32;
                        let p10 = ((ix + 1) * ny + iy) as u32;
                        let p01 = (ix * ny + iy + 1) as u32;
                        let p11 = ((ix + 1) * ny + iy + 1) as u32;
                        tris.push([p00, p10, p11]);
                        tris.push([p00, p11, p01]);
                    }
                }
                return SurfaceMesh { nodes, tris };
            }
            omp::rom::PinoGrid::Grid1d { n, .. } if n >= 2 => {
                let xs = self.grid().coords_x();
                let x0 = xs[0];
                let dx = (xs[n - 1] - x0).abs().max(1e-12);
                let mut nodes = Vec::with_capacity(n * 4);
                for &x in &xs {
                    let u = (x - x0) / dx;
                    for iy in 0..4 {
                        nodes.push([u, (iy as f64 / 3.0) * 0.25, 0.0]);
                    }
                }
                let mut tris = Vec::with_capacity(2 * (n - 1) * 3);
                for ix in 0..(n - 1) {
                    for iy in 0..3 {
                        let p00 = (ix * 4 + iy) as u32;
                        let p10 = ((ix + 1) * 4 + iy) as u32;
                        let p01 = (ix * 4 + iy + 1) as u32;
                        let p11 = ((ix + 1) * 4 + iy + 1) as u32;
                        tris.push([p00, p10, p11]);
                        tris.push([p00, p11, p01]);
                    }
                }
                return SurfaceMesh { nodes, tris };
            }
            _ => {}
        }
        SurfaceMesh::default()
    }
    fn field_label(&self) -> String {
        if self.meta().name.is_empty() { "PINO field".into() } else { self.meta().name.clone() }
    }
    fn field_unit(&self) -> String {
        self.meta().unit.clone()
    }
    fn on_elements(&self) -> bool {
        self.meta().location == omp::rom::FieldLocation::Elements
    }
    fn defaults(&self) -> Option<Vec<f64>> {
        let b = omp::rom::PinoModel::bounds(self);
        if b.is_empty() { None } else { Some(b.iter().map(|&(a, c)| 0.5 * (a + c)).collect()) }
    }
    fn save_rom(&self, path: &std::path::Path) -> Option<Result<(), String>> {
        Some(omp::rom::PinoModel::save(self, path))
    }
}

/// Loads either a parametric [`omp::rom::FieldRom`] or a parametric [`omp::rom::PinoModel`] from a `.omprom` file.
fn load_rom_file(path: &std::path::Path) -> Result<Box<dyn FieldSurrogate + Send>, String> {
    let check_pino = |m: omp::rom::PinoModel| -> Result<Box<dyn FieldSurrogate + Send>, String> {
        if m.param_names().is_empty() {
            return Err(
                "This .omprom file is a non-parametric grid-to-grid PINO operator (no scalar design parameters). Open it in ROM / PINN -> PINO operator instead of the scalar-slider ROM Explorer."
                    .into(),
            );
        }
        Ok(Box::new(m))
    };
    match omp::rom::io::read_gz_json(path) {
        Ok(omp::rom::io::RomFile::Field(ff)) => Ok(Box::new(omp::rom::FieldRom::from_file(ff)?)),
        Ok(omp::rom::io::RomFile::Pino(pf)) => check_pino(omp::rom::PinoModel::from_file(pf)?),
        Ok(omp::rom::io::RomFile::System(_)) => Err(format!(
            "{} holds a reduced dynamical system (not a spatial field ROM). Use it inside a model via the `ctl_rom` (or `rom_thermal`) component, or inspect/export it with `omp-cli rom export`.",
            path.display()
        )),
        Err(first_err) => match omp::rom::PinoModel::load(path) {
            Ok(m) => check_pino(m),
            Err(_) => Err(first_err),
        },
    }
}

/// Live boundary/initial condition interactive surrogate backed by [`InteractivePdePlayground`].
struct InteractiveBcSurrogate {
    pg: InteractivePdePlayground,
    names: Vec<String>,
    bounds: Vec<(f64, f64)>,
    defaults: Vec<f64>,
    is_1d: bool,
    mesh: SurfaceMesh,
}

impl InteractiveBcSurrogate {
    fn new(pg: InteractivePdePlayground) -> Self {
        let sp = pg.slider_params();
        let names: Vec<String> = sp
            .iter()
            .map(|(lbl, _, _, _, _, unit)| {
                if unit.is_empty() { lbl.clone() } else { format!("{lbl} [{unit}]") }
            })
            .collect();
        let bounds: Vec<(f64, f64)> = sp
            .iter()
            .map(|(_, _, lo, hi, _, _)| if (hi - lo).abs() > 1e-12 { (*lo, *hi) } else { (*lo - 0.5, *lo + 0.5) })
            .collect();
        let defaults: Vec<f64> = sp
            .iter()
            .zip(&bounds)
            .map(|((_, _, _, _, base, _), &(lo, hi))| base.clamp(lo, hi))
            .collect();

        let (xs, ys) = if let Ok(ev) = eval_interactive_playground(&pg)
            && ev.grid_x.len() >= 2
        {
            (ev.grid_x, ev.grid_y)
        } else if pg.baseline_grid_x.len() >= 2 {
            (pg.baseline_grid_x.clone(), pg.baseline_grid_y.clone())
        } else {
            let nx = pg.nx.max(2);
            let gx = (0..nx).map(|i| i as f64 / (nx - 1) as f64).collect();
            let gy = if pg.ny >= 2 {
                (0..pg.ny).map(|j| j as f64 / (pg.ny - 1) as f64).collect()
            } else {
                Vec::new()
            };
            (gx, gy)
        };

        let is_1d = ys.len() < 2;
        let nx = xs.len().max(2);
        let x0 = xs.first().copied().unwrap_or(0.0);
        let x1 = xs.last().copied().unwrap_or(1.0);
        let dx = (x1 - x0).abs().max(1e-12);

        let mesh = if !is_1d {
            let ny = ys.len();
            let y0 = ys[0];
            let y1 = ys[ny - 1];
            let dy = (y1 - y0).abs().max(1e-12);
            let aspect = (dy / dx).clamp(0.35, 2.5);
            let mut nodes = Vec::with_capacity(nx * ny);
            for &x in &xs {
                let u = (x - x0) / dx;
                for &y in &ys {
                    let v = ((y - y0) / dy) * aspect;
                    nodes.push([u, v, 0.0]);
                }
            }
            let mut tris = Vec::with_capacity(2 * (nx - 1) * (ny - 1));
            for ix in 0..(nx - 1) {
                for iy in 0..(ny - 1) {
                    let p00 = (ix * ny + iy) as u32;
                    let p10 = ((ix + 1) * ny + iy) as u32;
                    let p01 = (ix * ny + iy + 1) as u32;
                    let p11 = ((ix + 1) * ny + iy + 1) as u32;
                    tris.push([p00, p10, p11]);
                    tris.push([p00, p11, p01]);
                }
            }
            SurfaceMesh { nodes, tris }
        } else {
            let ny_strip = 4usize;
            let mut nodes = Vec::with_capacity(nx * ny_strip);
            for &x in &xs {
                let u = (x - x0) / dx;
                for iy in 0..ny_strip {
                    let v = (iy as f64 / (ny_strip - 1) as f64) * 0.25;
                    nodes.push([u, v, 0.0]);
                }
            }
            let mut tris = Vec::with_capacity(2 * (nx - 1) * (ny_strip - 1));
            for ix in 0..(nx - 1) {
                for iy in 0..(ny_strip - 1) {
                    let p00 = (ix * ny_strip + iy) as u32;
                    let p10 = ((ix + 1) * ny_strip + iy) as u32;
                    let p01 = (ix * ny_strip + iy + 1) as u32;
                    let p11 = ((ix + 1) * ny_strip + iy + 1) as u32;
                    tris.push([p00, p10, p11]);
                    tris.push([p00, p11, p01]);
                }
            }
            SurfaceMesh { nodes, tris }
        };

        Self { pg, names, bounds, defaults, is_1d, mesh }
    }
}

impl FieldSurrogate for InteractiveBcSurrogate {
    fn param_names(&self) -> &[String] {
        &self.names
    }
    fn bounds(&self) -> Vec<(f64, f64)> {
        self.bounds.clone()
    }
    fn predict(&self, params: &[f64]) -> (Vec<f64>, Option<Vec<f64>>) {
        let updated = self.pg.with_slider_values(params);
        match eval_interactive_playground(&updated) {
            Ok(ev) => {
                if self.is_1d {
                    let mut vals = Vec::with_capacity(ev.values.len() * 4);
                    for &v in &ev.values {
                        vals.extend([v, v, v, v]);
                    }
                    let dev = ev.delta.map(|d| {
                        let mut out = Vec::with_capacity(d.len() * 4);
                        for v in d {
                            let a = v.abs();
                            out.extend([a, a, a, a]);
                        }
                        out
                    });
                    (vals, dev)
                } else {
                    let dev = ev.delta.map(|d| d.into_iter().map(f64::abs).collect());
                    (ev.values, dev)
                }
            }
            Err(_) => (vec![f64::NAN; self.mesh.nodes.len()], None),
        }
    }
    fn mesh(&self) -> SurfaceMesh {
        self.mesh.clone()
    }
    fn field_label(&self) -> String {
        if self.pg.field_label.is_empty() {
            if self.pg.title.is_empty() { "Reconstructed field".into() } else { self.pg.title.clone() }
        } else {
            self.pg.field_label.clone()
        }
    }
    fn field_unit(&self) -> String {
        self.pg.field_unit.clone()
    }
    fn defaults(&self) -> Option<Vec<f64>> {
        Some(self.defaults.clone())
    }
}

/// 3D field surrogate handed over from any thread, taken by the window on its next frame:
/// `(surrogate, is_inverse_bc, is_from_inverse)`.
static PENDING: Mutex<Option<(Box<dyn FieldSurrogate + Send>, bool, bool)>> = Mutex::new(None);
/// Optimization result explicitly sent to the explorer (e.g. from Results -> Design Space).
static PENDING_OPT: Mutex<Option<Arc<OptimizationResult>>> = Mutex::new(None);
/// Active model (id and name; `None` on the home page) and its latest completed optimization
/// result, synced by the main app loop. Each model has an explorer state of its own.
static ACTIVE: Mutex<(Option<(u64, String)>, Option<Arc<OptimizationResult>>)> = Mutex::new((None, None));
/// Active model's inverse status and cached interactive BC/field playground (synced cheaply from `mod.rs`).
static ACTIVE_INVERSE: Mutex<(bool, Option<InteractivePdePlayground>)> = Mutex::new((false, None));

/// Navigation action requested from inside the ROM Explorer to the main app shell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RomNavAction {
    #[allow(dead_code)]
    None,
    OpenPinoBcLab,
    GoToInverseField,
    GoToInverseSetup,
}

static PENDING_NAV: Mutex<Option<RomNavAction>> = Mutex::new(None);

/// Takes a queued navigation action triggered from the ROM Explorer controls.
pub fn take_nav_action() -> Option<RomNavAction> {
    PENDING_NAV.lock().ok().and_then(|mut p| p.take())
}

fn push_nav(act: RomNavAction) {
    if let Ok(mut p) = PENDING_NAV.lock() {
        *p = Some(act);
    }
}

/// Action requested from the Design-Space Explorer for the active model.
#[derive(Clone, Debug)]
#[allow(dead_code)]
pub enum ExplorerAction {
    ApplyCursorToModel { var_names: Vec<String>, params: Vec<f64> },
    AddCursorAsCase { var_names: Vec<String>, params: Vec<f64> },
}

static PENDING_ACTION: Mutex<Option<ExplorerAction>> = Mutex::new(None);

/// Takes a queued action triggered from the explorer window (apply cursor design or add as case).
pub fn take_action() -> Option<ExplorerAction> {
    PENDING_ACTION.lock().ok().and_then(|mut p| p.take())
}

/// Hands a 3D field surrogate to the explorer (call [`set_open`] too when the window should appear).
pub fn submit(s: Box<dyn FieldSurrogate + Send>) {
    if let Ok(mut p) = PENDING.lock() {
        *p = Some((s, false, false));
    }
}

/// Hands an interactive reconstructed-field / BC playground to the 3D ROM Explorer.
pub fn submit_inverse_playground(pg: InteractivePdePlayground) {
    let from_inv = pg.from_inverse;
    let surr = InteractiveBcSurrogate::new(pg);
    if let Ok(mut p) = PENDING.lock() {
        *p = Some((Box::new(surr), true, from_inv));
    }
}

/// Syncs whether the active model has an inverse setup/result and its cached interactive playground.
pub fn set_active_inverse(has_inverse: bool, pg: Option<InteractivePdePlayground>) {
    if let Ok(mut slot) = ACTIVE_INVERSE.lock() {
        *slot = (has_inverse, pg);
    }
}

fn active_inverse_snapshot() -> (bool, Option<InteractivePdePlayground>) {
    ACTIVE_INVERSE.lock().map(|a| a.clone()).unwrap_or((false, None))
}

/// Loads a completed optimization / DOE result into the explorer on the next frame.
pub fn load_from_opt(opt: &OptimizationResult) {
    if let Ok(mut p) = PENDING_OPT.lock() {
        *p = Some(Arc::new(opt.clone()));
    }
}

/// Syncs the active model (`(id, name)`, `None` on the home page) and its optimization result, so
/// the explorer shows that model's state and can offer or auto-load its run.
pub fn set_active(doc: Option<(u64, String)>, opt: Option<Arc<OptimizationResult>>) {
    if let Ok(mut a) = ACTIVE.lock() {
        *a = (doc, opt);
    }
}

/// Drops the explorer states of models that are no longer open.
pub fn retain_models(open: &[u64]) {
    STATE.with(|s| s.borrow_mut().retain(|k, _| *k == 0 || open.contains(k)));
}

fn active_snapshot() -> (Option<(u64, String)>, Option<Arc<OptimizationResult>>) {
    ACTIVE.lock().map(|a| a.clone()).unwrap_or((None, None))
}

/// Identity of an optimization result by content (the app re-wraps results in new `Arc`s, so
/// pointers do not tell runs apart): evaluations, wall time and best candidate.
fn opt_sig(o: &OptimizationResult) -> (usize, u64, usize) {
    (o.candidates.len(), o.wall_time.to_bits(), o.best_index.unwrap_or(usize::MAX))
}

/// Enough evaluated points for the GP response surface.
pub(super) fn opt_usable(o: &OptimizationResult) -> bool {
    o.candidates.iter().filter(|c| matches!(c.status, EvalStatus::Ok)).count() >= 3
        && !o.var_names.is_empty()
        && !o.obj_names.is_empty()
}

fn open_id() -> egui::Id {
    egui::Id::unique("omp_rom_explorer_open")
}

pub fn is_open(ctx: &egui::Context) -> bool {
    viewkit::window_open(ctx, open_id())
}

pub fn set_open(ctx: &egui::Context, open: bool) {
    viewkit::set_window_open(ctx, open_id(), open);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Shown {
    /// predicted field, uncertainty fades the color toward gray
    FieldFaded,
    Field,
    /// standard deviation of the prediction
    StdDev,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RangeMode {
    /// grows with every prediction so far (stable colors while a slider moves)
    Running,
    PerFrame,
    Fixed,
}

const MAX_GP_PTS: usize = 150;
const SURF_N2D: usize = 36;
const SURF_NX1D: usize = 48;
const SURF_NY1D: usize = 4;
const SURF_Z_SCALE: f64 = 0.60;

/// Live Gaussian Process response-surface surrogate built from an [`OptimizationResult`].
struct OptSurrogate {
    opt: Arc<OptimizationResult>,
    /// [`opt_sig`] of the loaded result
    sig: (usize, u64, usize),
    n_ok: usize,
    lo: Vec<f64>,
    hi: Vec<f64>,
    best_params: Vec<f64>,
    /// Fitted GP per objective index (`None` = not fitted yet).
    gps: Vec<Option<Result<GaussianProcess, String>>>,
    subsampled_from: Option<usize>,
    obj_idx: usize,
    x_var: usize,
    y_var: usize,
    show_points: bool,
    /// Cached per-objective `(mean, std)` at the current slider point.
    obj_preds: Vec<Option<(f64, f64)>>,
    /// Nearest evaluated `Ok` candidate `(index_in_opt_candidates, normalized_l2_dist)`.
    nearest: Option<(usize, f64)>,
    lines3d: Vec<([f64; 3], [f64; 3], Color32)>,
    points3d: Vec<([f64; 3], Color32, f32)>,
    overlay: String,
}

impl OptSurrogate {
    fn from_opt(opt: Arc<OptimizationResult>) -> Result<Self, String> {
        let d = opt.var_names.len();
        let m = opt.obj_names.len();
        if d == 0 || m == 0 {
            return Err("Optimization result has no design variables or objectives to explore.".into());
        }
        let ok_pts: Vec<&Candidate> =
            opt.candidates.iter().filter(|c| matches!(c.status, EvalStatus::Ok) && c.params.len() == d).collect();
        let n_ok = ok_pts.len();

        let mut lo = vec![f64::INFINITY; d];
        let mut hi = vec![f64::NEG_INFINITY; d];
        for c in &ok_pts {
            for j in 0..d {
                let v = c.params[j];
                if v.is_finite() {
                    lo[j] = lo[j].min(v);
                    hi[j] = hi[j].max(v);
                }
            }
        }
        for j in 0..d {
            if !lo[j].is_finite() || (hi[j] - lo[j]).abs() <= 1e-12 {
                lo[j] = if lo[j].is_finite() { lo[j] - 0.5 } else { 0.0 };
                hi[j] = lo[j] + 1.0;
            }
        }

        let best_params = opt
            .best_index
            .and_then(|bi| opt.candidates.get(bi))
            .filter(|c| c.params.len() == d && c.params.iter().all(|v| v.is_finite()))
            .or_else(|| ok_pts.first().copied())
            .map(|c| (0..d).map(|j| c.params[j].clamp(lo[j], hi[j])).collect())
            .unwrap_or_else(|| (0..d).map(|j| 0.5 * (lo[j] + hi[j])).collect());

        let sig = opt_sig(&opt);
        let mut s = OptSurrogate {
            opt,
            sig,
            n_ok,
            lo,
            hi,
            best_params,
            gps: vec![None; m],
            subsampled_from: None,
            obj_idx: 0,
            x_var: 0,
            y_var: usize::from(d > 1),
            show_points: true,
            obj_preds: vec![None; m],
            nearest: None,
            lines3d: Vec::new(),
            points3d: Vec::new(),
            overlay: String::new(),
        };
        // Fit objectives immediately up to 8; any remaining objectives are lazy-fitted in update_opt.
        for k in 0..m.min(8) {
            s.ensure_gp(k);
        }
        if !matches!(s.gps.first(), Some(Some(Ok(_))))
            && let Some(ok_k) = s.gps.iter().position(|g| matches!(g, Some(Ok(_))))
        {
            s.obj_idx = ok_k;
        }
        Ok(s)
    }

    fn ensure_gp(&mut self, obj_idx: usize) {
        if obj_idx >= self.gps.len() || self.gps[obj_idx].is_some() {
            return;
        }
        let d = self.opt.var_names.len();
        let pts: Vec<&Candidate> = self
            .opt
            .candidates
            .iter()
            .filter(|c| {
                matches!(c.status, EvalStatus::Ok)
                    && c.params.len() == d
                    && c.objectives.get(obj_idx).is_some_and(|v| v.is_finite())
            })
            .collect();
        if pts.len() < 3 {
            self.gps[obj_idx] =
                Some(Err(format!("GP surrogate needs at least 3 evaluated points (got {}).", pts.len())));
            return;
        }
        if pts.len() > MAX_GP_PTS {
            self.subsampled_from = Some(pts.len());
        }
        let fit_pts: Vec<&Candidate> = if pts.len() > MAX_GP_PTS {
            (0..MAX_GP_PTS).map(|i| pts[i * (pts.len() - 1) / (MAX_GP_PTS - 1)]).collect()
        } else {
            pts
        };
        let x_norm: Vec<Vec<f64>> = fit_pts
            .iter()
            .map(|c| (0..d).map(|j| ((c.params[j] - self.lo[j]) / (self.hi[j] - self.lo[j])).clamp(0.0, 1.0)).collect())
            .collect();
        let y: Vec<f64> = fit_pts.iter().map(|c| c.objectives[obj_idx]).collect();
        let gp = GaussianProcess::fit(&x_norm, &y, MeanKind::Universal, 3, 42);
        self.gps[obj_idx] = Some(gp);
    }

    fn normalize(&self, params: &[f64]) -> Vec<f64> {
        let d = self.lo.len();
        (0..d)
            .map(|j| {
                let v = params.get(j).copied().unwrap_or(self.lo[j]);
                ((v - self.lo[j]) / (self.hi[j] - self.lo[j])).clamp(0.0, 1.0)
            })
            .collect()
    }

    fn active_gp(&self) -> Option<&Result<GaussianProcess, String>> {
        self.gps.get(self.obj_idx).and_then(|g| g.as_ref())
    }
}

enum Source {
    None,
    Field(Box<dyn FieldSurrogate + Send>),
    Opt(OptSurrogate),
}

struct Explorer {
    source: Source,
    is_demo: bool,
    is_inverse_bc: bool,
    is_from_inverse: bool,
    /// [`opt_sig`] of the model's optimization result when last looked at: a new run (a change) is
    /// loaded automatically unless a field surrogate is shown
    seen_active: Option<(usize, u64, usize)>,
    verts: Vec<[f64; 3]>,
    tris: Vec<[u32; 3]>,
    /// element field: every triangle has its own three vertices
    elem: bool,
    names: Vec<String>,
    units: Vec<String>,
    bounds: Vec<(f64, f64)>,
    defaults: Vec<f64>,
    params: Vec<f64>,
    label: String,
    unit: String,
    view: View3D,
    snap: Snapshot,
    scene_box: ([f64; 3], [f64; 3]),
    dirty: bool,
    field: Vec<f64>,
    std: Option<Vec<f64>>,
    /// per-vertex colors of the last prediction and the legend range of what is shown
    colors: Vec<Color32>,
    legend: (f32, f32),
    shown: Shown,
    range_mode: RangeMode,
    run_range: (f64, f64),
    run_std_max: f64,
    fixed_range: (f64, f64),
    cmap_ix: usize,
    predict_ms: f64,
    stats: (f64, f64, f64),
    error: Option<String>,
    notice: Option<String>,
    param_search: String,
    last_dark: Option<bool>,
}

impl Explorer {
    fn new() -> Self {
        let mut view = View3D::default();
        view.field = Field::None;
        view.show_ground = false;
        view.live.preset = omp::render::live::LivePreset::Raster;
        view.live_ui = false;
        Explorer {
            source: Source::None,
            is_demo: false,
            is_inverse_bc: false,
            is_from_inverse: false,
            seen_active: None,
            verts: vec![],
            tris: vec![],
            elem: false,
            names: vec![],
            units: vec![],
            bounds: vec![],
            defaults: vec![],
            params: vec![],
            label: String::new(),
            unit: String::new(),
            view,
            snap: Snapshot::default(),
            scene_box: ([-1.0; 3], [1.0; 3]),
            dirty: true,
            field: vec![],
            std: None,
            colors: vec![],
            legend: (0.0, 1.0),
            shown: Shown::FieldFaded,
            range_mode: RangeMode::Running,
            run_range: (f64::INFINITY, f64::NEG_INFINITY),
            run_std_max: 0.0,
            fixed_range: (0.0, 1.0),
            cmap_ix: 0,
            predict_ms: 0.0,
            stats: (0.0, 0.0, 0.0),
            error: None,
            notice: None,
            param_search: String::new(),
            last_dark: None,
        }
    }

    fn load_field(&mut self, m: Box<dyn FieldSurrogate + Send>, is_demo: bool, is_inverse_bc: bool, is_from_inverse: bool) {
        let mesh = m.mesh();
        self.elem = m.on_elements();
        if self.elem {
            // flat colors per triangle: unshared vertices
            self.verts.clear();
            self.tris.clear();
            for t in &mesh.tris {
                let b = self.verts.len() as u32;
                for &i in t {
                    self.verts.push(mesh.nodes.get(i as usize).copied().unwrap_or([0.0; 3]));
                }
                self.tris.push([b, b + 1, b + 2]);
            }
        } else {
            self.verts = mesh.nodes;
            self.tris = mesh.tris;
        }
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in self.verts.iter().filter(|p| p.iter().all(|v| v.is_finite())) {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        self.scene_box = if lo[0].is_finite() { (lo, hi) } else { ([-1.0; 3], [1.0; 3]) };
        self.names = m.param_names().to_vec();
        self.units = vec![String::new(); self.names.len()];
        self.bounds = m.bounds();
        self.bounds.resize(self.names.len(), (0.0, 1.0));
        self.defaults = match m.defaults() {
            Some(d) if d.len() == self.names.len() => d,
            _ => self.bounds.iter().map(|(a, b)| 0.5 * (a + b)).collect(),
        };
        self.params = self.defaults.clone();
        self.label = m.field_label();
        self.unit = m.field_unit();
        self.source = Source::Field(m);
        self.is_demo = is_demo;
        self.is_inverse_bc = is_inverse_bc;
        self.is_from_inverse = is_from_inverse;
        if is_inverse_bc {
            self.shown = Shown::Field;
        }
        self.view.fitted = false;
        self.reset_range();
        self.dirty = true;
        self.error = None;
    }

    fn load_opt(&mut self, opt: Arc<OptimizationResult>) {
        match OptSurrogate::from_opt(opt) {
            Ok(os) => {
                let d = os.opt.var_names.len();
                self.elem = false;
                self.names = os.opt.var_names.clone();
                self.units = (0..d).map(|j| os.opt.var_units.get(j).cloned().unwrap_or_default()).collect();
                self.bounds = (0..d).map(|j| (os.lo[j], os.hi[j])).collect();
                self.defaults = os.best_params.clone();
                self.params = self.defaults.clone();
                self.label = os.opt.obj_names.get(os.obj_idx).cloned().unwrap_or_else(|| "Objective".into());
                self.unit = os.opt.obj_units.get(os.obj_idx).cloned().unwrap_or_default();
                self.scene_box = ([0.0, 0.0, 0.0], [1.0, 1.0, SURF_Z_SCALE + 0.05]);
                // the previous surface is not drawn while the new one is being built
                self.verts.clear();
                self.tris.clear();
                self.colors.clear();
                self.field.clear();
                self.std = None;
                self.source = Source::Opt(os);
                self.is_demo = false;
                self.is_inverse_bc = false;
                self.is_from_inverse = false;
                self.view.fitted = false;
                self.reset_range();
                self.dirty = true;
                self.error = None;
            }
            Err(e) => {
                self.error = Some(e);
            }
        }
    }

    fn reset_range(&mut self) {
        self.run_range = (f64::INFINITY, f64::NEG_INFINITY);
        self.run_std_max = 0.0;
        self.dirty = true;
    }

    /// Evaluates the surrogate and rebuilds the vertex colors (only when a slider, the shown quantity or the
    /// range changed).
    fn update(&mut self, dark: bool) {
        self.last_dark = Some(dark);
        match &self.source {
            Source::None => return,
            Source::Field(_) => self.update_field(),
            Source::Opt(_) => self.update_opt(dark),
        }
    }

    fn update_field(&mut self) {
        let Source::Field(m) = &self.source else { return };
        let t0 = Instant::now();
        let (f, s) = m.predict(&self.params);
        self.predict_ms = t0.elapsed().as_secs_f64() * 1e3;
        let want = if self.elem { self.tris.len() } else { self.verts.len() };
        if f.len() == want {
            self.error = None;
        } else {
            self.error = Some(format!(
                "surrogate returned {} values for {} {}",
                f.len(),
                want,
                if self.elem { "triangles" } else { "nodes" }
            ));
            self.field.clear();
            self.std = None;
            self.colors.clear();
            self.dirty = false;
            return;
        }
        let s = s.filter(|s| s.len() == f.len());
        let (mut lo, mut hi, mut sum, mut n) = (f64::INFINITY, f64::NEG_INFINITY, 0.0, 0usize);
        for &v in f.iter().filter(|v| v.is_finite()) {
            lo = lo.min(v);
            hi = hi.max(v);
            sum += v;
            n += 1;
        }
        self.stats = (lo, hi, if n > 0 { sum / n as f64 } else { 0.0 });
        let smax =
            s.as_ref().map(|s| s.iter().copied().filter(|v| v.is_finite()).fold(0.0f64, f64::max)).unwrap_or(0.0);
        if lo.is_finite() {
            self.run_range = (self.run_range.0.min(lo), self.run_range.1.max(hi));
        }
        self.run_std_max = self.run_std_max.max(smax);
        self.field = f;
        self.std = s;
        self.recolor(lo, hi, smax);
        self.dirty = false;
    }

    fn update_opt(&mut self, dark: bool) {
        let t0 = Instant::now();
        let Source::Opt(os) = &mut self.source else { return };
        let d = os.opt.var_names.len();
        let m = os.opt.obj_names.len();
        os.obj_idx = os.obj_idx.min(m.saturating_sub(1));
        os.x_var = os.x_var.min(d.saturating_sub(1));
        if d >= 2 {
            if os.y_var >= d || os.y_var == os.x_var {
                os.y_var = (os.x_var + 1) % d;
            }
        } else {
            os.y_var = 0;
        }
        os.ensure_gp(os.obj_idx);
        // Lazy-fit all objectives so every KPI in the live readout is available (even > 6 objectives)
        for k in 0..m {
            if os.gps[k].is_none() {
                os.ensure_gp(k);
            }
        }
        self.label = os.opt.obj_names.get(os.obj_idx).cloned().unwrap_or_else(|| "Objective".into());
        self.unit = os.opt.obj_units.get(os.obj_idx).cloned().unwrap_or_default();

        let q_cur = os.normalize(&self.params);

        // Live predictions across all fitted objectives at the current slider point
        for k in 0..m {
            os.obj_preds[k] =
                os.gps.get(k).and_then(|g| g.as_ref()).and_then(|r| r.as_ref().ok()).map(|gp| gp.predict(&q_cur));
        }

        // Nearest evaluated candidate in normalized parameter space
        let mut best_near: Option<(usize, f64)> = None;
        for (ci, c) in os.opt.candidates.iter().enumerate() {
            if !matches!(c.status, EvalStatus::Ok) || c.params.len() != d {
                continue;
            }
            let dist2: f64 = (0..d)
                .map(|j| {
                    let qj = ((c.params[j] - os.lo[j]) / (os.hi[j] - os.lo[j])).clamp(0.0, 1.0);
                    (qj - q_cur[j]).powi(2)
                })
                .sum();
            let dist = (dist2 / d.max(1) as f64).sqrt();
            if best_near.is_none_or(|(_, bd)| dist < bd) {
                best_near = Some((ci, dist));
            }
        }
        os.nearest = best_near;

        let gp = match os.active_gp() {
            Some(Ok(g)) => g.clone(),
            Some(Err(e)) => {
                self.error = Some(e.clone());
                self.verts.clear();
                self.tris.clear();
                self.field.clear();
                self.std = None;
                self.colors.clear();
                os.lines3d.clear();
                os.points3d.clear();
                self.predict_ms = t0.elapsed().as_secs_f64() * 1e3;
                self.dirty = false;
                return;
            }
            None => {
                self.dirty = false;
                return;
            }
        };
        self.error = None;

        let (nx, ny) = if d >= 2 { (SURF_N2D, SURF_N2D) } else { (SURF_NX1D, SURF_NY1D) };
        let nv = nx * ny;
        let mut f = Vec::with_capacity(nv);
        let mut s = Vec::with_capacity(nv);
        let mut q = q_cur.clone();
        for iy in 0..ny {
            let ty = iy as f64 / (ny - 1).max(1) as f64;
            if d >= 2 {
                q[os.y_var] = ty;
            }
            for ix in 0..nx {
                let tx = ix as f64 / (nx - 1).max(1) as f64;
                q[os.x_var] = tx;
                let (mu, sd) = gp.predict(&q);
                f.push(mu);
                s.push(sd);
            }
        }
        self.predict_ms = t0.elapsed().as_secs_f64() * 1e3;

        let (mut lo, mut hi, mut sum, mut n) = (f64::INFINITY, f64::NEG_INFINITY, 0.0, 0usize);
        for &v in f.iter().filter(|v| v.is_finite()) {
            lo = lo.min(v);
            hi = hi.max(v);
            sum += v;
            n += 1;
        }
        self.stats = (lo, hi, if n > 0 { sum / n as f64 } else { 0.0 });
        let smax = s.iter().copied().filter(|v| v.is_finite()).fold(0.0f64, f64::max);
        if lo.is_finite() {
            self.run_range = (self.run_range.0.min(lo), self.run_range.1.max(hi));
        }
        self.run_std_max = self.run_std_max.max(smax);

        // Height mapping range (stable while dragging sliders in Running / Fixed mode)
        let (z_lo, z_hi) = match self.range_mode {
            RangeMode::Running if self.run_range.0.is_finite() => self.run_range,
            RangeMode::Fixed => self.fixed_range,
            _ => (lo, hi),
        };
        let z_span = if (z_hi - z_lo).abs() > 1e-30 { z_hi - z_lo } else { 1.0 };
        let map_z = |v: f64| ((v - z_lo) / z_span).clamp(-0.08, 1.08) * SURF_Z_SCALE;

        // Build surface vertices & triangles
        self.verts.clear();
        self.verts.reserve(nv);
        for iy in 0..ny {
            let ty = iy as f64 / (ny - 1).max(1) as f64;
            let wy = if d >= 2 { ty } else { 0.35 + 0.30 * ty };
            for ix in 0..nx {
                let tx = ix as f64 / (nx - 1).max(1) as f64;
                let v = f[iy * nx + ix];
                let wz = if v.is_finite() { map_z(v) } else { 0.0 };
                self.verts.push([tx, wy, wz]);
            }
        }
        self.tris.clear();
        self.tris.reserve((nx - 1) * (ny - 1) * 2);
        for iy in 0..(ny - 1) {
            for ix in 0..(nx - 1) {
                let p = (iy * nx + ix) as u32;
                let qv = p + nx as u32;
                self.tris.push([p, p + 1, qv + 1]);
                self.tris.push([p, qv + 1, qv]);
            }
        }

        // Build 3D axes, subtle base grid, and cursor drop-line (theme-aware)
        os.lines3d.clear();
        let grid_col = theme::vp_grid_minor(dark);
        for k in 0..=4 {
            let t = k as f64 * 0.25;
            os.lines3d.push(([t, 0.0, 0.0], [t, 1.0, 0.0], grid_col));
            os.lines3d.push(([0.0, t, 0.0], [1.0, t, 0.0], grid_col));
        }
        os.lines3d.push(([0.0, 0.0, 0.0], [1.04, 0.0, 0.0], theme::vp_axis(0, dark)));
        os.lines3d.push(([0.0, 0.0, 0.0], [0.0, 1.04, 0.0], theme::vp_axis(1, dark)));
        os.lines3d.push(([0.0, 0.0, 0.0], [0.0, 0.0, SURF_Z_SCALE + 0.04], theme::vp_axis(2, dark)));

        let cx = q_cur[os.x_var];
        let cy = if d >= 2 { q_cur[os.y_var] } else { 0.5 };
        let (mu_cur, _) = gp.predict(&q_cur);
        let cz = if mu_cur.is_finite() { map_z(mu_cur) } else { 0.0 };
        let cursor_col = theme::series_line(5, dark);
        os.lines3d.push(([cx, cy, 0.0], [cx, cy, cz], cursor_col));

        // Evaluated design points + current slider cursor
        let best_col = theme::vp_select(dark);
        let feas_col = theme::ink_primary(dark);
        let infeas_col = theme::error(dark);
        os.points3d.clear();
        if os.show_points {
            for (ci, c) in os.opt.candidates.iter().enumerate() {
                if !matches!(c.status, EvalStatus::Ok) || c.params.len() != d {
                    continue;
                }
                let Some(&ov) = c.objectives.get(os.obj_idx) else { continue };
                if !ov.is_finite() {
                    continue;
                }
                let px = ((c.params[os.x_var] - os.lo[os.x_var]) / (os.hi[os.x_var] - os.lo[os.x_var])).clamp(0.0, 1.0);
                let py = if d >= 2 {
                    ((c.params[os.y_var] - os.lo[os.y_var]) / (os.hi[os.y_var] - os.lo[os.y_var])).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                let pz = map_z(ov);
                let is_best = os.opt.best_index == Some(ci);
                let (col, rad) = if is_best {
                    (best_col, 6.5)
                } else if c.feasible {
                    (feas_col, 4.0)
                } else {
                    (infeas_col, 3.2)
                };
                os.points3d.push(([px, py, pz], col, rad));
            }
        }
        os.points3d.push(([cx, cy, cz], cursor_col, 7.0));

        // Axis overlay text
        let xu = os.opt.var_units.get(os.x_var).map(|u| u.as_str()).unwrap_or("");
        let x_line = format!(
            "X (red): {} [{} .. {}]",
            os.opt.var_names[os.x_var],
            fmt_unit(os.lo[os.x_var], xu),
            fmt_unit(os.hi[os.x_var], xu),
        );
        let z_line = format!("Z / color (blue): {}", self.label);
        os.overlay = if d >= 2 {
            let yu = os.opt.var_units.get(os.y_var).map(|u| u.as_str()).unwrap_or("");
            let y_line = format!(
                "Y (green): {} [{} .. {}]",
                os.opt.var_names[os.y_var],
                fmt_unit(os.lo[os.y_var], yu),
                fmt_unit(os.hi[os.y_var], yu),
            );
            format!("{x_line}\n{y_line}\n{z_line}")
        } else {
            format!("{x_line}\n{z_line}")
        };

        self.field = f;
        self.std = Some(s);
        self.recolor(lo, hi, smax);
        self.dirty = false;
    }

    fn recolor(&mut self, frame_lo: f64, frame_hi: f64, frame_smax: f64) {
        let cmap = self.view.cmap;
        let cm = move |t: f32| -> Color32 {
            match cmap {
                Some(c) => {
                    let x = c.eval(t as f64);
                    Color32::from_rgb(x[0], x[1], x[2])
                }
                None => view3d::colormap(t),
            }
        };
        let show_std = self.shown == Shown::StdDev && self.std.is_some();
        let (lo, hi) = if show_std {
            (0.0, if self.range_mode == RangeMode::PerFrame { frame_smax } else { self.run_std_max })
        } else {
            match self.range_mode {
                RangeMode::Running if self.run_range.0.is_finite() => self.run_range,
                RangeMode::Fixed => self.fixed_range,
                _ => (frame_lo, frame_hi),
            }
        };
        let span = if (hi - lo).abs() > 1e-300 { hi - lo } else { 1.0 };
        let fade = self.shown == Shown::FieldFaded;
        let sref = if self.range_mode == RangeMode::PerFrame { frame_smax } else { self.run_std_max }.max(1e-300);
        let gray = Color32::from_gray(150);
        let src = if show_std { self.std.as_ref().unwrap() } else { &self.field };
        let col = |i: usize| -> Color32 {
            let v = src[i];
            if !v.is_finite() {
                return Color32::from_gray(90);
            }
            let c = cm(((v - lo) / span) as f32);
            match (&self.std, fade) {
                (Some(s), true) if s[i].is_finite() => {
                    let a = (s[i] / sref).clamp(0.0, 1.0) as f32 * 0.85;
                    let mix = |x: u8, g: u8| (x as f32 + (g as f32 - x as f32) * a) as u8;
                    Color32::from_rgb(mix(c.r(), gray.r()), mix(c.g(), gray.g()), mix(c.b(), gray.b()))
                }
                _ => c,
            }
        };
        let n = if self.elem { self.tris.len() } else { self.verts.len() };
        self.colors.clear();
        if self.elem {
            for i in 0..n {
                let c = col(i);
                self.colors.extend([c, c, c]);
            }
        } else {
            self.colors.extend((0..n).map(col));
        }
        self.legend = (lo as f32, hi as f32);
    }

    fn controls(&mut self, ui: &mut egui::Ui, active_opt: Option<&Arc<OptimizationResult>>, embedded: bool) {
        let dark = ui.visuals().dark_mode;
        let (has_inverse, active_pg) = active_inverse_snapshot();
        let mut moved = false;
        let mut changed = false;
        let mut load_opt_req: Option<Arc<OptimizationResult>> = None;
        let mut load_pg_req: Option<InteractivePdePlayground> = None;
        let mut load_demo_req = false;
        let mut reset_range_req = false;

        // Compact ROM / PINN Navigation & Inverse Hint strip
        egui::Frame::NONE
            .fill(theme::well_fill(dark))
            .stroke(Stroke::new(1.0, theme::border_subtle(dark)))
            .corner_radius(CornerRadius::same(theme::r_md()))
            .inner_margin(Margin::symmetric(8, 6))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                if has_inverse
                    && !self.is_inverse_bc
                    && let Some(pg) = active_pg.as_ref()
                {
                    let bg = theme::solid_accent_bg(dark);
                    let ink = theme::on_solid(bg);
                    let load_btn = egui::Button::new((
                        icons::atom_colored(icons::views::FIELD, 13.0, ink),
                        theme::semibold("Load reconstructed field & BCs").size(12.0).color(ink),
                    ))
                    .fill(bg)
                    .corner_radius(theme::r_sm());
                    if ui
                        .add(load_btn)
                        .on_hover_text("Load the active model's reconstructed field with live boundary/initial condition sliders")
                        .clicked()
                    {
                        load_pg_req = Some(pg.clone());
                    }
                    ui.add_space(4.0);
                }
                ui.horizontal_wrapped(|ui| {
                    ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
                    if ui
                        .add(icons::button(icons::views::WAVE, "PINO & BC Lab →"))
                        .on_hover_text("Compare Live vs. Baseline fields, change BC types (Dirichlet/Neumann/Robin), and train a PINO operator")
                        .clicked()
                    {
                        push_nav(RomNavAction::OpenPinoBcLab);
                    }
                    if has_inverse {
                        if ui
                            .add(icons::button(icons::views::FIELD, "← Inverse field"))
                            .on_hover_text("Return to the Inverse Reconstructed Field view")
                            .clicked()
                        {
                            push_nav(RomNavAction::GoToInverseField);
                        }
                    } else if ui
                        .add(icons::button(icons::views::TARGET, "Inverse setup"))
                        .on_hover_text("Estimate unknown BCs/ICs from sensor measurements")
                        .clicked()
                    {
                        push_nav(RomNavAction::GoToInverseSetup);
                    }
                });
                if self.is_inverse_bc {
                    ui.add_space(3.0);
                    ui.label(
                        RichText::new(if self.is_from_inverse {
                            "Drag BC / IC sliders to morph the field live in 3D · Reset returns to the recovered inverse estimate."
                        } else {
                            "Drag BC / IC sliders to morph the field live in 3D · Reset returns to the baseline BCs."
                        })
                        .small()
                        .color(theme::ink_muted(dark)),
                    );
                }
            });
        ui.add_space(4.0);

        if let Some(pg) = load_pg_req {
            let from_inv = pg.from_inverse;
            self.load_field(Box::new(InteractiveBcSurrogate::new(pg)), false, true, from_inv);
            return;
        }

        // Source header & switcher
        let (src_title, src_sub, is_opt_stale) = match &self.source {
            Source::Opt(os) => {
                let stale = active_opt.is_some_and(|a| opt_sig(a) != os.sig);
                let sub = format!("{} · {} evaluated pts", os.opt.method_used, os.n_ok);
                ("Optimization GP surrogate".to_string(), sub, stale)
            }
            Source::Field(_) => {
                let title = if self.is_demo {
                    "Demo: heated block (3D field)".to_string()
                } else if self.is_inverse_bc {
                    if self.is_from_inverse {
                        "Reconstructed field & BCs (Inverse)".to_string()
                    } else {
                        "Interactive PDE & BC surrogate".to_string()
                    }
                } else {
                    "3D field surrogate (ROM)".to_string()
                };
                let sub = format!("{} vertices · {} tris", self.verts.len(), self.tris.len());
                (title, sub, false)
            }
            Source::None => (String::new(), String::new(), false),
        };

        egui::Frame::NONE
            .fill(theme::panel_alt_fill(dark))
            .stroke(Stroke::new(1.0, theme::border_default(dark)))
            .corner_radius(CornerRadius::same(theme::r_md()))
            .inner_margin(Margin::symmetric(8, 6))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.label(theme::semibold(&src_title).size(12.5).color(theme::ink_primary(dark)));
                ui.label(RichText::new(src_sub).small().color(theme::ink_muted(dark)));
                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    // whole buttons move to the next row; their labels never wrap inside them
                    ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
                    if let Some(a) = active_opt {
                        let show_load = !matches!(self.source, Source::Opt(_)) || is_opt_stale;
                        if show_load {
                            let lbl = if is_opt_stale { "Reload latest run" } else { "Load optimization run" };
                            if ui.small_button(lbl).clicked() {
                                load_opt_req = Some(a.clone());
                            }
                        }
                    }
                    if ui
                        .small_button("Open ROM file…")
                        .on_hover_text("Load a parametric field ROM or PINO model (.omprom) trained with omp::rom")
                        .clicked()
                        && let Some(path) =
                            rfd::FileDialog::new().add_filter("Reduced-order model", &["omprom"]).pick_file()
                    {
                        match load_rom_file(&path) {
                            Ok(rom) => {
                                self.error = None;
                                submit(rom);
                            }
                            Err(e) => {
                                self.error = Some(format!("Failed to open {}: {e}", path.display()));
                            }
                        }
                    }
                    if !self.is_demo
                        && ui
                            .small_button("3D field demo")
                            .on_hover_text("Load the synthetic heated-block 3D field surrogate demo")
                            .clicked()
                    {
                        load_demo_req = true;
                    }
                    if embedded
                        && ui
                            .small_button("Pop out")
                            .on_hover_text("Open the response surface explorer in a separate window")
                            .clicked()
                    {
                        set_open(ui.ctx(), true);
                    }
                });
            });

        if let Some(a) = load_opt_req {
            self.load_opt(a);
            return;
        }
        if load_demo_req {
            self.load_field(Box::new(DemoBlock::new()), true, false, false);
            return;
        }

        // Optimization-specific controls: Objective & 3D surface axes + GP quality badge
        if let Source::Opt(os) = &mut self.source {
            ui.add_space(4.0);
            ui.label(RichText::new("Response surface").strong());
            let prev_obj = os.obj_idx;
            egui::ComboBox::from_id_salt("rom_opt_obj")
                .selected_text(os.opt.obj_names.get(os.obj_idx).map(|s| s.as_str()).unwrap_or("Objective"))
                .show_ui(ui, |ui| {
                    for (k, n) in os.opt.obj_names.iter().enumerate() {
                        ui.selectable_value(&mut os.obj_idx, k, n);
                    }
                });
            if os.obj_idx != prev_obj {
                reset_range_req = true;
                changed = true;
            }

            let d = os.opt.var_names.len();
            if d >= 2 {
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("X:").small());
                    let prev_x = os.x_var;
                    egui::ComboBox::from_id_salt("rom_opt_x")
                        .width(95.0)
                        .selected_text(&os.opt.var_names[os.x_var])
                        .show_ui(ui, |ui| {
                            for (j, n) in os.opt.var_names.iter().enumerate() {
                                ui.selectable_value(&mut os.x_var, j, n);
                            }
                        });
                    if os.x_var != prev_x {
                        if os.y_var == os.x_var {
                            os.y_var = prev_x;
                        }
                        changed = true;
                    }
                    ui.label(RichText::new("Y:").small());
                    let prev_y = os.y_var;
                    egui::ComboBox::from_id_salt("rom_opt_y")
                        .width(95.0)
                        .selected_text(&os.opt.var_names[os.y_var])
                        .show_ui(ui, |ui| {
                            for (j, n) in os.opt.var_names.iter().enumerate() {
                                if j != os.x_var {
                                    ui.selectable_value(&mut os.y_var, j, n);
                                }
                            }
                        });
                    if os.y_var != prev_y {
                        changed = true;
                    }
                });
            }

            if ui.checkbox(&mut os.show_points, "Show evaluated points").changed() {
                changed = true;
            }

            if let Some(Ok(gp)) = os.active_gp() {
                let q2_col = if gp.q2_loo >= 0.95 {
                    theme::success(dark)
                } else if gp.q2_loo >= 0.80 {
                    theme::warn(dark)
                } else {
                    theme::error(dark)
                };
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new(format!("LOO Q² = {:.3}", gp.q2_loo)).small().color(q2_col));
                    ui.label(RichText::new(format!("· NRMSE = {:.4}", gp.nrmse_loo)).small().weak());
                });
                if let Some(total) = os.subsampled_from {
                    ui.label(RichText::new(format!("GP fitted on {MAX_GP_PTS} of {total} points")).small().weak());
                }
            }
            ui.separator();
        }

        if reset_range_req {
            self.reset_range();
        }

        // Design / BC parameter sliders with search filter
        ui.label(
            theme::semibold(if self.is_inverse_bc { "Boundary / initial conditions" } else { "Design parameters" })
                .size(12.5)
                .color(theme::ink_primary(dark)),
        );
        if self.params.len() > 3 {
            let q = self.param_search.trim().to_ascii_lowercase();
            let matched = if q.is_empty() {
                self.params.len()
            } else {
                self.names.iter().filter(|n| n.to_ascii_lowercase().contains(&q)).count()
            };
            let badge = (!q.is_empty()).then(|| format!("{matched}/{}", self.params.len()));
            viewkit::search_box(
                ui,
                ui.make_persistent_id("rom_param_search"),
                &mut self.param_search,
                "Filter parameters…",
                badge.as_deref(),
            );
            ui.add_space(theme::SP_XS);
        }
        let pq = self.param_search.trim().to_ascii_lowercase();
        let mut shown_params = 0usize;
        for i in 0..self.params.len() {
            if !pq.is_empty() && !self.names[i].to_ascii_lowercase().contains(&pq) {
                continue;
            }
            shown_params += 1;
            let (a, b) = self.bounds[i];
            let log = a > 0.0 && b / a > 100.0;
            let u = self.units.get(i).map(|s| s.as_str()).unwrap_or("");
            ui.horizontal(|ui| {
                if ui.small_button("\u{21BA}").on_hover_text("Reset to start value").clicked() {
                    self.params[i] = self.defaults[i];
                    moved = true;
                }
                if u.is_empty() {
                    ui.label(&self.names[i]);
                } else {
                    ui.label(format!("{} [{}]", self.names[i], u));
                }
            });
            let r = ui.add(
                egui::Slider::new(&mut self.params[i], a..=b)
                    .logarithmic(log)
                    .clamping(egui::SliderClamping::Always)
                    .smart_aim(false),
            );
            moved |= r.changed();
        }
        if shown_params == 0 && !pq.is_empty() {
            ui.label(RichText::new("No matching parameters.").small().weak());
        }
        ui.horizontal_wrapped(|ui| {
            let reset_lbl = if matches!(self.source, Source::Opt(_)) {
                "Reset to best"
            } else if self.is_inverse_bc {
                if self.is_from_inverse { "Reset to recovered BCs" } else { "Reset to baseline" }
            } else {
                "Reset all"
            };
            if ui.button(reset_lbl).clicked() {
                self.params = self.defaults.clone();
                moved = true;
            }
            if matches!(self.source, Source::Opt(_))
                && ui.button("Midpoint").on_hover_text("Set all parameters to the middle of their ranges").clicked()
            {
                for i in 0..self.params.len() {
                    let (a, b) = self.bounds[i];
                    self.params[i] = 0.5 * (a + b);
                }
                moved = true;
            }
            if ui.button("Random").on_hover_text("Random point in the design space").clicked() {
                let mut s = (Instant::now().elapsed().subsec_nanos() as u64)
                    ^ 0x9E37_79B9_7F4A_7C15
                    ^ (self.predict_ms.to_bits());
                for i in 0..self.params.len() {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    let u = (s >> 11) as f64 / (1u64 << 53) as f64;
                    let (a, b) = self.bounds[i];
                    self.params[i] = a + u * (b - a);
                }
                moved = true;
            }
        });
        if matches!(self.source, Source::Opt(_)) {
            ui.add_space(theme::SP_XS);
            ui.horizontal_wrapped(|ui| {
                if ui
                    .add(icons::button(icons::ui::CHECK, "Apply cursor to model"))
                    .on_hover_text("Queue the current slider parameters to be applied to the model")
                    .clicked()
                {
                    if let Ok(mut slot) = PENDING_ACTION.lock() {
                        *slot = Some(ExplorerAction::ApplyCursorToModel {
                            var_names: self.names.clone(),
                            params: self.params.clone(),
                        });
                    }
                    self.notice = Some("Queued cursor design for model apply".into());
                }
                if ui
                    .add(icons::button(icons::ui::PLUS, "Add as case"))
                    .on_hover_text("Queue the current slider point as a new simulation case")
                    .clicked()
                {
                    if let Ok(mut slot) = PENDING_ACTION.lock() {
                        *slot = Some(ExplorerAction::AddCursorAsCase {
                            var_names: self.names.clone(),
                            params: self.params.clone(),
                        });
                    }
                    self.notice = Some("Queued cursor design as new case".into());
                }
                if ui
                    .add(icons::button(icons::ui::COPY, "Copy parameters"))
                    .on_hover_text("Copy cursor parameter values to the clipboard")
                    .clicked()
                {
                    let txt = self
                        .names
                        .iter()
                        .zip(&self.params)
                        .enumerate()
                        .map(|(i, (n, &v))| {
                            let u = self.units.get(i).map(|s| s.as_str()).unwrap_or("");
                            if u.is_empty() { format!("{n} = {}", fmt2(v)) } else { format!("{n} = {} {u}", fmt2(v)) }
                        })
                        .collect::<Vec<_>>()
                        .join(", ");
                    ui.ctx().copy_text(txt);
                    self.notice = Some("Copied cursor parameters to clipboard".into());
                }
            });
        }

        // Live multi-KPI prediction readout in Optimization mode
        if let Source::Opt(os) = &self.source {
            ui.separator();
            ui.label(theme::semibold("Predicted KPIs at cursor").size(12.5).color(theme::ink_primary(dark)));
            egui::Frame::NONE
                .fill(theme::panel_alt_fill(dark))
                .stroke(Stroke::new(1.0, theme::border_default(dark)))
                .corner_radius(CornerRadius::same(theme::r_md()))
                .inner_margin(Margin::symmetric(8, 6))
                .show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    for (k, name) in os.opt.obj_names.iter().enumerate() {
                        let u = os.opt.obj_units.get(k).map(|s| s.as_str()).unwrap_or("");
                        if let Some((mu, sd)) = os.obj_preds.get(k).copied().flatten() {
                            let val = format!("{} ± {}", fmt_unit(mu, u), fmt2(2.0 * sd));
                            let rt = if k == os.obj_idx {
                                RichText::new(format!("{name}: {val}")).small().strong().color(theme::ink_primary(dark))
                            } else {
                                RichText::new(format!("{name}: {val}")).small().color(theme::ink_primary(dark))
                            };
                            ui.label(rt).on_hover_text("GP predicted mean ± 2σ (95% confidence interval)");
                        } else {
                            ui.label(RichText::new(format!("{name}: —")).small().color(theme::ink_muted(dark)));
                        }
                    }
                    if let Some((ci, dist)) = os.nearest
                        && let Some(c) = os.opt.candidates.get(ci)
                    {
                        ui.separator();
                        let feas_txt = if c.feasible { "feasible" } else { "infeasible" };
                        let feas_col = if c.feasible { theme::success(dark) } else { theme::warn(dark) };
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new(format!("Nearest simulated: #{}", c.id)).small().strong());
                            ui.label(RichText::new(format!("({feas_txt}, d={:.2})", dist)).small().color(feas_col));
                        });
                        if let Some(&ov) = c.objectives.get(os.obj_idx) {
                            let u = os.opt.obj_units.get(os.obj_idx).map(|s| s.as_str()).unwrap_or("");
                            ui.label(
                                RichText::new(format!("  {} = {}", self.label, fmt_unit(ov, u)))
                                    .small()
                                    .color(theme::ink_muted(dark)),
                            );
                        }
                    }
                });
        }

        ui.separator();
        ui.label(theme::semibold("Display").size(12.5).color(theme::ink_primary(dark)));
        let has_std = self.std.is_some();
        let (lbl_faded, lbl_std) = if self.is_inverse_bc {
            ("Field, faded by |Δ vs. baseline|", "Deviation |Live - Baseline|")
        } else {
            ("Field, faded by uncertainty", "Uncertainty (std. dev.)")
        };
        egui::ComboBox::from_id_salt("rom_shown")
            .selected_text(match self.shown {
                Shown::FieldFaded => lbl_faded,
                Shown::Field => "Field",
                Shown::StdDev => lbl_std,
            })
            .show_ui(ui, |ui| {
                changed |= ui.selectable_value(&mut self.shown, Shown::Field, "Field").changed();
                ui.add_enabled_ui(has_std, |ui| {
                    changed |= ui.selectable_value(&mut self.shown, Shown::FieldFaded, lbl_faded).changed();
                    changed |= ui.selectable_value(&mut self.shown, Shown::StdDev, lbl_std).changed();
                });
            });
        if !has_std && !matches!(self.source, Source::None) {
            ui.label(RichText::new("This surrogate gives no uncertainty.").weak().small());
        }
        egui::ComboBox::from_id_salt("rom_range")
            .selected_text(match self.range_mode {
                RangeMode::Running => "Range: grows with use",
                RangeMode::PerFrame => "Range: every prediction",
                RangeMode::Fixed => "Range: fixed",
            })
            .show_ui(ui, |ui| {
                changed |= ui.selectable_value(&mut self.range_mode, RangeMode::Running, "Grows with use").changed();
                changed |= ui.selectable_value(&mut self.range_mode, RangeMode::PerFrame, "Every prediction").changed();
                if ui.selectable_value(&mut self.range_mode, RangeMode::Fixed, "Fixed").changed() {
                    self.fixed_range =
                        if self.run_range.0.is_finite() { self.run_range } else { (self.stats.0, self.stats.1) };
                    changed = true;
                }
            });
        match self.range_mode {
            RangeMode::Running => {
                if ui.small_button("Reset range").clicked() {
                    self.reset_range();
                }
            }
            RangeMode::Fixed => {
                let step = 0.01 * (self.fixed_range.1 - self.fixed_range.0).abs().max(1e-9);
                changed |= numfield::bounded_range_pair(
                    ui,
                    &mut self.fixed_range.0,
                    &mut self.fixed_range.1,
                    f64::NEG_INFINITY,
                    f64::INFINITY,
                    step,
                );
            }
            RangeMode::PerFrame => {}
        }
        let cur = self.cmap_ix;
        egui::ComboBox::from_id_salt("rom_cmap")
            .selected_text(if cur == 0 { "Colormap: default" } else { wbm::render::Colormap::ALL[cur - 1].name() })
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut self.cmap_ix, 0, "Default");
                for (k, c) in wbm::render::Colormap::ALL.iter().enumerate() {
                    ui.selectable_value(&mut self.cmap_ix, k + 1, c.name());
                }
            });
        if self.cmap_ix != cur {
            self.view.cmap = if self.cmap_ix == 0 { None } else { Some(wbm::render::Colormap::ALL[self.cmap_ix - 1]) };
            changed = true;
        }
        ui.checkbox(&mut self.view.ortho, "Orthographic");
        if ui.button("Fit").clicked() {
            self.view.fitted = false;
        }
        ui.separator();
        if !matches!(self.source, Source::None) && self.error.is_none() {
            let u = if self.unit.is_empty() { String::new() } else { format!(" {}", self.unit) };
            ui.label(
                RichText::new(format!(
                    "{}: min {}, max {}, mean {}{u}",
                    self.label,
                    fmt2(self.stats.0),
                    fmt2(self.stats.1),
                    fmt2(self.stats.2)
                ))
                .small(),
            );
            if let Some(s) = &self.std {
                let m = s.iter().copied().filter(|v| v.is_finite()).fold(0.0f64, f64::max);
                let std_lbl = if self.is_inverse_bc { "Max |Δ vs. baseline|" } else { "Max std. dev." };
                ui.label(RichText::new(format!("{std_lbl} {}{u}", fmt2(m))).small());
            }
            let txt = format!(
                "Prediction {} ms ({} Hz possible)",
                fmt2(self.predict_ms),
                fmt2(1e3 / self.predict_ms.max(1e-3))
            );
            if self.predict_ms > 16.7 {
                ui.label(RichText::new(txt).small().color(theme::warn(dark)));
            } else {
                ui.label(RichText::new(txt).small().weak());
            }
        }
        if let Some(note) = &self.notice {
            ui.add_space(theme::SP_XS);
            viewkit::status_banner(ui, viewkit::Severity::Info, note);
        }
        if let Some(e) = &self.error {
            ui.add_space(theme::SP_XS);
            viewkit::status_banner(ui, viewkit::Severity::Error, e);
        }
        if moved || changed {
            self.dirty = true;
        }
    }

    fn show_empty(&mut self, ui: &mut egui::Ui, active_opt: Option<&Arc<OptimizationResult>>) {
        let dark = ui.visuals().dark_mode;
        let (has_inverse, active_pg) = active_inverse_snapshot();
        egui::ScrollArea::vertical().id_salt("rom_explorer_empty_scroll").show(ui, |ui| {
            viewkit::page_header(
                ui,
                "Response surface and ROM",
                "Move parameter or boundary-condition sliders to see the predicted 3D field and deviation / uncertainty live.",
            );
            ui.add_space(theme::SP_MD);
            let usable = active_opt.filter(|o| opt_usable(o));
            let hint = if has_inverse && active_pg.is_some() {
                "Load the active model's reconstructed inverse field & interactive BC sliders, open the PINO & BC Lab, or load a .omprom file."
            } else if usable.is_some() {
                "Load the optimization run of this model, open the PINO & BC Lab, or open a field ROM file."
            } else {
                "Open a field ROM file, launch PINO & BC Lab to vary PDE boundary conditions, or run an inverse/optimization study."
            };
            ui.label(RichText::new(hint).color(theme::ink_secondary(dark)));
            ui.add_space(theme::SP_SM);
            ui.horizontal_wrapped(|ui| {
                let bg = theme::solid_accent_bg(dark);
                let ink = theme::on_solid(bg);
                let primary = |text: &str| {
                    egui::Button::new(theme::semibold(text).color(ink)).fill(bg).corner_radius(theme::r_sm())
                };
                if has_inverse
                    && let Some(pg) = active_pg.as_ref()
                    && ui.add(primary("Load reconstructed field & BCs")).clicked()
                {
                    let from_inv = pg.from_inverse;
                    self.load_field(Box::new(InteractiveBcSurrogate::new(pg.clone())), false, true, from_inv);
                    return;
                }
                if let Some(opt) = usable
                    && ui.add(primary("Load optimization run")).clicked()
                {
                    self.load_opt(opt.clone());
                }
                let open = if usable.is_some() || (has_inverse && active_pg.is_some()) {
                    ui.button("Open ROM file…")
                } else {
                    ui.add(primary("Open ROM file…"))
                };
                if open.on_hover_text("Load a parametric field ROM or PINO model (.omprom)").clicked()
                    && let Some(path) =
                        rfd::FileDialog::new().add_filter("Reduced-order model", &["omprom"]).pick_file()
                {
                    match load_rom_file(&path) {
                        Ok(rom) => submit(rom),
                        Err(e) => self.error = Some(format!("{}: {e}", path.display())),
                    }
                }
                if ui
                    .add(icons::button(icons::views::WAVE, "PINO & BC Lab →"))
                    .on_hover_text("Play with boundary/initial conditions and train a PINO neural operator")
                    .clicked()
                {
                    push_nav(RomNavAction::OpenPinoBcLab);
                }
                if has_inverse && ui.add(icons::button(icons::views::FIELD, "← Inverse field")).clicked() {
                    push_nav(RomNavAction::GoToInverseField);
                }
                if ui
                    .button("Load demo")
                    .on_hover_text("A synthetic heated block: 3D temperature field over three design parameters")
                    .clicked()
                {
                    self.load_field(Box::new(DemoBlock::new()), true, false, false);
                }
            });
            if let Some(e) = &self.error {
                ui.add_space(theme::SP_SM);
                viewkit::status_banner(ui, viewkit::Severity::Error, e);
            }
        });
    }

    fn ui(&mut self, ui: &mut egui::Ui, active_opt: Option<Arc<OptimizationResult>>, embedded: bool) {
        if let Some((m, is_inv_bc, from_inv)) = PENDING.lock().ok().and_then(|mut p| p.take()) {
            self.load_field(m, false, is_inv_bc, from_inv);
        }
        if let Some(opt) = PENDING_OPT.lock().ok().and_then(|mut p| p.take()) {
            self.seen_active = active_opt.as_deref().map(opt_sig);
            self.load_opt(opt);
        }
        // the model's optimization run: loaded when the explorer is empty, and again whenever a new
        // run of the model finishes (a user-loaded field surrogate stays; the built-in demo yields
        // to a freshly completed optimization run)
        let sig = active_opt.as_deref().map(opt_sig);
        let fresh = sig != self.seen_active;
        if let Some(opt) = active_opt.as_ref()
            && opt_usable(opt)
            && (matches!(self.source, Source::None)
                || (fresh && (matches!(self.source, Source::Opt(_)) || self.is_demo)))
        {
            self.load_opt(opt.clone());
        }
        self.seen_active = sig;

        if matches!(self.source, Source::None) {
            self.show_empty(ui, active_opt.as_ref());
            return;
        }
        let dark = ui.visuals().dark_mode;
        if self.last_dark != Some(dark) {
            self.dirty = true;
        }
        if self.dirty {
            self.update(dark);
        }
        let panel_id = if embedded { "rom_explorer_controls_inline" } else { "rom_explorer_controls" };
        let scroll_id = if embedded { "rom_explorer_controls_scroll_inline" } else { "rom_explorer_controls_scroll" };
        egui::Panel::left(panel_id)
            .default_size(290.0)
            .min_size(220.0)
            .max_size(460.0)
            .resizable(true)
            .frame(
                egui::Frame::new()
                    .fill(theme::panel_fill(dark))
                    .stroke(Stroke::new(1.0, theme::border_default(dark)))
                    .corner_radius(if embedded { CornerRadius::same(theme::r_md()) } else { CornerRadius::ZERO })
                    .inner_margin(Margin::same(theme::pad().round() as i8)),
            )
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .id_salt(scroll_id)
                    .auto_shrink([false, false])
                    .show(ui, |ui| self.controls(ui, active_opt.as_ref(), embedded));
            });
        // Recompute immediately when controls() moved a slider, changed axes/objective, or switched
        // source so the 3D surface updates on this same frame with no blank frame or 1-frame lag.
        if self.dirty {
            self.update(dark);
            ui.ctx().request_repaint();
        }
        egui::CentralPanel::default().frame(egui::Frame::NONE).show(ui, |ui| {
            let mut o = DrawOpts::default();
            if !self.colors.is_empty() && !self.verts.is_empty() && !self.tris.is_empty() {
                o.surfaces = vec![(self.verts.clone(), self.tris.clone(), self.colors.clone(), true)];
            }
            if let Source::Opt(os) = &self.source {
                o.lines3d = os.lines3d.clone();
                o.points = os.points3d.clone();
                o.overlay = os.overlay.clone();
            }
            o.bounds = Some(self.scene_box);
            let unit = if self.unit.is_empty() { String::new() } else { format!(" [{}]", self.unit) };
            let lab = if self.shown == Shown::StdDev && self.std.is_some() {
                if self.is_inverse_bc {
                    format!("|Δ {}|{unit}", self.label)
                } else {
                    format!("std. dev. of {}{unit}", self.label)
                }
            } else {
                format!("{}{unit}", self.label)
            };
            o.legend = Some((lab, self.legend.0, self.legend.1));
            let ev = self.view.show(ui, &[], &self.snap, &o);
            if ev.hovered
                && let Some(ptr) = ui.input(|i| i.pointer.hover_pos())
                && let Some(vrect) = self.view.last_rect()
                && vrect.contains(ptr)
                && let Some((ti, hit, bary, _)) = self.view.pick_surface_mesh(ptr, &self.verts, &self.tris)
            {
                let mut tip_lines: Vec<String> = Vec::new();
                match &self.source {
                    Source::Opt(os) => {
                        let d = os.opt.var_names.len();
                        let tx = hit[0].clamp(0.0, 1.0);
                        let ty = hit[1].clamp(0.0, 1.0);
                        let x_name = os.opt.var_names.get(os.x_var).map(String::as_str).unwrap_or("x");
                        let x_unit = os.opt.var_units.get(os.x_var).map(String::as_str).unwrap_or("");
                        let x_val = os.lo[os.x_var] + tx * (os.hi[os.x_var] - os.lo[os.x_var]);
                        tip_lines.push(format!("{x_name} = {}", viewkit::fmt_unit(x_val, x_unit)));
                        if d >= 2 {
                            let y_name = os.opt.var_names.get(os.y_var).map(String::as_str).unwrap_or("y");
                            let y_unit = os.opt.var_units.get(os.y_var).map(String::as_str).unwrap_or("");
                            let y_val = os.lo[os.y_var] + ty * (os.hi[os.y_var] - os.lo[os.y_var]);
                            tip_lines.push(format!("{y_name} = {}", viewkit::fmt_unit(y_val, y_unit)));
                        }
                        let mut q: Vec<f64> = (0..d)
                            .map(|k| {
                                let span = (os.hi[k] - os.lo[k]).max(1e-30);
                                ((self.params.get(k).copied().unwrap_or(os.lo[k]) - os.lo[k]) / span).clamp(0.0, 1.0)
                            })
                            .collect();
                        if os.x_var < d {
                            q[os.x_var] = tx;
                        }
                        if d >= 2 && os.y_var < d {
                            q[os.y_var] = ty;
                        }
                        if let Some(Ok(gp)) = os.gps.get(os.obj_idx).and_then(|g| g.as_ref()) {
                            let (mu, sd) = gp.predict(&q);
                            let obj_name = os.opt.obj_names.get(os.obj_idx).map(String::as_str).unwrap_or("Objective");
                            let obj_unit = os.opt.obj_units.get(os.obj_idx).map(String::as_str).unwrap_or("");
                            tip_lines.push(format!(
                                "{obj_name} (height): {} ± {}",
                                viewkit::fmt_unit(mu, obj_unit),
                                viewkit::fmt2(sd)
                            ));
                        }
                        // Additional predicted objectives at the hovered point (up to 3)
                        let mut extra = 0usize;
                        for (oi, gp_res) in os.gps.iter().enumerate() {
                            if oi == os.obj_idx || extra >= 3 {
                                continue;
                            }
                            if let Some(Ok(gp)) = gp_res {
                                let (mu, sd) = gp.predict(&q);
                                let on = os.opt.obj_names.get(oi).map(String::as_str).unwrap_or("Obj");
                                let ou = os.opt.obj_units.get(oi).map(String::as_str).unwrap_or("");
                                tip_lines.push(format!("{on}: {} ± {}", viewkit::fmt_unit(mu, ou), viewkit::fmt2(sd)));
                                extra += 1;
                            }
                        }
                        // Nearest evaluated candidate if hovering close to one on the surface
                        let mut near_cand: Option<(usize, f64)> = None;
                        for (ci, c) in os.opt.candidates.iter().enumerate() {
                            if !matches!(c.status, omp::opt::EvalStatus::Ok) {
                                continue;
                            }
                            let Some(&cx_v) = c.params.get(os.x_var) else { continue };
                            let ctx = (cx_v - os.lo[os.x_var]) / (os.hi[os.x_var] - os.lo[os.x_var]).max(1e-30);
                            let dist = if d >= 2 {
                                let Some(&cy_v) = c.params.get(os.y_var) else { continue };
                                let cty = (cy_v - os.lo[os.y_var]) / (os.hi[os.y_var] - os.lo[os.y_var]).max(1e-30);
                                (ctx - tx).hypot(cty - ty)
                            } else {
                                (ctx - tx).abs()
                            };
                            if dist <= 0.045 && near_cand.is_none_or(|(_, bd)| dist < bd) {
                                near_cand = Some((ci, dist));
                            }
                        }
                        if let Some((ci, _)) = near_cand
                            && let Some(c) = os.opt.candidates.get(ci)
                        {
                            let feas = if c.feasible { "feasible" } else { "infeasible" };
                            if let Some(&ov) = c.objectives.get(os.obj_idx) {
                                let obj_unit = os.opt.obj_units.get(os.obj_idx).map(String::as_str).unwrap_or("");
                                tip_lines.push(format!(
                                    "Candidate #{} ({feas}): {}",
                                    ci + 1,
                                    viewkit::fmt_unit(ov, obj_unit)
                                ));
                            } else {
                                tip_lines.push(format!("Candidate #{} ({feas})", ci + 1));
                            }
                        }
                    }
                    Source::None => {}
                    _ => {
                        tip_lines.push(format!(
                            "x = {} m, y = {} m, z = {} m",
                            viewkit::fmt2(hit[0]),
                            viewkit::fmt2(hit[1]),
                            viewkit::fmt2(hit[2])
                        ));
                        let (val_opt, sd_opt) = if self.elem {
                            (
                                self.field.get(ti).copied(),
                                self.std.as_deref().and_then(|arr| arr.get(ti).copied()),
                            )
                        } else {
                            let [i0, i1, i2] = self.tris[ti];
                            let interp = |arr: &[f64]| -> Option<f64> {
                                let (&a, &b, &c) =
                                    (arr.get(i0 as usize)?, arr.get(i1 as usize)?, arr.get(i2 as usize)?);
                                Some(bary[0] * a + bary[1] * b + bary[2] * c)
                            };
                            (interp(&self.field), self.std.as_deref().and_then(interp))
                        };
                        if let Some(val) = val_opt {
                            if let Some(sd) = sd_opt {
                                tip_lines.push(format!(
                                    "{}: {} ± {}",
                                    self.label,
                                    viewkit::fmt_unit(val, &self.unit),
                                    viewkit::fmt2(sd)
                                ));
                            } else {
                                tip_lines.push(format!("{}: {}", self.label, viewkit::fmt_unit(val, &self.unit)));
                            }
                        }
                    }
                }
                if !tip_lines.is_empty() {
                    let txt = tip_lines.join("\n");
                    viewkit::tip(&ui.painter_at(vrect.expand(200.0)), ui.ctx().content_rect(), ptr, &txt, dark);
                }
            }
        });
    }
}

thread_local! {
    /// Explorer state of every open model by model id (0: the home page).
    static STATE: RefCell<HashMap<u64, Explorer>> = RefCell::new(HashMap::new());
}

/// Renders the live surrogate / ROM explorer directly inside an existing workspace panel
/// (used by `Workspace::Optimize` -> `OptSubView::Surface`).
pub fn show_embedded_contents(ui: &mut egui::Ui) {
    let (doc, active_opt) = active_snapshot();
    let key = doc.map(|(id, _)| id).unwrap_or(0);
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        let ex = s.entry(key).or_insert_with(Explorer::new);
        ex.ui(ui, active_opt, true);
    });
}

/// Whether the explorer of the model `doc_id` holds a field ROM that [`export_rom_ui`] can save.
pub fn has_exportable_rom(doc_id: u64) -> bool {
    STATE.with(|s| {
        s.try_borrow().is_ok_and(|s| {
            s.get(&doc_id).is_some_and(|ex| matches!(ex.source, Source::Field(_)) && !ex.is_demo && !ex.is_inverse_bc)
        })
    })
}

/// The ROM part of the Export sheet: writes the field ROM loaded in the active model's explorer.
pub fn export_rom_ui(ui: &mut egui::Ui) {
    let (doc, _) = active_snapshot();
    let key = doc.map(|(id, _)| id).unwrap_or(0);
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        let ex = s.entry(key).or_insert_with(Explorer::new);
        let Source::Field(m) = &ex.source else {
            ui.label("Open or train a field ROM in the response surface explorer to export it.");
            return;
        };
        if ex.is_demo {
            ui.label("The built-in demo surrogate cannot be saved.");
            return;
        }
        ui.label(&ex.label);
        if ui
            .button("Save ROM…")
            .on_hover_text("Write this field ROM as a .omprom file (reload with 'Open ROM file…')")
            .clicked()
        {
            let name = format!("{}.omprom", ex.label.replace(['/', '\\', ' '], "_"));
            let Some(path) = viewkit::save_dialog("Reduced-order model", &["omprom"], name) else { return };
            let path = if path.extension().is_none() { path.with_extension("omprom") } else { path };
            match m.save_rom(&path) {
                Some(Ok(())) => {
                    ex.error = None;
                    ex.notice = Some(format!("Saved ROM to {}", path.display()));
                }
                Some(Err(e)) => ex.error = Some(format!("Save ROM: {e}")),
                None => ex.error = Some("This surrogate cannot be saved as a ROM file".into()),
            }
        }
        if let Some(e) = &ex.error {
            viewkit::status_banner(ui, viewkit::Severity::Error, e);
        } else if let Some(n) = &ex.notice {
            viewkit::status_banner(ui, viewkit::Severity::Success, n);
        }
    });
}

/// Draws the explorer window of the active model when it is open ([`set_open`]).
pub fn show(ctx: &egui::Context) {
    let mut open = is_open(ctx);
    if !open {
        return;
    }
    let (doc, active_opt) = active_snapshot();
    let (key, title) = match doc {
        Some((id, name)) => {
            (id, format!("Design-space explorer — {}", if name.trim().is_empty() { "Untitled" } else { name.trim() }))
        }
        None => (0, "Design-space explorer".to_string()),
    };
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        let ex = s.entry(key).or_insert_with(Explorer::new);
        detach::native_window(ctx, "rom_explorer", &title, [1120.0, 720.0], &mut open, |ui| {
            ex.ui(ui, active_opt.clone(), false)
        });
    });
    if !open {
        set_open(ctx, false);
    }
}

/// Synthetic surrogate for trying the explorer: surface of a block heated by a source on its top face.
/// Parameters: source power, conductivity and film coefficient; the uncertainty grows near the edges of the
/// parameter ranges, as a Gaussian process fed with data from the middle of the space would.
struct DemoBlock {
    names: Vec<String>,
    mesh: SurfaceMesh,
}

impl DemoBlock {
    fn new() -> Self {
        let (lx, ly, lz) = (0.12, 0.06, 0.03);
        let (nx, ny, nz) = (36usize, 18, 9);
        let mut nodes = vec![];
        let mut tris = vec![];
        // face grid: origin, two edge vectors, resolution
        let faces: [([f64; 3], [f64; 3], [f64; 3], usize, usize); 6] = [
            ([0.0, 0.0, lz], [lx, 0.0, 0.0], [0.0, ly, 0.0], nx, ny),
            ([0.0, 0.0, 0.0], [0.0, ly, 0.0], [lx, 0.0, 0.0], ny, nx),
            ([0.0, 0.0, 0.0], [lx, 0.0, 0.0], [0.0, 0.0, lz], nx, nz),
            ([0.0, ly, 0.0], [0.0, 0.0, lz], [lx, 0.0, 0.0], nz, nx),
            ([0.0, 0.0, 0.0], [0.0, 0.0, lz], [0.0, ly, 0.0], nz, ny),
            ([lx, 0.0, 0.0], [0.0, ly, 0.0], [0.0, 0.0, lz], ny, nz),
        ];
        for (o, u, v, n, m) in faces {
            let base = nodes.len() as u32;
            for j in 0..=m {
                for i in 0..=n {
                    let (a, b) = (i as f64 / n as f64, j as f64 / m as f64);
                    nodes.push([0, 1, 2].map(|k| o[k] + a * u[k] + b * v[k]));
                }
            }
            for j in 0..m {
                for i in 0..n {
                    let p = base + (j * (n + 1) + i) as u32;
                    let q = p + (n + 1) as u32;
                    tris.push([p, p + 1, q + 1]);
                    tris.push([p, q + 1, q]);
                }
            }
        }
        DemoBlock {
            names: vec![
                "source power [W]".into(),
                "conductivity [W/(m K)]".into(),
                "film coefficient [W/(m^2 K)]".into(),
            ],
            mesh: SurfaceMesh { nodes, tris },
        }
    }
}

impl FieldSurrogate for DemoBlock {
    fn param_names(&self) -> &[String] {
        &self.names
    }
    fn bounds(&self) -> Vec<(f64, f64)> {
        vec![(5.0, 120.0), (15.0, 400.0), (5.0, 500.0)]
    }
    fn predict(&self, p: &[f64]) -> (Vec<f64>, Option<Vec<f64>>) {
        let (power, k, h) = (p[0], p[1], p[2]);
        let b = self.bounds();
        // distance of the parameters from the middle of the (log) ranges: 0 centre, 1 edge
        let edge = (0..3)
            .map(|i| {
                let (a, c) = b[i];
                let t = if i == 0 { (p[i] - a) / (c - a) } else { (p[i] / a).ln() / (c / a).ln() };
                (2.0 * t - 1.0).abs()
            })
            .fold(0.0f64, f64::max);
        let area = 0.12 * 0.06 * 2.0 + 0.12 * 0.03 * 2.0 + 0.06 * 0.03 * 2.0;
        let t_mean = 20.0 + power / (h * area);
        let w = 0.02 + 0.03 * (k / 400.0).sqrt();
        let (cx, cy) = (0.06, 0.03);
        let mut f = Vec::with_capacity(self.mesh.nodes.len());
        let mut s = Vec::with_capacity(self.mesh.nodes.len());
        for n in &self.mesh.nodes {
            let r2 = ((n[0] - cx).powi(2) + (n[1] - cy).powi(2)) / (w * w);
            let hot = power / (k * 0.03) * 0.05 * (-r2).exp() * (n[2] / 0.03 + 0.2);
            let t = t_mean + hot;
            f.push(t);
            s.push((0.01 + 0.05 * edge * edge) * (t - 20.0));
        }
        (f, Some(s))
    }
    fn mesh(&self) -> SurfaceMesh {
        self.mesh.clone()
    }
    fn field_label(&self) -> String {
        "Temperature".into()
    }
    fn field_unit(&self) -> String {
        "\u{B0}C".into()
    }
    fn defaults(&self) -> Option<Vec<f64>> {
        Some(vec![60.0, 120.0, 50.0])
    }
}
