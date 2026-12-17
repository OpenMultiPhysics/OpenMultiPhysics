//! Complex fields on the geometry of the Results 3D scene: cut planes and boundary surfaces
//! colored by real / imaginary part, magnitude, level or phase, with selectable colormap,
//! automatic or manual range and time-harmonic animation of Re(p e^{jωt}).
//! Generic: any `FieldResult` (vertices, triangles, per-vertex complex values per frequency)
//! is shown the same way. The charts of the same data are in `fields.rs`.
//!
//! Fields computed in this session keep their solutions, so the slices can be edited: any
//! number of square or circular slices normal to x, y or z, at any position. They are
//! evaluated in a background thread (per frequency, cached). Fields opened from a file show the
//! cut planes stored with them.
//!
//! Use: [`has_data`] decides whether a case has fields; [`Fields3d::frame`] gives what the scene
//! draws, [`Fields3d::readout`] the text under the pointer, and [`Fields3d::card_ui`] the
//! controls in the left panel of the scene.

use super::fields::{self, Quantity};
use super::icons::{self, ui, views};
use super::theme;
use super::viewkit::{self, FieldVis, UnitSel, fmt2};
use eframe::egui::{self, Color32, RichText};
use omp::colormap::Colormap;
use omp::run::CaseResult;
use omp::wbm_link::FieldResult;
use std::collections::HashMap;
use std::sync::Arc;

/// Key of the left-panel card; the scene opens it when asked for "fields".
pub const FOCUS_KEY: &str = "fields";

const AXES: [&str; 3] = ["x", "y", "z"];

/// Whether the case has fields with at least one frequency to draw.
pub fn has_data(r: &CaseResult) -> bool {
    r.fields.iter().any(|f| !f.freqs.is_empty() && !f.verts.is_empty())
}

/// A plane section of a 3D field.
#[derive(Clone, Debug, PartialEq)]
pub struct Slice {
    pub on: bool,
    /// normal axis: 0 x, 1 y, 2 z
    pub axis: usize,
    /// center [m]; the coordinate along `axis` is the slice position
    pub center: [f64; 3],
    pub circle: bool,
    /// side length (square) or diameter (circle) relative to the largest in-plane extent of the
    /// model's view box
    pub size: f64,
}

/// Triangulated slices.
struct SliceGeo {
    verts: Vec<[f64; 3]>,
    tris: Vec<[u32; 3]>,
    lines: Vec<([f64; 3], [f64; 3])>,
}

fn slice_geometry(slices: &[Slice], ext: [f64; 3], n: usize) -> SliceGeo {
    let mut g = SliceGeo { verts: vec![], tris: vec![], lines: vec![] };
    let n = n.clamp(4, 300);
    for s in slices.iter().filter(|s| s.on) {
        let ax = s.axis.min(2);
        let (a, b) = ((ax + 1) % 3, (ax + 2) % 3);
        let h = 0.5 * s.size * ext[a].max(ext[b]).max(1e-9);
        let c = s.center;
        let base = g.verts.len() as u32;
        let at = |u: f64, v: f64| {
            let mut p = c;
            p[a] = c[a] + u;
            p[b] = c[b] + v;
            p
        };
        if !s.circle {
            // a tiny irrational offset keeps grid points off wave-function centers (r = 0)
            for j in 0..=n {
                for i in 0..=n {
                    let u = -h + 2.0 * h * (i as f64 + 0.000_731) / (n as f64 + 0.001_462);
                    let v = -h + 2.0 * h * (j as f64 + 0.000_587) / (n as f64 + 0.001_174);
                    g.verts.push(at(u, v));
                }
            }
            let w = n as u32 + 1;
            for j in 0..n as u32 {
                for i in 0..n as u32 {
                    let k = base + j * w + i;
                    g.tris.push([k, k + 1, k + w + 1]);
                    g.tris.push([k, k + w + 1, k + w]);
                }
            }
            let cs = [at(-h, -h), at(h, -h), at(h, h), at(-h, h)];
            for i in 0..4 {
                g.lines.push((cs[i], cs[(i + 1) % 4]));
            }
        } else {
            let nr = (n / 2).max(2);
            let ns = (2 * n).max(12);
            g.verts.push(at(h * 7.31e-5, h * 5.87e-5));
            for j in 1..=nr {
                let r = h * (j as f64 - 0.000_413) / nr as f64;
                for i in 0..ns {
                    let th = std::f64::consts::TAU * (i as f64 + 0.000_731) / ns as f64;
                    g.verts.push(at(r * th.cos(), r * th.sin()));
                }
            }
            let ring = |j: usize, i: usize| base + 1 + ((j - 1) * ns + i % ns) as u32;
            for i in 0..ns {
                g.tris.push([base, ring(1, i), ring(1, i + 1)]);
            }
            for j in 1..nr {
                for i in 0..ns {
                    let (p00, p01, p10, p11) = (ring(j, i), ring(j, i + 1), ring(j + 1, i), ring(j + 1, i + 1));
                    g.tris.push([p00, p10, p11]);
                    g.tris.push([p00, p11, p01]);
                }
            }
            for i in 0..ns {
                let (t0, t1) =
                    (std::f64::consts::TAU * i as f64 / ns as f64, std::f64::consts::TAU * (i + 1) as f64 / ns as f64);
                g.lines.push((at(h * t0.cos(), h * t0.sin()), at(h * t1.cos(), h * t1.sin())));
            }
        }
    }
    g
}

/// A slice evaluation running in the background.
struct Job {
    key: u64,
    freq: usize,
    geo: Arc<SliceGeo>,
    rx: std::sync::mpsc::Receiver<Vec<[f32; 2]>>,
}

/// Mesh of the shown field for one frequency and slice set: stored planes or live slices, and the
/// boundary surfaces. Rebuilt only when one of them changes.
struct Base {
    key: u64,
    verts: Vec<[f64; 3]>,
    vals: Vec<[f32; 2]>,
    plane_t: Vec<[u32; 3]>,
    surf_t: Vec<[u32; 3]>,
    used: Vec<bool>,
    slice_lines: Vec<([f64; 3], [f64; 3])>,
}

/// Values and colors of the shown mesh for one quantity, phase, colormap and range.
struct Paint {
    key: u64,
    sv: Vec<f64>,
    colors: Vec<Color32>,
    slice_colors: Vec<Color32>,
    /// label of the quantity, with its unit
    label: String,
    unit: String,
    /// factor of the magnitude read-out in the displayed unit
    unit_a: f64,
    freq_text: String,
}

/// What the scene draws for the fields.
#[derive(Default)]
pub struct FieldsFrame {
    /// colored surfaces: vertices, triangles, per-vertex colors, shaded
    pub surfaces: Vec<(Vec<[f64; 3]>, Vec<[u32; 3]>, Vec<Color32>, bool)>,
    pub lines: Vec<([f64; 3], [f64; 3], Color32)>,
    /// field probe points: position, color, radius px
    pub points: Vec<([f64; 3], Color32, f32)>,
    /// quantity label, minimum and maximum of the color range
    pub legend: Option<(String, f32, f32)>,
    pub bounds: Option<([f64; 3], [f64; 3])>,
    /// default colormap for the shown quantity (cyclic for phase, diverging for Re / Im,
    /// sequential otherwise); the colors of the frame use the colormap given to `frame`
    pub cmap: Option<Colormap>,
    /// lines for the scene overlay (frequency, phase, "evaluating slices")
    pub overlay: Option<String>,
}

/// The fields of a case in the 3D scene: controls and caches.
pub struct Fields3d {
    /// draw the fields in the scene
    pub on: bool,
    pub field: usize,
    pub freq: usize,
    pub quantity: Quantity,
    pub auto_range: bool,
    pub range: (f64, f64),
    pub animate: bool,
    /// hold static amplitude |p| (or RMS SPL) while animating phase
    pub hold_amp: bool,
    /// animation cycles per second
    pub anim_speed: f32,
    pub phase: f64,
    pub planes: bool,
    /// primary field (colored boundary surfaces) and slice opacity
    pub vis: FieldVis,
    pub outlines: bool,
    /// editable slices (fields with an evaluator)
    pub slices: Vec<Slice>,
    /// grid points per side of each slice
    pub slice_res: usize,
    /// field the slices were set up for, and its view box
    slices_for: String,
    bounds: ([f64; 3], [f64; 3]),
    geo: Option<(u64, Arc<SliceGeo>)>,
    /// evaluated slice values per frequency for the current slice geometry
    cache: HashMap<usize, Arc<Vec<[f32; 2]>>>,
    job: Option<Job>,
    /// last evaluated slices (shown while new ones are being evaluated)
    shown: Option<(Arc<SliceGeo>, Arc<Vec<[f32; 2]>>)>,
    base: Option<Base>,
    paint: Option<Paint>,
    /// automatic range over a cycle (key without the phase)
    amp_range: Option<(u64, (f64, f64))>,
    /// last read-out hit: base key, pointer position, (is slice, triangle, weights)
    #[allow(clippy::type_complexity)]
    hit: std::cell::RefCell<Option<(u64, [u64; 3], Option<(bool, usize, [f64; 3])>)>>,
}

impl Default for Fields3d {
    fn default() -> Self {
        Fields3d {
            on: true,
            field: 0,
            freq: 0,
            quantity: Quantity::Spl,
            auto_range: true,
            range: (0.0, 1.0),
            animate: false,
            hold_amp: false,
            anim_speed: 0.5,
            phase: 0.0,
            planes: true,
            vis: FieldVis::default(),
            outlines: true,
            slices: vec![],
            slice_res: 180,
            slices_for: String::new(),
            bounds: ([0.0; 3], [1.0; 3]),
            geo: None,
            cache: HashMap::new(),
            job: None,
            shown: None,
            base: None,
            paint: None,
            amp_range: None,
            hit: std::cell::RefCell::new(None),
        }
    }
}

fn hash_of(f: impl FnOnce(&mut std::collections::hash_map::DefaultHasher)) -> u64 {
    use std::hash::Hasher;
    let mut h = std::collections::hash_map::DefaultHasher::new();
    f(&mut h);
    h.finish()
}

impl Fields3d {
    /// A new state, boxed for the results view; `on` is off when another overlay already shows
    /// the same plane (a magnetic field result also carries its potential as a complex field).
    pub fn boxed(on: bool) -> Box<Self> {
        Box::new(Self { on, ..Default::default() })
    }

    /// Takes the field, frequency and quantity chosen in the Fields charts and switches the
    /// fields on.
    pub fn sync_from(&mut self, field: usize, freq: usize, quantity: Quantity) {
        self.field = field;
        self.freq = freq;
        self.quantity = quantity;
        self.on = true;
        self.paint = None;
    }

    fn default_slices(&self) -> Vec<Slice> {
        let (lo, hi) = self.bounds;
        let c = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0];
        (0..3).map(|axis| Slice { on: true, axis, center: c, circle: false, size: 1.0 }).collect()
    }

    /// Sets up the slices for the selected field (once per field).
    fn prepare(&mut self, case: usize, f: &FieldResult) {
        let id = format!("{case}/{}/{}/{}", f.comp, f.name, f.verts.len());
        if self.slices_for != id {
            self.slices_for = id;
            self.bounds = fields::field_bounds(f);
            self.slices = self.default_slices();
            self.geo = None;
            self.cache.clear();
            self.shown = None;
            self.job = None;
            self.base = None;
            self.paint = None;
        }
        if !fields::is_pressure(f) && self.quantity == Quantity::Spl {
            self.quantity = Quantity::Magnitude;
        }
    }

    fn is_3d(&self) -> bool {
        let (lo, hi) = self.bounds;
        (0..3).all(|k| hi[k] - lo[k] > 1e-12)
    }

    fn slice_key(&self, case: usize) -> u64 {
        hash_of(|h| {
            use std::hash::Hash;
            (case, self.field, self.slice_res, &self.slices_for).hash(h);
            for s in &self.slices {
                (s.on, s.axis, s.circle, s.size.to_bits(), s.center.map(f64::to_bits)).hash(h);
            }
        })
    }

    /// Polls the running slice evaluation and starts the one needed for the current frequency.
    /// Returns true while the slices of the current frequency are not ready.
    fn update_slices(&mut self, ctx: &egui::Context, case: usize, f: &FieldResult) -> bool {
        let key = self.slice_key(case);
        if self.geo.as_ref().map(|g| g.0) != Some(key) {
            let (lo, hi) = self.bounds;
            let ext = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
            self.geo = Some((key, Arc::new(slice_geometry(&self.slices, ext, self.slice_res))));
            self.cache.clear();
        }
        let geo = self.geo.as_ref().unwrap().1.clone();
        if let Some(j) = &self.job {
            match j.rx.try_recv() {
                Ok(v) => {
                    let v = Arc::new(v);
                    if j.key == key {
                        self.cache.insert(j.freq, v.clone());
                    }
                    // stale results still give feedback while a slider is dragged
                    if j.freq == self.freq || j.key == key {
                        self.shown = Some((j.geo.clone(), v));
                    }
                    self.job = None;
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => self.job = None,
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
            }
        }
        if let Some(v) = self.cache.get(&self.freq) {
            self.shown = Some((geo, v.clone()));
            return false;
        }
        if self.job.is_none() {
            let (tx, rx) = std::sync::mpsc::channel();
            let (ev, pts, k, ctx) = (f.eval.clone(), geo.verts.clone(), self.freq, ctx.clone());
            std::thread::spawn(move || {
                let v = ev.eval(k, &pts);
                let _ = tx.send(v);
                ctx.request_repaint();
            });
            self.job = Some(Job { key, freq: self.freq, geo, rx });
        }
        true
    }

    /// The fields of case `case` as drawn surfaces, outlines and probe points. Empty while the
    /// fields are off or the case has none. `advance` lets the harmonic animation run (off while
    /// frames are exported).
    pub fn frame(&mut self, ctx: &egui::Context, case: usize, r: &CaseResult,
        dark: bool,
        advance: bool,
        cmap: Colormap,
    ) -> FieldsFrame {
        let mut out = FieldsFrame::default();
        if !self.on || !has_data(r) {
            return out;
        }
        self.field = self.field.min(r.fields.len() - 1);
        let f = &r.fields[self.field];
        if f.freqs.is_empty() || f.verts.is_empty() {
            return out;
        }
        self.prepare(case, f);
        self.freq = self.freq.min(f.freqs.len() - 1);
        if self.animate && advance {
            let dt = ctx.input(|i| i.stable_dt).min(0.1) as f64;
            self.phase = (self.phase + dt * std::f64::consts::TAU * self.anim_speed as f64) % std::f64::consts::TAU;
        }
        if self.animate {
            ctx.request_repaint();
        }
        let us = UnitSel::get(ctx, &f.unit);
        let hz = UnitSel::get(ctx, "Hz");
        let is_3d = self.is_3d();
        let q = self.quantity;
        let anim_val = self.animate && !self.hold_amp;

        // live slices replace the stored cut planes once evaluated
        let live = f.eval.available() && is_3d && self.planes;
        let pending = live && self.update_slices(ctx, case, f);
        let live_shown = if live { self.shown.clone() } else { None };

        let base_key = hash_of(|h| {
            use std::hash::Hash;
            (
                &self.slices_for,
                self.freq,
                self.planes,
                self.vis.primary,
                live_shown.as_ref().map(|(g, v)| (Arc::as_ptr(g) as usize, Arc::as_ptr(v) as usize)),
            )
                .hash(h);
        });
        if self.base.as_ref().is_none_or(|b| b.key != base_key) {
            let mut verts: Vec<[f64; 3]> = f.verts.iter().map(|p| [p[0] as f64, p[1] as f64, p[2] as f64]).collect();
            let mut vals: Vec<[f32; 2]> = f.values.get(self.freq).cloned().unwrap_or_default();
            vals.resize(verts.len(), [f32::NAN; 2]);
            let (mut plane_t, mut surf_t) = (vec![], vec![]);
            for (t, k) in f.tris.iter().zip(&f.kinds) {
                if *k == 0 {
                    if self.planes && live_shown.is_none() {
                        plane_t.push(*t);
                    }
                } else if self.vis.primary {
                    surf_t.push(*t);
                }
            }
            let mut slice_lines = vec![];
            if let Some((g, v)) = &live_shown {
                let base = verts.len() as u32;
                verts.extend(g.verts.iter().copied());
                vals.extend(v.iter().copied());
                vals.resize(verts.len(), [f32::NAN; 2]);
                plane_t.extend(g.tris.iter().map(|t| t.map(|x| x + base)));
                slice_lines = g.lines.clone();
            }
            let mut used = vec![false; verts.len()];
            for t in plane_t.iter().chain(&surf_t) {
                for i in t {
                    if let Some(u) = used.get_mut(*i as usize) {
                        *u = true;
                    }
                }
            }
            self.base = Some(Base { key: base_key, verts, vals, plane_t, surf_t, used, slice_lines });
            self.paint = None;
        }

        let paint_key = hash_of(|h| {
            use std::hash::Hash;
            (
                base_key,
                q as u8,
                if self.animate || self.phase != 0.0 { self.phase.to_bits() } else { 0 },
                anim_val,
                cmap.name(),
                self.auto_range,
                if self.auto_range { (0, 0) } else { (self.range.0.to_bits(), self.range.1.to_bits()) },
                us.shown.as_str(),
                self.vis.slice_alpha.to_bits(),
            )
                .hash(h);
        });
        if self.paint.as_ref().is_none_or(|p| p.key != paint_key) {
            let base = self.base.as_ref().unwrap();
            let scale = if matches!(q, Quantity::Real | Quantity::Imag | Quantity::Magnitude) { us.a } else { 1.0 };
            let sv: Vec<f64> = base
                .vals
                .iter()
                .map(|v| if v[0].is_finite() { q.value(*v, self.phase, anim_val) * scale } else { f64::NAN })
                .collect();
            if self.auto_range {
                let mut v: Vec<f64> =
                    sv.iter().zip(&base.used).filter(|(x, u)| **u && x.is_finite()).map(|(x, _)| *x).collect();
                if anim_val {
                    // range fixed over the whole cycle, from the amplitudes (robust 1st–99th
                    // percentile); computed once per mesh and quantity, not per phase
                    let rkey = hash_of(|h| {
                        use std::hash::Hash;
                        (base_key, q as u8, us.shown.as_str()).hash(h);
                    });
                    if let Some((k, rg)) = self.amp_range
                        && k == rkey
                    {
                        self.range = rg;
                    } else {
                    let mut amp: Vec<f64> = base
                        .vals
                        .iter()
                        .zip(&base.used)
                        .filter(|(x, u)| **u && x[0].is_finite())
                        .map(|(x, _)| ((x[0] as f64).powi(2) + (x[1] as f64).powi(2)).sqrt())
                        .collect();
                    if !amp.is_empty() {
                        amp.sort_by(|a, b| a.partial_cmp(b).unwrap());
                        let a_hi = amp[(amp.len() * 99 / 100).min(amp.len() - 1)].max(1e-30);
                        let a_lo = amp[amp.len() / 100].max(a_hi * 1e-4);
                        let db = |p: f64| 20.0 * (p.max(1e-12) / 2e-5).log10();
                        self.range = match q {
                            Quantity::Real | Quantity::Imag => (-a_hi * scale, a_hi * scale),
                            Quantity::Magnitude => (0.0, a_hi * scale),
                            Quantity::Spl => (db(a_lo), db(a_hi)),
                            Quantity::Phase => (-std::f64::consts::PI, std::f64::consts::PI),
                        };
                        self.amp_range = Some((rkey, self.range));
                    }
                    }
                } else if !v.is_empty() {
                    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    // robust range (1st–99th percentile), symmetric for signed quantities
                    let (lo, hi) = (v[v.len() / 100], v[(v.len() * 99 / 100).min(v.len() - 1)]);
                    self.range = match q {
                        Quantity::Real | Quantity::Imag => {
                            let m = lo.abs().max(hi.abs()).max(1e-30);
                            (-m, m)
                        }
                        Quantity::Phase => (-std::f64::consts::PI, std::f64::consts::PI),
                        _ => (lo, if hi > lo { hi } else { lo + 1.0 }),
                    };
                }
            }
            let (lo, hi) = self.range;
            let cm = cmap;
            let colors: Vec<Color32> = sv
                .iter()
                .map(|x| {
                    if !x.is_finite() {
                        return Color32::TRANSPARENT;
                    }
                    let c = omp::colormap::eval_rgb(cm, (x - lo) / (hi - lo).max(1e-300));
                    Color32::from_rgb(c[0], c[1], c[2])
                })
                .collect();
            let slice_colors = colors.iter().map(|c| self.vis.slice_color(*c)).collect();
            let mut freq_text = format!("{} {}", fmt2(hz.v(f.freqs[self.freq])), hz.shown);
            if self.animate || self.phase != 0.0 {
                freq_text.push_str(&format!(" · ωt = {}", viewkit::fmt_deg(self.phase.to_degrees())));
            }
            self.paint = Some(Paint {
                key: paint_key,
                sv,
                colors,
                slice_colors,
                label: q.label(&us.shown, anim_val),
                unit: us.shown.clone(),
                unit_a: us.a,
                freq_text,
            });
        }

        let (base, paint) = (self.base.as_ref().unwrap(), self.paint.as_ref().unwrap());
        let (lo, hi) = self.range;
        out.surfaces = vec![
            (base.verts.clone(), base.plane_t.clone(), paint.slice_colors.clone(), false),
            (base.verts.clone(), base.surf_t.clone(), paint.colors.clone(), true),
        ];
        if self.outlines {
            let lc = if dark { Color32::from_white_alpha(170) } else { Color32::from_black_alpha(170) };
            let sc = if dark { Color32::from_white_alpha(60) } else { Color32::from_black_alpha(60) };
            out.lines = f.lines.iter().map(|l| (l[0].map(|x| x as f64), l[1].map(|x| x as f64), lc)).collect();
            out.lines.extend(base.slice_lines.iter().map(|(a, b)| (*a, *b, sc)));
        }
        let probe_col = theme::vp_select(dark);
        out.points = f.points.iter().map(|p| (p.map(|x| x as f64), probe_col, 4.0)).collect();
        out.legend = Some((paint.label.clone(), lo as f32, hi as f32));
        out.bounds = Some(self.bounds);
        out.cmap = Some(self.quantity.default_cmap());
        let mut overlay = format!("{} · {}", f.name, paint.freq_text);
        if pending {
            overlay.push_str("\nevaluating slices …");
        }
        out.overlay = Some(overlay);
        out
    }

    /// Read-out of the field at the world point `p` under the pointer (nearest drawn triangle
    /// within 1 % of the model size).
    pub fn readout(&self, p: [f64; 3]) -> Option<String> {
        if !self.on || !p.iter().all(|v| v.is_finite()) {
            return None;
        }
        let (base, paint) = (self.base.as_ref()?, self.paint.as_ref()?);
        let (lo, hi) = self.bounds;
        let diag = ((0..3).map(|k| (hi[k] - lo[k]).powi(2)).sum::<f64>()).sqrt().max(1e-9);
        let tol = 0.01 * diag;
        let pk = p.map(f64::to_bits);
        let cached = match &*self.hit.borrow() {
            Some((k, q, h)) if *k == base.key && *q == pk => Some(*h),
            _ => None,
        };
        let hit = cached.unwrap_or_else(|| {
            let h = nearest_hit(base, p, tol);
            *self.hit.borrow_mut() = Some((base.key, pk, h));
            h
        });
        let (is_slice, ti, w) = hit?;
        self.readout_text(base, paint, p, is_slice, ti, w)
    }

    fn readout_text(
        &self,
        base: &Base,
        paint: &Paint,
        p: [f64; 3],
        is_slice: bool,
        ti: usize,
        w: [f64; 3],
    ) -> Option<String> {
        let tri = if is_slice { base.plane_t[ti] } else { base.surf_t[ti] };
        let [i0, i1, i2] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        let (s0, s1, s2) = (*paint.sv.get(i0)?, *paint.sv.get(i1)?, *paint.sv.get(i2)?);
        let val = w[0] * s0 + w[1] * s1 + w[2] * s2;
        let kind = if is_slice { "cut slice" } else { "boundary surface" };
        let mut txt = format!(
            "x = {} m, y = {} m, z = {} m ({kind})\n{} = {}",
            fmt2(p[0]),
            fmt2(p[1]),
            fmt2(p[2]),
            paint.label,
            fmt2(val)
        );
        if let (Some(c0), Some(c1), Some(c2)) = (base.vals.get(i0), base.vals.get(i1), base.vals.get(i2)) {
            let re = w[0] * c0[0] as f64 + w[1] * c1[0] as f64 + w[2] * c2[0] as f64;
            let im = w[0] * c0[1] as f64 + w[1] * c1[1] as f64 + w[2] * c2[1] as f64;
            txt.push_str(&format!(
                "\n|value| = {} {} · phase = {:.1}°",
                fmt2(paint.unit_a * re.hypot(im)),
                paint.unit,
                im.atan2(re).to_degrees()
            ));
        }
        txt.push_str(&format!("\nf = {}", paint.freq_text));
        Some(txt)
    }

    /// The card of the scene's Filters section: field, frequency, quantity, range,
    /// harmonic animation, visibility and the slice editor. `focus` opens it (the Fields chart
    /// view asked for the scene).
    pub fn card_ui(&mut self, ui: &mut egui::Ui, r: &CaseResult, case: usize, focus: bool) {
        if !has_data(r) {
            return;
        }
        let salt = "r3d_card_fields";
        if focus {
            self.on = true;
            let open_id = ui.make_persistent_id(salt).with("open");
            ui.ctx().data_mut(|d| d.insert_temp(open_id, true));
        }
        let mut on = self.on;
        viewkit::filter_card(ui, salt, views::FIELD, "Fields", &mut on, self.on, |ui| self.card_body(ui, r, case));
        self.on = on;
    }

    fn card_body(&mut self, ui: &mut egui::Ui, r: &CaseResult, case: usize) {
        self.field = self.field.min(r.fields.len() - 1);
        if r.fields.len() > 1 {
            for (k, ff) in r.fields.iter().enumerate() {
                if ui.radio(self.field == k, format!("{}: {}", ff.comp, ff.name)).clicked() {
                    self.field = k;
                }
            }
            ui.separator();
        }
        let f = &r.fields[self.field];
        if f.freqs.is_empty() {
            ui.label(RichText::new("The selected field has no frequency points.").weak());
            return;
        }
        self.prepare(case, f);
        self.freq = self.freq.min(f.freqs.len() - 1);
        let us = UnitSel::get(ui.ctx(), &f.unit);
        let hz = UnitSel::get(ui.ctx(), "Hz");
        let is_pa = fields::is_pressure(f);

        // frequency
        ui.horizontal(|ui| {
            ui.label("Frequency");
            egui::ComboBox::from_id_salt("field3_freq")
                .width(104.0)
                .selected_text(format!("{} {}", fmt2(hz.v(f.freqs[self.freq])), hz.shown))
                .show_ui(ui, |ui| {
                    egui::ScrollArea::vertical().max_height(220.0).show(ui, |ui| {
                        for (k, fr) in f.freqs.iter().enumerate() {
                            ui.selectable_value(&mut self.freq, k, format!("{} {}", fmt2(hz.v(*fr)), hz.shown));
                        }
                    });
                });
        });
        if f.freqs.len() > 1 {
            let mut k = self.freq;
            viewkit::scrubber(ui, &mut k, f.freqs.len() - 1);
            self.freq = k;
        }

        // quantity
        egui::ComboBox::from_id_salt("field3_qty")
            .width(ui.available_width().max(120.0))
            .selected_text(self.quantity.name(&us.shown))
            .show_ui(ui, |ui| {
                for q in Quantity::ALL.into_iter().filter(|q| *q != Quantity::Spl || is_pa) {
                    ui.selectable_value(&mut self.quantity, q, q.name(&us.shown));
                }
            });

        // range (the colormap is the scene's)
        ui.checkbox(&mut self.auto_range, "Auto range").on_hover_text(
            "Robust range (1st–99th percentile) of the shown values; fixed over the cycle while animating",
        );
        if !self.auto_range {
            let span = (self.range.1 - self.range.0).abs().max(1e-6);
            super::numfield::bounded_range_pair(
                ui,
                &mut self.range.0,
                &mut self.range.1,
                f64::NEG_INFINITY,
                f64::INFINITY,
                span * 0.01,
            );
        }

        // harmonic animation
        ui.separator();
        ui.horizontal(|ui| {
            if ui
                .button(icons::atom(if self.animate { ui::PAUSE } else { ui::PLAY }))
                .on_hover_text("Time-harmonic animation over one period: rotates the complex amplitude as p·e^{jωt}")
                .clicked()
            {
                self.animate = !self.animate;
            }
            let mut deg = self.phase.to_degrees();
            if super::numfield::bounded_drag(ui, &mut deg, 0.0_f64, 360.0_f64, |dv| {
                dv.suffix("°").prefix("ωt ").max_decimals(1)
            })
            .changed()
            {
                self.phase = deg.to_radians();
                self.animate = false;
            }
        });
        ui.add(
            egui::Slider::new(&mut self.anim_speed, 0.05..=3.0)
                .logarithmic(true)
                .suffix(" cyc/s")
                .max_decimals(2),
        );
        if matches!(self.quantity, Quantity::Magnitude | Quantity::Spl) {
            ui.checkbox(&mut self.hold_amp, "Hold |p|")
                .on_hover_text("Hold static amplitude |p| (or RMS SPL) while animating phase");
        }

        // visibility
        ui.separator();
        ui.checkbox(&mut self.planes, "Slices / cut planes");
        self.vis.controls(ui, "Primary field (boundary surfaces)", self.planes);
        ui.checkbox(&mut self.outlines, "Outlines");
        ui.separator();
        egui::CollapsingHeader::new(
            RichText::new(format!("Slices ({})", self.slices.iter().filter(|s| s.on).count())).strong(),
        )
        .id_salt("field3_slices")
        .default_open(true)
        .show(ui, |ui| self.slice_editor(ui, f));
    }

    fn slice_editor(&mut self, ui: &mut egui::Ui, f: &FieldResult) {
        if !self.is_3d() {
            ui.label(RichText::new("2D model: the field is shown on the model plane.").weak());
            return;
        }
        if !f.eval.available() {
            ui.label(
                RichText::new(
                    "These results were opened from a file: the stored cut planes are shown. Run the study again to place new slices.",
                )
                .weak(),
            );
            return;
        }
        let (lo, hi) = self.bounds;
        let mut remove = None;
        for (i, s) in self.slices.iter_mut().enumerate() {
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.checkbox(&mut s.on, format!("#{}", i + 1));
                    egui::ComboBox::from_id_salt(("slice_ax", i))
                        .width(54.0)
                        .selected_text(format!("⊥ {}", AXES[s.axis]))
                        .show_ui(ui, |ui| {
                            for (k, n) in AXES.iter().enumerate() {
                                ui.selectable_value(&mut s.axis, k, format!("normal to {n}"));
                            }
                        });
                    ui.selectable_value(&mut s.circle, false, icons::atom(views::SLICE_SQUARE))
                        .on_hover_text("Square slice");
                    ui.selectable_value(&mut s.circle, true, icons::atom(views::SLICE_CIRCLE))
                        .on_hover_text("Circular slice");
                    if ui
                        .add(egui::Button::new(icons::atom_sized(ui::CLOSE, 12.0)).small())
                        .on_hover_text("Remove this slice")
                        .clicked()
                    {
                        remove = Some(i);
                    }
                });
                let ax = s.axis;
                let pad = 0.25 * (hi[ax] - lo[ax]);
                ui.add(
                    egui::Slider::new(&mut s.center[ax], lo[ax] - pad..=hi[ax] + pad)
                        .text(format!("{} [m]", AXES[ax]))
                        .max_decimals(4),
                );
                ui.add(
                    egui::Slider::new(&mut s.size, 0.05..=3.0)
                        .text(if s.circle { "diameter ×" } else { "side ×" })
                        .max_decimals(3),
                )
                .on_hover_text("Relative to the largest in-plane extent of the model's view box");
                egui::CollapsingHeader::new("In-plane center").id_salt(("slice_c", i)).show(ui, |ui| {
                    for k in [(ax + 1) % 3, (ax + 2) % 3] {
                        let pad = 0.5 * (hi[k] - lo[k]);
                        ui.add(
                            egui::Slider::new(&mut s.center[k], lo[k] - pad..=hi[k] + pad)
                                .text(format!("{} [m]", AXES[k]))
                                .max_decimals(4),
                        );
                    }
                });
            });
        }
        if let Some(i) = remove {
            self.slices.remove(i);
        }
        ui.horizontal(|ui| {
            if ui
                .add(icons::button(ui::PLUS, "Slice"))
                .on_hover_text("Add a slice normal to z through the model center")
                .clicked()
            {
                let c = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0];
                self.slices.push(Slice { on: true, axis: 2, center: c, circle: false, size: 1.0 });
            }
            if ui.button("Reset").on_hover_text("Three orthogonal slices through the model center").clicked() {
                self.slices = self.default_slices();
            }
        });
        ui.add(egui::Slider::new(&mut self.slice_res, 10..=400).text("points per side")).on_hover_text(
            "Grid resolution of every slice (circular slices: half as many rings, twice as many sectors)",
        );
    }
}

/// The triangle of the shown mesh closest to `p` within `tol`: whether it is a slice, its index
/// and the barycentric weights of the closest point.
fn nearest_hit(base: &Base, p: [f64; 3], tol: f64) -> Option<(bool, usize, [f64; 3])> {
    let mut best: Option<(f64, bool, usize, [f64; 3])> = None;
    for (is_slice, tris) in [(true, &base.plane_t), (false, &base.surf_t)] {
        for (ti, t) in tris.iter().enumerate() {
            let (Some(a), Some(b), Some(c)) =
                (base.verts.get(t[0] as usize), base.verts.get(t[1] as usize), base.verts.get(t[2] as usize))
            else {
                continue;
            };
            if (0..3).any(|k| p[k] < a[k].min(b[k]).min(c[k]) - tol || p[k] > a[k].max(b[k]).max(c[k]) + tol) {
                continue;
            }
            let (d2, w) = closest_on_triangle(p, a, b, c);
            if d2 <= tol * tol && best.as_ref().is_none_or(|x| d2 < x.0) {
                best = Some((d2, is_slice, ti, w));
            }
        }
    }
    best.map(|(_, s, t, w)| (s, t, w))
}

/// Squared distance from `p` to triangle `abc` and the barycentric weights of the closest point.
fn closest_on_triangle(p: [f64; 3], a: &[f64; 3], b: &[f64; 3], c: &[f64; 3]) -> (f64, [f64; 3]) {
    let sub = |u: &[f64; 3], v: &[f64; 3]| [u[0] - v[0], u[1] - v[1], u[2] - v[2]];
    let dot = |u: [f64; 3], v: [f64; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    let (ab, ac, ap) = (sub(b, a), sub(c, a), sub(&p, a));
    let (d1, d2) = (dot(ab, ap), dot(ac, ap));
    let w = 'w: {
        if d1 <= 0.0 && d2 <= 0.0 {
            break 'w [1.0, 0.0, 0.0];
        }
        let bp = sub(&p, b);
        let (d3, d4) = (dot(ab, bp), dot(ac, bp));
        if d3 >= 0.0 && d4 <= d3 {
            break 'w [0.0, 1.0, 0.0];
        }
        let vc = d1 * d4 - d3 * d2;
        if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
            let v = d1 / (d1 - d3);
            break 'w [1.0 - v, v, 0.0];
        }
        let cp = sub(&p, c);
        let (d5, d6) = (dot(ab, cp), dot(ac, cp));
        if d6 >= 0.0 && d5 <= d6 {
            break 'w [0.0, 0.0, 1.0];
        }
        let vb = d5 * d2 - d1 * d6;
        if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
            let v = d2 / (d2 - d6);
            break 'w [1.0 - v, 0.0, v];
        }
        let va = d3 * d6 - d5 * d4;
        if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
            let v = (d4 - d3) / ((d4 - d3) + (d5 - d6));
            break 'w [0.0, 1.0 - v, v];
        }
        let den = 1.0 / (va + vb + vc);
        let (v, u) = (vb * den, vc * den);
        [1.0 - v - u, v, u]
    };
    let q = [
        w[0] * a[0] + w[1] * b[0] + w[2] * c[0],
        w[0] * a[1] + w[1] * b[1] + w[2] * c[1],
        w[0] * a[2] + w[1] * b[2] + w[2] * c[2],
    ];
    let d = sub(&p, &q);
    (dot(d, d), w)
}
