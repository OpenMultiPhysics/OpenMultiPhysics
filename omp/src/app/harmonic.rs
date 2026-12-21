//! Harmonic animation of frequency-domain results: the 3D response at any frequency of the
//! sweep, deformed as x0 + s·Re(X e^{jωt}) and colored by the real / imaginary part, amplitude
//! or phase of the displacement, stress, temperature or scalar field (as the Fields view does
//! for acoustic pressure).

use super::fields::Quantity;
use super::icons;
use super::view3d::NodeValues;
use super::viewkit::{self, UnitSel};
use eframe::egui;
use omp::assemble::qmul;
use omp::run::{CaseResult, Harmonic, Snapshot};
use omp::colormap::Colormap;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HField {
    None,
    Displacement,
    Stress,
    Temperature,
    Scalar,
}

/// Quantities of a harmonic response (SPL is acoustics only).
pub const QUANTITIES: [Quantity; 4] = [Quantity::Real, Quantity::Imag, Quantity::Magnitude, Quantity::Phase];

pub const COMPONENTS: [&str; 4] = ["|u|", "x", "y", "z"];

pub struct HarmonicView {
    /// frequency index into `CaseResult::harmonics`
    pub freq: usize,
    pub field: HField,
    /// displacement component: 0 = magnitude, 1..=3 = x, y, z
    pub comp: usize,
    pub quantity: Quantity,
    pub animate: bool,
    /// hold the peak amplitude |X| while animating the deformation
    pub hold_amp: bool,
    /// animation cycles per second
    pub anim_speed: f32,
    pub phase: f64,
    /// deformation: automatic (largest displacement = 8 % of the model size × factor) or a
    /// manual factor on the true displacement
    pub auto_scale: bool,
    pub factor: f32,
    pub manual: f64,
    pub auto_range: bool,
    pub range: (f64, f64),
    pub auto_cmap: bool,
    /// filter / jump query for harmonic frequency list
    pub freq_search: String,
}

impl Default for HarmonicView {
    fn default() -> Self {
        HarmonicView {
            freq: 0,
            field: HField::Displacement,
            comp: 0,
            quantity: Quantity::Magnitude,
            animate: true,
            hold_amp: false,
            anim_speed: 0.5,
            phase: 0.0,
            auto_scale: true,
            factor: 1.0,
            manual: 1.0,
            auto_range: true,
            range: (0.0, 1.0),
            auto_cmap: true,
            freq_search: String::new(),
        }
    }
}

impl HarmonicView {
    /// Synchronizes `view` colormap with `self.quantity.default_cmap()` when `self.auto_cmap` is active.
    pub fn sync_cmap(&self, view: &mut super::view3d::View3D) {
        if self.auto_cmap {
            view.set_colormap(self.quantity.default_cmap());
        }
    }

    /// Effective colormap: `self.quantity.default_cmap()` when `auto_cmap` is set, else `manual`.
    pub fn effective_cmap(&self, manual: Colormap) -> Colormap {
        if self.auto_cmap { self.quantity.default_cmap() } else { manual }
    }

    /// Whether scalar coloring animates instantaneously (false when holding peak `|X|`).
    pub fn color_animating(&self) -> bool {
        self.animate && !self.hold_amp
    }
}

/// Frequency selector: prev/next step buttons, slider when `harmonics.len() > 1`, and numeric jump
/// search; plain frequency label when a single frequency.
pub fn freq_slider(ui: &mut egui::Ui, h: &mut HarmonicView, harmonics: &[Harmonic]) {
    let nf = harmonics.len();
    if nf == 0 {
        return;
    }
    h.freq = h.freq.min(nf - 1);
    let hz = UnitSel::get(ui.ctx(), "Hz");
    ui.label("Frequency");
    if nf > 1 {
        if ui
            .add_enabled(h.freq > 0, egui::Button::new(icons::atom(icons::ui::CHEVRON_LEFT)))
            .on_hover_text("Previous frequency step")
            .clicked()
        {
            h.freq = h.freq.saturating_sub(1);
        }
        let mut k = h.freq;
        let clip_r = ui.clip_rect().right();
        let row_right = if clip_r.is_finite() { ui.max_rect().right().min(clip_r) } else { ui.max_rect().right() };
        let rem = row_right - ui.cursor().min.x;
        // Reserve space for next-chevron, counter label, readout, and optional case/play controls without clipping.
        let right_reserve = if nf > 999 { 210.0 } else { 180.0 };
        ui.spacing_mut().slider_width = (rem - right_reserve).clamp(56.0, 360.0);
        ui.add(egui::Slider::new(&mut k, 0..=nf - 1).custom_formatter(|v, _| {
            let i = (v as usize).min(nf - 1);
            format!("{} {}", viewkit::fmt2(hz.v(harmonics[i].freq)), hz.shown)
        }));
        h.freq = k;
        if ui
            .add_enabled(h.freq + 1 < nf, egui::Button::new(icons::atom(icons::ui::CHEVRON_RIGHT)))
            .on_hover_text("Next frequency step")
            .clicked()
        {
            h.freq = (h.freq + 1).min(nf - 1);
        }
        ui.label(egui::RichText::new(format!("({}/{})", h.freq + 1, nf)).small().weak());
    } else {
        ui.label(egui::RichText::new(format!("{} {}", viewkit::fmt2(hz.v(harmonics[0].freq)), hz.shown)).strong());
    }
}

fn nonzero(v: &[f32; 2]) -> bool {
    v[0] != 0.0 || v[1] != 0.0
}

/// Color quantities of a harmonic result, with their display names.
pub fn fields(r: &CaseResult) -> Vec<(HField, String)> {
    let mut v = vec![];
    let Some(h) = r.harmonics.first() else { return v };
    if !h.bodies.is_empty() || !h.nodes.is_empty() || !h.mp.is_empty() {
        v.push((HField::Displacement, "displacement u".to_string()));
    }
    if r.harmonics.iter().any(|h| h.stress.iter().flatten().any(nonzero)) {
        v.push((HField::Stress, "von Mises stress (linearized)".to_string()));
    }
    if r.harmonics.iter().any(|h| h.mp.iter().flatten().any(|p| nonzero(&p[3]))) {
        v.push((HField::Temperature, "temperature".to_string()));
    }
    if !h.field.is_empty() {
        v.push((
            HField::Scalar,
            if r.field_name.is_empty() { "scalar field".to_string() } else { r.field_name.clone() },
        ));
    }
    v
}

/// Unit of a quantity's amplitude.
pub fn unit(f: HField, r: &CaseResult) -> String {
    match f {
        HField::Displacement => "m".into(),
        HField::Stress => "Pa".into(),
        HField::Temperature => "K".into(),
        HField::Scalar => {
            r.field_name.rsplit_once('[').map(|x| x.1.trim_end_matches(']').to_string()).unwrap_or_default()
        }
        HField::None => String::new(),
    }
}

fn amp(v: [f32; 2]) -> f64 {
    (v[0] as f64).hypot(v[1] as f64)
}

/// Re(X e^{jφ}) = a cos φ − b sin φ.
fn re_at(v: [f32; 2], c: f64, s: f64) -> f64 {
    v[0] as f64 * c - v[1] as f64 * s
}

/// Value of a complex vector: one component (`comp` 1..=3) like a scalar, or its magnitude
/// (instantaneous length while animating / for Re, length of the rotated imaginary part for
/// Im, amplitude, phase of the dominant component).
fn vec_value(v: &[[f32; 2]], comp: usize, q: Quantity, phase: f64, animate: bool) -> f64 {
    if comp > 0 {
        return v.get(comp - 1).map(|x| q.value(*x, phase, animate)).unwrap_or(f64::NAN);
    }
    let len = |f: &dyn Fn([f32; 2]) -> f64| v.iter().map(|x| f(*x).powi(2)).sum::<f64>().sqrt();
    match q {
        Quantity::Real => len(&|x| Quantity::Real.value(x, phase, false)),
        Quantity::Imag => len(&|x| Quantity::Imag.value(x, phase, false)),
        Quantity::Magnitude if animate => len(&|x| Quantity::Real.value(x, phase, false)),
        Quantity::Phase => v
            .iter()
            .copied()
            .max_by(|a, b| amp(*a).total_cmp(&amp(*b)))
            .map(|x| Quantity::Phase.value(x, phase, false))
            .unwrap_or(f64::NAN),
        _ => len(&amp),
    }
}

fn vec_amp(v: &[[f32; 2]], comp: usize) -> f64 {
    if comp > 0 {
        return v.get(comp - 1).map(|x| amp(*x)).unwrap_or(0.0);
    }
    v.iter().map(|x| amp(*x).powi(2)).sum::<f64>().sqrt()
}

/// Largest displacement amplitude at `h` [m] (rotations of rigid bodies times half the model size).
pub fn disp_max(h: &Harmonic, size: f64) -> f64 {
    let mut m = 0.0f64;
    for b in &h.bodies {
        m = m.max(vec_amp(&b[..3], 0)).max(vec_amp(&b[3..], 0) * 0.5 * size);
    }
    for n in &h.nodes {
        m = m.max(vec_amp(n, 0));
    }
    for n in h.mp.iter().flatten() {
        m = m.max(vec_amp(&n[..3], 0));
    }
    m
}

/// The state at phase ωt = `phase`: x0 + s·Re(X e^{jωt}) for positions (rotations of rigid
/// bodies included), x0 + Re(X e^{jωt}) for temperature, scalar field and stress; vectors show
/// the dynamic part Re(F e^{jωt}) only.
pub fn snapshot(r: &CaseResult, h: &Harmonic, phase: f64, s: f64) -> Snapshot {
    let mut out = r.frame_at(0).map(|f| f.into_owned()).unwrap_or_default();
    out.t = phase;
    out.contacts.clear();
    let (c, sn) = (phase.cos(), phase.sin());
    let re = |v: [f32; 2]| re_at(v, c, sn);
    for (b, hb) in out.bodies.iter_mut().zip(&h.bodies) {
        for k in 0..3 {
            b[k] += s * re(hb[k]);
        }
        let th = [s * re(hb[3]), s * re(hb[4]), s * re(hb[5])];
        let a = (th[0] * th[0] + th[1] * th[1] + th[2] * th[2]).sqrt();
        if a > 1e-12 {
            let (ha, hs) = ((0.5 * a).cos(), (0.5 * a).sin() / a);
            let q = qmul([ha, th[0] * hs, th[1] * hs, th[2] * hs], [b[3], b[4], b[5], b[6]]);
            b[3..7].copy_from_slice(&q);
        }
    }
    for (n, hn) in out.nodes.iter_mut().zip(&h.nodes) {
        for k in 0..3 {
            n[k] += (s * re(hn[k])) as f32;
        }
    }
    for (m, hm) in out.mp.iter_mut().zip(&h.mp) {
        for (n, hn) in m.iter_mut().zip(hm) {
            for k in 0..3 {
                n[k] += (s * re(hn[k])) as f32;
            }
            n[3] += re(hn[3]) as f32;
        }
    }
    for (v, hv) in out.field.iter_mut().zip(&h.field) {
        *v += re(*hv) as f32;
    }
    for (e, he) in out.stress.iter_mut().zip(&h.stress) {
        for (v, hv) in e.iter_mut().zip(he) {
            *v = (*v + re(*hv) as f32).max(0.0);
        }
    }
    out.arrows = h.arrows.iter().map(|a| std::array::from_fn(|k| re(a[k]) as f32)).collect();
    out
}

/// A frame whose vectors are the amplitudes of each component (≥ the vectors at any phase),
/// for the automatic vector scale.
pub fn arrow_amplitudes(h: &Harmonic) -> Snapshot {
    Snapshot {
        arrows: h.arrows.iter().map(|a| std::array::from_fn(|k| amp(a[k]) as f32)).collect(),
        ..Default::default()
    }
}

/// Color values of the selected quantity: per node / element for meshes, per body (body id
/// order) for rigid bodies. Updates `hv.range` when automatic.
pub fn values(h: &Harmonic, hv: &mut HarmonicView) -> (NodeValues, Vec<f64>) {
    let (q, ph, anim, comp) = (hv.quantity, hv.phase, hv.color_animating(), hv.comp);
    let sc = |v: [f32; 2]| q.value(v, ph, anim);
    let mut nv = NodeValues::default();
    let mut bodies = vec![f64::NAN; h.bodies.len()];
    // amplitudes (fixed range over the cycle while animating) and current values
    let mut amps: Vec<f64> = vec![];
    let mut vals: Vec<f64> = vec![];
    match hv.field {
        HField::Displacement => {
            for (i, b) in h.bodies.iter().enumerate() {
                let src =
                    if vec_amp(&b[..3], comp) > 1e-15 || vec_amp(&b[3..], comp) <= 1e-15 { &b[..3] } else { &b[3..] };
                bodies[i] = vec_value(src, comp, q, ph, anim);
                amps.push(vec_amp(src, comp));
            }
            nv.global = h.nodes.iter().map(|n| vec_value(n, comp, q, ph, anim) as f32).collect();
            amps.extend(h.nodes.iter().map(|n| vec_amp(n, comp)));
            nv.mp =
                h.mp.iter().map(|m| m.iter().map(|n| vec_value(&n[..3], comp, q, ph, anim) as f32).collect()).collect();
            amps.extend(h.mp.iter().flatten().map(|n| vec_amp(&n[..3], comp)));
        }
        HField::Stress => {
            nv.elem = h.stress.iter().map(|e| e.iter().map(|v| sc(*v) as f32).collect()).collect();
            amps.extend(h.stress.iter().flatten().map(|v| amp(*v)));
        }
        HField::Temperature => {
            nv.mp = h.mp.iter().map(|m| m.iter().map(|n| sc(n[3]) as f32).collect()).collect();
            amps.extend(h.mp.iter().flatten().map(|n| amp(n[3])));
        }
        HField::Scalar => {
            nv.global = h.field.iter().map(|v| sc(*v) as f32).collect();
            amps.extend(h.field.iter().map(|v| amp(*v)));
        }
        HField::None => {}
    }
    vals.extend(bodies.iter().copied());
    vals.extend(nv.global.iter().map(|x| *x as f64));
    vals.extend(nv.mp.iter().flatten().map(|x| *x as f64));
    vals.extend(nv.elem.iter().flatten().map(|x| *x as f64));
    if hv.auto_range {
        // magnitudes of vectors are never negative
        let signed = q.signed() && (hv.field != HField::Displacement || comp > 0);
        let pi = std::f64::consts::PI;
        hv.range = if q == Quantity::Phase {
            (-pi, pi)
        } else if hv.animate {
            let a = amps.iter().copied().filter(|x| x.is_finite()).fold(0.0, f64::max).max(1e-30);
            if signed { (-a, a) } else { (0.0, a) }
        } else {
            let (lo, hi) = vals
                .iter()
                .copied()
                .filter(|x| x.is_finite())
                .fold((f64::INFINITY, f64::NEG_INFINITY), |a, v| (a.0.min(v), a.1.max(v)));
            if !lo.is_finite() {
                (0.0, 1.0)
            } else if signed {
                let m = lo.abs().max(hi.abs()).max(1e-30);
                (-m, m)
            } else {
                (0.0, hi.max(1e-30))
            }
        };
    }
    nv.range = (hv.range.0 as f32, hv.range.1 as f32);
    (nv, bodies)
}
