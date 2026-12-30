//! Circuit view of electrical results: the schematic on the model-map layout with component
//! symbols (resistor, capacitor, inductor, sources, diode, switch / MOSFET / IGBT with their on-off
//! state, transformer, converters with their leg states, machines, controllers), wires and nodes
//! colored by voltage (diverging around ground), dots moving along the wires with the current,
//! dissipation tint on resistors. The tree on the left lists every component as a collapsible node
//! with its quantities (voltage, current, power, temperature, speed, torque, duty ratios, recorded
//! channels) nested under it (opened for the selected component or one with quantities checked); the
//! bottom panel shows the checked ones by study kind:
//! - transient: traces (one plot per unit), RMS / mean / ripple / THD read-outs over the last full
//!   fundamental periods, and the phasor diagram of their fundamentals;
//! - AC sweep (frequency study): Bode plot (dB and degrees over a log frequency axis, optionally as a
//!   transfer function against a reference signal), Nyquist plot and phasor diagram at the shown frequency;
//! - static (DC operating point): value table (initial / equilibrium) and bar plots.

use super::icons;
use super::theme;
use super::viewer_layout;
use super::viewkit::{
    self, Cam, ColorScaleCfg, EeCache, EeRow, FreqCurve, Hover, Phasor, QSel, Qty, StatRow, Trace, UnitSel, along,
    arrow, fmt_unit, fmt2, max_abs, mix, phasor_text, poly_dist, poly_len, rot, tip,
};
use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Shape, Stroke, StrokeKind, Vec2,
};
use egui_plot::LineStyle;
use omp::circuit::viz::{CircGeo, CircuitViz, CompSt};
use omp::run::CaseResult;
use wbm::render::Colormap;

/// Spacing of the current dots along the wires [canvas units].
const DOT_GAP: f32 = 15.0;
/// Dot displacement over a whole run at full current [spacings].
const DOT_TRAVEL: f32 = 14.0;
/// Scale of the symbols against the pin distance of their box.
const GS: f32 = 1.35;

struct Cache {
    key: (usize, usize, usize),
    /// largest |voltage| / |current| over the run (AC: amplitudes)
    vmax: f32,
    imax: f32,
    /// global maximum dissipated power across lossy components
    p_global_max: f32,
    /// per frame and wire: dot displacement [spacings] (transient)
    phase: Vec<Vec<f32>>,
}

/// Tabs of the bottom panel.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PTab {
    Traces,
    Readouts,
    Phasors,
    Bode,
    Nyquist,
}

pub struct CircuitView {
    pub cmap: Colormap,
    /// color range over the whole run (stable colors) instead of the shown frame
    pub global_range: bool,
    pub dots: bool,
    pub labels: bool,
    pub values: bool,
    pub heat: bool,
    pub logic_levels: bool,
    pub panel: bool,
    /// Show all components in the device power card instead of lossy components only.
    loss_all: bool,
    pub sel: Option<usize>,
    /// quantities checked in the tree
    qs: QSel,
    ptab: PTab,
    /// reference signal of the AC transfer functions: (component, current instead of voltage)
    ref_sel: Option<(usize, bool)>,
    ref_init: bool,
    ee: EeCache,
    cam: Cam,
    /// Layout bounds widened so that the schematic fit also holds the text labels.
    label_box: Option<([f32; 2], [f32; 2])>,
    scale_cfg: ColorScaleCfg,
    cache: Option<Cache>,
}

impl Default for CircuitView {
    fn default() -> Self {
        CircuitView {
            cmap: Colormap::Diverging,
            global_range: true,
            dots: true,
            labels: true,
            values: true,
            heat: true,
            logic_levels: false,
            panel: true,
            loss_all: false,
            sel: None,
            qs: QSel::default(),
            ptab: PTab::Traces,
            ref_sel: None,
            ref_init: false,
            ee: EeCache::default(),
            cam: Cam::default(),
            label_box: None,
            scale_cfg: ColorScaleCfg {
                cmap: Colormap::Diverging,
                global_range: true,
                auto_cmap: false,
                ..ColorScaleCfg::default()
            },
            cache: None,
        }
    }
}

impl CircuitView {
    /// Refits the camera and the plots; the selection and the checked quantities stay.
    pub fn reset_views(&mut self) {
        self.cam.fitted = false;
        self.label_box = None;
    }

    /// Checks the default quantities of the selected component the first time it is selected.
    fn sync(&mut self, r: &CaseResult, circ: &CircuitViz) {
        if let Some(ci) = self.sel.filter(|c| *c < circ.layout.comps.len()) {
            let qs = if circ.frames.is_empty() { ac_qtys(r, circ, ci) } else { qtys(r, circ, ci) };
            self.qs.ensure_defaults(ci, &qs);
        }
        self.qs.track(self.sel);
    }
}

fn is_ctrl(kind: &str) -> bool {
    matches!(kind, "el_foc" | "el_vhz" | "el_dc_ctrl" | "el_afe_ctrl" | "el_dab_ctrl")
}

fn has_digital_logic(c: &CircuitViz) -> bool {
    c.logic_meta.is_some()
        || c.layout.comps.iter().any(|g| {
            matches!(
                g.kind.as_str(),
                "el_gate"
                    | "el_dff"
                    | "el_dlatch"
                    | "el_comparator"
                    | "el_schmitt"
                    | "el_clock"
                    | "el_pattern"
                    | "el_adc"
                    | "el_dac"
            )
        })
}

fn is_lossy_kind(kind: &str) -> bool {
    matches!(
        kind,
        "el_resistor"
            | "el_mosfet"
            | "el_igbt"
            | "el_diode"
            | "el_nmos"
            | "el_pmos"
            | "el_npn"
            | "el_pnp"
            | "el_half_bridge"
            | "el_hbridge"
            | "el_inverter3"
            | "el_peltier"
            | "el_opamp"
            | "el_gate"
            | "el_dff"
            | "el_dlatch"
            | "el_battery"
            | "el_solenoid"
    )
}

fn comp_st_x_qtys(kind: &str) -> Vec<Qty> {
    match kind {
        "el_nmos" | "el_pmos" => vec![Qty::new("x:0", "gm", "S"), Qty::new("x:1", "gds", "S")],
        "el_npn" | "el_pnp" => vec![Qty::new("x:0", "gm", "S")],
        "el_battery" => vec![Qty::new("soc", "state of charge", "%"), Qty::new("x:1", "open-circuit voltage", "V")],
        "el_pv" => vec![Qty::new("x:0", "irradiance", "W/m²")],
        "el_peltier" => vec![Qty::new("x:0", "cooling power Q_c", "W"), Qty::new("x:1", "heat rejected Q_h", "W")],
        "el_opamp" => vec![Qty::new("x:0", "internal pole v1_op", "V")],
        "el_saturable_inductor" => {
            vec![Qty::new("x:0", "flux linkage ψ_op", "Wb"), Qty::new("x:1", "differential inductance L_d", "H")]
        }
        "el_solenoid" => vec![
            Qty::new("x:0", "displacement", "m"),
            Qty::new("x:1", "velocity", "m/s"),
            Qty::new("x:2", "force", "N"),
        ],
        "el_adc" => vec![Qty::new("x:0", "code", "-").primary(), Qty::new("x:1", "output", "-")],
        "el_dac" => vec![Qty::new("x:0", "code", "-").primary(), Qty::new("x:1", "target voltage", "V")],
        "el_dff" => vec![Qty::new("x:0", "violations", "-")],
        "el_pattern" => vec![Qty::new("x:0", "bus word", "-")],
        "el_foc" => vec![
            Qty::new("x:0", "speed reference", "rpm").primary(),
            Qty::new("x:1", "torque reference", "N·m").primary(),
            Qty::new("x:2", "id reference", "A"),
            Qty::new("x:3", "iq reference", "A"),
            Qty::new("x:4", "id", "A"),
            Qty::new("x:5", "iq", "A"),
            Qty::new("x:6", "vd command", "V"),
            Qty::new("x:7", "vq command", "V"),
        ],
        "el_vhz" => vec![
            Qty::new("x:0", "stator frequency", "Hz").primary(),
            Qty::new("x:1", "voltage amplitude", "V").primary(),
        ],
        "el_dc_ctrl" => vec![
            Qty::new("x:0", "speed reference", "rpm").primary(),
            Qty::new("x:1", "current reference", "A").primary(),
            Qty::new("x:2", "voltage command", "V"),
        ],
        "el_afe_ctrl" => vec![
            Qty::new("x:0", "DC voltage reference", "V").primary(),
            Qty::new("x:1", "id reference", "A").primary(),
            Qty::new("x:2", "iq reference", "A"),
            Qty::new("x:3", "active power", "W"),
        ],
        "el_dab_ctrl" => vec![
            Qty::new("x:0", "voltage reference", "V").primary(),
            Qty::new("x:1", "output voltage", "V"),
            Qty::new("x:2", "phase shift", "deg").primary(),
            Qty::new("x:3", "output current command", "A"),
        ],
        _ => vec![],
    }
}

fn is_redundant_channel(kind: &str, ch_name: &str, has_temp: bool) -> bool {
    let ctrl = is_ctrl(kind);
    let machine = matches!(kind, "el_pmsm" | "el_induction" | "el_dc_motor");
    if !ctrl && matches!(ch_name, "voltage" | "current" | "power") {
        return true;
    }
    if has_temp
        && matches!(ch_name, "Tj" | "temperature" | "cell temperature" | "winding temperature" | "coil temperature")
    {
        return true;
    }
    if machine && matches!(ch_name, "speed" | "speed (rpm)" | "electromagnetic torque" | "torque") {
        return true;
    }
    match kind {
        "el_nmos" | "el_pmos" => matches!(ch_name, "gm" | "gds"),
        "el_battery" => matches!(ch_name, "state of charge" | "open-circuit voltage"),
        "el_pv" => ch_name == "irradiance",
        "el_peltier" => matches!(ch_name, "cooling power Q_c" | "heat rejected Q_h"),
        "el_adc" | "el_dac" => ch_name == "code",
        "el_dff" => ch_name == "violations",
        "el_solenoid" => matches!(ch_name, "displacement" | "velocity" | "force"),
        "el_foc" => matches!(
            ch_name,
            "speed reference"
                | "torque reference"
                | "id reference"
                | "iq reference"
                | "id"
                | "iq"
                | "vd command"
                | "vq command"
        ),
        "el_vhz" => matches!(ch_name, "stator frequency" | "voltage amplitude"),
        "el_dc_ctrl" => matches!(ch_name, "speed reference" | "current reference" | "voltage command"),
        "el_afe_ctrl" => matches!(ch_name, "DC voltage reference" | "id reference" | "iq reference" | "active power"),
        "el_dab_ctrl" => {
            matches!(ch_name, "voltage reference" | "output voltage" | "phase shift" | "output current command")
        }
        _ => false,
    }
}

/// Quantities of a component in a transient / static / DC sweep result.
fn qtys(r: &CaseResult, circ: &CircuitViz, ci: usize) -> Vec<Qty> {
    let g = &circ.layout.comps[ci];
    let mut out = vec![];
    let machine = matches!(g.kind.as_str(), "el_pmsm" | "el_induction" | "el_dc_motor");
    let conv = matches!(g.kind.as_str(), "el_half_bridge" | "el_hbridge" | "el_inverter3");
    let ctrl = is_ctrl(&g.kind);
    let has_temp = circ.frames.iter().any(|f| f.c.get(ci).is_some_and(|s| s.temp.is_some()));
    if machine {
        out.push(Qty::new("speed", "speed", "rpm").primary());
        out.push(Qty::new("torque", "torque", "N·m").primary());
    }
    if conv && let Some(st) = circ.frames.first().and_then(|f| f.c.get(ci)) {
        for k in 0..st.x.len() / 3 {
            let q = Qty::new(
                format!("duty{k}"),
                if st.x.len() > 3 { format!("duty ratio leg {}", k + 1) } else { "duty ratio".to_string() },
                "-",
            );
            out.push(if k < 2 { q.primary() } else { q });
        }
    }
    if !ctrl {
        let main = !machine && !conv && !matches!(g.kind.as_str(), "el_adc" | "el_dac");
        let q = |q: Qty| if main { q.primary() } else { q };
        out.push(q(Qty::new("v", "voltage", "V")));
        out.push(q(Qty::new("i", "current", "A")));
        out.push(Qty::new("p", "power absorbed", "W"));
        if has_temp {
            out.push(Qty::new("temp", "temperature", "°C"));
        }
    }
    let has_x = circ.frames.iter().any(|f| f.c.get(ci).is_some_and(|s| !s.x.is_empty()));
    if has_x {
        out.extend(comp_st_x_qtys(&g.kind));
    }
    let first = out.is_empty();
    let chans: Vec<(usize, &omp::run::ChannelMeta)> = r
        .channels
        .iter()
        .enumerate()
        .filter(|(_, c)| c.comp == g.name && !is_redundant_channel(&g.kind, &c.name, has_temp))
        .collect();
    for (n, (i, c)) in chans.into_iter().enumerate() {
        let q = Qty::new(format!("ch:{i}"), c.name.clone(), c.unit.clone());
        out.push(if first && n < 2 { q.primary() } else { q });
    }
    if r.kind == omp::model::StudyKind::DcSweep {
        for (i, cv) in r.curves.iter().enumerate() {
            if cv.comp == g.name && !is_redundant_channel(&g.kind, &cv.name, has_temp) {
                out.push(Qty::new(format!("cv:{i}"), cv.name.clone(), cv.unit.clone()));
            }
        }
    }
    let aliases = [("v", "voltage"), ("i", "current"), ("p", "power"), ("temp", "temperature")];
    let aliases = [aliases.as_slice(), &[("temp", "junction temperature")]].concat();
    viewkit::link_channels(r, &g.name, &mut out, &aliases);
    for q in &mut out {
        let pts = series(r, circ, ci, &q.key);
        q.near_zero = viewkit::is_near_zero_iter(pts.iter().map(|p| p[1]));
    }
    out
}

/// Quantities of a component in an AC sweep: voltage/current phasor, impedance, plus component spectra.
fn ac_qtys(r: &CaseResult, circ: &CircuitViz, ci: usize) -> Vec<Qty> {
    let g = &circ.layout.comps[ci];
    let is_zprobe = g.kind == "el_zprobe";
    let mut out = if is_zprobe {
        vec![]
    } else {
        vec![
            Qty::new("v", "voltage", "V").primary(),
            Qty::new("i", "current", "A").primary(),
            Qty::new("z", "impedance V/I", "Ω"),
        ]
    };
    let mut has_z_sp = false;
    for (i, sp) in r.spectra.iter().enumerate() {
        if sp.comp != g.name {
            continue;
        }
        if sp.name == "|Z|" {
            has_z_sp = true;
            out.push(Qty::new(format!("sp:{i}"), "impedance |Z|", sp.unit.clone()).primary());
            continue;
        }
        if matches!(sp.name.as_str(), "Z phase" | "|Z| (dBΩ)")
            || sp.name.ends_with(" phase")
            || sp.name.ends_with(" magnitude")
        {
            continue;
        }
        if let Some(lbl) = sp.name.strip_suffix(" amplitude") {
            if matches!(lbl, "voltage" | "current") && !is_zprobe {
                continue;
            }
            out.push(Qty::new(format!("sp:{i}"), lbl.to_string(), sp.unit.clone()));
        } else {
            out.push(Qty::new(format!("sp:{i}"), sp.name.clone(), sp.unit.clone()));
        }
    }
    if is_zprobe && !has_z_sp {
        out.push(Qty::new("z", "impedance V/I", "Ω").primary());
    }
    viewkit::link_channels(r, &g.name, &mut out, &[]);
    for q in &mut out {
        let pts = ac_series(r, circ, ci, &q.key);
        q.near_zero = viewkit::is_near_zero_iter(pts.iter().map(|p| p[0].hypot(p[1])));
    }
    out
}

/// Time (or DC sweep) series `[x, value]` of a quantity of [`qtys`].
fn series(r: &CaseResult, circ: &CircuitViz, ci: usize, key: &str) -> Vec<[f64; 2]> {
    let st = |f: &dyn Fn(&CompSt) -> Option<f64>| -> Vec<[f64; 2]> {
        circ.frames.iter().filter_map(|fr| fr.c.get(ci).and_then(f).map(|v| [fr.t, v])).collect()
    };
    match key {
        "v" => st(&|s| Some(s.v as f64)),
        "i" => st(&|s| Some(s.i as f64)),
        "p" => st(&|s| Some(s.p as f64)),
        "temp" => st(&|s| s.temp.map(|t| t as f64)),
        "speed" => st(&|s| s.x.first().map(|w| *w as f64 * 30.0 / std::f64::consts::PI)),
        "torque" => st(&|s| s.x.get(2).map(|t| *t as f64)),
        "soc" => st(&|s| s.x.first().map(|v| *v as f64 * 100.0)),
        _ => {
            if let Some(xi) = key.strip_prefix("x:").and_then(|k| k.parse::<usize>().ok()) {
                st(&|s| s.x.get(xi).map(|v| *v as f64))
            } else if let Some(k) = key.strip_prefix("duty").and_then(|k| k.parse::<usize>().ok()) {
                st(&|s| s.x.get(3 * k).map(|d| *d as f64))
            } else if let Some(i) = key.strip_prefix("ch:").and_then(|k| k.parse::<usize>().ok()) {
                let time = r.time_cow();
                let vals = r.channel_cow(i);
                time.iter().zip(vals.iter()).map(|(t, y)| [*t, *y]).collect()
            } else if let Some(i) = key.strip_prefix("cv:").and_then(|k| k.parse::<usize>().ok()) {
                r.curves.get(i).map(|cv| cv.x.iter().zip(&cv.y).map(|(&x, &y)| [x, y]).collect()).unwrap_or_default()
            } else {
                vec![]
            }
        }
    }
}

fn cdiv(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    let d = b[0] * b[0] + b[1] * b[1];
    if d <= 1e-60 || !d.is_finite() {
        return [f64::NAN, f64::NAN];
    }
    [(a[0] * b[0] + a[1] * b[1]) / d, (a[1] * b[0] - a[0] * b[1]) / d]
}

fn interp_spec(sp: &omp::wbm_link::Spectrum, f: f64) -> f64 {
    if sp.freq.is_empty() || sp.data.is_empty() {
        return 0.0;
    }
    let n = sp.freq.len().min(sp.data.len());
    if f <= sp.freq[0] {
        return sp.data[0];
    }
    if f >= sp.freq[n - 1] {
        return sp.data[n - 1];
    }
    let i = sp.freq[..n].partition_point(|&x| x < f);
    if i == 0 {
        return sp.data[0];
    }
    let df = sp.freq[i] - sp.freq[i - 1];
    if df <= 0.0 {
        return sp.data[i];
    }
    let a = ((f - sp.freq[i - 1]) / df).clamp(0.0, 1.0);
    sp.data[i - 1] + a * (sp.data[i] - sp.data[i - 1])
}

/// Complex response `[re, im]` of a quantity of [`ac_qtys`] at every swept frequency.
fn ac_series(r: &CaseResult, circ: &CircuitViz, ci: usize, key: &str) -> Vec<[f64; 2]> {
    if let Some(si) = key.strip_prefix("sp:").and_then(|s| s.parse::<usize>().ok())
        && let Some(sp) = r.spectra.get(si)
    {
        let ph_name = if sp.name == "|Z|" {
            "Z phase".to_string()
        } else if let Some(lbl) = sp.name.strip_suffix(" amplitude") {
            format!("{lbl} phase")
        } else {
            String::new()
        };
        let ph_sp =
            if ph_name.is_empty() { None } else { r.spectra.iter().find(|s| s.comp == sp.comp && s.name == ph_name) };
        return circ
            .ac
            .iter()
            .map(|f| {
                let mag = interp_spec(sp, f.f);
                let deg = ph_sp.map(|p| interp_spec(p, f.f)).unwrap_or(0.0);
                let rad = deg.to_radians();
                [mag * rad.cos(), mag * rad.sin()]
            })
            .collect();
    }
    let c = |f: &omp::circuit::viz::AcFrame| f.c.get(ci).copied().unwrap_or_default();
    let z = |a: [f32; 2]| [a[0] as f64, a[1] as f64];
    circ.ac
        .iter()
        .map(|f| match key {
            "v" => z(c(f)[0]),
            "i" => z(c(f)[1]),
            _ => cdiv(z(c(f)[0]), z(c(f)[1])),
        })
        .collect()
}

fn qty_info(r: &CaseResult, circ: &CircuitViz, ci: usize, key: &str) -> Option<Qty> {
    let q = if circ.frames.is_empty() { ac_qtys(r, circ, ci) } else { qtys(r, circ, ci) };
    q.into_iter().find(|q| q.key == key)
}

/// Whether the result carries a circuit schematic with data.
pub fn has_data(r: &CaseResult) -> bool {
    r.circ.as_ref().is_some_and(|c| !c.layout.comps.is_empty() && (!c.frames.is_empty() || !c.ac.is_empty()))
}

/// Frame times (transient) or frequencies (AC sweep) of the schematic states.
pub fn times(r: &CaseResult) -> Vec<f64> {
    match &r.circ {
        Some(c) if !c.frames.is_empty() => c.frames.iter().map(|f| f.t).collect(),
        Some(c) => c.ac.iter().map(|f| f.f).collect(),
        None => vec![],
    }
}

/// One frame ready to draw (AC: the instantaneous value at the animation angle).
struct Draw {
    v: Vec<f32>,
    wi: Vec<f32>,
    ph: Vec<f32>,
    cs: Vec<CompSt>,
    /// phasors at the shown frequency (AC)
    ac: Option<usize>,
}

fn comp_main_node_v(g: &CircGeo, d: &Draw, pin: usize) -> f32 {
    g.pins
        .get(pin)
        .map(|p| if p.node >= 0 { d.v.get(p.node as usize).copied().unwrap_or(0.0) } else { 0.0 })
        .unwrap_or(0.0)
}

impl CircuitView {
    fn ensure_cache(&mut self, case: usize, c: &CircuitViz) {
        let key = (case, c.frames.len().max(c.ac.len()), c.frames.as_ptr() as usize ^ c.ac.as_ptr() as usize);
        if self.cache.as_ref().map(|x| x.key) == Some(key) {
            return;
        }
        let nc = c.layout.comps.len();
        let mut pmax = vec![0.0f32; nc];
        let (vmax, imax, phase);
        if !c.frames.is_empty() {
            vmax = c.frames.iter().map(|f| max_abs(f.v.iter().copied())).fold(0.0, f32::max).max(1e-9);
            imax = c.frames.iter().map(|f| max_abs(f.w.iter().copied())).fold(0.0, f32::max).max(1e-12);
            for f in &c.frames {
                for (i, s) in f.c.iter().enumerate() {
                    pmax[i] = pmax[i].max(s.p.abs());
                }
            }
            let span = (c.frames.last().map(|f| f.t).unwrap_or(1.0) - c.frames[0].t).abs().max(1e-12) as f32;
            let nw = c.layout.wires.len();
            let a = |i: f32| i.signum() * (i.abs() / imax).sqrt();
            let mut ph: Vec<Vec<f32>> = Vec::with_capacity(c.frames.len());
            for (k, f) in c.frames.iter().enumerate() {
                if k == 0 {
                    ph.push(vec![0.0; nw]);
                    continue;
                }
                let dt = (f.t - c.frames[k - 1].t).abs() as f32;
                let prev = &c.frames[k - 1];
                let row: Vec<f32> = (0..nw)
                    .map(|w| {
                        ph[k - 1][w]
                            + DOT_TRAVEL
                                * 0.5
                                * (a(f.w.get(w).copied().unwrap_or(0.0)) + a(prev.w.get(w).copied().unwrap_or(0.0)))
                                * dt
                                / span
                    })
                    .collect();
                ph.push(row);
            }
            phase = ph;
        } else {
            let amp = |z: &[f32; 2]| z[0].hypot(z[1]);
            vmax = c.ac.iter().map(|f| f.v.iter().map(amp).fold(0.0, f32::max)).fold(0.0, f32::max).max(1e-9);
            imax = c.ac.iter().map(|f| f.w.iter().map(amp).fold(0.0, f32::max)).fold(0.0, f32::max).max(1e-12);
            phase = vec![];
            for f in &c.ac {
                for (i, z) in f.c.iter().enumerate() {
                    pmax[i] = pmax[i].max(0.5 * z[0][0].hypot(z[0][1]) * z[1][0].hypot(z[1][1]));
                }
            }
        }
        let p_global_max = pmax
            .iter()
            .enumerate()
            .filter(|(i, _)| is_lossy_kind(&c.layout.comps[*i].kind))
            .map(|(_, p)| *p)
            .fold(0.0f32, f32::max);
        // the component dissipating most (a load) is shown until another one is picked
        let best = (0..nc)
            .filter(|i| {
                !matches!(
                    c.layout.comps[*i].kind.as_str(),
                    "el_vsource" | "el_isource" | "el_pwm" | "el_ground" | "el_voltmeter" | "el_ammeter" | "el_zprobe"
                )
            })
            .max_by(|a, b| pmax[*a].partial_cmp(&pmax[*b]).unwrap_or(std::cmp::Ordering::Equal))
            .or_else(|| (0..nc).find(|i| c.layout.comps[*i].kind != "el_ground"));
        if self.sel.is_none() {
            self.sel = best;
        }
        self.cache = Some(Cache { key, vmax, imax, p_global_max, phase });
    }

    /// Settings in the tree on the left.
    pub fn tree(&mut self, ui: &mut egui::Ui, r: &CaseResult) {
        let Some(c) = &r.circ else { return };
        self.ensure_cache(r.case, c);
        if !has_digital_logic(c) {
            self.logic_levels = false;
        }
        let n_comps = c.layout.comps.iter().filter(|g| g.kind != "el_ground").count();
        ui.scope(|ui| self.qs.header(ui, "Components", n_comps)).response.on_hover_text(
            "Wire and node colors show the voltage against ground; dots show the current. Hover for values, click a component (or open its node) and tick quantities to plot them, drag to pan, scroll to zoom. Click the colorbar on the schematic to change colormap, range, or log scale.",
        );
        self.sync(r, c);
        self.qs.begin_tree(if c.frames.is_empty() { c.ac.len() } else { c.frames.len() }.max(r.sample_count()));
        for (i, g) in c.layout.comps.iter().enumerate() {
            if g.kind == "el_ground" {
                continue;
            }
            let txt = if g.label.is_empty() { g.name.clone() } else { format!("{} — {}", g.name, g.label) };
            let selected = self.sel == Some(i);
            let ac = c.frames.is_empty();
            if self.qs.node(ui, i, &txt, selected, &|| if ac { ac_qtys(r, c, i) } else { qtys(r, c, i) }) {
                self.sel = Some(i);
            }
        }
        if let Some(ci) = self.qs.zero_section(ui) {
            self.sel = Some(ci);
        }
    }

    /// The schematic at frame `k` (AC: frequency index) of `r`; `theta` is the animation phase of
    /// an AC sweep.
    pub fn show(&mut self, ui: &mut egui::Ui, case: usize, r: &CaseResult, k: usize) {
        let Some(circ) = &r.circ else { return };
        if !has_data(r) {
            super::mech_view::not_recorded_state(
                ui,
                icons::ui::PHYS_ELECTRIC,
                "No circuit states stored",
                "Run a transient, AC sweep, DC sweep, or static operating point simulation to inspect the circuit schematic and waveforms.",
            );
            return;
        }
        self.ensure_cache(case, circ);
        self.sync(r, circ);
        let ui_ctx = ui.ctx().clone();
        let dark = ui.visuals().dark_mode;
        let u_vol = UnitSel::get(&ui_ctx, "V");
        let u_cur = UnitSel::get(&ui_ctx, "A");
        let u_pwr = UnitSel::get(&ui_ctx, "W");
        let u_tmp = UnitSel::get(&ui_ctx, "°C");
        let u_hz = UnitSel::get(&ui_ctx, "Hz");

        let ac_mode = circ.frames.is_empty();
        let nf = if ac_mode { circ.ac.len() } else { circ.frames.len() };
        let k = k.min(nf - 1);
        let theta = if ac_mode {
            ui.ctx().request_repaint();
            ui.input(|i| i.time) as f32 * std::f32::consts::TAU * 0.35
        } else {
            0.0
        };
        let (cache_vmax, cache_imax, cache_p_global_max, draw) = {
            let cache = self.cache.as_ref().unwrap();
            let draw = if !ac_mode {
                let f = &circ.frames[k];
                Draw {
                    v: f.v.clone(),
                    wi: f.w.clone(),
                    ph: cache.phase.get(k).cloned().unwrap_or_default(),
                    cs: f.c.clone(),
                    ac: None,
                }
            } else {
                let f = &circ.ac[k];
                let (s, c) = theta.sin_cos();
                let inst = |z: &[f32; 2]| z[0] * c - z[1] * s;
                let q = |z: &[f32; 2]| z[0] * s + z[1] * c;
                Draw {
                    v: f.v.iter().map(inst).collect(),
                    wi: f.w.iter().map(inst).collect(),
                    ph: f.w.iter().map(|z| 1.2 * q(z) / cache.imax).collect(),
                    cs: f
                        .c
                        .iter()
                        .map(|z| CompSt {
                            v: inst(&z[0]),
                            i: inst(&z[1]),
                            p: inst(&z[0]) * inst(&z[1]),
                            ..Default::default()
                        })
                        .collect(),
                    ac: Some(k),
                }
            };
            (cache.vmax, cache.imax, cache.p_global_max, draw)
        };
        let lay = &circ.layout;
        let stat = r.kind == omp::model::StudyKind::Static;
        let has_dig = has_digital_logic(circ);

        // Compute top KPI metrics at the active playhead
        let frame_vmax = max_abs(draw.v.iter().copied()) as f64;
        let frame_imax = max_abs(draw.wi.iter().copied()) as f64;
        let mut total_loss_w = 0.0f64;
        let mut lossy_count = 0usize;
        let mut sw_total = 0usize;
        let mut sw_on = 0usize;
        let mut dev_rows: Vec<(usize, String, String, f64, bool)> = Vec::new();
        for (ci, g) in lay.comps.iter().enumerate() {
            if g.kind == "el_ground" || is_ctrl(&g.kind) {
                continue;
            }
            let lossy = is_lossy_kind(&g.kind);
            let p_val = if let Some(ac_i) = draw.ac {
                let z = circ.ac[ac_i].c.get(ci).copied().unwrap_or_default();
                0.5 * (z[0][0] as f64 * z[1][0] as f64 + z[0][1] as f64 * z[1][1] as f64)
            } else {
                draw.cs.get(ci).map_or(0.0, |s| s.p as f64)
            };
            if lossy {
                lossy_count += 1;
                if p_val > 0.0 {
                    total_loss_w += p_val;
                }
            }
            if matches!(
                g.kind.as_str(),
                "el_mosfet" | "el_igbt" | "el_switch" | "el_diode" | "el_nmos" | "el_pmos" | "el_npn" | "el_pnp"
            ) {
                sw_total += 1;
                if !ac_mode && draw.cs.get(ci).is_some_and(|s| s.on != 0) {
                    sw_on += 1;
                }
            }
            dev_rows.push((ci, g.name.clone(), g.kind.trim_start_matches("el_").to_string(), p_val, lossy));
        }

        let schem_sub = if ac_mode {
            format!("{} · f = {}", r.case_name, fmt_unit(u_hz.v(circ.ac[k].f), &u_hz.shown))
        } else if r.kind == omp::model::StudyKind::DcSweep {
            let sw_name = if circ.sweep_name.is_empty() { "sweep" } else { circ.sweep_name.as_str() };
            let sw_sel = UnitSel::get(&ui_ctx, &circ.sweep_unit);
            let sec =
                if circ.sweep_secondary.is_empty() { String::new() } else { format!(" · {}", circ.sweep_secondary) };
            format!("{} · {sw_name} = {}{sec}", r.case_name, fmt_unit(sw_sel.v(circ.frames[k].t), &sw_sel.shown))
        } else if stat {
            format!("{} · DC operating point ({})", r.case_name, if k == 0 { "initial" } else { "equilibrium" })
        } else {
            let tf = viewkit::TimeFormat::for_span(
                circ.frames.first().map_or(0.0, |f| f.t),
                circ.frames.last().map_or(0.0, |f| f.t),
                circ.frames.len(),
            );
            format!("{} · t = {}", r.case_name, tf.fmt_with_unit(circ.frames[k].t))
        };

        let page_h = ui.available_height();
        let egui_ctx = ui.ctx().clone();
        let show_schematic = viewer_layout::is_visible(&egui_ctx, "circuit", "schematic", true);
        let show_losses = viewer_layout::is_visible(&egui_ctx, "circuit", "losses", true);
        let show_plots = viewer_layout::is_visible(&egui_ctx, "circuit", "plots", true);
        self.panel = show_plots;
        egui::Frame::new()
            .fill(theme::page_fill(dark))
            .inner_margin(egui::Margin::same(12))
            .show(ui, |ui| {
                egui::ScrollArea::vertical().id_salt("circuit_dash_scroll").show(ui, |ui| {
                    let avail_w = ui.available_width().max(260.0);
                    let gap = 10.0;

                    // ---------------------------------------------------- KPI strip
                    let v_peak_note = format!("run peak {}", fmt_unit(u_vol.v(cache_vmax as f64), &u_vol.shown));
                    let i_peak_note = format!("run peak {}", fmt_unit(u_cur.v(cache_imax as f64), &u_cur.shown));
                    let loss_note = if lossy_count > 0 {
                        format!("{lossy_count} lossy devices")
                    } else {
                        "at playhead".to_string()
                    };
                    let extra_note: String;
                    let timed = r.kind == omp::model::StudyKind::Transient;
                    let now = |a: &'static str, b: &'static str| if timed { a } else { b };
                    let mut kpis: Vec<viewkit::KpiItem<'_>> = vec![
                        viewkit::KpiItem::new(
                            now("Max node voltage now", "Max node voltage"),
                            viewkit::fmt_live(u_vol.v(frame_vmax), u_vol.v(cache_vmax as f64)),
                            &u_vol.shown,
                        )
                        .with_note(&v_peak_note, None),
                        viewkit::KpiItem::new(
                            now("Max branch current now", "Max branch current"),
                            viewkit::fmt_live(u_cur.v(frame_imax), u_cur.v(cache_imax as f64)),
                            &u_cur.shown,
                        )
                        .with_note(&i_peak_note, None),
                        viewkit::KpiItem::new(now("Device loss now", "Device loss"), viewkit::fmt_live(u_pwr.v(total_loss_w), 0.0), &u_pwr.shown)
                            .with_note(&loss_note, None),
                    ];
                    if ac_mode {
                        extra_note = format!("{} sweep points", circ.ac.len());
                        kpis.push(
                            viewkit::KpiItem::new("Frequency", fmt2(u_hz.v(circ.ac[k].f)), &u_hz.shown)
                                .with_note(&extra_note, None),
                        );
                    } else if sw_total > 0 {
                        extra_note = "conducting at playhead".to_string();
                        kpis.push(
                            viewkit::KpiItem::new(now("Switches on now", "Switches on"), format!("{sw_on} / {sw_total}"), "")
                                .with_note(&extra_note, (sw_on > 0).then(|| theme::success(dark))),
                        );
                    } else {
                        let n_active = lay.comps.iter().filter(|g| g.kind != "el_ground").count();
                        extra_note = if stat {
                            if k == 0 { "initial state".into() } else { "equilibrium".into() }
                        } else {
                            format!("{} nodes", draw.v.len())
                        };
                        kpis.push(
                            viewkit::KpiItem::new("Components", format!("{n_active}"), "")
                                .with_note(&extra_note, None),
                        );
                    }
                    viewkit::kpi_strip(ui, &kpis);
                    ui.add_space(4.0);

                    // ---------------------------------------------------- Row 1: Schematic + Device power/loss
                    let base_schem_h = if show_plots {
                        (page_h * 0.36).clamp(190.0, 360.0)
                    } else {
                        (page_h - 140.0).clamp(320.0, 620.0)
                    };
                    let schem_h = viewer_layout::scaled_height(&egui_ctx, "circuit", "row1", base_schem_h, 160.0, 720.0);

                    let paint_schematic_card = |this: &mut Self, ui: &mut egui::Ui, card_w: f32| {
                        let mut fit_req = false;
                        let mut next_dots = this.dots;
                        let mut next_heat = this.heat;
                        let mut next_labels = this.labels;
                        let mut next_values = this.values;
                        let mut next_logic = this.logic_levels;
                        let mut next_panel = this.panel;
                        ui.vertical(|ui| {
                            ui.set_width(card_w);
                            ui.set_max_width(card_w);
                            viewkit::viz_card(
                                ui,
                                "Schematic",
                                Some(&schem_sub),
                                |ui| {
                                    ui.spacing_mut().item_spacing.x = 4.0;
                                    if viewkit::fit_button(ui)
                                        .on_hover_text("Fit the schematic to the card (or double-click)")
                                        .clicked()
                                    {
                                        fit_req = true;
                                    }
                                    viewkit::toggle_chip(ui, &mut next_values, "Values", "Voltage and current next to the parts");
                                    viewkit::toggle_chip(ui, &mut next_labels, "Labels", "Names of the parts");
                                    viewkit::toggle_chip(ui, &mut next_heat, "Heat", "Glow of the lossy devices");
                                    viewkit::toggle_chip(ui, &mut next_dots, "Dots", "Dots moving with the current");
                                    if has_dig && !ac_mode {
                                        viewkit::toggle_chip(ui, &mut next_logic, "Logic", "Color the wires by logic level");
                                    }
                                    viewkit::toggle_chip(ui, &mut next_panel, "Plots", "Plots of the checked quantities below the schematic");
                                },
                                |ui| {
                                    let auto_vr = if this.scale_cfg.global_range {
                                        cache_vmax
                                    } else {
                                        max_abs(draw.v.iter().copied()).max(1e-9)
                                    };
                                    let (v_lo, v_hi) = if this.scale_cfg.manual
                                        && this.scale_cfg.min < this.scale_cfg.max
                                        && this.scale_cfg.min.is_finite()
                                        && this.scale_cfg.max.is_finite()
                                    {
                                        (this.scale_cfg.min as f32, this.scale_cfg.max as f32)
                                    } else {
                                        (-auto_vr, auto_vr)
                                    };
                                    let cmap =
                                        if this.scale_cfg.auto_cmap { Colormap::Diverging } else { this.scale_cfg.cmap };
                                    let log_scale = this.scale_cfg.log_scale;
                                    let logic_on = this.logic_levels && !ac_mode && has_dig;
                                    let (v_il, v_ih) = if let Some(lm) = &circ.logic_meta {
                                        let span = lm.vdd - lm.vss;
                                        ((lm.vss + lm.vil_frac * span) as f32, (lm.vss + lm.vih_frac * span) as f32)
                                    } else {
                                        (0.3 * auto_vr, 0.7 * auto_vr)
                                    };
                                    let logic_lo_col = theme::info(dark);
                                    let logic_hi_col = theme::success(dark);
                                    let logic_x_col = theme::warn(dark);
                                    let cm = move |v: f32| -> Color32 {
                                        if logic_on {
                                            return if v < v_il {
                                                logic_lo_col
                                            } else if v > v_ih {
                                                logic_hi_col
                                            } else {
                                                logic_x_col
                                            };
                                        }
                                        let t = if log_scale {
                                            let lo_p = v_lo.abs().max(1e-6).ln();
                                            let hi_p = v_hi.abs().max(v_lo.abs() * 1.1).max(1e-5).ln();
                                            let lv = v.abs().max(1e-6).ln();
                                            ((lv - lo_p) / (hi_p - lo_p).max(1e-6)).clamp(0.0, 1.0) as f64
                                        } else {
                                            ((v - v_lo) / (v_hi - v_lo).max(1e-12)).clamp(0.0, 1.0) as f64
                                        };
                                        // weight of the pale middle of the signed map (0 V)
                                        let zero = if cmap == Colormap::Diverging { 1.0 - (2.0 * t - 1.0).abs() } else { 0.0 };
                                        let t = if cmap == Colormap::Diverging { 0.08 + 0.84 * t } else { t };
                                        let c = cmap.eval(t);
                                        let col = Color32::from_rgb(c[0], c[1], c[2]);
                                        if dark { col } else { mix(col, Color32::from_gray(96), (zero * zero) as f32 * 0.75) }
                                    };

                                    let canvas_w = ui.available_width().max(180.0);
                                    let (resp, painter) =
                                        ui.allocate_painter(Vec2::new(canvas_w, schem_h), Sense::click_and_drag());
                                    let rect = resp.rect;
                                    let (bg, tc, wall) = viewkit::theme(dark);
                                    painter.rect_filled(rect, CornerRadius::same(theme::r_sm()), bg);
                                    let fitting = !this.cam.fitted;
                                    let (fit_lo, fit_hi) = this.label_box.unwrap_or((lay.lo, lay.hi));
                                    this.cam.handle(ui, &resp, fit_lo, fit_hi, 112.0);
                                    let (zoom, pan, origin) = (this.cam.zoom, this.cam.pan, rect.min);
                                    let to = move |p: [f32; 2]| -> Pos2 { origin + pan + Vec2::new(p[0], p[1]) * zoom };
                                    let painter = painter.with_clip_rect(rect);
                                    let pointer = resp.hover_pos();
                                    let font = FontId::proportional((11.5 * zoom.sqrt()).clamp(theme::FONT_MIN, 15.0));
                                    let small = FontId::proportional((10.5 * zoom.sqrt()).clamp(theme::FONT_MIN, 13.0));
                                    let lw = (2.2 * zoom.sqrt()).clamp(1.6, 4.0);
                                    let mut tips: Vec<(f32, String)> = vec![];
                                    let mut hit_comp: Option<usize> = None;
                                    let mut hit_d = f32::INFINITY;

                                    // wires
                                    let mut ends: std::collections::HashMap<(usize, usize), usize> =
                                        std::collections::HashMap::new();
                                    for w in &lay.wires {
                                        *ends.entry(w.a).or_default() += 1;
                                        *ends.entry(w.b).or_default() += 1;
                                    }
                                    let signal_col = theme::domain_color(omp::library::Domain::Signal, dark);
                                    for (wi, w) in lay.wires.iter().enumerate() {
                                        let pts: Vec<Pos2> = w.pts.iter().map(|p| to(*p)).collect();
                                        if w.node < 0 {
                                            for s in Shape::dashed_line(
                                                &pts,
                                                Stroke::new((1.2 * zoom.sqrt()).max(1.0), signal_col),
                                                6.0,
                                                4.0,
                                            ) {
                                                painter.add(s);
                                            }
                                            continue;
                                        }
                                        let v = draw.v.get(w.node as usize).copied().unwrap_or(0.0);
                                        let col = cm(v);
                                        let casing = if dark {
                                            Color32::from_black_alpha(140)
                                        } else {
                                            Color32::from_black_alpha(110)
                                        };
                                        painter.add(Shape::line(pts.clone(), Stroke::new(lw + 2.0, casing)));
                                        painter.add(Shape::line(pts.clone(), Stroke::new(lw, col)));
                                        let d = poly_dist(pointer.unwrap_or(Pos2::new(-1e5, -1e5)), &pts);
                                        if d < 6.0 {
                                            let i = draw.wi.get(wi).copied().unwrap_or(0.0);
                                            let txt = if let Some(a) = draw.ac.map(|a| &circ.ac[a]) {
                                                let zv = a.v.get(w.node as usize).copied().unwrap_or([0.0; 2]);
                                                let zi = a.w.get(wi).copied().unwrap_or([0.0; 2]);
                                                format!(
                                                    "wire {} – {}  (node {})\nV = {}\nI = {}",
                                                    lay.comps[w.a.0].name,
                                                    lay.comps[w.b.0].name,
                                                    w.node,
                                                    phasor_text(
                                                        [(zv[0] as f64 * u_vol.a) as f32, (zv[1] as f64 * u_vol.a) as f32],
                                                        &u_vol.shown
                                                    ),
                                                    phasor_text(
                                                        [(zi[0] as f64 * u_cur.a) as f32, (zi[1] as f64 * u_cur.a) as f32],
                                                        &u_cur.shown
                                                    ),
                                                )
                                            } else {
                                                format!(
                                                    "wire {} – {}  (node {})\nV = {}\nI = {}",
                                                    lay.comps[w.a.0].name,
                                                    lay.comps[w.b.0].name,
                                                    w.node,
                                                    fmt_unit(u_vol.v(v as f64), &u_vol.shown),
                                                    fmt_unit(u_cur.v(i as f64), &u_cur.shown),
                                                )
                                            };
                                            tips.push((d + 4.0, txt));
                                        }
                                        // moving dots
                                        if this.dots && pts.len() >= 2 {
                                            let len = poly_len(&pts);
                                            let gap_px = (DOT_GAP * zoom).max(10.0);
                                            let n = (len / gap_px).floor() as i32;
                                            let i = draw.wi.get(wi).copied().unwrap_or(0.0);
                                            let a = (i.abs() / cache_imax).sqrt().min(1.0);
                                            if n >= 1 && (a > 0.03 || draw.ac.is_some()) {
                                                let off = draw.ph.get(wi).copied().unwrap_or(0.0);
                                                let strength = if let Some(ac) = draw.ac {
                                                    (cache_imax.recip()
                                                        * circ.ac[ac]
                                                            .w
                                                            .get(wi)
                                                            .map(|z| z[0].hypot(z[1]))
                                                            .unwrap_or(0.0))
                                                    .sqrt()
                                                    .min(1.0)
                                                } else {
                                                    a
                                                };
                                                if strength > 0.03 {
                                                    let rad = (1.3 + 1.1 * strength) * zoom.sqrt();
                                                    let dc =
                                                        theme::ink_primary(dark).gamma_multiply(0.45 + 0.55 * strength);
                                                    for j in 0..=n {
                                                        let s = (j as f32 + off.rem_euclid(1.0)) * gap_px;
                                                        if s < 0.0 || s > len {
                                                            continue;
                                                        }
                                                        let (p, _) = along(&pts, s);
                                                        painter.circle_filled(p, rad, dc);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    // junctions
                                    for (key, n) in &ends {
                                        if *n >= 2 {
                                            let g = &lay.comps[key.0];
                                            if let Some(p) = g.pins.get(key.1) {
                                                let v = comp_main_node_v(g, &draw, key.1);
                                                painter.circle_filled(
                                                    to(p.pos),
                                                    (2.6 + 0.8 * (*n as f32 - 2.0).min(2.0)) * zoom.sqrt(),
                                                    cm(v),
                                                );
                                            }
                                        }
                                    }

                                    // components
                                    let ctx = Ctx {
                                        painter: &painter,
                                        zoom,
                                        dark,
                                        tc,
                                        wall,
                                        lw,
                                        font: font.clone(),
                                        small: small.clone(),
                                    };
                                    let mut labels: Vec<usize> = vec![];
                                    for (ci, g) in lay.comps.iter().enumerate() {
                                        let st = draw.cs.get(ci).cloned().unwrap_or_default();
                                        let heat = if this.heat && cache_p_global_max > 0.0 && is_lossy_kind(&g.kind) {
                                            (st.p.abs() / cache_p_global_max).clamp(0.0, 1.0)
                                        } else {
                                            0.0
                                        };
                                        draw_glyph(&ctx, g, &st, &to, &draw, &cm, heat, ac_mode);
                                        let c = to(g.pos);
                                        let half = Vec2::new(g.size[0], g.size[1]) * 0.5 * zoom;
                                        let hit = Rect::from_center_size(c, half * 2.0);
                                        if this.sel == Some(ci) {
                                            painter.rect_stroke(
                                                hit.expand(2.0),
                                                CornerRadius::same(6),
                                                Stroke::new(1.8, theme::iface_active(dark)),
                                                StrokeKind::Outside,
                                            );
                                        }
                                        if let Some(p) = pointer
                                            && hit.contains(p)
                                        {
                                            let d = (p - c).length();
                                            if d < hit_d {
                                                hit_d = d;
                                                hit_comp = Some(ci);
                                            }
                                        }
                                        if this.labels && g.kind != "el_ground" {
                                            labels.push(ci);
                                        }
                                    }
                                    if !labels.is_empty() {
                                        let boxes: Vec<Rect> = lay
                                            .comps
                                            .iter()
                                            .map(|g| Rect::from_center_size(to(g.pos), Vec2::new(g.size[0], g.size[1]) * zoom))
                                            .collect();
                                        let wires: Vec<[Pos2; 2]> = lay
                                            .wires
                                            .iter()
                                            .flat_map(|w| w.pts.windows(2).map(|p| [to(p[0]), to(p[1])]))
                                            .collect();
                                        let mut placed: Vec<Rect> = vec![];
                                        for ci in labels {
                                            let g = &lay.comps[ci];
                                            let st = draw.cs.get(ci).cloned().unwrap_or_default();
                                            let (galley, cands) = label(
                                                &ctx,
                                                g,
                                                &st,
                                                this.values,
                                                &to,
                                                ac_mode,
                                                draw.ac.map(|a| &circ.ac[a].c[ci]),
                                                &u_vol,
                                                &u_cur,
                                                &u_pwr,
                                            );
                                            let r = place_label(&cands, &placed, &boxes, ci, &wires);
                                            painter.rect_filled(r.expand(2.0), CornerRadius::same(3), theme::scrim_fill(dark));
                                            painter.galley(r.min, galley, ctx.tc);
                                            placed.push(r);
                                        }
                                        // labels keep their size on screen: after a fit that cuts one off, fit
                                        // once more with their extents in the layout bounds
                                        let free = Rect::from_min_max(rect.min, rect.max - Vec2::new(112.0, 0.0));
                                        if fitting && this.label_box.is_none() && placed.iter().any(|r| !free.contains_rect(*r))
                                        {
                                            let (mut lo, mut hi) = (lay.lo, lay.hi);
                                            for r in &placed {
                                                let a = (r.min - origin - pan) / zoom;
                                                let b = (r.max - origin - pan) / zoom;
                                                lo = [lo[0].min(a.x), lo[1].min(a.y)];
                                                hi = [hi[0].max(b.x), hi[1].max(b.y)];
                                            }
                                            this.label_box = Some((lo, hi));
                                            this.cam.fitted = false;
                                            ui.ctx().request_repaint();
                                        }
                                    }
                                    if let Some(ci) = hit_comp {
                                        let g = &lay.comps[ci];
                                        let st = draw.cs.get(ci).cloned().unwrap_or_default();
                                        tips.push((0.0, comp_tip(&ui_ctx, r, circ, g, ci, &st, k, draw.ac)));
                                        if resp.clicked() {
                                            this.sel = Some(ci);
                                        }
                                    } else if resp.clicked() && tips.is_empty() {
                                        this.sel = None;
                                    }

                                    if logic_on {
                                        logic_legend(&painter, rect, v_il, v_ih, &u_vol, dark, tc);
                                    } else {
                                        let leg_title = format!("node V [{}]", u_vol.shown);
                                        let lo_disp = u_vol.v(v_lo as f64) as f32;
                                        let hi_disp = u_vol.v(v_hi as f64) as f32;
                                        let cm_disp = |vd: f32| {
                                            let raw = if u_vol.a.abs() > 1e-18 {
                                                ((vd as f64 - u_vol.b) / u_vol.a) as f32
                                            } else {
                                                vd
                                            };
                                            cm(raw)
                                        };
                                        if viewkit::legend_interactive(
                                            ui,
                                            &painter,
                                            rect,
                                            ui.make_persistent_id(("circ_legend", case)),
                                            &leg_title,
                                            lo_disp,
                                            hi_disp,
                                            &mut this.scale_cfg,
                                            &cm_disp,
                                        ) {
                                            this.cmap = if this.scale_cfg.auto_cmap {
                                                Colormap::Diverging
                                            } else {
                                                this.scale_cfg.cmap
                                            };
                                            this.global_range = this.scale_cfg.global_range;
                                        }
                                    }
                                    let _ = &u_tmp;
                                    if let (Some(p), Some((_, t))) = (
                                        pointer,
                                        tips.iter()
                                            .min_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)),
                                    ) {
                                        tip(&painter, rect, p, t, dark);
                                    }
                                },
                            );
                        });
                        if fit_req {
                            this.cam.fitted = false;
                        }
                        this.dots = next_dots;
                        this.heat = next_heat;
                        this.labels = next_labels;
                        this.values = next_values;
                        this.logic_levels = next_logic;
                        if next_panel != this.panel {
                            viewer_layout::set_visible(&egui_ctx, "circuit", "plots", next_panel);
                        }
                        this.panel = next_panel;
                    };

                    let sel_snap = self.sel;
                    let mut loss_all_val = self.loss_all;
                    let mut loss_clicked_sel: Option<usize> = None;
                    let paint_loss_card = |ui: &mut egui::Ui, card_w: f32, loss_all: &mut bool, clicked_sel: &mut Option<usize>| {
                        let loss_sub = format!("at playhead [{}]", u_pwr.shown);
                        let mut next_loss_all = *loss_all;
                        let cur_loss_all = *loss_all;
                        ui.vertical(|ui| {
                            ui.set_width(card_w);
                            ui.set_max_width(card_w);
                            viewkit::viz_card(
                                ui,
                                "Device power & loss",
                                Some(&loss_sub),
                                |ui| {
                                    ui.spacing_mut().item_spacing.x = 4.0;
                                    viewkit::segmented(ui, &mut next_loss_all, &[(true, "All"), (false, "Lossy")]);
                                },
                                |ui| {
                                    let mut shown: Vec<&(usize, String, String, f64, bool)> = dev_rows
                                        .iter()
                                        .filter(|r| cur_loss_all || r.4)
                                        .collect();
                                    if shown.is_empty() && !cur_loss_all {
                                        shown = dev_rows.iter().collect();
                                    }
                                    shown.sort_by(|a, b| {
                                        b.3.abs()
                                            .partial_cmp(&a.3.abs())
                                            .unwrap_or(std::cmp::Ordering::Equal)
                                            .then_with(|| a.1.cmp(&b.1))
                                    });
                                    let max_p = shown.iter().map(|r| r.3.abs()).fold(0.0f64, f64::max).max(1e-12);
                                    egui::ScrollArea::vertical()
                                        .id_salt("circ_loss_bars")
                                        .max_height(schem_h)
                                        .show(ui, |ui| {
                                            ui.set_min_height(schem_h);
                                            if shown.is_empty() {
                                                ui.label(
                                                    RichText::new("No power-dissipating devices in this circuit.")
                                                        .small()
                                                        .color(theme::ink_muted(dark)),
                                                );
                                            } else {
                                                let row_w = ui.available_width().max(180.0);
                                                let lbl_w = (row_w * 0.34).clamp(72.0, 128.0);
                                                let val_w = 74.0;
                                                let bar_w = (row_w - lbl_w - val_w - 16.0).max(40.0);
                                                for (idx, row) in shown.iter().take(16).enumerate() {
                                                    let (ci, name, kind, p_val, is_lossy) = (row.0, &row.1, &row.2, row.3, row.4);
                                                    let is_sel = sel_snap == Some(ci);
                                                    let frac = (p_val.abs() / max_p).clamp(0.0, 1.0) as f32;
                                                    let (rect, resp) = ui.allocate_exact_size(
                                                        Vec2::new(row_w, 22.0),
                                                        Sense::click(),
                                                    );
                                                    if resp.clicked() {
                                                        *clicked_sel = Some(ci);
                                                    }
                                                    let painter = ui.painter();
                                                    if is_sel {
                                                        painter.rect_filled(
                                                            rect,
                                                            CornerRadius::same(theme::r_sm()),
                                                            theme::sel_bg(dark),
                                                        );
                                                    } else if resp.hovered() {
                                                        painter.rect_filled(
                                                            rect,
                                                            CornerRadius::same(theme::r_sm()),
                                                            theme::hover_fill(dark),
                                                        );
                                                    }
                                                    let name_col = if is_sel {
                                                        theme::ink_primary(dark)
                                                    } else {
                                                        theme::ink_secondary(dark)
                                                    };
                                                    let lbl_clip = painter.with_clip_rect(Rect::from_min_size(
                                                        rect.min,
                                                        Vec2::new(lbl_w, rect.height()),
                                                    ));
                                                    lbl_clip.text(
                                                        Pos2::new(rect.left() + 4.0, rect.center().y),
                                                        Align2::LEFT_CENTER,
                                                        name,
                                                        if is_sel {
                                                            theme::font_semibold(11.5)
                                                        } else {
                                                            FontId::proportional(11.5)
                                                        },
                                                        name_col,
                                                    );

                                                    // Bar track + filled bar
                                                    let track = Rect::from_min_size(
                                                        Pos2::new(rect.left() + lbl_w + 6.0, rect.center().y - 5.0),
                                                        Vec2::new(bar_w, 10.0),
                                                    );
                                                    painter.rect_filled(
                                                        track,
                                                        CornerRadius::same(theme::r_sm()),
                                                        theme::well_fill(dark),
                                                    );
                                                    let fill_w = (bar_w * frac).max(if p_val.abs() > 1e-12 { 3.0 } else { 0.0 });
                                                    if fill_w > 0.0 {
                                                        let bar_col = if p_val < -1e-12 {
                                                            theme::series_line(2, dark)
                                                        } else if is_lossy {
                                                            theme::series_line(1, dark)
                                                        } else {
                                                            theme::series_line(idx % 8, dark)
                                                        };
                                                        let fill_r = Rect::from_min_size(track.min, Vec2::new(fill_w, 10.0));
                                                        painter.rect_filled(
                                                            fill_r,
                                                            CornerRadius::same(theme::r_sm()),
                                                            bar_col,
                                                        );
                                                    }

                                                    // Right-aligned monospace power readout
                                                    let val_txt = fmt_unit(u_pwr.v(p_val), &u_pwr.shown);
                                                    painter.text(
                                                        Pos2::new(rect.right() - 4.0, rect.center().y),
                                                        Align2::RIGHT_CENTER,
                                                        val_txt,
                                                        FontId::monospace(11.0),
                                                        theme::ink_primary(dark),
                                                    );
                                                    resp.on_hover_text(format!(
                                                        "{name} ({kind}): {} ({})\nClick to select on schematic",
                                                        fmt_unit(u_pwr.v(p_val), &u_pwr.shown),
                                                        if p_val < -1e-9 { "delivers" } else { "absorbs" }
                                                    ));
                                                }
                                            }

                                            // Conducting semiconductor pills below the power bars
                                            if !ac_mode && sw_total > 0 {
                                                ui.add_space(6.0);
                                                let sep = ui.available_rect_before_wrap();
                                                ui.painter().hline(
                                                    sep.x_range(),
                                                    sep.top(),
                                                    Stroke::new(1.0, theme::border_subtle(dark)),
                                                );
                                                ui.add_space(6.0);
                                                ui.label(
                                                    theme::semibold("Switch states")
                                                        .size(11.5)
                                                        .color(theme::ink_secondary(dark)),
                                                );
                                                ui.add_space(3.0);
                                                ui.horizontal_wrapped(|ui| {
                                                    ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
                                                    for (ci, g) in lay.comps.iter().enumerate() {
                                                        if !matches!(
                                                            g.kind.as_str(),
                                                            "el_mosfet"
                                                                | "el_igbt"
                                                                | "el_switch"
                                                                | "el_diode"
                                                                | "el_nmos"
                                                                | "el_pmos"
                                                                | "el_npn"
                                                                | "el_pnp"
                                                        ) {
                                                            continue;
                                                        }
                                                        let Some(st) = draw.cs.get(ci) else { continue };
                                                        let (lbl, active) = match g.kind.as_str() {
                                                            "el_mosfet" | "el_igbt" | "el_switch" | "el_diode" => {
                                                                match st.on {
                                                                    0 => ("OFF", false),
                                                                    1 => ("ON", true),
                                                                    2 => ("DIODE", true),
                                                                    _ => ("ON+D", true),
                                                                }
                                                            }
                                                            _ => {
                                                                if st.on & 1 != 0 {
                                                                    ("ON", true)
                                                                } else {
                                                                    ("OFF", false)
                                                                }
                                                            }
                                                        };
                                                        let dot_col = if active {
                                                            theme::success(dark)
                                                        } else {
                                                            theme::ink_muted(dark)
                                                        };
                                                        egui::Frame::new()
                                                            .fill(theme::panel_alt_fill(dark))
                                                            .stroke(Stroke::new(1.0, theme::border_subtle(dark)))
                                                            .corner_radius(theme::r_sm())
                                                            .inner_margin(egui::Margin::symmetric(6, 2))
                                                            .show(ui, |ui| {
                                                                ui.horizontal(|ui| {
                                                                    ui.spacing_mut().item_spacing.x = 4.0;
                                                                    let (dr, _) = ui.allocate_exact_size(
                                                                        Vec2::splat(8.0),
                                                                        Sense::hover(),
                                                                    );
                                                                    ui.painter().circle_filled(dr.center(), 3.5, dot_col);
                                                                    ui.label(
                                                                        RichText::new(format!("{}: {lbl}", g.name))
                                                                            .monospace()
                                                                            .size(11.0)
                                                                            .color(if active {
                                                                                theme::ink_primary(dark)
                                                                            } else {
                                                                                theme::ink_muted(dark)
                                                                            }),
                                                                    );
                                                                });
                                                            });
                                                    }
                                                });
                                            }
                                        });
                                },
                            );
                        });
                        *loss_all = next_loss_all;
                    };

                    viewer_layout::split_horizontal(
                        ui,
                        "circuit",
                        "row1",
                        avail_w,
                        760.0,
                        0.60,
                        320.0,
                        240.0,
                        show_schematic,
                        show_losses,
                        |ui, wl| paint_schematic_card(self, ui, wl),
                        |ui, wr| paint_loss_card(ui, wr, &mut loss_all_val, &mut loss_clicked_sel),
                    );
                    self.loss_all = loss_all_val;
                    if let Some(ci) = loss_clicked_sel {
                        self.sel = Some(ci);
                    }
                    if show_schematic || show_losses {
                        viewer_layout::resize_height_handle(ui, "circuit", "row1", schem_h, base_schem_h, 160.0, 720.0);
                    }

                    // ---------------------------------------------------- Row 2: Waveforms / Analysis cards
                    if show_plots {
                        ui.add_space(gap);
                        let base_panel_h = if ac_mode {
                            (page_h * 0.42).clamp(240.0, 420.0)
                        } else if stat {
                            (page_h * 0.32).clamp(170.0, 290.0)
                        } else {
                            (page_h * 0.34).clamp(180.0, 300.0)
                        };
                        let panel_h = viewer_layout::scaled_height(&egui_ctx, "circuit", "row2", base_panel_h, 160.0, 720.0);
                        self.bottom_panel(ui, case, r, circ, k, theta, panel_h);
                        viewer_layout::resize_height_handle(ui, "circuit", "row2", panel_h, base_panel_h, 160.0, 720.0);
                    }
                });
            });
    }

    /// Bottom dashboard row: checked quantities rendered as 2-column `chart_card`s (Currents &
    /// Voltages, or DC sweep transfer curves) or `viz_card`s (RMS/ripple/THD readouts, phasors,
    /// AC Bode / Nyquist, or static DC operating point).
    fn bottom_panel(
        &mut self,
        ui: &mut egui::Ui,
        case: usize,
        r: &CaseResult,
        circ: &CircuitViz,
        k: usize,
        theta: f32,
        h: f32,
    ) {
        let nc = circ.layout.comps.len();
        let ac_mode = circ.frames.is_empty();
        // AC plots (Bode, Nyquist, phasors) show every checked quantity; the others follow the plot controls
        let items: Vec<(usize, String)> = if ac_mode {
            self.qs.items().iter().filter(|(c, _)| *c < nc).cloned().collect()
        } else {
            self.qs.plotted(self.sel).into_iter().filter(|(c, _)| *c < nc).collect()
        };
        let sel_name = self.sel.and_then(|c| circ.layout.comps.get(c)).map(|g| g.name.clone());
        let dark = ui.visuals().dark_mode;
        let colors: Vec<Color32> = items.iter().map(|(c, k)| self.qs.color(*c, k, dark)).collect();
        let each = self.qs.each;
        let label = |ci: usize, key: &str| -> (String, Qty) {
            let q = qty_info(r, circ, ci, key).unwrap_or_else(|| Qty::new(key, key, ""));
            (format!("{}: {}", circ.layout.comps[ci].name, q.name), q)
        };
        let avail_w = ui.available_width().max(260.0);
        let gap = 10.0;
        let wide = avail_w >= 760.0;

        if items.is_empty() && (ac_mode || r.kind == omp::model::StudyKind::Static) {
            let sel = self.sel;
            super::mech_view::no_quantities_state(ui, &mut self.qs, || {
                sel.into_iter()
                    .chain(0..nc)
                    .filter(|c| *c < nc)
                    .map(|c| (c, if ac_mode { ac_qtys(r, circ, c) } else { qtys(r, circ, c) }))
                    .collect()
            });
            return;
        }

        if r.kind == omp::model::StudyKind::Static && !ac_mode {
            let rows: Vec<StatRow> = items
                .iter()
                .enumerate()
                .map(|(n, (ci, key))| {
                    let (l, q) = label(*ci, key);
                    StatRow {
                        label: l,
                        unit: q.unit,
                        vals: series(r, circ, *ci, key).iter().map(|p| p[1]).collect(),
                        color: colors[n],
                    }
                })
                .collect();
            viewkit::viz_card(
                ui,
                "DC operating point",
                Some("Initial vs equilibrium"),
                |ui| self.qs.plot_controls(ui, sel_name.as_deref()),
                |ui| {
                    viewkit::static_panel(ui, "circ_static", &["Initial", "Equilibrium"], &rows, h);
                },
            );
            return;
        }
        if r.kind == omp::model::StudyKind::DcSweep && !ac_mode {
            let x_name = if circ.sweep_name.is_empty() { "sweep" } else { circ.sweep_name.as_str() };
            let x_unit = circ.sweep_unit.as_str();
            ui.horizontal(|ui| self.qs.plot_controls(ui, sel_name.as_deref()));
            let traces: Vec<Trace> = items
                .iter()
                .enumerate()
                .map(|(n, (ci, key))| {
                    let (l, q) = label(*ci, key);
                    Trace { label: l, unit: q.unit, pts: series(r, circ, *ci, key), color: colors[n] }
                })
                .collect();
            let (sel, qs) = (self.sel, &mut self.qs);
            paint_trace_chart_cards(
                ui,
                "circ_dc_sweep",
                &traces,
                (x_name, x_unit),
                circ.frames.get(k).map(|f| f.t),
                avail_w,
                gap,
                wide,
                h,
                each,
                |ui| {
                    super::mech_view::no_quantities_state(ui, qs, || {
                        let n = circ.layout.comps.len();
                        sel.into_iter().chain(0..n).filter(|c| *c < n).map(|c| (c, qtys(r, circ, c))).collect()
                    });
                },
            );
            return;
        }

        let tabs: &[(PTab, &str)] = if ac_mode {
            &[(PTab::Bode, "Bode"), (PTab::Nyquist, "Nyquist"), (PTab::Phasors, "Phasors")]
        } else {
            &[(PTab::Traces, "Waveforms"), (PTab::Readouts, "RMS · ripple · THD"), (PTab::Phasors, "Phasors")]
        };
        if !tabs.iter().any(|t| t.0 == self.ptab) {
            self.ptab = tabs[0].0;
        }
        if ac_mode && !self.ref_init {
            self.ref_init = true;
            // Transfer function of the circuit against the voltage of the first source
            self.ref_sel = circ
                .layout
                .comps
                .iter()
                .position(|g| matches!(g.kind.as_str(), "el_vsource" | "el_pwm"))
                .map(|c| (c, false));
        }

        let sel_sub = self.sel.and_then(|c| circ.layout.comps.get(c)).map(|g| {
            format!("{} ({})", g.name, g.kind.trim_start_matches("el_"))
        });

        if ac_mode {
            let f_now = circ.ac.get(k).map(|a| a.f);
            let card_title = match self.ptab {
                PTab::Bode => "Frequency response (Bode)",
                PTab::Nyquist => "Nyquist locus",
                _ => "AC phasors",
            };
            let mut next_ptab = self.ptab;
            let mut next_ref = self.ref_sel;
            let cur_ptab = self.ptab;
            let cur_ref = self.ref_sel;
            viewkit::viz_card(
                ui,
                card_title,
                sel_sub.as_deref(),
                |ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    viewkit::segmented(ui, &mut next_ptab, tabs);
                    if matches!(next_ptab, PTab::Bode | PTab::Nyquist) {
                        ui.separator();
                        let cur = match next_ref {
                            Some((c, i)) if c < nc => {
                                format!("{} {}", circ.layout.comps[c].name, if i { "current" } else { "voltage" })
                            }
                            _ => "None (absolute)".to_string(),
                        };
                        egui::ComboBox::from_id_salt("circ_ref")
                            .selected_text(cur)
                            .width(150.0)
                            .show_ui(ui, |ui| {
                                if ui.selectable_label(next_ref.is_none(), "None (absolute)").clicked() {
                                    next_ref = None;
                                }
                                for (c, g) in circ
                                    .layout
                                    .comps
                                    .iter()
                                    .enumerate()
                                    .filter(|(_, g)| g.kind != "el_ground" && !is_ctrl(&g.kind))
                                {
                                    for (cur_flag, nm) in [(false, "voltage"), (true, "current")] {
                                        if ui
                                            .selectable_label(next_ref == Some((c, cur_flag)), format!("{} {nm}", g.name))
                                            .clicked()
                                        {
                                            next_ref = Some((c, cur_flag));
                                        }
                                    }
                                }
                            })
                            .response
                            .on_hover_text(
                                "Transfer function: every checked quantity divided by the reference signal (H = X / ref); absolute: the quantity itself",
                            );
                        ui.label(RichText::new("Ref").small().color(theme::ink_muted(dark)));
                    }
                },
                |ui| {
                    let curves = || -> Vec<FreqCurve> {
                        let f: Vec<f64> = circ.ac.iter().map(|a| a.f).collect();
                        let rz = cur_ref
                            .filter(|(c, _)| *c < nc)
                            .map(|(c, cur)| ac_series(r, circ, c, if cur { "i" } else { "v" }));
                        let mut out = vec![];
                        for (n, (ci, key)) in items.iter().enumerate() {
                            let z = ac_series(r, circ, *ci, key);
                            let mut l = label(*ci, key).0;
                            let z: Vec<[f64; 2]> = match &rz {
                                Some(rz) => {
                                    l += " / ref";
                                    z.iter().zip(rz).map(|(a, b)| cdiv(*a, *b)).collect()
                                }
                                None => z,
                            };
                            let (ff, zz): (Vec<f64>, Vec<[f64; 2]>) = f
                                .iter()
                                .zip(&z)
                                .filter(|(_, z)| z[0].is_finite() && z[1].is_finite())
                                .map(|(f, z)| (*f, *z))
                                .unzip();
                            out.push(FreqCurve { label: l, f: ff, z: zz, color: colors[n] });
                        }
                        out
                    };
                    match cur_ptab {
                        PTab::Bode => viewkit::bode(ui, "circ_bode", &curves(), f_now, h),
                        PTab::Nyquist => {
                            let cv = curves();
                            let mut uniq_units: Vec<String> = vec![];
                            for (c, key) in &items {
                                let u = label(*c, key).1.unit;
                                if !uniq_units.contains(&u) {
                                    uniq_units.push(u);
                                }
                            }
                            let unit = match cur_ref {
                                Some((_, ref_is_i)) => {
                                    let ref_u = if ref_is_i { "A" } else { "V" };
                                    if uniq_units.len() == 1 && uniq_units[0] == ref_u {
                                        String::new()
                                    } else if uniq_units.len() == 1 {
                                        match (uniq_units[0].as_str(), ref_u) {
                                            ("V", "A") => "Ω".into(),
                                            ("A", "V") => "S".into(),
                                            (u, rv) => format!("{u}/{rv}"),
                                        }
                                    } else {
                                        "mixed".into()
                                    }
                                }
                                None => {
                                    if uniq_units.len() == 1 {
                                        let u = &uniq_units[0];
                                        if u.is_empty() { "-".into() } else { u.clone() }
                                    } else if uniq_units.is_empty() {
                                        "-".into()
                                    } else {
                                        uniq_units.join(", ")
                                    }
                                }
                            };
                            viewkit::nyquist(
                                ui,
                                "circ_nyq",
                                &cv,
                                &unit,
                                f_now,
                                ui.available_width().min(h * 1.6),
                                h,
                            );
                        }
                        _ => {
                            let kk = k.min(circ.ac.len() - 1);
                            let ph: Vec<Phasor> = items
                                .iter()
                                .enumerate()
                                .filter(|(_, (ci, key))| {
                                    let qname = label(*ci, key).1.name;
                                    key != "z" && !qname.contains("impedance")
                                })
                                .filter_map(|(n, (ci, key))| {
                                    let (lbl, q) = label(*ci, key);
                                    let zs = ac_series(r, circ, *ci, key);
                                    let z = zs.get(kk).copied()?;
                                    Some(Phasor {
                                        tag: format!("{}", n + 1),
                                        label: lbl,
                                        unit: q.unit,
                                        z,
                                        color: colors[n],
                                    })
                                })
                                .collect();
                            viewkit::phasor_diagram(ui, h, &ph, Some(theta));
                        }
                    }
                },
            );
            self.ptab = next_ptab;
            self.ref_sel = next_ref;
            return;
        }

        // Transient bottom section: compact sub-mode bar + 2-column chart cards or analysis viz_card
        ui.add_space(2.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
            viewkit::segmented(ui, &mut self.ptab, tabs);
            if let Some(ref sub) = sel_sub {
                ui.separator();
                ui.label(RichText::new(sub).small().color(theme::ink_muted(dark)));
            }
            // every tab lists the plotted quantities, so the choice stays visible on all of them
            ui.separator();
            self.qs.plot_controls(ui, sel_name.as_deref());
        });
        ui.add_space(6.0);

        match self.ptab {
            PTab::Traces => {
                let traces: Vec<Trace> = items
                    .iter()
                    .enumerate()
                    .map(|(n, (ci, key))| {
                        let (l, q) = label(*ci, key);
                        Trace {
                            label: l,
                            unit: q.unit,
                            pts: series(r, circ, *ci, key),
                            color: colors[n],
                        }
                    })
                    .collect();
                let (sel, qs) = (self.sel, &mut self.qs);
                paint_trace_chart_cards(
                    ui,
                    "circ_trace",
                    &traces,
                    ("time", "s"),
                    circ.frames.get(k).map(|f| f.t),
                    avail_w,
                    gap,
                    wide,
                    h,
                    each,
                    |ui| {
                        super::mech_view::no_quantities_state(ui, qs, || {
                            let n = circ.layout.comps.len();
                            sel.into_iter().chain(0..n).filter(|c| *c < n).map(|c| (c, qtys(r, circ, c))).collect()
                        });
                    },
                );
            }
            PTab::Readouts => {
                let rows: Vec<EeRow> = items
                    .iter()
                    .enumerate()
                    .map(|(n, (ci, key))| {
                        let (l, q) = label(*ci, key);
                        let st = self.ee.get(&format!("{case}:{ci}:{key}:{}:-", circ.frames.len()), || {
                            let s = series(r, circ, *ci, key);
                            let (t, y): (Vec<f64>, Vec<f64>) = s.iter().map(|p| (p[0], p[1])).unzip();
                            viewkit::ee_stats(&t, &y, None)
                        });
                        EeRow { label: l, unit: q.unit, color: colors[n], st }
                    })
                    .collect();
                viewkit::viz_card(
                    ui,
                    "Periodic waveform readouts",
                    Some("RMS · mean · ripple · THD"),
                    |_| {},
                    |ui| {
                        viewkit::ee_table(ui, "circ_ee", &rows, h);
                    },
                );
            }
            _ => {
                // Fundamentals at the frequency of the first quantity, phases relative to it
                let mut f0: Option<f64> = None;
                let mut ph: Vec<Phasor> = vec![];
                let mut rot0 = 0.0;
                for (n, (ci, key)) in items.iter().enumerate() {
                    let (l, q) = label(*ci, key);
                    let hint = f0.map(|f| f.to_bits() as i64).unwrap_or(-1);
                    let st = self.ee.get(&format!("{case}:{ci}:{key}:{}:{hint}", circ.frames.len()), || {
                        let s = series(r, circ, *ci, key);
                        let (t, y): (Vec<f64>, Vec<f64>) = s.iter().map(|p| (p[0], p[1])).unzip();
                        viewkit::ee_stats(&t, &y, f0)
                    });
                    let Some(st) = st.filter(|s| s.f0.is_some() && s.amp1 > 0.0) else { continue };
                    if f0.is_none() {
                        f0 = st.f0;
                        rot0 = st.phase1;
                    }
                    let a = st.phase1 - rot0;
                    ph.push(Phasor {
                        tag: format!("{}", n + 1),
                        label: l,
                        unit: q.unit,
                        z: [st.amp1 * a.cos(), st.amp1 * a.sin()],
                        color: colors[n],
                    });
                }
                let sub = f0.map(|f| {
                    let hz = UnitSel::get(ui.ctx(), "Hz");
                    format!("fundamental {}", fmt_unit(hz.v(f), &hz.shown))
                });
                viewkit::viz_card(
                    ui,
                    "Fundamental phasors",
                    sub.as_deref(),
                    |_| {},
                    |ui| {
                        viewkit::phasor_diagram(ui, h, &ph, None);
                    },
                );
            }
        }
    }
}

fn unit_card_title(unit: &str) -> &'static str {
    match unit {
        "A" => "Branch & phase currents",
        "V" => "Node & terminal voltages",
        "W" => "Power",
        "°C" | "K" => "Temperatures",
        "rpm" | "rad/s" => "Speed",
        "N·m" => "Torque",
        "Wb" => "Flux linkage",
        "Ω" => "Impedance",
        "%" => "State of charge / ratio",
        _ => "Waveforms",
    }
}

fn paint_trace_chart_cards(
    ui: &mut egui::Ui,
    salt: &str,
    traces: &[Trace],
    x: (&str, &str),
    now: Option<f64>,
    avail_w: f32,
    gap: f32,
    wide: bool,
    plot_h: f32,
    each: bool,
    on_empty: impl FnOnce(&mut egui::Ui),
) {
    // one card per unit, or one per trace (`each`): (unit, indices of its traces)
    let mut groups: Vec<(&str, Vec<usize>)> = vec![];
    for (i, t) in traces.iter().enumerate() {
        match groups.iter_mut().find(|g| !each && g.0 == t.unit.as_str()) {
            Some(g) => g.1.push(i),
            None => groups.push((t.unit.as_str(), vec![i])),
        }
    }
    if groups.is_empty() {
        viewkit::viz_card(ui, "Waveforms", None, |_| {}, on_empty);
        return;
    }
    // Order currents ("A") and voltages ("V") first so the bottom row matches Current + Voltage side by side
    groups.sort_by_key(|g| match g.0 {
        "A" => 0usize,
        "V" => 1,
        "W" => 2,
        "°C" | "K" => 3,
        _ => 4,
    });
    let ctx = ui.ctx().clone();
    let dark = ui.visuals().dark_mode;
    let xs = UnitSel::get(&ctx, x.1);
    let axis = egui::Id::unique((salt, "trace_axis", &xs.shown));
    let cols = if wide && groups.len() >= 2 { 2usize } else { 1usize };
    let card_w = if cols == 2 { ((avail_w - gap) * 0.5).max(240.0) } else { avail_w };

    for (ri, row) in groups.chunks(cols).enumerate() {
        if ri > 0 {
            ui.add_space(gap);
        }
        let draw_one = |ui: &mut egui::Ui, unit: &str, idx: &[usize], w: f32| {
            let ys = UnitSel::get(&ctx, unit);
            let title = if each { traces[idx[0]].label.as_str() } else { unit_card_title(unit) };
            ui.allocate_ui(Vec2::new(w, plot_h + 44.0), |ui| {
                let menu = |ui: &mut egui::Ui| {
                    viewkit::chart_menu(ui, title, (x.0, &xs.shown), || {
                        idx.iter()
                            .map(|i| &traces[*i])
                            .map(|t| viewkit::ChartSeries {
                                name: t.label.clone(),
                                unit: ys.shown.clone(),
                                pts: std::sync::Arc::new(ys.xy(&xs, t.pts.iter().map(|p| (p[0], p[1])))),
                            })
                            .collect()
                    });
                };
                viewkit::chart_card(ui, title, Some(&ys.shown), menu, |ui| {
                    let inner_w = ui.available_width().max(160.0);
                    let resp = viewkit::with_legend(
                        ui,
                        viewkit::plot((salt, "card", unit, idx[0], &xs.shown, &ys.shown))
                            .width(inner_w)
                            .height(plot_h)
                            .link_axis(axis, [true, false]),
                    )
                    .show(ui, |pu| {
                        let mut hv = Hover::begin(pu, Some(axis));
                        for t in idx.iter().map(|i| &traces[*i]) {
                            let col = theme::adapt_for_theme(t.color, dark);
                            hv.line(
                                pu,
                                t.label.clone(),
                                col,
                                1.8,
                                LineStyle::Solid,
                                &ys.shown,
                                ys.xy(&xs, t.pts.iter().filter(|p| p[1].is_finite()).map(|p| (p[0], p[1]))),
                            );
                        }
                        hv
                    });
                    if let Some(xv) = now {
                        viewkit::now_line(ui, &resp.transform, xs.v(xv), theme::cursor_now(dark));
                    }
                    resp.inner.paint(ui, &resp.transform, x.0, &xs.shown);
                    viewkit::axis_chips(ui, &resp.response, &resp.transform, Some((x.0, x.1)), Some(("", unit)));
                });
            });
        };
        if row.len() == 2 {
            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = gap;
                draw_one(ui, row[0].0, &row[0].1, card_w);
                draw_one(ui, row[1].0, &row[1].1, card_w);
            });
        } else {
            draw_one(ui, row[0].0, &row[0].1, avail_w);
        }
    }
}

fn logic_legend(painter: &egui::Painter, rect: Rect, v_il: f32, v_ih: f32, u_vol: &UnitSel, dark: bool, tc: Color32) {
    let items = [
        (theme::info(dark), format!("0 (< {})", fmt_unit(u_vol.v(v_il as f64), &u_vol.shown))),
        (
            theme::warn(dark),
            format!("X ({}..{})", fmt2(u_vol.v(v_il as f64)), fmt_unit(u_vol.v(v_ih as f64), &u_vol.shown)),
        ),
        (theme::success(dark), format!("1 (> {})", fmt_unit(u_vol.v(v_ih as f64), &u_vol.shown))),
    ];
    let font = FontId::proportional(theme::FONT_MIN);
    let gals: Vec<_> = items.iter().map(|(_, t)| painter.layout_no_wrap(t.clone(), font.clone(), tc)).collect();
    let max_w = gals.iter().map(|g| g.size().x).fold(0.0f32, f32::max);
    let box_w = max_w + 26.0;
    let row_h = 16.0;
    let box_h = 20.0 + row_h * items.len() as f32;
    let r = Rect::from_min_size(Pos2::new(rect.right() - box_w - 10.0, rect.top() + 34.0), Vec2::new(box_w, box_h));
    painter.rect_filled(r, CornerRadius::same(theme::R_MD), theme::scrim_fill(dark));
    painter.rect_stroke(
        r,
        CornerRadius::same(theme::R_MD),
        Stroke::new(1.0, theme::popover_stroke(dark)),
        StrokeKind::Inside,
    );
    painter.text(
        Pos2::new(r.left() + 6.0, r.top() + 4.0),
        Align2::LEFT_TOP,
        "logic levels",
        font,
        tc.gamma_multiply(0.8),
    );
    for (i, ((col, _), g)) in items.iter().zip(gals).enumerate() {
        let y = r.top() + 20.0 + i as f32 * row_h;
        painter.rect_filled(
            Rect::from_min_size(Pos2::new(r.left() + 6.0, y + 2.0), Vec2::new(10.0, 10.0)),
            CornerRadius::same(2),
            *col,
        );
        painter.galley(Pos2::new(r.left() + 20.0, y), g, tc);
    }
}

fn comp_tip(
    ctx: &egui::Context,
    r: &CaseResult,
    circ: &CircuitViz,
    g: &CircGeo,
    ci: usize,
    st: &CompSt,
    k: usize,
    ac: Option<usize>,
) -> String {
    let u_vol = UnitSel::get(ctx, "V");
    let u_cur = UnitSel::get(ctx, "A");
    let u_pwr = UnitSel::get(ctx, "W");
    let u_tmp = UnitSel::get(ctx, "°C");
    let mut s = format!("{}  ({})", g.name, g.kind.trim_start_matches("el_"));
    if !g.label.is_empty() {
        s += &format!("\n{}", g.label);
    }
    if let Some(a) = ac {
        let z = circ.ac[a].c.get(ci).copied().unwrap_or_default();
        s += &format!(
            "\nV = {}\nI = {}",
            phasor_text([(z[0][0] as f64 * u_vol.a) as f32, (z[0][1] as f64 * u_vol.a) as f32], &u_vol.shown),
            phasor_text([(z[1][0] as f64 * u_cur.a) as f32, (z[1][1] as f64 * u_cur.a) as f32], &u_cur.shown)
        );
    } else if g.kind != "el_ground" {
        if !is_ctrl(&g.kind) {
            s += &format!(
                "\nV = {}\nI = {}\nP = {}{}",
                fmt_unit(u_vol.v(st.v as f64), &u_vol.shown),
                fmt_unit(u_cur.v(st.i as f64), &u_cur.shown),
                fmt_unit(u_pwr.v(st.p as f64), &u_pwr.shown),
                if st.p < -1e-9 { " (delivers)" } else { " (absorbs)" }
            );
        }
        match g.kind.as_str() {
            "el_mosfet" | "el_igbt" | "el_switch" | "el_diode" => {
                s += match st.on {
                    0 => "\nstate: off",
                    1 => "\nstate: on (channel)",
                    2 => "\nstate: conducting (diode)",
                    _ => "\nstate: on (channel and diode)",
                };
            }
            "el_nmos" | "el_pmos" | "el_npn" | "el_pnp" => {
                s += if st.on & 1 != 0 { "\nstate: conducting" } else { "\nstate: off" };
            }
            "el_comparator" | "el_schmitt" | "el_gate" | "el_dff" | "el_dlatch" | "el_clock" => {
                s += if st.on > 0 { "\nlogic: HIGH (1)" } else { "\nlogic: LOW (0)" };
            }
            _ => {}
        }
    }
    if let Some(t) = st.temp {
        s += &format!("\ntemperature {}", fmt_unit(u_tmp.v(t as f64), &u_tmp.shown));
    }
    if ac.is_none() && !st.x.is_empty() {
        let x = |i: usize| st.x.get(i).copied().unwrap_or(0.0) as f64;
        match g.kind.as_str() {
            "el_nmos" | "el_pmos" => s += &format!("\ngm = {} S, gds = {} S", fmt2(x(0)), fmt2(x(1))),
            "el_npn" | "el_pnp" => s += &format!("\ngm = {} S", fmt2(x(0))),
            "el_battery" => {
                s += &format!("\nSoC = {} %, OCV = {}", fmt2(x(0) * 100.0), fmt_unit(u_vol.v(x(1)), &u_vol.shown))
            }
            "el_pv" => s += &format!("\nirradiance = {} W/m²", fmt2(x(0))),
            "el_peltier" => {
                s += &format!(
                    "\nQ_c = {}, Q_h = {}",
                    fmt_unit(u_pwr.v(x(0)), &u_pwr.shown),
                    fmt_unit(u_pwr.v(x(1)), &u_pwr.shown)
                )
            }
            "el_opamp" => s += &format!("\nv1_op = {}", fmt_unit(u_vol.v(x(0)), &u_vol.shown)),
            "el_saturable_inductor" => s += &format!("\nψ_op = {} Wb, L_d = {} H", fmt2(x(0)), fmt2(x(1))),
            "el_solenoid" => s += &format!("\nx = {} m, v = {} m/s, F = {} N", fmt2(x(0)), fmt2(x(1)), fmt2(x(2))),
            "el_adc" => s += &format!("\ncode = {}, out = {}", x(0).round() as i64, fmt2(x(1))),
            "el_dac" => {
                s += &format!("\ncode = {}, V_target = {}", x(0).round() as i64, fmt_unit(u_vol.v(x(1)), &u_vol.shown))
            }
            "el_dff" => s += &format!("\nviolations = {}", x(0).round() as u64),
            "el_pattern" => s += &format!("\nbus = 0x{:X}", x(0).round() as u32),
            "el_foc" => {
                s += &format!(
                    "\nn* = {} rpm, T* = {} N·m\nid* = {}, iq* = {}\nid = {}, iq = {}\nvd = {}, vq = {}",
                    fmt2(x(0)),
                    fmt2(x(1)),
                    fmt_unit(u_cur.v(x(2)), &u_cur.shown),
                    fmt_unit(u_cur.v(x(3)), &u_cur.shown),
                    fmt_unit(u_cur.v(x(4)), &u_cur.shown),
                    fmt_unit(u_cur.v(x(5)), &u_cur.shown),
                    fmt_unit(u_vol.v(x(6)), &u_vol.shown),
                    fmt_unit(u_vol.v(x(7)), &u_vol.shown)
                )
            }
            "el_vhz" => s += &format!("\nf = {} Hz, V̂ = {}", fmt2(x(0)), fmt_unit(u_vol.v(x(1)), &u_vol.shown)),
            "el_dc_ctrl" => {
                s += &format!(
                    "\nn* = {} rpm, i* = {}, u = {}",
                    fmt2(x(0)),
                    fmt_unit(u_cur.v(x(1)), &u_cur.shown),
                    fmt_unit(u_vol.v(x(2)), &u_vol.shown)
                )
            }
            "el_afe_ctrl" => {
                s += &format!(
                    "\nVdc* = {}, id* = {}, iq* = {}, P = {}",
                    fmt_unit(u_vol.v(x(0)), &u_vol.shown),
                    fmt_unit(u_cur.v(x(1)), &u_cur.shown),
                    fmt_unit(u_cur.v(x(2)), &u_cur.shown),
                    fmt_unit(u_pwr.v(x(3)), &u_pwr.shown)
                )
            }
            "el_dab_ctrl" => {
                s += &format!(
                    "\nVout* = {}, V2 = {}, D = {}°, i* = {}",
                    fmt_unit(u_vol.v(x(0)), &u_vol.shown),
                    fmt_unit(u_vol.v(x(1)), &u_vol.shown),
                    fmt2(x(2)),
                    fmt_unit(u_cur.v(x(3)), &u_cur.shown)
                )
            }
            _ => {}
        }
    }
    // the component's recorded channels at this frame (deduplicated)
    if ac.is_none() {
        let has_temp = st.temp.is_some();
        let mut n = 0;
        for (i, ch) in r
            .channels
            .iter()
            .enumerate()
            .filter(|(_, c)| c.comp == g.name && !is_redundant_channel(&g.kind, &c.name, has_temp))
        {
            if n == 0 {
                s += "\n──────────";
            }
            if n >= 14 {
                s += "\n…";
                break;
            }
            let v = r.channel_at(i, k).unwrap_or(0.0);
            let us = UnitSel::get(ctx, &ch.unit);
            s += &format!("\n{}: {}", ch.name, fmt_unit(us.v(v), &us.shown));
            n += 1;
        }
    }
    s
}

struct Ctx<'a> {
    painter: &'a egui::Painter,
    zoom: f32,
    dark: bool,
    tc: Color32,
    wall: Color32,
    lw: f32,
    font: FontId,
    small: FontId,
}

/// Local frame of a glyph: origin, axis and perpendicular (screen), scale pixels per canvas unit.
struct Fr {
    o: Pos2,
    u: Vec2,
    v: Vec2,
    s: f32,
}

impl Fr {
    fn p(&self, a: f32, b: f32) -> Pos2 {
        self.o + self.u * (a * self.s) + self.v * (b * self.s)
    }
}

fn label(
    ctx: &Ctx,
    g: &CircGeo,
    st: &CompSt,
    values: bool,
    to: &dyn Fn([f32; 2]) -> Pos2,
    ac: bool,
    acz: Option<&[[f32; 2]; 2]>,
    u_vol: &UnitSel,
    u_cur: &UnitSel,
    u_pwr: &UnitSel,
) -> (std::sync::Arc<egui::Galley>, Vec<Rect>) {
    let c = to(g.pos);
    let two = g.pins.iter().filter(|p| p.node >= 0).count() == 2;
    let vertical = two
        && g.pins.len() >= 2
        && (g.pins[0].pos[1] - g.pins[1].pos[1]).abs() > (g.pins[0].pos[0] - g.pins[1].pos[0]).abs();
    let mut text = g.name.clone();
    if !g.label.is_empty() {
        text += &format!("\n{}", g.label);
    }
    if values && !is_ctrl(&g.kind) {
        if ac {
            if let Some(z) = acz {
                let vm = (z[0][0].hypot(z[0][1]) as f64) * u_vol.a;
                let im = (z[1][0].hypot(z[1][1]) as f64) * u_cur.a;
                text += &format!("\n{}  {}", fmt_unit(vm, &u_vol.shown), fmt_unit(im, &u_cur.shown));
            }
        } else if matches!(
            g.kind.as_str(),
            "el_resistor"
                | "el_capacitor"
                | "el_inductor"
                | "el_saturable_inductor"
                | "el_vsource"
                | "el_isource"
                | "el_pwm"
                | "el_diode"
                | "el_switch"
                | "el_mosfet"
                | "el_igbt"
                | "el_nmos"
                | "el_pmos"
                | "el_npn"
                | "el_pnp"
                | "el_dc_motor"
                | "el_ammeter"
                | "el_voltmeter"
                | "el_battery"
                | "el_pv"
                | "el_peltier"
                | "el_thermostat"
                | "el_voice_coil"
        ) {
            text += &format!(
                "\n{}  {}",
                fmt_unit(u_vol.v(st.v as f64), &u_vol.shown),
                fmt_unit(u_cur.v(st.i as f64), &u_cur.shown)
            );
            if g.kind == "el_battery"
                && let Some(&soc) = st.x.first()
            {
                text += &format!("  ({}%)", fmt2(soc as f64 * 100.0));
            } else if g.kind == "el_pv"
                && let Some(&irr) = st.x.first()
            {
                text += &format!("  ({} W/m²)", fmt2(irr as f64));
            } else if g.kind == "el_peltier" && st.x.len() >= 2 {
                text += &format!("  (Qc {})", fmt_unit(u_pwr.v(st.x[0] as f64), &u_pwr.shown));
            }
        }
    }
    let galley = ctx.painter.layout_no_wrap(text, ctx.small.clone(), ctx.tc);
    let side = (g.size[0] * 0.5 + 4.0) * ctx.zoom * 0.5 + 14.0 * ctx.zoom;
    let up = (g.size[1] * 0.5 + 2.0) * ctx.zoom;
    let right = (c + Vec2::new(side, 0.0), Align2::LEFT_CENTER);
    let left = (c - Vec2::new(side, 0.0), Align2::RIGHT_CENTER);
    let above = (c - Vec2::new(0.0, up), Align2::CENTER_BOTTOM);
    let below = (c + Vec2::new(0.0, up), Align2::CENTER_TOP);
    let order = if vertical { [right, left, above, below] } else { [above, below, right, left] };
    // the four sides, then the same further out
    let step = Vec2::new(0.0, galley.size().y * 0.7);
    let mut cands: Vec<Rect> = order.iter().map(|(p, al)| al.anchor_size(*p, galley.size())).collect();
    for i in 0..4 {
        let r = cands[i];
        cands.push(r.translate(if r.center().y <= c.y { -step } else { step }));
    }
    (galley, cands)
}

/// Does the segment `a`–`b` pass through `r`? (Liang–Barsky clipping)
fn segment_hits(r: Rect, a: Pos2, b: Pos2) -> bool {
    let d = b - a;
    let (mut t0, mut t1) = (0.0f32, 1.0f32);
    for (p, q) in [(-d.x, a.x - r.left()), (d.x, r.right() - a.x), (-d.y, a.y - r.top()), (d.y, r.bottom() - a.y)] {
        if p == 0.0 {
            if q < 0.0 {
                return false;
            }
        } else if p < 0.0 {
            t0 = t0.max(q / p);
        } else {
            t1 = t1.min(q / p);
        }
    }
    t0 <= t1
}

/// The candidate that covers the least: earlier labels weigh more than other glyphs (`own` is the labelled
/// one) and crossed wires; the first candidate wins ties.
fn place_label(cands: &[Rect], placed: &[Rect], boxes: &[Rect], own: usize, wires: &[[Pos2; 2]]) -> Rect {
    let overlap = |a: Rect, b: &Rect| if a.intersects(*b) { a.intersect(*b).area() } else { 0.0 };
    let cost = |r: Rect| {
        let labels: f32 = placed.iter().map(|o| overlap(r, o)).sum();
        let glyphs: f32 = boxes.iter().enumerate().filter(|(i, _)| *i != own).map(|(_, o)| overlap(r, o)).sum();
        let crossed = wires.iter().filter(|w| segment_hits(r, w[0], w[1])).count();
        4.0 * labels + 2.0 * glyphs + 150.0 * crossed as f32
    };
    let mut best = (f32::INFINITY, cands.first().copied().unwrap_or(Rect::NOTHING));
    for &r in cands {
        let c = cost(r);
        if c < best.0 {
            best = (c, r);
        }
    }
    best.1
}

fn draw_glyph(
    ctx: &Ctx,
    g: &CircGeo,
    st: &CompSt,
    to: &dyn Fn([f32; 2]) -> Pos2,
    d: &Draw,
    cm: &dyn Fn(f32) -> Color32,
    heat: f32,
    ac: bool,
) {
    let p = ctx.painter;
    let zr = ctx.zoom;
    let z = ctx.zoom * GS;
    let stroke = Stroke::new(ctx.lw, ctx.tc);
    let pin = |name: &str| g.pins.iter().position(|x| x.name == name);
    let pos_of = |name: &str| pin(name).map(|i| to(g.pins[i].pos));
    let volt = |name: &str| pin(name).map(|i| comp_main_node_v(g, d, i)).unwrap_or(0.0);
    let c = to(g.pos);
    let lead = |a: Pos2, b: Pos2, v: f32| {
        p.line_segment([a, b], Stroke::new(ctx.lw, cm(v)));
    };
    // two-terminal frame between the named pins
    let two = |a: &str, b: &str| -> Option<(Fr, f32)> {
        let (pa, pb) = (pos_of(a)?, pos_of(b)?);
        let dv = pb - pa;
        let l = dv.length();
        if l < 1.0 {
            return None;
        }
        let u = dv / l;
        Some((Fr { o: pa + dv * 0.5, u, v: rot(u), s: z }, l / z))
    };
    let green = theme::success(ctx.dark);
    let on_col = |on: bool| if on { green } else { ctx.tc.gamma_multiply(0.55) };
    let pin_dots = |names: &[&str]| {
        for n in names {
            if let (Some(pp), Some(i)) = (pos_of(n), pin(n)) {
                p.circle_filled(pp, (2.4 * z.sqrt()).max(2.0), cm(comp_main_node_v(g, d, i)));
            }
        }
    };
    match g.kind.as_str() {
        "el_ground" => {
            let Some(pi) = g.pins.first() else { return };
            let a = to(pi.pos);
            let dir = Vec2::new(-pi.dir[0], -pi.dir[1]);
            let n = rot(dir);
            p.line_segment([a, a + dir * 8.0 * z], Stroke::new(ctx.lw, cm(0.0)));
            for (k, w) in [10.0, 6.5, 3.0].iter().enumerate() {
                let q = a + dir * (8.0 + 3.6 * k as f32) * z;
                p.line_segment([q - n * *w * z, q + n * *w * z], stroke);
            }
        }
        "el_resistor" | "el_capacitor" | "el_inductor" | "el_diode" | "el_vsource" | "el_isource" | "el_pwm"
        | "el_ammeter" | "el_voltmeter" | "el_zprobe" | "el_dc_motor" | "el_battery" | "el_pv" | "el_thermostat" => {
            let Some((f, l)) = two("p", "n") else { return };
            let h = match g.kind.as_str() {
                "el_vsource" | "el_isource" | "el_pwm" | "el_ammeter" | "el_voltmeter" | "el_zprobe"
                | "el_dc_motor" | "el_pv" => 12.0,
                "el_thermostat" => 11.0,
                "el_battery" => 6.0,
                "el_capacitor" => 3.0,
                "el_diode" => 7.0,
                _ => 15.0,
            };
            lead(f.p(-l / 2.0, 0.0), f.p(-h, 0.0), volt("p"));
            lead(f.p(h, 0.0), f.p(l / 2.0, 0.0), volt("n"));
            match g.kind.as_str() {
                "el_resistor" => {
                    let mut pts = vec![f.p(-h, 0.0)];
                    for i in 0..6 {
                        let a = -h + (i as f32 + 0.5) * 2.0 * h / 6.0;
                        pts.push(f.p(a, if i % 2 == 0 { -5.0 } else { 5.0 }));
                    }
                    pts.push(f.p(h, 0.0));
                    if heat > 0.0 {
                        let col = Color32::from_rgba_unmultiplied(
                            255,
                            (170.0 - 120.0 * heat) as u8,
                            40,
                            (60.0 + 170.0 * heat) as u8,
                        );
                        p.add(Shape::line(pts.clone(), Stroke::new(ctx.lw + 5.0 * heat * z.sqrt(), col)));
                    }
                    p.add(Shape::line(pts, stroke));
                }
                "el_capacitor" => {
                    // plate tint: positive plate warm, negative cool (signed by st.v)
                    let q = (st.v / d.v.iter().fold(1e-9f32, |m, x| m.max(x.abs())).max(1e-9)).clamp(-1.0, 1.0);
                    let sgn = st.v.signum();
                    let col = |s: f32| {
                        if s == 0.0 {
                            ctx.tc
                        } else {
                            mix(
                                ctx.tc,
                                if s > 0.0 { Color32::from_rgb(240, 110, 80) } else { Color32::from_rgb(80, 140, 240) },
                                q.abs().sqrt().min(1.0),
                            )
                        }
                    };
                    p.line_segment([f.p(-h, -9.0), f.p(-h, 9.0)], Stroke::new(ctx.lw + 1.0, col(sgn)));
                    p.line_segment([f.p(h, -9.0), f.p(h, 9.0)], Stroke::new(ctx.lw + 1.0, col(-sgn)));
                }
                "el_battery" => {
                    // multi-cell battery plates: long thin (+), short thick (-)
                    p.line_segment([f.p(-h, -9.5), f.p(-h, 9.5)], Stroke::new(ctx.lw, ctx.tc));
                    p.line_segment([f.p(-h + 4.0, -5.0), f.p(-h + 4.0, 5.0)], Stroke::new(ctx.lw + 1.4, ctx.tc));
                    p.line_segment([f.p(h - 4.0, -9.5), f.p(h - 4.0, 9.5)], Stroke::new(ctx.lw, ctx.tc));
                    p.line_segment([f.p(h, -5.0), f.p(h, 5.0)], Stroke::new(ctx.lw + 1.4, ctx.tc));
                    p.text(f.p(-h - 3.5, -8.5), Align2::CENTER_CENTER, "+", ctx.small.clone(), ctx.tc);
                    if let Some(&soc) = st.x.first() {
                        let frac = soc.clamp(0.0, 1.0);
                        let bcol = if frac < 0.2 {
                            theme::error(ctx.dark)
                        } else if frac < 0.5 {
                            theme::warn(ctx.dark)
                        } else {
                            green
                        };
                        let bar_a = f.p(-h, 12.0);
                        let bar_b = f.p(h, 12.0);
                        p.line_segment([bar_a, bar_b], Stroke::new(2.5, ctx.tc.gamma_multiply(0.2)));
                        p.line_segment([bar_a, bar_a + (bar_b - bar_a) * frac], Stroke::new(2.5, bcol));
                    }
                }
                "el_pv" => {
                    let fill = if ctx.dark { Color32::from_rgb(28, 42, 66) } else { Color32::from_rgb(215, 230, 250) };
                    p.circle(f.o, 12.0 * z, fill, stroke);
                    // PV cell grid & sun rays
                    p.line_segment([f.p(-7.0, -4.0), f.p(7.0, -4.0)], Stroke::new(1.0, ctx.tc.gamma_multiply(0.7)));
                    p.line_segment([f.p(-7.0, 4.0), f.p(7.0, 4.0)], Stroke::new(1.0, ctx.tc.gamma_multiply(0.7)));
                    p.line_segment([f.p(-2.5, -8.5), f.p(-2.5, 8.5)], Stroke::new(1.0, ctx.tc.gamma_multiply(0.7)));
                    p.line_segment([f.p(2.5, -8.5), f.p(2.5, 8.5)], Stroke::new(1.0, ctx.tc.gamma_multiply(0.7)));
                    p.text(f.p(-6.5, 0.0), Align2::CENTER_CENTER, "+", ctx.small.clone(), ctx.tc);
                    p.text(f.p(6.5, 0.0), Align2::CENTER_CENTER, "−", ctx.small.clone(), ctx.tc);
                    arrow(p, f.p(-13.0, -16.0), f.p(-7.5, -10.5), Color32::from_rgb(245, 190, 55), 1.3, 4.0 * z);
                    arrow(p, f.p(-7.0, -17.5), f.p(-2.0, -12.0), Color32::from_rgb(245, 190, 55), 1.3, 4.0 * z);
                }
                "el_thermostat" => {
                    let closed =
                        st.i.abs() > 1e-6 * st.v.abs().max(1.0) && (st.v.abs() / st.i.abs().max(1e-12)) < 500.0;
                    let col = on_col(closed);
                    let tip_ = if closed { f.p(h, 0.0) } else { f.p(8.0, -8.0) };
                    p.line_segment([f.p(-h, 0.0), tip_], Stroke::new(ctx.lw + 0.6, col));
                    p.circle_filled(f.p(-h, 0.0), 2.2 * z.sqrt(), ctx.tc);
                    p.circle_filled(f.p(h, 0.0), 2.2 * z.sqrt(), ctx.tc);
                    // bimetallic thermal zig-zag indicator
                    let t_pts = vec![f.p(-5.0, 6.0), f.p(-2.0, 9.0), f.p(1.0, 6.0), f.p(4.0, 9.0)];
                    p.add(Shape::line(t_pts, Stroke::new(1.1, Color32::from_rgb(235, 130, 65))));
                }
                "el_inductor" => {
                    let mut pts = vec![];
                    for j in 0..4 {
                        for t in 0..=10 {
                            let ph = std::f32::consts::PI * t as f32 / 10.0;
                            let a = -h + (2.0 * h) * (j as f32 + 0.5 - 0.5 * ph.cos()) / 4.0;
                            pts.push(f.p(a, -6.0 * ph.sin()));
                        }
                    }
                    p.add(Shape::line(pts, stroke));
                }
                "el_diode" => {
                    if heat > 0.0 {
                        let hcol = Color32::from_rgba_unmultiplied(
                            255,
                            (170.0 - 120.0 * heat) as u8,
                            40,
                            (60.0 + 160.0 * heat) as u8,
                        );
                        p.circle_filled(f.o, 11.0 * z, hcol);
                    }
                    let fill = if st.on > 0 { green.gamma_multiply(0.85) } else { Color32::TRANSPARENT };
                    p.add(Shape::convex_polygon(vec![f.p(-6.0, -7.0), f.p(-6.0, 7.0), f.p(7.0, 0.0)], fill, stroke));
                    p.line_segment([f.p(7.0, -7.0), f.p(7.0, 7.0)], stroke);
                }
                "el_vsource" | "el_isource" | "el_pwm" | "el_ammeter" | "el_voltmeter" | "el_zprobe"
                | "el_dc_motor" => {
                    let fill = if g.kind == "el_dc_motor" {
                        mix(ctx.tc, Color32::TRANSPARENT, 0.9)
                    } else {
                        Color32::TRANSPARENT
                    };
                    p.circle(f.o, 12.0 * z, fill, stroke);
                    match g.kind.as_str() {
                        "el_vsource" => match g.wave.as_str() {
                            "sine" => {
                                let pts: Vec<Pos2> = (0..=16)
                                    .map(|i| {
                                        f.p(
                                            -7.0 + 14.0 * i as f32 / 16.0,
                                            -4.5 * (std::f32::consts::TAU * i as f32 / 16.0).sin(),
                                        )
                                    })
                                    .collect();
                                p.add(Shape::line(pts, stroke));
                            }
                            _ => {
                                p.text(f.p(-6.0, 0.0), Align2::CENTER_CENTER, "+", ctx.font.clone(), ctx.tc);
                                p.text(f.p(6.0, 0.0), Align2::CENTER_CENTER, "−", ctx.font.clone(), ctx.tc);
                            }
                        },
                        "el_isource" => {
                            // delivers out of p: arrow toward p
                            arrow(p, f.p(7.0, 0.0), f.p(-7.0, 0.0), ctx.tc, ctx.lw, 6.0 * z);
                        }
                        "el_pwm" => {
                            let pts = [
                                (-8.0, 3.0),
                                (-8.0, -3.0),
                                (-3.0, -3.0),
                                (-3.0, 3.0),
                                (2.0, 3.0),
                                (2.0, -3.0),
                                (8.0, -3.0),
                            ];
                            p.add(Shape::line(pts.iter().map(|q| f.p(q.0 * 0.85, q.1)).collect(), stroke));
                        }
                        "el_ammeter" => {
                            p.text(f.o, Align2::CENTER_CENTER, "A", ctx.font.clone(), ctx.tc);
                        }
                        "el_voltmeter" => {
                            p.text(f.o, Align2::CENTER_CENTER, "V", ctx.font.clone(), ctx.tc);
                        }
                        "el_zprobe" => {
                            p.text(f.o, Align2::CENTER_CENTER, "Z", ctx.font.clone(), ctx.tc);
                        }
                        _ => {
                            p.text(f.o, Align2::CENTER_CENTER, "M", ctx.font.clone(), ctx.tc);
                            // armature angle
                            let th = st.x.get(1).copied().unwrap_or(0.0);
                            p.line_segment(
                                [f.o, f.o + Vec2::new(th.cos(), th.sin()) * 8.5 * z],
                                Stroke::new(1.4, theme::warn(ctx.dark)),
                            );
                        }
                    }
                }
                _ => {}
            }
            pin_dots(&["p", "n"]);
        }
        "el_switch" => {
            let (Some(pd), Some(ps)) = (pos_of("d"), pos_of("s")) else { return };
            let dv = ps - pd;
            let l = dv.length();
            let u = dv / l.max(1.0);
            let f = Fr { o: pd + dv * 0.5, u, v: rot(u), s: z };
            let l = l / z;
            lead(f.p(-l / 2.0, 0.0), f.p(-11.0, 0.0), volt("d"));
            lead(f.p(11.0, 0.0), f.p(l / 2.0, 0.0), volt("s"));
            let on = st.on & 1 != 0;
            // the gate side
            let side = pos_of("g").map(|gp| if (gp - f.o).dot(f.v) < 0.0 { -1.0 } else { 1.0 }).unwrap_or(-1.0);
            let col = on_col(on);
            let tip_ = if on { f.p(11.0, 0.0) } else { f.p(8.0, 9.0 * side) };
            p.line_segment([f.p(-11.0, 0.0), tip_], Stroke::new(ctx.lw + 0.6, col));
            p.circle_filled(f.p(-11.0, 0.0), 2.2 * z.sqrt(), ctx.tc);
            p.circle_filled(f.p(11.0, 0.0), 2.2 * z.sqrt(), ctx.tc);
            if let Some(gp) = pos_of("g") {
                for s in Shape::dashed_line(
                    &[f.p(-2.0, 4.0 * side), gp],
                    Stroke::new(1.0, ctx.tc.gamma_multiply(0.6)),
                    3.0,
                    3.0,
                ) {
                    p.add(s);
                }
                p.circle_filled(gp, (2.4 * z.sqrt()).max(2.0), cm(volt("g")));
            }
            pin_dots(&["d", "s"]);
        }
        "el_mosfet" => {
            let (Some(pd), Some(ps)) = (pos_of("d"), pos_of("s")) else { return };
            let dv = ps - pd;
            let l = dv.length();
            let u = dv / l.max(1.0);
            let mut v = rot(u);
            if let Some(gp) = pos_of("g") {
                if (gp - (pd + dv * 0.5)).dot(v) < 0.0 {
                    v = -v;
                }
            }
            let f = Fr { o: pd + dv * 0.5, u, v, s: z * 1.35 };
            let l = l / f.s;
            if heat > 0.0 {
                let hcol =
                    Color32::from_rgba_unmultiplied(255, (170.0 - 120.0 * heat) as u8, 40, (55.0 + 160.0 * heat) as u8);
                p.circle_filled(f.o, 13.0 * f.s, hcol);
            }
            lead(f.p(-l / 2.0, 0.0), f.p(-9.0, 0.0), volt("d"));
            lead(f.p(9.0, 0.0), f.p(l / 2.0, 0.0), volt("s"));
            let ch_on = st.on & 1 != 0;
            let col = on_col(ch_on);
            p.line_segment([f.p(-9.0, 0.0), f.p(-9.0, 3.0)], stroke);
            p.line_segment([f.p(9.0, 0.0), f.p(9.0, 3.0)], stroke);
            for (x0, x1) in [(-9.0, -4.5), (-2.5, 2.5), (4.5, 9.0)] {
                p.line_segment([f.p(x0, 3.0), f.p(x1, 3.0)], Stroke::new(ctx.lw + 1.0, col));
            }
            p.line_segment([f.p(-8.0, 6.5), f.p(8.0, 6.5)], Stroke::new(ctx.lw, if ch_on { green } else { ctx.tc }));
            // gate lead (aligned with f.s)
            if let Some(gp) = pos_of("g") {
                let ag = (gp - f.o).dot(f.u) / f.s;
                let bg = (gp - f.o).dot(f.v) / f.s;
                let pts = vec![f.p(0.0, 6.5), f.p(0.0, bg.max(8.0)), f.p(ag, bg.max(8.0)), gp];
                p.add(Shape::line(pts, Stroke::new(ctx.lw, cm(volt("g")))));
                p.circle_filled(gp, (2.4 * z.sqrt()).max(2.0), cm(volt("g")));
            }
            // body diode on the other side
            let dd = st.on & 2 != 0;
            p.line_segment([f.p(-9.0, 0.0), f.p(-9.0, -8.0)], stroke);
            p.line_segment([f.p(9.0, 0.0), f.p(9.0, -8.0)], stroke);
            p.line_segment([f.p(-9.0, -8.0), f.p(-3.5, -8.0)], stroke);
            p.line_segment([f.p(3.5, -8.0), f.p(9.0, -8.0)], stroke);
            p.add(Shape::convex_polygon(
                vec![f.p(3.5, -11.5), f.p(3.5, -4.5), f.p(-3.0, -8.0)],
                if dd { green } else { Color32::TRANSPARENT },
                Stroke::new(1.0, ctx.tc),
            ));
            p.line_segment([f.p(-3.0, -11.5), f.p(-3.0, -4.5)], Stroke::new(1.0, ctx.tc));
            pin_dots(&["d", "s"]);
        }
        "el_igbt" => {
            let (Some(pc), Some(pe)) = (pos_of("c"), pos_of("e")) else { return };
            let dv = pe - pc;
            let l = dv.length();
            let u = dv / l.max(1.0);
            let mut v = rot(u);
            if let Some(gp) = pos_of("g")
                && (gp - (pc + dv * 0.5)).dot(v) < 0.0
            {
                v = -v;
            }
            let f = Fr { o: pc + dv * 0.5, u, v, s: z * 1.35 };
            let l = l / f.s;
            if heat > 0.0 {
                let hcol =
                    Color32::from_rgba_unmultiplied(255, (170.0 - 120.0 * heat) as u8, 40, (55.0 + 160.0 * heat) as u8);
                p.circle_filled(f.o, 13.0 * f.s, hcol);
            }
            let arm = (l * 0.42).max(8.0);
            lead(f.p(-l / 2.0, 0.0), f.p(-arm, 0.0), volt("c"));
            lead(f.p(arm, 0.0), f.p(l / 2.0, 0.0), volt("e"));
            let ch_on = st.on & 1 != 0;
            let col = on_col(ch_on);
            // BJT-like collector/emitter bar + insulated MOS gate + outward emitter arrow
            p.line_segment([f.p(-6.5, 3.0), f.p(6.5, 3.0)], Stroke::new(ctx.lw + 1.0, col));
            p.line_segment([f.p(-arm, 0.0), f.p(-3.5, 3.0)], stroke);
            arrow(p, f.p(3.5, 3.0), f.p(arm, 0.0), col, ctx.lw, 4.5 * z);
            p.line_segment([f.p(-7.0, 6.8), f.p(7.0, 6.8)], Stroke::new(ctx.lw, if ch_on { green } else { ctx.tc }));
            if let Some(gp) = pos_of("g") {
                let ag = (gp - f.o).dot(f.u) / f.s;
                let bg = (gp - f.o).dot(f.v) / f.s;
                let pts = vec![f.p(0.0, 6.8), f.p(0.0, bg.max(8.2)), f.p(ag, bg.max(8.2)), gp];
                p.add(Shape::line(pts, Stroke::new(ctx.lw, cm(volt("g")))));
                p.circle_filled(gp, (2.4 * z.sqrt()).max(2.0), cm(volt("g")));
            }
            // anti-parallel free-wheeling diode on the other side
            let dd = st.on & 2 != 0;
            p.line_segment([f.p(-arm, 0.0), f.p(-arm, -8.0)], stroke);
            p.line_segment([f.p(arm, 0.0), f.p(arm, -8.0)], stroke);
            p.line_segment([f.p(-arm, -8.0), f.p(-3.5, -8.0)], stroke);
            p.line_segment([f.p(3.5, -8.0), f.p(arm, -8.0)], stroke);
            p.add(Shape::convex_polygon(
                vec![f.p(3.5, -11.5), f.p(3.5, -4.5), f.p(-3.0, -8.0)],
                if dd { green } else { Color32::TRANSPARENT },
                Stroke::new(1.0, ctx.tc),
            ));
            p.line_segment([f.p(-3.0, -11.5), f.p(-3.0, -4.5)], Stroke::new(1.0, ctx.tc));
            pin_dots(&["c", "e"]);
        }
        "el_nmos" | "el_pmos" => {
            let is_pmos = g.kind == "el_pmos";
            let (Some(pd), Some(ps)) = (pos_of("d"), pos_of("s")) else { return };
            let dv = ps - pd;
            let l = dv.length();
            let u = dv / l.max(1.0);
            let mut v = rot(u);
            if let Some(gp) = pos_of("g")
                && (gp - (pd + dv * 0.5)).dot(v) < 0.0
            {
                v = -v;
            }
            let f = Fr { o: pd + dv * 0.5, u, v, s: z * 1.25 };
            let l = l / f.s;
            if heat > 0.0 {
                let hcol =
                    Color32::from_rgba_unmultiplied(255, (170.0 - 120.0 * heat) as u8, 40, (55.0 + 160.0 * heat) as u8);
                p.circle_filled(f.o, 12.0 * f.s, hcol);
            }
            lead(f.p(-l / 2.0, 0.0), f.p(-8.0, 0.0), volt("d"));
            lead(f.p(8.0, 0.0), f.p(l / 2.0, 0.0), volt("s"));
            let ch_on = st.on & 1 != 0;
            let gm = st.x.first().copied().unwrap_or(0.0);
            let col = if ch_on {
                mix(green, theme::info(ctx.dark), (gm * 200.0).clamp(0.0, 1.0))
            } else {
                ctx.tc.gamma_multiply(0.55)
            };
            p.line_segment([f.p(-8.0, 0.0), f.p(-8.0, 3.0)], stroke);
            p.line_segment([f.p(8.0, 0.0), f.p(8.0, 3.0)], stroke);
            for (x0, x1) in [(-8.0, -4.0), (-2.0, 2.0), (4.0, 8.0)] {
                p.line_segment([f.p(x0, 3.0), f.p(x1, 3.0)], Stroke::new(ctx.lw + 1.1, col));
            }
            p.line_segment([f.p(-7.0, 6.2), f.p(7.0, 6.2)], Stroke::new(ctx.lw, if ch_on { green } else { ctx.tc }));
            if let Some(gp) = pos_of("g") {
                let ag = (gp - f.o).dot(f.u) / f.s;
                let bg = (gp - f.o).dot(f.v) / f.s;
                let pts = vec![f.p(0.0, 6.2), f.p(0.0, bg.max(7.5)), f.p(ag, bg.max(7.5)), gp];
                p.add(Shape::line(pts, Stroke::new(ctx.lw, cm(volt("g")))));
                p.circle_filled(gp, (2.4 * z.sqrt()).max(2.0), cm(volt("g")));
            }
            if let Some(bp) = pos_of("b") {
                lead(f.p(0.0, 3.0), bp, volt("b"));
                if is_pmos {
                    arrow(p, f.p(0.0, 3.0), f.p(0.0, -5.0), ctx.tc, ctx.lw, 4.5 * z);
                } else {
                    arrow(p, f.p(0.0, -5.0), f.p(0.0, 3.0), ctx.tc, ctx.lw, 4.5 * z);
                }
                p.circle_filled(bp, (2.4 * z.sqrt()).max(2.0), cm(volt("b")));
            }
            pin_dots(&["d", "s"]);
        }
        "el_npn" | "el_pnp" => {
            let is_pnp = g.kind == "el_pnp";
            let (Some(pc), Some(pe)) = (pos_of("c"), pos_of("e")) else { return };
            let dv = pe - pc;
            let l = dv.length();
            let u = dv / l.max(1.0);
            let mut v = rot(u);
            if let Some(bp) = pos_of("b")
                && (bp - (pc + dv * 0.5)).dot(v) < 0.0
            {
                v = -v;
            }
            let f = Fr { o: pc + dv * 0.5, u, v, s: z * 1.25 };
            let l = l / f.s;
            if heat > 0.0 {
                let hcol =
                    Color32::from_rgba_unmultiplied(255, (170.0 - 120.0 * heat) as u8, 40, (55.0 + 160.0 * heat) as u8);
                p.circle_filled(f.o, 12.0 * f.s, hcol);
            }
            let ch_on = st.on & 1 != 0;
            let bcol = on_col(ch_on);
            let arm = (l * 0.42).max(7.0);
            p.line_segment([f.p(-6.5, 4.0), f.p(6.5, 4.0)], Stroke::new(ctx.lw + 0.8, bcol));
            lead(pc, f.p(-arm, 0.0), volt("c"));
            p.line_segment([f.p(-arm, 0.0), f.p(-3.5, 4.0)], Stroke::new(ctx.lw, bcol));
            lead(f.p(arm, 0.0), pe, volt("e"));
            if is_pnp {
                arrow(p, f.p(arm, 0.0), f.p(3.5, 4.0), bcol, ctx.lw, 4.5 * z);
            } else {
                arrow(p, f.p(3.5, 4.0), f.p(arm, 0.0), bcol, ctx.lw, 4.5 * z);
            }
            if let Some(bp) = pos_of("b") {
                lead(f.p(0.0, 4.0), bp, volt("b"));
                p.circle_filled(bp, (2.4 * z.sqrt()).max(2.0), cm(volt("b")));
            }
            pin_dots(&["c", "e"]);
        }
        "el_opamp" | "el_comparator" | "el_schmitt" => {
            let z = zr;
            let hw = g.size[0] * 0.38 * z;
            let hh = g.size[1] * 0.42 * z;
            let fill = theme::panel_alt_fill(ctx.dark);
            let tri = vec![Pos2::new(c.x - hw, c.y - hh), Pos2::new(c.x - hw, c.y + hh), Pos2::new(c.x + hw, c.y)];
            p.add(Shape::convex_polygon(tri, fill, stroke));
            for pn in &g.pins {
                let pp = to(pn.pos);
                let inner = Pos2::new(pp.x.clamp(c.x - hw, c.x + hw), pp.y.clamp(c.y - hh, c.y + hh));
                if pn.node >= 0 {
                    let vlt = d.v.get(pn.node as usize).copied().unwrap_or(0.0);
                    p.line_segment([pp, inner], Stroke::new(ctx.lw, cm(vlt)));
                    p.circle_filled(pp, (2.4 * z.sqrt()).max(2.0), cm(vlt));
                }
            }
            if g.kind == "el_opamp" {
                p.text(
                    Pos2::new(c.x - hw + 6.0 * z, c.y - hh * 0.35),
                    Align2::LEFT_CENTER,
                    "+",
                    ctx.small.clone(),
                    ctx.tc,
                );
                p.text(
                    Pos2::new(c.x - hw + 6.0 * z, c.y + hh * 0.35),
                    Align2::LEFT_CENTER,
                    "−",
                    ctx.small.clone(),
                    ctx.tc,
                );
            } else if g.kind == "el_comparator" {
                p.text(
                    Pos2::new(c.x - hw + 6.0 * z, c.y - hh * 0.35),
                    Align2::LEFT_CENTER,
                    "+",
                    ctx.small.clone(),
                    ctx.tc,
                );
                p.text(
                    Pos2::new(c.x - hw + 6.0 * z, c.y + hh * 0.35),
                    Align2::LEFT_CENTER,
                    "−",
                    ctx.small.clone(),
                    ctx.tc,
                );
                p.circle_filled(Pos2::new(c.x + hw - 5.0 * z, c.y), 2.5 * z, on_col(st.on > 0));
            } else {
                // Schmitt hysteresis loop
                let s = 4.0 * z;
                p.add(Shape::line(
                    vec![
                        Pos2::new(c.x - s * 1.4, c.y + s),
                        Pos2::new(c.x + s * 0.4, c.y + s),
                        Pos2::new(c.x + s * 0.4, c.y - s),
                        Pos2::new(c.x + s * 1.2, c.y - s),
                    ],
                    stroke,
                ));
                p.add(Shape::line(
                    vec![
                        Pos2::new(c.x - s * 0.4, c.y + s),
                        Pos2::new(c.x - s * 0.4, c.y - s),
                        Pos2::new(c.x + s * 0.4, c.y - s),
                    ],
                    stroke,
                ));
                if g.label.starts_with("INV") {
                    p.circle(Pos2::new(c.x + hw + 3.0 * z, c.y), 3.0 * z, fill, stroke);
                }
            }
        }
        "el_gate" | "el_dff" | "el_dlatch" | "el_pattern" | "el_adc" | "el_dac" | "el_clock" => {
            let z = zr;
            let r = Rect::from_center_size(c, Vec2::new(g.size[0] * 0.62, g.size[1] * 0.88) * z);
            let fill = theme::panel_alt_fill(ctx.dark);
            p.rect(r, CornerRadius::same(4), fill, stroke, StrokeKind::Inside);
            for pn in &g.pins {
                let pp = to(pn.pos);
                let inner = Pos2::new(pp.x.clamp(r.left(), r.right()), pp.y.clamp(r.top(), r.bottom()));
                if pn.node >= 0 {
                    let vlt = d.v.get(pn.node as usize).copied().unwrap_or(0.0);
                    p.line_segment([pp, inner], Stroke::new(ctx.lw, cm(vlt)));
                    p.circle_filled(pp, (2.4 * z.sqrt()).max(2.0), cm(vlt));
                } else {
                    p.circle_filled(
                        pp,
                        (2.2 * z.sqrt()).max(2.0),
                        theme::domain_color(omp::library::Domain::Signal, ctx.dark),
                    );
                }
            }
            match g.kind.as_str() {
                "el_gate" => {
                    let lbl = if g.label.is_empty() { "GATE" } else { g.label.as_str() };
                    p.text(r.center(), Align2::CENTER_CENTER, lbl, ctx.small.clone(), on_col(st.on > 0));
                    if matches!(lbl, "NOT" | "NAND" | "NOR" | "XNOR") {
                        let out_dir = pos_of("out")
                            .map(|op| {
                                let d = op - r.center();
                                if d.x.abs() >= d.y.abs() {
                                    Vec2::new(d.x.signum(), 0.0)
                                } else {
                                    Vec2::new(0.0, d.y.signum())
                                }
                            })
                            .unwrap_or(Vec2::new(1.0, 0.0));
                        let edge = Pos2::new(
                            r.center().x + out_dir.x * r.width() * 0.5,
                            r.center().y + out_dir.y * r.height() * 0.5,
                        );
                        p.circle(edge + out_dir * (3.0 * z), 2.8 * z, fill, stroke);
                    }
                }
                "el_dff" | "el_dlatch" => {
                    let tag = if g.kind == "el_dff" { "DFF" } else { "DLT" };
                    p.text(r.center() - Vec2::new(0.0, 4.0 * z), Align2::CENTER_CENTER, tag, ctx.small.clone(), ctx.tc);
                    p.text(
                        r.center() + Vec2::new(0.0, 7.0 * z),
                        Align2::CENTER_CENTER,
                        if st.on > 0 { "Q=1" } else { "Q=0" },
                        ctx.small.clone(),
                        on_col(st.on > 0),
                    );
                    if g.kind == "el_dff" {
                        if let Some(cp) = pos_of("clk") {
                            let cy = cp.y.clamp(r.top() + 5.0 * z, r.bottom() - 5.0 * z);
                            p.add(Shape::line(
                                vec![
                                    Pos2::new(r.left(), cy - 3.5 * z),
                                    Pos2::new(r.left() + 5.0 * z, cy),
                                    Pos2::new(r.left(), cy + 3.5 * z),
                                ],
                                stroke,
                            ));
                        }
                        let viol = st.x.first().copied().unwrap_or(0.0) as u64;
                        if viol > 0 {
                            let badge = Pos2::new(r.right() - 4.0 * z, r.top() + 4.0 * z);
                            let err_bg = theme::solid_error_bg(ctx.dark);
                            p.circle_filled(badge, 5.0 * z, err_bg);
                            p.text(badge, Align2::CENTER_CENTER, "!", ctx.small.clone(), theme::on_solid(err_bg));
                        }
                    }
                }
                "el_clock" => {
                    let cy = r.center().y;
                    let w = r.width() * 0.34;
                    let h = r.height() * 0.22;
                    let pts = vec![
                        Pos2::new(r.center().x - w, cy + h),
                        Pos2::new(r.center().x - w * 0.3, cy + h),
                        Pos2::new(r.center().x - w * 0.3, cy - h),
                        Pos2::new(r.center().x + w * 0.3, cy - h),
                        Pos2::new(r.center().x + w * 0.3, cy + h),
                        Pos2::new(r.center().x + w, cy + h),
                    ];
                    p.add(Shape::line(pts, Stroke::new(ctx.lw, on_col(st.on > 0))));
                }
                "el_pattern" => {
                    let word = st.x.first().copied().unwrap_or(0.0).round() as u32;
                    p.text(
                        r.center() - Vec2::new(0.0, 5.0 * z),
                        Align2::CENTER_CENTER,
                        "PAT",
                        ctx.small.clone(),
                        ctx.tc,
                    );
                    p.text(
                        r.center() + Vec2::new(0.0, 6.0 * z),
                        Align2::CENTER_CENTER,
                        format!("0x{word:X}"),
                        ctx.small.clone(),
                        theme::info(ctx.dark),
                    );
                }
                _ => {
                    let tag = if g.kind == "el_adc" { "ADC" } else { "DAC" };
                    let code = st.x.first().copied().unwrap_or(0.0).round() as u32;
                    p.text(r.center() - Vec2::new(0.0, 5.0 * z), Align2::CENTER_CENTER, tag, ctx.small.clone(), ctx.tc);
                    p.text(
                        r.center() + Vec2::new(0.0, 6.0 * z),
                        Align2::CENTER_CENTER,
                        format!("{code}"),
                        ctx.small.clone(),
                        theme::accent(ctx.dark),
                    );
                }
            }
        }
        "el_saturable_inductor" => {
            let Some((f, l)) = two("p", "n") else { return };
            let h = 15.0f32;
            lead(f.p(-l / 2.0, 0.0), f.p(-h, 0.0), volt("p"));
            lead(f.p(h, 0.0), f.p(l / 2.0, 0.0), volt("n"));
            let mut pts = vec![];
            for j in 0..4 {
                for t in 0..=10 {
                    let ph = std::f32::consts::PI * t as f32 / 10.0;
                    let a = -h + (2.0 * h) * (j as f32 + 0.5 - 0.5 * ph.cos()) / 4.0;
                    pts.push(f.p(a, -6.0 * ph.sin()));
                }
            }
            p.add(Shape::line(pts, stroke));
            p.line_segment([f.p(-h, 4.0), f.p(h, 4.0)], Stroke::new(1.4, ctx.tc));
            p.line_segment([f.p(-h, 7.0), f.p(h, 7.0)], Stroke::new(1.4, ctx.tc));
            pin_dots(&["p", "n"]);
        }
        "el_peltier" => {
            let z = zr;
            let r = Rect::from_center_size(c, Vec2::new(g.size[0] * 0.65, g.size[1] * 0.78) * z);
            let fill = theme::panel_alt_fill(ctx.dark);
            if heat > 0.0 {
                let hcol =
                    Color32::from_rgba_unmultiplied(255, (170.0 - 120.0 * heat) as u8, 40, (55.0 + 160.0 * heat) as u8);
                p.rect_filled(r.expand(4.0 * z), CornerRadius::same(6), hcol);
            }
            p.rect(r, CornerRadius::same(4), fill, stroke, StrokeKind::Inside);
            for pn in &g.pins {
                let pp = to(pn.pos);
                let inner = Pos2::new(pp.x.clamp(r.left(), r.right()), pp.y.clamp(r.top(), r.bottom()));
                if pn.node >= 0 {
                    let vlt = d.v.get(pn.node as usize).copied().unwrap_or(0.0);
                    p.line_segment([pp, inner], Stroke::new(ctx.lw, cm(vlt)));
                    p.circle_filled(pp, (2.4 * z.sqrt()).max(2.0), cm(vlt));
                }
            }
            // cold (top) & hot (bottom) bands + TEC pellets
            p.rect_filled(
                Rect::from_min_max(r.left_top() + Vec2::splat(2.0), Pos2::new(r.right() - 2.0, r.top() + 5.0 * z)),
                1.0,
                Color32::from_rgb(80, 175, 240),
            );
            p.rect_filled(
                Rect::from_min_max(
                    Pos2::new(r.left() + 2.0, r.bottom() - 5.0 * z),
                    r.right_bottom() - Vec2::splat(2.0),
                ),
                1.0,
                Color32::from_rgb(235, 95, 70),
            );
            p.text(r.center(), Align2::CENTER_CENTER, "TEC", ctx.small.clone(), ctx.tc);
        }
        "el_voice_coil" => {
            let z = zr;
            let r = Rect::from_center_size(c, Vec2::new(g.size[0] * 0.56, g.size[1] * 0.72) * z);
            let fill = theme::panel_alt_fill(ctx.dark);
            p.rect(r, CornerRadius::same(4), fill, stroke, StrokeKind::Inside);
            for pn in &g.pins {
                let pp = to(pn.pos);
                let inner = Pos2::new(pp.x.clamp(r.left(), r.right()), pp.y.clamp(r.top(), r.bottom()));
                if pn.node >= 0 {
                    let vlt = d.v.get(pn.node as usize).copied().unwrap_or(0.0);
                    p.line_segment([pp, inner], Stroke::new(ctx.lw, cm(vlt)));
                    p.circle_filled(pp, (2.4 * z.sqrt()).max(2.0), cm(vlt));
                }
            }
            // coil + cone facing right toward shaft
            let cone = vec![
                Pos2::new(r.center().x - 2.0 * z, r.center().y - 6.0 * z),
                Pos2::new(r.right() - 4.0 * z, r.top() + 4.0 * z),
                Pos2::new(r.right() - 4.0 * z, r.bottom() - 4.0 * z),
                Pos2::new(r.center().x - 2.0 * z, r.center().y + 6.0 * z),
            ];
            p.add(Shape::closed_line(cone, stroke));
            p.text(
                Pos2::new(r.left() + 10.0 * z, r.center().y),
                Align2::CENTER_CENTER,
                "Bl",
                ctx.small.clone(),
                ctx.tc,
            );
        }
        "el_solenoid" => {
            let z = zr;
            let r = Rect::from_center_size(c, Vec2::new(g.size[0] * 0.65, g.size[1] * 0.78) * z);
            let fill = theme::panel_alt_fill(ctx.dark);
            p.rect(r, CornerRadius::same(4), fill, stroke, StrokeKind::Inside);
            for pn in &g.pins {
                let pp = to(pn.pos);
                let inner = Pos2::new(pp.x.clamp(r.left(), r.right()), pp.y.clamp(r.top(), r.bottom()));
                if pn.node >= 0 {
                    let vlt = d.v.get(pn.node as usize).copied().unwrap_or(0.0);
                    p.line_segment([pp, inner], Stroke::new(ctx.lw, cm(vlt)));
                    p.circle_filled(pp, (2.4 * z.sqrt()).max(2.0), cm(vlt));
                }
            }
            let x_disp = (st.x.first().copied().unwrap_or(0.0) * 500.0).clamp(-4.0, 4.0) * z;
            let plunger = Rect::from_center_size(
                r.center() + Vec2::new(x_disp, 0.0),
                Vec2::new(r.width() * 0.45, r.height() * 0.36),
            );
            p.rect_filled(plunger, CornerRadius::same(2), theme::accent(ctx.dark).gamma_multiply(0.75));
            let fem = st.x.get(2).copied().unwrap_or(0.0);
            p.text(
                Pos2::new(r.center().x, r.bottom() - 3.0 * z),
                Align2::CENTER_BOTTOM,
                format!("F={} N", fmt2(fem as f64)),
                ctx.small.clone(),
                ctx.tc,
            );
        }
        "el_vcvs" | "el_vccs" | "el_ccvs" | "el_cccs" => {
            let Some((f, l)) = two("p", "n") else { return };
            lead(f.p(-l / 2.0, 0.0), f.p(-11.0, 0.0), volt("p"));
            lead(f.p(11.0, 0.0), f.p(l / 2.0, 0.0), volt("n"));
            let pts = vec![f.p(-11.0, 0.0), f.p(0.0, -11.0), f.p(11.0, 0.0), f.p(0.0, 11.0)];
            p.add(Shape::closed_line(pts, stroke));
            let cur = matches!(g.kind.as_str(), "el_vccs" | "el_cccs");
            if cur {
                arrow(p, f.p(5.0, 0.0), f.p(-5.0, 0.0), ctx.tc, ctx.lw, 5.0 * z);
            } else {
                p.text(f.p(-5.0, 0.0), Align2::CENTER_CENTER, "+", ctx.small.clone(), ctx.tc);
                p.text(f.p(5.0, 0.0), Align2::CENTER_CENTER, "−", ctx.small.clone(), ctx.tc);
            }
            for nm in ["cp", "cn"] {
                if let Some(pp) = pos_of(nm) {
                    p.line_segment([pp, f.o + (pp - f.o).normalized() * 11.0 * z], Stroke::new(ctx.lw, cm(volt(nm))));
                }
            }
            pin_dots(&["p", "n", "cp", "cn"]);
        }
        "el_transformer" | "el_ideal_transformer" | "el_coupled_inductors" => {
            let (Some(a1), Some(b1), Some(a2), Some(b2)) = (pos_of("p1"), pos_of("n1"), pos_of("p2"), pos_of("n2"))
            else {
                return;
            };
            let m1 = a1 + (b1 - a1) * 0.5;
            let m2 = a2 + (b2 - a2) * 0.5;
            let cen = m1 + (m2 - m1) * 0.5;
            for (pa, pb, m, na, nb) in [(a1, b1, m1, "p1", "n1"), (a2, b2, m2, "p2", "n2")] {
                let dv = pb - pa;
                let l = dv.length() / z;
                let u = dv / (l * z).max(1.0);
                let mut v = rot(u);
                // the coil bulges toward the core
                if (cen - m).dot(v) < 0.0 {
                    v = -v;
                }
                let f = Fr { o: m, u, v, s: z };
                let h = (l * 0.5 - 4.0).clamp(6.0, 18.0);
                lead(f.p(-l / 2.0, 0.0), f.p(-h, 0.0), volt(na));
                lead(f.p(h, 0.0), f.p(l / 2.0, 0.0), volt(nb));
                let mut pts = vec![];
                for j in 0..4 {
                    for t in 0..=10 {
                        let ph = std::f32::consts::PI * t as f32 / 10.0;
                        let a = -h + (2.0 * h) * (j as f32 + 0.5 - 0.5 * ph.cos()) / 4.0;
                        pts.push(f.p(a, 5.5 * ph.sin()));
                    }
                }
                p.add(Shape::line(pts, stroke));
                // polarity dot at p
                p.circle_filled(f.p(-h, 9.0), 1.8 * z.sqrt(), ctx.tc);
            }
            // core
            let dir = (b1 - a1).normalized();
            for off in [-1.5f32, 1.5] {
                let o = cen + (m2 - m1).normalized() * off * z;
                p.line_segment([o - dir * 17.0 * z, o + dir * 17.0 * z], Stroke::new(1.2, ctx.tc));
            }
            pin_dots(&["p1", "n1", "p2", "n2"]);
        }
        "el_half_bridge" | "el_hbridge" | "el_inverter3" => {
            let z = zr;
            let r = Rect::from_center_size(c, Vec2::new(g.size[0] * 0.56, g.size[1] * 0.9) * z);
            if heat > 0.0 {
                let hcol =
                    Color32::from_rgba_unmultiplied(255, (170.0 - 120.0 * heat) as u8, 40, (55.0 + 160.0 * heat) as u8);
                p.rect_filled(r.expand(4.0 * z), CornerRadius::same(6), hcol);
            }
            p.rect(
                r,
                CornerRadius::same(4),
                theme::panel_alt_fill(ctx.dark),
                stroke,
                StrokeKind::Inside,
            );
            for pn in &g.pins {
                let pp = to(pn.pos);
                let inner = Pos2::new(pp.x.clamp(r.left(), r.right()), pp.y.clamp(r.top(), r.bottom()));
                let vlt = if pn.node >= 0 { d.v.get(pn.node as usize).copied().unwrap_or(0.0) } else { 0.0 };
                if pn.node >= 0 {
                    p.line_segment([pp, inner], Stroke::new(ctx.lw, cm(vlt)));
                    p.circle_filled(pp, (2.4 * z.sqrt()).max(2.0), cm(vlt));
                }
            }
            let nleg = st.x.len() / 3;
            let n = match g.kind.as_str() {
                "el_inverter3" => 3,
                "el_hbridge" => 2,
                _ => 1,
            };
            let _ = nleg;
            for k in 0..n {
                let cx = r.left() + r.width() * (k as f32 + 0.5) / n as f32;
                let (duty, hi, lo) = (
                    st.x.get(3 * k).copied().unwrap_or(0.0),
                    st.x.get(3 * k + 1).copied().unwrap_or(0.0),
                    st.x.get(3 * k + 2).copied().unwrap_or(0.0),
                );
                let bw = (r.width() / n as f32 * 0.5).min(14.0 * z);
                let bh = r.height() * 0.2;
                let top = r.top() + r.height() * 0.1;
                let boxes = [
                    (Rect::from_min_size(Pos2::new(cx - bw / 2.0, top), Vec2::new(bw, bh)), hi),
                    (Rect::from_min_size(Pos2::new(cx - bw / 2.0, top + bh * 1.2), Vec2::new(bw, bh)), lo),
                ];
                if st.x.len() >= 3 * (k + 1) && !(hi == 0.0 && lo == 0.0 && duty > 0.0 && st.x.len() == 3 * n && false)
                {
                    for (rc, on) in boxes {
                        p.rect_filled(rc, 2.0, if on > 0.5 { green } else { ctx.tc.gamma_multiply(0.18) });
                    }
                }
                // duty bar
                let bar =
                    Rect::from_min_size(Pos2::new(cx - bw / 2.0, top + bh * 2.5), Vec2::new(bw, 4.0 * z.max(0.8)));
                p.rect_filled(bar, 1.0, ctx.tc.gamma_multiply(0.2));
                p.rect_filled(
                    Rect::from_min_size(bar.min, Vec2::new(bar.width() * duty.clamp(0.0, 1.0), bar.height())),
                    1.0,
                    theme::accent(ctx.dark),
                );
            }
            p.text(
                Pos2::new(r.center().x, r.bottom() - 3.0 * z),
                Align2::CENTER_BOTTOM,
                match g.kind.as_str() {
                    "el_inverter3" => "3~",
                    "el_hbridge" => "H",
                    _ => "½H",
                },
                ctx.small.clone(),
                ctx.tc,
            );
        }
        "el_pmsm" | "el_induction" => {
            let z = zr;
            let rad = 19.0 * z;
            for pn in g.pins.iter().filter(|x| x.node >= 0) {
                let pp = to(pn.pos);
                let dir = (c - pp).normalized();
                let vlt = d.v.get(pn.node as usize).copied().unwrap_or(0.0);
                p.line_segment([pp, c - dir * rad], Stroke::new(ctx.lw, cm(vlt)));
                p.circle_filled(pp, (2.4 * z.sqrt()).max(2.0), cm(vlt));
            }
            p.circle(c, rad, theme::panel_alt_fill(ctx.dark), stroke);
            p.text(
                c - Vec2::new(0.0, 5.0 * z),
                Align2::CENTER_CENTER,
                if g.kind == "el_pmsm" { "PM" } else { "IM" },
                ctx.font.clone(),
                ctx.tc,
            );
            p.text(c + Vec2::new(0.0, 7.0 * z), Align2::CENTER_CENTER, "3~", ctx.small.clone(), ctx.tc);
            let th = st.x.get(1).copied().unwrap_or(0.0);
            p.line_segment(
                [c + Vec2::new(th.cos(), th.sin()) * rad * 0.55, c + Vec2::new(th.cos(), th.sin()) * rad * 0.95],
                Stroke::new(2.0, theme::warn(ctx.dark)),
            );
            if let Some(sp) = pos_of("sense") {
                let _ = sp;
            }
        }
        "el_foc" | "el_vhz" | "el_dc_ctrl" | "el_afe_ctrl" | "el_dab_ctrl" => {
            let z = zr;
            let r = Rect::from_center_size(c, Vec2::new(g.size[0], g.size[1] * 0.9) * z);
            p.rect(
                r,
                CornerRadius::same(5),
                theme::hover_fill(ctx.dark),
                stroke,
                StrokeKind::Inside,
            );
            for pn in &g.pins {
                let pp = to(pn.pos);
                p.circle_filled(
                    pp,
                    (2.4 * z.sqrt()).max(2.0),
                    theme::domain_color(omp::library::Domain::Signal, ctx.dark),
                );
                let _ = pn;
            }
            let x = |i: usize| st.x.get(i).copied().unwrap_or(0.0) as f64;
            let txt = match g.kind.as_str() {
                "el_foc" => format!("n* {} rpm\nid* {}  iq* {} A", fmt2(x(0)), fmt2(x(2)), fmt2(x(3))),
                "el_vhz" => format!("f = {} Hz\nV̂ = {} V", fmt2(x(0)), fmt2(x(1))),
                "el_afe_ctrl" => format!("Vdc* {} V\nid* {} A  P {} kW", fmt2(x(0)), fmt2(x(1)), fmt2(x(3) / 1000.0)),
                "el_dab_ctrl" => format!("Vout* {} V\nD = {}°  i* {} A", fmt2(x(0)), fmt2(x(2)), fmt2(x(3))),
                _ => format!("n* {} rpm\ni* {} A", fmt2(x(0)), fmt2(x(1))),
            };
            p.text(r.center(), Align2::CENTER_CENTER, txt, ctx.small.clone(), ctx.tc);
            let _ = ac;
        }
        _ => {
            let z = zr;
            let r = Rect::from_center_size(c, Vec2::new(g.size[0] * 0.7, g.size[1] * 0.7) * z);
            p.rect_stroke(r, CornerRadius::same(4), stroke, StrokeKind::Inside);
            p.text(c, Align2::CENTER_CENTER, g.kind.trim_start_matches("el_"), ctx.small.clone(), ctx.tc);
            for pn in &g.pins {
                p.circle_filled(to(pn.pos), 2.4 * z.sqrt(), ctx.wall);
            }
        }
    }
    let _ = viewkit::theme;
}

#[cfg(test)]
mod label_tests {
    use super::*;

    #[test]
    fn labels_move_off_wires_and_earlier_labels() {
        let rect = |x: f32| Rect::from_min_size(Pos2::new(x, 0.0), Vec2::new(10.0, 10.0));
        let cands = [rect(0.0), rect(20.0), rect(40.0)];
        let wire = [[Pos2::new(5.0, -5.0), Pos2::new(5.0, 15.0)]];
        assert_eq!(place_label(&cands, &[rect(22.0)], &[], 0, &wire), rect(40.0));
        assert_eq!(place_label(&cands, &[], &[], 0, &[]), rect(0.0));
    }
}
