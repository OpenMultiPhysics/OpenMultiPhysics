//! Runs a study (transient, static, modal) for every active case and collects results,
//! followed by additional analyses (WBM acoustics).

use crate::assemble::{self, Built, EvalCache, Visual};
use crate::model::{Project, StudyKind};
use crate::wbm_link::{BodyHistory, Spectrum};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

/// State of all visual entities at one instant.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Snapshot {
    pub t: f64,
    /// pos + quat per body (body id order)
    pub bodies: Vec<[f64; 7]>,
    pub nodes: Vec<[f32; 3]>,
    /// per multiphysics part: x, y, z, T per node
    pub mp: Vec<Vec<[f32; 4]>>,
    /// scalar field per global node (Tetra 4_P parts; empty if none)
    pub field: Vec<f32>,
    /// von Mises stress per element, per stress part
    pub stress: Vec<Vec<f32>>,
    /// force (3) and moment (3) of each arrow of `CaseResult::arrows`, absolute frame
    #[serde(default)]
    pub arrows: Vec<[f32; 6]>,
    /// particle positions per particle cloud
    #[serde(default)]
    pub particles: Vec<Vec<[f32; 3]>>,
    /// deformable terrain windows: (x0, y0, heights)
    #[serde(default)]
    pub terrain: Vec<(f32, f32, Vec<f32>)>,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Mode {
    pub freq: f64,
    pub damping: f64,
    /// one cycle of the mode shape
    pub frames: Vec<Snapshot>,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ChannelMeta {
    pub comp: String,
    pub name: String,
    pub unit: String,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct CaseResult {
    pub case: usize,
    pub case_name: String,
    pub kind: StudyKind,
    pub channels: Vec<ChannelMeta>,
    pub time: Vec<f64>,
    /// data[channel][sample]
    pub data: Vec<Vec<f64>>,
    pub frames: Vec<Snapshot>,
    pub modes: Vec<Mode>,
    pub spectra: Vec<Spectrum>,
    pub visuals: Vec<Visual>,
    /// force / moment arrows recorded in the frames
    #[serde(default)]
    pub arrows: Vec<assemble::ArrowMeta>,
    /// complex fields (acoustic pressure) for the 3D field viewer
    #[serde(default)]
    pub fields: Vec<crate::wbm_link::FieldResult>,
    /// scalar result metrics: (component, name, value, unit)
    #[serde(default)]
    pub metrics: Vec<(String, String, f64, String)>,
    pub size: f64,
    pub log: Vec<String>,
    pub error: Option<String>,
    pub wall_time: f64,
    pub n_coords: (usize, usize, usize),
    /// name and unit of the scalar node field of `Snapshot::field` ("" if none)
    #[serde(default)]
    pub field_name: String,
}

pub enum RunMsg {
    Progress { case: usize, frac: f32 },
    Done(Box<CaseResult>),
    Finished,
}

pub fn snapshot(b: &mut Built, t: f64) -> Snapshot {
    let bodies = (0..b.n_bodies as i32)
        .map(|i| {
            let s = b.sim.body_get(i);
            [s[0], s[1], s[2], s[3], s[4], s[5], s[6]]
        })
        .collect();
    let nn = b.sim.node_count();
    let pos = b.sim.nodes_pos(0, nn);
    let nodes = pos.chunks(3).map(|c| [c[0] as f32, c[1] as f32, c[2] as f32]).collect();
    let mp = b
        .mp_solids
        .clone()
        .iter()
        .map(|s| b.sim.mp_nodes(*s).chunks(4).map(|c| [c[0] as f32, c[1] as f32, c[2] as f32, c[3] as f32]).collect())
        .collect();
    let field = if b.has_field { b.sim.nodes_field(0, nn).into_iter().map(|v| v as f32).collect() } else { vec![] };
    let stress = b.stress_parts.clone().iter().map(|(p, n)| b.sim.fe_part_stress(*p, *n).into_iter().map(|v| v as f32).collect()).collect();
    let arrows = b
        .arrows
        .clone()
        .iter()
        .map(|a| match a.src {
            assemble::ArrowSrc::Item(i) => {
                let v = b.sim.item_get(i);
                let g = |k: usize| v.get(k).copied().unwrap_or(0.0) as f32;
                [g(0), g(1), g(2), g(3), g(4), g(5)]
            }
            assemble::ArrowSrc::Contact(body) => {
                let e = b.sim.body_get_ext(body);
                [e[3] as f32, e[4] as f32, e[5] as f32, e[6] as f32, e[7] as f32, e[8] as f32]
            }
        })
        .collect();
    // particle clouds (id >= 0) and peridynamic matter (id = -(peri + 1))
    let particles = b.clouds.clone().iter().map(|(c, n)| if *c >= 0 { b.sim.particles_get(*c, *n) } else { b.sim.peri_nodes(-c - 1) }).collect();
    // deformable terrain: a window centered on the vehicle (snapped to the grid step)
    let terrain = b
        .terrains
        .clone()
        .iter()
        .map(|d| {
            let c = b.sim.body_get(d.body);
            let x0 = ((c[0] - d.dx * (d.nx as f64 - 1.0) / 2.0) / d.dx).round() * d.dx;
            let y0 = ((c[1] - d.dx * (d.ny as f64 - 1.0) / 2.0) / d.dx).round() * d.dx;
            (x0 as f32, y0 as f32, b.sim.terrain_heights(d.vehicle, x0, y0, d.dx, d.dx, d.nx, d.ny))
        })
        .collect();
    Snapshot { t, bodies, nodes, mp, field, stress, arrows, particles, terrain }
}

fn record(b: &mut Built, data: &mut [Vec<f64>]) {
    let mut cache = EvalCache::default();
    for (i, ch) in b.channels.iter().enumerate() {
        data[i].push(assemble::eval_probe(&mut b.sim, &mut cache, &ch.probe));
    }
}

/// Orients the triangles of closed surfaces outward: consistent winding across shared edges
/// (each edge traversed in opposite directions by its two triangles), then each connected shell
/// flipped if its enclosed volume is negative.
pub fn orient_outward(tris: &mut [[u32; 3]], x: &[[f64; 3]]) {
    let mut edges: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    for (i, t) in tris.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            edges.entry((a.min(b), a.max(b))).or_default().push(i);
        }
    }
    let has = |t: &[u32; 3], a: u32, b: u32| (0..3).any(|k| t[k] == a && t[(k + 1) % 3] == b);
    let mut shell = vec![usize::MAX; tris.len()];
    let mut nshell = 0;
    for start in 0..tris.len() {
        if shell[start] != usize::MAX {
            continue;
        }
        shell[start] = nshell;
        let mut stack = vec![start];
        while let Some(i) = stack.pop() {
            let t = tris[i];
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                for &j in &edges[&(a.min(b), a.max(b))] {
                    if j == i || shell[j] != usize::MAX {
                        continue;
                    }
                    // a consistent neighbor runs the shared edge as b → a
                    if has(&tris[j], a, b) {
                        tris[j].swap(1, 2);
                    }
                    shell[j] = nshell;
                    stack.push(j);
                }
            }
        }
        nshell += 1;
    }
    let mut vol = vec![0.0f64; nshell];
    for (i, t) in tris.iter().enumerate() {
        let (p, q, r) = (x[t[0] as usize], x[t[1] as usize], x[t[2] as usize]);
        vol[shell[i]] += p[0] * (q[1] * r[2] - q[2] * r[1]) - p[1] * (q[0] * r[2] - q[2] * r[0]) + p[2] * (q[0] * r[1] - q[1] * r[0]);
    }
    for (i, t) in tris.iter_mut().enumerate() {
        if vol[shell[i]] < 0.0 {
            t.swap(1, 2);
        }
    }
}

/// A flexible FE part whose surface vibration feeds an additional analysis.
struct FlexTrack {
    name: String,
    /// global node ids of the surface nodes
    ids: Vec<i32>,
    /// surface triangles (indices into `ids`), outward
    tris: Vec<[u32; 3]>,
    /// initial node positions
    x0: Vec<[f64; 3]>,
    /// transient: output times and node positions
    time: Vec<f64>,
    pos: Vec<Vec<[f64; 3]>>,
    /// frequency-domain: complex node velocity amplitudes per frequency
    harmonic: Option<Vec<Vec<[num_complex::Complex64; 3]>>>,
}

/// Channels that respond linearly to small state changes (positions, displacements,
/// velocities, angles): they get amplitude / phase spectra in a frequency-domain study.
fn harmonic_channel(c: &ChannelMeta) -> bool {
    matches!(c.unit.as_str(), "m" | "m/s" | "rad" | "rad/s" | "deg") && !c.name.contains('|') && !c.name.contains("quaternion") && !c.name.contains("max")
}

/// Name (with unit) of the scalar node field of a model's Tetra 4_P parts.
pub fn scalar_field_name(project: &Project) -> String {
    let physics = |c: &crate::model::Component| match c.params.get("physics") {
        Some(crate::model::Value::Choice(s)) => s.clone(),
        _ => String::new(),
    };
    let kinds: Vec<String> = project.components.iter().filter(|c| c.kind == "fe_solid").map(physics).filter(|s| s.starts_with("Scalar field")).collect();
    let elec = kinds.iter().any(|s| s.contains("electrostatics"));
    let heat = kinds.iter().any(|s| s.contains("heat"));
    match (elec, heat) {
        (true, false) => "electric potential [V]".into(),
        (false, true) => "temperature (heat conduction) [K]".into(),
        (true, true) => "potential [V] / temperature [K]".into(),
        _ => String::new(),
    }
}

/// Error / log text of a run stopped with the cancel flag.
pub const STOPPED: &str = "stopped by user";

/// Runs one case. `progress` receives fractions in [0, 1]. Setting `cancel` stops it: a
/// transient study keeps the steps computed so far, other studies end with [`STOPPED`].
pub fn run_case(project: &Project, case: usize, cancel: &AtomicBool, progress: &mut dyn FnMut(f32)) -> CaseResult {
    let t0 = Instant::now();
    let st = &project.study;
    let case_name = project.cases.cases.get(case).map(|c| c.name.clone()).unwrap_or_else(|| format!("Case {}", case + 1));
    let mut res = CaseResult {
        case,
        case_name,
        kind: st.kind,
        channels: vec![],
        time: vec![],
        data: vec![],
        frames: vec![],
        modes: vec![],
        spectra: vec![],
        visuals: vec![],
        arrows: vec![],
        fields: vec![],
        metrics: vec![],
        size: 1.0,
        log: vec![],
        error: None,
        wall_time: 0.0,
        n_coords: (0, 0, 0),
        field_name: scalar_field_name(project),
    };
    let issues = crate::validate::validate(project);
    let errors: Vec<String> = issues.iter().filter(|i| i.error).map(|i| i.text(project)).collect();
    if !errors.is_empty() {
        res.error = Some(format!("the model is not valid:\n  • {}", errors.join("\n  • ")));
        return res;
    }
    for w in issues.iter().filter(|i| !i.error) {
        res.log.push(format!("warning: {}", w.text(project)));
    }
    let mut b = match assemble::assemble(project, case) {
        Ok(b) => b,
        Err(e) => {
            res.error = Some(e);
            return res;
        }
    };
    res.log.append(&mut b.log);
    res.channels = b.channels.iter().map(|c| ChannelMeta { comp: c.comp.clone(), name: c.name.clone(), unit: c.unit.clone() }).collect();
    res.visuals = b.visuals.clone();
    res.arrows = b.arrows.clone();
    res.size = b.size;
    res.data = vec![vec![]; b.channels.len()];
    b.sim.set_solver(st.linear_solver().code());
    b.sim.set_integrator(st.integrator.code(), st.max_iters, st.tol);
    b.sim.set_contact(st.stiff_contact, st.contact_model.code());
    // `cancel` outlives `b` (dropped at the end of this function)
    b.sim.set_cancel(Some(cancel));
    let stop = || if cancel.load(Ordering::Relaxed) { Err(STOPPED.to_string()) } else { Ok(()) };
    // bodies whose motion feeds additional analyses
    let tracked: Vec<i32> = b.analyses.iter().filter_map(|a| a.body.map(|x| x.0)).collect();
    let mut hist: HashMap<i32, BodyHistory> = HashMap::new();
    for id in &tracked {
        let s = b.sim.body_get(*id);
        hist.insert(*id, BodyHistory { time: vec![], state: vec![], pos: [s[0], s[1], s[2]], quat: [s[3], s[4], s[5], s[6]] });
    }
    let sample_bodies = |b: &mut Built, hist: &mut HashMap<i32, BodyHistory>, t: f64| {
        for (id, h) in hist.iter_mut() {
            let s = b.sim.body_get(*id);
            h.time.push(t);
            h.state.push([s[7], s[8], s[9], s[10], s[11], s[12]]);
        }
    };
    // flexible FE parts feeding additional analyses: surface (global node ids, triangles over
    // them) and the position history of their nodes
    let mut flex: HashMap<u32, FlexTrack> = HashMap::new();
    for a in &b.analyses {
        let Some(fe) = a.fe else { continue };
        if flex.contains_key(&fe) {
            continue;
        }
        let mesh = b.visuals.iter().find_map(|v| match v {
            assemble::Visual::Mesh { comp, src: assemble::NodeSrc::Global, nodes, tris, .. } if *comp == fe => Some((nodes.clone(), tris.clone())),
            _ => None,
        });
        if let Some((nodes, tris)) = mesh {
            // compact to the surface nodes
            let mut map: HashMap<u32, u32> = HashMap::new();
            let mut ids = vec![];
            let mut t2 = Vec::with_capacity(tris.len());
            for t in tris.iter() {
                let mut q = [0u32; 3];
                for j in 0..3 {
                    let n = map.len() as u32;
                    q[j] = *map.entry(t[j]).or_insert_with(|| {
                        ids.push(nodes[t[j] as usize]);
                        n
                    });
                }
                t2.push(q);
            }
            let x0: Vec<[f64; 3]> = ids.iter().map(|i| {
                let s = b.sim.node_get(*i);
                [s[0], s[1], s[2]]
            }).collect();
            orient_outward(&mut t2, &x0);
            let name = project.comp(fe).map(|c| c.name.clone()).unwrap_or_default();
            flex.insert(fe, FlexTrack { name, ids, tris: t2, x0, time: vec![], pos: vec![], harmonic: None });
        }
    }
    let sample_flex = |b: &mut Built, flex: &mut HashMap<u32, FlexTrack>, t: f64| {
        for f in flex.values_mut() {
            f.time.push(t);
            f.pos.push(f.ids.iter().map(|i| {
                let s = b.sim.node_get(*i);
                [s[0], s[1], s[2]]
            }).collect());
        }
    };
    // frequency-domain study: complex velocity amplitudes of the tracked bodies, (freqs, [v; ω])
    let mut harmonic: HashMap<i32, (Vec<f64>, Vec<[num_complex::Complex64; 6]>)> = HashMap::new();
    let mut harmonic_freqs: Vec<f64> = vec![];
    let has_analysis = !b.analyses.is_empty();
    let chrono_frac = if has_analysis { 0.6 } else { 1.0 };
    let r: Result<(), String> = (|| {
        b.sim.initialize()?;
        stop()?;
        if let Ok(n) = b.sim.num_coords() {
            res.n_coords = n;
            res.log.push(format!("Chrono system: {} position coords, {} velocity coords, {} constraints", n.0, n.1, n.2));
        }
        match st.kind {
            StudyKind::Transient => {
                let dt = st.dt.max(1e-9);
                let nsteps = (st.t_end / dt).ceil().max(1.0) as usize;
                let every = ((st.out_dt / dt).round() as usize).max(1);
                res.time.push(0.0);
                record(&mut b, &mut res.data);
                res.frames.push(snapshot(&mut b, 0.0));
                sample_bodies(&mut b, &mut hist, 0.0);
                for k in 1..=nsteps {
                    if cancel.load(Ordering::Relaxed) {
                        res.log.push(format!("cancelled at t = {:.4} s", b.sim.time()));
                        break;
                    }
                    b.sim.step(dt)?;
                    if k % every == 0 || k == nsteps {
                        let t = b.sim.time();
                        res.time.push(t);
                        record(&mut b, &mut res.data);
                        res.frames.push(snapshot(&mut b, t));
                        sample_bodies(&mut b, &mut hist, t);
                        sample_flex(&mut b, &mut flex, t);
                        progress(chrono_frac * k as f32 / nsteps as f32);
                    }
                }
            }
            StudyKind::Static => {
                res.time.push(0.0);
                record(&mut b, &mut res.data);
                res.frames.push(snapshot(&mut b, 0.0));
                b.sim.do_static(st.static_nonlinear)?;
                stop()?;
                res.time.push(1.0);
                record(&mut b, &mut res.data);
                res.frames.push(snapshot(&mut b, 1.0));
                res.log.push("static equilibrium reached (frame 0: initial, frame 1: equilibrium)".into());
            }
            StudyKind::Modal => {
                if st.modal_preload {
                    b.sim.do_static(st.static_nonlinear)?;
                    res.log.push("static pre-load equilibrium computed before the modal analysis".into());
                    stop()?;
                }
                res.time.push(0.0);
                record(&mut b, &mut res.data);
                res.frames.push(snapshot(&mut b, 0.0));
                progress(0.1);
                let modes = b.sim.modal_solve(st.n_modes.max(1), st.damped_modal)?;
                stop()?;
                res.log.push(format!("Chrono::Modal: {} {} modes found", modes.len(), if st.damped_modal { "damped" } else { "undamped" }));
                let amp = 0.08 * b.size;
                let nph = 24;
                for (i, (f, z)) in modes.iter().enumerate() {
                    stop()?;
                    let mut frames = Vec::with_capacity(nph);
                    for k in 0..nph {
                        let ph = 2.0 * std::f64::consts::PI * k as f64 / nph as f64;
                        b.sim.modal_show(i, amp, ph)?;
                        frames.push(snapshot(&mut b, ph));
                    }
                    res.modes.push(Mode { freq: *f, damping: *z, frames });
                    progress(chrono_frac * (0.1 + 0.9 * (i + 1) as f32 / modes.len().max(1) as f32));
                }
                b.sim.modal_restore();
            }
            StudyKind::Frequency => {
                if st.modal_preload {
                    b.sim.do_static(st.static_nonlinear)?;
                    res.log.push("static pre-load equilibrium computed before the frequency response".into());
                    stop()?;
                }
                let freqs = crate::model::sweep_freqs(st.f_min, st.f_max, st.n_freq, st.freq_log);
                // radiating surfaces vibrate about the (pre-loaded) equilibrium
                for f in flex.values_mut() {
                    f.x0 = f.ids.iter().map(|i| {
                        let s = b.sim.node_get(*i);
                        [s[0], s[1], s[2]]
                    }).collect();
                }
                let nch = b.channels.len();
                let mut base = vec![vec![]; nch];
                record(&mut b, &mut base);
                res.time.push(0.0);
                record(&mut b, &mut res.data);
                res.frames.push(snapshot(&mut b, 0.0));
                progress(chrono_frac * 0.05);
                let t1 = Instant::now();
                let ndof = b.sim.freq_response(&freqs, st.loss_factor)?;
                res.log.push(format!(
                    "frequency response: {} frequencies {}–{} Hz, {ndof} DOF, loss factor η = {} ({:.2} s)",
                    freqs.len(),
                    crate::model::fmt_num(freqs[0]),
                    crate::model::fmt_num(*freqs.last().unwrap()),
                    st.loss_factor,
                    t1.elapsed().as_secs_f64()
                ));
                // every output channel that is linear in the state: Re / Im parts from the
                // state x0 + s·Re(X e^{iφ}) at φ = 0 and φ = −π/2 (s small: exact linearization)
                let mut re = vec![vec![0.0; freqs.len()]; nch];
                let mut im = vec![vec![0.0; freqs.len()]; nch];
                let mut peak = vec![0.0; freqs.len()];
                for f in flex.values_mut() {
                    f.harmonic = Some(vec![vec![[num_complex::Complex64::new(0.0, 0.0); 3]; f.ids.len()]; freqs.len()]);
                }
                let mut body_vel: HashMap<i32, Vec<[num_complex::Complex64; 6]>> = tracked.iter().map(|id| (*id, vec![[num_complex::Complex64::new(0.0, 0.0); 6]; freqs.len()])).collect();
                for k in 0..freqs.len() {
                    stop()?;
                    let mx = b.sim.freq_maxabs(k);
                    peak[k] = mx;
                    if mx > 0.0 {
                        let sc = 1e-6 * b.size.max(1e-3) / mx;
                        for (part, ph) in [(0usize, 0.0), (1, -std::f64::consts::FRAC_PI_2)] {
                            b.sim.freq_show(k, ph, sc)?;
                            let mut v = vec![vec![]; nch];
                            record(&mut b, &mut v);
                            for i in 0..nch {
                                let mut d = v[i][0] - base[i][0];
                                if b.channels[i].unit == "deg" && d.abs() > 180.0 {
                                    d -= 360.0 * d.signum();
                                }
                                if part == 0 { re[i][k] = d / sc } else { im[i][k] = d / sc }
                            }
                            for (id, vel) in body_vel.iter_mut() {
                                let st6 = b.sim.body_get(*id);
                                for j in 0..6 {
                                    let x = st6[7 + j] / sc;
                                    if part == 0 { vel[k][j].re = x } else { vel[k][j].im = x }
                                }
                            }
                            // surface node velocity amplitudes iω·X of flexible radiators
                            let w = 2.0 * std::f64::consts::PI * freqs[k];
                            for f in flex.values_mut() {
                                for (ni, id) in f.ids.iter().enumerate() {
                                    let s = b.sim.node_get(*id);
                                    for d in 0..3 {
                                        let x = (s[d] - f.x0[ni][d]) / sc;
                                        let h = &mut f.harmonic.as_mut().unwrap()[k][ni][d];
                                        // V = iω(Re + i Im) → accumulate X first, multiply after
                                        if part == 0 { h.re = x } else { h.im = x }
                                    }
                                }
                                if part == 1 {
                                    for v in f.harmonic.as_mut().unwrap()[k].iter_mut() {
                                        for d in 0..3 {
                                            v[d] *= num_complex::Complex64::new(0.0, w);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    progress(chrono_frac * (0.05 + 0.75 * (k + 1) as f32 / freqs.len() as f32));
                }
                b.sim.modal_restore();
                for (i, c) in res.channels.iter().enumerate() {
                    if !harmonic_channel(c) {
                        continue;
                    }
                    let amp: Vec<f64> = (0..freqs.len()).map(|k| re[i][k].hypot(im[i][k])).collect();
                    if amp.iter().all(|a| *a < 1e-300) {
                        continue;
                    }
                    let phase: Vec<f64> = (0..freqs.len()).map(|k| im[i][k].atan2(re[i][k]).to_degrees()).collect();
                    let spec = |name: String, unit: &str, data: Vec<f64>| crate::wbm_link::Spectrum { comp: c.comp.clone(), name, unit: unit.into(), freq: freqs.clone(), data };
                    if c.unit == "m" && (c.name.starts_with("position") || c.name.contains("displacement")) {
                        let acc: Vec<f64> = amp.iter().zip(&freqs).map(|(a, f)| a * (2.0 * std::f64::consts::PI * f).powi(2)).collect();
                        let an = if c.name.starts_with("position") { c.name.replacen("position", "acceleration", 1) } else { c.name.replacen("displacement", "acceleration", 1) };
                        res.spectra.push(spec(format!("{an} amplitude"), "m/s²", acc));
                    }
                    res.spectra.push(spec(format!("{} amplitude", c.name), &c.unit, amp));
                    res.spectra.push(spec(format!("{} phase", c.name), "deg", phase));
                }
                // operating deflection shapes at the response peaks (shown like mode shapes)
                let mut picks: Vec<usize> = (0..freqs.len()).filter(|&k| peak[k] > 0.0 && (k == 0 || peak[k] >= peak[k - 1]) && (k + 1 == freqs.len() || peak[k] >= peak[k + 1])).collect();
                picks.sort_by(|a, b| peak[*b].partial_cmp(&peak[*a]).unwrap_or(std::cmp::Ordering::Equal));
                picks.truncate(8);
                picks.sort();
                let nph = 24;
                for k in picks {
                    stop()?;
                    let amp = 0.08 * b.size / peak[k];
                    let mut frames = Vec::with_capacity(nph);
                    for j in 0..nph {
                        let ph = 2.0 * std::f64::consts::PI * j as f64 / nph as f64;
                        b.sim.freq_show(k, ph, amp)?;
                        frames.push(snapshot(&mut b, ph));
                    }
                    res.modes.push(Mode { freq: freqs[k], damping: 0.0, frames });
                }
                b.sim.modal_restore();
                res.log.push(format!("{} operating deflection shapes at the response peaks (Modes tab)", res.modes.len()));
                for (id, v) in body_vel {
                    harmonic.insert(id, (freqs.clone(), v));
                }
                harmonic_freqs = freqs.clone();
            }
        }
        Ok(())
    })();
    if let Err(e) = r {
        res.error = Some(e);
    }
    // vehicle performance metrics
    if res.error.is_none() {
        crate::vehicle::metrics(project, case, &mut res);
    }
    // additional analyses
    if res.error.is_none() {
        let n = b.analyses.len().max(1) as f32;
        for (i, a) in b.analyses.clone().iter().enumerate() {
            let name = project.comp(a.comp).map(|c| c.name.clone()).unwrap_or_default();
            if cancel.load(Ordering::Relaxed) {
                res.log.push(format!("{name}: WBM analysis skipped ({STOPPED})"));
                continue;
            }
            let mut prog = |f: f32| progress(chrono_frac + (1.0 - chrono_frac) * (i as f32 + f) / n);
            let surface;
            let rad = if let Some(ft) = a.fe.and_then(|fe| flex.get(&fe)) {
                surface = match &ft.harmonic {
                    Some(v) => crate::wbm_link::FlexSurface { name: ft.name.clone(), verts: ft.x0.clone(), tris: ft.tris.clone(), freqs: harmonic_freqs.clone(), vel: v.clone() },
                    None => {
                        let fs = crate::wbm_link::analysis_freqs(project, case, a.comp);
                        crate::wbm_link::FlexSurface::from_history(&ft.name, ft.x0.clone(), ft.tris.clone(), &ft.time, &ft.pos, &fs)
                    }
                };
                crate::wbm_link::Radiator::Flexible(&surface)
            } else if let Some((id, shape, dims)) = a.body {
                let h = hist.get(&id);
                crate::wbm_link::Radiator::Rigid {
                    shape,
                    dims,
                    pos: h.map(|h| h.pos).unwrap_or([0.0; 3]),
                    quat: h.map(|h| h.quat).unwrap_or([1.0, 0.0, 0.0, 0.0]),
                    hist: h.filter(|_| st.kind == StudyKind::Transient),
                    harmonic: harmonic.get(&id),
                }
            } else {
                crate::wbm_link::Radiator::None
            };
            match crate::wbm_link::run(project, case, a.comp, rad, cancel, &mut prog) {
                Ok((mut s, field)) => {
                    res.log.push(format!("{name}: WBM analysis done ({} spectra{})", s.len(), if field.is_some() { ", pressure fields" } else { "" }));
                    res.spectra.append(&mut s);
                    res.fields.extend(field);
                }
                Err(e) if e == STOPPED => res.log.push(format!("{name}: WBM analysis {STOPPED}")),
                Err(e) => res.log.push(format!("{name}: WBM analysis failed: {e}")),
            }
        }
    }
    res.wall_time = t0.elapsed().as_secs_f64();
    res
}

/// Runs all active cases in parallel threads, reporting through `tx`.
pub fn run_all(project: Project, cancel: Arc<AtomicBool>, tx: std::sync::mpsc::Sender<RunMsg>) {
    let cases: Vec<usize> = project.cases.cases.iter().enumerate().filter(|(_, c)| c.active).map(|(i, _)| i).collect();
    let project = Arc::new(project);
    let handles: Vec<_> = cases
        .into_iter()
        .map(|ci| {
            let p = project.clone();
            let c = cancel.clone();
            let tx = tx.clone();
            std::thread::Builder::new()
                .stack_size(64 << 20)
                .spawn(move || {
                    let tx2 = tx.clone();
                    let mut prog = move |f: f32| {
                        let _ = tx2.send(RunMsg::Progress { case: ci, frac: f });
                    };
                    let r = run_case(&p, ci, &c, &mut prog);
                    let _ = tx.send(RunMsg::Done(Box::new(r)));
                })
                .expect("spawn")
        })
        .collect();
    for h in handles {
        let _ = h.join();
    }
    let _ = tx.send(RunMsg::Finished);
}

/// Builds the model at t = 0 without running it (3D preview while editing): visuals,
/// initial snapshot, resolved joint locations and assembly messages.
pub struct Preview {
    pub visuals: Vec<Visual>,
    pub snap: Snapshot,
    pub resolved: Vec<(u32, String, [f64; 3])>,
    pub error: Option<String>,
    pub log: Vec<String>,
    pub size: f64,
}

pub fn preview(project: &Project) -> Preview {
    match assemble::assemble(project, 0) {
        Ok(mut b) => {
            let snap = snapshot(&mut b, 0.0);
            Preview { visuals: b.visuals.clone(), snap, resolved: b.resolved.clone(), error: None, log: b.log.clone(), size: b.size }
        }
        Err(e) => Preview { visuals: vec![], snap: Snapshot::default(), resolved: vec![], error: Some(e), log: vec![], size: 1.0 },
    }
}

/// A model file with (optionally) its simulation results.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct SavedModel {
    pub format: String,
    pub project: Project,
    #[serde(default)]
    pub results: Vec<CaseResult>,
}

pub const RESULTS_FORMAT: &str = "omp-model-with-results-1";

/// Saves `project`; with results the file is gzip-compressed JSON (`.ompr`), otherwise plain
/// JSON of the model.
pub fn save_file(path: &std::path::Path, project: &Project, results: Option<&[CaseResult]>) -> Result<(), String> {
    use std::io::Write;
    match results {
        None => {
            let s = serde_json::to_string_pretty(project).map_err(|e| e.to_string())?;
            std::fs::write(path, s).map_err(|e| e.to_string())
        }
        Some(r) => {
            let m = SavedModel { format: RESULTS_FORMAT.into(), project: project.clone(), results: r.to_vec() };
            let f = std::fs::File::create(path).map_err(|e| e.to_string())?;
            let mut gz = flate2::write::GzEncoder::new(std::io::BufWriter::new(f), flate2::Compression::fast());
            serde_json::to_writer(&mut gz, &m).map_err(|e| e.to_string())?;
            gz.finish().map_err(|e| e.to_string())?.flush().map_err(|e| e.to_string())
        }
    }
}

/// Opens a model file: plain model JSON, or a model with results (gzip or plain JSON).
pub fn load_file(path: &std::path::Path) -> Result<(Project, Vec<CaseResult>), String> {
    use std::io::Read;
    let raw = std::fs::read(path).map_err(|e| e.to_string())?;
    let bytes = if raw.starts_with(&[0x1f, 0x8b]) {
        let mut out = vec![];
        flate2::read::GzDecoder::new(&raw[..]).read_to_end(&mut out).map_err(|e| format!("corrupt compressed file: {e}"))?;
        out
    } else {
        raw
    };
    let v: serde_json::Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
    if v.get("project").is_some() && v.get("format").is_some() {
        let m: SavedModel = serde_json::from_value(v).map_err(|e| e.to_string())?;
        Ok((m.project, m.results))
    } else {
        Ok((serde_json::from_value(v).map_err(|e| e.to_string())?, vec![]))
    }
}
