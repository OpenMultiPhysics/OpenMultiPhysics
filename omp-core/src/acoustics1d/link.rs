//! Model layer of the duct acoustics and the Rayleigh radiation: chains of `duct_*` components between a
//! `duct_source` and a `duct_end`, their Steady State (frequency sweep) analysis, and the `rayl_radiator` analyses.
//!
//! # Chains
//!
//! `duct_source.out → element.in`, `element.out → next.in`, …, `last.out → duct_end.in`. A chain is a single path (no
//! branching: side branches such as Helmholtz resonators sit *in* the chain as shunt two-ports). Each source
//! starts one analysis; its results are x–y curves over the sweep frequency, named after the source:
//! `transmission loss` (anechoic terminations) [dB], `insertion loss` [dB] and `noise reduction` [dB] (with the
//! source impedance and the termination of the model), `input impedance` [Pa s/m³], and the metrics mean / peak
//! transmission loss, frequency of the peak and mean insertion loss.
//!
//! # Rayleigh radiators
//!
//! Spectra (over the frequencies of the study) named after the radiator: `radiated power` [W],
//! `sound power level` [dB re 1 pW], `radiation efficiency`, `surface velocity (rms)` [m/s], and per observation point
//! `SPL at point i` [dB re 20 µPa] and `pressure amplitude at point i` [Pa]; the piston adds the closed-form
//! `radiation efficiency (closed form)` and `on-axis SPL (closed form) at point i`.
//!
//! With `FE surface` and `fluid_loading` on, the radiator runs in the Modal study on the in-vacuo modes of the
//! connected part ([`crate::wbm_link::ModalSurface`]): the radiated pressure acts back on the structure through
//! the modal radiation impedance (added mass and radiation damping, see [`super::rayleigh`]). Results: the
//! fluid-loaded ("wet") natural frequencies next to the in-vacuo ("dry") ones, and the response to a point force,
//! fluid-loaded and in vacuo (one-way), as spectra ([`fluid_loaded_analysis`]).

use super::rayleigh::{self as ry, Faces, Quad};
use super::tmm::{Element, EndKind, Gas, Loss, Muffler, Section, Source};
use super::{
    DuctChamberParams, DuctEndParams, DuctHelmholtzParams, DuctPerforatedParams, DuctPipeParams, DuctSourceParams,
    DuctStubParams, DuctTransitionParams, END_ANECHOIC, END_CLOSED, END_FLANGED, END_IMPEDANCE, END_RELEASE,
    END_UNFLANGED, FACES_FACING, LOSS_KIRCHHOFF, LOSS_LNS, LOSS_NONE, RAD_FE, RAD_PISTON, RaylRadiatorParams,
    SHAPE_RECT, SHAPE_SLIT, SRC_IMPEDANCE, SRC_PRESSURE, SRC_VELOCITY, STUB_OPEN, is_duct, is_rayleigh,
};
use crate::exec::STOPPED;
use crate::issue::Issue;
use crate::model::{Component, Project, StudyKind, Value};
use crate::params::P;
use crate::result::{Curve, CurveDomain};
use crate::run::CaseResult;
use crate::wbm_link::Spectrum;
use num_complex::Complex64 as C;
use rayon::prelude::*;
use std::collections::BTreeSet;
use std::f64::consts::PI;
use std::sync::atomic::{AtomicBool, Ordering};

/// Whether the Rayleigh radiator takes the velocities of a connected FE part.
pub fn rayleigh_uses_fe(c: &Component) -> bool {
    match c.params.get("source") {
        Some(Value::Choice(s)) | Some(Value::Text(s)) => s == RAD_FE,
        _ => false,
    }
}

/// Whether the component is a Rayleigh radiator on an FE part with fluid loading (two-way, Modal study).
pub fn fluid_loading(c: &Component) -> bool {
    is_rayleigh(&c.kind) && rayleigh_uses_fe(c) && matches!(c.params.get("fluid_loading"), Some(Value::Bool(true)))
}

// ------------------------------------------------------------------------------------------ chains

/// A chain of duct elements from a source to an (optional) termination, as component ids.
#[derive(Clone, Debug)]
pub struct Chain {
    pub source: u32,
    pub elems: Vec<u32>,
    pub end: Option<u32>,
}

/// Interfaces wired to `iface` of component `comp`.
fn wired(p: &Project, comp: u32, iface: &str) -> Vec<(u32, String)> {
    let mut v = vec![];
    for c in &p.connections {
        if c.a.comp == comp && c.a.interface == iface {
            v.push((c.b.comp, c.b.interface.clone()));
        } else if c.b.comp == comp && c.b.interface == iface {
            v.push((c.a.comp, c.a.interface.clone()));
        }
    }
    v
}

fn name_of(p: &Project, id: u32) -> String {
    p.comp(id).map(|c| c.name.clone()).unwrap_or_default()
}

/// The chain of every `duct_source` of the model.
pub fn chains(p: &Project) -> Result<Vec<Chain>, String> {
    let mut out = vec![];
    for src in p.components.iter().filter(|c| c.kind == "duct_source") {
        let mut chain = Chain { source: src.id, elems: vec![], end: None };
        let mut cur = src.id;
        loop {
            let peers = wired(p, cur, "out");
            if peers.is_empty() {
                break;
            }
            if peers.len() > 1 {
                return Err(format!(
                    "{}: the 'out' interface is wired to more than one element: a duct chain is a single path (put branches in as side-branch elements)",
                    name_of(p, cur)
                ));
            }
            let (id, iface) = peers[0].clone();
            let Some(c) = p.comp(id) else { break };
            if iface != "in" || !is_duct(&c.kind) {
                return Err(format!(
                    "{} → {}: duct elements are wired 'out' to 'in' (found interface '{iface}')",
                    name_of(p, cur),
                    c.name
                ));
            }
            if c.kind == "duct_end" {
                chain.end = Some(id);
                break;
            }
            if id == src.id || chain.elems.contains(&id) {
                return Err(format!("{}: the duct chain loops back on itself", c.name));
            }
            chain.elems.push(id);
            cur = id;
        }
        out.push(chain);
    }
    Ok(out)
}

fn loss_from_str(s: &str) -> Loss {
    match s {
        LOSS_KIRCHHOFF => Loss::Kirchhoff,
        LOSS_LNS => Loss::Lns,
        _ => Loss::None,
    }
}

/// The transfer-matrix element of a `duct_*` component.
pub fn element_of(q: &P) -> Result<Element, String> {
    Ok(match q.comp.kind.as_str() {
        "duct_pipe" => {
            let dp = DuctPipeParams::try_read(q)?;
            let sec = match dp.shape.as_str() {
                SHAPE_RECT => Section::Rect { w: dp.w, h: dp.h },
                SHAPE_SLIT => Section::Slit { w: dp.w, h: dp.h },
                _ => Section::Circle { d: dp.d },
            };
            Element::Pipe { sec, len: dp.len, loss: loss_from_str(&dp.losses) }
        }
        "duct_transition" => {
            let dp = DuctTransitionParams::try_read(q)?;
            Element::Transition { d1: dp.d1, d2: dp.d2, len: dp.len, loss: loss_from_str(&dp.losses) }
        }
        "duct_chamber" => {
            let dp = DuctChamberParams::try_read(q)?;
            Element::Chamber {
                d_in: dp.d_in,
                d_c: dp.d_c,
                d_out: dp.d_out,
                len: dp.len,
                ext_in: dp.ext_in,
                ext_out: dp.ext_out,
                loss: loss_from_str(&dp.losses),
            }
        }
        "duct_helmholtz" => {
            let dp = DuctHelmholtzParams::try_read(q)?;
            Element::Helmholtz {
                neck_d: dp.neck_d,
                neck_len: dp.neck_len,
                volume: dp.volume,
                end_corr: dp.end_corr,
                visc: dp.visc,
            }
        }
        "duct_stub" => {
            let dp = DuctStubParams::try_read(q)?;
            Element::Stub {
                d: dp.d,
                len: dp.len,
                end_corr: dp.end_corr,
                open: dp.end == STUB_OPEN,
                loss: loss_from_str(&dp.losses),
            }
        }
        "duct_perforated" => {
            let dp = DuctPerforatedParams::try_read(q)?;
            Element::Perforated {
                d_in: dp.d_in,
                d_out: dp.d_out,
                len: dp.len,
                hole_d: dp.hole_d,
                wall_t: dp.wall_t,
                porosity: dp.porosity,
                zeta: if dp.custom_zeta { Some(C::new(dp.zeta_re, dp.zeta_im)) } else { None },
            }
        }
        k => return Err(format!("'{k}' is not a duct element")),
    })
}

fn end_kind(q: &P) -> Result<EndKind, String> {
    let ep = DuctEndParams::try_read(q)?;
    Ok(match ep.end.as_str() {
        END_ANECHOIC => EndKind::Anechoic,
        END_FLANGED => EndKind::Flanged,
        END_UNFLANGED => EndKind::Unflanged,
        END_CLOSED => EndKind::Closed,
        END_RELEASE => EndKind::PressureRelease,
        END_IMPEDANCE => EndKind::Impedance(C::new(ep.zeta_re, ep.zeta_im)),
        other => return Err(format!("unknown termination '{other}'")),
    })
}

/// The transfer-matrix model of a chain.
pub fn build_muffler(p: &Project, case: usize, ch: &Chain) -> Result<Muffler, String> {
    let src = p.comp(ch.source).ok_or("the duct source is missing")?;
    let q = P { comp: src, project: p, case };
    let sp = DuctSourceParams::try_read(&q)?;
    let (t, p0) = (sp.temp, sp.p0);
    if !(t.is_finite() && t > 0.0 && p0.is_finite() && p0 > 0.0) {
        return Err(format!("{}: the temperature and the pressure must be positive", src.name));
    }
    let source = match sp.source.as_str() {
        SRC_PRESSURE => Source::ConstantPressure,
        SRC_VELOCITY => Source::ConstantVelocity,
        SRC_IMPEDANCE => Source::Impedance(C::new(sp.zs_re, sp.zs_im)),
        _ => Source::Anechoic,
    };
    let mut elems = vec![];
    for id in &ch.elems {
        let c = p.comp(*id).ok_or("a duct element is missing")?;
        elems.push(element_of(&P { comp: c, project: p, case }).map_err(|e| format!("{}: {e}", c.name))?);
    }
    let end = match ch.end.and_then(|id| p.comp(id)) {
        Some(c) => end_kind(&P { comp: c, project: p, case }).map_err(|e| format!("{}: {e}", c.name))?,
        None => EndKind::Anechoic,
    };
    Ok(Muffler { gas: Gas::air(t, p0), mach_in: sp.mach, elems, source, end })
}

// ------------------------------------------------------------------------------------------ duct study

fn run_chain(
    project: &Project,
    case: usize,
    ch: &Chain,
    res: &mut CaseResult,
    cancel: &AtomicBool,
    say: &mut dyn FnMut(String),
) -> Result<(), String> {
    let st = &project.study;
    let name = name_of(project, ch.source);
    let m = build_muffler(project, case, ch).map_err(|e| format!("{name}: {e}"))?;
    let freqs = crate::model::sweep_freqs(st.f_min, st.f_max, st.n_freq, st.freq_log);
    say(format!(
        "{name}: duct acoustics, transfer-matrix chain of {} elements, c = {:.1} m/s, M = {}, {} frequencies {}–{} Hz",
        m.elems.len(),
        m.gas.c,
        crate::model::fmt_num(m.mach_in),
        freqs.len(),
        crate::model::fmt_num(freqs[0]),
        crate::model::fmt_num(*freqs.last().unwrap_or(&freqs[0]))
    ));
    let (mut tl, mut il, mut nr, mut zin, mut zin_re, mut zin_im, mut zin_phase) =
        (vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
    for f in &freqs {
        if cancel.load(Ordering::Relaxed) {
            return Err(STOPPED.to_string());
        }
        let r = m.response(*f).map_err(|e| format!("{name}: {e} (at {} Hz)", crate::model::fmt_num(*f)))?;
        tl.push(r.tl);
        il.push(r.il);
        nr.push(r.nr);
        zin.push(r.z_in.norm());
        zin_re.push(r.z_in.re);
        zin_im.push(r.z_in.im);
        zin_phase.push(r.z_in.arg().to_degrees());
    }
    let mut push = |what: &str, unit: &str, y: Vec<f64>, log_y: bool| {
        res.curves.push(Curve {
            comp: name.clone(),
            name: what.into(),
            x_name: "frequency".into(),
            x_unit: "Hz".into(),
            unit: unit.into(),
            x: freqs.clone(),
            y: y.clone(),
            log_x: st.freq_log,
            log_y,
            domain: CurveDomain::Other,
        });
        res.spectra.push(Spectrum {
            comp: name.clone(),
            name: what.into(),
            unit: unit.into(),
            freq: freqs.clone(),
            data: y,
        });
    };
    push("transmission loss", "dB", tl.clone(), false);
    push("insertion loss", "dB", il.clone(), false);
    push("noise reduction", "dB", nr, false);
    push("input impedance", "Pa·s/m³", zin, true);
    push("input impedance Re(Z)", "Pa·s/m³", zin_re, false);
    push("input impedance Im(Z)", "Pa·s/m³", zin_im, false);
    push("input impedance phase", "deg", zin_phase, false);
    let n = tl.len().max(1) as f64;
    let (i_max, tl_max) =
        tl.iter().copied().enumerate().fold((0, f64::NEG_INFINITY), |a, (i, v)| if v > a.1 { (i, v) } else { a });
    let mut metric = |what: &str, v: f64, unit: &str| res.metrics.push((name.clone(), what.into(), v, unit.into()));
    metric("mean transmission loss", tl.iter().sum::<f64>() / n, "dB");
    metric("peak transmission loss", tl_max, "dB");
    metric("frequency of peak transmission loss", freqs[i_max], "Hz");
    metric("mean insertion loss", il.iter().sum::<f64>() / n, "dB");
    Ok(())
}

// ------------------------------------------------------------------------------------------ Rayleigh

/// Points `x y z; x y z; …` (also one per line).
fn parse_points(s: &str) -> Vec<[f64; 3]> {
    s.replace('\n', ";")
        .split(';')
        .filter_map(|t| {
            let v: Vec<f64> = t.split_whitespace().filter_map(|x| x.parse().ok()).collect();
            (v.len() == 3).then(|| [v[0], v[1], v[2]])
        })
        .collect()
}

/// One frequency of a Rayleigh analysis.
struct Point {
    power: f64,
    sigma: f64,
    vrms: f64,
    p: Vec<C>,
}

fn evaluate(panels: &[ry::Panel], vn: &[C], f: f64, rho: f64, c: f64, obs: &[[f64; 3]]) -> Point {
    let w = 2.0 * PI * f;
    let quad = if panels.len() <= 1500 { Quad::Mid3 } else { Quad::Centroid };
    let power = ry::power(panels, vn, w, rho, c, quad);
    let sigma = ry::efficiency(panels, vn, power, rho, c);
    let (ms, _) = ry::mean_square_velocity(panels, vn);
    Point { power, sigma, vrms: ms.sqrt(), p: obs.iter().map(|x| ry::pressure(panels, vn, w, rho, c, *x)).collect() }
}

fn spl(p_amp: f64) -> f64 {
    20.0 * (p_amp.max(1.0e-30) / std::f64::consts::SQRT_2 / 20.0e-6).log10()
}

/// Spectra of a Rayleigh analysis; `piston` = (radius, velocity amplitude) adds the closed forms.
fn spectra(
    comp: &str,
    freqs: &[f64],
    pts: &[Point],
    obs: &[[f64; 3]],
    piston: Option<(f64, f64)>,
    rho: f64,
    c: f64,
) -> Vec<Spectrum> {
    let mut out = vec![];
    let mut add = |name: String, unit: &str, data: Vec<f64>| {
        out.push(Spectrum { comp: comp.into(), name, unit: unit.into(), freq: freqs.to_vec(), data })
    };
    add("radiated power".into(), "W", pts.iter().map(|p| p.power).collect());
    add(
        "sound power level".into(),
        "dB",
        pts.iter().map(|p| 10.0 * (p.power.max(1.0e-30) / 1.0e-12).log10()).collect(),
    );
    add("radiation efficiency".into(), "-", pts.iter().map(|p| p.sigma).collect());
    add("surface velocity (rms)".into(), "m/s", pts.iter().map(|p| p.vrms).collect());
    for (i, x) in obs.iter().enumerate() {
        add(format!("SPL at point {}", i + 1), "dB", pts.iter().map(|p| spl(p.p[i].norm())).collect());
        add(format!("pressure amplitude at point {}", i + 1), "Pa", pts.iter().map(|p| p.p[i].norm()).collect());
        if let Some((a, v0)) = piston
            && x[0].abs() < 1.0e-9
            && x[1].abs() < 1.0e-9
            && x[2] > 0.0
        {
            add(
                format!("on-axis SPL (closed form) at point {}", i + 1),
                "dB",
                freqs
                    .iter()
                    .map(|f| spl(ry::piston_axis_pressure(rho, c, a, v0, 2.0 * PI * f / c, x[2]).norm()))
                    .collect(),
            );
        }
    }
    if let Some((a, _)) = piston {
        add(
            "radiation efficiency (closed form)".into(),
            "-",
            freqs.iter().map(|f| ry::piston_efficiency(2.0 * PI * f / c, a)).collect(),
        );
    }
    out
}

/// Panels and normal velocities of an analytic Rayleigh radiator, and (radius, v0) for a piston.
fn analytic_surface(rp: &RaylRadiatorParams) -> (Vec<ry::Panel>, Vec<C>, Option<(f64, f64)>) {
    let v0 = rp.v0;
    if rp.source == RAD_PISTON {
        let a = rp.radius;
        let (verts, tris) = ry::disc_mesh(a, rp.rings.clamp(1, 200) as usize);
        let panels = ry::panels(&verts, &tris);
        let vn = vec![C::new(v0, 0.0); panels.len()];
        (panels, vn, Some((a, v0)))
    } else {
        let (lx, ly) = (rp.lx, rp.ly);
        let (verts, tris) = ry::plate_mesh(lx, ly, rp.nx.clamp(1, 400) as usize, rp.ny.clamp(1, 400) as usize);
        let panels = ry::panels(&verts, &tris);
        let vn = ry::plate_mode_velocity(&panels, lx, ly, rp.m.max(1) as usize, rp.n.max(1) as usize, v0);
        (panels, vn, None)
    }
}

fn run_rayleigh(
    project: &Project,
    case: usize,
    c: &Component,
    res: &mut CaseResult,
    cancel: &AtomicBool,
    say: &mut dyn FnMut(String),
) -> Result<(), String> {
    let q = P { comp: c, project, case };
    let rp = RaylRadiatorParams::try_read(&q).map_err(|e| format!("{}: {e}", c.name))?;
    let (panels, vn, piston) = analytic_surface(&rp);
    let (rho, cs) = (rp.rho, rp.c);
    let obs = parse_points(&rp.obs);
    let freqs = crate::wbm_link::analysis_freqs(project, case, c.id);
    say(format!("{}: Rayleigh integral over {} triangles at {} frequencies", c.name, panels.len(), freqs.len()));
    let pts: Result<Vec<Point>, String> = if freqs.len() >= 4 {
        freqs
            .par_iter()
            .map(|&f| {
                if cancel.load(Ordering::Relaxed) {
                    return Err(STOPPED.to_string());
                }
                Ok(evaluate(&panels, &vn, f, rho, cs, &obs))
            })
            .collect()
    } else {
        freqs
            .iter()
            .map(|&f| {
                if cancel.load(Ordering::Relaxed) {
                    return Err(STOPPED.to_string());
                }
                Ok(evaluate(&panels, &vn, f, rho, cs, &obs))
            })
            .collect()
    };
    let pts = pts?;
    res.spectra.extend(spectra(&c.name, &freqs, &pts, &obs, piston, rho, cs));
    Ok(())
}

/// Rayleigh radiation of the vibration of an FE part: `surf` holds the complex nodal velocities at the analysis
/// frequencies (a frequency response or the Fourier transform of a transient run, see [`crate::wbm_link::FlexSurface`]).
pub fn run_flex(
    project: &Project,
    case: usize,
    comp_id: u32,
    surf: &crate::wbm_link::FlexSurface,
) -> Result<Vec<Spectrum>, String> {
    let c = project.comp(comp_id).ok_or("the Rayleigh radiator is missing")?;
    let q = P { comp: c, project, case };
    let rp = RaylRadiatorParams::try_read(&q)?;
    let faces = if rp.faces == FACES_FACING { Faces::Facing } else { Faces::Turned };
    let panels = ry::select(ry::panels(&surf.verts, &surf.tris), rp.dir, faces, rp.cos_min);
    if panels.is_empty() {
        return Err(format!(
            "{}: no triangle of '{}' faces the baffle normal: check the direction and the smallest normal alignment",
            c.name, surf.name
        ));
    }
    let (rho, cs) = (rp.rho, rp.c);
    let obs = parse_points(&rp.obs);
    let pts: Vec<Point> = if surf.freqs.len() >= 4 {
        surf.freqs
            .par_iter()
            .enumerate()
            .map(|(fi, &f)| evaluate(&panels, &ry::normal_velocity(&panels, &surf.vel[fi]), f, rho, cs, &obs))
            .collect()
    } else {
        surf.freqs
            .iter()
            .enumerate()
            .map(|(fi, &f)| evaluate(&panels, &ry::normal_velocity(&panels, &surf.vel[fi]), f, rho, cs, &obs))
            .collect()
    };
    Ok(spectra(&c.name, &surf.freqs, &pts, &obs, None, rho, cs))
}

// ------------------------------------------------------------------------------------------ fluid loading

/// Settings of a fluid-loaded (two-way) Rayleigh radiator.
#[derive(Clone, Debug)]
pub struct FluidLoadCfg {
    pub name: String,
    /// baffle normal (radiating side), radiating triangles and the smallest normal alignment
    pub dir: [f64; 3],
    pub faces: Faces,
    pub cos_min: f64,
    pub rho: f64,
    pub c: f64,
    pub obs: Vec<[f64; 3]>,
    /// structural loss factor
    pub eta: f64,
    /// in-vacuo modes below this frequency are not used [Hz]
    pub f_rigid: f64,
    /// point force: amplitude [N], point (nearest surface vertex) and direction
    pub force: f64,
    pub force_point: [f64; 3],
    pub force_dir: [f64; 3],
    /// response frequencies [Hz]
    pub freqs: Vec<f64>,
    /// number of wet natural frequencies to compute
    pub n_wet: usize,
}

impl FluidLoadCfg {
    pub fn from_component(q: &P) -> Result<FluidLoadCfg, String> {
        let rp = RaylRadiatorParams::try_read(q)?;
        let freqs = if q.project.study.kind == StudyKind::Frequency {
            crate::wbm_link::analysis_freqs(q.project, q.case, q.comp.id)
        } else {
            let (f0, f1) = (rp.f_min.max(1e-3), rp.f_max);
            let n = (rp.n_freq.max(1) as usize).min(400);
            let log = rp.spacing == "Logarithmic";
            (0..n)
                .map(|i| {
                    let s = if n == 1 { 0.0 } else { i as f64 / (n - 1) as f64 };
                    if log { f0 * (f1 / f0).powf(s) } else { f0 + (f1 - f0) * s }
                })
                .collect()
        };
        Ok(FluidLoadCfg {
            name: q.comp.name.clone(),
            dir: rp.dir,
            faces: if rp.faces == FACES_FACING { Faces::Facing } else { Faces::Turned },
            cos_min: rp.cos_min,
            rho: rp.rho,
            c: rp.c,
            obs: parse_points(&rp.obs),
            eta: rp.eta,
            f_rigid: rp.f_rigid,
            force: rp.force,
            force_point: rp.force_point,
            force_dir: rp.force_dir,
            freqs,
            n_wet: rp.n_wet.clamp(0, 20) as usize,
        })
    }
}

/// Results of [`fluid_loaded_analysis`].
#[derive(Clone, Debug, Default)]
pub struct FluidLoadOutput {
    /// in-vacuo ("dry") and fluid-loaded ("wet") natural frequencies [Hz] (the n_wet lowest)
    pub f_dry: Vec<f64>,
    pub f_wet: Vec<f64>,
    /// diagonal added mass over modal mass of the dry modes at their wet frequency
    pub added_mass_ratio: Vec<f64>,
    pub spectra: Vec<Spectrum>,
    /// largest relative error of the power balance (input = structural loss + radiated) over the sweep
    pub balance_error: f64,
    pub n_panels: usize,
}

/// Two-way coupled Rayleigh radiation of the modal surface `ms`: wet natural frequencies (added mass of the
/// modal radiation impedance, iterated to the wet frequency; radiation damping not included in the frequency)
/// and the response to a point force with and without fluid loading.
pub fn fluid_loaded_analysis(
    cfg: &FluidLoadCfg,
    ms: &crate::wbm_link::ModalSurface,
    cancel: &AtomicBool,
    say: &mut dyn FnMut(String),
) -> Result<FluidLoadOutput, String> {
    let name = &cfg.name;
    if !(cfg.rho > 0.0 && cfg.c > 0.0) {
        return Err(format!("{name}: the fluid density and the speed of sound must be positive"));
    }
    let nm = ms.freqs.len().min(ms.mass.len()).min(ms.shapes.len());
    let used: Vec<usize> = (0..nm)
        .filter(|&i| ms.freqs[i] > cfg.f_rigid.max(0.0) && ms.mass[i] > 0.0 && ms.shapes[i].len() == ms.verts.len())
        .collect();
    if used.is_empty() {
        return Err(format!("{name}: no elastic in-vacuo mode of '{}' with a positive modal mass", ms.name));
    }
    let panels = ry::select(ry::panels(&ms.verts, &ms.tris), cfg.dir, cfg.faces, cfg.cos_min);
    if panels.is_empty() {
        return Err(format!(
            "{name}: no triangle of '{}' faces the baffle normal: check the direction and the smallest normal alignment",
            ms.name
        ));
    }
    let ns = used.len();
    // normal displacement per panel of every mode (mean of the vertex displacements · panel normal)
    let phi: Vec<Vec<f64>> = used
        .iter()
        .map(|&m| {
            panels
                .iter()
                .map(|p| {
                    p.v.iter().map(|&v| (0..3).map(|k| ms.shapes[m][v][k] * p.n[k]).sum::<f64>()).sum::<f64>() / 3.0
                })
                .collect()
        })
        .collect();
    let om: Vec<f64> = used.iter().map(|&i| 2.0 * PI * ms.freqs[i]).collect();
    let mass: Vec<f64> = used.iter().map(|&i| ms.mass[i]).collect();
    say(format!(
        "{name}: fluid loading of {ns} in-vacuo modes of '{}' over {} radiating triangles",
        ms.name,
        panels.len()
    ));
    let zphi_at = |w: f64| -> Vec<Vec<C>> {
        ry::modal_impedance(&ry::impedance_matrix(&ms.verts, &panels, w, cfg.rho, cfg.c), &phi)
    };
    // wet natural frequencies: K q = ω² (M + M_a(ω)) q with M_a = Im(Z^φ)/ω, fixed point on ω per mode
    let kmat: Vec<Vec<f64>> =
        (0..ns).map(|i| (0..ns).map(|j| if i == j { mass[i] * om[i] * om[i] } else { 0.0 }).collect()).collect();
    let mut out = FluidLoadOutput { n_panels: panels.len(), ..Default::default() };
    let mut sorted_dry = om.clone();
    sorted_dry.sort_by(|a, b| a.total_cmp(b));
    for r in 0..cfg.n_wet.min(ns) {
        if cancel.load(Ordering::Relaxed) {
            return Err(STOPPED.to_string());
        }
        let mut w = sorted_dry[r];
        let mut ratio = 0.0;
        for _ in 0..8 {
            let z = zphi_at(w);
            let mmat: Vec<Vec<f64>> = (0..ns)
                .map(|i| {
                    (0..ns).map(|j| 0.5 * (z[i][j].im + z[j][i].im) / w + if i == j { mass[i] } else { 0.0 }).collect()
                })
                .collect();
            let (vals, _) = crate::pde::eigen::dense_gen_eig(&kmat, &mmat)?;
            let mut vals = vals;
            vals.sort_by(|a, b| a.total_cmp(b));
            let w_new = vals.get(r).copied().unwrap_or(0.0).max(0.0).sqrt();
            // dry mode r (ascending) and its diagonal added-mass ratio
            if let Some(k) = (0..ns).find(|&k| om[k] == sorted_dry[r]) {
                ratio = z[k][k].im / w / mass[k];
            }
            let done = (w_new - w).abs() <= 1e-7 * w;
            w = w_new;
            if done || !(w > 0.0) {
                break;
            }
        }
        out.f_dry.push(sorted_dry[r] / (2.0 * PI));
        out.f_wet.push(w / (2.0 * PI));
        out.added_mass_ratio.push(ratio);
    }
    // point-force response
    let (iv, dist) =
        ms.nearest_vertex(cfg.force_point).ok_or_else(|| format!("{name}: the part has no surface vertex"))?;
    if dist > 0.0 {
        say(format!(
            "{name}: the force acts on the surface vertex {} m from the given force point",
            crate::model::fmt_num(dist)
        ));
    }
    let dl = (cfg.force_dir.iter().map(|v| v * v).sum::<f64>()).sqrt();
    if !(dl > 0.0) {
        return Err(format!("{name}: the force direction must be non-zero"));
    }
    let drive: Vec<f64> =
        used.iter().map(|&m| (0..3).map(|k| ms.shapes[m][iv][k] * cfg.force_dir[k] / dl).sum::<f64>()).collect();
    let fvec: Vec<C> = drive.iter().map(|d| C::new(cfg.force * d, 0.0)).collect();
    let nobs = cfg.obs.len();
    let eval_freq = |&f: &f64| -> Result<(f64, f64, f64, f64, f64, f64, Vec<f64>, Vec<f64>), String> {
        if cancel.load(Ordering::Relaxed) {
            return Err(STOPPED.to_string());
        }
        let w = 2.0 * PI * f;
        let z = zphi_at(w);
        let q = ry::fluid_loaded_response(&om, &mass, cfg.eta, &z, &fvec, w)?;
        let q0: Vec<C> =
            (0..ns).map(|n| fvec[n] / (C::new(om[n] * om[n] - w * w, cfg.eta * om[n] * om[n]) * mass[n])).collect();
        let jw = C::new(0.0, w);
        let rad = |q: &[C]| -> f64 {
            // ½ ω² Re(qᴴ Z^φ q)
            let mut s = C::new(0.0, 0.0);
            for a in 0..ns {
                for b in 0..ns {
                    s += q[a].conj() * z[a][b] * q[b];
                }
            }
            0.5 * w * w * s.re
        };
        let drive_v = |q: &[C]| -> f64 { (jw * q.iter().zip(&drive).map(|(qi, d)| *qi * *d).sum::<C>()).norm() };
        let panel_v = |q: &[C]| -> Vec<C> {
            (0..panels.len()).map(|i| jw * (0..ns).map(|n| q[n] * phi[n][i]).sum::<C>()).collect()
        };
        let pw = rad(&q);
        let pin = 0.5 * fvec.iter().zip(&q).map(|(fi, qi)| (*fi * (jw * *qi).conj()).re).sum::<f64>();
        let pst = 0.5 * (0..ns).map(|n| w * cfg.eta * mass[n] * om[n] * om[n] * q[n].norm_sqr()).sum::<f64>();
        let e = (pin - pst - pw).abs() / pin.abs().max(pw.abs()).max(1e-300);
        let mut sw = Vec::with_capacity(nobs);
        let mut sd = Vec::with_capacity(nobs);
        if nobs > 0 {
            let (vw, vd) = (panel_v(&q), panel_v(&q0));
            for x in &cfg.obs {
                sw.push(spl(ry::pressure(&panels, &vw, w, cfg.rho, cfg.c, *x).norm()));
                sd.push(spl(ry::pressure(&panels, &vd, w, cfg.rho, cfg.c, *x).norm()));
            }
        }
        Ok((drive_v(&q), drive_v(&q0), pw, rad(&q0), pin, e, sw, sd))
    };
    let freq_results: Vec<_> = if cfg.freqs.len() >= 4 {
        cfg.freqs.par_iter().map(eval_freq).collect::<Result<Vec<_>, _>>()?
    } else {
        cfg.freqs.iter().map(eval_freq).collect::<Result<Vec<_>, _>>()?
    };
    let mut v_wet = Vec::with_capacity(cfg.freqs.len());
    let mut v_dry = Vec::with_capacity(cfg.freqs.len());
    let mut w_wet = Vec::with_capacity(cfg.freqs.len());
    let mut w_dry = Vec::with_capacity(cfg.freqs.len());
    let mut p_in = Vec::with_capacity(cfg.freqs.len());
    let mut spl_wet = vec![Vec::with_capacity(cfg.freqs.len()); nobs];
    let mut spl_dry = vec![Vec::with_capacity(cfg.freqs.len()); nobs];
    let mut err = 0.0f64;
    for (vw, vd, pw, pd, pin, e, sw, sd) in freq_results {
        v_wet.push(vw);
        v_dry.push(vd);
        w_wet.push(pw);
        w_dry.push(pd);
        p_in.push(pin);
        err = err.max(e);
        for k in 0..nobs {
            spl_wet[k].push(sw[k]);
            spl_dry[k].push(sd[k]);
        }
    }
    let mut add = |nm: String, unit: &str, data: Vec<f64>| {
        out.spectra.push(Spectrum { comp: name.clone(), name: nm, unit: unit.into(), freq: cfg.freqs.clone(), data })
    };
    add("drive-point velocity (fluid-loaded)".into(), "m/s", v_wet);
    add("drive-point velocity (in vacuo)".into(), "m/s", v_dry);
    add(
        "sound power level (fluid-loaded)".into(),
        "dB",
        w_wet.iter().map(|p| 10.0 * (p.max(1.0e-30) / 1.0e-12).log10()).collect(),
    );
    add(
        "sound power level (in vacuo, one-way)".into(),
        "dB",
        w_dry.iter().map(|p| 10.0 * (p.max(1.0e-30) / 1.0e-12).log10()).collect(),
    );
    add("radiated power (fluid-loaded)".into(), "W", w_wet);
    add("radiated power (in vacuo, one-way)".into(), "W", w_dry);
    add("power input (force)".into(), "W", p_in);
    for (k, (a, b)) in spl_wet.into_iter().zip(spl_dry).enumerate() {
        add(format!("SPL at point {} (fluid-loaded)", k + 1), "dB", a);
        add(format!("SPL at point {} (in vacuo)", k + 1), "dB", b);
    }
    out.balance_error = err;
    Ok(out)
}

/// Runs a fluid-loaded Rayleigh radiator on the modal surface of its connected part (Modal study).
pub fn run_fluid_loaded(
    project: &Project,
    case: usize,
    comp_id: u32,
    ms: &crate::wbm_link::ModalSurface,
    res: &mut CaseResult,
    cancel: &AtomicBool,
    say: &mut dyn FnMut(String),
) -> Result<(), String> {
    let c = project.comp(comp_id).ok_or("the Rayleigh radiator is missing")?;
    let q = P { comp: c, project, case };
    let cfg = FluidLoadCfg::from_component(&q).map_err(|e| format!("{}: {e}", c.name))?;
    let t0 = std::time::Instant::now();
    let out = fluid_loaded_analysis(&cfg, ms, cancel, say)?;
    let name = &cfg.name;
    let fmt = crate::model::fmt_num;
    for (i, ((d, w), r)) in out.f_dry.iter().zip(&out.f_wet).zip(&out.added_mass_ratio).enumerate() {
        say(format!(
            "  mode {}: dry {} Hz, wet {} Hz (ratio {:.4}), added mass / modal mass {:.3}",
            i + 1,
            fmt(*d),
            fmt(*w),
            w / d,
            r
        ));
        res.metrics.push((name.clone(), format!("dry f {}", i + 1), *d, "Hz".into()));
        res.metrics.push((name.clone(), format!("wet f {}", i + 1), *w, "Hz".into()));
        res.metrics.push((name.clone(), format!("added mass ratio {}", i + 1), *r, String::new()));
    }
    res.metrics.push((name.clone(), "power balance error (relative)".into(), out.balance_error, String::new()));
    say(format!(
        "{name}: fluid-loaded radiation done in {:.2} s ({} triangles, {} frequencies, power balance error {:.1e})",
        t0.elapsed().as_secs_f64(),
        out.n_panels,
        cfg.freqs.len(),
        out.balance_error
    ));
    res.spectra.extend(out.spectra);
    Ok(())
}

// ------------------------------------------------------------------------------------------ run

/// Runs all duct chains and analytic Rayleigh radiators of the model (a model that needs no Chrono system, see
/// [`super::is_standalone`]).
pub fn run(
    project: &Project,
    case: usize,
    res: &mut CaseResult,
    cancel: &AtomicBool,
    say: &mut dyn FnMut(String),
) -> Result<(), String> {
    let cs = chains(project)?;
    if !cs.is_empty() && project.study.kind != StudyKind::Frequency {
        return Err("duct acoustics are analysed in the Steady State (frequency domain) study".into());
    }
    for ch in &cs {
        run_chain(project, case, ch, res, cancel, say)?;
    }
    for c in project.components.iter().filter(|c| is_rayleigh(&c.kind) && !rayleigh_uses_fe(c)) {
        run_rayleigh(project, case, c, res, cancel, say)?;
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------ checks

/// Model checks of the duct chains and Rayleigh radiators.
pub fn validate(p: &Project, out: &mut Vec<Issue>) {
    let err = |out: &mut Vec<Issue>, id: Option<u32>, m: String| {
        out.push(Issue { error: true, comp: id, conn: None, msg: m })
    };
    let warn = |out: &mut Vec<Issue>, id: Option<u32>, m: String| {
        out.push(Issue { error: false, comp: id, conn: None, msg: m })
    };
    let ducts: Vec<&Component> = p.components.iter().filter(|c| is_duct(&c.kind)).collect();
    if !ducts.is_empty() {
        if p.study.kind != StudyKind::Frequency {
            err(out, None, "duct acoustic elements are analysed in the Steady State (frequency domain) study: choose it in the Run Setup".into());
        }
        if !super::is_standalone(p) {
            err(out, None, "a model with duct acoustic elements cannot also contain components of other physics (the duct analysis runs on its own): split the model".into());
        }
        match chains(p) {
            Err(e) => err(out, None, e),
            Ok(cs) => {
                if cs.is_empty() {
                    err(out, None, "duct acoustic elements need a Duct Source at the start of the chain".into());
                }
                let mut used: BTreeSet<u32> = BTreeSet::new();
                for ch in &cs {
                    used.insert(ch.source);
                    used.extend(ch.elems.iter().copied());
                    used.extend(ch.end);
                    if ch.end.is_none() {
                        warn(
                            out,
                            Some(ch.source),
                            "the chain has no Duct Termination (the last 'out' is open): an anechoic end is assumed"
                                .into(),
                        );
                    }
                    if ch.elems.is_empty() {
                        err(out, Some(ch.source), "no duct element between the source and the termination".into());
                        continue;
                    }
                    let mut ok = true;
                    for id in &ch.elems {
                        let Some(c) = p.comp(*id) else { continue };
                        match element_of(&P { comp: c, project: p, case: 0 }).and_then(|e| e.check().map(|_| e)) {
                            Ok(_) => {}
                            Err(m) => {
                                ok = false;
                                err(out, Some(*id), m);
                            }
                        }
                    }
                    if !ok {
                        continue;
                    }
                    match build_muffler(p, 0, ch) {
                        Err(m) => err(out, Some(ch.source), m),
                        Ok(m) => match m.areas() {
                            Err(m) => err(out, Some(ch.source), m),
                            Ok((s_in, _)) => {
                                // volume flow constant along the chain: the Mach number is highest in the narrowest duct
                                let q_mean = (m.mach_in * s_in).abs();
                                let s_min =
                                    m.elems.iter().flat_map(|e| [e.s_in(), e.s_out()]).flatten().fold(s_in, f64::min);
                                if !m.mach_in.is_finite() || q_mean / s_min >= 0.9 {
                                    err(out, Some(ch.source), "the Mach number of the mean flow must stay below 0.9 in every duct (it is highest in the narrowest one)".into());
                                }
                                let lossy = ch.elems.iter().filter_map(|id| p.comp(*id)).any(
                                    |c| matches!(c.params.get("losses"), Some(Value::Choice(s)) if s != LOSS_NONE),
                                );
                                if lossy && m.mach_in != 0.0 {
                                    warn(out, Some(ch.source), "wall losses together with mean flow use the complex wavenumber in the convected-wave matrix: approximate".into());
                                }
                            }
                        },
                    }
                }
                for c in &ducts {
                    if !used.contains(&c.id) {
                        warn(
                            out,
                            Some(c.id),
                            "is not wired into a chain that starts at a Duct Source: it is ignored".into(),
                        );
                    }
                }
            }
        }
    }
    for c in p.components.iter().filter(|c| is_rayleigh(&c.kind)) {
        let q = P { comp: c, project: p, case: 0 };
        let rho_c = (q.num("rho").unwrap_or(0.0), q.num("c").unwrap_or(0.0));
        if !(rho_c.0 > 0.0 && rho_c.1 > 0.0) {
            err(out, Some(c.id), "the fluid density and the speed of sound must be positive".into());
        }
        if parse_points(&q.text("obs")).is_empty() {
            warn(
                out,
                Some(c.id),
                "no valid observation points (x y z; x y z; ...): only the radiated power is computed".into(),
            );
        }
        if rayleigh_uses_fe(c) {
            if wired(p, c.id, "body").is_empty() {
                err(
                    out,
                    Some(c.id),
                    "the 'body' interface must be wired to an FE solid or shell part whose vibration radiates".into(),
                );
            }
            if fluid_loading(c) {
                if !matches!(p.study.kind, StudyKind::Modal | StudyKind::Frequency) {
                    err(out, Some(c.id), "with fluid loading the radiator runs on the in-vacuo modes of the part: choose the Modal or Steady State study".into());
                }
                if p.study.kind == StudyKind::Modal {
                    let lo = q.num("f_min").unwrap_or(0.0);
                    if !(lo > 0.0 && q.num("f_max").unwrap_or(0.0) > lo) {
                        err(out, Some(c.id), "the frequency range must be positive and increasing".into());
                    }
                }
                if !(q.num("eta").unwrap_or(0.0) >= 0.0) {
                    err(out, Some(c.id), "the structural loss factor must not be negative".into());
                }
            } else if !matches!(p.study.kind, StudyKind::Frequency | StudyKind::Transient) {
                err(out, Some(c.id), "radiates the vibration of a frequency response (Steady State) or a Transient study (or switch on fluid loading for the Modal study)".into());
            }
        } else {
            if !wired(p, c.id, "body").is_empty() {
                warn(
                    out,
                    Some(c.id),
                    format!(
                        "the 'body' interface is wired, but 'Velocity field' is '{}' — the connected body is ignored (switch 'Velocity field' to '{}' to radiate from an FE surface)",
                        q.choice("source"),
                        RAD_FE
                    ),
                );
            }
            for x in parse_points(&q.text("obs")) {
                if x[2] <= 0.0 {
                    warn(out, Some(c.id), "an observation point is not in front of the baffle (z > 0): the Rayleigh integral is valid in the half space z > 0 only".into());
                    break;
                }
            }
            let pos = |k: &str| q.num(k).unwrap_or(0.0) > 0.0;
            let dims_ok = if q.choice("source") == RAD_PISTON {
                pos("radius") && q.int("rings").unwrap_or(0) >= 1
            } else {
                pos("lx")
                    && pos("ly")
                    && q.int("nx").unwrap_or(0) >= 1
                    && q.int("ny").unwrap_or(0) >= 1
                    && q.int("m").unwrap_or(0) >= 1
                    && q.int("n").unwrap_or(0) >= 1
            };
            if !dims_ok || !pos("v0") {
                err(
                    out,
                    Some(c.id),
                    "the dimensions, the mesh counts, the mode numbers and the velocity amplitude must be positive"
                        .into(),
                );
            }
        }
    }
}
