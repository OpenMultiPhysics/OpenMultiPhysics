//! Multi-dimensional rocket nozzle flow (`gas_rocket_nozzle` with the 2D axisymmetric or 3D model): the
//! compressible, multi-species, reacting Euler equations solved by finite volumes on a body-fitted grid of the
//! wall contour ([`grid`], [`solver`]), coupled to the gas network and to Chrono.
//!
//! * Chamber: the volume wired to `in` (Combustor or Volume) is the stagnation state of the inflow. Every study
//!   step the flow is advanced (explicit sub-steps at the Courant limit) with the chamber state of the step
//!   start, and the mean mass flow it drew leaves the chamber volume during the step (a network source at the
//!   chamber state; the chamber energy leaves at its enthalpy, which is the total enthalpy of the inflow).
//! * Back pressure: the node at `out` (Ambient or Volume); what leaves the exit enters it with its total
//!   enthalpy and composition. In 3D the back pressure can vary around the circumference (p_b (1 + δ cos φ)),
//!   which tilts an internal shock and produces a side load.
//! * Chemistry: frozen (the composition is carried), shifting equilibrium (table over T and partial density
//!   built once for the chamber's element composition, applied after every sub-step: [`eqtab`]), finite-rate
//!   (the mechanism's kinetics in every cell, operator-split every `n_chem` sub-steps: [`kinetics`]).
//! * Forces: the momentum flux out of the gas through the wall and inlet faces (the wall pressure and the
//!   chamber head-end force, whose sum with the ambient pressure on the outer surface, p_b A_e along the axis,
//!   is the force on the engine; at steady state it equals −(ṁ u_e + (p_e − p_b) A_e) from the exit plane).
//!   With `mount` wired, force and moment act on the body in its frame (six load functions), so they turn with
//!   a gimballed body.
//!
//! Not modelled: viscosity (boundary layers, flow separation and its side loads, wall heat transfer),
//! turbulence, condensed phases; the plume outside the exit plane only with `domain` = external region
//! (otherwise the exit is a boundary at the back pressure).

pub mod dump;
pub mod eqtab;
pub mod grid;
pub mod kinetics;
pub mod solver;

use super::nozzle::{self, Chamber, Contour, G0};
use super::thermo::Mech;
use crate::cfd::viz::QField;
use crate::run::{Curve, CurveDomain};
use grid::{Bc, Grid, V3, add, cross, dot, norm, scale, sub};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use solver::{Acc, Ambient, Inflow, Solver};
use std::f64::consts::PI;
use std::sync::Arc;

/// Field data of a multi-dimensional nozzle for the result viewers.
///
/// Grid: `ni` axial cells of the nozzle and `ni_ext` of the external region (0 without one) between the stations
/// `x` (contour x [m], ni + ni_ext + 1 values; x[ni] is the exit plane); `nj` rings of the nozzle and `nj_ext`
/// more rings of the external region between the relative radii `eta` (nj + nj_ext + 1 values: 0 = axis, 1 = the
/// wall or the exit radius, beyond 1 the outer rings, eta[nj + nj_ext] = far-field radius / exit radius). The
/// radius scale at station i is `r_wall[i]` (the wall radius in the nozzle, the exit radius in the external
/// region), so the corner (i, j) of the meridional grid is (x[i], eta[j]·r_wall[i]). Slabs i < ni have the rings
/// j < nj, slabs i ≥ ni all nj + nj_ext rings. Ring j has `nth[j]` cells around the axis, cell k spanning the
/// azimuth [2πk/nth[j], 2π(k+1)/nth[j]) measured from the reference transverse direction (nozzle frame y axis)
/// towards z; an axisymmetric result has nth = 1 everywhere (one meridional cell per (i, j), valid for every
/// azimuth). Cell order in the frames: slab i, then ring j, then k: index = S(i) + Σ_{j'<j} nth[j'] + k with
/// S(i) = Σ_{i'<i} (cells of slab i'), cells of a slab = Σ of nth over its rings.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct FieldViz {
    pub comp: String,
    /// 3D (else axisymmetric)
    pub dim3: bool,
    pub ni: usize,
    pub nj: usize,
    /// external region: axial cells beyond the exit and rings beyond the exit radius (0 without one)
    #[serde(default)]
    pub ni_ext: usize,
    #[serde(default)]
    pub nj_ext: usize,
    pub nth: Vec<usize>,
    pub x: Vec<f32>,
    pub r_wall: Vec<f32>,
    pub eta: Vec<f32>,
    /// throat position (contour x) [m] and radius [m]
    pub x_throat: f32,
    pub r_throat: f32,
    /// the nozzle frame in the body frame of the mount (or the model frame): flow axis (x), reference
    /// transverse direction (y), and the throat center (body frame) [m]
    pub axis: [f32; 3],
    pub ref_dir: [f32; 3],
    pub throat_pos: [f32; 3],
    /// body wired to `mount` (its index in the snapshot's bodies), whose frame the nozzle frame refers to;
    /// None: the model frame
    #[serde(default)]
    pub body: Option<i32>,
    /// name, unit and group of every field, in the order of `NozzleFrame::v`
    pub fields: Vec<crate::cfd::viz::ExtraMeta>,
    pub frames: Vec<NozzleFrame>,
}

/// Cell fields at one result time (one 16-bit quantized array per field of [`FieldViz::fields`], nc values).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct NozzleFrame {
    pub t: f64,
    pub v: Vec<QField>,
}

enum ChemFv {
    Frozen,
    Equil { tab: Option<eqtab::EqTable>, builds: usize, frozen: usize },
    Kin { k: kinetics::Kinetics, h: Vec<f64>, every: usize, count: usize, dt_acc: f64, checked: bool, failed: usize },
}

/// Mapping between the solver's reduced species basis and the full gas-network mechanism.
enum SpeciesMap {
    /// Full mechanism (1:1).
    Full,
    /// Active-species subset built with [`Mech::subset`]: solver species `i` is full species `keep[i]` (sorted).
    Subset { keep: Vec<usize> },
    /// Frozen 1-stream (`nv = 5`) or 2-stream (`nv = 6`) mixture-fraction reduction:
    /// `Y_full(Z) = Z * y_a + (1 - Z) * y_b`.
    TwoStream { y_a: Vec<f64>, y_b: Vec<f64>, one_stream: bool, inv_w_a: f64, inv_w_b: f64 },
}

/// Tolerances for keeping a frozen run on the 2-stream affine manifold when an upstream equilibrium
/// combustor's composition drifts slightly around its operating point (exact `0%` error when constant).
const TWO_STREAM_Y_TOL: f64 = 2e-3;
const TWO_STREAM_R_TOL: f64 = 1e-3;

fn same_comp(a: &[f64], b: &[f64], tol: f64) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol)
}

/// Projects `y` onto `z * y_a + (1 - z) * y_b` (`z` clamped to `[0, 1]`); returns `(z, max_abs_y_err)`.
fn project_two_stream(y: &[f64], y_a: &[f64], y_b: &[f64]) -> (f64, f64) {
    let (mut num, mut den) = (0.0, 0.0);
    for k in 0..y.len() {
        let d = y_a[k] - y_b[k];
        num += (y[k] - y_b[k]) * d;
        den += d * d;
    }
    let z = if den > 1e-24 { (num / den).clamp(0.0, 1.0) } else { 1.0 };
    let mut err = 0.0f64;
    for k in 0..y.len() {
        let yp = z * y_a[k] + (1.0 - z) * y_b[k];
        err = err.max((y[k] - yp).abs());
    }
    (z, err)
}

fn fits_one_stream(mech: &Mech, y: &[f64], y_a: &[f64]) -> bool {
    let mut err = 0.0f64;
    for k in 0..y.len() {
        err = err.max((y[k] - y_a[k]).abs());
    }
    if err > TWO_STREAM_Y_TOL {
        return false;
    }
    if err > 1e-12 {
        let w0 = mech.mean_w(y);
        let wa = mech.mean_w(y_a);
        if (w0 - wa).abs() / w0.max(1e-30) > TWO_STREAM_R_TOL {
            return false;
        }
    }
    true
}

fn fits_two_stream(mech: &Mech, y: &[f64], y_a: &[f64], y_b: &[f64]) -> Option<(f64, Vec<f64>)> {
    let (z, err) = project_two_stream(y, y_a, y_b);
    if err > TWO_STREAM_Y_TOL {
        return None;
    }
    let y_proj: Vec<f64> = (0..y.len()).map(|k| z * y_a[k] + (1.0 - z) * y_b[k]).collect();
    if err > 1e-12 {
        let w0 = mech.mean_w(y);
        let wp = mech.mean_w(&y_proj);
        if (w0 - wp).abs() / w0.max(1e-30) > TWO_STREAM_R_TOL {
            return None;
        }
    }
    Some((z, y_proj))
}

/// Names of the time channels (in addition to the exit mole fractions of the reported species).
const NAMES: &[(&str, &str)] = &[
    ("chamber pressure", "Pa"),
    ("chamber pressure (bar)", "bar"),
    ("chamber temperature", "K"),
    ("mass flow (throat)", "kg/s"),
    ("mass flow (exit)", "kg/s"),
    ("thrust", "N"),
    ("specific impulse", "s"),
    ("characteristic velocity c*", "m/s"),
    ("thrust coefficient", "-"),
    ("throat Mach number", "-"),
    ("exit Mach number", "-"),
    ("exit pressure", "Pa"),
    ("exit temperature", "K"),
    ("exit velocity", "m/s"),
    ("back pressure", "Pa"),
    ("shock position (from throat)", "m"),
    ("shock area ratio", "-"),
    ("mass flow (inlet)", "kg/s"),
    ("thrust (exit momentum)", "N"),
    ("mass in nozzle", "kg"),
    ("side force", "N"),
    ("side force (reference direction)", "N"),
    ("side force (normal direction)", "N"),
    ("side moment (throat)", "N·m"),
    ("mount force x", "N"),
    ("mount force y", "N"),
    ("mount force z", "N"),
    ("mount moment x", "N·m"),
    ("mount moment y", "N·m"),
    ("mount moment z", "N·m"),
];

/// A multi-dimensional rocket nozzle of the gas network.
pub struct FvRt {
    pub comp: String,
    pub s: Solver,
    pub wall: Contour,
    pub at: f64,
    pub ae: f64,
    /// throat (contour x) and its station
    x_t: f64,
    i_t: usize,
    /// full revolution over the computed sector (2π/Δθ for the wedge, 1 in 3D)
    rev: f64,
    chem: ChemFv,
    /// chamber volume, back-pressure volume and the two network flows (chamber source, exit injector)
    pub vol_in: usize,
    pub vol_out: usize,
    pub flow_in: usize,
    pub flow_out: usize,
    /// mount: body and the six load functions (force x, y, z, torque x, y, z in the body frame)
    pub body: Option<(i32, [i32; 6])>,
    /// nozzle frame axes in the body frame (flow axis, reference transverse, normal) and the throat center
    axes: [V3; 3],
    pos: V3,
    asym: f64,
    /// ambient flow velocity (nozzle frame) [m/s]
    v_amb: V3,
    /// Σ A and Σ x × A of the hardware faces (inlet, wall, base) for the ambient-pressure term [m²], [m³]
    hw_a: V3,
    hw_xa: V3,
    /// sensible stagnation enthalpy of the inflow h₀ − h(298 K) of the last step [J/kg] (energy diagnostics)
    h_sens: f64,
    species: Vec<usize>,
    out: Vec<f64>,
    /// boundary integrals of the last study step and the totals (conservation audit)
    last: Acc,
    last_dt: f64,
    mass0: f64,
    m_in_tot: f64,
    m_out_tot: f64,
    /// field output: every n-th result frame
    field_every: usize,
    frame_k: usize,
    pub viz: FieldViz,
    steady: bool,
    kinetic: bool,
    opts: nozzle::Opts,
    pub wall_time: f64,
    pub steps: usize,
    /// thread pool of the solver, sized to the grid (None: the global pool)
    pool: Option<Arc<rayon::ThreadPool>>,
    threads: usize,
    notes: Vec<String>,
    msgs: Vec<String>,
    /// development dump of the run (`OMP_NOZZLE_DUMP`, see [`dump`]) and the case index its directory is named
    /// after (0 unless the caller sets it)
    dump: Option<dump::Dump>,
    pub dump_case: usize,
    chem_name: String,
    /// mapping from solver species basis (1-/2-stream, subset, or full) to full mechanism species
    smap: SpeciesMap,
}

/// Cells per solver thread: tuned so LTS subsets avoid waking extra workers for tiny per-level passes while
/// 3D grids (~14k cells) still saturate all performance cores.
const CELLS_PER_THREAD: usize = 400;

/// Performance cores of the machine (the efficiency cores of a hybrid CPU stall every parallel pass).
fn performance_cores() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        #[cfg(target_os = "macos")]
        {
            let name = std::ffi::CString::new("hw.perflevel0.physicalcpu").unwrap();
            let mut v: i32 = 0;
            let mut sz = std::mem::size_of::<i32>();
            // SAFETY: reads one i32 into a local of the size passed
            let r = unsafe {
                libc::sysctlbyname(
                    name.as_ptr(),
                    &mut v as *mut i32 as *mut libc::c_void,
                    &mut sz,
                    std::ptr::null_mut(),
                    0,
                )
            };
            if r == 0 && v > 0 {
                return v as usize;
            }
        }
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
    })
}

/// Thread pool of the flow solver of a grid of `nc` cells: one thread per [`CELLS_PER_THREAD`] cells, at most the
/// performance cores and the thread budget of the case. `OMP_NOZZLE_THREADS` sets the count, `RAYON_NUM_THREADS`
/// caps it.
fn solver_pool(nc: usize) -> (usize, Option<Arc<rayon::ThreadPool>>) {
    let env = |k: &str| std::env::var(k).ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|n| *n > 0);
    let mut n = (nc / CELLS_PER_THREAD).clamp(1, performance_cores().min(crate::run::thread_budget()).max(1));
    if let Some(e) = env("OMP_NOZZLE_THREADS") {
        n = e;
    } else if let Some(e) = env("RAYON_NUM_THREADS") {
        n = n.min(e);
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .thread_name(|i| format!("nozzle-fv-{i}"))
        .build()
        .ok()
        .map(Arc::new);
    (n, pool)
}

fn unit(v: V3) -> V3 {
    let l = norm(v);
    if l > 1e-12 { scale(v, 1.0 / l) } else { [1.0, 0.0, 0.0] }
}

/// Settings of a multi-dimensional nozzle read from its attributes.
pub struct Spec {
    pub dim3: bool,
    pub n_ax: usize,
    pub n_rad: usize,
    pub n_theta: usize,
    pub cfl: f64,
    pub chem: String,
    pub n_chem: usize,
    pub init_steady: bool,
    pub dir: V3,
    pub pos: V3,
    pub side: V3,
    pub asym: f64,
    pub p0: f64,
    pub t0: f64,
    pub y0: Vec<f64>,
    pub field_every: usize,
    pub steady: bool,
    pub kinetic: bool,
    pub opts: nozzle::Opts,
    /// external region downstream of the exit (None: the exit plane is the boundary)
    pub ext: Option<grid::Ext>,
    /// ambient flow velocity in the body frame [m/s] (external region)
    pub v_amb: V3,
    /// double flux at contacts between gases
    pub double_flux: bool,
}

/// Initial state of the ambient at the back-pressure node: p [Pa], T [K], composition.
pub struct AmbientState {
    pub p: f64,
    pub t: f64,
    pub y: Vec<f64>,
}

impl FvRt {
    /// Builds the grid and the initial flow. `chamber`: the initial state of the chamber volume and `pb` the
    /// initial back pressure (for the steady quasi-1D initialization).
    pub fn new(
        comp: &str,
        wall: Contour,
        sp: &Spec,
        mech: Arc<Mech>,
        species: Vec<usize>,
        chamber: &Chamber,
        amb0: &AmbientState,
        log: &mut Vec<String>,
    ) -> Result<FvRt, String> {
        let pb = amb0.p;
        let t_build = std::time::Instant::now();
        let (x_t, r_t) = wall.throat();
        let at = PI * r_t * r_t;
        let ae = wall.exit_area();
        let g = Grid::new(&wall, sp.n_ax, sp.n_rad, sp.n_theta, !sp.dim3, sp.ext);
        let rev = if g.wedge { 2.0 * PI / g.dtheta } else { 1.0 };
        let i_t = g.station_at(x_t);
        let nc = g.nc;
        // nozzle axes in the body frame
        let e1 = scale(unit(sp.dir), -1.0);
        let mut e2 = sub(sp.side, scale(e1, dot(sp.side, e1)));
        if norm(e2) < 1e-9 {
            e2 = if e1[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
            e2 = sub(e2, scale(e1, dot(e2, e1)));
        }
        let e2 = unit(e2);
        let e3 = cross(e1, e2);
        // ambient flow in the nozzle frame (axisymmetric: its axial component only)
        let mut v_amb = [dot(sp.v_amb, e1), dot(sp.v_amb, e2), dot(sp.v_amb, e3)];
        if !sp.dim3 {
            v_amb = [v_amb[0], 0.0, 0.0];
        }
        // hardware faces (inlet = chamber head end, wall, base) for the ambient-pressure term of the force
        let (mut hw_a, mut hw_xa) = ([0.0; 3], [0.0; 3]);
        for (b, k) in g.b_kind.iter().enumerate() {
            if matches!(k, Bc::Inlet | Bc::Wall | Bc::Base) {
                hw_a = add(hw_a, g.b_a[b]);
                hw_xa = add(hw_xa, cross(g.b_c[b], g.b_a[b]));
            }
        }
        let dump = dump::Dump::from_env();
        let is_fixed = std::env::var("OMP_NOZZLE_PREC").as_deref() == Ok("fixed");
        let steady_sol = if sp.init_steady {
            match nozzle::solve(&mech, None, chamber, &wall, false, pb, &nozzle::Opts { n: 300, ..Default::default() })
            {
                Ok(st) => {
                    log.push(format!("{comp}: initial flow from the steady quasi-1D frozen solution of the chamber's initial state ({} Pa, {} K)", crate::model::fmt_num(chamber.p0), crate::model::fmt_num(chamber.t0)));
                    Some(st)
                }
                Err(e) => {
                    log.push(format!("warning: {comp}: the steady quasi-1D initialization failed ({e}): the nozzle starts from its initial state at rest"));
                    None
                }
            }
        } else {
            None
        };
        let use_reduced = sp.chem == nozzle::CHEM_FROZEN && dump.is_none() && !is_fixed;
        let cfl = sp.cfl.clamp(0.05, 0.9);
        let (mut s, smap) = if use_reduced {
            let y_noz =
                steady_sol.as_ref().and_then(|st| st.st.first().map(|c| c.y.clone())).unwrap_or_else(|| sp.y0.clone());
            let (one_stream, y_a, y_b) = if g.ni_ext > 0 && !same_comp(&y_noz, &amb0.y, 1e-12) {
                (false, y_noz, amb0.y.clone())
            } else {
                (true, y_noz.clone(), y_noz)
            };
            let inv_w_a = 1.0 / mech.mean_w(&y_a);
            let inv_w_b = 1.0 / mech.mean_w(&y_b);
            let mut s = Solver::new_two_stream(g, mech.clone(), &y_a, &y_b, one_stream, sp.p0, sp.t0, 1.0, cfl, r_t);
            if let Some(st) = &steady_sol {
                let y_cell: &[f64] = if one_stream { &[1.0] } else { &[1.0, 0.0] };
                init_from_y(&mut s, &wall, st, Some(y_cell));
            }
            if s.g.ni_ext > 0 {
                let y_ext: &[f64] = if one_stream { &[1.0] } else { &[0.0, 1.0] };
                for c in s.g.slab_off[s.g.ni]..s.g.nc {
                    s.set_cell(c, amb0.p, amb0.t, v_amb, y_ext);
                }
                let _ = s.prim();
            }
            (s, SpeciesMap::TwoStream { y_a, y_b, one_stream, inv_w_a, inv_w_b })
        } else {
            let mut s = Solver::new(g, mech.clone(), sp.p0, sp.t0, &sp.y0, cfl, r_t);
            if let Some(st) = &steady_sol {
                init_from_y(&mut s, &wall, st, None);
            }
            if s.g.ni_ext > 0 {
                for c in s.g.slab_off[s.g.ni]..s.g.nc {
                    s.set_cell(c, amb0.p, amb0.t, v_amb, &amb0.y);
                }
                let _ = s.prim();
            }
            (s, SpeciesMap::Full)
        };
        s.double_flux = sp.double_flux;
        let mut notes = vec![];
        let chem = match sp.chem.as_str() {
            nozzle::CHEM_EQ => ChemFv::Equil { tab: None, builds: 0, frozen: 0 },
            nozzle::CHEM_KIN => match kinetics::Kinetics::load(&mech) {
                Ok(k) => {
                    log.push(format!("{comp}: finite-rate chemistry with {} reactions of {} (native kinetics, ROS2 per cell every {} flow step(s))", k.n_reactions(), mech.file, sp.n_chem.max(1)));
                    ChemFv::Kin {
                        k,
                        h: vec![0.0; nc],
                        every: sp.n_chem.max(1),
                        count: 0,
                        dt_acc: 0.0,
                        checked: false,
                        failed: 0,
                    }
                }
                Err(e) => {
                    notes.push(format!(
                        "warning: the kinetics of {} could not be read ({e}): shifting equilibrium instead",
                        mech.file
                    ));
                    ChemFv::Equil { tab: None, builds: 0, frozen: 0 }
                }
            },
            _ => ChemFv::Frozen,
        };
        let mass0 = s.mass() * rev;
        let fields = field_meta(&mech, &species);
        let g = &s.g;
        let viz = FieldViz {
            comp: comp.into(),
            dim3: !g.wedge,
            ni: g.ni,
            nj: g.nj,
            ni_ext: g.ni_ext,
            nj_ext: g.nj_ext,
            nth: g.nth.clone(),
            x: g.xs.iter().map(|v| *v as f32).collect(),
            r_wall: g.rw.iter().map(|v| *v as f32).collect(),
            eta: g.eta.iter().map(|v| *v as f32).collect(),
            x_throat: x_t as f32,
            r_throat: r_t as f32,
            axis: e1.map(|v| v as f32),
            ref_dir: e2.map(|v| v as f32),
            throat_pos: sp.pos.map(|v| v as f32),
            body: None,
            fields,
            frames: vec![],
        };
        log.push(format!(
            "{comp}: {} finite-volume grid: {} axial × {} radial{}{} = {} cells (throat cell {} × {} mm), built in {:.2} s",
            if g.wedge { "axisymmetric" } else { "3D" },
            g.ni,
            g.nj,
            if g.wedge { String::new() } else { format!(" rings of {}–{} cells around", g.nth.get(1).copied().unwrap_or(1), g.nth[g.nj - 1]) },
            if g.ni_ext > 0 {
                format!(
                    ", external region {} axial × {} more rings to x = {} m, r = {} m",
                    g.ni_ext,
                    g.nj_ext,
                    crate::model::fmt_num(g.xs[g.ni_tot()]),
                    crate::model::fmt_num(g.eta[g.nj + g.nj_ext] * g.rw[g.ni])
                )
            } else {
                String::new()
            },
            g.nc,
            crate::model::fmt_num(((g.xs[(i_t + 1).min(g.ni)] - g.xs[i_t.saturating_sub(1)]) * 0.5e3 * 100.0).round() / 100.0),
            crate::model::fmt_num((r_t / g.nj as f64 * 1e5).round() / 100.0),
            t_build.elapsed().as_secs_f64()
        ));
        let nout = NAMES.len() + species.len();
        let (nthreads, pool) = solver_pool(nc);
        log.push(format!("{comp}: flow solver on {nthreads} thread(s) ({} cells)", nc));
        Ok(FvRt {
            comp: comp.into(),
            s,
            wall,
            at,
            ae,
            x_t,
            i_t,
            rev,
            chem,
            vol_in: 0,
            vol_out: 0,
            flow_in: 0,
            flow_out: 0,
            body: None,
            axes: [e1, e2, e3],
            pos: sp.pos,
            asym: if sp.dim3 && sp.ext.is_none() { sp.asym } else { 0.0 },
            v_amb,
            hw_a,
            hw_xa,
            h_sens: 0.0,
            species,
            out: vec![0.0; nout],
            last: Acc::default(),
            last_dt: 0.0,
            mass0,
            m_in_tot: 0.0,
            m_out_tot: 0.0,
            field_every: sp.field_every.max(1),
            frame_k: 0,
            viz,
            steady: sp.steady,
            kinetic: sp.kinetic,
            opts: sp.opts,
            wall_time: 0.0,
            steps: 0,
            pool,
            threads: nthreads,
            notes,
            msgs: vec![],
            dump,
            dump_case: 0,
            chem_name: sp.chem.clone(),
            smap,
        })
    }

    /// Reconstructs full-mechanism mass fraction of species `k_full` in cell `c`.
    #[inline]
    fn cell_y_full(&self, c: usize, k_full: usize) -> f64 {
        match &self.smap {
            SpeciesMap::Full => self.s.y[c * self.s.ns + k_full],
            SpeciesMap::Subset { keep } => match keep.binary_search(&k_full) {
                Ok(i) => self.s.y[c * self.s.ns + i],
                Err(_) => 0.0,
            },
            SpeciesMap::TwoStream { y_a, y_b, one_stream, .. } => {
                if *one_stream {
                    y_a[k_full]
                } else {
                    let z = self.s.y[c * 2];
                    z * y_a[k_full] + (1.0 - z) * y_b[k_full]
                }
            }
        }
    }

    /// Mean molar mass [kg/kmol] of cell `c` in the full mechanism.
    #[inline]
    fn cell_mean_w(&self, mech: &Mech, c: usize) -> f64 {
        match &self.smap {
            SpeciesMap::Full => mech.mean_w(&self.s.y[c * self.s.ns..(c + 1) * self.s.ns]),
            SpeciesMap::Subset { .. } => self.s.mech.mean_w(&self.s.y[c * self.s.ns..(c + 1) * self.s.ns]),
            SpeciesMap::TwoStream { one_stream, inv_w_a, inv_w_b, .. } => {
                let inv_w = if *one_stream {
                    *inv_w_a
                } else {
                    let z = self.s.y[c * 2];
                    z * inv_w_a + (1.0 - z) * inv_w_b
                };
                if inv_w > 0.0 { 1.0 / inv_w } else { 28.96 }
            }
        }
    }

    /// Expands a reduced boundary species-mass integral into normalized full-mechanism mass fractions.
    fn expand_y_flux(&self, y_red: &[f64], full_ns: usize) -> Option<Vec<f64>> {
        match &self.smap {
            SpeciesMap::Full => {
                let s: f64 = y_red.iter().map(|v| v.max(0.0)).sum();
                (s > 0.0).then(|| y_red.iter().map(|v| v.max(0.0) / s).collect())
            }
            SpeciesMap::Subset { keep } => {
                let s: f64 = y_red.iter().map(|v| v.max(0.0)).sum();
                if !(s > 0.0) {
                    return None;
                }
                let mut full = vec![0.0; full_ns];
                for (i, &kf) in keep.iter().enumerate() {
                    full[kf] = y_red[i].max(0.0) / s;
                }
                Some(full)
            }
            SpeciesMap::TwoStream { y_a, y_b, one_stream, .. } => {
                if *one_stream {
                    return Some(y_a.clone());
                }
                let ma = y_red.first().copied().unwrap_or(0.0).max(0.0);
                let mb = y_red.get(1).copied().unwrap_or(0.0).max(0.0);
                let s = ma + mb;
                if !(s > 0.0) {
                    return None;
                }
                let za = ma / s;
                let zb = mb / s;
                Some((0..full_ns).map(|k| za * y_a[k] + zb * y_b[k]).collect())
            }
        }
    }

    /// Ensures `self.s` and `self.smap` can represent `inflow` and `amb` exactly, promoting 1-stream -> 2-stream
    /// or expanding 2-stream -> `Mech::subset` / `Full` seamlessly if boundary compositions leave the affine span.
    /// Returns `(inflow_solver, amb_solver)` in the solver's active species basis.
    fn ensure_species_map(&mut self, mech: &Arc<Mech>, inflow: &Inflow, amb: &Ambient) -> (Inflow, Ambient) {
        let need_amb = self.s.g.ni_ext > 0 || amb.push;
        let full_ns = mech.n();
        let mut expand_from_two: Option<(Vec<f64>, Vec<f64>)> = None;
        if let SpeciesMap::TwoStream { y_a, y_b, one_stream, inv_w_b, .. } = &mut self.smap {
            if *one_stream {
                if !fits_one_stream(mech, &inflow.y, y_a) {
                    self.s.promote_to_two_stream(y_a, &inflow.y);
                    *y_b = inflow.y.clone();
                    *inv_w_b = 1.0 / mech.mean_w(y_b);
                    *one_stream = false;
                } else if need_amb && !fits_one_stream(mech, &amb.y, y_a) {
                    self.s.promote_to_two_stream(y_a, &amb.y);
                    *y_b = amb.y.clone();
                    *inv_w_b = 1.0 / mech.mean_w(y_b);
                    *one_stream = false;
                }
            }
            if *one_stream {
                let mix = self.s.two_stream.as_ref().expect("two_stream").mix_a;
                let inf_s = Inflow {
                    p0: inflow.p0,
                    t0: inflow.t0,
                    y: vec![1.0],
                    mix,
                    h0: mix.h(inflow.t0),
                    rho0: inflow.p0 / (mix.r * inflow.t0),
                };
                let amb_s = Ambient { y: vec![1.0], ..amb.clone() };
                return (inf_s, amb_s);
            }
            let in_fit = fits_two_stream(mech, &inflow.y, y_a, y_b);
            let amb_fit = if need_amb { fits_two_stream(mech, &amb.y, y_a, y_b) } else { Some((0.0, y_b.clone())) };
            if let (Some((z_in, y_in_proj)), Some((z_amb, _))) = (in_fit, amb_fit) {
                let ts = self.s.two_stream.as_ref().expect("two_stream");
                let mix_in = if z_in == 1.0 {
                    ts.mix_a
                } else if z_in == 0.0 {
                    ts.mix_b
                } else {
                    mech.mix(&y_in_proj)
                };
                let inf_s = Inflow {
                    p0: inflow.p0,
                    t0: inflow.t0,
                    y: vec![z_in, 1.0 - z_in],
                    mix: mix_in,
                    h0: mix_in.h(inflow.t0),
                    rho0: inflow.p0 / (mix_in.r * inflow.t0),
                };
                let amb_s = Ambient { y: vec![z_amb, 1.0 - z_amb], ..amb.clone() };
                return (inf_s, amb_s);
            }
            expand_from_two = Some((y_a.clone(), y_b.clone()));
        }
        if let Some((y_a, y_b)) = expand_from_two {
            let mut keep: Vec<usize> = (0..full_ns)
                .filter(|&k| y_a[k] > 0.0 || y_b[k] > 0.0 || inflow.y[k] > 0.0 || (need_amb && amb.y[k] > 0.0))
                .collect();
            if keep.is_empty() {
                keep.push(0);
            }
            if keep.len() < full_ns {
                let sub_mech = mech.subset(&keep);
                let ya_sub: Vec<f64> = keep.iter().map(|&k| y_a[k]).collect();
                let yb_sub: Vec<f64> = keep.iter().map(|&k| y_b[k]).collect();
                self.s.expand_from_two_stream(sub_mech, &ya_sub, &yb_sub);
                self.smap = SpeciesMap::Subset { keep };
            } else {
                self.s.expand_from_two_stream(mech.clone(), &y_a, &y_b);
                self.smap = SpeciesMap::Full;
            }
        }
        let mut subset_expand: Option<(Vec<usize>, Vec<usize>)> = None;
        if let SpeciesMap::Subset { keep } = &self.smap {
            let missing = (0..full_ns)
                .any(|k| (inflow.y[k] > 0.0 || (need_amb && amb.y[k] > 0.0)) && keep.binary_search(&k).is_err());
            if missing {
                let mut new_keep = keep.clone();
                for k in 0..full_ns {
                    if (inflow.y[k] > 0.0 || (need_amb && amb.y[k] > 0.0)) && new_keep.binary_search(&k).is_err() {
                        new_keep.push(k);
                    }
                }
                new_keep.sort_unstable();
                subset_expand = Some((keep.clone(), new_keep));
            }
        }
        if let Some((old_keep, new_keep)) = subset_expand {
            if new_keep.len() < full_ns {
                let old_to_new: Vec<usize> = old_keep.iter().map(|k| new_keep.binary_search(k).unwrap()).collect();
                let sub_mech = mech.subset(&new_keep);
                self.s.remap_subset(sub_mech, &old_to_new);
                self.smap = SpeciesMap::Subset { keep: new_keep };
            } else {
                self.s.remap_subset(mech.clone(), &old_keep);
                self.smap = SpeciesMap::Full;
            }
        }
        match &self.smap {
            SpeciesMap::Full => (inflow.clone(), amb.clone()),
            SpeciesMap::Subset { keep } => {
                let y_in: Vec<f64> = keep.iter().map(|&k| inflow.y[k]).collect();
                let y_amb: Vec<f64> = keep.iter().map(|&k| amb.y[k]).collect();
                let inf_s = Inflow::new(&self.s.mech, inflow.p0, inflow.t0, &y_in);
                let amb_s = Ambient { y: y_amb, ..amb.clone() };
                (inf_s, amb_s)
            }
            SpeciesMap::TwoStream { .. } => unreachable!(),
        }
    }

    /// Header of the development dump ([`dump`]): sizes, settings, scheme constants and the thermodynamics.
    fn dump_header(&self, mech: &Mech) -> serde_json::Value {
        use serde_json::{Map, Value, json};
        let s = &self.s;
        let g = &s.g;
        let mut m = Map::new();
        let mut put = |k: &str, v: Value| {
            m.insert(k.into(), v);
        };
        put("format", json!(dump::FORMAT));
        put("comp", json!(self.comp));
        put("ns", json!(s.ns));
        put("nv", json!(s.nv));
        put("nq", json!(s.ns + 5));
        put("nc", json!(g.nc));
        put("nf", json!(g.f_own.len()));
        put("nb", json!(g.b_own.len()));
        put("wedge", json!(g.wedge));
        put("dtheta", json!(g.dtheta));
        put("rev", json!(self.rev));
        put("ni", json!(g.ni));
        put("nj", json!(g.nj));
        put("ni_ext", json!(g.ni_ext));
        put("nj_ext", json!(g.nj_ext));
        put("cfl", json!(s.cfl));
        put("l_ref", json!(s.l_ref));
        put("x_throat", json!(self.x_t));
        put("a_throat", json!(self.at));
        put("a_exit", json!(self.ae));
        put(
            "cap_policy",
            json!(
                "per study step (steps.jsonl): v_cap = max(1.5 sqrt(2 (h0 - h(300 K))), 3000) of the inflow mixture, t_cap = clamp(2.5 T0, 6000, T_MAX)"
            ),
        );
        put("constants", solver::scheme_constants());
        put("double_flux", json!(s.double_flux));
        put("chem", json!(self.chem_name));
        put("precision", json!(dump::prec_name(s)));
        put("thermo", dump::thermo_json(mech));
        put("bits", dump::bits_json());
        put("b_kind_codes", json!({"0": "Inlet", "1": "Wall", "2": "Outlet", "3": "Wedge", "4": "Base", "5": "Far"}));
        put(
            "u_layout",
            json!(
                "per cell nv values: rho Y_k (ns), rho u, rho v, rho w, rho E; E = e(T, Y) + |u|^2/2 with the heats of formation; nozzle frame (x = flow axis)"
            ),
        );
        let mut f = Map::new();
        for (k, v) in [
            ("vol.f64", "[nc]"),
            ("cen.f64", "[nc][3]"),
            ("h.f64", "[nc]"),
            ("lsq.f64", "[nc][6] (xx, xy, xz, yy, yz, zz of the inverse)"),
            ("f_own.u32", "[nf]"),
            ("f_nb.u32", "[nf]"),
            ("f_a.f64", "[nf][3] (owner -> neighbour)"),
            ("f_c.f64", "[nf][3]"),
            ("b_own.u32", "[nb]"),
            ("b_kind.u8", "[nb]"),
            ("b_a.f64", "[nb][3] (outward)"),
            ("b_c.f64", "[nb][3]"),
            ("cf_ptr.u32", "[nc+1]"),
            ("cf.u32", "[cf_ptr[nc]]"),
            ("station_exit.u32", "interior faces of the exit station (external region only)"),
            ("u0.f64", "[nc][nv] at the start of the first study step"),
            ("t0.f64", "[nc] temperature (Newton guess) at that time"),
            ("u_final.f64", "[nc][nv] at the end"),
            ("t_final.f64", "[nc]"),
        ] {
            f.insert(k.into(), json!(v));
        }
        put("files", Value::Object(f));
        Value::Object(m)
    }

    /// Nozzle-frame vector in the body frame.
    fn to_body(&self, v: V3) -> V3 {
        add(add(scale(self.axes[0], v[0]), scale(self.axes[1], v[1])), scale(self.axes[2], v[2]))
    }

    /// Advances the flow over a study step with the chamber and back-pressure states of the network, then sets
    /// the network flows of the step (chamber outflow, exit inflow into the back-pressure node).
    pub fn advance(&mut self, rt: &mut super::net::Runtime, dt: f64) -> Result<(), String> {
        let mut msgs: Vec<String> = vec![];
        let r = self.advance_logged(rt, dt, &mut |s| msgs.push(s));
        let t = rt.t;
        for m in msgs {
            if self.msgs.len() < 200 {
                self.msgs.push(format!("{m} (study step at t = {} s)", crate::model::fmt_num(t)));
            }
        }
        r
    }

    /// Log lines collected during the run (emitted with the run summary).
    pub fn take_msgs(&mut self) -> Vec<String> {
        std::mem::take(&mut self.msgs)
    }

    fn advance_logged(
        &mut self,
        rt: &mut super::net::Runtime,
        dt: f64,
        log: &mut dyn FnMut(String),
    ) -> Result<(), String> {
        let t0 = std::time::Instant::now();
        let mech = rt.mech.clone();
        let vc = &rt.vols[self.vol_in];
        let inflow = Inflow::new(&mech, vc.p, vc.t, &vc.y);
        let vb = &rt.vols[self.vol_out];
        // normal shock at the mean exit state (Anderson 2003, eq. 3.57): p₂ = p (1 + 2γ/(γ+1)(M² − 1))
        // of the mass-flux-weighted exit state (a recirculation bubble at the exit carries no weight)
        let push = {
            let s = &self.s;
            let g = &s.g;
            let (mut w, mut m, mut pe, mut gam) = (0.0, 0.0, 0.0, 0.0);
            for (b, k) in g.b_kind.iter().enumerate() {
                if *k != Bc::Outlet {
                    continue;
                }
                let c = g.b_own[b] as usize;
                let md = s.rho[c] * dot(s.vel[c], g.b_a[b]);
                if md > 0.0 {
                    w += md;
                    m += md * norm(s.vel[c]) / s.c[c];
                    pe += md * s.p[c];
                    gam += md * s.c[c] * s.c[c] * s.rho[c] / s.p[c];
                }
            }
            if w > 0.0 {
                let (m, pe, gam) = (m / w, pe / w, gam / w);
                let p2 = if m > 1.0 { pe * (1.0 + 2.0 * gam / (gam + 1.0) * (m * m - 1.0)) } else { 0.0 };
                vb.p > p2
            } else {
                true
            }
        };
        let amb =
            Ambient { p: vb.p, t: vb.t, y: vb.y.clone(), asym: self.asym, dir: [0.0, 1.0, 0.0], push, vel: self.v_amb };
        self.h_sens = inflow.h0 - inflow.mix.h(298.15);
        for n in self.notes.drain(..) {
            log(format!("{}: {n}", self.comp));
        }
        self.prepare_chem(&mech, &inflow, log);
        // caps of near-vacuum cells: 1.5 × the escape speed of the chamber gas expanded to 300 K, and the
        // temperature a shock into the cold initial gas can reach
        let ve = (2.0 * (inflow.h0 - inflow.mix.h(300.0))).max(0.0).sqrt();
        self.s.v_cap = (1.5 * ve).max(3000.0);
        self.s.t_cap = (2.5 * inflow.t0).clamp(6000.0, solver::T_MAX);
        if self.dump.is_some() {
            let header =
                if self.dump.as_ref().is_some_and(|d| !d.started()) { Some(self.dump_header(&mech)) } else { None };
            if let Some(d) = self.dump.as_mut() {
                if let Some(h) = header {
                    d.start(&self.comp, self.dump_case, &self.s, h);
                }
                d.step(rt.t, dt, &inflow, &amb, self.s.v_cap, self.s.t_cap);
            }
        }
        let mut acc = Acc::default();
        let mut lines: Vec<String> = vec![];
        let t_rt = rt.t;
        let (inflow_s, amb_s) = self.ensure_species_map(&mech, &inflow, &amb);
        let pool = self.pool.clone();
        let res = match &pool {
            Some(p) => p.install(|| self.substeps(&mech, &inflow_s, &amb_s, dt, t_rt, &mut acc, &mut lines)),
            None => self.substeps(&mech, &inflow_s, &amb_s, dt, t_rt, &mut acc, &mut lines),
        };
        for l in lines {
            log(l);
        }
        res?;
        if let Some(d) = self.dump.as_mut() {
            d.add(&acc);
        }
        self.steps += acc.steps;
        let w = self.rev;
        let m_in = acc.m_in * w / dt;
        // what leaves the domain: through the exit plane, or the far field of the external region (net)
        let m_far = acc.m_far * w / dt;
        self.m_in_tot += acc.m_in * w;
        self.m_out_tot += acc.m_far * w;
        // network flows of the step: the chamber loses the inflow at its own state (a signed mass flow, so exactly the
        // step-mean inflow leaves whatever the chamber density does over the step); the outflow enters the
        // back-pressure node with its total enthalpy and composition
        rt.flows[self.flow_in].mdot_set = Some(-m_in);
        if let super::net::FlowKind::Injector { flow, y, h, .. } = &mut rt.flows[self.flow_out].kind {
            *flow = crate::model::FnSpec::Const { v: m_far.max(0.0) };
            if acc.m_far > 0.0 {
                *h = acc.h_far / acc.m_far;
                if let Some(y_full) = self.expand_y_flux(&acc.y_far, mech.n()) {
                    *y = y_full;
                }
            }
        }
        self.last = acc;
        self.last_dt = dt;
        self.wall_time += t0.elapsed().as_secs_f64();
        Ok(())
    }

    /// Explicit flow sub-steps (with conservative power-of-2 LTS and chemistry) over a study step of length `dt`;
    /// log lines are collected in `log`. Runs inside the solver's thread pool.
    fn substeps(
        &mut self,
        mech: &Mech,
        inflow: &Inflow,
        amb: &Ambient,
        dt: f64,
        t_rt: f64,
        acc: &mut Acc,
        log: &mut Vec<String>,
    ) -> Result<(), String> {
        let mut tt = 0.0;
        let mut guard = 0usize;
        let l_cap = match &self.chem {
            ChemFv::Kin { .. } => 2,
            _ => 5,
        };
        while tt < dt * (1.0 - 1e-9) {
            guard += 1;
            if guard > 2_000_000 {
                return Err(format!("{}: too many flow sub-steps", self.comp));
            }
            let before = acc.retries;
            let t_abs = t_rt + tt;
            let (h, eq_bad, eq_frozen) = match &self.chem {
                ChemFv::Equil { tab: Some(tab), .. } => self.s.step_lts(dt - tt, l_cap, inflow, amb, acc, Some(tab)),
                _ => self.s.step_lts(dt - tt, l_cap, inflow, amb, acc, None),
            }
            .map_err(|e| format!("{}: t = {} s: {e}", self.comp, crate::model::fmt_num(t_abs)))?;
            if acc.retries > before && acc.retries <= 3 {
                log.push(format!(
                    "{}: a flow sub-step at t = {} s was repeated at first order (non-physical state)",
                    self.comp,
                    crate::model::fmt_num(t_abs)
                ));
            }
            tt += h;
            let mut run_kin = false;
            match &mut self.chem {
                ChemFv::Equil { tab: Some(_), frozen, .. } => {
                    *frozen = eq_frozen;
                    if eq_bad > 0 {
                        log.push(format!(
                            "warning: {}: equilibrium gave {eq_bad} non-physical cell state(s)",
                            self.comp
                        ));
                    }
                }
                ChemFv::Kin { .. } => run_kin = true,
                _ => {}
            }
            if run_kin {
                self.chemistry(mech, h, &mut |l| log.push(l));
            }
        }
        Ok(())
    }

    /// Builds the equilibrium table when needed (first hot chamber gas, or a new element composition).
    fn prepare_chem(&mut self, mech: &Mech, inflow: &Inflow, log: &mut dyn FnMut(String)) {
        let comp = self.comp.clone();
        if let ChemFv::Equil { tab, builds, .. } = &mut self.chem {
            let need = match tab {
                None => inflow.t0 > 1000.0,
                Some(t) => inflow.t0 > 1000.0 && !t.matches(&inflow.y),
            };
            if need && *builds < 20 {
                let t0 = std::time::Instant::now();
                let built = match &self.pool {
                    Some(p) => p.install(|| eqtab::EqTable::build(mech, &inflow.y)),
                    None => {
                        let budget = crate::run::thread_budget();
                        if budget < rayon::current_num_threads() {
                            match rayon::ThreadPoolBuilder::new().num_threads(budget).build() {
                                Ok(p) => p.install(|| eqtab::EqTable::build(mech, &inflow.y)),
                                Err(_) => eqtab::EqTable::build(mech, &inflow.y),
                            }
                        } else {
                            eqtab::EqTable::build(mech, &inflow.y)
                        }
                    }
                };
                if let Some(t) = built {
                    *builds += 1;
                    log(format!(
                        "{comp}: shifting-equilibrium table for the elements {} of the chamber gas: {} states (T 200–6000 K, partial density 1e-5–1e3 kg/m³), built in {:.2} s",
                        t.elems.join(", "),
                        t.size(),
                        t0.elapsed().as_secs_f64()
                    ));
                    *tab = Some(t);
                    self.s.reset_eq_cache();
                }
                if *builds == 20 {
                    log(format!(
                        "warning: {comp}: the chamber's element composition keeps changing: the equilibrium table is no longer rebuilt"
                    ));
                }
            }
        }
        if let ChemFv::Kin { k, checked, .. } = &mut self.chem
            && !*checked
            && inflow.t0 > 1500.0
        {
            *checked = true;
            if let Some(l) = kinetics_check(mech, k, &inflow.y, inflow.t0) {
                log(format!("{comp}: {l}"));
            }
        }
    }

    /// Chemistry after a flow sub-step of length h.
    fn chemistry(&mut self, mech: &Mech, h: f64, log: &mut dyn FnMut(String)) {
        let s = &mut self.s;
        let ns = s.ns;
        match &mut self.chem {
            ChemFv::Frozen => {}
            ChemFv::Equil { tab: Some(tab), frozen, .. } => {
                let (bad, n_frozen) = s.equilibrate(tab);
                *frozen = n_frozen;
                if bad > 0 {
                    log(format!("warning: {}: equilibrium gave {bad} non-physical cell state(s)", self.comp));
                }
            }
            ChemFv::Equil { tab: None, .. } => {}
            ChemFv::Kin { k, h: hc, every, count, dt_acc, failed, .. } => {
                *count += 1;
                *dt_acc += h;
                if *count < *every {
                    return;
                }
                let dtc = *dt_acc;
                *count = 0;
                *dt_acc = 0.0;
                let mut y = s.y.clone();
                let nfail = std::sync::atomic::AtomicUsize::new(0);
                let (rho, t) = (&s.rho, &s.t);
                let k = &*k;
                y.par_chunks_mut(ns).zip(hc.par_iter_mut()).enumerate().for_each_init(
                    || kinetics::Scratch::new(ns),
                    |sc, (c, (yc, hh))| {
                        if t[c] < 600.0 {
                            return;
                        }
                        let save = yc.to_vec();
                        if k.react(mech, rho[c], t[c], yc, dtc, hh, sc).is_err() {
                            yc.copy_from_slice(&save);
                            *hh = 0.0;
                            nfail.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                    },
                );
                let nf = nfail.into_inner();
                if nf > 0 && *failed < 5 {
                    *failed += 1;
                    log(format!(
                        "warning: {}: the kinetics did not converge in {nf} cell(s); their composition was left unchanged",
                        self.comp
                    ));
                }
                let bad = s.set_composition(&y);
                if bad > 0 {
                    log(format!("warning: {}: the kinetics gave {bad} non-physical cell state(s)", self.comp));
                }
            }
        }
    }

    /// Area-weighted mean of f over the faces of station i (interior faces, or the exit-plane boundary).
    fn station_mean(&self, i: usize, f: impl Fn(usize) -> f64) -> f64 {
        let g = &self.s.g;
        let (mut s, mut w) = (0.0, 0.0);
        if g.station[i].is_empty() {
            for (b, k) in g.b_kind.iter().enumerate() {
                if *k == Bc::Outlet {
                    let a = norm(g.b_a[b]);
                    s += a * f(g.b_own[b] as usize);
                    w += a;
                }
            }
        } else {
            for &fi in &g.station[i] {
                let a = norm(g.f_a[fi as usize]);
                s += a * 0.5 * (f(g.f_own[fi as usize] as usize) + f(g.f_nb[fi as usize] as usize));
                w += a;
            }
        }
        if w > 0.0 { s / w } else { 0.0 }
    }

    /// Mass flow through station i [kg/s] (full revolution).
    fn station_mdot(&self, i: usize) -> f64 {
        let g = &self.s.g;
        let s = &self.s;
        let mut m = 0.0;
        for &fi in &g.station[i] {
            let (o, n) = (g.f_own[fi as usize] as usize, g.f_nb[fi as usize] as usize);
            let a = g.f_a[fi as usize];
            m += 0.5 * (s.rho[o] * dot(s.vel[o], a) + s.rho[n] * dot(s.vel[n], a));
        }
        m * self.rev
    }

    /// Faces of the exit plane: (upstream cell, area vector) of the exit boundary or, with an external region,
    /// of the interior faces at the exit station.
    fn exit_faces(&self) -> Vec<(usize, V3)> {
        let g = &self.s.g;
        if g.station[g.ni].is_empty() {
            g.b_kind
                .iter()
                .enumerate()
                .filter(|(_, k)| **k == Bc::Outlet)
                .map(|(b, _)| (g.b_own[b] as usize, g.b_a[b]))
                .collect()
        } else {
            g.station[g.ni].iter().map(|f| (g.f_own[*f as usize] as usize, g.f_a[*f as usize])).collect()
        }
    }

    /// Engine force and moment about the throat center (nozzle frame) of the last step.
    fn loads(&self, pb: f64) -> (V3, V3) {
        if self.last_dt <= 0.0 {
            // before the first step
            return ([0.0; 3], [0.0; 3]);
        }
        let dt = self.last_dt;
        let g = &self.s.g;
        // the gas on the hardware faces in the domain, the ambient pressure on the rest of the closed engine
        // surface: F = Σ_hw (F_mom − p_b A), M = Σ_hw x × (F_mom − p_b A)
        let mut f = sub(scale(self.last.force, 1.0 / dt), scale(self.hw_a, pb));
        let mut m = sub(scale(self.last.moment, 1.0 / dt), scale(self.hw_xa, pb));
        if g.wedge {
            f = [f[0] * self.rev, 0.0, 0.0];
            m = [0.0; 3];
        }
        // about the throat center
        let m_t = sub(m, cross([self.x_t, 0.0, 0.0], f));
        (f, m_t)
    }

    /// Outputs of the current state (after a study step).
    pub fn update(&mut self, rt: &super::net::Runtime) {
        let s = &self.s;
        let g = &s.g;
        let vc = &rt.vols[self.vol_in];
        let (pc, tc) = (vc.p, vc.t);
        let pb = rt.vols[self.vol_out].p;
        let dt = self.last_dt.max(1e-300);
        let w = self.rev;
        let mdot_in = self.last.m_in * w / dt;
        let mdot_e = self.last.m_out * w / dt;
        let mdot_t = self.station_mdot(self.i_t.clamp(1, g.ni - 1));
        let (f, m_t) = self.loads(pb);
        let thrust = -f[0];
        let aexit: f64 = self.exit_faces().iter().map(|(_, a)| a[0]).sum();
        let thrust_cv = self.last.exit[0] / dt * w - pb * aexit * w;
        // specific impulse per propellant flow (the inflow; equal to the exit flow at steady state, but an exit with
        // backflow from the ambient has a different net flow)
        let isp = if mdot_in > 1e-9 { thrust / (mdot_in * G0) } else { 0.0 };
        let cstar = if mdot_in > 1e-9 { pc * self.at / mdot_in } else { 0.0 };
        let cf = if pc > 0.0 { thrust / (pc * self.at) } else { 0.0 };
        let mach = |c: usize| norm(s.vel[c]) / s.c[c];
        let m_th = self.station_mean(self.i_t.clamp(1, g.ni - 1), mach);
        let m_e = self.station_mean(g.ni, mach);
        let p_e = self.station_mean(g.ni, |c| s.p[c]);
        let t_e = self.station_mean(g.ni, |c| s.t[c]);
        let u_e = self.station_mean(g.ni, |c| s.vel[c][0]);
        // normal shock: the strongest drop of the station-mean Mach number through 1 downstream of the throat
        let mut shock = (0.0, 0.0);
        let mut best: f64 = 1.0;
        let ms: Vec<f64> = (0..=g.ni).map(|i| if i == 0 { 0.0 } else { self.station_mean(i, mach) }).collect();
        let ps: Vec<f64> = (0..=g.ni).map(|i| if i == 0 { pc } else { self.station_mean(i, |c| s.p[c]) }).collect();
        for i in (self.i_t + 1).max(2)..g.ni {
            if ms[i - 1] >= 1.0 && ms[i] < 1.0 {
                let ratio = ps[(i + 1).min(g.ni)] / ps[i - 2].max(1e-9);
                if ratio > best.max(1.2) {
                    best = ratio;
                    let rr = g.rw[i] / self.wall.throat().1;
                    shock = (g.xs[i] - self.x_t, rr * rr);
                }
            }
        }
        let side = (f[1] * f[1] + f[2] * f[2]).sqrt();
        let side_m = (m_t[1] * m_t[1] + m_t[2] * m_t[2]).sqrt();
        let fb = self.to_body(f);
        let mb = add(self.to_body(m_t), cross(self.pos, fb));
        let mass = s.mass() * w;
        let mut o = vec![
            pc,
            pc * 1e-5,
            tc,
            mdot_t,
            mdot_e,
            thrust,
            isp,
            cstar,
            cf,
            m_th,
            m_e,
            p_e,
            t_e,
            u_e,
            pb,
            shock.0,
            shock.1,
            mdot_in,
            thrust_cv,
            mass,
            side,
            f[1],
            f[2],
            side_m,
            fb[0],
            fb[1],
            fb[2],
            mb[0],
            mb[1],
            mb[2],
        ];
        let mech = &rt.mech;
        for &k in &self.species {
            let wk = mech.species[k].w;
            o.push(self.station_mean(g.ni, |c| self.cell_y_full(c, k) * self.cell_mean_w(mech, c) / wk));
        }
        self.out = o;
    }

    /// Force and torque on the mount body (body frame, about its reference point) of the last step.
    pub fn mount_loads(&self) -> [f64; 6] {
        let n = NAMES.len();
        let i = NAMES.iter().position(|(n, _)| *n == "mount force x").unwrap_or(n);
        let mut v = [0.0; 6];
        for k in 0..6 {
            v[k] = self.out.get(i + k).copied().unwrap_or(0.0);
        }
        v
    }

    pub fn labels(&self, mech: &Mech, out: &mut Vec<(String, String, String)>) {
        for (n, u) in NAMES {
            out.push((self.comp.clone(), n.to_string(), u.to_string()));
        }
        for k in &self.species {
            out.push((self.comp.clone(), format!("exit X {}", mech.species[*k].name), "-".into()));
        }
    }

    pub fn outputs(&self, out: &mut Vec<f64>) {
        out.extend_from_slice(&self.out);
    }

    /// Stores the cell fields at a result frame (every `field_every`-th frame and always the first).
    pub fn record(&mut self, t: f64) {
        let k = self.frame_k;
        self.frame_k += 1;
        if k % self.field_every != 0 {
            return;
        }
        let s = &self.s;
        let nc = s.g.nc;
        let mut v: Vec<QField> = vec![];
        let col =
            |f: &dyn Fn(usize) -> f64| -> QField { QField::new(&(0..nc).map(|c| f(c) as f32).collect::<Vec<f32>>()) };
        v.push(col(&|c| s.p[c]));
        v.push(col(&|c| s.t[c]));
        v.push(col(&|c| s.rho[c]));
        v.push(col(&|c| s.vel[c][0]));
        v.push(col(&|c| s.vel[c][1]));
        v.push(col(&|c| s.vel[c][2]));
        v.push(col(&|c| norm(s.vel[c]) / s.c[c]));
        for &k in &self.species {
            v.push(col(&|c| self.cell_y_full(c, k)));
        }
        self.viz.frames.push(NozzleFrame { t, v });
    }

    /// Final metrics, profile curves and the comparison with the steady quasi-1D analysis.
    pub fn finish(
        &mut self,
        rt: &super::net::Runtime,
        metrics: &mut Vec<(String, String, f64, String)>,
        curves: &mut Vec<Curve>,
        log: &mut dyn FnMut(String),
    ) {
        let name = self.comp.clone();
        let mech = rt.mech.clone();
        for (i, (n, u)) in NAMES.iter().enumerate() {
            if matches!(
                *n,
                "thrust"
                    | "specific impulse"
                    | "characteristic velocity c*"
                    | "thrust coefficient"
                    | "chamber pressure"
                    | "exit Mach number"
                    | "side force"
                    | "side moment (throat)"
                    | "thrust (exit momentum)"
            ) {
                metrics.push((name.clone(), format!("{n} (final, transient)"), self.out[i], u.to_string()));
            }
        }
        if let Some(d) = self.dump.as_mut() {
            let extra =
                serde_json::json!({"t": rt.t, "wall_time": self.wall_time, "threads": self.threads, "rev": self.rev});
            d.finish(&self.s, extra);
        }
        // mass conservation over the run
        let mass = self.s.mass() * self.rev;
        let bal = mass - self.mass0 - (self.m_in_tot - self.m_out_tot);
        let rel = bal.abs() / self.m_in_tot.abs().max(1e-30);
        metrics.push((name.clone(), "mass balance error (relative to the inflow)".into(), rel, "-".into()));
        log(format!(
            "{name}: {} flow steps in {:.1} s ({} cells, {:.2} µs per cell and step); mass in {} kg, out {} kg, held {} kg, balance error {:.2e}",
            self.steps,
            self.wall_time,
            self.s.g.nc,
            self.wall_time * 1e6 / (self.steps.max(1) as f64 * self.s.g.nc as f64),
            crate::model::fmt_num(self.m_in_tot),
            crate::model::fmt_num(self.m_out_tot),
            crate::model::fmt_num(mass),
            rel
        ));
        if let Some((dm, de, sm, se, e_mod)) = self.s.fixed_audit() {
            log(format!(
                "{name}: scaled-integer state (OMP_NOZZLE_PREC=fixed): exact audit residuals mass {dm} × {sm:.3e} kg, energy {de} × {se:.3e} J; energy changed in the cells by caps, floors and double flux {} J",
                crate::model::fmt_num(e_mod * self.rev)
            ));
        }
        if self.s.n_df > 0 {
            // energy of the double-flux re-synchronization against the sensible energy that entered
            let ein = self.m_in_tot * self.h_sens;
            log(format!(
                "{name}: double flux at contacts between gases: {} cell updates, energy re-synchronization {} J ({:.2e} of the sensible energy inflow)",
                self.s.n_df,
                crate::model::fmt_num(self.s.e_sync * self.rev),
                (self.s.e_sync * self.rev / ein.abs().max(1e-30)).abs()
            ));
            metrics.push((
                name.clone(),
                "double-flux energy re-synchronization (relative to the inflow)".into(),
                (self.s.e_sync * self.rev / ein.abs().max(1e-30)).abs(),
                "-".into(),
            ));
        }
        if self.s.capped > 0 {
            log(format!(
                "{name}: {} cell update(s) of near-vacuum cells were held at the speed cap {} m/s or the temperature cap {} K",
                self.s.capped,
                crate::model::fmt_num(self.s.v_cap.round()),
                crate::model::fmt_num(self.s.t_cap.round())
            ));
        }
        if self.s.floored > 0 {
            log(format!(
                "{name}: {} cell update(s) reached the temperature floor of {} K (expansion of cold gas towards a low back pressure); their internal energy was raised to it",
                self.s.floored,
                solver::T_FLOOR
            ));
        }
        match &self.chem {
            ChemFv::Equil { frozen, .. } if *frozen > 0 => log(format!(
                "{name}: {frozen} cell(s) outside the equilibrium table's element composition stayed frozen in the last step"
            )),
            _ => {}
        }
        // final profiles along x
        let g = &self.s.g;
        let s = &self.s;
        let x0 = self.wall.x0();
        let xs: Vec<f64> = (1..g.ni).map(|i| g.xs[i] - x0).collect();
        let curve = |comp: &str, nm: &str, unit: &str, x: &[f64], y: Vec<f64>, log_y: bool| Curve {
            comp: comp.into(),
            name: nm.into(),
            x_name: "x from nozzle inlet".into(),
            x_unit: "m".into(),
            unit: unit.into(),
            x: x.to_vec(),
            y,
            log_x: false,
            log_y,
            domain: CurveDomain::Nozzle,
        };
        let mach = |c: usize| norm(s.vel[c]) / s.c[c];
        let comp_fv = format!("{name} ({})", if g.wedge { "2D axisymmetric" } else { "3D" });
        curves.push(curve(
            &comp_fv,
            "Mach number",
            "-",
            &xs,
            (1..g.ni).map(|i| self.station_mean(i, mach)).collect(),
            false,
        ));
        curves.push(curve(
            &comp_fv,
            "pressure",
            "Pa",
            &xs,
            (1..g.ni).map(|i| self.station_mean(i, |c| s.p[c])).collect(),
            true,
        ));
        curves.push(curve(
            &comp_fv,
            "temperature",
            "K",
            &xs,
            (1..g.ni).map(|i| self.station_mean(i, |c| s.t[c])).collect(),
            false,
        ));
        // along the axis through the external region too (the plume), along the wall of the nozzle
        let xa: Vec<f64> = (0..g.ni_tot()).map(|i| 0.5 * (g.xs[i] + g.xs[i + 1]) - x0).collect();
        let axis: Vec<usize> = (0..g.ni_tot()).map(|i| g.cell(i, 0, 0)).collect();
        let wallc: Vec<usize> = (0..g.ni).map(|i| g.cell(i, g.nj - 1, 0)).collect();
        curves.push(curve(&comp_fv, "axis Mach number", "-", &xa, axis.iter().map(|c| mach(*c)).collect(), false));
        curves.push(curve(&comp_fv, "axis pressure", "Pa", &xa, axis.iter().map(|c| s.p[*c]).collect(), true));
        curves.push(curve(&comp_fv, "wall pressure", "Pa", &xa[..g.ni], wallc.iter().map(|c| s.p[*c]).collect(), true));
        // steady quasi-1D reference at the final chamber state
        if !self.steady {
            return;
        }
        let vc = &rt.vols[self.vol_in];
        let ch = Chamber { p0: vc.p, t0: vc.t, y0: vc.y.clone() };
        let pb = rt.vols[self.vol_out].p;
        if ch.p0 <= 2.0 * pb.max(1.0) {
            log(format!(
                "{name}: steady quasi-1D comparison skipped: the chamber pressure is too low for a choked nozzle"
            ));
            return;
        }
        let equil = !matches!(self.chem, ChemFv::Frozen);
        let eq = if equil { nozzle::Eq::new(&mech).ok() } else { None };
        let r = match (&eq, equil) {
            (Some(e), true) => nozzle::solve(&mech, Some(e), &ch, &self.wall, true, pb, &self.opts),
            _ => nozzle::solve(&mech, None, &ch, &self.wall, false, pb, &self.opts),
        };
        let q = match r {
            Ok(q) => q,
            Err(e) => {
                log(format!("warning: {name}: steady quasi-1D comparison failed: {e}"));
                return;
            }
        };
        let _ = self.kinetic;
        let lbl = format!("{name} (quasi-1D steady, {})", q.model.label());
        curves.push(curve(
            &lbl,
            "Mach number",
            "-",
            &q.x.iter().map(|v| v - x0).collect::<Vec<_>>(),
            q.mach.clone(),
            false,
        ));
        curves.push(curve(
            &lbl,
            "pressure",
            "Pa",
            &q.x.iter().map(|v| v - x0).collect::<Vec<_>>(),
            q.st.iter().map(|v| v.p).collect(),
            true,
        ));
        let (f, _) = self.loads(pb);
        let cf_fv = -f[0] / (ch.p0 * self.at);
        let i_cf = NAMES.iter().position(|(n, _)| *n == "thrust coefficient").unwrap();
        let _ = i_cf;
        // ideal divergence factor from the wall angle at the exit (Sutton & Biblarz 2017, eq. 3-34)
        let n = self.wall.x.len();
        let te = ((self.wall.r[n - 1] - self.wall.r[n - 2]) / (self.wall.x[n - 1] - self.wall.x[n - 2])).atan();
        let lam = 0.5 * (1.0 + te.cos());
        // momentum-flux efficiency at the exit plane: axial momentum over the momentum magnitude
        let (mut ax, mut mag) = (0.0, 0.0);
        let exits = self.exit_faces();
        for (c, a) in &exits {
            let md = s.rho[*c] * dot(s.vel[*c], *a);
            ax += md * s.vel[*c][0];
            mag += md * norm(s.vel[*c]);
        }
        let backflow = exits.iter().any(|(c, a)| dot(s.vel[*c], *a) < 0.0);
        let eta_m = if mag > 0.0 && !backflow { ax / mag } else { f64::NAN };
        for (nm, v, u) in [
            ("quasi-1D steady: thrust (back pressure)", q.at_pb.thrust, "N"),
            ("quasi-1D steady: thrust coefficient (back pressure)", q.at_pb.cf, "-"),
            ("quasi-1D steady: specific impulse (back pressure)", q.at_pb.isp, "s"),
            ("quasi-1D steady: exit Mach number (shock-free)", q.mach_exit_sup, "-"),
            ("quasi-1D steady: mass flow", q.mdot, "kg/s"),
            ("thrust coefficient ratio (multi-D / quasi-1D)", cf_fv / q.at_pb.cf, "-"),
            ("exit wall angle", te.to_degrees(), "deg"),
            ("divergence factor ½(1 + cos θ_exit)", lam, "-"),
            ("exit momentum efficiency Σṁu_x / Σṁ|u|", eta_m, "-"),
        ] {
            if v.is_finite() {
                metrics.push((name.clone(), nm.into(), v, u.into()));
            }
        }
        log(format!(
            "{name}: C_F = {} against {} of the steady quasi-1D {} flow at the same chamber state (ratio {}); exit momentum efficiency {} (NaN with backflow at the exit), divergence factor of the exit wall angle {}",
            crate::model::fmt_num(cf_fv),
            crate::model::fmt_num(q.at_pb.cf),
            q.model.label(),
            crate::model::fmt_num(cf_fv / q.at_pb.cf),
            crate::model::fmt_num(eta_m),
            crate::model::fmt_num(lam)
        ));
        let _ = mech;
    }
}

/// Field names of the frames.
fn field_meta(mech: &Mech, species: &[usize]) -> Vec<crate::cfd::viz::ExtraMeta> {
    let m = |n: &str, u: &str, g: &str, signed: bool| crate::cfd::viz::ExtraMeta {
        name: n.into(),
        unit: u.into(),
        group: g.into(),
        signed,
    };
    let mut v = vec![
        m("pressure", "Pa", "Flow", false),
        m("temperature", "K", "Flow", false),
        m("density", "kg/m³", "Flow", false),
        m("axial velocity", "m/s", "Flow", true),
        m("velocity y (reference direction)", "m/s", "Flow", true),
        m("velocity z (normal direction)", "m/s", "Flow", true),
        m("Mach number (frozen)", "-", "Flow", false),
    ];
    for k in species {
        v.push(m(&format!("Y_{}", mech.species[*k].name), "-", "Species", false));
    }
    v
}

/// Initial flow from a steady quasi-1D solution: the state at the cell's axial position, the velocity along
/// the local streamline direction (r/R) dR/dx. When `y_override` is `Some(y)`, uses that reduced composition.
fn init_from_y(s: &mut Solver, wall: &Contour, st: &nozzle::Steady, y_override: Option<&[f64]>) {
    let nc = s.g.slab_off[s.g.ni];
    for c in 0..nc {
        let x = s.g.cen[c];
        let j = st.x.partition_point(|v| *v < x[0]).clamp(1, st.x.len() - 1);
        let (a, b) = (&st.st[j - 1], &st.st[j]);
        let w = ((x[0] - st.x[j - 1]) / (st.x[j] - st.x[j - 1]).max(1e-300)).clamp(0.0, 1.0);
        let lerp = |p: f64, q: f64| p + w * (q - p);
        let (p, t, u) = (lerp(a.p, b.p), lerp(a.t, b.t), lerp(a.u, b.u));
        let r = (x[1] * x[1] + x[2] * x[2]).sqrt();
        let rw = wall.r_at(x[0]);
        let dx = 1e-4 * wall.len();
        let slope = (wall.r_at(x[0] + dx) - wall.r_at(x[0] - dx)) / (2.0 * dx) * (r / rw.max(1e-12));
        let phi = slope.atan();
        let (ux, ur) = (u * phi.cos(), u * phi.sin());
        let v = if r > 1e-12 { [ux, ur * x[1] / r, ur * x[2] / r] } else { [ux, 0.0, 0.0] };
        s.set_cell(c, p, t, v, y_override.unwrap_or(&a.y));
    }
    let _ = s.prim();
}

/// Native kinetics against Cantera's constant-volume reactor from the chamber composition quenched to 70 % of
/// its temperature (1 kg/m³, 20 µs): a log line, or None without Cantera.
fn kinetics_check(mech: &Mech, k: &kinetics::Kinetics, y: &[f64], t0: f64) -> Option<String> {
    if !super::cantera::available() {
        return None;
    }
    let path = super::thermo::resolve(&mech.file).map(|p| p.display().to_string()).unwrap_or(mech.file.clone());
    let mut gas = super::cantera::Gas::new(&path, &mech.phase).ok()?;
    let names = gas.species_names();
    let map: Vec<usize> = mech.names().iter().map(|n| names.iter().position(|x| x == n)).collect::<Option<Vec<_>>>()?;
    let (t, rho, dt) = (0.7 * t0, 1.0, 2e-5);
    let mut yc = vec![0.0; names.len()];
    for (i, m) in map.iter().enumerate() {
        yc[*m] = y[i];
    }
    let t_ct = gas.react_uv(t, rho, &mut yc, dt, 1e-9, 1e-15).ok()?;
    let mut yn = y.to_vec();
    let mut h = 0.0;
    let mut sc = kinetics::Scratch::new(mech.n());
    k.react(mech, rho, t, &mut yn, dt, &mut h, &mut sc).ok()?;
    // native temperature from the conserved internal energy
    let e = mech.mix(y).e(t);
    let t_nat = mech.mix(&yn).t_from_e(e, t);
    let dy = map.iter().enumerate().map(|(i, m)| (yn[i] - yc[*m]).abs()).fold(0.0f64, f64::max);
    Some(format!(
        "native kinetics against Cantera (constant-volume reactor from the chamber gas at {} K, 1 kg/m³, 20 µs): T {} K (Cantera {} K, start {} K), largest mass-fraction difference {:.1e}",
        crate::model::fmt_num(t.round()),
        crate::model::fmt_num((t_nat * 10.0).round() / 10.0),
        crate::model::fmt_num((t_ct * 10.0).round() / 10.0),
        crate::model::fmt_num(t.round()),
        dy
    ))
}
