//! Glue between the model map and the FluidX3D helper: building the lattice of every CFD Fluid Domain
//! from its wired objects, the staggered co-simulation with Chrono (bodies, rotor shafts, mount bodies)
//! and the thermal network (heat ports of immersed bodies), probes, rotor noise, field frames and checks.
//!
//! Units: the helper works in lattice units. A domain of cell size Δx whose reference speed U_ref maps to
//! the lattice velocity u_lat has the LBM time step Δt = u_lat·Δx/U_ref; then
//! ν_lat = ν·Δt/Δx², forces F = F_lat·ρ·Δx⁴/Δt², torques M = M_lat·ρ·Δx⁵/Δt², pressures
//! p = ρ·(Δx/Δt)²·(ρ_lat − 1)/3, temperatures T = T0 + (T_lat − 1)·T_scale. A 2D lattice is one cell
//! deep: its loads are per unit depth times the z size of the box (the span of the 2D model).

use super::acoustic;
use super::defs::{detailed, fluid_props, is_cfd, BCS, COUPLINGS, DIMS, FSI_MODES, HEAT_MODES, ROTOR_MODELS, SHAPES, SLICES};
use super::fsi::{self, mass_props, Anchor, Flex, FlexKind, Markers};
use super::geom::{self, add, cross, dot, norm, qaxis, qconj, qmul, qrot, scale, sub, unit, Tri, V3};
use super::helper::{self, Helper, Reply};
use super::viz::{CfdViz, DomainViz, FieldFrame, ObjKind, ObjViz, ProbeViz, QField, SurfFrame, SurfViz, VolFrame};
use crate::assemble::{euler_quat, Ctx, NodeSet, Probe, P};
use crate::chrono::{FrameRef, Sim};
use crate::model::{FnSpec, Project, StudyKind};
use crate::validate::Issue;
use std::cell::Cell;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::Arc;
use std::time::Duration;

const T_INIT: Duration = Duration::from_secs(900);
const T_CMD: Duration = Duration::from_secs(120);
const T_STEP: Duration = Duration::from_secs(4 * 3600);

thread_local! {
    static NO_HELPER: Cell<bool> = const { Cell::new(false) };
}

/// Runs `f` (an assembly for the 3D preview) without starting CFD helpers: CFD components are skipped.
pub fn without_helper<R>(f: impl FnOnce() -> R) -> R {
    NO_HELPER.with(|c| c.set(true));
    let r = f();
    NO_HELPER.with(|c| c.set(false));
    r
}

#[derive(Clone, Copy, PartialEq)]
enum Src {
    Fixed,
    Body(i32),
}

#[derive(Clone, Copy, PartialEq)]
enum HeatMode {
    None,
    Corr,
    Resolved,
}

#[derive(Clone, Copy, PartialEq)]
enum Corr {
    Sphere,
    Cylinder,
    Plate,
}

/// Actuator-disk model of a rotor: annuli with their blade sections, loads from blade element theory.
struct Actuator {
    /// radius, width, chord and blade angle of every annulus
    r: Vec<f64>,
    dr: Vec<f64>,
    chord: Vec<f64>,
    beta: Vec<f64>,
    /// ring samples per annulus and the index of the first ring sample of the last placement
    n_az: usize,
    s0: usize,
    /// loads of every annulus from the last samples: thrust [N] (along the thrust axis) and tangential force on the
    /// blades [N] (along the direction of rotation; negative: it resists the rotation)
    thrust: Vec<f64>,
    ftan: Vec<f64>,
    /// mean axial inflow through the disk [m/s]
    v_in: f64,
}

/// Section lift and drag coefficients of a NACA 00xx blade at angle of attack `a` [rad]: thin-airfoil slope
/// (0.9·2π), stall at 12°, flat plate beyond.
fn polar(a: f64) -> (f64, f64) {
    let a = (a + PI).rem_euclid(2.0 * PI) - PI;
    let a_s = 12f64.to_radians();
    let w = ((a.abs() - a_s) / 0.15).clamp(0.0, 1.0);
    let cl_lin = 0.9 * 2.0 * PI * a.clamp(-a_s, a_s);
    let cd_lin = 0.018 + 0.9 * a * a;
    let cl_fp = 2.0 * a.sin() * a.cos();
    let cd_fp = 0.018 + 2.0 * a.sin().powi(2);
    ((1.0 - w) * cl_lin + w * cl_fp, (1.0 - w) * cd_lin + w * cd_fp)
}

struct Rotor {
    act: Option<Actuator>,
    blades: usize,
    radius: f64,
    sense: f64,
    shaft: Option<(i32, i32)>,
    rpm: FnSpec,
    angle: f64,
    omega: f64,
    mic_dist: f64,
    mic_theta: f64,
    harmonics: usize,
    c0: f64,
    thrust: f64,
    torque: f64,
    side: f64,
    noise: Vec<f64>,
    p_sig: f64,
}

/// Immersed boundary markers of an object (detailed coupling); the helper's marker set has the object's id.
struct IbmObj {
    m: Markers,
    /// helper mode bits: 1 log-law wall model, 2 two-sided surface
    mode: u32,
    /// fluid volume enclosed by a closed marker surface (per unit fluid density): volume, centroid and inertia tensor
    /// about the centroid in the object frame (FE parts: reference frame about the reference centroid) — its inertia
    /// is added back to the marker forces, which also accelerate the enclosed fluid with the body
    vol: Option<(f64, V3, [[f64; 3]; 3])>,
    /// velocity and angular velocity of the reference point at the previous exchange (accelerations)
    prev: Option<(V3, V3)>,
    /// surface pressure at every marker [Pa] (from the probes; shells: + side minus − side)
    press_m: Vec<f64>,
    /// mean force of the fluid on every marker over the last exchange [N] (absolute frame, at the middle of the step)
    force: Vec<V3>,
    /// surface pressure of the FE nodes [Pa] (NaN: no marker), FE parts only
    press: Vec<f64>,
    p_range: (f64, f64),
    /// index into the surface output of the domain's viz (FE parts)
    viz: Option<usize>,
}

/// Rotation of `v` by the rotation vector `a` (Rodrigues).
fn rotv(a: V3, v: V3) -> V3 {
    let th = norm(a);
    if th < 1e-12 {
        return add(v, cross(a, v));
    }
    let k = scale(a, 1.0 / th);
    let (s, c) = th.sin_cos();
    add(add(scale(v, c), scale(cross(k, v), s)), scale(k, dot(k, v) * (1.0 - c)))
}

/// Fluid enclosed by a 2D outline extruded over `span` (per unit density): volume, centroid and the inertia tensor
/// about the centroid (only the z component matters in 2D).
fn poly_props(poly: &[[f64; 2]], span: f64) -> Option<(f64, V3, [[f64; 3]; 3])> {
    let n = poly.len();
    let (mut a, mut sx, mut sy, mut ixx, mut iyy) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for i in 0..n {
        let (p, q) = (poly[i], poly[(i + 1) % n]);
        let cr = p[0] * q[1] - q[0] * p[1];
        a += 0.5 * cr;
        sx += (p[0] + q[0]) * cr / 6.0;
        sy += (p[1] + q[1]) * cr / 6.0;
        ixx += (p[1] * p[1] + p[1] * q[1] + q[1] * q[1]) * cr / 12.0;
        iyy += (p[0] * p[0] + p[0] * q[0] + q[0] * q[0]) * cr / 12.0;
    }
    if a.abs() < 1e-300 {
        return None;
    }
    // a clockwise outline gives every integral the opposite sign
    let c = [sx / a, sy / a, 0.0];
    let a = a.abs();
    let izz = (ixx + iyy).abs() - a * (c[0] * c[0] + c[1] * c[1]);
    let mut j = [[0.0; 3]; 3];
    j[2][2] = izz * span;
    Some((a * span, c, j))
}

struct Obj {
    comp: String,
    id: u8,
    src: Src,
    /// FE part coupled to the body (its nodes, best-fit motion and nodal loads)
    flex: Option<Flex>,
    /// immersed boundary markers (detailed coupling, immersed-boundary rotors)
    ibm: Option<IbmObj>,
    /// load relaxation and whether the loads act on the structure
    relax: f64,
    apply: bool,
    /// loads applied in the last exchange (relaxed): force and torque about the reference point (rigid bodies)
    f_app: V3,
    tq_app: V3,
    /// gravity acting on the fluid around the object (zero: switched off here or in the domain)
    g: V3,
    /// displaced volume [m³] (2D: area × span) and its centroid (object-local) of a rigid body with buoyancy
    disp: Option<(f64, V3)>,
    /// buoyancy of the last exchange: force (world) and its application point (world)
    f_buoy: V3,
    p_buoy: V3,
    off: V3,
    q_off: [f64; 4],
    /// settable functions of the body loads: force x, y, z, torque x, y, z (body frame)
    loads: Option<[i32; 6]>,
    rotor: Option<Rotor>,
    /// reference area (3D) or length × span (2D) for C_d, C_l; heat transfer area; characteristic length
    a_ref: f64,
    area: f64,
    l_char: f64,
    corr: Corr,
    /// bounding radius about the reference point [m]
    reach: f64,
    heat: HeatMode,
    heat_ext: Option<usize>,
    t_wall_fn: FnSpec,
    /// approach-speed samples: first index into the domain's sample points, count
    samples: (usize, usize),
    /// direction of the local flow relative to the object (unit; estimated from the ring samples of the last step)
    flow_dir: V3,
    // state of the last step (world frame, SI)
    c: V3,
    q: [f64; 4],
    v: V3,
    w: V3,
    body_pos: V3,
    body_q: [f64; 4],
    f: V3,
    tq: V3,
    q_heat: f64,
    h: f64,
    u_app: f64,
    t_wall: f64,
    drag: f64,
    lift: f64,
    /// lift over the second half of the run (time, lift) and the sum of the far-field speed seen there (Strouhal number)
    lift_hist: Vec<(f64, f64)>,
    u_sum: f64,
}

impl Obj {
    /// Loads of a body (not a rotor) on Chrono: the relaxed flow forces plus the buoyancy at the present pose.
    fn apply_loads(&mut self, sim: &mut Sim, rho: f64) -> Result<(), String> {
        if let Some(fx) = &self.flex {
            let b = if norm(self.g) > 0.0 { fx.buoyancy(rho, self.g) } else { vec![[0.0; 3]; fx.nodes.len()] };
            self.f_buoy = fx.resultant(&b).0;
            if self.apply {
                let f: Vec<V3> = fx.f_nodes.iter().zip(&b).map(|(a, b)| add(*a, *b)).collect();
                sim.nodes_ext_force(&fx.nodes, &f)?;
                // moments of the section markers of beams about their axes (twist, rotational nodes)
                if fx.rot && self.ibm.is_some() && fx.kind == FlexKind::Line {
                    sim.nodes_ext_torque(&fx.nodes, &fx.t_nodes)?;
                }
            }
            return Ok(());
        }
        if let Some((v, c)) = self.disp {
            self.f_buoy = scale(self.g, -rho * v);
            self.p_buoy = add(self.c, qrot(self.q, c));
        }
        if let Some(fns) = self.loads {
            let f = add(self.f_app, self.f_buoy);
            let tq_flow = add(self.tq_app, cross(sub(self.c, self.body_pos), self.f_app));
            let tq_ref = add(tq_flow, cross(sub(self.p_buoy, self.body_pos), self.f_buoy));
            let (fl, tl) = (qrot(qconj(self.body_q), f), qrot(qconj(self.body_q), tq_ref));
            for k in 0..3 {
                sim.function_set_const(fns[k], fl[k]);
                sim.function_set_const(fns[3 + k], tl[k]);
            }
        }
        Ok(())
    }
}

struct ProbeComp {
    comp: String,
    /// position relative to the box center [m]
    rel: V3,
    idx: usize,
    tau: f64,
    p_mean: Option<f64>,
    /// ux, uy, uz, speed, p, p', T
    vals: [f64; 7],
    /// reference probe (index into the domain's probes) and the hydrostatic pressure difference ρ·g·(x − x_ref)
    reference: Option<usize>,
    dp_hydro: f64,
    /// pressure and temperature difference to the reference probe
    diff: [f64; 2],
}

struct Dom {
    comp: String,
    helper: Helper,
    dim3: bool,
    thermal: bool,
    n: [usize; 3],
    dx: f64,
    dt: f64,
    rho: f64,
    nu: f64,
    k: f64,
    cp: f64,
    beta: f64,
    t0: f64,
    t_span: f64,
    span: f64,
    center: V3,
    follow: Option<(i32, V3)>,
    lo: V3,
    v_frame: V3,
    u_inf: FnSpec,
    dir: V3,
    has_ff: bool,
    last_ff: V3,
    steps: u64,
    revox: i32,
    objs: Vec<Obj>,
    probes: Vec<ProbeComp>,
    /// sample points of the last step (world) and the samples read back: rho, ux, uy, uz (SI, world frame), T
    samples: Vec<V3>,
    sampled: Vec<[f64; 5]>,
    /// output plane: normal axis, plane axes (horizontal, vertical)
    plane: (usize, usize, usize),
    /// blocks of the volume output (None: the output plane only)
    vol: Option<[usize; 3]>,
    viz: DomainViz,
    umax: f64,
    mlups: f64,
    /// far-field velocity relative to the box (seen by the objects) [m/s]
    u_rel: V3,
    /// run-time warnings for the run log (taken with the console lines) and whether the speed warning was given
    warnings: Vec<String>,
    fast_warned: bool,
    /// the box accelerates with a followed body: the fictitious force −a goes to the fluid (GFORCE), its last value
    gforce: bool,
    last_gf: V3,
}

/// The CFD domains of a model, co-simulated with Chrono and the thermal network.
pub struct CfdRt {
    domains: Vec<Dom>,
    pub out: Vec<f64>,
    /// request a field frame with the next step (set by the study loop before a result frame)
    pub want_field: bool,
    g: V3,
    t_end: f64,
    /// running means over the second half of the run: (component, name, unit, sum, count)
    means: Vec<(String, String, String, f64, f64)>,
}

fn connected_domain(project: &Project, comp: u32) -> Vec<u32> {
    project
        .connections
        .iter()
        .filter_map(|c| {
            if c.a.comp == comp && c.a.port == "domain" {
                Some(c.b.comp)
            } else if c.b.comp == comp && c.b.port == "domain" {
                Some(c.a.comp)
            } else {
                None
            }
        })
        .filter(|id| project.comp(*id).is_some_and(|c| c.kind == "cfd_domain"))
        .collect()
}

fn fmt(v: f64) -> String {
    crate::model::fmt_num(v)
}

/// Two unit vectors perpendicular to the unit vector `a` and to each other (right-handed with `a`).
fn perp(a: V3) -> (V3, V3) {
    let h = if a[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let e1 = unit(cross(a, h));
    (e1, cross(a, e1))
}

/// Yaw angle of a quaternion (rotation about z).
fn yaw(q: [f64; 4]) -> f64 {
    (2.0 * (q[0] * q[3] + q[1] * q[2])).atan2(1.0 - 2.0 * (q[2] * q[2] + q[3] * q[3]))
}

/// Directions of the ring of approach-flow samples around an object: 8 in the x–y plane (2D), the 6 axes and the
/// 8 diagonals (3D).
fn ring_dirs(dim3: bool) -> Vec<V3> {
    if dim3 {
        let mut v: Vec<V3> = vec![[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]];
        let s = 1.0 / 3f64.sqrt();
        for x in [-s, s] {
            for y in [-s, s] {
                for z in [-s, s] {
                    v.push([x, y, z]);
                }
            }
        }
        v
    } else {
        (0..8).map(|k| {
            let a = k as f64 * PI / 4.0;
            [a.cos(), a.sin(), 0.0]
        }).collect()
    }
}

/// Mean Nusselt number of forced convection.
fn nusselt(c: Corr, re: f64, pr: f64) -> f64 {
    let re = re.max(0.0);
    match c {
        // Ranz–Marshall
        Corr::Sphere => 2.0 + 0.6 * re.sqrt() * pr.cbrt(),
        // Churchill–Bernstein
        Corr::Cylinder => 0.3 + 0.62 * re.sqrt() * pr.cbrt() / (1.0 + (0.4 / pr).powf(2.0 / 3.0)).powf(0.25) * (1.0 + (re / 282_000.0).powf(5.0 / 8.0)).powf(0.8),
        // flat plate, laminar / mixed
        Corr::Plate => {
            if re < 5e5 {
                0.664 * re.sqrt() * pr.cbrt()
            } else {
                (0.037 * re.powf(0.8) - 871.0) * pr.cbrt()
            }
        }
    }
}

/// Mean Nusselt number of natural convection at Rayleigh number `ra` (Churchill–Chu: horizontal cylinder, sphere,
/// vertical plate).
fn nusselt_natural(c: Corr, ra: f64, pr: f64) -> f64 {
    let ra = ra.max(0.0);
    match c {
        Corr::Cylinder => (0.6 + 0.387 * ra.powf(1.0 / 6.0) / (1.0 + (0.559 / pr).powf(9.0 / 16.0)).powf(8.0 / 27.0)).powi(2),
        Corr::Sphere => 2.0 + 0.589 * ra.powf(0.25) / (1.0 + (0.469 / pr).powf(9.0 / 16.0)).powf(4.0 / 9.0),
        Corr::Plate => (0.825 + 0.387 * ra.powf(1.0 / 6.0) / (1.0 + (0.492 / pr).powf(9.0 / 16.0)).powf(8.0 / 27.0)).powi(2),
    }
}

/// Builds the CFD domains (Transient study); None without CFD components.
pub(crate) fn build(
    cx: &mut Ctx,
    project: &Project,
    case: usize,
    shaft_ports: &HashMap<(u32, String), i32>,
    mech_ports: &HashMap<(u32, String), FrameRef>,
    set_ports: &HashMap<(u32, String), Arc<NodeSet>>,
    thermal: &mut Option<crate::thermal_net::Runtime>,
) -> Result<Option<CfdRt>, String> {
    let doms: Vec<&crate::model::Component> = project.components.iter().filter(|c| c.kind == "cfd_domain").collect();
    if doms.is_empty() || NO_HELPER.with(|c| c.get()) {
        return Ok(None);
    }
    if project.study.kind != StudyKind::Transient {
        cx.log.push("CFD: the fluid domains take part in the Transient study only (ignored)".into());
        return Ok(None);
    }
    let st = &project.study;
    let g = st.gravity;
    let gs = cx.ground_shaft_id();
    let mut rt = CfdRt { domains: vec![], out: vec![], want_field: false, g, t_end: st.t_end, means: vec![] };
    for d in doms {
        let dp = P { comp: d, project, case };
        let name = d.name.clone();
        let ctx = |e: String| if e.starts_with(&name) { e } else { format!("{name}: {e}") };
        let dim3 = dp.choice("dim") == DIMS[1];
        let size = dp.vec3("size")?;
        if size[0] <= 0.0 || size[1] <= 0.0 || (dim3 && size[2] <= 0.0) {
            return Err(ctx("the box size must be positive".into()));
        }
        let cells = dp.int("cells")?.max(8) as f64;
        let longest = if dim3 { size[0].max(size[1]).max(size[2]) } else { size[0].max(size[1]) };
        let dx = longest / cells;
        let n = [(size[0] / dx).round().max(4.0) as usize, (size[1] / dx).round().max(4.0) as usize, if dim3 { (size[2] / dx).round().max(4.0) as usize } else { 1 }];
        let span = if dim3 { 1.0 } else if size[2] > 0.0 { size[2] } else { 1.0 };
        let [rho, nu, k, cp, beta] = match fluid_props(&dp.choice("fluid")) {
            Some(v) => v,
            None => [dp.num("rho")?, dp.num("nu")?, dp.num("k")?, dp.num("cp")?, dp.num("beta")?],
        };
        if rho <= 0.0 || nu <= 0.0 {
            return Err(ctx("density and viscosity must be positive".into()));
        }
        let thermal_on = dp.boolean("thermal");
        let t0 = dp.num("T0")?;
        let t_span = if thermal_on { dp.num("t_span")?.abs().max(1e-3) } else { 50.0 };
        // gravity acting on this fluid
        let g_dom = if dp.boolean("gravity") { g } else { [0.0; 3] };
        let buoy = thermal_on && dp.boolean("buoyancy") && norm(g_dom) > 0.0;
        let u_inf = dp.func("u_inf");
        let dir = unit(dp.vec3("dir")?);
        let dir = if dim3 { dir } else { unit([dir[0], dir[1], 0.0]) };
        // objects wired to this domain
        let members: Vec<&crate::model::Component> = project.components.iter().filter(|c| is_cfd(&c.kind) && c.kind != "cfd_domain" && connected_domain(project, c.id).contains(&d.id)).collect();
        // fluid–structure coupling: the domain's choice for all objects, or each object's own
        let fsi_mode = dp.choice("fsi");
        let rotor_model = |mp: &P| -> String {
            let own = mp.choice("model");
            if fsi_mode == FSI_MODES[2] {
                ROTOR_MODELS[2].to_string()
            } else if fsi_mode == FSI_MODES[1] && own == ROTOR_MODELS[2] {
                ROTOR_MODELS[0].to_string()
            } else {
                own
            }
        };
        let body_detailed = |mp: &P| detailed(&fsi_mode, mp.choice("coupling") == COUPLINGS[1]);
        // reference speed
        let mut u_ref = dp.num("u_ref")?;
        let mut why = "given";
        if u_ref <= 0.0 {
            why = "automatic";
            let ns = 200;
            for i in 0..=ns {
                u_ref = u_ref.max(u_inf.eval(st.t_end * i as f64 / ns as f64).abs());
            }
            for m in members.iter().filter(|c| c.kind == "cfd_rotor") {
                let mp = P { comp: m, project, case };
                let r = 0.5 * mp.num("diameter")?;
                let mut rpm = mp.num("rpm_max")?.abs();
                let f = mp.func("rpm");
                for i in 0..=ns {
                    rpm = rpm.max(f.eval(st.t_end * i as f64 / ns as f64).abs());
                }
                if rotor_model(&mp) != ROTOR_MODELS[0] {
                    // resolved blades: the tip speed with the axial inflow
                    u_ref = u_ref.max((rpm * PI / 30.0 * r).hypot(u_ref));
                } else {
                    // actuator disk: the slipstream (≈ twice the induced velocity of a hovering rotor, C_T ≈ 0.1)
                    u_ref = u_ref.max(u_ref + 0.6 * rpm / 60.0 * 2.0 * r);
                }
            }
            for m in members.iter().filter(|c| c.kind == "cfd_body") {
                u_ref = u_ref.max(P { comp: m, project, case }.num("u_max")?.abs());
            }
            if buoy {
                u_ref = u_ref.max((norm(g_dom) * beta * t_span * longest).sqrt());
            }
            if u_ref <= 0.0 {
                u_ref = 1.0;
                cx.log.push(format!("{name}: no free stream, rotor or buoyancy sets the flow speed: reference speed 1 m/s (set 'Reference speed' for the flow you expect)"));
            }
        }
        let u_lat = dp.num("u_lat")?.clamp(1e-4, 0.3);
        let dt = u_lat * dx / u_ref;
        let nu_lat = nu * dt / (dx * dx);
        let tau = 3.0 * nu_lat + 0.5;
        let alpha = k / (rho * cp);
        let (alpha_lat, beta_lat) = if thermal_on { (alpha * dt / (dx * dx), beta * t_span) } else { (0.0, 0.0) };
        // FluidX3D relaxes its D3Q7 temperature DDFs with τ_T = 2·α + 1/2, but its lattice speed of sound is
        // c_s² = 1/4, so the diffusivity is c_s²·(τ_T − 1/2) = α/2: it gets twice the diffusivity (τ_T = 4·α_lat + 1/2)
        let alpha_fx = 2.0 * alpha_lat;
        let f_lat = if buoy { scale(g_dom, dt * dt / dx) } else { [0.0; 3] };
        let f_lat = if dim3 { f_lat } else { [f_lat[0], f_lat[1], 0.0] };
        // stability of the single-relaxation-time lattice: the 2D lattice has no subgrid model, so τ close to 0.5
        // (a cell Reynolds number u_lat/ν_lat above ~30) makes it diverge; the temperature field has no subgrid
        // diffusivity in 3D either (τ_T = 2·α_lat + 1/2, FluidX3D's D3Q7)
        // the bounce-back walls of the single-relaxation-time lattice sit half-way between the nodes only near τ ≈ 0.93;
        // with a larger τ (slow, viscous flows) the effective wall moves into the fluid (Stokes drag of a sphere with 8
        // cells across: +1 % at τ = 0.7, −4 % at 0.93, −13 % at 1.5)
        if tau > 1.2 {
            cx.log.push(format!("{name}: warning: relaxation time τ = {} is large: the walls of the single-relaxation-time lattice lose accuracy (wall shear and drag too low, about −13 % at τ = 1.5); use a smaller lattice velocity (τ ≈ 0.93 is best)", fmt(tau)));
        }
        if !dim3 && tau - 0.5 < 0.01 {
            cx.log.push(format!("{name}: warning: relaxation time τ = {} is close to 0.5 (cell Reynolds number {}): the 2D lattice (no subgrid model) may become unstable; use more cells or a smaller lattice velocity", fmt(tau), fmt(u_lat / nu_lat)));
        }
        if thermal_on && 4.0 * alpha_lat < 0.005 {
            cx.log.push(format!(
                "{name}: warning: thermal relaxation time τ_T = {} is close to 0.5 (thermal diffusivity {} in lattice units, no subgrid model for the temperature): the temperature field may oscillate or diverge; use more cells, a smaller lattice velocity or a smaller reference speed",
                fmt(4.0 * alpha_lat + 0.5),
                fmt(alpha_lat)
            ));
        }
        let follow = mech_ports.get(&(d.id, "follow".to_string())).and_then(|f| f.body_id()).filter(|b| *b >= 0);
        let center_in = dp.vec3("center")?;
        let (center, follow) = match follow {
            Some(b) => {
                let s = cx.sim.body_get(b);
                (add([s[0], s[1], s[2]], center_in), Some((b, center_in)))
            }
            None => (center_in, None),
        };
        let lo = sub(center, scale([n[0] as f64 * dx, n[1] as f64 * dx, n[2] as f64 * dx], 0.5));
        // ---- helper and lattice
        let mut h = Helper::spawn(helper::variant(dim3, thermal_on)).map_err(ctx)?;
        let hello = h.call("HELLO", None, T_CMD).map_err(ctx)?;
        let ver = hello.first("HELLO").map(|f| f.join(" ")).unwrap_or_default();
        let device = dp.int("device")?;
        let init = h
            .call(&format!("INIT {} {} {} {:e} {:e} {:e} {:e} {:e} {:e} {}", n[0], n[1], n[2], nu_lat, f_lat[0], f_lat[1], f_lat[2], alpha_fx, beta_lat, device), None, T_INIT)
            .map_err(ctx)?;
        let ok = init.first("OK").map(|f| f.join(" ")).unwrap_or_default();
        let any_ibm = members.iter().any(|m| {
            let mp = P { comp: m, project, case };
            match m.kind.as_str() {
                "cfd_body" => body_detailed(&mp),
                "cfd_rotor" => rotor_model(&mp) == ROTOR_MODELS[2],
                _ => false,
            }
        });
        if any_ibm && !ver.contains("ibm=2") {
            return Err(ctx(format!("the FluidX3D helper ({}) has no (or an older) immersed boundary method for the detailed coupling: rebuild it with scripts/build_fluidx3d.sh", helper::variant(dim3, thermal_on))));
        }
        if any_ibm {
            let iters = dp.int("ibm_iters")?.clamp(1, 8);
            let hp = dp.num("ibm_probe")?.clamp(0.5, 8.0);
            h.call(&format!("IBMCFG {iters} {hp:e}"), None, T_CMD).map_err(ctx)?;
            cx.log.push(format!("{name}: immersed boundary: {iters} forcing pass(es) per LBM step, pressure / wall-model probes {} cells from the surfaces", fmt(hp)));
        }
        let okf: Vec<&str> = ok.split_whitespace().collect();
        let dev_name = if okf.len() > 7 { okf[7..].join(" ") } else { "?".into() };
        cx.log.push(format!(
            "{name}: FluidX3D {} lattice {}×{}×{} = {} cells, Δx = {} m, LBM Δt = {} s (reference speed {} m/s {why}, lattice velocity {}), τ = {}, Re per cell = {}, device {} ({})",
            if dim3 { "D3Q19" } else { "D2Q9" },
            n[0],
            n[1],
            n[2],
            n[0] * n[1] * n[2],
            fmt(dx),
            fmt(dt),
            fmt(u_ref),
            fmt(u_lat),
            fmt(tau),
            fmt(u_ref * dx / nu),
            dev_name,
            ver
        ));
        let mut v_frame = [0.0; 3];
        if let Some((b, _)) = follow {
            let s = cx.sim.body_get(b);
            v_frame = [s[7], s[8], s[9]];
        }
        let ff0 = scale(sub(scale(dir, u_inf.eval(0.0)), v_frame), dt / dx);
        let ff0 = if dim3 { ff0 } else { [ff0[0], ff0[1], 0.0] };
        let mut has_ff = false;
        let axes: &[(&str, &str, usize)] = if dim3 { &[("x", "bc_x", 0), ("y", "bc_y", 1), ("z", "bc_z", 2)] } else { &[("x", "bc_x", 0), ("y", "bc_y", 1)] };
        for (ax, key, _) in axes {
            let bc = dp.choice(key);
            for side in ["0", "1"] {
                let face = format!("{ax}{side}");
                let line = if bc == BCS[0] {
                    has_ff = true;
                    format!("BOUNDARY {face} farfield {:e} {:e} {:e} 1 1", ff0[0], ff0[1], ff0[2])
                } else if bc == BCS[2] {
                    "BOUNDARY ".to_string() + &face + " wall 0 0 0 1 1"
                } else {
                    continue;
                };
                h.call(&line, None, T_CMD).map_err(ctx)?;
            }
        }
        if dp.boolean("init_flow") {
            h.call(&format!("INITFLOW {:e} {:e} {:e} 1", ff0[0], ff0[1], ff0[2]), None, T_CMD).map_err(ctx)?;
        }
        let mut dom = Dom {
            comp: name.clone(),
            helper: h,
            dim3,
            thermal: thermal_on,
            n,
            dx,
            dt,
            rho,
            nu,
            k,
            cp,
            beta,
            t0,
            t_span,
            span,
            center,
            follow,
            lo,
            v_frame,
            u_inf: u_inf.clone(),
            dir,
            has_ff,
            last_ff: ff0,
            steps: 0,
            revox: dp.int("revox")?.max(1),
            objs: vec![],
            probes: vec![],
            samples: vec![],
            sampled: vec![],
            plane: (2, 0, 1),
            vol: None,
            viz: DomainViz::default(),
            umax: 0.0,
            mlups: 0.0,
            u_rel: sub(scale(dir, u_inf.eval(0.0)), v_frame),
            warnings: vec![],
            fast_warned: false,
            gforce: false,
            last_gf: [0.0; 3],
        };
        if follow.is_some() {
            if thermal_on {
                cx.log.push(format!("{name}: warning: with heat transfer on, the fluid does not get the fictitious force of the box's acceleration (the volume force of the thermal lattice is the gravity of its buoyancy): forces on bodies are approximate while the followed body accelerates"));
            } else if ver.contains("gforce=1") {
                dom.gforce = true;
            } else {
                cx.log.push(format!("{name}: warning: the FluidX3D helper has no GFORCE command (rebuild it with scripts/build_fluidx3d.sh): the fluid does not get the fictitious force of the box's acceleration"));
            }
        }
        // ---- objects (and their geometry for the 3D view of the results, in the order of `dom.objs`)
        let mut next_id: u8 = 0;
        let mut shapes: Vec<ObjViz> = vec![];
        let mut probes3: Vec<ProbeViz> = vec![];
        let mut surfs: Vec<SurfViz> = vec![];
        for m in &members {
            let mp = P { comp: m, project, case };
            let mname = m.name.clone();
            let mctx = |e: String| if e.starts_with(&mname) { e } else { format!("{mname}: {e}") };
            match m.kind.as_str() {
                "cfd_probe" => {
                    let pos = mp.vec3("pos")?;
                    probes3.push(ProbeViz { comp: mname.clone(), id: m.id, rel: sub(pos, lo) });
                    dom.probes.push(ProbeComp { comp: mname.clone(), rel: sub(pos, center), idx: 0, tau: mp.num("tau")?.max(1e-6), p_mean: None, vals: [0.0; 7], reference: None, dp_hydro: 0.0, diff: [0.0; 2] });
                }
                "cfd_body" | "cfd_rotor" => {
                    if next_id == 255 {
                        return Err(mctx("too many objects in one CFD domain (255)".into()));
                    }
                    let id = next_id;
                    next_id += 1;
                    let rotor_kind = m.kind == "cfd_rotor";
                    let port = if rotor_kind { "mount" } else { "body" };
                    let src = match mech_ports.get(&(m.id, port.to_string())).and_then(|f| f.body_id()).filter(|b| *b >= 0) {
                        Some(b) => Src::Body(b),
                        None => Src::Fixed,
                    };
                    let off = mp.vec3("pos")?;
                    let (body_pos, body_q) = match src {
                        Src::Body(b) => {
                            let s = cx.sim.body_get(b);
                            ([s[0], s[1], s[2]], [s[3], s[4], s[5], s[6]])
                        }
                        Src::Fixed => ([0.0; 3], [1.0, 0.0, 0.0, 0.0]),
                    };
                    // an FE part's connection area wired to the body port: a flexible body
                    let flex_set = if rotor_kind { None } else { set_ports.get(&(m.id, "body".to_string())).cloned() };
                    let mut obj = Obj {
                        comp: mname.clone(),
                        id,
                        src,
                        flex: None,
                        ibm: None,
                        relax: if rotor_kind { 1.0 } else { mp.num("relax")?.clamp(0.01, 1.0) },
                        apply: rotor_kind || mp.boolean("loads"),
                        f_app: [0.0; 3],
                        tq_app: [0.0; 3],
                        g: [0.0; 3],
                        disp: None,
                        f_buoy: [0.0; 3],
                        p_buoy: [0.0; 3],
                        off,
                        q_off: [1.0, 0.0, 0.0, 0.0],
                        loads: None,
                        rotor: None,
                        a_ref: 0.0,
                        area: 0.0,
                        l_char: 0.0,
                        corr: Corr::Plate,
                        reach: 0.0,
                        heat: HeatMode::None,
                        heat_ext: None,
                        t_wall_fn: FnSpec::Const { v: t0 },
                        samples: (0, 0),
                        flow_dir: {
                            let u0 = dom.u_rel;
                            if norm(u0) > 1e-9 { unit(u0) } else { dir }
                        },
                        c: [0.0; 3],
                        q: [1.0, 0.0, 0.0, 0.0],
                        v: [0.0; 3],
                        w: [0.0; 3],
                        body_pos,
                        body_q,
                        f: [0.0; 3],
                        tq: [0.0; 3],
                        q_heat: 0.0,
                        h: 0.0,
                        u_app: 0.0,
                        t_wall: t0,
                        drag: 0.0,
                        lift: 0.0,
                        lift_hist: vec![],
                        u_sum: 0.0,
                    };
                    // geometry in object-local coordinates [m]
                    let mut mesh: Vec<Tri> = vec![];
                    let mut poly: Vec<[f64; 2]> = vec![];
                    if rotor_kind {
                        if !dim3 {
                            return Err(mctx("a rotor needs a 3D CFD domain".into()));
                        }
                        let dia = mp.num("diameter")?;
                        if dia <= 0.0 {
                            return Err(mctx("the diameter must be positive".into()));
                        }
                        let ccw = mp.choice("sense") == super::defs::SENSES[0];
                        let blades = mp.int("blades")?.clamp(1, 12) as usize;
                        let tc = mp.num("tc")?.clamp(0.04, 0.3);
                        let (c_root, c_tip) = (mp.num("chord_root")?, mp.num("chord_tip")?);
                        let model = rotor_model(&mp);
                        let actuator = model == ROTOR_MODELS[0];
                        let ibm_rotor = model == ROTOR_MODELS[2];
                        let pitch = mp.num("pitch")?;
                        // blades thinner than ~1.6 cells would fall between the cell centers of the voxelizer
                        let t_min = 1.6 * dx;
                        let act = if actuator {
                            let rt = 0.5 * dia;
                            let rh = (0.5 * mp.num("hub")?).clamp(0.02 * rt, 0.6 * rt);
                            let nb = 12;
                            let w = (rt - rh) / nb as f64;
                            let r: Vec<f64> = (0..nb).map(|i| rh + (i as f64 + 0.5) * w).collect();
                            let chord = r.iter().map(|ri| {
                                let s = ((ri - rh) / (rt - rh)).clamp(0.0, 1.0);
                                (c_root + (c_tip - c_root) * s) * (1.0 - 0.7 * s.powi(8)).max(0.3)
                            }).collect();
                            let beta = r.iter().map(|ri| (pitch / (2.0 * PI * ri)).atan()).collect();
                            if dia / dx < 8.0 {
                                cx.log.push(format!("{mname}: warning: only {} cells across the rotor diameter (≥ 10 recommended for the actuator disk)", fmt(dia / dx)));
                            }
                            cx.log.push(format!("{mname}: actuator disk (blade element theory), {} cells across the diameter, 12 annuli", fmt(dia / dx)));
                            Some(Actuator { r, dr: vec![w; nb], chord, beta, n_az: 16, s0: 0, thrust: vec![0.0; nb], ftan: vec![0.0; nb], v_in: 0.0 })
                        } else {
                            None
                        };
                        if !actuator && !ibm_rotor && tc * c_root.min(c_tip) < t_min {
                            cx.log.push(format!(
                                "{mname}: the blade sections are thickened to at least {} m (1.6 cells) so that the lattice resolves them (given thickness {}–{} m); thrust and torque are approximate at this resolution",
                                fmt(t_min),
                                fmt(tc * c_tip.min(c_root)),
                                fmt(tc * c_root.max(c_tip))
                            ));
                        }
                        if ibm_rotor {
                            // thin blades need no thickening: the markers force the fluid on both faces
                            mesh = geom::propeller(blades, dia, mp.num("hub")?, c_root, c_tip, pitch, tc, ccw, 0.0);
                            let h = mp.num("spacing")?.clamp(0.2, 2.0) * dx;
                            let mk = fsi::rigid_mesh(&mesh, h);
                            if c_tip.min(c_root) / dx < 4.0 {
                                cx.log.push(format!("{mname}: warning: the blade chord spans only {} cells: immersed-boundary blades need ≥ 4 (better ≥ 8) cells across the chord", fmt(c_tip.min(c_root) / dx)));
                            }
                            cx.log.push(format!("{mname}: immersed-boundary blades, {} markers (spacing {} m), {} cells across the diameter", mk.len(), fmt(h), fmt(dia / dx)));
                            let (v, c, j) = mass_props(&mesh);
                            let mode = if mp.boolean("wall_model") { 1 } else { 0 };
                            obj.ibm = Some(IbmObj { force: vec![[0.0; 3]; mk.len()], press_m: vec![0.0; mk.len()], m: mk, mode, vol: (v > 0.0).then_some((v, c, j)), prev: None, press: vec![], p_range: (0.0, 0.0), viz: None });
                        } else if !actuator {
                            mesh = geom::propeller(blades, dia, mp.num("hub")?, c_root, c_tip, pitch, tc, ccw, t_min);
                            if dia / dx < 100.0 {
                                cx.log.push(format!("{mname}: warning: only {} cells across the rotor diameter: resolved blades need ≥ 100 for meaningful loads (use the actuator disk on coarser lattices)", fmt(dia / dx)));
                            }
                        }
                        obj.q_off = geom::q_from_z(mp.vec3("axis")?);
                        let shaft = match shaft_ports.get(&(m.id, "shaft".to_string())) {
                            Some(&sid) if Some(sid) != gs => {
                                let g0 = cx.ground_shaft()?;
                                let item = cx.sim.shaft_couple_add(12, sid, g0, -1, &[], -1, -1)?;
                                Some((sid, item))
                            }
                            _ => None,
                        };
                        obj.a_ref = 0.25 * PI * dia * dia;
                        obj.reach = 0.5 * dia;
                        obj.rotor = Some(Rotor {
                            act,
                            blades,
                            radius: 0.5 * dia,
                            sense: if ccw { 1.0 } else { -1.0 },
                            shaft,
                            rpm: mp.func("rpm"),
                            angle: 0.0,
                            omega: 0.0,
                            mic_dist: mp.num("mic_dist")?,
                            mic_theta: mp.num("mic_angle")?.to_radians(),
                            harmonics: mp.int("harmonics")?.clamp(1, 20) as usize,
                            c0: mp.num("c0")?.max(1.0),
                            thrust: 0.0,
                            torque: 0.0,
                            side: 0.0,
                            noise: vec![0.0; mp.int("harmonics")?.clamp(1, 20) as usize],
                            p_sig: 0.0,
                        });
                    } else {
                        obj.q_off = euler_quat(mp.vec3("rot")?);
                        let shape = mp.choice("shape");
                        let wired_body = match src {
                            Src::Body(b) => Some(b),
                            Src::Fixed => None,
                        };
                        let det = body_detailed(&mp);
                        let h_mk = mp.num("spacing")?.clamp(0.2, 2.0) * dx;
                        match shape.as_str() {
                            _ if flex_set.is_some() => {
                                let set = flex_set.as_ref().unwrap();
                                let states = cx.sim.nodes_state(&set.nodes);
                                let fx = Flex::new(set, &states).map_err(mctx)?;
                                if shape != SHAPES[0] {
                                    cx.log.push(format!("{mname}: the geometry is the surface of the wired FE part ('{shape}' is ignored)"));
                                }
                                obj.q_off = [1.0, 0.0, 0.0, 0.0];
                                obj.off = [0.0; 3];
                                // closed shape in the reference configuration: voxelized (simplified) and for the reference quantities
                                if dim3 {
                                    mesh = fx.closed_mesh(2.0 * dx);
                                } else {
                                    poly = fx.outline(2.0 * dx, center[2]).map_err(mctx)?;
                                    if fx.kind != FlexKind::Line {
                                        cx.log.push(format!("{mname}: 2D: the cross-section of '{}' with the plane z = {} m", fx.label, fmt(center[2])));
                                    }
                                }
                                let kind = match fx.kind {
                                    FlexKind::Solid => "solid",
                                    FlexKind::Shell => "shell",
                                    FlexKind::Line => "line",
                                };
                                cx.log.push(format!("{mname}: flexible FE {kind} surface '{}' ({} nodes, {} {}), {} coupling", fx.label, fx.nodes.len(), if fx.kind == FlexKind::Line { fx.segs.len() } else { fx.tris.len() }, if fx.kind == FlexKind::Line { "line elements" } else { "surface triangles" }, if det { "detailed (element-wise)" } else { "simplified (rigid voxelized shape, resultant spread over the nodes)" }));
                                obj.flex = Some(fx);
                            }
                            s if s == SHAPES[0] => {
                                let Some(b) = wired_body else { return Err(mctx("'Shape of the wired body' needs a rigid body wired to the body port".into())) };
                                let (v, t, _) = cx.sim.body_visual(b);
                                if t.is_empty() {
                                    return Err(mctx("the wired body has no visualization shape to take the geometry from".into()));
                                }
                                let vv: Vec<V3> = v.iter().map(|p| [p[0] as f64, p[1] as f64, p[2] as f64]).collect();
                                if dim3 {
                                    mesh = t.iter().map(|tr| [vv[tr[0] as usize], vv[tr[1] as usize], vv[tr[2] as usize]]).collect();
                                } else {
                                    // outline in the x–y plane at the body's present tilt (yaw removed: it is the pose)
                                    let qt = qmul(qaxis([0.0, 0.0, 1.0], -yaw(body_q)), body_q);
                                    poly = geom::convex_hull(vv.iter().map(|p| {
                                        let r = qrot(qt, *p);
                                        [r[0], r[1]]
                                    }).collect());
                                }
                            }
                            s if s == SHAPES[1] => {
                                let sz = mp.vec3("size")?;
                                if dim3 { mesh = geom::box_mesh(sz) } else { poly = geom::rect(sz[0], sz[1]) }
                            }
                            s if s == SHAPES[2] => {
                                let r = mp.num("radius")?;
                                obj.corr = if dim3 { Corr::Sphere } else { Corr::Cylinder };
                                obj.l_char = 2.0 * r;
                                if dim3 { mesh = geom::sphere_mesh(r, 24) } else { poly = geom::circle(r, 96) }
                            }
                            s if s == SHAPES[3] => {
                                let r = mp.num("radius")?;
                                obj.corr = Corr::Cylinder;
                                obj.l_char = 2.0 * r;
                                if dim3 { mesh = geom::cylinder_mesh(r, mp.num("length")?, 48) } else { poly = geom::circle(r, 96) }
                            }
                            s if s == SHAPES[4] => {
                                let p = geom::naca4(&mp.text("naca"), mp.num("chord")?, 60).map_err(mctx)?;
                                if dim3 { mesh = geom::extrude(&p, mp.num("span")?) } else { poly = p }
                            }
                            s if s == SHAPES[5] => {
                                let path = mp.text("file");
                                if path.trim().is_empty() {
                                    return Err(mctx("choose an STL file".into()));
                                }
                                let m3 = geom::read_stl(&path, mp.num("scale")?).map_err(mctx)?;
                                if dim3 {
                                    mesh = m3;
                                } else {
                                    poly = geom::convex_hull(m3.iter().flat_map(|t| t.iter().map(|p| [p[0], p[1]])).collect());
                                }
                            }
                            _ => {
                                let p = geom::parse_poly(&mp.text("points")).map_err(mctx)?;
                                if dim3 { mesh = geom::extrude(&p, size[2] + 4.0 * dx) } else { poly = p }
                            }
                        }
                        // reference quantities at the initial orientation
                        let q0 = if obj.flex.is_some() { [1.0, 0.0, 0.0, 0.0] } else { qmul(body_q, obj.q_off) };
                        if dim3 {
                            let world: Vec<Tri> = mesh.iter().map(|t| [qrot(q0, t[0]), qrot(q0, t[1]), qrot(q0, t[2])]).collect();
                            obj.a_ref = geom::frontal_area(&world, dir);
                            obj.area = geom::area(&mesh);
                            let (lo3, hi3) = geom::bounds(&world);
                            if obj.l_char <= 0.0 {
                                obj.l_char = (0..3).map(|k| (hi3[k] - lo3[k]) * dir[k].abs()).sum::<f64>().max(1e-6);
                            }
                            obj.reach = mesh.iter().flat_map(|t| t.iter().map(|p| norm(*p))).fold(0.0, f64::max);
                        } else {
                            if poly.len() < 3 {
                                return Err(mctx("the 2D outline has fewer than three points".into()));
                            }
                            let qz = yaw(q0);
                            let wp: Vec<[f64; 2]> = poly.iter().map(|p| [p[0] * qz.cos() - p[1] * qz.sin(), p[0] * qz.sin() + p[1] * qz.cos()]).collect();
                            obj.a_ref = geom::poly_width(&wp, [dir[0], dir[1]]) * span;
                            obj.area = geom::poly_area_perimeter(&poly).1 * span;
                            if obj.l_char <= 0.0 {
                                obj.l_char = geom::poly_width(&wp, [-dir[1], dir[0]]).max(1e-6);
                            }
                            obj.reach = poly.iter().map(|p| p[0].hypot(p[1])).fold(0.0, f64::max);
                        }
                        let a_given = mp.num("a_ref")?;
                        if a_given > 0.0 {
                            obj.a_ref = if dim3 { a_given } else { a_given * span };
                        }
                        // gravity: buoyancy of the displaced fluid and natural convection
                        if mp.boolean("gravity") {
                            obj.g = g_dom;
                        }
                        if norm(obj.g) > 0.0 {
                            match &obj.flex {
                                Some(fx) => {
                                    if fx.kind == FlexKind::Solid && !fx.closed_surface() {
                                        cx.log.push(format!("{mname}: warning: the faces of '{}' do not enclose a volume, so its buoyancy is wrong: select the whole surface (or switch 'Gravity' off on this body)", fx.label));
                                    }
                                }
                                None => {
                                    let (v, c) = if !dim3 {
                                        let (a, c) = geom::poly_area_centroid(&poly);
                                        (a * span, [c[0], c[1], 0.0])
                                    } else if shape == SHAPES[6] {
                                        // the voxelized prism overshoots the box: displace the part inside
                                        let p = geom::parse_poly(&mp.text("points")).map_err(mctx)?;
                                        geom::volume_centroid(&geom::extrude(&p, size[2]))
                                    } else {
                                        geom::volume_centroid(&mesh)
                                    };
                                    obj.disp = Some((v, c));
                                    cx.log.push(format!("{mname}: buoyancy of {} m³ displaced fluid: {} N", fmt(v), fmt(rho * v * norm(obj.g))));
                                }
                            }
                        }
                        // added-mass instability of the staggered coupling: the fluid the structure must accelerate
                        // (displaced fluid of closed shapes, ρ·π·b²·L/4 of plates and flags of width b) against the
                        // structure's own mass
                        if obj.apply && obj.relax >= 0.9 {
                            let mut added_mass = |fe_rho_mass: Option<f64>| -> Option<(f64, f64)> {
                                match &obj.flex {
                                    Some(fx) => {
                                        let m_s = fe_rho_mass?;
                                        let ma = match fx.kind {
                                            FlexKind::Solid => rho * mass_props(&fx.closed_mesh(0.0)).0.abs(),
                                            FlexKind::Shell => {
                                                let a: f64 = fx.tris.iter().map(|t| norm(t.1)).sum();
                                                let (l3, h3) = geom::bounds(&fx.closed_mesh(0.0));
                                                let lmax = (0..3).map(|k| h3[k] - l3[k]).fold(1e-9, f64::max);
                                                let b = a / lmax;
                                                0.25 * PI * rho * b * b * lmax
                                            }
                                            FlexKind::Line => {
                                                let len: f64 = fx.segs.iter().map(|s| norm(sub(fx.ref_pos[s[1] as usize], fx.ref_pos[s[0] as usize]))).sum();
                                                if dim3 { 0.25 * PI * rho * fx.section.1 * fx.section.1 * len } else { 0.25 * PI * rho * len * len * span }
                                            }
                                        };
                                        Some((ma, m_s))
                                    }
                                    None => {
                                        let Src::Body(b) = src else { return None };
                                        let m_s = cx.sim.body_get_ext(b)[10];
                                        let v = if dim3 { geom::volume_centroid(&mesh).0.abs() } else { geom::poly_area_centroid(&poly).0.abs() * span };
                                        Some((rho * v, m_s))
                                    }
                                }
                            };
                            // mass of an FE part from its density and the coupled geometry (shells: thickness, lines: section)
                            let fe_mass = obj.flex.as_ref().and_then(|fx| {
                                let fe = project.connections.iter().find_map(|x| {
                                    if x.a.comp == m.id && x.a.port == "body" {
                                        Some(x.b.comp)
                                    } else if x.b.comp == m.id && x.b.port == "body" {
                                        Some(x.a.comp)
                                    } else {
                                        None
                                    }
                                })?;
                                let fc = project.comp(fe)?;
                                let fp = P { comp: fc, project, case };
                                let rs = fp.num("rho").ok()?;
                                match fx.kind {
                                    FlexKind::Solid => Some(rs * mass_props(&fx.closed_mesh(0.0)).0.abs()),
                                    FlexKind::Shell => Some(rs * fp.num("t").ok()? * fx.tris.iter().map(|t| norm(t.1)).sum::<f64>()),
                                    FlexKind::Line => {
                                        let (circ, wy, wz, _) = fx.section;
                                        let a = if circ { 0.25 * PI * wy * wy } else { wy * wz };
                                        Some(rs * a * fx.segs.iter().map(|s| norm(sub(fx.ref_pos[s[1] as usize], fx.ref_pos[s[0] as usize]))).sum::<f64>())
                                    }
                                }
                            });
                            if let Some((ma, ms)) = added_mass(fe_mass)
                                && ms > 0.0
                                && ma > 0.3 * ms
                            {
                                cx.log.push(format!(
                                    "{mname}: warning: the fluid it moves ({} kg) is {} times its mass ({} kg): the staggered fluid–structure coupling can become unstable (added mass); set 'Load relaxation' to 0.3–0.7 and use a smaller Run Setup step",
                                    fmt(ma),
                                    fmt(ma / ms),
                                    fmt(ms)
                                ));
                            }
                        }
                        // heat transfer
                        obj.heat = match mp.choice("heat").as_str() {
                            s if s == HEAT_MODES[1] => HeatMode::Corr,
                            s if s == HEAT_MODES[2] => HeatMode::Resolved,
                            _ => HeatMode::None,
                        };
                        if obj.heat == HeatMode::Resolved && !thermal_on {
                            return Err(mctx(format!("resolved heat transfer needs 'Heat transfer and buoyancy' on in {name}")));
                        }
                        if obj.heat == HeatMode::Resolved && det {
                            return Err(mctx("resolved heat transfer needs the simplified coupling (a voxelized wall): use the convection correlation with the detailed coupling".into()));
                        }
                        // immersed boundary markers of the detailed coupling
                        if det {
                            let mk = match &obj.flex {
                                Some(fx) => fx.markers(h_mk, dim3, dx, center[2]),
                                None if dim3 => fsi::rigid_mesh(&mesh, h_mk),
                                None => fsi::rigid_poly(&poly, h_mk),
                            };
                            if mk.is_empty() {
                                return Err(mctx("the surface gave no immersed boundary markers (2D: the part does not cross the lattice plane)".into()));
                            }
                            // enclosed fluid of closed surfaces (not shells, not lines of markers on beam axes)
                            let closed = match &obj.flex {
                                Some(fx) => match fx.kind {
                                    FlexKind::Solid => true,
                                    FlexKind::Shell => false,
                                    FlexKind::Line => dim3 && mk.normal.iter().any(|n| norm(*n) > 0.0),
                                },
                                None => true,
                            };
                            let vol = if !closed {
                                None
                            } else if dim3 {
                                let m3 = match &obj.flex {
                                    Some(fx) => fx.closed_mesh(0.0),
                                    None => mesh.clone(),
                                };
                                let (v, c, j) = mass_props(&m3);
                                (v > 0.0).then_some((v, c, j))
                            } else {
                                poly_props(&poly, span)
                            };
                            let wall = mp.boolean("wall_model");
                            if wall && mk.two_sided {
                                cx.log.push(format!("{mname}: the wall model needs a closed surface: not applied to the shell"));
                            }
                            let mode = (if wall && !mk.two_sided { 1 } else { 0 }) | if mk.two_sided { 2 } else { 0 };
                            cx.log.push(format!(
                                "{mname}: detailed coupling: {} immersed boundary markers (spacing {} m = {} cells){}{}",
                                mk.len(),
                                fmt(h_mk),
                                fmt(h_mk / dx),
                                if mode & 1 != 0 { ", log-law wall model" } else { "" },
                                match vol {
                                    Some((v, _, _)) => format!(", enclosed fluid {} m³", fmt(v)),
                                    None => String::new(),
                                }
                            ));
                            obj.ibm = Some(IbmObj { force: vec![[0.0; 3]; mk.len()], press_m: vec![0.0; mk.len()], m: mk, mode, vol, prev: None, press: vec![], p_range: (0.0, 0.0), viz: None });
                        }
                        if obj.heat != HeatMode::None {
                            obj.t_wall_fn = mp.func("T_wall");
                            let lc = mp.num("l_char")?;
                            if lc > 0.0 {
                                obj.l_char = lc;
                            }
                            let ah = mp.num("area")?;
                            if ah > 0.0 {
                                obj.area = ah;
                            }
                            if let Some(th) = thermal.as_mut() {
                                obj.heat_ext = th.ext_attach(m.id, "heat").map_err(mctx)?;
                            }
                        }
                        if mp.boolean("loads")
                            && obj.flex.is_none()
                            && let Src::Body(b) = src {
                                let mut f = [0i32; 6];
                                for (k, slot) in f.iter_mut().enumerate() {
                                    let fid = cx.sim.function(0, &[0.0])?;
                                    let mut e = [0.0; 3];
                                    e[k % 3] = 1.0;
                                    cx.sim.body_load(b, k >= 3, [0.0; 3], e, true, fid)?;
                                    *slot = fid;
                                }
                                obj.loads = Some(f);
                            }
                    }
                    // rotor mount loads
                    if rotor_kind
                        && let Src::Body(b) = src {
                            let mut f = [0i32; 6];
                            for (k, slot) in f.iter_mut().enumerate() {
                                let fid = cx.sim.function(0, &[0.0])?;
                                let mut e = [0.0; 3];
                                e[k % 3] = 1.0;
                                cx.sim.body_load(b, k >= 3, [0.0; 3], e, true, fid)?;
                                *slot = fid;
                            }
                            obj.loads = Some(f);
                        }
                    // geometry for the 3D view: a 2D outline extruded across the plane, none for the shape of the
                    // wired body (the Chrono body is drawn), a large STL as its bounding box
                    let shape_v = match &obj.rotor {
                        Some(r) => ObjViz {
                            comp: mname.clone(),
                            id: m.id,
                            kind: if r.act.is_some() { ObjKind::Disk } else { ObjKind::Rotor },
                            surf: if mesh.is_empty() { None } else { Some(super::viz::weld(&mesh)) },
                            radius: r.radius,
                            hub: (0.5 * mp.num("hub")?).clamp(0.02 * r.radius, 0.6 * r.radius),
                            blades: r.blades,
                        },
                        None => {
                            let wired_shape = mp.choice("shape") == SHAPES[0] || obj.flex.is_some();
                            let m3: Vec<Tri> = if wired_shape {
                                vec![]
                            } else if dim3 {
                                if mesh.len() > 40_000 {
                                    let (a, b) = geom::bounds(&mesh);
                                    let c = scale(add(a, b), 0.5);
                                    geom::box_mesh(sub(b, a)).into_iter().map(|t| t.map(|p| add(p, c))).collect()
                                } else {
                                    mesh.clone()
                                }
                            } else {
                                geom::extrude(&poly, 0.08 * size[0].min(size[1]))
                            };
                            ObjViz { comp: mname.clone(), id: m.id, kind: ObjKind::Body, surf: if m3.is_empty() { None } else { Some(super::viz::weld(&m3)) }, ..Default::default() }
                        }
                    };
                    shapes.push(shape_v);
                    // FE surface output of the detailed coupling (surface pressure on the nodes)
                    if let (Some(fx), Some(ib)) = (&obj.flex, obj.ibm.as_mut()) {
                        ib.viz = Some(surfs.len());
                        surfs.push(SurfViz { comp: mname.clone(), nodes: fx.nodes.clone() });
                    }
                    // send the geometry (lattice units); an actuator disk acts through volume forces only, the markers of
                    // the detailed coupling are sent with every placement
                    let marker = id % 4;
                    if obj.rotor.as_ref().is_some_and(|r| r.act.is_some()) || obj.ibm.is_some() {
                        dom.objs.push(obj);
                        continue;
                    }
                    if dim3 {
                        let flat: Vec<f32> = mesh.iter().flat_map(|t| t.iter().flat_map(|p| p.iter().map(|x| (*x / dx) as f32))).collect();
                        dom.helper.send(&format!("OBJECT {id} mesh {marker}"), None).map_err(mctx)?;
                        dom.helper.call(&format!("MESH {}", mesh.len()), Some(&flat), T_CMD).map_err(mctx)?;
                        cx.log.push(format!("{mname}: {} triangles, reach {} m ({} cells)", mesh.len(), fmt(obj.reach), fmt(obj.reach / dx)));
                    } else {
                        let flat: Vec<f32> = poly.iter().flat_map(|p| [(p[0] / dx) as f32, (p[1] / dx) as f32]).collect();
                        dom.helper.send(&format!("OBJECT {id} poly {marker}"), None).map_err(mctx)?;
                        dom.helper.call(&format!("POLY {}", poly.len()), Some(&flat), T_CMD).map_err(mctx)?;
                        cx.log.push(format!("{mname}: outline of {} points, reach {} m ({} cells)", poly.len(), fmt(obj.reach), fmt(obj.reach / dx)));
                    }
                    if obj.reach / dx < 3.0 {
                        cx.log.push(format!("{mname}: warning: the object spans only {} cells: refine the lattice", fmt(2.0 * obj.reach / dx)));
                    }
                    dom.objs.push(obj);
                }
                _ => {}
            }
        }
        // ---- probe pairs: pressure (with the hydrostatic part the lattice leaves out) and temperature differences
        for m in members.iter().filter(|c| c.kind == "cfd_probe") {
            let name_ref = P { comp: m, project, case }.text("ref_probe");
            let name_ref = name_ref.trim();
            if name_ref.is_empty() {
                continue;
            }
            let (Some(i), Some(j)) = (dom.probes.iter().position(|p| p.comp == m.name), dom.probes.iter().position(|p| p.comp == name_ref)) else {
                return Err(format!("{}: '{name_ref}' is not a CFD Flow Probe of {name}", m.name));
            };
            dom.probes[i].reference = Some(j);
            dom.probes[i].dp_hydro = rho * dot(g_dom, sub(dom.probes[i].rel, dom.probes[j].rel));
        }
        // ---- output plane
        let (normal, ha, va) = if dim3 {
            match dp.choice("slice").as_str() {
                s if s == SLICES[0] => (2, 0, 1),
                s if s == SLICES[2] => (0, 1, 2),
                _ => (1, 0, 2),
            }
        } else {
            (2, 0, 1)
        };
        dom.plane = (normal, ha, va);
        let index = if dim3 { (((dp.num("slice_pos")? + 0.5 * n[normal] as f64 * dx) / dx).floor().max(0.0) as usize).min(n[normal] - 1) } else { 0 };
        let px = dp.int("frame_px")?.clamp(16, 2048) as f64;
        let big = n[ha].max(n[va]) as f64;
        let fw = ((n[ha] as f64 * px / big).round() as usize).clamp(2, n[ha]);
        let fh = ((n[va] as f64 * px / big).round() as usize).clamp(2, n[va]);
        let axis_name = ["x", "y", "z"];
        dom.helper.call(&format!("SLICE {} {index} {fw} {fh}", axis_name[normal]), None, T_CMD).map_err(ctx)?;
        // volume output: the box box-filtered to about vol_cells blocks of (nearly) cubic shape
        let vol_cells = if dim3 { dp.int("vol_cells")?.max(0) as f64 } else { 0.0 };
        if vol_cells > 0.0 {
            if ver.contains("volume=1") {
                let s = (vol_cells / (n[0] * n[1] * n[2]) as f64).cbrt().min(1.0);
                let vn = [0, 1, 2].map(|k| ((n[k] as f64 * s).round() as usize).clamp(2.min(n[k]), n[k]));
                dom.helper.call(&format!("VOLUME {} {} {}", vn[0], vn[1], vn[2]), None, T_CMD).map_err(ctx)?;
                dom.vol = Some(vn);
                cx.log.push(format!("{name}: volume output {}×{}×{} blocks ({} cells each) per result frame", vn[0], vn[1], vn[2], fmt((n[0] * n[1] * n[2]) as f64 / (vn[0] * vn[1] * vn[2]) as f64)));
            } else {
                cx.log.push(format!("{name}: the FluidX3D helper has no volume output (rebuild it with scripts/build_fluidx3d.sh): output plane only"));
            }
        }
        let plane_desc = if dim3 {
            format!("{}–{} plane at {} = {} m", axis_name[ha], axis_name[va], axis_name[normal], fmt(lo[normal] + (index as f64 + 0.5) * dx))
        } else {
            "x–y plane (2D)".to_string()
        };
        // ---- initial placement, sample points, start
        dom.place(&mut cx.sim, thermal.as_ref(), 0.0).map_err(ctx)?;
        let mem = dom.helper.call("START", None, T_INIT).map_err(ctx)?;
        let mem_mb = mem.first("STARTED").and_then(|f| f.first().and_then(|x| x.parse::<f64>().ok())).unwrap_or(0.0);
        for l in dom.helper.take_console().into_iter().filter(|l| l.contains("Device") || l.contains("Memory") || l.contains("|") && l.contains("MB")).take(8) {
            cx.log.push(format!("{name}: {l}"));
        }
        cx.log.push(format!("{name}: lattice initialized ({} MB on the device), {} object(s), {} probe(s)", fmt(mem_mb), dom.objs.len(), dom.probes.len()));
        dom.viz = DomainViz {
            comp: name.clone(),
            dim3,
            thermal: thermal_on,
            plane: plane_desc,
            axes: [ha, va, normal],
            extent: [n[ha] as f64 * dx, n[va] as f64 * dx],
            cells: n,
            dx,
            dt,
            u_ref,
            objects: members.iter().map(|c| c.name.clone()).collect(),
            probes: dom.probes.iter().map(|p| {
                let w = add(dom.center, p.rel);
                (p.comp.clone(), [w[ha] - dom.lo[ha], w[va] - dom.lo[va]])
            }).collect(),
            frames: vec![],
            size: [n[0] as f64 * dx, n[1] as f64 * dx, n[2] as f64 * dx],
            plane_at: if dim3 { (index as f64 + 0.5) * dx } else { 0.5 * dx },
            probes3,
            shapes,
            surfs,
        };
        rt.domains.push(dom);
    }
    // channels
    let labels = rt.values();
    for (i, (c, n, u, _)) in labels.iter().enumerate() {
        cx.ch(c, n, u, Probe::Cfd(i));
    }
    rt.out = labels.iter().map(|x| x.3).collect();
    rt.means = rt
        .domains
        .iter()
        .flat_map(|d| d.objs.iter())
        .flat_map(|o| {
            let names: &[(&str, &str)] = if o.rotor.is_some() { &[("thrust", "N"), ("torque", "N·m"), ("power", "W"), ("figure of merit", "-"), ("tonal OASPL", "dB")] } else { &[("drag", "N"), ("lift", "N"), ("drag coefficient C_d", "-"), ("lift coefficient C_l", "-"), ("heat flow", "W")] };
            names.iter().map(|(n, u)| (o.comp.clone(), n.to_string(), u.to_string(), 0.0, 0.0)).collect::<Vec<_>>()
        })
        .collect();
    Ok(Some(rt))
}

impl Dom {
    fn to_lat(&self, p: V3) -> V3 {
        let c = scale(sub(p, self.lo), 1.0 / self.dx);
        if self.dim3 { c } else { [c[0], c[1], 0.5] }
    }

    /// Moves the box with a followed body and places all objects at the poses of time `t`
    /// (`initial`: before START).
    fn place(&mut self, sim: &mut Sim, thermal: Option<&crate::thermal_net::Runtime>, t: f64) -> Result<(), String> {
        let half = scale([self.n[0] as f64 * self.dx, self.n[1] as f64 * self.dx, self.n[2] as f64 * self.dx], 0.5);
        if let Some((b, off)) = self.follow {
            let s = sim.body_get(b);
            self.center = add([s[0], s[1], s[2]], off);
            self.v_frame = [s[7], s[8], s[9]];
            if !self.dim3 {
                self.v_frame[2] = 0.0;
            }
        }
        self.lo = sub(self.center, half);
        let (dx, dt) = (self.dx, self.dt);
        let mut lines = vec![];
        let mut vforces: Vec<(u8, usize, Vec<f32>)> = vec![];
        let mut samples: Vec<V3> = vec![];
        let fs = self.rho * dx.powi(4) / (dt * dt);
        let (n_lat, lo_box) = (self.n, self.lo);
        // the lattice is at a whole number of LBM steps, up to half a step off `t`
        let lag_steps = (self.steps as f64 * dt - t) / dt;
        let (vf, dim3) = (self.v_frame, self.dim3);
        let mut ibm_cmds: Vec<(String, Vec<f32>)> = vec![];
        for o in self.objs.iter_mut() {
            let (pb, qb, vb, wb) = match (&mut o.flex, o.src) {
                (Some(fx), _) => {
                    // FE part: its nodes now, the best-fit rigid motion is the pose of the object
                    let st = sim.nodes_state(&fx.nodes);
                    fx.update(&st);
                    (fx.c, fx.q, fx.v, fx.w)
                }
                (None, Src::Body(b)) => {
                    let s = sim.body_get(b);
                    ([s[0], s[1], s[2]], [s[3], s[4], s[5], s[6]], [s[7], s[8], s[9]], [s[10], s[11], s[12]])
                }
                (None, Src::Fixed) => ([0.0; 3], [1.0, 0.0, 0.0, 0.0], [0.0; 3], [0.0; 3]),
            };
            o.body_pos = pb;
            o.body_q = qb;
            let c = add(pb, qrot(qb, o.off));
            let mut q = qmul(qb, o.q_off);
            let v = add(vb, cross(wb, sub(c, pb)));
            let mut w = wb;
            if let Some(r) = o.rotor.as_mut() {
                match r.shaft {
                    Some((sid, _)) => {
                        let s = sim.shaft_get(sid);
                        r.angle = s[0];
                        r.omega = s[1];
                    }
                    // prescribed speed: the angle is integrated by `step`
                    None => r.omega = r.rpm.eval(t) * PI / 30.0,
                }
                let axis = qrot(q, [0.0, 0.0, 1.0]);
                q = qmul(q, qaxis([0.0, 0.0, 1.0], r.sense * r.angle));
                // a Chrono shaft turns in the inertial frame (its speed already holds the mount's rotation about the
                // axis); a prescribed speed is relative to the mount
                if r.shaft.is_some() {
                    w = sub(w, scale(axis, dot(w, axis)));
                }
                w = add(w, scale(axis, r.sense * r.omega));
            }
            o.c = c;
            o.q = q;
            o.v = v;
            o.w = w;
            if let Some(r) = o.rotor.as_mut()
                && let Some(a) = r.act.as_mut() {
                // actuator disk: ring samples of the inflow and the volume forces of the last loads
                let axis = qrot(qmul(qb, o.q_off), [0.0, 0.0, 1.0]);
                let spin = scale(axis, r.sense);
                let (e1, e2) = perp(axis);
                a.s0 = samples.len();
                for ri in &a.r {
                    for k in 0..a.n_az {
                        let th = 2.0 * PI * k as f64 / a.n_az as f64;
                        samples.push(add(c, add(scale(e1, ri * th.cos()), scale(e2, ri * th.sin()))));
                    }
                }
                let nb = a.r.len();
                let (rh, rt) = (a.r[0] - 0.5 * a.dr[0], a.r[nb - 1] + 0.5 * a.dr[nb - 1]);
                let cl = scale(sub(c, lo_box), 1.0 / dx);
                let reach = rt / dx + 2.0;
                let rng = |k: usize| ((cl[k] - reach).floor().max(0.0) as usize, ((cl[k] + reach).ceil().max(0.0) as usize).min(n_lat[k].saturating_sub(1)));
                let ((x0, x1), (y0, y1), (z0, z1)) = (rng(0), rng(1), rng(2));
                let mut cells: Vec<(V3, usize, V3)> = vec![];
                let mut count = vec![0usize; nb];
                for z in z0..=z1 {
                    for y in y0..=y1 {
                        for x in x0..=x1 {
                            let p = [x as f64 + 0.5, y as f64 + 0.5, z as f64 + 0.5];
                            let rel = sub(p, cl);
                            let ax = dot(rel, axis);
                            // a disk two cells thick
                            if ax.abs() > 1.0 {
                                continue;
                            }
                            let rad = sub(rel, scale(axis, ax));
                            let rr = norm(rad) * dx;
                            if rr < rh || rr >= rt {
                                continue;
                            }
                            let bin = (((rr - rh) / (rt - rh) * nb as f64) as usize).min(nb - 1);
                            count[bin] += 1;
                            cells.push((p, bin, unit(cross(spin, rad))));
                        }
                    }
                }
                let mut pay: Vec<f32> = Vec::with_capacity(6 * cells.len());
                for (p, bin, eth) in &cells {
                    let k = 1.0 / (count[*bin].max(1) as f64 * fs);
                    let f = scale(add(scale(axis, a.thrust[*bin]), scale(*eth, a.ftan[*bin])), -k);
                    pay.extend_from_slice(&[p[0] as f32, p[1] as f32, p[2] as f32, f[0] as f32, f[1] as f32, f[2] as f32]);
                }
                vforces.push((o.id, cells.len(), pay));
                continue;
            }
            let mut cl = scale(sub(c, lo_box), 1.0 / dx);
            let mut vl = scale(sub(v, vf), dt / dx);
            let mut wl = scale(w, dt);
            let mut ql = q;
            if !dim3 {
                cl[2] = 0.5;
                vl[2] = 0.0;
                wl = [0.0, 0.0, wl[2]];
                ql = qaxis([0.0, 0.0, 1.0], yaw(q));
            }
            if o.ibm.is_none() && lag_steps != 0.0 {
                // the pose at the lattice's time: the helper advances a moving object from its last pose by whole LBM
                // steps, so a pose of time `t` would move a body in uniform motion back and forth by a fraction of its
                // step between two placements (cells covered and released again at every exchange)
                cl = add(cl, scale(vl, lag_steps));
                let wn = norm(wl);
                if wn > 0.0 {
                    ql = qmul(qaxis(wl, wn * lag_steps), ql);
                }
            }
            if let Some(ib) = o.ibm.as_ref() {
                // detailed coupling: every marker where the structure is now, with its velocity (lattice units)
                let n = ib.m.len();
                let mut pay: Vec<f32> = Vec::with_capacity(10 * n);
                let a_s = if dim3 { 1.0 / (dx * dx) } else { 1.0 / dx };
                for k in 0..n {
                    let (x, u, nr) = match (ib.m.at[k], &o.flex) {
                        (Anchor::Rigid(p), _) => {
                            let r = qrot(q, p);
                            (add(c, r), add(v, cross(w, r)), qrot(q, ib.m.normal[k]))
                        }
                        (a, Some(fx)) => {
                            let (x, u) = fx.marker_state(&a);
                            (x, u, fx.marker_normal(&a, ib.m.normal[k], dim3))
                        }
                        _ => (c, v, [0.0; 3]),
                    };
                    let xl = scale(sub(x, lo_box), 1.0 / dx);
                    let ul = scale(sub(u, vf), dt / dx);
                    let nr = if dim3 { nr } else { [nr[0], nr[1], 0.0] };
                    pay.extend_from_slice(&[
                        xl[0] as f32,
                        xl[1] as f32,
                        if dim3 { xl[2] as f32 } else { 0.5 },
                        ul[0] as f32,
                        ul[1] as f32,
                        if dim3 { ul[2] as f32 } else { 0.0 },
                        (ib.m.area[k] * a_s) as f32,
                        nr[0] as f32,
                        nr[1] as f32,
                        nr[2] as f32,
                    ]);
                }
                ibm_cmds.push((format!("IBM {} {n} {:e} {:e} {:e} {:e} {:e} {:e} {:e} {:e} {:e} {}", o.id, cl[0], cl[1], cl[2], vl[0], vl[1], vl[2], wl[0], wl[1], wl[2], ib.mode), pay));
            } else {
                lines.push(format!(
                    "POSE {} {:e} {:e} {:e} {:e} {:e} {:e} {:e} {:e} {:e} {:e} {:e} {:e} {:e}",
                    o.id, cl[0], cl[1], cl[2], ql[0], ql[1], ql[2], ql[3], vl[0], vl[1], vl[2], wl[0], wl[1], wl[2]
                ));
            }
            if o.heat == HeatMode::Resolved && o.ibm.is_none() {
                let tw = match (o.heat_ext, thermal) {
                    (Some(i), Some(th)) => th.ext_temp(i),
                    _ => o.t_wall_fn.eval(t),
                };
                o.t_wall = tw;
                lines.push(format!("TWALL {} {:e}", o.id, 1.0 + (tw - self.t0) / self.t_span));
            }
            if o.heat == HeatMode::Corr {
                // approach-flow samples: a ring around the object (local flow direction), then two points upstream
                // along the flow direction of the last step, one characteristic length and two cells off the object
                let r = o.reach + 2.0 * dx;
                let r_up = o.reach + (2.0 * dx).max(o.l_char);
                let first = samples.len();
                for d in ring_dirs(self.dim3) {
                    samples.push(add(c, scale(d, r)));
                }
                // far upstream: a cross of points over the object's frontal extent (the mean speed of the flow it meets, also the
                // flow that passes it at the sides)
                let up = sub(c, scale(o.flow_dir, r_up));
                let lat: Vec<V3> = if self.dim3 {
                    let (e1, e2) = perp(o.flow_dir);
                    vec![e1, scale(e1, -1.0), e2, scale(e2, -1.0)]
                } else {
                    let e = [-o.flow_dir[1], o.flow_dir[0], 0.0];
                    vec![e, scale(e, -1.0)]
                };
                samples.push(up);
                for e in lat {
                    samples.push(add(up, scale(e, 0.75 * o.reach)));
                }
                samples.push(sub(c, scale(o.flow_dir, r)));
                o.samples = (first, samples.len() - first);
            }
        }
        for p in self.probes.iter_mut() {
            p.idx = samples.len();
            samples.push(add(self.center, p.rel));
        }
        for l in lines {
            self.helper.call(&l, None, T_CMD)?;
        }
        for (l, pay) in ibm_cmds {
            self.helper.call(&l, Some(&pay), T_CMD)?;
        }
        for (id, n, pay) in vforces {
            self.helper.call(&format!("VFORCE {id} {n}"), Some(&pay), T_CMD)?;
        }
        if !samples.is_empty() {
            let flat: Vec<f32> = samples.iter().flat_map(|p| {
                let l = self.to_lat(*p);
                [l[0] as f32, l[1] as f32, l[2] as f32]
            }).collect();
            self.helper.call(&format!("PROBES {}", samples.len()), Some(&flat), T_CMD)?;
        }
        self.samples = samples;
        Ok(())
    }

    /// One study step from `t0` over `dt`: poses at t0, the lattice over the step, loads and heat flows.
    fn step(&mut self, sim: &mut Sim, mut thermal: Option<&mut crate::thermal_net::Runtime>, t0: f64, dt: f64, field: bool, g: V3) -> Result<(), String> {
        let name = self.comp.clone();
        let ctx = |e: String| if e.starts_with(&name) { e } else { format!("{name}: {e}") };
        // rotor angles of prescribed-speed rotors: integrate over the previous step
        for o in self.objs.iter_mut() {
            if let Some(r) = o.rotor.as_mut()
                && r.shaft.is_none() {
                    let om1 = r.rpm.eval(t0) * PI / 30.0;
                    r.angle += 0.5 * (r.omega + om1) * dt;
                }
        }
        self.place(sim, thermal.as_deref(), t0).map_err(ctx)?;
        // a box that follows an accelerating body is not an inertial frame: the fluid gets the fictitious force −ρ·a
        if self.gforce
            && let Some((b, _)) = self.follow
        {
            let s = sim.body_get(b);
            let mut gf = scale([s[13], s[14], s[15]], -self.dt * self.dt / self.dx);
            if !self.dim3 {
                gf[2] = 0.0;
            }
            if gf.iter().all(|x| x.is_finite()) && norm(sub(gf, self.last_gf)) > 1e-9 {
                self.helper.call(&format!("GFORCE {:e} {:e} {:e}", gf[0], gf[1], gf[2]), None, T_CMD).map_err(ctx)?;
                self.last_gf = gf;
            }
        }
        // far field seen in the box frame
        let u_world = scale(self.dir, self.u_inf.eval(t0 + dt));
        let mut ff = scale(sub(u_world, self.v_frame), self.dt / self.dx);
        if !self.dim3 {
            ff[2] = 0.0;
        }
        if self.has_ff && norm(sub(ff, self.last_ff)) > 1e-7 {
            self.helper.call(&format!("FARFIELD {:e} {:e} {:e}", ff[0], ff[1], ff[2]), None, T_CMD).map_err(ctx)?;
            self.last_ff = ff;
        }
        let target = ((t0 + dt) / self.dt).round().max(0.0) as u64;
        let nsteps = target.saturating_sub(self.steps);
        if nsteps == 0 && !field {
            // buoyancy acts from the start, also before the first lattice step
            let rho = self.rho;
            for o in self.objs.iter_mut().filter(|o| o.rotor.is_none() && norm(o.g) > 0.0) {
                o.apply_loads(sim, rho).map_err(ctx)?;
            }
            return Ok(());
        }
        let r: Reply = self.helper.call(&format!("STEP {nsteps} {} {}", self.revox, field as i32), None, T_STEP).map_err(ctx)?;
        self.steps += nsteps;
        if let Some(f) = r.first("STEP") {
            let ul = f.get(1).and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0);
            if !ul.is_finite() {
                return Err(ctx(format!("the lattice diverged at t = {} s (non-finite flow velocity): use more cells, a smaller lattice velocity or a larger 'Reference speed' (the flow was faster than expected), or a smaller Run Setup step for moving bodies", fmt(t0 + dt))));
            }
            if ul > 0.3 && !self.fast_warned {
                self.fast_warned = true;
                self.warnings.push(format!(
                    "{}: Warning: the flow reached {} m/s at t = {} s, lattice velocity {} (> 0.3, Mach {} on the lattice): compressibility errors grow and the lattice may diverge; raise 'Reference speed' to at least {} m/s",
                    self.comp,
                    fmt(ul * self.dx / self.dt),
                    fmt(t0 + dt),
                    fmt(ul),
                    fmt(ul * 3f64.sqrt()),
                    fmt(ul * self.dx / self.dt)
                ));
            }
            self.umax = ul * self.dx / self.dt;
            self.mlups = f.get(2).and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0);
        }
        // nothing non-finite may reach Chrono or the thermal network
        let bad = |tag: &str| r.all(tag).iter().any(|f| f.iter().skip(1).any(|x| x.parse::<f64>().map(|v| !v.is_finite()).unwrap_or(false)));
        if bad("F") || bad("IBMT") || bad("P") {
            return Err(ctx(format!("the lattice diverged at t = {} s (non-finite loads or probe values): use more cells, a smaller lattice velocity, a smaller Run Setup step or a load relaxation below 1", fmt(t0 + dt))));
        }
        // scales
        let (dx, dtl, rho) = (self.dx, self.dt, self.rho);
        let depth = if self.dim3 { 1.0 } else { self.span / dx };
        let fs = rho * dx.powi(4) / (dtl * dtl) * depth;
        let ts = rho * dx.powi(5) / (dtl * dtl) * depth;
        // heat: the energy the fixed-temperature cells give the fluid per LBM step (temperature × cell volume)
        let qs = self.rho * self.cp * self.t_span * dx.powi(3) / dtl * depth;
        let us = dx / dtl;
        let ps = rho * us * us / 3.0;
        // samples
        let mut sampled = vec![[rho, 0.0, 0.0, 0.0, self.t0]; self.samples.len()];
        for f in r.all("P") {
            let v: Vec<f64> = f.iter().map(|x| x.parse::<f64>().unwrap_or(f64::NAN)).collect();
            if v.len() >= 6 && (v[0] as usize) < sampled.len() {
                let u = add(scale([v[2], v[3], v[4]], us), self.v_frame);
                sampled[v[0] as usize] = [ps * (v[1] - 1.0), u[0], u[1], u[2], self.t0 + (v[5] - 1.0) * self.t_span];
            }
        }
        self.sampled = sampled;
        // forces
        let mut fmap: HashMap<u8, [f64; 7]> = HashMap::new();
        for f in r.all("F") {
            let v: Vec<f64> = f.iter().map(|x| x.parse::<f64>().unwrap_or(0.0)).collect();
            if v.len() >= 8 {
                fmap.insert(v[0] as u8, [v[1], v[2], v[3], v[4], v[5], v[6], v[7]]);
            }
        }
        // immersed boundary marker sets: totals (force, torque about the moving reference point) and marker forces
        let mut ibmt: HashMap<u8, [f64; 6]> = HashMap::new();
        for f in r.all("IBMT") {
            let v: Vec<f64> = f.iter().map(|x| x.parse::<f64>().unwrap_or(0.0)).collect();
            if v.len() >= 7 {
                ibmt.insert(v[0] as u8, [v[1], v[2], v[3], v[4], v[5], v[6]]);
            }
        }
        let ibmf: HashMap<u8, Vec<f32>> = r.ibm.iter().filter_map(|(f, b)| Some((f.first()?.parse::<u8>().ok()?, helper::f32s(b)))).collect();
        if ibmf.values().any(|v| v.iter().any(|x| !x.is_finite())) {
            return Err(ctx(format!("the lattice diverged at t = {} s (non-finite immersed boundary loads): use a load relaxation below 1, a smaller Run Setup step or more cells", fmt(t0 + dt))));
        }
        let u_rel = sub(u_world, self.v_frame);
        self.u_rel = u_rel;
        let u_mag = norm(u_rel);
        let flow_dir = if u_mag > 1e-9 { scale(u_rel, 1.0 / u_mag) } else { self.dir };
        let up = if norm(g) > 0.0 { unit(scale(g, -1.0)) } else { [0.0, 0.0, 1.0] };
        let lift_dir = if self.dim3 { unit(sub(up, scale(flow_dir, dot(up, flow_dir)))) } else { [-flow_dir[1], flow_dir[0], 0.0] };
        let pr = self.nu * self.rho * self.cp / self.k;
        let alpha = self.k / (self.rho * self.cp);
        // bounding spheres of the objects (approach-flow samples inside them may be solid)
        // (actuator disks are not solid)
        let others: Vec<(u8, V3, f64)> = self.objs.iter().map(|o| (o.id, o.c, if o.rotor.as_ref().is_some_and(|r| r.act.is_some()) { 0.0 } else { o.reach })).collect();
        // the helper reports the mean force over the LBM steps of the call, which span nsteps·Δt_LBM, not the study step:
        // a re-voxelized moving object gets impulses at its re-placements, so its mean force differs strongly between calls
        // of 4 and 5 steps, and holding it over the study step would bias the momentum it receives (by +6 % for a cylinder
        // re-voxelized every 4 steps at 4.8 LBM steps per study step). Its load is the lattice impulse of the call spread
        // over the study step instead. (Steps shorter than an LBM step keep the held mean.)
        let k_mom = if dt >= dtl { nsteps as f64 * dtl / dt } else { 1.0 };
        let vf = self.v_frame;
        for o in self.objs.iter_mut() {
            if let Some(r) = o.rotor.as_mut()
                && let Some(a) = r.act.as_mut() {
                // blade element theory with the inflow the lattice has at the disk
                let axis = qrot(qmul(o.body_q, o.q_off), [0.0, 0.0, 1.0]);
                let spin = scale(axis, r.sense);
                let (e1, e2) = perp(axis);
                let nb = a.r.len();
                let rt = a.r[nb - 1] + 0.5 * a.dr[nb - 1];
                let (mut t_sum, mut tau, mut vin, mut a_sum) = (0.0, 0.0, 0.0, 0.0);
                for i in 0..nb {
                    let ri = a.r[i];
                    let (mut ua, mut ut, mut cnt) = (0.0, 0.0, 0.0);
                    for k in 0..a.n_az {
                        let Some(sm) = self.sampled.get(a.s0 + i * a.n_az + k) else { continue };
                        let th = 2.0 * PI * k as f64 / a.n_az as f64;
                        let eth = cross(spin, add(scale(e1, th.cos()), scale(e2, th.sin())));
                        let u = sub([sm[1], sm[2], sm[3]], o.v);
                        ua += dot(u, axis);
                        ut += dot(u, eth);
                        cnt += 1.0;
                    }
                    if cnt > 0.0 {
                        ua /= cnt;
                        ut /= cnt;
                    }
                    // inflow through the disk (against the thrust) and the blade speed relative to the swirl
                    let v_a = -ua;
                    let v_t = r.omega * ri - ut;
                    let w2 = v_a * v_a + v_t * v_t;
                    let (thr, ft) = if w2 > 1e-12 {
                        let wm = w2.sqrt();
                        let phi = v_a.atan2(v_t);
                        let (c_l, c_d) = polar(a.beta[i] - phi);
                        // relative wind and lift direction in (tangential, axial) components
                        let (wt, wa) = (-v_t / wm, -v_a / wm);
                        let (lt, la) = (wa, -wt);
                        let ex = (-(r.blades as f64) * (rt - ri) / (2.0 * ri * phi.sin().abs().max(0.02))).exp();
                        let f_tip = 2.0 / PI * ex.clamp(0.0, 1.0).acos();
                        let qd = 0.5 * self.rho * w2 * a.chord[i] * a.dr[i] * r.blades as f64 * f_tip;
                        (qd * (c_l * la + c_d * wa), qd * (c_l * lt + c_d * wt))
                    } else {
                        (0.0, 0.0)
                    };
                    // under-relaxed: the lattice answers the loads one exchange later
                    a.thrust[i] = 0.5 * (a.thrust[i] + thr);
                    a.ftan[i] = 0.5 * (a.ftan[i] + ft);
                    t_sum += a.thrust[i];
                    tau += a.ftan[i] * ri;
                    // area-weighted mean inflow
                    vin += v_a * ri * a.dr[i];
                    a_sum += ri * a.dr[i];
                }
                a.v_in = vin / a_sum.max(1e-30);
                o.f = scale(axis, t_sum);
                o.tq = scale(spin, tau);
            }
            if let Some(v) = fmap.get(&o.id) {
                let km = if o.ibm.is_none() && (norm(sub(o.v, vf)) > 0.0 || norm(o.w) > 0.0) { k_mom } else { 1.0 };
                o.f = scale([v[0], v[1], v[2]], fs * km);
                o.tq = scale([v[3], v[4], v[5]], ts * km);
                if !self.dim3 {
                    o.f[2] = 0.0;
                    o.tq = [0.0, 0.0, o.tq[2]];
                }
                o.q_heat = v[6] * qs;
            }
            let mut ib_corr = ([0.0; 3], [0.0; 3]);
            if let Some(ib) = o.ibm.as_mut() {
                if let Some(v) = ibmt.get(&o.id) {
                    o.f = scale([v[0], v[1], v[2]], fs);
                    o.tq = scale([v[3], v[4], v[5]], ts);
                    if !self.dim3 {
                        o.f[2] = 0.0;
                        o.tq = [0.0, 0.0, o.tq[2]];
                    }
                }
                if let Some(mf) = ibmf.get(&o.id)
                    && mf.len() == 5 * ib.m.len() {
                    // marker forces come in the frame of the upload (material directions): turned on by half the
                    // study step, the mean orientation of the structure during the coming Chrono step
                    let half = scale(o.w, 0.5 * dt);
                    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
                    for k in 0..ib.m.len() {
                        let mut fk = scale([mf[5 * k] as f64, mf[5 * k + 1] as f64, mf[5 * k + 2] as f64], fs);
                        if !self.dim3 {
                            fk[2] = 0.0;
                        }
                        ib.force[k] = rotv(half, fk);
                        // surface pressure from the probes off the surface (shells: + side minus − side)
                        ib.press_m[k] = if norm(ib.m.normal[k]) > 0.0 {
                            let pp = mf[5 * k + 3] as f64;
                            let pm = if ib.mode & 2 != 0 { mf[5 * k + 4] as f64 } else { 0.0 };
                            ps * (pp - pm)
                        } else {
                            f64::NAN
                        };
                        if ib.press_m[k].is_finite() {
                            lo = lo.min(ib.press_m[k]);
                            hi = hi.max(ib.press_m[k]);
                        }
                    }
                    ib.p_range = if lo <= hi { (lo, hi) } else { (0.0, 0.0) };
                }
                // the markers also accelerate the fluid enclosed by a closed surface with the body: its momentum rate
                // ρ_f·d/dt ∫u dV (rigid motion of the reference point) goes back into the fluid loads
                let (a, al) = match ib.prev {
                    Some((v0, w0)) if dt > 0.0 => (scale(sub(o.v, v0), 1.0 / dt), scale(sub(o.w, w0), 1.0 / dt)),
                    _ => ([0.0; 3], [0.0; 3]),
                };
                ib.prev = Some((o.v, o.w));
                if let Some((vv, cl, jl)) = ib.vol {
                    let r = qrot(o.q, cl);
                    let ac = add(add(a, cross(al, r)), cross(o.w, cross(o.w, r)));
                    let mut fc = scale(ac, rho * vv);
                    // inertia tensor of the enclosed fluid, absolute frame: R J Rᵀ
                    let jw = |x: V3| -> V3 {
                        let xl = qrot(qconj(o.q), x);
                        let y = [0, 1, 2].map(|i| jl[i][0] * xl[0] + jl[i][1] * xl[1] + jl[i][2] * xl[2]);
                        scale(qrot(o.q, y), rho)
                    };
                    let mut tc = add(cross(r, fc), add(jw(al), cross(o.w, jw(o.w))));
                    if !self.dim3 {
                        fc[2] = 0.0;
                        tc = [0.0, 0.0, tc[2]];
                    }
                    o.f = add(o.f, fc);
                    o.tq = add(o.tq, tc);
                    ib_corr = (fc, tc);
                }
            }
            // nodal loads of an FE part: the marker forces (detailed) or the resultant spread over the nodes
            if let Some(fx) = o.flex.as_mut() {
                let (target, torque) = match &o.ibm {
                    Some(ib) => {
                        let mut f = fx.gather(&ib.m, &ib.force);
                        for (a, b) in f.iter_mut().zip(fx.distribute(ib_corr.0, ib_corr.1)) {
                            *a = add(*a, b);
                        }
                        (f, fx.gather_torque(&ib.m, &ib.force))
                    }
                    None => (fx.distribute(o.f, o.tq), vec![[0.0; 3]; fx.nodes.len()]),
                };
                for (a, b) in fx.f_nodes.iter_mut().zip(&target) {
                    *a = add(scale(*b, o.relax), scale(*a, 1.0 - o.relax));
                }
                for (a, b) in fx.t_nodes.iter_mut().zip(&torque) {
                    *a = add(scale(*b, o.relax), scale(*a, 1.0 - o.relax));
                }
                if let Some(ib) = o.ibm.as_mut() {
                    ib.press = fx.node_pressure(&ib.m, &ib.press_m);
                }
            }
            o.drag = dot(o.f, flow_dir);
            o.lift = dot(o.f, lift_dir);
            // loads on Chrono
            if let Some(r) = o.rotor.as_mut() {
                let axis = qrot(qmul(o.body_q, o.q_off), [0.0, 0.0, 1.0]);
                let spin = scale(axis, r.sense);
                let tau_spin = dot(o.tq, spin);
                r.thrust = dot(o.f, axis);
                r.torque = -tau_spin;
                r.side = norm(sub(o.f, scale(axis, r.thrust)));
                if let Some((_, item)) = r.shaft {
                    sim.shaft_torque_set(item, tau_spin);
                }
                if let Some(fns) = o.loads {
                    // with a shaft the torque about the axis goes to the shaft (its drive reacts on its own housing);
                    // with a prescribed speed the (implicit) drive sits on the mount, which takes the whole torque:
                    // the yaw reaction of the rotor
                    let tq_perp = if r.shaft.is_some() { sub(o.tq, scale(spin, tau_spin)) } else { o.tq };
                    let tq_ref = add(tq_perp, cross(sub(o.c, o.body_pos), o.f));
                    let (fl, tl) = (qrot(qconj(o.body_q), o.f), qrot(qconj(o.body_q), tq_ref));
                    for k in 0..3 {
                        sim.function_set_const(fns[k], fl[k]);
                        sim.function_set_const(fns[3 + k], tl[k]);
                    }
                }
                // tonal noise at the microphone
                let p = acoustic::gutin(r.blades, r.omega, r.radius, r.thrust, r.torque, r.mic_dist, r.mic_theta, r.c0, r.harmonics);
                let phase = r.angle;
                r.p_sig = p.iter().enumerate().map(|(m, a)| 2f64.sqrt() * a * ((m + 1) as f64 * r.blades as f64 * phase).cos()).sum();
                r.noise = p;
            } else {
                if o.loads.is_some() {
                    o.f_app = add(scale(o.f, o.relax), scale(o.f_app, 1.0 - o.relax));
                    o.tq_app = add(scale(o.tq, o.relax), scale(o.tq_app, 1.0 - o.relax));
                }
                o.apply_loads(sim, self.rho).map_err(ctx)?;
            }
            // heat
            if o.heat != HeatMode::None {
                let th = thermal.as_deref_mut();
                let tw = match (o.heat_ext, th.as_deref()) {
                    (Some(i), Some(t)) => t.ext_temp(i),
                    _ => o.t_wall_fn.eval(t0 + dt),
                };
                o.t_wall = tw;
                match o.heat {
                    HeatMode::Corr => {
                        // samples in the fluid: inside the box (a cell from its faces) and outside the other objects
                        let (a, n) = o.samples;
                        let hi = add(self.lo, [self.n[0] as f64 * self.dx, self.n[1] as f64 * self.dx, self.n[2] as f64 * self.dx]);
                        let id = o.id;
                        let ok = |p: V3| -> bool {
                            let dims = if self.dim3 { 3 } else { 2 };
                            (0..dims).all(|k| p[k] > self.lo[k] + self.dx && p[k] < hi[k] - self.dx) && others.iter().all(|(oid, oc, orr)| {
                                    let mut d = sub(p, *oc);
                                    if !self.dim3 {
                                        d[2] = 0.0;
                                    }
                                    *oid == id || norm(d) > *orr
                                })
                        };
                        let pick: Vec<(V3, [f64; 5])> =
                            (a..(a + n).min(self.sampled.len()).min(self.samples.len())).filter(|k| ok(self.samples[*k])).map(|k| (self.samples[k], self.sampled[k])).collect();
                        let ring = ring_dirs(self.dim3).len().min(n);
                        let far = n.saturating_sub(ring + 1);
                        let rel_u = |s: &[f64; 5]| sub([s[1], s[2], s[3]], o.v);
                        // local flow direction: vector mean of the ring (next step's upstream points)
                        let mut um = [0.0; 3];
                        for k in a..(a + ring).min(self.sampled.len()) {
                            if ok(self.samples[k]) {
                                um = add(um, rel_u(&self.sampled[k]));
                            }
                        }
                        if !self.dim3 {
                            um[2] = 0.0;
                        }
                        if norm(um) > 1e-9 {
                            o.flow_dir = unit(um);
                        }
                        // approach flow: the mean over the far upstream points (one characteristic length off), else the
                        // upstream point two cells off, else the mean of the ring
                        let valid = |k: usize| k < self.sampled.len() && k < self.samples.len() && ok(self.samples[k]);
                        let far_pts: Vec<[f64; 5]> = (a + ring..a + ring + far).filter(|k| valid(*k)).map(|k| self.sampled[k]).collect();
                        let near = a + ring + far;
                        let cnt = pick.len().max(1) as f64;
                        let (u_app, t_app) = if !far_pts.is_empty() {
                            let nf = far_pts.len() as f64;
                            // the component along the flow (a fan jet's swirl does not reach the surface)
                            (far_pts.iter().map(|s| dot(rel_u(s), o.flow_dir).max(0.0)).sum::<f64>() / nf, far_pts.iter().map(|s| s[4]).sum::<f64>() / nf)
                        } else if valid(near) {
                            let s = self.sampled[near];
                            (norm(rel_u(&s)), s[4])
                        } else {
                            (pick.iter().map(|(_, s)| norm(rel_u(s))).sum::<f64>() / cnt, if pick.is_empty() { self.t0 } else { pick.iter().map(|(_, s)| s[4]).sum::<f64>() / cnt })
                        };
                        o.u_app = u_app;
                        let t_f = if self.thermal { t_app } else { self.t0 };
                        let l = o.l_char.max(1e-6);
                        let re = o.u_app * l / self.nu;
                        let ra = norm(o.g) * self.beta * (tw - t_f).abs() * l.powi(3) / (self.nu * alpha);
                        let nu_nat = nusselt_natural(o.corr, ra, pr);
                        let nu_f = nusselt(o.corr, re, pr);
                        o.h = self.k / l * nu_f.max(nu_nat);
                        let g_ha = o.h * o.area;
                        o.q_heat = g_ha * (tw - t_f);
                        if let (Some(i), Some(t)) = (o.heat_ext, th) {
                            t.ext_set(i, g_ha, t_f, 0.0);
                        }
                    }
                    HeatMode::Resolved => {
                        o.h = if (tw - self.t0).abs() > 1e-9 && o.area > 0.0 { o.q_heat / (o.area * (tw - self.t0)) } else { 0.0 };
                        if let (Some(i), Some(t)) = (o.heat_ext, th) {
                            t.ext_set(i, 0.0, tw, o.q_heat);
                        }
                    }
                    HeatMode::None => {}
                }
            }
        }
        // probes
        for p in self.probes.iter_mut() {
            let Some(s) = self.sampled.get(p.idx).copied() else { continue };
            let mean = p.p_mean.get_or_insert(s[0]);
            let a = dt / (p.tau + dt);
            *mean += a * (s[0] - *mean);
            let sp = (s[1] * s[1] + s[2] * s[2] + s[3] * s[3]).sqrt();
            p.vals = [s[1], s[2], s[3], sp, s[0], s[0] - *mean, s[4]];
        }
        for i in 0..self.probes.len() {
            if let Some(j) = self.probes[i].reference {
                let (a, b) = (self.probes[i].vals, self.probes[j].vals);
                self.probes[i].diff = [a[4] - b[4] + self.probes[i].dp_hydro, a[6] - b[6]];
            }
        }
        // field frame
        if let Some(b) = r.payload.as_ref() {
            let v = helper::f32s(b);
            let dims = r.first("FIELD").map(|f| (f.first().and_then(|x| x.parse::<usize>().ok()).unwrap_or(0), f.get(1).and_then(|x| x.parse::<usize>().ok()).unwrap_or(0))).unwrap_or((0, 0));
            let (w, h) = dims;
            let np = w * h;
            if np > 0 && v.len() >= 6 * np {
                let (n_, ha, va) = self.plane;
                let vf = self.v_frame;
                let usf = us as f32;
                let plane = |k: usize| &v[k * np..(k + 1) * np];
                let frame = FieldFrame {
                    t: t0 + dt,
                    w,
                    h,
                    origin: [self.lo[ha], self.lo[va]],
                    ua: plane(0).iter().map(|x| x * usf + vf[ha] as f32).collect(),
                    ub: plane(1).iter().map(|x| x * usf + vf[va] as f32).collect(),
                    un: if self.dim3 { plane(2).iter().map(|x| x * usf + vf[n_] as f32).collect() } else { vec![] },
                    p: plane(3).iter().map(|x| ((*x as f64 - 1.0) * ps) as f32).collect(),
                    temp: if self.thermal { plane(4).iter().map(|x| (self.t0 + (*x as f64 - 1.0) * self.t_span) as f32).collect() } else { vec![] },
                    solid: plane(5).iter().map(|x| (x.clamp(0.0, 1.0) * 255.0).round() as u8).collect(),
                    lo_n: self.lo[n_],
                    vol: self.vol.and_then(|vn| {
                        let dims = r.first("VOLUME")?;
                        let got: Vec<usize> = dims.iter().take(3).filter_map(|x| x.parse().ok()).collect();
                        let nv = vn[0] * vn[1] * vn[2];
                        let b = r.more.first()?;
                        let v = helper::f32s(b);
                        if got != vn || v.len() < 6 * nv {
                            return None;
                        }
                        let ch = |k: usize| &v[k * nv..(k + 1) * nv];
                        let vel = |k: usize| QField::new(&ch(k).iter().map(|x| x * usf + vf[k] as f32).collect::<Vec<f32>>());
                        Some(Box::new(VolFrame {
                            n: vn,
                            ux: vel(0),
                            uy: vel(1),
                            uz: vel(2),
                            p: QField::new(&ch(3).iter().map(|x| ((*x as f64 - 1.0) * ps) as f32).collect::<Vec<f32>>()),
                            temp: if self.thermal { QField::new(&ch(4).iter().map(|x| (self.t0 + (*x as f64 - 1.0) * self.t_span) as f32).collect::<Vec<f32>>()) } else { QField::default() },
                            solid: ch(5).iter().map(|x| (x.clamp(0.0, 1.0) * 255.0).round() as u8).collect(),
                        }))
                    }),
                    surf_p: self.objs.iter().filter_map(|o| o.ibm.as_ref().filter(|ib| ib.viz.is_some())).map(|ib| SurfFrame { p: ib.press.iter().map(|x| if x.is_finite() { *x as f32 } else { 0.0 }).collect() }).collect(),
                    poses: self
                        .objs
                        .iter()
                        .map(|o| {
                            // a 2D lattice: the object in the plane, turned about z only (as the lattice sees it)
                            let (c, q) = if self.dim3 { (o.c, o.q) } else { ([o.c[0], o.c[1], self.lo[2] + 0.5 * self.dx], qaxis([0.0, 0.0, 1.0], yaw(o.q))) };
                            [c[0] as f32, c[1] as f32, c[2] as f32, q[0] as f32, q[1] as f32, q[2] as f32, q[3] as f32]
                        })
                        .collect(),
                };
                self.viz.frames.push(frame);
            }
        }
        Ok(())
    }
}

impl CfdRt {
    /// Channel names, units and present values, in a fixed order.
    fn values(&self) -> Vec<(String, String, &'static str, f64)> {
        let mut v = vec![];
        let mut put = |c: &str, n: &str, u: &'static str, x: f64| v.push((c.to_string(), n.to_string(), u, x));
        for d in &self.domains {
            put(&d.comp, "max. flow speed", "m/s", d.umax);
            put(&d.comp, "max. lattice velocity", "-", d.umax * d.dt / d.dx);
            put(&d.comp, "LBM time steps", "-", d.steps as f64);
            put(&d.comp, "performance", "MLUPs", d.mlups);
            for o in &d.objs {
                if let Some(r) = &o.rotor {
                    let n = r.omega.abs() / (2.0 * PI);
                    let dia = 2.0 * r.radius;
                    let axis = qrot(qmul(o.body_q, o.q_off), [0.0, 0.0, 1.0]);
                    // axial flight speed: far field towards the rotor (opposite to the thrust axis)
                    let v_ax = -dot(d.u_rel, axis);
                    let power = r.torque * r.omega.abs();
                    let (ct, cpw, j) = if n > 1e-6 { (r.thrust / (d.rho * n * n * dia.powi(4)), power / (d.rho * n.powi(3) * dia.powi(5)), v_ax / (n * dia)) } else { (0.0, 0.0, 0.0) };
                    let eta = if power.abs() > 1e-9 { r.thrust * v_ax / power } else { 0.0 };
                    let fm = if power > 1e-9 && r.thrust > 0.0 { r.thrust.powf(1.5) / (power * (2.0 * d.rho * PI * r.radius * r.radius).sqrt()) } else { 0.0 };
                    put(&o.comp, "thrust", "N", r.thrust);
                    put(&o.comp, "torque", "N·m", r.torque);
                    put(&o.comp, "power", "W", power);
                    put(&o.comp, "speed", "rpm", r.omega * 30.0 / PI);
                    put(&o.comp, "thrust coefficient C_T", "-", ct);
                    put(&o.comp, "power coefficient C_P", "-", cpw);
                    put(&o.comp, "advance ratio J", "-", j);
                    put(&o.comp, "propulsive efficiency", "-", eta);
                    put(&o.comp, "figure of merit", "-", fm);
                    put(&o.comp, "side force", "N", r.side);
                    if let Some(a) = &r.act {
                        put(&o.comp, "disk inflow velocity", "m/s", a.v_in);
                    }
                    put(&o.comp, "sound pressure", "Pa", r.p_sig);
                    for (m, p) in r.noise.iter().enumerate() {
                        v_push_spl(&mut put, &o.comp, m, *p);
                    }
                    put(&o.comp, "tonal OASPL", "dB", acoustic::oaspl(&r.noise));
                } else {
                    for (k, a) in ["x", "y", "z"].iter().enumerate() {
                        put(&o.comp, &format!("force {a}"), "N", o.f[k]);
                    }
                    put(&o.comp, "force magnitude", "N", norm(o.f));
                    for (k, a) in ["x", "y", "z"].iter().enumerate() {
                        put(&o.comp, &format!("torque {a}"), "N·m", o.tq[k]);
                    }
                    if norm(o.g) > 0.0 {
                        for (k, a) in ["x", "y", "z"].iter().enumerate() {
                            put(&o.comp, &format!("buoyancy {a}"), "N", o.f_buoy[k]);
                        }
                    }
                    put(&o.comp, "drag", "N", o.drag);
                    put(&o.comp, "lift", "N", o.lift);
                    let u = norm(d.u_rel);
                    let qa = 0.5 * d.rho * u * u * o.a_ref;
                    put(&o.comp, "drag coefficient C_d", "-", if qa > 1e-12 { o.drag / qa } else { 0.0 });
                    put(&o.comp, "lift coefficient C_l", "-", if qa > 1e-12 { o.lift / qa } else { 0.0 });
                    // aerodynamic efficiency; 0 while the drag is still negligible (start-up, no approach flow)
                    put(&o.comp, "lift/drag ratio L/D", "-", if o.drag.abs() > 1e-9 * (1.0 + o.lift.abs()) { o.lift / o.drag } else { 0.0 });
                    if !d.dim3 {
                        // pitching moment about z at the reference point, reference length: the characteristic length
                        put(&o.comp, "moment coefficient C_m", "-", if qa > 1e-12 { o.tq[2] / (qa * o.l_char.max(1e-9)) } else { 0.0 });
                    }
                    if let Some(ib) = &o.ibm {
                        put(&o.comp, "max. surface pressure", "Pa", ib.p_range.1);
                        put(&o.comp, "min. surface pressure", "Pa", ib.p_range.0);
                        let q_dyn = 0.5 * d.rho * u * u;
                        put(&o.comp, "min. pressure coefficient C_p", "-", if q_dyn > 1e-12 { ib.p_range.0 / q_dyn } else { 0.0 });
                    }
                    if let Some(fx) = &o.flex {
                        let (el, mx) = fx.deformation();
                        put(&o.comp, "elastic deformation (mean)", "m", el);
                        put(&o.comp, "max. displacement", "m", mx);
                        let fa: f64 = fx.f_nodes.iter().map(|f| norm(*f)).fold(0.0, f64::max);
                        put(&o.comp, "max. nodal fluid load", "N", fa);
                    }
                    if o.heat != HeatMode::None {
                        put(&o.comp, "heat flow", "W", o.q_heat);
                        put(&o.comp, "film coefficient h", "W/(m²·K)", o.h);
                        put(&o.comp, "Nusselt number h·L/k", "-", o.h * o.l_char / d.k);
                        put(&o.comp, "wall temperature", "K", o.t_wall);
                        if o.heat == HeatMode::Corr {
                            put(&o.comp, "approach speed", "m/s", o.u_app);
                        }
                    }
                }
            }
            for p in &d.probes {
                put(&p.comp, "velocity x", "m/s", p.vals[0]);
                put(&p.comp, "velocity y", "m/s", p.vals[1]);
                put(&p.comp, "velocity z", "m/s", p.vals[2]);
                put(&p.comp, "speed", "m/s", p.vals[3]);
                put(&p.comp, "gauge pressure", "Pa", p.vals[4]);
                put(&p.comp, "sound pressure", "Pa", p.vals[5]);
                if d.thermal {
                    put(&p.comp, "temperature", "K", p.vals[6]);
                }
                if p.reference.is_some() {
                    put(&p.comp, "pressure difference", "Pa", p.diff[0]);
                    if d.thermal {
                        put(&p.comp, "temperature difference", "K", p.diff[1]);
                    }
                }
            }
        }
        v
    }

    /// One study step of every domain (before the Chrono step).
    pub fn step(&mut self, sim: &mut Sim, mut thermal: Option<&mut crate::thermal_net::Runtime>, t0: f64, dt: f64) -> Result<(), String> {
        let field = std::mem::take(&mut self.want_field);
        for d in self.domains.iter_mut() {
            d.step(sim, thermal.as_deref_mut(), t0, dt, field, self.g)?;
        }
        if t0 + dt >= 0.5 * self.t_end {
            for d in self.domains.iter_mut() {
                let u = norm(d.u_rel);
                for o in d.objs.iter_mut().filter(|o| o.rotor.is_none()) {
                    o.lift_hist.push((t0 + dt, o.lift));
                    o.u_sum += u;
                }
            }
        }
        let vals = self.values();
        self.out = vals.iter().map(|x| x.3).collect();
        if t0 + dt >= 0.5 * self.t_end {
            for m in self.means.iter_mut() {
                if let Some(x) = vals.iter().find(|x| x.0 == m.0 && x.1 == m.1) {
                    m.3 += x.3;
                    m.4 += 1.0;
                }
            }
        }
        Ok(())
    }

    /// Field frames of the run (taken once, at the end).
    pub fn viz(&mut self) -> Option<CfdViz> {
        let domains: Vec<DomainViz> = self.domains.iter_mut().map(|d| std::mem::take(&mut d.viz)).collect();
        if domains.is_empty() { None } else { Some(CfdViz { domains }) }
    }

    /// Scalar results: means over the second half of the run.
    pub fn metrics(&self, out: &mut Vec<(String, String, f64, String)>) {
        // Strouhal number of the lift oscillation: frequency from the upward mean crossings over the second half
        for o in self.domains.iter().flat_map(|d| d.objs.iter()) {
            let h = &o.lift_hist;
            if h.len() < 8 {
                continue;
            }
            let mean = h.iter().map(|x| x.1).sum::<f64>() / h.len() as f64;
            let rms = (h.iter().map(|x| (x.1 - mean).powi(2)).sum::<f64>() / h.len() as f64).sqrt();
            // a lift oscillation, not the step-to-step jitter of a re-voxelized body or a steady wake: a moving average over
            // 5 samples, upward crossings with a hysteresis of half the rms
            let sm: Vec<(f64, f64)> = (0..h.len()).map(|i| {
                let (lo, hi) = (i.saturating_sub(2), (i + 3).min(h.len()));
                (h[i].0, h[lo..hi].iter().map(|x| x.1).sum::<f64>() / (hi - lo) as f64 - mean)
            }).collect();
            let rms_s = (sm.iter().map(|x| x.1 * x.1).sum::<f64>() / sm.len() as f64).sqrt();
            if rms_s <= 1e-12 || rms_s < 0.5 * rms {
                continue;
            }
            let hy = 0.5 * rms_s;
            let (mut armed, mut ups) = (false, vec![]);
            for w in sm.windows(2) {
                if w[0].1 < -hy {
                    armed = true;
                }
                if armed && w[0].1 < 0.0 && w[1].1 >= 0.0 {
                    ups.push(w[0].0 + (w[1].0 - w[0].0) * (-w[0].1) / (w[1].1 - w[0].1));
                    armed = false;
                }
            }
            if ups.len() >= 3 {
                let f = (ups.len() - 1) as f64 / (ups[ups.len() - 1] - ups[0]);
                let u = o.u_sum / h.len() as f64;
                out.push((o.comp.clone(), "lift frequency (second half)".into(), f, "Hz".into()));
                if u > 1e-9 {
                    out.push((o.comp.clone(), "Strouhal number f·L/U∞".into(), f * o.l_char / u, "-".into()));
                }
            }
        }
        for (c, n, u, s, k) in &self.means {
            if *k > 0.0 {
                out.push((c.clone(), format!("mean {n} (second half)"), s / k, u.clone()));
            }
        }
        // lift/drag ratio of the means (not the mean of the instantaneous ratio, which a drag crossing zero spoils)
        for o in self.domains.iter().flat_map(|d| d.objs.iter()).filter(|o| o.rotor.is_none()) {
            let mean = |n: &str| self.means.iter().find(|m| m.0 == o.comp && m.1 == n && m.4 > 0.0).map(|m| m.3 / m.4);
            if let (Some(l), Some(dr)) = (mean("lift"), mean("drag"))
                && dr.abs() > 1e-12
            {
                out.push((o.comp.clone(), "mean lift/drag ratio L/D (second half)".into(), l / dr, "-".into()));
            }
        }
    }

    /// FluidX3D console lines printed since the last call (run log).
    pub fn take_console(&mut self) -> Vec<String> {
        let mut v: Vec<String> = self.domains.iter_mut().flat_map(|d| std::mem::take(&mut d.warnings)).collect();
        v.extend(self.domains.iter().flat_map(|d| d.helper.take_console().into_iter().map(move |l| format!("{}: {l}", d.comp))));
        v
    }
}

fn v_push_spl(put: &mut impl FnMut(&str, &str, &'static str, f64), comp: &str, m: usize, p: f64) {
    put(comp, &format!("SPL BPF{}", m + 1), "dB", acoustic::spl(p));
}

impl crate::assemble::Built {
    /// Advances the CFD domains over a study step (after the gas network, before the Chrono step).
    pub(crate) fn cfd_step(&mut self, t0: f64, dt: f64) -> Result<(), String> {
        if let Some(c) = self.cfd.as_mut() {
            c.step(&mut self.sim, self.thermal.as_mut(), t0, dt)?;
        }
        Ok(())
    }
}

// ----------------------------------------------------------------------------------- model checks

/// OpenCL devices the FluidX3D helper finds (asked once per process; None: no helper or it failed).
fn device_list() -> &'static Option<Vec<(i32, u64, bool, String)>> {
    static DEVICES: std::sync::OnceLock<Option<Vec<(i32, u64, bool, String)>>> = std::sync::OnceLock::new();
    DEVICES.get_or_init(|| helper::devices().ok())
}

/// Whether the body port of component `id` is wired to a shell part.
fn peers_are_shell(p: &Project, id: u32) -> bool {
    p.connections.iter().any(|x| {
        let other = if x.a.comp == id && x.a.port == "body" {
            x.b.comp
        } else if x.b.comp == id && x.b.port == "body" {
            x.a.comp
        } else {
            return false;
        };
        p.comp(other).is_some_and(|c| matches!(c.kind.as_str(), "fe_shell" | "plate"))
    })
}

pub fn validate(p: &Project, out: &mut Vec<Issue>) {
    let err = |out: &mut Vec<Issue>, c: u32, m: String| out.push(Issue { error: true, comp: Some(c), conn: None, msg: m });
    let warn = |out: &mut Vec<Issue>, c: u32, m: String| out.push(Issue { error: false, comp: Some(c), conn: None, msg: m });
    let comps: Vec<&crate::model::Component> = p.components.iter().filter(|c| is_cfd(&c.kind)).collect();
    if comps.is_empty() {
        return;
    }
    let wired = |id: u32, port: &str| p.connections.iter().any(|c| (c.a.comp == id && c.a.port == port) || (c.b.comp == id && c.b.port == port));
    let get = |c: &crate::model::Component, k: &str| -> String {
        match c.params.get(k) {
            Some(crate::model::Value::Choice(s)) | Some(crate::model::Value::Text(s)) => s.clone(),
            Some(crate::model::Value::Bool(b)) => b.to_string(),
            _ => match crate::library::def(&c.kind).and_then(|d| d.param(k)).map(|x| x.default.clone()) {
                Some(crate::model::Value::Choice(s)) | Some(crate::model::Value::Text(s)) => s,
                Some(crate::model::Value::Bool(b)) => b.to_string(),
                _ => String::new(),
            },
        }
    };
    for c in &comps {
        if c.kind == "cfd_domain" {
            if p.study.kind != StudyKind::Transient {
                warn(out, c.id, "CFD runs in the Transient study only: the domain is ignored in this study".into());
            }
            let dim3 = get(c, "dim") == DIMS[1];
            let thermal = get(c, "thermal") == "true";
            if helper::locate(helper::variant(dim3, thermal)).is_none() {
                warn(out, c.id, format!("the FluidX3D CFD helper '{}' is not installed (scripts/build_fluidx3d.sh); the run will fail", helper::variant(dim3, thermal)));
            } else if p.study.kind == StudyKind::Transient {
                match device_list() {
                    None => {}
                    Some(devs) if devs.is_empty() => warn(
                        out,
                        c.id,
                        "no OpenCL device found: the CFD run will fail. Install the GPU driver (NVIDIA / AMD / Intel), or a CPU OpenCL runtime (PoCL, Intel CPU runtime); 'omp-cli cfd-devices' lists what the helper finds".into(),
                    ),
                    Some(devs) => {
                        // lattice memory: DDFs, density, velocity, flags and force field (+ temperature DDFs and field)
                        let dp = P { comp: c, project: p, case: 0 };
                        if let (Ok(size), Ok(cells)) = (dp.vec3("size"), dp.int("cells")) {
                            let longest = if dim3 { size[0].max(size[1]).max(size[2]) } else { size[0].max(size[1]) };
                            let dx = longest / cells.max(8) as f64;
                            let n = |s: f64| (s / dx).round().max(4.0);
                            let count = n(size[0]) * n(size[1]) * if dim3 { n(size[2]) } else { 1.0 };
                            let bytes = count * (if dim3 { 67.0 } else { 65.0 } + if thermal { 32.0 } else { 0.0 });
                            let want = dp.int("device").unwrap_or(-1);
                            let dev = devs.iter().find(|d| d.0 == want as i32).or_else(|| devs.iter().max_by_key(|d| d.1));
                            if let Some(d) = dev
                                && bytes > 0.9 * d.1 as f64 * 1048576.0
                            {
                                warn(
                                    out,
                                    c.id,
                                    format!(
                                        "the lattice of {} M cells needs about {} MB, more than the {} MB of '{}': reduce 'Cells along the longest side' (memory grows with its cube in 3D) or the box size",
                                        fmt(count / 1e6),
                                        fmt((bytes / 1048576.0).round()),
                                        d.1,
                                        d.3
                                    ),
                                );
                            }
                        }
                    }
                }
            }
            if !p.connections.iter().any(|x| (x.a.comp == c.id && x.a.port == "objects") || (x.b.comp == c.id && x.b.port == "objects")) {
                warn(out, c.id, "no bodies, rotors or probes are wired to the objects port".into());
            }
            continue;
        }
        let doms = connected_domain(p, c.id);
        match doms.as_slice() {
            [] => {
                err(out, c.id, "wire its domain port to the objects port of a CFD Fluid Domain".into());
                continue;
            }
            [_] => {}
            _ => err(out, c.id, "is wired to more than one CFD Fluid Domain".into()),
        }
        let Some(d) = p.comp(doms[0]) else { continue };
        let dim3 = get(d, "dim") == DIMS[1];
        match c.kind.as_str() {
            "cfd_rotor" if !dim3 => err(out, c.id, "a rotor needs a 3D CFD domain".into()),
            "cfd_rotor" => {
                // re-voxelized (staircase) blades: meaningless loads on coarse lattices (the propeller example with 30 cells
                // across the diameter: torque ≈ 20× the actuator-disk / blade-element value)
                if get(c, "model") == ROTOR_MODELS[1] && get(d, "fsi") != FSI_MODES[2] {
                    let (dp, mp) = (P { comp: d, project: p, case: 0 }, P { comp: c, project: p, case: 0 });
                    if let (Ok(size), Ok(cells), Ok(dia), Ok(cr), Ok(ct)) = (dp.vec3("size"), dp.int("cells"), mp.num("diameter"), mp.num("chord_root"), mp.num("chord_tip")) {
                        let longest = size[0].max(size[1]).max(size[2]);
                        let dx = longest / cells.max(8) as f64;
                        let (nd, nc) = (dia / dx, cr.min(ct) / dx);
                        let k = (100.0 / nd).max(10.0 / nc);
                        if k > 1.0 {
                            let need = (cells.max(8) as f64 * k).ceil();
                            let n = |s: f64| (s / longest * need).round().max(4.0);
                            let mb = n(size[0]) * n(size[1]) * n(size[2]) * 67.0 / 1048576.0;
                            warn(
                                out,
                                c.id,
                                format!(
                                    "resolved (re-voxelized) blades with {} cells across the diameter and {} across the chord: the staircase blades are far too thick and their loads meaningless (with 30 cells across, the torque came out ≈ 20 times the blade-element value). They need ≥ 100 cells across the diameter and ≥ 10 across the chord: ≥ {} cells along the longest side of the box (≈ {} MB, about {} times the run time, which grows with the 4th power of the cells). Use the actuator disk (coarse lattices: thrust, torque and slipstream from blade element theory) or the immersed-boundary blades (≥ 4–8 cells across the chord, no thickening of thin blades) instead",
                                    fmt(nd),
                                    fmt(nc),
                                    need,
                                    fmt(mb.round()),
                                    fmt(k.powi(4).round())
                                ),
                            );
                        }
                    }
                }
            }
            "cfd_body" => {
                if get(c, "shape") == SHAPES[0] && !wired(c.id, "body") {
                    err(out, c.id, "'Shape of the wired body' needs a rigid body wired to the body port".into());
                }
                if get(c, "shape") == SHAPES[5] && get(c, "file").trim().is_empty() {
                    err(out, c.id, "choose an STL file".into());
                }
                if get(c, "heat") == HEAT_MODES[2] && get(d, "thermal") != "true" {
                    err(out, c.id, format!("resolved heat transfer needs 'Heat transfer and buoyancy' on in {}", d.name));
                }
                if get(c, "heat") == HEAT_MODES[0] && wired(c.id, "heat") {
                    warn(out, c.id, "the heat port is wired but heat transfer is 'Adiabatic'".into());
                }
                let det = detailed(&get(d, "fsi"), get(c, "coupling") == COUPLINGS[1]);
                if det && get(c, "wall_model") == "true" && peers_are_shell(p, c.id) {
                    warn(out, c.id, "the log-law wall model needs a closed surface: it is not applied to shells".into());
                }
                if det && get(c, "heat") == HEAT_MODES[2] {
                    err(out, c.id, "resolved heat transfer needs the simplified coupling (a voxelized wall): use the convection correlation with the detailed coupling".into());
                }
                // flexible FE parts wired to the body port
                let peers: Vec<&crate::model::Component> = p
                    .connections
                    .iter()
                    .filter_map(|x| {
                        if x.a.comp == c.id && x.a.port == "body" {
                            Some(x.b.comp)
                        } else if x.b.comp == c.id && x.b.port == "body" {
                            Some(x.a.comp)
                        } else {
                            None
                        }
                    })
                    .filter_map(|id| p.comp(id))
                    .collect();
                for fe in peers.iter().filter(|x| matches!(x.kind.as_str(), "fe_line" | "fe_shell" | "fe_solid" | "beam" | "cable" | "plate")) {
                    if !dim3 && matches!(fe.kind.as_str(), "fe_shell" | "fe_solid" | "plate") {
                        warn(out, c.id, format!("2D CFD domain: {} is coupled through its cross-section with the plane z = box center z (it must cross that plane)", fe.name));
                    }
                    if fe.kind == "fe_solid" && get(fe, "physics") != crate::library::PHYSICS_3D[0] {
                        err(out, c.id, format!("{}: CFD fluid loads need the 'Elastic (corotational / ANCF)' physics", fe.name));
                    }
                    if get(c, "shape") != SHAPES[0] {
                        warn(out, c.id, format!("the geometry is the surface of {} (the shape '{}' is ignored)", fe.name, get(c, "shape")));
                    }
                    if !det {
                        warn(out, c.id, format!("{} is coupled with the simplified coupling (rigid voxelized shape, resultant loads): choose the detailed coupling for element-wise fluid loads", fe.name));
                    }
                }
            }
            _ => {}
        }
    }
}
