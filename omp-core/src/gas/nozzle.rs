//! Rocket nozzle on an axisymmetric wall contour r(x) (`gas_rocket_nozzle`).
//!
//! The wall comes from the profile named "wall" of a bound 2D [`crate::geom::GeometryAsset`]
//! (open profile points (x, r) in metres) or from the built-in contour builder: a Rao
//! thrust-optimized parabolic (TOP) bell or a cone with circular throat arcs ([`BellSpec`]).
//!
//! Two models share the contour:
//!
//! * **Transient**: the nozzle is a quasi-1D finite-volume pipe of the gas network (`net.rs`: HLLC
//!   fluxes, MUSCL / minmod, SSP-RK2, pressure–area source), fed by the chamber volume wired to `in`
//!   and discharging into the back-pressure node wired to `out`. Chemistry is operator-split once per
//!   study step: frozen (advected composition), shifting equilibrium (Cantera UV equilibrium per cell)
//!   or finite-rate (Cantera constant-volume reactor per cell). Start-up, the starting shock that
//!   travels through the divergent section, choking and the steady state follow from the solution.
//!   Every step reports chamber pressure, mass flows, thrust F = ṁ_e·u_e + (p_e − p_b)·A_e, Isp, c*,
//!   C_F, throat and exit Mach numbers and the normal-shock position; the axial profiles are the pipe
//!   cell fields of the Flow view.
//! * **Steady** (end of the run, from the final chamber state): quasi-1D steady flow along the same
//!   contour, CEA style (Gordon & McBride 1994, NASA RP-1311, ch. 6): the isentrope from the
//!   chamber stagnation state at frozen composition or in shifting equilibrium (Cantera SP
//!   equilibrium), the throat at the maximum of the mass flux ρu (equal to the equilibrium sound
//!   speed for shifting equilibrium), the area–mass-flux inversion on the subsonic / supersonic
//!   branches, a normal shock in the divergent section from Rankine–Hugoniot when the back
//!   pressure requires one, and finite-rate kinetics downstream of the throat region (equilibrium
//!   until the frozen Mach number reaches `m_freeze`, then a Strang-split march: frozen isentropic
//!   expansion at fixed ṁ, h₀ / Cantera constant-(ρ, e) reactor over dx/u). Results: profiles of
//!   Mach number, p, T, u and species versus x, c*, C_F, Isp (at the back pressure and in vacuum),
//!   and the ideal-rocket closed form (Sutton & Biblarz 2017, eqs. 3-25, 3-30, 3-32) as a check.

use super::cantera::{self, Gas};
use super::chem::ChemKind;
use super::equil::{Equil, Warm};
use super::net::{End, Runtime};
use super::thermo::{self, Mech, Mix, P_REF, RU};
use crate::assemble::P;
use crate::library::{Cat, CompDef, Dim, Domain, Side, boolean, choice, int, interface, num, vec3};
use crate::model::{Component, Project, Value};
use crate::run::{Curve, CurveDomain};
use crate::validate::Issue;
use std::f64::consts::PI;

pub const KIND: &str = "gas_rocket_nozzle";
/// Standard gravity [m/s²] of the specific impulse.
pub const G0: f64 = 9.80665;

pub const SRC_BUILTIN: &str = "Built-in bell or cone";
pub const SRC_GEOM: &str = "2D geometry (profile 'wall')";
pub const GEOM_SRC: &[&str] = &[SRC_BUILTIN, SRC_GEOM];
const ONLY_BUILTIN: &[&str] = &[SRC_BUILTIN];
pub const SHAPE_BELL: &str = "Rao thrust-optimized parabolic bell";
pub const SHAPE_CONE: &str = "Conical";
pub const SHAPES: &[&str] = &[SHAPE_BELL, SHAPE_CONE];
const ONLY_BELL: &[&str] = &[SHAPE_BELL];
const ONLY_CONE: &[&str] = &[SHAPE_CONE];
pub const CHEM_FROZEN: &str = "Frozen (chamber composition)";
pub const CHEM_EQ: &str = "Shifting equilibrium (Cantera)";
pub const CHEM_KIN: &str = "Finite-rate kinetics (Cantera)";
pub const CHEM_NOZ: &[&str] = &[CHEM_FROZEN, CHEM_EQ, CHEM_KIN];
const ONLY_KIN: &[&str] = &[CHEM_KIN];
pub const MODEL_Q1D: &str = "Quasi-1D (pipe of the gas network)";
pub const MODEL_2D: &str = "2D axisymmetric (finite volume)";
pub const MODEL_3D: &str = "3D (finite volume)";
pub const MODELS: &[&str] = &[MODEL_Q1D, MODEL_2D, MODEL_3D];
const ONLY_Q1D: &[&str] = &[MODEL_Q1D];
const MULTI_D: &[&str] = &[MODEL_2D, MODEL_3D];
const ONLY_3D: &[&str] = &[MODEL_3D];
pub const INIT_REST: &str = "At rest (initial state)";
pub const INIT_STEADY: &str = "Steady quasi-1D flow of the chamber's initial state";
pub const INITS: &[&str] = &[INIT_REST, INIT_STEADY];
pub const CONTACT_CONS: &str = "Conservative";
pub const CONTACT_DF: &str = "Double flux (pressure-preserving, energy not conserved)";
pub const CONTACTS: &[&str] = &[CONTACT_CONS, CONTACT_DF];
pub const DOMAIN_EXIT: &str = "Exit plane at the back pressure";
pub const DOMAIN_EXT: &str = "External region (plume, ambient flow)";
pub const DOMAINS: &[&str] = &[DOMAIN_EXIT, DOMAIN_EXT];
const ONLY_EXIT: &[&str] = &[DOMAIN_EXIT];
const ONLY_EXT: &[&str] = &[DOMAIN_EXT];

// ------------------------------------------------------------------------------------- library

/// Library definition of the rocket nozzle component.
pub fn def() -> CompDef {
    let g = "Geometry";
    let mut params = vec![
        choice("geom_src", "Wall contour from", g, GEOM_SRC, SRC_BUILTIN).help("Built-in: a Rao bell or a cone from the throat radius, expansion and contraction ratios. 2D geometry: the open profile named 'wall' (or selected profile) of the bound 2D Geometry Asset, points (x, r) in metres with x along the axis (the flow goes towards increasing x) and r the wall radius; lines, arcs, Bézier curves and splines are sampled finely."),
        choice("shape", "Contour", g, SHAPES, SHAPE_BELL).when("geom_src", ONLY_BUILTIN).help("Built-in divergent contour: a Rao thrust-optimized parabolic (TOP) bell (quadratic Bézier from θn to θe) or a straight cone with circular throat arcs (1.5 r_t upstream, 0.382 r_t downstream)."),
        num("r_t", "Throat radius", g, "m", 0.025).when("geom_src", ONLY_BUILTIN).help("Minimum wall radius at the throat (A_t = π·r_t²); sets the choked mass flow and scales the built-in throat arcs and bell length."),
        num("eps", "Expansion ratio A_e/A_t", g, "-", 40.0).when("geom_src", ONLY_BUILTIN).help("Exit-to-throat area ratio A_e / A_t = (r_e / r_t)² (> 1); sets the supersonic exit Mach number and altitude / vacuum expansion performance."),
        num("cr", "Contraction ratio A_c/A_t", g, "-", 4.0).when("geom_src", ONLY_BUILTIN).help("Chamber (inlet) area over throat area. The converging cone joins the throat through an arc of 1.5 r_t."),
        num("theta_c", "Converging half-angle", g, "deg", 30.0).when("geom_src", ONLY_BUILTIN).help("Half-angle of the straight converging cone between the cylindrical inlet and the 1.5 r_t upstream throat arc (5–80°)."),
        num("l_cyl", "Cylindrical inlet length", g, "m", 0.02).when("geom_src", ONLY_BUILTIN).help("Length of the constant-radius cylindrical chamber stub ahead of the converging cone (0 omits the cylinder)."),
        num("l_frac", "Bell length (fraction of a 15° cone)", g, "-", 0.8).when("geom_src", ONLY_BUILTIN).when("shape", ONLY_BELL).help("Axial length from the throat to the exit as a fraction of a 15° conical nozzle of the same expansion ratio (typical Rao bell: 0.7–0.9)."),
        num("theta_n", "Bell initial angle θn", g, "deg", 33.0).when("geom_src", ONLY_BUILTIN).when("shape", ONLY_BELL).help("Wall angle at the end of the 0.382 r_t throat arc. Rao's charts (Sutton & Biblarz, Rocket Propulsion Elements, fig. 3-14) give θn and θe for the expansion ratio and length fraction; about 30–36° and 7–11° for an 80 % bell with ε = 20–80."),
        num("theta_e", "Bell exit angle θe", g, "deg", 9.0).when("geom_src", ONLY_BUILTIN).when("shape", ONLY_BELL).help("Wall exit angle relative to the nozzle axis at the bell lip (must be ≥ 0° and smaller than θn; typically 7–11° for an 80 % bell)."),
        num("half", "Cone half-angle", g, "deg", 15.0).when("geom_src", ONLY_BUILTIN).when("shape", ONLY_CONE).help("Half-angle of the straight divergent cone downstream of the 0.382 r_t throat arc (typically 12–18°; 15° is the standard reference cone)."),
        choice("model", "Flow model", "Flow", MODELS, MODEL_Q1D).help("Quasi-1D: a finite-volume pipe of the gas network along the contour (area-averaged flow; fast). 2D axisymmetric: the compressible multi-species Euler equations on a body-fitted grid of the meridional plane (finite volumes, HLLC / HLLE fluxes, second-order least-squares reconstruction with a Venkatakrishnan limiter, SSP-RK2): the flow turning at the throat, the divergence loss of the exit flow, oblique shocks and the shape of an internal shock. 3D: the same on a full 3D grid (a core cell on the axis and rings of cells around it): an asymmetric internal shock (from an ambient cross flow in the external region, or a back pressure that varies around the circumference at the exit plane) gives a side force and moment, applied with the thrust to the body wired to 'mount'. Contacts between different gases (initial fill, ambient air, products) are conservative by default, optionally double flux. 'Downstream of the exit' chooses between a boundary at the exit plane and an external region with the plume and an ambient (cross) flow. Both multi-dimensional models are inviscid: no boundary layer, no flow separation (whose asymmetry causes most real side loads), no turbulence."),
        choice("chem", "Chemistry in the nozzle", "Flow", CHEM_NOZ, CHEM_EQ).help("Frozen: the chamber composition is carried through. Shifting equilibrium: every cell is held at chemical equilibrium (quasi-1D: Cantera per study step; 2D / 3D: a table of the equilibrium composition over temperature and density built once per run for the chamber's elements, applied after every flow step). Finite-rate: the reactions of the mechanism in every cell (quasi-1D: Cantera reactor per study step; 2D / 3D: native kinetics of the mechanism, L-stable Rosenbrock per cell every few flow steps; checked against Cantera in the log). Quasi-1D: the chemistry is operator-split once per study step: keep the step small (≈ 1e-5 s) so the gas moves only a few cells between updates."),
        int("ncells", "Cells", "Flow", 150).when("model", ONLY_Q1D).help("Number of uniform finite-volume cells along the nozzle axis in the quasi-1D pipe model (typically 100–300)."),
        int("n_ax", "Axial cells", "Flow", 120).when("model", MULTI_D).help("Cells along the axis, clustered towards the throat (spacing ∝ √r). About 120–200 for 2D, 60–100 for 3D."),
        int("n_rad", "Radial cells", "Flow", 30).when("model", MULTI_D).help("Cells from the axis to the wall. About 30–50 for 2D, 10–14 for 3D. The time step is set by the smallest cell (the throat: r_t / radial cells) and the Courant number."),
        int("n_theta", "Cells around the axis", "Flow", 24).when("model", ONLY_3D).help("Cells around the circumference in the outer rings (a multiple of 4; 16–32). Rings near the axis have half or a quarter as many, and the axis itself is one polygonal core cell, so no cell near the axis limits the time step."),
        num("cfl", "Courant number", "Flow", "-", 0.45).when("model", MULTI_D).help("Explicit time step Δt = CFL · min 2V/Σ(|u·A| + c|A|) over the cells; the flow sub-steps within every study step. 0.3–0.6."),
        int("n_chem", "Finite-rate chemistry every (flow steps)", "Flow", 4).when("model", MULTI_D).when("chem", ONLY_KIN).help("The cell reactors are integrated over the time of this many flow sub-steps at once (operator splitting); the gas moves about CFL × this many cells meanwhile."),
        vec3("dir", "Thrust direction (body frame)", "Flow", "-", [1.0, 0.0, 0.0]).help("Direction of the thrust on the body wired to 'mount' (opposite to the exhaust). 2D / 3D: the nozzle axis on the body is −dir."),
        vec3("pos", "Throat center (body frame)", "Flow", "m", [0.0, 0.0, 0.0]).when("model", MULTI_D).help("Position of the throat center on the body wired to 'mount', in its frame: the point the nozzle forces act about. The moments on the body are taken about its reference point (a gimbal joint at the throat sees only the side moment of the flow)."),
        vec3("side", "Reference transverse direction (body frame)", "Flow", "-", [0.0, 0.0, 1.0]).when("model", ONLY_3D).help("Direction (made perpendicular to the axis) from which the azimuth of the grid, the back-pressure asymmetry and the side-force components are measured."),
        choice("contact", "Contacts between gases", "Flow", CONTACTS, CONTACT_CONS).when("model", MULTI_D).help("Conservative: mass, momentum, species and energy are conserved exactly; where different gases meet (cold initial fill or ambient air against hot products) pressure and velocity oscillate at a sharp contact (≈ 1–2 % for N2 at 300 K against H2O at 1000 K), and in a start-up from a cold fill some near-vacuum cells reach the temperature floor (counted in the log). Double flux (Abgrall & Karni 2001): the cells next to a contact use a frozen equation of state for the step, which keeps pressure and velocity uniform across it (≈ 4e-6 on the same contact) and removes those floor events, but the energy of the numerically mixed gas is not conserved (1.25 % of the sensible inflow energy in a 2 ms start-up at 1.2 kPa) and the run is about 2–3 times slower (many steps are repeated at first order). Integral results (thrust, Isp) agree within 0.01 % in that start-up."),
        choice("domain", "Downstream of the exit", "Flow", DOMAINS, DOMAIN_EXIT).when("model", MULTI_D).help("Exit plane: the grid ends at the exit, a boundary at the back pressure of the node at 'out' (as in the quasi-1D model: the shocks of an over-expanded plume are assumed outside). External region: the grid continues downstream of the exit into a cylinder of ambient gas (the plume with its lip shocks, Mach disk and mixing layer, the base annulus around the exit as a wall, far field at the ambient state with its flow velocity): over-expansion, a shock that enters the nozzle and a side load from an ambient cross flow come out of the flow itself. Costs about 50–70 % more cells (2D 120×30: +47 %; 3D 80×12×24: +67 %)."),
        num("ext_len", "External region length (exit radii)", "Flow", "-", 10.0).when("model", MULTI_D).when("domain", ONLY_EXT).help("Axial length of the external plume domain downstream of the exit plane, in exit radii r_e."),
        num("ext_rad", "External region radius (exit radii)", "Flow", "-", 3.0).when("model", MULTI_D).when("domain", ONLY_EXT).help("Radius of the far-field cylinder. An under-expanded plume (high altitude) spreads wider than this; the far field then lets it out supersonically."),
        int("ext_nx", "External axial cells", "Flow", 40).when("model", MULTI_D).when("domain", ONLY_EXT).help("Cells from the exit to the end of the external region (spacing growing from that of the last nozzle cell)."),
        int("ext_nr", "External radial cells (beyond the exit radius)", "Flow", 12).when("model", MULTI_D).when("domain", ONLY_EXT).help("Rings between the exit radius and the far-field radius (inside the exit radius the nozzle rings continue)."),
        vec3("v_amb", "Ambient flow velocity (body frame)", "Flow", "m/s", [0.0, 0.0, 0.0]).when("model", MULTI_D).when("domain", ONLY_EXT).help("Velocity of the ambient gas relative to the nozzle: flight speed along the axis and cross flow (wind, angle of attack). The far field and the initial external gas move with it. 2D axisymmetric: only the component along the axis is used. A cross flow makes the plume and, with a shock or backflow inside the nozzle, the wall pressure asymmetric: a side force and moment on the mount body."),
        num("pb_asym", "Back-pressure asymmetry δ", "Flow", "-", 0.0).when("model", ONLY_3D).when("domain", ONLY_EXIT).help("The back pressure at the exit plane varies around the circumference as p_b (1 + δ cos φ), φ the azimuth from the reference transverse direction: it tilts a shock that stands inside the nozzle (over-expanded start-up or a high back pressure) and so produces a side force. A fully supersonic exit flow does not feel it. A model of an asymmetric ambient or exhaust diffuser, not of viscous flow separation. Only in the exit-plane mode; with the external region the asymmetry comes from the ambient flow velocity."),
        choice("init", "Initial flow", "Initial state", INITS, INIT_REST).when("model", MULTI_D).help("At rest: the nozzle is filled with the initial state below (start-up from rest, the starting shock passes the bell). Steady quasi-1D: the frozen steady flow of the chamber's initial state along the contour, mapped onto the grid (a short start-up to steady operation, for a chamber that starts at its operating state)."),
        int("field_every", "Field output every (result frames)", "Flow", 1).when("model", MULTI_D).help("The cell fields (p, T, ρ, velocity, Mach number, reported species) are stored every this many result frames, for the field view."),
        num("p0", "Initial pressure", "Initial state", "Pa", 101325.0).help("Initial uniform static pressure inside the nozzle (and external region when enabled) at t = 0 for the 'At rest' initialization."),
        num("T0", "Initial temperature", "Initial state", "K", 300.0),
    ];
    params.extend(super::defs::comp_params("Initial state", super::defs::COMP_MODES[0], "H2", 1.0));
    params.extend([
        boolean("steady", "Steady analysis of the final chamber state", "Steady analysis", true).help("At the end of the run: steady quasi-1D flow along the contour from the final chamber state (frozen, shifting equilibrium and finite-rate), performance (c*, C_F, Isp at the back pressure and in vacuum), the normal-shock position and the ideal-rocket check. Shown as curves (Chemistry view) and metrics."),
        boolean("kinetic", "Finite-rate steady profile (Cantera kinetics)", "Steady analysis", true).when("steady", &["true"]).help("Also compute the steady finite-rate kinetics profile along the contour downstream of the frozen Mach threshold using Cantera."),
        int("n_steady", "Stations", "Steady analysis", 200).when("steady", &["true"]).help("Number of axial stations along the contour evaluated in the end-of-run steady quasi-1D analysis."),
        int("n_kin", "Finite-rate steps", "Steady analysis", 200).when("steady", &["true"]).help("Strang-split steps of the finite-rate march, clustered towards the throat."),
        num("m_freeze", "Finite-rate start (frozen Mach number)", "Steady analysis", "-", 1.1).when("steady", &["true"]).help("The flow is in equilibrium up to the station where its frozen Mach number reaches this value (chemistry is fast in the dense throat region; the finite-rate equations are singular at the frozen sonic point), then the reactions follow the mechanism's kinetics."),
        choice("wall_heat", "Bartz wall heat transfer", "Thermal", &["Adiabatic", "Bartz (1957)"], "Adiabatic").when("model", ONLY_Q1D).help("Convective gas-side film coefficient h_g(x) from the Bartz (1957) rocket nozzle correlation against recovery temperature T_aw(x). Wiring 'heat' to a thermal node or cooling jacket enables Bartz heat exchange automatically."),
        num("t_wall", "Wall temperature (heat interface open)", "Thermal", "K", 600.0).when("model", ONLY_Q1D).when("wall_heat", &["Bartz (1957)"]).help("Uniform wall temperature T_w [K] used when Bartz heat transfer is enabled and 'heat' is unwired."),
        num("pr0", "Chamber gas Prandtl number Pr_0", "Thermal", "-", 0.72).when("model", ONLY_Q1D).help("Turbulent gas-side Prandtl number Pr_0 used in Bartz h_g(x) and turbulent recovery factor r = Pr_0^(1/3)."),
        num("r_curv_ratio", "Throat curvature ratio r_c / r_t", "Thermal", "-", 1.5).when("model", ONLY_Q1D).help("Axial radius of curvature of the throat contour divided by throat radius r_t (standard Rao nozzle upstream throat arc: 1.5)."),
    ]);
    CompDef {
        kind: KIND,
        name: "Rocket Nozzle (contour)",
        dim: Dim::D1,
        cat: Cat::Gas,
        also: &[Dim::D0],
        icon: "⊲",
        chrono: "Gas network: rocket nozzle on an axisymmetric wall contour: quasi-1D finite-volume pipe (HLLC; Cantera equilibrium and kinetics) or 2D axisymmetric / 3D finite-volume reacting Euler solver (HLLC / HLLE, least-squares reconstruction, SSP-RK2; equilibrium table, native kinetics), steady frozen / shifting-equilibrium / finite-rate analysis",
        description: "Converging–diverging rocket nozzle with an axisymmetric wall contour r(x): a built-in Rao bell or cone, or the profile 'wall' of a 2D geometry (lines, arcs, curves). Wire 'in' to the combustion chamber (Combustor or Volume: its gas is the stagnation state) and 'out' to an Ambient (back pressure). Transient compressible flow with frozen, shifting-equilibrium or finite-rate chemistry, quasi-1D (axial profiles in the Flow view) or 2D axisymmetric / 3D finite volumes (cell fields of p, T, ρ, velocity, Mach number and species per frame; divergence loss, oblique and internal shocks; in 3D a side load from a circumferentially varying back pressure): start-up, the starting shock in the divergent section, choked throat, thrust ṁ·u_e + (p_e − p_b)·A_e, Isp, c*, C_F, exit Mach number. With 'mount' wired to a body the thrust pushes it along the thrust direction; the 2D / 3D models apply force and moment in the body frame (they follow a gimballed body). Wire optional 'heat' to a thermal mass or hydraulic coolant pipe jacket for Bartz (1957) regenerative wall heat transfer.",
        interfaces: vec![
            interface("in", Domain::Gas, false, Side::Left),
            interface("out", Domain::Gas, false, Side::Right),
            interface("mount", Domain::Mech, false, Side::Top),
            interface("heat", Domain::Heat, false, Side::Bottom),
        ],
        params,
    }
}

// ------------------------------------------------------------------------------------- contour

/// Wall contour r(x), x increasing (the flow direction), r > 0.
#[derive(Clone, Debug)]
pub struct Contour {
    pub x: Vec<f64>,
    pub r: Vec<f64>,
}

impl Contour {
    /// From sampled (x, r) points; reversed when given from the exit to the inlet.
    pub fn new(pts: &[[f64; 2]]) -> Result<Contour, String> {
        if pts.len() < 3 {
            return Err("the wall profile needs at least three points".into());
        }
        let mut p: Vec<[f64; 2]> = pts.to_vec();
        if p[0][0] > p[p.len() - 1][0] {
            p.reverse();
        }
        let span = p[p.len() - 1][0] - p[0][0];
        if span <= 0.0 {
            return Err("the wall profile has no extent along x".into());
        }
        let (mut x, mut r) = (vec![], vec![]);
        for q in p {
            let rr = q[1].abs();
            if rr < 1e-9 {
                return Err(format!(
                    "the wall radius is zero at x = {} m: draw the wall above the axis (r > 0)",
                    crate::model::fmt_num(q[0])
                ));
            }
            if let Some(&xl) = x.last() {
                if q[0] < xl - 1e-9 * span {
                    return Err(format!(
                        "the wall profile turns back at x = {} m: r must be a single-valued function of x",
                        crate::model::fmt_num(q[0])
                    ));
                }
                if q[0] <= xl + 1e-12 * span {
                    continue;
                }
            }
            x.push(q[0]);
            r.push(rr);
        }
        if x.len() < 3 {
            return Err("the wall profile needs at least three distinct points along x".into());
        }
        Ok(Contour { x, r })
    }

    pub fn x0(&self) -> f64 {
        self.x[0]
    }
    pub fn x1(&self) -> f64 {
        self.x[self.x.len() - 1]
    }
    pub fn len(&self) -> f64 {
        self.x1() - self.x0()
    }
    pub fn is_empty(&self) -> bool {
        self.x.is_empty()
    }

    /// Wall radius at x (linear between the samples, clamped at the ends).
    pub fn r_at(&self, x: f64) -> f64 {
        let n = self.x.len();
        if x <= self.x[0] {
            return self.r[0];
        }
        if x >= self.x[n - 1] {
            return self.r[n - 1];
        }
        let i = self.x.partition_point(|v| *v <= x).clamp(1, n - 1);
        let s = (x - self.x[i - 1]) / (self.x[i] - self.x[i - 1]);
        self.r[i - 1] + s * (self.r[i] - self.r[i - 1])
    }

    pub fn area(&self, x: f64) -> f64 {
        let r = self.r_at(x);
        PI * r * r
    }

    /// Throat: (x, r) of the smallest radius (on the polyline).
    pub fn throat(&self) -> (f64, f64) {
        let (mut i, mut rmin) = (0, f64::INFINITY);
        for (k, r) in self.r.iter().enumerate() {
            if *r < rmin {
                rmin = *r;
                i = k;
            }
        }
        (self.x[i], rmin)
    }

    pub fn exit_area(&self) -> f64 {
        let r = self.r[self.r.len() - 1];
        PI * r * r
    }

    /// Areas of n + 1 equally spaced faces from the inlet to the exit.
    pub fn faces(&self, n: usize) -> Vec<f64> {
        (0..=n).map(|j| self.area(self.x0() + self.len() * j as f64 / n as f64)).collect()
    }
}

/// Built-in contour: chamber-side cylinder, converging cone, throat arcs of 1.5 r_t (upstream) and
/// 0.382 r_t (downstream), then a Rao TOP bell (quadratic Bézier from the end of the downstream arc
/// at θn to the exit at θe, length a fraction of the 15° cone; Rao 1960) or a straight cone. The
/// throat is at x = 0.
#[derive(Clone, Debug)]
pub struct BellSpec {
    pub rt: f64,
    pub eps: f64,
    pub cr: f64,
    /// converging half-angle [deg]
    pub theta_c: f64,
    pub l_cyl: f64,
    pub conical: bool,
    /// cone half-angle [deg]
    pub half: f64,
    pub l_frac: f64,
    /// bell initial and exit angles [deg]
    pub theta_n: f64,
    pub theta_e: f64,
}

impl Default for BellSpec {
    fn default() -> Self {
        BellSpec {
            rt: 0.025,
            eps: 40.0,
            cr: 4.0,
            theta_c: 30.0,
            l_cyl: 0.02,
            conical: false,
            half: 15.0,
            l_frac: 0.8,
            theta_n: 33.0,
            theta_e: 9.0,
        }
    }
}

/// The built-in contour as a 2D geometry with one open sketch named "wall".
pub fn bell_geom(s: &BellSpec) -> Result<crate::geom2d::Geom2D, String> {
    use crate::geom2d::{BoolOp, Feature, Geom2D, Seg, Shape};
    if s.rt <= 0.0 || s.eps <= 1.0 || s.cr <= 1.0 {
        return Err("the throat radius must be positive and the expansion and contraction ratios above 1".into());
    }
    if !(5.0..=80.0).contains(&s.theta_c) {
        return Err("the converging half-angle must be within 5–80°".into());
    }
    let rt = s.rt;
    let rc = rt * s.cr.sqrt();
    let re = rt * s.eps.sqrt();
    let tc = s.theta_c.to_radians();
    let r1 = 1.5 * rt;
    let arc1 = |a: f64| [-r1 * a.sin(), rt + r1 * (1.0 - a.cos())];
    let p1 = arc1(tc);
    if rc <= p1[1] + 1e-9 * rt {
        return Err(format!(
            "the contraction ratio is too small for a {}° converging cone with a 1.5 r_t throat arc",
            s.theta_c
        ));
    }
    let xc = p1[0] - (rc - p1[1]) / tc.tan();
    let start = [xc - s.l_cyl.max(0.0), rc];
    let mut segs = vec![];
    if s.l_cyl > 0.0 {
        segs.push(Seg::Line { to: [xc, rc] });
    }
    segs.push(Seg::Line { to: p1 });
    segs.push(Seg::Arc { mid: arc1(0.5 * tc), to: [0.0, rt] });
    let r2 = 0.382 * rt;
    let ta = if s.conical { s.half } else { s.theta_n }.to_radians();
    if ta <= 0.0 || ta >= 0.5 * PI {
        return Err("the divergent wall angle must be within 0–90°".into());
    }
    let arc2 = |a: f64| [r2 * a.sin(), rt + r2 * (1.0 - a.cos())];
    let pn = arc2(ta);
    if re <= pn[1] {
        return Err("the expansion ratio is too small for the throat arc".into());
    }
    segs.push(Seg::Arc { mid: arc2(0.5 * ta), to: pn });
    if s.conical {
        segs.push(Seg::Line { to: [pn[0] + (re - pn[1]) / ta.tan(), re] });
    } else {
        let te = s.theta_e.to_radians();
        if s.theta_e < 0.0 || te >= ta {
            return Err("the bell exit angle θe must be smaller than the initial angle θn".into());
        }
        let xe = s.l_frac * (s.eps.sqrt() - 1.0) * rt / 15f64.to_radians().tan();
        let (m1, m2) = (ta.tan(), te.tan());
        let qx = (re - m2 * xe - pn[1] + m1 * pn[0]) / (m1 - m2);
        let qr = pn[1] + m1 * (qx - pn[0]);
        if !(qx > pn[0] && qx < xe) {
            return Err(format!(
                "θn = {}°, θe = {}° do not fit a bell of {} × the 15° cone length: change the angles or the length fraction",
                s.theta_n, s.theta_e, s.l_frac
            ));
        }
        segs.push(Seg::Quad { c: [qx, qr], to: [xe, re] });
    }
    Ok(Geom2D {
        features: vec![Feature {
            name: "wall".into(),
            enabled: true,
            op: BoolOp::Add,
            shape: Shape::Sketch { start, segs, closed: false },
        }],
    })
}

/// Sampled wall of a geometry: the profile "wall", resampled finely relative to its smallest radius.
pub fn wall_of(g: &crate::geom2d::Geom2D) -> Result<Contour, String> {
    let pts = g.profile("wall").ok_or_else(|| {
        let names = g.profile_names();
        if names.is_empty() {
            "the geometry has no open profile: draw the wall as an open sketch or polyline named 'wall'".to_string()
        } else {
            format!("the geometry has no open profile named 'wall' (open profiles: {})", names.join(", "))
        }
    })?;
    let rmin = pts.iter().map(|q| q[1].abs()).filter(|r| *r > 0.0).fold(f64::INFINITY, f64::min);
    let pts = if rmin.is_finite() { g.profile_tol("wall", (2e-3 * rmin).max(1e-7)).unwrap_or(pts) } else { pts };
    Contour::new(&pts)
}

/// Built-in contour attributes of a component.
pub fn spec_of(p: &P) -> Result<BellSpec, String> {
    Ok(BellSpec {
        rt: p.num("r_t")?,
        eps: p.num("eps")?,
        cr: p.num("cr")?,
        theta_c: p.num("theta_c")?,
        l_cyl: p.num("l_cyl")?,
        conical: p.choice("shape") == SHAPE_CONE,
        half: p.num("half")?,
        l_frac: p.num("l_frac")?,
        theta_n: p.num("theta_n")?,
        theta_e: p.num("theta_e")?,
    })
}

/// Wall contour of a component (bound 2D Geometry Asset or built-in).
pub fn contour_of(p: &P) -> Result<Contour, String> {
    let name = &p.comp.name;
    let r = if p.choice("geom_src") == SRC_GEOM {
        let gr = p
            .comp
            .geom
            .as_ref()
            .ok_or_else(|| "bind a 2D Geometry Asset with an open profile named 'wall'".to_string())?;
        let asset =
            p.project.geometry(gr.asset_id).ok_or_else(|| format!("geometry asset #{} not found", gr.asset_id))?;
        let env = crate::geom::eval::case_env(&p.project.cases, p.case);
        let out = crate::geom::eval::eval_asset(asset, &env, Some(&p.project.geometries))?;
        let pname = gr.profile.as_deref().filter(|s| !s.is_empty()).unwrap_or("wall");
        if let Some(pts3) = out.preview.open_profiles.get(pname) {
            if asset.plane == crate::fe::Plane::default()
                && let Some(ref g2) = out.geom2d
                && let Some(pts) = g2.profile(pname)
            {
                let rmin = pts.iter().map(|q| q[1].abs()).filter(|r| *r > 0.0).fold(f64::INFINITY, f64::min);
                let pts =
                    if rmin.is_finite() { g2.profile_tol(pname, (2e-3 * rmin).max(1e-7)).unwrap_or(pts) } else { pts };
                Contour::new(&pts)
            } else {
                let pts2: Vec<[f64; 2]> = pts3.iter().map(|q| [q[0], q[1]]).collect();
                Contour::new(&pts2)
            }
        } else {
            let names: Vec<&str> = out.preview.open_profiles.keys().map(String::as_str).collect();
            Err(if names.is_empty() {
                "the bound geometry has no open profile: draw the wall as an open sketch or polyline named 'wall'"
                    .to_string()
            } else {
                format!("the bound geometry has no open profile named '{pname}' (open profiles: {})", names.join(", "))
            })
        }
    } else {
        spec_of(p).and_then(|s| bell_geom(&s)).and_then(|g| wall_of(&g))
    };
    let c = r.map_err(|e| format!("{name}: {e}"))?;
    let (xt, _) = c.throat();
    if xt >= c.x1() {
        return Err(format!("{name}: the smallest radius is at the exit: the wall has no divergent section"));
    }
    Ok(c)
}

// ------------------------------------------------------------------------------------- thermodynamics

/// Frozen-composition mixture: entropy s(T, p) = s°(T) − R ln(p/p°) − R_u Σ (Y_k/W_k) ln X_k.
#[derive(Clone, Copy, Debug)]
struct Fz {
    mix: Mix,
    /// mixing entropy −R_u Σ n_k ln X_k [J/(kg·K)]
    s_x: f64,
}

impl Fz {
    fn new(mech: &Mech, y: &[f64]) -> Fz {
        let mut nt = 0.0;
        for (&yk, s) in y.iter().zip(&mech.species) {
            if yk > 0.0 {
                nt += yk / s.w;
            }
        }
        let mut s_x = 0.0;
        if nt > 0.0 {
            let inv_nt = 1.0 / nt;
            for (&yk, s) in y.iter().zip(&mech.species) {
                if yk > 0.0 {
                    let v = yk / s.w;
                    s_x -= RU * v * (v * inv_nt).ln();
                }
            }
        }
        Fz { mix: mech.mix(y), s_x }
    }
    fn s(&self, t: f64, p: f64) -> f64 {
        self.mix.s0(t) - self.mix.r * (p / P_REF).ln() + self.s_x
    }
    /// Temperature with entropy s at p (Newton, ∂s/∂T = c_p/T).
    fn t_of_sp(&self, s: f64, p: f64, guess: f64) -> f64 {
        let mut t = guess.clamp(100.0, 8000.0);
        for _ in 0..60 {
            let f = self.s(t, p) - s;
            let dt = f / (self.mix.cp(t) / t);
            let tn = (t - dt).clamp(0.5 * t, 1.5 * t).clamp(50.0, 9000.0);
            let done = (tn - t).abs() < 1e-11 * t;
            t = tn;
            if done {
                break;
            }
        }
        t
    }
    /// Pressure at which the entropy at T is s.
    fn p_of_st(&self, s: f64, t: f64) -> f64 {
        P_REF * ((self.s(t, P_REF) - s) / self.mix.r).exp()
    }
}

/// Cantera handle of the steady analysis (equilibrium fallback, finite-rate reactor), lazily opened
/// only if `Equil` falls back or `react()` is invoked.
pub struct Eq {
    file: String,
    phase: String,
    names: Vec<String>,
    gas: std::cell::OnceCell<(Gas, Option<Vec<usize>>)>,
    /// element-potential equilibrium (warm-started); Cantera's equilibrate is the fallback
    fast: Equil,
}

impl Eq {
    pub fn new(mech: &Mech) -> Result<Eq, String> {
        if !cantera::available() {
            return Err("Cantera is not linked (scripts/build_cantera.sh)".into());
        }
        Ok(Eq {
            file: mech.file.clone(),
            phase: mech.phase.clone(),
            names: mech.names(),
            gas: std::cell::OnceCell::new(),
            fast: Equil::new(mech),
        })
    }
    fn open_gas(file: &str, phase: &str, mech_names: &[String]) -> Result<(Gas, Option<Vec<usize>>), String> {
        let path = thermo::resolve(file).map(|p| p.display().to_string()).unwrap_or_else(|| file.to_string());
        let gas = Gas::new(&path, phase)?;
        let names = gas.species_names();
        if names.len() != mech_names.len() {
            return Err(format!(
                "Cantera reports {} species in {file} but the thermodynamic data has {}",
                names.len(),
                mech_names.len()
            ));
        }
        let map = if names != mech_names {
            Some(
                mech_names
                    .iter()
                    .map(|n| names.iter().position(|x| x == n).ok_or(format!("species {n} not found by Cantera")))
                    .collect::<Result<Vec<_>, _>>()?,
            )
        } else {
            None
        };
        Ok((gas, map))
    }
    fn gas(&self) -> Result<&(Gas, Option<Vec<usize>>), String> {
        if let Some(g) = self.gas.get() {
            return Ok(g);
        }
        let built = Self::open_gas(&self.file, &self.phase, &self.names)?;
        let _ = self.gas.set(built);
        Ok(self.gas.get().unwrap())
    }
    fn gas_mut(&mut self) -> Result<&mut (Gas, Option<Vec<usize>>), String> {
        if self.gas.get().is_none() {
            let built = Self::open_gas(&self.file, &self.phase, &self.names)?;
            let _ = self.gas.set(built);
        }
        Ok(self.gas.get_mut().unwrap())
    }
    fn to_ct(map: &Option<Vec<usize>>, y: &[f64]) -> Vec<f64> {
        match map {
            None => y.to_vec(),
            Some(m) => {
                let mut v = vec![0.0; y.len()];
                for (k, ck) in m.iter().enumerate() {
                    v[*ck] = y[k];
                }
                v
            }
        }
    }
    fn unmap_ct(map: &Option<Vec<usize>>, yc: &[f64]) -> Vec<f64> {
        match map {
            None => yc.to_vec(),
            Some(m) => m.iter().map(|ck| yc[*ck]).collect(),
        }
    }
    /// Equilibrium ("TP", "HP", "SP": second argument pressure) from (t, p, y): (T, Y).
    /// Equilibrium at (s, p) from the composition guess y and temperature guess t: (T, Y).
    fn sp(&self, mech: &Mech, s: f64, p: f64, y: &[f64], t: f64, warm: &mut Warm) -> Result<(f64, Vec<f64>), String> {
        if let Some(r) = self.fast.sp(mech, p, s, y, t, warm) {
            return Ok(r);
        }
        *warm = Warm::default();
        // Cantera's SP equilibrium keeps the entropy of its start state: a frozen state of entropy s at p
        let tg = Fz::new(mech, y).t_of_sp(s, p, t);
        self.equil("SP", tg, p, y)
    }
    /// Equilibrium at (h, p): (T, Y).
    fn hp(&self, mech: &Mech, h: f64, p: f64, y: &[f64], t: f64, warm: &mut Warm) -> Result<(f64, Vec<f64>), String> {
        if let Some(r) = self.fast.hp(mech, p, h, y, t, warm) {
            return Ok(r);
        }
        *warm = Warm::default();
        let tg = mech.mix(y).t_from_h(h, t);
        self.equil("HP", tg, p, y)
    }
    fn equil(&self, mode: &str, t: f64, p: f64, y: &[f64]) -> Result<(f64, Vec<f64>), String> {
        let (gas, map) = self.gas()?;
        let (te, yc) = gas.equilibrate(mode, t, p, &Self::to_ct(map, y))?;
        Ok((te, Self::unmap_ct(map, &yc)))
    }
    /// Adiabatic constant-volume reaction for dt; updates y, returns T.
    fn react(&mut self, t: f64, rho: f64, y: &mut Vec<f64>, dt: f64) -> Result<f64, String> {
        let (gas, map) = self.gas_mut()?;
        let mut yc = Self::to_ct(map, y);
        let te = gas.react_uv(t, rho, &mut yc, dt, 0.0, 0.0)?;
        let mut v = Self::unmap_ct(map, &yc);
        let s: f64 = v.iter().map(|x| x.max(0.0)).sum();
        if s > 0.0 {
            v.iter_mut().for_each(|x| *x = x.max(0.0) / s);
        }
        *y = v;
        Ok(te)
    }
}

/// Gas state at a station [SI]. `a_f` is the frozen sound speed.
#[derive(Clone, Debug)]
pub struct State {
    pub p: f64,
    pub t: f64,
    pub rho: f64,
    pub u: f64,
    pub h: f64,
    pub a_f: f64,
    pub y: Vec<f64>,
}

impl State {
    fn g(&self) -> f64 {
        self.rho * self.u
    }
}

fn state_of(mix: &Mix, p: f64, t: f64, h0: f64, y: Vec<f64>) -> State {
    let h = mix.h(t);
    let u = (2.0 * (h0 - h)).max(0.0).sqrt();
    State { p, t, rho: p / (mix.r * t), u, h, a_f: mix.sound(t), y }
}

/// Chemistry model of a steady solution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Model {
    Frozen,
    Equilibrium,
    FiniteRate,
}

impl Model {
    pub fn label(self) -> &'static str {
        match self {
            Model::Frozen => "frozen",
            Model::Equilibrium => "shifting equilibrium",
            Model::FiniteRate => "finite-rate",
        }
    }
}

/// An isentrope (s, h₀ fixed) at frozen composition or in shifting equilibrium, parameterized by p.
struct Isen<'a> {
    mech: &'a Mech,
    eq: Option<&'a Eq>,
    equil: bool,
    s: f64,
    h0: f64,
    fz: Fz,
    y0: Vec<f64>,
    t_last: f64,
    y_last: Vec<f64>,
    warm: Warm,
}

impl<'a> Isen<'a> {
    fn new(mech: &'a Mech, eq: Option<&'a Eq>, equil: bool, s: f64, h0: f64, t: f64, y: &[f64]) -> Isen<'a> {
        Isen {
            mech,
            eq,
            equil,
            s,
            h0,
            fz: Fz::new(mech, y),
            y0: y.to_vec(),
            t_last: t,
            y_last: y.to_vec(),
            warm: Warm::default(),
        }
    }

    fn state(&mut self, p: f64) -> Result<State, String> {
        if !self.equil {
            let t = self.fz.t_of_sp(self.s, p, self.t_last);
            self.t_last = t;
            return Ok(state_of(&self.fz.mix, p, t, self.h0, self.y0.clone()));
        }
        let eq = self.eq.ok_or("shifting equilibrium needs Cantera")?;
        // a frozen state of the target entropy at p: SP equilibrium keeps the entropy of its start state
        let (t, y) = eq.sp(self.mech, self.s, p, &self.y_last, self.t_last, &mut self.warm)?;
        if !t.is_finite() || t <= 0.0 {
            return Err(format!("SP equilibrium failed at p = {} Pa", crate::model::fmt_num(p)));
        }
        self.t_last = t;
        self.y_last.clone_from(&y);
        let mix = self.mech.mix(&y);
        Ok(state_of(&mix, p, t, self.h0, y))
    }

    /// Equilibrium sound speed a² = (∂p/∂ρ)_s along the isentrope; the frozen one at frozen composition.
    fn sound(&mut self, st: &State) -> Result<f64, String> {
        if !self.equil {
            return Ok(st.a_f);
        }
        let (t0, y0) = (self.t_last, self.y_last.clone());
        let a = self.state(st.p * (1.0 + 2e-4))?;
        let b = self.state(st.p * (1.0 - 2e-4))?;
        self.t_last = t0;
        self.y_last = y0;
        let d = (a.p - b.p) / (a.rho - b.rho);
        Ok(if d > 0.0 { d.sqrt() } else { st.a_f })
    }
}

/// Maximum of a unimodal function on [a, b] (golden section; ties move left).
fn golden_max(mut f: impl FnMut(f64) -> Result<f64, String>, mut a: f64, mut b: f64, tol: f64) -> Result<f64, String> {
    let gr = 0.5 * (5f64.sqrt() - 1.0);
    let (mut c, mut d) = (b - gr * (b - a), a + gr * (b - a));
    let (mut fc, mut fd) = (f(c)?, f(d)?);
    for _ in 0..200 {
        if (b - a).abs() <= tol {
            break;
        }
        if fc >= fd {
            b = d;
            d = c;
            fd = fc;
            c = b - gr * (b - a);
            fc = f(c)?;
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + gr * (b - a);
            fd = f(d)?;
        }
    }
    Ok(0.5 * (a + b))
}

/// Root of f in [a, b] with f(a)·f(b) ≤ 0 (Illinois regula falsi).
fn illinois(mut f: impl FnMut(f64) -> Result<f64, String>, mut a: f64, mut b: f64, xtol: f64) -> Result<f64, String> {
    let (mut fa, mut fb) = (f(a)?, f(b)?);
    if fa == 0.0 {
        return Ok(a);
    }
    if fb == 0.0 {
        return Ok(b);
    }
    if fa * fb > 0.0 {
        return Err("root not bracketed".into());
    }
    let mut side = 0;
    for _ in 0..200 {
        let c = (a * fb - b * fa) / (fb - fa);
        let fc = f(c)?;
        if fc == 0.0 || (b - a).abs() < xtol {
            return Ok(c);
        }
        if fc * fb < 0.0 {
            a = b;
            fa = fb;
            b = c;
            fb = fc;
            side = 0;
        } else {
            b = c;
            fb = fc;
            if side == 1 {
                fa *= 0.5;
            }
            side = 1;
        }
        if (b - a).abs() < xtol {
            return Ok(b);
        }
    }
    Ok(b)
}

/// Isentrope tabulated over ln p (descending from the stagnation pressure), its throat (maximum ρu).
struct Table {
    lp: Vec<f64>,
    g: Vec<f64>,
    t: Vec<f64>,
    warm: Vec<Warm>,
    throat: State,
    /// index of the table entry just above the throat pressure
    it: usize,
}

fn table(iso: &mut Isen, p0: f64, ratio_max: f64) -> Result<Table, String> {
    let per_decade = 40.0;
    let dl = std::f64::consts::LN_10 / per_decade;
    let (mut lp, mut g, mut t_tab, mut warm) = (vec![], vec![], vec![], vec![]);
    let mut l = (p0 * (1.0 - 1e-6)).ln();
    let mut gmax: f64 = 0.0;
    let mut l_step = (1.0 - 1e-4f64).ln().abs();
    loop {
        let s = iso.state(l.exp())?;
        gmax = gmax.max(s.g());
        lp.push(l);
        g.push(s.g());
        t_tab.push(s.t);
        warm.push(iso.warm.clone());
        let done = gmax > 0.0 && s.g() < gmax / (1.3 * ratio_max) && g.len() > 3;
        let t_floor = if iso.equil { 150.0 } else { 50.0 };
        let cold = s.t < t_floor;
        if done {
            break;
        }
        if cold {
            return Err(format!(
                "the expansion to area ratio {} leaves the thermodynamic data (T < {} K)",
                crate::model::fmt_num(ratio_max),
                t_floor as i32
            ));
        }
        // fine steps near the stagnation state (G ∝ √Δp), then uniform in ln p
        l -= l_step;
        l_step = (l_step * 2.0).min(dl);
    }
    let im = (0..g.len()).max_by(|a, b| g[*a].total_cmp(&g[*b])).unwrap_or(0);
    let (a, b) = (lp[(im + 1).min(lp.len() - 1)], lp[im.saturating_sub(1)]);
    if iso.equil && !warm[im].lam.is_empty() {
        iso.warm = warm[im].clone();
        iso.t_last = t_tab[im];
    }
    let lt = golden_max(|l| iso.state(l.exp()).map(|s| s.g()), a, b, 1e-12)?;
    let throat = iso.state(lt.exp())?;
    let it = lp.iter().position(|v| *v < lt).unwrap_or(lp.len()).saturating_sub(1);
    Ok(Table { lp, g, t: t_tab, warm, throat, it })
}

/// State where ρu = G*/ratio on the subsonic or supersonic branch.
fn at_ratio(iso: &mut Isen, tb: &Table, ratio: f64, supersonic: bool) -> Result<State, String> {
    let gs = tb.throat.g();
    let target = gs / ratio;
    if ratio <= 1.0 + 1e-12 {
        return Ok(tb.throat.clone());
    }
    let lt = tb.throat.p.ln();
    // bracket from the table (G rises towards the throat on both branches)
    let (a, b, seed) = if supersonic {
        let j =
            (tb.it + 1..tb.g.len()).find(|j| tb.g[*j] < target).ok_or("area ratio beyond the tabulated expansion")?;
        let hi = if j == tb.it + 1 { lt } else { tb.lp[j - 1].min(lt) };
        (tb.lp[j], hi, j)
    } else {
        let j =
            (0..=tb.it).rev().find(|j| tb.g[*j] < target).ok_or("contraction ratio beyond the tabulated isentrope")?;
        let lo = if j == tb.it { lt } else { tb.lp[j + 1].max(lt) };
        (lo, tb.lp[j], j)
    };
    if iso.equil && !tb.warm[seed].lam.is_empty() {
        iso.warm = tb.warm[seed].clone();
        iso.t_last = tb.t[seed];
    }
    let l = illinois(|l| iso.state(l.exp()).map(|s| (s.g() - target) / gs), a, b, 1e-12)?;
    iso.state(l.exp())
}

/// Normal shock (Rankine–Hugoniot): mass, momentum and energy across it, with the downstream density from
/// `eos(p, h) -> (ρ, T, Y)` (frozen through the shock or equilibrium on both sides). Fixed-point on ρ₁/ρ₂.
fn normal_shock(
    s1: &State,
    mut eos: impl FnMut(f64, f64) -> Result<(f64, f64, Vec<f64>), String>,
    mech: &Mech,
) -> Result<State, String> {
    let (r1, u1, p1, h1) = (s1.rho, s1.u, s1.p, s1.h);
    let mut e = 0.2;
    let mut last = None;
    for _ in 0..300 {
        let p2 = p1 + r1 * u1 * u1 * (1.0 - e);
        let h2 = h1 + 0.5 * u1 * u1 * (1.0 - e * e);
        let (r2, t2, y2) = eos(p2, h2)?;
        let en = r1 / r2;
        let done = (en - e).abs() < 1e-12;
        last = Some((p2, h2, r2, t2, y2));
        if done {
            break;
        }
        e = 0.5 * (e + en);
    }
    let (p2, h2, r2, t2, y2) = last.ok_or("normal shock: no iteration")?;
    let mix = mech.mix(&y2);
    Ok(State { p: p2, t: t2, rho: r2, u: r1 * u1 / r2, h: h2, a_f: mix.sound(t2), y: y2 })
}

/// Chamber (stagnation) state.
#[derive(Clone, Debug)]
pub struct Chamber {
    pub p0: f64,
    pub t0: f64,
    pub y0: Vec<f64>,
}

/// Options of the steady analysis.
#[derive(Clone, Copy, Debug)]
pub struct Opts {
    /// stations along the contour
    pub n: usize,
    /// finite-rate march steps
    pub n_kin: usize,
    /// frozen Mach number where the finite-rate march starts
    pub m_freeze: f64,
}

impl Default for Opts {
    fn default() -> Self {
        Opts { n: 200, n_kin: 200, m_freeze: 1.1 }
    }
}

/// Normal shock of a steady solution.
#[derive(Clone, Debug)]
pub struct Shock {
    /// position on the contour [m] (same x as the wall)
    pub x: f64,
    pub area_ratio: f64,
    pub mach: f64,
    pub p1: f64,
    pub p2: f64,
}

/// Thrust figures at one back pressure.
#[derive(Clone, Copy, Debug)]
pub struct Perf {
    pub thrust: f64,
    pub isp: f64,
    pub cf: f64,
}

fn perf(e: &State, mdot: f64, at: f64, ae: f64, p0: f64, pb: f64) -> Perf {
    let f = mdot * e.u + (e.p - pb) * ae;
    Perf { thrust: f, isp: f / (mdot * G0), cf: f / (p0 * at) }
}

/// Steady quasi-1D solution along the contour.
#[derive(Clone, Debug)]
pub struct Steady {
    pub model: Model,
    /// station positions on the contour [m]
    pub x: Vec<f64>,
    pub st: Vec<State>,
    /// Mach number with the sound speed of the model (equilibrium sound speed for shifting
    /// equilibrium, frozen otherwise)
    pub mach: Vec<f64>,
    pub mdot: f64,
    pub cstar: f64,
    pub throat: State,
    /// exit state of the shock-free (supersonic) expansion and its Mach number
    pub exit_sup: State,
    pub mach_exit_sup: f64,
    /// exit state with the back pressure (after a normal shock when there is one)
    pub exit: State,
    pub shock: Option<Shock>,
    pub at_pb: Perf,
    pub vacuum: Perf,
    /// finite-rate: position where the kinetics take over from equilibrium [m]
    pub x_freeze: Option<f64>,
    pub notes: Vec<String>,
}

/// Steady frozen or shifting-equilibrium flow along the contour with back pressure `pb`.
pub fn solve(
    mech: &Mech,
    eq: Option<&Eq>,
    ch: &Chamber,
    wall: &Contour,
    equil: bool,
    pb: f64,
    opt: &Opts,
) -> Result<Steady, String> {
    let fz0 = Fz::new(mech, &ch.y0);
    let h0 = fz0.mix.h(ch.t0);
    let s0 = fz0.s(ch.t0, ch.p0);
    let (xt, rt) = wall.throat();
    let at = PI * rt * rt;
    let ae = wall.exit_area();
    let ratio_max = (wall.r.iter().map(|r| PI * r * r).fold(0.0, f64::max) / at).max(ae / at);
    let mut iso = Isen::new(mech, eq, equil, s0, h0, ch.t0, &ch.y0);
    let tb = table(&mut iso, ch.p0, ratio_max * 1.02)?;
    let mdot = tb.throat.g() * at;
    let mut notes = vec![];
    // stations: equally spaced plus the throat
    let n = opt.n.max(10);
    let mut xs: Vec<f64> = (0..=n).map(|i| wall.x0() + wall.len() * i as f64 / n as f64).collect();
    xs.push(xt);
    xs.sort_by(|a, b| a.total_cmp(b));
    xs.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
    // shock-free exit
    let exit_sup = at_ratio(&mut iso, &tb, ae / at, true)?;
    let a_e = iso.sound(&exit_sup)?;
    let mach_exit_sup = exit_sup.u / a_e;
    // normal shock for the back pressure
    let mut shock: Option<(Shock, State)> = None;
    if pb > 0.0 {
        let p_sub = at_ratio(&mut iso, &tb, ae / at, false)?.p;
        // exit pressure after a shock at x (subsonic recovery to the exit area)
        let exit_after = |x: f64, iso: &mut Isen| -> Result<(State, State, State), String> {
            let s1 = at_ratio(iso, &tb, wall.area(x) / at, true)?;
            let s2 = if equil {
                let e = eq.ok_or("shifting equilibrium needs Cantera")?;
                let mut guess = (s1.t, s1.y.clone());
                let mut wh = Warm::default();
                normal_shock(
                    &s1,
                    |p, h| {
                        let (t, y) = e.hp(mech, h, p, &guess.1, guess.0, &mut wh)?;
                        guess = (t, y.clone());
                        let r = mech.mix(&y).r;
                        Ok((p / (r * t), t, y))
                    },
                    mech,
                )?
            } else {
                let mix = mech.mix(&s1.y);
                let mut tg = s1.t;
                normal_shock(
                    &s1,
                    |p, h| {
                        tg = mix.t_from_h(h, tg);
                        Ok((p / (mix.r * tg), tg, s1.y.clone()))
                    },
                    mech,
                )?
            };
            let fz2 = Fz::new(mech, &s2.y);
            let mut iso2 = Isen::new(mech, eq, equil, fz2.s(s2.t, s2.p), h0, s2.t, &s2.y);
            let target = mdot / ae;
            let gn = s2.g();
            // a shock at the exit itself (or round-off there): the post-shock state is the exit state
            let pe = if target >= gn * (1.0 - 1e-9) {
                s2.p
            } else {
                let mut hi = s2.p;
                let mut k = 0;
                loop {
                    hi *= 1.25;
                    k += 1;
                    let s = iso2.state(hi)?;
                    if s.g() < target || k > 200 {
                        break;
                    }
                }
                illinois(|l| iso2.state(l.exp()).map(|s| (s.g() - target) / gn), s2.p.ln(), hi.ln(), 1e-12)?.exp()
            };
            let se = iso2.state(pe)?;
            Ok((s1, s2, se))
        };
        let (_, s2e, _) = exit_after(wall.x1(), &mut iso)?;
        if pb >= p_sub {
            notes.push(format!(
                "back pressure {} Pa is at least the subsonic exit pressure {} Pa: the nozzle is not choked; the steady profiles assume a choked throat",
                crate::model::fmt_num(pb),
                crate::model::fmt_num(p_sub)
            ));
        } else if pb > s2e.p {
            // shock inside the divergent section: the exit pressure falls as the shock moves downstream
            let (mut lo, mut hi) = (xt, wall.x1());
            for _ in 0..60 {
                let m = 0.5 * (lo + hi);
                let (_, _, se) = exit_after(m, &mut iso)?;
                if se.p > pb {
                    lo = m;
                } else {
                    hi = m;
                }
                if hi - lo < 1e-9 * wall.len() {
                    break;
                }
            }
            let xsh = 0.5 * (lo + hi);
            let (s1, s2, _) = exit_after(xsh, &mut iso)?;
            let a1 = iso.sound(&s1)?;
            let sh = Shock { x: xsh, area_ratio: wall.area(xsh) / at, mach: s1.u / a1, p1: s1.p, p2: s2.p };
            shock = Some((sh, s2));
        }
    }
    // profile
    let (mut st, mut mach) = (vec![], vec![]);
    let mut iso2 = shock.as_ref().map(|(_, s2)| {
        let fz2 = Fz::new(mech, &s2.y);
        Isen::new(mech, eq, equil, fz2.s(s2.t, s2.p), h0, s2.t, &s2.y)
    });
    let shock_x = shock.as_ref().map(|s| s.0.x);
    if let Some(x) = shock_x {
        xs.push(x);
        xs.sort_by(|a, b| a.total_cmp(b));
    }
    let mut x_out = vec![];
    let mut after = false;
    for x in xs.iter() {
        let r = wall.area(*x) / at;
        let s = if *x < xt {
            at_ratio(&mut iso, &tb, r, false)?
        } else if shock_x.is_some_and(|xsh| *x > xsh || (after && *x >= xsh)) {
            // subsonic after the shock: ρu = ṁ/A on the post-shock isentrope
            let is2 = iso2.as_mut().unwrap();
            let s2 = &shock.as_ref().unwrap().1;
            let target = mdot / wall.area(*x);
            let gn = s2.g();
            let mut hi = s2.p.max(st.last().map(|s: &State| s.p).unwrap_or(s2.p));
            let lo = s2.p.min(hi) * 0.999_999;
            let mut k = 0;
            loop {
                hi *= 1.25;
                k += 1;
                if is2.state(hi)?.g() < target || k > 200 {
                    break;
                }
            }
            let l = illinois(|l| is2.state(l.exp()).map(|s| (s.g() - target) / gn), lo.ln(), hi.ln(), 1e-12)
                .or_else(|_| Ok::<f64, String>(s2.p.ln()))?;
            is2.state(l.exp())?
        } else {
            at_ratio(&mut iso, &tb, r, true)?
        };
        if shock_x == Some(*x) {
            // the shock station: upstream state, then the downstream one at the same x
            let a = iso.sound(&s)?;
            st.push(s.clone());
            mach.push(s.u / a);
            x_out.push(*x);
            let s2 = shock.as_ref().unwrap().1.clone();
            let is2 = iso2.as_mut().unwrap();
            let a2 = is2.sound(&s2)?;
            mach.push(s2.u / a2);
            st.push(s2);
            x_out.push(*x);
            after = true;
            continue;
        }
        let a = match (&mut iso2, after) {
            (Some(is2), true) => is2.sound(&s)?,
            _ => iso.sound(&s)?,
        };
        mach.push(s.u / a);
        st.push(s);
        x_out.push(*x);
    }
    let exit = st.last().cloned().unwrap_or(exit_sup.clone());
    let at_pb = perf(&exit, mdot, at, ae, ch.p0, pb);
    let vacuum = perf(&exit_sup, mdot, at, ae, ch.p0, 0.0);
    Ok(Steady {
        model: if equil { Model::Equilibrium } else { Model::Frozen },
        x: x_out,
        st,
        mach,
        mdot,
        cstar: ch.p0 * at / mdot,
        throat: tb.throat.clone(),
        exit_sup,
        mach_exit_sup,
        exit,
        shock: shock.map(|s| s.0),
        at_pb,
        vacuum,
        x_freeze: None,
        notes,
    })
}

/// Frozen state with entropy s, stagnation enthalpy h₀ and mass flux g on the supersonic (or
/// subsonic) branch: T from the maximum of ρu(T) along the frozen isentrope.
fn frozen_at_g(fz: &Fz, s: f64, h0: f64, g: f64, y: &[f64], supersonic: bool, t_guess: f64) -> Result<State, String> {
    let mix = fz.mix;
    let gof = |t: f64| -> f64 {
        let p = fz.p_of_st(s, t);
        p / (mix.r * t) * (2.0 * (h0 - mix.h(t))).max(0.0).sqrt()
    };
    let t_tot = mix.t_from_h(h0, t_guess);
    let t_lo = 120.0;
    let ts = golden_max(|t| Ok(gof(t)), t_lo, t_tot, 1e-10 * t_tot)?;
    if gof(ts) <= g {
        let p = fz.p_of_st(s, ts);
        return Ok(state_of(&mix, p, ts, h0, y.to_vec()));
    }
    let t = if supersonic {
        if gof(t_lo) > g {
            return Err("finite-rate march: the expansion leaves the thermodynamic data (T < 120 K)".into());
        }
        illinois(|t| Ok(gof(t) - g), t_lo, ts, 1e-11 * ts)?
    } else {
        illinois(|t| Ok(gof(t) - g), ts, t_tot, 1e-11 * ts)?
    };
    Ok(state_of(&mix, fz.p_of_st(s, t), t, h0, y.to_vec()))
}

/// Finite-rate flow: the shifting-equilibrium solution `eqs` up to the station where its frozen Mach number
/// reaches `m_freeze`, then a Strang-split march (frozen isentropic expansion at fixed ṁ and h₀ to the
/// half step, Cantera constant-(ρ, e) reactor for dx/u, frozen expansion to the full step) on stations
/// clustered quadratically towards the start. First order in the step (Lie projection on ṁ, h₀ per step;
/// observed 1.5–1.7 on clustered stations).
pub fn solve_kinetic(
    mech: &Mech,
    eq: &mut Eq,
    ch: &Chamber,
    wall: &Contour,
    eqs: &Steady,
    pb: f64,
    opt: &Opts,
) -> Result<Steady, String> {
    let (xt, rt) = wall.throat();
    let at = PI * rt * rt;
    let ae = wall.exit_area();
    let fz0 = Fz::new(mech, &ch.y0);
    let h0 = fz0.mix.h(ch.t0);
    let s0 = fz0.s(ch.t0, ch.p0);
    let mdot = eqs.mdot;
    let mut notes = vec![];
    let mf = |s: &State| s.u / s.a_f;
    // frozen Mach number of the equilibrium flow at x, reusing one warm-started Isen and
    // bracketing pressure from the already-computed shifting-equilibrium profile `eqs`.
    let state_eq = |x: f64, iso: &mut Isen| -> Result<State, String> {
        let target = mdot / wall.area(x);
        let gs = eqs.throat.g();
        let j = eqs.x.iter().position(|v| *v >= x).unwrap_or(eqs.x.len() - 1);
        let before_shock = eqs.shock.as_ref().is_none_or(|sh| x < sh.x);
        let p_j = eqs.st[j].p;
        let p_prev = if j > 0 { eqs.st[j - 1].p } else { eqs.throat.p };
        let lo_tight = (p_j.min(p_prev) * 0.9).max(1e-3);
        let hi_tight = (p_j.max(p_prev) * 1.1).min(eqs.throat.p);
        let l = if before_shock && hi_tight > lo_tight {
            match illinois(|l| iso.state(l.exp()).map(|s| (s.g() - target) / gs), lo_tight.ln(), hi_tight.ln(), 1e-12) {
                Ok(l) => l,
                Err(_) => {
                    let lo = (p_j.min(eqs.exit_sup.p) * 0.5).max(1e-3);
                    illinois(|l| iso.state(l.exp()).map(|s| (s.g() - target) / gs), lo.ln(), eqs.throat.p.ln(), 1e-12)?
                }
            }
        } else {
            let lo = (p_j.min(eqs.exit_sup.p) * 0.5).max(1e-3);
            illinois(|l| iso.state(l.exp()).map(|s| (s.g() - target) / gs), lo.ln(), eqs.throat.p.ln(), 1e-12)?
        };
        iso.state(l.exp())
    };
    let exit_eq = &eqs.exit_sup;
    let mut x_sw = None;
    let mut start_state: Option<State> = None;
    if mf(exit_eq) > opt.m_freeze {
        let mut iso = Isen::new(mech, Some(&*eq), true, s0, h0, eqs.throat.t, &eqs.throat.y);
        // Narrow [lo, hi] directly from the already-solved shifting-equilibrium stations `eqs`
        let (mut lo, mut hi) = (xt, wall.x1());
        for j in 1..eqs.x.len() {
            if eqs.x[j] <= xt {
                continue;
            }
            if eqs.shock.as_ref().is_some_and(|sh| eqs.x[j] >= sh.x) {
                break;
            }
            if mf(&eqs.st[j]) >= opt.m_freeze {
                lo = eqs.x[j - 1].max(xt);
                hi = eqs.x[j];
                iso.t_last = eqs.st[j - 1].t;
                iso.y_last.clone_from(&eqs.st[j - 1].y);
                break;
            }
        }
        let xtol = 1e-11 * wall.len().max(1e-6);
        let xs = match illinois(|x| state_eq(x, &mut iso).map(|s| mf(&s) - opt.m_freeze), lo, hi, xtol) {
            Ok(x) => x,
            Err(_) => {
                for _ in 0..50 {
                    let m = 0.5 * (lo + hi);
                    if mf(&state_eq(m, &mut iso)?) < opt.m_freeze {
                        lo = m;
                    } else {
                        hi = m;
                    }
                    if hi - lo <= xtol {
                        break;
                    }
                }
                0.5 * (lo + hi)
            }
        };
        start_state = Some(state_eq(xs, &mut iso)?);
        x_sw = Some(xs);
    }
    let Some(xs) = x_sw else {
        notes.push("the flow stays below the finite-rate start Mach number: shifting equilibrium throughout".into());
        let mut s = eqs.clone();
        s.model = Model::FiniteRate;
        s.notes.extend(notes);
        return Ok(s);
    };
    let mut x_out = vec![];
    let (mut st, mut mach) = (vec![], vec![]);
    for (i, x) in eqs.x.iter().enumerate() {
        if *x < xs {
            x_out.push(*x);
            st.push(eqs.st[i].clone());
            mach.push(eqs.mach[i]);
        }
    }
    let start = start_state.unwrap();
    let mut y = start.y.clone();
    let mut s = Fz::new(mech, &y).s(start.t, start.p);
    let mut cur = start.clone();
    x_out.push(xs);
    mach.push(mf(&start));
    st.push(start);
    let n = opt.n_kin.max(4);
    let xe = wall.x1();
    let xg: Vec<f64> = (0..=n).map(|k| xs + (xe - xs) * (k as f64 / n as f64).powi(2)).collect();
    for k in 0..n {
        let (xa, xb) = (xg[k], xg[k + 1]);
        let fz = Fz::new(mech, &y);
        let sm = frozen_at_g(&fz, s, h0, mdot / wall.area(0.5 * (xa + xb)), &y, true, cur.t)?;
        let dt = (xb - xa) / sm.u.max(1.0);
        let t2 = eq.react(sm.t, sm.rho, &mut y, dt)?;
        let fz2 = Fz::new(mech, &y);
        let p2 = sm.rho * fz2.mix.r * t2;
        s = fz2.s(t2, p2);
        cur = frozen_at_g(&fz2, s, h0, mdot / wall.area(xb), &y, true, t2)?;
        x_out.push(xb);
        mach.push(mf(&cur));
        st.push(cur.clone());
    }
    let mut at_pb = perf(&cur, mdot, at, ae, ch.p0, pb);
    if eqs.shock.is_some() {
        // the subsonic flow behind the shock is close to equilibrium: the shock and the performance at the
        // back pressure are those of shifting equilibrium
        notes.push("the back pressure puts a normal shock into the nozzle: the finite-rate profile is the shock-free expansion, the shock and the performance at the back pressure are those of shifting equilibrium".into());
        at_pb = eqs.at_pb;
    }
    let vacuum = perf(&cur, mdot, at, ae, ch.p0, 0.0);
    Ok(Steady {
        model: Model::FiniteRate,
        x: x_out,
        st,
        mach,
        mdot,
        cstar: ch.p0 * at / mdot,
        throat: eqs.throat.clone(),
        mach_exit_sup: mf(&cur),
        exit_sup: cur.clone(),
        exit: cur,
        shock: eqs.shock.clone(),
        at_pb,
        vacuum,
        x_freeze: Some(xs),
        notes,
    })
}

// ------------------------------------------------------------------------------------- ideal rocket

/// Area ratio A/A* of Mach number m (calorically perfect gas).
pub fn area_ratio(g: f64, m: f64) -> f64 {
    (1.0 / m) * ((2.0 / (g + 1.0)) * (1.0 + 0.5 * (g - 1.0) * m * m)).powf((g + 1.0) / (2.0 * (g - 1.0)))
}

/// Mach number of area ratio `eps` on the subsonic or supersonic branch.
pub fn mach_of_area(g: f64, eps: f64, supersonic: bool) -> f64 {
    let (mut lo, mut hi) = if supersonic { (1.0, 100.0) } else { (1e-9, 1.0) };
    for _ in 0..200 {
        let m = 0.5 * (lo + hi);
        let too_small = area_ratio(g, m) < eps;
        // supersonic: A/A* grows with M; subsonic: it falls
        if too_small == supersonic {
            lo = m;
        } else {
            hi = m;
        }
    }
    0.5 * (lo + hi)
}

/// Ideal rocket with constant γ (Sutton & Biblarz 2017, eqs. 3-25, 3-30, 3-32).
#[derive(Clone, Copy, Debug)]
pub struct Ideal {
    pub gamma: f64,
    pub cstar: f64,
    pub mach_e: f64,
    pub pe: f64,
    pub cf: f64,
    pub cf_vac: f64,
    pub mdot: f64,
    pub isp: f64,
    pub isp_vac: f64,
}

pub fn ideal(g: f64, r: f64, t0: f64, p0: f64, at: f64, eps: f64, pb: f64) -> Ideal {
    let k = (2.0 / (g + 1.0)).powf((g + 1.0) / (g - 1.0));
    let cstar = (g * r * t0).sqrt() / (g * k.sqrt());
    let me = mach_of_area(g, eps, true);
    let pe = p0 * (1.0 + 0.5 * (g - 1.0) * me * me).powf(-g / (g - 1.0));
    let cf_mom = (2.0 * g * g / (g - 1.0) * k * (1.0 - (pe / p0).powf((g - 1.0) / g))).sqrt();
    let cf = cf_mom + (pe - pb) / p0 * eps;
    let cf_vac = cf_mom + pe / p0 * eps;
    Ideal {
        gamma: g,
        cstar,
        mach_e: me,
        pe,
        cf,
        cf_vac,
        mdot: p0 * at / cstar,
        isp: cstar * cf / G0,
        isp_vac: cstar * cf_vac / G0,
    }
}

// ------------------------------------------------------------------------------------- runtime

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
];

const THERMAL_NAMES: &[(&str, &str)] = &[
    ("wall heat flow", "W"),
    ("Bartz throat film coefficient", "W/(m²·K)"),
    ("wall temperature", "K"),
];

/// Closed-form Bartz (1957) rocket nozzle convective heat-transfer correlation on the finite-volume grid.
///
/// For each axial cell $i$ with frustum surface area $\Delta A_{w,i}$ and area ratio $A_i/A_t$,
/// $$h_g(x_i) = \left[\frac{0.026}{D_t^{0.2}}\left(\frac{\mu_0^{0.2} c_{p,0}}{\Pr_0^{0.6}}\right)
///   \left(\frac{p_c}{c^*}\right)^{0.8}\left(\frac{D_t}{r_c}\right)^{0.1}\right]
///   \left(\frac{A_t}{A_i}\right)^{0.9}\sigma_B(x_i),$$
/// $$\sigma_B(x_i) = \left[\frac{1}{2}\frac{T_w}{T_0}\left(1 + \frac{\gamma - 1}{2}M_i^2\right) + \frac{1}{2}\right]^{-0.68}
///   \left[1 + \frac{\gamma - 1}{2}M_i^2\right]^{-0.12},\qquad
///   T_{aw,i} = T_{s,i}\left(1 + \Pr_0^{1/3}\frac{\gamma - 1}{2}M_i^2\right).$$
#[derive(Clone, Debug)]
pub struct BartzSpec {
    pub d_t: f64,
    pub r_c: f64,
    pub at: f64,
    pub pr0: f64,
    /// Lateral frustum wall surface area $\Delta A_{w,i}$ [m²] per cell.
    pub da_wall: Vec<f64>,
    /// Cell cross-sectional area $A_i$ [m²].
    pub ac: Vec<f64>,
}

impl BartzSpec {
    /// Evaluates gas-side film coefficient $h_g$ [W/(m²·K)] and adiabatic recovery temperature
    /// $T_{aw}$ [K] in cell `cell` from stagnation `(pc, t0, c_star, mu0, cp0, gamma)` and local `(ts, mach)`.
    #[inline]
    pub fn eval_cell(
        &self,
        cell: usize,
        pc: f64,
        t0: f64,
        c_star: f64,
        mu0: f64,
        cp0: f64,
        gamma: f64,
        ts: f64,
        mach: f64,
        tw: f64,
    ) -> (f64, f64) {
        let a_i = self.ac.get(cell).copied().unwrap_or(self.at).max(self.at);
        let ar = (a_i / self.at).max(1.0);
        let m2 = 0.5 * (gamma - 1.0).max(0.05) * mach * mach;
        let fac = 1.0 + m2;
        let t_ratio = (tw / t0.max(1.0)).clamp(0.05, 5.0);
        let sigma = (0.5 * t_ratio * fac + 0.5).powf(-0.68) * fac.powf(-0.12);
        let g_flux = (pc / c_star.max(1.0)).max(1e-6);
        let base = (0.026 / self.d_t.max(1e-6).powf(0.2))
            * (mu0.max(1e-8).powf(0.2) * cp0.max(100.0) / self.pr0.max(0.1).powf(0.6))
            * g_flux.powf(0.8)
            * (self.d_t.max(1e-6) / self.r_c.max(0.25 * self.d_t)).powf(0.1);
        let h_g = base * (1.0 / ar).powf(0.9) * sigma;
        let r_rec = self.pr0.clamp(0.1, 2.0).cbrt();
        let t_aw = ts.max(1.0) * (1.0 + r_rec * m2);
        (h_g, t_aw)
    }
}

/// A rocket nozzle of the gas network: its pipe, contour, outputs and the steady analysis settings.
pub struct NozzleRt {
    pub comp: String,
    pub pipe: usize,
    pub wall: Contour,
    pub at: f64,
    pub ae: f64,
    /// throat distance from the inlet [m]
    pub x_t: f64,
    /// thrust mount: (body, Chrono function of the thrust)
    pub body: Option<(i32, i32)>,
    pub steady: bool,
    pub kinetic: bool,
    pub opts: Opts,
    pub bartz: BartzSpec,
    pub wall_heat_active: bool,
    eq: Option<Eq>,
    species: Vec<usize>,
    out: Vec<f64>,
    /// thrust of the last step [N]
    pub thrust: f64,
}

/// Adds the pipe of a `gas_rocket_nozzle` to the network. The caller maps the interfaces 'in' / 'out' to the
/// pipe ends 0 / 1 and sets `body` when 'mount' is wired.
pub fn build(rt: &mut Runtime, p: &P, oxidizer: &str, log: &mut Vec<String>) -> Result<NozzleRt, String> {
    let name = p.comp.name.clone();
    let ctx = |e: String| if e.starts_with(&name) { e } else { format!("{name}: {e}") };
    let wall = contour_of(p)?;
    let n = p.int("ncells").map_err(ctx)?.max(20) as usize;
    let af = wall.faces(n);
    let y = super::link::composition(p, &rt.mech, oxidizer)?;
    let pi = rt.add_pipe(&name, wall.len(), af, p.num("p0").map_err(ctx)?, p.num("T0").map_err(ctx)?, 0.0, &y);
    let chem_s = p.choice("chem");
    let pp = &mut rt.pipes[pi];
    pp.report = false;
    pp.chem = match chem_s.as_str() {
        CHEM_EQ => ChemKind::Equilibrium,
        CHEM_KIN => ChemKind::Detailed,
        _ => ChemKind::None,
    };
    let (xt, r_t) = wall.throat();
    let at = PI * r_t * r_t;
    let ae = wall.exit_area();
    let pr0 = p.num("pr0").unwrap_or(0.72).clamp(0.1, 2.0);
    let r_curv_ratio = p.num("r_curv_ratio").unwrap_or(1.5).max(0.25);
    let dx = wall.len() / (n as f64);
    let x0 = wall.x0();
    let mut da_wall = Vec::with_capacity(n);
    let mut ac_wall = Vec::with_capacity(n);
    for i in 0..n {
        let rl = wall.r_at(x0 + i as f64 * dx);
        let rr = wall.r_at(x0 + (i + 1) as f64 * dx);
        let rc_mid = wall.r_at(x0 + (i as f64 + 0.5) * dx);
        da_wall.push(PI * (rl + rr) * dx.hypot(rr - rl));
        ac_wall.push(PI * rc_mid * rc_mid);
    }
    let bartz = BartzSpec { d_t: 2.0 * r_t, r_c: r_curv_ratio * r_t, at, pr0, da_wall, ac: ac_wall };
    pp.bartz = Some(std::sync::Arc::new(bartz.clone()));
    let wall_heat_choice = p.choice("wall_heat");
    let wall_heat_on = wall_heat_choice == "Bartz (1957)";
    if wall_heat_on {
        pp.t_wall = Some(p.num("t_wall").unwrap_or(600.0));
    }
    let steady = p.boolean("steady");
    let eq = if steady {
        match Eq::new(&rt.mech) {
            Ok(e) => Some(e),
            Err(e) => {
                log.push(format!("{name}: steady analysis without Cantera ({e}): frozen flow only"));
                None
            }
        }
    } else {
        None
    };
    if pp.chem != ChemKind::None && !rt.chem.has_cantera() {
        log.push(format!("warning: {name}: '{chem_s}' needs Cantera: equilibrium falls back to complete combustion and kinetics to a global one-step rate"));
    }
    let rc = wall.r[0];
    log.push(format!(
        "{name}: wall contour from x = {} to {} m, throat radius {} m at x = {} m, expansion ratio {}, contraction ratio {}, {n} cells of {} mm",
        crate::model::fmt_num(wall.x0()),
        crate::model::fmt_num(wall.x1()),
        crate::model::fmt_num(r_t),
        crate::model::fmt_num(xt),
        crate::model::fmt_num(ae / at),
        crate::model::fmt_num(rc * rc / (r_t * r_t)),
        crate::model::fmt_num(wall.len() / n as f64 * 1e3)
    ));
    let opts = Opts {
        n: p.int("n_steady").unwrap_or(200).max(10) as usize,
        n_kin: p.int("n_kin").unwrap_or(200).max(4) as usize,
        m_freeze: p.num("m_freeze").unwrap_or(1.1).max(1.0),
    };
    Ok(NozzleRt {
        comp: name,
        pipe: pi,
        x_t: xt - wall.x0(),
        wall,
        at,
        ae,
        body: None,
        steady,
        kinetic: p.boolean("kinetic"),
        opts,
        bartz,
        wall_heat_active: wall_heat_on,
        eq,
        species: rt.report_species.clone(),
        out: vec![0.0; NAMES.len() + if wall_heat_on { THERMAL_NAMES.len() } else { 0 } + rt.report_species.len()],
        thrust: 0.0,
    })
}

impl NozzleRt {
    /// Hands the true wall contour to the flow visualization: the sampled wall (decimated to at most 400
    /// points, the throat kept), the throat and exit stations, the normal shock and the back pressure
    /// (separation marker) as channels the viewer reads per frame.
    pub fn annotate(&self, layout: &mut super::viz::FlowLayout) {
        use super::viz::{DynMark, OutlineGeo};
        let Some(pg) = layout.pipes.iter_mut().find(|p| p.comp == self.comp) else { return };
        let w = &self.wall;
        let x0 = w.x0();
        let (xt, _) = w.throat();
        let stride = w.x.len().div_ceil(400).max(1);
        let it = w.x.iter().position(|x| *x >= xt).unwrap_or(0);
        let wall: Vec<[f32; 2]> = (0..w.x.len())
            .filter(|i| i % stride == 0 || *i == it || *i == w.x.len() - 1)
            .map(|i| [(w.x[i] - x0) as f32, w.r[i] as f32])
            .collect();
        let frame = pg.outline.as_ref().map(|o| o.frame).unwrap_or_else(|| {
            let n = pg.path.len().max(1) as f32;
            let c = pg.path.iter().fold([0.0f32; 2], |a, q| [a[0] + q[0] / n, a[1] + q[1] / n]);
            [c[0], c[1], crate::library::MAP_BOX[0], crate::library::MAP_BOX[1]]
        });
        let xt = (xt - x0) as f32;
        pg.outline = Some(OutlineGeo {
            wall,
            axisymmetric: true,
            throat: Some(xt),
            marks: vec![("throat".into(), xt), ("exit".into(), w.len() as f32)],
            dyn_marks: vec![DynMark {
                label: "normal shock".into(),
                comp: self.comp.clone(),
                channel: "shock position (from throat)".into(),
                offset: xt,
            }],
            back_pressure: Some((self.comp.clone(), "back pressure".into())),
            stations: vec![],
            frame,
        });
    }

    /// Channel labels (component, name, unit), in the order of [`NozzleRt::outputs`].
    pub fn labels(&self, mech: &Mech, out: &mut Vec<(String, String, String)>) {
        for (n, u) in NAMES {
            out.push((self.comp.clone(), n.to_string(), u.to_string()));
        }
        if self.wall_heat_active {
            for (n, u) in THERMAL_NAMES {
                out.push((self.comp.clone(), n.to_string(), u.to_string()));
            }
        }
        for k in &self.species {
            out.push((self.comp.clone(), format!("exit X {}", mech.species[*k].name), "-".into()));
        }
    }

    pub fn outputs(&self, out: &mut Vec<f64>) {
        out.extend_from_slice(&self.out);
    }

    /// Chamber and back-pressure volumes of the pipe ends.
    fn ends(&self, rt: &Runtime) -> (Option<usize>, Option<usize>) {
        let p = &rt.pipes[self.pipe];
        let v = |e: End| if let End::Vol(v) = e { Some(v) } else { None };
        (v(p.ends[0]), v(p.ends[1]))
    }

    /// Outputs of the current network state (after a study step).
    pub fn update(&mut self, rt: &Runtime) {
        let p = &rt.pipes[self.pipe];
        let n = p.n;
        let (vc, vb) = self.ends(rt);
        let (pc, tc) = match vc {
            Some(v) => (rt.vols[v].p, rt.vols[v].t),
            None => {
                let q = &p.prim[0];
                (q.p, q.t)
            }
        };
        let pb = vb.map(|v| rt.vols[v].p).unwrap_or(0.0);
        let it = ((self.x_t / p.dx) as usize).min(n - 1);
        let qt = &p.prim[it];
        let mdot_t = qt.rho * qt.u * p.ac[it];
        let qe = &p.prim[n - 1];
        let mdot_e = p.mdot_mean[1];
        let thrust = mdot_e * qe.u + (qe.p - pb) * self.ae;
        let isp = if mdot_e > 1e-9 { thrust / (mdot_e * G0) } else { 0.0 };
        let mdot_in = p.mdot_mean[0];
        let cstar = if mdot_in > 1e-9 { pc * self.at / mdot_in } else { 0.0 };
        let cf = thrust / (pc * self.at);
        // normal shock: the strongest supersonic-to-subsonic transition downstream of the throat
        let mut shock = (0.0, 0.0);
        let mut best: f64 = 1.0;
        for i in it..n - 1 {
            let (a, b) = (&p.prim[i], &p.prim[i + 1]);
            if a.u / a.c >= 1.0 && b.u / b.c < 1.0 {
                let lo = i.saturating_sub(1);
                let hi = (i + 2).min(n - 1);
                let ratio = p.prim[hi].p / p.prim[lo].p;
                if ratio > best.max(1.2) {
                    best = ratio;
                    shock = ((i + 1) as f64 * p.dx - self.x_t, p.af[i + 1] / self.at);
                }
            }
        }
        self.thrust = thrust;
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
            qt.u / qt.c,
            qe.u / qe.c,
            qe.p,
            qe.t,
            qe.u,
            pb,
            shock.0,
            shock.1,
        ];
        if self.wall_heat_active {
            let q0 = &p.prim[0];
            let t0_st = q0.t + 0.5 * q0.u * q0.u / q0.cp.max(1.0);
            let p0_st = q0.p * (t0_st / q0.t.max(1.0)).powf(q0.gamma / (q0.gamma - 1.0).max(0.05));
            let r_gas = q0.cp * (q0.gamma - 1.0) / q0.gamma.max(1.01);
            let g = q0.gamma.max(1.05);
            let cs_st = (g * r_gas * t0_st.max(1.0)).sqrt()
                / (g * (2.0 / (g + 1.0)).powf(0.5 * (g + 1.0) / (g - 1.0)));
            let mu0 = super::thermo::viscosity(t0_st);
            let tw_cur = p.t_wall.unwrap_or(0.0);
            let (hg_throat, _) = if p.t_wall.is_some() {
                self.bartz.eval_cell(it, p0_st, t0_st, cs_st, mu0, q0.cp, g, qt.t, qt.u / qt.c, tw_cur)
            } else {
                (0.0, qt.t)
            };
            o.push(-p.q_mean);
            o.push(hg_throat);
            o.push(tw_cur);
        }
        for k in &self.species {
            o.push(rt.x_frac(&p.y[(n - 1) * rt.ns..n * rt.ns], *k));
        }
        self.out = o;
    }

    /// Chamber state for the steady analysis: the chamber volume, else the stagnation state of the first cell.
    fn chamber(&self, rt: &Runtime) -> Chamber {
        let p = &rt.pipes[self.pipe];
        if let (Some(v), _) = self.ends(rt) {
            let v = &rt.vols[v];
            return Chamber { p0: v.p, t0: v.t, y0: v.y.clone() };
        }
        let q = &p.prim[0];
        let t0 = q.t + 0.5 * q.u * q.u / q.cp;
        Chamber { p0: q.p * (t0 / q.t).powf(q.gamma / (q.gamma - 1.0)), t0, y0: p.y[0..rt.ns].to_vec() }
    }

    /// Steady analysis of the final chamber state: curves, metrics and log lines.
    pub fn finish(
        &mut self,
        rt: &Runtime,
        metrics: &mut Vec<(String, String, f64, String)>,
        curves: &mut Vec<Curve>,
        log: &mut dyn FnMut(String),
    ) {
        let name = self.comp.clone();
        // transient result at the end of the run
        for (i, (n, u)) in NAMES.iter().enumerate() {
            if matches!(
                *n,
                "thrust"
                    | "specific impulse"
                    | "characteristic velocity c*"
                    | "thrust coefficient"
                    | "chamber pressure"
                    | "exit Mach number"
            ) {
                metrics.push((name.clone(), format!("{n} (final, transient)"), self.out[i], u.to_string()));
            }
        }
        if !self.steady {
            return;
        }
        let ch = self.chamber(rt);
        let (_, vb) = self.ends(rt);
        let pb = vb.map(|v| rt.vols[v].p).unwrap_or(0.0);
        let mech = rt.mech.clone();
        if ch.p0 <= 2.0 * pb.max(1.0) {
            log(format!(
                "{name}: steady analysis skipped: the chamber pressure {} Pa is too low for a choked nozzle",
                crate::model::fmt_num(ch.p0)
            ));
            return;
        }
        let x0 = self.wall.x0();
        let curve = |comp: &str, nm: &str, unit: &str, x: &[f64], y: Vec<f64>, log_y: bool| Curve {
            comp: comp.into(),
            name: nm.into(),
            x_name: "x from nozzle inlet".into(),
            x_unit: "m".into(),
            unit: unit.into(),
            x: x.iter().map(|v| v - x0).collect(),
            y,
            log_x: false,
            log_y,
            domain: CurveDomain::Nozzle,
        };
        curves.push(curve(&name, "wall radius", "m", &self.wall.x[..], self.wall.r.clone(), false));
        // ideal rocket with the frozen γ and R of the chamber gas
        let mix = mech.mix(&ch.y0);
        let eps = self.ae / self.at;
        let id = ideal(mix.gamma(ch.t0), mix.r, ch.t0, ch.p0, self.at, eps, pb);
        for (n, v, u) in [
            ("ideal rocket: γ (frozen, chamber)", id.gamma, "-"),
            ("ideal rocket: c*", id.cstar, "m/s"),
            ("ideal rocket: exit Mach number", id.mach_e, "-"),
            ("ideal rocket: C_F (back pressure)", id.cf, "-"),
            ("ideal rocket: C_F (vacuum)", id.cf_vac, "-"),
            ("ideal rocket: Isp (back pressure)", id.isp, "s"),
            ("ideal rocket: Isp (vacuum)", id.isp_vac, "s"),
            ("ideal rocket: mass flow", id.mdot, "kg/s"),
        ] {
            metrics.push((name.clone(), n.into(), v, u.into()));
        }
        let eq = self.eq.take();
        let mut sols: Vec<Steady> = vec![];
        match solve(&mech, None, &ch, &self.wall, false, pb, &self.opts) {
            Ok(s) => sols.push(s),
            Err(e) => log(format!("warning: {name}: steady frozen analysis failed: {e}")),
        }
        let mut eq = eq;
        if let Some(e) = eq.as_ref() {
            match solve(&mech, Some(e), &ch, &self.wall, true, pb, &self.opts) {
                Ok(s) => sols.push(s),
                Err(err) => log(format!("warning: {name}: steady shifting-equilibrium analysis failed: {err}")),
            }
        }
        let eq_sol = sols.iter().find(|s| s.model == Model::Equilibrium).cloned();
        if self.kinetic
            && let (Some(e), Some(se)) = (eq.as_mut(), eq_sol)
        {
            match solve_kinetic(&mech, e, &ch, &self.wall, &se, pb, &self.opts) {
                Ok(s) => sols.push(s),
                Err(err) => log(format!("warning: {name}: steady finite-rate analysis failed: {err}")),
            }
        }
        self.eq = eq;
        let sp: Vec<(usize, String)> = self.species.iter().map(|k| (*k, mech.species[*k].name.clone())).collect();
        for s in &sols {
            let comp = format!("{name} ({})", s.model.label());
            curves.push(curve(&comp, "Mach number", "-", &s.x[..], s.mach.clone(), false));
            curves.push(curve(&comp, "pressure", "Pa", &s.x[..], s.st.iter().map(|q| q.p).collect(), true));
            curves.push(curve(&comp, "temperature", "K", &s.x[..], s.st.iter().map(|q| q.t).collect(), false));
            curves.push(curve(&comp, "velocity", "m/s", &s.x[..], s.st.iter().map(|q| q.u).collect(), false));
            if self.wall_heat_active || rt.pipes[self.pipe].t_wall.is_some() {
                let tw = rt.pipes[self.pipe].t_wall.unwrap_or(600.0);
                let mu0 = super::thermo::viscosity(ch.t0);
                let cp0 = mix.cp(ch.t0);
                let g0 = mix.gamma(ch.t0);
                let mut q_total_bartz = 0.0;
                let mut hg_curve = Vec::with_capacity(s.x.len());
                let mut qw_curve = Vec::with_capacity(s.x.len());
                let nx_s = s.x.len();
                for k in 0..nx_s {
                    let xl = if k == 0 { s.x[0] } else { 0.5 * (s.x[k - 1] + s.x[k]) };
                    let xr = if k + 1 == nx_s { s.x[nx_s - 1] } else { 0.5 * (s.x[k] + s.x[k + 1]) };
                    let dxs = (xr - xl).abs();
                    let rl = self.wall.r_at(xl);
                    let rr = self.wall.r_at(xr);
                    let da = PI * (rl + rr) * dxs.hypot(rr - rl);
                    let mut tmp_bartz = self.bartz.clone();
                    tmp_bartz.ac = vec![self.wall.area(s.x[k])];
                    let (hg, taw) = tmp_bartz.eval_cell(0, ch.p0, ch.t0, s.cstar, mu0, cp0, g0, s.st[k].t, s.mach[k], tw);
                    let qw = hg * (taw - tw);
                    q_total_bartz += qw * da;
                    hg_curve.push(hg);
                    qw_curve.push(qw);
                }
                curves.push(curve(&comp, "Bartz film coefficient h_g", "W/(m²·K)", &s.x[..], hg_curve, false));
                curves.push(curve(&comp, "wall heat flux", "W/m²", &s.x[..], qw_curve, false));
                metrics.push((comp.clone(), "Bartz total wall heat load".into(), q_total_bartz, "W".into()));
            }
            for (k, n) in &sp {
                let xk: Vec<f64> =
                    s.st.iter()
                        .map(|q| {
                            let w = mech.mean_w(&q.y);
                            q.y[*k] * w / mech.species[*k].w
                        })
                        .collect();
                curves.push(curve(&comp, &format!("X {n}"), "-", &s.x[..], xk, false));
            }
            let mut m = |n: &str, v: f64, u: &str| metrics.push((comp.clone(), n.into(), v, u.into()));
            m("characteristic velocity c*", s.cstar, "m/s");
            m("mass flow", s.mdot, "kg/s");
            m("throat pressure", s.throat.p, "Pa");
            m("throat temperature", s.throat.t, "K");
            m("exit Mach number (shock-free)", s.mach_exit_sup, "-");
            m("exit pressure (shock-free)", s.exit_sup.p, "Pa");
            m("exit temperature (shock-free)", s.exit_sup.t, "K");
            m("thrust (back pressure)", s.at_pb.thrust, "N");
            m("thrust coefficient (back pressure)", s.at_pb.cf, "-");
            m("specific impulse (back pressure)", s.at_pb.isp, "s");
            m("thrust (vacuum)", s.vacuum.thrust, "N");
            m("thrust coefficient (vacuum)", s.vacuum.cf, "-");
            m("specific impulse (vacuum)", s.vacuum.isp, "s");
            if let Some(sh) = &s.shock {
                m("shock position (from throat)", sh.x - self.wall.throat().0, "m");
                m("shock area ratio", sh.area_ratio, "-");
                m("Mach number before the shock", sh.mach, "-");
            }
            if let Some(xf) = s.x_freeze {
                m("finite-rate start (from throat)", xf - self.wall.throat().0, "m");
            }
            log(format!(
                "{name} steady {}: c* = {} m/s, ṁ = {} kg/s, exit Mach {}, Isp = {} s at {} Pa back pressure, {} s in vacuum{}",
                s.model.label(),
                crate::model::fmt_num(s.cstar),
                crate::model::fmt_num(s.mdot),
                crate::model::fmt_num(s.mach_exit_sup),
                crate::model::fmt_num(s.at_pb.isp),
                crate::model::fmt_num(pb),
                crate::model::fmt_num(s.vacuum.isp),
                s.shock
                    .as_ref()
                    .map(|sh| format!(", normal shock at A/A_t = {}", crate::model::fmt_num(sh.area_ratio)))
                    .unwrap_or_default()
            ));
            for n in &s.notes {
                log(format!("{name} ({}): {n}", s.model.label()));
            }
            if s.shock.is_none() && pb > 0.0 && s.exit_sup.p < 0.4 * pb {
                log(format!(
                    "warning: {name} ({}): exit pressure {} Pa < 0.4 × back pressure: a real nozzle would separate from the wall (Summerfield criterion); the inviscid quasi-1D flow stays attached",
                    s.model.label(),
                    crate::model::fmt_num(s.exit_sup.p)
                ));
            }
        }
        log(format!(
            "{name} ideal rocket (γ = {}): c* = {} m/s, C_F = {} ({} vacuum), Isp = {} s ({} s vacuum), exit Mach {}",
            crate::model::fmt_num(id.gamma),
            crate::model::fmt_num(id.cstar),
            crate::model::fmt_num(id.cf),
            crate::model::fmt_num(id.cf_vac),
            crate::model::fmt_num(id.isp),
            crate::model::fmt_num(id.isp_vac),
            crate::model::fmt_num(id.mach_e)
        ));
    }
}

// ------------------------------------------------------------------------------------- checks

/// Model checks of the rocket nozzles.
pub fn validate(p: &Project, out: &mut Vec<Issue>) {
    let wired = |id: u32, interface: &str| {
        p.connections
            .iter()
            .any(|c| (c.a.comp == id && c.a.interface == interface) || (c.b.comp == id && c.b.interface == interface))
    };
    let peers = |id: u32, interface: &str| -> Vec<&Component> {
        p.connections
            .iter()
            .filter_map(|c| {
                if c.a.comp == id && c.a.interface == interface {
                    Some(c.b.comp)
                } else if c.b.comp == id && c.b.interface == interface {
                    Some(c.a.comp)
                } else {
                    None
                }
            })
            .filter_map(|i| p.comp(i))
            .collect()
    };
    for c in p.components.iter().filter(|c| c.kind == KIND) {
        let id = Some(c.id);
        let mut err = |m: String| out.push(Issue { error: true, comp: id, conn: None, msg: m });
        if !wired(c.id, "in") {
            err("wire 'in' to the combustion chamber (Combustor or Volume): its gas is the stagnation state of the nozzle".into());
        }
        if !wired(c.id, "out") {
            err("wire 'out' to an Ambient / Open End: the back pressure the nozzle discharges into".into());
        }
        let pp = P { comp: c, project: p, case: 0 };
        if let Err(e) = contour_of(&pp) {
            err(e);
        }
        let mut warn = |m: String| out.push(Issue { error: false, comp: id, conn: None, msg: m });
        if wired(c.id, "in")
            && !peers(c.id, "in").iter().any(|x| matches!(x.kind.as_str(), "gas_combustor" | "gas_volume"))
        {
            warn(
                "'in' is not wired to a Combustor or Volume: the stagnation state is taken from the first cell".into(),
            );
        }
        let chem = match c.params.get("chem") {
            Some(Value::Choice(s)) => s.clone(),
            _ => CHEM_EQ.to_string(),
        };
        if chem != CHEM_FROZEN && !cantera::available() {
            warn(format!(
                "'{chem}' needs Cantera (scripts/build_cantera.sh): without it equilibrium is complete combustion and kinetics a global one-step rate"
            ));
        }
        if p.study.kind != crate::model::StudyKind::Transient {
            warn("the rocket nozzle runs in the Transient study only".into());
        }
        let model = match c.params.get("model") {
            Some(Value::Choice(s)) => s.clone(),
            _ => MODEL_Q1D.to_string(),
        };
        if model == MODEL_Q1D {
            if wired(c.id, "heat") || pp.choice("wall_heat") == "Bartz (1957)" {
                if !(pp.num("t_wall").unwrap_or(600.0) > 0.0) {
                    out.push(Issue {
                        error: true,
                        comp: id,
                        conn: None,
                        msg: "the nozzle wall temperature T_wall must be positive [K]".into(),
                    });
                }
                if !(pp.num("pr0").unwrap_or(0.72) > 0.0) {
                    out.push(Issue {
                        error: true,
                        comp: id,
                        conn: None,
                        msg: "chamber gas Prandtl number Pr_0 must be positive".into(),
                    });
                }
                if !(pp.num("r_curv_ratio").unwrap_or(1.5) > 0.0) {
                    out.push(Issue {
                        error: true,
                        comp: id,
                        conn: None,
                        msg: "throat curvature ratio r_c / r_t must be positive".into(),
                    });
                }
            }
            continue;
        }
        if wired(c.id, "heat") {
            warn("Bartz wall heat transfer via 'heat' is implemented for Quasi-1D nozzle models only".into());
        }
        let mut err = |m: String| out.push(Issue { error: true, comp: id, conn: None, msg: m });
        if wired(c.id, "in")
            && !peers(c.id, "in").iter().any(|x| matches!(x.kind.as_str(), "gas_combustor" | "gas_volume"))
        {
            err(format!(
                "the {model} model needs a Combustor or Volume at 'in': its gas is the stagnation state of the inflow"
            ));
        }
        if wired(c.id, "out")
            && !peers(c.id, "out")
                .iter()
                .any(|x| matches!(x.kind.as_str(), "gas_ambient" | "gas_volume" | "gas_combustor"))
        {
            err(format!("the {model} model needs an Ambient or Volume at 'out' (the back pressure)"));
        }
        let (nx, nr, nt) =
            (pp.int("n_ax").unwrap_or(120), pp.int("n_rad").unwrap_or(30), pp.int("n_theta").unwrap_or(24));
        if nx < 20 || nr < 4 {
            err("at least 20 axial and 4 radial cells".into());
        }
        let dim3 = model == MODEL_3D;
        if dim3 && (nt < 8 || nt % 4 != 0) {
            err("'Cells around the axis' must be a multiple of 4 and at least 8".into());
        }
        let asym = pp.num("pb_asym").unwrap_or(0.0);
        if dim3 && asym.abs() >= 1.0 {
            err("the back-pressure asymmetry δ must be within −1 … 1".into());
        }
        let mut warn = |m: String| out.push(Issue { error: false, comp: id, conn: None, msg: m });
        let cfl = pp.num("cfl").unwrap_or(0.45);
        if !(0.05..=0.9).contains(&cfl) {
            warn("the Courant number is clamped to 0.05 … 0.9 (0.3–0.6 recommended)".into());
        }
        let ext = match c.params.get("domain") {
            Some(Value::Choice(d)) if d == DOMAIN_EXT => {
                Some((pp.int("ext_nx").unwrap_or(40).max(2) as usize, pp.int("ext_nr").unwrap_or(12).max(1) as usize))
            }
            _ => None,
        };
        if ext.is_some() {
            if pp.num("ext_len").unwrap_or(10.0) < 1.0 || pp.num("ext_rad").unwrap_or(3.0) < 1.2 {
                warn(
                    "the external region should reach at least 1 exit radius downstream and 1.2 exit radii outwards"
                        .into(),
                );
            }
            if !dim3
                && let Ok(v) = pp.vec3("v_amb")
                && let Ok(d) = pp.vec3("dir")
            {
                let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-12);
                let along = (v[0] * d[0] + v[1] * d[1] + v[2] * d[2]) / l;
                let cross = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] - along * along).max(0.0).sqrt();
                if cross > 1e-6 {
                    warn(format!(
                        "the 2D axisymmetric model uses only the axial component of the ambient flow velocity: the cross flow of {} m/s is ignored (use 3D)",
                        crate::model::fmt_num(cross)
                    ));
                }
            }
        }
        let cells =
            super::nozzle_fv::grid::n_cells(nx.max(8) as usize, nr.max(3) as usize, nt.max(8) as usize, !dim3, ext);
        if cells > 250_000 {
            warn(format!("{cells} cells: expect a long run (the explicit time step is set by the smallest cell)"));
        }
    }
}

// ------------------------------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    /// Equilibrium products of gaseous H2/O2 at O/F = 6, 7 MPa (Gibbs minimization with the h2o2.yaml
    /// NASA-7 data, independent numpy calculation): T0 = 3595.217 K. Mass fractions of H2, H, O, O2, OH, H2O, HO2, H2O2.
    const Y_CH: [(&str, f64); 8] = [
        ("H2", 0.038108),
        ("H", 0.003341),
        ("O", 0.006622),
        ("O2", 0.012951),
        ("OH", 0.069539),
        ("H2O", 0.869274),
        ("HO2", 0.000120),
        ("H2O2", 0.000044),
    ];

    fn chamber(mech: &Mech) -> Chamber {
        let mut y = vec![0.0; mech.n()];
        for (n, v) in Y_CH {
            y[mech.index(n).unwrap()] = v;
        }
        let s: f64 = y.iter().sum();
        y.iter_mut().for_each(|v| *v /= s);
        Chamber { p0: 7e6, t0: 3595.217, y0: y }
    }

    #[test]
    fn contour_builtin() {
        let g = bell_geom(&BellSpec::default()).unwrap();
        let c = wall_of(&g).unwrap();
        let (xt, rt) = c.throat();
        assert!(xt.abs() < 1e-3 && (rt - 0.025).abs() < 1e-6, "throat {xt} {rt}");
        assert!((c.exit_area() / (PI * rt * rt) - 40.0).abs() < 1e-6);
        // 80 % of the 15° cone length from the throat
        let le = 0.8 * (40f64.sqrt() - 1.0) * 0.025 / 15f64.to_radians().tan();
        assert!((c.x1() - le).abs() < 1e-9);
        let back = crate::geom2d::Geom2D::from_json(&g.to_json()).unwrap();
        assert_eq!(back, g);
    }

    #[test]
    fn ideal_area_mach() {
        // Anderson, Modern Compressible Flow: γ = 1.4, A/A* = 4 → M = 2.94 (supersonic), 0.147 (subsonic)
        assert!((mach_of_area(1.4, 4.0, true) - 2.9402).abs() < 1e-3);
        assert!((mach_of_area(1.4, 4.0, false) - 0.1465).abs() < 1e-3);
        let id = ideal(1.4, 287.0, 300.0, 1e5, 1.0, 4.0, 0.0);
        assert!((id.pe / 1e5 - 0.02980).abs() < 1e-4);
    }

    #[test]
    fn frozen_h2o2_matches_prototype() {
        let mech = thermo::load("h2o2.yaml", "").unwrap();
        let wall = wall_of(&bell_geom(&BellSpec::default()).unwrap()).unwrap();
        let ch = chamber(&mech);
        let s = solve(&mech, None, &ch, &wall, false, 0.0, &Opts::default()).unwrap();
        // independent numpy calculation (same NASA data): c* = 2314.84 m/s, Isp_vac = 439.69 s, exit 12.64 kPa, 1105.9 K
        assert!((s.cstar / 2314.84 - 1.0).abs() < 5e-4, "c* {}", s.cstar);
        assert!((s.vacuum.isp / 439.69 - 1.0).abs() < 5e-4, "Isp {}", s.vacuum.isp);
        assert!((s.exit_sup.p / 12642.8 - 1.0).abs() < 2e-3, "pe {}", s.exit_sup.p);
        // throat at the maximum mass flux: u* equals the frozen sound speed
        assert!((s.throat.u / s.throat.a_f - 1.0).abs() < 1e-4);
        // normal shock for 5 bar back pressure: A_s/A_t = 23.06 (numpy calculation)
        let s5 = solve(&mech, None, &ch, &wall, false, 5e5, &Opts::default()).unwrap();
        let sh = s5.shock.expect("shock");
        assert!((sh.area_ratio / 23.064 - 1.0).abs() < 2e-3, "A_s/A_t {}", sh.area_ratio);
        assert!((s5.exit.p / 5e5 - 1.0).abs() < 1e-4, "exit pressure {}", s5.exit.p);
    }
}
