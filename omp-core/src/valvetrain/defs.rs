//! Component definitions of the valvetrain domain (`vt_*`): cams, followers, pushrods, rockers, desmodromic closing arms,
//! hydraulic lost-motion links, valves, springs and camless actuators.

use super::cam::{Family, Lobe};
use crate::library::{
    Cat, CompDef, Dim, Domain, InterfaceDef, ParamDef, Side, boolean, choice, func, int, interface, num, vec3,
};
use crate::model::FnSpec;
use std::f64::consts::PI;

/// Whether `kind` is a valvetrain component.
pub fn is_vt(kind: &str) -> bool {
    kind.starts_with("vt_")
}

pub const PROFILES: &[&str] = &[
    "Polynomial 3-4-5",
    "Polynomial 4-5-6-7 (zero jerk)",
    "Polydyne (high speed)",
    "Cycloidal",
    "Harmonic",
    "Lift table / data file (spline)",
];
/// Generated lobe families.
pub const GENERATED: &[&str] =
    &["Polynomial 3-4-5", "Polynomial 4-5-6-7 (zero jerk)", "Polydyne (high speed)", "Cycloidal", "Harmonic"];
pub const FACES: &[&str] = &["Flat tappet face", "Crowned (mushroom) tappet face", "Roller"];
pub const SPRINGS: &[&str] =
    &["Linear coil spring", "Coil spring with coil bind", "Force over compression (table)", "Pneumatic (gas spring)"];
pub const HYD_MODES: &[&str] = &["Solenoid window (lost motion)", "Closed (rigid oil column)"];
pub const SPEED_DRIVES: &[&str] = &["Shaft interface (Chrono shaft)", "Speed function"];

fn vi(name: &str, side: Side) -> InterfaceDef {
    interface(name, Domain::Valvetrain, false, side)
}

fn object(kind: &str) -> &'static str {
    match kind {
        "vt_cam" => {
            "Valvetrain engine: cam lobe (generated or tabulated lift) on a camshaft driven by a Chrono shaft or a speed function"
        }
        "vt_tappet" => {
            "Valvetrain engine: lumped tappet / bucket / roller lifter with lash and optional hydraulic lash adjuster"
        }
        "vt_pushrod" => "Valvetrain engine: pushrod (axial stiffness, mass, Euler buckling load)",
        "vt_rocker" => "Valvetrain engine: rocker arm / finger follower (ratio, inertia, stiffness, lash)",
        "vt_desmo" => "Valvetrain engine: desmodromic closing arm (positive closing contact, unilateral)",
        "vt_hydraulic" => {
            "Valvetrain engine: hydraulic lost-motion link (oil chamber with spill valve and refill check valve)"
        }
        "vt_valve" => {
            "Valvetrain engine: poppet valve (mass, seat contact) with float, bounce and seating-velocity diagnostics"
        }
        "vt_spring" => "Valvetrain engine: valve spring (linear, coil bind, tabulated or pneumatic)",
        "vt_actuator" => {
            "Valvetrain engine: camless electro-hydraulic valve actuator (supply and drain spool valves switched at crank angles)"
        }
        _ => "Valvetrain engine",
    }
}

fn cv(
    kind: &'static str,
    name: &'static str,
    icon: &'static str,
    description: &'static str,
    interfaces: Vec<InterfaceDef>,
    params: Vec<ParamDef>,
) -> CompDef {
    CompDef {
        kind,
        name,
        dim: Dim::D0,
        cat: Cat::Valvetrain,
        also: &[],
        icon,
        chrono: object(kind),
        description,
        interfaces,
        params,
    }
}

/// Lift table of a harmonic lobe of 8 mm and 70° flanks, the default of the table profile.
fn default_table() -> FnSpec {
    let l = Lobe {
        family: Family::Harmonic,
        lift: 0.008,
        nose: PI,
        dur_open: 70f64.to_radians(),
        dur_close: 70f64.to_radians(),
        ramp_h: 0.0,
        ramp_dur: 0.0,
        nose_acc: 0.0,
        n: 1,
    };
    FnSpec::Table { pts: (0..72).map(|i| [i as f64 * 5.0, l.eval((i as f64 * 5.0).to_radians())[0] * 1e3]).collect() }
}

/// Contact geometry of the component that the cam acts on (Hertz stress, curvature and undercut checks).
fn contact_params(default_face: &'static str) -> Vec<ParamDef> {
    vec![
        choice("face", "Contact with the cam", "Cam contact", FACES, default_face).help("Shape of the follower face: flat, crowned or a roller. It sets the effective radius of curvature of the Hertz contact and the undercut check of the cam (only used where the cam acts on this component)."),
        num("r_face", "Face radius", "Cam contact", "mm", 16.0).when("face", &["Flat tappet face", "Crowned (mushroom) tappet face"]).help("Radius of the flat face (limits the offset of the contact point from the follower axis, which is |dh/dφ| for a flat follower)."),
        num("r_crown", "Crown radius", "Cam contact", "mm", 800.0).when("face", &["Crowned (mushroom) tappet face"]).help("Spherical crown of the face; a large radius approaches the flat tappet."),
        num("r_roller", "Roller radius", "Cam contact", "mm", 9.0).when("face", &["Roller"]).help("Radius of the roller: the cam profile must keep its radius of curvature above it (undercut check)."),
    ]
}

/// Lash and hydraulic lash adjuster of the link that enters a component.
fn lash_params() -> Vec<ParamDef> {
    vec![
        num("lash", "Valve lash (clearance)", "Lash", "mm", 0.0).help("Clearance of the link that enters this component, taken up before the valve starts to open (the ramps of the cam profile make the contact velocity at the take-up small). With a lash adjuster this is the clearance the adjuster must take up at the start."),
        boolean("hla", "Hydraulic lash adjuster", "Lash", false).help("A plunger that extends to take up the clearance (refill from the oil gallery) and collapses slowly under load (leak-down). The valve lift is then lost by the collapse speed of the plunger over the duration of the lift."),
        num("hla_travel", "Plunger travel", "Lash", "mm", 1.0).when("hla", &["true"]).help("Largest extension of the plunger."),
        num("hla_leak", "Leak-down rate at 1000 N", "Lash", "mm/s", 0.3).when("hla", &["true"]).help("Collapse speed of the plunger per load: proportional to the force on the adjuster (the leak-down gap flow of the oil)."),
        num("hla_fill_v", "Extension speed", "Lash", "mm/s", 8.0).when("hla", &["true"]).help("Largest extension speed of the plunger while the clearance is open (the plunger spring and the oil refill)."),
        num("hla_tau", "Extension time constant", "Lash", "s", 0.004).when("hla", &["true"]).help("The plunger extends with the speed clearance / time constant, limited by the extension speed."),
    ]
}

fn link_params(k_default: f64, k_help: &'static str) -> Vec<ParamDef> {
    vec![
        num("k_in", "Stiffness of the entering contact", "Stiffness", "N/mm", k_default).help(k_help),
        num("zeta", "Damping ratio of the entering contact", "Stiffness", "-", 0.1).help("Contact damping c = 2·ζ·sqrt(k·m) with the mass of this component: it dissipates the impact energy of the take-up of the lash and of the re-contact after float. ζ = 0.05…0.2 for steel contacts."),
    ]
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `vt_pushrod`.
    pub struct VtPushrodParams {
        mass: num("Mass", "Main", "g", 55.0)
            .help("Mass of the rod including the cups (half moves with each end)."),
        length: num("Length", "Main", "mm", 200.0)
            .help("Overall length L [mm] of the pushrod between cup centers; governs axial stiffness E·A/L and Euler buckling load π²·E·I/(K·L)²."),
        diameter: num("Outer diameter", "Main", "mm", 8.0)
            .help("Outer diameter [mm] of the pushrod (tube or solid rod); sets cross-sectional area A and second moment of area I."),
        wall: num("Wall thickness", "Main", "mm", 1.2)
            .help("0 for a solid rod."),
        e_mod: num("Young's modulus", "Main", "GPa", 210.0)
            .help("210 steel, 70 aluminium, 115 titanium."),
        k_end: num("End factor of the buckling length", "Main", "-", 1.0)
            .help("Effective length factor K of the Euler load π²·E·I/(K·L)²: 1 for pinned ends (ball-and-cup)."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `vt_spring`.
    pub struct VtSpringParams {
        spring_type("type"): choice("Type", "Spring", SPRINGS, SPRINGS[0])
            .help("Spring force law: linear coil F = F₀ + k·x, coil spring with extra coil-bind stiffness above bind_at, piecewise-linear force table, or polytropic pneumatic gas spring."),
        preload: num("Installed force (valve closed)", "Spring", "N", 200.0)
            .when("type", &["Linear coil spring", "Coil spring with coil bind"])
            .help("Force with the valve on its seat (installed height)."),
        rate: num("Spring rate", "Spring", "N/mm", 30.0)
            .when("type", &["Linear coil spring", "Coil spring with coil bind"])
            .help("Linear coil spring stiffness k [N/mm] in F(x) = F₀ + k·x over valve lift x."),
        bind_at: num("Compression to coil bind", "Spring", "mm", 11.5)
            .when("type", &["Coil spring with coil bind"])
            .help("Valve lift at which the coils touch: above it the spring gets the extra rate below."),
        bind_rate: num("Extra rate after bind", "Spring", "N/mm", 600.0)
            .when("type", &["Coil spring with coil bind"])
            .help("Additional coil-bind stiffness [N/mm] added to the spring rate once compression exceeds Compression to coil bind."),
        table: func("Force over compression", "Spring", "compression [mm]", "N", FnSpec::Table { pts: vec![[0.0, 200.0], [6.0, 380.0], [12.0, 560.0]] })
            .when("type", &["Force over compression (table)"])
            .help("Total force of the spring over the compression from the seat (the valve lift), piecewise linear (progressive and beehive springs)."),
        area: num("Piston area", "Spring", "mm²", 200.0)
            .when("type", &["Pneumatic (gas spring)"])
            .help("Effective piston area A [mm²] of the pneumatic valve spring in F(x) = A·(p₀·(V₀/(V₀ − A·x))^γ − p_atm)."),
        p0: num("Charge pressure (absolute)", "Spring", "bar", 10.0)
            .when("type", &["Pneumatic (gas spring)"])
            .help("Pressure at the seat: the installed force is A·(p₀ − p_atm)."),
        v0: num("Charge volume", "Spring", "cm³", 15.0)
            .when("type", &["Pneumatic (gas spring)"])
            .help("Gas chamber volume V₀ [cm³] with the valve on its seat (x = 0); smaller V₀ increases spring progressivity."),
        gamma: num("Polytropic exponent", "Spring", "-", 1.4)
            .when("type", &["Pneumatic (gas spring)"])
            .help("Polytropic gas exponent γ [-] in p(x) = p₀·(V₀/(V₀ − A·x))^γ (1.4 for adiabatic diatomic gas, 1.0 for isothermal)."),
        damping: num("Friction damping", "Spring", "N·s/m", 25.0)
            .help("Damping of the coils (coil clash, friction, internal damping): 10…60 N·s/m."),
        mass: num("Mass of the spring", "Spring", "g", 36.0)
            .help("One third of it moves with the valve as an added mass."),
    }
}

pub fn defs() -> Vec<CompDef> {
    vec![
        cv(
            "vt_cam",
            "Cam",
            "◒",
            "Cam lobe on a camshaft: the follower lift is a prescribed function h(φ) of the cam angle φ = ratio·θ of the wired shaft (or of a speed function). The profile is generated (polynomial 3-4-5 or 4-5-6-7, polydyne, cycloidal, harmonic, each with clearance ramps) or defined by a lift table or CSV data file (periodic cubic spline, optional smoothing); lift, velocity, acceleration and jerk are tabulated at 0.025° resolution. The contact forces of the followers act back on the camshaft as a torque (work and power balance close). Wire 'follower' to the 'in' interface of a tappet, rocker or pushrod (or to the 'in' of a valve for a direct drive). A closing cam of a desmodromic valve is a second cam wired through a closing arm to the 'close' interface of the valve: its profile is the upper bound of the valve lift (see the Desmodromic Arm).",
            vec![vi("follower", Side::Right), interface("shaft", Domain::Shaft, false, Side::Bottom)],
            {
                let mut p = vec![
                    choice("profile", "Lift profile", "Profile", PROFILES, PROFILES[0]).help("Generated lobe families (each with a quintic clearance ramp where the velocity is continuous) or a measured / designed table. Polynomial 3-4-5: continuous acceleration jump (a classical lobe); 4-5-6-7: zero jerk at both ends of the flank (low impact at the ramps); polydyne: the acceleration at the nose is set (smooth cam for high speeds, lower spring demand); cycloidal: lowest peak acceleration at the ends of the flank; harmonic: simple cosine flank."),
                    num("lift", "Maximum lift", "Profile", "mm", 9.0).when("profile", GENERATED).help("Lift of the follower at the nose over the base circle (cam lift: multiply by the ratio of the rocker for the valve lift)."),
                    num("nose", "Nose angle", "Profile", "deg", 180.0).when("profile", GENERATED).help("Cam angle of maximum lift (the angle of the lobe centre line)."),
                    num("dur_open", "Opening flank", "Profile", "deg", 65.0).when("profile", GENERATED).help("Cam angle from the seat (start of the ramp) to the nose. Cam degrees: half the crank degrees for a four-stroke camshaft."),
                    num("dur_close", "Closing flank", "Profile", "deg", 65.0).when("profile", GENERATED).help("Cam angle from the nose to the seat (end of the ramp)."),
                    num("ramp_h", "Ramp height", "Profile", "mm", 0.25).when("profile", GENERATED).help("Height of the clearance ramp (the lift where the main flank takes over; 0 for no ramp). The follower runs over the ramp at a low, constant velocity through the lash, so that the take-up of the clearance is soft."),
                    num("ramp_dur", "Ramp duration", "Profile", "deg", 20.0).when("profile", GENERATED).help("Cam angle of the ramp at each end of the lobe, included in the flank angle."),
                    num("nose_k", "Nose curvature k", "Profile", "-", 5.0).when("profile", &["Polydyne (high speed)"]).help("Dimensionless acceleration at the nose: a_nose = −k·(H − h_ramp)/D_main² with the main flank angle D_main. 2…8 is the valid range of this polydyne family; larger values give a sharper nose (more spring demand)."),
                    int("lobes", "Lobes per revolution", "Profile", 1).help("Equal lobes on the circumference (1 for a valve camshaft: a flank must be shorter than 180°/lobes)."),
                    func("table", "Lift table", "Profile", "cam angle [deg]", "mm", default_table()).when("profile", &["Lift table / data file (spline)"]).help("Follower lift (mm) over the cam angle (deg, one revolution). Points are joined by a periodic cubic spline; velocity, acceleration and jerk follow from it: use a fine grid or the smoothing below for measured data. May be a data file (CSV: angle and lift columns)."),
                    num("smooth", "Smoothing window", "Profile", "deg", 0.0).when("profile", &["Lift table / data file (spline)"]).help("Hann window averaged over the tabulated profile and its derivatives (removes the noise of measured data in acceleration and jerk); 0 uses the spline as it is."),
                    num("base_r", "Base circle radius", "Cam geometry", "mm", 16.0).help("Radius of the base circle: it sets the radius of curvature of the profile for the undercut check and the Hertz contact stress."),
                    num("width", "Contact width", "Cam geometry", "mm", 12.0).help("Width of the cam–follower line contact (Hertz stress)."),
                    num("e_star", "Effective contact modulus", "Cam geometry", "GPa", 115.0).help("1/E* = (1−ν₁²)/E₁ + (1−ν₂²)/E₂: 115 GPa for steel on steel."),
                    num("hertz_limit", "Allowable Hertz stress", "Cam geometry", "MPa", 1500.0).help("The contact stress of the peak cam force is compared with this limit (warning in the run log). 1.2…1.8 GPa for hardened steel cams."),
                    choice("speed_drive", "Camshaft speed from", "Drive", SPEED_DRIVES, SPEED_DRIVES[1]).help("A Chrono shaft wired to 'shaft' (the cam angle is ratio × the shaft angle: the valve forces load the shaft with the torque of the cam), or a speed function of time (the camshaft turns at the speed of the function, a motored cam rig)."),
                    func("rpm", "Camshaft speed", "Drive", "t [s]", "rpm", FnSpec::Const { v: 3000.0 }).when("speed_drive", &["Speed function"]).help("Rotational speed of the camshaft (cam revolutions per minute: half the engine speed for a four-stroke)."),
                    num("ratio", "Cam revolutions per shaft revolution", "Drive", "-", 1.0).when("speed_drive", &["Shaft interface (Chrono shaft)"]).help("Cam angle = ratio × shaft angle: 0.5 for a cam driven at half the speed of the crankshaft."),
                    num("angle0", "Cam angle at the start", "Drive", "deg", 0.0).help("Cam angle at the start of the run (speed function drive, or an offset of the shaft angle)."),
                ];
                p.push(boolean("show_profile", "Plot cam profile curves", "Results", true).help("Adds the lift, velocity, acceleration and jerk of the cam profile over the cam angle to the curves of the run (Curves tab)."));
                p
            },
        ),
        cv(
            "vt_tappet",
            "Tappet / Follower",
            "⊓",
            "Lumped tappet, bucket, roller lifter or lifter body between the cam and the valve (direct acting) or the pushrod (overhead valve). The mass m moves along the valve axis; the contact with the cam is a unilateral stiffness with damping (it carries compression only: the follower separates from the cam when the spring cannot follow it), with the lash of the clearance. An optional hydraulic lash adjuster takes up the clearance and collapses slowly under load. Wire 'in' to the cam and 'out' to a pushrod, rocker, hydraulic link or valve.",
            vec![vi("in", Side::Left), vi("out", Side::Right)],
            {
                let mut p = vec![num("mass", "Mass", "Main", "g", 70.0).help("Moving mass of the follower body (bucket, shim, plunger, roller)."), num("return_force", "Return spring force", "Main", "N", 0.0).help("Constant force that holds the follower on the cam (a lifter spring or gravity), in addition to the force of the chain.")];
                p.extend(link_params(4.0e5, "Stiffness of the contact between the cam and the follower (Hertz contact linearized about the peak load, with the follower body): 2·10⁵…10⁶ N/mm. In series with the stiffnesses of the parts between (a pushrod)."));
                p.extend(lash_params());
                p.extend(contact_params(FACES[0]));
                p
            },
        ),
        cv(
            "vt_pushrod",
            "Pushrod",
            "║",
            "Pushrod of an overhead-valve train: an axial spring of the stiffness E·A/L (tube or solid rod, in series with the stiffness of the contacts around it) and the mass m, which is lumped half onto the component before and half onto the one after it. The channels give the compression of the rod and the load ratio to its Euler buckling load (pinned ends). Wire 'in' to the follower and 'out' to the rocker.",
            vec![vi("in", Side::Left), vi("out", Side::Right)],
            VtPushrodParams::param_defs(),
        ),
        cv(
            "vt_rocker",
            "Rocker Arm / Finger Follower",
            "⌒",
            "Rocker arm (overhead valve and overhead cam trains) or finger follower (cam acting on the arm directly). The ratio l_out/l_in turns the motion x of the input end into the motion l_out/l_in·x of the valve end; forces transform with the inverse ratio (virtual work). The inertia J about the pivot enters as the reduced mass J/l_in² at the input end. The stiffness of the arm at the valve tip is in series with the contact into the valve. Wire 'in' to a pushrod, tappet or cam and 'out' to the valve (or a hydraulic link).",
            vec![vi("in", Side::Left), vi("out", Side::Right)],
            {
                let mut p = vec![
                    num("l_in", "Input arm length", "Main", "mm", 25.0).help("Distance from the pivot to the point where the cam or pushrod acts."),
                    num("l_out", "Output arm length", "Main", "mm", 38.0).help("Distance from the pivot to the valve tip: the rocker ratio is l_out / l_in."),
                    num("inertia", "Inertia about the pivot", "Main", "kg·mm²", 62.0).help("Moment of inertia of the arm about the pivot: 62 kg·mm² ≈ 100 g at a radius of gyration of 25 mm. It acts as the reduced mass J / l_in² at the input end."),
                    num("mass_in", "Mass at the input end", "Main", "g", 0.0).help("Additional mass on the input side (adjusting screw, cup, roller)."),
                    num("return_force", "Return spring force", "Main", "N", 0.0).help("Constant force that holds the arm against its source (a lash spring), in addition to the chain."),
                    num("k_arm", "Stiffness of the arm at the valve", "Stiffness", "N/mm", 1.0e5).help("Bending stiffness of the arm referred to the valve end: in series with the contact into the valve."),
                ];
                p.extend(link_params(2.0e5, "Stiffness of the contact that enters the arm (pad, ball and cup, or the cam contact for a finger follower)."));
                p.extend(lash_params());
                p.extend(contact_params(FACES[2]));
                p
            },
        ),
        cv(
            "vt_desmo",
            "Desmodromic Closing Arm",
            "⇵",
            "Closing rocker of a desmodromic valve. A second cam (the closing cam) presses it, and the arm limits the valve from above through a collar (the contact acts on the valve in the closing direction, with a clearance): the lift of the valve cannot exceed r·x_arm + clearance, where the arm follows the closing cam. The profile of the closing cam is therefore the upper bound of the valve lift, e.g. the opening lift curve plus the clearance divided by the ratio. A light return force holds the arm on its cam. Wire 'in' to the closing cam and 'out' to the 'close' interface of the valve.",
            vec![vi("in", Side::Left), vi("out", Side::Right)],
            {
                let mut p = vec![
                    num("l_in", "Input arm length", "Main", "mm", 25.0).help("Distance [mm] from the closing-arm pivot to the closing-cam contact point."),
                    num("l_out", "Output arm length", "Main", "mm", 25.0).help("Ratio l_out/l_in: 1 when the closing cam profile is given in valve lift units."),
                    num("inertia", "Inertia about the pivot", "Main", "kg·mm²", 40.0).help("Moment of inertia J [kg·mm²] of the closing arm about its pivot; acts as reduced mass J/l_in² at the input end."),
                    num("mass_in", "Mass at the input end", "Main", "g", 0.0).help("Additional lumped mass [g] concentrated at the closing-cam input end (roller, pin, pad)."),
                    num("return_force", "Return force on the cam", "Main", "N", 30.0).help("Force that holds the arm against the closing cam (a light spring)."),
                    num("clearance", "Closing clearance", "Main", "mm", 0.05).help("Clearance between the closing collar and the closing arm at the valve; with the valve at its kinematic lift the closing contact is open by this gap."),
                    num("k_arm", "Stiffness of the arm at the valve", "Stiffness", "N/mm", 1.0e5).help("Bending stiffness [N/mm] of the closing arm referred to the valve collar end, acting in series with the closing contact."),
                ];
                p.extend(link_params(2.0e5, "Stiffness of the contact between the closing cam and the arm."));
                p.extend(contact_params(FACES[2]));
                p
            },
        ),
        cv(
            "vt_hydraulic",
            "Hydraulic Lost-Motion Link",
            "◍",
            "Oil chamber between an input piston (on the cam side) and an output piston (on the valve side), for variable valve actuation (electro-hydraulic lost motion, camless-assisted trains): dp/dt = (K/V)·(−dV/dt + Q_in − Q_out) with orifice flows Q = C_d·A·sqrt(2/ρ)·Δp/sqrt(|Δp|). A spill valve, closed by a solenoid between two cam angles, lets the oil escape so that the valve stays closed (or closes early); a check valve refills the chamber from the oil gallery. The soft landing throttles the spill orifice near the seat. With the spill valve closed the oil column is a rigid transmission with the area ratio of the pistons and the compressibility of the oil. Wire 'in' to the cam side and 'out' to the valve side.",
            vec![vi("in", Side::Left), vi("out", Side::Right)],
            vec![
                choice("mode", "Spill valve", "Main", HYD_MODES, HYD_MODES[0]).help("Solenoid window: the spill valve is closed between the cam angles below and open elsewhere, so the valve follows the cam only inside the window. Closed: a rigid (compressible) oil column."),
                num("sol_on", "Solenoid closes at", "Main", "deg", 150.0).when("mode", &["Solenoid window (lost motion)"]).help("Cam angle at which the spill valve closes (of the cam that drives the chain)."),
                num("sol_off", "Solenoid opens at", "Main", "deg", 210.0).when("mode", &["Solenoid window (lost motion)"]).help("Cam angle at which the spill valve opens: the valve closes early from here (before its cam would close it). A window that ends before the nose cuts the lift (early valve closing)."),
                num("a_in", "Input piston area", "Chamber", "mm²", 200.0).help("Cross-sectional area A_in [mm²] of the cam-side input piston displacing oil into the chamber."),
                num("a_out", "Output piston area", "Chamber", "mm²", 100.0).help("The lift ratio of the rigid oil column is a_in / a_out."),
                num("v0", "Chamber volume", "Chamber", "cm³", 1.5).help("Oil volume at the reference position of the pistons (set by the initial state of the chain)."),
                num("bulk", "Bulk modulus of the oil", "Chamber", "GPa", 1.4).help("Effective bulk modulus of the oil with the entrained air and the compliance of the chamber: 0.8…1.6 GPa."),
                num("rho", "Oil density", "Chamber", "kg/m³", 850.0),
                num("cd", "Discharge coefficient", "Chamber", "-", 0.7).help("Orifice discharge coefficient C_d [-] in Q = C_d·A·√(2/ρ)·Δp/√|Δp| (typical 0.6–0.8 for sharp-edged hydraulic ports)."),
                num("a_spill", "Spill orifice area", "Chamber", "mm²", 6.0).help("Open area of the spill valve (it sets how fast the lost motion collapses the lift)."),
                num("a_chk", "Check valve area", "Chamber", "mm²", 5.0).help("Open area of the refill check valve."),
                num("p_gal", "Oil gallery pressure (gauge)", "Chamber", "bar", 3.0).help("Gauge pressure of the gallery: it fills the chamber and loads the output piston with p·A_out."),
                num("p_min", "Lowest pressure (gauge)", "Chamber", "bar", -0.9).help("Cavitation limit of the oil (about −1 bar gauge)."),
                num("snub_lift", "Soft landing below lift", "Chamber", "mm", 1.5).help("Valve lift below which the hydraulic snubber works (the spill orifice and the snubber orifice of the output piston are throttled linearly towards the seat). 0 for none."),
                num("snub_frac", "Throttled fraction at the seat", "Chamber", "-", 0.15).help("Fraction of the spill area and of the snubber orifice area left at the seat."),
                num("a_snub", "Snubber orifice area", "Chamber", "mm²", 40.0).help("Orifice through which the output piston displaces oil at the start of the snubber range: the piston is braked by Δp = ρ/2·(A_out·v/(C_d·A_s))² with A_s the throttled area; it sets the seating velocity of a valve that closes early (lost motion), where the cam retreating behind the valve no longer limits the landing. A smaller area brakes harder."),
                num("m_piston", "Mass of the output piston", "Chamber", "g", 12.0).help("Added to the mass of the component that follows."),
            ],
        ),
        cv(
            "vt_valve",
            "Poppet Valve",
            "⊤",
            "Poppet valve with its retainer: the lumped mass m of the valve moves with the lift x ≥ 0, resting on the seat (a stiff, damped unilateral contact at x = 0 whose damping sets the restitution). It is driven from below by the opening chain (cam, tappet, pushrod, rocker, hydraulic link) at 'in', from above by a desmodromic closing arm at 'close', by one or several springs at 'spring' and by a camless actuator at 'actuator'. The run reports float (loss of contact between the cam and the follower while the valve is open), the velocity at which the valve lands on the seat and bounce (the valve leaving the seat again without drive). Wire 'lift' to the intake_valve or exhaust_valve interface of an Engine Cylinder to let the simulated lift (instead of the lift of a sinusoidal profile) set the valve flow area.",
            vec![vi("in", Side::Left), vi("close", Side::Top), vi("spring", Side::Bottom), vi("actuator", Side::Bottom), vi("lift", Side::Right)],
            vec![
                num("mass", "Mass (valve, retainer, keepers)", "Main", "g", 85.0).help("Moving mass of the valve train at the valve: valve, retainer, keepers, one third of the spring coils (the springs add one third of their own mass if given)."),
                num("diameter", "Head diameter", "Main", "mm", 36.0).help("Used for the curtain area of the gas flow (π·d·lift) when the lift drives an Engine Cylinder, and for the plot of the area."),
                num("k_tip", "Stiffness at the valve tip", "Stiffness", "N/mm", 2.0e5).help("Contact stiffness of the link into the valve (tip pad, stem, keeper) in series with the stiffness of the arm."),
                num("zeta", "Damping ratio of the tip contact", "Stiffness", "-", 0.1).help("Damping ratio ζ [-] of the entering valve-tip contact, c = 2·ζ·√(k_tip·m), dissipating lash take-up and float re-contact impacts (typical 0.05–0.2 for steel)."),
                num("tip_lash", "Valve tip clearance", "Lash", "mm", 0.0).help("Clearance between the last element of the chain and the valve tip (the usual valve lash of overhead-valve and rocker trains; the cam ramp covers it)."),
                num("k_seat", "Seat stiffness", "Seat", "N/mm", 1.0e5).help("Contact stiffness of the valve face on the seat (seat insert and valve face): 5·10⁴…3·10⁵ N/mm."),
                num("seat_zeta", "Seat damping ratio", "Seat", "-", 0.3).help("Damping of the seat contact: it sets the coefficient of restitution of the landing (e = exp(−πζ/√(1−ζ²)): 0.3 gives 0.37)."),
                boolean("gas_pressure_load", "Cylinder gas pressure load", "Gas", true).help("Apply the coupled cylinder-to-port gas pressure load F_close = (p_cylinder − p_port)·A_head (A_head = π·d²/4, opposing inward opening into the cylinder) from the last gas step when 'lift' is wired to an Engine Cylinder. Adds to any prescribed Gas force function; turn off to use only the prescribed Gas force function."),
                func("gas_force", "Gas force on the valve head", "Gas", "cam angle [deg]", "N", FnSpec::Const { v: 0.0 }).help("Force of the gas pressure difference on the valve head (+ opens the valve) as a function of the cam angle of the opening cam: e.g. the exhaust blowdown against the opening exhaust valve. Adds to the coupled Cylinder gas pressure load when wired to an Engine Cylinder; 0 for none."),
                vec3("pos", "Position of the seat centre", "3D view", "m", [0.0; 3]).help("Where the valve, its spring and its drive train are drawn in the 3D animation: the centre of the valve seat. The default (the origin) lines several valves up side by side along the camshaft axis; give a position to place the valvetrain next to the engine parts it belongs to. Only the drawing is placed (the valvetrain dynamics have no position)."),
                vec3("axis", "Valve axis direction", "3D view", "-", [0.0, 0.0, 1.0]).help("Direction of the valve stem from the head to the tip (the valve opens in the opposite direction). The cam, followers and spring are drawn along it. A zero vector counts as +z."),
                num("roll", "Roll about the valve axis", "3D view", "deg", 0.0).help("Turns the drawing about the valve axis: it swings the camshaft direction (0: along y for a stem along +z)."),
            ],
        ),
        cv(
            "vt_spring",
            "Valve Spring",
            "≋",
            "Valve spring from the seat (ground) onto the valve: the force on the valve F(x) closes it. Linear coil spring F = F₀ + k·x with the installed force F₀, a coil bind (extra stiffness after the coils touch), a force table or a pneumatic gas spring F = A·(p₀·(V₀/(V₀ − A·x))^γ − p_atm) (very high speed engines). The damping is the friction damping of the coils. One third of the mass of the spring moves with the valve (the surge of the coils is not resolved). Several springs (dual or triple) wired to the same valve act in parallel. Wire 'valve' to the 'spring' interface of the valve.",
            vec![vi("valve", Side::Top)],
            VtSpringParams::param_defs(),
        ),
        cv(
            "vt_actuator",
            "Camless Valve Actuator",
            "⇕",
            "Electro-hydraulic camless valve actuator: a hydraulic piston on the valve fed by a supply spool valve (high pressure) and emptied by a drain spool valve (low pressure), switched at crank angles with a first-order spool response: the piston force is (p − p_return)·A with the chamber pressure p from dp/dt = (K/V)·(−A·ẋ + Q_supply − Q_drain). The valve spring closes the valve when the drain opens, with the soft landing of the throttled drain near the seat. The open timing and duration are free (variable valve timing by design); the lift is set by the supply pressure and the on-time. Wire 'valve' to the 'actuator' interface of the valve and 'timing' to the crankshaft (or use the speed function).",
            vec![vi("valve", Side::Top), interface("timing", Domain::Shaft, false, Side::Bottom)],
            vec![
                num("t_on", "Opens at", "Timing", "deg", 20.0).help("Crank angle at which the supply valve opens (within the cycle below)."),
                num("t_off", "Closes at", "Timing", "deg", 200.0).help("Crank angle at which the supply valve closes and the drain opens. The window may wrap past the end of the cycle."),
                num("period", "Cycle length", "Timing", "deg", 720.0).help("720 for a four-stroke engine, 360 for a two-stroke."),
                choice("speed_drive", "Crank angle from", "Timing", SPEED_DRIVES, SPEED_DRIVES[1]).help("Source of the crank angle for spool switching: a Chrono shaft wired to 'timing', or the prescribed Crankshaft speed function of time."),
                func("rpm", "Crankshaft speed", "Timing", "t [s]", "rpm", FnSpec::Const { v: 3000.0 }).when("speed_drive", &["Speed function"]).help("Crankshaft rotational speed [rpm] as a function of time t [s] when driven by the speed function."),
                num("angle0", "Crank angle at the start", "Timing", "deg", 0.0).when("speed_drive", &["Speed function"]).help("Initial crank angle [deg] at t = 0 when driven by the speed function."),
                num("area", "Piston area", "Hydraulics", "mm²", 150.0).help("Effective actuator piston area A [mm²] producing opening force F = (p − p_return)·A."),
                num("v0", "Chamber volume", "Hydraulics", "cm³", 2.0).help("Dead oil chamber volume V₀ [cm³] at zero valve lift (x = 0); smaller V₀ yields a stiffer, faster hydraulic response."),
                num("bulk", "Bulk modulus of the oil", "Hydraulics", "GPa", 1.4).help("Effective bulk modulus K [GPa] of the hydraulic oil including entrained air and chamber compliance (typical 0.8–1.6 GPa)."),
                num("rho", "Oil density", "Hydraulics", "kg/m³", 850.0),
                num("cd", "Discharge coefficient", "Hydraulics", "-", 0.7).help("Orifice discharge coefficient C_d [-] of the supply and drain spool ports (typical 0.6–0.8)."),
                num("p_supply", "Supply pressure (gauge)", "Hydraulics", "bar", 120.0).help("High-pressure rail gauge pressure p_supply [bar] feeding the chamber when the supply spool opens; sets peak opening acceleration and lift."),
                num("p_return", "Return pressure (gauge)", "Hydraulics", "bar", 5.0).help("Low-pressure return line gauge pressure p_return [bar] opposing the piston and draining the chamber during valve closing."),
                num("a_supply", "Supply orifice area", "Hydraulics", "mm²", 3.0).help("Maximum open flow area [mm²] of the high-pressure supply spool valve."),
                num("a_drain", "Drain orifice area", "Hydraulics", "mm²", 3.0).help("Maximum open flow area [mm²] of the low-pressure drain spool valve."),
                num("tau", "Spool response time constant", "Hydraulics", "s", 0.0006).help("First-order response of the supply and drain spool valves."),
                num("snub_lift", "Soft landing below lift", "Hydraulics", "mm", 1.5).help("The drain orifice is throttled over this valve lift towards the seat."),
                num("snub_frac", "Throttled fraction at the seat", "Hydraulics", "-", 0.15).help("Minimum fraction [-] of the drain orifice area remaining at the valve seat (x = 0) to brake the closing velocity during soft landing."),
            ],
        ),
    ]
}

/// Per-attribute help overrides for the valvetrain domain (all help is inline on `ParamDef`).
pub fn specific_help(_kind: &str, _key: &str) -> Option<&'static str> {
    None
}

/// Usage notes of the valvetrain components for [`crate::domain_registry::DomainDescriptor`].
pub fn channel_notes(kind: &str) -> Option<&'static str> {
    if is_vt(kind) { Some(notes(kind)) } else { None }
}

/// Usage notes of the valvetrain components (component documentation).
pub fn notes(kind: &str) -> &'static str {
    if !is_vt(kind) {
        return "";
    }
    "Valvetrain interfaces ('in', 'out', 'follower', 'valve', 'close', 'spring', 'actuator', 'lift') are wired like a chain: Cam 'follower' → 'in' / 'out' of Tappet, Pushrod, Rocker or Hydraulic Link → Valve 'in'. A Desmodromic Closing Arm between a second cam and the 'close' interface of the valve closes the valve positively. Valve springs (several allowed) are wired to the 'spring' interface of the valve, a camless actuator to its 'actuator' interface. Every component is a lumped part along the axis of the valve (mass, stiffness, damping, lash): the motion of each part is the displacement in the opening direction at its own coordinate (a rocker has the ratio l_out/l_in), and the contacts carry compression only, so float, bounce and loss of contact appear in the results. The cam is a prescribed lift over its angle: the camshaft turns at a speed function or at the Chrono shaft wired to it (the cam torque loads the shaft). The valvetrain sub-steps inside every Run Setup step (stiff contacts: about 0.1/ω of the largest natural frequency, at most 0.04° of cam rotation). A Poppet Valve 'lift' wired to an Engine Cylinder valve interface drives the flow area of the engine from the simulated valve lift."
}
