//! Example models: one file per example, registered in [`demos`]. Most are ports of the
//! Project Chrono demo programs (named in `Demo::chrono`) built from library components.

use crate::fe::{Area, BoolOp, FePart, Feature, PartDim, Plane, Selector, Shape};
use crate::model::{FnSpec, Note, Project, Value};

pub struct Demo {
    /// stable identifier (file name)
    pub id: &'static str,
    pub dim: &'static str,
    pub topic: &'static str,
    pub name: &'static str,
    /// Project Chrono demo the example is based on ("" if none)
    pub chrono: &'static str,
    pub build: fn() -> Project,
}

macro_rules! demos {
    ($($m:ident : $dim:literal, $topic:literal, $name:literal, $chrono:literal;)*) => {
        $(mod $m;)*
        /// All example models, in library order.
        pub fn demos() -> Vec<Demo> {
            vec![$(Demo { id: stringify!($m), dim: $dim, topic: $topic, name: $name, chrono: $chrono, build: $m::build }),*]
        }
    };
}

demos! {
    vehicle_launch: "0D", "Power-train", "Vehicle launch: engine, clutch, gearbox", "demo_CH_powertrain";
    torsional_modal: "0D", "Power-train", "Torsional vibration of a shaft line (modal)", "";
    planetary: "0D", "Power-train", "Planetary gear set with brake", "";
    shaft_gearbox: "0D+3D", "Power-train", "Gearbox reaction on a 3D housing", "demo_CH_powertrain";
    freewheel: "0D", "Power-train", "Freewheel (one-way clutch)", "";
    elastic_gear: "0D", "Power-train", "Elastic gear pair with compliant teeth", "";
    hydraulic_crane: "0D+3D", "Mechanisms", "Hydraulic crane (ChHydraulicActuator2)", "demo_MBS_hydraulic_crane";
    hydraulic_actuator: "0D+3D", "Mechanisms", "Hydraulic actuator lifting a mass", "demo_MBS_hydraulic_actuator";
    shaft_to_body: "0D+3D", "Power-train", "Motor → shaft line → flywheel on a 3D hinge", "";
    cantilever_modal: "1D", "Modal", "Cantilever beam modes (Chrono::Modal)", "demo_MOD_analysis";
    modal_reduction: "1D", "Modal", "Craig-Bampton reduced beam (ChModalAssembly)", "demo_MOD_reduction";
    slewing_beam: "1D", "Modal", "Slewing flexible beam with modal reduction", "demo_MOD_slewing_beam";
    beam_pendulum: "1D", "FEA beams", "Flexible beam pendulum", "";
    beams_euler: "1D", "FEA beams", "Euler beams: L-frame under a tip load", "demo_FEA_beamsEuler";
    beams_iga: "1D", "FEA beams", "IGA Cosserat rod: curved beam", "demo_FEA_beamsIGA";
    beams_ancf: "1D", "FEA beams", "ANCF 3333 and 3243 beams", "demo_FEA_beamsANCF";
    beams_static: "1D", "FEA beams", "Timoshenko cantilever: static deflection", "demo_FEA_beams_static";
    beams_rotor: "1D", "FEA beams", "Rotating Timoshenko blade (rotor)", "demo_FEA_beams_rotor";
    cable_mass: "1D", "FEA beams", "Hanging cable with a mass", "demo_FEA_cables";
    cables_sparse_direct: "1D", "FEA beams", "Hanging cable with Pardiso MKL / Apple Accelerate", "demo_FEA_cablesMKL";
    ancf_slope_clamp: "1D", "FEA beams", "ANCF cables: clamped (slope) versus pinned", "demo_FEA_beams_constr";
    helix_spring: "1D", "FEA beams", "Helical spring of Euler beams", "";
    truss: "1D", "FEA beams", "Truss bridge of bar elements", "demo_FEA_truss";
    spring_chain: "1D", "FEA beams", "Chain of ChElementSpring elements", "";
    plate_modal: "2D", "FEA shells", "Clamped plate vibration modes", "";
    plate_pressure: "2D", "FEA shells", "Plate under pressure pulse", "";
    shells_reissner: "2D", "FEA shells", "Reissner shell with a hole under load", "demo_FEA_shellsReissner";
    shells_bst: "2D", "FEA shells", "BST thin shell drape", "demo_FEA_shellsBST";
    shells_ancf: "2D", "FEA shells", "ANCF 3423 shell cantilever", "demo_FEA_shellsANCF_3423_3443";
    shells_ancf_3833: "2D", "FEA shells", "ANCF 3833 (8-node) shell cantilever", "demo_FEA_shellsANCF_3833";
    slider_crank: "3D", "Mechanisms", "Slider-crank mechanism", "demo_MBS_crank";
    pendulum: "3D", "Mechanisms", "Simple pendulum", "demo_MBS_pendulum";
    double_pendulum: "3D", "Mechanisms", "Double pendulum", "";
    fourbar: "3D", "Mechanisms", "Four-bar linkage", "demo_MBS_fourbar";
    gears: "3D", "Mechanisms", "Gear train and belt pulley", "demo_MBS_gears";
    motors: "3D", "Mechanisms", "Rotary and linear motors", "demo_MBS_motors";
    rev_limits: "3D", "Joints", "Revolute joint with limits", "demo_MBS_rev_limits";
    prismatic_limits: "3D", "Joints", "Prismatic joint with limits", "demo_MBS_prismatic_limits";
    ujoint: "3D", "Joints", "Universal joint drive shaft", "demo_MBS_ujoint";
    rev_sph: "3D", "Joints", "Revolute-spherical composite joint", "demo_MBS_rev_sph";
    rev_trans: "3D", "Joints", "Revolute-translational composite joint", "demo_MBS_rev_trans";
    planar: "3D", "Joints", "Planar joint", "demo_MBS_planar";
    link_bushing: "3D", "Joints", "Bushings versus kinematic joints", "demo_MBS_link_bushing";
    spring: "3D", "Springs", "Linear and nonlinear spring-dampers", "demo_MBS_spring";
    rot_spring: "3D", "Springs", "Rotational spring-damper", "demo_MBS_rot_spring";
    spring_mass_cases: "3D", "Springs", "Spring-mass oscillator (3 cases)", "";
    suspension: "3D", "Springs", "Quarter-car suspension over a bump", "demo_MBS_suspension";
    imposed_motion: "3D", "Mechanisms", "Imposed motion from a CSV-like table", "demo_MBS_imposed_motion";
    earthquake: "3D", "Mechanisms", "Earthquake shaking of a frame", "demo_MBS_earthquake";
    bouncing_balls: "3D", "Contact", "Bouncing balls (SMC contact)", "demo_MBS_collisionSMC";
    collision_nsc: "3D", "Contact", "Bouncing balls (NSC contact)", "demo_MBS_collisionNSC";
    feeder: "3D", "Contact", "Vibratory feeder (ChFeeder, NSC)", "demo_MBS_feeder";
    bricks: "3D", "Contact", "Falling stack of bricks", "demo_MBS_bricks";
    friction: "3D", "Contact", "Rolling and sliding friction", "demo_MBS_friction";
    conveyor: "3D", "Contact", "Conveyor belt", "demo_MBS_conveyor";
    spinning_top: "3D", "Contact", "Spinning top", "demo_MBS_spinning_tops";
    particles_conveyor: "3D", "Contact", "Particle cloud poured on a sphere", "";
    lock_links: "3D", "Joints", "Brake, trajectory and actuator links (ChLinkLock)", "";
    block_modal: "3D", "FEA solids", "Elastic block modes", "";
    fea_basic: "3D", "FEA solids", "Tetrahedral beam under a static load", "demo_FEA_basic";
    fea_dynamics: "3D", "FEA solids", "Solid hit by a force pulse (Tetra 10)", "demo_FEA_dynamics";
    csg_bracket: "3D", "FEA solids", "Bracket from boolean primitives, graded tet mesh", "";
    hexa_ancf: "3D", "FEA solids", "ANCF 3813 brick cantilever", "demo_FEA_hexaANCF_3813";
    hexa20: "3D", "FEA solids", "Hexa 20 cantilever modes", "";
    hexa_ancf_plastic: "3D", "FEA solids", "Elastoplastic ANCF brick cantilever (J2)", "demo_FEA_hexaANCF_3813_9";
    tied_blocks: "3D", "FEA solids", "Tied non-matching meshes (node-to-face)", "";
    fea_contacts: "3D", "FEA solids", "FEA contacts: soft block and cable (SMC)", "demo_FEA_contacts_SMC";
    fea_contacts_nsc: "3D", "FEA solids", "FEA contacts with NSC and ADMM", "demo_FEA_contacts_NSC";
    thermo_bar: "3D", "Multiphysics", "Thermo-elastic bar heating (multiphysics)", "demo_FEA_multiphysics";
    thermal: "3D", "Multiphysics", "Heat conduction in a plate (Tetra 4_P)", "demo_FEA_thermal";
    electrostatics: "3D", "Multiphysics", "Electrostatics between electrodes (Tetra 4_P)", "demo_FEA_electrostatics";
    hyperelastic: "3D", "Multiphysics", "Hyperelastic Neo-Hookean block", "";
    peri_elastic: "3D", "Peridynamics", "Peridynamic elastic slab hit by a sphere", "demo_PERI_elastic";
    peri_fracture: "3D", "Peridynamics", "Peridynamic fracture of a brittle slab", "demo_PERI_fracture";
    peri_implicit: "3D", "Peridynamics", "State-based peridynamic slab with breakable bonds", "demo_PERI_elastic";
    hmmwv: "3D", "Vehicle", "HMMWV acceleration on rigid terrain", "demo_VEH_HMMWV";
    sedan_lane_change: "3D", "Vehicle", "Sedan double lane change (path follower)", "demo_VEH_paths";
    scm_vehicle: "3D", "Vehicle", "HMMWV on SCM deformable soil", "demo_VEH_SCMTerrain_WheeledVehicle";
    json_vehicle: "3D", "Vehicle", "Vehicle from JSON specification files", "demo_VEH_WheeledJSON";
    m113: "3D", "Vehicle", "M113 tracked vehicle", "demo_VEH_M113";
    truck_payload: "3D", "Vehicle", "Truck with a payload on a spring mount", "";
    assembled_vehicle: "3D", "Vehicle", "Vehicle assembled from subsystem templates", "demo_VEH_WheeledJSON";
    wbm_radiation: "3D", "Acoustics (WBM)", "Sound radiated by a vibrating box (WBM)", "";
    wbm_example: "3D", "Acoustics (WBM)", "WBM acoustic model sweep (pulsating sphere)", "";
    wbm_cyl_rigid: "2D", "Acoustics (WBM)", "Rigid cylinder (exact reference)", "";
    wbm_cyl_soft: "2D", "Acoustics (WBM)", "Sound-soft cylinder (exact reference)", "";
    wbm_square_rigid: "2D", "Acoustics (WBM)", "Rigid square cylinder", "";
    wbm_two_cylinders: "2D", "Acoustics (WBM)", "Two rigid cylinders (multiple scattering)", "";
    wbm_resonator2d: "2D", "Acoustics (WBM)", "Helmholtz resonator scatterer", "";
    wbm_sonic_crystal: "2D", "Acoustics (WBM)", "Sonic crystal (3×3 rod array)", "";
    wbm_barrier: "2D", "Acoustics (WBM)", "Noise barrier with line source", "";
    wbm_bassreflex: "2D", "Acoustics (WBM)", "Bass-reflex loudspeaker (thesis §6.4)", "";
    wbm_pulsating_cyl: "2D", "Acoustics (WBM)", "Pulsating cylinder (exact reference)", "";
    wbm_car2d: "2D", "Acoustics (WBM)", "2D car-like cavity (thesis §4.3)", "";
    wbm_duct2d: "2D", "Acoustics (WBM)", "Anechoic duct (exact reference)", "";
    wbm_sphere_rigid: "3D", "Acoustics (WBM)", "Rigid sphere (exact reference)", "";
    wbm_sphere_soft: "3D", "Acoustics (WBM)", "Sound-soft sphere (exact reference)", "";
    wbm_cube_rigid: "3D", "Acoustics (WBM)", "Rigid cube", "";
    wbm_cube_source: "3D", "Acoustics (WBM)", "Monopole next to a rigid cube", "";
    wbm_pulsating_sphere: "3D", "Acoustics (WBM)", "Pulsating sphere (exact reference)", "";
    wbm_room: "3D", "Acoustics (WBM)", "Room with absorbing wall", "";
    wbm_two_rooms: "3D", "Acoustics (WBM)", "Two rooms coupled by a doorway", "";
    wbm_cavity3d: "3D", "Acoustics (WBM)", "Non-convex 3D cavity (thesis §5.3)", "";
    wbm_c_shape: "2D", "Acoustics (WBM)", "C-shaped scatterer (Bergen §4.3.2)", "";
    wbm_impedance_sphere: "3D", "Acoustics (WBM)", "Impedance sphere (exact, Bergen §4.3.3)", "";
    wbm_ml_transparent: "2D/3D", "Acoustics (WBM)", "Cylinder + transparent level (exact, Bergen §6.3.1)", "";
    wbm_ml_crystal: "2D/3D", "Acoustics (WBM)", "Sonic crystal: 5×5 rigid cylinders", "";
    wbm_ml_squares: "2D/3D", "Acoustics (WBM)", "Two square cylinders, one level each", "";
    wbm_ml_spheres: "2D/3D", "Acoustics (WBM)", "Three rigid spheres (3D)", "";
    wbm_piston_baffle: "2D/3D", "Acoustics (WBM)", "Piston in a rigid baffle (exact, Bergen §5.2.1)", "";
    wbm_hemisphere_baffle: "2D/3D", "Acoustics (WBM)", "Hemisphere on a baffle (exact, Bergen §5.2.2)", "";
    wbm_slit_baffle: "2D/3D", "Acoustics (WBM)", "Diffraction through a slit in a baffle (Bergen §5.2.3)", "";
    wbm_outdoor_barrier: "2D/3D", "Acoustics (WBM)", "Outdoor noise barrier on rigid ground (Bergen §5.2.4)", "";
    wbm_engine_block: "3D", "Acoustics (WBM)", "Engine block radiation", "";
    wbm_gearbox: "3D", "Acoustics (WBM)", "Ribbed gearbox housing", "";
    wbm_cats_eye: "3D", "Acoustics (WBM)", "Cat's eye scattering (Bergen §4.3.4)", "";
    wbm_fe_sphere: "3D", "Acoustics (WBM)", "Rigid sphere via FE–WB (exact reference)", "";
    wbm_fe_monopole: "3D", "Acoustics (WBM)", "Monopole inside the FE region (exact reference)", "";
}

pub fn n(v: f64) -> Value {
    Value::Num(v)
}
pub fn v3(a: f64, b: f64, c: f64) -> Value {
    Value::Vec3([a, b, c])
}
pub fn ch(s: &str) -> Value {
    Value::Choice(s.into())
}
pub fn f(spec: FnSpec) -> Value {
    Value::Func(spec)
}
pub fn i(v: i64) -> Value {
    Value::Int(v)
}
pub fn b(v: bool) -> Value {
    Value::Bool(v)
}

/// Builder used by the examples.
pub struct B {
    pub p: Project,
}

impl B {
    pub fn new(name: &str, desc: &str) -> B {
        B { p: Project { name: name.into(), description: desc.into(), ..Default::default() } }
    }
    /// Adds a component; joints given a `pos` are placed in absolute coordinates, bodies
    /// given a `mass` use it (scaled inertia).
    pub fn add(&mut self, kind: &str, name: &str, x: f32, y: f32, params: &[(&str, Value)]) -> u32 {
        let id = self.p.add(kind, [x, y]);
        self.p.rename(id, name);
        for (k, v) in params {
            self.p.set(id, k, v.clone());
        }
        let has = |k: &str| params.iter().any(|(x, _)| *x == k);
        let def = crate::library::def(kind);
        if def.map(|d| d.has_location()).unwrap_or(false) && has("pos") && !has("loc_mode") {
            self.p.set(id, "loc_mode", ch("Absolute"));
        }
        if kind == "body" && has("mass") && !has("mass_mode") {
            self.p.set(id, "mass_mode", ch("Given mass (scaled inertia)"));
        }
        id
    }
    pub fn con(&mut self, a: u32, pa: &str, b: u32, pb: &str) {
        self.p.connect((a, pa), (b, pb));
    }
    pub fn note(&mut self, x: f32, y: f32, text: &str) {
        self.p.notes.push(Note { pos: [x, y], text: text.into() });
    }
    /// Fixed support wired to `port` of component `c`.
    pub fn fix(&mut self, c: u32, port: &str, x: f32, y: f32) -> u32 {
        let s = self.add("fixed_support", &format!("Support{}", self.p.components.len()), x, y, &[]);
        self.con(s, "to", c, port);
        s
    }
    pub fn set_fe(&mut self, c: u32, part: FePart) {
        if let Some(comp) = self.p.comp_mut(c) {
            comp.fe = Some(part);
        }
    }
}

pub fn union(shape: Shape) -> Feature {
    Feature { op: BoolOp::Union, shape }
}
pub fn subtract(shape: Shape) -> Feature {
    Feature { op: BoolOp::Subtract, shape }
}
pub fn plane_area(name: &str, point: [f64; 3], normal: [f64; 3]) -> Area {
    Area { name: name.into(), sel: vec![Selector::Plane { point, normal, tol: 1e-6 }], surface_only: true }
}
pub fn near_area(name: &str, point: [f64; 3]) -> Area {
    Area { name: name.into(), sel: vec![Selector::Nearest { point }], surface_only: true }
}
pub fn box_area(name: &str, min: [f64; 3], max: [f64; 3]) -> Area {
    Area { name: name.into(), sel: vec![Selector::Box { min, max }], surface_only: true }
}
pub fn all_area(name: &str) -> Area {
    Area { name: name.into(), sel: vec![Selector::All], surface_only: false }
}
/// Solid box part [lo, hi] with areas.
pub fn solid_box(lo: [f64; 3], hi: [f64; 3], areas: Vec<Area>) -> FePart {
    let center = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0];
    let size = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    FePart { dim: PartDim::Solid, features: vec![union(Shape::Box { center, size, rot: [0.0; 3] })], plane: Plane::default(), areas }
}
/// Line part along a polyline with end areas "end A" / "end B".
pub fn line(pts: Vec<[f64; 3]>, mut areas: Vec<Area>) -> FePart {
    let (a, z) = (pts[0], pts[pts.len() - 1]);
    let mut v = vec![near_area("end A", a), near_area("end B", z)];
    v.append(&mut areas);
    let shape = if pts.len() == 2 { Shape::Line { a, b: z } } else { Shape::Polyline { pts } };
    FePart { dim: PartDim::Line, features: vec![union(shape)], plane: Plane::default(), areas: v }
}
/// Planar shell from shapes in the XY plane.
pub fn shell(features: Vec<Feature>, areas: Vec<Area>) -> FePart {
    FePart { dim: PartDim::Shell, features, plane: Plane::default(), areas }
}

/// Example model running one of the original WBM application examples (by id) as an
/// additional analysis: frequency sweep around the example's own frequency range, SPL at its
/// probes, radiated power and pressure fields for the 3D field viewer.
pub fn wbm_demo(id: &str) -> Project {
    let ex = wbm::examples::all().into_iter().find(|e| e.id == id).expect("WBM example");
    let m = (ex.build)();
    let d = &m.defaults;
    let (lo, hi) = if d.f_max > d.f_min && d.f_min > 0.0 { (d.f_min, d.f_max) } else { (d.freq * 0.5, d.freq * 1.5) };
    // microphones at the model's own probe points (else one point beside the model)
    let mics = if m.probes.is_empty() {
        let bb = m.prepare().map(|p| p.extent()).ok();
        let x = bb.map(|b| b.max.x + 0.25 * (b.max.x - b.min.x).abs().max(0.1)).filter(|x| x.is_finite()).unwrap_or(1.5);
        format!("{x} 0.013 0.011")
    } else {
        m.probes.iter().map(|p| format!("{} {} {}", p[0], p[1], p[2])).collect::<Vec<_>>().join("; ")
    };
    let mut b = B::new(ex.title, &format!("{} — {} (from the WBM acoustics application). The Acoustics (WBM) component sweeps the model over frequency; Results show SPL at the model's probes, radiated power and the pressure field on cut planes and boundary surfaces (Fields tab).", ex.title, m.description));
    b.add(
        "wbm_acoustics",
        "Acoustics",
        360.0,
        200.0,
        &[("mics", Value::Text(mics)), ("mode", ch("WBM example model")), ("example", ch(ex.title)), ("f_min", n(lo)), ("f_max", n(hi)), ("n_freq", i(6)), ("n_trunc", n(d.n_trunc.max(1.0))), ("field_freqs", i(3)), ("field_res", i(36))],
    );
    let s = &mut b.p.study;
    s.kind = crate::model::StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}

/// One component of a map-built acoustic model: (kind, name, attributes).
pub type AcPart = (&'static str, String, Vec<(&'static str, Value)>);

/// A WBM example rebuilt on the model map from acoustic components (fluid domain, obstacles /
/// walls, sources, incident wave, microphones) wired to the Acoustics (WBM) analysis; the
/// frequency range and microphones are those of the WBM application's example `id`.
pub fn wbm_map(id: &str, domain: Vec<(&'static str, Value)>, parts: Vec<AcPart>) -> Project {
    let ex = wbm::examples::all().into_iter().find(|e| e.id == id).expect("WBM example");
    let m = (ex.build)();
    let d = &m.defaults;
    let (lo, hi) = if d.f_max > d.f_min && d.f_min > 0.0 { (d.f_min, d.f_max) } else { (d.freq * 0.5, d.freq * 1.5) };
    let mut b = B::new(ex.title, &format!("{} Built on the model map: an Acoustic Fluid Domain with obstacles / walls, sources, incident wave and microphones, analysed by the Acoustics (WBM) component (frequency sweep, SPL at the microphones, pressure fields).", m.description));
    let dom = b.add("ac_domain", "Fluid", 380.0, 320.0, &domain);
    let mut all = parts;
    for (k, p) in m.probes.iter().enumerate() {
        all.push(("ac_mic", format!("Mic {}", k + 1), vec![("pos", v3(p[0], p[1], p[2]))]));
    }
    let count = all.len().max(1);
    for (k, (kind, name, prm)) in all.iter().enumerate() {
        let x = 80.0 + 600.0 * k as f32 / (count as f32 - 1.0).max(1.0);
        let id = b.add(kind, name, x, 130.0, prm);
        b.con(id, "domain", dom, "boundaries");
    }
    let ac = b.add(
        "wbm_acoustics",
        "Acoustics",
        640.0,
        320.0,
        &[("mode", ch("Acoustic model built on the map")), ("f_min", n(lo)), ("f_max", n(hi)), ("n_freq", i(6)), ("n_trunc", n(d.n_trunc.max(1.0))), ("field_freqs", i(3)), ("field_res", i(36))],
    );
    b.con(ac, "model", dom, "boundaries");
    let s = &mut b.p.study;
    s.kind = crate::model::StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}

/// Helpers for map-built acoustic models.
pub fn ac_dom2(radius: f64) -> Vec<(&'static str, Value)> {
    vec![("adim", ch("2D")), ("region", ch("Unbounded (radiation / scattering)")), ("radius", n(radius))]
}
pub fn ac_dom3(radius: f64) -> Vec<(&'static str, Value)> {
    vec![("adim", ch("3D")), ("region", ch("Unbounded (radiation / scattering)")), ("radius", n(radius))]
}
pub fn ac_circle(name: &str, c: [f64; 3], r: f64, bc: &str) -> AcPart {
    ("ac_obstacle", name.into(), vec![("shape", ch("Circle / sphere")), ("center", v3(c[0], c[1], c[2])), ("radius", n(r)), ("bc", ch(bc))])
}
pub fn ac_box(name: &str, c: [f64; 3], size: [f64; 3], bc: &str) -> AcPart {
    ("ac_obstacle", name.into(), vec![("shape", ch("Rectangle / box")), ("center", v3(c[0], c[1], c[2])), ("size", v3(size[0], size[1], size[2])), ("bc", ch(bc))])
}
pub fn ac_wave(d: [f64; 3]) -> AcPart {
    ("ac_plane_wave", "Plane wave".into(), vec![("dir", v3(d[0], d[1], d[2])), ("amp", n(1.0))])
}
