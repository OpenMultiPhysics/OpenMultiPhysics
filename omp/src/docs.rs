//! In-app documentation: help text for every attribute (from the Chrono API documentation
//! and source comments), a reference page per component, and the user manual.

use crate::library::{self, CompDef, ParamKind};

/// Help text of attribute `key` of component `kind` (the library's own help first, then
/// component-specific notes, then the generic meaning of the key).
pub fn param_help(kind: &str, key: &str) -> String {
    let own = library::def(kind).and_then(|d| d.params.iter().find(|p| p.key == key)).map(|p| p.help).unwrap_or("");
    let extra = specific(kind, key).or_else(|| generic(key)).unwrap_or("");
    match (own.is_empty(), extra.is_empty()) {
        (false, false) if !own.contains(extra) => format!("{own}\n\n{extra}"),
        (false, _) => own.to_string(),
        (true, false) => extra.to_string(),
        (true, true) => String::new(),
    }
}

fn specific(kind: &str, key: &str) -> Option<&'static str> {
    Some(match (kind, key) {
        ("gear_3d" | "rack_pinion", "alpha") => "Pressure angle of the teeth. Tilts the contact force; 20° is the standard involute value.",
        ("gear_3d", "beta") => "Helix angle; 0 for spur gears. Produces an axial thrust component.",
        ("beam" | "cable" | "plate" | "fe_line" | "fe_shell" | "fe_solid", "alpha") => "Rayleigh mass-proportional damping α: damping matrix C = α·M + β·K. Damps low frequencies.",
        ("beam" | "cable" | "plate" | "fe_line" | "fe_shell" | "fe_solid", "beta") => "Rayleigh stiffness-proportional damping β: C = α·M + β·K. Damps high frequencies; the modal damping ratio of mode i is ζ ≈ β·ω_i / 2.",
        ("torsion_spring", "k") => "Torsional stiffness: torque = −k·(φ1 − φ2 − phase) − c·(ω1 − ω2).",
        ("torsion_spring", "c") => "Torsional damping (N·m·s/rad).",
        ("elastic_gear", "k") => "Mesh stiffness: contact force F = k·δ + c·δ̇ along the line of action, with δ the tooth deflection.",
        ("elastic_gear", "c") => "Mesh damping.",
        ("tsda", "k") => "Linear spring stiffness: F = −k·(l − l0) − c·l̇ + f_act (positive F pulls the points together).",
        ("tsda", "c") => "Linear damping coefficient.",
        ("rsda", "k") => "Torsional stiffness: T = −k·(θ − θ0) − c·θ̇ + T_act about the joint axis.",
        ("rsda", "c") => "Torsional damping coefficient.",
        ("bushing", "type") => "Spherical (translational stiffness only, free rotation) or generic 6-DOF bushing (translational and rotational stiffness and damping).",
        ("force", "type") => "Force: a force on bodies (or nodal loads on FE node sets). Moment: a torque on bodies.",
        ("gearbox", "type") => "Straight or angled gearbox: the reaction torque is applied to the housing body.",
        ("motor_rot" | "motor_lin" | "freewheel", "mode") => "Control law of the motor: speed, position/angle or torque/force set-point.",
        ("motor_speed", "speed") => "Imposed angular speed (rad/s); the motor torque needed is an output.",
        ("conveyor", "speed") => "Belt speed (m/s) along the conveyor's local X axis.",
        ("vehicle_driver", "speed") => "Target speed of the path-follower driver's PID speed controller.",
        ("body", "radius") => "Radius of the sphere or cylinder.",
        ("body", "pos") => "Position (m) of the body's reference frame origin in absolute coordinates.",
        ("body", "inertia") => "Principal moments of inertia Ixx, Iyy, Izz (kg·m²) about the center of mass, along the body axes.",
        ("rack_pinion", "radius") => "Pitch radius of the pinion: one pinion turn moves the rack 2π·r.",
        ("vehicle_driver", "radius") => "Radius of the circular path.",
        ("convection_bc", "h") => "Film (heat transfer) coefficient h: heat flux q = h·(T − T∞) through the face.",
        ("wbm_acoustics", "h") => "Size of the finite elements in the FE region around the radiating body (hybrid FE–WB method); roughly six elements per wavelength are needed.",
        ("body", "size") => "Box side lengths along the body's X, Y, Z axes.",
        ("floor", "size") => "Half extent of the square floor slab in X and Y.",
        ("fe_line" | "fe_shell" | "fe_solid", "size") => "Target (maximum) element edge length of the mesher.",
        ("torque_source" | "applied_torque" | "rsda", "torque") => "Torque applied to the shaft or between the parts, as a function of time.",
        ("force", "fn") => "Time history scaling the force vector: F(t) = fn(t) · direction.",
        ("motor_rot" | "motor_lin", "fn") => "Set-point of the motor versus time (speed, angle/position or torque/force depending on the control).",
        ("body", "file") => "Wavefront OBJ (or STL) surface of the body; with OpenCASCADE also STEP / IGES. Mass properties come from the closed surface and the same triangles are used for collision.",
        ("vehicle_terrain", "file") => "OBJ mesh (mesh terrain) or grayscale image (height map) for the terrain patch.",
        ("wbm_acoustics", "file") => "WBM model saved by the WBM application (JSON).",
        ("vehicle_terrain", "height") => "Height of the terrain reference plane (Z).",
        ("floor", "height") => "Z coordinate of the floor's top surface.",
        ("body", "length") => "Cylinder length along its axis.",
        ("vehicle_terrain", "length") => "Terrain patch length (X).",
        ("vehicle_driver", "steering") => "Open-loop steering input in [−1, 1] versus time.",
        ("vehicle_wheeled", "steering") => "Steering mechanism template of the predefined model (Pitman arm, rack-pinion, …).",
        ("vehicle_driver", "throttle") => "Open-loop throttle input in [0, 1] versus time.",
        ("engine", "throttle") => "Throttle in [0, 1] versus time; scales the engine torque curve.",
        ("pressure", "p") => "Pressure on the faces (Pa); positive pushes against the face normal.",
        ("heat_flux_bc", "q") => "Heat flux into the face (W/m²).",
        ("heat_source", "q") => "Volumetric heat generation (W/m³).",
        ("plate" | "fe_shell", "t") => "Shell thickness.",
        ("elastic_gear" | "gear_3d", "ra") => "Primitive (pitch) radius of gear A; the ratio is rb/ra.",
        ("elastic_gear" | "gear_3d", "rb") => "Primitive (pitch) radius of gear B.",
        ("pulley", "ra") => "Radius of pulley A.",
        ("pulley", "rb") => "Radius of pulley B.",
        ("gear", "ratio") => "Transmission ratio τ: ω_out = τ·ω_in.",
        ("gearbox", "ratio") => "Transmission ratio τ of the gearbox: ω_out = τ·ω_in (relative to the housing).",
        ("clutch", "tmax") => "Maximum torque the clutch transmits when fully engaged; above it the clutch slips (select an iterative variational inequality (VI) solver in Run Setup).",
        ("brake", "tmax") => "Maximum braking torque, modulated by the brake command.",
        ("clutch", "modulation") => "Engagement in [0, 1] versus time.",
        ("brake", "modulation") => "Brake command in [0, 1] versus time.",
        ("vehicle_wheeled" | "vehicle_tracked", "model") => "Predefined Chrono::Vehicle model, assembled from its subsystem templates.",
        ("prescribed_motion", "x" | "y" | "z") => "Imposed displacement of the body along the global axis versus time.",
        ("prescribed_motion", "angle") => "Imposed rotation angle about the given axis versus time.",
        ("motor_angle", "angle") => "Imposed shaft angle versus time.",
        ("shaft_body" | "shaft_body_trans", "axis") => "Direction in the body frame along which the shaft drives the body.",
        ("gearbox", "dir") => "Shaft direction in the housing frame.",
        ("force", "point") => "Application point on the body (body frame if 'local', else absolute).",
        ("point_probe", "point") => "Point in the body frame whose position, velocity and acceleration are recorded.",
        ("peri_solid", "material") => "Peridynamic constitutive model: bond-based (Poisson ratio fixed at 1/4), its implicit variant, the state-based linear elastic model (any Poisson ratio), springs or breakable springs, or a liquid.",
        ("peri_solid", "spacing") => "Lattice step of the peridynamic particles. Finer spacing means more particles: more accurate and slower.",
        ("peri_solid", "damping") => "Bulk damping of the bonds as Rayleigh β.",
        ("fe_line", "plastic") | ("fe_line", "yield_n") | ("fe_line", "yield_m") | ("fe_line", "hardening") => "Lumped elastoplasticity of the isogeometric analysis (IGA) Cosserat section with yield forces / moments and linear hardening.",
        ("fe_solid", "yield") => "Initial yield stress of the elastoplastic ANCF 3813_9 brick (J2) or cohesion-like yield of the Drucker-Prager models.",
        ("fe_solid", "hardening_slope") => "Linear isotropic hardening modulus (0 = perfectly plastic).",
        ("fe_solid", "friction_angle") => "Drucker-Prager internal friction angle.",
        ("fe_solid", "dilatancy") => "Drucker-Prager dilatancy angle (plastic volume change).",
        ("ac_domain", "adim") => "2D (cross-section, line sources, Hankel waves outside) or 3D acoustic model.",
        ("ac_domain", "region") => "Unbounded: radiation / scattering in free space (truncation circle / sphere with outgoing waves outside). Bounded: a rectangular (2D) or box (3D) cavity whose walls are rigid unless an Acoustic Wall sets another condition.",
        ("ac_domain", "center") => "Center of the truncation circle / sphere.",
        ("ac_domain", "radius") => "Truncation radius; 0 encloses all obstacles with a 20 % margin. A single circle / sphere at the center is used directly as the truncation boundary (exact).",
        ("ac_domain", "lo") | ("ac_domain", "hi") => "Corners of the cavity.",
        ("ac_domain", "c") => "Speed of sound of the fluid.",
        ("ac_domain", "rho") => "Density of the fluid.",
        ("ac_domain", "eta") => "Loss factor (complex speed of sound c·(1 + jη)).",
        ("ac_obstacle", "shape") => "2D: circle (16-gon unless it is the only, centered obstacle), rectangle or regular polygon. 3D: spheres (any number, multi-level WBM) or one box.",
        ("ac_obstacle", "bc") | ("ac_wall", "bc") => "Surface condition: rigid (vn = 0), sound-soft (p = 0), impedance p = Z·vn, prescribed normal velocity (vibrating surface), or absorbing (Z = ρc).",
        ("ac_obstacle", "z_rel") | ("ac_wall", "z_rel") => "Normal impedance as a multiple of the characteristic impedance ρc.",
        ("ac_obstacle", "vn") | ("ac_wall", "vn") => "Amplitude of the prescribed normal velocity (positive out of the fluid region's boundary into the fluid).",
        ("ac_wall", "face") => "Wall of the cavity box the condition applies to.",
        ("ac_source", "skind") => "Strength as the pressure amplitude at 1 m or as a volume velocity (m³/s).",
        ("ac_plane_wave", "dir") => "Propagation direction of the incident plane wave (normalized).",
        ("ac_plane_wave", "amp") => "Pressure amplitude of the incident wave.",
        ("ac_mic", "pos") => "Microphone position; SPL there is a result spectrum.",
        ("ac_mic", "layout") => "How the microphone positions are given: one point, a typed list, a line array or a circular arc array. Each point gives its own SPL spectrum.",
        ("lin_actuator", "offset") => "Base distance d0 of d(t) = d0 + f(t) between the two points; a negative value takes the initial distance.",
        ("particle_cloud", "n") => "Number of particles in the cloud.",
        ("vehicle_terrain", "n") => "Bekker–Wong sinkage exponent n: p = (Kc/b + Kφ)·zⁿ.",
        ("planetary", "t0") => "Ordinary (Willis) ratio t0 = −z_ring / z_sun of the planetary gear set: ω_ring − ω_carrier = t0·(ω_sun − ω_carrier).",
        _ => return None,
    })
}

fn generic(key: &str) -> Option<&'static str> {
    Some(match key {
        "E" => "Young's modulus of the material (Pa). Steel ≈ 2.1e11, aluminium ≈ 7e10, rubber ≈ 1e6–1e7.",
        "Ex" | "Ey" => "Young's modulus along the orthotropic material direction (fiber direction set by the fiber angle).",
        "Gxy" | "Gxz" | "Gyz" => "Shear modulus of the orthotropic material in the given plane.",
        "nu" | "nuxy" => "Poisson ratio ν in [0, 0.5). Steel ≈ 0.3; near 0.5 the material is nearly incompressible (locking for linear tetrahedra).",
        "rho" => "Mass density (kg/m³).",
        "density" => "Mass density (kg/m³) used with the shape's volume to compute mass and inertia.",
        "mass" => "Body mass (kg).",
        "mass_mode" => "From density: mass and inertia of the homogeneous shape (the 'Mass' attribute is not used). Given mass (scaled inertia): the shape's inertia scaled to the given mass. Given mass and inertia: mass and inertia tensor given directly. Given mass, COM and inertia: as before, and the center of mass of a mesh body is placed where given (CAD export values).",
        "com" => "Center of mass in the body's reference frame (mesh bodies). The inertia tensor is given in axes parallel to the reference frame at this point.",
        "fixed" => "Immovable body: it keeps its position and orientation whatever touches it. Use it for terrain, ramps and obstacles.",
        "vis_file" => "OBJ or STL surface drawn in place of the primitive shape (vertices in the body's reference frame, meters). Mass, inertia and the collision shape still follow the primitive shape.",
        "t_skip" => "Initial transient to ignore: the monitored quantity is reported as zero before this time.",
        "inertia_xy" => "Products of inertia Ixy, Ixz, Iyz.",
        "rot" => "Orientation as Euler angles X-Y-Z (degrees), applied in that order about the fixed axes.",
        "vel" => "Initial linear velocity of the center of mass.",
        "angvel" => "Initial angular velocity in absolute coordinates.",
        "shape" => "Geometry of the body: box, sphere, cylinder, ellipsoid, convex hull of points, a mesh file or a point mass. Mass, inertia, visualization and the collision shape follow from it.",
        "semi" => "Ellipsoid semi-axes along the body's X, Y, Z axes.",
        "cyl_axis" => "Body axis along which the cylinder is aligned.",
        "collide" => "Adds a collision shape and a smooth contact (SMC) material: the body contacts floors, terrain and other contact-enabled bodies and FE parts.",
        "friction" => "Coulomb friction coefficient μ of the contact material.",
        "restitution" => "Coefficient of restitution e in [0, 1]: 1 = perfectly elastic impact.",
        "young" => "Contact stiffness: Young's modulus of the smooth contact (SMC, Hertz) model. Higher values reduce penetration but need smaller time steps.",
        "file_scale" => "Scale factor applied to the coordinates of the geometry file (e.g. 0.001 for millimetres).",
        "loc_mode" => "Where the joint is: Auto places it at the connected FE node, else at the center of the overlap of the two parts' bounding boxes (or the body origin if the other side is ground); Relative to A / B: an offset in that part's frame; Absolute: a global point.",
        "axis_mode" => "How the joint axis is given: absolute direction, or a direction in part A's or part B's frame (rotates with the part's initial orientation).",
        "offset" => "Offset of the joint from the part's frame origin, in the part frame.",
        "axis" => "Joint axis direction (normalized automatically). Revolute joints rotate about it, prismatic joints slide along it.",
        "pt_mode" => "How the two attachment points are given: absolute coordinates, relative to the connected parts, or at the parts' origins.",
        "pa" | "a" => "Attachment point on part A (end A).",
        "pb" | "b" => "Attachment point on part B (end B).",
        "limits" => "Enables the joint limits: beyond them a one-sided constraint stops the motion (without rebound). Transient studies then use the linearized Euler integrator; Chrono::Multicore is not used.",
        "lim_min" => "Lower limit (rad for revolute joints, m for prismatic joints).",
        "lim_max" => "Upper limit (rad for revolute joints, m for prismatic joints).",
        "cx" | "cy" | "cz" => "Constrains the translation along this axis of the joint frame.",
        "crx" | "cry" | "crz" => "Constrains the rotation about this axis of the joint frame.",
        "k" => "Stiffness.",
        "c" => "Damping coefficient.",
        "kt" => "Translational stiffness of the bushing (N/m), equal in the three directions.",
        "kr" => "Rotational stiffness of the bushing (N·m/rad).",
        "ct" => "Translational damping of the bushing (N·s/m).",
        "cr" => "Rotational damping of the bushing (N·m·s/rad).",
        "l0" => "Rest length of the spring; a negative value takes the initial distance between the points.",
        "law" => "Linear spring (k, c) or a nonlinear force–deflection table.",
        "f_defl" => "Spring force versus deflection (l − l0), e.g. imported from a CSV table; damping is still c·l̇.",
        "force" => "Additional actuator force along the spring line versus time.",
        "angle0" => "Initial angle / rest angle.",
        "phase" => "Rest phase angle of the torsion spring.",
        "speed0" => "Initial angular speed of the shaft.",
        "distance" => "Imposed distance along Z between the two frames.",
        "dir_x" => "Direction of the translational degree of freedom.",
        "pitch" => "Screw lead: translation per full turn.",
        "epicyclic" => "Internal (ring) gear: both gears turn in the same direction.",
        "internal" => "Internal gear: the gears turn in the same direction.",
        "guide" => "Constraint the motor adds besides the driven degree of freedom: a full revolute/prismatic guide, a cylindrical/free guide, or none.",
        "fn" => "Time history (function of time): constant, ramp, sine, step, pulse, polynomial, table or CSV file.",
        "dir" => "Direction (and magnitude) vector.",
        "local" => "Vectors are given in the body frame and rotate with it; otherwise they are absolute.",
        "fx" | "fy" | "fz" => "Force component versus time.",
        "distribute" => "On node sets: distribute the total load over the nodes (by area or volume share) or apply it to each node.",
        "flip" => "Reverses the pressure direction (sign of the face normals).",
        "T" => "Imposed temperature (K) on the nodes (Dirichlet condition of the temperature field).",
        "T0" => "Initial temperature of the part (K).",
        "Tinf" => "Ambient fluid temperature T∞ of the convection condition (K).",
        "Tenv" => "Temperature of the surroundings for radiation (K): q = ε·σ·(T⁴ − T_env⁴).",
        "emissivity" => "Surface emissivity ε in [0, 1].",
        "V" => "Imposed electric potential (V) on the nodes.",
        "eps" => "Electric permittivity of the material (F/m) for electrostatics.",
        "k_th" => "Thermal conductivity (W/(m·K)).",
        "alpha" => "Coefficient of thermal expansion (1/K).",
        "physics" => "What the solid part solves: corotational elasticity, multiphysics thermal, thermo-elastic or hyperelastic fields, or a scalar field (heat conduction / electrostatics with Tetra 4_P).",
        "element" => "Finite element type of the part (see the element table in the documentation).",
        "order" => "Polynomial order of the B-spline (IGA) beam.",
        "section" => "Cross-section shape of the beam.",
        "wy" => "Section width along the section Y axis (diameter for circular sections).",
        "wz" => "Section width along the section Z axis.",
        "ydir" => "Direction of the section Y axis (must not be parallel to the beam).",
        "d" => "Diameter of the cable / bar section.",
        "damping" => "Structural damping coefficient of the element.",
        "material" => "Isotropic or orthotropic shell material (Reissner / Kirchhoff / ANCF).",
        "fiber" => "Orientation of the orthotropic material X axis in the shell plane (degrees).",
        "gravity" => "Applies the part's own weight.",
        "growth" => "Element size ratio between neighbouring elements away from the boundary (1 = uniform).",
        "min_size" => "Smallest element size near the boundary and small features.",
        "nel" => "Number of elements along the beam.",
        "nx" | "ny" => "Number of elements along the plate edge.",
        "lx" | "ly" | "lz" => "Dimension along the local axis.",
        "origin" => "Corner of the plate.",
        "n_modes" => "Number of internal modes kept by the modal reduction.",
        "reduce" => "Craig-Bampton / Herting reduction of the part (modal reduction).",
        "reduction" => "Craig-Bampton (fixed-interface modes) or Herting (free-interface modes) reduction.",
        "teeth" => "Number of ratchet teeth of the freewheel.",
        "reverse" => "Free wheeling in the opposite direction.",
        "curve" => "Full-throttle engine torque versus speed.",
        "capacity" => "Capacity factor K versus speed ratio of the torque converter.",
        "torque_ratio" => "Torque ratio versus speed ratio of the torque converter.",
        "p_pump" | "p_tank" => "Supply / return pressure of the hydraulic circuit.",
        "p1" | "p2" => "Initial pressure in the cylinder chamber.",
        "l1" | "l2" => "Initial length of the cylinder chamber.",
        "input" => "Valve spool command in [−1, 1] versus time.",
        "f0" => "Initial load used to set the initial chamber pressures in equilibrium (0 = none).",
        "tire" => "Tire model template (TMeasy, Pacejka, Fiala, rigid, FEA, …).",
        "engine" => "Engine model template (shafts-based, simple map, simple).",
        "transmission" => "Transmission template (automatic shafts / simple map, manual).",
        "drive" | "driveline" => "Driveline template and driven wheels.",
        "brake" => "Brake template: Simple (direct torque) or Shafts (clutch-based; locks with direct solvers).",
        "shoe" => "Track shoe template (single or double pin).",
        "init_pos" => "Initial position of the chassis reference frame.",
        "init_yaw" => "Initial heading angle (degrees).",
        "init_speed" => "Initial forward speed.",
        "vehicle_file" | "engine_file" | "trans_file" | "tire_file" => "Chrono::Vehicle JSON specification file (empty: the HMMWV file shipped with Chrono).",
        "path" => "Reference path of the path-follower driver.",
        "path_length" => "Length of the straight segment / run-in.",
        "braking" => "Open-loop braking input in [0, 1] versus time.",
        "kc" | "kphi" => "Bekker–Wong pressure–sinkage parameters of the soil contact model (SCM): p = (Kc/b + Kφ)·zⁿ.",
        "cohesion" => "Mohr–Coulomb cohesion of the soil (Pa).",
        "phi" => "Mohr–Coulomb internal friction angle (degrees).",
        "janosi" => "Janosi–Hanamoto shear deformation modulus (m).",
        "elastic_k" => "Elastic stiffness of the soil before plastic sinkage (Pa/m).",
        "damping_r" => "Vertical damping of the soil (Pa·s/m).",
        "resolution" => "SCM grid spacing (m); smaller = more accurate and slower.",
        "width" => "Width (Y) of the terrain patch.",
        "hmax" => "Height corresponding to white in the height-map image.",
        "example" => "Built-in WBM example model.",
        "f_min" | "f_max" => "Frequency range of the acoustic sweep in a transient study (other studies use the Run Setup frequency sweep).",
        "n_freq" => "Number of analysis frequencies.",
        "spacing" => "Linear or logarithmic frequency spacing.",
        "n_trunc" => "Truncation factor of the wave function expansion: number of wave functions ∝ N·k·L (larger = more accurate, more expensive).",
        "mics" => "Microphone positions where SPL is evaluated, as 'x y z; x y z'.",
        "patches" => "Number of surface patches per direction used to describe the body's normal velocity.",
        "stick" => "Ratio of static to dynamic braking torque (values > 1 hold the joint at rest).",
        "clearance" => "Radial play between pin and hole.",
        "diameter" => "Pin diameter (contact radius inside the clearance).",
        "points" => "Curve points 'x y z; x y z; …' (absolute) interpolated by a cubic B-spline fixed to part B.",
        "lo" | "hi" => "Corners of the box filled with particles.",
        "seed" => "Seed of the random jitter of the particle lattice.",
        "ixx" => "Added moments of inertia about the body reference point.",
        "ixy" => "Added products of inertia.",
        "m" => "Added mass coefficients along x, y, z (diagonal of the 6×6 added-mass block).",
        "j" => "Added inertia coefficients about x, y, z.",
        "frame" => "Axes of the added-mass coefficients: inertial (e.g. from a BEM code) or body-fixed.",
        "index" => "Position of this subsystem in the vehicle (axles front to rear; steering mechanisms in order).",
        "suspension" => "Suspension template (JSON): double wishbone, MacPherson strut, multi-link, solid axle, leaf spring, …",
        "location" => "Location of the subsystem in the chassis reference frame (x forward, z up).",
        "driven" => "The driveline drives this axle (its index goes to the driveline's 'Suspension Indexes').",
        "wheel" => "Wheel template (JSON): mass, inertia, width, visualization.",
        "wheelbase" | "turn_radius" | "max_steer" => "Vehicle geometry used by the steering controllers of path-follower drivers.",
        "v_target" => "Speed whose first crossing gives the acceleration time.",
        "t_from" => "Metrics ignore the samples before this time (settling of the suspension at the start).",
        "max_stretch" => "Critical relative bond elongation: bonds stretched beyond it break (fracture). 0 = unbreakable.",
        "horizon" => "Bond horizon as a multiple of the spacing: each particle bonds with the neighbours within this radius (use 1.5–2).",
        "collision" => "Radius of the contact spheres of the surface particles, as a multiple of the spacing.",
        "region_lo" | "region_hi" => "Box of particles forming the 'region' port (e.g. clamped by a Fixed Support).",
        "viscosity" => "Dynamic viscosity of the peridynamic liquid.",
        "pstiff" => "Pressure stiffness of the peridynamic liquid (weakly compressible model).",
        "dir_mode" => "Keep the slope the node has at the start, or impose an absolute direction.",
        "max_gap" => "Only nodes closer than this to the other surface are tied.",
        "ray_alpha" => "Mass-proportional Rayleigh damping of the continuum.",
        "throttle" => "Throttle input versus time.",
        "torque" => "Torque versus time.",
        "ratio" => "Transmission ratio.",
        "tmax" => "Torque limit.",
        "modulation" => "Engagement / command in [0, 1] versus time.",
        "speed" => "Speed set-point.",
        "angle" => "Angle versus time.",
        "height" => "Height.",
        "length" => "Length.",
        "radius" => "Radius.",
        "size" => "Size.",
        "t" => "Thickness.",
        "p" => "Pressure.",
        "q" => "Heat flux or source.",
        "h" => "Coefficient.",
        "point" => "Point.",
        "x" | "y" | "z" => "Displacement versus time.",
        "mode" => "Mode of operation.",
        "type" => "Variant of the component.",
        "file" => "Input file.",
        _ => return None,
    })
}

/// Long documentation of a component kind: usage notes beyond the library description.
fn notes(kind: &str) -> &'static str {
    match kind {
        "body" => "A rigid body. Its frame port is an owner: joints, springs, loads and supports wired to it act on the body. Wiring two bodies' frame ports directly welds them. Supports and imposed motions come from boundary-condition components, never from attributes.",
        "ground" => "The absolute (fixed) frame. Any connector port left unconnected also attaches to ground.",
        "floor" => "A fixed box whose top surface is at the given height. Only bodies and FE parts with contact enabled interact with it.",
        "revolute" | "spherical" | "prismatic" | "cylindrical" | "universal" | "fixed_joint" | "planar" | "parallel" | "orthogonal" => "Kinematic joints constrain the frames of the two connected owners. Wired to FE node sets (faces, connection areas), they act through a rigid ‘spider’ frame at the set's centroid. The resolved location appears below the attributes and in the 3D preview.",
        "tsda" => "Translational spring-damper-actuator between two points. Channels: length, length rate, force.",
        "rsda" => "Rotational spring-damper-actuator about the joint axis. Channels: angle, rate, torque.",
        "bushing" => "Compliant connection. It contributes stiffness matrices, so it needs a direct solver or ADMM (not BB / APGD / PSOR).",
        "fixed_support" => "Removes the selected degrees of freedom of the owner it is wired to. Bodies are constrained to ground; FE node sets have their node coordinates fixed.",
        "prescribed_motion" => "Imposes a time-dependent position / rotation on a body relative to ground.",
        "force" => "A force or moment versus time on a body, or distributed over an FE node set.",
        "pressure" => "Pressure on the faces of an FE connection area (shells and solids).",
        "fe_line" | "fe_shell" | "fe_solid" => "Finite element (FE) part with geometry from primitives and booleans or imported files, meshed with the chosen element type.\n\nOpen the part editor to edit geometry and connection areas. Each area becomes an owner port for joints, supports and loads. You can enable contact per part (surface mesh, node cloud or segment set).",
        "wbm_acoustics" => "An additional analysis that runs after the structural (transient) study. It uses the wave based method (WBM): see Acoustics (WBM) in the manual.",
        "vehicle_wheeled" | "vehicle_tracked" | "vehicle_json" => "Chrono::Vehicle model.\n\n• Wire payloads, trailers and sensors to the chassis port, which is an ordinary body owner\n• Wire a terrain and a driver to the systems port\n• Use SparseQR (wheeled) or Barzilai-Borwein (tracked: a direct solver treats the lock clutches of the braked differential as rigid, so the vehicle cannot steer) as the solver; tracked vehicles also need the linearized Euler rule and dt ≤ 0.5 ms with SMC contact
• A wheeled vehicle starts rolling at its initial speed; tracked vehicles cannot start with a speed. Bodies that ride on a moving vehicle need the same initial velocity
• There is no ABS: a high brake pedal level locks the wheels (about 0.5 and above for the 4000 N·m road-vehicle brakes) and the stop becomes much longer",
        "clutch" | "brake" | "freewheel" => "Friction limits of these power-train elements are box constraints: direct solvers (SparseLU/QR) keep them locked. Select ChSolverBB, APGD or PSOR in Run Setup to let them slip.",
        k if crate::circuit::is_circuit(k) => crate::circuit::notes(k),
        k if crate::thermal_net::is_thermal(k) => crate::thermal_net::notes(k),
        k if crate::control::is_control(k) => crate::control::notes(k),
        k if crate::gas::is_gas(k) => crate::gas::notes(k),
        k if crate::cfd::is_cfd(k) => crate::cfd::notes(k),
        k if crate::refrig::is_refrig(k) => crate::refrig::notes(k),
        k if crate::chem::is_chem(k) => crate::chem::notes(k),
        _ => "",
    }
}
fn kind_name(k: &ParamKind) -> &'static str {
    match k {
        ParamKind::Num(_) => "number",
        ParamKind::Int => "integer",
        ParamKind::Vec3(_) => "vector (x, y, z)",
        ParamKind::Bool => "on / off",
        ParamKind::Choice(_) | ParamKind::DynChoice(_) => "choice",
        ParamKind::Func(..) => "function of time",
        ParamKind::Text => "text",
        ParamKind::File(..) => "file",
    }
}

/// Notes of a kind plus what its optional ports mean (housing: reaction on the mounting body; heat ports of gas
/// components: coupling to the thermal network).
fn with_port_notes(d: &CompDef, notes: &str) -> String {
    let mut s = notes.to_string();
    let mut add = |t: &str| {
        if !s.is_empty() {
            s.push_str("\n\n");
        }
        s.push_str(t);
    };
    if d.ports.iter().any(|p| p.name == "housing" && p.domain == library::Domain::Mech) {
        add("Housing port: wire it to the body that carries the machine (stator, compressor casing, engine mount). The reaction of the shaft torque then acts on that body about the 'housing axis' (the direction of positive shaft rotation in the body's frame); with the port open the reaction goes to ground.");
    }
    if d.kind == "gas_cylinder" {
        add("Block port: with the crank shaft wired and no piston body, the reaction of the gas torque acts on the body wired to 'block' about the 'housing axis' (the engine's roll torque on its mounts); open, it goes to ground. With a piston body, 'block' takes the reaction of the gas force.");
    }
    match d.kind {
        "th_heat_pipe" => add("Heat pipe: Q = G·(T_evap − T_cond) while the mean temperature lies inside the operating range (lowest … highest operating temperature), limited to the capillary limit Q_max, in which case the evaporator end heats up beyond what G·ΔT would give. Outside the range (frozen working fluid, dry-out) only the wall conductance G_off remains. Both ends must be wired to heat nodes. Channels: the heat flow, the evaporator and condenser temperatures and the heat transferred."),
        "th_pump" => add("Pump / fan on a shaft: flow rate = rated flow × n / n_rated, shaft power = rated power × (n / n_rated)³, and the pump loads its Chrono shaft with the torque P/ω against the rotation. Wire a motor (circuit machine, engine, turbine) to the 'shaft' port through a Shaft; Coolant Flow sections of the same loop can name this pump in 'Same flow as' and follow its flow. The fraction 'heat_frac' of the shaft power heats the fluid."),
        "el_foc" => add("Drive enable: the 'enable' function of time switches the drive off (0: the current loops hold zero current and the speed loop is reset), for instance after a holding brake engaged; 1 (default) keeps it running. A PID Controller can drive the reference ('ref': speed in rpm or torque in N·m).\n\nLimits: the torque reference is limited to the torque of i_max on the MTPA curve; the current loops limit the voltage to k_u·V_dc/√3 (SVPWM) with anti-windup to the realizable reference, so a limited step settles without an L/R tail. The channels 'modulation index', 'voltage demand / limit' (≥ 1: limited within the output interval), the 0/1 flags 'voltage limited' and 'current limited', and 'realizable torque' show when a limit acts; the run log notes drives limited for more than 1 % of the run. Field weakening ('fw') holds the steady-state voltage at 95 % of the limit above base speed and follows the voltage / current-limit envelope (MTPV where ψ_f/L_d < i_max) with zero steady-state speed error wherever the speed can be reached."),
        "el_dc_ctrl" => add("Drive enable: the 'enable' function of time switches the drive off (0: zero current reference, the current loop holds zero current and the speed loop is reset); 1 (default) keeps it running. A PID Controller can drive the speed reference ('ref', rpm).\n\nLimits: armature voltage ±V_dc (anti-windup to the realizable reference, no L_a/R_a tail), current reference ±i_max; the speed integrator stops while the realizable current falls short of the demand. Channels 'modulation index' (|u|/V_dc), 'voltage demand / limit', and the flags 'voltage limited' and 'current limited'."),
        "el_vhz" => add("Drive enable: the 'enable' function of time switches the output off (0: zero voltage and frequency; there is no current loop, so a machine that is still turning is braked by its own back-EMF through the zero-voltage inverter, and the frequency ramp starts from zero again when the drive is enabled); 1 (default) keeps it running. A PID Controller can drive the frequency reference ('f_ref', Hz)."),
        "motor_rot" | "motor_lin" => add("Closed-loop set-point: in Speed, Torque or Force control a PID Controller can drive the set-point 'fn' (target 'Component | fn'; rad/s or N·m for the rotary motor, m/s or N for the linear actuator), for instance a cruise or speed control that measures the speed of a body and sets the motor torque. The controller output replaces the set-point function and is held over each Run Setup step. Angle / Position control cannot be driven."),
        "motor_speed" | "torque_source" | "applied_torque" => add("Closed-loop set-point: a PID Controller can drive the speed [rad/s] of a Speed Motor or the torque [N·m] of a Torque Source / Applied Torque (target 'Component | speed' or 'Component | torque'); the output replaces the set-point function and is held over each Run Setup step."),
        "ref_valve" => add("Closed-loop opening: in the dynamic loop a PID Controller can drive the opening (target 'Component | opening', fraction of the design flow area, 0–5; 1 is the design opening), for instance to hold the evaporator superheat measured as 'Evaporator | outlet superheat' (reverse action: a larger opening lowers the superheat). The valve then follows the command with its actuator lag instead of its own thermostatic or high-pressure controller. Not available for a fixed orifice or the quasi-steady model."),
        "th_convection" => add("Closed-loop film coefficient: a PID Controller can drive h (target 'Component | h', W/(m²·K)), for instance the fan speed of an air cooler (reverse action: more airflow lowers the temperature). Between two lumped nodes (or one node and a fluid temperature) only; the face load on a painted FE surface is fixed."),
        "cfd_probe" => add("Reference probe: naming another CFD Flow Probe of the same domain in 'Reference probe (name)' adds the channels 'pressure difference' (this probe minus the reference, with the hydrostatic part ρ·g·Δx that the lattice leaves out: the pressure drop of a channel or filter) and, with heat transfer on, 'temperature difference'."),
        _ => {}
    }
    if d.kind.starts_with("gas_") && d.ports.iter().any(|p| p.name == "heat" && p.domain == library::Domain::Heat) {
        add("Heat port: wired to a node of the thermal network (a Thermal Mass for the liner / head, a coolant node), the wall temperature is the node's and the wall heat flows into it; open, the 'Wall temperature (heat port open)' attribute applies.");
    }
    s
}

/// Structured reference page of a component.
pub struct CompDoc {
    pub title: String,
    pub summary: String,
    /// primary object of the physics library (library name not included)
    pub chrono: String,
    /// library that computes the component: "Chrono", "Cantera", "Circuit engine", …
    pub physics_lib: String,
    /// label for display, e.g. "Chrono: ChLinkLockRevolute" or "Cantera: IdealGasReactor"
    pub physics: String,
    pub notes: String,
    pub ports: Vec<(String, String)>,
    /// (group, label, type / unit, default, help)
    pub params: Vec<(String, String, String, String, String)>,
}

pub fn component_doc(d: &CompDef) -> CompDoc {
    let ports = d
        .ports
        .iter()
        .map(|p| {
            (
                p.name.to_string(),
                format!("{} · {}", p.domain.name(), if p.owner { "owner (a body, shaft, node set or vehicle the connectors act on)" } else { "connector (acts on the owner it is wired to)" }),
            )
        })
        .collect();
    let params = d
        .params
        .iter()
        .map(|p| {
            let unit = match &p.kind {
                ParamKind::Num(unit) | ParamKind::Vec3(unit) | ParamKind::Func(_, unit) => format!("{} [{unit}]", kind_name(&p.kind)),
                ParamKind::Choice(o) => format!("choice: {}", o.join(" / ")),
                k => kind_name(k).to_string(),
            };
            (p.group.to_string(), p.label.to_string(), unit, p.default.display(), param_help(d.kind, p.key))
        })
        .collect();
    CompDoc { title: d.name.to_string(), summary: d.description.to_string(), chrono: d.physics_object().to_string(), physics_lib: d.physics_lib().to_string(), physics: d.physics_ref(), notes: with_port_notes(d, notes(d.kind)), ports, params }
}

/// Help of the Run Setup fields.
pub fn study_help(key: &str) -> &'static str {
    match key {
        "kind" => "• Transient: time integration of the dynamics\n• Static: equilibrium (linear or nonlinear)\n• Modal: natural frequencies and mode shapes, from a Krylov-Schur eigen solver on the constrained system\n• Steady State (Frequency Domain): response to harmonic loads at each frequency of a sweep, from the system linearized at its initial (or statically pre-loaded) state: [K(1 + iη) + iωR − ω²M] x = F with the constraints Cq x = 0, built from the mass, damping, stiffness and constraint Jacobian matrices",
        "f_range" => "First and last frequency of the frequency-domain sweep. Acoustics (WBM) analyses use this sweep in every study except the transient one, where the analysis component sets its own range.",
        "n_freq" => "Number of frequencies of the sweep, linearly or logarithmically spaced. Each frequency is an independent complex sparse solve, and the solves run in parallel. Acoustics (WBM) analyses are solved (and their pressure fields stored) at every one of them.",
        "loss_factor" => "Structural (hysteretic) damping of the frequency-domain study: the stiffness becomes K·(1 + iη), so a resonance peak has a damping ratio ≈ η/2. Material Rayleigh damping and dampers add their own damping matrix R.",
        "multicore" => "Chrono::Multicore runs collision detection and an iterative solver in parallel for models with many contacting rigid bodies (granular material, mixers).\n• Auto: uses it for transient models of rigid bodies, contact, kinematic joints and speed motors with at least 64 colliding bodies\n• On: forces it (the model check refuses other components)\n• Off: always uses the standard system, which also runs in parallel with OpenMP (FEA element loops, collision)",
        "threads" => "OpenMP threads of the Chrono system. 0: all cores for the standard system; for Chrono::Multicore, one thread per ~1250 bodies (thread synchronization costs more than it gains on small models).",
        "t_end" => "End time of the transient simulation.",
        "dt" => "Integration time step. Stiff contact, light FE parts and high-frequency dynamics need small steps. Implicit integrators stay stable with larger steps but damp high frequencies. You can type scientific notation (1e-6). The smallest allowed step is 1e-8 s, and negative values are rejected.",
        "out_dt" => "Output interval: channels and animation frames are recorded every out_dt (at least 1e-8 s).",
        "integrator" => "• Euler implicit, linearized: one Newton iteration, fast, first order, Chrono's default\n• Euler implicit (Newton): Newton iterations\n• HHT-α: second order with numerical damping α = −0.2, recommended for FEA\n• Newmark",
        "max_iters" => "Maximum Newton iterations per step (Euler implicit / HHT / Newmark).",
        "tol" => "Absolute tolerance of the Newton iterations (0 = Chrono default).",
        "gravity" => "Gravitational acceleration vector.",
        "n_modes" => "Number of modes computed by the modal analysis.",
        "damped_modal" => "Computes complex (damped) modes: frequencies and damping ratios ζ.",
        "modal_preload" => "Computes the static equilibrium first and linearizes around it (e.g. a rotating or gravity-loaded structure).",
        "static_nonlinear" => "Nonlinear static analysis (Newton iterations with load steps, large displacements) instead of a single linear solve. A linear solve uses the stiffness of the undeformed state: the reaction forces and moments of supports and the section forces of beams are then the linear ones (they balance the applied loads), while the stresses are evaluated from the computed displacements.",
        "contact_method" => "• SMC (smooth contact): penalty contact with stiffness and damping from the material (Young's modulus, restitution). The restitution entered is the restitution obtained (Hooke and Hertz; 0.01 lower limit; e below 0.135 means an overdamped contact that separates slowly), and the effective radius of curvature of curved contacts is computed from the shapes (the Hertz stiffness scales with size). Follows Coulomb friction exactly. Works with every solver and with FEA.\n• NSC (non-smooth contact): hard contact solved as a complementarity problem (ChSolverBB / APGD / PSOR, or ADMM with FEA). Robust for stacks, granular media and feeders. Coulomb friction is solved through a convexified friction cone (Anitescu-Tasora): at a sliding contact this relaxation produces a normal separation speed μ·|v_slip|. In steady sliding it only opens a gap of μ·|v_slip|·h. When sliding starts from contact, for example a ball launched sliding on a floor or a sliding body that lands, the body leaves the surface with v_n = μ·v₀/(1 + 3.5·μ²) for a solid sphere and then hops ballistically to a height v_n²/(2g): 1, 14 and 32 mm for μ = 0.05, 0.2 and 0.6 at v₀ = 3 m/s. Neither the time step nor the VI solver changes this (APGD, BB and converged PSOR give the same result). It matters when μ·v₀ is large: use SMC contact when the sliding phase must follow Coulomb's law exactly.",
        "collision_margin" => "Safe margin of the collision shapes: the edges of hulls, cylinders and rounded shapes are rounded by it, which shrinks their supported footprint (tipping stability). 0 = automatic: each body gets 2 % of its smallest half dimension (at most 0.01 m, at least 0.1 mm). A value above 0 is applied to every body as given; the model check warns when it exceeds 5 % of the half dimension of a hull or cylinder.",
        "collision_envelope" => "Distance at which contacts are created before the shapes touch. 0 = automatic: with NSC each body gets half of its smallest half dimension (at most 0.03 m, at least 1 mm), SMC has no envelope. A value above 0 is applied to every body as given. Long cylinders (and slender boxes next to curved shapes) collide as compounds of short segments, which keeps single-precision contact distances accurate.",
        "contact" => "Smooth (SMC) contact: stiff contact includes the contact Jacobians in the implicit integration (stable for stiff contacts at large steps; requires a direct solver; impacts lose restitution through numerical damping at coarse steps). The normal force model is Hertz, Hooke, Flores or plain Coulomb.",
        "solver" => "• SparseQR (default): robust with redundant constraints (vehicles, supports applied twice). The system is equilibrated and factorized by the fast sparse solver of the build (Pardiso MKL, Apple Accelerate LDLᵀ / LU or Eigen SparseLU); redundant constraint rows are found and left out first (their reactions go to the equivalent constraints), and only a matrix that stays singular (motions a static analysis leaves free) or contradicting redundant constraints are solved by the slower rank-revealing sparse QR. The run log says which was used\n• SparseLU: Eigen sparse LU of the unscaled system; a system it cannot factorize is solved by the SparseQR path instead and the run log counts them. Fast on small models, much slower than the default on large FE models when Pardiso MKL or Apple Accelerate is available\n• ADMM: handles stiffness and contacts as variational inequalities (VI)\n• Barzilai-Borwein / APGD / PSOR: iterative VI solvers for rigid and shaft systems; they let clutches, brakes and freewheels slip. In static, modal and frequency studies SparseQR replaces them (except a static analysis with NSC contact)\n• Pardiso MKL (Intel oneMKL) and MUMPS: fast multithreaded direct solvers for large FEA models, available when Chrono is built with Chrono::PardisoMKL / Chrono::MUMPS (not on Apple Silicon for MKL); otherwise SparseLU is used",
        "circuit_method" => "Integration method of the circuit engine, applied to every dynamic element (capacitors, inductors, transformers, machine windings). TR-BDF2 (second order, L-stable; recommended for switching converters and drives, with adaptive steps): no numerical ringing and almost no numerical energy loss. Trapezoidal (second order, no numerical damping): best for smooth or purely linear circuits (RC / RLC, AC filters, oscillators). BDF2 / Gear-2 (second order, L-stable, damps high frequencies): stiff circuits. Backward Euler (first order, strongly damping): only for robustness. After a switching event the trapezoidal and BDF2 methods restart with a TR-BDF2 step, so the restart is second order as well.",
        "circuit_adaptive" => "Fixed step: every step has the circuit time step below (shortened only to land on sampling, switching and output instants). Adaptive: the step follows the local truncation error of the capacitor voltages and inductor currents (error estimate of the method, step rejection and a standard step-size controller) between the smallest and largest step; large steps in smooth intervals, small ones after switching events. The study step is never exceeded.",
        "circuit_events" => "Lands time steps exactly on switching instants: PWM edges and dead-time ends are known in advance, sources with edges (pulse, PWM, step) are breakpoints, and natural commutations (diode current reaching zero, transistor channel current, comparator gates) are found by interpolating the controlling quantity and repeating the step up to the crossing. Switching is then not quantized to the step grid. Without it, switching happens on step boundaries.",
        "circuit_lte" => "Relative and absolute tolerance of the local truncation error per step of the state variables (capacitor voltages, inductor and armature currents): error ≤ abs + rel · |state|. Smaller values give smaller steps and a more accurate waveform.",
        "circuit_limits" => "Smallest and largest step of the adaptive control (0: automatic, 1e-4 and 8 times the circuit step).",
        "circuit_step" => "Circuit time step (the nominal step with adaptive control). 0 (automatic): the Run Setup step, reduced to resolve the switching period (steps per switching period below), source frequencies and the controller sampling time. The smallest step is 1e-8 s.",
        "sw_points" => "Steps per switching period of the automatic circuit time step: switching converters take at least this many circuit steps per carrier period. Averaged converters need no resolution of the carrier.",
        "circuit_init" => "Initial state of the transient circuit study: the initial conditions of capacitors and inductors (zero by default), or the DC operating point of the circuit (capacitors open, inductors shorted, sources at t = 0).",
        "circuit_iters" => "Maximum iterations per step to make the piecewise-linear switch and diode states consistent with the circuit solution, and for the DC operating point.",
        "circuit_tol" => "Relative and absolute convergence tolerances of the switch-state / nonlinear iterations of the circuit engine.",
        "t_amb" => "Ambient temperature of the self-heating models of resistors, inductors, motors and power devices (the lumped thermal resistances cool towards it).",
        "chem_tol" => "Relative and absolute ODE tolerances of the Cantera reactors (ignition delay, reactor time history). 0 selects the application defaults (1e-9 / 1e-15). Tighten for stiff mechanisms near ignition.",
        "ign_rise" => "Temperature rise of the reactor that marks an ignition. The ignition delay is the time of the steepest temperature rise once the rise has been reached. Mixtures that do not reach it within the longest time leave a gap in the curve.",
        "flame_transport" => "Transport model of the 1D flame solver: mixture-averaged (default), multicomponent (most accurate, slower and less robust) or unity Lewis number (all species diffuse like heat: fast, approximate).",
        "flame_refine" => "Adaptive grid refinement of the flame solver: a grid point is added where the change of a solution component between neighbours exceeds ratio × (its range), where its slope exceeds slope × (range) or its curvature exceeds curve × (range). Smaller values give finer grids and more accurate but slower flame solutions.",
        _ => "",
    }
}
/// Manual section with the licenses and acknowledgements.
pub const LICENSES_SECTION: &str = "Licenses and acknowledgements";

/// What applies to this program and to what it is built on (the manual section and `omp-cli licenses`): the notice,
/// the MIT license of OpenMultiPhysics and `THIRD_PARTY_NOTICES.md`, embedded so that every copy of the program
/// carries them.
pub const LICENSES: &str = concat!(
    "OpenMultiPhysics is free software under the MIT License (below). The libraries it uses keep their own licenses. ",
    "A portable package holds all license texts in its folder licenses/, with the list of its libraries in ",
    "licenses/INVENTORY.txt; in the source repository they are in licenses/ too.\n\n",
    "The CFD components run FluidX3D, whose license forbids commercial and military use.\n\n",
    "──── OpenMultiPhysics license ────\n\n",
    include_str!("../../LICENSE"),
    "\n──── Third-party notices ────\n\n",
    include_str!("../../THIRD_PARTY_NOTICES.md"),
);

/// The user manual: (section title, text) pairs.
pub fn manual() -> Vec<(&'static str, &'static str)> {
    vec![
        ("Getting started", "Build a model from components wired together on the model map, then run it. Mechanics run on Project Chrono; circuits, heat networks, gas dynamics, chemistry and acoustics run on their own solvers.\n\nTo build and run a model:\n1. Drag components from the library onto the map, or click one and then click the map.\n2. Drag from one port to another to connect them. Square ports are owners (bodies, shafts, node sets). Round ports are connectors (joints, springs, loads, boundary conditions).\n3. Select a component to edit its attributes. Hover the ⓘ icon next to an attribute for its meaning, and click 📖 Component documentation for the full reference.\n4. Set up the study in Run Setup and click ▶ Run (F5).\n5. Open Results to see plots, FFT spectra, 3D animation, modes and spectra.\n\nTo start from a working model, click 📚 Examples in the title bar (or choose File → Example library…): the library opens in the Examples page of the home view, next to the Start and Recent pages (🏠 in the title bar; Esc returns to the model). Choose a physics, then a problem type from the menu button (the problem types are listed alphabetically with their example counts; ✕ clears the filter)."),
        ("Model map", "Wire ports, move components and arrange the layout on the model map.\n\n• Drag a component box to move it, drag the background to pan, and ⌘/Ctrl + scroll to zoom.\n• Drag anywhere on a connection line to add a bend point. Double-click a bend point to remove it.\n• Drag a port and release it on a side of its own box (or on another of its ports) to move it there. Ports on a side spread evenly. Right-click the component and choose Reset port positions to undo.\n• Drag the bottom-right corner of a box to resize it. Width and height change independently.\n• Right-click a component and choose Set image… to show a PNG or JPEG of your own in the box (the model embeds it). The Map appearance section of the attribute editor does the same.\n• Right-click a component for Duplicate, Disconnect all ports and Delete. Right-click the empty map for Add text note and Fit view.\n• Press ⌘/Ctrl+Z to undo, ⌘/Ctrl+Shift+Z or ⌘/Ctrl+Y to redo.\n• Click 🧊 3D preview to see the assembled model, with joint and boundary-condition markers, in a window of its own."),
        ("Connection rules", "Wiring ports together decides which parts interact.\n\n• Ports wired together form a node. Connectors act on the node's owner.\n• Several owners in one node are welded together: fixed joints, node-to-body attachments, node welds and unit-ratio gears for shafts.\n• Joints wired to node sets act through a rigid spider frame at the set's centroid.\n• An unconnected joint port attaches to ground. An unconnected boundary condition is an error.\n• Ports connect only within a domain: 3D mechanical (blue), 1D shaft (orange), vehicle systems (green), acoustic model (purple), electrical pin (red), control signal (grey), heat (orange-red), gas flow (cyan), CFD flow domain (blue) or refrigerant line (teal). The one exception: a heat port also wires to a painted connection area of a thermal FE part.\n• Components with ports in two domains are the bridges between physics: Shaft–Body Rotation / Translation (shaft ↔ 3D body), Gearbox on Housing and the driveline motors (shaft ↔ 3D), electrical machines (circuit ↔ shaft, heat, controller signal), every electrical device with a heat port (circuit ↔ heat), the engine cylinder, compressor and turbine (gas ↔ shaft / body), the refrigerant compressor and heat exchangers (refrigerant ↔ shaft / heat), CFD bodies and rotors (flow ↔ body / heat / shaft). The reference page of a component (and the assistant's describe_component) names its bridge ports.\n\nThe model check refuses connections that would create errors and explains why."),
        ("Joint locations", "Joints, motors, rotational springs, bushings and screws sit between the parts they connect, unless you set their location yourself.\n\nEach has a Location mode:\n• Auto: at the connected FE node, otherwise at the center of the overlap of the two parts, or at the body origin when the other side is ground\n• Relative to A / Relative to B: an offset in that part's frame\n• Absolute: a global point\n\nYou can give the axis as an absolute direction or in either part's frame. The attribute editor shows the resolved location."),
        ("Finite element parts", "FE Line, FE Shell and FE Solid parts give you every element type of Chrono's finite element module. Open the FE part editor to define a part's geometry and connection areas.\n\n• Geometry: primitives with union / subtract / intersect, imported STL / OBJ surfaces, STEP / IGES / BREP through OpenCASCADE, and Gmsh / Abaqus / TetGen meshes\n• Connection areas: paint with the brush, or pick node lists, boxes, spheres, planes, the nearest node or all nodes (a brush, box or sphere takes the whole faces of the surfaces it covers, so a generous brush on a bore selects just the bore)\n• Meshing: element type and order, size, minimum size and growth rate; the boundary nodes lie on the exact surface (solids) or outline (shells), sharp edges and corners are kept\n• Materials: isotropic and orthotropic elasticity (continuum, Reissner, Kirchhoff and absolute nodal coordinate formulation (ANCF) materials) with Rayleigh α / β damping; Rayleigh beam sections with rotary inertia; lumped Cosserat plasticity for isogeometric analysis (IGA) beams; J2 / Drucker-Prager plasticity for ANCF 3813_9 bricks; thermal and electrostatic continua; multiphysics materials\n• FE-specific connections: node welds, node-to-body links, node-to-face ties between non-matching meshes, slope clamps for ANCF nodes, IGA beam sleeves, pressures, nodal loads, thermal loads and supports\n• Modal reduction (optional)\n\nShell notes:\n• Unstructured meshes of curved outlines pair triangles into quadrilaterals, which keeps Reissner shells free of locking on curved edges.\n• BST shells (Kirchhoff triangles without rotational coordinates): a fixed support with fixed rotations clamps their boundary edges, one without them leaves the edges free to rotate (simply supported). Their triangle meshes are split along parallel diagonals (alternating diagonals have soft bending modes for this element).\n• Large FE models solve fast with the default solver, also with redundant constraints (e.g. two supports fixing the same direction of a node). A model with unsupported motions falls back to sparse QR (small models; the run log names the free motion) or, above 6000 unknowns, stops with an error that names it: add the missing support."),
        ("Peridynamics", "Peridynamic Solid / Liquid components are meshless: they fill a box or sphere with particles that bond to their neighbours within a horizon.\n\n• Bond-based, implicit bond-based and state-based linear elastic solids crack when bonds exceed their critical stretch. The ‘broken bond fraction’ channel tracks the damage.\n• Springy media and liquids are also available.\n• Surface particles collide with bodies, floors and FE parts.\n• Wire a Fixed Support to the region port to clamp the particles inside the region box.\n• The gravity of the Run Setup acts on the particles unless 'Gravity (self weight)' is off.\n• Stability limits resemble those of explicit time integration: stiff matter needs small time steps."),
        ("Contact", "Contact lets rigid bodies and FE parts touch each other. You switch it on per part.\n\n• Rigid bodies take part in contact when Contact is on (the Contact group of the body). Mesh bodies collide with their triangle surface.\n• FE parts get a contact surface in their Contact group: surface mesh (faces of solids and shells, mesh–mesh contact), node cloud (spheres at the nodes) or segments (beams and cables).\n• By default contact uses the smooth penalty model (SMC). Run Setup selects the force model (Hertz, Hooke, Flores, plain Coulomb) and stiff contact (contact Jacobians in the implicit integration; direct solvers only). It can also switch to non-smooth contact (NSC): see Studies and solvers. The restitution of a smooth contact is the restitution obtained (Hooke, Hertz; e below 0.135 gives an overdamped contact that separates slowly), and the Hertz stiffness follows the radii of curvature of the shapes. Non-smooth contact relaxes Coulomb friction (convexified cone): a body that slides into contact, or lands sliding, leaves the surface with v_n = μ·v₀/(1 + 3.5·μ²) (solid sphere) and hops; use smooth contact when the sliding phase must follow Coulomb's law exactly.\n• Light parts need a soft contact Young's modulus (1e5–1e6 Pa) or small time steps.\n• Contact statistics: an Energy Monitor reports the number of contacts, the deepest penetration and the largest and summed normal contact force of the whole model; a body has its own contact count, resultant contact force and torque."),
        ("Boundary conditions", "Objects never carry supports or loads in their attributes. Instead, wire one of these components to the body, beam end, face or connection area it acts on:\n\n• Fixed supports\n• Imposed motions\n• Forces and moments\n• Pressures\n• Temperatures, heat fluxes, convection, radiation and heat sources\n• Potentials\n\nType each time history in, or import it from a CSV / TXT file."),
        ("Studies and solvers", "Run Setup chooses what the model computes and how.\n\n• Study: transient, static, modal or steady state (frequency domain)\n• Time step, integrator and linear solver\n• Contact method: SMC (smooth penalty contact, works with any solver, with stiff contact and force model options) or NSC (non-smooth complementarity contact, needs ChSolverBB / APGD / PSOR, or ADMM with FEA), plus the collision envelope and margin\n\nSolver notes:\n• The multithreaded sparse direct solver is Intel oneMKL Pardiso where available and Apple Accelerate's sparse QR on Apple Silicon.\n• Direct solvers treat clutch, brake and freewheel limits as locked. For slipping power-train elements (rigid systems only), use ChSolverBB / APGD / PSOR.\n• Wheeled vehicles need SparseQR. Tracked vehicles run fastest with SparseLU.\n\nRun Setup shows only the settings of the physics on your model map:\n• Circuits add the circuit engine settings (integration method, fixed or adaptive step, locating of switching instants, time step, steps per switching period, tolerances, ambient temperature)\n• Chemistry components add the Cantera numerics\n• Mechanical parts add the Chrono integrator, solver, gravity and contact settings (contact only with parts that can touch)\n\nTo run variants of a model, open Case Setup. It turns any numeric attribute into a parameter with one value per case. Active cases run in parallel: up to the smaller of the number of cases and the number of cores run at once (with a fixed Threads value, cores / threads), and an automatic OpenMP thread count is shared among the running cases. Models with a CFD domain run their cases one after another because they share one OpenCL device. Set the environment variable OMP_MAX_PARALLEL_CASES=N to change the limit (1 = serial). The wall time of a case includes the contention of the others, and with an automatic thread count a case can differ from a serial run in the last digits."),
        ("Results", "Results open in their own view, with a channel tree on the left and a tab for each kind of result.\n\n• Plots: channels grouped by unit, with cases overlaid and an FFT option; in every spectrum view (Plots FFT, Spectra, Audio) the orders option draws lines at the multiples of a fundamental frequency or rpm (every n-th order, a chosen number) and can show the frequency axis in orders\n• Plot axes: over the axis below or left of a plot, scroll across it to zoom, scroll along it to pan, or drag along it to scale only that axis (zero stays in view)\n• Animation: 3D animation colored by displacement, stress, temperature or a scalar field; CFD domains with their bodies, rotors and probes, slices, isosurfaces or point clouds, streamlines, arrows and tracer particles in the whole fluid volume\n• Modes: mode tables and mode-shape animation\n• Spectra and Fields: acoustic spectra and fields\n• Summary and Log: summary tables and the run log\n• Vehicle: plan view of a vehicle (wheel loads, tire forces, steer angles, suspension travel, drive and brake torque) with a dashboard, path inset and quantities grouped by subsystem and wheel\n• Engine: for transient runs with Engine Cylinder components: the p–V diagram (with a log–log option); pressure, temperature, heat release rate, burned fraction with CA10/50/90 and valve lifts over the crank angle; indicated torque and speed over time; IMEP and peak pressure per cycle; and a table per cylinder (IMEP, work, power, efficiencies, peak pressure, CA10/50/90). Pick the cylinders and the cycle in the tree\n• Flow, Circuit, Motor, Mechanics, Thermal, Curves and Audio: views for models that produce those results. In the Flow view, engine cylinders are drawn to scale with their gas on its own color range, valve openings tint the port channels and the present stroke is labelled; click a cylinder to plot its quantities\n\nSystem diagnostics: an Energy Monitor adds channels for Newton iterations per step (implicit integrators), iterative solver iterations and residual, wall time per step, the real-time factor (wall time / simulated time), the largest joint constraint violation of all links, the deepest contact penetration and the largest and summed normal contact force. The run log summarizes the iteration counts, residual and mean real-time factor, and warns when the joints have drifted apart (largest violation above 1e-3 of the model size at the end of the run). Every joint has a ‘constraint violation’ channel (the norm of its constraint residual) and every body a ‘number of contacts’ channel.\n\nTo keep results, choose File → Save with results…, which stores the model and its results in one .ompr file. File → Open… reads it back."),
        ("Vehicles", "Vehicle components simulate wheeled and tracked vehicles on terrain.\n\n• Wheeled: 19 predefined models, or JSON vehicles\n• Tracked: M113 and Marder\n• Terrains: rigid, mesh, height-map and SCM deformable soil\n• Drivers: open loop, path follower and data file\n\nThe chassis is an ordinary body owner: wire payloads and other parts to it. Predefined models are drawn with Chrono's own visualization meshes.\n\nAerodynamic drag: set the drag coefficient Cd (0 = off), frontal area and air density of a vehicle for the chassis force ½·ρ·Cd·A·v² against the forward speed; the vehicle then has an ‘aerodynamic drag force’ channel. Further channels: chassis roll and pitch rate, tire camber angle and deflection of every wheel, the torque converter of an automatic transmission (slippage = 1 − output / input speed, input and output torque, output speed), the maximum track shoe tension of each track of a tracked vehicle, and, on SCM deformable soil, the soil sinkage under each wheel (channels of the terrain component)."),
        ("Acoustics (WBM)", "The Acoustics (WBM) component computes steady-state sound fields with the wave based method (WBM), swept over frequency. It works from one of these sources:\n\n• The sound radiated by a vibrating rigid body (its simulated velocity is Fourier transformed)\n• An acoustic model built on the map: an Acoustic Fluid Domain with obstacles, walls, point sources, an incident plane wave and microphones, all wired to its boundaries port, with the analysis wired to it as well\n• A WBM application model or file\n\nFrequencies:\n• Transient study: the analysis component sets its own range, and a Fourier window (start time; rectangular or Hann)\n• Frequency-domain study: the analysis runs at exactly the study's sweep frequencies. Static and modal studies use the same sweep.\n• Run an acoustic-only model as a frequency-domain study.\n\nExcitations: in a transient study, the vibrating-surface velocity, source strength or plane-wave amplitude of map-built acoustic components can be the Fourier transform of a time history or of any output channel of the run (for example a body velocity or a load). This gives amplitude and phase per frequency.\n\nResults:\n• Sound pressure level (SPL) at microphones\n• Radiated power\n• 3D pressure fields on cut planes and surfaces at every analysis frequency, in the Fields tab"),
        ("Electrical circuits and drives", "Components named El. … (kinds el_*) build electrical circuits, power electronics and electric drives. A built-in circuit engine (modified nodal analysis) simulates them, and you can couple them to mechanical shafts.\n\nWiring:\n• Wire pins (red) together to form a circuit node. The node connected to an Electrical Ground is 0 V.\n• Signal ports (grey) connect a controller to its converter (‘cmd’) and to the machine it measures (‘meas’ ↔ ‘sense’).\n• Shaft ports (orange) of motors connect to mechanical shafts. The optional ‘housing’ port of a machine takes the reaction of its shaft torque on the body that carries it (attribute ‘Shaft axis in the housing frame’); unwired, the reaction goes to ground.\n\nComponents:\n• Passive: resistor (optionally an NTC thermistor with the constant B), capacitor, inductor, coupled inductors, transformers\n• Energy and transducers: Battery (equivalent circuit with OCV(SOC), series resistance, RC pairs, state of charge and heat), Thermoelectric Module (Peltier cooler or generator between a ‘cold’ and a ‘hot’ heat port), Photovoltaic Module (single-diode model fitted to the datasheet, irradiance as a function of time, cell temperature from the heat port), Thermostat / Thermal Switch (a resistance switched with hysteresis by the temperature of the node on its ‘heat’ port), Voice Coil (loudspeaker driver, shaker, linear actuator: R_e, L_e, Bl, M_ms, R_ms, K_ms; ‘shaft’ port to a translational shaft; with the diaphragm area S_d its ‘volume velocity’ channel is the source of an acoustic model)\n• Sources: independent and controlled sources (DC, sine, pulse, PWM, any time function)\n• Semiconductors: diodes (piecewise linear or Shockley), switch, MOSFET and IGBT with datasheet-style data (R_ds,on / V_ce0 with temperature, body or free-wheeling diode, E_on / E_off / E_rr, Foster thermal impedance, conduction curves)\n• Converters: half bridge, H-bridge and three-phase inverter (averaged or switching model; carrier pulse width modulation (PWM) with sinusoidal (SPWM), space-vector (SVPWM) or discontinuous (DPWM) modulation; dead time)\n• Machines and drives: DC motor, permanent-magnet synchronous motor (PMSM), induction motor, and field-oriented control (FOC), V/Hz and DC drive controllers\n• Measurement: voltmeters, ammeters and impedance probes\n\nStudies:\n• Transient: trapezoidal (or backward Euler) integration. Switches and diodes are piecewise linear and resolved iteratively. The circuit takes sub-steps of the Run Setup step to resolve switching and source frequencies. Losses, junction temperatures and meter averages are result channels and metrics.\n• Static: DC operating point (capacitors open, inductors shorted).\n• Steady State: AC small-signal sweep around the DC operating point, from the AC magnitude and phase of the sources. Results are amplitude, phase and dB spectra of voltages and currents; impedance probes give |Z| and phase.\n\nElectro-mechanical coupling: when you wire a motor's shaft port to a shaft, the circuit advances inside every Run Setup step. The mean motor torque is applied to the shaft and the shaft speed is read back, with one step of lag. Without a connection the motor uses its built-in rotor mechanics. A model without mechanical parts is a pure circuit simulation.\n\nSelf-heating: resistors, inductors and motors have an optional lumped thermal model (heat capacity, thermal resistance to the ambient temperature of the Run Setup, resistance temperature coefficient). The dissipated electrical power heats the component, which cools through the thermal resistance, and the resistance follows the temperature. Power devices have Foster networks for the junction temperature. Channels give temperatures and losses; the metrics list the average dissipation and the peak temperature.\n\nExamples:\n• RC / RLC step response\n• Heater, motor and inductor self-heating\n• RLC AC sweep\n• Buck and boost converters with losses\n• Three-phase inverter with R-L load\n• Bridge rectifier\n• Induction motor V/Hz start-up\n• PMSM with FOC driving a flywheel\n• DC motor lifting an arm"),
        ("Heat transfer (lumped thermal network)", "Components named Heat … (kinds th_*) model heat paths without finite elements. Their heat ports (orange) carry heat.\n\nThermal nodes:\n• Heat ports wired together form a thermal node (temperatures in kelvin).\n• A Thermal Mass gives the node a heat capacity (C, or mass × specific heat).\n• A Fixed Temperature holds the node at T(t), for example ambient or a cold plate.\n• A Heat Flow Source feeds P(t) into the node.\n• Nodes without a mass are in steady heat balance.\n\nHeat paths:\n• Conduction: thermal resistance R, conductance G, or k·A/L\n• Heat Pipe / Vapor Chamber: high conductance inside its operating range, limited to a capillary heat flow\n• Coolant Pump / Fan (shaft): a coolant stream whose flow follows the speed of a Chrono shaft (affinity laws) and that loads the shaft\n• Convection: h·A to the node on ‘fluid’, or to a fluid temperature T_f(t) with ‘fluid’ open\n• Radiation: ε·F·σ·A·(T⁴ − T_env⁴) to the node on ‘env’, or to T_env(t)\n\nCircuit components: resistors, inductors, diodes, MOSFETs, IGBTs, motors, batteries, thermoelectric modules and voice coils have a heat port; a Thermostat senses the node on its heat port. Gas volumes, pipes and engine cylinders have heat ports too (the wall takes the node's temperature and its heat flows into it). When you wire it, their losses flow into that node and their temperature (the case temperature for power devices) comes from it. With the self-heating model on, their heat capacity joins the node.\n\nFE coupling: wire a heat port to a painted surface (connection area) of a multiphysics thermal or thermo-elastic FE Solid Part. The surface becomes a node whose temperature is the area-weighted mean of its faces.\n• Conduction, convection and radiation to it act as heat loads on the faces, using the temperature of the other end (convection with h = G/A)\n• Heat sources and circuit losses act as a heat flux P/A\n• A Fixed Temperature fixes the surface nodes\n• A Conduction between two painted surfaces couples two FE parts\n\nTime stepping:\n• One data exchange per Run Setup step (staggered): FE loads use the network temperatures from the start of the step. The network then takes a backward Euler step with the new FE surface temperatures and the losses of the step. Newton iterations linearize radiation.\n• Static study: steady state of a network without FE coupling.\n\nResults:\n• Channels: temperatures of masses and sources, heat flows and end temperatures of the paths, heat absorbed by fixed temperatures\n• Metrics: peak temperatures and average heat flows\n\nControl: a Thermostat / Thermal Switch (circuit library) opens or closes a heater with a hysteresis band from the node temperature on its heat port. The PID Controller (see Control blocks) measures any channel, such as a node temperature, and drives a Heat Flow Source, a pump speed, a Fixed Temperature or an electrical source."),
        ("Gas dynamics, combustion and engines (Cantera)", "Components named Gas … (kinds gas_*) form a network of gas volumes, pipes and flow elements that runs in the Transient study, co-simulated with Chrono, and is analysed as a plane-wave acoustic network in the Steady State (frequency-domain) study. Gas ports (cyan) carry pressure, temperature, velocity and the species composition of the mechanism chosen in the Gas Setup.\n\nBuilding blocks:\n• Gas Setup: the Cantera mechanism (gri30, h2o2, air, any YAML file), ambient state, CFL number and chemistry settings. One per model.\n• Volume / Plenum, Combustor and Ambient / Open End: the nodes of the network. Two volumes cannot be wired together directly; join them with a pipe, orifice or valve. Ambient is the reservoir at the open ends (and their acoustic radiation impedance).\n• Pipe / Duct and the muffler, Helmholtz and quarter-wave builders: quasi-1D finite volumes for the compressible Euler equations (HLLC, MUSCL) with friction, bend losses and wall heat transfer. Unconnected pipe ends are closed (the model check warns about open ends). Volumes, pipes and engine cylinders have a ‘heat’ port: wired to a node of the thermal network, the wall takes that node's temperature and its heat flows into it.\n• Orifice, Valve (time function or cam over the crank angle), Nozzle (thrust on a Chrono body), Turbo Compressor and Turbine (shaft power on a Chrono shaft), Injector, Acoustic Source, Microphone.\n• Engine Cylinder: slider-crank volume with valves, Wiebe or kinetic combustion, injection and wall heat transfer; its crank port goes to a Chrono shaft and its piston port to a piston body. Throttle, Fuel Injector, Spark Plug and ECU are wired on their signal ports. The cylinder's ‘block’ port and the optional ‘housing’ port of the Turbo Compressor and Turbine take the reaction of the shaft torque on the body that carries them (attribute ‘housing axis’); unwired, it goes to ground. Cylinder channels include the indicated efficiency (per fuel supplied and per energy released) and the wall heat loss.\n\nChemistry per component: frozen, equilibrium, detailed Cantera kinetics or a global one-step rate. A Static or Modal study ignores gas components (the model check warns). Results: pressure, temperature, mass flow, species, engine torque, IMEP and microphone SPL channels, and the Flow tab.\n\nDetailed kinetics need a build with Cantera (the model check warns, and the global one-step model is used instead)."),
        ("Chemistry (Cantera)", "Components named Chem … (kinds chem_*) are stand-alone chemistry, mixture and transport studies in the spirit of Cantera's examples. Each carries its own mixture (mechanism, fuel–air at an equivalence ratio, air, burned products or explicit fractions; temperature, pressure) and runs on its own: a model of chem_* components needs no Chrono system and ignores the study type, and it cannot be combined with other physics in one model.\n\n• Equilibrium Sweep: HP (adiabatic flame temperature), TP (composition at a state) and UV (constant-volume explosion) equilibria versus equivalence ratio, temperature or pressure.\n• Mixture Properties and Transport Properties versus temperature, frozen or at equilibrium.\n• Ignition Delay: constant-volume or constant-pressure auto-ignition delay versus temperature (Arrhenius plot) with the apparent activation energy.\n• Laminar Flame Speed: a free premixed 1D flame versus equivalence ratio, temperature or pressure.\n• Reactor Time History: an adiabatic constant-pressure or constant-volume reactor; the ignition time is a metric.\n\nSweeps give x–y curves (Curves tab); the reactor gives time histories (Plots tab). The numerics (tolerances, ignition rise, flame grid) are in Run Setup."),
        ("Control blocks (PID)", "The PID Controller (kind ctl_pid) crosses physics domains and has no ports. It names a measured channel ('Component | channel', as listed in the Plots tab, for example 'Cabin | temperature'), a setpoint (a function of time) and a driven input ('Component | attribute'), and computes u = bias + K_p·e + K_i·∫e·dt − K_d·dy/dt once per Run Setup step (or per sampling time), with output limits and anti-windup (zero-order hold over the step; the integral adds K_i·e·h over the actual sample interval h, the derivative is a backward difference of the measurement with an optional filter time constant, so K_i and K_d do not depend on the step). Direct action: e = setpoint − measurement (a heater); reverse action: measurement − setpoint (a cooler or pump).\n\nThe driven input is one of:\n• Heat Flow Source | P (heat flow, W)\n• Coolant Flow | speed (pump speed fraction)\n• Fixed Temperature | T (K)\n• Voltage Source | dc (V)\n• Current Source | dc (A)\n• Convection | h (film coefficient, W/(m²·K), between lumped nodes: fan speed control)\n• Refrigerant Compressor | rpm (compressor speed, drive ‘Speed over time’)\n• Expansion Valve | opening (fraction of the design flow area, 0–5; dynamic loop, thermostatic or high-pressure valve: superheat control)\n• Orifice / Throttle | open (0–1), Valve | f (0–1, Time function), Throttle Body | pos (%, Position over time)\n• FOC Controller | ref (rpm or N·m), DC Drive Controller | ref (rpm), V/Hz Controller | f_ref (Hz)\n• Rotary Motor | fn (rad/s in Speed control, N·m in Torque control), Linear Actuator | fn (m/s in Speed control, N in Force control), Speed Motor | speed (rad/s), Torque Source | torque and Applied Torque | torque (N·m)\nThe output limits u_min / u_max clamp every target and the integral stops at a limit (anti-windup). Anything else, Angle / Position control of a motor included, is a model error that lists these.\n\nBelow the output minimum: 'Hold minimum' (the default) keeps the output at u_min. 'Switch off' models a machine that cannot run slower than its minimum speed (an inverter compressor, a pump or fan drive): when the unclamped demand falls below u_min minus the switch-off margin (and the machine has run for the minimum on time) the output becomes the off value (0), and when the demand has recovered to u_min plus the restart margin (and the minimum off time has passed) the machine restarts, with a restart margin of 0 exactly at u_min. The margins make the hysteresis (together divided by K_p in units of the error); the model check warns when margins and minimum times are all 0, because the output may then switch at every sample. The integral is not reset at the restart and cannot wind down while the demand is below the switch-off level (it keeps integrating when the error calls for more output); inside the hysteresis band it integrates in both directions, so over a cycle the error integrates to zero and the controlled quantity oscillates around the setpoint. A compressor commanded to 0 rpm stops exactly like a thermostat-driven one.\n\nThe block's channels are the setpoint, measurement, error, output, integral term and enabled (1 running, 0 switched off). A measured value or setpoint that is not finite holds the output and is reported once in the run log."),
        ("Refrigeration and heat pumps", "Components named Refrigerant … and the heat exchangers, valves and vessels of the refrigeration library (kinds ref_*) build vapor-compression cycles with real refrigerants and phase change: R-134a, R-744 (CO2, also transcritical), R-718 (water), R-50 (methane) and the cryogens R-728 (nitrogen), R-732 (oxygen) and R-702 (hydrogen). Their properties come from Cantera's pure-fluid equations of state (liquidvapor.yaml), tabulated once per fluid. Refrigerant ports (teal) carry the flow.\n\nA loop:\n• A Refrigerant Compressor owns the loop and sets its refrigerant. Wire its 'out' through the high-side elements (Condenser / Gas Cooler, Liquid Receiver, the hot side of an Internal Heat Exchanger) to exactly one Expansion Valve, then through the low-side elements (Evaporators, Suction Accumulator, the cold side of the Internal Heat Exchanger) back to its 'in'. Every 'out' goes to one 'in': loops do not branch.\n• Compressor: ṁ = η_v·ρ_suction·V_d·n (constant or clearance volumetric efficiency), power ṁ·(h_2s − h_1)/η_is, part of it lost by the shell. Drive: speed over time, a thermostat on a heat node ('sensor' port: cut-in / cut-out), or a Chrono shaft ('shaft' port: motor, engine belt), which it loads with its torque.\n• Condenser / Gas Cooler and Evaporator: marched in segments along the refrigerant path with ε-NTU per segment, so the desuperheating, two-phase and subcooled / superheated zones follow from the conductance UA (two-phase) and its single-phase factor. The secondary side is an air or water stream (cross, counter or parallel flow, with a fan / pump speed) entering at the temperature of the thermal node wired to 'heat', or a wall at that temperature (cold plate, cascade exchanger). With the port open, a temperature function is used.\n• Expansion Valve: thermostatic (superheat at the evaporator outlet), fixed orifice / capillary tube (C_d·A), or high-pressure control (transcritical CO2).\n\nClosures of the steady cycle: the low pressure follows from the valve (superheat or orifice flow) or a suction accumulator (saturated vapor); the high pressure from a liquid receiver (saturated liquid), a high-pressure control valve, or the compressor's setting: condenser outlet subcooling, or the refrigerant charge in the heat exchanger volumes (Zivi void fraction).\n\nTransient study, dynamic model (the default; compressor attribute 'Transient model'):\n• Every heat exchanger cell and every vessel stores refrigerant mass and energy (the balances of Cantera's Reactor for a pure fluid, with Cantera's properties; two-phase exchanger cells use the Zivi void fraction; receivers pass on liquid and accumulators vapor while they hold some). The wall heat capacity of each component follows the refrigerant temperature.\n• Pressure drops: each exchanger and vessel has a rated drop Δp at a rated mass flow and density, scaling with ṁ²/ρ at the local density. A rated flow or density of 0 takes the value of the design cycle. Cantera has no viscosity data for these refrigerants, so friction is not computed from tube geometry.\n• Expansion devices: a fixed orifice or capillary stays open (flow either way); thermostatic and high-pressure valves have a PI controller (the thermostatic one with a sensor lag) and close to their bleed area when the compressor stops. A stopped compressor is tight unless a leak area is set.\n• So the pressures equalize over time after a stop, the refrigerant migrates to the cold parts, and a start pulls the pressures apart again; heat is still exchanged while the compressor stands. The total charge is conserved.\n• Sizing: the steady cycle at the inputs of t = 0 and the design speed (thermostat 'on' speed, static shaft speed, or the speed function) gives the charge (unless set directly), the valve flow area and the rated flows and densities. Initial state: at rest (default) or running.\n• Time integration: implicit with adaptive internal steps no longer than 'Largest internal time step'.\n\nQuasi-steady model (also always the Static study): at every Run Setup step the cycle is solved by a Newton method (both pressures, the suction enthalpy and the internal heat exchanger duties) at the current secondary temperatures and compressor speed, warm-started from the last step. Pressure drops are neglected, the pressures equalize at once when a compressor stops, and the dynamics come from the thermal masses and shafts only. In the Static study the loops and the thermal network are iterated to a common steady state.\n\nIn both models the heat flows go to the thermal network with their conductance (implicit coupling) and the torque to the shaft.\n\nCascades: two loops share a Thermal Mass, the cascade heat exchanger, through 'Wall' secondary sides of the low-stage condenser and the high-stage evaporator.\n\nResults: channels of every element (pressures, saturation temperatures, superheat, subcooling, quality, heat flows, mass flow, power, torque, COP; the dynamic model adds the total charge, inlet and outlet pressures and pressure drops, the valve opening, and the liquid level and mass of vessels), run metrics (mean COP, energies, duty cycle; or the operating point of a Static study), and in the Curves tab the p–h and T–s diagrams of the last running state of every loop with the saturation dome. The refrigerant properties need a build with Cantera.\n\nGravity: components of different 'Elevation' have the static head of the refrigerant between them (liquid columns, risers, thermosiphons) in the dynamic Transient model; switch it off with 'Gravity (static head)' on the compressor."),
        ("CFD (lattice Boltzmann, FluidX3D)", "Components named CFD … (kinds cfd_*) simulate fluid flow with the lattice Boltzmann method of FluidX3D, on a GPU or any OpenCL device. A CFD Fluid Domain is a box of fluid (2D in the x–y plane, or 3D); the bodies, rotors and probes in it are wired to its objects port (blue).\n\nComponents:\n• CFD Fluid Domain: size, resolution (cells along the longest side), fluid (air, water, custom), free stream U∞(t) and its direction, far-field / periodic / no-slip faces, optional heat transfer with buoyancy, and the output plane of the field frames. Wire a body to 'follow' and the box moves with it, so the far field sees its flight speed.\n• CFD Immersed Body: the shape of the wired rigid body (or a box, sphere, cylinder, NACA wing, STL file, polygon) as a moving boundary. The fluid force and torque act on that body; its heat port exchanges heat with the thermal network (forced-convection correlation with the local flow speed, or the resolved temperature field).\n• CFD Rotor / Propeller: blades of constant pitch spun by the shaft wired to it (motor, power train). The aerodynamic torque loads the shaft, the thrust acts on the mount body. Channels: thrust, torque, power, C_T, C_P, J, efficiency, figure of merit and the tonal rotor noise (Gutin).\n• CFD Flow Probe: velocity, pressure, its fluctuation and temperature at a point.\n\nCoupling: one exchange per Run Setup step. Body poses and shaft speeds go to the lattice, the lattice runs over the step (several LBM steps), and the mean forces, torques and heat flows of the step go back to Chrono and the thermal network. Sound pressure channels (rotor tones, probe fluctuations) can be played in the Audio tab and used as sources of an acoustic model ('Study output channel').\n\nGravity: the gravity of the Run Setup acts on the fluid (domain attribute 'Gravity', on by default): immersed bodies and FE parts get the buoyancy of the displaced fluid (channels 'buoyancy x, y, z'), correlation heat transfer includes natural convection, and with heat transfer on the warm fluid rises. Pressures are relative to the hydrostatic pressure. Switch 'Gravity' off on a single body for walls, ducts and other solids the fluid does not surround. A 2D flow has no thermal buoyancy across its plane (use a gravity in x–y).\n\nNumerics: the cell size is the box's longest side over the cell count. The LBM time step follows from the reference speed (largest flow or blade-tip speed) and the lattice velocity (≤ 0.15). 3D uses FP16 storage and the Smagorinsky–Lilly LES model, 2D uses FP32. A 2D lattice is one cell deep: its loads are per unit depth times the z size of the box. CFD runs in the Transient study only.\n\nRequirements: the FluidX3D helper programs (lib/fluidx3d in the packages; scripts/build_fluidx3d.sh for a source build) and an OpenCL device (GPU driver, or a CPU runtime such as PoCL). 'omp-cli cfd-devices' lists the devices. FluidX3D is free for non-commercial use only (LICENSE-fluidx3d.md).\n\nResults: the CFD tab shows the flow field of each domain (speed, velocity components, pressure, vorticity, temperature) with the solids, velocity arrows, probes and the loads over time. The Animation tab draws every domain in 3D with the rest of the model (tree: CFD domains): the box outline, its bodies, rotors (an actuator disk as its hub, rim and blade lines) and probes at their poses; any number of slices (the output plane at full resolution, or x, y, z planes anywhere across the box), each with its own quantity, smooth-shaded at a chosen resolution with a read-out under the pointer; an isosurface (colored by another quantity) or a point cloud of a quantity in the whole volume; and streamlines, velocity arrows and tracer particles throughout the volume (seeded at the upstream face or in the whole box). The volume comes from the domain's 'Volume output': the box box-filtered to about that many blocks at every result frame (3D; a 2D lattice is its own volume)."),
        ("Files", "Models save as JSON (.omp.json). Models with simulation results save as compressed .ompr files (File → Save with results…). The first save of a model asks whether to save it with or without results. The application asks before discarding unsaved changes."),
        ("AI assistant and MCP", "The assistant is a chat that builds and runs models for you with the same tools as the MCP server. Click 🤖 Assistant in the title bar to open it. The window has three tabs: Chat, Settings and Info.\n\nChoose how the assistant reaches a language model with the mode dropdown on the Chat tab (or the Language model buttons on the Settings tab):\n• Claude account (ACP), the default: a signed-in coding agent (Claude Code, Codex, Gemini CLI or a custom command) runs on your own account through the Agent Client Protocol (ACP), without an API key\n• API key: the app calls Anthropic (Claude) or any OpenAI-compatible service (OpenAI, a local Ollama or LM Studio server, OpenRouter) with your key; local servers need none\n\nThe Info tab explains the setup steps for each way (Node.js, sign-in, API keys).\n\nTo show the assistant a picture or a file, paste a screenshot (Ctrl/Cmd+V), drop files on the chat window or click Attach. A message takes up to 5 attachments of up to 10 MB each (20 MB in total); images are scaled to 1568 px. PDFs go to Claude as documents and text files are sent inline. A model file (.json or .ompr) is saved and opened with open_model. Agents of the ACP mode get inline or embedded content when they support it, otherwise a link to a saved copy that they may read.\n\nThe assistant follows the model-map layout rules (components sized by importance, flow from left to right, few crossings and overlaps) and arrange_layout reports the overlaps and crossings that remain.\n\nThe assistant's changes are ordinary model edits: watch them on the map and undo them with ⌘/Ctrl+Z. Tool steps appear collapsed in the conversation. Click ■ Stop to cancel the model and a running study.\n\nThe omp-mcp program is a Model Context Protocol (MCP) server (stdio) for Claude Desktop, Claude Code, Cursor and other MCP clients.\n• While the app is running and Let MCP clients connect (Settings tab) is on, clients edit the open model live. Connections stay on your computer and are token protected.\n• Otherwise clients work on an in-memory model.\n• The Info tab has copy-and-paste configuration for each client.\n\nThe app stores API keys in your user config folder, never in model files."),
        (LICENSES_SECTION, LICENSES),
    ]
}
