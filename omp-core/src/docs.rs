//! In-app documentation: help text for every attribute (from the Chrono API documentation
//! and source comments), a reference page per component, and the user manual.

use crate::library::{self, CompDef, ParamKind};

/// Help text of attribute `key` of component `kind` (the library's own help first, then
/// component-specific notes, then the generic meaning of the key).
pub fn param_help(kind: &str, key: &str) -> String {
    let own = library::def(kind).and_then(|d| d.params.iter().find(|p| p.key == key)).map(|p| p.help).unwrap_or("");
    let extra = specific(kind, key)
        .or_else(|| if generic_applies(kind) { generic(key) } else { domain_neutral(key) })
        .unwrap_or("");
    match (own.is_empty(), extra.is_empty()) {
        (false, false) if !own.contains(extra) => format!("{own}\n\n{extra}"),
        (false, _) => own.to_string(),
        (true, false) => extra.to_string(),
        (true, true) => String::new(),
    }
}

/// Whether the generic mechanical key texts of [`generic`] may describe an attribute of `kind`.
///
/// Delegates to [`CompDef::is_mechanical_help_domain`] so non-mechanical domains (and unknown
/// kinds) take only their own inline `.help(...)`, component-specific notes in [`specific`],
/// and [`domain_neutral`].
fn generic_applies(kind: &str) -> bool {
    library::def(kind).is_some_and(CompDef::is_mechanical_help_domain)
}

/// Keys whose meaning is the same in every domain, for the kinds that [`generic_applies`] excludes.
fn domain_neutral(key: &str) -> Option<&'static str> {
    Some(match key {
        "rho" | "density" => "Mass density (kg/m³).",
        "T0" => "Initial temperature.",
        "Tinf" => "Ambient fluid temperature T∞ of the convection.",
        "Tenv" => "Temperature of the surroundings for radiation: q = ε·σ·(T⁴ − T_env⁴).",
        "emissivity" => "Surface emissivity ε in [0, 1].",
        _ => return None,
    })
}

fn specific(kind: &str, key: &str) -> Option<&'static str> {
    Some(match (kind, key) {
        ("gear_3d" | "rack_pinion", "alpha") => {
            "Normal pressure angle α_n [deg] of the involute tooth profile (20° is standard). Tilts the contact line of action."
        }
        ("gear_3d", "beta") => {
            "Helix or spiral angle β [deg] at the reference cylinder (0 = spur / straight). Helical gears generate axial thrust; herringbone (double-helical) gears cancel net axial thrust while keeping helical contact overlap."
        }
        ("body", "swept_radius") => {
            "Outward sphere-swept collision thickness [m] for triangle-mesh rigid bodies (0 = automatic: 2 mm for general meshes, fine module-scaled precision for parametric Gear assets; negative = exact zero offset)."
        }
        ("torsion_spring", "k") => "Torsional stiffness: torque = −k·(φ1 − φ2 − phase) − c·(ω1 − ω2).",
        ("torsion_spring", "c") => "Torsional damping (N·m·s/rad).",
        ("elastic_gear", "k") => {
            "Mesh stiffness: contact force F = k·δ + c·δ̇ along the line of action, with δ the tooth deflection."
        }
        ("elastic_gear", "c") => "Mesh damping.",
        ("tsda", "k") => {
            "Linear spring stiffness: F = −k·(l − l0) − c·l̇ + f_act (positive F pulls the points together)."
        }
        ("tsda", "c") => "Linear damping coefficient.",
        ("rsda", "k") => "Torsional stiffness: T = −k·(θ − θ0) − c·θ̇ + T_act about the joint axis.",
        ("rsda", "c") => "Torsional damping coefficient.",
        ("bushing", "type") => {
            "Spherical (translational stiffness only, free rotation) or generic 6-DOF bushing (translational and rotational stiffness and damping)."
        }
        ("force", "type") => "Force: a force on bodies (or nodal loads on FE node sets). Moment: a torque on bodies.",
        ("gearbox", "type") => "Straight or angled gearbox: the reaction torque is applied to the housing body.",
        ("motor_rot" | "motor_lin" | "freewheel", "mode") => {
            "Control law of the motor: speed, position/angle or torque/force set-point."
        }
        ("motor_speed", "speed") => "Imposed angular speed (rad/s); the motor torque needed is an output.",
        ("conveyor", "speed") => "Belt speed (m/s) along the conveyor's local X axis.",
        ("body", "pos") => "Position (m) of the body's reference frame origin in absolute coordinates.",
        ("body", "inertia") => {
            "Principal moments of inertia Ixx, Iyy, Izz (kg·m²) about the center of mass, along the body axes."
        }
        ("heightfield", "swept_radius") => {
            "Outward sphere-swept thickness (m) of the connected triangle mesh collision layer (0 = exact zero-offset surface)."
        }
        ("heightfield", "csv_file") => {
            "Row-major CSV elevation grid (ny rows of nx elevations in meters over [-lx/2, +lx/2] × [-ly/2, +ly/2])."
        }
        ("rack_pinion", "radius") => "Pitch radius of the pinion: one pinion turn moves the rack 2π·r.",
        ("convection_bc", "h") => "Heat transfer coefficient h: heat flux q = h·(T − T∞) through the face.",
        ("torque_source" | "applied_torque" | "rsda", "torque") => {
            "Torque applied to the shaft or between the parts, as a function of time."
        }
        ("force", "fn") => "Time history scaling the force vector: F(t) = fn(t) · direction.",
        ("motor_rot" | "motor_lin", "fn") => {
            "Set-point of the motor versus time (speed, angle/position or torque/force depending on the control)."
        }
        ("engine", "throttle") => "Throttle in [0, 1] versus time; scales the engine torque curve.",
        ("pressure", "p") => "Pressure on the faces (Pa); positive pushes against the face normal.",
        ("pressure", "source_channel") => {
            "Optional result channel ('Component | channel', e.g. 'Enclosure | pressure' [Pa]) driving the live pressure load Δp(t) = p_channel(t) − p_ref in Transient studies."
        }
        ("pressure", "p_ref") => {
            "Reference pressure p_ref [Pa] subtracted from 'source_channel' to form the net gauge pressure Δp = p_channel − p_ref."
        }
        ("heat_flux_bc", "q") => "Heat flux into the face (W/m²).",
        ("heat_source", "q") => "Volumetric heat generation (W/m³).",
        ("space_charge", "rho") => {
            "Injected volume charge density ρ(t) (C/m³) in the region. In an insulator it stays where it is injected; in a conducting region it relaxes with the time ε/σ, so the effective density lags the injected one."
        }
        ("surface_charge", "sigma_s") => {
            "Injected surface charge density σ_s(t) (C/m²) on the faces of the connection area; it relaxes with the time ε/σ of the elements next to it when they conduct."
        }
        ("dielectric_region", "eps") => {
            "Permittivity ε (F/m) of the elements of the region (ε_r·ε0), replacing the part's default."
        }
        ("dielectric_region", "sigma") => {
            "Conductivity σ (S/m) of the elements of the region, replacing the part's default. Regions with different ε/σ have interface (Maxwell-Wagner) charge."
        }
        ("voltage_bc", "V") => {
            "Potential V(t) (V) imposed on the electrode surface. Ignored when the 'pin' interface is wired to a circuit: the electrode then takes the voltage of that circuit node."
        }
        ("fe_solid", "electro_force") => {
            "When enabled on an electrostatics part, computes Maxwell surface traction ½εE² on electrode boundaries, applies loads to structures wired to electrode 'mech' interfaces, morphs the dielectric mesh via ALE Laplace smoothing, and emits live capacitance and electrostatic force channels."
        }
        ("elastic_gear" | "gear_3d", "ra") => "Primitive (pitch) radius of gear A; the ratio is rb/ra.",
        ("elastic_gear" | "gear_3d", "rb") => "Primitive (pitch) radius of gear B.",
        ("pulley", "ra") => "Radius of pulley A.",
        ("pulley", "rb") => "Radius of pulley B.",
        ("gear", "ratio") => "Transmission ratio τ: ω_out = τ·ω_in.",
        ("gearbox", "ratio") => "Transmission ratio τ of the gearbox: ω_out = τ·ω_in (relative to the housing).",
        ("clutch", "tmax") => {
            "Maximum torque the clutch transmits when fully engaged; above it the clutch slips (select an iterative variational inequality (VI) solver in Run Setup)."
        }
        ("brake", "tmax") => "Maximum braking torque, modulated by the brake command.",
        ("clutch", "modulation") => "Engagement in [0, 1] versus time.",
        ("brake", "modulation") => "Brake command in [0, 1] versus time.",
        ("fixed_support", "normal_roller") => {
            "When enabled on FE nodes or faces, replaces Fix X/Y/Z with a single 1-DOF oblique planar roller constraint n_hat · u = 0 along 'normal', leaving in-plane displacement free."
        }
        ("fixed_support", "normal") => {
            "Normal vector [nx, ny, nz] of the oblique symmetry / roller plane (normalized automatically)."
        }
        ("prescribed_motion", "cx" | "cy" | "cz") => {
            "Enable prescribed displacement along this global axis (uncheck on FE solid faces to leave transverse directions free for Poisson / incompressible contraction)."
        }
        ("prescribed_motion", "x" | "y" | "z") => "Imposed displacement of the body along the global axis versus time.",
        ("prescribed_motion", "angle") => "Imposed rotation angle about the given axis versus time.",
        ("motor_angle", "angle") => "Imposed shaft angle versus time.",
        ("shaft_body" | "shaft_body_trans", "axis") => {
            "Direction in the body frame along which the shaft drives the body."
        }
        ("gearbox", "dir") => "Shaft direction in the housing frame.",
        ("force", "point") => "Application point on the body (body frame if 'local', else absolute).",
        ("point_probe", "point") => "Point in the body frame whose position, velocity and acceleration are recorded.",
        ("peri_solid", "material") => {
            "Peridynamic constitutive model: bond-based (Poisson ratio fixed at 1/4), its implicit variant, the state-based linear elastic model (any Poisson ratio), springs or breakable springs, or a liquid."
        }
        ("peri_solid", "spacing") => {
            "Lattice step of the peridynamic particles. Finer spacing means more particles: more accurate and slower."
        }
        ("peri_solid", "damping") => "Bulk damping of the bonds as Rayleigh β.",
        ("hydro_added_mass", "m") => "Added mass coefficients along x, y, z (diagonal of the 6×6 added-mass block).",
        ("hydro_added_mass", "j") => "Added inertia coefficients about x, y, z.",
        ("hydro_added_mass", "frame") => {
            "Axes of the added-mass coefficients: inertial (e.g. from a BEM code) or body-fixed."
        }
        ("lin_actuator", "offset") => {
            "Base distance d0 of d(t) = d0 + f(t) between the two points; a negative value takes the initial distance."
        }
        ("particle_cloud", "n") => "Number of particles in the cloud.",
        ("particle_cloud", "cfd_buoyancy") => {
            "Applies Archimedes fluid buoyancy F_b = −ρ_f·V_p·g to each particle inside the wired CFD Fluid Domain."
        }
        ("particle_cloud", "cfd_two_way") => {
            "Deposits the equal-and-opposite particle drag reaction (−F_d) back onto the CFD lattice via volume forces (two-way CFD–DEM momentum coupling)."
        }
        ("tsda" | "rsda", "c_temp_tc") => {
            "Exponential damping temperature coefficient α_c [1/K] in c(T) = c₀·exp(α_c·(T − T_ref)); 0 disables temperature dependence."
        }
        ("gear" | "gearbox" | "planetary", "eta") => {
            "Meshing efficiency η in (0, 1] (1.0 = ideal lossless gear). When η < 1, mesh loss P_loss = (1 − η)·|P_mesh| adds drag torque and feeds heat into the optional 'heat' interface."
        }
        ("clutch" | "brake" | "joint_brake", "fade_tc") => {
            "Linear thermal fade coefficient α_fade [1/K] in μ(T)/μ₀ = clamp(1 + α_fade·(T − T_ref), fade_min, 2); 0 disables thermal fade."
        }
        ("planetary", "t0") => {
            "Ordinary (Willis) ratio t0 = −z_ring / z_sun of the planetary gear set: ω_ring − ω_carrier = t0·(ω_sun − ω_carrier)."
        }
        _ => return crate::domain_registry::specific_help(kind, key),
    })
}

fn generic(key: &str) -> Option<&'static str> {
    Some(match key {
        "E" => "Young's modulus of the material (Pa). Steel ≈ 2.1e11, aluminium ≈ 7e10, rubber ≈ 1e6–1e7.",
        "Ex" | "Ey" => {
            "Young's modulus along the orthotropic material direction (fiber direction set by the fiber angle)."
        }
        "Gxy" | "Gxz" | "Gyz" => "Shear modulus of the orthotropic material in the given plane.",
        "nu" | "nuxy" => {
            "Poisson ratio ν in [0, 0.5). Steel ≈ 0.3; near 0.5 the material is nearly incompressible (locking for linear tetrahedra)."
        }
        "rho" => "Mass density (kg/m³).",
        "density" => "Mass density (kg/m³) used with the shape's volume to compute mass and inertia.",
        "mass" => "Body mass (kg).",
        "mass_mode" => {
            "From density: mass and inertia of the bound Geometry Asset (the 'Mass' attribute is not used). Given mass (scaled inertia): the asset's inertia scaled to the given mass. Given mass and inertia: mass and inertia tensor given directly, about the centroid of the asset in axes parallel to the reference frame. Given mass, COM and inertia: as before, with the center of mass placed where given (CAD export values). Point mass: concentrated mass with zero rotational inertia when no Geometry Asset is bound."
        }
        "com" => {
            "Center of mass in the body's reference frame. The inertia tensor is given in axes parallel to the reference frame at this point."
        }
        "fixed" => {
            "Immovable body: it keeps its position and orientation whatever touches it. Use it for terrain, ramps and obstacles."
        }
        "t_skip" => "Initial transient to ignore: the monitored quantity is reported as zero before this time.",
        "inertia_xy" => "Products of inertia Ixy, Ixz, Iyz.",
        "rot" => "Orientation as Euler angles X-Y-Z (degrees), applied in that order about the fixed axes.",
        "vel" => "Initial linear velocity of the center of mass.",
        "angvel" => "Initial angular velocity in absolute coordinates.",
        "shape" => "Built-in nozzle contour shape: Rao thrust-optimized parabolic bell or conical.",
        "collide" => {
            "Adds a collision shape and a smooth contact (SMC) material: the body contacts floors, terrain and other contact-enabled bodies and FE parts."
        }
        "friction" => "Coulomb friction coefficient μ of the contact material.",
        "restitution" => "Coefficient of restitution e in [0, 1]: 1 = perfectly elastic impact.",
        "rolling_friction" | "contact_rolling_friction" => {
            "Rolling friction coefficient μ_r of the contact material, a length in m (0 = off; typical 1e-4 … 1e-3 m). The contact resists rolling with a torque of up to μ_r × normal force: a solid sphere rolling on a plane decelerates at a = 5·μ_r·g / (7·R). A contact pair uses the smaller coefficient of its two surfaces, so both need a nonzero value."
        }
        "spinning_friction" | "contact_spinning_friction" => {
            "Spinning (drilling) friction coefficient μ_s of the contact material, a length in m (0 = off; typical 1e-4 … 1e-3 m): the contact resists relative rotation about the contact normal with a torque of up to μ_s × normal force. A contact pair uses the smaller coefficient of its two surfaces."
        }
        "young" => {
            "Contact stiffness: Young's modulus of the smooth contact (SMC, Hertz) model. Higher values reduce penetration but need smaller time steps."
        }
        "loc_mode" => {
            "Where the joint is: Auto places it at the connected FE node, else at the center of the overlap of the two parts' bounding boxes (or the body origin if the other side is ground); Relative to A / B: an offset in that part's frame; Absolute: a global point."
        }
        "axis_mode" => {
            "How the joint axis is given: absolute direction, or a direction in part A's or part B's frame (rotates with the part's initial orientation)."
        }
        "offset" => "Offset of the joint from the part's frame origin, in the part frame.",
        "axis" => {
            "Joint axis direction (normalized automatically). Revolute joints rotate about it, prismatic joints slide along it."
        }
        "pt_mode" => {
            "How the two attachment points are given: absolute coordinates, relative to the connected parts, or at the parts' origins."
        }
        "pa" | "a" => "Attachment point on part A (end A).",
        "pb" | "b" => "Attachment point on part B (end B).",
        "limits" => {
            "Enables the joint limits: beyond them a one-sided constraint stops the motion (without rebound). Transient studies then use the linearized Euler integrator; Chrono::Multicore is not used."
        }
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
        "internal" => "Internal (ring) gear: pinion meshes inside an internal ring, so both shafts rotate in the same direction.",
        "sizing" => {
            "Choose physical 'Module & teeth' sizing (ISO 21771 involute macro-geometry) or legacy direct pitch radii / speed ratio / Willis t0 input."
        }
        "tooth_form" => {
            "Tooth geometry: Spur (β = 0), Helical (angled teeth with axial thrust and axial overlap ε_β), Herringbone (opposing double-helical halves with balanced axial thrust), or Bevel (conical intersecting-shaft gear on gear_3d)."
        }
        "module_mm" => {
            "Normal module m_n [mm]. Sets tooth size and reference pitch radius r = z·m_n / (2·cos β)."
        }
        "pressure_angle_deg" => {
            "Normal pressure angle α_n [deg] (typically 20°). Determines transverse pressure angle α_t and base circle r_b = r·cos α_t."
        }
        "helix_angle_deg" => {
            "Reference helix angle β [deg] (0 = spur; typical helical/herringbone range 10°–35°). Increases axial contact ratio ε_β = b·sin|β|/(π·m_n)."
        }
        "face_width_mm" => {
            "Common working face width b [mm]. Scales mesh stiffness linearly and sets axial overlap ratio ε_β for helical/herringbone gears."
        }
        "profile_shift_a" => {
            "Profile shift (addendum modification) coefficient x1 [-] of the pinion/input/sun gear. Positive x1 avoids undercut on low tooth counts and shifts working center distance a_w."
        }
        "profile_shift_b" => {
            "Profile shift (addendum modification) coefficient x2 [-] of the wheel/output/planet gear."
        }
        "profile_shift_ring" => {
            "Profile shift coefficient x_r [-] of the internal ring gear (positive shifts the internal tooth space outward per ISO 21771)."
        }
        "ha_star" => {
            "Addendum coefficient h_a* [-] (standard ISO value 1.0; addendum h_a = (h_a* + x)·m_n)."
        }
        "hf_star" => {
            "Dedendum coefficient h_f* [-] (standard ISO value 1.25; gives 0.25·m_n nominal tip clearance)."
        }
        "rho_fp_star" => {
            "Basic-rack tool tip fillet radius coefficient ρ_fp* [-] (standard 0.38). Shapes the root trochoid fillet and tooth bending compliance."
        }
        "backlash_mm" => {
            "Circumferential pitch-circle backlash clearance j_t [mm]. Creates a deadband in compliant meshes and thins solid 3D gear teeth symmetrically."
        }
        "microgeometry" => {
            "Enable flank microgeometry modifications (tip/root relief, profile/lead crowning, end relief, helix slope, mesh misalignment, and tooth chamfers). When off, ideal involute flanks with the specified macro backlash are used."
        }
        "tip_relief_um" => {
            "Pinion / input / sun tip relief amplitude C_a1 [µm] (ease-off near pinion tip to smooth mesh exit and reduce gear whine)."
        }
        "tip_relief_b_um" => {
            "Wheel / output / planet / rack tip relief amplitude C_a2 [µm] (ease-off near wheel tip / mesh entry)."
        }
        "tip_relief_len_frac" => {
            "Normalized active-profile length fraction over which tip and root relief ramp in (e.g. 0.25 = outer 25% of roll)."
        }
        "tip_relief_exp" => {
            "Power-law relief ramp exponent (1.0 = linear tip relief, 1.5–2.0 = smooth parabolic ease-off)."
        }
        "root_relief_um" => {
            "Pinion / input / sun root relief amplitude C_f1 [µm] applied near the start of active profile (SAP)."
        }
        "root_relief_b_um" => {
            "Wheel / output / planet / rack root relief amplitude C_f2 [µm] applied near the wheel root."
        }
        "profile_crowning_um" => {
            "Symmetric parabolic profile crowning C_α [µm] along the active line of action (4·C_α·(ξ − 0.5)²)."
        }
        "lead_crowning_um" => {
            "Symmetric parabolic lead crowning (barreling) C_β [µm] across the face width (4·C_β·(ζ − 0.5)²) to prevent edge loading under misalignment."
        }
        "end_relief_um" => {
            "Face-end relief C_end [µm] applied parabolically over the outer 15% of each end of the face width."
        }
        "helix_slope_um" => {
            "Linear helix slope modification C_Hβ [µm] across the full face width (signed; compensates shaft misalignment to lower K_Hβ)."
        }
        "misalignment_mrad" => {
            "Effective mesh misalignment angle γ [mrad] in the plane of action. Shifts load toward one tooth end and raises face load factor K_Hβ."
        }
        "tip_chamfer_mm" => {
            "Tooth tip edge chamfer [mm] applied to generated 3D solid gear teeth."
        }
        "edge_chamfer_mm" => {
            "45° front and back face-end tooth edge chamfer [mm] applied to generated 3D solid gear and rack meshes."
        }
        "mesh_mode" => {
            "3D gear contact formulation: Kinematic (rigid constraint), Compliant (constant normal tooth stiffness & damping with backlash deadband), or Time-varying mesh (TVMS + microgeometry STE harmonics from Weber–Banaschek slice equilibrium)."
        }
        "stiffness_mode" => {
            "Source of mean mesh stiffness: 'From geometry & material' evaluates Weber–Banaschek tooth/foundation + Hertz compliance from module, face width, teeth, E, and ν; 'Manual' uses the entered stiffness k directly."
        }
        "young_gpa" => {
            "Gear body Young's modulus E [GPa] used for Weber–Banaschek tooth compliance and Hertzian line contact (steel ≈ 206 GPa)."
        }
        "poisson" => {
            "Gear body Poisson's ratio ν [-] used for tooth/foundation plane-strain and Hertzian contact compliance (steel ≈ 0.30)."
        }
        "ref_torque_nm" => {
            "Reference pinion torque [N·m] used to evaluate loaded static transmission error (STE) and time-varying mesh stiffness (TVMS) harmonics."
        }
        "show_3d_gears" => {
            "Emit shaded, watertight 3D involute solid gear/rack meshes attached to the connected rigid bodies (skipped automatically on bodies that already carry a parametric Gear geometry asset)."
        }
        "show_3d_preview" => {
            "3D solid gear preview for 0D drivetrain gears: 'Auto (when no 3D parts)' shows a preview only on pure 0D models so synthetic 0D gears do not protrude out of 3D housings or robot arms; 'Always' forces the preview on; 'Off' hides it."
        }
        "bore_ratio" => {
            "Inner bore radius as a fraction of the gear root radius for auto-generated 3D solid gear visuals (0 = solid web)."
        }
        "rack_length" => {
            "Nominal length [m] of the auto-generated 3D solid rack mesh along the rack translation direction."
        }
        "n_planets" => {
            "Number of equally spaced planet gears in the planetary stage. Equal-spacing assembly requires (z_sun + z_ring) divisible by n_planets."
        }
        "guide" => {
            "Constraint the motor adds besides the driven degree of freedom: a full revolute/prismatic guide, a cylindrical/free guide, or none."
        }
        "fn" => "Time history (function of time): constant, ramp, sine, step, pulse, polynomial, table or CSV file.",
        "dir" => "Direction (and magnitude) vector.",
        "local" => "Vectors are given in the body frame and rotate with it; otherwise they are absolute.",
        "fx" | "fy" | "fz" => "Force component versus time.",
        "distribute" => {
            "On node sets: distribute the total load over the nodes (by area or volume share) or apply it to each node."
        }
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
        "physics" => {
            "What the solid part solves: corotational elasticity, multiphysics thermal, thermo-elastic or hyperelastic fields, or a scalar field (heat conduction / electrostatics with Tetra 4_P)."
        }
        "element" => "Finite element type of the part (see the element table in the documentation).",
        "order" => "Polynomial order of the B-spline (IGA) beam.",
        "section" => "Cross-section shape of the beam.",
        "wy" => "Section width along the section Y axis (diameter for circular sections).",
        "wz" => "Section width along the section Z axis.",
        "ydir" => {
            "Direction of the section Y axis (the Width Y side, or any direction of a circular section). It must not be parallel to the beam tangent anywhere along the beam, or the section frame is ill-defined and the stiffness wrong (a curve needs a direction that is perpendicular to it along its whole length, e.g. the normal of its plane); the model check warns."
        }
        "d" => {
            "Diameter of the cable / bar section. Beams (Euler, IGA Cosserat rod, Timoshenko, ANCF beam) take the diameter of a circular section from Width Y, not from this attribute."
        }
        "damping" => "Structural damping coefficient of the element.",
        "material" => "Isotropic or orthotropic shell material (Reissner / Kirchhoff / ANCF).",
        "fiber" => "Orientation of the orthotropic material X axis in the shell plane (degrees).",
        "gravity" => "Applies the part's own weight.",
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
        "brake" => {
            "Brake template: Simple (direct torque) or Shafts (clutch-based: free when released, but any braking input locks the wheels with the direct solvers wheeled vehicles use)."
        }
        "shoe" => "Track shoe template (single or double pin).",
        "init_pos" => "Initial position of the chassis reference frame.",
        "init_yaw" => "Initial heading angle (degrees).",
        "init_speed" => "Initial forward speed.",
        "vehicle_file" | "engine_file" | "trans_file" | "tire_file" => {
            "Chrono::Vehicle JSON specification file (empty: the HMMWV file shipped with Chrono)."
        }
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
        "f_min" | "f_max" => {
            "Frequency range of the acoustic sweep in a transient study (other studies use the Run Setup frequency sweep)."
        }
        "n_freq" => "Number of analysis frequencies.",
        "spacing" => "Linear or logarithmic frequency spacing.",
        "n_trunc" => {
            "Truncation factor of the wave function expansion: number of wave functions ∝ N·k·L (larger = more accurate, more expensive)."
        }
        "mics" => "Microphone positions where SPL is evaluated, as 'x y z; x y z'.",
        "patches" => "Number of surface patches per direction used to describe the body's normal velocity.",
        "stick" => "Ratio of static to dynamic braking torque (values > 1 hold the joint at rest).",
        "clearance" => "Radial play between pin and hole.",
        "diameter" => "Pin diameter (contact radius inside the clearance).",
        "points" => "Curve points 'x y z; x y z; …' (absolute) interpolated by a cubic B-spline fixed to part B.",
        "seed" => "Seed of the random jitter of the particle lattice.",
        "ixx" => "Added moments of inertia about the body reference point.",
        "ixy" => "Added products of inertia.",
        "m" => "Added mass coefficients along x, y, z (diagonal of the 6×6 added-mass block).",
        "j" => "Added inertia coefficients about x, y, z.",
        "frame" => "Axes of the added-mass coefficients: inertial (e.g. from a BEM code) or body-fixed.",
        "index" => "Position of this subsystem in the vehicle (axles front to rear; steering mechanisms in order).",
        "suspension" => {
            "Suspension template (JSON): double wishbone, MacPherson strut, multi-link, solid axle, leaf spring, …"
        }
        "location" => "Location of the subsystem in the chassis reference frame (x forward, z up).",
        "driven" => "The driveline drives this axle (its index goes to the driveline's 'Suspension Indexes').",
        "wheel" => "Wheel template (JSON): mass, inertia, width, visualization.",
        "wheelbase" | "turn_radius" | "max_steer" => {
            "Vehicle geometry used by the steering controllers of path-follower drivers."
        }
        "v_target" => "Speed whose first crossing gives the acceleration time.",
        "t_from" => "Metrics ignore the samples before this time (settling of the suspension at the start).",
        "max_stretch" => {
            "Critical relative bond elongation: bonds stretched beyond it break (fracture). 0 = unbreakable. Not used by the linear elastic state-based material (its bonds never break in Chrono): use a bond-based material or breakable springs for fracture."
        }
        "horizon" => {
            "Bond horizon as a multiple of the spacing: each particle bonds with the neighbours within this radius (use 1.5–2)."
        }
        "collision" => "Radius of the contact spheres of the surface particles, as a multiple of the spacing.",
        "viscosity" => "Dynamic viscosity of the peridynamic liquid.",
        "pstiff" => {
            "Pressure stiffness k of the peridynamic liquid (weakly compressible model): p = k·(ρ − ρ0), so k is the square of the artificial speed of sound c (m²/s²). Keep c about 10 times the largest flow speed (Mach < 0.1, density change < 1 %): for a free-surface flow of height H, c ≥ 10·√(g·H). The default 2500 m²/s² (c = 50 m/s) suits columns up to about 2 m. The explicit time step must stay below about 0.4·spacing / c."
        }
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
    if let Some(n) = crate::domain_registry::channel_notes(kind) {
        return n;
    }
    match kind {
        "body" => {
            "A rigid body bound to a 3D Geometry Asset (or a Point mass when unbound). Its frame interface (plus any interfaces defined on its Geometry Asset) is an owner: joints, springs, loads and supports wired to it act on the body. Wiring two bodies' frame interfaces directly welds them. Supports ([[fixed_support|Fixed Support]]) and imposed motions ([[prescribed_motion|Prescribed Motion]]) come from boundary-condition components, never from attributes (see [[manual:Boundary conditions]]). Wiring rules: [[manual:Connection rules]]."
        }
        "ground" => {
            "The absolute (fixed) frame. Any connector interface left unconnected also attaches to ground (see [[manual:Connection rules]])."
        }
        "floor" => {
            "A fixed contact surface backed by a 2D/3D Geometry Asset. Only [[body|bodies]] and FE parts with contact enabled interact with it (see [[manual:Contact]])."
        }
        "heightfield" => {
            "A standalone rigid elevation-grid terrain (`ChBody` with a watertight `ChTriangleMeshConnected` collision and visual surface) that requires no `Chrono::Vehicle`. Any contact-enabled [[body|rigid body]], robot, capsule, cone, or particle cloud collides with it under SMC or NSC contact. Presets generate analytic surfaces (Flat, Sinusoidal, Ridged, Bowl, Ramp), or 'CSV Grid' loads a row-major `ny × nx` elevation table [m]. Channels: contact forces (x, y, z, |F|) and, when unfixed, body kinematics."
        }
        "revolute" | "spherical" | "prismatic" | "cylindrical" | "universal" | "fixed_joint" | "planar"
        | "parallel" | "orthogonal" => {
            "Kinematic joints constrain the frames of the two connected owners. Wired to FE node sets (faces, connection areas), they act through a rigid ‘spider’ frame at the set's centroid. The resolved location appears below the attributes and in the 3D preview (see [[manual:Joint locations]])."
        }
        "tsda" => "Translational spring-damper-actuator between two points. Channels: length, length rate, force.",
        "bolt_pretension" => {
            "Pretension section of a solid bolt cut in two parts: pulled together with the pretension force until the lock time, then held at the reached length. Needs a Transient study and translational FE nodes (corotational / ANCF solids). Channels: section closure, bolt force."
        }
        "rsda" => "Rotational spring-damper-actuator about the joint axis. Channels: angle, rate, torque.",
        "bushing" => {
            "Compliant connection. It contributes stiffness matrices, so it needs a direct solver or ADMM (not BB / APGD / PSOR; see [[manual:Studies and solvers]])."
        }
        "fixed_support" => {
            "Removes the selected degrees of freedom of the owner it is wired to. Bodies are constrained to ground; FE node sets have their node coordinates fixed. Reaction channels (forces and moments) are what the support exerts on the part, whatever the kind of part or the fixed DOFs: a support that holds up a weight reports a force along +up equal to the weight ($F_z = +m g$ with gravity along $-z$)."
        }
        "prescribed_motion" => "Imposes a time-dependent position / rotation on a body relative to ground.",
        "force" => "A force or moment versus time on a body, or distributed over an FE node set.",
        "pressure" => "Pressure on the faces of an FE connection area (shells and solids).",
        "voltage_bc" => {
            "Electrode on a connection area of an electrostatics part (FE Solid, Scalar field: electrostatics): the potential is $V(t)$, or the voltage of a circuit node when the 'pin' interface is wired, and the part then acts on the circuit as its capacitance (and conductance) matrix. Wire the optional 'mech' interface to a rigid body or structural FE part and enable 'electro_force' on the electrostatics solid to transfer Maxwell surface traction $\\frac{1}{2}\\varepsilon E^2$ and update the dielectric gap mesh via ALE Laplace smoothing. Channels: potential, charge Q, current into the part, capacitances to the other electrodes, and (with 'electro_force') electrostatic force x/y/z/|F| and live capacitance.\n\n## Caveats\n- Only the meshed volume carries field: without the surrounding air in the mesh there is no fringing field, and the capacitance is that of the meshed dielectric alone\n- The largest field |E| max does not converge at sharp electrode edges and corners (the exact field is singular there); use the mean field, the charge or the capacitance, which do converge"
        }
        "space_charge" => {
            "Injected free charge $\\rho(t)$ in a volume connection area of an electrostatics part (a region of the part, not only its surface). Channels: applied and effective densities and the total charge. In conducting elements the charge relaxes with the time $\\tau = \\epsilon/\\sigma$."
        }
        "surface_charge" => {
            "Injected free charge $\\sigma_s(t)$ on the faces of a connection area of an electrostatics part. Channels: applied and effective densities and the total charge."
        }
        "dielectric_region" => {
            "Material (permittivity, conductivity) of the elements of a volume connection area of an electrostatics part. Several regions give a multi-material part; the solve uses one relaxation time when all elements have the same ε/σ, otherwise the conductive-dielectric field of Chrono (Maxwell-Wagner interface charge)."
        }
        "clutch" | "brake" | "freewheel" => {
            "Friction limits of these power-train elements are box constraints: direct solvers (SparseLU/QR) keep them locked. Select ChSolverBB, APGD or PSOR in Run Setup to let them slip (see [[manual:Studies and solvers]])."
        }
        _ => crate::domain_registry::channel_notes(kind).unwrap_or(""),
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

/// Notes of a kind plus what its optional interfaces mean (housing: reaction on the mounting body; heat interfaces of gas
/// components: coupling to the thermal network).
fn with_interface_notes(d: &CompDef, notes: &str) -> String {
    let mut s = notes.to_string();
    let mut add = |t: &str| {
        if !s.is_empty() {
            s.push_str("\n\n");
        }
        s.push_str(t);
    };
    if d.interfaces.iter().any(|p| p.name == "housing" && p.domain == library::Domain::Mech) {
        add(
            "Housing interface: wire it to the body that carries the machine (stator, compressor casing, engine mount). The reaction of the shaft torque then acts on that body about the 'housing axis' (the direction of positive shaft rotation in the body's frame); with the interface open the reaction goes to ground.",
        );
    }
    if d.kind == "gas_cylinder" {
        add(
            "Housing interface: with the crank shaft wired and no piston body, the reaction of the gas torque acts on the body wired to 'housing' about the 'housing axis' (the engine's roll torque on its mounts); open, it goes to ground. With a piston body, 'housing' takes the reaction of the gas force.",
        );
    }
    match d.kind {
        "th_heat_pipe" => add(
            "Heat pipe: $Q = G\\,(T_{evap} - T_{cond})$ while the mean temperature lies inside the operating range (lowest … highest operating temperature), limited to the capillary limit $Q_{max}$, in which case the evaporator end heats up beyond what $G\\,\\Delta T$ would give. Outside the range (frozen working fluid, dry-out) only the wall conductance G_off remains. Both ends must be wired to heat nodes. Channels: the heat flow, the evaporator and condenser temperatures and the heat transferred.",
        ),
        "th_s2s_enclosure" => add(
            "Surface-to-surface radiation of a gray-diffuse enclosure of up to 16 surfaces (parallel plates, box faces or a polygon list). View factors come from BVH ray casting (cosine-weighted rays, symmetric scaling that enforces reciprocity $A_i F_{ij} = A_j F_{ji}$ and closure) or from closed forms (plates, box). The radiosity solution gives exchange areas K_ij and the surfaces exchange $Q_{ij} = K_{ij}\\,\\sigma\\,(T_i^4 - T_j^4)$ with each other and with the black environment (openings, 'Environment temperature'); the links are implicit in the thermal network (σT⁴ is linearized in the Newton iteration). Wire each surface interface s1, s2, … to a Thermal Mass, Fixed Temperature, Heat Flow Source or Convection; 'Heat capacity per surface' adds a heat capacity to every surface node. With 'solar' on, direct sunlight (irradiance, azimuth, elevation) is absorbed as α G cosθ A with shadow rays against the other surfaces; the sun direction is constant over a run and no solar reflection is modelled. Channels: 'Name [surface]' temperatures and the radiation link heat flows.",
        ),
        "th_pump" => add(
            "Pump / fan on a shaft: the flow rate and shaft power follow the affinity laws\n\n$$ Q = Q_{rated}\\,\\frac{n}{n_{rated}} $$ {#eq:pump_flow}\n\n$$ P = P_{rated}\\,(\\frac{n}{n_{rated}})^3 $$ {#eq:pump_power}\n\nand the pump loads its Chrono shaft with the torque $P/\\omega$ against the rotation. Wire a motor (circuit machine, engine, turbine) to the 'shaft' interface through a Shaft; [[th_flow|Coolant Flow]] sections of the same loop can name this pump in 'Same flow as' and follow its flow. The fraction 'heat_frac' of the shaft power heats the fluid.",
        ),
        "el_foc" => add(
            "Drive enable: the 'enable' function of time switches the drive off (0: the current loops hold zero current and the speed loop is reset), for instance after a holding brake engaged; 1 (default) keeps it running. A [[ctl_pid|PID Controller]] can drive the reference ('ref': speed in rpm or torque in N·m).\n\nLimits: the torque reference is limited to the torque of i_max on the MTPA curve; the current loops limit the voltage to k_u·V_dc/√3 (SVPWM) with anti-windup to the realizable reference, so a limited step settles without an L/R tail. The channels 'modulation index', 'voltage demand / limit' (≥ 1: limited within the output interval), the 0/1 flags 'voltage limited' and 'current limited', and 'realizable torque' show when a limit acts; the run log notes drives limited for more than 1 % of the run. Field weakening ('fw') holds the steady-state voltage at 95 % of the limit above base speed and follows the voltage / current-limit envelope (MTPV where ψ_f/L_d < i_max) with zero steady-state speed error wherever the speed can be reached.",
        ),
        "el_dc_ctrl" => add(
            "Drive enable: the 'enable' function of time switches the drive off (0: zero current reference, the current loop holds zero current and the speed loop is reset); 1 (default) keeps it running. A [[ctl_pid|PID Controller]] can drive the speed reference ('ref', rpm).\n\nLimits: armature voltage ±V_dc (anti-windup to the realizable reference, no L_a/R_a tail), current reference ±i_max; the speed integrator stops while the realizable current falls short of the demand. Channels 'modulation index' (|u|/V_dc), 'voltage demand / limit', and the flags 'voltage limited' and 'current limited'.",
        ),
        "el_vhz" => add(
            "Drive enable: the 'enable' function of time switches the output off (0: zero voltage and frequency; there is no current loop, so a machine that is still turning is braked by its own back-EMF through the zero-voltage inverter, and the frequency ramp starts from zero again when the drive is enabled); 1 (default) keeps it running. A [[ctl_pid|PID Controller]] can drive the frequency reference ('f_ref', Hz).",
        ),
        "motor_rot" | "motor_lin" => add(
            "Closed-loop set-point: in Speed, Torque or Force control a [[ctl_pid|PID Controller]] can drive the set-point 'fn' (target 'Component | fn'; rad/s or N·m for the rotary motor, m/s or N for the linear actuator), for instance a cruise or speed control that measures the speed of a body and sets the motor torque. The controller output replaces the set-point function and is held over each Run Setup step. Angle / Position control cannot be driven.",
        ),
        "motor_speed" | "torque_source" | "applied_torque" => add(
            "Closed-loop set-point: a [[ctl_pid|PID Controller]] can drive the speed [rad/s] of a Speed Motor or the torque [N·m] of a Torque Source / Applied Torque (target 'Component | speed' or 'Component | torque'); the output replaces the set-point function and is held over each Run Setup step.",
        ),
        "ref_valve" => add(
            "Closed-loop opening: in the dynamic loop a [[ctl_pid|PID Controller]] can drive the opening (target 'Component | opening', fraction of the design flow area, 0–5; 1 is the design opening), for instance to hold the evaporator superheat measured as 'Evaporator | outlet superheat' (reverse action: a larger opening lowers the superheat). The valve then follows the command with its actuator lag instead of its own thermostatic or high-pressure controller. Not available for a fixed orifice or the quasi-steady model. Electronic valve: the command is the stroke fraction 0 to 1 (area C_d·A_max·f(stroke)), the stepper follows it at its speed limit and in whole steps; the channel 'stroke fraction' and 'superheat setpoint' report its state (the quasi-steady cycle holds the setpoint exactly and reports the stroke the design flow needs).",
        ),
        "th_convection" => add(
            "Closed-loop heat transfer coefficient (see [[manual:Control blocks (PID)]]): a [[ctl_pid|PID Controller]] can drive h (target 'Component | h', W/(m²·K)), for instance the fan speed of an air cooler (reverse action: more airflow lowers the temperature). Between two lumped nodes (or one node and a fluid temperature) only; the face load on a painted FE surface is fixed.",
        ),
        "cfd_inlet" => add(
            "In 'Gas jet' mode, wire 'gas' to a flow element of the gas network ([[manual:Gas dynamics, combustion and engines (Cantera)]]) and place the opening on a no-slip wall of a thermal/species domain. In 'Wave maker (regular / JONSWAP)' mode (with 'Free surface (VOF)' enabled on the domain), leave 'gas' unwired and set wave amplitude, period, depth, and optional JONSWAP spectrum.",
        ),
        "cfd_probe" => add(
            "Reference probe: naming another [[cfd_probe|CFD Flow Probe]] of the same domain in 'Reference probe (name)' adds the channels 'pressure difference' (this probe minus the reference, with the hydrostatic part ρ·g·Δx that the lattice leaves out: the pressure drop of a channel or filter) and, with heat transfer on, 'temperature difference'.",
        ),
        "cfd_liquid" => add(
            "Enable 'Free surface (VOF)' on the [[cfd_domain|CFD Fluid Domain]] to which this liquid region is wired; overlapping regions unite by max(φ).",
        ),
        "cfd_particles" => add(
            "Sub-grid Lagrangian particles (`omp-lbm`): use two-way coupling only when d ≲ 0.5·Δx (larger solid objects should use [[cfd_body|CFD Immersed Body]]), and passive tracers when combining particles with free-surface VOF.",
        ),
        _ => {}
    }
    if d.kind.starts_with("gas_") && d.interfaces.iter().any(|p| p.name == "heat" && p.domain == library::Domain::Heat)
    {
        add(
            "Heat interface: wired to a node of the thermal network (a Thermal Mass for the liner / head, a coolant node), the wall temperature is the node's and the wall heat flows into it; open, the 'Wall temperature (heat interface open)' attribute applies.",
        );
    }
    if let Some(import_note) = import_only_interface_note(d.kind) {
        add(import_note);
    }
    s
}

/// Accurate interface-import documentation for standalone study components whose wires import
/// geometry, material, or boundary values once before running standalone (no live step-by-step
/// co-simulation exchange across those wires).
fn import_only_interface_note(kind: &str) -> Option<&'static str> {
    Some(match kind {
        "echem_dac_sorbent" => {
            "Standalone parameter import (no live co-simulation): 'gas' reads ambient air pressure and temperature, and 'thermal' reads desorption heat-source/sink temperature once before running the standalone TSA cycle."
        }
        "mhd_blanket_duct" => {
            "Standalone parameter import (no live co-simulation): 'duct' reads duct geometry and wall material properties, 'magnetic' reads transverse magnetic field B0, 'thermal' reads wall heat-flux or temperature BCs, and 'fluid' reads inlet velocity/fluid settings once before running the standalone MHD duct solver."
        }
        "th_point_kinetics" => {
            "Standalone parameter import (no live co-simulation): 'thermal' reads heat-sink temperature and conductance, 'fluid' reads coolant domain parameters, and 'liquid' reads loop pipe geometry once before running the standalone point-kinetics / thermosyphon solver."
        }
        "soft_pneumatic_actuator" => {
            "Standalone parameter import (no live co-simulation): 'part' reads elastomer dimensions, modulus, and wired pressure loads, and 'gas' reads supply pressure and temperature once before running the standalone pneumatic-cavity solver."
        }
        "soft_nitinol_stent" => {
            "Standalone parameter import (no live co-simulation): 'part' reads stent/vessel geometry and material properties, 'thermal' reads body/ambient temperature, and 'fluid' reads surrounding flow parameters once before running the standalone SMA stent solver."
        }
        "am_lpbf" => {
            "Standalone parameter import (no live co-simulation): 'part' reads build-part geometry, material properties, and supports, and 'thermal' reads build-plate temperature once before running the standalone LPBF inherent-strain solver."
        }
        "am_quench" => {
            "Standalone parameter import (no live co-simulation): 'part' reads shaft geometry and material properties, 'magnetic' reads induction coil/field parameters, and 'thermal' reads spray-quench convection/temperature BCs once before running the standalone induction-quench solver."
        }
        "rf_waveguide_2d" => {
            "Standalone parameter import (no live co-simulation): 'part' reads waveguide/dielectric geometry and electromagnetic material properties (eps_r, mu_r, sigma), 'port' reads excitation settings, and 'domain' supplies waveguide settings to 'topopt_wave' once before running standalone."
        }
        "rf_cavity_3d" => {
            "Standalone parameter import: 'part' reads cavity/waveguide dimensions, permittivity, conductivity, and CTE; 'heat' reads thermal mass, conductance, and ambient temperature for thermal-structural detuning; 'signal' reads PID tuner gains once before running the 3D H(curl) RF solver."
        }
        "rf_fdtd_3d" => {
            "Standalone parameter import: 'part' reads waveguide/dielectric dimensions and permittivity, and 'port' reads reference impedance and excitation voltage from wired electrical components once before running the 3D explicit Yee FDTD solver."
        }
        "rf_em_2d" => {
            "Standalone parameter import: 'part' reads 2D unit-cell / cross-section dimensions and permittivity once before running the 2D Floquet, scattered-field, 2.5D boundary-mode, or DG-TD solver."
        }
        "rf_antenna" => {
            "Standalone parameter import: 'part' reads antenna/scatterer dimensions, 'port' reads reference impedance and L/C matching network elements for harmonic RF-circuit coupling, and 'signal' reads phased-array steering settings once before running the MoM / BEM / Physical Optics solver."
        }
        "rf_tline" => {
            "Standalone parameter import: 'port1' and 'port2' read source voltage, source resistance, and R/L/C/diode load parameters from wired electrical circuit components once before running the transmission-line / multi-port network / transient rectifier solver."
        }
        "rf_microwave_heating" => {
            "Standalone parameter import: 'part' reads heated-load thickness, area, and thermal/dielectric properties; 'heat' reads convection, radiation, and ambient temperature BCs; and 'signal' reads PID temperature controller gains/setpoint once before running the coupled RF-thermal solver."
        }
        "pde_field_2d" => {
            "Standalone parameter import (no live co-simulation): 'part', 'thermal', 'elec', and 'acoustic' read 2D domain geometry, material coefficients, and boundary values once before running the standalone 2D finite-element PDE solver."
        }
        "fvm_flow_2d" => {
            "Standalone parameter import (no live co-simulation): 'fluid' reads 2D domain geometry, fluid properties, and inlet conditions from wired CFD components, and 'thermal' reads wall heat-flux or temperature BCs once before running the standalone 2D FVM solver."
        }
        "fvm_twofluid_2d" => {
            "Standalone parameter import (no live co-simulation): 'fluid' reads 2D domain geometry and fluid properties, and 'thermal' reads heated-wall heat-flux or temperature BCs once before running the standalone two-fluid FVM solver."
        }
        "solid_elastic_2d"
        | "solid_contact_2d"
        | "solid_crack_2d"
        | "solid_cohesive_2d"
        | "solid_rve"
        | "solid_drape"
        | "solid_cure" => {
            "Standalone parameter import (no live co-simulation): 'part' reads geometry, material properties, supports, and loads from wired FE parts, and 'thermal' reads thermal boundary temperatures/fluxes once before running the standalone solid-mechanics toolkit."
        }
        "topopt_simp_2d"
        | "topopt_solid_adv"
        | "topopt_solid_3d"
        | "topopt_implicit_housing"
        | "topopt_fluid_cht"
        | "topopt_ipm_motor"
        | "topopt_wave" => {
            "Standalone parameter import (no live co-simulation): wired interfaces read design-domain geometry, material properties, boundary conditions, and loads from connected parts/domains once before executing the standalone topology optimization."
        }
        _ => return None,
    })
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
    pub interfaces: Vec<(String, String)>,
    /// (group, label, type / unit, default, help)
    pub params: Vec<(String, String, String, String, String)>,
}

pub fn component_doc(d: &CompDef) -> CompDoc {
    let import_only = crate::validate::is_import_only_component(d.kind);
    let interfaces = d
        .interfaces
        .iter()
        .map(|p| {
            (
                p.name.to_string(),
                format!(
                    "{} · {}",
                    p.domain.name(),
                    if import_only {
                        "import-only (reads parameters, geometry, or boundary values once before running standalone)"
                    } else if p.owner {
                        "owner (a body, shaft, node set or vehicle the connectors act on)"
                    } else {
                        "connector (acts on the owner it is wired to)"
                    }
                ),
            )
        })
        .collect();
    let params = d
        .params
        .iter()
        .map(|p| {
            let unit = match &p.kind {
                ParamKind::Num(unit) | ParamKind::Vec3(unit) | ParamKind::Func(_, unit) => {
                    format!("{} [{unit}]", kind_name(&p.kind))
                }
                ParamKind::Choice(o) => format!("choice: {}", o.join(" / ")),
                k => kind_name(k).to_string(),
            };
            (p.group.to_string(), p.label.to_string(), unit, p.default.display(), param_help(d.kind, p.key))
        })
        .collect();
    CompDoc {
        title: d.name.to_string(),
        summary: d.description.to_string(),
        chrono: d.physics_object().to_string(),
        physics_lib: d.physics_lib().to_string(),
        physics: d.physics_ref(),
        notes: with_interface_notes(d, notes(d.kind)),
        interfaces,
        params,
    }
}

/// Help of the Run Setup fields.
pub fn study_help(key: &str) -> &'static str {
    match key {
        "kind" => {
            "• Transient: time integration of the dynamics\n• Static: equilibrium (linear or nonlinear), DC operating point, steady heat balance, or magnetostatics\n• Modal: natural frequencies and mode shapes, from a Krylov-Schur eigen solver on the constrained system\n• Steady State (Frequency Domain): response to harmonic loads at each frequency of a sweep, from the system linearized at its initial (or statically pre-loaded) state: [K(1 + iη) + iωR − ω²M] x = F with the constraints Cq x = 0, built from the mass, damping, stiffness and constraint Jacobian matrices (also runs circuit AC sweep, time-harmonic MQS magnetics, gas acoustics, and WBM)\n• DC sweep: parametric DC sweep of a circuit source or component attribute across a linear or logarithmic grid (with optional nested secondary parameter family)\n• Linear buckling: critical load factors λ and buckling modes of (K₀ + λ·K_σ)·x = 0, where K_σ is the geometric stiffness of the linear static state under the applied loads (Krylov-Schur)"
        }
        "dc_sweep" => {
            "DC parametric sweep (StudyKind::DcSweep): evaluates Static DC operating points across a linear or logarithmic grid of a primary source or component attribute, optionally nested over a discrete list of secondary parameter values (Curves tab)."
        }
        "dc_sweep_primary_comp" | "primary_comp" => {
            "Name of the circuit component whose attribute is swept on the primary (x) axis of the DC sweep (for example a Voltage Source or Current Source)."
        }
        "dc_sweep_primary_attr" | "primary_attr" => {
            "Attribute key of the primary swept component (default 'dc' for voltage/current sources)."
        }
        "dc_sweep_start" | "start" => {
            "Start value of the primary DC sweep grid (must be positive when logarithmic spacing is enabled)."
        }
        "dc_sweep_stop" | "stop" => {
            "Stop value of the primary DC sweep grid (must be positive when logarithmic spacing is enabled)."
        }
        "dc_sweep_steps" | "steps" => "Number of points along the primary DC sweep grid (clamped to at least 2).",
        "dc_sweep_log" | "log" => {
            "Use logarithmic spacing instead of linear spacing along the primary DC sweep grid (requires positive start and stop)."
        }
        "dc_sweep_secondary_enabled" | "secondary_enabled" => {
            "Enable a nested outer parameter sweep over discrete values of a second component attribute (generates one curve family per secondary value)."
        }
        "dc_sweep_secondary_comp" | "secondary_comp" => {
            "Name of the component varied on the outer (family) loop of a 2D nested DC sweep."
        }
        "dc_sweep_secondary_attr" | "secondary_attr" => {
            "Attribute key of the secondary swept component (default 'dc')."
        }
        "dc_sweep_secondary_values" | "secondary_values" => {
            "List of discrete values for the nested secondary DC sweep parameter."
        }
        "f_range" => {
            "First and last frequency of the frequency-domain sweep. Acoustics (WBM) analyses use this sweep in every study except the transient one, where the analysis component sets its own range."
        }
        "n_freq" => {
            "Number of frequencies of the sweep, linearly or logarithmically spaced. Each frequency is an independent complex sparse solve, and the solves run in parallel. Acoustics (WBM) analyses are solved (and their pressure fields stored) at every one of them."
        }
        "loss_factor" => {
            "Structural (hysteretic) damping of the frequency-domain study: the stiffness becomes K·(1 + iη), so a resonance peak has a damping ratio ≈ η/2. Material Rayleigh damping and dampers add their own damping matrix R."
        }
        "multicore" => {
            "Chrono::Multicore runs collision detection and an iterative solver in parallel for models with many contacting rigid bodies (granular material, mixers).\n• Auto: uses it for transient models of rigid bodies, contact, kinematic joints and speed motors with at least 64 colliding bodies\n• On: forces it (the model check refuses other components)\n• Off: always uses the standard system, which also runs in parallel with OpenMP (FEA element loops, collision)"
        }
        "threads" => {
            "OpenMP threads of the Chrono system. 0: all cores for the standard system; for Chrono::Multicore, one thread per ~1250 bodies (thread synchronization costs more than it gains on small models)."
        }
        "t_end" => "End time of the transient simulation.",
        "dt" => {
            "Integration time step. Stiff contact, light FE parts and high-frequency dynamics need small steps. Implicit integrators stay stable with larger steps but damp high frequencies. You can type scientific notation (1e-6). The smallest allowed step is 1e-8 s, and negative values are rejected."
        }
        "out_dt" => "Output interval: channels and animation frames are recorded every out_dt (at least 1e-8 s).",
        "integrator" => {
            "• Euler implicit, linearized: one Newton iteration, fast, first order, Chrono's default\n• Euler implicit (Newton): Newton iterations\n• HHT-α: second order with numerical damping α = −0.2, recommended for FEA\n• Newmark\n• Fast-rotating flexible parts (rotor blades, spinning rings, deformable tires): the linearized Euler rule drops the centripetal part of a finite rotation within a step, which strains the mesh and takes spin out of it (a loss of about ½·(h·ω_n)²·(h·ω)² per step, more with stiffness-proportional damping); use HHT-α for them (a smaller step only reduces the loss: a steel ring at 20 rad/s still loses 6 % per second at h = 0.1 ms)"
        }
        "max_iters" => "Maximum Newton iterations per step (Euler implicit / HHT / Newmark).",
        "tol" => {
            "Absolute tolerance of the Newton iterations (weighted RMS of the state update). 0 = default: 1e-3 for HHT and Newmark (Chrono's own 1e-10 is never met by many finite element models, so every step would run the maximum number of iterations), 1e-6 for Euler implicit (Newton). The tolerance applies to a weighted state update, so models with very small motions need a smaller value: at 1e-2 the residual vibration of a slewing beam stops early."
        }
        "gravity" => "Gravitational acceleration vector.",
        "n_modes" => {
            "Number of modes computed by the modal analysis. For Linear buckling: number of load factors computed."
        }
        "damped_modal" => "Computes complex (damped) modes: frequencies and damping ratios ζ.",
        "modal_preload" => {
            "Computes the static equilibrium first and linearizes around it (e.g. a rotating or gravity-loaded structure)."
        }
        "static_continuation" => {
            "Load control: Newton at the full load. Arc length (Riks / Crisfield): follows the equilibrium path with the load factor λ as an unknown, through limit points and snap-through; one result frame per converged point, channel 'study / load factor'."
        }
        "arc_lambda_end" => {
            "Arc length: load factor (multiple of the applied loads and gravity) at which the path ends."
        }
        "arc_dlambda" => "Arc length: load-factor increment of the first step; sets the initial arc length.",
        "arc_steps" => "Arc length: maximum number of path steps.",
        "explicit_lumping" => {
            "Explicit integrators only (leapfrog, explicit Euler, semi-implicit Euler): replace the mass matrix by a diagonal (lumped) one, so each step needs no linear solve. Needed for FE parts with an explicit integrator. The lumping preserves the mass of every element (row-sum lumping with the diagonal scaling of Hinton-Rock-Zienkiewicz) and is exact for elements whose mass matrix is already diagonal (Euler beam, corotational Hexa 8 / Tetra 4, truss). Explicit runs need Rayleigh β and the ANCF damping set to 0: stiffness-proportional damping lowers the stable step to about 2/(β·ω²). Explicit Euler is unconditionally unstable for undamped oscillation; use leapfrog or semi-implicit Euler for FE parts, springs and joints. Not available with Chrono::Multicore."
        }
        "explicit_ck" => {
            "Penalty stiffness ck (> 0, default 1000) of the diagonal lumping, in N/m, shown as the first number of 'Lumping ck / cr'. With the mass matrix lumped there is no linear system that could solve the constraints, so Chrono applies them as penalties (parameter Ck of ChTimestepperExplicit::SetDiagonalLumpingON): ck is an absolute stiffness on every joint, weld, node-to-body attachment and partially fixed single-node support, and rotational rows act with about ck/4 N·m/rad. It must be much larger than the stiffness it holds (accuracy) and below 4·m/dt² for the smallest mass or inertia it acts on (stability), so rotational rows need a much smaller ck than translations: there is no universal value. Fully fixed nodes and node sets are exact and need no penalty. Only used with 'Diagonal lumping' on."
        }
        "explicit_cr" => {
            "Penalty damping cr (>= 0, default 0) of the diagonal lumping, in N·s/m, shown as the second number of 'Lumping ck / cr': the damping on the velocity of the constraint violation, so the constraint force is -Cᵀ(ck·C + cr·dC/dt) (parameter Cr of ChTimestepperExplicit::SetDiagonalLumpingON). 0 applies the constraint penalty without damping. A large cr reduces the stable step like stiffness-proportional damping. Only used with 'Diagonal lumping' on (Leapfrog, Explicit Euler, Semi-implicit Euler); see also ck."
        }
        "auto_stop_periodic" => {
            "Transient only: end the run early once the result channels repeat from cycle to cycle (periodic steady state). Needs a cycle period T > 0. Useful for thermal, circuit, gas and refrigerant cycles with a periodic drive."
        }
        "periodic_period" => {
            "Cycle period T [s] of the periodic drive. The run is compared over integer multiples of T; 0 keeps the automatic stop off."
        }
        "periodic_tol" => {
            "Largest relative change of the channels between two consecutive cycles that still counts as periodic (> 0, default 1e-3; a value of 1 or more accepts any run as periodic and the model check warns)."
        }
        "periodic_min_cycles" => {
            "Number of cycles that must be completed before the automatic stop may trigger (default 3)."
        }
        "restart_file" => {
            "State checkpoint (.omps) to start from. The final temperatures of heat masses, capacitor voltages, inductor currents, battery SOC, gas volume states and shaft speeds replace the initial conditions of the matching components (matched by name). Empty = fresh start."
        }
        "save_checkpoint_file" => {
            "Write the final state of a successful run to this file (conventionally named *.omps, like the restart file), so a later study can restart from it. Empty = do not save. With several cases, each case overwrites the same file: run one case to keep its state."
        }
        "static_nonlinear" => {
            "Nonlinear static analysis (Newton iterations with load steps, large displacements) instead of a single linear solve. A linear solve uses the stiffness of the undeformed state: the reaction forces and moments of supports and the section forces of beams are then the linear ones (they balance the applied loads), while the stresses are evaluated from the computed displacements."
        }
        "contact_method" => {
            "• SMC (smooth contact): penalty contact with stiffness and damping from the material (Young's modulus, restitution). The restitution entered is the restitution obtained (Hooke and Hertz; 0.01 lower limit; e below 0.135 means an overdamped contact that separates slowly), and the effective radius of curvature of curved contacts is computed from the shapes (the Hertz stiffness scales with size). Follows Coulomb friction exactly. Works with every solver and with FEA.\n• NSC (non-smooth contact): hard contact solved as a complementarity problem (ChSolverBB / APGD / PSOR, or ADMM with FEA). Robust for stacks, granular media and feeders. Coulomb friction is solved through a convexified friction cone (Anitescu-Tasora): at a sliding contact this relaxation produces a normal separation speed μ·|v_slip|. In steady sliding it only opens a gap of μ·|v_slip|·h. When sliding starts from contact, for example a ball launched sliding on a floor or a sliding body that lands, the body leaves the surface with v_n = μ·v₀/(1 + 3.5·μ²) for a solid sphere and then hops ballistically to a height v_n²/(2g): 1, 14 and 32 mm for μ = 0.05, 0.2 and 0.6 at v₀ = 3 m/s. Neither the time step nor the VI solver changes this (APGD, BB and converged PSOR give the same result). It matters when μ·v₀ is large: use SMC contact when the sliding phase must follow Coulomb's law exactly."
        }
        "collision_margin" => {
            "Safe margin of the collision shapes: the edges of hulls, cylinders and rounded shapes are rounded by it, which shrinks their supported footprint (tipping stability). 0 = automatic: each body gets 2 % of its smallest half dimension (at most 0.01 m, at least 0.1 mm). A value above 0 is applied to every body as given; the model check warns when it exceeds 5 % of the half dimension of a hull or cylinder."
        }
        "collision_envelope" => {
            "Distance at which contacts are created before the shapes touch. 0 = automatic: with NSC each body gets half of its smallest half dimension (at most 0.03 m, at least 1 mm), SMC has no envelope. A value above 0 is applied to every body as given. Long cylinders (and slender boxes next to curved shapes) collide as compounds of short segments, which keeps single-precision contact distances accurate."
        }
        "contact" => {
            "Smooth (SMC) contact: stiff contact includes the contact Jacobians in the implicit integration (stable for stiff contacts at large steps; requires a direct solver; impacts lose restitution through numerical damping at coarse steps). The normal force model is Hertz, Hooke, Flores or plain Coulomb."
        }
        "solver" => {
            "• SparseQR (default): robust with redundant constraints (vehicles, supports applied twice). The system is equilibrated and factorized by the fast sparse solver of the build (Pardiso MKL, Apple Accelerate LDLᵀ / LU or Eigen SparseLU); redundant constraint rows are found and left out first (their reactions go to the equivalent constraints), and only a matrix that stays singular (motions a static analysis leaves free) or contradicting redundant constraints are solved by the slower rank-revealing sparse QR. The run log says which was used\n• SparseLU: Eigen sparse LU of the unscaled system; a system it cannot factorize is solved by the SparseQR path instead and the run log counts them. Fast on small models, much slower than the default on large FE models when Pardiso MKL or Apple Accelerate is available\n• ADMM: handles stiffness and contacts as variational inequalities (VI)\n• Barzilai-Borwein / APGD / PSOR: iterative VI solvers for rigid and shaft systems; they let clutches, brakes and freewheels slip. In static, modal and frequency studies SparseQR replaces them (except a static analysis with NSC contact)\n• Pardiso MKL (Intel oneMKL) and MUMPS: fast multithreaded direct solvers for large FEA models, available when Chrono is built with Chrono::PardisoMKL / Chrono::MUMPS (not on Apple Silicon for MKL); otherwise SparseLU is used"
        }
        "circuit_method" => {
            "Integration method of the circuit engine, applied to every dynamic element (capacitors, inductors, transformers, machine windings). TR-BDF2 (second order, L-stable; recommended for switching converters and drives, with adaptive steps): no numerical ringing and almost no numerical energy loss. Trapezoidal (second order, no numerical damping): best for smooth or purely linear circuits (RC / RLC, AC filters, oscillators). BDF2 / Gear-2 (second order, L-stable, damps high frequencies): stiff circuits. Backward Euler (first order, strongly damping): only for robustness. After a switching event the trapezoidal and BDF2 methods restart with a TR-BDF2 step, so the restart is second order as well."
        }
        "circuit_adaptive" => {
            "Fixed step: every step has the circuit time step below (shortened only to land on sampling, switching and output instants). Adaptive: the step follows the local truncation error of the capacitor voltages and inductor currents (error estimate of the method, step rejection and a standard step-size controller) between the smallest and largest step; large steps in smooth intervals, small ones after switching events. The study step is never exceeded."
        }
        "circuit_events" => {
            "Lands time steps exactly on switching instants: PWM edges and dead-time ends are known in advance, sources with edges (pulse, PWM, step) are breakpoints, and natural commutations (diode current reaching zero, transistor channel current, comparator gates) are found by interpolating the controlling quantity and repeating the step up to the crossing. Switching is then not quantized to the step grid. Without it, switching happens on step boundaries."
        }
        "circuit_lte" => {
            "Relative and absolute tolerance of the local truncation error per step of the state variables (capacitor voltages, inductor and armature currents): error ≤ abs + rel · |state|. Smaller values give smaller steps and a more accurate waveform."
        }
        "circuit_limits" => {
            "Smallest and largest step of the adaptive control (0: automatic, 1e-4 and 8 times the circuit step)."
        }
        "circuit_step" => {
            "Circuit time step (the nominal step with adaptive control). 0 (automatic): the Run Setup step, reduced to resolve the switching period (steps per switching period below), source frequencies and the controller sampling time. The smallest allowed step is 1e-15 s (MIN_CIRCUIT_STEP)."
        }
        "sw_points" => {
            "Steps per switching period of the automatic circuit time step: switching converters take at least this many circuit steps per carrier period. Averaged converters need no resolution of the carrier."
        }
        "circuit_init" => {
            "Initial state of the transient circuit study: the initial conditions of capacitors and inductors (zero by default), or the DC operating point of the circuit (capacitors open, inductors shorted, sources at t = 0)."
        }
        "circuit_iters" => {
            "Maximum iterations per step to make the piecewise-linear switch and diode states consistent with the circuit solution, and for the DC operating point."
        }
        "circuit_tol" => {
            "Relative and absolute convergence tolerances of the switch-state / nonlinear iterations of the circuit engine."
        }
        "t_amb" => {
            "Ambient temperature of the self-heating models of resistors, inductors, motors and power devices (the lumped thermal resistances cool towards it)."
        }
        "sparse_threshold" | "circuit_sparse_threshold" => {
            "MNA unknown-count threshold at or above which the circuit engine switches from dense LU to faer sparse CSC LU with cached symbolic factorization for both real and complex matrices (default: 40)."
        }
        "continuation" | "circuit_continuation" => {
            "Enable automatic Gmin stepping → source stepping → pseudo-transient continuation fallback when direct Newton iteration fails to converge in the DC operating point (default: on)."
        }
        "step_halving" | "circuit_step_halving" => {
            "Enable Newton non-convergence state-snapshot rollback and automatic time-step halving (down to the 1e-15 s floor) during transient circuit simulation (default: on)."
        }
        "logic_vdd_default" => {
            "Default positive logic supply voltage V_DD [V] used by digital cells configured with internal nominal rails (default: 1.8 V)."
        }
        "logic_vil_frac" => {
            "Default normalized low-level input threshold V_IL / (V_DD − V_SS) for digital logic inputs (default: 0.3)."
        }
        "logic_vih_frac" => {
            "Default normalized high-level input threshold V_IH / (V_DD − V_SS) for digital logic inputs (default: 0.7)."
        }
        "chem_tol" => {
            "Relative and absolute ODE tolerances of the Cantera reactors (ignition delay, reactor time history). 0 selects the application defaults (1e-9 / 1e-15). Tighten for stiff mechanisms near ignition."
        }
        "ign_rise" => {
            "Temperature rise of the reactor that marks an ignition. The ignition delay is the time of the steepest temperature rise once the rise has been reached. Mixtures that do not reach it within the longest time leave a gap in the curve."
        }
        "flame_transport" => {
            "Transport model of the 1D flame solver: mixture-averaged (default), multicomponent (most accurate, slower and less robust) or unity Lewis number (all species diffuse like heat: fast, approximate)."
        }
        "flame_refine" => {
            "Adaptive grid refinement of the flame solver: a grid point is added where the change of a solution component between neighbours exceeds ratio × (its range), where its slope exceeds slope × (range) or its curvature exceeds curve × (range). Smaller values give finer grids and more accurate but slower flame solutions."
        }
        _ => "",
    }
}
/// Manual section with the licenses and acknowledgements.
pub const LICENSES_SECTION: &str = "Licenses and acknowledgements";

/// What applies to this program and to what it is built on (the manual section and `omp-cli licenses`): the notice,
/// the license of OpenMultiPhysics (MIT OR Apache-2.0, both texts) and `THIRD_PARTY_NOTICES.md`, embedded so that
/// every copy of the program carries them.
pub const LICENSES: &str = concat!(
    "OpenMultiPhysics is free software, licensed under the MIT License or the Apache License 2.0 (both below), at ",
    "your option. The libraries it uses keep their own licenses. ",
    "A portable package holds all license texts in its folder licenses/, with the list of its libraries in ",
    "licenses/INVENTORY.txt; in the source repository they are in licenses/ too.\n\n",
    "──── OpenMultiPhysics license ────\n\n",
    include_str!("../../LICENSE-MIT"),
    "\n",
    include_str!("../../LICENSE-APACHE"),
    "\n──── Third-party notices ────\n\n",
    include_str!("../../THIRD_PARTY_NOTICES.md"),
);

/// The user manual: (section title, text) pairs.
pub fn manual() -> Vec<(&'static str, &'static str)> {
    vec![
        (
            "Getting started",
            "Build a model from components wired together on the model map, then run it. Mechanics run on Project Chrono; circuits, heat networks, gas dynamics, chemistry and acoustics run on their own solvers.\n\nTo build and run a model:\n1. Drag components from the library onto the map, or click one and then click the map.\n2. Drag from one interface to another to connect them. Square interfaces are owners (bodies, shafts, node sets). Round interfaces are connectors (joints, springs, loads, boundary conditions). The wiring rules are in [[manual:Connection rules]].\n3. Select a component to edit its attributes. Hover the ⓘ icon next to an attribute for its meaning, and click 📖 Component documentation for the full reference.\n4. Set up the study in Run Setup ([[manual:Studies and solvers]]) and click ▶ Run (F5).\n5. Open Results ([[manual:Results]]) to see plots, FFT spectra, 3D animation, modes and spectra.\n\nTo start from a working model, click 📚 Examples in the title bar (or choose File → Example library…): the library opens in the Examples page of the home view, next to the Start and Recent pages (🏠 in the title bar; Esc returns to the model). Choose a physics, then a problem type from the menu button (the problem types are listed alphabetically with their example counts; ✕ clears the filter).\n\n## Where to go next\n\n- Editing the map: [[manual:Model map]], [[manual:Connection rules]], [[manual:Joint locations]], [[manual:Boundary conditions]]\n- Mechanics: [[manual:Geometry Editor]], [[manual:Finite element parts]], [[manual:Peridynamics]], [[manual:Contact]], [[manual:Vehicles]]\n- Circuits, magnetics, heat and gas: [[manual:Electrical circuits and drives]], [[manual:Magnetics]], [[manual:Heat transfer (lumped thermal network)]], [[manual:Gas dynamics, combustion and engines (Cantera)]], [[manual:Chemistry (Cantera)]], [[manual:Control blocks (PID)]]\n- Refrigeration, engines, fluids and acoustics: [[manual:Refrigeration and heat pumps]], [[manual:Valvetrains (cams, followers, springs, hydraulic and camless actuation)]], [[manual:CFD (lattice Boltzmann, omp-lbm)]], [[manual:Acoustics (WBM)]]\n- Look of the 3D views, figures and videos: [[manual:3D rendering]]\n- Studies on top of a model: [[manual:Optimization and DOE]], [[manual:Monte Carlo UQ]], [[manual:Measurements, calibration, efficiency maps and reports]], [[manual:FMI: FMU export and import (Co-Simulation)]]\n- Example models to open first: [[example:el_rlc_step]], [[example:th_resistor_heatsink]], [[example:cfd_cylinder_2d]]",
        ),
        (
            "Model map",
            "Wire interfaces, move components and arrange the layout on the model map. Which interfaces can be wired together is described in [[manual:Connection rules]].\n\n- Drag a component box to move it, drag the background to pan, and ⌘/Ctrl + scroll to zoom.\n- Shift + drag on the background to select the components inside a rectangle (hold ⌘/Ctrl when releasing to add them to the selection). Shift or ⌘/Ctrl + click adds a component to the selection or takes it out. Dragging one of the selected components moves them all; right-click one for Create subassembly.\n- Drag anywhere on a connection line to add a bend point. Double-click a bend point to remove it.\n- Drag an interface and release it on a side of its own box (or on another of its interfaces) to move it there. Interfaces on a side spread evenly. Right-click the component and choose Reset interface positions to undo.\n- Drag the bottom-right corner of a box to resize it. Width and height change independently.\n- Right-click a component and choose Set image… to show a PNG or JPEG of your own in the box (the model embeds it). The Map appearance section of the attribute editor does the same.\n- Right-click a component for Duplicate, Disconnect all interfaces and Delete. Right-click the empty map for Add text note and Fit view.\n- Press ⌘/Ctrl+Z to undo, ⌘/Ctrl+Shift+Z or ⌘/Ctrl+Y to redo.\n- Click 🧊 3D preview to see the assembled model, with joint and boundary-condition markers, in a window of its own.",
        ),
        (
            "Geometry Editor",
            "Shared 1D, 2D and 3D geometries live at the project level as Geometry Assets and are made in the Geometry workspace (the 'Geometry' tab of the top bar, or 'Edit geometry…' in a geometry-bound component's attribute panel). It has three stages: Design, Physics setup and Mesh. The menu next to them switches between the CAD documents and geometries of the model, makes a new document and imports files.\n\n## Decoupled component bindings\n- Components define physics, materials and solver behavior independently of shape, and bind a Geometry Asset in their Geometry selector ([[body|Rigid Body]], [[floor|Contact Floor]], [[conveyor|Conveyor Belt]], [[fe_line|FE Line]] / [[fe_shell|Shell]] / [[fe_solid|Solid Part]], [[peri_solid|Peridynamic Solid / Liquid]], [[particle_cloud|Particle Cloud]], [[granular|Granular Material]], [[ac_domain|Acoustic Fluid Domain]] / [[ac_obstacle|Obstacle]] / [[ac_block|Block]], [[cfd_domain|CFD Fluid Domain]] / [[cfd_body|Immersed Body]] / [[cfd_inlet|Gas Inlet]] / [[cfd_rotor|Rotor]], [[gas_rocket_nozzle|Rocket Nozzle]] and [[vehicle_terrain|Vehicle Terrain]]).\n- Sharing one Geometry Asset across multiple physics components keeps dimensions, regions and interfaces identical across structural, thermal, electrostatic, fluid and acoustic couplings.\n\n## Design\n- A CAD document is a parametric design: sketches with constraints and dimensions, extrude, revolve, fillet, chamfer, shell, holes, patterns, booleans, sheet metal, weldments, components and joints, with a history that can be edited at any point. Every body becomes a 3D geometry of the model and follows the design when it changes.\n- Named parameters of a design are case parameters of the model, in both directions and in SI units, so parameter sweeps and optimization studies rebuild the design.\n- Import STEP… adds the bodies of a STEP file to the design.\n- 'Edit in CAD' turns a geometry made from features into a CAD document. The components that use it, its interfaces and its materials stay.\n- Without a suitable graphics driver the design is shown but can't be edited; everything else still works.\n\n## Physics setup\n- Bodies and physics: the material of each body, whether it is fixed, and what it is simulated as (rigid body, finite element solid or shell, ...).\n- CAD joints: the joints of the design, each with an optional motor.\n- Sketches: 'Use as 2D geometry' makes the closed outline of a sketch a 2D geometry for plane, axisymmetric and shell parts. It follows the sketch.\n- 'Convert to model' adds the bodies, joints and motors as wired components to the model map. Converting again updates the map: what is there is kept, with its name and place, and what the design no longer has is removed.\n\n## Geometries made from features\n- Feature list: build 1D curves (line, arc, polyline, helix, spline, CSV points), 2D sketches and profiles (rectangle, circle, ellipse, polygon, regular polygon, NACA 4-digit airfoil, Bezier/spline sketch, shell surface import), and 3D solids (box, sphere, cylinder, cone, torus, ellipsoid, extrude, revolve), combined with Union, Subtract, Intersect, multi-region Partition, Transform, and (when OpenCASCADE is available) Fillet / Chamfer.\n- CAD and mesh imports: load STEP / IGES / BREP through OpenCASCADE (with pure-Rust SDF/CSG fallback when OpenCASCADE is absent), STL / OBJ surfaces, or pre-built Gmsh / Abaqus / TetGen volume meshes. Imported bytes are embedded in the model for portability, with Reload from disk.\n- Parametric dimensions: feature scalars and vectors accept Case Setup expressions (`[param]`; see [[manual:Studies and solvers]]) so parameter sweeps and optimization studies update geometry automatically.\n\n## Interfaces and regions (Mesh stage)\n- Interfaces: define named Face, Line, Point and Volume interfaces using topological and geometric selectors (CadFace, CadEdge, CadVertex, Tangent, TangentEdge, Plane, Box, Sphere, Nearest, Region, All). An interface on a face of a CAD body keeps to that face when the design changes. If the face is gone, the interface is marked unresolved, the model can't be run, and you can pick a new face or take the suggested nearest one. Each interface projects onto bound components as an owner interface on the model map.\n\n## Mesh (optional)\n- Meshing runs only when enabled or required by a meshed consumer (such as [[fe_line|FE Line]] / [[fe_shell|Shell]] / [[fe_solid|Solid Parts]], see [[manual:Finite element parts]]); rigid bodies, peridynamics, granular beds, analytical WBM scatterers and CFD domains use the geometry directly.\n- Mesh settings: choose dimension-matched element shapes (Seg2/Seg3; Tri3/Quad4/Quad8; Tet4/Tet10/Hex8/Hex20), element size, minimum size, growth rate and crease angle, including multi-region conforming meshes with shared interface nodes and facets.\n- Mesh options (Tri3 / Tet4 sizing, any linear element for inflation): curvature size (one element per given normal angle), proximity size (elements across a gap), grading towards re-entrant corners and edges (size ∝ r^(1 − μ/2), μ = π/α, so the energy error of the corner singularity converges at the optimal rate), all by conforming longest-edge (Rivara) bisection of the mesh; boundary-layer inflation (first height, growth, number of layers or total thickness, with a proximity stop between opposite walls) of quadrilateral / triangle / hexahedral / tetrahedral meshes on wall selectors; virtual topology (small faces merged into their neighbours, or faces merged by selectors); periodic face pairs (translation or rotation) checked on the mesh; swept hexahedral meshes of a 2D profile along a line, revolution or polyline. A quality report (aspect ratio, skewness, orthogonal quality, Jacobian ratio, warping, min / max angle and dihedral angle, with histograms) is written to the run log and returned by the mesh_geometry tool.\n- Node-level interface editing: inspect mesh quality metrics and manually add or remove nodes on any interface; overrides persist by mesh topology hash and re-snap spatially after remeshing.",
        ),
        (
            "Connection rules",
            "Wiring interfaces together decides which parts interact.\n\n- Interfaces wired together form a node. Connectors act on the node's owner.\n- Several owners in one node are welded together: fixed joints, node-to-body attachments, node welds and unit-ratio gears for shafts.\n- Joints wired to node sets act through a rigid spider frame at the set's centroid.\n- An unconnected joint interface attaches to ground. An unconnected boundary condition is an error.\n- Interfaces connect only within a domain: 3D mechanical (blue), 1D shaft (orange), vehicle systems (green), acoustic model (purple), electrical pin (red), magnetic flux (teal), control signal (grey), heat (orange-red), gas flow (cyan), CFD flow domain (blue), refrigerant line (teal) or valvetrain motion chain (tan). The one exception: a heat interface also wires to a painted connection area of a thermal FE part.\n- Components with interfaces in two domains are the bridges between physics:\n  - [[shaft_body|Shaft–Body Rotation]] / [[shaft_body_trans|Translation]] (shaft ↔ 3D body), [[gearbox|Gearbox on Housing]] and the driveline motors (shaft ↔ 3D)\n  - electrical machines ([[el_pmsm]], [[el_induction]], [[el_dc_motor]]: circuit ↔ shaft, heat, controller signal) and every electrical device with a heat interface (circuit ↔ heat); see [[manual:Electrical circuits and drives]]\n  - magnetics windings, reluctance gaps and motion links ([[mag_winding]], [[mag_reluctance]], [[mag_motion_link]]: magnetic ↔ electrical, heat, shaft, 3D body, FE part); see [[manual:Magnetics]]\n  - the engine cylinder, compressor and turbine ([[gas_cylinder]], [[gas_compressor]], [[gas_turbine]]: gas ↔ shaft / body); see [[manual:Gas dynamics, combustion and engines (Cantera)]]\n  - the refrigerant compressor and heat exchangers ([[ref_compressor]], [[ref_condenser]], [[ref_evaporator]]: refrigerant ↔ shaft / heat); see [[manual:Refrigeration and heat pumps]]\n  - CFD bodies and rotors ([[cfd_body]], [[cfd_rotor]]: flow ↔ body / heat / shaft); see [[manual:CFD (lattice Boltzmann, omp-lbm)]]\n  - The reference page of a component (and the assistant's describe_component) names its bridge interfaces.\n\nThe model check refuses connections that would create errors and explains why.",
        ),
        (
            "Joint locations",
            "Joints, motors, rotational springs, bushings and screws sit between the parts they connect, unless you set their location yourself.\n\nEach has a Location mode:\n- Auto: at the connected FE node, otherwise at the center of the overlap of the two parts, or at the body origin when the other side is ground\n- Relative to A / Relative to B: an offset in that part's frame\n- Absolute: a global point\n\nYou can give the axis as an absolute direction or in either part's frame. The attribute editor shows the resolved location. See also [[manual:Connection rules]].",
        ),
        (
            "Finite element parts",
            "[[fe_line|FE Line]], [[fe_shell|FE Shell]] and [[fe_solid|FE Solid]] parts give you every element type of Chrono's finite element module. Bind a 1D, 2D or 3D Geometry Asset to the part and open the Geometry workspace (top bar 'Geometry' tab or 'Edit geometry…') to make its geometry, interfaces and finite element mesh.\n\n## Geometry, interfaces and meshing\n- Geometry: parametric CAD documents; primitives with union / subtract / intersect / multi-region partition, 2D sketches and NACA airfoils, extrude / revolve, imported STL / OBJ surfaces, STEP / IGES / BREP through OpenCASCADE, and Gmsh / Abaqus / TetGen meshes\n- Interfaces: define named Face, Line, Point and Volume interfaces via CadFace/CadEdge/CadVertex, Tangent, TangentEdge, Plane, Box, Sphere, Nearest, Region or All selectors (with surface patch selection on imported solids and optional node-level add/remove overrides in the Mesh stage)\n- Meshing (Mesh stage): element type and order, size, minimum size and growth rate; the boundary nodes lie on the exact surface (solids) or outline (shells), sharp edges and corners are kept, and multi-region assets share conforming nodes and facets across region boundaries. Hexahedra come from a uniform core with a layer to the surface (an extra element layer at curved edges, so up to about half more elements on curved parts); parts thinner than about two element sizes are refused with the reason, and features of one or two elements fall back to a reported jagged boundary (use tetrahedra or a smaller size). Hexahedra of an imported solid follow its surface patches like the faces of a primitive, so its sharp edges and corners are kept; patches much smaller than the element (below about 0.75 element sizes across) are joined to their neighbours. Meshing runs on a worker thread in the Geometry Editor; the mesh options (sizing by curvature / proximity / corner singularity, boundary-layer inflation, virtual topology, periodic pairs) and the mesh quality report are described under [[manual:Geometry Editor]]\n\n## Materials and connections\n- Materials: isotropic and orthotropic elasticity (continuum, Reissner, Kirchhoff and absolute nodal coordinate formulation (ANCF) materials) with Rayleigh α / β damping; Rayleigh beam sections with rotary inertia; lumped Cosserat plasticity for isogeometric analysis (IGA) beams; J2 / Drucker-Prager plasticity for ANCF 3813_9 bricks; thermal and electrostatic continua; multiphysics materials\n- FE-specific connections: node welds, node-to-body links, node-to-face ties between non-matching meshes, slope clamps for ANCF nodes, IGA beam sleeves, pressures, nodal loads, thermal loads and supports\n- Modal reduction (optional; see [[manual:Studies and solvers]])\n\n## Shell notes\n- Unstructured meshes of curved outlines pair triangles into quadrilaterals, which keeps Reissner shells free of locking on curved edges.\n- BST shells (Kirchhoff triangles without rotational coordinates): a fixed support with fixed rotations clamps their boundary edges, one without them leaves the edges free to rotate (simply supported). Their triangle meshes are split along parallel diagonals (alternating diagonals have soft bending modes for this element).\n- Large FE models solve fast with the default solver, also with redundant constraints (e.g. two supports fixing the same direction of a node). A model with unsupported motions falls back to sparse QR (small models; the run log names the free motion) or, above 6000 unknowns, stops with an error that names it: add the missing support.",
        ),
        (
            "Peridynamics",
            "[[peri_solid|Peridynamic Solid / Liquid]] components are meshless: they seed particles on a lattice inside the bound 3D Geometry Asset ([[manual:Geometry Editor]]) that bond to their neighbours within a horizon.\n\n- Bond-based, implicit bond-based and state-based linear elastic solids crack when bonds exceed their critical stretch. The ‘broken bond fraction’ channel tracks the damage.\n- Springy media and liquids are also available.\n- Surface particles collide with bodies, floors and FE parts (see [[manual:Contact]]).\n- Wire a [[fixed_support|Fixed Support]] to the region interface (or a Geometry Asset interface) to clamp the particles inside it.\n- The gravity of the Run Setup acts on the particles unless 'Gravity (self weight)' is off.\n- Stability limits resemble those of explicit time integration: stiff matter needs small time steps.",
        ),
        (
            "Contact",
            "Contact lets rigid bodies and FE parts touch each other. You switch it on per part.\n\n## Where contact is enabled\n- Rigid bodies take part in contact when Contact is on (the Contact group of the body). Mesh bodies collide with their triangle surface.\n- FE parts get a contact surface in their Contact group: surface mesh (faces of solids and shells, mesh–mesh contact), node cloud (spheres at the nodes) or segments (beams and cables).\n\n## Smooth contact (SMC)\n- By default contact uses the smooth penalty model (SMC). Run Setup selects the force model (Hertz, Hooke, Flores, plain Coulomb) and stiff contact (contact Jacobians in the implicit integration; direct solvers only).\n- The restitution of a smooth contact is the restitution obtained (Hooke, Hertz; $e$ below 0.135 gives an overdamped contact that separates slowly), and the Hertz stiffness follows the radii of curvature of the shapes.\n\n## Non-smooth contact (NSC)\n- Run Setup can switch to non-smooth contact (NSC); see [[manual:Studies and solvers]].\n- Non-smooth contact relaxes Coulomb friction (convexified cone): a body that slides into contact, or lands sliding, leaves the surface with the normal velocity\n\n$$ v_n = \\frac{\\mu\\,v_0}{1 + 3.5\\,\\mu^2} $$ {#eq:nsc_hop}\n\n(solid sphere) and hops; use smooth contact when the sliding phase must follow Coulomb's law exactly.\n\n## Rolling and spinning friction\n\nThe Contact group of rigid bodies, floors, particle clouds, granular beds and FE contact surfaces has the coefficients μ_r (rolling) and μ_s (spinning), both lengths in m (0 = off). They limit the resistance torque to coefficient × normal force, so a sphere of radius $R$ rolling on a plane decelerates at\n\n$$ a = \\frac{5\\,\\mu_r\\,g}{7\\,R} $$ {#eq:rolling_decel}\n\nand comes to rest. A contact pair uses the smaller coefficient of its two surfaces: set it on both.\n\n## FE parts, light parts and statistics\n- FE parts in contact (also the multiphysics solids) use a lumped mass automatically and take the restitution from their Contact group.\n- Light parts need a soft contact Young's modulus (1e5–1e6 Pa) or small time steps.\n- Contact statistics: an [[energy_probe|Energy Monitor]] reports the number of contacts, the deepest penetration and the largest and summed normal contact force of the whole model; a body has its own contact count, resultant contact force and torque.",
        ),
        (
            "Boundary conditions",
            "Objects never carry supports or loads in their attributes. Instead, wire one of these components to the body, beam end, face or connection area it acts on:\n\n- [[fixed_support|Fixed supports]]\n- Imposed motions ([[prescribed_motion]])\n- [[force|Forces and moments]]\n- [[pressure|Pressures]]\n- Temperatures, heat fluxes, convection, radiation and heat sources ([[temperature_bc]], [[heat_flux_bc]], [[convection_bc]], [[radiation_bc]], [[heat_source]])\n- Potentials ([[voltage_bc]])\n\nType each time history in, or import it from a CSV / TXT file.",
        ),
        (
            "Studies and solvers",
            "Run Setup chooses what the model computes and how.\n\n## Study, integrator and solver\n- Study: transient, static, modal, steady state (frequency domain), or DC sweep (circuits)\n- Time step, integrator and linear solver\n- Contact method (see [[manual:Contact]]): SMC (smooth penalty contact, works with any solver, with stiff contact and force model options) or NSC (non-smooth complementarity contact, needs ChSolverBB / APGD / PSOR, or ADMM with FEA), plus the collision envelope and margin\n\n## Equations of motion\n\nThe multibody and FE parts of a model form one differential-algebraic system of Chrono, in the standard form\n\n$$ M\\,\\dot{v} + \\Phi_q^T \\lambda = f(q, v, t), \\quad v = \\dot{q}, \\quad \\Phi(q, t) = 0 $$ {#eq:dae}\n\nwith the mass matrix $M$, the generalized coordinates $q$, the constraint equations $\\Phi$ (joints, supports) and their Lagrange multipliers $\\lambda$. The time integrator advances it by the time step $h$: Euler implicit (linearized with one Newton iteration, first order, Chrono's default; or with full Newton iterations), HHT-α (second order, numerical damping $\\alpha = -0.2$, recommended for FEA) or Newmark. The linear solver then solves for the state update and the multipliers.\n\n## Solver notes\n- The multithreaded sparse direct solver is Intel oneMKL Pardiso where available and Apple Accelerate's sparse QR on Apple Silicon.\n- Direct solvers treat clutch, brake and freewheel limits as locked. For slipping power-train elements (rigid systems only), use ChSolverBB / APGD / PSOR.\n- Wheeled vehicles need SparseQR. Tracked vehicles run fastest with SparseLU.\n\n## Settings by physics\n\nRun Setup shows only the settings of the physics on your model map:\n- Circuits ([[manual:Electrical circuits and drives]]) add the circuit engine settings (integration method, fixed or adaptive step, locating of switching instants, time step down to 1e-15 s, steps per switching period, tolerances, ambient temperature, sparse_threshold for faer sparse LU, dc_op continuation, Newton step-halving, and default logic rail thresholds)\n- Magnetics ([[manual:Magnetics]]) run in Static (magnetostatics), Transient (MQS), and Steady State (time-harmonic MQS)\n- Chemistry components ([[manual:Chemistry (Cantera)]]) add the Cantera numerics\n- Mechanical parts add the Chrono integrator, solver, gravity and contact settings (contact only with parts that can touch)\n\n## Cases and parallel runs\n\nTo run variants of a model, open Case Setup. It turns any numeric attribute into a parameter with one value per case; the same parameters are what [[manual:Optimization and DOE]] and [[manual:Monte Carlo UQ]] vary.\n\n- Active cases run in parallel: up to the smaller of the number of cases and the number of cores run at once (with a fixed Threads value, cores / threads), and an automatic OpenMP thread count is shared among the running cases.\n- Models with a CFD domain ([[cfd_domain|CFD Fluid Domain]]) run their cases one after another when they share one compute device; with two or more physical GPUs (deduplicated across runtimes such as CUDA and wgpu when unset, preferring CUDA) cases with disjoint device sets run at the same time (the log of the first case lists the plan; OMP_CFD_DEVICES=0,1 picks the pool, and each domain's 'devices' attribute e.g. '0,1' reserves its sub-domain device set, serializing cases whose device sets overlap or use intra-GPU sub-domains like '0,0').\n- Set the environment variable OMP_MAX_PARALLEL_CASES=N to change the limit (1 = serial).\n- The wall time of a case includes the contention of the others, and with an automatic thread count a case can differ from a serial run in the last digits.",
        ),
        (
            "Results",
            "Results open in their own view, with a channel tree on the left and a tab for each kind of result.\n\n## Result views\n- Plots: channels grouped by unit, with cases overlaid and an FFT option; in every spectrum view (Plots FFT, Spectra, Audio) the orders option draws lines at the multiples of a fundamental frequency or rpm (every n-th order, a chosen number) and can show the frequency axis in orders\n- Plot axes: over the axis below or left of a plot, scroll across it to zoom, scroll along it to pan, or drag along it to scale only that axis (zero stays in view)\n- Animation: 3D animation colored by displacement, stress, temperature or a scalar field; CFD domains with their bodies, rotors and probes, slices, isosurfaces or point clouds, streamlines, arrows and tracer particles in the whole fluid volume\n- Modes: mode tables and mode-shape animation (the animation bars have an Export… menu for PNG frames, GIF and MP4; harmonic, field-phase and mode animations export one cycle in a chosen number of images)\n- Spectra and Fields: acoustic spectra and fields ([[manual:Acoustics (WBM)]])\n- Summary and Log: summary tables and the run log\n- Vehicle ([[manual:Vehicles]]): plan view of a vehicle (wheel loads, tire forces, steer angles, suspension travel, drive and brake torque) with a dashboard, path inset and quantities grouped by subsystem and wheel\n- Engine: for transient runs with [[gas_cylinder|Engine Cylinder]] components ([[manual:Gas dynamics, combustion and engines (Cantera)]]): the p–V diagram (with a log–log option); pressure, temperature, heat release rate, burned fraction with CA10/50/90 and valve lifts over the crank angle; indicated torque and speed over time; IMEP and peak pressure per cycle; and a table per cylinder (IMEP, work, power, efficiencies, peak pressure, CA10/50/90). Pick the cylinders and the cycle in the tree\n- Flow, Circuit, Motor, Mechanics, Thermal, Curves and Audio: views for models that produce those results. In the Flow view, engine cylinders are drawn to scale with their gas on its own color range, valve openings tint the port channels and the present stroke is labelled; click a cylinder to plot its quantities. Components with a known geometry, such as a rocket nozzle or a duct with a varying cross-section, are drawn to scale inside their box (switch 'Shaped components' between to scale and schematic); the detail view (button, or double-click the component) shows one of them alone at full size with equal scaling in x and r, labelled stations and a read-out\n\n## Number format\n\nNumbers on screen have at most two decimals; values below 0.01 or from 1e5 use scientific notation, and times show in s, ms, µs or ns\n\n## System diagnostics\n\nAn [[energy_probe|Energy Monitor]] adds channels for Newton iterations per step (implicit integrators), iterative solver iterations and residual, wall time per step, the real-time factor (wall time / simulated time), the largest joint constraint violation of all links, the deepest contact penetration and the largest and summed normal contact force. The run log summarizes the iteration counts, residual and mean real-time factor, and warns when the joints have drifted apart (largest violation above 1e-3 of the model size at the end of the run). Every joint has a ‘constraint violation’ channel (the norm of its constraint residual) and every body a ‘number of contacts’ channel.\n\n## Saving results\n\nTo keep results, choose File → Save with results…, which stores the model and its results in one .ompr file. File → Open… reads it back.",
        ),
        (
            "3D rendering",
            "3D views (model preview, results animation, CFD and magnetics fields) draw with a render preset. The preset dropdown and the ⚙ button are at the top right of every 3D view; the status line below them shows the preset, the tracing tier, the geometry path, the samples per pixel and the frame time.\n\n## Presets\n- Raster (default): shaded surfaces with slices, isosurfaces, arrows and point clouds, drawn on the GPU. It has no settings.\n- Enhanced: ray-traced shadows, ambient occlusion and reflections with a denoiser. It stays interactive.\n- Path traced: progressive path tracing with soft shadows, reflections and refraction. The image refines while the camera rests and stops at the maximum samples per pixel.\n- Offline: the same path tracer with 16 path vertices and 256 samples per pixel by default, for final images. It is a choice of the render export and of omp-cli render, not of the live view.\n\nEnhanced and Path traced need a graphics adapter with compute shaders; the Raster preset works without. When the traced path fails, the view draws with the raster and says why in orange. Clicking a component still selects it with every preset; with a traced preset the hover read-out of flow and field values is off. Labels, legends, value tags and axes are never traced.\n\n## Settings (⚙)\n- adaptive quality: holds the target frame time (33 ms by default) while the camera moves by lowering the resolution and the samples, then refines at rest\n- resolution scale and max samples per pixel (256 by default)\n- denoise, shadows, ambient occlusion and reflections\n- colors: data (legend colors, shaded, the default), flat (legend colors, unshaded) or cinematic (AgX tone curve with an exposure in EV)\n- environment (see below)\n\nThe settings are remembered for your user (render_live.json in the configuration folder), not per model. The volume of a result is not remembered.\n\n## Colors\nIn the data modes the path tracer looks the field value up in the colormap of the legend at every hit, so the colors follow the legend. Cinematic colors are not calibrated to the legend; use them for figures of models without a field.\n\n## Environment\nEnhanced and Path traced take their light from the environment: Default (the key light and sky of the viewer), Studio, one of four bundled HDR images (studio, overcast sky, clear noon sky with sun, industrial workshop; CC0 maps from Poly Haven), or your own equirectangular .hdr or .exr file (z up). Intensity scales the light, rotation turns the image about the vertical axis, sun switches the sun peak or key light on and off, and the ground is none, a gray plane, or a shadow catcher that shows only the shadows over the background. The Raster preset ignores the environment.\n\n## Volumes and liquids\nThe CFD and magnetics panels have a volume rendering checkbox. With Enhanced or Path traced the chosen quantity is drawn as a translucent volume: speed, vorticity, Q criterion, temperature, pressure or a species of a CFD domain, or |B|, |H| or |J| of a 3D magnetics result. The colormap, the value range (automatic from percentiles or fixed), the opacity curve (drag the points, double-click to add one, right-click to remove one) and an opacity scale are editable, and the volume can cast shadows. The free surface of a liquid domain is drawn as water (refraction index 1.333, absorption of pure water). The Raster preset shows the slices, isosurfaces and point clouds of the panel instead.\n\n## Materials\nThe materials editor (Materials in the title bar) sets the looks the path tracer uses: color, metallic, roughness, opacity, transmission (glass, water, plastics) with an index of refraction (presets for glass, water, PMMA, polycarbonate and diamond), emission, and texture maps (base color, normal, roughness / metallic, opacity). The UV mapping is Auto (the UVs of the mesh when there are any, otherwise triplanar), Triplanar (tile size in meters) or Mesh UVs (only for meshes that carry UVs). A preview sphere, traced with the path tracer, shows the result. Texture paths inside the model folder are stored relative to it.\n\n## Exporting images and videos\nIn the animation tab, Export… → Render export… opens the render export: preset, size (1080p, 1440p, 4K or custom), samples per pixel or a time per frame, colors, environment, format (PNG, 16-bit PNG, or OpenEXR with albedo, normal, depth and field-value layers), the frames (current, all, a range), the camera (current view, orbit around the model, keyframes you add from the view, or follow a body), a video (GIF needs nothing; MP4 needs ffmpeg) and the OIDN denoiser. It runs in the background with progress, an estimate and Cancel, and writes a JSON file with the render details next to every image. The screen capture export of the same menu stays available.\n\nOIDN (Intel Open Image Denoise, Apache-2.0) is optional and not part of the program: omp-cli oidn-install downloads it (about 50 MB) into your configuration folder, and omp-cli info shows whether it is found.\n\n## Other formats\n- Export results as glb (glTF 2.0 binary, with transmission, index of refraction, emission and textures of the materials), as html3d (an offline WebGL2 viewer), or as usda (animated OpenUSD for Omniverse, Blender or Houdini; omp-cli export-usd).\n- omp-cli render writes the same images and videos without a window, and the assistant can call render_view and render_animation ([[manual:AI assistant and MCP]]).\n\n## If something does not work\nomp-cli render-caps lists the graphics adapters, the geometry path (mesh shaders, compute, or CPU) and the tracing tier (hardware ray queries or compute BVH) the renderer would use. OMP_RENDER_NO_RQ=1 turns hardware ray queries off and OMP_RENDER_NO_MS=1 turns mesh shaders off (the compute paths are used instead). OMP_SOFTWARE_3D=1 or OMP_RASTER=cpu makes the raster use the software rasterizer. A volume larger than OMP_RENDER_VOLUME_MB (512 MiB by default) is rendered at a lower resolution, with a warning. The user manual (omp/README.md, 3D rendering) has the details.",
        ),
        (
            "Vehicles",
            "Vehicle components simulate wheeled and tracked vehicles on terrain.\n\n- Wheeled ([[vehicle_wheeled]]): 19 predefined models, or JSON vehicles ([[vehicle_json]])\n- Tracked ([[vehicle_tracked]]): M113 and Marder\n- [[vehicle_terrain|Terrains]]: rigid, mesh, height-map and SCM deformable soil\n- [[vehicle_driver|Drivers]]: open loop, path follower and data file\n\nThe chassis is an ordinary [[body|body]] owner: wire payloads and other parts to it. Predefined models are drawn with Chrono's own visualization meshes.\n\n## Aerodynamic drag\n\nSet the drag coefficient Cd (0 = off), frontal area and air density of a vehicle for the chassis force\n\n$$ F_D = \\frac{1}{2}\\,\\rho\\,C_d\\,A\\,v^2 $$ {#eq:veh_drag}\n\nagainst the forward speed $v$; the vehicle then has an ‘aerodynamic drag force’ channel.\n\n## Further channels\n\n- chassis roll and pitch rate\n- tire camber angle and deflection of every wheel\n- the torque converter of an automatic transmission (slippage = 1 − output / input speed, input and output torque, output speed)\n- the maximum track shoe tension of each track of a tracked vehicle\n- on SCM deformable soil, the soil sinkage under each wheel (channels of the terrain component)",
        ),
        (
            "Acoustics (WBM)",
            "The [[wbm_acoustics|Acoustics (WBM)]] component computes steady-state sound fields with the wave based method (WBM), swept over frequency.\n\n## Sources\n\nIt works from one of these sources:\n- The sound radiated by a vibrating rigid body or FE solid (its simulated velocity is Fourier transformed)\n- An acoustic model built on the map: an [[ac_domain|Acoustic Fluid Domain]] with [[ac_obstacle|obstacles]] (shaped by bound 2D/3D Geometry Assets, including boolean cut-outs), [[ac_block|blocks]], [[ac_wall|walls]] (wired to projected face/edge interfaces on a domain, obstacle or block), [[ac_source|point sources]], an incident [[ac_plane_wave|plane wave]] and [[ac_mic|microphones]], all wired to its boundaries interface, with the analysis wired to it as well\n- A WBM application model or file\n\n## Frequencies\n- Transient study: the analysis component sets its own range, and a Fourier window (start time; rectangular or Hann)\n- Frequency-domain study: the analysis runs at exactly the study's sweep frequencies. Static and modal studies use the same sweep.\n- Run an acoustic-only model as a frequency-domain study.\n\n## Excitations\n\nIn a transient study, the vibrating-surface velocity, source strength or plane-wave amplitude of map-built acoustic components can be the Fourier transform of a time history or of any output channel of the run (for example a body velocity or a load). This gives amplitude and phase per frequency.\n\n## Results\n- Sound pressure level (SPL) at microphones\n- Radiated power\n- 3D pressure fields on cut planes and surfaces at every analysis frequency, in the Fields tab",
        ),
        (
            "Electrical circuits and drives",
            "Components named El. … (kinds el_*) build electrical circuits, power electronics, analog/mixed-signal ICs, digital logic, and electric drives. A built-in pure-Rust circuit engine (modified nodal analysis with dense LU below sparse_threshold and faer CSC sparse LU at or above it) simulates them, and you can couple them to mechanical shafts, thermal networks ([[manual:Heat transfer (lumped thermal network)]]), and magnetic networks/domains ([[manual:Magnetics]]).\n\n## Wiring\n- Wire pins (red) together to form a circuit node. The node connected to an [[el_ground|Electrical Ground]] is 0 V.\n- Signal interfaces (grey) connect a controller to its converter (‘cmd’) and to the machine it measures (‘meas’ ↔ ‘sense’), or bridge ADC/DAC/logic signals.\n- Shaft interfaces (orange) of motors and solenoids connect to mechanical shafts. The optional ‘housing’ interface takes the reaction of the torque/force on the body that carries it (attribute ‘Shaft axis in the housing frame’); unwired, the reaction goes to ground.\n\n## Components\n- **Passive & saturable magnetics:** [[el_resistor|resistor]] (optionally an NTC thermistor with the constant B), [[el_capacitor|capacitor]], [[el_inductor|inductor]], [[el_coupled_inductors|coupled inductors]], [[el_transformer|transformers]], [[el_saturable_inductor|Saturable Inductor]] (Smooth L(i), Core B–H, or monotone PCHIP ψ(i) table with Steinmetz/eddy core loss), and [[el_solenoid|Solenoid Actuator]] (analytic reluctance or 2D ψ(i,x)/F(i,x) LUT, co-energy force, internal plunger stop dynamics or Shaft coupling)\n- **Energy and transducers:** [[el_battery|Battery]] (equivalent circuit with OCV(SOC), series resistance, RC pairs, state of charge and heat), [[el_peltier|Thermoelectric Module]] (Peltier cooler or generator between a ‘cold’ and a ‘hot’ heat interface), [[el_pv|Photovoltaic Module]] (single-diode model fitted to the datasheet, irradiance as a function of time, cell temperature from the heat interface), [[el_thermostat|Thermostat / Thermal Switch]] (a resistance switched with hysteresis by the temperature of the node on its ‘heat’ interface), [[el_voice_coil|Voice Coil]] (loudspeaker driver, shaker, linear actuator: R_e, L_e, Bl, M_ms, R_ms, K_ms; ‘shaft’ interface to a translational shaft; with the diaphragm area S_d its ‘volume velocity’ channel is the source of an acoustic model)\n- **Sources:** independent ([[el_vsource|voltage]], [[el_isource|current]]) and controlled sources (DC, sine, pulse, PWM, any time function)\n- **Power semiconductors:** [[el_diode|diodes]] (piecewise linear V_f + r_d or temperature-coupled exponential Shockley with R_s, C_j0, τ_t), [[el_switch|switch]], power [[el_mosfet|MOSFET]] and [[el_igbt|IGBT]] with clean-room generic presets, Foster thermal impedance, and optional omp-device/v1 open JSON import (plus the optional standalone scripts/import_tdb.py utility)\n- **Transistors (clean-room compact models):** 4-terminal NMOS and PMOS ([[el_nmos]], [[el_pmos]]; EKV v2.6 channel, body effect, DIBL, velocity saturation, Ward–Dutton charges, overlap/junction capacitances, self-heating) and NPN/PNP BJTs ([[el_npn]], [[el_pnp]]; Gummel–Poon / Ebers–Moll transport currents, Early/Kirk effects, ohmic resistances, depletion/transit charges, temperature scaling), with omp-device/v1 JSON import\n- **Analog, digital & mixed-signal ICs:** Op-Amp ([[el_opamp]], single-pole slew-rate-limited macromodel), Comparator ([[el_comparator]], hysteresis + push-pull/open-drain), Schmitt Trigger ([[el_schmitt]]), Logic Gate ([[el_gate]]: NOT, BUF, AND, NAND, OR, NOR, XOR, XNOR, MUX2, TRI with asymmetric t_pLH/t_pHL and rail pins), D Flip-Flop ([[el_dff]], async/sync reset, set, setup/hold violation tracking), D Latch ([[el_dlatch]]), Clock Generator ([[el_clock]]), Digital Pattern Source ([[el_pattern]]), N-bit ADC ([[el_adc]]), N-bit DAC ([[el_dac]]), plus built-in CMOS standard-cell subassemblies (cmos_inv, cmos_nand2, cmos_nor2, cmos_tg, cmos_sram6t, cmos_dff, cmos_ha, cmos_fa)\n- **Converters:** [[el_half_bridge|half bridge]], [[el_hbridge|H-bridge]] and [[el_inverter3|three-phase inverter]] (averaged or switching model; carrier PWM with SPWM, SVPWM or DPWM; dead time)\n- **Machines and drives:** [[el_dc_motor|DC motor]], [[el_pmsm|permanent-magnet synchronous motor (PMSM)]], [[el_induction|induction motor]], and [[el_foc|FOC]], [[el_vhz|V/Hz]] and [[el_dc_ctrl|DC drive]] controllers\n- **Measurement:** voltmeters, ammeters and [[el_zprobe|impedance probes]]\n- **Converter controllers:** sampled-data controllers for the active front end ([[el_afe_ctrl]]) and the dual active bridge ([[el_dab_ctrl]]) read the DC link voltages and set the duty ratios or the phase shift; the converters must use the switching model. See the DAB power-transfer law below.\n\n## Dual active bridge power transfer\n\nThe DAB controller turns the output current command of its voltage loop into the phase shift $D$ (fraction of a half period) of the secondary bridge relative to the primary bridge through the power-transfer law\n\n$$ I_2 = \\frac{n\\,V_1\\,D\\,(1 - D)}{2\\,f\\,L} $$ {#eq:dab}\n\nwith the turns ratio $n$, the primary-side link voltage $V_1$, the switching frequency $f$ and the total series (leakage) inductance $L$ referred to the primary winding. The maximum power transfer is at $D = \\frac{1}{2}$; a larger request is limited (channel 'phase shift demand / limit' ≥ 1).\n\n## Studies & numerics\n\nThe settings are in Run Setup ([[manual:Studies and solvers]]).\n\n- Transient: TR-BDF2 (default), trapezoidal, BDF2, or backward Euler integration down to a 1e-15 s minimum step (MIN_CIRCUIT_STEP), with adaptive LTE control, switching-event location, and Newton snapshot rollback + step-halving (step_halving).\n- Static: DC operating point (capacitors open, inductors shorted) with Gmin → source stepping → pseudo-transient continuation fallback (continuation).\n- DC sweep: 1D linear/logarithmic parametric sweeps and nested 2D parameter families (Curves tab).\n- Steady State: AC small-signal sweep around the DC operating point; impedance probes give |Z| and phase.\n\n## Electro-mechanical coupling and self-heating\n\nWiring a motor or solenoid shaft interface to a Chrono shaft advances the circuit inside every Run Setup step; without a connection, built-in rotor/plunger mechanics apply. Self-heating resistors, inductors, motors, transistors, op-amps, and logic cells couple losses and temperatures through their heat interface or lumped thermal / Foster models.\n\n## Examples\n- RC / RLC step response and RLC AC sweep ([[example:el_rlc_step]], [[example:el_rlc_ac]])\n- Heater, motor and inductor self-heating ([[example:el_heater_selfheating]])\n- Buck and boost converters with losses ([[example:el_buck]], [[example:el_boost]])\n- Three-phase inverter, bridge rectifier, and EV DC fast charger (AFE + DAB; [[example:el_ev_charger]])\n- Induction motor V/Hz, PMSM FOC, and DC motor drives ([[example:el_induction_vhz]], [[example:el_pmsm_foc]])",
        ),
        (
            "Magnetics",
            "Components named Magnetic … (kinds mag_*) model 0D reluctance networks and 2D planar, 2D axisymmetric, and 3D magnetic finite-element domains with coupled electrical ([[manual:Electrical circuits and drives]]), thermal ([[manual:Heat transfer (lumped thermal network)]]), and Chrono mechanical physics.\n\n## Tier 0 — 0D Reluctance Networks (MMNA)\n- Modified Magnetic Nodal Analysis (MMNA) over magnetic scalar potential nodes U [A·turns] and winding branch equations.\n- Components: Magnetic Reference ([[mag_ground]], U = 0; required on every connected 0D island), Winding / MMF Source ([[mag_mmf]]: electrical winding p/n coupled implicitly via Thevenin companion matrix to el_* circuits ([[manual:Electrical circuits and drives]]), or imposed MMF/current), Air Gap / Reluctance ([[mag_reluctance]]: geometry or direct R, Square-pole / McLyman / Carter fringing, mech/shaft gap modulation with virtual-work force/torque, Eq. (@eq:reluctance_force)), Saturable Magnetic Core ([[mag_core]]: C¹ Fritsch–Carlson PCHIP B(H) presets or custom curve, lamination stacking factor, Steinmetz / iGSE / Bertotti core loss or scalar Jiles–Atherton hysteresis ODE), Permanent Magnet ([[mag_pm]]: Norton recoil model with B_r(T), H_cJ(T) and demagnetization check), and Flux / Field Probe ([[mag_flux_probe]]: zero-MMF-drop Φ, B, dΦ/dt, signal output).\n- 0D reluctance nodes and FE domain pins must not be mixed on the same magnetic node.\n\nThe force of a gap with flux $\\Phi$ and reluctance $R(x)$ follows from virtual work:\n\n$$ F = -\\frac{1}{2}\\,\\Phi^2\\,\\frac{dR}{dx} $$ {#eq:reluctance_force}\n\n## Tier 1 — 2D Planar & Axisymmetric FEM\n- [[mag_domain_2d]]: 2D planar magnetic vector potential A_z (Tri3 / Tri6, nonlinear Newton–Raphson with SPD differential reluctivity and Armijo line search, Magnetostatic, Time-harmonic MQS, Transient MQS, Dirichlet A=0 or Kelvin far-field Robin BC). Assumes translational symmetry over depth L_eff (end-winding fields neglected unless R_end / L_end are set on [[mag_winding]]).\n- [[mag_domain_axi]]: 2D axisymmetric singularity-free modified flux u = r·A_φ on meridional (r ≥ 0, z) meshes (Tri3 / Tri6 with L'Hôpital axis B_z on Tri6).\n- Sliding-band motion: fixed-topology circular and linear air-gap mortar coupling ([[mag_motion_link]] with sliding_band enabled) eliminates remeshing sawtooth noise in torque/force waveforms.\n- Force and torque extraction: Arkkio air-gap torque, Maxwell Stress Tensor (MST), Coulomb–Eggs virtual work, and distributed nodal Maxwell/Lorentz forces mapped onto structural FE parts.\n\n## Tier 2 — 3D FEM & Biot–Savart\n- [[mag_domain_3d]] on Tet4 / Tet10 meshes supports two solver families:\n  - Scalar potential (φ_m / reduced φ_r / coupled two-potential φ_m–φ_r) with analytic/semi-analytic Biot–Savart source fields (Hanson–Hirshman straight segments, elliptic-integral circular loops, coaxial solenoids, rectangular coil blocks).\n  - Edge elements (H(curl) A–V Whitney 1-forms on Tet4) with tree-cotree gauge and/or regularization, solenoidal coil currents, Magnetostatic, Time-harmonic MQS, and Transient MQS.\n\n## Shared FE components & couplings\n- FE Winding / Coil ([[mag_winding]]): stranded or solid massive conductor assigned to mesh regions (or 3D Biot–Savart primitives), coupled to el_* electrical pins or i_src(t) and exporting copper + eddy losses to heat.\n- FE Permanent Magnet Region ([[mag_magnet]]): uniform, radial, or Halbach magnetization patterns with temperature-dependent B_r(T) and H_cJ(T) and demagnetization margin tracking.\n- Magnetic–Mechanical Motion Link ([[mag_motion_link]]): couples moving regions to Chrono rigid bodies, shafts, or FE parts.\n- Spatial Field Probe ([[mag_field_probe]]): samples B_x, B_y, B_z, |B|, |H|, J_z and A_z at a point and feeds ctl_pid. A_z is the out-of-plane vector potential [Wb/m] in 2D planar domains and the flux function r·A_φ [Wb] in axisymmetric domains; it is not defined in 3D domains (model-check error).\n\n## Assumptions\n\nMQS formulations neglect displacement current $\\partial D/\\partial t$ (valid when dimensions are much smaller than the electromagnetic wavelength).",
        ),
        (
            "Heat transfer (lumped thermal network)",
            "Components named Heat … (kinds th_*) model heat paths without finite elements. Their heat interfaces (orange) carry heat.\n\n## Thermal nodes\n- Heat interfaces wired together form a thermal node (temperatures in kelvin).\n- A [[th_mass|Thermal Mass]] gives the node a heat capacity (C, or mass × specific heat).\n- A [[th_temperature|Fixed Temperature]] holds the node at T(t), for example ambient or a cold plate.\n- A [[th_heat_source|Heat Flow Source]] feeds P(t) into the node.\n- Nodes without a mass are in steady heat balance.\n\nA node with a Thermal Mass obeys the heat balance\n\n$$ C\\,\\frac{dT}{dt} = \\sum_k Q_k $$ {#eq:thermal_node}\n\nwhere $Q_k$ are the heat flows of the paths wired to it; a node without a mass has $\\sum_k Q_k = 0$.\n\n## Heat paths\n- [[th_conduction|Conduction]]: thermal resistance R, conductance G, or k·A/L\n- [[th_heat_pipe|Heat Pipe / Vapor Chamber]]: high conductance inside its operating range, limited to a capillary heat flow\n- [[th_pump|Coolant Pump / Fan]] (shaft): a coolant stream whose flow follows the speed of a Chrono shaft (affinity laws) and that loads the shaft\n- [[th_convection|Convection]]: h·A to the node on ‘fluid’, or to a fluid temperature T_f(t) with ‘fluid’ open\n- [[th_radiation|Radiation]]: ε·F·σ·A·(T⁴ − T_env⁴) to the node on ‘env’, or to T_env(t)\n- [[th_s2s_enclosure|S2S Enclosure]]: view-factor based exchange between several surfaces and the environment (gray-diffuse radiosity, solar load with shading)\n\nWith $G = 1/R$, the fluid temperature $T_f$ and the environment temperature $T_{env}$, the heat flows from a node at $T$ (or from node 1 to node 2) are\n\n$$ Q_{cond} = G\\,(T_1 - T_2) = \\frac{k\\,A}{L}\\,(T_1 - T_2) $$ {#eq:conduction}\n\n$$ Q_{conv} = h\\,A\\,(T - T_f) $$ {#eq:convection}\n\n$$ Q_{rad} = \\epsilon\\,F\\,\\sigma\\,A\\,(T^4 - T_{env}^4) $$ {#eq:radiation}\n\nThe pump of a coolant loop follows the affinity laws (flow proportional to the shaft speed, shaft power to its cube; see [[th_pump]]).\n\n## Circuit components\n\nResistors, inductors, diodes, MOSFETs, IGBTs, motors, batteries, thermoelectric modules and voice coils have a heat interface (see [[manual:Electrical circuits and drives]]); a Thermostat senses the node on its heat interface. Gas volumes, combustors, pipes and engine cylinders have heat interfaces too (the wall takes the node's temperature and its heat flows into it; see [[manual:Gas dynamics, combustion and engines (Cantera)]]). When you wire it, their losses flow into that node and their temperature (the case temperature for power devices) comes from it. With the self-heating model on, their heat capacity joins the node.\n\n## FE coupling\n\nWire a heat interface to a painted surface (connection area) of a multiphysics thermal or thermo-elastic [[fe_solid|FE Solid Part]] ([[manual:Finite element parts]]). The surface becomes a node whose temperature is the area-weighted mean of its faces.\n- Conduction, convection and radiation to it act as heat loads on the faces, using the temperature of the other end (convection with h = G/A)\n- Heat sources and circuit losses act as a heat flux P/A\n- A Fixed Temperature fixes the surface nodes\n- A Conduction between two painted surfaces couples two FE parts\n\n## Time stepping\n- One data exchange per Run Setup step (staggered): FE loads use the network temperatures from the start of the step. The network then takes a backward Euler step with the new FE surface temperatures and the losses of the step. Newton iterations linearize radiation.\n- Static study: steady state of a network without FE coupling.\n\n## Results\n- Channels: temperatures of masses and sources, heat flows and end temperatures of the paths, heat absorbed by fixed temperatures\n- Metrics: peak temperatures and average heat flows\n\n## Control\n\nA Thermostat / Thermal Switch (circuit library) opens or closes a heater with a hysteresis band from the node temperature on its heat interface. The [[ctl_pid|PID Controller]] (see [[manual:Control blocks (PID)]]) measures any channel, such as a node temperature, and drives a Heat Flow Source, a pump speed, a Fixed Temperature or an electrical source.\n\n## Examples\n\n- [[example:th_resistor_heatsink]]\n- [[example:th_room_thermostat]]\n- [[example:th_s2s_parallel_plates]]",
        ),
        (
            "Gas dynamics, combustion and engines (Cantera)",
            "Components named Gas … (kinds gas_*) form a network of gas volumes, pipes and flow elements that runs in the Transient study, co-simulated with Chrono, and is analysed as a plane-wave acoustic network in the Steady State (frequency-domain) study. Gas interfaces (cyan) carry pressure, temperature, velocity and the species composition of the mechanism chosen in the Gas Setup.\n\n## Building blocks\n- [[gas_setup|Gas Setup]]: the Cantera mechanism (gri30, h2o2, air, any YAML file), ambient state, CFL number and chemistry settings. One per model.\n- [[gas_volume|Volume / Plenum]], [[gas_combustor|Combustor]] and [[gas_ambient|Ambient / Open End]]: the nodes of the network. Two volumes cannot be wired together directly; join them with a pipe, orifice or valve. Ambient is the reservoir at the open ends (and their acoustic radiation impedance).\n- [[gas_pipe|Pipe / Duct]] and the [[gas_muffler|muffler]], [[gas_helmholtz|Helmholtz]] and [[gas_quarter_wave|quarter-wave]] builders: quasi-1D finite volumes for the compressible Euler equations (HLLC, MUSCL) with friction, bend losses and wall heat transfer. Unconnected pipe ends are closed (the model check warns about open ends). Volumes, pipes and engine cylinders have a ‘heat’ interface: wired to a node of the thermal network ([[manual:Heat transfer (lumped thermal network)]]), the wall takes that node's temperature and its heat flows into it.\n- [[gas_orifice|Orifice]], [[gas_valve|Valve]] (time function or cam over the crank angle), [[gas_nozzle|Nozzle]] (thrust on a Chrono body), [[gas_compressor|Turbo Compressor]] and [[gas_turbine|Turbine]] (shaft power on a Chrono shaft), Injector, Acoustic Source, Microphone.\n- [[gas_cylinder|Engine Cylinder]]: slider-crank volume with valves, Wiebe or kinetic combustion, injection and wall heat transfer; its crank interface goes to a Chrono shaft and its piston interface to a piston body. The valve lift can come from a simulated valvetrain (see [[manual:Valvetrains (cams, followers, springs, hydraulic and camless actuation)]]). [[gas_throttle|Throttle]], [[gas_fuel_injector|Fuel Injector]], [[gas_spark_plug|Spark Plug]] and [[gas_ecu|ECU]] are wired on their signal interfaces. The optional ‘housing’ interface of the Engine Cylinder, Turbo Compressor and Turbine takes the reaction of the shaft torque on the body that carries them (attribute ‘housing axis’); unwired, it goes to ground. Cylinder channels include the indicated efficiency (per fuel supplied and per energy released) and the wall heat loss.\n\n## Chemistry per component\n\nFrozen, equilibrium, detailed Cantera kinetics or a global one-step rate (see also [[manual:Chemistry (Cantera)]]). A Static or Modal study ignores gas components (the model check warns). Results: pressure, temperature, mass flow, species, engine torque, IMEP and microphone SPL channels, and the Flow tab.\n\nDetailed kinetics need a build with Cantera (the model check warns, and the global one-step model is used instead).\n\n## Examples\n\n- [[example:gas_shock_tube]]\n- [[example:gas_engine_single]]\n- [[example:gas_muffler_tl]]",
        ),
        (
            "Chemistry (Cantera)",
            "Components named Chem … (kinds chem_*) are stand-alone chemistry, mixture and transport studies in the spirit of Cantera's examples. Each carries its own mixture (mechanism, fuel–air at an equivalence ratio, air, burned products or explicit fractions; temperature, pressure) and runs on its own: a model of chem_* components needs no Chrono system and ignores the study type, and it combines only with heat transfer components ([[manual:Heat transfer (lumped thermal network)]]): the Reactor Time History has a 'heat' interface that wires to a thermal node (the model then runs as a Transient study).\n\n- [[chem_equilibrium|Equilibrium Sweep]]: HP (adiabatic flame temperature), TP (composition at a state) and UV (constant-volume explosion) equilibria versus equivalence ratio, temperature or pressure.\n- [[chem_properties|Mixture Properties]] and [[chem_transport|Transport Properties]] versus temperature, frozen or at equilibrium.\n- [[chem_ignition|Ignition Delay]]: constant-volume or constant-pressure auto-ignition delay versus temperature (Arrhenius plot) with the apparent activation energy.\n- [[chem_flame|Laminar Flame Speed]]: a free premixed 1D flame versus equivalence ratio, temperature or pressure.\n- [[chem_reactor|Reactor Time History]]: a constant-pressure or constant-volume reactor, adiabatic or with wall heat exchange $h\\,A\\,(T_{wall} - T)$ (channels wall heat flow and wall temperature); wired to a thermal node through its 'heat' interface, the node is the wall and gains the heat the gas loses (Transient study, with the study step). Channels include the mole (X_) and mass (Y_) fractions of the chosen species and the heat release rate; the ignition time is a metric. The Pathways tab of the Chemistry results shows the reaction paths of an element between species at the ignition, the peak heat release and the end.\n\nSweeps give x–y curves (Curves tab); the reactor gives time histories (Plots tab). The numerics (tolerances, ignition rise, flame grid) are in Run Setup ([[manual:Studies and solvers]]).\n\n## Examples\n\n- [[example:chem_flame_speed]]\n- [[example:chem_reactor_h2]]\n- [[example:chem_ignition_arrhenius]]",
        ),
        (
            "Control blocks (PID)",
            "The [[ctl_pid|PID Controller]] (kind ctl_pid) crosses physics domains and has no interfaces. It names a measured channel ('Component | channel', as listed in the Plots tab, for example 'Cabin | temperature'), a setpoint (a function of time) and a driven input ('Component | attribute'), and computes the output\n\n$$ u = b + K_p\\,e + K_i \\int e\\,dt - K_d\\,\\frac{dy}{dt} $$ {#eq:pid}\n\nonce per Run Setup step (or per sampling time), with the bias $b$, the error $e$ and the measurement $y$, and with output limits and anti-windup (zero-order hold over the step; the integral adds K_i·e·h over the actual sample interval h, the derivative is a backward difference of the measurement with an optional filter time constant, so K_i and K_d do not depend on the step). Direct action: e = setpoint − measurement (a heater); reverse action: measurement − setpoint (a cooler or pump).\n\n## Driven inputs\n\nThe driven input is one of:\n- [[th_heat_source|Heat Flow Source]] | P (heat flow, W)\n- [[th_flow|Coolant Flow]] | speed (pump speed fraction)\n- [[th_temperature|Fixed Temperature]] | T (K)\n- [[el_vsource|Voltage Source]] | dc (V)\n- [[el_isource|Current Source]] | dc (A)\n- [[th_convection|Convection]] | h (film coefficient, W/(m²·K), between lumped nodes: fan speed control)\n- [[ref_compressor|Refrigerant Compressor]] | rpm (compressor speed, drive ‘Speed over time’)\n- [[ref_valve|Expansion Valve]] | opening (fraction of the design flow area, 0–5; dynamic loop, thermostatic or high-pressure valve: superheat control)\n- Orifice / Throttle | open (0–1), Valve | f (0–1, Time function), Throttle Body | pos (%, Position over time)\n- [[el_foc|FOC Controller]] | ref (rpm or N·m), [[el_dc_ctrl|DC Drive Controller]] | ref (rpm), [[el_vhz|V/Hz Controller]] | f_ref (Hz)\n- [[motor_rot|Rotary Motor]] | fn (rad/s in Speed control, N·m in Torque control), [[motor_lin|Linear Actuator]] | fn (m/s in Speed control, N in Force control), [[motor_speed|Speed Motor]] | speed (rad/s), [[torque_source|Torque Source]] | torque and [[applied_torque|Applied Torque]] | torque (N·m)\n\nThe output limits u_min / u_max clamp every target and the integral stops at a limit (anti-windup). Anything else, Angle / Position control of a motor included, is a model error that lists these.\n\n## Below the output minimum\n\n- 'Hold minimum' (the default) keeps the output at u_min.\n- 'Switch off' models a machine that cannot run slower than its minimum speed (an inverter compressor, a pump or fan drive): when the unclamped demand falls below u_min minus the switch-off margin (and the machine has run for the minimum on time) the output becomes the off value (0), and when the demand has recovered to u_min plus the restart margin (and the minimum off time has passed) the machine restarts, with a restart margin of 0 exactly at u_min. The margins make the hysteresis (together divided by K_p in units of the error); the model check warns when margins and minimum times are all 0, because the output may then switch at every sample. The integral is not reset at the restart and cannot wind down while the demand is below the switch-off level (it keeps integrating when the error calls for more output); inside the hysteresis band it integrates in both directions, so over a cycle the error integrates to zero and the controlled quantity oscillates around the setpoint. A compressor commanded to 0 rpm stops exactly like a thermostat-driven one.\n\n## Channels\n\nThe block's channels are the setpoint, measurement, error, output, integral term and enabled (1 running, 0 switched off). A measured value or setpoint that is not finite holds the output and is reported once in the run log.",
        ),
        (
            "Refrigeration and heat pumps",
            "Components named Refrigerant … and the heat exchangers, valves and vessels of the refrigeration library (kinds ref_*) build vapor-compression cycles with real refrigerants and phase change. Refrigerant interfaces (teal) carry the flow.\n\n## Fluid properties\n\nTwo property sources, both tabulated once per fluid:\n\n- Cantera's pure-fluid equations of state (liquidvapor.yaml) for R-134a, R-744 (CO2, also transcritical), R-718 (water), R-50 (methane) and the cryogens R-728 (nitrogen), R-732 (oxygen) and R-702 (hydrogen).\n- The built-in Helmholtz-energy library (reference equations of state with CoolProp's coefficients, no extra library needed) for R-290 (propane), R-600a (isobutane), R-32, R-1234yf, R-1234ze(E), R-717 (ammonia), R-410A (pseudo-pure), R-1233zd(E) and R-1336mzz(Z) (high-temperature heat pumps), and R-134a, R-744 and R-718 from their reference equations (Tillner-Roth, Span-Wagner, IAPWS-95).\n  - The blends R-454B and R-454C (R-32/R-1234yf, zeotropic: temperature glide of about 1.5 K and 5-8 K), R-513A (R-1234yf/R-134a) and R-515B (R-1234ze(E)/R-227ea) from a multi-fluid mixture model (Kunz & Wagner form with CoolProp's binary parameters) at fixed composition.\n\n## Blends and temperature glide\n\nFor a blend the two-phase temperature rises with quality at constant pressure; its saturation (evaporating, condensing) temperatures are dew points, the condenser subcooling is measured below the bubble point, and loops with a blend report the evaporating and condensing bubble points and the valve outlet (evaporator inlet) temperature too.\n\n## A loop\n- A [[ref_compressor|Refrigerant Compressor]] owns the loop and sets its refrigerant. Wire its 'out' through the high-side elements ([[ref_condenser|Condenser / Gas Cooler]], [[ref_receiver|Liquid Receiver]], the hot side of an [[ref_ihx|Internal Heat Exchanger]]) to exactly one [[ref_valve|Expansion Valve]], then through the low-side elements ([[ref_evaporator|Evaporators]], [[ref_accumulator|Suction Accumulator]], the cold side of the Internal Heat Exchanger) back to its 'in'. Every 'out' goes to one 'in': loops do not branch.\n- Compressor: mass flow (@eq:comp_flow) with constant or clearance volumetric efficiency, power (@eq:comp_power), part of it lost by the shell. Drive: speed over time, a thermostat on a heat node ('sensor' interface: cut-in / cut-out), or a Chrono shaft ('shaft' interface: motor, engine belt), which it loads with its torque.\n- Condenser / Gas Cooler and Evaporator: marched in segments along the refrigerant path with ε-NTU per segment, so the desuperheating, two-phase and subcooled / superheated zones follow from the conductance UA (two-phase) and its single-phase factor. The secondary side is an air or water stream (cross, counter or parallel flow, with a fan / pump speed) entering at the temperature of the thermal node wired to 'heat', or a wall at that temperature (cold plate, cascade exchanger). With the interface open, a temperature function is used.\n- Expansion Valve: thermostatic (superheat at the evaporator outlet), fixed orifice / capillary tube (C_d·A), or high-pressure control (transcritical CO2). A [[ctl_pid|PID Controller]] can drive the opening in the dynamic loop (see [[manual:Control blocks (PID)]]).\n\n## Compressor equations\n\nWith the suction density $\\rho_{suction}$, the displacement $V_d$, the speed $n$, the volumetric efficiency $\\eta_v$, the isentropic efficiency $\\eta_{is}$, the suction enthalpy $h_1$ and the isentropic discharge enthalpy $h_{2s}$:\n\n$$ \\dot{m} = \\eta_v\\,\\rho_{suction}\\,V_d\\,n $$ {#eq:comp_flow}\n\n$$ P = \\dot{m}\\,\\frac{h_{2s} - h_1}{\\eta_{is}} $$ {#eq:comp_power}\n\n## Closures of the steady cycle\n\nThe low pressure follows from the valve (superheat or orifice flow) or a suction accumulator (saturated vapor); the high pressure from a liquid receiver (saturated liquid), a high-pressure control valve, or the compressor's setting: condenser outlet subcooling, or the refrigerant charge in the heat exchanger volumes (Zivi void fraction).\n\n## Transient study, dynamic model (the default; compressor attribute 'Transient model')\n- Every heat exchanger cell and every vessel stores refrigerant mass and energy (the balances of Cantera's Reactor for a pure fluid, with the tabulated properties; two-phase exchanger cells use the Zivi void fraction; receivers pass on liquid and accumulators vapor while they hold some). The wall heat capacity of each component follows the refrigerant temperature.\n- Pressure drops: each exchanger and vessel has a rated drop Δp at a rated mass flow and density, scaling with ṁ²/ρ at the local density. A rated flow or density of 0 takes the value of the design cycle. Cantera has no viscosity data for these refrigerants, so friction is not computed from tube geometry.\n- Expansion devices: a fixed orifice or capillary stays open (flow either way); thermostatic and high-pressure valves have a PI controller (the thermostatic one with a sensor lag) and close to their bleed area when the compressor stops. A stopped compressor is tight unless a leak area is set.\n- So the pressures equalize over time after a stop, the refrigerant migrates to the cold parts, and a start pulls the pressures apart again; heat is still exchanged while the compressor stands. The total charge is conserved.\n- Sizing: the steady cycle at the inputs of t = 0 and the design speed (thermostat 'on' speed, static shaft speed, or the speed function) gives the charge (unless set directly), the valve flow area and the rated flows and densities. Initial state: at rest (default) or running.\n- Time integration: implicit with adaptive internal steps no longer than 'Largest internal time step'.\n\nThe pressure drop of an exchanger or vessel scales with the mass flow and the local density as\n\n$$ \\Delta p = \\Delta p_{rated}\\,\\frac{\\dot{m}^2 / \\rho}{\\dot{m}_{rated}^2 / \\rho_{rated}} $$ {#eq:ref_dp}\n\n## Quasi-steady model (also always the Static study)\n\nAt every Run Setup step the cycle is solved by a Newton method (both pressures, the suction enthalpy and the internal heat exchanger duties) at the current secondary temperatures and compressor speed, warm-started from the last step. Pressure drops are neglected, the pressures equalize at once when a compressor stops, and the dynamics come from the thermal masses and shafts only. In the Static study the loops and the thermal network are iterated to a common steady state.\n\nIn both models the heat flows go to the thermal network ([[manual:Heat transfer (lumped thermal network)]]) with their conductance (implicit coupling) and the torque to the shaft.\n\n## Cascades\n\nTwo loops share a [[th_mass|Thermal Mass]], the cascade heat exchanger, through 'Wall' secondary sides of the low-stage condenser and the high-stage evaporator.\n\n## Results\n\nChannels of every element (pressures, saturation temperatures, superheat, subcooling, quality, heat flows, mass flow, power, torque, COP; the dynamic model adds the total charge, inlet and outlet pressures and pressure drops, the valve opening, and the liquid level and mass of vessels), run metrics (mean COP, energies, duty cycle; or the operating point of a Static study), and in the Curves tab the p–h and T–s diagrams of the last running state of every loop with the saturation dome. The Cantera refrigerants need a build with Cantera; the fluids of the built-in Helmholtz library work in every build.\n\n## Gravity\n\nComponents of different 'Elevation' have the static head of the refrigerant between them (liquid columns, risers, thermosiphons) in the dynamic Transient model; switch it off with 'Gravity (static head)' on the compressor.\n\n## Examples\n\n- [[example:ref_fridge_r134a]]\n- [[example:ref_co2_heat_pump]]\n- [[example:ref_cascade_freezer]]\n- [[example:ref_r454b_heat_pump_glide]]\n- [[example:ref_heat_pump_pid]]",
        ),
        (
            "Valvetrains (cams, followers, springs, hydraulic and camless actuation)",
            "Components named [[vt_cam|Cam]], [[vt_tappet|Tappet / Follower]], [[vt_pushrod|Pushrod]], [[vt_rocker|Rocker Arm]], [[vt_desmo|Desmodromic Closing Arm]], [[vt_hydraulic|Hydraulic Lost-Motion Link]], [[vt_valve|Poppet Valve]], [[vt_spring|Valve Spring]] and [[vt_actuator|Camless Valve Actuator]] (kinds vt_*) build the valvetrain of an engine as a lumped-parameter dynamic model. Valvetrain interfaces (tan) carry the motion chain.\n\n## Chains\n- Spring-closed valve (overhead cam, direct acting): Cam 'follower' → Tappet 'in' / 'out' → Valve 'in'; Valve Spring 'valve' → Valve 'spring' (several springs act in parallel). Finger follower: Cam → Rocker Arm → Valve. Overhead valve: Cam → Tappet → Pushrod → Rocker Arm → Valve. One cam may feed several chains, and a rocker or tappet several valves (bridges, siamesed ports).\n- Desmodromic valve: a second Cam (the closing cam) → Desmodromic Closing Arm → Valve 'close'. The closing arm acts on the valve in the closing direction through a collar with a clearance, so the lift is bounded from above by r·(arm position) + clearance; the profile of the closing cam is that bound (e.g. the opening lift plus the clearance, divided by the ratio of the arm). Springs are optional.\n- Hydraulic lost motion (variable valve actuation): … → Hydraulic Lost-Motion Link → Valve (or → Rocker). A solenoid spill valve closes the oil chamber between two cam angles: only inside that window does the valve follow the cam; early opening of the spill valve closes the valve early, the check valve refills the chamber.\n- Camless: Camless Valve Actuator 'valve' → Valve 'actuator' with the valve spring closing it; the supply and drain spool valves switch at crank angles.\n\n## Dynamics of the chain\n\nEach part moves along its own coordinate $x$ (positive in the opening direction of the valve). Masses obey\n\n$$ m\\,\\frac{d^2 x}{dt^2} = \\sum F $$ {#eq:vt_mass}\n\nand a unilateral link carries\n\n$$ F = k\\,\\delta + c\\,\\dot{\\delta} \\ge 0, \\quad \\delta = x_{source} - x_{part} - x_{lash} $$ {#eq:vt_link}\n\nso the part leaves the cam when the spring cannot follow it: float, bounce and loss of contact appear in the results.\n\n- A rocker of ratio $r = l_{out}/l_{in}$ turns motion $x$ into $r\\,x$ and forces $F$ into $F/r$ (virtual work); its inertia $J$ acts as the reduced mass $J/l_{in}^2$.\n- The cam is a prescribed lift $h(\\varphi)$ over the cam angle $\\varphi$, tabulated with its derivatives: the cam load on the camshaft is the generalized force $-F\\,dh/d\\varphi$, applied as a torque on the Chrono shaft wired to the cam ('ratio' cam revolutions per shaft revolution), or the camshaft turns at a speed function.\n- The work of the valve forces over a revolution closes the power balance of the shaft.\n\n## Cam profiles\n\nPolynomial 3-4-5 and 4-5-6-7 (zero jerk), polydyne, cycloidal and harmonic flanks with a quintic clearance ramp (lift, nose, flank angles, ramp height and duration), or a measured lift table / data file with a periodic spline and optional smoothing. The results list the profile lift, velocity, acceleration and jerk (Curves tab), the smallest radius of curvature and the undercut check for the follower (flat, crowned or roller), the pressure angle, and the Hertz line-contact stress of the contact force. The kinematic float speed (cam rpm at which the spring can no longer hold the rigid train on the cam, $\\omega^2 = F_{spring}/(m_{eff}\\,|x″|)$) is reported as a metric: the compliance of pushrods and rockers lowers the real float speed.\n\n## Results\n\nChannels of every part (lift, velocity, acceleration, contact forces, clearance, lash adjuster extension, pushrod compression and buckling load ratio, oil chamber pressures, actuator pressure and force), the valve lift against the kinematic lift, the seating velocity, the bounce count and the cam separation (float), the spring force, the camshaft load torque; run metrics for the same, and curves of the valve lift and forces over the cam angle. The valvetrain sub-steps inside every Run Setup step (the contact stiffnesses make natural frequencies of 10⁴…10⁵ rad/s: sub-step 0.1/ω_max and at most 0.04° of cam rotation, symplectic Euler). Use the Transient study ([[manual:Studies and solvers]]).\n\n## Engine coupling\n\nWire the 'lift' interface of a [[vt_valve|Poppet Valve]] to the 'intake_valve' or 'exhaust_valve' interface of an [[gas_cylinder|Engine Cylinder]] ([[manual:Gas dynamics, combustion and engines (Cantera)]]): the simulated lift then sets the valve flow area, the cylinder-to-port gas pressure difference loads the valve head with $F_{\\text{close}} = (p_{\\text{cyl}} - p_{\\text{port}})\\,A_{\\text{head}}$ (opposing opening, added to any prescribed `gas_force` function; disable via `gas_pressure_load`), and a Chrono shaft wired to both the cylinder crank and the cam (ratio 0.5 for a four-stroke) shares one angle. Set the valve timing attributes of the cylinder to the opening and closing angles of the simulated lift for the compression reference.\n\n## Examples\n\n- [[example:vt_ohv_pushrod]]\n- [[example:vt_desmodromic]]\n- [[example:vt_hydraulic_vva]]\n- [[example:vt_engine_cylinder]]",
        ),
        (
            "CFD (lattice Boltzmann, omp-lbm)",
            "Components named CFD … (kinds cfd_*) simulate fluid flow with the pure-Rust lattice Boltzmann engine (`omp-lbm` on CubeCL wgpu/Metal/Vulkan/DX12 and optional CUDA driver runtime). A [[cfd_domain|CFD Fluid Domain]] is a box of fluid (2D in the x–y plane, or 3D) whose bounds come from its bound Geometry Asset; the bodies, rotors and probes in it are wired to its objects interface (blue).\n\n## Components\n- [[cfd_domain|CFD Fluid Domain]]: bounds from its Geometry Asset, resolution (cells along the longest side), fluid (air, water, custom), free stream U∞(t) and its direction, far-field / periodic / no-slip faces, optional heat transfer with buoyancy (or a passive temperature field without buoyancy), transported species (up to 16 mass fractions of the Gas Setup's mechanism; frozen, or burned in every cell by global one-step reactions per fuel ('Reactions in the flow': Westbrook–Dryer or Cantera-calibrated rates, heat into the fluid temperature, for low heat release since the lattice keeps a constant density); 8 bytes per cell of device memory and about a fifth of the lattice's work per LBM step each), and the resolution of the field frames. The CFD result view chooses the plane it shows: the stored plane, or an x, y or z plane anywhere in the box, cut from the volume output. Wire a body to 'follow' and the box moves with it, so the far field sees its flight speed.\n- [[cfd_body|CFD Immersed Body]]: either the shape of the wired rigid body or FE part, or its own bound 2D/3D Geometry Asset as a moving or fixed boundary. The fluid force and torque act on the wired body; its heat interface exchanges heat with the thermal network ([[manual:Heat transfer (lumped thermal network)]]; forced-convection correlation with the local flow speed, or the resolved temperature field).\n- [[cfd_rotor|CFD Rotor / Propeller]]: blades of constant pitch spun by the shaft wired to it (motor, power train). The aerodynamic torque loads the shaft, the thrust acts on the mount body. Channels: thrust, torque, power, C_T, C_P, J, propulsive efficiency (0 at static thrust), figure of merit and power loading T/P, and the tonal rotor noise (loading and thickness noise of the blade passing harmonics from compact FW-H sources, optional floor reflection) at a microphone.\n- [[cfd_inlet|CFD Gas Inlet]]: an opening on a face of the box (wired directly to a projected face/edge interface on the domain's Geometry Asset or specified by face/position) that feeds in the gas of a gas network ([[manual:Gas dynamics, combustion and engines (Cantera)]]) wired to its 'gas' interface (mass, sensible enthalpy and species conserved), or a given flow, temperature and composition. The lattice fluid keeps the constant density of the domain, so a hot jet enters with its mass flow: its velocity is ṁ/(ρ·A) with the density of the fluid, not of the hot gas, which is right for the mixed-out flow downstream but not for the jet core. Give the domain a temperature field to carry the enthalpy.\n- The rotor's 'acoustic' interface wired to an [[ac_domain|Acoustic Fluid Domain]] makes it the tonal source of a wave based (WBM) model ([[manual:Acoustics (WBM)]]) built on the map (Transient study, Acoustics (WBM) mode 'Acoustic model built on the map'): one solve per blade passing harmonic, results per tone; the run stops when a model would need more memory than OMP_WBM_MAX_GB (default 16 GB). The Audio tab gets the rotor's tones as one synthesized track (the signed blade angle is integrated, so a rotor that reverses has no click), and with two rotors or more also their coherent sum at one combined microphone (the centroid of the rotors' microphones), with channels 'sound pressure (all rotors)', 'SPL BPFm (all rotors)' and 'tonal OASPL (all rotors)'.\n- [[cfd_probe|CFD Flow Probe]]: velocity, pressure, its fluctuation, temperature and the species fractions Y and X at a point.\n\n## Heat of bodies\n\nThe heat a body with correlation heat transfer takes from its thermal node enters the fluid next to it (the temperature field of the domain), so bodies downstream see the warmed fluid.\n\n## Coupling\n\nOne exchange per Run Setup step. Body poses and shaft speeds go to the lattice, the lattice runs over the step (several LBM steps), and the mean forces, torques and heat flows of the step go back to Chrono and the thermal network. Sound pressure channels (rotor tones, probe fluctuations) can be played in the Audio tab and used as sources of an acoustic model ('Study output channel').\n\n## Gravity\n\nThe gravity of the Run Setup acts on the fluid (domain attribute 'Gravity', on by default): immersed bodies and FE parts get the buoyancy of the displaced fluid (channels 'buoyancy x, y, z'), correlation heat transfer includes natural convection, and with heat transfer on the warm fluid rises. Pressures are relative to the hydrostatic pressure. Switch 'Gravity' off on a single body for walls, ducts and other solids the fluid does not surround. A 2D flow has no thermal buoyancy across its plane (use a gravity in x–y). A fluid that carries its weight on the lattice (free surface, or coupled particles in a box closed along gravity) holds the hydrostatic pressure itself: its pressures are absolute up to the reference, and a probe pair's 'pressure difference' does not add the hydrostatic part again.\n\n## Startup ramp\n\nA flow switched on at once sends a pressure wave of about $\\rho\\,c\\,U$ through the box (ten times the stagnation pressure and more at the lattice Mach numbers), which the far-field faces reflect for many acoustic transits. The domain attribute 'Startup ramp time' (`t_ramp`, $t_{ramp}$) brings the flow up smoothly instead:\n- Ramped: the far field, the initial flow ('Start with the free stream'), the speed rpm(t) of a [[cfd_rotor|CFD Rotor / Propeller]] without a shaft, the fan pressure rise of a porous / fan zone ([[cfd_body|CFD Immersed Body]]) and the own mass flow of a [[cfd_inlet|CFD Gas Inlet]] that does not start from zero. Each follows the quintic smooth step $s(x) = 10x^3 - 15x^4 + 6x^5$, $x = t/t_{ramp}$.\n- The fluid starts at rest and gets the uniform force $\\rho\\,U_\\infty\\,\\mathrm{d}s/\\mathrm{d}t$ of the acceleration, like a wind tunnel that spins up, so the pressure rises without overshoot.\n- Not ramped: a free stream U∞(t) or an inlet flow that already starts from zero (it is its own ramp), an inlet fed by a gas network (the network's flow, so both domains exchange the same mass), a rotor driven by a shaft, and the motion of bodies. Liquid under a floating hull or an overhang starts with the hydrostatic pressure of the open liquid at the same height.\n- −1 (default): automatic, one acoustic transit of the longest side, $t_{ramp} = \\sqrt{3}\\,N\\,\\Delta t$ with $N$ cells along it, at most a tenth of the run. With 'Parabolic inlet / pressure outlet' faces on an axis it is two periods of the lowest acoustic mode of that axis, eight transits, $t_{ramp} = 8\\sqrt{3}\\,N\\,\\Delta t = 2 \\cdot 4L/c_s$ (the longest rule that applies): a channel with a velocity inlet and a pressure outlet reflects sound at both ends, and its lowest acoustic mode is a quarter wave with the period $4L/c_s$, which a faster start excites (the smooth step of one period still carries about half of its amplitude, two periods a few percent). The run log names the rule and the value, and says so when the tenth of the run shortens it. 0: impulsive start (earlier versions); the model check warns on a channel.\n- After the ramp the flow is that of the impulsive start delayed by about half the ramp; take mean values after a few ramp times. Force coefficients keep the full free stream as their reference, so they are meaningful only after the ramp (during it the fluid is slower, and the accelerating stream adds the added-mass force of its acceleration to fixed bodies).\n- A fluid that carries its weight on the lattice also starts in hydrostatic equilibrium, so a tank or a settling bed does not ring at the start.\n- With surface tension (free surface, $\\sigma > 0$) every connected liquid region starts at the Young–Laplace pressure of its surface, $\\Delta p = \\sigma\\,\\bar\\kappa$: $2\\sigma/R$ for a 3D drop, $\\sigma/R$ for a 2D (cylindrical) one, negative for the liquid around a bubble. $\\bar\\kappa$ comes from the radius of the enclosed volume when the surface is a closed sphere or circle (a 'Sphere / circle' [[cfd_liquid|CFD Liquid Region]]), otherwise from the mean height-function curvature of the surface (the free-surface step's method). A free drop is then uniform, a drop on a wall gets the hydrostatic profile plus $\\sigma\\bar\\kappa$, a flat pool nothing; so a drop at rest does not ring at $\\sigma\\kappa$. Independent of 'Startup ramp time'.\n\n## Numerics and lattice units\n\nThe cell size $\\Delta x$ is the box's longest side over the cell count. The LBM time step $\\Delta t$ follows from the reference speed $U_{ref}$ (largest flow or blade-tip speed) and the lattice velocity $u_{lat}$ (≤ 0.15):\n\n$$ \\Delta t = u_{lat}\\,\\frac{\\Delta x}{U_{ref}} $$ {#eq:lbm_dt}\n\nThe kinematic viscosity $\\nu$ of the fluid sets the relaxation time $\\tau$ of the single-relaxation-time lattice through the lattice viscosity $\\nu_{lat}$, with the lattice speed of sound $c_s^2 = 1/3$ (in lattice units):\n\n$$ \\nu_{lat} = \\nu\\,\\frac{\\Delta t}{\\Delta x^2}, \\qquad \\nu = c_s^2\\,(\\tau - \\tfrac{1}{2})\\,\\frac{\\Delta x^2}{\\Delta t} $$ {#eq:lbm_nu}\n\nso that\n\n$$ \\tau = 3\\,\\nu_{lat} + \\frac{1}{2} $$ {#eq:lbm_tau}\n\nThe run log warns when $\\tau > 1.2$ (the walls of the single-relaxation-time lattice lose accuracy: wall shear and drag too low, about −13 % at $\\tau = 1.5$; a smaller lattice velocity helps, $\\tau \\approx 0.93$ is best) and, in 2D, when $\\tau - 1/2$ is below 0.01 (no subgrid model: use more cells or a smaller reference speed).\n\n3D uses FP16S storage and the Smagorinsky–Lilly LES model, 2D uses FP32. A 2D lattice is one cell deep: its loads are per unit depth times the z size of the box. CFD runs in the Transient study only.\n\n## Requirements\n\nThe `omp-lbm` helper executable (`cargo build --release -p lbm --bin omp-lbm`, or `lib/lbm` in packaged builds) and a compute device (wgpu GPU/software adapter or CUDA driver runtime). 'omp-cli cfd-devices' lists the devices and 'omp-cli info --require-lbm' verifies helper availability.\n\n## Results\n\nThe CFD tab shows the flow field of each domain (speed, velocity components, pressure, vorticity, temperature, and the species fractions and mixture molar mass; the Animation tab draws the same quantities) with the solids, velocity arrows, probes and the loads over time.\n\n## Animation of CFD domains\n\nThe Animation tab draws every domain in 3D with the rest of the model (tree: CFD domains): the box outline, its bodies, rotors (an actuator disk as its hub, rim and blade lines) and probes at their poses; any number of slices (the output plane at full resolution, or x, y, z planes anywhere across the box), each with its own quantity, smooth-shaded at a chosen resolution with a read-out under the pointer; an isosurface (colored by another quantity) or a point cloud of a quantity in the whole volume; and streamlines, velocity arrows and tracer particles throughout the volume (seeded at the upstream face or in the whole box). The volume comes from the domain's 'Volume output': the box box-filtered to about that many blocks at every result frame (3D; a 2D lattice is its own volume).\n\n## Wall accuracy and speed regime\n\n'Precise walls' (domain, on by default) places the wall of every voxelized solid at its true position inside the cell (interpolated bounce-back of Bouzidi, Firdaouss and Lallemand, Phys. Fluids 13, 2001): at 20 cells across a cylinder the drag error is about 1.1 % instead of about 2.8 % with staircase walls. Each body and rotor has 'Wall' (Domain setting, Precise, Voxel staircase); the domain switch off forces every object to the staircase. Not available with free surface or the compressible lattice, not used by immersed-boundary objects; the run log says so. The channels 'precise wall links' and 'wall fallback share' report the links and the share that kept half-way walls.\n\n'Smooth speed-regime transition' (domain, on by default) switches the subgrid model on in a 2D lattice near τ = 1/2 (a numerical stabilizer, not a turbulence model), logs the speed regime and warns within ±0.03 of Ma 0.30 or 1.20. 'Sets the speed regime' on a body, rotor or gas inlet decides whether its speed enters the Mach number that selects the incompressible or compressible solver. Channels: 'flow regime' (0 incompressible, 1 compressible) and 'regime Mach number'. Grid refinement ('Grid refinement (factor-two boxes)'): one box of the lattice runs at half the cell size and half the time step; objects that span fewer cells than 'Refinement target' (or whose 'Refinement' says Refine) and probes set to Refine get a box, 'No refinement' never. Objects stand inside the box (it is grown to hold any solid it would cut), moving and turning solids move there too, and the box runs through the startup ramp with the current helper; an older `omp-lbm` refines around probes only and not under a startup ramp. A box that one translating object alone asks for follows it (it shifts by whole cells with the object and needs no travel; an explicit 'Refinement travel' keeps a fixed box instead, and the run log warns once where a following box stops following). A fixed box holds the volume the object sweeps plus the object's 'Refinement travel' in every direction, and an object that comes within 3 cells of a face of the box switches the refinement off with a warning in the run log. 'Free-slip walls' as a face choice makes the face a symmetry plane (no flow through it, no shear; not with free surface, the compressible lattice, particle sets or several devices). The run log says why no box was sent when a component asked for one (heat transfer, free surface, compressible lattice, species, immersed boundaries, particles, porous zones, gas jet inlets, flexible structures, several devices). Channels 'refinement levels' and 'refined cells'. 'Probe sampling' chooses Interpolated (default, between cell centres, second order) or Nearest cell for every sample of the flow. 'Subgrid model' (Automatic) switches the Smagorinsky–Lilly eddy viscosity off in a resolved 3D flow (cell Reynolds number at most 10) and keeps it on otherwise; On and Off force it. Round bodies are tessellated finely enough for the lattice (chord sagitta at most 0.005 cells). Precise walls, the speed regime and grid refinement are on by default; switching one off adds a model check warning.\n\n## Examples\n\n- [[example:cfd_cylinder_2d]]\n- [[example:cfd_propeller]]\n- [[example:cfd_dam_break_2d]]\n- [[example:cfd_natural_convection_2d]]",
        ),
        (
            "Optimization and DOE",
            "Optimize model parameters or run Design of Experiments (DOE) from Cases → Optimization or on the command line (omp-cli doe / omp-cli opt). Objectives use [[manual:Measurement expressions]], and the results open in the [[manual:Design-Space Explorer]].\n\n## Setup (OptSetup)\n- Promote parameters: click [ ] (right-click or ▾ menu) next to any numeric or vector attribute to promote it directly to a DesignVar (or add variables in Cases → Optimization). Variables support Continuous (with optional log_scale), Integer and Discrete domains, units (converted automatically to CaseParam units, or to SI if the CaseParam has an empty unit) and initial guesses.\n- Objectives and constraints: written as MeasurementExpr formulas ([[manual:Measurement expressions]]). Objectives minimize, maximize or match a target value with a weight; constraints use Le (≤), Ge (≥) or Eq (=, requiring tol > 0) with a tolerance.\n- DOE samplers (DoeSampler): MaximinLhs (default), Sobol (scrambled QMC using Joe–Kuo direction numbers up to d = 128 and primitive-polynomial fallback beyond 128), Halton (custom 8-prime digit-permutation tables for p ≤ 19, golden-ratio coprime-stride permutations for p ≥ 23, and Cranley–Patterson scrambling) and Ccd (rotatable Box–Wilson Central Composite Design).\n- Solvers (OptMethod) — practical guide:\n  - Auto: chooses BayesianOpt (≤ 96 evals, d ≤ 8, all-continuous multi-obj; or ≤ 150 evals, d ≤ 15, all-continuous single-obj), Nsga2 (other multi-obj), LbfgsB (GradMode::On + all-continuous), Bobyqa (150 < max_evals ≤ 250, d ≤ 6, all-continuous, unconstrained) or CmaEs.\n  - BayesianOpt: best default for expensive continuous 3D/CFD/gas/thermal runs (Matérn-5/2 ARD GP, Log-EI, constrained EI, 2D/QMC EHVI, async/batch Kriging Believer with fixed-radius Gaussian exclusion local penalization).\n  - MultiFidelity: DOE → surrogate screening (verify_top_k; see [[manual:Differentiable kernels and surrogates]]) → BO refinement (or Kennedy & O'Hagan CoKriging in optimize_fn_multifidelity).\n  - CmaEs: multimodal, noisy or higher-dimensional (d > 10) single-objective problems (active IPOP-CMA-ES with Deb ranking).\n  - Nsga2: 2+ competing objectives beyond BO budgets (Deb constrained domination, SBX, polynomial mutation).\n  - Bobyqa / NelderMead / LbfgsB: continuous local refinement (trust-region quadratic, bounded simplex, or L-BFGS-B / slsqp_penalty with AD/adjoint/FD gradients; Bobyqa and NelderMead require max_evals ≥ d + 1).\n- Robust Design Optimization (RDO): set RDO σ weight > 0 with Monte Carlo uncertain variables ([[manual:Monte Carlo UQ]]) configured to score each candidate by μ + w·σ over Sobol perturbations (if an uncertain variable shares a name with a design variable, additive perturbation design + (sample − mean) is applied).\n\n## Built-in examples\n\n- [[example:opt_spring_mass_tuning]]\n- [[example:opt_solenoid_force_mass]]\n- [[example:opt_cmos_inverter_delay_power]]\n- [[example:opt_ev_charger_dab]]\n- [[example:opt_gas_spark_timing]]\n- [[example:opt_nozzle_contour_shape]]\n- [[example:opt_co2_heat_pump_cop]]\n- [[example:opt_cfd_propeller_surrogate]]\n- [[example:pinn_heatsink_thermal_opt]]\n- [[example:pinn_muffler_acoustic_opt]]\n- [[example:pinn_rlc_filter_opt]]",
        ),
        (
            "Measurements, calibration, efficiency maps and reports",
            "Measurement files (omp-cli daq <file>, MCP import_daq): NI TDMS (.tdms: segments, interleaved or contiguous data, DAQmx linear scaling), ASAM MDF4 (.mf4: sorted and unsorted data, zlib-compressed blocks, linear / rational / table conversions), HDF5 (1-D datasets with unit, dt / t0 attributes or a time dataset) and oscilloscope / generic CSV (Tektronix, Keysight, Rigol headers; units in the names, time columns in ms / us / ns). The format is detected from the content.\n\n## Calibration bench (omp-cli calibrate, MCP calibrate_model)\n\nFits case parameters of the model to measured channels. Without a setup it maps every measured channel to the result channel of the same name (Component.channel) and fits every positive case parameter within a factor span (default 10) of its value on a log scale; a setup file (CalSetup JSON) or the 'params' / 'channels' arguments choose explicitly (gain and offset convert units, weights balance channels, max_time_shift aligns the record in time). Objective: the weighted mean of the squared normalized RMS errors. Optimizers (see [[manual:Optimization and DOE]]): auto (Nelder-Mead start, L-BFGS-B polish), lbfgsb, neldermead, bo, adjoint (exact gradients when the model qualifies, finite differences otherwise), lm. The report lists the fitted values with 95 % confidence intervals from the Jacobian, the parameter correlation and the NRMSE / R² per channel. 1-D project tables named meas_<channel> (axis time [s]) serve as the measurement inside the model (example [[example:cal_thermal_rc_bench]]). Parameters named table[i] (table[i][j]) are exported as lookup tables (CalSetup luts) that the model can use through table functions.\n\n## Efficiency map (omp-cli efficiency-map, MCP efficiency_map)\n\nTorque-speed-efficiency map of the first PMSM ([[el_pmsm]]) of the model: minimum-loss current vector (MTPA below base speed), field weakening and MTPV above it within the current limit ([[el_foc|FOC]] i_max) and the voltage limit ($k_u V_{dc} / \\sqrt{3}$ of the inverter dc link); copper, iron (k_h, k_e) and friction losses; a MachineLut of the machine replaces the constant inductances. The map can be stored as lookup tables `<prefix>_eta`, `_loss_w`, `_id`, `_iq`, `_v_amp`, `_t_max`, `_t_min`.\n\n## Drive cycles (omp-cli drive-cycle, MCP drive_cycle)\n\nWLTP class 3 (1800 s, 23.27 km), FTP-75, US06 and NEDC with a road-load model (rolling resistance, drag, inertia incl. rotating masses, grade) and the efficiency map: battery energy and Wh/km, regenerated and friction-braked energy, machine losses, time at the torque limit. Example: [[example:eff_pmsm_wltp]].\n\n## Reports (omp-cli report, MCP render_report)\n\nA Markdown template with pointers {{kpi: ...}}, {{channel: ...}}, {{metric: ...}}, {{param: ...}}, {{value: ...}}, {{info: ...}}, {{check: expr < limit}}, {{plot: A.x; B.y}}, {{table: ...}}, {{channels}} and {{# comment}} is filled from the results of the model and written as Markdown (plots as PNG files), HTML (inline SVG) and image files; render it again after a new run to refresh every number. A failed {{check}} gives exit code 2 on the command line. PDF is not written (print the HTML).",
        ),
        (
            "Design-Space Explorer",
            "DOE, optimization ([[manual:Optimization and DOE]]) and Monte Carlo UQ ([[manual:Monte Carlo UQ]]) results open in Results → Design Space (RTab::DesignSpace).\n\n## Sub-tabs\n- Convergence: method summary, best feasible KPI, evaluation counts, running-best trace, Surrogate LOO Diagnostics (green Q² ≥ 0.95, amber ≥ 0.80, red < 0.80) and Design Log.\n- Pareto Front: 2D/3D scatter of objectives and parameters, non-dominated Pareto front highlight and infeasible toggle.\n- Parallel Coords: multi-axis normalized lines with interactive min/max axis brushing.\n- Pair Matrix: pairwise scatter/histogram matrix of variables and objectives.\n- Sensitivity: ranked Sobol first-order (S_i) and total-effect (S_Ti) indices, Pearson r, Spearman ρ and partial rank correlation (PRCC).\n- Response Surface: 1D/2D Matérn-5/2 Gaussian Process mean and uncertainty slices across any two variables.\n- Monte Carlo: Pf, generalized reliability index β, histograms, empirical CDFs with LSL/USL lines, Cp/Cpk (Pp/Ppk from overall std) and tracked P5/P25/P50/P75/P95 waveform bands.\n\n## Candidate Action Bar\n- Select any candidate point to inspect its parameters, objectives and feasibility, then click Apply design to model (writes parameters to Case Setup, undoable), Add as Case, or Inspect full 3D/CFD results (re-runs that candidate with full 3D, field and CFD outputs).",
        ),
        (
            "Monte Carlo UQ",
            "Propagate parameter uncertainty and compute reliability and sensitivity metrics in Cases → Monte Carlo or via omp-cli mc.\n\n## Setup (McSetup)\n- Marginal distributions (8 families): Normal (mean, std), TruncatedNormal (mean, std, lo, hi), LogNormal (mu_ln, sigma_ln), Uniform (lo, hi), Triangular (lo, mode, hi), Weibull (shape, scale), Beta (alpha, beta, lo, hi) and Empirical (values, weights).\n- Correlations: specify sparse pairwise Gaussian-copula (normal-score) correlations ρ (equal to Pearson r for Normal marginals; GaussianCopula::new_nataf converts physical Pearson correlations via 20-point Gauss–Hermite quadrature + Brent root-finding), with Cholesky factorization and eigenvalue-clipping PSD repair.\n- Sampling (McSampler): Plain, Lhs or Sobol (default, 256 samples; Joe–Kuo direction numbers up to d = 128 with primitive-polynomial fallback beyond 128). Enable Use surrogate to train a surrogate ([[manual:Differentiable kernels and surrogates]]; Pce default, GpMatern52, Rbf or MlpPinn) on a smaller physics budget before evaluating up to thousands of MC samples.\n- Outputs and reliability: scalar KPIs (McOutputSpec; [[manual:Measurement expressions]]) report mean, std, skewness, excess kurtosis, P1/P5/P25/P50/P75/P95/P99 quantiles, histograms and process capability Cp/Cpk (computed with overall sample std, i.e. Pp/Ppk) when LSL/USL limits are given. Constraints give failure probability Pf, exact Clopper–Pearson 95% confidence interval and generalized reliability index β = −Φ⁻¹(Pf) (using a 0.5/(N+1) continuity correction at Pf = 0 so β remains finite).\n- Sensitivities and waveform bands: Sobol S_i and S_Ti (analytical Sudret PCE or centered Saltelli/Jansen blocks (y_B − mean)·(y_AB − y_A) that avoid DC-offset cancellation when |μ| ≫ σ), Pearson r, Spearman ρ and PRCC, plus bounded-memory streaming P5/P25/P50/P75/P95 percentile bands (PercentileBandAccumulator: grid capped at 512 points, exact sorted quantiles up to 512 samples and t-digest thereafter) for tracked time-series or spectrum channels.\n\n## Reliability index\n\nThe failure probability $P_f$ of a constraint gives the generalized reliability index\n\n$$ \\beta = -\\Phi^{-1}(P_f) $$ {#eq:mc_beta}\n\nwith the standard normal cumulative distribution function $\\Phi$. The results open in the [[manual:Design-Space Explorer]].\n\n## Built-in examples\n\n- [[example:mc_tolerance_stackup_circuit_thermal]]\n- [[example:pinn_suspension_mc_uq]]",
        ),
        (
            "Measurement expressions",
            "Objectives and constraints ([[manual:Optimization and DOE]]) and Monte Carlo output KPIs ([[manual:Monte Carlo UQ]]) use MeasurementExpr strings evaluated on each CaseResult. Expressions support arithmetic (`+ - * / ^ **`), [unit] annotations, pi, case-parameter names and scalar math functions (sqrt, abs, sin, cos, tan, asin, acos, atan, sinh, cosh, tanh, atan2, exp, ln, log10, floor, ceil, round, sign, min, max, pow, hypot, eq, ne, lt, gt, le, ge, if).\n\n## Result reductions\n- metric(\"comp\", \"name\") / metric(\"comp.name\") / metric(\"comp / name\"): scalar run metric.\n- max(ch), min(ch), final(ch), initial(ch): extrema and endpoints over finite channel samples.\n- mean(ch) / mean(ch, t0, t1), rms(ch) / rms(ch, t0, t1): time-weighted trapezoidal mean and piecewise-linear RMS integral over the channel span (or time window [t0, t1]).\n- integral(ch): trapezoidal time integral over res.time.\n- thd(ch, f0) / thd(ch, f0, t_start): IEEE 519 Total Harmonic Distortion ratio $\\sqrt{Y_{ac}^2 - Y_1^2}\\,/\\,Y_1$ at fundamental frequency f0 over the largest integer number of cycles ending at t_end (starting at or after t_start).\n- at_time(ch, t): linear interpolation of channel ch at time t.\n- peak_freq(ch), peak_amp(ch): peak frequency [Hz] and amplitude from res.spectra or FFT + DFT refinement.\n- settling_time(ch, target, band_frac): time after which y remains within ±band_frac · scale (with linear crossing interpolation on the final exit interval; scale uses |target| when non-zero, or signal scale when target == 0).\n- overshoot(ch, target): fractional step overshoot beyond target.\n- mode_freq(idx), mode_damping(idx): 1-based modal frequency [Hz] and damping ratio ζ.\n- spectrum_max(ch), spectrum_min(ch), spectrum_at(ch, freq): spectrum extrema and interpolated value at frequency freq.\n\n## Examples\n- Transient: settling_time(\"Suspension.deflection\", 98.1 / k, 0.02), overshoot(\"Suspension.deflection\", 98.1 / k), final(\"ReturnSpring.force\"), max(\"CoilMass.temperature (°C)\")\n- AC / acoustic sweep: spectrum_at(\"Source.transmission loss\", 300.0), pow(spectrum_at(\"Vout.voltage magnitude\", 1000.0) + 3.01, 2)\n- Metrics & units: metric(\"Cylinder1.IMEP (net, last cycle)\"), metric(\"Compressor.COP heating\"), 100 [mm] + 0.5 [m]",
        ),
        (
            "Differentiable kernels and surrogates",
            "OpenMultiPhysics includes exact discrete adjoints, forward-mode automatic differentiation and pure-Rust surrogates / PINNs for gradient-based optimization, multi-fidelity screening and surrogate-accelerated Monte Carlo UQ ([[manual:Optimization and DOE]], [[manual:Monte Carlo UQ]]).\n\n## Forward AD and Tier-A discrete adjoints\n- Dual64<N> and DualC64<N> (omp/src/opt/ad.rs) provide stack-allocated real and complex forward-mode derivatives, and GradProvider drives L-BFGS-B / slsqp_penalty optimization (optimize_fn_grad, optimize_grad_provider).\n- Tier-A solvers reuse a single LU or complex-LU factorization for exact sensitivities: WBM acoustics ([[manual:Acoustics (WBM)]]; solve_with_adjoint / AdjointSolver), lumped thermal networks ([[manual:Heat transfer (lumped thermal network)]]; steady_adjoint, steady_param_grads, transient_param_grads), circuits DC and AC ([[manual:Electrical circuits and drives]]; dc_adjoint, dc_param_grads, ac_solve_with_adjoint) and gas acoustic networks (solve_freq_adjoint).\n\n## Pure-Rust surrogates and PINNs\n- GpMatern52: anisotropic ARD Matérn-5/2 Gaussian Process with LOO Q² and NRMSE diagnostics.\n- Pce: orthonormal Hermite, Legendre and Jacobi polynomial chaos expansions with hyperbolic truncation, analytical Sudret Sobol indices for independent inputs, and Mara & Tarantola (2012) order-invariant Sobol indices for correlated inputs.\n- Rbf (RbfSurrogate): ThinPlateSpline, Gaussian and WendlandC2 kernels with a linear polynomial tail and exact Rippa LOO diagnostics.\n- CoKriging: Kennedy & O'Hagan autoregressive multi-fidelity surrogate (with Dubrule LOO and cost-weighted suggest_mf_next).\n- MlpPinn: pure-Rust Physics-Informed Neural Network (Tanh or Silu activations, exact forward 2-jet 1st/2nd derivatives, reverse-over-2-jet parameter gradients, hybrid AdamW + L-BFGS-B training, PdeResidual and ConservationSpec); used in both MultiFidelity optimization ([[example:pinn_heatsink_thermal_opt]], [[example:pinn_muffler_acoustic_opt]], [[example:pinn_rlc_filter_opt]]) and surrogate-accelerated Monte Carlo UQ ([[example:pinn_suspension_mc_uq]]). ExternalOnnx is reserved/unsupported (no ONNX runtime; validation and surrogate fitting return an error rather than falling back to GpMatern52).",
        ),
        (
            "FMI: FMU export and import (Co-Simulation)",
            "A model can leave this program as a Functional Mock-up Unit (FMU) and an FMU from any tool can run inside a model. FMI 2.0 and FMI 3.0 Co-Simulation are supported.\n\n## Export an FMU\n\nUse `omp-cli export-fmu <example | model.json> [out.fmu] [--fmi 2|3]`, the MCP tool export_fmu used by the assistant ([[manual:AI assistant and MCP]]), or Model.export_fmu of the pyomp Python package:\n\n- The model needs a Transient study. The study step is the internal step of the FMU; a co-simulation master must use communication steps that are multiples of it.\n- Inputs: the live controls of the model, the same ones the real-time mode offers (heat sources, actuators, motor and drive references, set-points, ...), named 'Component | label'. They are held between communication points. Choose some with --inputs 'Heater | P; Valve | opening'.\n- Outputs: result channels, named 'Component | channel' as in the Plots tab (--outputs to choose; all channels up to 1000 otherwise).\n- Parameters: the case parameters of the chosen case (--case). A number becomes a Real parameter, a drop-down parameter a String parameter, so a master can switch a model variant. Parameters are fixed: set them before the initialization mode is left.\n- The .fmu archive holds modelDescription.xml, the model (resources/model.json), the interface (resources/omp_fmu.json) and the omp-fmu shared library for this platform (binaries/<platform>/). Build the library with `cargo build --release -p omp-fmu`; it is found through OMP_FMU_LIB, next to omp-cli, or in lib/fmu of a package. Without it the archive can be written but not simulated; the command says so (--require-binary makes it an error).\n- Libraries: when the omp-fmu library comes from a package (lib/fmu) or from the pyomp wheel, the Chrono, Cantera, math and runtime libraries around it are packed into binaries/<platform>/ next to it, so the FMU runs on a machine without the application (OMP_FMU_NO_BUNDLE=1 packs the library alone). A library built in a cargo target folder is packed alone: its dependencies must be found by the importing process. --bundle <lib or folder> (repeatable) adds further libraries.\n- Not supported: Model Exchange, getting or setting the FMU state, directional derivatives and Integer / Boolean variables.\n\n## Import an FMU\n\nThe Control signal block FMU (Co-Simulation) ([[ctl_fmu]]) runs an FMU inside a model:\n\n- FMU file: an .fmu archive (or an unpacked folder). A relative path is looked up in the working folder and in OMP_FMU_DIR. The file 'builtin:lag1' is a built-in first-order lag $\\dot{y} = (k\\,u - y)/\\tau$ with parameters tau, k and a String parameter mode (lag or passthrough), for trying the block out.\n- Input variables / Output variables: names of Real variables of the FMU, separated by ';'. The wired inputs in1 … in6 set the first, second, ... input variable; out1 … out6 return the output variables (up to six of each).\n- Start values and parameters: 'name=value; name=value', applied before the initialization mode is left. The type of the variable decides how the value is read (Real, Integer, Boolean as true / false, String), so 'mode=passthrough; k=3' selects a variant.\n- Timing: at every sample of the signal graph the block gives the FMU the inputs of that instant, advances it by the time since the previous sample and returns its outputs at the new time. The actuator that uses an output holds it for the next step (zero-order hold). 'Communication step' > 0 steps the FMU less often and holds its outputs in between.\n- The block is a model error when the file is missing or a variable does not exist; the message lists the variables of the FMU. Errors the FMU reports while running stop the run.\n\n## Example\n\n[[example:ctl_fmu_actuator_lag|FMU actuator lag]] (a heater whose power follows an actuator FMU).\n\n## Python\n\nThe pyomp package opens, edits and runs models, steps them with Stepper.step(u) -> y for control and reinforcement-learning loops, and exports results and datasets.",
        ),
        (
            "Files",
            "Models save as JSON (.omp.json, format 4 with shared Geometry Assets, subassemblies, materials and tables). Format 0 to 3 files load unchanged and migrate automatically on open (converting inline geometry, legacy beam/cable/plate/ac_cutout components and 2D geometry attributes into shared Geometry Assets). Models with simulation results save as compressed .ompr files (File → Save with results…), including OptimizationResult and MonteCarloResult archives when present. The first save of a model asks whether to save it with or without results. The application asks before discarding unsaved changes.",
        ),
        (
            "AI assistant and MCP",
            "The assistant is a chat that builds and runs models for you with the same tools as the MCP server. Click 🤖 Assistant in the title bar to open it. You can open multiple chat tabs with +, and switch to Settings or Info using the icons in the upper right.\n\n## Language model\n\nChoose how the assistant reaches a language model with the mode dropdown on the Chat tab (or the Language model buttons in Settings):\n- Signed-in agent (ACP), the default: a signed-in coding agent (Claude Code, Codex, Antigravity or a custom command) runs on your own account through the Agent Client Protocol (ACP), without an API key\n- API key: the app calls Anthropic (Claude) or any OpenAI-compatible service (OpenAI, a local Ollama or LM Studio server, OpenRouter) with your key; local servers need none\n\nThe Info view explains the setup steps for each way (Node.js, sign-in, API keys).\n\n## Attachments\n\nTo show the assistant a picture or a file, paste a screenshot (Ctrl/Cmd+V), drop files on the chat window or click Attach. A message takes up to 5 attachments of up to 10 MB each (20 MB in total); images are scaled to 1568 px. PDFs go to Claude as documents and text files are sent inline. A model file (.json or .ompr) is saved and opened with open_model. Agents of the ACP mode get inline or embedded content when they support it, otherwise a link to a saved copy that they may read.\n\n## Layout and editing\n\nThe assistant follows the model-map layout rules ([[manual:Model map]]) (components sized by importance, flow from left to right, few crossings and overlaps) and arrange_layout reports the overlaps and crossings that remain.\n\n## Design-space and UQ tools\n\nSee [[manual:Optimization and DOE]], [[manual:Monte Carlo UQ]] and [[manual:Design-Space Explorer]] for the methods. The assistant and omp-mcp expose 13 dedicated tools (define_optimization, define_monte_carlo, run_doe, run_optimization, run_monte_carlo, run_reliability, run_mop, define_random_field, train_surrogate, screen_surrogate, get_design_space_summary, promote_and_verify, apply_design).\n\n- Guardrails require validate_model before running, mark screen_surrogate candidates as verified=false until promote_and_verify runs the true physics solver, and prevent apply_design from writing unverified candidates unless explicitly overridden.\n- Structural reliability: run_reliability computes the failure probability of one constraint of the Monte Carlo setup (failure when the constraint is violated) by FORM, SORM (Breitung, Hohenbichler-Rackwitz, Tvedt), ISPUD line sampling, importance sampling, directional or subset simulation; correlated and non-normal inputs use the Nataf transform.\n- run_mop runs a surrogate tournament per output (polynomial, MLS, kriging, GP, PCE and RBF surrogates compared by cross-validated R² (CV R²), after Most and Will) and ranks the inputs (GUI: Reliability and surrogates… in the title bar menu).\n- define_random_field returns the Karhunen-Loeve modes and per-segment expressions of a lognormal random field for a spatially random modulus.\n\n## Edits and stopping\n\nThe assistant's changes are ordinary model edits: watch them on the map and undo them with ⌘/Ctrl+Z. Tool steps appear collapsed in the conversation. Click ■ Stop to cancel the model and a running study.\n\n## MCP server\n\nThe omp-mcp program is a Model Context Protocol (MCP) server (stdio) for Claude Desktop, Claude Code, Antigravity, Cursor and other MCP clients.\n- While the app is running and Let MCP clients connect (Settings) is on, clients edit the open model live. Connections stay on your computer and are token protected.\n- Otherwise clients work on an in-memory model.\n- The Info view has copy-and-paste configuration for each client.\n\nThe app stores API keys in your user config folder, never in model files.",
        ),
        (LICENSES_SECTION, LICENSES),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_mechanical_domains_do_not_inherit_generic_mechanical_help() {
        // Registered components in non-mechanical / dedicated solver domains plus synthetic future prefixes
        let non_mech = [
            "fvm_flow_2d",
            "fvm_twofluid_2d",
            "fvm_custom",
            "pde_field_2d",
            "pde_custom",
            "hydro_body",
            "hydro_custom",
            "rom_shaft",
            "rom_thermal",
            "rom_custom",
            "peri_solid",
            "peri_custom",
            "solid_elastic_2d",
            "solid_custom",
            "el_resistor",
            "th_mass",
            "cfd_domain",
        ];
        for kind in non_mech {
            assert!(!generic_applies(kind), "{kind} must not inherit generic mechanical help");
            for key in ["k", "m", "b", "mode"] {
                let own = library::def(kind).and_then(|d| d.param(key)).map(|p| p.help).unwrap_or("");
                let got = param_help(kind, key);
                assert_eq!(got, own, "unexpected generic mechanical fallback on ({kind}, {key}): {got:?}");
            }
        }
    }

    #[test]
    fn mechanical_components_keep_generic_and_specific_help() {
        let mech = [
            "body",
            "tsda",
            "rsda",
            "torsion_spring",
            "revolute",
            "joint_brake",
            "shaft",
            "fe_line",
            "fe_shell",
            "fe_solid",
            "gear",
            "gear_3d",
            "vehicle_wheeled",
        ];
        for kind in mech {
            assert!(generic_applies(kind), "{kind} should use mechanical help domain");
        }
        assert!(param_help("body", "mass").contains("Body mass"));
        assert!(param_help("body", "k").contains("Stiffness"));
        assert!(param_help("tsda", "k").contains("Linear spring stiffness"));
        assert!(param_help("torsion_spring", "k").contains("Torsional stiffness"));
        assert!(param_help("hydro_added_mass", "m").contains("Added mass coefficients"));
    }

    #[test]
    fn import_only_component_docs_state_parameter_import() {
        let dac = library::def("echem_dac_sorbent").expect("echem_dac_sorbent def");
        let doc = component_doc(dac);
        assert!(doc.summary.contains("import"), "summary = {}", doc.summary);
        assert!(doc.notes.contains("Standalone parameter import"), "notes = {}", doc.notes);
        assert!(
            doc.interfaces.iter().all(|(_, desc)| desc.contains("import-only")),
            "interfaces = {:?}",
            doc.interfaces
        );

        for kind in ["echem_p2d_cell", "chem_reactor"] {
            let def = library::def(kind).expect(kind);
            let cdoc = component_doc(def);
            assert!(!cdoc.notes.contains("Standalone parameter import"), "{kind} notes = {}", cdoc.notes);
            assert!(
                cdoc.interfaces.iter().all(|(_, desc)| !desc.contains("import-only")),
                "{kind} interfaces = {:?}",
                cdoc.interfaces
            );
        }
    }
}
