//! Library definitions of the computational fluid dynamics components (`cfd_*`, FluidX3D).

use crate::library::{boolean, choice, file, func, int, num, port, text, vec3, Cat, CompDef, Dim, Domain, ParamDef, PortDef, Side};
use crate::model::FnSpec;

/// Whether `kind` is a CFD component.
pub fn is_cfd(kind: &str) -> bool {
    kind.starts_with("cfd_")
}

pub const DIMS: &[&str] = &["2D (D2Q9, x–y plane)", "3D (D3Q19)"];
pub const FLUIDS: &[&str] = &["Air (20 °C, 1 atm)", "Water (20 °C)", "Custom"];
pub const BCS: &[&str] = &["Far field (free stream)", "Periodic", "No-slip walls"];
pub const SLICES: &[&str] = &["z (x–y plane)", "y (x–z plane)", "x (y–z plane)"];
pub const SHAPES: &[&str] = &["Shape of the wired body", "Box / rectangle", "Sphere / circle", "Cylinder", "Wing / airfoil (NACA 4-digit)", "STL file", "Polygon (2D)"];
pub const HEAT_MODES: &[&str] = &["Adiabatic", "Forced convection correlation (local flow speed)", "Resolved (LBM temperature field)"];
pub const SENSES: &[&str] = &["Counter-clockwise about the thrust axis", "Clockwise about the thrust axis"];
pub const ROTOR_MODELS: &[&str] = &["Actuator disk (blade element theory)", "Resolved blades (re-voxelized mesh)", "Resolved blades (immersed boundary, element-wise loads)"];
/// Fluid–structure coupling of an immersed body.
pub const COUPLINGS: &[&str] = &["Simplified (voxelized rigid shape, resultant force and torque)", "Detailed (element-wise immersed boundary)"];
/// Coupling choice of a domain for all its objects.
pub const FSI_MODES: &[&str] = &["Per object (the setting of each body and rotor)", "Simplified for every object", "Detailed for every object"];

/// Whether an object uses the detailed coupling: the domain's choice (`fsi`, one of [`FSI_MODES`]) or its own (`own`).
pub fn detailed(fsi: &str, own: bool) -> bool {
    if fsi == FSI_MODES[1] {
        false
    } else if fsi == FSI_MODES[2] {
        true
    } else {
        own
    }
}

/// (density kg/m³, kinematic viscosity m²/s, conductivity W/(m·K), specific heat J/(kg·K), expansion 1/K) of a preset.
pub fn fluid_props(preset: &str) -> Option<[f64; 5]> {
    match preset {
        "Air (20 °C, 1 atm)" => Some([1.204, 1.516e-5, 0.0257, 1005.0, 3.43e-3]),
        "Water (20 °C)" => Some([998.2, 1.004e-6, 0.598, 4182.0, 2.07e-4]),
        _ => None,
    }
}

fn fp(name: &str, side: Side) -> PortDef {
    port(name, Domain::Fluid, false, side)
}

/// Primary object of the FluidX3D lattice Boltzmann solver that computes the component.
fn cfd_object(kind: &str) -> &'static str {
    match kind {
        "cfd_domain" => "FluidX3D: LBM lattice (D2Q9 / D3Q19 lattice Boltzmann, SRT, equilibrium far-field boundaries, Smagorinsky–Lilly LES in 3D, optional temperature field)",
        "cfd_body" => "FluidX3D: moving solid boundary (voxelized mesh, TYPE_S cells with wall velocity; force field summed over the object) or immersed boundary markers (direct forcing, element-wise loads on FE parts)",
        "cfd_rotor" => "FluidX3D: rotating solid boundary (propeller mesh re-voxelized as it turns; thrust and torque from the force field)",
        "cfd_probe" => "FluidX3D: lattice point sample (density, velocity, temperature)",
        _ => "FluidX3D: element of the lattice Boltzmann flow domain",
    }
}

fn cc(kind: &'static str, name: &'static str, icon: &'static str, description: &'static str, ports: Vec<PortDef>, params: Vec<ParamDef>) -> CompDef {
    CompDef { kind, name, dim: Dim::D3, cat: Cat::Cfd, also: &[Dim::D2], icon, chrono: cfd_object(kind), description, ports, params }
}

pub fn defs() -> Vec<CompDef> {
    let custom = &["Custom"];
    vec![
        cc(
            "cfd_domain",
            "CFD Fluid Domain",
            "▦",
            "Box of fluid simulated with the lattice Boltzmann method (FluidX3D, on the GPU or any OpenCL device): 2D (x–y plane) or 3D. Immersed bodies, rotors and probes are wired to its objects port. The free stream U∞(t) enters through far-field faces; with heat transfer on, the fluid carries a temperature field with Boussinesq buoyancy. Wire a body to 'follow' to move the box with it (a flying vehicle): the far field then sees the body's flight speed.",
            vec![port("objects", Domain::Fluid, true, Side::Bottom), port("follow", Domain::Mech, false, Side::Left)],
            vec![
                choice("dim", "Dimension", "Main", DIMS, DIMS[1]),
                vec3("center", "Box center", "Main", "m", [0.0; 3]).help("Center of the box at t = 0 (with 'follow' wired: relative to that body's position)."),
                vec3("size", "Box size", "Main", "m", [2.0, 1.0, 1.0]).help("Extent of the fluid box along x, y, z (2D: x and y)."),
                int("cells", "Cells along the longest side", "Main", 160).help("Lattice resolution: the cell size is the longest side divided by this. Memory and run time grow with its cube in 3D (about 55 bytes per cell in 3D, 50 in 2D). Resolve the smallest body with at least ~10 cells, a propeller diameter with at least ~40."),
                choice("fluid", "Fluid", "Fluid", FLUIDS, FLUIDS[0]),
                boolean("gravity", "Gravity (of the Run Setup)", "Fluid", true).help("The gravity of the Run Setup acts on this fluid: buoyancy (weight of the displaced fluid) on the immersed bodies, natural convection in their heat transfer correlations and, with heat transfer on, thermal buoyancy of the flow. The pressures are relative to the hydrostatic pressure. Off: the fluid domain is weightless."),
                num("rho", "Density ρ", "Fluid", "kg/m³", 1.204).when("fluid", custom),
                num("nu", "Kinematic viscosity ν", "Fluid", "m²/s", 1.516e-5).when("fluid", custom),
                num("k", "Thermal conductivity k", "Fluid", "W/(m·K)", 0.0257).when("fluid", custom),
                num("cp", "Specific heat c_p", "Fluid", "J/(kg·K)", 1005.0).when("fluid", custom),
                num("beta", "Thermal expansion β", "Fluid", "1/K", 3.43e-3).when("fluid", custom),
                func("u_inf", "Free-stream speed U∞", "Flow", "t [s]", "m/s", FnSpec::Const { v: 0.0 }).help("Speed of the far field (wind, oncoming flow, wind tunnel) along the direction below."),
                vec3("dir", "Free-stream direction", "Flow", "-", [1.0, 0.0, 0.0]),
                boolean("init_flow", "Start with the free stream", "Flow", true).help("Fluid cells start at U∞(0) (else at rest)."),
                choice("bc_x", "x faces", "Boundaries", BCS, BCS[0]),
                choice("bc_y", "y faces", "Boundaries", BCS, BCS[0]),
                choice("bc_z", "z faces", "Boundaries", BCS, BCS[0]).when("dim", &["3D (D3Q19)"]),
                boolean("thermal", "Heat transfer and buoyancy", "Thermal", false).help("Adds a temperature field (advection–diffusion, D3Q7) with Boussinesq buoyancy from the gravity of the Run Setup. Needed for resolved heat transfer of bodies and natural convection."),
                num("T0", "Fluid temperature", "Thermal", "K", 293.15).help("Initial and free-stream temperature of the fluid (also used without heat transfer for the convection correlations)."),
                num("t_span", "Temperature scale", "Thermal", "K", 50.0).when("thermal", &["true"]).help("Temperature difference that maps to the unit lattice temperature; keep it of the order of the largest temperature difference in the flow."),
                boolean("buoyancy", "Thermal buoyancy of the flow", "Thermal", true).when("thermal", &["true"]).help("Boussinesq buoyancy of the warm and cold fluid (needs 'Gravity' on)."),
                num("u_ref", "Reference speed (0: automatic)", "Numerics", "m/s", 0.0).help("Largest flow speed expected (free stream, rotor tip speeds). Automatic: from U∞, the rotors' top speeds and buoyancy. Sets the LBM time step together with the lattice velocity."),
                num("u_lat", "Lattice velocity of the reference speed", "Numerics", "-", 0.1).help("Reference speed in lattice units (LBM Mach number × 0.577). Smaller is more accurate and slower; keep it ≤ 0.15 (compressibility error grows with its square). It also sets the relaxation time τ = 3·ν·Δt/Δx² + 1/2 (in the run log): the bounce-back walls are most accurate near τ ≈ 0.93 and lose accuracy above τ ≈ 1.2 (slow, viscous flows such as creeping flow need a small lattice velocity, down to 0.0001)."),
                int("revox", "Re-voxelize moving solids every", "Numerics", 4).help("LBM time steps between two placements of moving bodies and rotors inside a Run Setup step (FluidX3D's propeller examples use 4)."),
                int("device", "OpenCL device (−1: fastest)", "Numerics", -1).help("Device id as listed in the run log (omp-cli cfd-devices). −1 picks the fastest GPU."),
                int("ibm_iters", "Immersed boundary forcing passes", "Coupling", 2).help("Forcing passes per LBM step of the detailed coupling (multi-direct forcing, 1–8): every pass corrects the marker forces with the velocity the previous pass left, so the wall velocity is met more closely (less slip through the diffuse wall) at the cost of more marker work."),
                num("ibm_probe", "Pressure / wall-model probe distance", "Coupling", "cells", 2.0).help("Distance from the surface at which the detailed coupling samples the surface pressure and the wall-model velocity, outside the diffuse forcing band of about one cell (0.5–8 cells)."),
                choice("fsi", "Fluid–structure coupling", "Coupling", FSI_MODES, FSI_MODES[0]).help("Switches every body and rotor of the domain at once between the simplified coupling (voxelized rigid shapes with resultant loads; rotors keep their model, immersed-boundary rotors become actuator disks) and the detailed one (immersed boundary markers on the surfaces with element-wise loads; rotors get immersed-boundary blades), or leaves the choice to each object. Use it to compare both on the same model, e.g. as a case parameter."),
                choice("slice", "Field output plane", "Output", SLICES, SLICES[1]).when("dim", &["3D (D3Q19)"]).help("Plane of the flow-field frames of the CFD result view (2D: the x–y plane)."),
                num("slice_pos", "Plane position", "Output", "m", 0.0).when("dim", &["3D (D3Q19)"]).help("Position of the plane along its normal (relative to the box center)."),
                int("frame_px", "Field frame resolution", "Output", 320).help("Longest side of the stored field frames in pixels (box-filtered from the lattice)."),
                int("vol_cells", "Volume output (blocks, 0: off)", "Output", 50000).when("dim", &["3D (D3Q19)"]).help("Number of blocks the whole box is box-filtered to for every result frame: velocity, pressure, temperature and solids of the entire volume for the 3D animation (slices anywhere, isosurfaces, point clouds, streamlines, arrows and tracer particles). About 0.7 MB per frame in memory at 50 000 blocks; 0 stores the output plane only."),
            ],
        ),
        cc(
            "cfd_body",
            "CFD Immersed Body",
            "⬬",
            "A solid in the flow: the shape of the rigid body wired to 'body' (which it follows: moving boundary with the body's velocity), a box, sphere, cylinder, NACA wing / airfoil, STL mesh or polygon, or a flexible FE part (wire 'body' to a connection area of an FE line, shell or solid part covering its wetted surface: blades, wings, flags). Coupling: simplified (the shape is voxelized as a rigid solid; the resultant fluid force and torque act on the body, or are spread over the FE nodes) or detailed (immersed boundary markers on every element of the surface: the deformed shape and its velocities go to the fluid, element-wise fluid loads to the nodes, the surface pressure to the results). Its heat port exchanges heat with the thermal network: a forced-convection correlation from the local flow speed, or the resolved LBM temperature field.",
            vec![fp("domain", Side::Top), port("body", Domain::Mech, false, Side::Left), port("heat", Domain::Heat, false, Side::Right)],
            vec![
                choice("shape", "Shape", "Geometry", SHAPES, SHAPES[0]).help("2D domains use the x–y cross-section: rectangle, circle, airfoil, polygon, or the outline (convex hull) of the wired body projected on the x–y plane. With an FE part's connection area wired to 'body', the geometry is always the part's surface (solids: boundary faces, shells: elements, beams and cables: their section along the axis)."),
                vec3("size", "Size", "Geometry", "m", [0.2, 0.1, 0.1]).when("shape", &["Box / rectangle"]),
                num("radius", "Radius", "Geometry", "m", 0.05).when("shape", &["Sphere / circle", "Cylinder"]),
                num("length", "Cylinder length (along local z)", "Geometry", "m", 0.2).when("shape", &["Cylinder"]),
                text("naca", "NACA 4-digit code", "Geometry", "0012").when("shape", &["Wing / airfoil (NACA 4-digit)"]).help("e.g. 0012 (symmetric, 12 % thick), 2412, 4415. Chord along local x, thickness along local y, span along local z."),
                num("chord", "Chord", "Geometry", "m", 0.2).when("shape", &["Wing / airfoil (NACA 4-digit)"]),
                num("span", "Span (3D)", "Geometry", "m", 0.6).when("shape", &["Wing / airfoil (NACA 4-digit)"]),
                file("file", "STL file", "Geometry", "STL mesh", &["stl"]).when("shape", &["STL file"]),
                num("scale", "STL scale (file units → m)", "Geometry", "-", 0.001).when("shape", &["STL file"]),
                text("points", "Polygon points (x y; x y; …)", "Geometry", "0 0; 0.1 0; 0.05 0.08").when("shape", &["Polygon (2D)"]),
                vec3("pos", "Position", "Placement", "m", [0.0; 3]).help("World position of the shape's reference point, or, with a body wired, its offset in the body frame."),
                vec3("rot", "Orientation (x, y, z)", "Placement", "deg", [0.0; 3]).help("Rotation of the shape (about the absolute x, then y, then z axes); relative to the body frame when a body is wired."),
                choice("coupling", "Fluid–structure coupling", "Coupling", COUPLINGS, COUPLINGS[0]).help("Simplified: the shape is voxelized as a rigid solid moving with the body (an FE part: with the best-fit rigid motion of its nodes), the fluid force and torque come from the momentum exchange on the solid cells and act as a resultant (an FE part: spread over its nodes like on a rigid body). Detailed: immersed boundary markers on every surface element (spacing below) follow the body or the deformed FE surface with their own velocities; the fluid gets a direct-forcing force at each marker and the opposite force goes to the element's nodes, so an FE part sees the element-wise pressure and shear (bending, twist, flutter, aeroelastic deflection). Detailed also works for rigid bodies (smoother loads than the voxel staircase) and for thin shells and blades that are thinner than a cell. Accuracy of the simplified coupling on moving bodies: every re-voxelization moves the staircase by a fraction of a cell and its forces jump from step to step (only their mean is meaningful; the re-placements conserve the mass and the momentum of fluid and body); the mean drag of a cylinder moving through still fluid comes out ≈ 2 % low with 16 cells across (Re = 40, 'Re-voxelize moving solids every' 1 … 8: −1.5 … −2.4 %, about half of that with half the lattice velocity); the detailed coupling gives ≈ +3 % there. The domain's 'Fluid–structure coupling' can override this."),
                num("spacing", "Marker spacing (cells)", "Coupling", "-", 0.7).when("coupling", &["Detailed (element-wise immersed boundary)"]).help("Distance of the immersed boundary markers in lattice cells (0.5–1; the elements are subdivided to it). Smaller: more markers, a tighter wall."),
                boolean("wall_model", "Log-law wall model (high Reynolds numbers)", "Coupling", false).when("coupling", &["Detailed (element-wise immersed boundary)"]).help("Where the first cells are outside the viscous sublayer (y+ > 11 at the probe), the markers impose the log-law slip velocity instead of no-slip, so the wall shear of an under-resolved turbulent boundary layer comes out of the log law (κ = 0.41, B = 5.2). Closed surfaces only (not shells)."),
                boolean("loads", "Apply the fluid loads to the body", "Coupling", true),
                boolean("gravity", "Gravity (buoyancy, natural convection)", "Coupling", true).help("Gravity acts on the fluid around this body (needs 'Gravity' on in the domain): the buoyancy of the displaced fluid is added to the loads on the body or FE part (channels 'buoyancy x, y, z'; the force, drag and lift channels stay the flow forces), and the correlation heat transfer has its natural convection part. Switch it off for walls, ducts and other solids that are not surrounded by the fluid. The body's own weight is not affected."),
                num("relax", "Load relaxation", "Coupling", "-", 1.0).help("Fraction of the new fluid loads applied at each exchange (the rest: the previous loads). 1 = no relaxation. Light, flexible structures in a dense fluid (water) can need 0.3–0.7 to keep the staggered coupling stable (added-mass effect)."),
                num("u_max", "Highest surface speed expected", "Coupling", "m/s", 0.0).help("Fastest speed of the body's surface relative to the box (spinning FE blades: tip speed). It raises the domain's automatic reference speed (0: not considered)."),
                num("a_ref", "Reference area for C_d, C_l (0: frontal)", "Coupling", "m²", 0.0).help("2D: reference length (per unit depth)."),
                choice("heat", "Heat transfer", "Heat", HEAT_MODES, HEAT_MODES[0]).help("Correlation: h from Ranz–Marshall (sphere), Churchill–Bernstein (cylinder) or the flat-plate laws with the approach speed of the flow (sampled upstream of the body along the local flow direction, one characteristic length off; points inside other objects or at the box faces are skipped), at least natural convection (Churchill–Chu, with 'Gravity' on). The heat leaves the thermal node but is not added to the lattice's temperature field (use the resolved mode for that). Resolved: the fluid cells next to the body are held at the wall temperature and the heat flow is the energy they give the fluid (conduction and advection, the exact energy balance of the lattice; needs heat transfer in the domain and a fine lattice)."),
                func("T_wall", "Wall temperature (heat port open)", "Heat", "t [s]", "K", FnSpec::Const { v: 330.0 }).when("heat", &["Forced convection correlation (local flow speed)", "Resolved (LBM temperature field)"]),
                num("l_char", "Characteristic length (0: automatic)", "Heat", "m", 0.0).when("heat", &["Forced convection correlation (local flow speed)"]).help("Diameter of a sphere / cylinder, length along the flow of other shapes."),
                num("area", "Heat transfer area (0: surface)", "Heat", "m²", 0.0).when("heat", &["Forced convection correlation (local flow speed)"]),
            ],
        ),
        cc(
            "cfd_rotor",
            "CFD Rotor / Propeller",
            "✢",
            "A propeller (or fan) in the 3D flow, with blades of constant geometric pitch and linear chord taper: an actuator disk whose loads come from blade element theory with the inflow the lattice computes at the disk (default; works from ~10 cells across the diameter), or resolved blades re-voxelized as they turn (needs ≥ 100 cells across the diameter). It spins with the shaft wired to 'shaft' (a motor, the power train) and loads it with the aerodynamic torque; thrust, side forces and moments act on the body wired to 'mount'. Without a shaft the speed follows rpm(t). Channels: thrust, torque, power, C_T, C_P, advance ratio, efficiency, figure of merit and the tonal rotor noise (Gutin) at a microphone.",
            vec![fp("domain", Side::Top), port("shaft", Domain::Shaft, false, Side::Left), port("mount", Domain::Mech, false, Side::Bottom)],
            vec![
                choice("model", "Rotor model", "Geometry", ROTOR_MODELS, ROTOR_MODELS[0]).help("Actuator disk: the blades are not drawn into the lattice; every annulus of the disk gets the thrust and swirl force of blade element theory (NACA 00xx polar with stall, Prandtl tip loss) from the axial and swirl velocity the lattice has at the disk, and the fluid gets the opposite force. Accurate for thrust, torque and the slipstream on coarse lattices. Resolved blades: the propeller mesh is voxelized and moved every few LBM steps; the loads come from the momentum exchange on the staircase blades, which needs a very fine lattice to be meaningful: ≥ 100 cells across the diameter and ≥ 10 across the blade chord (with 30 across the diameter the torque of the propeller example came out 20 times the blade-element value; the model check warns below these numbers). Immersed boundary: markers on the blade surfaces turn with the rotor every LBM step and force the fluid to the blade velocity (no staircase, no thickening of thin blades); thrust and torque are the sum of the marker forces. For flexible blades build them as FE parts on a hub body and use CFD Immersed Bodies with the detailed coupling."),
                int("blades", "Number of blades", "Geometry", 2),
                num("diameter", "Diameter", "Geometry", "m", 0.254),
                num("pitch", "Geometric pitch", "Geometry", "m", 0.114).help("Advance per revolution of the blade's chord line: blade angle β(r) = atan(pitch / (2πr)). A 10×4.5 in propeller: 0.254 m × 0.114 m."),
                num("hub", "Hub diameter", "Geometry", "m", 0.03),
                num("chord_root", "Root chord", "Geometry", "m", 0.025),
                num("chord_tip", "Tip chord", "Geometry", "m", 0.012),
                num("tc", "Thickness / chord", "Geometry", "-", 0.1),
                choice("sense", "Rotation", "Geometry", SENSES, SENSES[0]).help("Direction of rotation (seen from behind, looking along the thrust) in which the blades produce thrust. A positive shaft speed turns the rotor this way."),
                vec3("pos", "Position", "Placement", "m", [0.0; 3]).help("Rotor center: world position, or offset in the mount body frame."),
                vec3("axis", "Thrust axis", "Placement", "-", [0.0, 0.0, 1.0]).help("Direction of the thrust (world, or mount body frame)."),
                func("rpm", "Speed (shaft open)", "Drive", "t [s]", "rpm", FnSpec::Const { v: 5000.0 }),
                num("spacing", "Marker spacing (cells)", "Geometry", "-", 0.7).when("model", &["Resolved blades (immersed boundary, element-wise loads)"]).help("Distance of the immersed boundary markers on the blade surfaces in lattice cells."),
                boolean("wall_model", "Log-law wall model (high Reynolds numbers)", "Geometry", false).when("model", &["Resolved blades (immersed boundary, element-wise loads)"]).help("Log-law slip velocity at the blade markers where the first cells are outside the viscous sublayer (see CFD Immersed Body)."),
                num("rpm_max", "Top speed expected", "Drive", "rpm", 8000.0).help("Sets the LBM time step (resolved blades: the blade tip speed; actuator disk: the slipstream speed); keep it above the highest speed reached."),
                num("mic_dist", "Microphone distance", "Noise", "m", 1.5).help("Observer for the tonal rotor noise (Gutin: loading noise of thrust and torque at the blade passing harmonics, compact blades at 0.8 R)."),
                num("mic_angle", "Microphone angle from the thrust axis", "Noise", "deg", 100.0),
                int("harmonics", "Blade passing harmonics", "Noise", 4),
                num("c0", "Speed of sound", "Noise", "m/s", 343.0),
            ],
        ),
        cc(
            "cfd_probe",
            "CFD Flow Probe",
            "⌖",
            "Samples the flow at a point: velocity, speed, gauge pressure, its fluctuation (sound pressure, listenable in the Audio tab and usable as the source strength of an acoustic model through 'Study output channel') and temperature.",
            vec![fp("domain", Side::Top)],
            vec![
                vec3("pos", "Position", "Main", "m", [0.5, 0.0, 0.0]).help("World position (moves with the box when the domain follows a body)."),
                num("tau", "Mean-pressure time constant", "Main", "s", 0.02).help("The sound pressure is the pressure minus its running mean over this time."),
                text("ref_probe", "Reference probe (name)", "Main", "").help("Name of another CFD Flow Probe of the same domain: adds the channels 'pressure difference' (this probe minus the reference, including the hydrostatic part ρ·g·Δx that the lattice leaves out, e.g. the pressure drop of a channel or a filter) and, with heat transfer on, 'temperature difference'. Empty: none."),
            ],
        ),
    ]
}

/// Usage notes of a CFD component kind (component documentation).
pub fn notes(kind: &str) -> &'static str {
    match kind {
        "cfd_domain" => "The domain runs in a FluidX3D helper process (omp-fluidx3d-2d / -3d, with a -thermal variant for heat transfer) on an OpenCL device: a GPU, or a CPU OpenCL runtime (PoCL, Intel CPU runtime). The run log lists the device, the lattice, the cell size, the LBM time step and the memory.\n\nUnits: the lattice is scaled so that the reference speed is the lattice velocity (≤ 0.15); the LBM time step follows as Δt = u_lat·Δx / U_ref. Each Run Setup step advances the lattice by Δt_study / Δt LBM steps (a step shorter than one LBM step skips the flow update).\n\nFollowing a body ('follow' wired): the box moves with the body (translation only) and is not an inertial frame: the far field is the free stream minus the body's velocity, and the fluid gets the fictitious force −ρ·a of the body's acceleration (not with heat transfer on, whose lattice volume force is the gravity of the buoyancy).\n\nStability: the run log warns when τ − 1/2 < 0.01 on a 2D lattice, when the thermal relaxation time τ_T = 2·α_lat + 1/2 is that close to 1/2, and when the flow exceeds a lattice velocity of 0.3; a lattice that diverges (non-finite velocities or loads) stops the run with an error.\n\nCoupling (one exchange per Run Setup step, staggered like the other networks): the poses and velocities of the wired bodies and rotor shafts at the start of the step are sent to the lattice, it runs over the step, and the mean fluid forces and torques of the step act on Chrono during its step. Heat flows reach the thermal network after the step.\n\nFluid–structure coupling: 'Per object' leaves the simplified / detailed choice to each body and rotor; 'Simplified for every object' and 'Detailed for every object' switch the whole domain at once (e.g. as a case parameter, to compare the two on one model).\n\nCFD runs in the Transient study only. 3D uses FP16 storage of the distribution functions and the Smagorinsky–Lilly subgrid model (high Reynolds numbers); 2D uses FP32 without a subgrid model.",
        "cfd_body" => "Flexible bodies: wire 'body' to a connection area of an FE part that holds its whole wetted surface (in the FE part editor: an area with 'All nodes'): a solid's boundary faces, a shell's elements (both sides wetted), or beam / cable elements with their section. A 2D domain couples beams and cables in the x–y plane, and shells and solids through their cross-section with the plane z = the box center's z (the part must cross it). The part must use the elastic physics (not a multiphysics part); modally reduced parts work (the loads on their internal nodes are projected on the modes).\n\nCoupling, simplified: the part's surface in its initial shape (a shell as a slab two cells thick, beams as prisms at least two cells wide) is voxelized as a rigid solid that follows the best-fit rigid motion of the nodes (centroid, Horn's rotation, mean velocity, angular velocity), and the resultant force and torque of the momentum exchange are spread over the nodes like on a rigid body (area / length weights). It captures the overall load and the rigid motion, not the load distribution.\n\nCoupling, detailed (immersed boundary method, Uhlmann direct forcing): markers about 'Marker spacing' cells apart on every element of the surface (sub-triangles of the faces; rings around beam sections that turn with the beam nodes — bending and twist —, or a line of markers when the section is thinner than the spacing) move with the deformed structure: every LBM step the fluid velocity at each marker is interpolated and the fluid gets the force that brings it to the marker's velocity (between two exchanges the markers advance with the best-fit rigid motion plus their own deformation velocity, so spinning blades stay on their circles). The mean marker forces of the step go, with the weights that place each marker on its element, to the element's nodes, and the moments of the section markers about a beam's axis to its rotational nodes: pressure and shear act element-wise, so bending, twist, flutter and aeroelastic deflection follow from the fluid. The domain's 'Immersed boundary forcing passes' repeat the forcing within each LBM step (multi-direct forcing) for a tighter wall. Rigid bodies can use it too (the marker forces add up to the resultant). The surface pressure is sampled by probes 'Pressure / wall-model probe distance' cells off the surface, outside the diffuse forcing band (shells: the difference between the probes on both sides); it is stored with the result frames and colors the FE part in the 3D view of the CFD results; channels: max. / min. surface pressure, min. C_p, elastic deformation (mean deviation from the best-fit rigid motion), max. displacement, max. nodal fluid load. The forcing is diffuse over about two cells, so the probes still need the thinnest feature (chord, diameter) resolved with several cells (≥ 8 for pressure distributions near leading edges). At high Reynolds numbers, where the first cells lie outside the viscous sublayer, switch on the 'Log-law wall model': the markers then impose the log-law slip velocity (closed surfaces), so the wall shear follows the log law instead of the under-resolved velocity gradient. The fluid enclosed by a closed marker surface (solids, beam tubes, rigid bodies, rotor blades) is accelerated with the body by the markers; its momentum rate (volume × fluid density × the acceleration of the rigid motion, with the rotational terms) is added back to the loads.\n\nStaggered coupling: one exchange per Run Setup step (structure state at the start, the mean fluid loads of the step act during it). Light structures in a dense fluid (water) can become unstable (added mass): use a smaller Run Setup step and a 'Load relaxation' below 1. For spinning flexible blades set 'Highest surface speed expected' to the tip speed so that the lattice time step resolves it.\n\nGeometry from the wired body: its Chrono visualization (box, sphere, cylinder, mesh, convex hull) in the body frame; 2D uses its x–y outline. Unwired, the body is fixed at its position.\n\nGravity: with 'Gravity' on in the domain and the body, the weight of the displaced fluid, −ρ·V·g, acts at the centroid of the shape's volume (2D: area × the box's z size; the shape must be closed). FE parts: solids get the hydrostatic pressure on their surface faces (select the whole surface), shells and beams the displaced volume of their thickness or section. The fluid is taken to surround the whole shape, also where it touches a wall or leaves the box.\n\nForces: the fluid force (FluidX3D force field on the solid cells) and its torque about the body's reference point act on the wired body when 'Apply the fluid force' is on. Channels: force and torque components, drag (along U∞) and lift (perpendicular: in 2D in the x–y plane, in 3D towards −gravity), C_d and C_l from the reference area, the lift/drag ratio L/D, heat flow, film coefficient, approach speed.\n\nHeat: with the heat port wired, the wall temperature is the temperature of that thermal node, and the heat flow into the fluid leaves the node (correlation: implicit conductance h·A to the local fluid temperature; resolved: the energy the wall-adjacent fluid cells held at the wall temperature give the fluid in the step).",
        "cfd_rotor" => "Actuator disk (default): the disk (two cells thick, from the hub to the tip) is split into 12 annuli. After every exchange the lattice velocity is sampled on a ring in each annulus; blade element theory gives the section loads from the relative wind (axial inflow, blade speed minus swirl), the blade angle β = atan(pitch/(2πr)), the chord of the taper and a NACA 00xx polar (lift slope 0.9·2π, stall at 12°, flat plate beyond), with Prandtl's tip loss. The thrust and the swirl force of each annulus act on the fluid cells of the annulus (opposite sign, FluidX3D force field), so the lattice computes the slipstream, the induced inflow and the interaction with bodies, the ground or other rotors. The LBM time step follows the slipstream speed, not the tip speed. Use ≥ 10 cells across the diameter.\n\nImmersed-boundary blades: the same blade geometry (without thickening) carries immersed boundary markers that turn with the rotor every LBM step (rigid rotation between the exchanges); thrust, torque and side loads are the sums of the marker forces. Smooth loads from ≥ 4 (better ≥ 8) cells across the chord; the LBM time step follows the tip speed. Flexible blades: build the blades as FE parts fixed to a hub body that a revolute joint and motor turn, and couple each blade with a CFD Immersed Body (detailed coupling).\n\nResolved blades: the blades are generated from the geometry (constant geometric pitch, NACA 00xx sections, linear taper; sections thinner than 1.6 cells are thickened) and re-voxelized as they turn; the loads are the momentum exchange on the staircase blades (time-averaged over every LBM step). This needs a 3D domain and a lattice far finer than the actuator disk (≥ 100 cells across the diameter, blade chords ≥ 10 cells); coarser, the loads are dominated by voxelization errors.\n\nCoupling: the shaft speed and angle come from Chrono; the aerodynamic torque about the axis loads the shaft (as a torque between the shaft and the air), the thrust and the remaining forces and moments act on the mount body. The yaw reaction reaches the mount through the drive: wire the motor's (or engine's) 'housing' port to the mount body and its stator takes the reaction of the drive torque. Without a shaft (speed rpm(t)) the drive is taken to sit on the mount, which then also takes the aerodynamic torque about the axis. Coefficients use n = rpm/60, D, the fluid density and the axial flow speed V of the far field (seen by the rotor): C_T = T/(ρn²D⁴), C_P = P/(ρn³D⁵), J = V/(nD), η = T·V/P, figure of merit T^1.5/(P·√(2ρA)).\n\nNoise: Gutin's formula for the tonal loading noise at the blade passing harmonics m·B·n (thrust and torque as compact sources at 0.8 R) gives the SPL per harmonic, the tonal OASPL and a synthesized sound pressure signal (Audio tab; also usable as an acoustic source channel).",
        "cfd_probe" => "Samples the nearest lattice cell after every exchange. The gauge pressure is c_s²·(ρ − 1) in lattice units scaled by ρ·(Δx/Δt)²; the lattice Boltzmann method is weakly compressible, so acoustic waves travel at the lattice speed of sound, not the physical one: use the fluctuation for hydrodynamic (near-field) pressure, not for far-field acoustics.",
        _ => "",
    }
}
