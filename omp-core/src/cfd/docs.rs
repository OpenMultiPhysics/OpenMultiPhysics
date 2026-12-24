//! Domain-owned attribute help overrides and component reference notes for the CFD domain
//! (`cfd_*`, `omp-lbm`).

/// Per-attribute help overrides for `cfd_*` components.
pub fn specific_help(kind: &str, key: &str) -> Option<&'static str> {
    Some(match (kind, key) {
        ("cfd_domain", "dim") => {
            "Lattice dimension and velocity set (`omp-lbm`): 2D (D2Q9, x–y plane), 3D (D3Q19), or 3D (D3Q27). D3Q27 adds the 8 diagonal speeds for higher isotropy at higher VRAM and bandwidth cost; in Automatic compressibility mode, 3D D3Q19 upgrades to D3Q27 at Ma ≥ 1.20 when VRAM permits."
        }
        ("cfd_domain", "compressibility") => {
            "Selects low-Mach incompressible LBM (Ma < 0.30) or compressible calorically perfect ideal-gas LBM (`comp=1`) for transonic (0.30 ≤ Ma < 1.20), supersonic (1.20 ≤ Ma < 5.00), and hypersonic (Ma ≥ 5.00) gas flows. Automatic switches from Mach number while leaving low-Mach, water, VOF, and non-Newtonian runs unchanged."
        }
        ("cfd_domain", "gamma") => {
            "Constant specific heat ratio γ = c_p / c_v for calorically perfect ideal-gas compressible flow (air ≈ 1.4; valid range [1.02, 1.67]). Real-gas vibrational excitation (> 800 K) and dissociation/radiation (> 2000 K) are not modeled."
        }
        ("cfd_domain", "p_amb") => {
            "Ambient static pressure p₀ [Pa abs] for compressible ideal-gas flow. Sets Air preset density consistently via ρ₀ = p₀ / (R·T₀); gauge pressure is p₀·(ρ_lat·T̃ − 1)."
        }
        ("cfd_domain", "sutherland") => {
            "Enables Sutherland's temperature-dependent viscosity law μ(T) in compressible ideal-gas mode using air's constant S = 110.4 K (disable for non-air gases requiring constant dynamic viscosity)."
        }
        ("cfd_domain", "precision") => {
            "Storage precision of the distribution functions (`DDF`): Automatic uses FP32 in 2D and FP16S in 3D; FP32 uses 32-bit floats to avoid half-precision range limits at twice the DDF VRAM. Compressible ideal-gas mode (`comp=1`) always locks FP32."
        }
        ("cfd_domain", "free_surface") => {
            "Single-phase Volume-of-Fluid (`VOF`) free-surface tracking (`omp-lbm` Protocol v3) with Parker–Youngs normals, height-function/PLIC curvature, static wall contact angle θ_w, wave-maker inlets, and 2-way rigid 6-DOF body wetting forces. Incompatible with thermal lattices, species, gas-jet inlets, rotors, flexible FE parts, and immersed-boundary markers."
        }
        ("cfd_domain", "surface_tension") => {
            "Liquid–gas surface tension σ (N/m, water–air ≈ 0.0728 N/m), applied at interface cells as Laplace capillary pressure jump Δp = σ·κ."
        }
        ("cfd_domain", "contact_angle") => {
            "Static equilibrium wetting contact angle θ_w [deg] on solid walls in free-surface runs (< 90° hydrophilic, 90° neutral, > 90° hydrophobic)."
        }
        ("cfd_domain", "frozen_flow_after") => {
            "Simulation time [s] (> 0) at which momentum LBM freezes (`FROZEN_FLOW 1`) to advance thermal/scalar/reaction transport 10–50× faster on the steady velocity field."
        }
        ("cfd_domain", "precise_walls") => {
            "Interpolated bounce-back (Bouzidi, Firdaouss and Lallemand, Phys. Fluids 13, 2001) on voxelized solids: the wall sits at its true position inside the cell, second order (drag error about 1.1 % against about 2.8 % with staircase walls at 20 cells across a cylinder). Not available with free surface or the compressible lattice, not used by immersed-boundary objects; thermal walls stay staircase for temperature. Off: every object has half-way (staircase) walls and the model check warns; a body or rotor can also choose its own 'Wall'."
        }
        ("cfd_domain", "regime_blend") => {
            "Smooth speed-regime transition: a 2D incompressible lattice with τ − 1/2 < 0.005 switches the subgrid model on as a numerical stabilizer (not a turbulence model); the run log states the solver regime and warns within ±0.03 of Ma 0.30 and 1.20. Objects can leave their speed out of the regime-selecting Mach number with 'Sets the speed regime'. Off: abrupt switch at Ma 0.30, no 2D stabilizer, and the model check warns."
        }
        ("cfd_domain", "refine") => {
            "Grid refinement (`omp-lbm` levels): one box of the lattice runs at half the cell size and half the time step, coupled to the lattice around them (second order; Dupuis and Chopard 2003, Lagrava et al. 2012). Small objects and probes that ask for it get the box (see 'Refinement' of each object); the box keeps 4 cells from a closed domain face and is grown to hold any solid it would cut. Moving and turning solids move inside the box. A box that one translating object alone asks for follows it (the helper shifts it by whole cells with the object; it is sized for the object turning only, the object must be alone in the box and within 3 cells of nothing else, and the box cannot cross a periodic face or come within 4 cells of a closed one; the run log says so, and warns once where the box stops following). Otherwise, or with an explicit 'Refinement travel' of the object, the box does not follow: it holds the volume an object sweeps plus its 'Refinement travel', and an object that comes within 3 cells of a face of the box switches the refinement off (the run log warns at that time and names the object). The box runs through the startup ramp with the current helper. The run log gives the box and the fine cells, and the reason why none was sent when a component asked for one (heat transfer, free surface, compressible lattice, species, immersed boundaries, particles, porous zones, gas jet inlets, flexible structures, several devices, or an older `omp-lbm` that holds no objects, or no moving objects, on its levels or refuses a startup ramp). Off: no box and the model check warns."
        }
        ("cfd_domain", "refine_target") => {
            "An object that spans fewer base cells than this (smallest extent of its bounding box, a rotor its diameter) gets a refinement box when its own 'Refinement' is 'Domain setting'. Also sets the size of the box around a probe."
        }
        ("cfd_domain", "refine_margin") => {
            "Distance between an object and the faces of its refinement box, in object sizes (at least 4 base cells: the 3 cells of plain fluid the helper wants around a box and one for the voxel footprint). Zero or more."
        }
        ("cfd_domain", "refine_budget") => {
            "Largest number of fine cells (2^D per refined base cell) as a multiple of the base lattice cells. The merged box is shrunk by dropping the box of the largest object first, with a log line each; 0 allows no box. Zero or more."
        }
        ("cfd_domain", "subgrid") => {
            "Smagorinsky–Lilly eddy viscosity of the incompressible lattice. Automatic: 2D only as the stabilizer of the regime option (τ − 1/2 < 0.005); 3D off when the cell Reynolds number U_ref·Δx/ν = 3·u_lat/(τ − 1/2) is at most 10 (resolved flow: the model only adds numerical viscosity, −0.4 % Strouhal number and +0.5 % drag of a Re = 100 cylinder at 16 cells across), on above that. Free surface, heat transfer, the compressible lattice and non-Newtonian fluids keep it on. On / Off force it; Off at τ − 1/2 < 0.005 is unstable (model check warning)."
        }
        ("cfd_domain", "probe_sampling") => {
            "Interpolated: probes and every other sample of the flow (approach flow, actuator rings, inlet probes, particle drag) interpolate linearly between the centres of the surrounding cells (second order; solid and gas cells are left out). Nearest cell: the cell that contains the point (first order). Plane and volume output are not affected. Needs `omp-lbm` with `probe=2`; an older helper samples the nearest cell."
        }
        ("cfd_domain", "rheology") => "Newtonian or Carreau–Yasuda shear-dependent viscosity model (`RHEOLOGY`).",
        ("cfd_domain", "device") => {
            "Compute device ID as listed in the run log ('omp-cli cfd-devices'). −1 picks the fastest GPU (preferring CUDA over wgpu when both exist)."
        }
        ("cfd_domain", "devices") => {
            "Comma-separated compute device IDs (e.g. '0,1' for multi-GPU splitting or '0,0' for intra-GPU sub-domains) from 'omp-cli cfd-devices'; overrides 'device' when non-empty. All ids must belong to one compute runtime."
        }
        ("cfd_liquid", "source") => {
            "Initial liquid fill region (φ = 1) before the run starts: axis-aligned Box / rectangle, Sphere / circle, or bound Geometry Asset."
        }
        ("cfd_liquid", "center") => "Center of the initial liquid box/rectangle or sphere/circle in world meters.",
        ("cfd_liquid", "size") => "Full extents [m] of the initial liquid box or rectangle.",
        ("cfd_liquid", "radius") => "Radius [m] of the initial liquid sphere (3D) or circle (2D).",
        ("cfd_particles", "mode") => {
            "Passive tracers (RK2 trilinear advection, allowed in free-surface runs) or Two-way coupled (Schiller–Naumann / Stokes drag and buoyancy with Peskin impulse spreading onto the flow; single-phase only)."
        }
        ("cfd_particles", "count") => "Number of Lagrangian point particles seeded into the fluid domain.",
        ("cfd_particles", "rho_p") => "Solid density ρ_p (kg/m³) of each spherical particle.",
        ("cfd_particles", "diameter") => {
            "Particle diameter d (m). Two-way point-particle coupling assumes sub-grid particles d ≲ 0.5·Δx."
        }
        ("cfd_particles", "v0") => {
            "Initial particle velocity vector [m/s] (ignored by passive tracers, which match local fluid velocity)."
        }
        ("cfd_particles", "restitution") => {
            "Normal restitution coefficient e ∈ [0, 1] for elastic/inelastic rebound on solid walls."
        }
        ("cfd_particles", "stride") => {
            "Emit every k-th active particle into result frames and channel statistics (1 = all)."
        }
        ("cfd_particles", "seed") => {
            "Seed for deterministic initial particle placement inside boxes or geometry assets."
        }
        ("cfd_particles", "region") => {
            "Initial particle seeding volume/area: Box / rectangle, Point / single particle, or bound Geometry Asset."
        }
        ("cfd_particles", "center") => "Center [m] of the particle seed box or single-particle spawn point.",
        ("cfd_particles", "size") => "Full extents [m] of the particle seed box or rectangle.",
        _ => return None,
    })
}

/// Component documentation notes for `cfd_*` components.
pub fn channel_notes(kind: &str) -> Option<&'static str> {
    if super::defs::is_cfd(kind) { Some(super::defs::notes(kind)) } else { None }
}
