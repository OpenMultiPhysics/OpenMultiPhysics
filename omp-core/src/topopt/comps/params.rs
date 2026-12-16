//! Typed parameter schemas (`define_params!`) for all six `omp::topopt` model-map components.

use crate::model::Value;
use crate::params::P;

use super::{
    ASSEMBLY_KINDS, BUILD_DIRECTIONS, CUSTOM_CAD_PARAM_MODES, DRAW_MODES, FLUID_CHT_DIM_MODES, FLUID_CHT_PROBLEMS,
    HOUSING_SEARCH_METHODS, ISO_EXTRACT_METHODS, MOTOR_PARAM_MODES, MOTOR_PRESETS, MOTOR_SEARCH_METHODS,
    SOLID_3D_FILTERS, SOLID_3D_PROBLEMS, SOLID_ADV_PROBLEMS, WAVE_PROBLEMS,
};

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `topopt_ipm_motor`.
    pub struct TopoptIpmMotorParams {
        preset: choice("Motor preset", "Machine", MOTOR_PRESETS, MOTOR_PRESETS[0])
            .help("Baseline traction motor benchmark specification (stator geometry, ratings, and WLTC torque-speed envelope); stack length and max speed are overridden by wired map components."),
        param_mode: choice("Barrier parametrization", "Machine", MOTOR_PARAM_MODES, MOTOR_PARAM_MODES[0])
            .help("Implicit rotor flux-barrier representation: parametric Moving Morphable Voids (MMV capsules) or free-form cubic B-spline level-set pockets."),
        search_method: choice("Search algorithm", "Optimizer", MOTOR_SEARCH_METHODS, MOTOR_SEARCH_METHODS[0])
            .help("Multi-objective optimizer driving the 4-stage feasibility cascade: Auto, batch constrained EHVI Bayesian optimization, surrogate NSGA-II, CMA-ES, or Hybrid BO + local polish."),
        max_evals: int("Maximum evaluations", "Optimizer", 24)
            .help("Total candidate design evaluation budget including the initial Sobol DOE (clamped to [4, 400])."),
        init_doe: int("Initial Sobol DOE samples", "Optimizer", 10)
            .help("Number of space-filling Sobol design-of-experiments samples evaluated before adaptive search begins (2 ≤ init_doe ≤ max_evals)."),
        overspeed_factor: num("Overspeed multiplier", "Constraints", "-", 1.10)
            .help("Structural centrifugal stress is evaluated at overspeed_factor * speed_max_rpm."),
        pm_temp_c: num("Magnet hot temperature", "Constraints", "degC", 150.0)
            .help("Permanent-magnet operating temperature used to evaluate remanence derating and hot demagnetization margin, in [−40, 260] °C [°C]."),
        min_bridge_mm: num("Minimum radial bridge", "Constraints", "mm", 1.0)
            .help("Minimum allowable outer rotor iron bridge thickness enforced by Stage-0 SDF DFM gating [mm]."),
        sigma_allow_mpa: num("Allowable overspeed stress", "Constraints", "MPa", 320.0)
            .help("Maximum allowable peak von Mises centrifugal stress in the rotor laminations at overspeed (Stage-1 constraint) [MPa]."),
        run_uq: int("Run manufacturing tolerance UQ (0/1)", "Uncertainty Quantification", 0)
            .help("Set to 1 to run post-optimization Monte Carlo manufacturing tolerance uncertainty quantification on the selected Pareto design (0 disables)."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `topopt_implicit_housing`.
    pub struct TopoptImplicitHousingParams {
        assembly_kind: choice("3D implicit assembly", "Assembly", ASSEMBLY_KINDS, ASSEMBLY_KINDS[0])
            .help("3D implicit SDF structure to optimize: 8-variable cast ribbed gearbox housing, 6-variable spatially graded Gyroid / Schwarz-P / Diamond TPMS sandwich panel, or Custom CAD Domain (Mode B/D) from the connected CAD assembly."),
        custom_param_mode: choice("Custom CAD parametrization", "Assembly", CUSTOM_CAD_PARAM_MODES, CUSTOM_CAD_PARAM_MODES[0])
            .help("Implicit parametrization used when assembly_kind is Custom CAD Domain (Mode B/D): 3D B-Spline level-set void carving (Mode B), graded TPMS cellular infill (Mode D), or Moving Morphable Capsules (Mode A)."),
        search_method: choice("Search algorithm", "Optimizer", HOUSING_SEARCH_METHODS, HOUSING_SEARCH_METHODS[0])
            .help("Multi-objective optimizer over the implicit design parameters: Auto, batch constrained EHVI Bayesian optimization, surrogate NSGA-II, CMA-ES, or Hybrid BO + local shape-adjoint polish."),
        max_evals: int("Maximum evaluations", "Optimizer", 16)
            .help("Total 3D design candidate evaluation budget including initial Sobol DOE (clamped to [4, 300])."),
        init_doe: int("Initial Sobol DOE samples", "Optimizer", 8)
            .help("Number of initial Sobol design-of-experiments samples before adaptive optimization begins (2 ≤ init_doe ≤ max_evals)."),
        sigma_allow_mpa: num("Allowable von Mises stress", "Constraints", "MPa", 180.0)
            .help("Maximum allowable peak von Mises stress from the conforming 3D Tet4 static elasticity solve [MPa]."),
        enable_modal: int("Enable 3D modal frequency stage (0/1)", "Constraints", 0)
            .help("Set to 1 to include a 3D Tet4 modal eigenvalue stage enforcing f_1 ≥ f1_min_hz (0 skips modal analysis)."),
        f1_min_hz: num("Minimum fundamental frequency f1", "Constraints", "Hz", 350.0)
            .help("Lower bound on the first structural natural frequency f_1 enforced when enable_modal = 1 [Hz]."),
        mesh_size_mm: num("Target 3D Tet4 mesh size", "Mesh & Benchmark", "mm", 14.0)
            .help("Gearbox effective range 9-16 mm; TPMS panels scale by 0.28x into 2.8-4.2 mm."),
        rebuild_bench_samples: int("Lights-out rebuild benchmark samples (0: off)", "Mesh & Benchmark", 20)
            .help("Number of random Sobol designs tested for watertight SDF surface rebuild reliability (0 disables; clamped to [0, 200])."),
        run_uq: boolean("Run manufacturing tolerance UQ", "Verification & UQ", false)
            .help("Run post-optimization Tier-3 Latin-Hypercube manufacturing tolerance uncertainty quantification around the winning 3D design."),
        verify_tet10: boolean("Verify winner with quadratic Tet10 FEA", "Verification & UQ", false)
            .help("Re-mesh and verify the winning 3D candidate with high-fidelity quadratic Tet10 static stress and modal analysis."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `topopt_fluid_cht`.
    pub struct TopoptFluidChtParams {
        dim_mode: choice("Spatial dimension", "Problem", FLUID_CHT_DIM_MODES, FLUID_CHT_DIM_MODES[0])
            .help("Choose 2D (Planar) staggered-MAC fluid/CHT optimization or full 3D (Volumetric) Darcy-Brinkman fluid/CHT with 3D Marching Tetrahedra channel extraction and VolumeField3D output."),
        problem: choice("Benchmark problem", "Problem", FLUID_CHT_PROBLEMS, FLUID_CHT_PROBLEMS[0])
            .help("Darcy-Brinkman fluid/CHT optimization case: Cold Plate CHT, Multi-Die SiC Inverter Cold Plate, 90-deg Pipe Bend, Diffuser (2D), Implicit Channel CHT (2D MMV), or Manifold Splitter 3D."),
        nx: int("Cells along x", "Grid & Flow", 24)
            .help("Number of staggered MAC finite-volume cells along x (2D: [8, 120]; 3D: [4, 48])."),
        ny: int("Cells along y", "Grid & Flow", 14)
            .help("Number of staggered MAC finite-volume cells along y (2D: [6, 100]; 3D: [4, 40])."),
        nz: int("Cells along z (3D mode)", "Grid & Flow", 6)
            .help("Number of staggered MAC finite-volume cells along z when dim_mode is 3D (Volumetric) (clamped to [3, 32])."),
        vol_frac: num("Target fluid volume fraction", "Grid & Flow", "-", 0.45)
            .help("Maximum allowable fraction of the design domain occupied by fluid channels (1 − solid fraction), in (0.05, 0.95) [-]."),
        reynolds: num("Characteristic Reynolds number", "Grid & Flow", "-", 20.0)
            .help("Characteristic laminar flow Reynolds number scaling viscosity and inertial convection (0 disables Navier-Stokes convection for Stokes flow) [-]."),
        weight_pressure: num("Pressure-drop Pareto weight", "Optimizer", "-", 0.5)
            .help("Scalarization weight in [0, 1] balancing pressure drop / hydraulic dissipation against thermal objective (0: pure cooling, 1: pure low pressure drop) [-]."),
        max_iter: int("Maximum iterations / evaluations", "Optimizer", 35)
            .help("Maximum number of MMA continuum iterations (or Bayesian optimization evaluations for Implicit Channel CHT), clamped to [2, 300]."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `topopt_solid_adv`.
    pub struct TopoptSolidAdvParams {
        problem: choice("Structural / thermal benchmark", "Problem", SOLID_ADV_PROBLEMS, SOLID_ADV_PROBLEMS[0])
            .help("2D unstructured Tri3 MMA formulation: stress-constrained or Langelaar 45° AM-overhang brackets, compliant inverter/gripper, modal cantilever, thermal heat spreader, or Connected Part (from map)."),
        cad_asset: text("Linked CAD assembly / geometry ID", "Domain & Mesh", "")
            .help("Optional Project::assemblies or Project::geoms ID rasterized into the 2D active design domain and passive keep-in/keep-out masks."),
        nx: int("Grid cells along x", "Domain & Mesh", 28)
            .help("Background grid resolution along x used to generate the 2D Tri3 mesh (clamped to [6, 120])."),
        ny: int("Grid cells along y", "Domain & Mesh", 14)
            .help("Background grid resolution along y used to generate the 2D Tri3 mesh (clamped to [4, 80])."),
        vol_frac: num("Target volume fraction", "Optimizer", "-", 0.45)
            .help("Upper bound on the mean solid material volume fraction over the active design domain, in (0.05, 0.95) [-]."),
        r_min: num("Filter radius (cells)", "Optimizer", "-", 1.6)
            .help("Cone density-filter radius in grid cell widths enforcing a minimum structural member size (at least 0.5) [-]."),
        sigma_allow_mpa: num("Allowable von Mises stress", "Constraints", "MPa", 220.0)
            .help("Upper bound on the qp-relaxed Kreisselmeier-Steinhauser aggregated von Mises stress in stress-constrained problems [MPa]."),
        max_iter: int("Maximum MMA iterations", "Optimizer", 40)
            .help("Maximum number of generalized Method of Moving Asymptotes (MMA) design iterations (clamped to [2, 200])."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `topopt_solid_3d`.
    pub struct TopoptSolid3dParams {
        problem: choice("3D structural problem", "Problem", SOLID_3D_PROBLEMS, SOLID_3D_PROBLEMS[0])
            .help("3D continuum Hex8 benchmark (Cantilever Bracket, L-Bracket, Aerospace Clevis, MBB Beam) or Connected CAD Domain extracted from the wired fe_solid part and CAD assembly."),
        nx: int("Voxels along x", "Grid & Filter", 18)
            .help("Number of Hex8 voxels along the x axis (clamped to [4, 80])."),
        ny: int("Voxels along y", "Grid & Filter", 8)
            .help("Number of Hex8 voxels along the y axis (clamped to [2, 60])."),
        nz: int("Voxels along z", "Grid & Filter", 10)
            .help("Number of Hex8 voxels along the z axis (clamped to [2, 60])."),
        vol_frac: num("Target volume fraction", "Optimizer", "-", 0.30)
            .help("Upper bound on solid material volume fraction over the active 3D design domain, in (0.05, 0.95) [-]."),
        r_min: num("Filter radius (voxels)", "Grid & Filter", "-", 1.6)
            .help("Density filter radius in voxel widths enforcing minimum 3D member size (at least 0.5) [-]."),
        filter_type: choice("Density filter", "Grid & Filter", SOLID_3D_FILTERS, SOLID_3D_FILTERS[0])
            .help("Spatial regularization filter: radial linear Cone Density or 3D Helmholtz PDE filter."),
        heaviside_beta: num("Heaviside max sharpness beta", "Optimizer", "-", 8.0)
            .help("Maximum tanh Heaviside continuation sharpness beta_max (0 disables Heaviside projection) [-]."),
        max_iter: int("Maximum iterations", "Optimizer", 35)
            .help("Maximum number of OC/MMA topology optimization iterations (clamped to [2, 200])."),
        am_overhang: boolean("3D Langelaar 45-deg AM overhang", "Manufacturing (DfAM / DFM)", false)
            .help("Enable 3D Langelaar 5-neighbor layer-by-layer 45-degree self-supporting AM overhang filter along build_dir."),
        build_dir: choice("Build / pull direction", "Manufacturing (DfAM / DFM)", BUILD_DIRECTIONS, BUILD_DIRECTIONS[0])
            .help("Cardinal 3D axis used by the Langelaar AM overhang filter and casting/extrusion draw-direction filter."),
        draw_mode: choice("Casting / extrusion draw filter", "Manufacturing (DfAM / DFM)", DRAW_MODES, DRAW_MODES[0])
            .help("Optional casting or extrusion draw-direction manufacturing filter along build_dir."),
        max_member_vol_frac: num("Max local volume fraction (0: off)", "Manufacturing (DfAM / DFM)", "-", 0.0)
            .help("When > 0 (e.g. 0.60), enforces Wu-Guest P-norm local neighborhood volume cap limiting maximum member thickness and encouraging truss/infill ribs [-]."),
        void_drain_factor: num("Virtual-void powder-drain cap (0: off)", "Manufacturing (DfAM / DFM)", "-", 0.0)
            .help("When > 0 (e.g. 4.0), enforces Li et al. virtual-Poisson enclosed-void constraint T_agg <= void_drain_factor * T_open for LPBF powder removal [-]."),
        check_buckling: boolean("Post-solve 3D buckling check", "Verification & Export", false)
            .help("Compute the lowest linearized critical buckling load factor lambda_1 on the final 3D Hex8 topology via eval_buckling_unstructured."),
        iso_method: choice("3D surface extraction", "Verification & Export", ISO_EXTRACT_METHODS, ISO_EXTRACT_METHODS[0])
            .help("3D iso-surface extraction method for the preview and CAD/AM export mesh: Marching Tetrahedra or Dual Contouring."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `topopt_wave`.
    pub struct TopoptWaveParams {
        problem: choice("Wave inverse-design problem", "Problem", WAVE_PROBLEMS, WAVE_PROBLEMS[0])
            .help("2D complex-Helmholtz inverse-design benchmark: RF WR-90 bandpass filter, TE10→TE20 mode converter, 90° dielectric bend, acoustic reactive muffler, or outdoor sound barrier."),
        nx: int("Physical elements along x", "Mesh & Optimizer", 28)
            .help("Number of finite elements along the physical wave-propagation x direction inside the UPML terminations (clamped to [12, 120])."),
        ny: int("Physical elements along y", "Mesh & Optimizer", 14)
            .help("Number of finite elements across the transverse y direction of the waveguide or acoustic domain (clamped to [6, 80])."),
        vol_frac: num("Maximum solid volume fraction", "Mesh & Optimizer", "-", 0.50)
            .help("Upper bound on the mean solid/dielectric material volume fraction inside the wave design region, in (0.05, 0.98) [-]."),
        max_iter: int("Maximum MMA iterations", "Mesh & Optimizer", 25)
            .help("Maximum number of Wirtinger-adjoint MMA iterations across the Heaviside continuation schedule (clamped to [2, 200])."),
    }
}

/// Evaluates a boolean parameter while preserving backward compatibility with legacy numeric `0`/`1`
/// values stored in `comp.params` (or case parameters evaluating to `0.0`/`1.0`).
pub(super) fn bool_or_num(p: &P<'_>, key: &str, typed: bool) -> bool {
    if typed {
        return true;
    }
    match p.comp.params.get(key) {
        Some(Value::Int(i)) => *i != 0,
        Some(Value::Num(v)) => v.abs() > 0.5,
        Some(Value::Param(_)) => p.num(key).map(|v| v.abs() > 0.5).unwrap_or(false),
        _ => false,
    }
}
