//! OpenMultiPhysics facade crate: re-exports [`omp_core`], [`omp_demos`] (as `demos`),
//! and [`omp_render`] (as `render`), and hosts the high-level application modules (`mcp`,
//! `scorecard`, `diff`, `usd_export`, `entrypoints`) plus the desktop GUI binary.

#![recursion_limit = "256"]

pub use omp_core::{
    VERSION, acoustics1d, am, apps, assemble, assimilate, attest, audio, audit, bearing, biomed,
    cfd, chem, chrono, circuit, colormap, comp, control, control_blocks, cosim, daq,
    delphi_dc, demo_registry, docs, drivetrain, electrochem, export, expr, fe, fluids, fmu_export,
    fmu_import, gas, gears, geom, geom2d, gltf_export, hash, hdf5, html3d, hyd, hydro,
    hydroelastic, impact, layout_flow, library, life, mag, materials, mechviz, mhd, migrate, model,
    mpm, opt, optics, pcb, pcm, pkg, plc, post, post3d, preflight, psychoacoustics, psychro, radiation,
    realtime, realtime_async, recorder, refrig, report, robotics, rom, run, scope, scripts, sensors, soft, sph,
    stream, studies, subassembly, tendon, thermal_net, thermviz, topopt, turbo, units, usd_crate,
    usd_import, usercode, validate, valvetrain, vbd, vehicle, versions, wbm_link,
};

pub use omp_demos as demos;

#[cfg(not(target_arch = "wasm32"))]
pub use omp_render as render;

/// Continuum PDE toolkit (`omp_core::pde` + native `wgpu` GPU CSR/Krylov solvers from `omp_render::pde_gpu`).
pub mod pde {
    pub use omp_core::pde::{
        Ams, AmsOptions, Amg, AmgInfo, AmgOptions, Coarsening, Cycle, IdentityPrecond, Ilu,
        Jacobi, LinearOperator, LinearSolverConfig, Method, PrecondKind, Preconditioner,
        Prolongation, RsInterpolation, RsOptions, Smoother, SolveStats, SolverOptions, Ssor,
        StopReason, accel, amg, ams,
        assembly, bicgstab, cg, cocg, dg, direct, eigen, field2d, fvm, gmres, krylov, linsolve,
        maxwell, mesh, minres, mixed, precond, quad, rf, rf_topopt_comps, rsamg, solid, space,
        sparse, topopt, vibroacoustic, vibroacoustic_cavity, weakform, weakform_ast,
    };
    pub use omp_core::pde::sparse::{C64, CsrMatrix, Scalar};

    #[cfg(not(target_arch = "wasm32"))]
    pub mod gpu {
        pub use omp_render::pde_gpu::{
            AUTO_MIN_NNZ, Device, GpuCsr, GpuError, GpuInfo, GpuKrylov, Precision, auto_min_nnz,
            available, disabled_by_env, disabled_value, gpu_info, min_nnz_from, resolve_precision,
            status, try_solve, wants_gpu,
        };
    }

    #[cfg(target_arch = "wasm32")]
    pub use omp_core::pde::gpu;
}

/// Platform startup helpers (`omp_core::platform` + automatic runtime hook registration).
pub mod platform {
    pub use omp_core::platform::{
        CREATE_NO_WINDOW, LIB_SUBDIRS, config_dir, exe_dir, preload, roots, write_private,
    };

    pub fn init() {
        omp_core::platform::init();
        crate::init_runtime();
    }
}

pub mod diff;
pub mod entrypoints;
pub mod mcp;
pub mod portal;
pub mod scorecard;
#[cfg(not(target_arch = "wasm32"))]
pub mod usd_export;

/// Remote execution and single-user local web portal (`omp_core::cloud` + `portal`).
pub mod cloud {
    pub use omp_core::cloud::{client, cluster, http, job, remote_pool, run_cli, run_on_workers, summary, worker};
    pub use crate::portal;
}

/// Registers the `omp-demos`, `omp-render` (`pde_gpu`), and `usd_export` hooks with `omp-core`.
/// Idempotent and safe to call multiple times.
pub fn init_runtime() {
    omp_demos::register();
    #[cfg(not(target_arch = "wasm32"))]
    {
        omp_render::register();
        crate::usd_export::register();
    }
}
