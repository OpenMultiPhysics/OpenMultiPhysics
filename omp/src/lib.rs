//! OpenMultiPhysics facade crate: re-exports [`omp_core`], [`omp_demos`] (as `demos`),
//! and [`omp_render`] (as `render`), and hosts the high-level application modules (`mcp`,
//! `scorecard`, `diff`, `usd_export`, `entrypoints`) plus the desktop GUI binary.

#![recursion_limit = "256"]

extern crate self as omp;

pub use omp_core::{
    VERSION, acoustics1d, aero, am, apps, assemble, assimilate, attest, audio, audit, bearing, biomed, builder, cfd, chem, chrono,
    circuit, colormap, comp, control, control_blocks, cosim, cosim_energy, daq, delphi_dc, demo_registry, docs,
    domain_registry, drivetrain,
    electrochem, exec, export, expr, fe, fluids, fmu_export, fmu_import, gas, gears, geom, geom2d, gltf_export, hash, hdf5,
    html3d, hyd, hydro, hydroelastic, impact, layout_flow, library, life, mag, materials, mechviz, mhd, migrate, model,
    mpm, opt, optics, pcb, pcm, pkg, plc, post, post3d, preflight, psychoacoustics, psychro, radiation, realtime,
    realtime_async, recorder, refrig, report, result_store, rf, robotics, rom, run, scope, scripts, sensors, soft, sph,
    stream, studies, subassembly, telemetry, tendon, thermal_net, thermviz, topopt, turbo, units, usd_crate, usd_import, usercode,
    validate, valvetrain, vbd, vehicle, versions, wbm_link, zipio,
};

pub use omp_demos as demos;

#[cfg(not(target_arch = "wasm32"))]
pub use omp_render as render;

/// Continuum PDE toolkit (`omp_core::pde` + native `wgpu` GPU CSR/Krylov solvers from `omp_render::pde_gpu`).
pub mod pde {
    pub use omp_core::pde::sparse::{C64, CsrMatrix, Scalar};
    pub use omp_core::pde::{
        Amg, AmgInfo, AmgOptions, Ams, AmsOptions, Coarsening, Cycle, IdentityPrecond, Ilu, Jacobi, LinearOperator,
        LinearSolverConfig, Method, PrecondKind, Preconditioner, Prolongation, RsInterpolation, RsOptions, Smoother,
        SolveStats, SolverOptions, Ssor, StopReason, accel, amg, ams, assembly, bicgstab, cg, cocg, dg, direct, eigen,
        field2d, fvm, gmres, krylov, linsolve, maxwell, mesh, minres, mixed, precond, quad, rf, rf_topopt_comps, rsamg,
        solid, space, sparse, vibroacoustic, vibroacoustic_cavity, weakform, weakform_ast,
    };
    pub use omp_core::topopt::pde_kernel as topopt;

    #[cfg(not(target_arch = "wasm32"))]
    pub mod gpu {
        pub use omp_render::pde_gpu::{
            AUTO_MIN_NNZ, Device, GpuCsr, GpuError, GpuInfo, GpuKrylov, Precision, auto_min_nnz, available,
            disabled_by_env, disabled_value, gpu_info, min_nnz_from, resolve_precision, status, try_solve, wants_gpu,
        };
    }

    #[cfg(target_arch = "wasm32")]
    pub use omp_core::pde::gpu;
}

/// Platform startup helpers (`omp_core::platform` + automatic runtime hook registration).
pub mod platform {
    pub use omp_core::platform::{CREATE_NO_WINDOW, LIB_SUBDIRS, config_dir, exe_dir, preload, roots, write_private};

    pub fn init() {
        omp_core::platform::init();
        crate::init_runtime();
    }
}

#[cfg(feature = "gui")]
pub mod app;
pub mod capabilities;
pub mod conformance;
pub mod diff;
pub mod entrypoints;
pub mod env_cmd;
#[cfg(feature = "gui")]
pub mod gui_entry;
pub mod mcp;
pub mod portal;
pub mod scorecard;
#[cfg(not(target_arch = "wasm32"))]
pub mod usd_export;

/// Remote execution and single-user local web portal (`omp_core::cloud` + `portal`).
pub mod cloud {
    pub use crate::portal;
    pub use omp_core::cloud::{
        client, cluster, http, job, reload_remote_pool, remote_pool, run_cli, run_on_workers, summary, worker,
    };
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
