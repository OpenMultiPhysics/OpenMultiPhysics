//! Cross-solver lattice-update-rate reference record (FluidX3D empty 256³ D3Q19 MLUPS table)
//! and clean-room `omp-lbm` empty 3D D3Q19 periodic-box verification.
//!
//! Policy:
//! - Published FluidX3D MLUPS figures are stored strictly as informational performance metadata
//!   in `data/lattice_update_rate.json` and are **NEVER** asserted on as a pass/fail criterion.
//! - This test validates:
//!   1. Self-consistency of the recorded JSON benchmark metadata (positive MLUPS entries,
//!      non-empty public source URL, D3Q19 256³ specification).
//!   2. Clean-room functional execution of `omp-lbm` on an empty periodic 3D D3Q19 box (gated on
//!      `require_lbm()`): finite outputs, zero spurious drift on a uniform quiescent box, and
//!      prints the measured informational MLUPS alongside the published reference table without
//!      asserting on throughput or wall-clock time.
//!
//! Reference provenance:
//! - Solver: FluidX3D (published performance table only; clean-room implementation).
//! - Source: https://github.com/ProjectPhysX/FluidX3D
//! - Date read: 2026-12-17.
//! - Published performance metrics: recorded in `data/lattice_update_rate.json` (informational
//!   only; never asserted on).

use crate::common::*;
use serde::Deserialize;

#[derive(Deserialize)]
struct MlupsEntry {
    solver: String,
    hardware: String,
    grid: String,
    mlups: f64,
}

#[derive(Deserialize)]
struct BenchDef {
    stencil: String,
}

#[derive(Deserialize)]
struct LatticeRateDataset {
    source: String,
    benchmark_definition: BenchDef,
    published_performance: Vec<MlupsEntry>,
}

fn load_dataset() -> LatticeRateDataset {
    serde_json::from_str(include_str!("data/lattice_update_rate.json"))
        .expect("parse data/lattice_update_rate.json")
}

#[test]
fn fluidx3d_reference_metadata_and_omp_lbm_empty_d3q19_box_smoke() {
    let data = load_dataset();
    assert!(data.source.starts_with("https://"), "public source URL required");
    assert_eq!(data.benchmark_definition.stencil, "D3Q19");
    assert!(!data.published_performance.is_empty());
    for entry in &data.published_performance {
        assert!(entry.mlups > 0.0 && entry.mlups.is_finite(), "invalid MLUPS in {}", entry.hardware);
        println!("Reference (informational): {} on {} ({}): {:.0} MLUPS", entry.solver, entry.hardware, entry.grid, entry.mlups);
    }

    if !require_lbm() {
        return;
    }

    // Run a clean empty periodic 3D D3Q19 cubic box (32^3 = 32,768 cells) in `omp-lbm` to verify
    // zero-body periodic stability and finite probe outputs. Throughput is printed purely for
    // informational logging and is never asserted on.
    let n_side = 32_i64;
    let mut bld = B::new("Empty periodic D3Q19 box", "");
    let dom = bld.add(
        "cfd_domain",
        "Box3D",
        0.0,
        0.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("cells", i(n_side)),
            ("u_inf", f(FnSpec::Const { v: 0.0 })),
            ("u_ref", n(1.0)),
            ("u_lat", n(0.05)),
            ("bc_x", ch("Periodic")),
            ("bc_y", ch("Periodic")),
            ("bc_z", ch("Periodic")),
            ("frame_px", i(16)),
            ("vol_cells", i(0)),
        ],
    );
    bld.set_geom(dom, box_asset("Box3D", [0.0; 3], [0.32, 0.32, 0.32], [0.0; 3]));
    let probe = bld.add("cfd_probe", "Center", 150.0, 0.0, &[("pos", v3(0.0, 0.0, 0.0))]);
    bld.con(probe, "domain", dom, "objects");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 0.05;
    p.study.dt = 0.005;
    p.study.out_dt = 0.005;

    let t0 = Instant::now();
    let r = run(&p, 0);
    let wall_s = t0.elapsed().as_secs_f64();
    assert_run_finite("lattice_update_rate_empty_box", &r);

    // A quiescent periodic box must remain quiescent (no spurious velocity drift).
    let speed = channel(&r, "Center", "speed");
    let max_speed = speed.iter().cloned().fold(0.0_f64, f64::max);
    println!(
        "omp-lbm empty {n_side}^3 D3Q19 box: wall={wall_s:.3} s (informational only), max quiescent speed={max_speed:.3e} m/s"
    );
    assert!(max_speed < 1e-4, "quiescent periodic D3Q19 box drifted to speed {max_speed:.3e} m/s");
}
