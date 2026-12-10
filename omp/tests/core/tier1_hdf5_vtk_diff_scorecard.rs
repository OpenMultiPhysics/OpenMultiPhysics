//! Tier 1 HDF5 `.ompr` / `.vtkhdf`, `.vtu` mesh import, KPI diff, and V&V scorecard tests:
//!
//! 1. **HDF5 `.ompr` + `.vtkhdf` round-trip** on `csg_bracket`: verifies the 8-byte HDF5 magic
//!    signature (`\x89HDF\r\n\x1a\n`) on both outputs and lossless project, channel, time, frame,
//!    and visual round-trip via `omp::run::load_file_full`.
//! 2. **`.vtu` export → `fe::io::read_volume_mesh` round-trip**: exports the `csg_bracket`
//!    unstructured surface grid (triangles) to ASCII `.vtu` and parses it back, checking non-empty
//!    nodes, exact triangle cell count match, and physical bounding box of the bracket
//!    ($x \in [0, 0.2]\text{ m}$, $y \in [-0.04, 0.04]\text{ m}$, $z \in [0, 0.16]\text{ m}$).
//! 3. **`omp::diff::diff_targets` regression check**: identical `.ompr` gives 0 regressions and an
//!    empty diff; perturbing `Support1 | reaction |F|` by $+10\%$ (well above default `rel_tol = 1e-3`)
//!    produces `regression_count() > 0`.
//! 4. **`omp::scorecard::run_scorecard`**: runs the 2-benchmark `"electrical"` subset
//!    (`el_rc_step`: $v_C(\tau) = 5(1 - e^{-1}) = 3.160603\text{ V}$; `el_rlc_ac`:
//!    $|Z(f_0)| = R = 10.0\,\Omega$) and verifies `all_passed()`.

use crate::common::*;
use omp::diff::{DiffOptions, diff_targets, load_target};
use omp::export::{VtkOptions, export_vtk, export_vtkhdf};
use omp::scorecard::{BenchStatus, ScorecardOptions, run_scorecard};
use std::path::{Path, PathBuf};

const HDF5_MAGIC: &[u8; 8] = b"\x89HDF\r\n\x1a\n";

struct TempFile(PathBuf);

impl TempFile {
    fn new(tag: &str) -> Self {
        Self(std::env::temp_dir().join(format!("omp_test_{}_{tag}", std::process::id())))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[test]
fn hdf5_ompr_vtkhdf_vtu_and_diff_roundtrip() {
    let p = demo_id("csg_bracket");
    let r = run(&p, 0);

    // ---- 1. HDF5 .ompr + .vtkhdf round-trip ----
    let ompr_file = TempFile::new("tier1_csg_base.ompr");
    let vtkhdf_file = TempFile::new("tier1_csg.vtkhdf");

    omp::run::save_file(ompr_file.path(), &p, Some(std::slice::from_ref(&r)))
        .expect("save HDF5 .ompr");
    let vtkhdf_summary = export_vtkhdf(vtkhdf_file.path(), &r, &VtkOptions::default())
        .expect("export .vtkhdf");
    assert!(vtkhdf_summary.bytes > HDF5_MAGIC.len(), "empty .vtkhdf output");

    let ompr_bytes = std::fs::read(ompr_file.path()).expect("read .ompr bytes");
    let vtkhdf_bytes = std::fs::read(vtkhdf_file.path()).expect("read .vtkhdf bytes");
    assert!(
        ompr_bytes.starts_with(HDF5_MAGIC),
        ".ompr does not start with HDF5 magic header: {:?}",
        &ompr_bytes[..ompr_bytes.len().min(8)]
    );
    assert!(
        vtkhdf_bytes.starts_with(HDF5_MAGIC),
        ".vtkhdf does not start with HDF5 magic header: {:?}",
        &vtkhdf_bytes[..vtkhdf_bytes.len().min(8)]
    );

    let (loaded_p, loaded_rs, loaded_opt, loaded_mc) =
        omp::run::load_file_full(ompr_file.path()).expect("load_file_full .ompr");
    assert_eq!(loaded_p, p, "project did not round-trip losslessly through HDF5 .ompr");
    assert!(loaded_opt.is_none());
    assert!(loaded_mc.is_none());
    assert_eq!(loaded_rs.len(), 1, "expected 1 case result in .ompr");

    let loaded = &loaded_rs[0];
    assert_eq!(loaded.time, r.time, "time vector mismatch after .ompr reload");
    assert_eq!(loaded.channels.len(), r.channels.len(), "channel count mismatch");
    for (a, b) in loaded.channels.iter().zip(&r.channels) {
        assert_eq!(
            (&a.comp, &a.name, &a.unit),
            (&b.comp, &b.name, &b.unit),
            "channel metadata mismatch"
        );
    }
    assert_eq!(loaded.data, r.data, "channel data did not round-trip losslessly");
    assert_eq!(loaded.frames.len(), r.frames.len(), "frame count mismatch");
    assert_eq!(loaded.visuals.len(), r.visuals.len(), "visual count mismatch");
    assert!(!loaded.visuals.is_empty(), "expected non-empty FE visuals on csg_bracket");
    assert_eq!(
        serde_json::to_value(&loaded.visuals).expect("serialize loaded visuals"),
        serde_json::to_value(&r.visuals).expect("serialize original visuals"),
        "visuals did not round-trip losslessly through HDF5 .ompr"
    );

    // ---- 2. .vtu export -> fe::io::read_volume_mesh import round-trip ----
    let vtu_file = TempFile::new("tier1_csg.vtu");
    let vtu_summary = export_vtk(vtu_file.path(), &r, &VtkOptions::default()).expect("export .vtu");
    assert!(vtu_summary.records > 0, "expected non-zero exported VTU cells");

    let imported = omp::fe::io::read_volume_mesh(
        vtu_file.path().to_str().expect("UTF-8 temp path"),
    )
    .expect("read_volume_mesh on exported .vtu");
    assert!(!imported.nodes.is_empty(), "imported VTU mesh has no nodes");
    assert_eq!(
        imported.shape,
        ElemShape::Tri3,
        "exported FE surface grid should import as Tri3 cells"
    );
    assert_eq!(
        imported.elems.len(),
        vtu_summary.records,
        "imported cell count ({}) != exported VTU cell count ({})",
        imported.elems.len(),
        vtu_summary.records
    );
    assert_eq!(
        imported.tris.len(),
        vtu_summary.records,
        "imported triangle count ({}) != exported VTU cell count ({})",
        imported.tris.len(),
        vtu_summary.records
    );

    // Verify imported surface coordinates match the bracket geometry envelope
    // ([0, 0.2] x [-0.04, 0.04] x [0, 0.16] m, with elastic deflection < 1 mm).
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for pt in &imported.nodes {
        for k in 0..3 {
            lo[k] = lo[k].min(pt[k]);
            hi[k] = hi[k].max(pt[k]);
        }
    }
    assert!(
        (lo[0] - 0.0).abs() < 2e-3
            && (hi[0] - 0.2).abs() < 2e-3
            && (lo[1] + 0.04).abs() < 2e-3
            && (hi[1] - 0.04).abs() < 2e-3
            && (lo[2] - 0.0).abs() < 2e-3
            && (hi[2] - 0.16).abs() < 2e-3,
        "imported VTU bounding box {lo:?} .. {hi:?} does not match bracket geometry"
    );

    // ---- 3. omp::diff::diff_targets regression check ----
    let base = load_target(ompr_file.path().to_str().expect("UTF-8 temp path"))
        .expect("load baseline .ompr target");
    let identical_diff = diff_targets(&base, &base, DiffOptions::default());
    assert_eq!(
        identical_diff.regression_count(),
        0,
        "identical .ompr should have 0 regressions"
    );
    assert!(!identical_diff.has_regressions());
    assert!(identical_diff.is_empty(), "identical .ompr diff should be empty");

    // Perturb Support1 | reaction |F| by +10% (far above default 0.1% rel_tol) and save as a second .ompr.
    let mut r_pert = r.clone();
    let rf_idx = r_pert
        .channels
        .iter()
        .position(|c| c.comp == "Support1" && c.name == "reaction |F|")
        .expect("Support1 | reaction |F| channel");
    for v in &mut r_pert.data[rf_idx] {
        *v *= 1.10;
    }
    let pert_file = TempFile::new("tier1_csg_pert.ompr");
    omp::run::save_file(pert_file.path(), &p, Some(std::slice::from_ref(&r_pert)))
        .expect("save perturbed .ompr");
    let pert = load_target(pert_file.path().to_str().expect("UTF-8 temp path"))
        .expect("load perturbed .ompr target");

    let pert_diff = diff_targets(&base, &pert, DiffOptions::default());
    assert!(
        pert_diff.regression_count() > 0 && pert_diff.has_regressions(),
        "expected regression_count > 0 for 10%-perturbed .ompr, got {}",
        pert_diff.regression_count()
    );
}

#[test]
fn scorecard_electrical_subset_passes() {
    let opts = ScorecardOptions {
        domains: vec!["electrical".into()],
        timeout_s: 60.0,
    };
    let report = run_scorecard(&opts, |_| {});
    assert_eq!(
        report.total, 2,
        "expected 2 electrical benchmarks (el_rc_step, el_rlc_ac), got {}",
        report.total
    );
    assert_eq!(report.passed, 2, "expected 2 passed benchmarks: {:?}", report.outcomes);
    assert_eq!(report.failed, 0, "expected 0 failed benchmarks: {:?}", report.outcomes);
    assert_eq!(report.skipped, 0, "expected 0 skipped benchmarks: {:?}", report.outcomes);
    assert!(report.all_passed(), "scorecard report should pass all benchmarks");
    for outcome in &report.outcomes {
        assert_eq!(
            outcome.status,
            BenchStatus::Pass,
            "benchmark '{}' did not meet criterion: {:?}",
            outcome.id,
            outcome
        );
        assert_eq!(outcome.status.label(), "MEETS");
    }
    let txt = omp::scorecard::format_text(&report);
    let md = omp::scorecard::format_markdown(&report);
    assert!(txt.contains("MEETS") && !txt.contains("PASS"), "scorecard text should use MEETS, not PASS:\n{txt}");
    assert!(md.contains("| **MEETS** |") && !md.contains("| **PASS** |"), "scorecard markdown should use MEETS, not PASS:\n{md}");
}
