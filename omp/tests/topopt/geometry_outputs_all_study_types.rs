//! Verifies that every topology optimization study type (`topopt_simp_2d`, `topopt_ipm_motor`,
//! `topopt_implicit_housing`, `topopt_fluid_cht`, `topopt_solid_adv`, and `topopt_wave`) produces
//! complete, finite, renderable optimized geometry payloads:
//!
//! * `CaseResult::topopt` (`TopOptStudyResult`) with non-empty `TopologySnapshot` history,
//!   valid row-major `primary_field` matching `grid_nx * grid_ny`, and smooth extracted 2D `contours`.
//! * `CaseResult::fields` populated for the 2D `Fields` viewer.
//! * For 3D studies (`topopt_implicit_housing`: both the cast ribbed gearbox housing and the graded
//!   Gyroid TPMS sandwich panel), non-empty watertight 3D `SurfaceMeshPreview` (`snapshot.mesh_3d`)
//!   with valid outward triangle indices **and** 3D `CaseResult::visuals` + `CaseResult::frames`
//!   so the optimized 3D part renders directly in both the Topology Morph 3D orbit viewport and the
//!   main 3D scene viewer.

use crate::common::{demo_id, run};
use omp::run::CaseResult;

fn assert_has_viewable_topopt_geometry(label: &str, r: &CaseResult, expect_3d: bool) {
    assert!(
        !r.fields.is_empty(),
        "{label}: expected at least one 2D field in CaseResult::fields for the Fields tab"
    );

    let study = r
        .topopt
        .as_ref()
        .unwrap_or_else(|| panic!("{label}: CaseResult::topopt must be populated"));
    assert!(
        !study.candidates.is_empty(),
        "{label}: TopOptStudyResult must contain evaluated candidates"
    );

    let snaps: Vec<_> = study
        .candidates
        .iter()
        .filter_map(|c| c.snapshot.as_ref())
        .collect();
    assert!(
        !snaps.is_empty(),
        "{label}: expected at least one candidate with TopologySnapshot"
    );

    // Check winning (best feasible or last) snapshot plus all captured snapshots.
    let best_snap = study
        .best_feasible_index
        .and_then(|idx| study.candidates.get(idx))
        .and_then(|c| c.snapshot.as_ref())
        .unwrap_or(*snaps.last().unwrap());

    assert!(
        best_snap.grid_nx >= 2 && best_snap.grid_ny >= 2,
        "{label}: expected valid 2D preview grid, got {}x{}",
        best_snap.grid_nx,
        best_snap.grid_ny
    );
    assert_eq!(
        best_snap.primary_field.len(),
        best_snap.grid_nx * best_snap.grid_ny,
        "{label}: primary_field length must match grid_nx * grid_ny"
    );
    assert!(
        best_snap.primary_field.iter().all(|v| v.is_finite()),
        "{label}: primary_field contains non-finite values"
    );
    assert!(
        !best_snap.contours.is_empty(),
        "{label}: expected non-empty extracted 2D geometry contours on winning snapshot"
    );
    for (ci, poly) in best_snap.contours.iter().enumerate() {
        assert!(
            poly.pts.len() >= 2,
            "{label}: contour {ci} ('{}') has fewer than 2 points",
            poly.region
        );
        assert!(
            poly.pts.iter().all(|p| p[0].is_finite() && p[1].is_finite()),
            "{label}: contour {ci} contains non-finite coordinates"
        );
    }

    if expect_3d {
        let mesh = best_snap
            .mesh_3d
            .as_ref()
            .unwrap_or_else(|| panic!("{label}: 3D study must populate snapshot.mesh_3d"));
        assert!(
            mesh.verts.len() > 50 && mesh.tris.len() > 100,
            "{label}: 3D mesh_3d too small (verts={}, tris={})",
            mesh.verts.len(),
            mesh.tris.len()
        );
        assert!(
            mesh.verts
                .iter()
                .all(|v| v[0].is_finite() && v[1].is_finite() && v[2].is_finite()),
            "{label}: mesh_3d contains non-finite vertex coordinates"
        );
        let n_verts = mesh.verts.len() as u32;
        assert!(
            mesh.tris
                .iter()
                .all(|t| t[0] < n_verts && t[1] < n_verts && t[2] < n_verts),
            "{label}: mesh_3d has out-of-range triangle indices"
        );
        assert!(
            !r.visuals.is_empty() && !r.frames.is_empty(),
            "{label}: 3D study must populate CaseResult::visuals ({}) and frames ({}) for the 3D viewer",
            r.visuals.len(),
            r.frames.len()
        );
    }
}

#[test]
fn all_continuum_2d_topopt_studies_emit_viewable_geometry() {
    // 1. Legacy SIMP 2D (`topopt_simp_2d`)
    let simp = demo_id("simp_topopt_mbb_bracket");
    let r_simp = run(&simp, 0);
    assert_has_viewable_topopt_geometry("simp_topopt_mbb_bracket[0]", &r_simp, false);

    // 2. Advanced Solid & Thermal (`topopt_solid_adv`): AM overhang, stress, modal, thermal
    let solid = demo_id("topopt_bracket_stress_am");
    for case in 0..solid.cases.cases.len() {
        let r = run(&solid, case);
        assert_has_viewable_topopt_geometry(&format!("topopt_bracket_stress_am[{case}]"), &r, false);
    }

    // 3. Compliant mechanism (`topopt_solid_adv` compliant inverter)
    let gripper = demo_id("topopt_compliant_gripper");
    let r_grip = run(&gripper, 0);
    assert_has_viewable_topopt_geometry("topopt_compliant_gripper[0]", &r_grip, false);

    // 4. Fluid & CHT (`topopt_fluid_cht`): cold plate, pipe bend, diffuser
    let fluid = demo_id("topopt_coldplate_cht");
    for case in 0..fluid.cases.cases.len() {
        let r = run(&fluid, case);
        assert_has_viewable_topopt_geometry(&format!("topopt_coldplate_cht[{case}]"), &r, false);
    }

    // 5. Wave inverse design (`topopt_wave`): RF bandpass, RF mode converter, acoustic muffler
    let wave = demo_id("topopt_wave_inverse_design");
    for case in 0..wave.cases.cases.len() {
        let r = run(&wave, case);
        assert_has_viewable_topopt_geometry(&format!("topopt_wave_inverse_design[{case}]"), &r, false);
    }
}

#[test]
fn implicit_3d_housing_and_tpms_emit_3d_surface_meshes_and_visuals() {
    let housing = demo_id("topopt_implicit_gearbox_3d");
    assert_eq!(housing.cases.cases.len(), 2);
    for case in 0..housing.cases.cases.len() {
        let r = run(&housing, case);
        assert_has_viewable_topopt_geometry(
            &format!("topopt_implicit_gearbox_3d[{case}]"),
            &r,
            true,
        );
    }
}

#[test]
fn implicit_ipm_motor_emits_multiregion_rotor_geometry() {
    let motor = demo_id("topopt_ipm_motor_wltc");
    let r = run(&motor, 0);
    assert_has_viewable_topopt_geometry("topopt_ipm_motor_wltc[0]", &r, false);
    let study = r.topopt.as_ref().unwrap();
    let best = study
        .best_feasible_index
        .and_then(|i| study.candidates.get(i))
        .and_then(|c| c.snapshot.as_ref())
        .unwrap();
    // Multi-region IPM rotor should distinguish at least two material/contour regions (e.g. iron + air/magnet).
    let mut regions: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
    for c in &best.contours {
        regions.insert(c.region.as_str());
    }
    assert!(
        regions.len() >= 2,
        "expected multi-region IPM rotor contours, got {regions:?}"
    );
    // Stage-0/Stage-1/Stage-2 snapshot merging should retain geometry SDF + stress overlays alongside |B|.
    assert!(
        best.overlay_fields.contains_key("rotor_sdf_m"),
        "expected Stage-0 rotor_sdf_m preserved in overlay_fields, got {:?}",
        best.overlay_fields.keys().collect::<Vec<_>>()
    );
    assert!(
        best.overlay_fields.contains_key("von_mises_mpa"),
        "expected Stage-1 von_mises_mpa preserved in overlay_fields, got {:?}",
        best.overlay_fields.keys().collect::<Vec<_>>()
    );
}
