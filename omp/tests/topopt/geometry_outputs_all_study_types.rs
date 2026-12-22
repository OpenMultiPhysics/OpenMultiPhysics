//! Verifies that every topology optimization study type (`topopt_simp_2d`, `topopt_ipm_motor`,
//! `topopt_implicit_housing`, `topopt_fluid_cht`, `topopt_solid_adv`, and `topopt_wave`) produces
//! complete, finite, renderable optimized geometry payloads:
//!
//! * `CaseResult::topopt` (`TopOptStudyResult`) with non-empty `TopologySnapshot` history,
//!   valid row-major `primary_field` matching `grid_nx * grid_ny`, and smooth extracted 2D `contours`.
//! * `CaseResult::pde_fields` populated for the 2D `PDE Field` viewer.
//! * For 3D studies (`topopt_implicit_housing`: both the cast ribbed gearbox housing and the graded
//!   Gyroid TPMS sandwich panel), a 3D `SurfaceMeshPreview` (`snapshot.mesh_3d`) with more than 50
//!   vertices and 100 triangles, finite vertex coordinates and in-range triangle indices (closedness of the surface
//!   is recorded, not asserted; the signed volume must be positive, i.e. outward orientation) **and** 3D `CaseResult::visuals` + `CaseResult::frames`
//!   so the optimized 3D part renders directly in both the Topology Morph 3D orbit viewport and the
//!   main 3D scene viewer.

use crate::common::{demo_id, measure, run};
use omp::run::CaseResult;
use std::collections::HashMap;

/// Signed enclosed volume (divergence theorem, `sum a . (b x c) / 6` per triangle, positive for outward-oriented
/// triangles of a closed surface) and the number of boundary (used once) and non-manifold (used more than twice)
/// undirected edges after welding vertices that coincide within 1 micrometre.
fn mesh_closure_stats(verts: &[[f32; 3]], tris: &[[u32; 3]]) -> (f64, usize, usize) {
    let mut ids: HashMap<(i64, i64, i64), u32> = HashMap::new();
    let weld: Vec<u32> = verts
        .iter()
        .map(|v| {
            let key = ((v[0] as f64 * 1e6).round() as i64, (v[1] as f64 * 1e6).round() as i64, (v[2] as f64 * 1e6).round() as i64);
            let next = ids.len() as u32;
            *ids.entry(key).or_insert(next)
        })
        .collect();
    let mut edge_use: HashMap<(u32, u32), u32> = HashMap::new();
    let mut vol6 = 0.0_f64;
    for t in tris {
        let p = |k: usize| [verts[t[k] as usize][0] as f64, verts[t[k] as usize][1] as f64, verts[t[k] as usize][2] as f64];
        let (a, b, c) = (p(0), p(1), p(2));
        vol6 += a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0]);
        for k in 0..3 {
            let (u, v) = (weld[t[k] as usize], weld[t[(k + 1) % 3] as usize]);
            if u != v {
                *edge_use.entry((u.min(v), u.max(v))).or_insert(0) += 1;
            }
        }
    }
    let open = edge_use.values().filter(|&&n| n == 1).count();
    let non_manifold = edge_use.values().filter(|&&n| n > 2).count();
    (vol6 / 6.0, open, non_manifold)
}

fn assert_has_viewable_topopt_geometry(label: &str, r: &CaseResult, expect_3d: bool) {
    assert!(
        !r.pde_fields.is_empty(),
        "{label}: expected at least one 2D field in CaseResult::pde_fields for the PDE Field tab"
    );

    let study = r.topopt.as_ref().unwrap_or_else(|| panic!("{label}: CaseResult::topopt must be populated"));
    assert!(!study.candidates.is_empty(), "{label}: TopOptStudyResult must contain evaluated candidates");

    let snaps: Vec<_> = study.candidates.iter().filter_map(|c| c.snapshot.as_ref()).collect();
    assert!(!snaps.is_empty(), "{label}: expected at least one candidate with TopologySnapshot");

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
    assert!(best_snap.primary_field.iter().all(|v| v.is_finite()), "{label}: primary_field contains non-finite values");
    assert!(
        !best_snap.contours.is_empty(),
        "{label}: expected non-empty extracted 2D geometry contours on winning snapshot"
    );
    for (ci, poly) in best_snap.contours.iter().enumerate() {
        assert!(poly.pts.len() >= 2, "{label}: contour {ci} ('{}') has fewer than 2 points", poly.region);
        assert!(
            poly.pts.iter().all(|p| p[0].is_finite() && p[1].is_finite()),
            "{label}: contour {ci} contains non-finite coordinates"
        );
    }

    if expect_3d {
        let mesh =
            best_snap.mesh_3d.as_ref().unwrap_or_else(|| panic!("{label}: 3D study must populate snapshot.mesh_3d"));
        assert!(
            mesh.verts.len() > 50 && mesh.tris.len() > 100,
            "{label}: 3D mesh_3d too small (verts={}, tris={})",
            mesh.verts.len(),
            mesh.tris.len()
        );
        assert!(
            mesh.verts.iter().all(|v| v[0].is_finite() && v[1].is_finite() && v[2].is_finite()),
            "{label}: mesh_3d contains non-finite vertex coordinates"
        );
        let n_verts = mesh.verts.len() as u32;
        assert!(
            mesh.tris.iter().all(|t| t[0] < n_verts && t[1] < n_verts && t[2] < n_verts),
            "{label}: mesh_3d has out-of-range triangle indices"
        );
        // Orientation and closure of the surface, recorded for the run: the signed volume of an outward-oriented
        // surface is positive (and equals the enclosed volume when the surface is closed).
        let (signed_vol, open_edges, non_manifold) = mesh_closure_stats(&mesh.verts, &mesh.tris);
        measure(&format!("mesh3d_signed_volume_m3_{label}"), signed_vol, f64::NAN);
        measure(&format!("mesh3d_open_edges_{label}"), open_edges as f64, 0.0);
        measure(&format!("mesh3d_non_manifold_edges_{label}"), non_manifold as f64, 0.0);
        assert!(signed_vol > 0.0, "{label}: mesh_3d signed volume {signed_vol:.4e} m^3 is not positive (inward orientation)");
        // An isosurface of a level set inside a finite domain is closed: no edge may belong to a single triangle. (Both
        // gearbox meshes have 0 open edges; they do have a few edges shared by four triangles, 42 and 4, where the
        // marching cells meet at saddle points; that is recorded above, not asserted.)
        assert_eq!(open_edges, 0, "{label}: mesh_3d surface has {open_edges} open (boundary) edges");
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
        assert_has_viewable_topopt_geometry(&format!("topopt_implicit_gearbox_3d[{case}]"), &r, true);
    }
}

#[test]
fn implicit_ipm_motor_emits_multiregion_rotor_geometry() {
    let motor = demo_id("topopt_ipm_motor_wltc");
    let r = run(&motor, 0);
    assert_has_viewable_topopt_geometry("topopt_ipm_motor_wltc[0]", &r, false);
    let study = r.topopt.as_ref().unwrap();
    let best =
        study.best_feasible_index.and_then(|i| study.candidates.get(i)).and_then(|c| c.snapshot.as_ref()).unwrap();
    // Multi-region IPM rotor should distinguish at least two material/contour regions (e.g. iron + air/magnet).
    let mut regions: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
    for c in &best.contours {
        regions.insert(c.region.as_str());
    }
    assert!(regions.len() >= 2, "expected multi-region IPM rotor contours, got {regions:?}");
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
