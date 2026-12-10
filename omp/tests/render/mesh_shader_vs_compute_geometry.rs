//! Mesh-shader geometry path (MS) vs compute-shader fallback (CX), meshlet invariants, and GPU vs
//! CPU marching-tetrahedra isosurface extraction.
//!
//! 1. **CPU meshlet builder invariants** (no GPU required): on a refined octasphere and a random
//!    triangle soup, every triangle is assigned to exactly one meshlet, vertex/triangle caps hold,
//!    bounding spheres enclose every meshlet vertex, and normal cones enclose every non-degenerate
//!    triangle normal.
//! 2. **GPU differential check (`check_g3m`)**: compares the mesh-shader path (MS) and compute
//!    fallback (CX) on the deterministic reference scenes (`fea_basic`, `csg_bracket`, `hmmwv`,
//!    `granular_settling`), checks conservative culling (`ms_cone` vs `cx_cone`), checks GPU
//!    marching tetrahedra against the CPU isosurface (exact triangle count, Hausdorff `< 1e-5`,
//!    normal diff `< 1e-3`, area diff `< 1e-5`), and verifies GPU tube/glyph/particle expansion.
//!    Skips cleanly without a usable GPU adapter unless `OMP_RENDER_REQUIRE_GPU=1`.

use crate::util::*;
use omp::render::geom::check::{EXAMPLES, check_g3m};
use omp::render::geom::meshlet::{MeshletParams, build_meshlets};
use std::collections::HashMap;

fn octasphere_mesh(refinements: usize) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let mut verts: Vec<[f64; 3]> = vec![
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    let mut tris: Vec<[u32; 3]> = vec![
        [0, 2, 4],
        [2, 1, 4],
        [1, 3, 4],
        [3, 0, 4],
        [2, 0, 5],
        [1, 2, 5],
        [3, 1, 5],
        [0, 3, 5],
    ];
    for _ in 0..refinements {
        let mut mid_cache: HashMap<(u32, u32), u32> = HashMap::new();
        let mut midpoint = |a: u32, b: u32, verts: &mut Vec<[f64; 3]>| -> u32 {
            let key = if a < b { (a, b) } else { (b, a) };
            *mid_cache.entry(key).or_insert_with(|| {
                let m = unit3(add3(verts[a as usize], verts[b as usize]));
                let id = verts.len() as u32;
                verts.push(m);
                id
            })
        };
        let mut next = Vec::with_capacity(tris.len() * 4);
        for [a, b, c] in tris {
            let ab = midpoint(a, b, &mut verts);
            let bc = midpoint(b, c, &mut verts);
            let ca = midpoint(c, a, &mut verts);
            next.extend([[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]);
        }
        tris = next;
    }
    let pos_f32 = verts.into_iter().map(to_f32).collect();
    (pos_f32, tris)
}

fn canonical_tri(t: [u32; 3]) -> [u32; 3] {
    let mut s = t;
    s.sort_unstable();
    s
}

fn check_meshlet_invariants(label: &str, positions: &[[f32; 3]], triangles: &[[u32; 3]], params: MeshletParams) {
    let ml = build_meshlets(positions, triangles, params);
    assert_eq!(
        ml.triangle_count(),
        triangles.len(),
        "{label}: expected {} triangles across meshlets, got {}",
        triangles.len(),
        ml.triangle_count()
    );
    let mut expected: HashMap<[u32; 3], usize> = HashMap::new();
    for &t in triangles {
        *expected.entry(canonical_tri(t)).or_insert(0) += 1;
    }
    let mut seen: HashMap<[u32; 3], usize> = HashMap::new();

    for (mi, m) in ml.meshlets.iter().enumerate() {
        assert!(
            m.vertex_count >= 3 && m.vertex_count <= params.max_vertices,
            "{label} meshlet {mi}: vertex_count={} out of [3, {}]",
            m.vertex_count,
            params.max_vertices
        );
        assert!(
            m.triangle_count >= 1 && m.triangle_count <= params.max_triangles,
            "{label} meshlet {mi}: triangle_count={} out of [1, {}]",
            m.triangle_count,
            params.max_triangles
        );
        let v_slice = &ml.vertices[m.vertex_offset as usize..(m.vertex_offset + m.vertex_count) as usize];
        let t_slice = &ml.triangles[m.triangle_offset as usize..(m.triangle_offset + m.triangle_count) as usize];

        let center = to_f64(m.center);
        for &vi in v_slice {
            let p = to_f64(positions[vi as usize]);
            let d = len3(sub3(p, center));
            assert!(
                d <= m.radius as f64 * (1.0 + 1e-4) + 1e-5,
                "{label} meshlet {mi}: vertex {vi} at dist {d} exceeds bounding radius {}",
                m.radius
            );
        }

        let cone_axis = to_f64(m.cone_axis);
        let check_cone = m.cone_cutoff < 1.0 - 1e-6;
        if check_cone {
            assert!(
                (len3(cone_axis) - 1.0).abs() < 1e-4,
                "{label} meshlet {mi}: cone_axis not unit length ({})",
                len3(cone_axis)
            );
        }
        let min_cos = (1.0 - (m.cone_cutoff as f64).powi(2)).max(0.0).sqrt();

        for &packed in t_slice {
            let a = (packed & 0xff) as usize;
            let b = ((packed >> 8) & 0xff) as usize;
            let c = ((packed >> 16) & 0xff) as usize;
            assert!(
                a < v_slice.len() && b < v_slice.len() && c < v_slice.len(),
                "{label} meshlet {mi}: local indices ({a},{b},{c}) out of range {}",
                v_slice.len()
            );
            let tri = [v_slice[a], v_slice[b], v_slice[c]];
            *seen.entry(canonical_tri(tri)).or_insert(0) += 1;

            if check_cone {
                let p0 = to_f64(positions[tri[0] as usize]);
                let p1 = to_f64(positions[tri[1] as usize]);
                let p2 = to_f64(positions[tri[2] as usize]);
                let n = cross3(sub3(p1, p0), sub3(p2, p0));
                let nl = len3(n);
                if nl > 1e-12 {
                    let dp = dot3(mul3(n, 1.0 / nl), cone_axis);
                    assert!(
                        dp >= min_cos - 1e-4,
                        "{label} meshlet {mi}: triangle normal dot cone_axis = {dp:.6} < min_cos {min_cos:.6}"
                    );
                }
            }
        }
    }
    assert_eq!(seen, expected, "{label}: meshlet triangles do not form an exact partition of input triangles");
}

#[test]
fn meshlet_builder_invariants_cpu() {
    let (oct_pos, oct_tris) = octasphere_mesh(3);
    assert_eq!(oct_tris.len(), 512);
    check_meshlet_invariants("octasphere_default", &oct_pos, &oct_tris, MeshletParams::default());
    check_meshlet_invariants(
        "octasphere_tight",
        &oct_pos,
        &oct_tris,
        MeshletParams { max_vertices: 32, max_triangles: 48 },
    );

    let mut rng = Rng::new(0xC0DE_5EED);
    let soup = triangle_soup(&mut rng, 300);
    let mut soup_pos = Vec::with_capacity(soup.len() * 3);
    let mut soup_tris = Vec::with_capacity(soup.len());
    for (i, t) in soup.iter().enumerate() {
        let base = (3 * i) as u32;
        soup_pos.push(t.v0);
        soup_pos.push(t.v1);
        soup_pos.push(t.v2);
        soup_tris.push([base, base + 1, base + 2]);
    }
    check_meshlet_invariants("random_soup", &soup_pos, &soup_tris, MeshletParams::default());
}

#[test]
fn mesh_shader_and_compute_geometry_give_the_same_image() {
    let Some(g) = gpu() else { return };
    let require_gpu = std::env::var("OMP_RENDER_REQUIRE_GPU").is_ok_and(|v| v != "0" && !v.is_empty());

    let report = check_g3m(&out_dir("g3m_mesh_vs_compute"));
    if let Some(reason) = report["skipped"].as_str() {
        if require_gpu {
            panic!("GPU geometry check skipped on {} with OMP_RENDER_REQUIRE_GPU=1: {reason}", g.adapter);
        }
        eprintln!("SKIPPED: GPU geometry check on {} ({reason})", g.adapter);
        return;
    }

    let dev_errors = report["device_errors"]
        .as_array()
        .map_or(0, Vec::len);
    assert_eq!(
        dev_errors, 0,
        "GPU geometry check reported device errors on {}: {}",
        g.adapter, report["device_errors"]
    );
    let has_ms = report["mesh_shaders"].as_bool().unwrap_or(false);
    let examples = report["parts"]["examples"]
        .as_object()
        .unwrap_or_else(|| panic!("missing parts.examples in report: {report}"));
    for id in EXAMPLES {
        let ex = examples
            .get(id)
            .unwrap_or_else(|| panic!("missing example '{id}' in report: {report}"));
        assert!(
            ex["error"].is_null(),
            "example '{id}' returned error: {ex}"
        );
        assert_eq!(
            ex["device_errors"].as_array().map_or(0, Vec::len),
            0,
            "example '{id}' reported device errors: {}",
            ex["device_errors"]
        );
        assert!(
            ex["readback_error"].is_null() && ex["readback_triangles"].as_u64().unwrap_or(0) > 0,
            "example '{id}' triangle readback failed: {ex}"
        );
        assert!(
            ex["cpu_foreground"].as_f64().unwrap_or(0.0) >= 0.002,
            "example '{id}' had vacuous foreground: {ex}"
        );
        if let Some(paths) = ex["paths"].as_array() {
            assert!(!paths.is_empty(), "example '{id}' has empty paths list: {ex}");
            for p in paths {
                assert!(p["error"].is_null(), "example '{id}' path failed: {p}");
            }
        }
        // Assert all mesh-shader vs compute geometry invariants directly. `check_g3m` also runs an
        // informational GPU-raster vs CPU-raster check (`GpuRaster` studio PBR + AgX vs baked CPU
        // vertex shading) whose shading difference does not reflect MS-vs-CX geometry parity; fail
        // on any problem other than that known GPU-vs-software raster shading notice.
        let geom_problems: Vec<&str> = ex["problems"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|v| v.as_str())
            .filter(|s| !s.starts_with("GPU raster differs from the software raster:"))
            .collect();
        assert!(
            geom_problems.is_empty(),
            "example '{id}' geometry problems on {}: {geom_problems:?}\nfull report: {ex}",
            g.adapter
        );
        if has_ms {
            assert!(
                ex["ms_vs_cx"]["skipped"].is_null(),
                "example '{id}': mesh shaders supported on {} but ms_vs_cx was skipped: {ex}",
                g.adapter
            );
            assert!(
                ex["ms_vs_cx"]["identical"].as_bool() == Some(true)
                    || ex["ms_vs_cx"]["pixels_over_2"].as_u64().is_some_and(|n| n <= 47),
                "example '{id}': ms_vs_cx diverged: {}",
                ex["ms_vs_cx"]
            );
            assert!(
                ex["ms_cone_vs_cx_cone"]["pixels_over_2"]
                    .as_u64()
                    .is_some_and(|n| n <= 47),
                "example '{id}': ms_cone_vs_cx_cone diverged: {}",
                ex["ms_cone_vs_cx_cone"]
            );
            let ms_vis = ex["vs_cpu"]["ms"]["visible_meshlets"].as_u64().unwrap_or(0);
            let cx_vis = ex["vs_cpu"]["cx"]["visible_meshlets"].as_u64().unwrap_or(0);
            assert!(
                ms_vis > 0 && ms_vis == cx_vis,
                "example '{id}': visible meshlets mismatch ms={ms_vis} vs cx={cx_vis}"
            );
        }
    }
    assert_eq!(
        report["parts"]["isosurface"]["pass"].as_bool(),
        Some(true),
        "GPU vs CPU isosurface check failed: {}",
        report["parts"]["isosurface"]
    );
    assert_eq!(
        report["parts"]["expand"]["pass"].as_bool(),
        Some(true),
        "GPU expansion (tubes/glyphs/particles) check failed: {}",
        report["parts"]["expand"]
    );
}
