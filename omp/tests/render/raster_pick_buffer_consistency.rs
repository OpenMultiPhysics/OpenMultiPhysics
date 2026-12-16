//! Pick buffer of the software raster: for the baseline cameras 0 (perspective) and 1 (orthographic) of `fea_basic` and
//! `fourbar`, the buffer written with `pick = true` is consistent with the image and with the scene it was drawn from.
//!
//! * Switching picking on does not change one pixel of the image.
//! * A pixel has an inverse depth of exactly 0 if and only if its id is the background id; otherwise the id is the component
//!   of a triangle, sphere or segment of the projected scene.
//! * `PickBuffer::lookup` at a pixel center returns the stored id and depth `1 / inv_z`, and `None` outside the image or on
//!   the background.
//! * The surface point of every picked pixel, reconstructed with `Cam::unproject` from the pixel center and the stored
//!   depth, lies inside the bounding box of the extracted scene (triangle corners, sphere extents, segment ends). That ties
//!   the stored depth to the geometry: an inverted, scaled or unnormalized depth puts the points far outside. The box is
//!   enlarged by 8 % of its diagonal, which covers the round ends and the width of the line segments (a few pixels, at most
//!   about 3 % of the diagonal at these image sizes and camera distances).

use crate::util::*;
use emath::Pos2;
use omp::render::baseline::baseline_scene;
use omp::render::cpu_raster::rasterize;
use omp::render::project::project;
use omp::render::scene::{BG_ID, RenderScene};
use std::collections::HashSet;

const W: usize = 320;
const H: usize = 240;

/// Axis-aligned bounds of the geometry of a render scene.
fn scene_bounds(rs: &RenderScene) -> (V3, V3) {
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    let mut grow = |p: V3, r: f64| {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k] - r);
            hi[k] = hi[k].max(p[k] + r);
        }
    };
    for t in &rs.tris {
        for v in t.v {
            grow(v, 0.0);
        }
    }
    for s in &rs.spheres {
        grow(s.center, s.radius);
    }
    for s in &rs.segs {
        grow(s.a, 0.0);
        grow(s.b, 0.0);
    }
    (lo, hi)
}

#[test]
fn pick_buffer_agrees_with_image_and_geometry() {
    for id in ["fea_basic", "fourbar"] {
        let src = preview_source(id);
        for variant in 0..omp::render::baseline::VARIANTS {
            let tag = format!("{id} baseline camera {variant}");
            let b = baseline_scene(&src.visuals, &src.frames[0], variant, W, H, true);
            let sc = project(&b.scene, &b.cam);
            let plain = rasterize(&sc, Pos2::ZERO, W, H, 1.0, b.bg, false);
            let picked = rasterize(&sc, Pos2::ZERO, W, H, 1.0, b.bg, true);
            assert!(plain.pixels == picked.pixels, "{tag}: picking changed the image");
            let pick = picked.pick.as_ref().expect("pick buffer requested");
            assert_eq!((pick.ids.len(), pick.inv_z.len()), (W * H, W * H), "{tag}: buffer sizes");

            let mut valid: HashSet<u32> = HashSet::new();
            valid.extend(sc.tris.iter().map(|t| t.comp));
            valid.extend(sc.spheres.iter().map(|s| s.comp));
            valid.extend(sc.segs.iter().map(|s| s.id).filter(|&i| i != u32::MAX));

            let (lo, hi) = scene_bounds(&b.scene);
            let margin = 0.08 * len3(sub3(hi, lo));
            let mut picked_pixels = 0usize;
            for y in 0..H {
                for x in 0..W {
                    let k = y * W + x;
                    let (pid, iz) = (pick.ids[k], pick.inv_z[k]);
                    let center = Pos2::new(x as f32 + 0.5, y as f32 + 0.5);
                    if pid == BG_ID {
                        assert_eq!(iz, 0.0, "{tag}: background pixel ({x}, {y}) has a depth");
                        assert!(
                            pick.lookup(center).is_none(),
                            "{tag}: lookup finds a surface on the background ({x}, {y})"
                        );
                        continue;
                    }
                    picked_pixels += 1;
                    assert!(iz > 0.0 && iz.is_finite(), "{tag}: pixel ({x}, {y}) id {pid} has inverse depth {iz}");
                    assert!(
                        valid.contains(&pid),
                        "{tag}: pixel ({x}, {y}) has id {pid}, which is no component of the scene"
                    );
                    let (lid, depth) =
                        pick.lookup(center).unwrap_or_else(|| panic!("{tag}: lookup misses the surface at ({x}, {y})"));
                    assert_eq!(lid, pid, "{tag}: lookup id at ({x}, {y})");
                    assert_eq!(depth, 1.0 / iz, "{tag}: lookup depth at ({x}, {y})");
                    let w = b.cam.unproject(center, depth as f64);
                    for a in 0..3 {
                        assert!(
                            w[a] >= lo[a] - margin && w[a] <= hi[a] + margin,
                            "{tag}: pixel ({x}, {y}) depth {depth} gives the point {w:?} outside the scene box {lo:?} .. {hi:?}"
                        );
                    }
                }
            }
            let drawn = plain.pixels.iter().filter(|&&c| c != b.bg).count();
            let translucent = sc.tris.iter().filter(|t| t.blend).count();
            let unpickable_segs = sc.segs.iter().filter(|s| s.id == u32::MAX).count();
            // a floor against an empty buffer, not a coverage target: the three thin links of `fourbar` cover about 2 % of
            // the perspective view (the ground grid around them is drawn without a pick id)
            assert!(
                picked_pixels > W * H / 100,
                "{tag}: only {picked_pixels} pixels picked ({drawn} differ from the background; triangles {} of which translucent {translucent}, spheres {}, segments {} of which without id {unpickable_segs})",
                sc.tris.len(),
                sc.spheres.len(),
                sc.segs.len()
            );
            for p in [
                Pos2::new(-1.0, 10.0),
                Pos2::new(10.0, -1.0),
                Pos2::new(W as f32 + 1.0, 10.0),
                Pos2::new(10.0, H as f32 + 1.0),
            ] {
                assert!(pick.lookup(p).is_none(), "{tag}: lookup outside the image at {p:?}");
            }
        }
    }
}
