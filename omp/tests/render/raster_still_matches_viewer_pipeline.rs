//! Plumbing of the raster stills: the still of `render_still` at a baseline camera is exactly the image of the
//! 3D viewer's own pipeline, `baseline_scene` -> `project` -> `rasterize`, at the same size and background. The export
//! path adds only the choice of source frame, camera and backend, so any pixel that differs is a bug of that plumbing
//! (a wrong frame, snapshot, background or view-dependent extraction flag). Exact equality is expected: both sides run the
//! same deterministic code on the same scene.

use crate::util::*;
use omp::render::baseline::baseline_scene;
use omp::render::cpu_raster::rasterize;
use omp::render::export::CameraSpec;
use omp::render::project::project;

const W: usize = 320;
const H: usize = 240;

#[test]
fn still_equals_viewer_pipeline_at_baseline_cameras() {
    for id in ["fea_basic", "fourbar"] {
        let src = preview_source(id);
        assert_eq!(src.frames.len(), 1, "{id}: a preview has one frame");
        for variant in 0..omp::render::baseline::VARIANTS {
            let still = raster_still(&src, W, H, CameraSpec::Baseline(variant));
            let b = baseline_scene(&src.visuals, &src.frames[0], variant, W, H, true);
            let sc = project(&b.scene, &b.cam);
            let direct = rasterize(&sc, emath::Pos2::ZERO, W, H, 1.0, b.bg, false).rgba_bytes();
            let differing = still.rgba.chunks_exact(4).zip(direct.chunks_exact(4)).filter(|(p, q)| p != q).count();
            assert_eq!(
                differing,
                0,
                "{id} baseline camera {variant}: {differing} of {} pixels differ from the viewer pipeline",
                W * H
            );
        }
    }
}
