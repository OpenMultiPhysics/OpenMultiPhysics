//! Software raster of 3D examples: `render_still` with `Preset::Raster` of `fea_basic`, `fourbar` and
//! `csg_bracket` at the thumbnail camera and at the two fixed cameras of the baseline gives an image that is not blank and
//! is bit-identical when it is rendered again. The CPU raster has no random numbers, no MSAA and no adapter, so repeated
//! renders must agree exactly ("pixel-identical").
//!
//! "Not blank" is measured against the background color of the camera (light for the thumbnail and baseline camera 0, dark
//! for baseline camera 1). In `omp-cli render` at 320 x 240 the models cover 19 % to 57 % of the pixels with 379 to 6976
//! colors, so the bounds below (5 % to 95 % covered, at least 50 colors) leave a wide margin while still failing on an
//! empty, a single-color or a fully covered image.

use crate::util::*;
use omp::render::baseline::{BG_DARK, BG_LIGHT};
use omp::render::export::CameraSpec;

const W: usize = 320;
const H: usize = 240;

#[test]
fn raster_of_examples_is_deterministic_and_nonblank() {
    for id in ["fea_basic", "fourbar", "csg_bracket"] {
        let src = preview_source(id);
        let cameras = [
            ("thumbnail", CameraSpec::Fit, BG_LIGHT),
            ("baseline 0", CameraSpec::Baseline(0), BG_LIGHT),
            ("baseline 1", CameraSpec::Baseline(1), BG_DARK),
        ];
        for (label, camera, bg) in cameras {
            let a = raster_still(&src, W, H, camera.clone());
            let b = raster_still(&src, W, H, camera);
            assert_eq!(a.rgba.len(), W * H * 4, "{id} {label}: image size");
            assert_eq!(a.sidecar.backend, "cpu_raster", "{id} {label}");
            assert!(a.sidecar.adapter.is_none(), "{id} {label}: the raster must not use a graphics adapter");
            assert!(
                a.sidecar.tris + a.sidecar.spheres + a.sidecar.segs > 0,
                "{id} {label}: the extracted scene is empty"
            );
            let fg = foreground_fraction(&a.rgba, bg.to_array());
            assert!(
                (0.05..=0.95).contains(&fg),
                "{id} {label}: {:.1} % of the pixels differ from the background (expected 5 % to 95 %)",
                100.0 * fg
            );
            let colors = distinct_colors(&a.rgba);
            assert!(colors >= 50, "{id} {label}: only {colors} different colors");
            assert!(a.rgba == b.rgba, "{id} {label}: two renders of the same scene differ");
        }
    }
}
