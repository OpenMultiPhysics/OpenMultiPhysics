//! Raster of a 3D magnetics result: the Helmholtz coil pair example (`mag_helmholtz_3d`, static, run once) drawn from its
//! results with the default magnetics display (surface, slice, vectors) is not blank, is bit-identical when rendered again,
//! and its legend is the |B| range of the solution: the upper end of the color scale must be the maximum |B| of the air
//! domain that the solver reports (`HelmholtzAir`, channel `max |B|`, 2.936e-3 T in `omp-cli run`). The display samples the
//! surface of the domain and the slice, the solver the volume, so they may differ slightly: in `omp-cli render` the legend
//! reads 2.930e-3 T (0.2 % below). The bound is 2 %.

use crate::common::*;
use crate::util::*;
use omp::render::baseline::BG_LIGHT;
use omp::render::export::{CameraSpec, StillSource};

const W: usize = 320;
const H: usize = 240;

#[test]
fn helmholtz_3d_result_raster_shows_the_solution_range() {
    let p = demo_id("mag_helmholtz_3d");
    let r = run(&p, 0);
    let b_max = last(&r, "HelmholtzAir", "max |B|");
    let src = StillSource::from_result("mag_helmholtz_3d", &r).expect("the result has frames");
    assert!(src.mag_3d.is_some(), "the result has no 3D magnetics data");
    for (label, camera) in [("thumbnail", CameraSpec::Fit), ("baseline 1", CameraSpec::Baseline(1))] {
        let a = raster_still(&src, W, H, camera.clone());
        let b = raster_still(&src, W, H, camera);
        assert!(a.sidecar.tris > 0, "{label}: no triangles");
        assert!(distinct_colors(&a.rgba) >= 50, "{label}: image is flat");
        assert!(a.rgba == b.rgba, "{label}: two renders differ");
        if label == "thumbnail" {
            let fg = foreground_fraction(&a.rgba, BG_LIGHT.to_array());
            assert!(
                (0.05..=0.95).contains(&fg),
                "{label}: {:.1} % of the pixels differ from the background",
                100.0 * fg
            );
            let (name, lo, hi) = a.sidecar.legend.clone().expect("the magnetics display has a legend");
            assert!(name.contains("|B|"), "legend label {name}");
            assert!(lo.abs() < 1e-12, "the |B| scale starts at 0, got {lo}");
            assert!(rel(hi as f64, b_max) < 0.02, "legend upper end {hi:e} T vs solver max |B| {b_max:e} T");
        }
    }
}
