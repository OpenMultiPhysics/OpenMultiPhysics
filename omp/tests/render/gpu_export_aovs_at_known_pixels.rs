//! OpenEXR export of a path-traced image (`render::export::write_exr`, `PathTracer::render_aux`): the AOV layers hold the
//! quantities of the first hit at the pixels where they are known in closed form, and the linear color layers are the accumulator.
//! Reference scene: a plane z = 0 of normal +z, colored by a scalar ramp v = x [m], seen along -z by an orthographic camera
//! that covers x in [0, 1] with 64 columns, 8 rows, at the distance d = 3 R (R = the radius of the render space, reported):
//! * `value.V` of the pixel in column i is the ramp at the pixel center, v = (i + 0.5) / 64 (the AOV takes one sample through
//!   the pixel center, no anti-aliasing); a half-pixel offset would be 7.8e-3, the tolerance is 1e-5 (0.0006 pixel) against the
//!   float rounding of interpolating the vertex values (1.5e-7 observed on Apple M4 Max);
//! * `depth.Z` of an orthographic camera is the distance along the view axis, d everywhere, tolerance 1e-5 relative (single
//!   precision of the distance in render units multiplied back by R; 4.5e-8 observed);
//! * `normal.Z` is the unit normal (0, 0, 1) of the plane facing the camera, so at least 0.99999 everywhere (0.99999994 observed, the f32 normalization);
//! * the `R G B A` layers of the file are the linear image of the render (bit for bit) and agree with the accumulator divided
//!   by the sample count to 1e-6 (single precision of the division); the display image in float agrees with the 8-bit image
//!   to one level (the rounding of the 8-bit conversion);
//! * the other rows of the `export` report (EXR round trips, camera paths, option parsers) must pass as well.
//! Skips without a graphics adapter.

use crate::util::*;

#[test]
fn exr_aovs_hold_the_first_hit_quantities_at_known_pixels() {
    let Some(c) = gpu_check_cached("export") else { return };
    for row in arr(&c["checks"]) {
        assert_eq!(row["pass"].as_bool(), Some(true), "export check row '{}' failed: {}", row["check"], row["detail"]);
    }
    let known = check_row(&c, "exr_aovs_at_known_pixels");
    let d = &known["detail"];
    let v = num(&d["value_max_error"]);
    assert!(v < 1e-5, "value layer: largest error {v:e} against the pixel-center ramp (a half-pixel offset is 7.8e-3)");
    let depth = num(&d["depth_max_rel_error"]);
    assert!(depth < 1e-5, "depth layer: relative error {depth:e} against {} m", d["depth_expected_m"]);
    let nz = num(&d["normal_z_min"]);
    assert!(nz > 0.99999, "normal layer: smallest z component {nz}, the plane faces the camera");
    let acc = check_row(&c, "exr_linear_is_the_accumulator");
    assert!(num(&acc["detail"]["spp"]) >= 8.0, "{acc}");
    let disp = num(&check_row(&c, "display_float_matches_8_bit")["detail"]["max_difference_levels"]);
    assert!(disp <= 1.0, "the float display image differs from the 8-bit image by {disp} levels");
}
