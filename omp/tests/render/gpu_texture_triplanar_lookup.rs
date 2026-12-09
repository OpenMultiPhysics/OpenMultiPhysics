//! Texture lookup (path tracer): the color map of a material is read at the right place, through the UVs of the mesh and through
//! the triplanar projection of a mesh without UVs.
//! Reference: a 64 x 64 texture of 4 x 4 tiles of 16 texels, tile (tx, ty) of the 8-bit sRGB color (40 + 60 tx, 40 + 60 ty, 128),
//! on a white Lambert plane in a uniform white environment of radiance 1: a Lambert surface of albedo rho under uniform
//! radiance L returns rho L, so a pixel shows k times the linear color of the texel under it (sRGB decoded with the IEC 61966-2-1
//! curve), k being the exposure constant of the report. Per tile the mean of the pixels at least 2 texels inside the tile (clear
//! of the bilinear filter and of the jitter of the samples) must match, so a mirrored, shifted or transposed lookup fails
//! (neighboring tiles differ by at least a factor 1.8 in linear light in one channel: sRGB 190 against 250). The cases: UVs of the mesh
//! ("uv"), the default mode with UVs, triplanar with a tile size of 2 m on the +z face (u = -x, v = y, repeated), the default
//! mode without UVs (triplanar, 1 m tiles), and "UVs only" without UVs, where no texture is applied and the plane stays white.
//!
//! The tolerance is 1e-3 per channel. The texel colors are exact 8-bit values, a Lambert plane in a uniform environment has no
//! variance, and the pixels used lie at least 2 texels inside a tile, so only float rounding of the texture decode and the
//! accumulation is left (6.7e-7 observed on Apple M4 Max / Metal); 1e-3 is far below the smallest difference between two tiles
//! (a factor 1.8 in linear light) and far below one 8-bit level of the darkest channel (sRGB 40 to 41 is 4.4 % in linear
//! light), so a decode that is off by one level fails too. Skips without a graphics adapter.

use crate::util::*;

#[test]
fn texture_is_read_where_the_uv_or_the_triplanar_projection_puts_it() {
    let Some(c) = gpu_check_cached("materials") else { return };
    let t = &c["texture_lookup"];
    let cases = arr(&t["cases"]);
    assert_eq!(cases.len(), 5, "{t}");
    let mut seen = 0;
    for case in cases {
        let label = case["case"].as_str().unwrap_or("?");
        let tiles = num(&case["tiles_checked"]);
        let err = num(&case["max_rel_error"]);
        let need = if label.contains("no texture") { 1.0 } else { 16.0 };
        assert!(tiles >= need, "{label}: only {tiles} tiles were measured, {need} needed");
        assert!(err <= 1e-3, "{label}: a tile is {:.4} % off the texel color", 100.0 * err);
        seen += label.contains("triplanar") as usize;
    }
    assert_eq!(seen, 2, "the triplanar cases: {t}");
}
