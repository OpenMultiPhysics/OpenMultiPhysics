//! Material preview (`render::preview::material_preview`): a sphere of one material appearance on a checkered floor, path
//! traced under the studio environment. Checks the contract of the function and one physical effect.
//! Reference: the output is `size x size` RGBA8 pixels, sizes outside 16 to 1024 are rejected before any GPU work, and the
//! camera looks at the center of the sphere, which covers about 70 % of the half height of the image. A material with an
//! emission adds radiance to the surface: a dark sphere (base color sRGB 20, rough dielectric) that emits the sRGB color
//! (255, 200, 100) at strength 1, i.e. linear radiance (1, 0.58, 0.13), must be much brighter at its center than the same
//! sphere without emission, and its channels must keep the order of the emission color (R > G > B), which every monotone
//! tone curve preserves. Margins: 50 levels of 255 in luminance (the dark sphere reflects a few percent of the studio
//! light, the emitter returns a radiance near 1 before the tone curve; one fifth of the range is far below the expected
//! difference and far above the noise of 8 samples averaged over a 7 x 7 block) and 10 levels between channels.
//! Skips without a graphics adapter (the argument checks run anyway).

use crate::util::*;
use omp::materials::MaterialAppearance;
use omp::render::preview::material_preview;

fn center_mean(img: &[u8], size: usize) -> [f64; 3] {
    let (c, r) = (size / 2, 3usize);
    let mut s = [0f64; 3];
    for y in c - r..=c + r {
        for x in c - r..=c + r {
            for k in 0..3 {
                s[k] += img[4 * (y * size + x) + k] as f64;
            }
        }
    }
    s.map(|v| v / ((2 * r + 1) * (2 * r + 1)) as f64)
}

#[test]
fn material_preview_has_the_requested_size_and_an_emitter_is_brighter() {
    let plain = MaterialAppearance { color: [20, 20, 20, 255], metallic: 0.0, roughness: 0.5, ..Default::default() };
    for size in [0u32, 8, 15, 1025, 4096] {
        let e = material_preview(&plain, None, size, 1).expect_err(&format!("size {size} must be rejected"));
        assert!(e.contains("16 to 1024"), "size {size}: {e}");
    }
    let Some(_g) = gpu() else { return };
    let size = 48usize;
    let a = material_preview(&plain, None, size as u32, 8).expect("preview of the plain material");
    assert_eq!(a.len(), size * size * 4);
    let lamp = MaterialAppearance { emissive: [255, 200, 100], emissive_strength: 1.0, ..plain.clone() };
    let b = material_preview(&lamp, None, size as u32, 8).expect("preview of the emitter");
    assert_eq!(b.len(), size * size * 4);
    let (pa, pb) = (center_mean(&a, size), center_mean(&b, size));
    let lum = |p: [f64; 3]| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
    assert!(
        lum(pb) > lum(pa) + 50.0,
        "emitter center luminance {:.1} vs dark sphere {:.1} (levels of 255)",
        lum(pb),
        lum(pa)
    );
    assert!(pb[0] > pb[1] + 10.0 && pb[1] > pb[2] + 10.0, "emission color order R > G > B lost: {pb:?}");
    // the same inputs give the same image (fixed seed)
    assert_eq!(material_preview(&plain, None, size as u32, 8).unwrap(), a, "the preview must be deterministic");
}
