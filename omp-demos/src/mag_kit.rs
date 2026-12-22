//! Building blocks of the magnetic field examples: regions of a magnetic FE domain with the fields that the
//! examples do not set left at their defaults.

use omp_core::fe::Feature;
use omp_core::mag::link::MagInlineRegion;

/// Region of a magnetic FE domain with every field but `id`, `name`, `material`, `sigma`, `bh_points` and
/// `features` unset.
pub fn mag_region_full(
    id: Option<u32>,
    name: &str,
    material: &str,
    sigma: Option<f64>,
    bh_points: Option<Vec<[f64; 2]>>,
    features: Vec<Feature>,
) -> MagInlineRegion {
    MagInlineRegion {
        id,
        name: name.into(),
        material: material.into(),
        features,
        sigma,
        j_src: None,
        pm_dir: None,
        bh_points,
        use_total_potential: None,
    }
}

/// Non-conducting region (conductivity 0) without an id.
pub fn mag_region(name: &str, material: &str, features: Vec<Feature>) -> MagInlineRegion {
    mag_region_full(None, name, material, Some(0.0), None, features)
}

/// Region with the conductivity `sigma` (S/m), without an id.
pub fn mag_region_sigma(name: &str, material: &str, sigma: f64, features: Vec<Feature>) -> MagInlineRegion {
    mag_region_full(None, name, material, Some(sigma), None, features)
}

/// Region with an optional conductivity (`None`: the material's own), without an id.
pub fn mag_region_opt(name: &str, material: &str, sigma: Option<f64>, features: Vec<Feature>) -> MagInlineRegion {
    mag_region_full(None, name, material, sigma, None, features)
}

/// Region with an id and an optional conductivity.
pub fn mag_region_id(
    id: u32,
    name: &str,
    material: &str,
    sigma: Option<f64>,
    features: Vec<Feature>,
) -> MagInlineRegion {
    mag_region_full(Some(id), name, material, sigma, None, features)
}

/// Region with an id, an optional conductivity and an optional B-H curve (rows of `[H (A/m), B (T)]`).
pub fn mag_region_id_bh(
    id: u32,
    name: &str,
    material: &str,
    sigma: Option<f64>,
    bh: Option<Vec<[f64; 2]>>,
    features: Vec<Feature>,
) -> MagInlineRegion {
    mag_region_full(Some(id), name, material, sigma, bh, features)
}
