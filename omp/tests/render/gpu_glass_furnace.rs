//! White furnace for transmissive materials (path tracer): a sphere of a clear dielectric inside a uniform environment of
//! radiance 1 returns radiance 1 in every pixel it covers, whatever the number of refractions and internal reflections.
//! Reference: a dielectric interface neither absorbs nor emits (Fresnel reflectance R plus transmittance T = 1 for the
//! smooth interface; the microfacet BSDF of Walter et al. 2007 conserves energy up to the multiple scattering between
//! microfacets, which the albedo-scaling compensation of Kulla and Conty 2017 restores), so the fixed point of the rendering
//! equation in a uniform environment is L = 1 for the sphere with the sky behind it. Cases (64 x 64 pixels, 64 samples per
//! pixel in `--quick`, up to 64 path vertices): smooth glass (index 1.5), roughness 0.3 and 0.5 (indices 1.5, 1.33), a mixture of
//! 50 % transmission and a dielectric base, and a metal-dielectric blend of 50 % metallic and full transmission. And one
//! negative control: the same rough glass without the compensation must lose more than 2 % of the energy (otherwise the
//! compensation and this test prove nothing), and may never gain energy.
//!
//! Tolerances: 1 % for smooth glass and 2 % for the rough interfaces, the values of the check. The sampling error is
//! small (the sphere covers 2 658 pixels at 64 samples, 1.7e5 samples; the weight of the rough interface has a coefficient of
//! variation of the order 0.3, so 7e-4 of the mean); what remains is the 64-vertex cap and, for the rough cases, the accuracy
//! of the compensation tables, which is why those two percent exceed the smooth case (observed on Apple M4 Max / Metal: 1e-7 for
//! the smooth sphere, at most 3.2e-3 for the rough ones). Skips without a graphics adapter.

use crate::util::*;

#[test]
fn glass_sphere_in_a_white_furnace_returns_the_environment_radiance() {
    let Some(c) = gpu_check_cached("materials") else { return };
    let f = &c["furnace"];
    assert!(
        num(&f["spp"]) >= 64.0 && num(&f["max_depth"]) >= 64.0,
        "the furnace needs 64 samples and 64 path vertices: {f}"
    );
    let cases = arr(&f["cases"]);
    assert_eq!(cases.len(), 7, "five compensated cases, one smooth, one uncompensated: {f}");
    let tolerances = [0.01, 0.02, 0.02, 0.02, 0.02, 0.02];
    for (row, tol) in cases.iter().zip(tolerances) {
        let (label, mean) = (row["case"].as_str().unwrap_or("?"), num(&row["mean"]));
        let err = rel(mean, 1.0);
        assert!(
            err <= tol,
            "{label}: mean radiance {mean:.5}, expected 1 within {:.0} % ({:.3} % off)",
            100.0 * tol,
            100.0 * err
        );
    }
    let labels: Vec<&str> = cases.iter().map(|r| r["case"].as_str().unwrap_or("")).collect();
    assert!(
        labels[0].contains("smooth")
            && labels[1].contains("0.3")
            && labels[4].contains("dielectric base")
            && labels[5].contains("metallic"),
        "cases: {labels:?}"
    );
    let unc = &cases[6];
    let (m_unc, m_comp) = (num(&unc["mean"]), num(&unc["compensated"]));
    assert!(
        m_unc < m_comp - 0.02,
        "without the compensation the rough interface must lose energy: {m_unc:.4} vs {m_comp:.4}"
    );
    assert!(m_unc <= 1.01, "an uncompensated interface returns {m_unc:.4}: it must not create energy");
}
