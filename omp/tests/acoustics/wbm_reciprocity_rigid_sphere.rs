//! Acoustic reciprocity (Acoustics (WBM) on the map): a monopole point source (1 Pa at 1 m) and a microphone near a
//! rigid sphere (a = 0.2 m) in free space. The Green's function of the scattering problem is symmetric,
//! G(A, B) = G(B, A) (Rayleigh 1878; Pierce, Acoustics, §6-3), so the pressure at B from a source at A equals the
//! pressure at A from the same source at B, at every frequency. A at (−0.6, 0.1, 0.05) m and B at (0.4, 0.5, −0.2) m
//! lie on different sides of the sphere and at different distances (0.61 m and 0.67 m from its center), so the sphere
//! shadows the direct path and the two levels are not trivially equal to the free-field value.
//! Tolerance 0.01 dB (0.1 % of the pressure): the sphere is exact in the wave based model (its own exterior
//! expansion) and the source field is a closed form, so the two runs agree to the printed precision (< 0.001 dB at
//! the six frequencies 20 … 1000 Hz in the scratch run); a wrong source term or an asymmetric coupling
//! (e.g. scattering coefficients applied to the wrong side) breaks the equality.

use crate::common::*;

fn sphere_with_source(src: [f64; 3], mic: [f64; 3]) -> Project {
    let mut b = B::new("reciprocity", "");
    let dom = b.add(
        "ac_domain",
        "Fluid",
        380.0,
        320.0,
        &[("adim", ch("3D")), ("region", ch("Unbounded (radiation / scattering)")), ("radius", n(0.0))],
    );
    let sph = b.add("ac_obstacle", "Sphere", 80.0, 130.0, &[("bc", ch("Rigid"))]);
    b.set_geom(sph, sphere_asset("Sphere", [0.0; 3], 0.2));
    let s = b.add("ac_source", "Monopole", 230.0, 130.0, &[("pos", v3(src[0], src[1], src[2])), ("strength", n(1.0))]);
    let m = b.add("ac_mic", "Microphone", 380.0, 130.0, &[("pos", v3(mic[0], mic[1], mic[2]))]);
    let ac = b.add(
        "wbm_acoustics",
        "Acoustics",
        640.0,
        320.0,
        &[("mode", ch("Acoustic model built on the map")), ("n_trunc", n(1.0)), ("store_fields", Value::Bool(false))],
    );
    for id in [sph, s, m] {
        b.con(id, "domain", dom, "boundaries");
    }
    b.con(ac, "model", dom, "boundaries");
    let mut p = b.p;
    p.study.kind = StudyKind::Frequency;
    p.study.gravity = [0.0; 3];
    p.study.f_min = 20.0;
    p.study.f_max = 1000.0;
    p.study.n_freq = 6;
    p.study.freq_log = false;
    p
}

#[test]
fn wbm_reciprocity_rigid_sphere() {
    let (a, b) = ([-0.6, 0.1, 0.05], [0.4, 0.5, -0.2]);
    let spl = |r: &CaseResult| {
        let s: Vec<_> = r.spectra.iter().filter(|s| s.name.starts_with("SPL at (")).collect();
        assert_eq!(
            s.len(),
            1,
            "one microphone expected: {:?}",
            r.spectra.iter().map(|s| s.name.clone()).collect::<Vec<_>>()
        );
        s[0].data.clone()
    };
    let ab = spl(&run(&sphere_with_source(a, b), 0));
    let ba = spl(&run(&sphere_with_source(b, a), 0));
    assert_eq!(ab.len(), ba.len());
    for (k, (x, y)) in ab.iter().zip(&ba).enumerate() {
        assert!(
            x.is_finite() && y.is_finite() && (x - y).abs() < 0.01,
            "line {k}: source at A, mic at B: {x:.3} dB vs source at B, mic at A: {y:.3} dB"
        );
    }
    // not the free-field value of the direct path (the sphere scatters): at the highest line it differs clearly
    let k = ab.len() - 1;
    let d = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
    let free = 20.0 * (1.0 / d / 2f64.sqrt() / 2e-5).log10();
    assert!((ab[k] - free).abs() > 0.05, "no scattering visible: {} dB vs free field {free:.3} dB", ab[k]);
}
