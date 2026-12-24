//! Sound power of a pulsating sphere (radius a, normal velocity amplitude v, the "Pulsating sphere"
//! acoustics example): W = ½·ρc·4πa²·v²·(ka)²/(1 + (ka)²), the exact monopole radiation
//! resistance; the sound power level re 1 pW follows.

use crate::common::*;

#[test]
fn pulsating_sphere_power() {
    let p = demo_id("wbm_pulsating_sphere");
    let num = |kind: &str, key: &str, default: f64| {
        p.components
            .iter()
            .find(|c| c.kind == kind)
            .and_then(|c| match c.params.get(key) {
                Some(Value::Num(v)) => Some(*v),
                _ => None,
            })
            .unwrap_or(default)
    };
    let (c0, rho0) = (num("ac_domain", "c", 340.0), num("ac_domain", "rho", 1.225));
    let a = p
        .components
        .iter()
        .find(|c| c.kind == "ac_obstacle")
        .and_then(|c| c.geom.as_ref())
        .and_then(|g| p.geometry(g.asset_id))
        .and_then(|asset| {
            asset.features.iter().find_map(|f| match &f.shape {
                GeomOp::Sphere { radius: omp::geom::ParamNum::Num(r), .. } => Some(*r),
                _ => None,
            })
        })
        .expect("ac_obstacle sphere radius from GeometryAsset");
    let v = num("ac_obstacle", "vn", 1e-3);
    let r = run(&p, 0);
    let pw = r.spectra.iter().find(|s| s.name == "radiated power").expect("radiated power spectrum");
    let lw = r.spectra.iter().find(|s| s.name == "sound power level").expect("sound power level spectrum");
    assert!(!pw.freq.is_empty());
    for ((fr, got), l) in pw.freq.iter().zip(&pw.data).zip(&lw.data) {
        let ka = 2.0 * std::f64::consts::PI * fr / c0 * a;
        let exact = 0.5 * rho0 * c0 * 4.0 * std::f64::consts::PI * a * a * v * v * ka * ka / (1.0 + ka * ka);
        assert_rel_below(*got, exact, 0.02, &format!("{fr} Hz: radiated power [W]"));
        let lexact = 10.0 * (exact / 1e-12).log10();
        assert!((l - lexact).abs() < 0.1, "{fr} Hz: Lw = {l:.2} vs {lexact:.2} dB");
    }
}
