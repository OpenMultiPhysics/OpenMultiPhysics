//! R-410A as a pseudo-pure fluid (Lemmon 2003 EOS of the blend at fixed composition): the saturation pressure
//! from the Maxwell criterion of that EOS lies between the dew and bubble pressures of the blend (CoolProp
//! 8.1.0, which evaluates the separate ancillary curves of the mixture; temperature glide of R-410A < 0.2 K),
//! and closer than 0.35 % to each.

use omp::fluids::pure_fluid;

#[test]
fn pseudo_pure_saturation_lies_between_dew_and_bubble() {
    let f = pure_fluid("R-410A").unwrap();
    // (T [K], bubble p [Pa], dew p [Pa]) from CoolProp 8.1.0
    for (t, pb, pd) in
        [(233.15, 175498.38, 174849.79), (273.15, 800705.38, 798082.98), (313.15, 2425641.80, 2418608.53)]
    {
        let p = f.sat_t(t).unwrap().p;
        assert!(
            p > pd * (1.0 - 1e-4) && p < pb * (1.0 + 1e-4),
            "R-410A at {t} K: Maxwell p {p} Pa outside dew {pd} – bubble {pb}"
        );
        assert!(
            (p / pb - 1.0).abs() < 3.5e-3 && (p / pd - 1.0).abs() < 3.5e-3,
            "R-410A at {t} K: p {p} Pa vs bubble {pb} / dew {pd}"
        );
    }
}
