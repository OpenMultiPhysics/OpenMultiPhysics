//! Archimedes buoyancy on a fixed, fully submerged block in a hydrostatic SPH tank.
//!
//! Source: Archimedes' principle: the net fluid force on a submerged body is the weight of the
//! displaced liquid, `F_y = rho g V`. Example `sph_submerged_block_buoyancy`: block `0.08 x 0.08 m`,
//! depth `0.05 m` (`V = 3.2e-4 m^3`), `rho = 998.2 kg/m^3`: `F_y = 3.135 N`, `F_x = 0`. The pressure
//! probes 0.048 m below and above the centre differ by `rho g * 0.096 m = 940 Pa`.
//!
//! Tested across five particle spacings spanning both integer (`20, 16, 10, 5 mm`) and non-integer
//! (`12.5 mm`, `L / dx = 6.4`) body-to-spacing ratios, including fine resolutions (`10, 5 mm`)
//! where the solid interior is thicker than the inward boundary shell. Tolerance 5 % on the
//! time-averaged force (`t >= 0.3 s`): convergence across all five spacings verifies zero trapped
//! interior fluid, body-fitted displaced volume conservation, and symmetric fluid-solid clearance.

use crate::common::*;

fn mean_after(t: &[f64], y: &[f64], t0: f64) -> f64 {
    let v: Vec<f64> = t.iter().zip(y).filter(|(t, _)| **t >= t0).map(|(_, y)| *y).collect();
    v.iter().sum::<f64>() / v.len() as f64
}

#[test]
fn sph_submerged_block_buoyancy_equals_displaced_weight() {
    const RHO: f64 = 998.2;
    const G: f64 = 9.81;
    let f_arch = RHO * G * 0.08 * 0.08 * 0.05;

    for dx in [0.02_f64, 0.016, 0.0125, 0.01, 0.005] {
        let mut p = demo_id("sph_submerged_block_buoyancy");
        set_attr(&mut p, "sph_domain", "dx", n(dx));
        let r = run(&p, 0);
        let label = format!("dx = {:.1} mm", dx * 1e3);

        // The fluid pressure itself is hydrostatic: check the probes bracketing the block once
        // the spacing resolves the 8 mm probe-to-face clearance (`dx <= 10 mm`; at coarser `dx`,
        // one-sided fluid kernel truncation against the block shifts the effective probe spacing
        // by ~0.7 * dx).
        if dx <= 0.01 {
            let p_below = mean_after(&r.time, &channel(&r, "Probe below", "pressure"), 0.3);
            let p_above = mean_after(&r.time, &channel(&r, "Probe above", "pressure"), 0.3);
            let dp = RHO * G * 0.096;
            assert!(
                rel(p_below - p_above, dp) < 0.05,
                "{label}: pressure difference {:.0} Pa vs rho g dy = {dp:.0} Pa",
                p_below - p_above
            );
        }

        let fy = mean_after(&r.time, &channel(&r, "Block FSI", "fluid force y"), 0.3);
        let fx = mean_after(&r.time, &channel(&r, "Block FSI", "fluid force x"), 0.3);
        assert!(
            rel(fy, f_arch) < 0.05,
            "{label}: buoyancy force {fy:.3} N vs displaced weight rho g V = {f_arch:.3} N"
        );
        assert!(fx.abs() < 0.03 * f_arch, "{label}: spurious horizontal force {fx:.3} N");
    }
}
