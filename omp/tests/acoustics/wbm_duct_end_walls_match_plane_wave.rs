//! Acoustic Wall components (`ac_wall`) of the example `wbm_duct_end_rigid_soft_cases`: a piston (normal velocity v = 1 mm/s) at x = 0 and an
//! end wall at x = L = 2 m that is rigid (case 1) or sound-soft, p = 0 (case 2), on a 2D duct of height 0.3 m (ρ = 1.225 kg/m³, c = 340 m/s).
//! Below the cut-on c/(2H) = 567 Hz the exact solution is one-dimensional (Kinsler et al., Fundamentals of Acoustics, sec. 9.2 and 9.6)
//!     rigid:  |p(x)| = ρ c v |cos(k (L − x)) / sin(k L)|,     soft:  |p(x)| = ρ c v |sin(k (L − x)) / cos(k L)|,
//! SPL = 20 log10(|p| / √2 / 20 µPa). The sweep has 58 lines from 20 to 300 Hz (4.91 Hz apart, none on a resonance of either duct), the
//! microphones sit at x = 0.1 m and x = 1.9 m. Tolerance 0.01 dB: the example states 0.001 dB for the wave based result against the closed
//! form; the margin covers the integration rule and platform differences. The test also checks that the walls act as claimed, the rigid end
//! being a pressure antinode (louder at x = 1.9 m than at 0.1 m at 20 Hz) and the soft end a node (25 dB below its piston side, 29 dB below the rigid duct at x = 1.9 m).

use crate::common::*;

const RHO: f64 = 1.225;
const C0: f64 = 340.0;
const LEN: f64 = 2.0;
const V: f64 = 1e-3;

fn exact_spl(rigid: bool, x: f64, f: f64) -> f64 {
    let k = 2.0 * std::f64::consts::PI * f / C0;
    let shape = if rigid { (k * (LEN - x)).cos() / (k * LEN).sin() } else { (k * (LEN - x)).sin() / (k * LEN).cos() };
    20.0 * (RHO * C0 * V * shape.abs() / 2f64.sqrt() / 2e-5).log10()
}

#[test]
fn duct_end_walls_reproduce_the_rigid_and_soft_plane_wave_solutions() {
    let p = demo_id("wbm_duct_end_rigid_soft_cases");
    assert_eq!(p.cases.cases.len(), 2, "rigid and sound-soft end");
    let mics = [0.1, 1.9];
    let mut at_20hz = [[0.0; 2]; 2];
    for (case, rigid) in [true, false].into_iter().enumerate() {
        let r = run(&p, case);
        let spectra: Vec<_> = r.spectra.iter().filter(|s| s.name.starts_with("SPL at (")).collect();
        assert_eq!(
            spectra.len(),
            mics.len(),
            "spectra {:?}",
            r.spectra.iter().map(|s| s.name.clone()).collect::<Vec<_>>()
        );
        for (m, (s, x)) in spectra.iter().zip(mics).enumerate() {
            assert_eq!(s.freq.len(), 58, "58 sweep frequencies");
            for (f, got) in s.freq.iter().zip(&s.data) {
                let exact = exact_spl(rigid, x, *f);
                assert_abs_below(
                    *got,
                    exact,
                    0.01,
                    &format!(
                        "{} end, x = {x} m, {f:.1} Hz: SPL vs closed form [dB]",
                        if rigid { "rigid" } else { "soft" }
                    ),
                );
            }
            at_20hz[case][m] = s.data[0];
        }
    }
    // the rigid end is a pressure antinode (+2.4 dB over the piston side), the soft end a node (-24.9 dB)
    assert!(at_20hz[0][1] > at_20hz[0][0] + 2.0, "rigid end at 20 Hz: {:?}", at_20hz[0]);
    assert!(at_20hz[1][0] - at_20hz[1][1] > 20.0, "soft end at 20 Hz: {:?}", at_20hz[1]);
}
