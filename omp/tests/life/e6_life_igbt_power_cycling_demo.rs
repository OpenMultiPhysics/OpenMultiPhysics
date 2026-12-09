//! Example 'life_igbt_power_cycling': 150 power cycles of an IGBT module (500 W for 2 s, 0 W for 2 s) through R_jc = 0.12 K/W,
//! a 400 J/K base plate and R_ch = 0.05 K/W to a 65 C coolant. The base plate rises by about 500 * 0.05 / 2 = 12.5 K on
//! average, the junction swings by about 500 * 0.12 (1 - e^(-2/0.24)) = 60 K per full cycle (the first heat-up from the
//! coolant temperature is the largest half cycle, about 73 K). LESIT (Held et al. 1997): N_f = 3.025e5 dT^-5.039 exp(Ea / (kB Tjm)), Ea = 9.89e-20 J.
//! The monitor result is checked against the same sum evaluated from the junction channel with the library functions;
//! the bond-wire damage is about 3.14e-3 (life about 53 h of repeated mission): a Crank-Nicolson integration of the
//! two-node network (h = 0.5 ms, output every 0.1 s) with the ASTM three-point rainflow (gate 2 K) gives 150 counted cycles,
//! largest swing 72.80 K, full-cycle swing 60.56 K at 380.17 K, damage 4.534e-4 with the former constants and 3.1435e-3 with these.

use crate::common::*;
use crate::{metric, run_life};
use omp::life::rainflow::rainflow;
use omp::life::thermal::Lesit;

#[test]
fn bond_wire_life_of_the_power_cycling_example() {
    let p = demo_id("life_igbt_power_cycling");
    let res = run_life(&p);
    let cycles = metric(&res, "Bond-wire life", "cycles counted");
    assert!((cycles - 150.0).abs() <= 1.0, "{cycles} cycles");
    let swing = metric(&res, "Bond-wire life", "largest junction temperature swing");
    assert!(swing > 65.0 && swing < 80.0, "largest swing {swing} K");
    // damage again from the channel with the library: sum of count / N_f(range, mean) with the LESIT constants
    let tj = channel(&res, "Junction", "temperature");
    assert!(tj.iter().all(|t| *t > 300.0), "the junction temperature is in K");
    let lesit = Lesit::default();
    let d: f64 = rainflow(&tj, 2.0).iter().filter(|c| c.range > 2.0).map(|c| c.count / lesit.cycles(c.range, c.mean)).sum();
    let dm = metric(&res, "Bond-wire life", "damage");
    assert!(rel(dm, d) < 1e-5, "monitor {dm}, library {d}");
    assert!(rel(dm, 3.1435e-3) < 0.10, "damage {dm}");
    // full cycles (not the start-up half cycle): swing about 60.6 K
    let full: Vec<f64> = rainflow(&tj, 2.0).iter().filter(|c| c.count >= 1.0).map(|c| c.range).collect();
    let mean = full.iter().sum::<f64>() / full.len() as f64;
    assert!(mean > 58.5 && mean < 63.0, "mean full-cycle swing {mean} K");
    // life in hours of the repeated 600 s mission
    let life = metric(&res, "Bond-wire life", "life");
    assert!(rel(life * 3600.0, 600.0 / dm) < 1e-6);
    // die-attach solder (SAC305, Norris-Landzberg about the reference condition): small but nonzero damage
    let ds = metric(&res, "Die-attach solder", "damage");
    assert!(ds > 0.0 && rel(ds, 1.647e-3) < 0.25, "solder damage {ds}");
}
