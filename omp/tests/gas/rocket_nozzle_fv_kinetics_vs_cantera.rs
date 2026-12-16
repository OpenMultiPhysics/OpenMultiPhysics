//! Native finite-rate kinetics of the 2D / 3D finite-volume nozzle model against Cantera's constant-volume reactor.
//!
//! Reference: Cantera's `IdealGasReactor` (adiabatic, constant volume, CVODES at rtol 1e-9) with the same mechanism
//! (h2o2.yaml, 29 reactions, 10 species), integrated from the same initial state. The nozzle solver evaluates the
//! rates of every cell natively (L-stable Rosenbrock, a Cantera reactor per cell would cost milliseconds per cell)
//! and, when finite-rate chemistry is selected, checks the native integrator against Cantera at the start of the run
//! and logs the result: the chamber gas (equilibrium composition of the 7 MPa, 3595 K H2/O2 flame at O/F = 6) quenched
//! to 70 % of its temperature (2517 K) at 1 kg/m³ and reacted for 20 µs. The radicals recombine and the gas heats
//! up to 3111.9 K in both integrators; the largest difference of a species mass fraction is 5.6e-7.
//!
//! Tolerances: the check log prints T to 0.1 K; the native Rosenbrock step control keeps the species within about
//! 1e-6 of the stiff reference, so 1 K (a third of 0.03 %) in temperature and 1e-5 in mass fraction leave a factor
//! of 18 over the measured difference. The run is 2 flow steps on 24×6 cells (about 1 s).

use crate::common::*;

/// The number printed before `unit` after `key` in a log line, for example `number_after(line, "(Cantera ", " K")`.
fn number_after(line: &str, key: &str, end: &str) -> f64 {
    let s = line.split(key).nth(1).unwrap_or_else(|| panic!("'{key}' not in the log line: {line}"));
    let t = s.split(end).next().unwrap();
    t.trim().parse::<f64>().unwrap_or_else(|_| panic!("number '{t}' after '{key}' in: {line}"))
}

#[test]
fn native_kinetics_match_cantera_constant_volume_reactor() {
    if !crate::require_cantera() {
        return;
    }
    let p = nozzle_fv(omp::gas::nozzle::MODEL_2D, omp::gas::nozzle::CHEM_KIN, true, 1197.0, 2e-5, 1e-5, (24, 6, 16));
    let r = run(&p, 1);
    let line = r
        .log
        .iter()
        .find(|l| l.contains("native kinetics against Cantera"))
        .unwrap_or_else(|| panic!("no kinetics check in the log:\n{}", r.log.join("\n")));
    let t_start = number_after(line, "reactor from the chamber gas at ", " K");
    let t_nat = number_after(line, "20 µs): T ", " K (Cantera");
    let t_ct = number_after(line, "(Cantera ", " K, start");
    let dy = number_after(line, "largest mass-fraction difference ", " (");
    // the chamber gas quenched to 70 % of 3595 K
    assert!((t_start - 0.7 * 3595.0).abs() < 1.0, "start temperature {t_start} K");
    // recombination of the radicals heats the quenched gas by several hundred kelvin: the check is not trivial
    assert!(t_ct - t_start > 300.0, "Cantera reactor T {t_ct} K from {t_start} K: no reaction");
    assert!((t_nat - t_ct).abs() < 1.0, "native T {t_nat} K vs Cantera {t_ct} K");
    assert!(dy < 1e-5, "largest mass-fraction difference {dy} vs Cantera");
}
