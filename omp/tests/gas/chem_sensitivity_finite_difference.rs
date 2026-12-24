//! Normalized kinetic sensitivities of a constant-pressure H2-air ignition against central finite differences of the
//! rate constants (Cantera CVODES forward sensitivities, `h2o2.yaml`, stoichiometric mixture at 1200 K and 1 atm).
//!
//! Reference: the normalized sensitivity of a state variable y to the pre-exponential factor A_i of reaction i is
//!   S_i = (1/y) dy / d ln A_i
//! (Turanyi and Tomlin, Analysis of Kinetic Reaction Mechanisms, 2014, ch. 2; Cantera's reactor sensitivities use a
//! unit rate multiplier per reaction, which is the same derivative). It is evaluated independently by central
//! differences: the mechanism file is copied with A_i multiplied by exp(+delta) and exp(-delta), delta = 0.005, the
//! adiabatic constant-pressure reactor is integrated to the same time with both copies, and
//!   S_i,FD = (y+ - y-) / (2 delta y_base).
//!
//! The comparison time is 0.88 of the ignition delay (about 40 us of 45 us), where the temperature has started to
//! rise (+41 K) and the sensitivities are large (the chain-branching reaction H + O2 <=> O + OH dominates) but the
//! rise is still smooth, so that the finite difference is accurate: its truncation error is
//! (a delta)^2 / 6 with a = d ln(y - y0) / d ln A_i <= 20, i.e. below 0.2 %. The three reactions of largest |S_T|
//! that have a plain `rate-constant` entry are compared for the temperature and for the H2O mass fraction.
//!
//! Tolerances: 5 % of the sensitivity (the forward sensitivities are integrated with a relative tolerance of 1e-4 and
//! the reactor with 1e-9, so the observed agreement is far inside the band; the band also covers the finite-difference
//! truncation above), and the signs agree.
//!
//! Skipped without Cantera, and when the mechanism file is not found in the data folder. Run: about 1 s in release mode.

use crate::common::close;
use omp::chem::{KineticsGas, ReactorMode};
use omp::gas::cantera::Gas;
use omp::gas::thermo;
use omp::model::ChemSettings;

const T0: f64 = 1200.0;
const P0: f64 = 101_325.0;
const DELTA: f64 = 0.005;

/// Species of both sides of a reaction equation as sorted token lists (order of the terms is irrelevant).
fn sides(eq: &str) -> Vec<Vec<String>> {
    let mut v: Vec<Vec<String>> = eq
        .split("<=>")
        .map(|s| {
            let mut t: Vec<String> = s.split('+').map(|x| x.trim().to_string()).collect();
            t.sort();
            t
        })
        .collect();
    v.sort();
    v
}

/// Equation text and whether the entry has a plain `rate-constant` line, per reaction of the YAML `reactions:` list.
fn reaction_entries(text: &str) -> Vec<(String, bool)> {
    let mut out: Vec<(String, bool)> = Vec::new();
    let mut in_reactions = false;
    for line in text.lines() {
        if line.trim_end() == "reactions:" {
            in_reactions = true;
        } else if in_reactions && let Some(rest) = line.strip_prefix("- equation:") {
            let eq = rest.split('#').next().unwrap_or("").trim().to_string();
            out.push((eq, false));
        } else if in_reactions
            && line.trim_start().starts_with("rate-constant:")
            && let Some(last) = out.last_mut()
        {
            last.1 = true;
        }
    }
    out
}

/// The mechanism text with the pre-exponential factor of reaction `rxn` (0-based, order of the file) multiplied by `factor`.
fn scaled_mechanism(text: &str, rxn: usize, factor: f64) -> String {
    let mut out = String::with_capacity(text.len() + 64);
    let (mut in_reactions, mut count, mut done) = (false, 0usize, false);
    for line in text.lines() {
        if line.trim_end() == "reactions:" {
            in_reactions = true;
        } else if in_reactions && line.starts_with("- equation:") {
            count += 1;
        }
        if in_reactions && count == rxn + 1 && !done && line.trim_start().starts_with("rate-constant:") {
            let a0 = line.find("A: ").expect("A in rate-constant") + 3;
            let a1 = a0 + line[a0..].find(',').expect("end of A");
            let a: f64 = line[a0..a1].trim().parse().expect("A value");
            out.push_str(&format!("{}{:.12e}{}\n", &line[..a0], a * factor, &line[a1..]));
            done = true;
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    assert!(done, "reaction {rxn} has no rate-constant line to scale");
    out
}

#[test]
fn ignition_sensitivities_match_central_finite_differences_of_the_rate_constants() {
    if !crate::require_cantera() {
        return;
    }
    let path = std::path::Path::new(&omp::gas::cantera::data_dir()).join("h2o2.yaml");
    // Cantera is linked here, so its data directory must hold the bundled mechanism: a missing file is a failure
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("mechanism file {} not readable: {e}", path.display()));
    let mech = thermo::load("h2o2.yaml", "").expect("load h2o2.yaml thermo");
    let kg = KineticsGas::new("h2o2.yaml", "").expect("load h2o2.yaml KineticsGas");
    let gas = Gas::new("h2o2.yaml", "").expect("load h2o2.yaml Gas");
    let y0 = mech.fuel_air("H2", "O2:1, N2:3.76", 1.0).expect("stoichiometric H2/air");
    let i_h2o = kg.species_index("H2O").expect("H2O");

    let entries = reaction_entries(&text);
    assert_eq!(entries.len(), kg.nrxn(), "the YAML file and the loaded mechanism list different numbers of reactions");

    let tau = gas
        .ignition_delay_mode(true, T0, P0, &y0, 5e-3, &ChemSettings::default())
        .expect("ignition delay")
        .expect("1200 K stoichiometric H2/air ignites");
    let t_eval = 0.88 * tau;
    let sens = kg.sensitivity(ReactorMode::ConstantPressure, T0, P0, &y0, t_eval, Some(i_h2o)).expect("sensitivity");

    // state of an adiabatic constant-pressure reactor at t_eval for a mechanism file: (T, Y_H2O)
    let state = |g: &Gas| -> (f64, f64) {
        let h = g.reactor(true, T0, P0, &y0, &[t_eval], 0.0, 0.0).expect("reactor");
        (h.t[0], h.y[0][i_h2o])
    };
    let (t_base, y_base) = state(&gas);
    assert!(
        t_base - T0 > 20.0,
        "at 0.88 of the ignition delay ({tau:.3e} s) the reactor has risen by {:.1} K only",
        t_base - T0
    );

    // reactions of largest |S_T| with a plain rate-constant entry and an equation that matches the file entry
    let mut chosen = Vec::new();
    for r in sens.top_temp_sensitivities(12) {
        let (eq, plain) = &entries[r.index];
        if *plain && sides(eq) == sides(&r.equation) && r.value.abs() > 0.02 {
            chosen.push(r);
        }
        if chosen.len() == 3 {
            break;
        }
    }
    assert!(
        chosen.len() >= 2,
        "fewer than two plain reactions among the top sensitivities: {:?}",
        sens.top_temp_sensitivities(12)
    );

    let tmp = std::env::temp_dir();
    let run_scaled = |rxn: usize, factor: f64, tag: &str| -> (f64, f64) {
        let file = tmp.join(format!("omp_h2o2_fd_{}_{rxn}_{tag}.yaml", std::process::id()));
        std::fs::write(&file, scaled_mechanism(&text, rxn, factor)).expect("write the scaled mechanism");
        let g = Gas::new(file.to_str().expect("utf-8 path"), "").expect("load the scaled mechanism");
        let s = state(&g);
        let _ = std::fs::remove_file(&file);
        s
    };
    for r in &chosen {
        let (tp, yp) = run_scaled(r.index, DELTA.exp(), "p");
        let (tm, ym) = run_scaled(r.index, (-DELTA).exp(), "m");
        let st_fd = (tp - tm) / (2.0 * DELTA * t_base);
        let sy_fd = (yp - ym) / (2.0 * DELTA * y_base);
        let st = r.value;
        let sy = sens.sens_y[r.index];
        close(
            st,
            st_fd,
            0.05 * st_fd.abs(),
            &format!("S_T of '{}': CVODES vs finite difference (t = {t_eval:.3e} s)", r.equation),
        );
        close(
            sy,
            sy_fd,
            0.05 * sy_fd.abs(),
            &format!("S_H2O of '{}': CVODES vs finite difference (t = {t_eval:.3e} s)", r.equation),
        );
    }
}
