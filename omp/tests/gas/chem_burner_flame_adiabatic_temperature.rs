//! Burner-stabilized stoichiometric hydrogen-air flame fed at the mass flux rho_u S_L of the same mechanism: the
//! burned gas reaches the adiabatic flame temperature and equilibrium composition (Cantera, `h2o2.yaml`, mixture-averaged
//! transport, unburned gas at 300 K and 1 atm).
//!
//! Reference: a freely propagating flame consumes the unburned gas at m'' = rho_u S_L and conserves the total enthalpy
//! flux, so far downstream the gas is in the HP equilibrium state of the unburned mixture, T_ad = 2388 K (Turns, An
//! Introduction to Combustion, ch. 2 and 8; Law, Combustion Physics, ch. 7). A porous burner held at the unburned
//! temperature feeds the same flame; the heat the flame loses to the burner shrinks as the feed approaches rho_u S_L
//! (the flame lifts off the burner) and grows for a smaller feed, which cools the burned gas (the standard
//! burner-stabilized flame behavior; Kee, Coltrin and Glarborg, Chemically Reacting Flow, ch. 16). Here S_L, rho_u and the equilibrium come from the same mechanism and gas object
//! as the burner solution, so no value is borrowed from outside.
//!
//! Checks and tolerances (observed in brackets):
//! * burned-gas temperature at the outlet within 1 % of T_ad ([-0.5 %]: the 0.2 mm standoff of this very fast flame leaves
//!   a small loss to the burner, and the burned gas is still relaxing at the end of the 3 cm domain);
//! * the temperature never exceeds T_ad (by more than 1 K): the burner can only remove enthalpy;
//! * the H2O mass fraction at the outlet within 2 % of the equilibrium value ([0.6 %]);
//! * the flame stands near the burner: peak heat release within the first 10 % of the domain ([0.8 %]);
//! * a half feed (0.5 rho_u S_L) burns a flame that loses more heat: its outlet temperature is lower, by at least 50 K
//!   ([-217 K]) - the burned temperature tends to T_ad from below as the feed tends to rho_u S_L.
//!
//! Skipped without Cantera. Run: three flame solves, about 1 s in release mode.

use crate::common::*;
use omp::chem::KineticsGas;
use omp::gas::cantera::Gas;
use omp::gas::thermo;
use omp::model::ChemSettings;

#[test]
fn burner_flame_fed_at_rho_u_s_l_reaches_the_adiabatic_temperature() {
    if !crate::require_cantera() {
        return;
    }
    let mech = thermo::load("h2o2.yaml", "").expect("load h2o2.yaml thermo");
    let gas = Gas::new("h2o2.yaml", "").expect("load h2o2.yaml Gas");
    let kg = KineticsGas::new("h2o2.yaml", "").expect("load h2o2.yaml KineticsGas");
    let (t_u, p, length) = (300.0, 101_325.0, 0.03);
    let y_u = mech.fuel_air("H2", "O2:1, N2:3.76", 1.0).expect("stoichiometric H2/air");

    let s_l = gas.flame_speed(t_u, p, &y_u, &ChemSettings::default()).expect("free flame speed");
    let rho_u = gas.props(t_u, p, &y_u).expect("unburned properties").rho;
    let (t_ad, y_eq) = gas.equilibrate("HP", t_u, p, &y_u).expect("HP equilibrium");
    let i_h2o = kg.species_index("H2O").expect("H2O");
    assert!(s_l > 1.5 && s_l < 3.0, "S_L = {s_l} m/s of stoichiometric H2/air at 300 K (measured: about 2.1 - 2.5)");
    assert!(rel(t_ad, 2388.0) < 0.01, "T_ad = {t_ad} K of stoichiometric H2/air from 300 K (2388 K)");

    let solve = |frac: f64| {
        kg.burner_flame(t_u, p, &y_u, frac * rho_u * s_l, length, 512)
            .unwrap_or_else(|e| panic!("burner flame at {frac} rho_u S_L: {e}"))
    };
    let bf = solve(1.0);
    let t_out = *bf.t.last().unwrap();
    let y_out = bf.y.last().unwrap();
    assert!((bf.t[0] - t_u).abs() < 1.0, "burner temperature {} K vs {t_u} K", bf.t[0]);
    assert!(
        rel(t_out, t_ad) < 0.01,
        "burned-gas temperature {t_out:.1} K vs T_ad = {t_ad:.1} K (rel {:.2} %) for a feed of rho_u S_L = {:.4} kg/(m2 s)",
        100.0 * rel(t_out, t_ad),
        rho_u * s_l
    );
    assert!(bf.t_max <= t_ad + 1.0, "peak temperature {} K exceeds T_ad = {t_ad} K", bf.t_max);
    assert!(
        rel(y_out[i_h2o], y_eq[i_h2o]) < 0.02,
        "outlet Y_H2O = {:.5} vs equilibrium {:.5}",
        y_out[i_h2o],
        y_eq[i_h2o]
    );
    assert!(
        bf.z_peak_hrr < 0.1 * length,
        "heat release peaks at {} m, far from the burner (domain {length} m)",
        bf.z_peak_hrr
    );

    let half = solve(0.5);
    let t_half = *half.t.last().unwrap();
    assert!(
        t_half < t_out - 50.0,
        "half feed: outlet {t_half:.1} K must lie well below {t_out:.1} K (more heat lost to the burner)"
    );
}
