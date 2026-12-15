#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// Closed combustor, duct ring and motored cylinder with the initial gas given as mole fractions, mass fractions or burned fuel-air products; the compression agrees with the isentropic integral of cv/T.
pub fn build() -> Project {
    let mut b = B::new(
        "Initial gas composition of closed reactors - mole fractions, mass fractions and burned products (combustor, duct, cylinder)",
        "Three closed gas elements, each in four rows that give the same stoichiometric hydrogen-air gas (H2 + 0.5 (O2 + 3.76 N2), h2o2 mechanism, 1 bar, 300 K) or its combustion products in a different way: 'Mole fractions' (H2:2, O2:1, N2:3.76), 'Mass fractions' (H2:0.0285224, O2:0.2263540, N2:0.7451236, the same mixture), 'Burned fuel–air mixture' (H2 at φ = 1) and 'Mole fractions' of the products (H2O:2, N2:3.76). The elements are a 2 L Combustor without fuel feed (frozen chemistry), a 0.4 m reactive Duct ring (periodic, 8 cells, frozen chemistry) and a closed motored Engine Cylinder (86 × 86 mm, compression ratio 10, 1500 rpm, both valve lifts zero, adiabatic walls) that runs one revolution, a compression to top dead centre and the expansion back to bottom dead centre (40 ms from bottom dead centre at t = 0). The duct reports no species; it takes part through the Chapman-Jouguet detonation speed that the run log gives for its fresh mixture: 1976.03 m/s for both reactant rows (about 1970 m/s is the literature value for stoichiometric hydrogen-air at 1 atm and 300 K) and 406.16 m/s for both product rows (no heat release left, so the speed is close to the sound speed of the products). Analytic checks. (1) Composition and mass: the combustors hold X_H2 = 2/6.76 = 0.2959, X_O2 = 0.1479, X_N2 = 0.5562 (reactants, both forms to 1e-7) and X_H2O = 1/2.88 = 0.3472, X_N2 = 0.6528 (products, both forms identical); their mass at 1 bar, 300 K, m = pVW/(R_u T) with W = 20.912 and 24.542 kg/kmol, is 1.6767 g and 1.9678 g in the 2 L; the cylinders hold 0.46535 g and 0.54613 g in the 0.555 L at bottom dead centre. (2) Compression: with no heat transfer and both valves closed the cylinder follows an isentropic compression of the ideal-gas mixture with the NASA heat capacities, ∫(c_v/T) dT = R ln(CR): integrating the cv of the Mixture Properties calculator for the same composition gives T_TDC = 733.21 K, p_TDC = p0 CR T/T0 = 24.440 bar for the reactants (simulated 733.22 K and 24.440 bar, identical for the mole and mass forms) and 685.89 K, 22.863 bar for the products (simulated 685.90 K and 22.863 bar): the products, with the higher heat capacity (γ = 1.372 against 1.401 at 300 K), heat less in the same compression.",
    );
    b.add(
        "gas_combustor",
        "Chamber Mole",
        100.0,
        100.0,
        &[
            ("v", n(0.002)),
            ("p0", n(100000.0)),
            ("T0", n(300.0)),
            ("fuel_flow", fc(0.0)),
            ("fuel_in", txt("H2:1")),
            ("fuel", txt("H2")),
            ("chem", ch("None (frozen)")),
            ("comp", ch("Mole fractions")),
            ("x", txt("H2:2, O2:1, N2:3.76")),
        ],
    );
    b.add(
        "gas_duct",
        "Ring Mole",
        320.0,
        100.0,
        &[
            ("length", n(0.4)),
            ("area", n(0.001)),
            ("ncells", i(8)),
            ("p0", n(100000.0)),
            ("T0", n(300.0)),
            ("periodic", yes()),
            ("inj_area", n(0.0)),
            ("exit_area", n(0.0)),
            ("ignite", no()),
            ("fuel", txt("H2")),
            ("chem", ch("None (frozen)")),
            ("comp", ch("Mole fractions")),
            ("x", txt("H2:2, O2:1, N2:3.76")),
        ],
    );
    b.add(
        "gas_cylinder",
        "Cylinder Mole",
        560.0,
        100.0,
        &[
            ("bore", n(0.086)),
            ("stroke", n(0.086)),
            ("rod", n(0.145)),
            ("cr", n(10.0)),
            ("rpm", n(1500.0)),
            ("phase", n(180.0)),
            ("comb", ch("Motored (no combustion)")),
            ("ht", ch("Adiabatic")),
            ("p0", n(100000.0)),
            ("T0", n(300.0)),
            ("fuel", txt("H2")),
            ("iv_lift", n(0.0)),
            ("ev_lift", n(0.0)),
            ("comp", ch("Mole fractions")),
            ("x", txt("H2:2, O2:1, N2:3.76")),
        ],
    );
    b.add(
        "gas_combustor",
        "Chamber Mass",
        100.0,
        260.0,
        &[
            ("v", n(0.002)),
            ("p0", n(100000.0)),
            ("T0", n(300.0)),
            ("fuel_flow", fc(0.0)),
            ("fuel_in", txt("H2:1")),
            ("fuel", txt("H2")),
            ("chem", ch("None (frozen)")),
            ("comp", ch("Mass fractions")),
            ("x", txt("H2:0.0285224, O2:0.2263540, N2:0.7451236")),
        ],
    );
    b.add(
        "gas_duct",
        "Ring Mass",
        320.0,
        260.0,
        &[
            ("length", n(0.4)),
            ("area", n(0.001)),
            ("ncells", i(8)),
            ("p0", n(100000.0)),
            ("T0", n(300.0)),
            ("periodic", yes()),
            ("inj_area", n(0.0)),
            ("exit_area", n(0.0)),
            ("ignite", no()),
            ("fuel", txt("H2")),
            ("chem", ch("None (frozen)")),
            ("comp", ch("Mass fractions")),
            ("x", txt("H2:0.0285224, O2:0.2263540, N2:0.7451236")),
        ],
    );
    b.add(
        "gas_cylinder",
        "Cylinder Mass",
        560.0,
        260.0,
        &[
            ("bore", n(0.086)),
            ("stroke", n(0.086)),
            ("rod", n(0.145)),
            ("cr", n(10.0)),
            ("rpm", n(1500.0)),
            ("phase", n(180.0)),
            ("comb", ch("Motored (no combustion)")),
            ("ht", ch("Adiabatic")),
            ("p0", n(100000.0)),
            ("T0", n(300.0)),
            ("fuel", txt("H2")),
            ("iv_lift", n(0.0)),
            ("ev_lift", n(0.0)),
            ("comp", ch("Mass fractions")),
            ("x", txt("H2:0.0285224, O2:0.2263540, N2:0.7451236")),
        ],
    );
    b.add(
        "gas_combustor",
        "Chamber Burned",
        100.0,
        420.0,
        &[
            ("v", n(0.002)),
            ("p0", n(100000.0)),
            ("T0", n(300.0)),
            ("fuel_flow", fc(0.0)),
            ("fuel_in", txt("H2:1")),
            ("fuel", txt("H2")),
            ("chem", ch("None (frozen)")),
            ("comp", ch("Burned fuel–air mixture")),
            ("phi", n(1.0)),
        ],
    );
    b.add(
        "gas_duct",
        "Ring Burned",
        320.0,
        420.0,
        &[
            ("length", n(0.4)),
            ("area", n(0.001)),
            ("ncells", i(8)),
            ("p0", n(100000.0)),
            ("T0", n(300.0)),
            ("periodic", yes()),
            ("inj_area", n(0.0)),
            ("exit_area", n(0.0)),
            ("ignite", no()),
            ("fuel", txt("H2")),
            ("chem", ch("None (frozen)")),
            ("comp", ch("Burned fuel–air mixture")),
            ("phi", n(1.0)),
        ],
    );
    b.add(
        "gas_cylinder",
        "Cylinder Burned",
        560.0,
        420.0,
        &[
            ("bore", n(0.086)),
            ("stroke", n(0.086)),
            ("rod", n(0.145)),
            ("cr", n(10.0)),
            ("rpm", n(1500.0)),
            ("phase", n(180.0)),
            ("comb", ch("Motored (no combustion)")),
            ("ht", ch("Adiabatic")),
            ("p0", n(100000.0)),
            ("T0", n(300.0)),
            ("fuel", txt("H2")),
            ("iv_lift", n(0.0)),
            ("ev_lift", n(0.0)),
            ("comp", ch("Burned fuel–air mixture")),
            ("phi", n(1.0)),
        ],
    );
    b.add(
        "gas_combustor",
        "Chamber Products",
        100.0,
        580.0,
        &[
            ("v", n(0.002)),
            ("p0", n(100000.0)),
            ("T0", n(300.0)),
            ("fuel_flow", fc(0.0)),
            ("fuel_in", txt("H2:1")),
            ("fuel", txt("H2")),
            ("chem", ch("None (frozen)")),
            ("comp", ch("Mole fractions")),
            ("x", txt("H2O:2, N2:3.76")),
        ],
    );
    b.add(
        "gas_duct",
        "Ring Products",
        320.0,
        580.0,
        &[
            ("length", n(0.4)),
            ("area", n(0.001)),
            ("ncells", i(8)),
            ("p0", n(100000.0)),
            ("T0", n(300.0)),
            ("periodic", yes()),
            ("inj_area", n(0.0)),
            ("exit_area", n(0.0)),
            ("ignite", no()),
            ("fuel", txt("H2")),
            ("chem", ch("None (frozen)")),
            ("comp", ch("Mole fractions")),
            ("x", txt("H2O:2, N2:3.76")),
        ],
    );
    b.add(
        "gas_cylinder",
        "Cylinder Products",
        560.0,
        580.0,
        &[
            ("bore", n(0.086)),
            ("stroke", n(0.086)),
            ("rod", n(0.145)),
            ("cr", n(10.0)),
            ("rpm", n(1500.0)),
            ("phase", n(180.0)),
            ("comb", ch("Motored (no combustion)")),
            ("ht", ch("Adiabatic")),
            ("p0", n(100000.0)),
            ("T0", n(300.0)),
            ("fuel", txt("H2")),
            ("iv_lift", n(0.0)),
            ("ev_lift", n(0.0)),
            ("comp", ch("Mole fractions")),
            ("x", txt("H2O:2, N2:3.76")),
        ],
    );
    b.add(
        "gas_setup",
        "GasSetup",
        320.0,
        640.0,
        &[
            ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")),
            ("chem_tmin", n(800.0)),
            ("species_out", txt("H2, O2, H2O, N2")),
        ],
    );
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.04;
    s.dt = 2e-05;
    s.out_dt = 0.0001;
    s.gravity = [0.0; 3];
    b.p
}
