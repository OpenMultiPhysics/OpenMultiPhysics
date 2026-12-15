#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// A tank filled through a pipe and an orifice from a reservoir, with the initial gas of reservoir, pipe and tank given as mole fractions, mass fractions or burned fuel-air products.
pub fn build() -> Project {
    let mut b = B::new(
        "Initial gas composition of a filling line - mole fractions, mass fractions and burned products (reservoir, pipe, tank)",
        "Four supply lines, each an Ambient / Open End reservoir (1.5 bar, 300 K) feeding a 2 L tank (1 bar, 300 K at the start) through a 0.5 m, 40 mm Pipe and a 12 mm orifice, with every gas element of a line carrying the same initial composition, given in a different way. Stoichiometric methane-air (CH4 + 2 O2 + 7.52 N2, GRI-Mech 3.0): 'Mole fractions' (CH4:1, O2:2, N2:7.52) in the first line and 'Mass fractions' (CH4:0.0551867, O2:0.2201412, N2:0.7246721, the same mixture) in the second; its complete-combustion products CO2 + 2 H2O + 7.52 N2: 'Burned fuel–air mixture' (CH4, φ = 1) in the third line and 'Mole fractions' (CO2:1, H2O:2, N2:7.52) in the fourth. The orifice damps the acoustic ringing of the pipe against the tank, so the tank fills monotonically to 1.5 bar in about 50 ms (0.3 s are simulated). Analytic checks. (1) Identical states give identical results: the mole-fraction and mass-fraction lines agree in the tank temperature (340.248 K), pressure and mass (2.9304 g); the burned line equals its mole-fraction products line (338.928 K, 2.9418 g). (2) Composition: the tanks show X_CH4 = 1/10.52 = 0.09506 and X_O2 = 2/10.52 = 0.1901 (reactants), X_CO2 = 0.09506 and X_H2O = 0.1901 (products) and X_N2 = 7.52/10.52 = 0.7148 throughout, the mixing of the supply with the tank content leaves them unchanged as the compositions are the same. (3) Ideal gas law: reactants and products have the same mass per mole of methane and the same 10.52 mol, so the same molar mass W = (16.043 + 2 × 31.998 + 7.52 × 28.014)/10.52 = 27.633 kg/kmol, and the tank mass at 1 bar and 300 K is m = pVW/(R_u T) = 1e5 × 0.002 × 27.633/(8314.46 × 300) = 2.2157 g (simulated 2.2157 g in all four tanks); at the end, 1.5e5 × 0.002 × 27.633/(8314.46 × 340.248) = 2.9304 g for the reactants (simulated 2.9304 g) and 2.9418 g at 338.928 K for the products (simulated 2.9418 g). (4) The products have the higher heat capacity (cp = 1111 against 1077 J/(kg·K) at 300 K) and so the lower heat capacity ratio (γ = 1.371 against 1.388, from the Mixture Properties calculator), and the compression heating of the tank gas is correspondingly smaller: 40.2 K for the reactants and 38.9 K for the products.",
    );
    let supply_mole = b.add(
        "gas_ambient",
        "Supply Mole",
        100.0,
        100.0,
        &[
            ("p", fc(150000.0)),
            ("T", fc(300.0)),
            ("comp", ch("Mole fractions")),
            ("x", txt("CH4:1, O2:2, N2:7.52")),
        ],
    );
    let line_mole = b.add(
        "gas_pipe",
        "Line Mole",
        300.0,
        100.0,
        &[
            ("length", n(0.5)),
            ("d_a", n(0.04)),
            ("d_b", n(0.04)),
            ("dx", n(0.05)),
            ("p0", n(100000.0)),
            ("T0", n(300.0)),
            ("comp", ch("Mole fractions")),
            ("x", txt("CH4:1, O2:2, N2:7.52")),
        ],
    );
    let tank_mole = b.add(
        "gas_volume",
        "Tank Mole",
        600.0,
        100.0,
        &[
            ("v", n(0.002)),
            ("p0", n(100000.0)),
            ("T0", n(300.0)),
            ("comp", ch("Mole fractions")),
            ("x", txt("CH4:1, O2:2, N2:7.52")),
        ],
    );
    let throttle_mole = b.add(
        "gas_orifice",
        "Throttle Mole",
        440.0,
        100.0,
        &[("d", n(0.012)), ("cd", n(0.8))],
    );
    let supply_mass = b.add(
        "gas_ambient",
        "Supply Mass",
        100.0,
        260.0,
        &[
            ("p", fc(150000.0)),
            ("T", fc(300.0)),
            ("comp", ch("Mass fractions")),
            ("x", txt("CH4:0.0551867, O2:0.2201412, N2:0.7246721")),
        ],
    );
    let line_mass = b.add(
        "gas_pipe",
        "Line Mass",
        300.0,
        260.0,
        &[
            ("length", n(0.5)),
            ("d_a", n(0.04)),
            ("d_b", n(0.04)),
            ("dx", n(0.05)),
            ("p0", n(100000.0)),
            ("T0", n(300.0)),
            ("comp", ch("Mass fractions")),
            ("x", txt("CH4:0.0551867, O2:0.2201412, N2:0.7246721")),
        ],
    );
    let tank_mass = b.add(
        "gas_volume",
        "Tank Mass",
        600.0,
        260.0,
        &[
            ("v", n(0.002)),
            ("p0", n(100000.0)),
            ("T0", n(300.0)),
            ("comp", ch("Mass fractions")),
            ("x", txt("CH4:0.0551867, O2:0.2201412, N2:0.7246721")),
        ],
    );
    let throttle_mass = b.add(
        "gas_orifice",
        "Throttle Mass",
        440.0,
        260.0,
        &[("d", n(0.012)), ("cd", n(0.8))],
    );
    let supply_burned = b.add(
        "gas_ambient",
        "Supply Burned",
        100.0,
        420.0,
        &[
            ("p", fc(150000.0)),
            ("T", fc(300.0)),
            ("comp", ch("Burned fuel–air mixture")),
            ("fuel", txt("CH4")),
            ("phi", n(1.0)),
        ],
    );
    let line_burned = b.add(
        "gas_pipe",
        "Line Burned",
        300.0,
        420.0,
        &[
            ("length", n(0.5)),
            ("d_a", n(0.04)),
            ("d_b", n(0.04)),
            ("dx", n(0.05)),
            ("p0", n(100000.0)),
            ("T0", n(300.0)),
            ("comp", ch("Burned fuel–air mixture")),
            ("fuel", txt("CH4")),
            ("phi", n(1.0)),
        ],
    );
    let tank_burned = b.add(
        "gas_volume",
        "Tank Burned",
        600.0,
        420.0,
        &[
            ("v", n(0.002)),
            ("p0", n(100000.0)),
            ("T0", n(300.0)),
            ("comp", ch("Burned fuel–air mixture")),
            ("fuel", txt("CH4")),
            ("phi", n(1.0)),
        ],
    );
    let throttle_burned = b.add(
        "gas_orifice",
        "Throttle Burned",
        440.0,
        420.0,
        &[("d", n(0.012)), ("cd", n(0.8))],
    );
    let supply_products = b.add(
        "gas_ambient",
        "Supply Products",
        100.0,
        580.0,
        &[
            ("p", fc(150000.0)),
            ("T", fc(300.0)),
            ("comp", ch("Mole fractions")),
            ("x", txt("CO2:1, H2O:2, N2:7.52")),
        ],
    );
    let line_products = b.add(
        "gas_pipe",
        "Line Products",
        300.0,
        580.0,
        &[
            ("length", n(0.5)),
            ("d_a", n(0.04)),
            ("d_b", n(0.04)),
            ("dx", n(0.05)),
            ("p0", n(100000.0)),
            ("T0", n(300.0)),
            ("comp", ch("Mole fractions")),
            ("x", txt("CO2:1, H2O:2, N2:7.52")),
        ],
    );
    let tank_products = b.add(
        "gas_volume",
        "Tank Products",
        600.0,
        580.0,
        &[
            ("v", n(0.002)),
            ("p0", n(100000.0)),
            ("T0", n(300.0)),
            ("comp", ch("Mole fractions")),
            ("x", txt("CO2:1, H2O:2, N2:7.52")),
        ],
    );
    let throttle_products = b.add(
        "gas_orifice",
        "Throttle Products",
        440.0,
        580.0,
        &[("d", n(0.012)), ("cd", n(0.8))],
    );
    b.add(
        "gas_setup",
        "GasSetup",
        320.0,
        640.0,
        &[
            (
                "mech",
                ch("gri30.yaml (natural gas, propane, hydrogen: 53 species)"),
            ),
            ("species_out", txt("CH4, O2, CO2, H2O, N2")),
        ],
    );
    b.con(supply_mole, "node", line_mole, "a");
    b.con(line_mole, "b", throttle_mole, "a");
    b.con(throttle_mole, "b", tank_mole, "a");
    b.con(supply_mass, "node", line_mass, "a");
    b.con(line_mass, "b", throttle_mass, "a");
    b.con(throttle_mass, "b", tank_mass, "a");
    b.con(supply_burned, "node", line_burned, "a");
    b.con(line_burned, "b", throttle_burned, "a");
    b.con(throttle_burned, "b", tank_burned, "a");
    b.con(supply_products, "node", line_products, "a");
    b.con(line_products, "b", throttle_products, "a");
    b.con(throttle_products, "b", tank_products, "a");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.3;
    s.dt = 0.0002;
    s.out_dt = 0.005;
    s.gravity = [0.0; 3];
    b.p
}
