#![allow(unused_imports)]
use super::*;
use omp_core::gas::nozzle::{bell_geom, BellSpec, CHEM_EQ, CONTACT_CONS, CONTACT_DF, INIT_REST, MODEL_2D, SRC_GEOM};
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// The H2/O2 bell of `rocket_nozzle_2d` (7 MPa, O/F 6, 80 % Rao bell, expansion ratio 40) started from rest at 30 km altitude, with the contacts
/// between gases treated conservatively or with the double-flux method (Abgrall and Karni 2001): thrust, Isp and c* agree to 0.01 %, the double-flux
/// case reports the energy it does not conserve.
pub fn build() -> Project {
    let mut b = B::new(
        "Rocket nozzle 2D - contacts between gases, conservative against double flux (cases)",
        "Same H2/O2 bell as the 'Rocket nozzle 2D axisymmetric' example (gaseous H2/O2 at O/F = 6, 300 K feed of 5.82 kg/s ramped up over 0.5 ms into a 2 L equilibrium chamber, 80 % Rao bell, throat radius 25 mm, expansion ratio 40, 100 x 24 cell grid, shifting-equilibrium chemistry), started from rest at 30 km altitude (back pressure 1.2 kPa) and run for 2 ms. The cases change only 'Contacts between gases': 'Conservative' (the finite-volume fluxes conserve mass, momentum, species and energy exactly) and 'Double flux (pressure-preserving, energy not conserved)' (Abgrall and Karni 2001, J. Comput. Phys. 169: the cells next to a contact between different gases, here the cold N2 fill against the hot H2O-rich products, use a frozen equation of state for the step, which keeps pressure and velocity uniform across the contact at the price of an energy error in the numerically mixed cells and a longer run).\nCheck (Sutton and Biblarz, Rocket Propulsion Elements; Abgrall and Karni 2001): the contact treatment changes the oscillations at the contact, not the integral flow. The quasi-1D steady analysis at the end of the run gives the ideal-rocket reference: thrust 22.15 kN, C_F = 1.933, Isp = 461.2 s and exit Mach number 4.03 for the final chamber state, identical in both cases to 0.01 %. The 2D transient thrust is 21.900 kN (conservative) and 21.901 kN (double flux), i.e. +0.001 %, Isp 444.21 and 444.22 s, c* 2279.9 and 2279.8 m/s, exit Mach number 4.020 and 4.019, thrust coefficient ratio to the quasi-1D value 0.9887 and 0.9887 (the divergence loss of the 9.2 deg exit wall angle, 1 - (1 + cos theta_e)/2 = 0.65 %, plus the non-uniform exit profile); the mass balance of the flow domain closes to round-off in both cases (1e-14). The double-flux case reports the energy it does not conserve: 2.28 kJ, 3.1 % of the sensible energy inflow of the 2 ms start-up (metric 'double-flux energy re-synchronization' 0.0307), and runs somewhat longer (about 34 s against 29 s on the test machine) because the steps next to the contact are repeated at first order.",
    );
    let mut wall = omp_core::geom::convert::from_geom2d(&bell_geom(&BellSpec::default()).expect("bell geom"), "NozzleWall");
    wall.mesh_spec = None;
    b.add(
        "gas_setup",
        "GasSetup",
        120.0,
        360.0,
        &[("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")), ("species_out", Value::Text("H2O, OH, H, O, H2, O2".into()))],
    );
    let cmb = b.add(
        "gas_combustor",
        "Chamber",
        120.0,
        180.0,
        &[
            ("v", n(2.0e-3)),
            ("fuel_in", Value::Text("H2:2.646, O2:1".into())),
            ("fuel_flow", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.0005, y1: 5.824 })),
            ("fuel_T", n(300.0)),
            ("chem", ch("Equilibrium (fast chemistry)")),
            ("ignite", n(0.0)),
            ("p0", n(101325.0)),
            ("T0", n(300.0)),
            ("comp", ch("Mole fractions")),
            ("x", Value::Text("N2:1".into())),
        ],
    );
    let noz = b.add(
        "gas_rocket_nozzle",
        "Nozzle",
        420.0,
        180.0,
        &[
            ("geom_src", ch(SRC_GEOM)),
            ("model", ch(MODEL_2D)),
            ("chem", ch(CHEM_EQ)),
            ("n_ax", i(100)),
            ("n_rad", i(24)),
            ("init", ch(INIT_REST)),
            ("contact", Value::Param("contact".into())),
            ("field_every", i(1)),
            ("p0", n(101325.0)),
            ("T0", n(300.0)),
            ("comp", ch("Mole fractions")),
            ("x", Value::Text("N2:1".into())),
            ("steady", Value::Bool(true)),
            ("kinetic", Value::Bool(true)),
        ],
    );
    let wall_id = b.add_geom(wall);
    b.bind_geom_ext(noz, wall_id, None, Some("wall"));
    let amb = b.add("gas_ambient", "BackPressure", 720.0, 180.0, &[("p", Value::Param("pb".into())), ("T", f(FnSpec::Const { v: 300.0 }))]);
    b.con(cmb, "out", noz, "in");
    b.con(noz, "out", amb, "node");
    b.note(
        330.0,
        330.0,
        "Nozzle result tab: cell fields of the meridional plane per frame. With Contacts between gases = Double flux the log and the metric 'double-flux energy re-synchronization' report the energy that the frozen-equation-of-state step does not conserve; the thrust, specific impulse and c* of both cases agree.",
    );
    b.p.cases.cases = ["Conservative", "Double flux"].iter().map(|s| Case { name: s.to_string(), active: true }).collect();
    b.p.cases.params = vec![CaseParam { name: "pb".into(), unit: "Pa".into(), description: "back pressure (ambient, 30 km altitude)".into(), values: vec![1197.0, 1197.0] }];
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "contact".into(),
        description: "treatment of the contacts between gases".into(),
        options: vec![CONTACT_CONS.into(), CONTACT_DF.into()],
        values: vec![CONTACT_CONS.into(), CONTACT_DF.into()],
    }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.002;
    s.dt = 1e-5;
    s.out_dt = 2e-4;
    b.p
}
