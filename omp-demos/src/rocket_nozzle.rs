#![allow(unused_imports)]
use super::*;
use omp_core::gas::nozzle::{bell_geom, BellSpec, CHEM_EQ, SRC_GEOM};
use omp_core::model::{Case, CaseParam, FnSpec, Project, StudyKind, Value};

/// Gaseous H2/O2 rocket (7 MPa, O/F 6) with an 80 % Rao bell nozzle of expansion ratio 40: start-up,
/// steady operation and the steady frozen / shifting-equilibrium / finite-rate analysis, at three back
/// pressures (cases).
pub fn build() -> Project {
    let mut b = B::new(
        "Rocket nozzle - H2-O2 bell, start-up, chemistry and shock position (cases)",
        "Gaseous hydrogen and oxygen (O/F = 6 by mass, 300 K) are fed into a 2 L combustion chamber (equilibrium chemistry, L* ≈ 1 m) at 5.82 kg/s, ramped up over 5 ms. The chamber discharges through a converging–diverging nozzle whose wall is drawn in the 2D geometry attribute of the Rocket Nozzle (profile 'wall': 20 mm cylinder, 30° cone, 1.5 r_t and 0.382 r_t throat arcs, parabolic Rao bell of 80 % length, θn = 33°, θe = 9°), throat radius 25 mm, expansion ratio 40, 150 cells, shifting-equilibrium chemistry. \
Start-up: the chamber fills in ≈ 1 ms; while the chamber pressure is below ≈ 2.4 MPa a normal shock stands in the bell (channel 'shock position') and is swallowed as p_c rises; then the exit flow is supersonic. Steady state: p_c = ṁ·c*/A_t ≈ 7.0 MPa. \
Check (ideal rocket, Sutton & Biblarz eqs. 3-25, 3-30, 3-32, with the frozen chamber γ = 1.198, R = 627 J/(kg·K), T_c ≈ 3595 K): c* = √(γRT_c)/(γ·√((2/(γ+1))^((γ+1)/(γ−1)))) ≈ 2316 m/s, ṁ = p_c·A_t/c*, exit Mach 4.23 from A_e/A_t = 40, C_F = 1.887 in vacuum and 1.308 at sea level, Isp = c*·C_F/g₀ ≈ 446 s (vacuum) and 309 s (sea level). \
The steady analysis at the end (Chemistry view curves, metrics) gives, from the same chamber state: shifting equilibrium c* ≈ 2360 m/s, Isp ≈ 466 s vacuum / 326 s sea level (thrust ≈ 26.6 / 18.6 kN); frozen 2315 m/s, 440 / 303 s; finite-rate kinetics in between, close to equilibrium (≈ 462 s vacuum: recombination freezes out downstream of the throat). \
Cases (Case Setup [pb]): sea level (over-expanded, p_e ≈ 16 kPa < 0.4 p_b: a real nozzle would separate, the log warns), 30 km altitude (1.2 kPa, under-expanded) and a 5 bar test cell, where a normal shock stands in the bell at A/A_t ≈ 24 (shifting equilibrium; 23 frozen, Rankine–Hugoniot), about 0.23 m downstream of the throat.",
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
            ("fuel_flow", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.005, y1: 5.824 })),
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
            ("chem", ch(CHEM_EQ)),
            ("ncells", i(150)),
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
        "Edit the wall in the Nozzle's geometry (profile 'wall', x along the axis, r the radius). Flow view: axial profiles of p, T, u, Mach number and species along the nozzle per frame. Chemistry view: steady profiles of the three chemistry models.",
    );
    b.p.cases.cases = ["Sea level (1 atm)", "Altitude 30 km (1.2 kPa)", "Test cell 5 bar: shock in the bell"].iter().map(|s| Case { name: s.to_string(), active: true }).collect();
    b.p.cases.params = vec![CaseParam { name: "pb".into(), unit: "Pa".into(), description: "back pressure (ambient)".into(), values: vec![101325.0, 1197.0, 5.0e5] }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.012;
    s.dt = 1e-5;
    s.out_dt = 2e-4;
    b.p
}
