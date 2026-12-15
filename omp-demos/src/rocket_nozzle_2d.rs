#![allow(unused_imports)]
use super::*;
use omp_core::gas::nozzle::{bell_geom, BellSpec, CHEM_EQ, INIT_REST, MODEL_2D, SRC_GEOM};
use omp_core::model::{Case, CaseParam, FnSpec, Project, StudyKind, Value};

/// The H2/O2 bell of `rocket_nozzle` (7 MPa, O/F 6, 80 % Rao bell, ε 40, r_t 25 mm) on the 2D axisymmetric
/// finite-volume model with shifting-equilibrium chemistry: start-up from rest at sea level and at 30 km.
/// Checks: ideal-rocket C_F and Isp (Sutton & Biblarz), the divergence loss of the 2D flow against the quasi-1D
/// value (λ = (1 + cos θe)/2 = 0.9935), exit Mach number 4.04 (equilibrium), mass balance.
pub fn build() -> Project {
    let mut b = B::new(
        "Rocket nozzle 2D axisymmetric - H2-O2 bell start-up with shifting-equilibrium chemistry",
        "Same engine as the quasi-1D 'Rocket nozzle' example (gaseous H2/O2, O/F = 6, 300 K feed of 5.82 kg/s into a 2 L equilibrium chamber, 80 % Rao bell, throat radius 25 mm, expansion ratio 40, θn = 33°, θe = 9°), but the nozzle flow is the 2D axisymmetric finite-volume model: the compressible multi-species Euler equations on a body-fitted 100 × 24 grid of the meridional plane (HLLC, second-order reconstruction, SSP-RK2, cells clustered at the throat) with shifting-equilibrium chemistry in every cell (table of the equilibrium composition, built once per run). It starts from rest: chamber and nozzle hold N2 at 1 atm and 300 K, the propellant feed is ramped up over 0.5 ms and the run covers 4 ms (the starting shock leaves the bell, the flow settles; the 'Nozzle' result tab shows the cell fields of p, T, Mach number and the species H2O, OH, H, O, H2, O2 on the meridional plane per frame, and the nozzle also appears in the 3D Animation). The inviscid model has no boundary layer and no flow separation. Both cases run in parallel in about 80 s (up to 160 s on a loaded machine). \
Check against the ideal rocket (Sutton & Biblarz, eqs. 3-25, 3-30, 3-32; the steady quasi-1D analysis at the end of the run is the reference): frozen chamber γ = 1.198, R = 627 J/(kg·K), T_c ≈ 3595 K give c* = 2316 m/s, exit Mach 4.23 / 4.40 (ideal / quasi-1D) and C_F = 1.887 (vacuum), 1.308 (sea level), Isp = c*·C_F/g₀ = 446 s / 309 s. With shifting equilibrium the quasi-1D analysis gives c* = 2360 m/s, exit Mach 4.04, C_F = 1.930 (30 km) and 1.343 (sea level), Isp = 465 s and 324 s. \
Divergence loss: the 2D flow turns at the throat and leaves the bell at 9.2° with a non-uniform exit profile, so its thrust coefficient is 1–1.4 % below the quasi-1D one: measured C_F = 1.912 at 30 km (ratio to quasi-1D 0.9902, Isp 459.7 s, thrust 25.6 kN) and 1.324 at sea level (ratio 0.9860, Isp 318.3 s, thrust 17.7 kN); the exit wall angle alone gives λ = (1 + cos θe)/2 = 0.9935 (metric 'divergence factor') and the exit momentum efficiency of the flow is 0.9938. c* = 2358 m/s (quasi-1D 2360), mean exit Mach 4.04 (quasi-1D 4.04), chamber pressure 6.8 MPa at 4 ms still approaching 7.0 MPa. The thrust from the hardware faces ('thrust') and the exit-plane momentum agree within 0.3 % (25.57 / 25.50 kN), and the mass balance of the flow domain closes to round-off (metric 'mass balance error' 3e-14). The start-up from cold N2 puts some near-vacuum cells at the 20 K temperature floor (counted in the log), which does not affect the integral results. \
Chemistry ordering (2D, 30 km, steady start, 120 × 30 cells; switch the Nozzle's chemistry to compare): Isp frozen 436 s < finite-rate 462 s < shifting equilibrium 463 s (recombination of OH, H and O releases energy in the divergent section and freezes late at 7 MPa). Cases (Case Setup [pb]): sea level (1 atm: over-expanded, p_e ≈ 16 kPa < 0.4 p_b, a real nozzle would separate) and 30 km altitude (1.2 kPa, under-expanded). Higher back pressures (exit-plane mode, p_b above the normal-shock pressure p₂ ≈ 2.85 bar of the exit state): the back pressure pushes a shock into the bell. Measured on this model (4 ms, station-mean Mach crossing, A/A_t; quasi-1D steady shifting-equilibrium analysis in brackets): 3.9 bar 24.9 (30.2), 5 bar 17.8 (23.5), 7.7 bar 12.5 (15.0), 11.2 bar 8.8 (10.1); at 3.1 / 3.3 bar the shock sits at 29–30 / 28–33 (quasi-1D 34 / 33). The inviscid 2D shock lies at 0.75–1.0 × the quasi-1D position (the deviation grows with p_b) and is curved: the axis crossing (Mach-disk-like, A/A_t ≈ 19–20 at 3.9 bar) is ahead of the wall crossing (23–32), the flow behind it has a stagnant core and a supersonic wall jet, and at 4 ms it is still unsteady (the shock position and the exit pressure oscillate, about ±2 in A/A_t), so compare time averages over the last millisecond. With the Nozzle's 'Downstream of the exit' set to the external region the plume itself is computed: at 30 km the thrust coefficient ratio is 0.985 and the exit Mach number 4.44 (frozen chemistry), at about 200 s per case.",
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
        "Nozzle result tab: cell fields (pressure, temperature, Mach number, species) of the meridional plane per frame; the nozzle also appears in the 3D Animation. Chemistry view: the steady quasi-1D analysis of frozen, shifting-equilibrium and finite-rate flow. The channels 'thrust', 'thrust (exit momentum)', the metric 'thrust coefficient ratio (multi-D / quasi-1D)' and 'mass balance error' are the checks.",
    );
    b.p.cases.cases = ["Sea level (1 atm)", "Altitude 30 km (1.2 kPa)"].iter().map(|s| Case { name: s.to_string(), active: true }).collect();
    b.p.cases.params = vec![CaseParam { name: "pb".into(), unit: "Pa".into(), description: "back pressure (ambient)".into(), values: vec![101325.0, 1197.0] }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.004;
    s.dt = 1e-5;
    s.out_dt = 2e-4;
    b.p
}
