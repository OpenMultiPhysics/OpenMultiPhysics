use crate::prelude::*;

/// Self-heating, ignition and burnout of exothermic particles in a hot gas stream: Arrhenius kinetics in the
/// thermal network, convective cooling from the local flow of a 2D lattice Boltzmann simulation.
pub fn build() -> Project {
    let mut b = B::new(
        "Ignition of reactive particles in a hot gas stream - Arrhenius kinetics vs. convective cooling (2D CFD + chemistry + heat transfer)",
        "Two reactive particles (cylinders D = 4 mm, 10 mm long, 0.01 J/K each: hollow thin-walled pellets of an exothermic material) sit one behind the other in a stream of hot air at 500 K. Each carries a first-order exothermic reaction (8 J of heat, A = 1.2·10⁸ 1/s, E_a = 100 kJ/mol): its heat release grows exponentially with the particle temperature, while the stream removes heat by forced convection with the film coefficient of the local flow (Churchill–Bernstein, approach speed sampled by `omp-lbm` around each particle). This is Semenov's thermal explosion problem: when the slope of the heat release at the particle temperature exceeds the cooling conductance h·A, the particle runs away (ignites), burns out and cools down; a faster stream cools it enough to keep it smouldering slowly. The downstream particle sits in the wake of the first one: it sees a slower approach flow, smaller h and ignites earlier. Case parameter [u]: free-stream speed 0.3, 0.6 and 1.2 m/s (Re = 32–130). Expected (16 cells across a particle): at 0.3 m/s the particle in the wake (approach speed ≈ 0.1 m/s, h ≈ 17 W/(m²·K)) runs away at ≈ 12 s and burns out at ≈ 1210 K, while the upstream one (h ≈ 27 W/(m²·K)) only smoulders ≈ 30 K above the gas; at 0.6 and 1.2 m/s (h ≈ 36–38 and ≈ 51–53 W/(m²·K)) the stream keeps both within ≈ 15 K and ≈ 7 K of the gas. The domain carries a passive temperature field, so the heat each particle gives to the stream is advected downstream and the particle in the wake sees the warmed gas (a small effect here: the particle temperatures of the 0.3 m/s case change by less than 0.01 K against a run without the field). Plots: particle temperatures, conversion, reaction rate and heat release, film coefficient and approach speed of both particles; CFD view: the speed and vorticity of the wake (Kármán street at the faster cases).",
    );
    let dom = b.add(
        "cfd_domain",
        "Hot gas stream",
        360.0,
        300.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("depth", n(0.01)),
            ("cells", i(480)),
            ("fluid", ch("Custom")),
            ("rho", n(0.696)),
            ("nu", n(3.79e-5)),
            ("k", n(0.0404)),
            ("cp", n(1030.0)),
            ("beta", n(0.002)),
            ("u_inf", Value::Param("u".into())),
            ("T0", n(500.0)),
            ("passive_t", yes()),
            ("frame_px", i(200)),
        ],
    );
    b.set_geom(dom, rect_asset("Hot gas stream", [0.0, 0.0], [0.12, 0.048], 0.0));
    for (k, (name, x, y)) in [("Particle 1 (upstream)", -0.035, 0.0003), ("Particle 2 (in the wake)", -0.005, 0.0)].iter().enumerate() {
        let col = 120.0 + 420.0 * k as f32;
        let body = b.add("cfd_body", name, col, 120.0, &[("source", ch("Geometry asset")), ("heat", ch("Forced convection correlation (local flow speed)"))]);
        b.set_geom(body, circle_asset(name, [*x, *y], 0.002));
        let short = if k == 0 { "1" } else { "2" };
        let m = b.add("th_mass", &format!("Particle {short} heat capacity"), col, 300.0, &[("c", n(0.01)), ("T0", n(500.0))]);
        let rx = b.add("th_reaction", &format!("Particle {short} reaction"), col + 120.0, 420.0, &[("q_total", n(8.0)), ("a", n(1.2e8)), ("ea", n(100.0)), ("order", n(1.0))]);
        b.con(body, "domain", dom, "objects");
        b.con(body, "heat", m, "node");
        b.con(rx, "node", m, "node");
    }
    let probe = b.add("cfd_probe", "Wake probe", 360.0, 120.0, &[("pos", v3(-0.02, 0.0, 0.0))]);
    b.con(probe, "domain", dom, "objects");
    b.p.cases.cases = vec![
        omp_core::model::Case { name: "0.3 m/s".into(), active: true },
        omp_core::model::Case { name: "0.6 m/s".into(), active: true },
        omp_core::model::Case { name: "1.2 m/s".into(), active: true },
    ];
    b.p.cases.params = vec![CaseParam { name: "u".into(), unit: "m/s".into(), description: "free-stream speed".into(), values: vec![0.3, 0.6, 1.2] }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, -9.81, 0.0];
    s.t_end = 30.0;
    s.dt = 0.01;
    s.out_dt = 0.1;
    b.p
}
