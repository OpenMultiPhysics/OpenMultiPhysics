use crate::prelude::*;

/// Fan-cooled heat sink in a duct: an actuator-disk fan (blade element theory) drives the 3D lattice
/// Boltzmann flow, the heat sink is cooled with the film coefficient of the flow it receives.
pub fn build() -> Project {
    let mut b = B::new(
        "Fan-cooled heat sink in a duct - fan speed vs. component temperature (3D CFD + heat transfer)",
        "A 60 mm seven-blade axial fan (actuator disk: blade element theory with the inflow of the lattice) blows along a 200 × 100 × 100 mm duct (no-slip walls, periodic ends) onto a 40 × 50 × 50 mm finned aluminium heat sink (6 J/K, 0.05 m² of fin surface) that carries a 20 W component. `omp-lbm` (D3Q19 with LES) computes the fan jet, its swirl and the flow around the heat sink; the heat sink is cooled with the flat-plate film coefficient of its approach flow (sampled next to it), i.e. the cooling follows the fan speed and the flow the jet brings to the fins. Case parameter [rpm]: 2000 and 4000 rpm. Simplification (the model check notes it): the domain has no temperature field, the heat of the sink leaves with the air at the fixed air temperature T0 = 298.15 K and the air never warms up; this is deliberate, because in a closed (periodic) duct without a heat rejection an advected temperature field would heat up without bound, so the sink temperatures below are rises over a fixed ambient air. The duct is a closed loop (periodic along its axis, like a recirculating wind tunnel): far-field ends at rest would hold the throughflow at zero and the fan would only churn the air. Expected: a mean throughflow of ≈ 1.25 m/s (2000 rpm) and ≈ 2.4 m/s (4000 rpm) over the duct section in front of the sink (a jet of ≈ 2.6 and 5.3 m/s at the probe), ≈ 0.007 N and ≈ 0.028 N of thrust (shaft power ≈ 0.023 W and ≈ 0.18 W: thrust and power grow with the square and the cube of the speed); approach speeds (sampled next to the sink, where the jet arrives faster than the duct mean) of ≈ 1.6 and ≈ 3.15 m/s give film coefficients of ≈ 24.7 and ≈ 34.7 W/(m²·K), the laminar flat-plate law over 40 mm at these speeds (with the duct-mean speeds of 1.25 and 2.4 m/s it would give 21.9 and 30.3 W/(m²·K): the correlation is evaluated with the local approach flow, not the duct mean), and the heat sink is ≈ 15.5 K and ≈ 11.3 K above the air at the end of the 15 s run (steady state 20 W/(h·A) = 16.2 and 11.5 K, time constant m·c/(h·A) ≈ 5 s and 3.5 s). CFD view: speed in the x–y mid-plane (the fan jet, the deflection around the heat sink), streamlines; plots: heat-sink temperature, film coefficient, approach speed, fan thrust, torque and power.",
    );
    let dom = b.add(
        "cfd_domain",
        "Duct",
        420.0,
        300.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("cells", i(100)),
            ("u_inf", f(FnSpec::Const { v: 0.0 })),
            // reference speed of the lattice: the slipstream of this high-solidity fan reaches ≈ 9 m/s at the disk, three
            // times the automatic actuator-disk estimate (0.6·n·D at 4500 rpm = 2.7 m/s), which put the 4000 rpm case
            // above the lattice velocity limit of 0.3
            ("u_ref", n(3.6)),
            // the duct is a closed loop (periodic along its axis): far-field faces at rest would block the throughflow
            // (the fan only churned the air in front of the sink)
            ("bc_x", ch("Periodic")),
            ("bc_y", ch("No-slip walls")),
            ("bc_z", ch("No-slip walls")),
            ("T0", n(298.15)),
            ("frame_px", i(200)),
        ],
    );
    b.set_geom(dom, box_asset("Duct", [0.0; 3], [0.2, 0.1, 0.1], [0.0; 3]));
    let fan = b.add(
        "cfd_rotor",
        "Fan",
        160.0,
        120.0,
        &[
            ("blades", i(7)),
            ("diameter", n(0.06)),
            ("pitch", n(0.12)),
            ("hub", n(0.024)),
            ("chord_root", n(0.014)),
            ("chord_tip", n(0.016)),
            ("tc", n(0.08)),
            ("pos", v3(-0.06, 0.0, 0.0)),
            // the thrust points upstream: the fan blows the air towards +x
            ("axis", v3(-1.0, 0.0, 0.0)),
            ("rpm", Value::Param("rpm".into())),
            ("rpm_max", n(4500.0)),
            ("mic_dist", n(0.5)),
        ],
    );
    let sink = b.add(
        "cfd_body",
        "Heat sink",
        600.0,
        120.0,
        &[("source", ch("Geometry asset")), ("heat", ch("Forced convection correlation (local flow speed)")), ("l_char", n(0.04)), ("area", n(0.05))],
    );
    b.set_geom(sink, box_asset("Heat sink", [0.03, 0.0, 0.0], [0.04, 0.05, 0.05], [0.0; 3]));
    let m = b.add("th_mass", "Heat sink capacity", 600.0, 300.0, &[("c", n(6.0)), ("T0", n(298.15))]);
    let q = b.add("th_heat_source", "Component (20 W)", 760.0, 420.0, &[("P", f(FnSpec::Const { v: 20.0 }))]);
    let probe = b.add("cfd_probe", "Jet probe", 420.0, 120.0, &[("pos", v3(-0.02, 0.02, 0.0))]);
    for c in [fan, sink, probe] {
        b.con(c, "domain", dom, "objects");
    }
    b.con(sink, "heat", m, "node");
    b.con(q, "node", m, "node");
    b.p.cases.cases = vec![omp_core::model::Case { name: "2000 rpm".into(), active: true }, omp_core::model::Case { name: "4000 rpm".into(), active: true }];
    b.p.cases.params = vec![CaseParam { name: "rpm".into(), unit: "rpm".into(), description: "fan speed".into(), values: vec![2000.0, 4000.0] }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, -9.81, 0.0];
    s.t_end = 15.0;
    s.dt = 0.005;
    s.out_dt = 0.05;
    b.p
}
