use crate::prelude::*;
use omp_core::materials::{MaterialAppearance, find_builtin_material};

/// The hardware inside the lattice envelope and around the fan, drawn only: the component under its base plate,
/// fourteen 1 mm fins along the flow (2 × 40 mm × 42 mm each, 0.047 m² together), the square fan frame with its motor
/// struts and the pedestals on the duct floor.
fn hardware_asset() -> GeometryAsset {
    let plate = |c: [f64; 3], size: [f64; 3]| GeomOp::Box { center: pv3(c), size: pv3(size), rot_deg: pv3([0.0; 3]) };
    let cyl = |a: [f64; 3], b: [f64; 3], r: f64| GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(r) };
    let add = BoolOpOrMod::Union;
    let mut shapes: Vec<(String, BoolOpOrMod, GeomOp)> = vec![
        ("Fan frame".into(), add, plate([-0.060, 0.0, 0.0], [0.014, 0.072, 0.072])),
        ("Fan bore".into(), BoolOpOrMod::Subtract, cyl([-0.069, 0.0, 0.0], [-0.051, 0.0, 0.0], 0.0315)),
        ("Motor hub".into(), add, cyl([-0.054, 0.0, 0.0], [-0.046, 0.0, 0.0], 0.011)),
        ("Strut upright".into(), add, plate([-0.052, 0.0, 0.0], [0.004, 0.068, 0.004])),
        ("Strut level".into(), add, plate([-0.052, 0.0, 0.0], [0.004, 0.004, 0.068])),
        ("Fan pedestal".into(), add, plate([-0.060, -0.043, 0.0], [0.010, 0.014, 0.024])),
        ("Component".into(), add, plate([0.030, -0.0235, 0.0], [0.020, 0.003, 0.020])),
        ("Base plate".into(), add, plate([0.030, -0.0195, 0.0], [0.040, 0.005, 0.050])),
        ("Sink pedestal".into(), add, plate([0.030, -0.0375, 0.0], [0.010, 0.025, 0.010])),
    ];
    for k in 0..14 {
        let z = -0.0245 + 0.049 * k as f64 / 13.0;
        shapes.push((format!("Fin {}", k + 1), add, plate([0.030, 0.0037, z], [0.040, 0.0426, 0.001])));
    }
    cad_csg("FanAndFinnedSink", shapes.iter().map(|(name, op, shape)| (name.as_str(), *op, shape.clone())).collect())
}

/// Fan-cooled heat sink in a duct: an actuator-disk fan (blade element theory) drives the 3D lattice
/// Boltzmann flow, the heat sink is cooled with the film coefficient of the flow it receives.
pub fn build() -> Project {
    let mut b = B::new(
        "Fan-cooled heat sink in a duct - fan speed vs. component temperature (3D CFD + heat transfer)",
        "How much cooling does a faster fan buy? A 60 mm seven-blade axial fan (actuator disk: blade element theory \
         with the inflow of the lattice) blows along a 200 × 100 × 100 mm duct (no-slip walls, periodic ends) onto a \
         finned aluminium heat sink that carries a 20 W component. The lattice sees the sink as a solid \
         40 × 50 × 50 mm block (shown transparent); the fins (0.05 m² of surface), the component, the fan frame and \
         the pedestals are drawn only. `omp-lbm` (D3Q19 with LES) computes the fan jet, its swirl and the flow around \
         the block; the sink is cooled with the flat-plate film coefficient of its approach flow (sampled next to it), \
         so the cooling follows the fan speed. Case parameter [rpm]: 2000 and 4000 rpm. Simplifications (the model \
         check notes the first): the domain has no temperature field, the heat of the sink leaves with the air at the \
         fixed air temperature T0 = 298.15 K, because a closed (periodic) duct without a heat rejection would heat up \
         without bound, so the sink temperatures are rises over a fixed ambient; and the heat capacity of 6 J/K is \
         about 15 times below that of the aluminium block of this sink, so that the temperature settles within the \
         15 s run (the real one would need minutes; the steady temperatures do not depend on it). The duct is a closed \
         loop (like a recirculating wind tunnel): far-field ends at rest would hold the throughflow at zero and the fan \
         would only churn the air. Expected: a mean throughflow of ≈ 1.25 m/s (2000 rpm) and ≈ 2.4 m/s (4000 rpm) over the duct section in front of the sink (a jet of ≈ 2.6 and 5.3 m/s at the probe), ≈ 0.007 N and ≈ 0.028 N of thrust (shaft power ≈ 0.023 W and ≈ 0.18 W: thrust and power grow with the square and the cube of the speed); approach speeds (sampled next to the sink, where the jet arrives faster than the duct mean) of ≈ 1.6 and ≈ 3.15 m/s give film coefficients of ≈ 24.7 and ≈ 34.7 W/(m²·K), the laminar flat-plate law over 40 mm at these speeds (with the duct-mean speeds of 1.25 and 2.4 m/s it would give 21.9 and 30.3 W/(m²·K): the correlation is evaluated with the local approach flow, not the duct mean), and the heat sink is ≈ 15.5 K and ≈ 11.3 K above the air at the end of the 15 s run (steady state 20 W/(h·A) = 16.2 and 11.5 K, time constant m·c/(h·A) ≈ 5 s and 3.5 s). So doubling the speed costs eight times the shaft power for 4.2 K less. \
         CFD view: speed in the x–y mid-plane (the fan jet, the deflection around the heat sink), streamlines; plots: \
         heat-sink temperature, film coefficient, approach speed, fan thrust, torque and power.",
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
    // glass-like envelope so that the fins drawn inside it can be seen
    if let Some(mut m) = find_builtin_material("nbk7") {
        m.id = "heat_sink_envelope".into();
        m.name = "Transparent heat-sink envelope".into();
        m.color = [200, 208, 214, 255];
        m.appearance = Some(MaterialAppearance {
            color: [200, 208, 214, 255],
            roughness: 0.1,
            opacity: 0.18,
            transmission: 0.9,
            ior: 1.05,
            ..Default::default()
        });
        b.p.materials.push(m);
        b.p.comp_mut(sink).unwrap().material = Some("heat_sink_envelope".into());
    }
    let hardware = b.add("body", "Fan and fins", 760.0, 120.0, &[("fixed", yes())]);
    b.set_geom(hardware, hardware_asset());
    let m = b.add("th_mass", "Heat sink capacity", 600.0, 300.0, &[("c", n(6.0)), ("T0", n(298.15))]);
    let q = b.add("th_heat_source", "Component (20 W)", 760.0, 420.0, &[("P", f(FnSpec::Const { v: 20.0 }))]);
    let probe = b.add("cfd_probe", "Jet probe", 420.0, 120.0, &[("pos", v3(-0.02, 0.02, 0.0))]);
    for c in [fan, sink, probe] {
        b.con(c, "domain", dom, "objects");
    }
    b.con(sink, "heat", m, "node");
    b.con(q, "node", m, "node");
    b.p.cases.cases = vec![omp_core::model::Case::new("2000 rpm"), omp_core::model::Case::new("4000 rpm")];
    b.p.cases.params = vec![CaseParam { name: "rpm".into(), unit: "rpm".into(), description: "fan speed".into(), values: vec![2000.0, 4000.0] }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, -9.81, 0.0];
    s.t_end = 15.0;
    s.dt = 0.005;
    s.out_dt = 0.05;
    b.p
}
