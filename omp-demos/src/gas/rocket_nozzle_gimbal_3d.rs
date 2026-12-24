use crate::prelude::*;
use omp_core::gas::nozzle::{bell_geom, BellSpec, CHEM_FROZEN, DOMAIN_EXT, INIT_STEADY, MODEL_3D, SRC_GEOM};
use omp_core::materials::MaterialAppearance;

/// The H2/O2 bell of `rocket_nozzle` (7 MPa, O/F 6, area ratio 40, throat radius 25 mm) on the 3D finite-volume model
/// with an external region, in a 150 m/s cross flow at a 5 bar ambient, on an engine body gimballed at the throat and
/// held by two thrust-vector-control actuators (rotational spring-dampers). The cross flow makes the shock in the bell
/// and the plume asymmetric: a side force and moment act on the engine. Without it the problem is symmetric and the side
/// force stays at about 1e-6 of the thrust.
///
/// Reference values of the steady thrust (not reached in the 2 ms of the run): C_F is at most about 1.9 in vacuum for
/// this area ratio, so about 26 kN at 7 MPa; a bell that flowed full against 5 bar would give about -13 kN
/// (p_a A_exit = 39 kN).
pub fn build() -> Project {
    let mut b = B::new(
        "3D rocket nozzle: side load on a gimballed engine",
        "What side load does an over-expanded nozzle put on a gimbal when a cross flow makes its internal shock \
asymmetric? This is a numerical demonstration, not a flight or test condition: a small H2/O2 engine fires for 2 ms \
into air at 5 bar, with and without a 150 m/s cross flow, and the plots show side force, moment about the throat, \
actuator torque and engine rotation.\n\n\
Model: chamber 7 MPa, 3595 K, equilibrium products, 5.82 kg/s; throat radius 25 mm, 80 % Rao bell, area ratio 40. \
The 3D finite-volume nozzle (frozen chemistry, 64 × 10 × 16 cells and an external region, 14 360 cells, inviscid) \
starts from the steady quasi-1D flow. The engine (80 kg, inertia 0.83, 2.08, 2.08 kg·m², center of mass 0.19 m \
downstream of the gimbal) hangs on a universal joint at the throat, held by two rotational spring-dampers \
(10⁷ N·m/rad, 8·10³ N·m·s/rad); no gravity. The drawn engine does not enter the mechanics or the flow.\n\n\
Results (this grid; the jet is unsteady, so read them as ranges): with cross flow the side force reaches about \
2.5 kN near 1 ms and is about 0.5 kN at 2 ms, the side moment about the throat grows to about 2.6 kN·m, the pitch \
actuator carries about 2.7 kN·m and the engine turns by about 0.006°, less than half a period of its 227 Hz mode. \
Without cross flow the side force stays below 0.1 N. The thrust is a start-up transient: it passes through about \
48 kN (thrust coefficient 3.5, far above the vacuum limit of about 1.9) and is falling at 2 ms; the steady value is \
not reached. The column of extreme cells at the shock is an artifact of the conservative scheme, and there is no wall \
flow separation, the main source of side loads in real nozzles.",
    );
    let mut wall = omp_core::geom::convert::from_geom2d(&bell_geom(&BellSpec::default()).expect("bell geom"), "NozzleWall");
    wall.mesh_spec = None;

    // Authentic aerospace rocket-engine PBR materials (copper cooling manifold, Inconel bell, gold MLI)
    b.add_pbr_material(
        "cu_c11000",
        "chamber_copper",
        "Copper-Alloy Combustion Chamber",
        MaterialAppearance {
            color: [198, 126, 78, 255],
            metallic: 0.90,
            roughness: 0.24,
            ..Default::default()
        },
    );
    b.add_pbr_material(
        "inconel_718",
        "inconel_bell_nozzle",
        "Inconel 718 / Carbon-Phenolic Rao Bell",
        MaterialAppearance {
            color: [78, 72, 68, 255],
            metallic: 0.85,
            roughness: 0.32,
            emissive: [46, 16, 6],
            emissive_strength: 0.35,
            ..Default::default()
        },
    );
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
            ("fuel_flow", f(FnSpec::Const { v: 5.824 })),
            ("fuel_T", n(300.0)),
            ("chem", ch("Equilibrium (fast chemistry)")),
            ("ignite", n(0.0)),
            ("p0", n(7.0e6)),
            ("T0", n(3595.0)),
            ("comp", ch("Mole fractions")),
            ("x", Value::Text("H2O:0.6401, H2:0.2508, OH:0.0542, H:0.044, O:0.0055, O2:0.0054".into())),
        ],
    );
    let noz = b.add(
        "gas_rocket_nozzle",
        "Nozzle",
        420.0,
        180.0,
        &[
            ("geom_src", ch(SRC_GEOM)),
            ("model", ch(MODEL_3D)),
            ("chem", ch(CHEM_FROZEN)),
            ("n_ax", i(64)),
            ("n_rad", i(10)),
            ("n_theta", i(16)),
            ("init", ch(INIT_STEADY)),
            ("domain", ch(DOMAIN_EXT)),
            ("ext_len", n(8.0)),
            ("ext_rad", n(2.5)),
            ("ext_nx", i(24)),
            ("ext_nr", i(6)),
            ("v_amb", Value::Param("0; 0; vcross".into())),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("side", v3(0.0, 0.0, 1.0)),
            ("pos", v3(-0.186, 0.0, 0.0)),
            ("p0", n(101325.0)),
            ("T0", n(300.0)),
            ("steady", Value::Bool(false)),
        ],
    );
    let wall_id = b.add_geom(wall);
    b.bind_geom_ext(noz, wall_id, None, Some("wall"));
    b.p.comp_mut(noz).unwrap().material = Some("inconel_bell_nozzle".into());
    let amb = b.add("gas_ambient", "BackPressure", 720.0, 180.0, &[("p", n(5.0e5)), ("T", f(FnSpec::Const { v: 300.0 }))]);
    let eng = b.add(
        "body",
        "Engine",
        420.0,
        20.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(80.0)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(0.8333, 2.0833, 2.0833)),
            ("pos", v3(0.186, 0.0, 0.0)),
        ],
    );
    // chamber, bell, propellant pumps and gimbal frame around the throat (x = -0.186), from the CAD part
    b.p.comp_mut(eng).unwrap().material = Some("chamber_copper".into());
    import_step(&mut b, eng, "rocket_engine");
    let gnd = b.add("ground", "Ground", 120.0, 20.0, &[]);
    let gim = b.add("universal", "Gimbal", 270.0, 20.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(1.0, 0.0, 0.0))]);
    let tp = b.add("rsda", "TVCpitch", 270.0, -90.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 1.0, 0.0)), ("k", n(1.0e7)), ("c", n(8.0e3))]);
    let ty = b.add("rsda", "TVCyaw", 270.0, 110.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0)), ("k", n(1.0e7)), ("c", n(8.0e3))]);
    b.con(cmb, "out", noz, "in");
    b.con(noz, "out", amb, "node");
    b.con(noz, "mount", eng, "frame");
    for j in [gim, tp, ty] {
        b.con(j, "A", eng, "frame");
        b.con(j, "B", gnd, "frame");
    }
    b.note(
        520.0,
        330.0,
        "Cross flow [vcross] along the reference direction z (0 and 150 m/s). The cell fields of the flow (pressure, temperature, Mach number, species) are in the Nozzle result tab, the nozzle and the gimballed engine in the 3D Animation. Channels: Nozzle 'side force', 'side moment (throat)', 'thrust'; Gimbal 'reaction Fz'; TVCpitch 'angle' / 'torque'; Engine 'angular velocity y'.",
    );
    b.p.cases.cases = ["No cross flow (symmetry)", "Cross flow 150 m/s"].iter().map(|s| Case::new(s.to_string())).collect();
    b.p.cases.params = vec![CaseParam { name: "vcross".into(), unit: "m/s".into(), description: "cross-flow speed along the reference direction".into(), values: vec![0.0, 150.0] }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.002;
    s.dt = 1e-5;
    s.out_dt = 1e-4;
    b.p
}
