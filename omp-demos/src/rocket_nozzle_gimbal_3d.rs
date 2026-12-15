#![allow(unused_imports)]
use super::*;
use omp_core::gas::nozzle::{bell_geom, BellSpec, CHEM_FROZEN, DOMAIN_EXT, INIT_STEADY, MODEL_3D, SRC_GEOM};
use omp_core::geom::{BoolOpOrMod, ExtrudeTarget, GeomDim, GeomFeature, GeomOp, GeometryAsset, RegionTag};
use omp_core::materials::{MaterialAppearance, MaterialDef, find_builtin_material};
use omp_core::model::{Case, CaseParam, FnSpec, Project, StudyKind, Value};

fn custom_mat(base: &str, id: &str, name: &str, app: MaterialAppearance) -> MaterialDef {
    let mut m = find_builtin_material(base).unwrap_or_else(|| find_builtin_material("inconel_718").unwrap());
    m.id = id.into();
    m.name = name.into();
    m.color = app.color;
    m.appearance = Some(app);
    m
}

fn compound_asset(name: &str, mat_id: &str, color: [u8; 3], ops: Vec<(&str, BoolOpOrMod, GeomOp)>) -> GeometryAsset {
    let mut asset = GeometryAsset {
        name: name.into(),
        dim: GeomDim::D3,
        regions: vec![RegionTag { name: mat_id.into(), color: Some(color), note: String::new() }],
        ..Default::default()
    };
    for (fname, op, shape) in ops {
        let id = asset.alloc_feature_id();
        asset.features.push(GeomFeature {
            id,
            name: fname.into(),
            enabled: true,
            op,
            region: None,
            shape,
        });
    }
    asset
}

/// The H2/O2 bell of `rocket_nozzle` (7 MPa, O/F 6, ε 40, r_t 25 mm) on the 3D finite-volume model with an
/// external region, in a 150 m/s cross flow at a 5 bar ambient, on an engine body gimballed at the throat and
/// held by two thrust-vector-control actuators (rotational spring-dampers). The cross flow makes the shock in
/// the bell and the plume asymmetric: a side force and moment act on the engine. Without the cross flow the
/// problem is symmetric and the side force is round-off (≲ 1e-10 N).
pub fn build() -> Project {
    let mut b = B::new(
        "Gimballed rocket nozzle in 3D - side load from a cross flow",
        "A gimballed H2/O2 engine (80 kg, drawn as a 0.1 m diameter, 0.225 m long chamber cylinder upstream of the throat, with the inertia of a 0.5 × 0.25 × 0.25 m box: 0.83, 2.08, 2.08 kg·m²; the 25 mm throat radius, 80 % Rao bell and expansion ratio 40 of the 'Rocket nozzle' example) fires at its operating point: chamber 7 MPa, 3595 K, equilibrium products (mole fractions H2O 0.640, H2 0.251, OH 0.054, H 0.044, O 0.006, O2 0.005), constant feed 5.82 kg/s. The Nozzle uses the 3D finite-volume model (frozen chemistry, 64 × 10 cells along and across the bell, 16 around the axis, plus an external region of 24 slabs × 6 rings: 14 360 cells) and starts from the steady quasi-1D flow of that state; it runs 2 ms against a 5 bar, 300 K air ambient. A back pressure that high pushes a shock into the bell (the flow is over-expanded; a real nozzle would separate): behind the shock the flow is subsonic and feels the plume and the base pressure outside, and the exhaust jet collapses and becomes unsteady within the run. In the second case a cross flow of 150 m/s (≈ M 0.43) blows along the reference direction z: it makes the shock, the backflow along the wall and the base pressure asymmetric, so the engine feels a side force and a pitching moment (about y). \
Chrono side: the Nozzle's 'mount' is wired to the Engine body, which hangs on a universal joint (the gimbal) at the throat, the point the flow forces act about. Two rotational spring-dampers (10⁷ N·m/rad, 8·10³ N·m·s/rad; TVCpitch about y, TVCyaw about z) are the thrust-vector-control actuators that hold the gimbal angles at zero; gravity is off. Measured at 2 ms: with the cross flow the side force (Nozzle 'side force') peaks at 2.18 kN and is 1.25 kN at the end, the side moment about the throat ('side moment (throat)') is 2.90 kN·m, the pitch actuator carries it with a torque of 2.67 kN·m on the engine (92 % of the moment: the rest accelerates the body, 4.9 kg·m² about the gimbal; the channel TVCpitch 'torque' is the torque on the ground, −2.67 kN·m) and a deflection of 1.08·10⁻⁴ rad (0.006°, TVCpitch 'angle'), the transverse reaction of the gimbal (Gimbal 'reaction Fz') is −2.02 kN (it adds the inertia force of the body about the pivot to the side force) and the body turns at −0.199 rad/s (Engine 'angular velocity y'); yaw and roll stay at round-off. Symmetry check (case 'No cross flow'): the flow stays symmetric about the axis to round-off: side force ≲ 4e-11 N and side moment ≈ 4e-11 N·m against tens of kN of thrust, gimbal angles ≈ 2e-19 rad, body rate ≈ 1e-15 rad/s, mass balance of the flow domain 2.8e-13 (2.4e-12 with the cross flow; metric 'mass balance error'). The axial thrust is not the steady value: the flow starts from the quasi-1D state and the shock enters the bell, so the thrust (Nozzle 'thrust') rises from 0 to 47 kN within 0.5 ms and is 43 kN at 1 ms (cross-flow case, first millisecond read from the CSV export); the transient flow depends on the grid, so the numbers above belong to this 64 × 10 × 16 grid. \
Model limits: the column of cells with extreme Mach values at the shock in the bell is a numerical artifact of the conservative scheme at the strong shock (the double-flux contact option or a finer grid reduce it). The multi-dimensional flow is inviscid (no boundary layer, no wall flow separation, whose asymmetry causes most real side loads). The 5 bar ambient is chosen to put a shock into the bell, which gives a large inviscid side load. Run time about 60 s per case on an idle machine (the two cases run in parallel), several times longer on a loaded one.",
    );
    let mut wall = omp_core::geom::convert::from_geom2d(&bell_geom(&BellSpec::default()).expect("bell geom"), "NozzleWall");
    wall.mesh_spec = None;

    // Authentic aerospace rocket-engine PBR materials (copper cooling manifold, Inconel bell, gold MLI)
    b.p.materials.extend([
        custom_mat(
            "cu_c11000",
            "regen_chamber_copper",
            "Copper-Alloy Regenerative Combustion Chamber",
            MaterialAppearance {
                color: [198, 126, 78, 255],
                metallic: 0.90,
                roughness: 0.24,
                ..Default::default()
            },
        ),
        custom_mat(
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
        ),
        custom_mat(
            "al_6061_t6",
            "mli_gold_foil",
            "Brushed Gold MLI Thermal Foil",
            MaterialAppearance {
                color: [218, 172, 62, 255],
                metallic: 0.90,
                roughness: 0.25,
                ..Default::default()
            },
        ),
    ]);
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
    // Multi-feature regeneratively cooled H2/O2 combustion chamber upstream of throat (x = -0.186):
    // revolved chamber + ellipsoidal injector dome, coolant manifold rings, propellant ducts & TVC clevis lugs
    let chamber_xr: Vec<[f64; 2]> = vec![
        [-0.115, 0.0],
        [-0.115, 0.052],
        [-0.088, 0.062],
        [0.075, 0.062],
        [0.108, 0.058],
        [0.132, 0.044],
        [0.148, 0.024],
        [0.154, 0.0],
    ];
    let chamber_revol = GeomOp::Revolve2D {
        profile: Box::new(ExtrudeTarget::Inline {
            features: vec![GeomFeature {
                id: 1,
                name: "ChamberProfile".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: None,
                shape: GeomOp::Polygon { pts: chamber_xr.iter().map(|&p| pv2(p)).collect() },
            }],
        }),
        origin: pv3([0.0, 0.0, 0.0]),
        rot_deg: pv3([0.0, 0.0, 0.0]),
        axis_origin: pv3([0.0, 0.0, 0.0]),
        axis_dir: pv3([1.0, 0.0, 0.0]),
        angle_deg: pnum(360.0),
    };
    b.set_geom(
        eng,
        compound_asset(
            "Engine",
            "regen_chamber_copper",
            [198, 126, 78],
            vec![
                ("CombustionChamberDome", BoolOpOrMod::Union, chamber_revol),
                ("AftCoolantManifold", BoolOpOrMod::Union, GeomOp::Torus { center: pv3([-0.095, 0.0, 0.0]), axis: pv3([1.0, 0.0, 0.0]), major: pnum(0.064), minor: pnum(0.012) }),
                ("FwdInjectorManifold", BoolOpOrMod::Union, GeomOp::Torus { center: pv3([0.085, 0.0, 0.0]), axis: pv3([1.0, 0.0, 0.0]), major: pnum(0.064), minor: pnum(0.012) }),
                ("GimbalThrustMountCone", BoolOpOrMod::Union, GeomOp::Cone { a: pv3([0.140, 0.0, 0.0]), b: pv3([0.196, 0.0, 0.0]), ra: pnum(0.046), rb: pnum(0.022) }),
                ("GimbalMountFlange", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.194, 0.0, 0.0]), b: pv3([0.210, 0.0, 0.0]), radius: pnum(0.036) }),
                ("LoxFeedDuct", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([-0.045, 0.082, 0.0]), b: pv3([0.095, 0.082, 0.0]), radius: pnum(0.018) }),
                ("LoxTurbopumpVolute", BoolOpOrMod::Union, GeomOp::Sphere { center: pv3([0.015, 0.095, 0.0]), radius: pnum(0.034) }),
                ("Lh2FeedDuct", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([-0.045, -0.082, 0.0]), b: pv3([0.095, -0.082, 0.0]), radius: pnum(0.018) }),
                ("Lh2TurbopumpVolute", BoolOpOrMod::Union, GeomOp::Sphere { center: pv3([0.015, -0.095, 0.0]), radius: pnum(0.034) }),
                ("TvcPitchLugPosZ", BoolOpOrMod::Union, GeomOp::Box { center: pv3([-0.055, 0.0, 0.080]), size: pv3([0.045, 0.024, 0.042]), rot_deg: pv3([0.0; 3]) }),
                ("TvcYawLugPosY", BoolOpOrMod::Union, GeomOp::Box { center: pv3([-0.055, 0.080, 0.0]), size: pv3([0.045, 0.042, 0.024]), rot_deg: pv3([0.0; 3]) }),
            ],
        ),
    );
    b.p.comp_mut(eng).unwrap().material = Some("regen_chamber_copper".into());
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
    b.p.cases.cases = ["No cross flow (symmetry)", "Cross flow 150 m/s"].iter().map(|s| Case { name: s.to_string(), active: true }).collect();
    b.p.cases.params = vec![CaseParam { name: "vcross".into(), unit: "m/s".into(), description: "cross-flow speed along the reference direction".into(), values: vec![0.0, 150.0] }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.002;
    s.dt = 1e-5;
    s.out_dt = 1e-4;
    b.p
}
