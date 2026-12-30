//! 3D baffled stirred-tank pharmaceutical bioreactor: PMSM impeller drive, 3D CFD Rushton turbine
//! mixing with wall baffles and Lagrangian tracer dispersion, hydrodynamic mass transfer (`k_L a`),
//! Kolmogorov microscale, and pumped coolant jacket CHT.
use crate::prelude::*;
use omp_core::biomed::bioreactor::{BioreactorSpec, evaluate_bioreactor_steady};
use omp_core::materials::{MaterialAppearance, find_builtin_material};

pub fn build() -> Project {
    // Reconcile lumped thermal spec with the 0.50 × 0.50 × 0.50 m (0.125 m³, ~125.6 kg) 3D CFD tank
    // and its D = 0.17 m Rushton turbine impeller so thermal and CFD broth masses match identically.
    let v_cfd = 0.50_f64 * 0.50 * 0.50; // 0.125 m³
    let spec = BioreactorSpec {
        tank_diameter_m: (4.0 * v_cfd / (std::f64::consts::PI * 0.50)).sqrt(),
        impeller_diameter_m: 0.17,
        liquid_height_m: 0.50,
        density_kg_m3: 1005.0,
        cp_j_kgk: 4180.0,
        gas_flow_m3_s: v_cfd / 60.0, // 1 vvm for 0.125 m³
        metabolic_heat_w: 200.0,     // 1.6 kW/m³ broth heat density
        jacket_ua_w_k: 320.0,
        jacket_mass_kg: 12.0,
        ..BioreactorSpec::default()
    };
    let hydro = evaluate_bioreactor_steady(&spec);

    let desc = format!(
        "3D baffled pharmaceutical stirred-tank bioreactor with Rushton turbine CFD mixing, \
         Lagrangian tracer dispersion, and pumped jacket CHT (Transient study, 2.0 s, omp-lbm \
         3D D3Q19). Top lane (electric agitator drive): a 540 V VFD inverter and FOC controller \
         spin a PMSM up to {rpm:.0} rpm driving ImpellerShaft directly into the 3D CFD Rushton \
         turbine impeller (6 blades, D = 0.17 m) inside a 0.50 x 0.50 x 0.50 m baffled vessel \
         (32 x 32 x 32 cells, 4 internal wall baffles preventing solid-body swirl, passive \
         temperature field at 37 C / 310.15 K, working volume V = {v:.3} m^3, broth mass {mb:.1} kg; the CFD tank is the \
         0.50 m cube with no-slip walls, the glass cylinder drawn around it is a visual shell only and not an immersed wall, \
         so the cube corners are part of the fluid and the broth mass and the thermal capacity match the cube volume). \
         Middle lane (mixing & probes): 300 passive \
         Lagrangian tracer particles seeded in an upper nutrient bolus disperse through the stirred \
         broth while impeller-zone and upper-tank probes record circulation speeds. Bottom lane \
         (jacket CHT): metabolic heat ({qmet:.0} W) enters BrothVolume (mass {mb:.1} kg matching the \
         0.125 m^3 CFD vessel, coupled to the 3D stirred flow through the internal cooling coil \
         convective boundary) and rejects across the stainless vessel wall into a pumped chilled-water \
         jacket loop (pump, cold plate, chiller heat exchanger). Build-time correlation estimates, \
         not results of this run: the values below are evaluated when the example is built, from the lumped bioreactor \
         specification (Rushton/Nagata, Grenville–Nienow, van 't Riet 1979 for V = {v:.3} m^3 at 1 vvm aeration), and \
         none of them is a channel of the simulation; the 2.0 s CFD run is also shorter than the blend time \
         theta_95, so the tracer dispersion shows only the start of the mixing: \
         gassed torque T_g = {tq:.2} N*m \
         (N_p = {np:.2}, P_g/V = {pv:.1} W/m^3), Re = {re:.2e}, Kolmogorov microscale \
         eta_K = {eta:.1} um, impeller-zone max turbulent shear = {tau:.2} Pa, 95% blend time \
         theta_95 = {mix:.2} s, oxygen k_L a = {kla:.4} s^-1.",
        rpm = spec.speed_rpm,
        qmet = spec.metabolic_heat_w,
        v = hydro.working_volume_m3,
        mb = spec.density_kg_m3 * hydro.working_volume_m3,
        tq = hydro.shaft_torque_nm,
        np = hydro.power_number,
        pv = hydro.power_per_volume_w_m3,
        re = hydro.reynolds,
        eta = hydro.kolmogorov_eta_m * 1e6,
        tau = hydro.max_shear_stress_pa,
        mix = hydro.mixing_time_95_s,
        kla = hydro.k_l_a_1_s,
    );

    let mut b = B::new("3D baffled pharmaceutical bioreactor - Rushton CFD mixing, tracers and jacket CHT", &desc);

    // Transparent borosilicate glass vessel wall material (enclosing baffles, coil, and Rushton impeller)
    if let Some(mut m) = find_builtin_material("nbk7") {
        m.id = "bioreactor_borosilicate".into();
        m.name = "Borosilicate Glass Bioreactor Vessel Wall".into();
        m.color = [212, 236, 248, 255];
        m.appearance = Some(MaterialAppearance {
            color: [212, 236, 248, 255],
            metallic: 0.02,
            roughness: 0.06,
            opacity: 0.26,
            transmission: 0.90,
            ior: 1.47,
            ..Default::default()
        });
        b.p.materials.push(m);
    }

    b.note(
        40.0,
        -60.0,
        "Top: 540 V VFD + FOC PMSM -> 3D CFD Rushton turbine impeller. Middle: baffled 3D vessel + 300 tracer bolus + probes. Bottom: broth metabolic heat + CFD coil + pumped chilled jacket loop.",
    );

    // ------------------------------------------------------------------ electrical impeller drive lane
    let vdc = b.add("el_vsource", "DcBus", 40.0, 110.0, &[("dc", n(540.0))]);
    let gnd = b.add("el_ground", "GND", 40.0, 250.0, &[]);
    let inv = b.add("el_inverter3", "VfdInverter", 200.0, 110.0, &[("fsw", n(10e3)), ("vdc_nom", n(540.0))]);
    let mot = b.add("el_pmsm", "AgitatorMotor", 380.0, 110.0, &[]);
    let foc = b.add(
        "el_foc",
        "ImpellerDriveFOC",
        290.0,
        10.0,
        &[
            ("mode", ch("Speed")),
            ("ref", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.4, y1: spec.speed_rpm })),
            ("alpha_c", n(300.0)),
            ("alpha_s", n(14.0)),
            ("j_est", n(0.45)),
            ("i_max", n(30.0)),
        ],
    );
    let shaft = b.add("shaft", "ImpellerShaft", 550.0, 110.0, &[("inertia", n(0.45))]);

    b.con(vdc, "p", inv, "dcp");
    b.con(vdc, "n", gnd, "p");
    b.con(inv, "dcn", gnd, "p");
    b.con(inv, "a", mot, "a");
    b.con(inv, "b", mot, "b");
    b.con(inv, "c", mot, "c");
    b.con(foc, "meas", mot, "sense");
    b.con(foc, "cmd", inv, "cmd");
    b.con(mot, "shaft", shaft, "shaft");

    // ------------------------------------------------------------------ 3D baffled bioreactor CFD + tracers
    let tank = b.add(
        "cfd_domain",
        "BioreactorTank",
        860.0,
        240.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("cells", i(32)),
            ("fluid", ch("Custom")),
            ("rho", n(1005.0)),
            ("nu", n(1.0e-5)),
            ("k", n(0.62)),
            ("cp", n(4180.0)),
            ("beta", n(3.5e-4)),
            ("gravity", yes()),
            ("u_inf", fc(0.0)),
            ("init_flow", no()),
            ("bc_x", ch("No-slip walls")),
            ("bc_y", ch("No-slip walls")),
            ("bc_z", ch("No-slip walls")),
            ("passive_t", yes()),
            ("T0", n(310.15)),
            ("u_ref", n(0.0)),
            ("u_lat", n(0.08)),
            ("frame_px", i(128)),
            ("vol_cells", i(12000)),
        ],
    );
    b.set_geom(tank, box_asset("BioreactorTank", [0.0, 0.0, 0.0], [0.50, 0.50, 0.50], [0.0; 3]));

    let imp = b.add(
        "cfd_rotor",
        "RushtonImpeller",
        720.0,
        110.0,
        &[
            ("blades", i(6)),
            ("diameter", n(0.17)),
            ("pitch", n(0.14)),
            ("hub", n(0.03)),
            ("chord_root", n(0.032)),
            ("chord_tip", n(0.028)),
            ("pos", v3(0.0, 0.0, -0.06)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("rpm_max", n(300.0)),
        ],
    );
    b.con(imp, "shaft", shaft, "shaft");
    b.con(imp, "domain", tank, "objects");
    b.p.comp_mut(imp).unwrap().material = Some("steel_aisi304".into());

    // Transparent borosilicate glass cylindrical bioreactor vessel wall + stainless headplate & drive shaft
    let vessel_gnd = b.add("ground", "VesselStand", 860.0, 440.0, &[]);
    let glass_vessel = b.add(
        "body",
        "BorosilicateVessel",
        1040.0,
        440.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(8.0)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(0.4, 0.4, 0.4)),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("collide", no()),
        ],
    );
    b.set_geom(
        glass_vessel,
        GeometryAsset {
            name: "BorosilicateVessel".into(),
            dim: GeomDim::D3,
            features: vec![
                geom_union(GeomOp::Cylinder {
                    a: pv3([0.0, 0.0, -0.258]),
                    b: pv3([0.0, 0.0, 0.252]),
                    radius: pnum(0.258),
                }),
                geom_sub(GeomOp::Cylinder {
                    a: pv3([0.0, 0.0, -0.244]),
                    b: pv3([0.0, 0.0, 0.258]),
                    radius: pnum(0.244),
                }),
            ],
            ..Default::default()
        },
    );
    b.p.comp_mut(glass_vessel).unwrap().material = Some("bioreactor_borosilicate".into());
    let glass_mount = b.add("fixed_joint", "VesselBaseMount", 950.0, 440.0, &[]);
    b.con(glass_mount, "A", glass_vessel, "frame");
    b.con(glass_mount, "B", vessel_gnd, "frame");

    let headplate = b.add(
        "body",
        "StainlessHeadplateShaft",
        1040.0,
        540.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(4.0)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(0.1, 0.1, 0.1)),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("collide", no()),
        ],
    );
    // head plate with bearing housing, gear motor, ports and clamp screws; the 28 mm drive shaft reaches z = -0.10 m
    import_step(&mut b, headplate, "bioreactor_headplate");
    b.p.comp_mut(headplate).unwrap().material = Some("steel_aisi304".into());
    let head_mount = b.add("fixed_joint", "HeadplateMount", 950.0, 540.0, &[]);
    b.con(head_mount, "A", headplate, "frame");
    b.con(head_mount, "B", vessel_gnd, "frame");

    // ring, three legs and feet under the glass vessel (below the flow domain, drawn only)
    let legs = b.add("body", "TankLegs", 790.0, 540.0, &[("fixed", yes())]);
    let cyl = |a: [f64; 3], b: [f64; 3], r: f64| GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(r) };
    let mut leg_shapes: Vec<(String, BoolOpOrMod, GeomOp)> = vec![
        ("Ring".into(), BoolOpOrMod::Union, cyl([0.0, 0.0, -0.280], [0.0, 0.0, -0.258], 0.265)),
        ("Ring bore".into(), BoolOpOrMod::Subtract, cyl([0.0, 0.0, -0.290], [0.0, 0.0, -0.250], 0.215)),
    ];
    for (k, deg) in [90.0_f64, 210.0, 330.0].into_iter().enumerate() {
        let (x, y) = (0.240 * deg.to_radians().cos(), 0.240 * deg.to_radians().sin());
        leg_shapes.push((format!("Leg {}", k + 1), BoolOpOrMod::Union, cyl([x, y, -0.420], [x, y, -0.270], 0.018)));
        leg_shapes.push((format!("Foot {}", k + 1), BoolOpOrMod::Union, cyl([x, y, -0.432], [x, y, -0.420], 0.035)));
    }
    b.set_geom(legs, cad_csg("TankLegs", leg_shapes.iter().map(|(name, op, shape)| (name.as_str(), *op, shape.clone())).collect()));
    b.p.comp_mut(legs).unwrap().material = Some("steel_aisi304".into());

    // The immersed 28 mm drive shaft stands inside the flow domain (z = -0.10 to +0.25 m, 1.8 lattice cells at
    // dx = 0.50 m / 32 = 15.6 mm, a 2 x 2 voxel column) as a dedicated geometry asset so the head plate, clamp screws,
    // and gear motor above z = 0.25 m stay outside the CFD box without triggering out-of-bounds cutoff.
    let shaft_flow = b.add("cfd_body", "ShaftFlow", 1180.0, 540.0, &[("source", ch("Geometry asset")), ("gravity", no())]);
    b.set_geom(shaft_flow, cyl_asset("ShaftFlow", [0.0, 0.0, -0.10], [0.0, 0.0, 0.25], 0.014));
    b.p.comp_mut(shaft_flow).unwrap().material = Some("steel_aisi304".into());
    b.con(shaft_flow, "domain", tank, "objects");

    // Four symmetric stainless steel wall baffles inside the 0.50 m vessel to suppress vortexing & promote axial circulation
    let baffles = [
        ("BaffleE", [0.205, 0.0, 0.0], [0.04, 0.02, 0.42], 640.0, 350.0),
        ("BaffleW", [-0.205, 0.0, 0.0], [0.04, 0.02, 0.42], 760.0, 350.0),
        ("BaffleN", [0.0, 0.205, 0.0], [0.02, 0.04, 0.42], 880.0, 350.0),
        ("BaffleS", [0.0, -0.205, 0.0], [0.02, 0.04, 0.42], 1000.0, 350.0),
    ];
    for (name, ctr, sz, px, py) in baffles {
        let bf = b.add("cfd_body", name, px, py, &[("source", ch("Geometry asset")), ("gravity", no())]);
        b.set_geom(bf, box_asset(name, ctr, sz, [0.0; 3]));
        b.p.comp_mut(bf).unwrap().material = Some("steel_aisi304".into());
        b.con(bf, "domain", tank, "objects");
    }

    // Passive Lagrangian tracer bolus seeded in upper vessel to quantify convective mixing dispersion
    let tracers = b.add(
        "cfd_particles",
        "NutrientTracers",
        1040.0,
        110.0,
        &[
            ("mode", ch("Passive tracers (one-way)")),
            ("count", i(300)),
            ("rho_p", n(1005.0)),
            ("diameter", n(2.0e-4)),
            ("v0", v3(0.0, 0.0, 0.0)),
            ("restitution", n(0.8)),
            ("seed", i(7)),
            ("region", ch("Box / rectangle")),
            ("center", v3(0.0, 0.0, 0.14)),
            ("size", v3(0.08, 0.08, 0.06)),
            ("stride", i(2)),
        ],
    );
    let p_imp = b.add("cfd_probe", "ImpellerProbe", 1180.0, 190.0, &[("pos", v3(0.10, 0.0, -0.06))]);
    let p_top = b.add("cfd_probe", "TopProbe", 1180.0, 290.0, &[("pos", v3(0.10, 0.0, 0.14))]);
    for c in [tracers, p_imp, p_top] {
        b.con(c, "domain", tank, "objects");
    }

    // Internal convective heat-transfer coil coupling broth thermal mass to local 3D stirred flow
    let coil_cfd = b.add(
        "cfd_body",
        "CoolingCoilCFD",
        500.0,
        350.0,
        &[
            ("source", ch("Geometry asset")),
            ("gravity", no()),
            ("heat", ch("Forced convection correlation (local flow speed)")),
        ],
    );
    b.set_geom(coil_cfd, cyl_asset("CoolingCoilCFD", [0.15, 0.15, -0.18], [0.15, 0.15, 0.18], 0.02));
    b.p.comp_mut(coil_cfd).unwrap().material = Some("cu_c11000".into());
    b.con(coil_cfd, "domain", tank, "objects");

    // ------------------------------------------------------------------ broth energy balance + pumped jacket CHT loop
    let broth_m = spec.density_kg_m3 * hydro.working_volume_m3;
    let met_heat = b.add(
        "th_heat_source",
        "MetabolicHeat",
        60.0,
        470.0,
        &[("P", fc(spec.metabolic_heat_w))],
    );
    let broth = b.add(
        "th_mass",
        "BrothVolume",
        260.0,
        470.0,
        &[
            ("mode", ch("Mass × specific heat")),
            ("m", n(broth_m)),
            ("cp", n(spec.cp_j_kgk)),
            ("T0", n(310.15)),
        ],
    );
    let wall = b.add(
        "th_conduction",
        "VesselWall",
        460.0,
        470.0,
        &[("r", n(1.0 / spec.jacket_ua_w_k))],
    );
    let jacket_m = b.add(
        "th_mass",
        "CoolingJacket",
        660.0,
        470.0,
        &[
            ("mode", ch("Mass × specific heat")),
            ("m", n(spec.jacket_mass_kg)),
            ("cp", n(spec.jacket_cp_j_kgk)),
            ("T0", n(295.15)),
        ],
    );

    let j_tank = b.add("hyd_tank", "ChillerTank", 260.0, 620.0, &[("T0", n(spec.jacket_t_in_k)), ("v_tank", n(5.0)), ("fluid", ch("Water"))]);
    let j_pump = b.add(
        "hyd_pump",
        "JacketPump",
        460.0,
        620.0,
        &[
            ("speed", f(FnSpec::Const { v: 2400.0 })),
            ("h0", n(8.0)),
            ("q_max", n(50.0)),
            ("q_bep", n(25.0)),
            ("eta_peak", n(0.65)),
        ],
    );
    let j_plate = b.add(
        "hyd_cold_plate",
        "JacketColdPlate",
        660.0,
        620.0,
        &[
            ("mode", ch("Bench (rated conductance)")),
            ("ua", n(1200.0)),
            ("q_rated", n(20.0)),
            ("dp_rated", n(10.0)),
        ],
    );
    let j_hx = b.add(
        "hyd_hx",
        "JacketChiller",
        880.0,
        620.0,
        &[
            ("secondary", ch("Air stream")),
            ("ua", n(1400.0)),
            ("share", n(0.25)),
            ("q_rated", n(20.0)),
            ("dp_rated", n(6.0)),
            ("T_air", f(FnSpec::Const { v: spec.jacket_t_in_k })),
            ("air_flow", f(FnSpec::Const { v: 1.0 })),
            ("air_rated", n(1.0)),
        ],
    );

    b.con(met_heat, "node", broth, "node");
    b.con(coil_cfd, "heat", broth, "node");
    b.con(wall, "a", broth, "node");
    b.con(wall, "b", jacket_m, "node");
    b.con(j_plate, "heat", jacket_m, "node");
    b.con(j_tank, "node", j_pump, "in");
    b.con(j_pump, "out", j_plate, "in");
    b.con(j_plate, "out", j_hx, "in");
    b.con(j_hx, "out", j_tank, "node");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, 0.0, -9.81];
    s.t_end = 2.0;
    s.dt = 5e-3;
    s.out_dt = 0.02;
    b.p
}
