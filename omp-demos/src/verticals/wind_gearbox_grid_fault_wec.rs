//! NREL GRC-class 3-stage wind turbine gearbox under IEC 61400-1 Kaimal turbulent wind inflow,
//! LVRT grid-fault (`ctl_grid_fault` + SRF-PLL + dq0) torque reversal, 3D cylindrical roller
//! bearings with ISO 281 L10m + rainflow tooth S-N fatigue monitors, and a lube-oil cooling loop.
use crate::prelude::*;
use omp_core::drivetrain::wind_wec::{KaimalWindParams, WecContactSpec, simulate_wec_transient, synthesize_kaimal_wind};
use omp_core::materials::{MaterialAppearance, find_builtin_material};

fn push_pbr_mat(
    b: &mut B,
    base_id: &str,
    id: &str,
    name: &str,
    color: [u8; 4],
    metallic: f32,
    roughness: f32,
) {
    if let Some(mut m) = find_builtin_material(base_id) {
        m.id = id.into();
        m.name = name.into();
        m.color = color;
        m.appearance = Some(MaterialAppearance {
            color,
            metallic,
            roughness,
            ..Default::default()
        });
        b.p.materials.push(m);
    }
}

fn cad_union(name: &str, shapes: Vec<(&str, GeomOp)>) -> GeometryAsset {
    let features: Vec<GeomFeature> = shapes
        .into_iter()
        .enumerate()
        .map(|(i, (fname, shape))| GeomFeature {
            id: (i + 1) as u32,
            name: fname.into(),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: None,
            shape,
        })
        .collect();
    let next_feature_id = (features.len() + 1) as u32;
    GeometryAsset {
        name: name.into(),
        dim: GeomDim::D3,
        features,
        next_feature_id,
        ..Default::default()
    }
}

pub fn build() -> Project {
    let wind_cfg = KaimalWindParams::default();
    let series = synthesize_kaimal_wind(&wind_cfg, 1.5, 0.01);
    let v_mean_rig = 5.2; // 2.2 kW / 1:21 test-rig rotor (R = 4.0 m) rated mean inflow [m/s]
    let wind_pts: Vec<[f64; 2]> = series
        .times_s
        .iter()
        .zip(&series.u_mps)
        .step_by(3)
        .map(|(&t, &u)| [t, v_mean_rig * (u / wind_cfg.v_hub_mps).max(0.4)])
        .collect();

    // WEC transient risk check across a 200 ms LVRT grid voltage sag & torque reversal
    let wec_spec = WecContactSpec::default();
    let wec_hist: Vec<(f64, f64, f64, f64)> = (0..=140)
        .map(|k| {
            let t = 0.005 * (k as f64);
            let sag = (0.25..=0.45).contains(&t);
            let load_n = if sag { 65_000.0 } else { 28_000.0 };
            let slip = if sag { 2.4 } else { 0.05 };
            (t, load_n, slip, 1500.0)
        })
        .collect();
    let (_, wec) = simulate_wec_transient(&wec_spec, &wec_hist);

    let vpk_nom = 400.0 * (2.0_f64 / 3.0).sqrt(); // 326.60 V phase peak for 400 V RMS L-L 50 Hz grid

    let desc = format!(
        "NREL GRC-class 3-stage wind turbine gearbox under IEC 61400-1 Kaimal turbulent wind inflow \
         and LVRT grid-fault torque reversal. A lumped aerodynamic wind rotor (`wind_rotor`, R = 4.0 m, \
         Heier/Slootweg Cp(λ,β) driven by synthesized IEC Kaimal turbulent wind around 5.2 m/s) drives \
         a 1:21 3-stage step-up gearbox (Stage 1: 1:3.5 planetary with 24/60 sun/ring teeth; Stage 2: \
         1:2.0 intermediate parallel gear 60/30 teeth; Stage 3: 1:3.0 high-speed parallel gear 72/24 \
         teeth; η = 0.985 per stage, combined efficiency 95.6%) coupled to a \
         400 V / 50 Hz induction generator. A Grid Fault supervisor (`ctl_grid_fault`) injects a 75% \
         LVRT voltage dip over t = 0.25–0.45 s (v_rem = 0.25), tracked by an SRF-PLL and abc->dq0 Park \
         transform while driving the three grid phase sources via Signal Actuators so the voltage collapse \
         induces a real electromagnetic torque reversal on the high-speed shaft. The 3D HSS rotor (120 kg) \
         rides on twin cylindrical roller bearings (Z = 14, D = 22 mm, d_m = 110 mm) monitored by an \
         ISO 281 L10m bearing life monitor and an ASTM E1049 rainflow S-N tooth-root fatigue monitor, while \
         a pumped dielectric-oil lubrication loop cools direct meshing losses wired from the `heat` \
         interfaces of all three gearbox stages (PlanetaryStage, InterGearStage, HighSpeedStage) and \
         generator losses. `StatorCurrentMonitor` measures phase-A stator current and `GearboxHousingIMU` \
         monitors 3-axis gearbox casing acceleration: the casing body (20 kg) carries the HSS roller bearings, the planetary \
         carrier bearing and the brake caliper, and rests on an elastic mount (CasingMount, 20 MN/m, ~160 Hz) so the bearing \
         reaction forces excite it (the IMU also reads the +g specific-force offset). Cases compare Case 0 (75% LVRT grid voltage dip, \
         v_rem = 0.25) against Case 1 (nominal healthy grid, v_rem = 1.0). Analytic checks: \
         total gear ratio = 3.5 × 2.0 × 3.0 = 21.0 (rotor ~7.48 rad/s -> HSS 157.08 rad/s / 1500 rpm; \
         nominal λ = 5.75, Cp = 0.351, P_aero ≈ 1.52 kW, T_LSS ≈ 203 N·m); \
         dq0 direct voltage steps from v_d = {vpk:.1} V to {vdip:.1} V during LVRT; static roller bearing \
         radial load is F_r = m·g/2 = 588.6 N. Pre-computed reference values (build-time Kruhöffer–Loos (2017) WEC \
         screening of an assumed 200 ms sag load history of 28 kN -> 65 kN contact load with 0.05 -> 2.4 m/s slip velocity; these are not \
         read from this run): peak Hertzian contact pressure p_max = {p:.2} GPa and cumulative sliding energy density \
         E_f = {ef:.3e} J/m².",
        vpk = vpk_nom,
        vdip = 0.25 * vpk_nom,
        p = wec.peak_hertz_pressure_pa * 1e-9,
        ef = wec.total_frictional_energy_density_j_m2,
    );

    let mut b = B::new(
        "Wind gearbox under Kaimal inflow and grid fault WEC transient",
        &desc,
    );
    b.note(
        40.0,
        -50.0,
        "Top: LVRT grid fault (75% dip, 0.25–0.45 s) + PLL/dq0 -> 3-phase generator -> 3-stage 1:21 gearbox (planetary + 2 parallel stages). Bottom: 3D HSS roller bearings, ISO 281 L10m + rainflow S-N monitors, and lube-oil cooling loop.",
    );

    // ------------------------------------------------------------------ LVRT grid fault + PLL + dq0 control lane
    let fault = b.add(
        "ctl_grid_fault",
        "LVRTGridFault",
        40.0,
        40.0,
        &[
            ("v_peak", n(vpk_nom)),
            ("freq", n(50.0)),
            ("phase0_deg", n(0.0)),
            ("t_fault", n(0.25)),
            ("t_clear", n(0.45)),
            ("v_rem", Value::Param("v_rem".into())),
            ("v_neg", n(0.0)),
            ("phase_jump_deg", n(0.0)),
        ],
    );
    let pll = b.add(
        "ctl_pll",
        "GridPLL",
        240.0,
        10.0,
        &[
            ("f_nom", n(50.0)),
            ("kp", n(180.0)),
            ("ki", n(16000.0)),
            ("normalize", yes()),
            ("v_min", n(1e-3)),
            ("f_min", n(35.0)),
            ("f_max", n(65.0)),
            ("theta0", n(0.0)),
        ],
    );
    let park = b.add(
        "ctl_dq0",
        "GridPark",
        440.0,
        20.0,
        &[("mode", ch("abc -> dq0")), ("scaling", ch("Amplitude-invariant"))],
    );
    b.con(fault, "va", pll, "va");
    b.con(fault, "vb", pll, "vb");
    b.con(fault, "vc", pll, "vc");
    b.con(fault, "va", park, "in1");
    b.con(fault, "vb", park, "in2");
    b.con(fault, "vc", park, "in3");
    b.con(pll, "theta", park, "theta");

    // ------------------------------------------------------------------ 3-phase electrical grid + induction generator
    let gnd_e = b.add("el_ground", "GridNeutral", 60.0, 440.0, &[]);
    let mut grid = Vec::new();
    for (k, (ph, sig_port)) in [("A", "va"), ("B", "vb"), ("C", "vc")].iter().enumerate() {
        let y = 180.0 + 80.0 * (k as f32);
        let src = b.add(
            "el_vsource",
            &format!("Grid{ph}"),
            240.0,
            y,
            &[("wave", ch("DC")), ("dc", n(0.0))],
        );
        let act = b.add(
            "ctl_actuator",
            &format!("ActV{ph}"),
            60.0,
            y,
            &[
                ("target", txt(&format!("Grid{ph} | dc"))),
                ("scale", n(1.0)),
                ("offset", n(0.0)),
                ("u_min", n(-500.0)),
                ("u_max", n(500.0)),
            ],
        );
        b.con(fault, sig_port, act, "in");
        grid.push(src);
    }
    let genr = b.add("el_induction", "WindGenerator", 440.0, 260.0, &[]);
    let stator_am = b.add("el_ammeter", "StatorCurrentMonitor", 340.0, 180.0, &[]);
    b.con(grid[0], "p", stator_am, "p");
    b.con(stator_am, "n", genr, "a");
    b.con(grid[0], "n", gnd_e, "p");
    for (k, ph) in ["b", "c"].iter().enumerate() {
        b.con(grid[k + 1], "p", genr, ph);
        b.con(grid[k + 1], "n", gnd_e, "p");
    }

    // ------------------------------------------------------------------ 3-stage 1:21 wind gearbox (Planetary + 2 Parallel)
    let ws_in = 157.08 / 21.0;
    let rotor_s = b.add("shaft", "RotorHub", 620.0, 120.0, &[("inertia", n(18.0)), ("speed0", n(ws_in))]);
    let wind_r = b.add(
        "wind_rotor",
        "KaimalWindRotor",
        620.0,
        240.0,
        &[
            ("radius", n(4.0)),
            ("rho", n(1.225)),
            ("wind_speed", f(FnSpec::Table { pts: wind_pts })),
            ("axis", v3(1.0, 0.0, 0.0)),
            ("pitch", n(0.0)),
            ("v_cut_in", n(0.0)),
        ],
    );
    let ring_gnd = b.add("shaft_ground", "RingHousing", 780.0, 240.0, &[]);
    let pg = b.add(
        "planetary",
        "PlanetaryStage",
        780.0,
        120.0,
        &[("t0", n(-2.5)), ("teeth_sun", i(24)), ("teeth_ring", i(60)), ("eta", n(0.985))],
    );
    let inter1 = b.add("shaft", "InterShaft1", 940.0, 120.0, &[("inertia", n(0.40)), ("speed0", n(ws_in * 3.5))]);
    let gear2 = b.add(
        "gear",
        "InterGearStage",
        1080.0,
        120.0,
        &[("ratio", n(-2.0)), ("teeth_in", i(60)), ("teeth_out", i(30)), ("eta", n(0.985))],
    );
    let inter2 = b.add("shaft", "InterShaft2", 1220.0, 120.0, &[("inertia", n(0.15)), ("speed0", n(-ws_in * 7.0))]);
    let gear3 = b.add(
        "gear",
        "HighSpeedStage",
        1360.0,
        120.0,
        &[("ratio", n(-3.0)), ("teeth_in", i(72)), ("teeth_out", i(24)), ("eta", n(0.985))],
    );
    let hss = b.add("shaft", "HSSShaft", 1500.0, 120.0, &[("inertia", n(0.08)), ("speed0", n(157.08))]);

    b.con(wind_r, "shaft", rotor_s, "shaft");
    b.con(pg, "carrier", rotor_s, "shaft");
    b.con(pg, "ring", ring_gnd, "shaft");
    b.con(pg, "sun", inter1, "shaft");
    b.con(gear2, "in", inter1, "shaft");
    b.con(gear2, "out", inter2, "shaft");
    b.con(gear3, "in", inter2, "shaft");
    b.con(gear3, "out", hss, "shaft");
    b.con(genr, "shaft", hss, "shaft");

    // ------------------------------------------------------------------ 3D HSS bearing rotor + ISO 281 & Rainflow S-N monitors
    push_pbr_mat(&mut b, "steel_s355", "wind_marine_blue", "Marine-Blue Cast-Iron Gearbox Housing", [38, 96, 152, 255], 0.55, 0.38);
    push_pbr_mat(&mut b, "steel_s355", "wind_chrome_steel", "Hardened Chrome-Steel Gear & Shaft", [178, 188, 200, 255], 0.92, 0.20);
    push_pbr_mat(&mut b, "steel_s355", "wind_brake_crimson", "Crimson Emergency Brake Disc & Caliper", [206, 42, 46, 255], 0.48, 0.32);
    push_pbr_mat(&mut b, "cu_c11000", "generator_copper_coil", "Varnished Copper Stator End-Windings", [204, 118, 64, 255], 0.94, 0.24);

    let housing = b.add("ground", "GearboxHousing", 1160.0, 440.0, &[]);
    // Exact original cylinder inertia preserved: m = 120 kg, r = 0.06 m, L = 0.50 m -> Ixx = 0.216, Iyy = Izz = 2.608 kg*m^2
    let hss_body = b.add(
        "body",
        "HSSRotor3D",
        1360.0,
        340.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(120.0)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(0.216, 2.608, 2.608)),
            ("angvel", v3(157.08, 0.0, 0.0)),
        ],
    );
    let mut hss_feats: Vec<(&str, GeomOp)> = vec![
        ("HSSMainShaft", GeomOp::Cylinder { a: pv3([-0.32, 0.0, 0.0]), b: pv3([0.32, 0.0, 0.0]), radius: pnum(0.044) }),
        ("RollerJournalA", GeomOp::Cylinder { a: pv3([-0.21, 0.0, 0.0]), b: pv3([-0.15, 0.0, 0.0]), radius: pnum(0.056) }),
        ("RollerRaceA", GeomOp::Torus { center: pv3([-0.18, 0.0, 0.0]), axis: pv3([1.0, 0.0, 0.0]), major: pnum(0.060), minor: pnum(0.011) }),
        ("RollerJournalB", GeomOp::Cylinder { a: pv3([0.15, 0.0, 0.0]), b: pv3([0.21, 0.0, 0.0]), radius: pnum(0.056) }),
        ("RollerRaceB", GeomOp::Torus { center: pv3([0.18, 0.0, 0.0]), axis: pv3([1.0, 0.0, 0.0]), major: pnum(0.060), minor: pnum(0.011) }),
        ("Stage3HelicalPinion", GeomOp::Cylinder { a: pv3([-0.062, 0.0, 0.0]), b: pv3([0.062, 0.0, 0.0]), radius: pnum(0.088) }),
        ("PinionBevelL", GeomOp::Cone { a: pv3([-0.082, 0.0, 0.0]), b: pv3([-0.062, 0.0, 0.0]), ra: pnum(0.056), rb: pnum(0.088) }),
        ("PinionBevelR", GeomOp::Cone { a: pv3([0.062, 0.0, 0.0]), b: pv3([0.082, 0.0, 0.0]), ra: pnum(0.088), rb: pnum(0.056) }),
        ("GeneratorFlange", GeomOp::Cylinder { a: pv3([0.28, 0.0, 0.0]), b: pv3([0.315, 0.0, 0.0]), radius: pnum(0.078) }),
    ];
    for k in 0..10usize {
        let ang = 36.0 * k as f64;
        let rad = ang.to_radians();
        hss_feats.push((
            "HelicalToothRib",
            GeomOp::Box {
                center: pv3([0.0, 0.092 * rad.cos(), 0.092 * rad.sin()]),
                size: pv3([0.118, 0.014, 0.016]),
                rot_deg: pv3([ang, 0.0, 14.0]),
            },
        ));
    }
    b.set_geom(hss_body, cad_union("HSSRotor3D", hss_feats));
    b.p.comp_mut(hss_body).unwrap().material = Some("wind_chrome_steel".into());

    // Casing-like body (mass 20 kg, geometry asset); the caller attaches it to ground or to the casing.
    let add_casing_body = |b: &mut B, name: &str, px: f32, py: f32, mat: &str, asset: GeometryAsset| -> u32 {
        let id = b.add(
            "body",
            name,
            px,
            py,
            &[
                ("mass_mode", ch("Given mass, COM and inertia")),
                ("mass", n(20.0)),
                ("com", v3(0.0, 0.0, 0.0)),
                ("inertia", v3(0.5, 0.5, 0.5)),
                ("pos", v3(0.0, 0.0, 0.0)),
                ("collide", no()),
            ],
        );
        b.set_geom(id, asset);
        b.p.comp_mut(id).unwrap().material = Some(mat.into());
        id
    };
    let weld_to = |b: &mut B, mount_name: &str, id: u32, parent: u32, px: f32, py: f32| {
        let fj = b.add("fixed_joint", mount_name, px - 80.0, py, &[]);
        b.con(fj, "A", id, "frame");
        b.con(fj, "B", parent, "frame");
    };

    // Marine-blue cast-iron 3-stage gearbox lower housing with planetary ring gear, torque arms & bearing saddles
    let casing_feats = vec![
        ("LowerSumpBase", GeomOp::Box { center: pv3([-0.20, 0.0, -0.23]), size: pv3([1.06, 0.44, 0.08]), rot_deg: pv3([0.0; 3]) }),
        ("MountFootLeft", GeomOp::Box { center: pv3([-0.20, -0.27, -0.24]), size: pv3([0.92, 0.14, 0.06]), rot_deg: pv3([0.0; 3]) }),
        ("MountFootRight", GeomOp::Box { center: pv3([-0.20, 0.27, -0.24]), size: pv3([0.92, 0.14, 0.06]), rot_deg: pv3([0.0; 3]) }),
        ("TorqueArmLeft", GeomOp::Cylinder { a: pv3([-0.52, -0.26, -0.02]), b: pv3([-0.52, -0.44, -0.02]), radius: pnum(0.048) }),
        ("TorqueArmRight", GeomOp::Cylinder { a: pv3([-0.52, 0.26, -0.02]), b: pv3([-0.52, 0.44, -0.02]), radius: pnum(0.048) }),
        ("PlanetaryRing", GeomOp::Torus { center: pv3([-0.52, 0.0, 0.0]), axis: pv3([1.0, 0.0, 0.0]), major: pnum(0.21), minor: pnum(0.032) }),
        ("BearingSaddleA", GeomOp::Torus { center: pv3([-0.18, 0.0, 0.0]), axis: pv3([1.0, 0.0, 0.0]), major: pnum(0.082), minor: pnum(0.018) }),
        ("BearingSaddleB", GeomOp::Torus { center: pv3([0.18, 0.0, 0.0]), axis: pv3([1.0, 0.0, 0.0]), major: pnum(0.082), minor: pnum(0.018) }),
        ("PedestalWebA", GeomOp::Box { center: pv3([-0.18, 0.0, -0.14]), size: pv3([0.055, 0.20, 0.14]), rot_deg: pv3([0.0; 3]) }),
        ("PedestalWebB", GeomOp::Box { center: pv3([0.18, 0.0, -0.14]), size: pv3([0.055, 0.20, 0.14]), rot_deg: pv3([0.0; 3]) }),
    ];
    let casing_body = add_casing_body(&mut b, "GearboxCasing3D", 1720.0, 260.0, "wind_marine_blue", cad_union("GearboxCasing3D", casing_feats));
    // Casing sits on elastic torque-arm / foot mounts (f ~ 160 Hz translational for the 20 kg casing body,
    // zeta ~ 0.1) so bearing and gear-mesh reaction forces move it and the IMU reads real casing vibration.
    let casing_mount = b.add(
        "bushing",
        "CasingMount",
        1640.0,
        260.0,
        &[
            ("type", ch("Generic (6 DOF)")),
            ("loc_mode", ch("Absolute")),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("kt", v3(2.0e7, 2.0e7, 2.0e7)),
            ("ct", v3(4.0e3, 4.0e3, 4.0e3)),
            ("kr", v3(1.0e6, 1.0e6, 1.0e6)),
            ("cr", v3(1.5e3, 1.5e3, 1.5e3)),
        ],
    );
    b.con(casing_mount, "A", casing_body, "frame");
    b.con(casing_mount, "B", housing, "frame");
    let housing_imu = b.add("sens_imu", "GearboxHousingIMU", 1840.0, 260.0, &[("rate", n(500.0)), ("offset", v3(0.0, 0.22, -0.05))]);
    b.con(housing_imu, "body", casing_body, "frame");

    // Rotating upstream Stage-1 planetary carrier, 3 planet gears & rotor hub coupled to LSS RotorHub shaft
    let plan_body = b.add(
        "body",
        "PlanetaryStage3D",
        1720.0,
        380.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(20.0)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(0.20, 0.5, 0.5)),
            ("pos", v3(-0.52, 0.0, 0.0)),
            ("angvel", v3(ws_in, 0.0, 0.0)),
            ("collide", no()),
        ],
    );
    let mut plan_feats: Vec<(&str, GeomOp)> = vec![
        ("RotorMainShaft", GeomOp::Cylinder { a: pv3([-0.30, 0.0, 0.0]), b: pv3([-0.06, 0.0, 0.0]), radius: pnum(0.085) }),
        ("SunGear", GeomOp::Cylinder { a: pv3([-0.05, 0.0, 0.0]), b: pv3([0.06, 0.0, 0.0]), radius: pnum(0.068) }),
    ];
    for k in 0..3usize {
        let ang = (120.0 * k as f64).to_radians();
        let (py, pz) = (0.128 * ang.cos(), 0.128 * ang.sin());
        plan_feats.push((
            "PlanetGear",
            GeomOp::Cylinder { a: pv3([-0.04, py, pz]), b: pv3([0.05, py, pz]), radius: pnum(0.056) },
        ));
        plan_feats.push((
            "CarrierSpoke",
            GeomOp::Cylinder { a: pv3([-0.06, 0.0, 0.0]), b: pv3([-0.04, py, pz]), radius: pnum(0.022) },
        ));
    }
    b.set_geom(plan_body, cad_union("PlanetaryStage3D", plan_feats));
    b.p.comp_mut(plan_body).unwrap().material = Some("wind_chrome_steel".into());
    let plan_brg = b.add(
        "revolute",
        "PlanetaryCarrierBearing",
        1620.0,
        380.0,
        &[("loc_mode", ch("Absolute")), ("pos", v3(-0.52, 0.0, 0.0)), ("axis", v3(1.0, 0.0, 0.0))],
    );
    b.con(plan_brg, "A", plan_body, "frame");
    b.con(plan_brg, "B", casing_body, "frame");
    let lss_couple = b.add("shaft_body", "LSSCouple", 1620.0, 320.0, &[("axis", v3(1.0, 0.0, 0.0))]);
    b.con(lss_couple, "shaft", rotor_s, "shaft");
    b.con(lss_couple, "body", plan_body, "frame");

    // Downstream wound copper induction generator stator barrel & end-windings mounted to GearboxHousing
    let gen_feats = vec![
        ("GeneratorCore", GeomOp::Cylinder { a: pv3([0.38, 0.0, 0.0]), b: pv3([0.74, 0.0, 0.0]), radius: pnum(0.165) }),
        ("StatorEndTurnL", GeomOp::Torus { center: pv3([0.37, 0.0, 0.0]), axis: pv3([1.0, 0.0, 0.0]), major: pnum(0.132), minor: pnum(0.024) }),
        ("StatorEndTurnR", GeomOp::Torus { center: pv3([0.75, 0.0, 0.0]), axis: pv3([1.0, 0.0, 0.0]), major: pnum(0.132), minor: pnum(0.024) }),
        ("GeneratorFoot", GeomOp::Box { center: pv3([0.56, 0.0, -0.21]), size: pv3([0.34, 0.30, 0.07]), rot_deg: pv3([0.0; 3]) }),
    ];
    let gen_stator = add_casing_body(&mut b, "GeneratorStator3D", 1720.0, 500.0, "generator_copper_coil", cad_union("GeneratorStator3D", gen_feats));
    weld_to(&mut b, "GenStatorMount", gen_stator, housing, 1720.0, 500.0);

    // Rotating crimson emergency brake disc welded to the spinning 1500 rpm HSSRotor3D shaft
    let brake_disc = b.add(
        "body",
        "BrakeDisc",
        1500.0,
        340.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(0.5)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(0.004, 0.002, 0.002)),
            ("pos", v3(0.250, 0.0, 0.0)),
            ("angvel", v3(157.08, 0.0, 0.0)),
            ("collide", no()),
        ],
    );
    let mut disc_feats: Vec<(&str, GeomOp)> = vec![
        ("BrakeRotorDisc", GeomOp::Cylinder { a: pv3([-0.012, 0.0, 0.0]), b: pv3([0.012, 0.0, 0.0]), radius: pnum(0.125) }),
    ];
    for k in 0..6usize {
        let ang = (60.0 * k as f64).to_radians();
        disc_feats.push((
            "VentVaneRib",
            GeomOp::Box {
                center: pv3([0.0, 0.088 * ang.cos(), 0.088 * ang.sin()]),
                size: pv3([0.028, 0.010, 0.036]),
                rot_deg: pv3([60.0 * k as f64, 0.0, 0.0]),
            },
        ));
    }
    b.set_geom(brake_disc, cad_union("BrakeDisc", disc_feats));
    b.p.comp_mut(brake_disc).unwrap().material = Some("wind_brake_crimson".into());
    let disc_weld = b.add("fixed_joint", "BrakeDiscMount", 1430.0, 340.0, &[]);
    b.con(disc_weld, "A", brake_disc, "frame");
    b.con(disc_weld, "B", hss_body, "frame");

    // Stationary twin-piston emergency brake caliper saddle bolted to the gearbox casing
    let caliper_feats = vec![
        ("CaliperSaddle", GeomOp::Box { center: pv3([0.250, 0.0, 0.132]), size: pv3([0.068, 0.095, 0.064]), rot_deg: pv3([0.0; 3]) }),
        ("CaliperPistonL", GeomOp::Cylinder { a: pv3([0.205, 0.0, 0.134]), b: pv3([0.295, 0.0, 0.134]), radius: pnum(0.022) }),
    ];
    let caliper = add_casing_body(&mut b, "BrakeCaliper3D", 1720.0, 620.0, "wind_brake_crimson", cad_union("BrakeCaliper3D", caliper_feats));
    weld_to(&mut b, "CaliperMount", caliper, casing_body, 1720.0, 620.0);
    let sb = b.add("shaft_body", "HSSCouple", 1500.0, 240.0, &[("axis", v3(1.0, 0.0, 0.0))]);

    let make_roller = |b: &mut B, name: &str, x: f64, px: f32| -> u32 {
        b.add(
            "bearing_rolling",
            name,
            px,
            440.0,
            &[
                ("loc_mode", ch("Absolute")),
                ("pos", v3(x, 0.0, 0.0)),
                ("axis", v3(1.0, 0.0, 0.0)),
                ("type", ch("Cylindrical roller")),
                ("z", i(14)),
                ("d", n(0.022)),
                ("dm", n(0.110)),
                ("length", n(0.025)),
                ("clearance", n(0.0)),
                ("E", n(2.08e11)),
                ("nu", n(0.3)),
                ("c_contact", n(1e4)),
                ("cage", yes()),
            ],
        )
    };
    let brg_a = make_roller(&mut b, "RollerBearingA", -0.18, 1280.0);
    let brg_b = make_roller(&mut b, "RollerBearingB", 0.18, 1460.0);

    b.con(sb, "shaft", hss, "shaft");
    b.con(sb, "body", hss_body, "frame");
    b.con(brg_a, "A", hss_body, "frame");
    b.con(brg_a, "B", casing_body, "frame");
    b.con(brg_b, "A", hss_body, "frame");
    b.con(brg_b, "B", casing_body, "frame");

    b.add(
        "ctl_life_bearing",
        "RollerLifeWecMonitor",
        1280.0,
        580.0,
        &[
            ("meas", txt("RollerBearingA | radial force Fr")),
            ("speed_meas", txt("RollerBearingA | speed (rpm)")),
            ("t_skip", n(0.08)),
            ("type", ch("Roller (cylindrical, tapered, spherical)")),
            ("c_dyn", n(85_000.0)),
            ("life_mod", ch("Modified L10m (a1 · a_life)")),
            ("reliability", n(95.0)),
            ("a_life", n(1.0)),
        ],
    );
    b.add(
        "ctl_life_fatigue",
        "GearToothFatigue",
        1480.0,
        580.0,
        &[
            ("meas", txt("WindGenerator | electromagnetic torque")),
            ("scale", n(8.5e6)),
            ("t_skip", n(0.08)),
            ("method", ch("Rainflow + S-N (time history)")),
            ("sn_source", ch("Basquin (σf', b)")),
            ("sf", n(1350e6)),
            ("b", n(-0.085)),
            ("se", n(350e6)),
        ],
    );

    // ------------------------------------------------------------------ Gearbox lube-oil cooling loop (direct stage mesh + generator heat coupling)
    let sump_th = b.add("th_mass", "GearboxThermalMass", 460.0, 440.0, &[("c", n(12_000.0)), ("T0", n(323.15))]);
    let oil_sump = b.add(
        "hyd_tank",
        "OilSump",
        60.0,
        600.0,
        &[("fluid", ch("Dielectric oil")), ("vented", yes()), ("p", n(1.2)), ("v_tank", n(15.0)), ("T0", n(323.15))],
    );
    let lube_pump = b.add(
        "hyd_pump",
        "LubePump",
        260.0,
        600.0,
        &[("speed", fc(1800.0)), ("n_rated", n(2400.0)), ("h0", n(15.0)), ("q_max", n(40.0)), ("q_bep", n(20.0))],
    );
    let oil_jacket = b.add(
        "hyd_cold_plate",
        "GearboxOilCooler",
        460.0,
        600.0,
        &[
            ("mode", ch("Bench (rated conductance)")),
            ("ua", n(450.0)),
            ("q_rated", n(15.0)),
            ("dp_rated", n(10.0)),
            ("T0", n(323.15)),
        ],
    );
    let oil_hx = b.add(
        "hyd_hx",
        "OilAirCooler",
        680.0,
        600.0,
        &[
            ("secondary", ch("Air stream")),
            ("ua", n(650.0)),
            ("share", n(0.25)),
            ("q_rated", n(15.0)),
            ("dp_rated", n(8.0)),
            ("T_air", fc(298.15)),
            ("air_flow", fc(0.8)),
            ("air_rated", n(0.8)),
            ("T0", n(323.15)),
        ],
    );

    b.con(genr, "heat", sump_th, "node");
    b.con(pg, "heat", sump_th, "node");
    b.con(gear2, "heat", sump_th, "node");
    b.con(gear3, "heat", sump_th, "node");
    b.con(oil_jacket, "heat", sump_th, "node");
    b.con(oil_sump, "node", lube_pump, "in");
    b.con(lube_pump, "out", oil_jacket, "in");
    b.con(oil_jacket, "out", oil_hx, "in");
    b.con(oil_hx, "out", oil_sump, "node");

    b.p.cases.cases = vec![
        Case { name: "75% LVRT Grid Voltage Dip (v_rem = 0.25)".into(), active: true },
        Case { name: "Nominal Healthy Grid (v_rem = 1.0)".into(), active: false },
    ];
    b.p.cases.params = vec![CaseParam {
        name: "v_rem".into(),
        unit: "-".into(),
        description: "Remaining positive-sequence grid voltage fraction during t = 0.25–0.45 s".into(),
        values: vec![0.25, 1.0],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0, 0.0, -9.81];
    s.t_end = 0.7;
    s.dt = 2e-4;
    s.out_dt = 2e-3;
    b.p
}
