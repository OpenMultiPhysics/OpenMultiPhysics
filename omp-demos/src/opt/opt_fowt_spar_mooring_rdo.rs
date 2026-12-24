use crate::prelude::*;
use omp_core::materials::{MaterialAppearance, find_builtin_material};
use omp_core::opt::schema::{
    CmpOp, Constraint, CorrelationSpec, DesignVar, Distribution, DoeSampler, McOutputSpec, McSampler, McSettings,
    McSetup, Objective, OptGoal, OptMethod, OptSettings, OptSetup, SurrogateConfig, SurrogateKind, UncertainVar,
    VarKind,
};

/// 5 MW floating offshore wind turbine on a spar buoy: how much keel ballast, mooring stiffness and pitch damping keep
/// it upright in an uncertain sea? (`Project::opt` with `rdo_sigma_weight: 2.0`, `Project::mc` Sobol / PCE study.)
///
/// Platform data of the public OC3 spar (J. Jonkman, NREL/TP-500-47535, 2010): 120 m draft, diameters 9.4 m below
/// -12 m and 6.5 m at the waterline, platform mass 7.466e6 kg centred at z = -89.9 m, centre of buoyancy -62.07 m.
/// The spar is stable through its ballast: with tower (3.0e5 kg), nacelle (2.4e5 kg) and rotor (1.1e5 kg) the
/// system centre of gravity is at -77.1 m, 15.0 m below the buoyancy force, so `K55 = W BG = 1.20 GN m/rad`
/// (the 6.5 m waterplane adds below 0.1 %). The buoyancy force equals the total weight; extra keel ballast
/// (`ballast_mass`, at z = -115 m) lowers the centre of gravity and is balanced by the same extra buoyancy: it stands
/// for a larger hull, 1 m^3 per 1025 kg, whose own mass, added water mass and waterplane are not adapted.
///
/// Hand checks without ballast at rated wind (thrust about 815 kN at z = 90 m, mooring reaction at z = -70 m):
/// static pitch `815e3 * 160 / 1.20e9 = 0.109 rad = 6.2 deg`, static surge `815 / (2 * 45) = 9.1 m`.
/// The nominal run (100 s, HHT, dt = 0.02 s) gives a peak pitch of 7.7 deg, peak surge 12.7 m and a peak upwind line
/// tension of 1.11 MN. The optimum of the robust problem (mean + 2 sigma over wind and wave scatter) is about
/// 2.6e6 kg of ballast with 54 kN/m lines; the same point run at the nominal sea state peaks at 4.1 deg.
pub fn build() -> Project {
    let mut b = B::new(
        "Floating offshore wind spar and mooring - robust design optimization under wave uncertainty",
        "How much keel ballast, mooring stiffness and pitch damping does a 5 MW spar-buoy wind turbine need to \
stay within a 5 deg pitch limit in an uncertain sea? The model has the spar (public OC3 platform data: draft 120 m, \
7.466 kt centred at -89.9 m), a keel ballast, tower, nacelle and spinning rotor moving in surge, heave and pitch, \
two opposing linear mooring springs at -70 m, heave stiffness, buoyancy at -62.07 m, a 5 MW rotor aerodynamics \
block and a regular wave (H = 4 m, T = 10 s). The wind steps from 0 to 11.4 m/s in 2 s, a severe gust. Run for \
100 s with dt = 0.02 s. The spar stays upright because its ballast holds the centre of gravity (-77.1 m) 15 m \
below the centre of buoyancy: K55 = W BG = 1.20 GN m/rad.\n\n\
Without extra ballast the design is too soft: peak pitch 7.7 deg (static hand value 815 kN x 160 m / K55 = \
6.2 deg plus overshoot), peak surge 12.7 m, upwind line tension 1.11 MN.\n\n\
Robust design optimization (Bayesian optimization, 30 designs, mean + 2 sigma over 6 samples of wind speed \
N(11.4, 0.6) m/s and wave amplitude N(2.0, 0.35) m, correlation 0.55) chooses the keel ballast (0 to 4e6 kg), the \
stiffness of each mooring line (25 to 90 kN/m) and the pitch damping (5e7 to 6e8 N m s/rad) to minimise peak pitch \
plus nacelle acceleration plus the price of the three, with peak pitch <= 5 deg, upwind tension <= 1.6 MN and peak \
surge <= 15 m. Result: about 2.6e6 kg of ballast and 54 kN/m lines, with pitch and surge limits active; damping \
trades almost one for one against ballast, so several designs cost the same within 0.5 %.\n\n\
Limits: the OC3 hull itself could not float this ballast. Its weight is balanced by extra buoyancy, that is, by a \
hull with about 2500 m^3 (a third) more displacement, whose steel mass, added water mass and waterplane are not \
adapted. Read the result as the trade between ballast, mooring and damping, not as a hull design. The mooring is a \
pair of linear springs, not a catenary.",
    );

    b.note(
        40.0,
        -60.0,
        "Left: seabed, planar guide, heave stiffness, pitch damping and moorings | Center: keel ballast, spar, tower, \
nacelle | Right: rotor aerodynamics and drivetrain",
    );

    // ------------------------------------------------------------------ Vivid offshore PBR materials
    let mut mat_spar = find_builtin_material("steel_s355").expect("builtin steel_s355");
    mat_spar.id = "fowt_safety_yellow_spar".into();
    mat_spar.name = "Offshore Safety-Yellow Marine Steel".into();
    mat_spar.color = [244, 196, 28, 255];
    mat_spar.appearance = Some(MaterialAppearance {
        color: [244, 196, 28, 255],
        metallic: 0.15,
        roughness: 0.42,
        opacity: 1.0,
        ..Default::default()
    });

    let mut mat_tower = find_builtin_material("steel_s355").expect("builtin steel_s355");
    mat_tower.id = "fowt_white_tubular_tower".into();
    mat_tower.name = "Offshore White Coated Tubular Tower".into();
    mat_tower.color = [242, 245, 248, 255];
    mat_tower.appearance = Some(MaterialAppearance {
        color: [242, 245, 248, 255],
        metallic: 0.25,
        roughness: 0.35,
        opacity: 1.0,
        ..Default::default()
    });

    let mut mat_nacelle = find_builtin_material("abs").expect("builtin abs");
    mat_nacelle.id = "fowt_aerodynamic_nacelle".into();
    mat_nacelle.name = "Aerodynamic Composite Nacelle & Rotor".into();
    mat_nacelle.color = [224, 232, 240, 255];
    mat_nacelle.appearance = Some(MaterialAppearance {
        color: [224, 232, 240, 255],
        metallic: 0.18,
        roughness: 0.30,
        opacity: 1.0,
        ..Default::default()
    });

    let mut mat_ballast = find_builtin_material("steel_s355").expect("builtin steel_s355");
    mat_ballast.id = "fowt_keel_ballast".into();
    mat_ballast.name = "Dark Keel Ballast".into();
    mat_ballast.color = [70, 74, 80, 255];
    mat_ballast.appearance = Some(MaterialAppearance {
        color: [70, 74, 80, 255],
        metallic: 0.15,
        roughness: 0.55,
        opacity: 1.0,
        ..Default::default()
    });

    let mut mat_sea = find_builtin_material("abs").expect("builtin abs");
    mat_sea.id = "fowt_sea_surface".into();
    mat_sea.name = "Still-Water Surface".into();
    mat_sea.color = [40, 120, 190, 90];
    mat_sea.appearance = Some(MaterialAppearance {
        color: [40, 120, 190, 90],
        metallic: 0.1,
        roughness: 0.15,
        opacity: 0.35,
        ..Default::default()
    });

    for m in [&mat_spar, &mat_tower, &mat_nacelle, &mat_ballast, &mat_sea] {
        b.p.materials.push(m.clone());
    }

    // ------------------------------------------------------------------ 3D floating spar + tower + nacelle assembly
    let g = 9.81;
    let m_spar = 7.466e6;
    let m_tower = 3.00e5;
    let m_nacelle = 2.40e5;
    let m_rotor = 1.10e5;
    let m_total = m_spar + m_tower + m_nacelle + m_rotor;
    let w_total = m_total * g; // buoyancy balances the weight
    let z_spar = -89.9;
    let z_cg = -77.1;
    let z_buoy = -62.07;

    let seabed = b.add("ground", "Seabed", 60.0, 260.0, &[]);

    let spar = b.add(
        "body",
        "SparBuoy",
        430.0,
        220.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("com", v3(0.0, 0.0, 0.0)),
            ("mass", n(m_spar)),
            ("inertia", v3(4.229e9, 4.229e9, 1.642e8)),
            ("pos", v3(0.0, 0.0, z_spar)),
        ],
    );
    b.set_geom(
        spar,
        GeometryAsset {
            name: "SparBuoy".into(),
            dim: GeomDim::D3,
            features: vec![
                // Lower hull, 9.4 m diameter, world z = -120 .. -12 m (local about the mass centre at -89.9 m)
                geom_union(GeomOp::Cylinder { a: pv3([0.0, 0.0, -30.1]), b: pv3([0.0, 0.0, 77.9]), radius: pnum(4.7) }),
                // Tapered transition, world z = -12 .. -4 m
                geom_union(GeomOp::Cone {
                    a: pv3([0.0, 0.0, 77.9]),
                    b: pv3([0.0, 0.0, 85.9]),
                    ra: pnum(4.7),
                    rb: pnum(3.25),
                }),
                // Waterline column, 6.5 m diameter, world z = -4 .. +10 m
                geom_union(GeomOp::Cylinder { a: pv3([0.0, 0.0, 85.9]), b: pv3([0.0, 0.0, 99.9]), radius: pnum(3.25) }),
            ],
            ..Default::default()
        },
    );
    if let Some(c) = b.p.comp_mut(spar) {
        c.material = Some(mat_spar.id.clone());
    }

    let tower = b.add(
        "body",
        "Tower",
        640.0,
        220.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("com", v3(0.0, 0.0, 0.0)),
            ("mass", n(m_tower)),
            ("inertia", v3(1.6e8, 1.6e8, 3.0e6)),
            ("pos", v3(0.0, 0.0, 48.0)),
        ],
    );
    b.set_geom(
        tower,
        cone_asset("Tower", [0.0, 0.0, -38.0], [0.0, 0.0, 42.0], 3.25, 1.95),
    );
    if let Some(c) = b.p.comp_mut(tower) {
        c.material = Some(mat_tower.id.clone());
    }

    let nacelle = b.add(
        "body",
        "Nacelle",
        850.0,
        220.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("com", v3(0.0, 0.0, 0.0)),
            ("mass", n(m_nacelle)),
            ("inertia", v3(2.0e7, 2.0e7, 1.5e7)),
            ("pos", v3(0.0, 0.0, 90.0)),
        ],
    );
    b.set_geom(
        nacelle,
        GeometryAsset {
            name: "Nacelle".into(),
            dim: GeomDim::D3,
            features: vec![
                // Aerodynamic nacelle housing
                geom_union(GeomOp::Box {
                    center: pv3([1.5, 0.0, 0.0]),
                    size: pv3([14.0, 5.2, 5.2]),
                    rot_deg: pv3([0.0; 3]),
                }),
            ],
            ..Default::default()
        },
    );
    if let Some(c) = b.p.comp_mut(nacelle) {
        c.material = Some(mat_nacelle.id.clone());
    }

    // Separate spinning 3-blade rotor hub body mounted to Nacelle via MainBearing revolute joint
    let rotor_body = b.add(
        "body",
        "RotorHubBlades",
        1040.0,
        340.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("com", v3(0.0, 0.0, 0.0)),
            ("mass", n(m_rotor)),
            ("inertia", v3(3.5e7, 2.0e7, 2.0e7)),
            ("pos", v3(-6.5, 0.0, 90.0)),
            ("angvel", v3(1.267, 0.0, 0.0)),
        ],
    );
    b.set_geom(
        rotor_body,
        GeometryAsset {
            name: "RotorHubBlades".into(),
            dim: GeomDim::D3,
            features: vec![
                // Upwind spinner nosecone (local coordinates about hub at x = -6.5 m)
                geom_union(GeomOp::Cone {
                    a: pv3([1.0, 0.0, 0.0]),
                    b: pv3([-3.5, 0.0, 0.0]),
                    ra: pnum(2.3),
                    rb: pnum(0.35),
                }),
                // 3 stylized 61.5 m rotor blades (120 deg spacing in YZ plane)
                geom_union(GeomOp::Cone {
                    a: pv3([0.0, 0.0, 2.0]),
                    b: pv3([0.0, 0.0, 62.0]),
                    ra: pnum(2.2),
                    rb: pnum(0.5),
                }),
                geom_union(GeomOp::Cone {
                    a: pv3([0.0, 1.73, -1.0]),
                    b: pv3([0.0, 53.7, -31.0]),
                    ra: pnum(2.2),
                    rb: pnum(0.5),
                }),
                geom_union(GeomOp::Cone {
                    a: pv3([0.0, -1.73, -1.0]),
                    b: pv3([0.0, -53.7, -31.0]),
                    ra: pnum(2.2),
                    rb: pnum(0.5),
                }),
            ],
            ..Default::default()
        },
    );
    if let Some(c) = b.p.comp_mut(rotor_body) {
        c.material = Some(mat_nacelle.id.clone());
    }

    // Extra ballast at the keel (design variable); 1 kg keeps the body valid at zero ballast
    let ballast = b.add(
        "body",
        "KeelBallast",
        430.0,
        560.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("com", v3(0.0, 0.0, 0.0)),
            ("mass", Value::Param("1.0 + ballast_mass".into())),
            ("inertia", v3(5.0e6, 5.0e6, 8.0e6)),
            ("pos", v3(0.0, 0.0, -115.0)),
        ],
    );
    b.set_geom(ballast, cyl_asset("KeelBallast", [0.0, 0.0, -5.0], [0.0, 0.0, 5.0], 4.9));
    if let Some(c) = b.p.comp_mut(ballast) {
        c.material = Some(mat_ballast.id.clone());
    }

    // Still-water level, drawn only
    let sea = b.add(
        "body",
        "SeaSurface",
        60.0,
        60.0,
        &[("fixed", yes()), ("collide", no()), ("mass", n(1.0))],
    );
    b.set_geom(sea, box_asset("SeaSurface", [0.0; 3], [240.0, 160.0, 0.4], [0.0; 3]));
    if let Some(c) = b.p.comp_mut(sea) {
        c.material = Some(mat_sea.id.clone());
    }

    // Rigid structural welds: SparBuoy <-> Tower <-> Nacelle, plus MainBearing revolute to RotorHubBlades
    let weld_twr = b.add("fixed_joint", "TowerWeld", 535.0, 120.0, &[("pos", v3(0.0, 0.0, 10.0))]);
    let weld_nac = b.add("fixed_joint", "NacelleWeld", 745.0, 120.0, &[("pos", v3(0.0, 0.0, 90.0))]);
    let main_brg = b.add(
        "revolute",
        "MainBearing",
        945.0,
        340.0,
        &[("loc_mode", ch("Absolute")), ("pos", v3(-6.5, 0.0, 90.0)), ("axis", v3(1.0, 0.0, 0.0))],
    );
    let weld_keel = b.add("fixed_joint", "KeelWeld", 535.0, 560.0, &[("pos", v3(0.0, 0.0, -115.0))]);
    b.con(weld_keel, "A", spar, "frame");
    b.con(weld_keel, "B", ballast, "frame");
    b.con(weld_twr, "A", spar, "frame");
    b.con(weld_twr, "B", tower, "frame");
    b.con(weld_nac, "A", tower, "frame");
    b.con(weld_nac, "B", nacelle, "frame");
    b.con(main_brg, "A", rotor_body, "frame");
    b.con(main_brg, "B", nacelle, "frame");

    // ------------------------------------------------------------------ Hydrodynamic added mass, restoring & moorings
    let added_mass = b.add(
        "hydro_added_mass",
        "HydroAddedMass",
        430.0,
        60.0,
        &[("m", v3(6.0e6, 6.0e6, 2.5e5)), ("j", v3(4.0e9, 4.0e9, 0.0)), ("frame", ch("Body"))],
    );
    b.con(added_mass, "body", spar, "frame");

    // Constrain floater motion cleanly to the XZ surge-heave-pitch plane
    let planar = b.add(
        "planar",
        "SurgeHeavePitchPlane",
        240.0,
        80.0,
        &[("pos", v3(0.0, 0.0, z_cg)), ("axis", v3(0.0, 1.0, 0.0))],
    );
    b.con(planar, "A", spar, "frame");
    b.con(planar, "B", seabed, "frame");

    // Vertical hydrostatic waterplane stiffness K_33 = rho*g*pi*3.25^2 = 3.337e5 N/m + tunable heave damping
    let heave = b.add(
        "tsda",
        "HydrostaticHeave",
        240.0,
        180.0,
        &[
            ("pa", v3(0.0, 0.0, -90.0)),
            ("pb", v3(0.0, 0.0, -55.0)),
            ("l0", n(35.0)),
            ("k", n(3.337e5)),
            ("c", n(4.0e5)),
        ],
    );
    b.con(heave, "A", seabed, "frame");
    b.con(heave, "B", spar, "frame");

    // Platform pitch damping (damping plates, tuned mass). The restoring moment needs no spring: it comes from
    // gravity below the buoyancy force.
    let pitch_c = b.add(
        "rsda",
        "PitchDamping",
        240.0,
        280.0,
        &[
            ("pos", v3(0.0, 0.0, z_cg)),
            ("axis", v3(0.0, 1.0, 0.0)),
            ("k", n(0.0)),
            ("c", Value::Param("pitch_damping".into())),
        ],
    );
    b.con(pitch_c, "A", seabed, "frame");
    b.con(pitch_c, "B", spar, "frame");

    // Opposing fairlead mooring springs at z = -70 m (10 m pretension -> T0 = 10 * mooring_k)
    let moor_up = b.add(
        "tsda",
        "MooringUpwind",
        240.0,
        380.0,
        &[
            ("pa", v3(-200.0, 0.0, -70.0)),
            ("pb", v3(-4.7, 0.0, -70.0)),
            ("l0", n(185.3)),
            ("k", Value::Param("mooring_k".into())),
            ("c", n(1.5e4)),
        ],
    );
    let moor_dn = b.add(
        "tsda",
        "MooringDownwind",
        240.0,
        480.0,
        &[
            ("pa", v3(200.0, 0.0, -70.0)),
            ("pb", v3(4.7, 0.0, -70.0)),
            ("l0", n(185.3)),
            ("k", Value::Param("mooring_k".into())),
            ("c", n(1.5e4)),
        ],
    );
    b.con(moor_up, "A", seabed, "frame");
    b.con(moor_up, "B", spar, "frame");
    b.con(moor_dn, "A", seabed, "frame");
    b.con(moor_dn, "B", spar, "frame");

    // ------------------------------------------------------------------ Static buoyancy + uncertain wind & wave loads
    let buoy = b.add(
        "force",
        "BuoyancyForce",
        430.0,
        370.0,
        &[
            ("type", ch("Force")),
            ("mode", ch("Direction × f(t)")),
            ("dir", v3(0.0, 0.0, 1.0)),
            ("fn", fc(w_total)),
            ("point", v3(0.0, 0.0, z_buoy)),
            ("local", no()),
        ],
    );
    // the hull carries the extra keel ballast with the same extra buoyancy
    if let Some(c) = b.p.components.iter_mut().find(|c| c.id == buoy) {
        c.fn_exprs.insert("fn.const.v".into(), format!("({:.1} + ballast_mass) * {g}", m_total + 1.0));
    }
    let wave_heave = b.add(
        "force",
        "WaveHeaveForce",
        430.0,
        470.0,
        &[
            ("type", ch("Force")),
            ("mode", ch("Direction × f(t)")),
            ("dir", v3(0.0, 0.0, 1.0)),
            ("fn", f(FnSpec::Sine { amp: 1.2e6, freq: 0.10, phase: 0.5, offset: 0.0 })),
            ("point", v3(0.0, 0.0, -55.0)),
            ("local", no()),
        ],
    );
    if let Some(c) = b.p.components.iter_mut().find(|c| c.id == wave_heave) {
        c.fn_exprs.insert("fn.sine.amp".into(), "wave_amp * 6.0e5".into());
    }

    let wave_pitch = b.add(
        "force",
        "WavePitchMoment",
        640.0,
        370.0,
        &[
            ("type", ch("Moment")),
            ("mode", ch("Direction × f(t)")),
            ("dir", v3(0.0, 1.0, 0.0)),
            ("fn", f(FnSpec::Sine { amp: 2.8e7, freq: 0.10, phase: 0.0, offset: 0.0 })),
            ("local", no()),
        ],
    );
    if let Some(c) = b.p.components.iter_mut().find(|c| c.id == wave_pitch) {
        c.fn_exprs.insert("fn.sine.amp".into(), "wave_amp * 1.4e7".into());
    }

    let wind_rotor = b.add(
        "wind_rotor",
        "WindRotor5MW",
        1040.0,
        220.0,
        &[
            ("radius", n(63.0)),
            ("rho", n(1.225)),
            ("wind_speed", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 2.0, y1: 11.4 })),
            ("axis", v3(1.0, 0.0, 0.0)),
            ("pitch", n(0.0)),
            ("hub_offset", v3(-6.5, 0.0, 0.0)),
            ("v_cut_in", n(0.0)),
        ],
    );
    if let Some(c) = b.p.components.iter_mut().find(|c| c.id == wind_rotor) {
        c.fn_exprs.insert("wind_speed.step.y1".into(), "wind_speed".into());
    }

    b.con(buoy, "to", spar, "frame");
    b.con(wave_heave, "to", spar, "frame");
    b.con(wave_pitch, "to", spar, "frame");
    b.con(wind_rotor, "nacelle", nacelle, "frame");

    // ------------------------------------------------------------------ 0D 5 MW nacelle rotor-generator shaft lane
    // RotorHubBlades already carries I_xx = 3.5e7 kg*m^2; couple RotorShaft to RotorHubBlades via RotorCoupling.
    let rotor_sh = b.add(
        "shaft",
        "RotorShaft",
        850.0,
        450.0,
        &[("inertia", n(1.0e5)), ("speed0", n(1.267))],
    );
    let rotor_cpl = b.add(
        "shaft_body",
        "RotorCoupling",
        1040.0,
        410.0,
        &[("axis", v3(1.0, 0.0, 0.0))],
    );
    let gen_damp = b.add(
        "torsion_spring",
        "GeneratorLoad",
        1040.0,
        500.0,
        &[("k", n(0.0)), ("c", n(3.3e6))],
    );
    let sh_gnd = b.add("shaft_ground", "NacelleStator", 1200.0, 500.0, &[]);
    b.con(rotor_cpl, "shaft", rotor_sh, "shaft");
    b.con(rotor_cpl, "body", rotor_body, "frame");
    b.con(wind_rotor, "shaft", rotor_sh, "shaft");
    b.con(gen_damp, "A", rotor_sh, "shaft");
    b.con(gen_damp, "B", sh_gnd, "shaft");

    // ------------------------------------------------------------------ Case Setup parameters (3 design + 2 uncertain)
    b.p.cases.cases = vec![Case::new("Rated wind 11.4 m/s, regular wave H = 4 m, T = 10 s")];
    b.p.cases.params = vec![
        CaseParam {
            name: "ballast_mass".into(),
            unit: "kg".into(),
            description: "extra ballast at the keel".into(),
            values: vec![0.0],
        },
        CaseParam {
            name: "mooring_k".into(),
            unit: "N/m".into(),
            description: "mooring spring stiffness (each of the two opposing linear springs)".into(),
            values: vec![4.5e4],
        },
        CaseParam {
            name: "pitch_damping".into(),
            unit: "N·m·s/rad".into(),
            description: "platform pitch damping".into(),
            values: vec![1.5e8],
        },
        CaseParam {
            name: "wind_speed".into(),
            unit: "m/s".into(),
            description: "hub-height inflow wind speed (uncertain metocean load driving WindRotor5MW)".into(),
            values: vec![11.4],
        },
        CaseParam {
            name: "wave_amp".into(),
            unit: "m".into(),
            description: "amplitude of the regular wave of period 10 s (uncertain sea state)".into(),
            values: vec![2.0],
        },
    ];

    let pitch_expr = "max(\"SparBuoy.orientation pitch (Y)\")";
    let nac_acc_expr = "rms(\"Nacelle.acceleration x\", 40.0, 100.0)";
    let surge_expr = "max(\"SparBuoy.position x\")";
    let tension_expr = "max(abs(max(\"MooringUpwind.force\")), abs(min(\"MooringUpwind.force\")))";

    // ------------------------------------------------------------------ Robust Design Optimization (mean + 2*sigma)
    b.p.opt = Some(OptSetup {
        vars: vec![
            DesignVar {
                param: "ballast_mass".into(),
                kind: VarKind::Continuous { lo: 0.0, hi: 4.0e6, log_scale: false },
                unit: "kg".into(),
                initial: Some(0.0),
            },
            DesignVar {
                param: "mooring_k".into(),
                kind: VarKind::Continuous { lo: 2.5e4, hi: 9.0e4, log_scale: false },
                unit: "N/m".into(),
                initial: Some(4.5e4),
            },
            DesignVar {
                param: "pitch_damping".into(),
                kind: VarKind::Continuous { lo: 5.0e7, hi: 6.0e8, log_scale: false },
                unit: "N·m·s/rad".into(),
                initial: Some(1.5e8),
            },
        ],
        objectives: vec![Objective {
            name: "Robust motion + price of ballast, mooring and damping".into(),
            expr: format!(
                "{pitch_expr} + 2.5 * {nac_acc_expr} + 2.0 * ballast_mass / 1.0e6 + 0.5 * pitch_damping / 5.0e8 \
                 + 0.5 * mooring_k / 5.0e4"
            ),
            goal: OptGoal::Minimize,
            weight: 1.0,
            unit: String::new(),
        }],
        constraints: vec![
            Constraint {
                name: "Peak platform pitch <= 5.0 deg".into(),
                expr: pitch_expr.into(),
                op: CmpOp::Le,
                limit: 5.0,
                tol: 0.0,
            },
            Constraint {
                name: "Upwind fairlead tension <= 1.6 MN".into(),
                expr: tension_expr.into(),
                op: CmpOp::Le,
                limit: 1.6e6,
                tol: 0.0,
            },
            Constraint {
                name: "Peak surge <= 15 m".into(),
                expr: surge_expr.into(),
                op: CmpOp::Le,
                limit: 15.0,
                tol: 0.0,
            },
        ],
        settings: OptSettings {
            method: OptMethod::BayesianOpt,
            doe_sampler: DoeSampler::MaximinLhs,
            doe_samples: 8,
            max_evals: 30,
            seed: 42,
            rdo_sigma_weight: 2.0,
            rdo_samples: 6,
            surrogate: SurrogateConfig { kind: SurrogateKind::GpMatern52, ..Default::default() },
            ..Default::default()
        },
    });

    // ------------------------------------------------------------------ Correlated Metocean Monte Carlo UQ (feeds RDO)
    b.p.mc = Some(McSetup {
        vars: vec![
            UncertainVar {
                param: "wind_speed".into(),
                unit: "m/s".into(),
                dist: Distribution::Normal { mean: 11.4, std: 0.6 },
            },
            UncertainVar {
                param: "wave_amp".into(),
                unit: "m".into(),
                dist: Distribution::Normal { mean: 2.0, std: 0.35 },
            },
        ],
        correlations: CorrelationSpec {
            pairs: vec![("wind_speed".into(), "wave_amp".into(), 0.55)],
        },
        outputs: vec![
            McOutputSpec {
                name: "Peak platform pitch".into(),
                expr: pitch_expr.into(),
                unit: "deg".into(),
                lsl: None,
                usl: Some(5.0),
            },
            McOutputSpec {
                name: "Nacelle fore-aft RMS acceleration".into(),
                expr: nac_acc_expr.into(),
                unit: "m/s²".into(),
                lsl: None,
                usl: Some(1.5),
            },
            McOutputSpec {
                name: "Peak upwind fairlead tension".into(),
                expr: tension_expr.into(),
                unit: "N".into(),
                lsl: None,
                usl: Some(1.6e6),
            },
        ],
        constraints: vec![
            Constraint {
                name: "Peak platform pitch <= 5.0 deg".into(),
                expr: pitch_expr.into(),
                op: CmpOp::Le,
                limit: 5.0,
                tol: 0.0,
            },
            Constraint {
                name: "Upwind fairlead tension <= 1.6 MN".into(),
                expr: tension_expr.into(),
                op: CmpOp::Le,
                limit: 1.6e6,
                tol: 0.0,
            },
        ],
        settings: McSettings {
            sampler: McSampler::Sobol,
            n_samples: 64,
            seed: 42,
            use_surrogate: true,
            surrogate_train_samples: 24,
            surrogate_kind: SurrogateKind::Pce,
            compute_sobol: true,
            tracked_channels: vec![
                "SparBuoy.orientation pitch (Y)".into(),
                "Nacelle.acceleration x".into(),
            ],
            ..Default::default()
        },
    });

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0, 0.0, -g];
    s.t_end = 100.0;
    s.dt = 0.02;
    s.out_dt = 0.1;
    b.p
}
