//! 2D ground-effect formula car aero-suspension co-design: live 2D LBM (D2Q9) CFD-FSI optimization
//! varying underfloor Venturi throat, rear diffuser angle, front/rear wing geometry, and suspension
//! to minimize high-speed porpoising across 150–350 km/h while maximizing downforce.
use crate::prelude::*;
use omp_core::cfd::defs::{BCS, BODY_SOURCES, COMPRESSIBILITY_MODES, COUPLINGS, FSI_MODES};
use omp_core::materials::{MaterialAppearance, find_builtin_material};
use omp_core::opt::schema::{
    CmpOp, Constraint, DesignVar, DoeSampler, Objective, OptGoal, OptMethod, OptSettings, OptSetup, SurrogateConfig,
    SurrogateKind, VarKind,
};

// 2D x-y plane convention (matching D2Q9 `omp-lbm`):
// - +X points rearward (airflow dir = [+1, 0, 0] left-to-right; car nose on LEFT at x = -2.65 m,
//   rear wing on RIGHT at x = +2.05 m).
// - +Y points vertically UP (solid ground plane at y = 0.0, gravity = [0, -9.81, 0]).
// - Pitch is rotation about +Z (positive rz tilts nose DOWN -> positive nose-down rake!).
// - Effective aerodynamic span `depth = 1.50 m`.
// - Total car mass m = 798 kg, pitch inertia I_zz = 1180 kg*m^2, wheelbase L = 3.60 m
//   (front axle x_f = -1.944 m, rear axle x_r = +1.656 m -> 46% F / 54% R static weight balance).
const M_CAR: f64 = 798.0;
const I_ZZ: f64 = 1180.0;
const G: f64 = 9.81;
const X_F: f64 = -1.944;
const X_R: f64 = 1.656;
const X_PROBE_F: f64 = -1.35;
const X_PROBE_R: f64 = 1.35;
const Y_FLOOR_LOCAL: f64 = -0.320;

const W_F: f64 = 0.46 * M_CAR * G;
const W_R: f64 = 0.54 * M_CAR * G;

fn pexpr(s: impl Into<String>) -> ParamNum {
    ParamNum::Expr(s.into())
}

/// Parametric 2D inverted cambered airfoil polygon in Chassis's local (X rearward, Y up) frame.
/// Leading edge faces LEFT (-X, into oncoming +X flow); positive `aoa_param` [deg] tilts trailing
/// edge (+X) UP (+Y), generating negative lift (aerodynamic downforce) along -Y.
fn parametric_inverted_wing_2d(
    name: &str,
    x_qc: f64,
    y_qc_expr: &str,
    chord: f64,
    camber: f64,
    thick: f64,
    aoa_param: &str,
) -> GeometryAsset {
    let n = 8usize;
    let mut pts: Vec<[ParamNum; 2]> = Vec::with_capacity(2 * n);
    let sample = |t: f64, upper: bool| -> [ParamNum; 2] {
        let yt = 5.0 * thick * (0.2969 * t.sqrt() - 0.1260 * t - 0.3516 * t * t + 0.2843 * t.powi(3) - 0.1036 * t.powi(4));
        // Inverted camber: negative y camber line peaking at 40% chord
        let yc = -4.0 * camber * t * (1.0 - t);
        // LE at -0.25*c, TE at +0.75*c
        let dx = (t - 0.25) * chord;
        let dy = (yc + if upper { yt } else { -yt }) * chord;
        // Positive aoa_param [deg -> auto-converted to rad by expr engine] rotates CCW in (X, Y)
        // -> lifts TE (+X) UP (+Y) for aerodynamic downforce (-Y)!
        let px = format!("{x_qc:.4} + ({dx:.5}) * cos({aoa_param}) - ({dy:.5}) * sin({aoa_param})");
        let py = format!("({y_qc_expr}) + ({dx:.5}) * sin({aoa_param}) + ({dy:.5}) * cos({aoa_param})");
        [pexpr(px), pexpr(py)]
    };
    for i in 0..=n {
        let t = 0.5 * (1.0 - (std::f64::consts::PI * i as f64 / n as f64).cos());
        pts.push(sample(t, true));
    }
    for i in (1..n).rev() {
        let t = 0.5 * (1.0 - (std::f64::consts::PI * i as f64 / n as f64).cos());
        pts.push(sample(t, false));
    }
    GeometryAsset {
        name: name.into(),
        dim: GeomDim::D2,
        features: vec![geom_union(GeomOp::Polygon { pts })],
        ..Default::default()
    }
}

/// Parametric 2D side-profile of the formula car inverted-camber ground-effect Venturi floor:
/// short rounded Venturi inlet lip (x = -1.45 m, no downward snowplow ramp) + morphing throat
/// (`throat_drop`) + morphing rear diffuser ramp (`diffuser_deg`) + upswept downwash upper deck.
fn parametric_underbody_2d() -> GeometryAsset {
    // Nose faces LEFT (-X), tail faces RIGHT (+X), UP is +Y.
    // Venturi throat at x ∈ [-0.85, +0.35] drops to y = -0.285 - throat_drop;
    // rear diffuser ramps upward from x = +0.35 to x = +1.68 at angle `diffuser_deg` (auto-converted to rad).
    let pts: Vec<[ParamNum; 2]> = vec![
        // Smooth upswept downwash upper deck (positive pressure on top -> pure downforce!)
        pv2([-1.45, -0.200]),
        pv2([-0.85, -0.155]),
        pv2([0.35, -0.075]),
        pv2([1.68, 0.260]),
        // Parametric rear diffuser exit height driven by `throat_drop` & `diffuser_deg`
        [pnum(1.68), pexpr("min(0.20, -0.285 - throat_drop + 1.33 * tan(diffuser_deg))")],
        [pnum(1.00), pexpr("min(0.06, -0.285 - throat_drop + 0.65 * tan(diffuser_deg))")],
        // Venturi throat kick-line & flat suction belly
        [pnum(0.35), pexpr("-0.285 - throat_drop")],
        [pnum(-0.85), pexpr("-0.290 - throat_drop")],
        // Short curved Venturi inlet mouth
        pv2([-1.42, -0.245]),
    ];
    GeometryAsset {
        name: "FormulaUnderbody2D".into(),
        dim: GeomDim::D2,
        features: vec![geom_union(GeomOp::Polygon { pts })],
        ..Default::default()
    }
}

/// 2D visual upper-body silhouette for the Chassis rigid body (sits cleanly above the morphing
/// Venturi floor/diffuser & wings so the LBM aero geometries remain unobstructed in the viewer).
fn chassis_visual_3d() -> GeometryAsset {
    use omp_core::geom::ExtrudeTarget;
    let profile_pts: Vec<[ParamNum; 2]> = [
        [-2.00, -0.05],
        [-1.35, 0.08],
        [-0.55, 0.22],
        [-0.15, 0.22],
        [0.08, 0.56],
        [0.52, 0.54],
        [1.25, 0.36],
        [1.70, 0.27],
        [1.68, 0.25],
        [0.35, -0.07],
        [-0.85, -0.14],
        [-1.45, -0.18],
    ]
    .iter()
    .map(|&[x, y]| pv2([x, y]))
    .collect();
    GeometryAsset {
        name: "Chassis2DVis".into(),
        dim: GeomDim::D3,
        features: vec![geom_union(GeomOp::Extrude2D {
            profile: Box::new(ExtrudeTarget::Inline {
                features: vec![geom_union(GeomOp::Polygon { pts: profile_pts })],
            }),
            origin: pv3([0.0, 0.0, -0.04]),
            rot_deg: pv3([0.0, 0.0, 0.0]),
            dir: pv3([0.0, 0.0, 0.08]),
        })],
        ..Default::default()
    }
}

/// 2D ground-effect formula car LBM CFD-FSI aerodynamic geometry + suspension optimization.
///
/// Directly optimizes BOTH the morphing 2D aerodynamic surfaces immersed in the D2Q9 LBM wind tunnel
/// (`throat_drop`, `diffuser_deg`, `fw_aoa`, `fw_y`, `rw_aoa`) AND the ride-height/suspension setup
/// (`h_f0`, `h_r0`, `k_susp`, `c_susp`) to minimize porpoising acceleration RMS across 150–350 km/h
/// while maintaining strong LBM aerodynamic downforce and safe floor clearance.
pub fn build() -> Project {
    let mut b = B::new(
        "Ground-effect formula car (2D LBM) - floor, wing & suspension optimization against porpoising",
        "A 2D pitch-heave ground-effect formula race car (D2Q9 `omp-lbm`, effective span 1.50 m, m = 798 kg, \
         I_zz = 1180 kg·m², wheelbase L = 3.60 m, solid ground plane at y = 0) sweeps from 150 to 350 km/h \
         (41.67 → 97.22 m/s) in a live 2D lattice Boltzmann wind tunnel over a ±0.6 mm @ 4.5 Hz wavy track. \
         Three separate parametric 2D `cfd_body` surfaces with detailed immersed-boundary (IBM) moving-body \
         FSI are wired to the sprung `Chassis` and morph at every optimization evaluation: (1) `UnderbodyAero` \
         varying Venturi throat depth [throat_drop] and rear diffuser expansion angle [diffuser_deg], \
         (2) `FrontWingAero` varying inverted front wing angle of attack [fw_aoa] and ground proximity [fw_y], \
         and (3) `RearWingAero` varying inverted rear wing angle of attack [rw_aoa]. Together with static \
         ride heights / rake ([h_f0], [h_r0]) and suspension stiffness/damping ([k_susp], [c_susp]), \
         constrained Bayesian optimization searches all 9 coupled aero-geometry and suspension parameters \
         to minimize heave + pitch porpoising acceleration RMS while preserving >= 18.0 kN total 350 km/h \
         LBM downforce and preventing skid-plank bottoming. Case 0 (Baseline: deep 40 mm throat, soft \
         suspension) bottoms onto the rear plank (15.5 kN strike, obj ≈ 12.1 m/s², 16.5 kN downforce); \
         Case 1 (BO-discovered interior optimum: shallower 7.4 mm throat, 21.4° diffuser, tuned 12.3°/14.7° \
         wings, raised rake & stiffened suspension) cuts porpoising by ~90% (obj ≈ 1.15 m/s²) with zero \
         plank strikes while increasing attached 350 km/h downforce to ~25.0 kN (+52%). Compare Case 0 \
         against Case 1 on Chassis | acceleration y, angular acceleration z, UnderbodyAero / FrontWingAero \
         / RearWingAero | force y, and the 2D LBM pressure/vorticity flow animation.",
    );

    if let Some(mut livery) = find_builtin_material("cfrp_t300_epoxy") {
        livery.id = "formula_2d_livery".into();
        livery.name = "Formula 2D Aero Livery".into();
        livery.color = [206, 36, 38, 255];
        livery.appearance = Some(MaterialAppearance {
            color: [206, 36, 38, 255],
            metallic: 0.25,
            roughness: 0.22,
            opacity: 1.0,
            ..Default::default()
        });
        b.p.materials.push(livery);
    }

    b.note(
        60.0,
        15.0,
        "2D LBM (D2Q9) aero-suspension co-design (150–350 km/h): morphs Venturi floor throat, diffuser angle, front/rear wing angles & heights, and suspension rates directly inside live CFD-FSI to eliminate porpoising.",
    );

    // ------------------------------------------------------------------ 2D Pitch-Heave Mechanics (X-Y plane)
    let gnd = b.add("ground", "Ground", 1080.0, 560.0, &[]);

    let track = b.add(
        "body",
        "TrackSurface",
        220.0,
        660.0,
        &[("mass", n(5000.0)), ("pos", v3(0.0, 0.0, 0.0)), ("collide", no())],
    );
    b.set_geom(track, box_asset("TrackSurface", [0.0, -0.04, 0.0], [7.6, 0.08, 0.20], [0.0; 3]));
    b.p.comp_mut(track).unwrap().material = Some("concrete_c30".into());

    // Vertical track waviness along +Y (±0.6 mm @ 4.5 Hz)
    let track_motion = b.add(
        "prescribed_motion",
        "TrackWaviness",
        60.0,
        660.0,
        &[
            ("x", fc(0.0)),
            ("y", f(FnSpec::Sine { amp: 0.0006, freq: 4.5, phase: 0.0, offset: 0.0 })),
            ("z", fc(0.0)),
            ("angle", fc(0.0)),
        ],
    );
    b.con(track_motion, "to", track, "frame");

    // Parametric Chassis initial height (Y) & pitch (RZ) from (h_f0, h_r0):
    // Nose is at -X, tail is at +X -> y_floor(x) = y_c + x * sin(rz) - 0.320 * cos(rz).
    // At x_fp = -1.35: h_f = y_c - 1.35 * sin(rz) - 0.320; at x_rp = +1.35: h_r = y_c + 1.35 * sin(rz) - 0.320.
    // Hence y_c0 = 0.320 + 0.5 * (h_f0 + h_r0), rz0 = (h_r0 - h_f0) / 2.70 * 180 / pi [deg]!
    let chassis = b.add(
        "body",
        "Chassis",
        740.0,
        460.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M_CAR)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(350.0, 1200.0, I_ZZ)),
            ("pos", Value::Param("0; 0.320 + 0.5 * (h_f0 + h_r0); 0".into())),
            ("rot", Value::Param("0; 0; (h_r0 - h_f0) / 2.70 * 180 / pi".into())),
            ("collide", no()),
        ],
    );
    b.set_geom(chassis, chassis_visual_3d());
    b.p.comp_mut(chassis).unwrap().material = Some("formula_2d_livery".into());

    // Exact 2-DOF heave (Y) + pitch (RZ) rolling-road constraint in the 2D X-Y plane
    let chassis_guide = b.add(
        "fixed_support",
        "PitchHeaveGuide",
        740.0,
        345.0,
        &[
            ("cx", yes()),
            ("cy", no()),
            ("cz", yes()),
            ("crx", yes()),
            ("cry", yes()),
            ("crz", no()),
        ],
    );
    b.con(chassis_guide, "to", chassis, "frame");

    // Front & rear suspension struts (combined tire + pushrod axle stiffness/damping along Y)
    // Preloaded to exact static equilibrium at (h_f0, h_r0): initial length = 0.320 + h_axle0.
    let front_susp = b.add(
        "tsda",
        "FrontSuspension",
        470.0,
        615.0,
        &[
            ("pa", v3(X_F, 0.0, 0.0)),
            ("pb", Value::Param(format!("{X_F:.3}; 0.320 + 0.5 * (h_f0 + h_r0) + {X_F:.3} * (h_r0 - h_f0) / 2.70; 0"))),
            ("k", Value::Param("k_susp".into())),
            ("c", Value::Param("c_susp".into())),
            ("l0", Value::Param(format!("0.320 + 0.5 * (h_f0 + h_r0) + {X_F:.3} * (h_r0 - h_f0) / 2.70 + {W_F:.3} / k_susp"))),
        ],
    );
    b.con(front_susp, "A", track, "frame");
    b.con(front_susp, "B", chassis, "frame");

    let rear_susp = b.add(
        "tsda",
        "RearSuspension",
        470.0,
        705.0,
        &[
            ("pa", v3(X_R, 0.0, 0.0)),
            ("pb", Value::Param(format!("{X_R:.3}; 0.320 + 0.5 * (h_f0 + h_r0) + {X_R:.3} * (h_r0 - h_f0) / 2.70; 0"))),
            ("k", Value::Param("1.12 * k_susp".into())),
            ("c", Value::Param("1.10 * c_susp".into())),
            ("l0", Value::Param(format!("0.320 + 0.5 * (h_f0 + h_r0) + {X_R:.3} * (h_r0 - h_f0) / 2.70 + {W_R:.3} / (1.12 * k_susp)"))),
        ],
    );
    b.con(rear_susp, "A", track, "frame");
    b.con(rear_susp, "B", chassis, "frame");

    // ------------------------------------------------------------------ 2D LBM CFD Wind Tunnel & 3 Morphing Aero Surfaces
    let wind_tunnel = b.add(
        "cfd_domain",
        "WindTunnel2D",
        1080.0,
        215.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("depth", n(1.50)),
            ("cells", i(384)),
            ("fluid", ch("Custom")),
            ("rho", n(1.204)),
            ("nu", n(0.22)),
            ("compressibility", ch(COMPRESSIBILITY_MODES[1])),
            ("u_inf", f(FnSpec::Step { t0: 0.04, y0: 41.6667, t1: 0.38, y1: 97.2222 })),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("bc_x", ch(BCS[0])),
            ("bc_y", ch(BCS[0])),
            ("gravity", Value::Bool(false)),
            ("u_ref", n(0.0)),
            ("u_lat", n(0.065)),
            ("t_ramp", n(0.04)),
            ("ibm_iters", i(2)),
            ("fsi", ch(FSI_MODES[0])),
            ("frame_px", i(384)),
        ],
    );
    b.set_geom(wind_tunnel, rect_asset("WindTunnel2D", [0.4, 1.54], [9.6, 3.2], 0.0));

    // 1. Morphing Venturi underbody floor & diffuser (parametric `throat_drop`, `diffuser_deg`)
    let underbody_aero = b.add(
        "cfd_body",
        "UnderbodyAero",
        850.0,
        120.0,
        &[
            ("source", ch(BODY_SOURCES[1])),
            ("coupling", ch(COUPLINGS[1])),
            ("spacing", n(0.9)),
            ("loads", yes()),
            ("gravity", Value::Bool(false)),
            ("relax", n(1.0)),
            ("a_ref", n(1.0)),
        ],
    );
    b.set_geom(underbody_aero, parametric_underbody_2d());
    b.con(underbody_aero, "body", chassis, "frame");
    b.con(underbody_aero, "domain", wind_tunnel, "objects");

    // 2. Morphing inverted front wing (parametric `fw_aoa`, `fw_y`)
    let fw_aero = b.add(
        "cfd_body",
        "FrontWingAero",
        850.0,
        215.0,
        &[
            ("source", ch(BODY_SOURCES[1])),
            ("coupling", ch(COUPLINGS[1])),
            ("spacing", n(0.9)),
            ("loads", yes()),
            ("gravity", Value::Bool(false)),
            ("relax", n(1.0)),
            ("a_ref", n(0.55)),
        ],
    );
    // Placed cleanly ahead of UnderbodyAero leading edge (-1.45 m) with generous 0.45 m gap!
    b.set_geom(fw_aero, parametric_inverted_wing_2d("FrontWing2D", -2.25, "fw_y", 0.52, 0.09, 0.12, "fw_aoa"));
    b.con(fw_aero, "body", chassis, "frame");
    b.con(fw_aero, "domain", wind_tunnel, "objects");

    // 3. Morphing inverted rear wing (parametric `rw_aoa`)
    let rw_aero = b.add(
        "cfd_body",
        "RearWingAero",
        850.0,
        305.0,
        &[
            ("source", ch(BODY_SOURCES[1])),
            ("coupling", ch(COUPLINGS[1])),
            ("spacing", n(0.9)),
            ("loads", yes()),
            ("gravity", Value::Bool(false)),
            ("relax", n(1.0)),
            ("a_ref", n(0.60)),
        ],
    );
    b.set_geom(rw_aero, parametric_inverted_wing_2d("RearWing2D", 2.02, "0.48", 0.58, 0.09, 0.11, "rw_aoa"));
    b.con(rw_aero, "body", chassis, "frame");
    b.con(rw_aero, "domain", wind_tunnel, "objects");

    let diffuser_probe = b.add("cfd_probe", "DiffuserWakeProbe", 1080.0, 95.0, &[("pos", v3(2.25, 0.28, 0.0))]);
    b.con(diffuser_probe, "domain", wind_tunnel, "objects");

    // ------------------------------------------------------------------ Ride-Height Probes & Unilateral Plank Contact
    let front_probe = b.add(
        "relative_probe",
        "FrontRideProbe",
        220.0,
        375.0,
        &[("pa", v3(X_PROBE_F, 0.0, 0.0)), ("pb", v3(X_PROBE_F, Y_FLOOR_LOCAL, 0.0))],
    );
    b.con(front_probe, "A", track, "frame");
    b.con(front_probe, "B", chassis, "frame");

    let rear_probe = b.add(
        "relative_probe",
        "RearRideProbe",
        220.0,
        475.0,
        &[("pa", v3(X_PROBE_R, 0.0, 0.0)), ("pb", v3(X_PROBE_R, Y_FLOOR_LOCAL, 0.0))],
    );
    b.con(rear_probe, "A", track, "frame");
    b.con(rear_probe, "B", chassis, "frame");

    let plank_front = b.add(
        "motor_lin",
        "PlankFront",
        510.0,
        395.0,
        &[
            ("mode", ch("Force")),
            ("guide", ch("Free")),
            ("loc_mode", ch("Relative to A")),
            ("offset", v3(X_PROBE_F, Y_FLOOR_LOCAL, 0.0)),
            ("axis", v3(0.0, 1.0, 0.0)),
            ("fn", fc(0.0)),
        ],
    );
    b.con(plank_front, "slider", chassis, "frame");
    b.con(plank_front, "guide", gnd, "frame");

    let plank_rear = b.add(
        "motor_lin",
        "PlankRear",
        510.0,
        490.0,
        &[
            ("mode", ch("Force")),
            ("guide", ch("Free")),
            ("loc_mode", ch("Relative to A")),
            ("offset", v3(X_PROBE_R, Y_FLOOR_LOCAL, 0.0)),
            ("axis", v3(0.0, 1.0, 0.0)),
            ("fn", fc(0.0)),
        ],
    );
    b.con(plank_rear, "slider", chassis, "frame");
    b.con(plank_rear, "guide", gnd, "frame");

    let sens_f = b.add(
        "ctl_sensor",
        "FrontRideSens",
        80.0,
        115.0,
        &[
            ("meas", txt("FrontRideProbe | relative position y")),
            ("default_val", Value::Param("h_f0".into())),
        ],
    );
    let sens_r = b.add(
        "ctl_sensor",
        "RearRideSens",
        80.0,
        225.0,
        &[
            ("meas", txt("RearRideProbe | relative position y")),
            ("default_val", Value::Param("h_r0".into())),
        ],
    );

    let plank_expr = "if(lt(u1, 0.015), 3.5e6 * (0.015 - u1), 0)";
    let plank_law_f = b.add(
        "ctl_math",
        "PlankFrontLaw",
        270.0,
        115.0,
        &[("op", ch("CustomExpr")), ("expr", txt(plank_expr))],
    );
    b.con(sens_f, "out", plank_law_f, "in1");

    let plank_law_r = b.add(
        "ctl_math",
        "PlankRearLaw",
        270.0,
        225.0,
        &[("op", ch("CustomExpr")), ("expr", txt(plank_expr))],
    );
    b.con(sens_r, "out", plank_law_r, "in1");

    let plank_act_f = b.add(
        "ctl_actuator",
        "PlankFrontAct",
        470.0,
        115.0,
        &[("target", txt("PlankFront | fn")), ("u_min", n(0.0)), ("u_max", n(80_000.0))],
    );
    b.con(plank_law_f, "out", plank_act_f, "in");

    let plank_act_r = b.add(
        "ctl_actuator",
        "PlankRearAct",
        470.0,
        225.0,
        &[("target", txt("PlankRear | fn")), ("u_min", n(0.0)), ("u_max", n(80_000.0))],
    );
    b.con(plank_law_r, "out", plank_act_r, "in");

    // ------------------------------------------------------------------ Cases & 9-Variable Aero + Suspension Optimization
    b.p.cases.cases = vec![
        Case { name: "Baseline (Porpoising)".into(), active: true },
        Case { name: "Optimized (Aero + Suspension)".into(), active: true },
    ];
    b.p.cases.params = vec![
        CaseParam {
            name: "throat_drop".into(),
            unit: "m".into(),
            description: "Venturi floor throat drop depth below datum".into(),
            values: vec![0.040, 0.0074],
        },
        CaseParam {
            name: "diffuser_deg".into(),
            unit: "deg".into(),
            description: "rear Venturi diffuser expansion angle".into(),
            values: vec![18.0, 21.4],
        },
        CaseParam {
            name: "fw_aoa".into(),
            unit: "deg".into(),
            description: "inverted front wing angle of attack".into(),
            values: vec![16.0, 12.3],
        },
        CaseParam {
            name: "fw_y".into(),
            unit: "m".into(),
            description: "front wing vertical mount offset in chassis frame".into(),
            values: vec![-0.12, -0.147],
        },
        CaseParam {
            name: "rw_aoa".into(),
            unit: "deg".into(),
            description: "inverted rear wing angle of attack".into(),
            values: vec![18.0, 14.7],
        },
        CaseParam {
            name: "h_f0".into(),
            unit: "m".into(),
            description: "front static ride height".into(),
            values: vec![0.055, 0.091],
        },
        CaseParam {
            name: "h_r0".into(),
            unit: "m".into(),
            description: "rear static ride height (rake)".into(),
            values: vec![0.075, 0.104],
        },
        CaseParam {
            name: "k_susp".into(),
            unit: "N/m".into(),
            description: "front axle effective vertical stiffness".into(),
            values: vec![150_000.0, 841_000.0],
        },
        CaseParam {
            name: "c_susp".into(),
            unit: "N·s/m".into(),
            description: "front axle effective viscous damping".into(),
            values: vec![3_500.0, 29_500.0],
        },
    ];

    b.p.opt = Some(OptSetup {
        vars: vec![
            DesignVar {
                param: "throat_drop".into(),
                kind: VarKind::Continuous { lo: 0.005, hi: 0.048, log_scale: false },
                unit: "m".into(),
                initial: Some(0.040),
            },
            DesignVar {
                param: "diffuser_deg".into(),
                kind: VarKind::Continuous { lo: 7.0, hi: 22.0, log_scale: false },
                unit: "deg".into(),
                initial: Some(18.0),
            },
            DesignVar {
                param: "fw_aoa".into(),
                kind: VarKind::Continuous { lo: 4.0, hi: 22.0, log_scale: false },
                unit: "deg".into(),
                initial: Some(12.0),
            },
            DesignVar {
                param: "fw_y".into(),
                kind: VarKind::Continuous { lo: -0.18, hi: -0.04, log_scale: false },
                unit: "m".into(),
                initial: Some(-0.11),
            },
            DesignVar {
                param: "rw_aoa".into(),
                kind: VarKind::Continuous { lo: 8.0, hi: 28.0, log_scale: false },
                unit: "deg".into(),
                initial: Some(16.0),
            },
            DesignVar {
                param: "h_f0".into(),
                kind: VarKind::Continuous { lo: 0.050, hi: 0.110, log_scale: false },
                unit: "m".into(),
                initial: Some(0.055),
            },
            DesignVar {
                param: "h_r0".into(),
                kind: VarKind::Continuous { lo: 0.070, hi: 0.145, log_scale: false },
                unit: "m".into(),
                initial: Some(0.075),
            },
            DesignVar {
                param: "k_susp".into(),
                kind: VarKind::Continuous { lo: 150_000.0, hi: 900_000.0, log_scale: false },
                unit: "N/m".into(),
                initial: Some(150_000.0),
            },
            DesignVar {
                param: "c_susp".into(),
                kind: VarKind::Continuous { lo: 3_000.0, hi: 48_000.0, log_scale: false },
                unit: "N·s/m".into(),
                initial: Some(3_500.0),
            },
        ],
        objectives: vec![Objective {
            name: "Porpoising heave + pitch acceleration RMS (150-350 km/h)".into(),
            expr: "rms(\"Chassis.acceleration y\", 0.20, 0.85) + 1.5 * rms(\"Chassis.angular acceleration z\", 0.20, 0.85)".into(),
            goal: OptGoal::Minimize,
            weight: 1.0,
            unit: "m/s²".into(),
        }],
        constraints: vec![
            Constraint {
                name: "350 km/h LBM total downforce >= 18.0 kN".into(),
                expr: "-(mean(\"UnderbodyAero.force y\", 0.45, 0.85) + mean(\"FrontWingAero.force y\", 0.45, 0.85) + mean(\"RearWingAero.force y\", 0.45, 0.85))".into(),
                op: CmpOp::Ge,
                limit: 18_000.0,
                tol: 0.0,
            },
            Constraint {
                name: "Front floor clearance >= 20 mm".into(),
                expr: "min(\"FrontRideProbe.relative position y\")".into(),
                op: CmpOp::Ge,
                limit: 0.020,
                tol: 0.0,
            },
            Constraint {
                name: "Rear floor clearance >= 25 mm".into(),
                expr: "min(\"RearRideProbe.relative position y\")".into(),
                op: CmpOp::Ge,
                limit: 0.025,
                tol: 0.0,
            },
        ],
        settings: OptSettings {
            method: OptMethod::BayesianOpt,
            doe_sampler: DoeSampler::MaximinLhs,
            doe_samples: 10,
            max_evals: 20,
            surrogate: SurrogateConfig { kind: SurrogateKind::GpMatern52, ..Default::default() },
            ..Default::default()
        },
    });

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, -G, 0.0];
    s.t_end = 0.85;
    s.dt = 2e-3;
    s.out_dt = 5e-3;
    b.p
}
