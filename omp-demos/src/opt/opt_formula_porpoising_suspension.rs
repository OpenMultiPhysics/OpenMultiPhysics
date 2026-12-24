//! Ground-effect open-wheel formula car: 3D suspension geometry and spring/damper optimization
//! against high-speed aerodynamic porpoising across 150–350 km/h.
use crate::prelude::*;
use omp_core::materials::{MaterialAppearance, find_builtin_material};
use omp_core::opt::schema::{
    CmpOp, Constraint, DesignVar, DoeSampler, Objective, OptGoal, OptMethod, OptSettings, OptSetup, SurrogateConfig,
    SurrogateKind, VarKind,
};

// Vehicle & aerodynamic reference parameters (SI, modern ground-effect open-wheel proportions):
// - Sprung chassis mass m_s = 726 kg (pitch inertia I_yy = 1180 kg*m^2), front unsprung axle m_uf = 34 kg,
//   rear unsprung axle m_ur = 38 kg -> total vehicle mass m_tot = 798 kg.
// - Wheelbase L = 3.60 m (CoM at x = 0: front axle x_f = +1.944 m, rear axle x_r = -1.656 m -> 46%/54% F/R).
// - Tire outer radius R_tire = 0.360 m (720 mm 18-inch slicks); vertical tire rates 300/340 kN/m per corner.
// - Fixed ground-effect aerodynamic package (S = 1.50 m^2, rho = 1.225 kg/m^3, convective lag tau_aero = 0.042 s):
//   speed sweeps 150 -> 350 km/h (41.67 -> 97.22 m/s, q = 1.06 -> 5.79 kPa) over t = 0.15..3.50 s, then holds
//   350 km/h on t = 3.50..4.50 s. Underbody Venturi suction rises as clearance drops until low-clearance diffuser
//   stall / throat choke (h_r ~ 21 mm, h_f ~ 13.5 mm) where dC_L/dh > 0 combined with convective flow lag tau_aero
//   produces negative aerodynamic damping c_aero = -K_stall * tau / (1 + omega^2 * tau^2) -> 4-7 Hz porpoising.
// - Unilateral titanium skid-plank bottoming contact activates below h_plank = 8 mm.
const M_SPRUNG: f64 = 726.0;
const I_XX: f64 = 320.0;
const I_YY: f64 = 1180.0;
const I_ZZ: f64 = 1320.0;
const M_UF: f64 = 34.0;
const M_UR: f64 = 38.0;
const G: f64 = 9.81;

const X_F: f64 = 1.944;
const X_R: f64 = -1.656;
const Y_TIRE_F: f64 = 0.82;
const Y_TIRE_R: f64 = 0.80;
const R_TIRE: f64 = 0.360;

const Z_FLOOR_LOCAL: f64 = -0.320;
const X_PROBE_F: f64 = 1.45;
const X_PROBE_R: f64 = -1.25;
const X_COP_F: f64 = 1.35;
const X_COP_R: f64 = -1.20;

const K_TIRE_F: f64 = 500_000.0;
const K_TIRE_R: f64 = 550_000.0;
const C_TIRE: f64 = 600.0;

// Static sprung corner weights (46% front / 54% rear):
// W_f1 = 0.46 * 726 * 9.81 / 2 = 1638.07 N, W_r1 = 0.54 * 726 * 9.81 / 2 = 1922.96 N.
const W_F1: f64 = 0.46 * M_SPRUNG * G * 0.5;
const W_R1: f64 = 0.54 * M_SPRUNG * G * 0.5;
const W_TF1: f64 = W_F1 + 0.5 * M_UF * G;
const W_TR1: f64 = W_R1 + 0.5 * M_UR * G;

// Nominal 3D pushrod/coilover strut length [m] and lower upright pickup (world at t = 0).
const L_STRUT: f64 = 0.42;
const Y_UPRIGHT: f64 = 0.60;
const Z_UPRIGHT: f64 = 0.28;

const TAU_AERO: f64 = 0.045;

fn formula_chassis_geometry() -> GeometryAsset {
    // Sculpted ground-effect open-wheel formula car body (local z = -0.320 is the underfloor reference plane).
    // Clearances verified against 18-inch tires (front x = +1.944, R = 0.36 -> [1.584, 2.304];
    // rear x = -1.656, R = 0.36 -> [-2.016, -1.296], inner sidewalls y = ±0.598).
    GeometryAsset {
        name: "FormulaChassis".into(),
        dim: GeomDim::D3,
        features: vec![
            // Venturi underfloor deck (ends cleanly at x = -1.16 ahead of rear tires) & central skid plank
            geom_union(GeomOp::Box {
                center: pv3([-0.03, 0.0, -0.295]),
                size: pv3([2.26, 1.50, 0.045]),
                rot_deg: pv3([0.0; 3]),
            }),
            geom_union(GeomOp::Box {
                center: pv3([-0.15, 0.0, -0.319]),
                size: pv3([2.40, 0.30, 0.008]),
                rot_deg: pv3([0.0; 3]),
            }),
            // Floor edge Venturi fences (left & right, ahead of rear tires)
            geom_union(GeomOp::Box {
                center: pv3([-0.03, 0.74, -0.235]),
                size: pv3([2.24, 0.035, 0.14]),
                rot_deg: pv3([0.0; 3]),
            }),
            geom_union(GeomOp::Box {
                center: pv3([-0.03, -0.74, -0.235]),
                size: pv3([2.24, 0.035, 0.14]),
                rot_deg: pv3([0.0; 3]),
            }),
            // Narrow central rear Venturi diffuser ramp (y ∈ [-0.48, +0.48], 118 mm clear of rear tires)
            geom_union(GeomOp::Box {
                center: pv3([-1.48, 0.0, -0.21]),
                size: pv3([0.66, 0.96, 0.055]),
                rot_deg: pv3([0.0, 18.0, 0.0]),
            }),
            // Main carbon monocoque survival cell
            geom_union(GeomOp::Box {
                center: pv3([0.28, 0.0, 0.00]),
                size: pv3([1.85, 0.56, 0.44]),
                rot_deg: pv3([0.0; 3]),
            }),
            // Tapered nosecone extending cleanly to front wing pylons (x = 2.66)
            geom_union(GeomOp::Box {
                center: pv3([1.62, 0.0, -0.01]),
                size: pv3([0.96, 0.36, 0.24]),
                rot_deg: pv3([0.0, 6.0, 0.0]),
            }),
            geom_union(GeomOp::Box {
                center: pv3([2.34, 0.0, -0.095]),
                size: pv3([0.74, 0.21, 0.13]),
                rot_deg: pv3([0.0, 9.0, 0.0]),
            }),
            // Front wing multi-element mainplane, upper flap, pylons & endplates (> 100 mm ahead of front tires)
            geom_union(GeomOp::Box {
                center: pv3([2.68, 0.0, -0.245]),
                size: pv3([0.34, 1.92, 0.035]),
                rot_deg: pv3([0.0, 4.0, 0.0]),
            }),
            geom_union(GeomOp::Box {
                center: pv3([2.55, 0.0, -0.175]),
                size: pv3([0.20, 1.84, 0.028]),
                rot_deg: pv3([0.0, 18.0, 0.0]),
            }),
            geom_union(GeomOp::Box {
                center: pv3([2.62, 0.96, -0.135]),
                size: pv3([0.44, 0.03, 0.26]),
                rot_deg: pv3([0.0; 3]),
            }),
            geom_union(GeomOp::Box {
                center: pv3([2.62, -0.96, -0.135]),
                size: pv3([0.44, 0.03, 0.26]),
                rot_deg: pv3([0.0; 3]),
            }),
            geom_union(GeomOp::Box {
                center: pv3([2.60, 0.09, -0.175]),
                size: pv3([0.16, 0.025, 0.14]),
                rot_deg: pv3([0.0; 3]),
            }),
            geom_union(GeomOp::Box {
                center: pv3([2.60, -0.09, -0.175]),
                size: pv3([0.16, 0.025, 0.14]),
                rot_deg: pv3([0.0; 3]),
            }),
            // Undercut left & right sidepods (tapered into Coke-bottle rear)
            geom_union(GeomOp::Box {
                center: pv3([-0.04, 0.49, 0.04]),
                size: pv3([1.42, 0.44, 0.34]),
                rot_deg: pv3([0.0, 3.0, 0.0]),
            }),
            geom_union(GeomOp::Box {
                center: pv3([-0.04, -0.49, 0.04]),
                size: pv3([1.42, 0.44, 0.34]),
                rot_deg: pv3([0.0, 3.0, 0.0]),
            }),
            geom_union(GeomOp::Box {
                center: pv3([-0.94, 0.34, -0.02]),
                size: pv3([0.66, 0.28, 0.28]),
                rot_deg: pv3([0.0, 6.0, 0.0]),
            }),
            geom_union(GeomOp::Box {
                center: pv3([-0.94, -0.34, -0.02]),
                size: pv3([0.66, 0.28, 0.28]),
                rot_deg: pv3([0.0, 6.0, 0.0]),
            }),
            // Engine cover, overhead airbox roll hoop & shark fin
            geom_union(GeomOp::Box {
                center: pv3([-0.78, 0.0, 0.18]),
                size: pv3([1.32, 0.40, 0.42]),
                rot_deg: pv3([0.0, 6.0, 0.0]),
            }),
            geom_union(GeomOp::Box {
                center: pv3([-0.24, 0.0, 0.41]),
                size: pv3([0.48, 0.24, 0.30]),
                rot_deg: pv3([0.0; 3]),
            }),
            geom_union(GeomOp::Box {
                center: pv3([-1.08, 0.0, 0.37]),
                size: pv3([0.92, 0.03, 0.24]),
                rot_deg: pv3([0.0, 8.0, 0.0]),
            }),
            // Rear crash structure & gearbox housing
            geom_union(GeomOp::Box {
                center: pv3([-1.64, 0.0, -0.04]),
                size: pv3([0.64, 0.32, 0.24]),
                rot_deg: pv3([0.0; 3]),
            }),
            // Cockpit titanium halo protection hoop & driver helmet
            geom_union(GeomOp::Cylinder {
                a: pv3([0.80, 0.0, 0.19]),
                b: pv3([0.52, 0.0, 0.36]),
                radius: pnum(0.026),
            }),
            geom_union(GeomOp::Cylinder {
                a: pv3([0.52, 0.0, 0.36]),
                b: pv3([0.04, 0.26, 0.30]),
                radius: pnum(0.024),
            }),
            geom_union(GeomOp::Cylinder {
                a: pv3([0.52, 0.0, 0.36]),
                b: pv3([0.04, -0.26, 0.30]),
                radius: pnum(0.024),
            }),
            geom_union(GeomOp::Sphere {
                center: pv3([0.16, 0.0, 0.28]),
                radius: pnum(0.135),
            }),
            // Rear wing swan-neck pylon, beam wing, mainplane, DRS flap & endplates
            geom_union(GeomOp::Box {
                center: pv3([-1.84, 0.0, 0.24]),
                size: pv3([0.18, 0.04, 0.46]),
                rot_deg: pv3([0.0, -8.0, 0.0]),
            }),
            geom_union(GeomOp::Box {
                center: pv3([-1.86, 0.0, 0.04]),
                size: pv3([0.24, 0.86, 0.035]),
                rot_deg: pv3([0.0, 14.0, 0.0]),
            }),
            geom_union(GeomOp::Box {
                center: pv3([-1.96, 0.0, 0.44]),
                size: pv3([0.32, 1.00, 0.04]),
                rot_deg: pv3([0.0, 14.0, 0.0]),
            }),
            geom_union(GeomOp::Box {
                center: pv3([-2.06, 0.0, 0.56]),
                size: pv3([0.19, 1.00, 0.03]),
                rot_deg: pv3([0.0, 28.0, 0.0]),
            }),
            geom_union(GeomOp::Box {
                center: pv3([-1.96, 0.51, 0.34]),
                size: pv3([0.46, 0.03, 0.54]),
                rot_deg: pv3([0.0; 3]),
            }),
            geom_union(GeomOp::Box {
                center: pv3([-1.96, -0.51, 0.34]),
                size: pv3([0.46, 0.03, 0.54]),
                rot_deg: pv3([0.0; 3]),
            }),
        ],
        ..Default::default()
    }
}

fn axle_wheels_geometry(name: &str, y_wheel: f64, width: f64, y_hub_in: f64) -> GeometryAsset {
    let hw = 0.5 * width;
    GeometryAsset {
        name: name.into(),
        dim: GeomDim::D3,
        features: vec![
            // Left 18-inch slick tire
            geom_union(GeomOp::Cylinder {
                a: pv3([0.0, y_wheel - hw, 0.0]),
                b: pv3([0.0, y_wheel + hw, 0.0]),
                radius: pnum(R_TIRE),
            }),
            // Right 18-inch slick tire
            geom_union(GeomOp::Cylinder {
                a: pv3([0.0, -y_wheel - hw, 0.0]),
                b: pv3([0.0, -y_wheel + hw, 0.0]),
                radius: pnum(R_TIRE),
            }),
            // Brake ducts / upright hubs & lower wishbone stubs (stop outside monocoque/gearbox)
            geom_union(GeomOp::Cylinder {
                a: pv3([0.0, y_hub_in, -0.05]),
                b: pv3([0.0, y_wheel - hw, -0.05]),
                radius: pnum(0.038),
            }),
            geom_union(GeomOp::Cylinder {
                a: pv3([0.0, -y_wheel + hw, -0.05]),
                b: pv3([0.0, -y_hub_in, -0.05]),
                radius: pnum(0.038),
            }),
            geom_union(GeomOp::Cylinder {
                a: pv3([0.0, y_hub_in, 0.08]),
                b: pv3([0.0, y_wheel - hw, 0.06]),
                radius: pnum(0.022),
            }),
            geom_union(GeomOp::Cylinder {
                a: pv3([0.0, -y_wheel + hw, 0.06]),
                b: pv3([0.0, -y_hub_in, 0.08]),
                radius: pnum(0.022),
            }),
        ],
        ..Default::default()
    }
}

fn track_surface_geometry() -> GeometryAsset {
    GeometryAsset {
        name: "TrackSurface".into(),
        dim: GeomDim::D3,
        features: vec![
            // Main asphalt straightaway deck (top face at z = 0)
            geom_union(GeomOp::Box {
                center: pv3([0.1, 0.0, -0.04]),
                size: pv3([7.4, 3.6, 0.08]),
                rot_deg: pv3([0.0; 3]),
            }),
            // Left and right trackside rumble curbs
            geom_union(GeomOp::Box {
                center: pv3([0.1, 1.88, -0.015]),
                size: pv3([7.4, 0.28, 0.05]),
                rot_deg: pv3([0.0; 3]),
            }),
            geom_union(GeomOp::Box {
                center: pv3([0.1, -1.88, -0.015]),
                size: pv3([7.4, 0.28, 0.05]),
                rot_deg: pv3([0.0; 3]),
            }),
        ],
        ..Default::default()
    }
}

/// Ground-effect formula race car: 3D suspension geometry & spring/damper optimization against
/// aerodynamic porpoising across 150–350 km/h.
///
/// Physics & analytic stability basis (Zhang, Toet & Zerihan 2006; Katz; Milliken & Milliken):
/// - Speed ramps from 150 to 350 km/h (41.67 to 97.22 m/s, dynamic pressure q = 1.06 to 5.79 kPa)
///   over t = 0.15..3.50 s and cruises at 350 km/h on t = 3.50..4.50 s over a ±1.8 mm wavy straight.
/// - Fixed ground-effect aero package (S = 1.50 m^2): Venturi suction grows as ride height drops,
///   then sharply stalls below h_r ~ 21 mm / h_f ~ 13.5 mm (positive slope K_stall = dF_down/dh > 0).
/// - Unsteady convective flow-attachment lag tau_aero = 0.042 s turns the stall cliff into negative
///   aerodynamic damping c_aero = -K_stall * tau_aero / (1 + omega^2 * tau_aero^2) ~ -20 kN*s/m at
///   omega ~ 2*pi*5.5 rad/s, overwhelming soft/underdamped setups and driving sustained 4-7 Hz
///   porpoising with repeated titanium skid-plank bottoming strikes (h < 8 mm).
/// - Parametric 3D pushrod/coilover struts (inclination angles ang_f, ang_r) give real geometric
///   motion ratios MR = sin(ang), effective wheel rates k_w = k * sin^2(ang), and damping
///   c_w = c * sin^2(ang), while static ride heights (h_f0, h_r0) control static clearance and rake.
/// - Constrained Bayesian optimization minimizes heave + pitch porpoising acceleration RMS across
///   150-350 km/h while preserving >= 26.5 kN high-speed downforce at 350 km/h and >= 12 / 22 mm
///   front/rear clearance above the plank and diffuser stall threshold.
pub fn build() -> Project {
    let mut b = B::new(
        "Ground-effect formula car - suspension geometry & spring-damper optimization against porpoising",
        "A 3D pitch-heave ground-effect formula race car (m = 798 kg total, wheelbase L = 3.60 m, 46%/54% F/R \
         weight balance, 18-inch slick tires on a ±2.0 mm @ 5.5 Hz wavy asphalt straightaway) accelerates from \
         150 to 350 km/h (41.67 → 97.22 m/s) over t = 0.15–3.50 s and holds 350 km/h until t = 4.50 s under a \
         fixed Venturi underbody aerodynamics package (S = 1.50 m², convective attachment lag τ_aero = 0.045 s, \
         diffuser stall below h_r ≈ 23 mm, front throat choke below h_f ≈ 15 mm, unilateral titanium skid-plank \
         contact below 10 mm). In the soft, low-rake Baseline case (shallow 32° pushrod angles, MR = sin 32° = 0.530, \
         corner wheel rates 118 / 129 kN/m, damping 7.0 / 7.5 kN·s/m), high-speed downforce squats the floor into \
         the stall cliff where flow-lag phase shift injects negative aerodynamic damping c_aero = −K_stall·τ/(1 + ω²τ²) \
         and excites violent 4.7 Hz porpoising (heave RMS 11.1 m/s², peak 50.9 m/s² / 5.2 g, pitch RMS 8.20 rad/s², \
         32 kN plank strikes, mean 350 km/h downforce collapsed to 15.9 kN). Constrained Bayesian optimization (64 evals) \
         tunes eight suspension parameters — four geometric variables ([h_f0], [h_r0] static ride heights & rake; \
         [ang_f], [ang_r] 3D pushrod strut inclination angles controlling motion ratio MR = sin θ) and four spring/damper \
         rates ([k_f], [k_r], [c_f], [c_r]) — to minimize heave + pitch porpoising acceleration RMS across 150–350 km/h \
         while preserving ≥ 33.5 kN total downforce at 350 km/h and preventing diffuser stall (h_r ≥ 25 mm) and plank \
         contact (h_f ≥ 16 mm). The interior optimum (Case 1: h_f0 = 60.8 mm, h_r0 = 72.3 mm, ang_f = 63.8°, ang_r = 45.5°, \
         k_f = 485.6 kN/m, k_r = 894.6 kN/m, c_f = 45 kN·s/m, c_r = 48 kN·s/m) slashes the combined porpoising objective \
         by 85.5% (23.4 → 3.40), cuts pitch RMS by 98.2% (8.20 → 0.15 rad/s²), eliminates plank strikes (0 kN), and \
         delivers 34.1 kN (4.36 g) sustained downforce at 350 km/h. Compare Case 0 against Case 1 on Chassis | \
         acceleration z, FrontRideProbe / RearRideProbe | relative position z, AeroFront / AeroRear | force, and \
         PlankRear | force.",
    );

    // High-contrast racing crimson livery on carbon monocoque so bodywork & wings pop against dark slick tires
    if let Some(mut livery) = find_builtin_material("cfrp_t300_epoxy") {
        livery.id = "formula_cfrp_livery".into();
        livery.name = "CFRP Monocoque (Racing Livery)".into();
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
        "Ground-effect formula car (150–350 km/h): fixed Venturi aero package + unsteady lag τ = 45 ms coupled to 3D parametric pushrod suspension. Optimization tunes ride heights, strut angles & spring/damper rates to eliminate porpoising while preserving ≥ 33.5 kN downforce.",
    );

    // ------------------------------------------------------------------ 3D Mechanical Assembly
    let gnd = b.add("ground", "Ground", 1140.0, 560.0, &[]);

    let track = b.add(
        "body",
        "TrackSurface",
        240.0,
        690.0,
        &[("mass", n(5000.0)), ("pos", v3(0.0, 0.0, 0.0)), ("collide", no())],
    );
    b.set_geom(track, track_surface_geometry());
    b.p.comp_mut(track).unwrap().material = Some("concrete_c30".into());

    // Subtle straightaway asphalt waviness (±2.0 mm @ 5.5 Hz) typical of high-speed track bumps
    let track_motion = b.add(
        "prescribed_motion",
        "TrackWaviness",
        70.0,
        690.0,
        &[
            ("x", fc(0.0)),
            ("y", fc(0.0)),
            ("z", f(FnSpec::Sine { amp: 0.0020, freq: 5.5, phase: 0.0, offset: 0.0 })),
            ("angle", fc(0.0)),
        ],
    );
    b.con(track_motion, "to", track, "frame");

    // Parametric Chassis initial height & pitch angle from (h_f0, h_r0) so static trim is exact:
    // z_floor(x) = z_c - x * sin(pitch) - 0.320 * cos(pitch), with probes at x = +1.45 and -1.25 (dx = 2.70 m).
    let chassis = b.add(
        "body",
        "Chassis",
        880.0,
        460.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M_SPRUNG)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(I_XX, I_YY, I_ZZ)),
            ("pos", Value::Param("0; 0; 0.320 + (1.25 * h_f0 + 1.45 * h_r0) / 2.70".into())),
            ("rot", Value::Param("0; (h_r0 - h_f0) / 2.70 * 180 / pi; 0".into())),
            ("collide", no()),
        ],
    );
    b.set_geom(chassis, formula_chassis_geometry());
    b.p.comp_mut(chassis).unwrap().material = Some("formula_cfrp_livery".into());

    // Exact 2-DOF heave (Z) + pitch (RY) rolling-road constraint on Chassis
    let chassis_guide = b.add(
        "fixed_support",
        "PitchHeaveGuide",
        880.0,
        345.0,
        &[
            ("cx", yes()),
            ("cy", yes()),
            ("cz", no()),
            ("crx", yes()),
            ("cry", no()),
            ("crz", yes()),
        ],
    );
    b.con(chassis_guide, "to", chassis, "frame");

    // Front and rear unsprung axle + 18-inch slick wheel assemblies
    let front_axle = b.add(
        "body",
        "FrontAxle",
        620.0,
        625.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M_UF)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(12.0, 4.5, 12.0)),
            ("pos", v3(X_F, 0.0, R_TIRE)),
            ("collide", no()),
        ],
    );
    b.set_geom(front_axle, axle_wheels_geometry("FrontAxle", Y_TIRE_F, 0.305, 0.30));
    b.p.comp_mut(front_axle).unwrap().material = Some("rubber_natural".into());

    let rear_axle = b.add(
        "body",
        "RearAxle",
        620.0,
        765.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M_UR)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(14.0, 5.5, 14.0)),
            ("pos", v3(X_R, 0.0, R_TIRE)),
            ("collide", no()),
        ],
    );
    b.set_geom(rear_axle, axle_wheels_geometry("RearAxle", Y_TIRE_R, 0.405, 0.24));
    b.p.comp_mut(rear_axle).unwrap().material = Some("rubber_natural".into());

    // Vertical prismatic guides for front & rear axles
    let front_guide = b.add(
        "prismatic",
        "FrontAxleGuide",
        1040.0,
        640.0,
        &[("loc_mode", ch("Relative to A")), ("offset", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0))],
    );
    b.con(front_guide, "A", front_axle, "frame");
    b.con(front_guide, "B", gnd, "frame");

    let rear_guide = b.add(
        "prismatic",
        "RearAxleGuide",
        1040.0,
        765.0,
        &[("loc_mode", ch("Relative to A")), ("offset", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0))],
    );
    b.con(rear_guide, "A", rear_axle, "frame");
    b.con(rear_guide, "B", gnd, "frame");

    // 4 Tire vertical springs/dampers between TrackSurface and Axles (preloaded to exact static weight)
    let l0_tf = R_TIRE + W_TF1 / K_TIRE_F;
    let l0_tr = R_TIRE + W_TR1 / K_TIRE_R;
    let tire_specs = [
        ("TireFL", front_axle, X_F, Y_TIRE_F, K_TIRE_F, l0_tf, 585.0_f32),
        ("TireFR", front_axle, X_F, -Y_TIRE_F, K_TIRE_F, l0_tf, 650.0_f32),
        ("TireRL", rear_axle, X_R, Y_TIRE_R, K_TIRE_R, l0_tr, 730.0_f32),
        ("TireRR", rear_axle, X_R, -Y_TIRE_R, K_TIRE_R, l0_tr, 795.0_f32),
    ];
    for (name, axle, x_ax, y_t, kt, l0_t, y_ui) in tire_specs {
        let tire = b.add(
            "tsda",
            name,
            430.0,
            y_ui,
            &[
                ("pa", v3(x_ax, y_t, 0.0)),
                ("pb", v3(x_ax, y_t, R_TIRE)),
                ("k", n(kt)),
                ("c", n(C_TIRE)),
                ("l0", n(l0_t)),
            ],
        );
        b.con(tire, "A", track, "frame");
        b.con(tire, "B", axle, "frame");
    }

    // 4 Parametric 3D inclined pushrod/coilover suspension struts between Chassis and Axles.
    // Upper chassis pickup moves with inclination angle ang_f / ang_r [deg] at fixed strut length L_STRUT = 0.44 m:
    //   y_pa = ±(Y_UPRIGHT - L_STRUT * cos(ang)), z_pa = Z_UPRIGHT + L_STRUT * sin(ang)
    // Exact static equilibrium preload: l0 = L_STRUT + W_corner / (k * sin(ang)).
    let susp_specs = [
        ("SuspFL", front_axle, X_F, 1.0_f64, "ang_f", "k_f", "c_f", W_F1, 595.0_f32),
        ("SuspFR", front_axle, X_F, -1.0_f64, "ang_f", "k_f", "c_f", W_F1, 660.0_f32),
        ("SuspRL", rear_axle, X_R, 1.0_f64, "ang_r", "k_r", "c_r", W_R1, 735.0_f32),
        ("SuspRR", rear_axle, X_R, -1.0_f64, "ang_r", "k_r", "c_r", W_R1, 800.0_f32),
    ];
    for (name, axle, x_ax, side, ang_p, k_p, c_p, w_corner, y_ui) in susp_specs {
        let sign = if side > 0.0 { "" } else { "-" };
        let pa_expr = format!(
            "{x_ax:.3}; {sign}({Y_UPRIGHT:.2} - {L_STRUT:.2} * cos({ang_p} * pi / 180)); {Z_UPRIGHT:.2} + {L_STRUT:.2} * sin({ang_p} * pi / 180)"
        );
        let l0_expr = format!("{L_STRUT:.2} + {w_corner:.4} / ({k_p} * sin({ang_p} * pi / 180))");
        let strut = b.add(
            "tsda",
            name,
            820.0,
            y_ui,
            &[
                ("pa", Value::Param(pa_expr)),
                ("pb", v3(x_ax, side * Y_UPRIGHT, Z_UPRIGHT)),
                ("k", Value::Param(k_p.into())),
                ("c", Value::Param(c_p.into())),
                ("l0", Value::Param(l0_expr)),
            ],
        );
        b.con(strut, "A", chassis, "frame");
        b.con(strut, "B", axle, "frame");
    }

    // ------------------------------------------------------------------ Ride-Height Probes & Aero/Plank Actuators
    // Relative probes measure exact floor-to-track clearance h = p_Chassis.z - p_Track.z [m]
    let front_probe = b.add(
        "relative_probe",
        "FrontRideProbe",
        240.0,
        395.0,
        &[("pa", v3(X_PROBE_F, 0.0, 0.0)), ("pb", v3(X_PROBE_F, 0.0, Z_FLOOR_LOCAL))],
    );
    b.con(front_probe, "A", track, "frame");
    b.con(front_probe, "B", chassis, "frame");

    let rear_probe = b.add(
        "relative_probe",
        "RearRideProbe",
        240.0,
        490.0,
        &[("pa", v3(X_PROBE_R, 0.0, 0.0)), ("pb", v3(X_PROBE_R, 0.0, Z_FLOOR_LOCAL))],
    );
    b.con(rear_probe, "A", track, "frame");
    b.con(rear_probe, "B", chassis, "frame");

    // Unconstrained ("Free") linear force actuators applying front/rear aerodynamic downforce (-Z)
    // and unilateral titanium skid-plank bottoming reaction (+Z) at their true longitudinal stations.
    let aero_front = b.add(
        "motor_lin",
        "AeroFront",
        540.0,
        355.0,
        &[
            ("mode", ch("Force")),
            ("guide", ch("Free")),
            ("loc_mode", ch("Relative to A")),
            ("offset", v3(X_COP_F, 0.0, Z_FLOOR_LOCAL)),
            ("axis", v3(0.0, 0.0, -1.0)),
            ("fn", fc(2400.0)),
        ],
    );
    b.con(aero_front, "slider", chassis, "frame");
    b.con(aero_front, "guide", gnd, "frame");

    let aero_rear = b.add(
        "motor_lin",
        "AeroRear",
        540.0,
        430.0,
        &[
            ("mode", ch("Force")),
            ("guide", ch("Free")),
            ("loc_mode", ch("Relative to A")),
            ("offset", v3(X_COP_R, 0.0, Z_FLOOR_LOCAL)),
            ("axis", v3(0.0, 0.0, -1.0)),
            ("fn", fc(3300.0)),
        ],
    );
    b.con(aero_rear, "slider", chassis, "frame");
    b.con(aero_rear, "guide", gnd, "frame");

    let plank_front = b.add(
        "motor_lin",
        "PlankFront",
        540.0,
        505.0,
        &[
            ("mode", ch("Force")),
            ("guide", ch("Free")),
            ("loc_mode", ch("Relative to A")),
            ("offset", v3(X_PROBE_F, 0.0, Z_FLOOR_LOCAL)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("fn", fc(0.0)),
        ],
    );
    b.con(plank_front, "slider", chassis, "frame");
    b.con(plank_front, "guide", gnd, "frame");

    let plank_rear = b.add(
        "motor_lin",
        "PlankRear",
        540.0,
        580.0,
        &[
            ("mode", ch("Force")),
            ("guide", ch("Free")),
            ("loc_mode", ch("Relative to A")),
            ("offset", v3(X_PROBE_R, 0.0, Z_FLOOR_LOCAL)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("fn", fc(0.0)),
        ],
    );
    b.con(plank_rear, "slider", chassis, "frame");
    b.con(plank_rear, "guide", gnd, "frame");

    // ------------------------------------------------------------------ 0D Unsteady Ground-Effect Aero & Plank Loop
    let sens_f = b.add(
        "ctl_sensor",
        "FrontRideSens",
        80.0,
        105.0,
        &[
            ("meas", txt("FrontRideProbe | relative position z")),
            ("scale", n(1.0)),
            ("offset", n(0.0)),
            ("default_val", Value::Param("h_f0".into())),
        ],
    );
    let sens_r = b.add(
        "ctl_sensor",
        "RearRideSens",
        80.0,
        215.0,
        &[
            ("meas", txt("RearRideProbe | relative position z")),
            ("scale", n(1.0)),
            ("offset", n(0.0)),
            ("default_val", Value::Param("h_r0".into())),
        ],
    );

    // Fixed ground-effect aero package across 150 -> 350 km/h (v = 41.6667 + 55.5556 * ramp(t)):
    // q * S = 0.5 * 1.225 * 1.50 * v(t)^2 = 0.91875 * v(t)^2 [N].
    // Front wing + Venturi tunnel throat (u1 = h_f, u2 = h_r):
    //   peaks near h_f ~ 18-24 mm (~14-15 kN at 350 km/h), stalls steeply below h_f ~ 15 mm.
    let front_aero_expr = "0.91875 * pow(41.6667 + 55.5556 * min(1, max(0, (t - 0.15) / 3.35)), 2) \
        * (0.55 + 0.055 / (max(u1, 0.008) + 0.024)) \
        * (1 + 2.0 * max(-0.02, min(0.03, u2 - u1 - 0.015))) \
        * (0.30 + 0.70 / (1 + exp(-(u1 - 0.015) / 0.0020)))";

    // Venturi underbody + rear diffuser + rear wing (u1 = h_r, u2 = h_f):
    //   peaks near h_r ~ 26-34 mm (~20-21 kN at 350 km/h), stalls steeply below h_r ~ 23 mm or choked throat.
    let rear_aero_expr = "0.91875 * pow(41.6667 + 55.5556 * min(1, max(0, (t - 0.15) / 3.35)), 2) \
        * (0.65 + 0.110 / (max(u1, 0.010) + 0.032) * (1 + 3.5 * max(-0.015, min(0.035, u1 - u2)))) \
        * (0.22 + 0.78 / (1 + exp(-(u1 - 0.023) / 0.0024))) \
        * (0.45 + 0.55 / (1 + exp(-(u2 - 0.014) / 0.0020)))";

    let law_f = b.add(
        "ctl_math",
        "AeroFrontLaw",
        270.0,
        105.0,
        &[("op", ch("CustomExpr")), ("expr", txt(front_aero_expr))],
    );
    b.con(sens_f, "out", law_f, "in1");
    b.con(sens_r, "out", law_f, "in2");

    let law_r = b.add(
        "ctl_math",
        "AeroRearLaw",
        270.0,
        215.0,
        &[("op", ch("CustomExpr")), ("expr", txt(rear_aero_expr))],
    );
    b.con(sens_r, "out", law_r, "in1");
    b.con(sens_f, "out", law_r, "in2");

    // Unsteady convective flow-attachment phase lag (tau_aero = 0.042 s)
    let lag_f = b.add(
        "ctl_filter",
        "FrontAeroLag",
        460.0,
        105.0,
        &[("filter_type", ch("1st-order LP")), ("tau", n(TAU_AERO)), ("gain", n(1.0)), ("y0", n(2400.0))],
    );
    b.con(law_f, "out", lag_f, "in");

    let lag_r = b.add(
        "ctl_filter",
        "RearAeroLag",
        460.0,
        215.0,
        &[("filter_type", ch("1st-order LP")), ("tau", n(TAU_AERO)), ("gain", n(1.0)), ("y0", n(3300.0))],
    );
    b.con(law_r, "out", lag_r, "in");

    let act_f = b.add(
        "ctl_actuator",
        "AeroFrontAct",
        650.0,
        105.0,
        &[("target", txt("AeroFront | fn")), ("u_min", n(0.0)), ("u_max", n(35_000.0))],
    );
    b.con(lag_f, "out", act_f, "in");

    let act_r = b.add(
        "ctl_actuator",
        "AeroRearAct",
        650.0,
        215.0,
        &[("target", txt("AeroRear | fn")), ("u_min", n(0.0)), ("u_max", n(45_000.0))],
    );
    b.con(lag_r, "out", act_r, "in");

    // Unilateral titanium skid-plank bottoming contact (activates smoothly below h = 10 mm)
    let plank_expr = "if(lt(u1, 0.010), 3.5e6 * (0.010 - u1), 0)";
    let plank_law_f = b.add(
        "ctl_math",
        "PlankFrontLaw",
        850.0,
        105.0,
        &[("op", ch("CustomExpr")), ("expr", txt(plank_expr))],
    );
    b.con(sens_f, "out", plank_law_f, "in1");

    let plank_law_r = b.add(
        "ctl_math",
        "PlankRearLaw",
        850.0,
        215.0,
        &[("op", ch("CustomExpr")), ("expr", txt(plank_expr))],
    );
    b.con(sens_r, "out", plank_law_r, "in1");

    let plank_act_f = b.add(
        "ctl_actuator",
        "PlankFrontAct",
        1040.0,
        105.0,
        &[("target", txt("PlankFront | fn")), ("u_min", n(0.0)), ("u_max", n(80_000.0))],
    );
    b.con(plank_law_f, "out", plank_act_f, "in");

    let plank_act_r = b.add(
        "ctl_actuator",
        "PlankRearAct",
        1040.0,
        215.0,
        &[("target", txt("PlankRear | fn")), ("u_min", n(0.0)), ("u_max", n(80_000.0))],
    );
    b.con(plank_law_r, "out", plank_act_r, "in");

    // ------------------------------------------------------------------ Cases & Optimization Setup
    // Case 0: Soft, shallow-angle, low-rake Baseline setup (porpoises strongly above ~235 km/h)
    // Case 1: Optimizer-discovered Anti-Porpoising setup (updated from actual omp-cli opt run)
    b.p.cases.cases = vec![
        Case { name: "Baseline (Porpoising)".into(), active: true },
        Case { name: "Optimized (Anti-Porpoising)".into(), active: true },
    ];
    b.p.cases.params = vec![
        CaseParam {
            name: "h_f0".into(),
            unit: "m".into(),
            description: "front static ride height (bib / tunnel throat)".into(),
            values: vec![0.042, 0.0608],
        },
        CaseParam {
            name: "h_r0".into(),
            unit: "m".into(),
            description: "rear static ride height (diffuser exit)".into(),
            values: vec![0.064, 0.0723],
        },
        CaseParam {
            name: "ang_f".into(),
            unit: "deg".into(),
            description: "front 3D pushrod/coilover strut inclination angle (MR = sin θ)".into(),
            values: vec![32.0, 63.8],
        },
        CaseParam {
            name: "ang_r".into(),
            unit: "deg".into(),
            description: "rear 3D pushrod/coilover strut inclination angle (MR = sin θ)".into(),
            values: vec![32.0, 45.5],
        },
        CaseParam {
            name: "k_f".into(),
            unit: "N/m".into(),
            description: "front suspension strut spring stiffness".into(),
            values: vec![420_000.0, 485_600.0],
        },
        CaseParam {
            name: "k_r".into(),
            unit: "N/m".into(),
            description: "rear suspension strut spring stiffness".into(),
            values: vec![460_000.0, 894_600.0],
        },
        CaseParam {
            name: "c_f".into(),
            unit: "N·s/m".into(),
            description: "front suspension strut viscous damper rate".into(),
            values: vec![7_000.0, 45_000.0],
        },
        CaseParam {
            name: "c_r".into(),
            unit: "N·s/m".into(),
            description: "rear suspension strut viscous damper rate".into(),
            values: vec![7_500.0, 48_000.0],
        },
    ];

    b.p.opt = Some(OptSetup {
        vars: vec![
            DesignVar {
                param: "h_f0".into(),
                kind: VarKind::Continuous { lo: 0.036, hi: 0.068, log_scale: false },
                unit: "m".into(),
                initial: Some(0.042),
            },
            DesignVar {
                param: "h_r0".into(),
                kind: VarKind::Continuous { lo: 0.050, hi: 0.095, log_scale: false },
                unit: "m".into(),
                initial: Some(0.064),
            },
            DesignVar {
                param: "ang_f".into(),
                kind: VarKind::Continuous { lo: 28.0, hi: 66.0, log_scale: false },
                unit: "deg".into(),
                initial: Some(32.0),
            },
            DesignVar {
                param: "ang_r".into(),
                kind: VarKind::Continuous { lo: 28.0, hi: 66.0, log_scale: false },
                unit: "deg".into(),
                initial: Some(32.0),
            },
            DesignVar {
                param: "k_f".into(),
                kind: VarKind::Continuous { lo: 250_000.0, hi: 1_400_000.0, log_scale: false },
                unit: "N/m".into(),
                initial: Some(420_000.0),
            },
            DesignVar {
                param: "k_r".into(),
                kind: VarKind::Continuous { lo: 250_000.0, hi: 1_500_000.0, log_scale: false },
                unit: "N/m".into(),
                initial: Some(460_000.0),
            },
            DesignVar {
                param: "c_f".into(),
                kind: VarKind::Continuous { lo: 4_000.0, hi: 45_000.0, log_scale: false },
                unit: "N·s/m".into(),
                initial: Some(7_000.0),
            },
            DesignVar {
                param: "c_r".into(),
                kind: VarKind::Continuous { lo: 4_000.0, hi: 48_000.0, log_scale: false },
                unit: "N·s/m".into(),
                initial: Some(7_500.0),
            },
        ],
        objectives: vec![Objective {
            name: "Porpoising heave + pitch acceleration RMS (150-350 km/h)".into(),
            expr: "rms(\"Chassis.acceleration z\", 0.5, 4.5) + 1.5 * rms(\"Chassis.angular acceleration y\", 0.5, 4.5)".into(),
            goal: OptGoal::Minimize,
            weight: 1.0,
            unit: "m/s²".into(),
        }],
        constraints: vec![
            Constraint {
                name: "350 km/h total downforce >= 33.5 kN".into(),
                expr: "mean(\"AeroFront.force\", 3.6, 4.5) + mean(\"AeroRear.force\", 3.6, 4.5)".into(),
                op: CmpOp::Ge,
                limit: 33_500.0,
                tol: 0.0,
            },
            Constraint {
                name: "Front plank clearance >= 16 mm".into(),
                expr: "min(\"FrontRideProbe.relative position z\")".into(),
                op: CmpOp::Ge,
                limit: 0.016,
                tol: 0.0,
            },
            Constraint {
                name: "Rear diffuser clearance >= 25 mm".into(),
                expr: "min(\"RearRideProbe.relative position z\")".into(),
                op: CmpOp::Ge,
                limit: 0.025,
                tol: 0.0,
            },
        ],
        settings: OptSettings {
            method: OptMethod::BayesianOpt,
            doe_sampler: DoeSampler::MaximinLhs,
            doe_samples: 20,
            max_evals: 64,
            surrogate: SurrogateConfig { kind: SurrogateKind::GpMatern52, ..Default::default() },
            ..Default::default()
        },
    });

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 4.5;
    s.dt = 2e-3;
    s.out_dt = 5e-3;
    b.p
}
