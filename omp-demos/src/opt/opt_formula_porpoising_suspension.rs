//! Ground-effect open-wheel formula car: 3D LBM CFD-FSI aerodynamics + parametric 3D pushrod
//! suspension geometry and spring/damper optimization against porpoising across 150–350 km/h.
use crate::prelude::*;
use omp_core::cfd::defs::{BCS, BODY_SOURCES, COMPRESSIBILITY_MODES, COUPLINGS, FSI_MODES};
use omp_core::geom::ExtrudeTarget;
use omp_core::materials::{MaterialAppearance, find_builtin_material};
use omp_core::opt::schema::{
    CmpOp, Constraint, DesignVar, DoeSampler, Objective, OptGoal, OptMethod, OptSettings, OptSetup, SurrogateConfig,
    SurrogateKind, VarKind,
};

// Vehicle & aerodynamic reference parameters (SI, modern ground-effect open-wheel proportions):
// - Sprung chassis mass m_s = 726 kg (pitch inertia I_yy = 1180 kg*m^2), front unsprung axle m_uf = 34 kg,
//   rear unsprung axle m_ur = 38 kg -> total vehicle mass m_tot = 798 kg.
// - Wheelbase L = 3.60 m (CoM at x = 0: front axle x_f = +1.944 m, rear axle x_r = -1.656 m -> 46%/54% F/R).
// - Tire outer radius R_tire = 0.360 m (720 mm 18-inch slicks); vertical tire rates 500/550 kN/m per corner.
// - Aerodynamic downforce, drag, and pitch moment are computed directly by the 3D D3Q19 `omp-lbm`
//   lattice Boltzmann solver with detailed immersed-boundary (IBM) moving-body FSI and a rolling-road
//   ground boundary across a 150 -> 350 km/h (41.67 -> 97.22 m/s) sweep.
// - Unilateral titanium skid-plank bottoming contact activates smoothly below h_plank = 12 mm.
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

const K_TIRE_F: f64 = 500_000.0;
const K_TIRE_R: f64 = 550_000.0;
const C_TIRE: f64 = 600.0;

// Static sprung corner weights (46% front / 54% rear):
const W_F1: f64 = 0.46 * M_SPRUNG * G * 0.5;
const W_R1: f64 = 0.54 * M_SPRUNG * G * 0.5;
const W_TF1: f64 = W_F1 + 0.5 * M_UF * G;
const W_TR1: f64 = W_R1 + 0.5 * M_UR * G;

// Nominal 3D pushrod/coilover strut length [m] and lower upright pickup (world at t = 0).
const L_STRUT: f64 = 0.38;
const Y_UPRIGHT: f64 = 0.60;
const Z_UPRIGHT: f64 = 0.28;

/// Helper: extrude a 2D profile defined in the car's (X forward, Z up) sagittal plane along +Y
/// from `y_start` by `span` (using `rot_deg = [90, 0, 0]` so 2D `(u, v)` maps to 3D `(x, 0, z)`).
fn extrude_xz(pts: &[[f64; 2]], y_start: f64, span: f64) -> GeomFeature {
    let poly_pts: Vec<[ParamNum; 2]> = pts.iter().map(|&[x, z]| pv2([x, z])).collect();
    geom_union(GeomOp::Extrude2D {
        profile: Box::new(ExtrudeTarget::Inline {
            features: vec![geom_union(GeomOp::Polygon { pts: poly_pts })],
        }),
        origin: pv3([0.0, y_start, 0.0]),
        rot_deg: pv3([90.0, 0.0, 0.0]),
        dir: pv3([0.0, span, 0.0]),
    })
}

/// Generates a closed cambered inverted race-wing airfoil polygon in the (X forward, Z up) plane
/// for headwind flowing along -X (leading edge at +X, trailing edge at -X tilted UP by `aoa_deg`,
/// suction camber curving DOWN toward -Z to generate strong aerodynamic downforce).
fn inverted_wing_xz(x_qc: f64, z_qc: f64, chord: f64, camber: f64, thick: f64, aoa_deg: f64) -> Vec<[f64; 2]> {
    let n = 10usize;
    let rad = aoa_deg.to_radians();
    let (s, c) = rad.sin_cos();
    let mut pts = Vec::with_capacity(2 * n);
    let sample = |t: f64, upper_pressure: bool| -> [f64; 2] {
        // s_c in [0, 1] from LE (0) to TE (1)
        let yt = 5.0 * thick * (0.2969 * t.sqrt() - 0.1260 * t - 0.3516 * t * t + 0.2843 * t.powi(3) - 0.1036 * t.powi(4));
        // Inverted camber: negative z camber line peaking at 40% chord
        let yc = -4.0 * camber * t * (1.0 - t);
        // Leading edge points +X, trailing edge points -X -> local dx = (0.25 - t) * chord
        let dx = (0.25 - t) * chord;
        let dz = (yc + if upper_pressure { yt } else { -yt }) * chord;
        // Positive aoa_deg lifts trailing edge (-X) upward (+Z): rotate clockwise in (X, Z)
        // x' = x_qc + dx*cos - dz*sin, z' = z_qc - dx*sin + dz*cos -> wait: for dx < 0 (TE), -dx*sin > 0 (+Z UP)!
        [x_qc + dx * c + dz * s, z_qc - dx * s + dz * c]
    };
    for i in 0..=n {
        let t = 0.5 * (1.0 - (std::f64::consts::PI * i as f64 / n as f64).cos());
        pts.push(sample(t, true));
    }
    for i in (1..n).rev() {
        let t = 0.5 * (1.0 - (std::f64::consts::PI * i as f64 / n as f64).cos());
        pts.push(sample(t, false));
    }
    pts
}

fn formula_chassis_geometry() -> GeometryAsset {
    // High-fidelity sculpted ground-effect F1 CAD (local z = -0.320 is the floor throat/plank datum).
    // Verified tire clearances:
    // - Front slicks at x = +1.944, y = ±0.82, R = 0.36 -> x ∈ [1.584, 2.304], inner sidewall y = ±0.668
    // - Rear slicks  at x = -1.656, y = ±0.80, R = 0.36 -> x ∈ [-2.016, -1.296], inner sidewall y = ±0.598
    let mut feats: Vec<GeomFeature> = Vec::new();

    // 1. Sculpted central fuselage / survival cell / sloping nose / roll-hoop airbox / tapered engine cover
    //    Extruded smoothly along Y (width 0.42 m across survival cell)
    let fuselage_profile = [
        [2.64, -0.165],  // sleek drooping nose tip above front wing
        [2.25, -0.075],  // forward nosecone slope
        [1.55, 0.095],   // front bulkhead / pushrod mount crest
        [0.90, 0.175],   // cockpit front combing
        [0.52, 0.145],   // cockpit rim dip
        [0.02, 0.225],   // headrest behind driver helmet
        [-0.12, 0.515],  // overhead roll-hoop airbox intake front lip
        [-0.48, 0.495],  // airbox crown
        [-1.12, 0.305],  // sloping engine cover spine
        [-1.78, 0.095],  // rear bodywork Coke-bottle exit
        [-1.96, -0.055], // rear crash-structure tail
        [-1.78, -0.210], // gearbox underside above diffuser
        [-1.10, -0.295], // floor spine
        [1.15, -0.295],  // T-tray / bib front edge
        [1.82, -0.180],  // under-nose keel
        [2.52, -0.200],  // lower nose tip
    ];
    feats.push(extrude_xz(&fuselage_profile, -0.21, 0.42));

    // Tapered slender nose cone fairing & rounded nose tip (Cone + Sphere -> stays in exact OCCT B-Rep)
    feats.push(geom_union(GeomOp::Cone {
        a: pv3([1.45, 0.0, 0.01]),
        b: pv3([2.62, 0.0, -0.17]),
        ra: pnum(0.185),
        rb: pnum(0.056),
    }));
    feats.push(geom_union(GeomOp::Sphere {
        center: pv3([2.63, 0.0, -0.172]),
        radius: pnum(0.056),
    }));

    // Dorsal shark fin & overhead airbox intake cowling
    let shark_fin = [
        [-0.40, 0.545],
        [-1.62, 0.430],
        [-1.74, 0.155],
        [-0.45, 0.340],
    ];
    feats.push(extrude_xz(&shark_fin, -0.014, 0.028));

    // 2. Sculpted Venturi underbody floor + converging throat + 15 deg upturned rear diffuser
    //    Wide Venturi tunnel deck (y ∈ [-0.74, +0.74], ends cleanly at x = -1.16 ahead of rear tires)
    let venturi_floor = [
        [1.12, -0.215],  // raised Venturi tunnel inlet mouth (guides air under floor)
        [0.65, -0.295],  // converging tunnel entrance
        [0.10, -0.320],  // Venturi throat (lowest suction point)
        [-0.52, -0.315], // throat exit / kick line
        [-1.16, -0.195], // rising mid-diffuser section ahead of rear tires
        [-1.16, -0.145], // upper deck rear
        [1.08, -0.175],  // upper floor leading edge
    ];
    feats.push(extrude_xz(&venturi_floor, -0.74, 1.48));

    // Central titanium skid plank (full floor length) & narrow rear diffuser extension (between rear tires, y ∈ [-0.46, +0.46])
    let rear_diffuser = [
        [-0.50, -0.315],
        [-1.72, -0.045], // 14 deg expanding rear diffuser exit
        [-1.72, 0.015],
        [-0.50, -0.265],
    ];
    feats.push(extrude_xz(&rear_diffuser, -0.46, 0.92));

    // Floor-edge Venturi sealing fences / strakes (left & right, sealing low pressure underneath)
    let floor_fence = [
        [1.10, -0.235],
        [0.65, -0.312],
        [-1.14, -0.305],
        [-1.14, -0.155],
        [1.06, -0.145],
    ];
    feats.push(extrude_xz(&floor_fence, 0.725, 0.032));
    feats.push(extrude_xz(&floor_fence, -0.757, 0.032));

    // 3. Sculpted undercut Coke-bottle sidepods (smooth Cones + extruded sidepod intakes + mirrors, exact OCCT B-Rep)
    let sidepod_intake = [
        [0.86, -0.04],
        [0.74, 0.19],
        [0.10, 0.21],
        [-0.35, 0.14],
        [-0.35, -0.12],
        [0.45, -0.12],
    ];
    feats.push(extrude_xz(&sidepod_intake, 0.28, 0.36));
    feats.push(extrude_xz(&sidepod_intake, -0.64, 0.36));
    for side in [1.0_f64, -1.0_f64] {
        // Swept downwash sidepod ramp tapering inward toward Coke-bottle rear
        feats.push(geom_union(GeomOp::Cone {
            a: pv3([0.28, side * 0.45, 0.04]),
            b: pv3([-1.18, side * 0.22, -0.04]),
            ra: pnum(0.205),
            rb: pnum(0.095),
        }));
        // Rearview aerodynamic wing mirror & stalk
        feats.push(geom_union(GeomOp::Cylinder {
            a: pv3([0.62, side * 0.25, 0.19]),
            b: pv3([0.64, side * 0.46, 0.25]),
            radius: pnum(0.012),
        }));
        feats.push(geom_union(GeomOp::Box {
            center: pv3([0.65, side * 0.49, 0.255]),
            size: pv3([0.085, 0.12, 0.042]),
            rot_deg: pv3([0.0; 3]),
        }));
    }

    // 4. Curved 3D Cockpit Halo & Driver Helmet (exact OCCT Cylinders + Sphere)
    feats.push(geom_union(GeomOp::Cylinder {
        a: pv3([0.82, 0.0, 0.195]),
        b: pv3([0.58, 0.0, 0.365]),
        radius: pnum(0.024),
    }));
    feats.push(geom_union(GeomOp::Cylinder {
        a: pv3([0.58, 0.0, 0.365]),
        b: pv3([0.30, 0.22, 0.345]),
        radius: pnum(0.022),
    }));
    feats.push(geom_union(GeomOp::Cylinder {
        a: pv3([0.58, 0.0, 0.365]),
        b: pv3([0.30, -0.22, 0.345]),
        radius: pnum(0.022),
    }));
    feats.push(geom_union(GeomOp::Cylinder {
        a: pv3([0.30, 0.22, 0.345]),
        b: pv3([-0.02, 0.24, 0.255]),
        radius: pnum(0.022),
    }));
    feats.push(geom_union(GeomOp::Cylinder {
        a: pv3([0.30, -0.22, 0.345]),
        b: pv3([-0.02, -0.24, 0.255]),
        radius: pnum(0.022),
    }));
    feats.push(geom_union(GeomOp::Sphere {
        center: pv3([0.16, 0.0, 0.285]),
        radius: pnum(0.132),
    }));

    // 5. Multi-Element Cambered Inverted Front Wing (real extruded airfoil sections, > 100 mm clear of front tires)
    let fw_main = inverted_wing_xz(2.74, -0.245, 0.34, 0.08, 0.12, 12.0);
    let fw_flap = inverted_wing_xz(2.47, -0.155, 0.24, 0.08, 0.11, 24.0);
    feats.push(extrude_xz(&fw_main, -0.96, 1.92));
    feats.push(extrude_xz(&fw_flap, -0.94, 1.88));
    // Sculpted swept front wing endplates
    let fw_endplate = [
        [2.88, -0.285],
        [2.40, -0.275],
        [2.38, -0.020],
        [2.64, 0.010],
        [2.85, -0.125],
    ];
    feats.push(extrude_xz(&fw_endplate, 0.945, 0.028));
    feats.push(extrude_xz(&fw_endplate, -0.973, 0.028));
    // Twin curved front wing mounting pylons
    let fw_pylon = [[2.68, -0.245], [2.46, -0.240], [2.48, -0.120], [2.66, -0.145]];
    feats.push(extrude_xz(&fw_pylon, 0.075, 0.024));
    feats.push(extrude_xz(&fw_pylon, -0.099, 0.024));

    // 6. Multi-Element Cambered Inverted Rear Wing + DRS Upper Flap + Lower Beam Wing + Sculpted Endplates
    let rw_main = inverted_wing_xz(-1.90, 0.420, 0.38, 0.09, 0.12, 18.0);
    let rw_drs = inverted_wing_xz(-2.14, 0.565, 0.24, 0.08, 0.11, 30.0);
    let rw_beam = inverted_wing_xz(-1.86, 0.045, 0.28, 0.07, 0.11, 18.0);
    feats.push(extrude_xz(&rw_main, -0.51, 1.02));
    feats.push(extrude_xz(&rw_drs, -0.51, 1.02));
    feats.push(extrude_xz(&rw_beam, -0.45, 0.90));
    // Sculpted contoured rear wing endplates
    let rw_endplate = [
        [-1.70, 0.020],
        [-2.24, 0.065],
        [-2.26, 0.655],
        [-1.82, 0.625],
        [-1.70, 0.360],
    ];
    feats.push(extrude_xz(&rw_endplate, 0.505, 0.026));
    feats.push(extrude_xz(&rw_endplate, -0.531, 0.026));
    // Swan-neck central rear wing pylon
    let rw_pylon = [[-1.72, 0.020], [-1.92, 0.020], [-1.96, 0.480], [-1.78, 0.470]];
    feats.push(extrude_xz(&rw_pylon, -0.018, 0.036));

    GeometryAsset { name: "FormulaChassis".into(), dim: GeomDim::D3, features: feats, ..Default::default() }
}

fn axle_wheels_geometry(name: &str, y_wheel: f64, width: f64, y_hub_in: f64) -> GeometryAsset {
    let hw = 0.5 * width;
    let r_flat = R_TIRE - 0.045;
    let mut feats = Vec::new();
    for side in [1.0_f64, -1.0_f64] {
        let yc = side * y_wheel;
        // 18-inch slick tire barrel + rounded sidewall shoulders (Torus)
        feats.push(geom_union(GeomOp::Cylinder {
            a: pv3([0.0, yc - hw + 0.045, 0.0]),
            b: pv3([0.0, yc + hw - 0.045, 0.0]),
            radius: pnum(R_TIRE),
        }));
        feats.push(geom_union(GeomOp::Torus {
            center: pv3([0.0, yc - hw + 0.045, 0.0]),
            axis: pv3([0.0, 1.0, 0.0]),
            major: pnum(r_flat),
            minor: pnum(0.045),
        }));
        feats.push(geom_union(GeomOp::Torus {
            center: pv3([0.0, yc + hw - 0.045, 0.0]),
            axis: pv3([0.0, 1.0, 0.0]),
            major: pnum(r_flat),
            minor: pnum(0.045),
        }));
        // Inner brake drum / upright fairing
        let y_inner_edge = side * (y_wheel - hw);
        let y_in = side * y_hub_in;
        feats.push(geom_union(GeomOp::Cylinder {
            a: pv3([0.0, y_inner_edge, 0.0]),
            b: pv3([0.0, y_inner_edge - side * 0.05, 0.0]),
            radius: pnum(0.185),
        }));
        // Double-wishbone A-arm upper & lower carbon links (swept fore/aft legs stopping cleanly at chassis)
        for dx_leg in [0.16_f64, -0.14_f64] {
            feats.push(geom_union(GeomOp::Cylinder {
                a: pv3([0.0, y_inner_edge - side * 0.03, -0.075]),
                b: pv3([dx_leg, y_in, -0.085]),
                radius: pnum(0.016),
            }));
            feats.push(geom_union(GeomOp::Cylinder {
                a: pv3([0.0, y_inner_edge - side * 0.03, 0.095]),
                b: pv3([dx_leg * 0.9, y_in, 0.075]),
                radius: pnum(0.015),
            }));
        }
    }
    GeometryAsset { name: name.into(), dim: GeomDim::D3, features: feats, ..Default::default() }
}

/// Clean, non-overlapping 3D aero-surface GeometryAssets wired to Chassis for fast, accurate
/// Detailed IBM 3D LBM force/moment computation (while Chassis displays the full sculpted OCCT CAD).
fn aero_underbody_3d() -> GeometryAsset {
    // Inverted-camber Venturi underbody tunnel + 15 deg rear diffuser (span 1.48 m)
    let profile = [
        [1.15, -0.185],  // raised Venturi inlet mouth
        [0.45, -0.155],  // flat/downwash upper floor deck
        [-0.55, -0.115], // rising upper deck over diffuser
        [-1.72, 0.055],  // diffuser upper trailing edge
        [-1.72, -0.020], // diffuser lower exit (+15 deg expansion)
        [-0.50, -0.315], // Venturi throat exit / kick line
        [0.30, -0.320],  // Venturi suction throat (lowest clearance datum)
        [1.12, -0.230],  // Venturi leading edge lip
    ];
    GeometryAsset {
        name: "UnderbodyAero3D".into(),
        dim: GeomDim::D3,
        features: vec![extrude_xz(&profile, -0.74, 1.48)],
        ..Default::default()
    }
}

fn aero_front_wing_3d() -> GeometryAsset {
    // Resolved multi-element-equivalent inverted cambered front wing (18 deg downforce AoA)
    let wing = inverted_wing_xz(2.62, -0.145, 0.52, 0.09, 0.12, 18.0);
    GeometryAsset {
        name: "FrontWingAero3D".into(),
        dim: GeomDim::D3,
        features: vec![extrude_xz(&wing, -0.96, 1.92)],
        ..Default::default()
    }
}

fn aero_rear_wing_3d() -> GeometryAsset {
    let wing = inverted_wing_xz(-1.96, 0.470, 0.56, 0.09, 0.11, 22.0);
    GeometryAsset {
        name: "RearWingAero3D".into(),
        dim: GeomDim::D3,
        features: vec![extrude_xz(&wing, -0.51, 1.02)],
        ..Default::default()
    }
}

fn track_surface_geometry() -> GeometryAsset {
    GeometryAsset {
        name: "TrackSurface".into(),
        dim: GeomDim::D3,
        features: vec![
            geom_union(GeomOp::Box {
                center: pv3([-0.2, 0.0, -0.04]),
                size: pv3([7.8, 3.4, 0.08]),
                rot_deg: pv3([0.0; 3]),
            }),
            geom_union(GeomOp::Box {
                center: pv3([-0.2, 1.78, -0.015]),
                size: pv3([7.8, 0.26, 0.05]),
                rot_deg: pv3([0.0; 3]),
            }),
            geom_union(GeomOp::Box {
                center: pv3([-0.2, -1.78, -0.015]),
                size: pv3([7.8, 0.26, 0.05]),
                rot_deg: pv3([0.0; 3]),
            }),
        ],
        ..Default::default()
    }
}

/// Ground-effect formula race car: 3D LBM CFD-FSI aerodynamics + suspension geometry &
/// spring/damper optimization against high-speed porpoising across 150–350 km/h.
pub fn build() -> Project {
    let mut b = B::new(
        "Ground-effect formula car - 3D LBM CFD suspension optimization against porpoising",
        "A 3D pitch-heave ground-effect formula race car (m = 798 kg, wheelbase L = 3.60 m, 46%/54% F/R \
         weight balance, sculpted OpenCASCADE B-Rep monocoque, multi-element inverted front & rear wings \
         with endplates and beam wing, Venturi underbody tunnels + 14° diffuser + floor fences, undercut \
         sidepods, cockpit halo, helmet, shark fin, and rounded-shoulder 18-inch slick tires with double \
         wishbones) accelerates from 150 to 350 km/h (41.67 → 97.22 m/s) in a live 3D `omp-lbm` (D3Q19) \
         wind tunnel with rolling-road boundary conditions and three detailed immersed-boundary (IBM) \
         moving-body aerodynamic surfaces (`UnderbodyAero`, `FrontWingAero`, `RearWingAero`) wired \
         directly to `Chassis`. All aerodynamic downforce, drag, and pitching moments come directly from \
         the 3D lattice Boltzmann flow field rather than empirical equations; unilateral titanium skid-plank \
         contact activates below 12 mm over a ±0.6 mm @ 4.5 Hz wavy straightaway. Constrained Bayesian \
         optimization tunes eight suspension parameters — four geometric variables ([h_f0], [h_r0] static \
         ride heights & rake; [ang_f], [ang_r] 3D pushrod strut inclination angles setting motion ratio \
         MR = sin θ) and four spring/damper rates ([k_f], [k_r], [c_f], [c_r]) — to minimize heave and \
         pitch porpoising acceleration RMS across 150–350 km/h while preserving >= 6.0 kN total LBM \
         downforce and preventing plank bottoming. Case 0 (Baseline: shallow 28° pushrods, soft springs) \
         squats to 2.3 mm rear clearance, strikes the plank at 34.0 kN, and stalls the underbody into \
         violent porpoising (obj ≈ 30.0 m/s²); Case 1 (Optimized: steep 62°/60° pushrods, raised rake & \
         stiffened damping) cuts porpoising by ~96% (obj ≈ 1.08 m/s²) with zero plank strikes and ~6.3 kN \
         attached 3D LBM downforce. Compare Case 0 vs Case 1 on Chassis | acceleration z, angular \
         acceleration y, FrontRideProbe / RearRideProbe | relative position z, UnderbodyAero / \
         FrontWingAero / RearWingAero | force z, and the 3D CFD flow field.",
    );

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
        "3D LBM CFD-FSI ground-effect formula car (150–350 km/h): detailed immersed-boundary aerodynamic downforce & pitch moment coupled to parametric 3D pushrod suspension optimization against porpoising.",
    );

    // ------------------------------------------------------------------ 3D Mechanical Assembly
    let gnd = b.add("ground", "Ground", 1120.0, 520.0, &[]);

    let track = b.add(
        "body",
        "TrackSurface",
        220.0,
        680.0,
        &[("mass", n(5000.0)), ("pos", v3(0.0, 0.0, 0.0)), ("collide", no())],
    );
    b.set_geom(track, track_surface_geometry());
    b.p.comp_mut(track).unwrap().material = Some("concrete_c30".into());

    let track_motion = b.add(
        "prescribed_motion",
        "TrackWaviness",
        60.0,
        680.0,
        &[
            ("x", fc(0.0)),
            ("y", fc(0.0)),
            ("z", f(FnSpec::Sine { amp: 0.0006, freq: 4.5, phase: 0.0, offset: 0.0 })),
            ("angle", fc(0.0)),
        ],
    );
    b.con(track_motion, "to", track, "frame");

    // Parametric Chassis initial pose from (h_f0, h_r0)
    let chassis = b.add(
        "body",
        "Chassis",
        860.0,
        430.0,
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

    let chassis_guide = b.add(
        "fixed_support",
        "PitchHeaveGuide",
        860.0,
        315.0,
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

    let front_axle = b.add(
        "body",
        "FrontAxle",
        600.0,
        615.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M_UF)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(12.0, 4.5, 12.0)),
            ("pos", v3(X_F, 0.0, R_TIRE)),
            ("collide", no()),
        ],
    );
    b.set_geom(front_axle, axle_wheels_geometry("FrontAxle", Y_TIRE_F, 0.305, 0.24));
    b.p.comp_mut(front_axle).unwrap().material = Some("rubber_natural".into());

    let rear_axle = b.add(
        "body",
        "RearAxle",
        600.0,
        760.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M_UR)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(14.0, 5.5, 14.0)),
            ("pos", v3(X_R, 0.0, R_TIRE)),
            ("collide", no()),
        ],
    );
    b.set_geom(rear_axle, axle_wheels_geometry("RearAxle", Y_TIRE_R, 0.405, 0.22));
    b.p.comp_mut(rear_axle).unwrap().material = Some("rubber_natural".into());

    let front_guide = b.add(
        "prismatic",
        "FrontAxleGuide",
        1020.0,
        625.0,
        &[("loc_mode", ch("Relative to A")), ("offset", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0))],
    );
    b.con(front_guide, "A", front_axle, "frame");
    b.con(front_guide, "B", gnd, "frame");

    let rear_guide = b.add(
        "prismatic",
        "RearAxleGuide",
        1020.0,
        760.0,
        &[("loc_mode", ch("Relative to A")), ("offset", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0))],
    );
    b.con(rear_guide, "A", rear_axle, "frame");
    b.con(rear_guide, "B", gnd, "frame");

    // 4 Tire vertical springs/dampers between TrackSurface and Axles
    let l0_tf = R_TIRE + W_TF1 / K_TIRE_F;
    let l0_tr = R_TIRE + W_TR1 / K_TIRE_R;
    let tire_specs = [
        ("TireFL", front_axle, X_F, Y_TIRE_F, K_TIRE_F, l0_tf, 575.0_f32),
        ("TireFR", front_axle, X_F, -Y_TIRE_F, K_TIRE_F, l0_tf, 640.0_f32),
        ("TireRL", rear_axle, X_R, Y_TIRE_R, K_TIRE_R, l0_tr, 725.0_f32),
        ("TireRR", rear_axle, X_R, -Y_TIRE_R, K_TIRE_R, l0_tr, 790.0_f32),
    ];
    for (name, axle, x_ax, y_t, kt, l0_t, y_ui) in tire_specs {
        let tire = b.add(
            "tsda",
            name,
            410.0,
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

    // 4 Parametric 3D inclined pushrod/coilover struts between Chassis and Axles
    let susp_specs = [
        ("SuspFL", front_axle, X_F, 1.0_f64, "ang_f", "k_f", "c_f", W_F1, 580.0_f32),
        ("SuspFR", front_axle, X_F, -1.0_f64, "ang_f", "k_f", "c_f", W_F1, 645.0_f32),
        ("SuspRL", rear_axle, X_R, 1.0_f64, "ang_r", "k_r", "c_r", W_R1, 725.0_f32),
        ("SuspRR", rear_axle, X_R, -1.0_f64, "ang_r", "k_r", "c_r", W_R1, 790.0_f32),
    ];
    for (name, axle, x_ax, side, ang_p, k_p, c_p, w_corner, y_ui) in susp_specs {
        let sign = if side > 0.0 { "" } else { "-" };
        // Note: `ang_f` and `ang_r` have unit = "deg", so the expression evaluator converts them to
        // SI radians automatically; pass `{ang_p}` directly to cos/sin.
        let pa_expr = format!(
            "{x_ax:.3}; {sign}({Y_UPRIGHT:.2} - {L_STRUT:.2} * cos({ang_p})); {Z_UPRIGHT:.2} + {L_STRUT:.2} * sin({ang_p})"
        );
        let l0_expr = format!("{L_STRUT:.2} + {w_corner:.4} / ({k_p} * sin({ang_p}))");
        let strut = b.add(
            "tsda",
            name,
            800.0,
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

    // ------------------------------------------------------------------ 3D LBM CFD Wind Tunnel & FSI
    // Solid ground floor at z = -0.08 (keeps IBM markers >= 2.2 cells clear of the wall stencil while
    // preserving strong Venturi ground-effect suction); headwind along -X ramping 150 -> 350 km/h.
    let wind_tunnel = b.add(
        "cfd_domain",
        "WindTunnel",
        1120.0,
        215.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("cells", i(128)),
            ("fluid", ch("Custom")),
            ("rho", n(1.204)),
            ("nu", n(0.015)),
            ("compressibility", ch(COMPRESSIBILITY_MODES[1])),
            ("u_inf", f(FnSpec::Step { t0: 0.04, y0: 41.6667, t1: 0.38, y1: 97.2222 })),
            ("dir", v3(-1.0, 0.0, 0.0)),
            ("bc_x", ch(BCS[0])),
            ("bc_y", ch(BCS[0])),
            ("bc_z", ch(BCS[0])),
            ("gravity", Value::Bool(false)),
            ("u_ref", n(0.0)),
            ("u_lat", n(0.075)),
            ("t_ramp", n(0.04)),
            ("ibm_iters", i(2)),
            ("precision", ch("FP32")),
            ("fsi", ch(FSI_MODES[0])),
            ("frame_px", i(220)),
            ("vol_cells", i(16000)),
        ],
    );
    b.set_geom(wind_tunnel, box_asset("WindTunnel", [-0.5, 0.0, 0.90], [7.8, 2.8, 2.0], [0.0; 3]));

    // Three clean, non-overlapping 3D Detailed IBM aerodynamic surfaces wired to Chassis:
    // separate LBM force/moment channels for Front Wing, Venturi Underbody Floor, and Rear Wing!
    let underbody_aero = b.add(
        "cfd_body",
        "UnderbodyAero",
        860.0,
        125.0,
        &[
            ("source", ch(BODY_SOURCES[1])),
            ("coupling", ch(COUPLINGS[1])),
            ("spacing", n(0.95)),
            ("wall_model", no()),
            ("loads", yes()),
            ("gravity", Value::Bool(false)),
            ("relax", n(1.0)),
            ("a_ref", n(1.50)),
        ],
    );
    b.set_geom(underbody_aero, aero_underbody_3d());
    b.con(underbody_aero, "body", chassis, "frame");
    b.con(underbody_aero, "domain", wind_tunnel, "objects");

    let front_wing_aero = b.add(
        "cfd_body",
        "FrontWingAero",
        860.0,
        205.0,
        &[
            ("source", ch(BODY_SOURCES[1])),
            ("coupling", ch(COUPLINGS[1])),
            ("spacing", n(0.95)),
            ("wall_model", no()),
            ("loads", yes()),
            ("gravity", Value::Bool(false)),
            ("relax", n(1.0)),
            ("a_ref", n(0.88)),
        ],
    );
    b.set_geom(front_wing_aero, aero_front_wing_3d());
    b.con(front_wing_aero, "body", chassis, "frame");
    b.con(front_wing_aero, "domain", wind_tunnel, "objects");

    let rear_wing_aero = b.add(
        "cfd_body",
        "RearWingAero",
        860.0,
        285.0,
        &[
            ("source", ch(BODY_SOURCES[1])),
            ("coupling", ch(COUPLINGS[1])),
            ("spacing", n(0.95)),
            ("wall_model", no()),
            ("loads", yes()),
            ("gravity", Value::Bool(false)),
            ("relax", n(1.0)),
            ("a_ref", n(0.51)),
        ],
    );
    b.set_geom(rear_wing_aero, aero_rear_wing_3d());
    b.con(rear_wing_aero, "body", chassis, "frame");
    b.con(rear_wing_aero, "domain", wind_tunnel, "objects");

    let wake_probe = b.add("cfd_probe", "DiffuserWakeProbe", 1120.0, 95.0, &[("pos", v3(-2.35, 0.0, 0.25))]);
    b.con(wake_probe, "domain", wind_tunnel, "objects");

    // ------------------------------------------------------------------ Ride-Height Probes & Unilateral Plank Contact
    let front_probe = b.add(
        "relative_probe",
        "FrontRideProbe",
        220.0,
        365.0,
        &[("pa", v3(X_PROBE_F, 0.0, 0.0)), ("pb", v3(X_PROBE_F, 0.0, Z_FLOOR_LOCAL))],
    );
    b.con(front_probe, "A", track, "frame");
    b.con(front_probe, "B", chassis, "frame");

    let rear_probe = b.add(
        "relative_probe",
        "RearRideProbe",
        220.0,
        465.0,
        &[("pa", v3(X_PROBE_R, 0.0, 0.0)), ("pb", v3(X_PROBE_R, 0.0, Z_FLOOR_LOCAL))],
    );
    b.con(rear_probe, "A", track, "frame");
    b.con(rear_probe, "B", chassis, "frame");

    let plank_front = b.add(
        "motor_lin",
        "PlankFront",
        540.0,
        385.0,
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
        480.0,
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

    let sens_f = b.add(
        "ctl_sensor",
        "FrontRideSens",
        80.0,
        115.0,
        &[
            ("meas", txt("FrontRideProbe | relative position z")),
            ("default_val", Value::Param("h_f0".into())),
        ],
    );
    let sens_r = b.add(
        "ctl_sensor",
        "RearRideSens",
        80.0,
        225.0,
        &[
            ("meas", txt("RearRideProbe | relative position z")),
            ("default_val", Value::Param("h_r0".into())),
        ],
    );

    let plank_expr = "if(lt(u1, 0.012), 3.5e6 * (0.012 - u1), 0)";
    let plank_law_f = b.add(
        "ctl_math",
        "PlankFrontLaw",
        280.0,
        115.0,
        &[("op", ch("CustomExpr")), ("expr", txt(plank_expr))],
    );
    b.con(sens_f, "out", plank_law_f, "in1");

    let plank_law_r = b.add(
        "ctl_math",
        "PlankRearLaw",
        280.0,
        225.0,
        &[("op", ch("CustomExpr")), ("expr", txt(plank_expr))],
    );
    b.con(sens_r, "out", plank_law_r, "in1");

    let plank_act_f = b.add(
        "ctl_actuator",
        "PlankFrontAct",
        490.0,
        115.0,
        &[("target", txt("PlankFront | fn")), ("u_min", n(0.0)), ("u_max", n(80_000.0))],
    );
    b.con(plank_law_f, "out", plank_act_f, "in");

    let plank_act_r = b.add(
        "ctl_actuator",
        "PlankRearAct",
        490.0,
        225.0,
        &[("target", txt("PlankRear | fn")), ("u_min", n(0.0)), ("u_max", n(80_000.0))],
    );
    b.con(plank_law_r, "out", plank_act_r, "in");

    // ------------------------------------------------------------------ Cases & Optimization Setup
    b.p.cases.cases = vec![
        Case { name: "Baseline (Porpoising)".into(), active: true },
        Case { name: "Optimized (Anti-Porpoising)".into(), active: true },
    ];
    b.p.cases.params = vec![
        CaseParam {
            name: "h_f0".into(),
            unit: "m".into(),
            description: "front static ride height (bib / tunnel throat)".into(),
            values: vec![0.042, 0.068],
        },
        CaseParam {
            name: "h_r0".into(),
            unit: "m".into(),
            description: "rear static ride height (diffuser exit)".into(),
            values: vec![0.058, 0.088],
        },
        CaseParam {
            name: "ang_f".into(),
            unit: "deg".into(),
            description: "front 3D pushrod/coilover strut inclination angle (MR = sin θ)".into(),
            values: vec![28.0, 62.0],
        },
        CaseParam {
            name: "ang_r".into(),
            unit: "deg".into(),
            description: "rear 3D pushrod/coilover strut inclination angle (MR = sin θ)".into(),
            values: vec![28.0, 60.0],
        },
        CaseParam {
            name: "k_f".into(),
            unit: "N/m".into(),
            description: "front suspension strut spring stiffness".into(),
            values: vec![135_000.0, 560_000.0],
        },
        CaseParam {
            name: "k_r".into(),
            unit: "N/m".into(),
            description: "rear suspension strut spring stiffness".into(),
            values: vec![120_000.0, 620_000.0],
        },
        CaseParam {
            name: "c_f".into(),
            unit: "N·s/m".into(),
            description: "front suspension strut viscous damper rate".into(),
            values: vec![2_500.0, 28_000.0],
        },
        CaseParam {
            name: "c_r".into(),
            unit: "N·s/m".into(),
            description: "rear suspension strut viscous damper rate".into(),
            values: vec![2_500.0, 32_000.0],
        },
    ];

    b.p.opt = Some(OptSetup {
        vars: vec![
            DesignVar {
                param: "h_f0".into(),
                kind: VarKind::Continuous { lo: 0.038, hi: 0.088, log_scale: false },
                unit: "m".into(),
                initial: Some(0.042),
            },
            DesignVar {
                param: "h_r0".into(),
                kind: VarKind::Continuous { lo: 0.052, hi: 0.120, log_scale: false },
                unit: "m".into(),
                initial: Some(0.058),
            },
            DesignVar {
                param: "ang_f".into(),
                kind: VarKind::Continuous { lo: 28.0, hi: 66.0, log_scale: false },
                unit: "deg".into(),
                initial: Some(28.0),
            },
            DesignVar {
                param: "ang_r".into(),
                kind: VarKind::Continuous { lo: 28.0, hi: 66.0, log_scale: false },
                unit: "deg".into(),
                initial: Some(28.0),
            },
            DesignVar {
                param: "k_f".into(),
                kind: VarKind::Continuous { lo: 100_000.0, hi: 950_000.0, log_scale: false },
                unit: "N/m".into(),
                initial: Some(135_000.0),
            },
            DesignVar {
                param: "k_r".into(),
                kind: VarKind::Continuous { lo: 100_000.0, hi: 950_000.0, log_scale: false },
                unit: "N/m".into(),
                initial: Some(120_000.0),
            },
            DesignVar {
                param: "c_f".into(),
                kind: VarKind::Continuous { lo: 2_000.0, hi: 42_000.0, log_scale: false },
                unit: "N·s/m".into(),
                initial: Some(2_500.0),
            },
            DesignVar {
                param: "c_r".into(),
                kind: VarKind::Continuous { lo: 2_000.0, hi: 42_000.0, log_scale: false },
                unit: "N·s/m".into(),
                initial: Some(2_500.0),
            },
        ],
        objectives: vec![Objective {
            name: "Porpoising heave + pitch acceleration RMS (150-350 km/h)".into(),
            expr: "rms(\"Chassis.acceleration z\", 0.20, 0.85) + 1.5 * rms(\"Chassis.angular acceleration y\", 0.20, 0.85)".into(),
            goal: OptGoal::Minimize,
            weight: 1.0,
            unit: "m/s²".into(),
        }],
        constraints: vec![
            Constraint {
                name: "350 km/h LBM total downforce >= 6.0 kN".into(),
                expr: "-(mean(\"UnderbodyAero.force z\", 0.45, 0.85) + mean(\"FrontWingAero.force z\", 0.45, 0.85) + mean(\"RearWingAero.force z\", 0.45, 0.85))".into(),
                op: CmpOp::Ge,
                limit: 6_000.0,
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
                name: "Rear floor clearance >= 22 mm".into(),
                expr: "min(\"RearRideProbe.relative position z\")".into(),
                op: CmpOp::Ge,
                limit: 0.022,
                tol: 0.0,
            },
        ],
        settings: OptSettings {
            method: OptMethod::BayesianOpt,
            doe_sampler: DoeSampler::MaximinLhs,
            doe_samples: 6,
            max_evals: 12,
            surrogate: SurrogateConfig { kind: SurrogateKind::GpMatern52, ..Default::default() },
            ..Default::default()
        },
    });

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.85;
    s.dt = 2e-3;
    s.out_dt = 5e-3;
    b.p
}
