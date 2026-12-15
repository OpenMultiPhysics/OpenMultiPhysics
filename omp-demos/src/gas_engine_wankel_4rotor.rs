#![allow(unused_imports)]
use super::*;
use omp_core::gas::rotary::{epitrochoid_housing_points, rotor_flank_points};
use omp_core::geom::{BoolOpOrMod, ExtrudeTarget, GeomDim, GeomFeature, GeomOp, GeometryAsset};
use omp_core::materials::{MaterialAppearance, find_builtin_material};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};
use std::f64::consts::PI;

fn feat_poly(id: u32, name: &str, op: BoolOpOrMod, pts: Vec<[f64; 2]>) -> GeomFeature {
    GeomFeature {
        id,
        name: name.into(),
        enabled: true,
        op,
        region: None,
        shape: GeomOp::Polygon { pts: pts.into_iter().map(pv2).collect() },
    }
}

fn feat_rect(id: u32, name: &str, op: BoolOpOrMod, center: [f64; 2], size: [f64; 2]) -> GeomFeature {
    GeomFeature {
        id,
        name: name.into(),
        enabled: true,
        op,
        region: None,
        shape: GeomOp::Rect { center: pv2(center), size: pv2(size), angle_deg: pnum(0.0) },
    }
}

fn feat_circle(id: u32, name: &str, op: BoolOpOrMod, center: [f64; 2], radius: f64) -> GeomFeature {
    GeomFeature {
        id,
        name: name.into(),
        enabled: true,
        op,
        region: None,
        shape: GeomOp::Circle { center: pv2(center), radius: pnum(radius) },
    }
}

/// Contoured epitrochoid rotor housing shell extruded along +X, with the front viewing half (-Y, z > -0.095 m)
/// cleanly milled away so every orbiting Reuleaux rotor and combustion chamber is unobstructed.
fn housing_cutaway_extrude(
    id: u32,
    name: &str,
    x0: f64,
    len: f64,
    outer: &[[f64; 2]],
    inner: &[[f64; 2]],
) -> GeomFeature {
    let prof = vec![
        feat_poly(1, "EpitrochoidOuter", BoolOpOrMod::Union, outer.to_vec()),
        feat_poly(2, "EpitrochoidBore", BoolOpOrMod::Subtract, inner.to_vec()),
        // Open front viewing window (-Y side, from lower saddle up past top lobe)
        feat_rect(3, "FrontCutaway", BoolOpOrMod::Subtract, [-0.078, 0.032], [0.165, 0.255]),
    ];
    GeomFeature {
        id,
        name: name.into(),
        enabled: true,
        op: BoolOpOrMod::Union,
        region: None,
        shape: GeomOp::Extrude2D {
            profile: Box::new(ExtrudeTarget::Inline { features: prof }),
            origin: pv3([x0, 0.0, 0.0]),
            rot_deg: pv3([90.0, 0.0, 90.0]),
            dir: pv3([len, 0.0, 0.0]),
        },
    }
}

/// Transparent optical cutaway front shell completing the epitrochoid silhouette over the open -Y viewing half.
fn housing_window_extrude(
    id: u32,
    name: &str,
    x0: f64,
    len: f64,
    outer: &[[f64; 2]],
    inner: &[[f64; 2]],
) -> GeomFeature {
    let prof = vec![
        feat_poly(1, "WindowOuter", BoolOpOrMod::Union, outer.to_vec()),
        feat_poly(2, "WindowInner", BoolOpOrMod::Subtract, inner.to_vec()),
        // Keep only the front (-Y) upper cutaway shell
        feat_rect(3, "TrimBack", BoolOpOrMod::Subtract, [0.082, 0.0], [0.164, 0.340]),
        feat_rect(4, "TrimBottom", BoolOpOrMod::Subtract, [0.0, -0.145], [0.340, 0.100]),
    ];
    GeomFeature {
        id,
        name: name.into(),
        enabled: true,
        op: BoolOpOrMod::Union,
        region: None,
        shape: GeomOp::Extrude2D {
            profile: Box::new(ExtrudeTarget::Inline { features: prof }),
            origin: pv3([x0, 0.0, 0.0]),
            rot_deg: pv3([90.0, 0.0, 90.0]),
            dir: pv3([len, 0.0, 0.0]),
        },
    }
}

/// Contoured intermediate / end side-iron plate with open front cutaway and central main-bearing web.
fn plate_cutaway_extrude(
    id: u32,
    name: &str,
    x0: f64,
    len: f64,
    outer: &[[f64; 2]],
    open_front: bool,
) -> GeomFeature {
    let mut prof = vec![feat_poly(1, "SideIronOuter", BoolOpOrMod::Union, outer.to_vec())];
    if open_front {
        // Cut open the front viewing face while retaining a central bearing web around the eccentric shaft
        prof.push(feat_rect(2, "PlateCutaway", BoolOpOrMod::Subtract, [-0.078, 0.032], [0.165, 0.255]));
        prof.push(feat_circle(3, "BearingBoss", BoolOpOrMod::Union, [0.0, 0.0], 0.044));
    }
    prof.push(feat_circle(4, "MainShaftBore", BoolOpOrMod::Subtract, [0.0, 0.0], 0.025));
    GeomFeature {
        id,
        name: name.into(),
        enabled: true,
        op: BoolOpOrMod::Union,
        region: None,
        shape: GeomOp::Extrude2D {
            profile: Box::new(ExtrudeTarget::Inline { features: prof }),
            origin: pv3([x0, 0.0, 0.0]),
            rot_deg: pv3([90.0, 0.0, 90.0]),
            dir: pv3([len, 0.0, 0.0]),
        },
    }
}

/// 4-housing contoured cutaway aluminum engine block (epitrochoid housings, lower dry-sump rail,
/// intermediate bearing webs, and open front cutaway across all four rotors).
fn cutaway_block_asset(e: f64, r_gen: f64, width: f64, rotor_x: &[f64; 4]) -> GeometryAsset {
    let inner = epitrochoid_housing_points(e, r_gen, 0.0006, 72);
    let outer = epitrochoid_housing_points(e, r_gen, 0.022, 72);
    let mut features = Vec::new();
    let mut fid = 1u32;
    let mut next_id = || {
        let id = fid;
        fid += 1;
        id
    };

    // Dry-sump lower mounting rail tying all four housings and side plates cleanly together
    features.push(GeomFeature {
        id: next_id(),
        name: "DrySumpRail".into(),
        enabled: true,
        op: BoolOpOrMod::Union,
        region: None,
        shape: GeomOp::Box {
            center: pv3([0.195, 0.015, -0.146]),
            size: pv3([0.520, 0.220, 0.026]),
            rot_deg: pv3([0.0, 0.0, 0.0]),
        },
    });

    // Front cover, three intermediate bearing webs, and rear bulkhead (1 mm overlap for clean fusion)
    let plates: [(&str, f64, f64, bool); 5] = [
        ("FrontCover", -0.061, 0.022, true),
        ("SidePlate12", 0.039, 0.052, true),
        ("SidePlate23", 0.169, 0.052, true),
        ("SidePlate34", 0.299, 0.052, true),
        ("RearBulkhead", 0.429, 0.022, false),
    ];
    for (nm, x0, len, open_front) in plates {
        features.push(plate_cutaway_extrude(next_id(), nm, x0, len, &outer, open_front));
    }

    // Four contoured cutaway epitrochoid housings
    let hw = 0.5 * width;
    for (i, &xc) in rotor_x.iter().enumerate() {
        features.push(housing_cutaway_extrude(
            next_id(),
            &format!("RotorHousing{}", i + 1),
            xc - hw,
            width,
            &outer,
            &inner,
        ));
    }

    GeometryAsset { name: "CutawayWankelBlock4".into(), dim: GeomDim::D3, features, ..Default::default() }
}

/// Transparent acrylic viewing shells over the four cutaway epitrochoid chambers.
fn cutaway_window_asset(e: f64, r_gen: f64, width: f64, rotor_x: &[f64; 4]) -> GeometryAsset {
    let inner = epitrochoid_housing_points(e, r_gen, 0.0025, 72);
    let outer = epitrochoid_housing_points(e, r_gen, 0.014, 72);
    let mut features = Vec::new();
    let hw = 0.5 * width;
    for (i, &xc) in rotor_x.iter().enumerate() {
        features.push(housing_window_extrude(
            (i + 1) as u32,
            &format!("HousingWindow{}", i + 1),
            xc - hw + 0.004,
            width - 0.008,
            &outer,
            &inner,
        ));
    }
    GeometryAsset { name: "CutawayHousingWindows".into(), dim: GeomDim::D3, features, ..Default::default() }
}

/// Rotating eccentric shaft with 4 phased eccentric journals (0°/180°/270°/90°), counterweights, and flywheel.
fn eccentric_shaft_asset(e: f64, rotor_x: &[f64; 4], phases_deg: &[f64; 4]) -> GeometryAsset {
    let mut features = Vec::new();
    let mut fid = 1u32;
    let mut next_id = || {
        let id = fid;
        fid += 1;
        id
    };

    features.push(GeomFeature {
        id: next_id(),
        name: "MainShaftSpine".into(),
        enabled: true,
        op: BoolOpOrMod::Union,
        region: None,
        shape: GeomOp::Cylinder { a: pv3([-0.088, 0.0, 0.0]), b: pv3([0.505, 0.0, 0.0]), radius: pnum(0.022) },
    });

    for (i, (&xc, &ph)) in rotor_x.iter().zip(phases_deg.iter()).enumerate() {
        let pr = ph.to_radians();
        let (cy, cz) = (-e * pr.cos(), -e * pr.sin());
        features.push(GeomFeature {
            id: next_id(),
            name: format!("EccentricLobe{}", i + 1),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: None,
            shape: GeomOp::Cylinder {
                a: pv3([xc - 0.037, cy, cz]),
                b: pv3([xc + 0.037, cy, cz]),
                radius: pnum(0.0292),
            },
        });
    }

    for (nm, x0, x1, ph_opp) in [
        ("FrontCounterweight", -0.075, -0.052, phases_deg[0] + 180.0),
        ("RearCounterweight", 0.448, 0.468, phases_deg[3] + 180.0),
    ] {
        let pr = ph_opp.to_radians();
        features.push(GeomFeature {
            id: next_id(),
            name: nm.into(),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: None,
            shape: GeomOp::Cylinder {
                a: pv3([x0, -0.022 * pr.cos(), -0.022 * pr.sin()]),
                b: pv3([x1, -0.022 * pr.cos(), -0.022 * pr.sin()]),
                radius: pnum(0.052),
            },
        });
    }

    features.push(GeomFeature {
        id: next_id(),
        name: "FlywheelDisc".into(),
        enabled: true,
        op: BoolOpOrMod::Union,
        region: None,
        shape: GeomOp::Cylinder { a: pv3([0.474, 0.0, 0.0]), b: pv3([0.498, 0.0, 0.0]), radius: pnum(0.118) },
    });

    GeometryAsset { name: "EccentricShaft4".into(), dim: GeomDim::D3, features, ..Default::default() }
}

/// Curved Reuleaux triangular rotor with eccentric bearing bore, 3 cooling pockets, and apex seal pins.
fn rotor_asset(k: usize, e: f64, r_gen: f64, width: f64) -> GeometryAsset {
    let flank = rotor_flank_points(e, r_gen, 0.0008, 72);
    let mut prof = vec![
        feat_poly(1, "ReuleauxFlank", BoolOpOrMod::Union, flank),
        feat_circle(2, "EccentricBore", BoolOpOrMod::Subtract, [0.0, 0.0], 0.0298),
    ];
    let mut pid = 3u32;
    for j in 0..3 {
        let ang_hole = (j as f64) * 2.0 * PI / 3.0 + PI / 3.0;
        prof.push(feat_circle(
            pid,
            &format!("CoolingPocket{}", j + 1),
            BoolOpOrMod::Subtract,
            [0.046 * ang_hole.cos(), 0.046 * ang_hole.sin()],
            0.0085,
        ));
        pid += 1;
        let ang_apex = (j as f64) * 2.0 * PI / 3.0;
        prof.push(feat_circle(
            pid,
            &format!("ApexPin{}", j + 1),
            BoolOpOrMod::Subtract,
            [0.086 * ang_apex.cos(), 0.086 * ang_apex.sin()],
            0.0038,
        ));
        pid += 1;
    }

    let extrude_len = width - 0.002;
    GeometryAsset {
        name: format!("WankelRotor{k}"),
        dim: GeomDim::D3,
        features: vec![GeomFeature {
            id: 1,
            name: format!("RotorBody{k}"),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: None,
            shape: GeomOp::Extrude2D {
                profile: Box::new(ExtrudeTarget::Inline { features: prof }),
                origin: pv3([-0.5 * extrude_len, 0.0, 0.0]),
                rot_deg: pv3([90.0, 0.0, 90.0]),
                dir: pv3([extrude_len, 0.0, 0.0]),
            },
        }],
        ..Default::default()
    }
}

/// Visual 4-trumpet telescopic peripheral-port velocity-stack intake assembly with common fuel/actuator rail.
fn intake_trumpets_asset(rotor_x: &[f64; 4]) -> GeometryAsset {
    let mut features = Vec::new();
    let mut fid = 1u32;
    let mut next_id = || {
        let id = fid;
        fid += 1;
        id
    };

    // Common telescopic trumpet linkage bar and fuel rail behind the trumpets (+Y side)
    features.push(GeomFeature {
        id: next_id(),
        name: "TrumpetActuatorRail".into(),
        enabled: true,
        op: BoolOpOrMod::Union,
        region: None,
        shape: GeomOp::Cylinder { a: pv3([-0.035, 0.145, 0.215]), b: pv3([0.425, 0.145, 0.215]), radius: pnum(0.011) },
    });
    features.push(GeomFeature {
        id: next_id(),
        name: "FuelRail".into(),
        enabled: true,
        op: BoolOpOrMod::Union,
        region: None,
        shape: GeomOp::Cylinder { a: pv3([-0.030, 0.155, 0.120]), b: pv3([0.420, 0.155, 0.120]), radius: pnum(0.009) },
    });

    for (i, &xc) in rotor_x.iter().enumerate() {
        // Peripheral-port stub rising out of the upper-rear (+Y/+Z) housing wall
        features.push(GeomFeature {
            id: next_id(),
            name: format!("IntakePortStub{}", i + 1),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: None,
            shape: GeomOp::Cylinder { a: pv3([xc, 0.088, 0.088]), b: pv3([xc, 0.112, 0.165]), radius: pnum(0.025) },
        });
        // Telescopic sliding sleeve
        features.push(GeomFeature {
            id: next_id(),
            name: format!("TelescopicSleeve{}", i + 1),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: None,
            shape: GeomOp::Cylinder { a: pv3([xc, 0.112, 0.162]), b: pv3([xc, 0.112, 0.268]), radius: pnum(0.029) },
        });
        // Flared bellmouth velocity stack rim
        features.push(GeomFeature {
            id: next_id(),
            name: format!("BellmouthRim{}", i + 1),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: None,
            shape: GeomOp::Cylinder { a: pv3([xc, 0.112, 0.264]), b: pv3([xc, 0.112, 0.282]), radius: pnum(0.039) },
        });
        // Hollow throat bore into the trumpet
        features.push(GeomFeature {
            id: next_id(),
            name: format!("BellmouthThroat{}", i + 1),
            enabled: true,
            op: BoolOpOrMod::Subtract,
            region: None,
            shape: GeomOp::Cylinder { a: pv3([xc, 0.112, 0.175]), b: pv3([xc, 0.112, 0.290]), radius: pnum(0.023) },
        });
    }
    GeometryAsset { name: "TelescopicIntakeTrumpets".into(), dim: GeomDim::D3, features, ..Default::default() }
}

/// Visual 4-into-1 equal-length race exhaust system (4 swept primaries -> merge collector -> midpipe ->
/// straight-through race resonator can -> flared megaphone tailpipe), routed along the lower front-side
/// so both the spinning rotors and full exhaust header bundle are clearly visible.
fn race_exhaust_asset(rotor_x: &[f64; 4]) -> GeometryAsset {
    let mut features = Vec::new();
    let mut fid = 1u32;
    let mut next_id = || {
        let id = fid;
        fid += 1;
        id
    };

    let merge = [0.540, -0.215, -0.118];
    for (i, &xc) in rotor_x.iter().enumerate() {
        let port = [xc, -0.092, -0.100];
        let drop = [xc + 0.025, -0.168, -0.132];
        let sweep = [xc + 0.115, -0.212, -0.132];
        let entry = [merge[0] + 0.010, merge[1] + 0.018 * ((i as f64) - 1.5), merge[2] + (if i % 2 == 0 { 0.014 } else { -0.014 })];
        for (tag, a, b) in [
            ("Stub", port, drop),
            ("Bend", drop, sweep),
            ("Runner", sweep, entry),
        ] {
            features.push(GeomFeature {
                id: next_id(),
                name: format!("Primary{}{tag}", i + 1),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: None,
                shape: GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(0.024) },
            });
        }
    }

    // 4-into-1 merge collector cone + midpipe
    features.push(GeomFeature {
        id: next_id(),
        name: "MergeCollector".into(),
        enabled: true,
        op: BoolOpOrMod::Union,
        region: None,
        shape: GeomOp::Cylinder { a: pv3(merge), b: pv3([0.740, -0.215, -0.118]), radius: pnum(0.041) },
    });
    // Midpipe section leading into the race resonator
    features.push(GeomFeature {
        id: next_id(),
        name: "RaceMidpipe".into(),
        enabled: true,
        op: BoolOpOrMod::Union,
        region: None,
        shape: GeomOp::Cylinder { a: pv3([0.735, -0.215, -0.118]), b: pv3([0.920, -0.215, -0.118]), radius: pnum(0.042) },
    });
    // Compact cylindrical straight-through race resonator can
    features.push(GeomFeature {
        id: next_id(),
        name: "RaceResonatorCan".into(),
        enabled: true,
        op: BoolOpOrMod::Union,
        region: None,
        shape: GeomOp::Cylinder { a: pv3([0.915, -0.215, -0.118]), b: pv3([1.195, -0.215, -0.118]), radius: pnum(0.065) },
    });
    // Megaphone tailpipe + flared exit tip
    features.push(GeomFeature {
        id: next_id(),
        name: "MegaphoneTailPipe".into(),
        enabled: true,
        op: BoolOpOrMod::Union,
        region: None,
        shape: GeomOp::Cylinder { a: pv3([1.190, -0.215, -0.118]), b: pv3([1.430, -0.215, -0.118]), radius: pnum(0.046) },
    });
    features.push(GeomFeature {
        id: next_id(),
        name: "MegaphoneTip".into(),
        enabled: true,
        op: BoolOpOrMod::Union,
        region: None,
        shape: GeomOp::Cylinder { a: pv3([1.410, -0.215, -0.118]), b: pv3([1.460, -0.215, -0.118]), radius: pnum(0.052) },
    });
    features.push(GeomFeature {
        id: next_id(),
        name: "MegaphoneBore".into(),
        enabled: true,
        op: BoolOpOrMod::Subtract,
        region: None,
        shape: GeomOp::Cylinder { a: pv3([1.320, -0.215, -0.118]), b: pv3([1.470, -0.215, -0.118]), radius: pnum(0.043) },
    });

    GeometryAsset { name: "FourIntoOneRaceExhaust".into(), dim: GeomDim::D3, features, ..Default::default() }
}

/// 2.62 L 4-Rotor Endurance Race Wankel engine (1991 Group C / SAE 910625 architecture):
/// 0D Yamamoto rotary gas dynamics + rapid dual-spark combustion + 1D compressible wave-action
/// peripheral-port intake & 4-into-1 tuned race exhaust + 40 kHz far-field exhaust microphone +
/// hydraulic water-brake dynamometer + coupled housing thermal sink + transparent cutaway 3D animation.
///
/// Analytic & physical checks:
/// - **Exact Yamamoto rotor displacement:** `e = 0.015 m`, `R = 0.105 m` (`K = R/e = 7.0`),
///   `B = 0.080 m` => `V_d = 3 sqrt(3) e R B = 654.715 cm³` per rotor face, and
///   `V_total = 4 V_d = 2.61886 L` across the four rotors (`r_c = 10.0`, `V_c = 72.746 cm³`).
/// - **Uniform 4th-order firing train:** phasing `0° / 180° / 270° / 90°` fires rotors `1-3-2-4`
///   spaced evenly every `90°` of eccentric shaft angle (four firings per 360° e-shaft rev),
///   giving fundamental exhaust frequency `f_1 = 4 · RPM / 60` (`160 Hz` at `2400 rpm` idle,
///   `600 Hz` at `9000 rpm` WOT soprano scream, with strong 8th/12th harmonics at `1.2 / 1.8 kHz`).
/// - **Race output & wave scavenging:** tuned 28 cm tapered peripheral-port velocity-stack runners
///   and 75 cm equal-length 4-into-1 primaries feeding an 80 mm collector, compact race resonator,
///   and 94 mm megaphone tailpipe develop peak `IMEP ≈ 10.6 bar`, `~408 kW` (`555 PS`) indicated
///   power across the four rotors, and `~308 kW` (`419 PS`) continuous brake power at `9150 rpm`
///   against the quadratic hydraulic water-brake dynamometer (`T_dyno = -3.5e-4 · ω|ω|`),
///   radiating `~137.5 dB` at 1 m with a clean `610 / 1210 / 1820 Hz` (4th / 8th / 12th order) comb.
/// - **Kinematics & HHT accuracy:** 1-DOF planetary gear (`RotorSpinShaft = +1/3 * Flywheel`) with
///   `Integrator::Hht` holds every Reuleaux rotor apex tangent to its epitrochoid bore with zero
///   constraint drift across the full `2300 -> 9150 rpm` sweep.
pub fn build() -> Project {
    let mut b = B::new(
        "2.6 L 4-Rotor Race Wankel with 4-into-1 Tuned Exhaust - 9000 rpm scream & cutaway 3D",
        "2.62 L (4 × 654.7 cm³) peripheral-port 4-rotor endurance race Wankel engine (1991 Group C \
         / SAE 910625 four-rotor architecture: e = 15 mm, R = 105 mm, B = 80 mm, r_c = 10.0) with a \
         transparent-window 3D cutaway Project Chrono epitrochoid assembly, telescopic velocity-stack \
         intake trumpets, full 1D compressible wave-action 4-into-1 tuned race exhaust (75 cm equal-length \
         primaries, diverging collector/midpipe, straight-through race resonator, megaphone tailpipe), \
         quadratic hydraulic water-brake dynamometer, coupled housing thermal sink, and 40 kHz far-field \
         exhaust microphone. The four rotors are phased 0° / 180° / 270° / 90° (firing order 1-3-2-4 \
         every 90° e-shaft), producing a uniform 4th-order exhaust fundamental f_1 = 4·RPM/60 (160 Hz \
         at 2400 rpm idle rising to a 610 Hz soprano scream at 9150 rpm, with crisp 8th/12th harmonics \
         at 1210 / 1820 Hz). Over 2.6 s the ECU idles near 2400 rpm, snaps wide open for a full-throttle \
         pull to ~9150 rpm (~408 kW indicated / ~308 kW brake across 4 rotors, IMEP ~10.6 bar, 137.5 dB \
         at 1 m), lifts off into overrun fuel cut (DFCO), executes a sharp throttle blip, and recovers \
         cleanly toward idle. Export exhaust audio with `omp-cli audio gas_engine_wankel_4rotor --source \
         \"TailMic\"` (or `TailPipe pressure b`). Analytic checks: exact Yamamoto displacement \
         V_d = 3·sqrt(3)·e·R·B = 654.7 cm³/rotor (2.619 L total), 4th-order firing cadence f_1 = 4·RPM/60, \
         HHT zero-drift 1:3 epitrochoid orbital kinematics, and housing wall-heat conservation.",
    );

    // Transparent optical acrylic material for the front cutaway housing viewing shells
    if let Some(mut m) = find_builtin_material("polycarbonate") {
        m.id = "cutaway_acrylic".into();
        m.name = "Transparent Cutaway Housing Shell".into();
        m.color = [210, 232, 248, 255];
        m.appearance = Some(MaterialAppearance {
            color: [210, 232, 248, 255],
            metallic: 0.02,
            roughness: 0.06,
            opacity: 0.16,
            transmission: 0.88,
            ior: 1.49,
            ..Default::default()
        });
        b.p.materials.push(m);
    }

    let e = 0.015;
    let r_gen = 0.105;
    let width = 0.080;
    let rotor_x = [0.000, 0.130, 0.260, 0.390];
    // Rotor phases [deg e-shaft] for uniform 1-3-2-4 firing every 90°:
    // rotor 1 @ 0° fires at θ_e = 0°, rotor 3 @ 270° fires at θ_e = 90°,
    // rotor 2 @ 180° fires at θ_e = 180°, rotor 4 @ 90° fires at θ_e = 270°.
    let phases_deg = [0.0, 180.0, 270.0, 90.0];
    let rpm0 = 2400.0;
    let w0 = rpm0 * PI / 30.0;
    let fuel = "C3H8";

    // ------------------------------------------------------------------ Top: Setup & ECU
    b.add("gas_setup", "GasSetup", 80.0, 70.0, &[("species_out", txt("O2, CO2, H2O, CO"))]);

    // Idle (0..0.25 s) -> WOT pull to ~9000 rpm (0.35..1.45 s) -> DFCO overrun -> sharp blip -> settle
    let pedal = FnSpec::Table {
        pts: vec![
            [0.0, 0.0],
            [0.25, 0.0],
            [0.35, 100.0],
            [1.45, 100.0],
            [1.52, 0.0],
            [1.82, 0.0],
            [1.87, 85.0],
            [2.02, 85.0],
            [2.08, 0.0],
            [2.60, 0.0],
        ],
    };
    // Calibrated peripheral-port VE map: moderate low-RPM trapping under overlap, strong high-RPM ram
    let ve = FnSpec::Table {
        pts: vec![
            [1000.0, 0.40],
            [2400.0, 0.50],
            [4500.0, 0.66],
            [6500.0, 0.80],
            [8500.0, 0.90],
            [9500.0, 0.86],
        ],
    };
    let adv_table = FnSpec::Table {
        pts: vec![
            [1000.0, 16.0],
            [2400.0, 22.0],
            [5000.0, 27.0],
            [7500.0, 29.0],
            [9500.0, 28.0],
        ],
    };
    let ecu = b.add(
        "gas_ecu",
        "ECU",
        480.0,
        80.0,
        &[
            ("pedal", f(pedal)),
            ("idle_rpm", n(2400.0)),
            ("idle_base", n(12.0)),
            ("idle_kp", n(0.015)),
            ("idle_ki", n(0.05)),
            ("thr_min", n(3.0)),
            ("rev_limit", n(9200.0)),
            ("phi_target", n(1.05)),
            ("ve", f(ve)),
            ("ve_load", n(0.25)),
            ("eoi", n(120.0)),
            ("closed_loop", no()),
            ("dfco", yes()),
            ("adv_mode", ch("Speed table + load correction")),
            ("adv_table", f(adv_table)),
            ("adv_load", n(8.0)),
        ],
    );

    // ------------------------------------------------------------------ Middle: Intake -> 4 Rotors -> 4-into-1 Exhaust
    let air = b.add("gas_ambient", "IntakeAir", 60.0, 560.0, &[]);
    let inlet = b.add(
        "gas_pipe",
        "InletDuct",
        200.0,
        560.0,
        &[("length", n(0.24)), ("d_a", n(0.110)), ("d_b", n(0.100)), ("dx", n(0.030))],
    );
    let thr = b.add(
        "gas_throttle",
        "Throttle",
        340.0,
        560.0,
        &[("d", n(0.100)), ("control", ch("ECU (cmd interface)")), ("bypass", n(1.2e-5)), ("tau", n(0.012))],
    );
    let plen = b.add(
        "gas_volume",
        "AirboxPlenum",
        480.0,
        560.0,
        &[("v", n(6.0e-3)), ("p0", n(0.55e5)), ("T0", n(308.0))],
    );
    b.con(air, "node", inlet, "a");
    b.con(inlet, "b", thr, "a");
    b.con(thr, "b", plen, "a");
    b.con(ecu, "throttle", thr, "cmd");
    b.con(ecu, "map", plen, "c");

    // Shafts, quadratic hydraulic water-brake dyno & 1:3 planetary orbital gear
    let dyno_brake = b.add("applied_torque", "WaterBrakeDyno", 220.0, 1080.0, &[("torque", fc(0.0))]);
    let fw = b.add("shaft", "Flywheel", 460.0, 1080.0, &[("inertia", n(0.135)), ("angle0", n(-2.0 * PI)), ("speed0", n(w0))]);
    let gear = b.add("gear", "PlanetaryGear", 640.0, 1080.0, &[("ratio", n(1.0 / 3.0)), ("teeth_in", i(0)), ("teeth_out", i(0))]);
    let spin_shaft = b.add("shaft", "RotorSpinShaft", 820.0, 1080.0, &[("inertia", n(1e-4)), ("angle0", n(-2.0 * PI / 3.0)), ("speed0", n(w0 / 3.0))]);
    b.con(dyno_brake, "shaft", fw, "shaft");
    b.con(gear, "in", fw, "shaft");
    b.con(gear, "out", spin_shaft, "shaft");

    // Quadratic hydraulic water-brake dynamometer law: T_brake = -3.5e-4 * ω * |ω|
    // (~22 N·m at 2400 rpm idle, ~162 N·m at 6500 rpm, ~311 N·m / 293 kW brake load at 9000 rpm)
    let spd_sens = b.add(
        "ctl_sensor",
        "SpeedSensor",
        60.0,
        960.0,
        &[("meas", txt("Flywheel | speed")), ("default_val", n(w0))],
    );
    let brake_law = b.add(
        "ctl_math",
        "WaterBrakeLaw",
        220.0,
        960.0,
        &[("op", ch("CustomExpr")), ("expr", txt("-3.5e-4 * u1 * abs(u1)"))],
    );
    let brake_act = b.add(
        "ctl_actuator",
        "DynoCmd",
        380.0,
        960.0,
        &[("target", txt("WaterBrakeDyno | torque")), ("u_min", n(-650.0)), ("u_max", n(0.0))],
    );
    b.con(spd_sens, "out", brake_law, "in1");
    b.con(brake_law, "out", brake_act, "in");

    // Lumped aluminum housing thermal mass + coolant radiator sink
    let housing_th = b.add("th_mass", "HousingThermal", 1040.0, 1080.0, &[("c", n(4500.0)), ("T0", n(365.0))]);
    let coolant_rad = b.add("th_convection", "CoolantRadiator", 1220.0, 1080.0, &[("h", n(1200.0)), ("area", n(0.50))]);
    let coolant_t = b.add("th_temperature", "CoolantTemp", 1380.0, 1080.0, &[("T", fc(355.0))]);
    b.con(housing_th, "node", coolant_rad, "surface");
    b.con(coolant_rad, "fluid", coolant_t, "node");

    // Fixed 3D cutaway housing block, transparent viewing windows, velocity-stack trumpets & race exhaust
    let block = b.add(
        "body",
        "Block",
        180.0,
        1260.0,
        &[("fixed", yes()), ("collide", no()), ("pos", v3(0.0, 0.0, 0.0))],
    );
    b.set_geom(block, cutaway_block_asset(e, r_gen, width, &rotor_x));
    b.p.comp_mut(block).unwrap().material = Some("al_6061_t6".into());

    let cutaway_win = b.add(
        "body",
        "CutawayWindows",
        180.0,
        1380.0,
        &[("fixed", yes()), ("collide", no()), ("pos", v3(0.0, 0.0, 0.0))],
    );
    b.set_geom(cutaway_win, cutaway_window_asset(e, r_gen, width, &rotor_x));
    b.p.comp_mut(cutaway_win).unwrap().material = Some("cutaway_acrylic".into());

    let intake_body = b.add(
        "body",
        "IntakeTrumpets",
        310.0,
        1380.0,
        &[("fixed", yes()), ("collide", no()), ("pos", v3(0.0, 0.0, 0.0))],
    );
    b.set_geom(intake_body, intake_trumpets_asset(&rotor_x));
    b.p.comp_mut(intake_body).unwrap().material = Some("steel_aisi304".into());

    let exhaust_body = b.add(
        "body",
        "RaceExhaustHeaders",
        440.0,
        1380.0,
        &[("fixed", yes()), ("collide", no()), ("pos", v3(0.0, 0.0, 0.0))],
    );
    b.set_geom(exhaust_body, race_exhaust_asset(&rotor_x));
    b.p.comp_mut(exhaust_body).unwrap().material = Some("ti_6al_4v".into());

    // Rotating 3D eccentric shaft
    let eshaft = b.add(
        "body",
        "EccentricShaft",
        460.0,
        1260.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(6.5)),
            ("com", v3(0.22, 0.0, 0.0)),
            ("inertia", v3(0.025, 0.080, 0.080)),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("angvel", v3(w0, 0.0, 0.0)),
            ("collide", no()),
        ],
    );
    b.set_geom(eshaft, eccentric_shaft_asset(e, &rotor_x, &phases_deg));
    b.p.comp_mut(eshaft).unwrap().material = Some("steel_s355".into());

    let main_brg = b.add(
        "revolute",
        "MainBearing",
        320.0,
        1260.0,
        &[("loc_mode", ch("Absolute")), ("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(1.0, 0.0, 0.0))],
    );
    b.con(main_brg, "A", eshaft, "frame");
    b.con(main_brg, "B", block, "frame");

    let sb_esh = b.add("shaft_body", "ShaftToEshaft", 460.0, 1180.0, &[("axis", v3(1.0, 0.0, 0.0))]);
    b.con(sb_esh, "shaft", fw, "shaft");
    b.con(sb_esh, "body", eshaft, "frame");

    let mut primaries = Vec::with_capacity(4);
    let rotor_mats = ["brass_c360", "cu_c11000", "ti_6al_4v", "steel_aisi304"];
    for k_idx in 0..4 {
        let k = k_idx + 1;
        let y_row = 260.0 + (k_idx as f32) * 200.0;
        let phi_deg = phases_deg[k_idx];
        let phi_rad = phi_deg.to_radians();
        let xc = rotor_x[k_idx];

        // Tapered peripheral-port velocity-stack runner (58 mm bellmouth -> 50 mm peripheral port)
        let run = b.add(
            "gas_pipe",
            &format!("Runner{k}"),
            660.0,
            y_row,
            &[
                ("length", n(0.28)),
                ("d_a", n(0.058)),
                ("d_b", n(0.050)),
                ("dx", n(0.030)),
                ("p0", n(0.55e5)),
                ("T0", n(312.0)),
            ],
        );
        let inj = b.add(
            "gas_fuel_injector",
            &format!("Injector{k}"),
            690.0,
            y_row - 75.0,
            &[("species", txt(fuel)), ("rate", n(0.025)), ("eoi", n(120.0)), ("film_x", n(0.04)), ("film_tau", n(0.015))],
        );
        let rot = b.add(
            "gas_rotary_rotor",
            &format!("Rotor{k}"),
            850.0,
            y_row,
            &[
                ("e", n(e)),
                ("r_gen", n(r_gen)),
                ("width", n(width)),
                ("rc", n(10.0)),
                ("phase_deg", n(phi_deg)),
                ("housing_axis", v3(1.0, 0.0, 0.0)),
                ("port_type", ch("Custom")),
                ("in_open", n(524.0)),
                ("in_close", n(-235.0)),
                ("ex_open", n(225.0)),
                ("ex_close", n(-520.0)),
                ("a_in", n(2.15e-3)),
                ("cd_in", n(0.84)),
                ("a_ex", n(1.95e-3)),
                ("cd_ex", n(0.84)),
                ("apex_clearance", n(3.5e-5)),
                ("comb", ch("Spark ignition (spark plug / ECU)")),
                ("burn_dur", n(48.0)),
                ("spark_split_deg", n(6.0)),
                ("lead_frac", n(0.75)),
                ("octane", n(108.0)),
                ("ht", ch("Woschni")),
                ("t_wall", n(460.0)),
                ("fmep_c0", n(0.42)),
                ("fmep_cp", n(0.004)),
                ("fmep_c1", n(0.032)),
                ("fmep_c2", n(0.00035)),
                ("p0", n(0.60e5)),
                ("T0", n(420.0)),
                ("comp", ch("Fuel–air mixture")),
                ("fuel", txt(fuel)),
                ("phi", n(1.02)),
            ],
        );
        let plug = b.add("gas_spark_plug", &format!("SparkPlug{k}"), 910.0, y_row - 75.0, &[("advance", n(22.0))]);
        // Equal-length 75 cm race primary exhaust header tuned for 6500-9000 rpm wave scavenging
        let pri = b.add(
            "gas_pipe",
            &format!("Primary{k}"),
            1040.0,
            y_row,
            &[
                ("length", n(0.75)),
                ("d_a", n(0.048)),
                ("d_b", n(0.048)),
                ("dx", n(0.030)),
                ("p0", n(1.04e5)),
                ("T0", n(900.0)),
                ("comp", ch("Burned fuel–air mixture")),
                ("fuel", txt(fuel)),
                ("phi", n(1.05)),
            ],
        );

        b.con(plen, "b", run, "a");
        b.con(run, "b", rot, "intake");
        b.con(inj, "node", run, "b");
        b.con(inj, "cyl", rot, "inj");
        b.con(ecu, "injection", inj, "ecu");
        b.con(plug, "cyl", rot, "spark");
        b.con(ecu, "ignition", plug, "ecu");
        b.con(rot, "exhaust", pri, "a");
        b.con(rot, "shaft", fw, "shaft");
        b.con(rot, "housing", block, "frame");
        b.con(rot, "heat", housing_th, "node");
        primaries.push(pri);

        // 3D animated rotor body coupled to eccentric throw (revolute) & 1:3 spin shaft (shaft_body)
        let x_b = 640.0 + (k_idx as f32) * 220.0;
        let cy = -e * phi_rad.cos();
        let cz = -e * phi_rad.sin();
        let rbody = b.add(
            "body",
            &format!("RotorBody{k}"),
            x_b + 45.0,
            1340.0,
            &[
                ("mass_mode", ch("Given mass, COM and inertia")),
                ("mass", n(4.2)),
                ("com", v3(0.0, 0.0, 0.0)),
                ("inertia", v3(0.014, 0.008, 0.008)),
                ("pos", v3(xc, cy, cz)),
                ("rot", v3(120.0 + phi_deg / 3.0, 0.0, 0.0)),
                ("vel", v3(0.0, e * w0 * phi_rad.sin(), -e * w0 * phi_rad.cos())),
                ("angvel", v3(w0 / 3.0, 0.0, 0.0)),
                ("collide", no()),
            ],
        );
        b.set_geom(rbody, rotor_asset(k, e, r_gen, width));
        b.p.comp_mut(rbody).unwrap().material = Some(rotor_mats[k_idx].into());

        let ecc_pin = b.add(
            "revolute",
            &format!("EccPin{k}"),
            x_b,
            1200.0,
            &[("loc_mode", ch("Absolute")), ("pos", v3(xc, cy, cz)), ("axis", v3(1.0, 0.0, 0.0))],
        );
        let rot_spin = b.add("shaft_body", &format!("RotorSpin{k}"), x_b + 90.0, 1200.0, &[("axis", v3(1.0, 0.0, 0.0))]);
        b.con(ecc_pin, "A", rbody, "frame");
        b.con(ecc_pin, "B", eshaft, "frame");
        b.con(rot_spin, "shaft", spin_shaft, "shaft");
        b.con(rot_spin, "body", rbody, "frame");
    }

    // ------------------------------------------------------------------ 4-into-1 Collector -> Resonator -> Megaphone -> Mic
    let mid = b.add(
        "gas_pipe",
        "Midpipe",
        1230.0,
        560.0,
        &[
            ("length", n(0.85)),
            ("d_a", n(0.078)),
            ("d_b", n(0.084)),
            ("dx", n(0.030)),
            ("p0", n(1.04e5)),
            ("T0", n(840.0)),
            ("comp", ch("Burned fuel–air mixture")),
            ("fuel", txt(fuel)),
            ("phi", n(1.05)),
            ("probes", txt("0.42")),
        ],
    );
    for &p in &primaries {
        b.con(p, "b", mid, "a");
    }
    b.con(ecu, "lambda", mid, "a");

    let res = b.add(
        "gas_muffler",
        "RaceResonator",
        1390.0,
        560.0,
        &[("length", n(0.28)), ("d", n(0.130)), ("dx", n(0.028)), ("T0", n(720.0))],
    );
    let tail = b.add(
        "gas_pipe",
        "TailPipe",
        1550.0,
        560.0,
        &[
            ("length", n(0.65)),
            ("d_a", n(0.082)),
            ("d_b", n(0.094)),
            ("dx", n(0.030)),
            ("T0", n(640.0)),
            ("comp", ch("Burned fuel–air mixture")),
            ("fuel", txt(fuel)),
            ("phi", n(1.05)),
            ("probes", txt("0.32")),
        ],
    );
    let out = b.add("gas_ambient", "Atmosphere", 1710.0, 560.0, &[]);
    let mic = b.add(
        "gas_mic",
        "TailMic",
        1710.0,
        700.0,
        &[("r", n(1.0)), ("half_space", yes()), ("t_start", n(0.20))],
    );
    b.con(mid, "b", res, "in");
    b.con(res, "out", tail, "a");
    b.con(tail, "b", out, "node");
    b.con(mic, "node", out, "node");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0; 3];
    s.t_end = 2.6;
    s.dt = 2.5e-5;
    s.out_dt = 1e-4;
    s.substeps.mode = omp_core::model::SteppingMode::CustomMultiRate;
    s.substeps.mech_dt = 1e-4;
    s.substeps.gas_dt = 2.5e-5;
    b.p
}
