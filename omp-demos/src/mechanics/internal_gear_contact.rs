//! 3D internal involute gear pair (24 : 48, module 6 mm) driven purely by direct tooth-to-tooth
//! smooth contact (SMC), with full flank microgeometry (backlash, tip relief, lead crowning,
//! and face edge chamfers).
//!
//! Geometry follows ISO 21771 cylindrical involute internal gear kinematics:
//! - Normal module `m = 6 mm`, pressure angle `alpha = 20 deg`, face width `b = 24 mm`.
//! - External pinion: `z1 = 24`, reference pitch radius `r1 = m * z1 / 2 = 72 mm`, `ha1* = 1.0`,
//!   `hf1* = 1.25`, 18 mm bore, recessed web, and 4 lightening holes.
//! - Internal ring: `z2 = 48`, reference pitch radius `r2 = m * z2 / 2 = 144 mm`, reduced internal
//!   addendum `ha2* = 0.8` (avoids tip interference), `hf2* = 1.25`, 18 mm outer rim.
//! - Center distance `a = m * (z2 - z1) / 2 = 72 mm`; pinion centered at `(0, 0, 0)`, ring centered
//!   at `(-0.072, 0, 0)` with exact meshing phase `meshing_phase_b(24, 48, 0.0, true)` so pinion
//!   tooth #0 sits cleanly centered in a ring tooth space along `+X`.
//! - Analytic check: with no kinematic gear constraint, the 4 rad/s motor-driven pinion drives the
//!   damped ring in the same direction at steady angular velocity
//!   `omega_ring = +omega_pinion * z1 / z2 = +2.0 rad/s`.

use crate::prelude::*;
use omp_core::gears::mesh3d::meshing_phase_b;

const MODULE_M: f64 = 0.006;
const Z_PINION: u32 = 24;
const Z_RING: u32 = 48;
const CENTER_DIST_M: f64 = MODULE_M * ((Z_RING - Z_PINION) as f64) / 2.0;
const FACE_WIDTH_M: f64 = 0.024;
const OMEGA_PINION: f64 = 4.0;

/// Watertight 3D external spur pinion (`z1 = 24`, `m = 6 mm`) with bore, recessed web, hub,
/// 4 lightening holes, and flank microgeometry.
fn pinion_asset() -> GeometryAsset {
    cad_union(
        "Pinion",
        vec![(
            "Gear",
            GeomOp::Gear {
                gear_kind: "External".into(),
                tooth_form: "Spur".into(),
                teeth: Z_PINION,
                mate_teeth: Z_RING,
                module_m: pnum(MODULE_M),
                pressure_angle_deg: pnum(20.0),
                helix_angle_deg: pnum(0.0),
                shaft_angle_deg: pnum(90.0),
                face_width_m: pnum(FACE_WIDTH_M),
                profile_shift: pnum(0.0),
                ha_star: pnum(1.0),
                hf_star: pnum(1.25),
                rho_fp_star: pnum(0.38),
                backlash_m: pnum(1.25e-4),
                tip_relief_m: pnum(40e-6),
                tip_relief_len_frac: pnum(0.25),
                tip_relief_exp: pnum(1.5),
                root_relief_m: pnum(0.0),
                profile_crowning_m: pnum(0.0),
                lead_crowning_m: pnum(25e-6),
                end_relief_m: pnum(0.0),
                helix_slope_mod_m: pnum(0.0),
                tip_chamfer_m: pnum(0.0),
                edge_chamfer_m: pnum(4e-4),
                bore_radius_m: pnum(0.018),
                rim_thickness_m: pnum(0.0125),
                hub_radius_m: pnum(0.024),
                hub_length_m: pnum(FACE_WIDTH_M),
                web_thickness_m: pnum(0.012),
                lightening_holes: 4,
                lightening_hole_radius_m: pnum(0.009),
                center: pv3([0.0; 3]),
                rot_deg: pv3([0.0; 3]),
                phase_deg: pnum(0.0),
            },
        )],
    )
}

/// Watertight 3D internal ring gear (`z2 = 48`, `m = 6 mm`, `ha* = 0.8`, 18 mm outer rim) phased
/// so a ring tooth space aligns cleanly with pinion tooth #0 along `+X`.
fn ring_asset() -> GeometryAsset {
    let phase_deg = meshing_phase_b(Z_PINION, Z_RING, 0.0, true).to_degrees();
    cad_union(
        "Ring",
        vec![(
            "Gear",
            GeomOp::Gear {
                gear_kind: "Internal".into(),
                tooth_form: "Spur".into(),
                teeth: Z_RING,
                mate_teeth: Z_PINION,
                module_m: pnum(MODULE_M),
                pressure_angle_deg: pnum(20.0),
                helix_angle_deg: pnum(0.0),
                shaft_angle_deg: pnum(90.0),
                face_width_m: pnum(FACE_WIDTH_M),
                profile_shift: pnum(0.0),
                ha_star: pnum(0.8),
                hf_star: pnum(1.25),
                rho_fp_star: pnum(0.38),
                backlash_m: pnum(1.25e-4),
                tip_relief_m: pnum(40e-6),
                tip_relief_len_frac: pnum(0.25),
                tip_relief_exp: pnum(1.5),
                root_relief_m: pnum(0.0),
                profile_crowning_m: pnum(0.0),
                lead_crowning_m: pnum(25e-6),
                end_relief_m: pnum(0.0),
                helix_slope_mod_m: pnum(0.0),
                tip_chamfer_m: pnum(0.0),
                edge_chamfer_m: pnum(4e-4),
                bore_radius_m: pnum(0.0),
                rim_thickness_m: pnum(0.018),
                hub_radius_m: pnum(0.0),
                hub_length_m: pnum(0.0),
                web_thickness_m: pnum(0.0),
                lightening_holes: 0,
                lightening_hole_radius_m: pnum(0.0),
                center: pv3([0.0; 3]),
                rot_deg: pv3([0.0; 3]),
                phase_deg: pnum(phase_deg),
            },
        )],
    )
}

pub fn build() -> Project {
    let mut b = B::new(
        "Internal gear pair - direct 3D tooth contact",
        "ISO 21771 internal involute gear pair (module 6 mm, z1 = 24 external pinion with r1 = 72 mm, z2 = 48 internal ring with r2 = 144 mm, center distance a = m*(z2 - z1)/2 = 72 mm, 20 deg pressure angle, 24 mm face width, ring addendum ha2* = 0.8, 18 mm outer rim). Both gears are watertight parametric GeomOp::Gear solids with 0.25 mm total backlash (0.125 mm per gear), 40 um tip relief, 25 um lead crowning, and 0.4 mm face edge chamfers, plus an 18 mm bore and 4 lightening holes on the pinion. Motion is transmitted purely by direct 3D SMC tooth-to-tooth contact (no kinematic gear constraint): a rotary speed motor ramps the pinion smoothly to 4 rad/s over 0.1 s while a light rotational damper (c = 0.5 N*m*s/rad) loads the ring flanks cleanly. Analytic check: in an internal mesh both gears turn in the same sense, so steady ring angular velocity approaches +omega_pinion * z1 / z2 = +2.0 rad/s (2:1 reduction).",
    );

    let gnd = b.add("ground", "Ground", 360.0, 320.0, &[]);

    // Fine 40 um sphere-swept mesh thickness per gear (80 um combined < 117.5 um normal half-backlash)
    // preserves genuine backlash clearance at t = 0 without bilateral flank pre-compression.
    let pinion = b.add(
        "body",
        "Pinion",
        240.0,
        100.0,
        &[
            ("mass_mode", ch("From density")),
            ("density", n(7850.0)),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("collide", yes()),
            ("friction", n(0.08)),
            ("restitution", n(0.1)),
            ("young", n(2e8)),
            ("swept_radius", n(4e-5)),
        ],
    );
    b.p.comp_mut(pinion).unwrap().material = Some("steel_s355".into());
    b.set_geom(pinion, pinion_asset());

    let ring = b.add(
        "body",
        "Ring",
        500.0,
        100.0,
        &[
            ("mass_mode", ch("From density")),
            ("density", n(7850.0)),
            ("pos", v3(-CENTER_DIST_M, 0.0, 0.0)),
            ("collide", yes()),
            ("friction", n(0.08)),
            ("restitution", n(0.1)),
            ("young", n(2e8)),
            ("swept_radius", n(4e-5)),
        ],
    );
    b.p.comp_mut(ring).unwrap().material = Some("brass_c360".into());
    b.set_geom(ring, ring_asset());

    let drive = b.add(
        "motor_rot",
        "PinionDrive",
        100.0,
        210.0,
        &[
            ("mode", ch("Speed")),
            ("fn", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.1, y1: OMEGA_PINION })),
            ("loc_mode", ch("Absolute")),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("axis", v3(0.0, 0.0, 1.0)),
        ],
    );
    let bearing = b.add(
        "revolute",
        "RingBearing",
        420.0,
        210.0,
        &[
            ("loc_mode", ch("Absolute")),
            ("pos", v3(-CENTER_DIST_M, 0.0, 0.0)),
            ("axis", v3(0.0, 0.0, 1.0)),
        ],
    );
    let load = b.add(
        "rsda",
        "RingLoad",
        580.0,
        210.0,
        &[
            ("loc_mode", ch("Absolute")),
            ("pos", v3(-CENTER_DIST_M, 0.0, 0.0)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("k", n(0.0)),
            ("c", n(0.5)),
        ],
    );

    b.con(drive, "rotor", pinion, "frame");
    b.con(drive, "stator", gnd, "frame");
    b.con(bearing, "A", ring, "frame");
    b.con(bearing, "B", gnd, "frame");
    b.con(load, "A", ring, "frame");
    b.con(load, "B", gnd, "frame");

    let s = &mut b.p.study;
    s.t_end = 0.4;
    s.dt = 5e-4;
    s.out_dt = 0.01;
    s.gravity = [0.0; 3];
    s.contact_method = ContactMethod::Smc;
    b.p
}
