//! 2:1 multi-roller block-and-tackle hoist using `spatial_tendon`.
use crate::prelude::*;
use std::f64::consts::PI;

// Physical parameters (SI):
// Suspended load + moving pulley block: M = 10.0 kg at (0, 0, -1.20) m on a vertical prismatic guide,
// carrying a circular roller of radius R = 0.08 m (axis +Y, mu = 0).
// Fixed overhead dead-end anchor at (-R, 0, 0) and fixed overhead redirection roller at (+2R, 0, 0)
// (radius R = 0.08 m, axis +Y, mu = 0) turning the haul line 90 deg to horizontal (+X at z = +R).
// Horizontal haul handle (HaulHandle) driven along +X by a position-controlled linear actuator
// (HaulDrive) through s_pull = 0.60 m over t in [0.2, 1.8] s (held to t_end = 2.4 s).
// Because HaulHandle moves horizontally on a prismatic guide, its own weight does not bias HaulDrive | force.
const M_LOAD: f64 = 10.0;
const M_HAUL: f64 = 0.20;
const R_SHEAVE: f64 = 0.08;
const Z_LOAD0: f64 = -1.20;
const X_HAUL0: f64 = 0.50;
const S_PULL: f64 = 0.60;
const K_TENDON: f64 = 2.5e4;
const C_TENDON: f64 = 500.0;
const G: f64 = 9.81;

fn block(c: [f64; 3], size: [f64; 3]) -> GeomOp {
    GeomOp::Box { center: pv3(c), size: pv3(size), rot_deg: pv3([0.0; 3]) }
}

fn rod(a: [f64; 3], b: [f64; 3], r: f64) -> GeomOp {
    GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(r) }
}

/// Moving sheave of rope radius `R_SHEAVE` between two straps, with the hung weight below; axis y, origin on the axle.
fn load_block_asset() -> GeometryAsset {
    let y_cyl = |y0: f64, y1: f64, r: f64| rod([0.0, y0, 0.0], [0.0, y1, 0.0], r);
    cad_union(
        "LoadBlock",
        vec![
            ("Groove", y_cyl(-0.009, 0.009, R_SHEAVE - 0.002)),
            ("Front flange", y_cyl(0.008, 0.014, R_SHEAVE + 0.01)),
            ("Rear flange", y_cyl(-0.014, -0.008, R_SHEAVE + 0.01)),
            ("Axle", y_cyl(-0.036, 0.036, 0.013)),
            ("Front strap", block([0.0, 0.027, -0.066], [0.034, 0.01, 0.17])),
            ("Rear strap", block([0.0, -0.027, -0.066], [0.034, 0.01, 0.17])),
            ("Cross bar", block([0.0, 0.0, -0.145], [0.05, 0.064, 0.022])),
            ("Weight", rod([0.0, 0.0, -0.23], [0.0, 0.0, -0.15], 0.07)),
        ],
    )
}

/// Columns, overhead beam, sheave axle and hangers, and the rail of the haul handle.
fn hoist_frame_asset() -> GeometryAsset {
    cad_union(
        "HoistFrame",
        vec![
            ("Left column", block([-0.24, 0.0, -0.64], [0.05, 0.06, 1.62])),
            ("Right column", block([1.22, 0.0, -0.64], [0.05, 0.06, 1.62])),
            ("Left foot", block([-0.24, 0.0, -1.44], [0.16, 0.32, 0.02])),
            ("Right foot", block([1.22, 0.0, -1.44], [0.16, 0.32, 0.02])),
            ("Top beam", block([0.49, 0.0, 0.17], [1.51, 0.06, 0.05])),
            ("Anchor hanger", block([-R_SHEAVE, 0.0, 0.102], [0.02, 0.02, 0.125])),
            ("Front cheek", block([2.0 * R_SHEAVE, 0.042, 0.072], [0.036, 0.012, 0.185])),
            ("Rear cheek", block([2.0 * R_SHEAVE, -0.042, 0.072], [0.036, 0.012, 0.185])),
            ("Sheave axle", rod([2.0 * R_SHEAVE, -0.05, 0.0], [2.0 * R_SHEAVE, 0.05, 0.0], 0.0105)),
            ("Haul rail", block([0.84, 0.0, 0.034], [0.75, 0.03, 0.018])),
        ],
    )
}

/// Eye bolt that holds the dead end of the rope at its centre.
fn eye_bolt_asset() -> GeometryAsset {
    let eye =
        GeomOp::Torus { center: pv3([0.0; 3]), axis: pv3([0.0, 1.0, 0.0]), major: pnum(0.015), minor: pnum(0.005) };
    cad_union("AnchorPost", vec![("Eye", eye), ("Shank", rod([0.0, 0.0, 0.016], [0.0, 0.0, 0.048], 0.007))])
}

/// Grip with its slide shoe on the haul rail; the rope ends at the origin.
fn haul_handle_asset() -> GeometryAsset {
    cad_union(
        "HaulHandle",
        vec![
            ("Rope socket", rod([-0.02, 0.0, 0.0], [0.02, 0.0, 0.0], 0.013)),
            ("Stem", block([0.02, 0.0, -0.012], [0.02, 0.022, 0.04])),
            ("Grip bar", rod([0.02, -0.06, 0.0], [0.02, 0.06, 0.0], 0.012)),
            ("Slide shoe", block([0.01, 0.0, -0.028], [0.07, 0.044, 0.018])),
        ],
    )
}

/// Multi-roller 2:1 block-and-tackle hoist verifying mechanical advantage with `spatial_tendon`.
///
/// Analytic reference (M = 10.0 kg, R = 0.08 m, mu = 0, s_pull = 0.60 m, g = 9.81 m/s^2):
/// - Exact 2:1 static force mechanical advantage (two vertical supporting falls):
///     F_pull = T = M * g / 2 = 10.0 * 9.81 / 2 = 49.050 N
///     (`TackleTendon | tension_start` = `TackleTendon | tension_end` = `HaulDrive | force` = 49.05 N).
/// - Initial pretension payout `p0 = T / k = 49.05 / 25000 = 1.962 mm` holds the load in exact
///   zero-sag equilibrium at z0 = -1.200 m before hauling begins.
/// - Exact 2:1 displacement ratio: hauling `HaulDrive` by s_pull = 0.600 m lifts `LoadBlock` by
///     h = s_pull / 2 = 0.300 m (z rises from -1.200 m to -0.900 m, settled by t = 2.0 s).
/// - Exact work conservation: W_in = F_pull * s_pull = 49.05 * 0.60 = 29.43 J = M * g * h.
/// - Total wrap angle: pi (180 deg under moving sheave) + pi/2 (90 deg over upper sheave) = 3*pi/2 = 4.7124 rad.
pub fn build() -> Project {
    let f_pull = 0.5 * M_LOAD * G;
    let h_lift = 0.5 * S_PULL;
    let work_j = M_LOAD * G * h_lift;
    let p_pre = f_pull / K_TENDON;
    let wrap_tot = 1.5 * PI;

    let mut b = B::new(
        "Block and tackle - 2:1 multi-roller spatial tendon hoist",
        &format!(
            "A 2:1 multi-roller block-and-tackle hoist built with a single pure-Rust Spatial Tendon \
             (spatial_tendon) routed from a fixed overhead dead-end anchor (AnchorPost at x = −{R_SHEAVE:.2} m), \
             180 deg under a moving pulley block carrying a M = {M_LOAD:.1} kg vertical load (LoadBlock, \
             radius R = {R_SHEAVE:.2} m, guided vertically by LoadGuide), 90 deg over a fixed upper \
             redirection sheave (UpperSheave at x = +{x_up:.2} m, R = {R_SHEAVE:.2} m), to a horizontal \
             haul handle (HaulHandle) pulled along +X by a Position-controlled Linear Actuator (HaulDrive) \
             through s = {S_PULL:.2} m over t = 0.2–1.8 s. Axial stiffness k = 25 kN/m and damping \
             c = 500 N·s/m give a critically damped vertical mode (k_eff = 4k = 100 kN/m, zeta = 1.0), \
             and constant preload payout p₀ = (M·g/2)/k = {p_mm:.3} mm eliminates initial static sag. \
             Analytic check (mu = 0, g = {G:.2} m/s²): exact 2:1 mechanical advantage gives steady haul \
             force and cable tension F_pull = T = M·g/2 = {f_pull:.2} N (HaulDrive | force = TackleTendon | \
             tension_end = {f_pull:.2} N), exact 2:1 displacement ratio lifts LoadBlock by h = s/2 = \
             {h_lift:.3} m (z: {Z_LOAD0:.3} -> {z_end:.3} m), total wrap angle is 3π/2 = {wrap_tot:.4} rad, \
             and work balances identically W = F_pull·s = M·g·h = {work_j:.2} J. Plot LoadBlock | position z, \
             HaulDrive | position, HaulDrive | force and TackleTendon | tension_end, wrap_angle. The load block is drawn as \
             its sheave with straps and hung weight (mass properties of a solid cylinder of radius R, width 0.10 m).",
            x_up = 2.0 * R_SHEAVE,
            p_mm = p_pre * 1.0e3,
            z_end = Z_LOAD0 + h_lift,
        ),
    );

    b.note(
        60.0,
        20.0,
        "2:1 multi-roller block-and-tackle (M = 10 kg): hauling HaulDrive by s = 0.60 m lifts LoadBlock by h = 0.30 m with exact F_pull = M·g/2 = 49.05 N.",
    );

    let frame = b.add("ground", "Frame", 380.0, 410.0, &[]);
    let floor = b.add("floor", "Floor", 380.0, 500.0, &[("friction", n(0.6)), ("restitution", n(0.05))]);
    b.set_geom(floor, box_asset("Floor", [0.45, 0.0, -1.50], [2.2, 1.0, 0.10], [0.0; 3]));

    // Grounded gantry frame posts and overhead crossbar supporting AnchorPost, UpperSheave, and HaulHandle
    let hoist_frame = b.add("body", "HoistFrame", 100.0, 410.0, &[("fixed", yes()), ("pos", v3(0.0, 0.0, 0.0))]);
    b.set_geom(hoist_frame, hoist_frame_asset());
    b.p.comp_mut(hoist_frame).unwrap().material = Some("steel_s355".into());

    // Fixed overhead dead-end anchor at (-R, 0, 0)
    let anchor_post = b.add(
        "body",
        "AnchorPost",
        100.0,
        120.0,
        &[("mass", n(1.0)), ("pos", v3(-R_SHEAVE, 0.0, 0.0)), ("fixed", yes())],
    );
    b.set_geom(anchor_post, eye_bolt_asset());
    b.p.comp_mut(anchor_post).unwrap().material = Some("steel_aisi304".into());

    // Fixed upper redirection sheave at (+2R, 0, 0), radius R = 0.08 m, axis +Y
    let upper_sheave = b.add(
        "body",
        "UpperSheave",
        380.0,
        120.0,
        &[("mass", n(2.0)), ("pos", v3(2.0 * R_SHEAVE, 0.0, 0.0)), ("fixed", yes())],
    );
    b.p.comp_mut(upper_sheave).unwrap().material = Some("al_6061_t6".into());
    import_step(&mut b, upper_sheave, "joint_sheave_r80");

    // Suspended 10 kg load integrated with the moving lower sheave (radius R = 0.08 m, axis +Y)
    let load_block = b.add(
        "body",
        "LoadBlock",
        140.0,
        270.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M_LOAD)),
            ("inertia", v3(M_LOAD * 0.0292 / 12.0, M_LOAD * 0.0032, M_LOAD * 0.0292 / 12.0)),
            ("pos", v3(0.0, 0.0, Z_LOAD0)),
        ],
    );
    b.set_geom(load_block, load_block_asset());
    b.p.comp_mut(load_block).unwrap().material = Some("brass_c360".into());

    // Horizontal haul handle sliding along +X at z = +R (exact top tangent of UpperSheave)
    let haul_handle = b.add(
        "body",
        "HaulHandle",
        680.0,
        270.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M_HAUL)),
            ("inertia", v3(M_HAUL * 0.0072 / 12.0, M_HAUL * 0.0072 / 12.0, M_HAUL * 0.0072 / 12.0)),
            ("pos", v3(X_HAUL0, 0.0, R_SHEAVE)),
        ],
    );
    b.set_geom(haul_handle, haul_handle_asset());
    b.p.comp_mut(haul_handle).unwrap().material = Some("al_6061_t6".into());

    // Vertical prismatic guide for LoadBlock
    let load_guide =
        b.add("prismatic", "LoadGuide", 240.0, 380.0, &[("pos", v3(0.0, 0.0, Z_LOAD0)), ("axis", v3(0.0, 0.0, 1.0))]);

    // Horizontal linear position actuator pulling HaulHandle by +0.60 m along +X
    let haul_drive = b.add(
        "motor_lin",
        "HaulDrive",
        540.0,
        380.0,
        &[
            ("mode", ch("Position")),
            ("guide", ch("Prismatic")),
            ("pos", v3(X_HAUL0, 0.0, R_SHEAVE)),
            ("axis", v3(1.0, 0.0, 0.0)),
            ("fn", f(FnSpec::Step { t0: 0.2, y0: 0.0, t1: 1.8, y1: S_PULL })),
        ],
    );

    b.con(load_guide, "A", load_block, "frame");
    b.con(load_guide, "B", frame, "frame");
    b.con(haul_drive, "slider", haul_handle, "frame");
    b.con(haul_drive, "guide", frame, "frame");

    // Multi-roller routed tendon:
    // AnchorPost -> under LoadBlock (side = -1 about +Y, 180 deg) -> over UpperSheave (side = +1 about +Y, 90 deg) -> HaulHandle
    let path_json = format!(
        r#"[{{"kind":"anchor","body":"AnchorPost","pos":[0.0,0.0,0.0]}},{{"kind":"roller","body":"LoadBlock","pos":[0.0,0.0,0.0],"axis":[0.0,1.0,0.0],"radius":{R_SHEAVE},"mu":0.0,"side":-1,"capstan":true}},{{"kind":"roller","body":"UpperSheave","pos":[0.0,0.0,0.0],"axis":[0.0,1.0,0.0],"radius":{R_SHEAVE},"mu":0.0,"side":1,"capstan":true}},{{"kind":"anchor","body":"HaulHandle","pos":[0.0,0.0,0.0]}}]"#
    );

    let _tendon = b.add(
        "spatial_tendon",
        "TackleTendon",
        380.0,
        255.0,
        &[
            ("path_json", txt(&path_json)),
            ("stiffness", n(K_TENDON)),
            ("damping", n(C_TENDON)),
            ("rest_length", n(0.0)),
            ("v_eps", n(1.0e-3)),
            ("winch_radius", n(0.02)),
            ("payout", fc(p_pre)),
        ],
    );

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0, 0.0, -G];
    s.t_end = 1.90;
    s.dt = 5e-4;
    s.out_dt = 0.01;
    b.p
}
