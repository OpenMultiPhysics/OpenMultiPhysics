//! Planar 2R articulated arm performing hybrid force/motion polishing via `sensor_contact` + `ctl_osc`.
use crate::prelude::*;
use BoolOpOrMod::{Subtract, Union};

// Vertical-plane (XZ) 2R polishing arm with +Y revolute axes (positive q pitches downward from +X):
// Shoulder at (0, 0, Z0 = 0.44 m); symmetric links L1 = L2 = 0.45 m.
// Link1: mass m1 = 2.0 kg, uniform 0.45 x 0.05 x 0.05 m bar.
// Link2: mass m2 = 1.5 kg, uniform 0.45 x 0.04 x 0.04 m bar, rigidly welded (fixed_joint) to a
// spherical polishing Tool (r_tool = 0.04 m, m_tool = 0.5 kg) at its distal end (x = 0.45 m in
// Link2's joint frame). Combined Link2+Tool mass properties are passed verbatim to ctl_osc's
// Featherstone RNEA/CRBA model so gravity and inertia decoupling are dynamically exact.
// Floor top sits at z = 0.0 m; initial elbow-up assembly places Tool center at (0.45, 0, 0.04) m
// (just touching the polishing plate at z = 0.0 m) at q = [0, 0].
const Z0: f64 = 0.44;
const L1: f64 = 0.45;
const L2: f64 = 0.45;
const X0: f64 = 0.45;
const R_TOOL: f64 = 0.04;
const M1: f64 = 2.0;
const M2_ROD: f64 = 1.5;
const M_TOOL: f64 = 0.5;
const F_TARGET_Z: f64 = 15.0;
const PLATE_MU: f64 = 0.10;

/// Forged arm link along local X with its joint axes along Y: an eye at -l/2 that runs in the fork of the link before
/// it, and a fork at +l/2 with its pin. `hh` is half the beam thickness, `w` half its in-plane depth, `r` the eye
/// radius. Lengths in m.
fn link_asset(name: &str, l: f64, hh: f64, w: f64, r: f64) -> GeometryAsset {
    let (a, b) = (-0.5 * l, 0.5 * l);
    let pin = |x: f64, y0: f64, y1: f64, radius: f64| GeomOp::Cylinder {
        a: pv3([x, y0, 0.0]),
        b: pv3([x, y1, 0.0]),
        radius: pnum(radius),
    };
    let block = |x0: f64, x1: f64, y0: f64, y1: f64, half: f64| GeomOp::Box {
        center: pv3([0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.0]),
        size: pv3([x1 - x0, y1 - y0, 2.0 * half]),
        rot_deg: pv3([0.0; 3]),
    };
    cad_csg(
        name,
        vec![
            ("Beam", Union, block(a + r + 0.004, b - r - 0.004, -hh, hh, w)),
            ("Eye neck", Union, block(a, a + r + 0.008, -0.011, 0.011, 0.7 * r)),
            ("Eye", Union, pin(a, -0.011, 0.011, r)),
            ("Fork bridge", Union, block(b - r - 0.012, b - r - 0.003, -hh - 0.003, hh + 0.003, w)),
            ("Fork cheek left", Union, block(b - r - 0.010, b, 0.013, 0.028, 0.8 * r)),
            ("Fork cheek right", Union, block(b - r - 0.010, b, -0.028, -0.013, 0.8 * r)),
            ("Fork eye left", Union, pin(b, 0.013, 0.028, r)),
            ("Fork eye right", Union, pin(b, -0.028, -0.013, r)),
            ("Fork pin", Union, pin(b, -0.033, 0.033, 0.0085)),
            ("Eye bore", Subtract, pin(a, -0.02, 0.02, 0.009)),
        ],
    )
}

/// Column bolted to the table with the shoulder yoke at height [`Z0`].
fn pedestal_asset() -> GeometryAsset {
    let post = |z0: f64, z1: f64, radius: f64| GeomOp::Cylinder {
        a: pv3([0.0, 0.0, z0]),
        b: pv3([0.0, 0.0, z1]),
        radius: pnum(radius),
    };
    let across = |y0: f64, y1: f64, radius: f64| GeomOp::Cylinder {
        a: pv3([0.0, y0, Z0]),
        b: pv3([0.0, y1, Z0]),
        radius: pnum(radius),
    };
    let cheek = |y: f64| GeomOp::Box {
        center: pv3([0.0, y, Z0 - 0.028]),
        size: pv3([0.054, 0.015, 0.056]),
        rot_deg: pv3([0.0; 3]),
    };
    let mut shapes = vec![
        ("Base flange", Union, post(0.0, 0.016, 0.095)),
        ("Column", Union, post(0.0, Z0 - 0.06, 0.055)),
        ("Yoke floor", Union, post(Z0 - 0.065, Z0 - 0.045, 0.045)),
        ("Yoke cheek left", Union, cheek(0.0205)),
        ("Yoke cheek right", Union, cheek(-0.0205)),
        ("Shoulder eye left", Union, across(0.013, 0.028, 0.031)),
        ("Shoulder eye right", Union, across(-0.028, -0.013, 0.031)),
        ("Shoulder pin", Union, across(-0.02, 0.02, 0.0088)),
        ("Shoulder drive", Union, across(0.027, 0.062, 0.042)),
    ];
    for (name, x, y) in [("Bolt 1", 0.075, 0.0), ("Bolt 2", 0.0, 0.075), ("Bolt 3", -0.075, 0.0), ("Bolt 4", 0.0, -0.075)]
    {
        let head = GeomOp::Cylinder { a: pv3([x, y, 0.015]), b: pv3([x, y, 0.024]), radius: pnum(0.009) };
        shapes.push((name, Union, head));
    }
    cad_csg("BasePedestal", shapes)
}

/// Operational-space hybrid force/motion polishing benchmark (`sensor_contact` wired into `ctl_osc`).
///
/// Analytic reference (Khatib 1987 operational-space formulation, F_z,d = 15.0 N, mu = 0.10):
/// - Selection matrix S = diag(1, 1, 0): tangential X axis is motion-controlled along the smooth
///   polishing sweep x_d(t) = 0.45 + 0.06*(1 - cos(0.5*pi*t)) m (sweeping from 0.45 m to 0.57 m
///   and back to 0.45 m over T = 4.0 s, peak tangential speed 0.094 m/s), while normal Z axis is
///   force-controlled to regulate contact reaction F_z = +15.0 N against the horizontal plate.
/// - Because `measured_is_reaction = true` matches `sensor_contact` (reaction force ON the tool),
///   steady-state equilibrium occurs when PadForce | fz = 15.0 N, PadForce | ft = mu * F_z = 1.50 N
///   during tangential sliding, and OSC | force_err_norm decays below 0.5 N while TcpProbe | position x
///   tracks RefX | out within ~5 mm across the full polishing pass.
pub fn build() -> Project {
    let mut b = B::new(
        "Planar 2R arm - hybrid force/motion polishing (OSC)",
        "A vertical-plane 2R articulated polishing arm (shoulder at z = 0.44 m; L1 = L2 = 0.45 m; \
         Link1 = 2.0 kg, Link2 = 1.5 kg rigidly joined to a 0.5 kg, r = 0.04 m spherical polishing \
         Tool) presses against a horizontal plate (Floor, top at z = 0, elastomer contact E = 0.2 MPa, \
         mu = 0.10, e = 0) under Khatib (1987) Operational-Space Control (ctl_osc). A Contact Force \
         Sensor (PadForce, counterpart = 'Floor') on Tool wires its world contact force (fx, fy, fz) \
         directly into ctl_osc (selection = [1, 1, 0]: motion along X, force along Z, f_target = \
         [0, 0, 15] N, kp_pos = 400 s^-2, kd_pos = 40 s^-1, kp_force = 0.4, ki_force = 4.0 s^-1, \
         kd_vel_force = 140 N·s/m). RefX sweeps the pad smoothly along x_d(t) = 0.45 + \
         0.06*(1 - cos(0.5*pi*t)) m over 4.0 s while ctl_osc outputs dynamically decoupled torques \
         to Shoulder and Elbow Torque motors. Analytic check: normal contact force PadForce | fz \
         settles smoothly to 15.0 N (within ~0.5 N steady regulation), sliding friction during the \
         pass is PadForce | ft ~ mu * 15 = 1.50 N, and TcpProbe | position x tracks RefX | out \
         across [0.45, 0.57] m. Plot PadForce | fz, PadForce | ft, TcpProbe | position x and RefX | out.",
    );

    b.note(
        60.0,
        20.0,
        "Hybrid force/motion lane (top): RefX (motion X) and PadForce.fx/fy/fz (contact Z = 15 N) wire into Osc (ctl_osc), driving Shoulder/Elbow Torque motors on the 2R polishing arm (bottom).",
    );

    // Exact initial elbow-up geometry at q = [0, 0] placing Tool center at (X0, 0, R_TOOL)
    let dx = X0;
    let dz = R_TOOL - Z0; // -0.40 m
    let dist = (dx * dx + dz * dz).sqrt();
    let phi = (-dz).atan2(dx);
    let beta = (dist / (2.0 * L1)).acos();
    let alpha1 = phi - beta; // negative pitch (+Y) -> Link1 slightly upward
    let alpha2 = 2.0 * beta; // positive pitch (+Y) -> Link2 downward to plate
    let alpha12 = alpha1 + alpha2;

    let l1_com_x = 0.5 * L1 * alpha1.cos();
    let l1_com_z = Z0 - 0.5 * L1 * alpha1.sin();
    let elbow_x = L1 * alpha1.cos();
    let elbow_z = Z0 - L1 * alpha1.sin();
    let l2_com_x = elbow_x + 0.5 * L2 * alpha12.cos();
    let l2_com_z = elbow_z - 0.5 * L2 * alpha12.sin();
    let tcp_x = elbow_x + L2 * alpha12.cos();
    let tcp_z = elbow_z - L2 * alpha12.sin();

    // Exact rigid-body inertias matching Chrono bodies and Featherstone chain_json
    let i1_xx = M1 * (0.05 * 0.05 + 0.05 * 0.05) / 12.0;
    let i1_yy = M1 * (L1 * L1 + 0.05 * 0.05) / 12.0;
    let i2_rod_xx = M2_ROD * (0.04 * 0.04 + 0.04 * 0.04) / 12.0;
    let i2_rod_yy = M2_ROD * (L2 * L2 + 0.04 * 0.04) / 12.0;
    let i_tool = 0.4 * M_TOOL * R_TOOL * R_TOOL;

    // Combined Link2 + Tool mass properties in Joint 2's frame (for exact RNEA/CRBA)
    let m2_tot = M2_ROD + M_TOOL;
    let c2_tot = (M2_ROD * 0.5 * L2 + M_TOOL * L2) / m2_tot;
    let i2_tot_xx = i2_rod_xx + i_tool;
    let i2_tot_yy = i2_rod_yy
        + M2_ROD * (0.5 * L2 - c2_tot).powi(2)
        + i_tool
        + M_TOOL * (L2 - c2_tot).powi(2);

    // ------------------------------------------------------------------ 3D mechanics (bottom lane)
    let base = b.add("ground", "Base", 60.0, 440.0, &[]);
    let pedestal = b.add("body", "BasePedestal", 60.0, 540.0, &[("fixed", yes()), ("pos", v3(0.0, 0.0, 0.0))]);
    b.set_geom(pedestal, pedestal_asset());
    b.p.comp_mut(pedestal).unwrap().material = Some("steel_s355".into());
    let floor = b.add(
        "floor",
        "Floor",
        920.0,
        540.0,
        &[
            ("young", n(2.0e5)),
            ("friction", n(PLATE_MU)),
            ("restitution", n(0.0)),
        ],
    );
    b.set_geom(floor, box_asset("Floor", [0.35, 0.0, -0.04], [1.10, 0.50, 0.08], [0.0; 3]));

    let link1 = b.add(
        "body",
        "Link1",
        300.0,
        440.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M1)),
            ("inertia", v3(i1_xx, i1_yy, i1_yy)),
            ("pos", v3(l1_com_x, 0.0, l1_com_z)),
            ("rot", v3(0.0, alpha1.to_degrees(), 0.0)),
        ],
    );
    b.set_geom(link1, link_asset("Link1", L1, 0.022, 0.024, 0.03));
    b.p.comp_mut(link1).unwrap().material = Some("al_6061_t6".into());

    let link2 = b.add(
        "body",
        "Link2",
        560.0,
        440.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M2_ROD)),
            ("inertia", v3(i2_rod_xx, i2_rod_yy, i2_rod_yy)),
            ("pos", v3(l2_com_x, 0.0, l2_com_z)),
            ("rot", v3(0.0, alpha12.to_degrees(), 0.0)),
        ],
    );
    b.set_geom(link2, link_asset("Link2", L2, 0.018, 0.018, 0.022));
    b.p.comp_mut(link2).unwrap().material = Some("steel_aisi304".into());

    let tool = b.add(
        "body",
        "Tool",
        820.0,
        440.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(M_TOOL)),
            ("inertia", v3(i_tool, i_tool, i_tool)),
            ("pos", v3(tcp_x, 0.0, tcp_z)),
            ("collide", yes()),
            ("young", n(2.0e5)),
            ("friction", n(PLATE_MU)),
            ("restitution", n(0.0)),
        ],
    );
    b.set_geom(tool, sphere_asset("Tool", [0.0; 3], R_TOOL));
    b.p.comp_mut(tool).unwrap().material = Some("brass_c360".into());

    let shoulder = b.add(
        "motor_rot",
        "Shoulder",
        180.0,
        440.0,
        &[
            ("mode", ch("Torque")),
            ("pos", v3(0.0, 0.0, Z0)),
            ("axis", v3(0.0, 1.0, 0.0)),
            ("guide", ch("Revolute")),
            ("fn", fc(0.0)),
        ],
    );
    let elbow = b.add(
        "motor_rot",
        "Elbow",
        430.0,
        440.0,
        &[
            ("mode", ch("Torque")),
            ("pos", v3(elbow_x, 0.0, elbow_z)),
            ("axis", v3(0.0, 1.0, 0.0)),
            ("guide", ch("Revolute")),
            ("fn", fc(0.0)),
        ],
    );
    let tool_mount = b.add(
        "fixed_joint",
        "ToolMount",
        690.0,
        440.0,
        &[("pos", v3(tcp_x, 0.0, tcp_z))],
    );
    let tcp_probe = b.add(
        "point_probe",
        "TcpProbe",
        960.0,
        440.0,
        &[("point", v3(0.0, 0.0, 0.0))],
    );

    b.con(shoulder, "rotor", link1, "frame");
    b.con(shoulder, "stator", base, "frame");
    b.con(elbow, "rotor", link2, "frame");
    b.con(elbow, "stator", link1, "frame");
    b.con(tool_mount, "A", tool, "frame");
    b.con(tool_mount, "B", link2, "frame");
    b.con(tcp_probe, "at", tool, "frame");

    // Contact wrench sensor mounted on Tool, filtered to Floor
    let pad_force = b.add(
        "sensor_contact",
        "PadForce",
        120.0,
        250.0,
        &[("counterpart", txt("Floor")), ("rate", n(0.0))],
    );
    b.con(pad_force, "body", tool, "frame");

    // ------------------------------------------------------------------ 0D hybrid OSC lane (top)
    let ref_x = b.add(
        "ctl_math",
        "RefX",
        120.0,
        110.0,
        &[
            ("op", ch("CustomExpr")),
            ("expr", txt("0.45 + 0.06*(1 - cos(0.5*pi*t))")),
        ],
    );

    let chain_json = format!(
        r#"{{"joints":[{{"name":"j1","type":"R","axis":[0,1,0],"pos":[0,0,{Z0}],"rpy":[0,{alpha1:.15},0],"mass":{M1},"com":[{c1},0,0],"inertia":[{i1_xx:.8},{i1_yy:.8},{i1_yy:.8}],"limits":[-3.14159,3.14159]}},{{"name":"j2","type":"R","axis":[0,1,0],"pos":[{L1},0,0],"rpy":[0,{alpha2:.15},0],"mass":{m2_tot},"com":[{c2_tot:.8},0,0],"inertia":[{i2_tot_xx:.8},{i2_tot_yy:.8},{i2_tot_yy:.8}],"limits":[-3.14159,3.14159]}}],"tcp_pos":[{L2},0,0],"gravity":[0,0,-9.81]}}"#,
        c1 = 0.5 * L1,
    );

    let osc = b.add(
        "ctl_osc",
        "Osc",
        430.0,
        175.0,
        &[
            ("preset", ch("Custom JSON")),
            ("chain_json", txt(&chain_json)),
            ("n_dof", i(2)),
            ("selection", txt("1, 1, 0")),
            ("use_orientation", no()),
            ("x_target", txt("0.45, 0.0, 0.04")),
            ("f_target", txt(&format!("0, 0, {F_TARGET_Z}"))),
            ("measured_is_reaction", yes()),
            ("kp_pos", n(400.0)),
            ("kd_pos", n(40.0)),
            ("kp_force", n(0.4)),
            ("ki_force", n(4.0)),
            ("kd_vel_force", n(140.0)),
            ("damping", n(1e-4)),
            ("posture_kp", n(0.0)),
            ("posture_kd", n(0.0)),
            ("compensate_coriolis", yes()),
            ("tau_limit", n(100.0)),
            ("q0", txt("0, 0")),
            ("q_meas", txt("Shoulder | angle; Elbow | angle")),
            ("qd_meas", txt("Shoulder | speed; Elbow | speed")),
        ],
    );

    let tau1 = b.add(
        "ctl_actuator",
        "Tau1",
        720.0,
        115.0,
        &[("target", txt("Shoulder | fn")), ("u_min", n(-100.0)), ("u_max", n(100.0))],
    );
    let tau2 = b.add(
        "ctl_actuator",
        "Tau2",
        720.0,
        235.0,
        &[("target", txt("Elbow | fn")), ("u_min", n(-100.0)), ("u_max", n(100.0))],
    );

    b.con(ref_x, "out", osc, "tx");
    b.con(pad_force, "fx", osc, "fx");
    b.con(pad_force, "fy", osc, "fy");
    b.con(pad_force, "fz", osc, "fz");
    b.con(osc, "out1", tau1, "in");
    b.con(osc, "out2", tau2, "in");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.integrator = Integrator::EulerImplicitLinearized;
    s.contact_model = ContactModel::PlainCoulomb;
    s.gravity = [0.0, 0.0, -9.81];
    s.t_end = 4.0;
    s.dt = 5e-4;
    s.out_dt = 0.01;
    b.p
}
