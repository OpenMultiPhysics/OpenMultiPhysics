//! Parallel-jaw gripper with two prismatic jaws coupled via bilateral `mimic_joint` grasping and lifting a payload.
use crate::prelude::*;

// Physical parameters (SI):
// - Payload block resting on Floor (top z = 0): mass m_p = 0.40 kg (weight W = 3.924 N),
//   dimensions 0.060 x 0.060 x 0.080 m (left/right faces at x = +-0.030 m, CoM at z = 0.040 m).
// - Gripper Palm (0.80 kg at z = 0.125 m) lifted vertically by WristLift (+0.080 m over t in [0.70, 1.30] s).
// - Two symmetric prismatic jaws (JawL, JawR, 0.15 kg each, 0.020 x 0.050 x 0.090 m centered at
//   x = +-0.055 m, z = 0.055 m -> inner gripping faces at x = +-0.045 m, 15.0 mm initial clearance
//   per side, gripping +15 mm above Payload CoM for pendulum-stable self-righting hold).
// - JawMaster (motor_lin, Force mode, Prismatic guide along +X) ramps closing force F_cmd from 0 to
//   20.0 N over t in [0.05, 0.55] s. GripperMimic (mimic_joint, ratio = -1.0, kp = 20 kN/m, kd = 60 N*s/m,
//   bilateral = true) couples JawSlave (prismatic on JawR) in exact opposing symmetry q_slave = -q_master.
const M_PAYLOAD: f64 = 0.40;
const W_PAYLOAD: f64 = 0.060;
const H_PAYLOAD: f64 = 0.080;
const M_PALM: f64 = 0.80;
const M_JAW: f64 = 0.15;
const X_JAW0: f64 = 0.055;
const JAW_THICK: f64 = 0.020;
const Z_JAW: f64 = 0.055;
const Z_PALM: f64 = 0.125;
const LIFT_H: f64 = 0.080;
const MU_GRIP: f64 = 0.70;
const F_CMD: f64 = 20.0;
const KP_MIMIC: f64 = 2.0e4;
const KD_MIMIC: f64 = 60.0;
const G: f64 = 9.81;

/// Bolted gantry column behind the gripper with the linear guide that carries the palm.
fn gantry_asset() -> GeometryAsset {
    let block = |c: [f64; 3], size: [f64; 3]| GeomOp::Box { center: pv3(c), size: pv3(size), rot_deg: pv3([0.0; 3]) };
    let mut shapes = vec![
        ("Foot plate", block([0.0, 0.0, 0.008], [0.12, 0.09, 0.016])),
        ("Column", block([0.0, -0.004, 0.14], [0.036, 0.028, 0.28])),
        ("Guide rail", block([0.0, 0.013, 0.15], [0.016, 0.008, 0.25])),
        ("End stop", block([0.0, 0.006, 0.276], [0.036, 0.022, 0.008])),
    ];
    for (name, x, y) in [("Bolt 1", 0.046, 0.03), ("Bolt 2", -0.046, 0.03), ("Bolt 3", 0.046, -0.03), ("Bolt 4", -0.046, -0.03)]
    {
        let head = GeomOp::Cylinder { a: pv3([x, y, 0.015]), b: pv3([x, y, 0.022]), radius: pnum(0.007) };
        shapes.push((name, head));
    }
    cad_union("GantryColumn", shapes)
}

/// Gripper body: the jaw guide with its two rails and end caps, the arm to the carriage on the gantry rail and the jaw
/// drive on top. The origin is the jaw guide center.
fn palm_asset() -> GeometryAsset {
    let block = |c: [f64; 3], size: [f64; 3]| GeomOp::Box { center: pv3(c), size: pv3(size), rot_deg: pv3([0.0; 3]) };
    let drive = GeomOp::Cylinder { a: pv3([-0.035, 0.0, 0.024]), b: pv3([0.035, 0.0, 0.024]), radius: pnum(0.017) };
    cad_union(
        "Palm",
        vec![
            ("Guide body", block([0.0, 0.0, 0.0], [0.168, 0.05, 0.026])),
            ("Rail front", block([0.0, 0.026, -0.008], [0.168, 0.008, 0.01])),
            ("Rail back", block([0.0, -0.026, -0.008], [0.168, 0.008, 0.01])),
            ("End cap left", block([-0.087, 0.0, 0.0], [0.008, 0.06, 0.03])),
            ("End cap right", block([0.087, 0.0, 0.0], [0.008, 0.06, 0.03])),
            ("Jaw drive", drive),
            ("Arm", block([0.0, -0.05, 0.0], [0.04, 0.056, 0.024])),
            ("Carriage", block([0.0, -0.077, 0.0], [0.05, 0.016, 0.05])),
        ],
    )
}

/// Parallel-jaw gripper with bilateral `mimic_joint` (`q_slave = -q_master`) smoothly grasping and
/// lifting a rigid payload block under NSC Coulomb contact.
///
/// Analytic checks (m_p = 0.40 kg, mu = 0.70, F_cmd = 20.0 N, k_p = 20 kN/m, g = 9.81 m/s^2):
/// - Symmetric free closure: initial jaw gap is 2*(0.055 - 0.010) = 90.0 mm vs payload width 60.0 mm,
///   so both jaws close symmetrically by 15.0 mm (q_master = +0.015 m, q_slave = -0.015 m) to contact
///   Payload simultaneously while keeping Payload centered at x = 0.000 m.
/// - Bilateral virtual-work force balance (ratio k = -1, bilateral = true):
///     JawL: F_cmd + Q - F_n = 0,  JawR: Q + F_n = 0  =>  F_n = F_cmd / 2 = 10.00 N per jaw,
///     mimic effort Q = -10.00 N, master reaction Q_1 = -k*Q = -10.00 N.
/// - Steady-state mimic tracking error under full 10 N pinch:
///     e = q_slave + q_master = -Q / k_p = F_n / k_p = 10.0 / 20000 = 0.50 mm (zero during free hold).
/// - Coulomb friction-cone lift condition: payload weight W = m_p * g = 3.924 N requires
///     F_n,min = W / (2*mu) = 2.803 N per jaw; applied pinch yields friction capacity
///     2*mu*F_n = 14.00 N (safety factor 3.57). During lift (t = 0.70..1.30 s) and hold (1.30..1.60 s),
///     Payload | position z rises cleanly from 0.040 m to 0.120 m (+0.080 m) with zero creep while
///     each jaw carries vertical shear f_z = -W/2 = -1.962 N and normal pinch f_n = 10.00 N.
pub fn build() -> Project {
    let w_payload = M_PAYLOAD * G;
    let fn_each = 0.5 * F_CMD;
    let e_mm = (fn_each / KP_MIMIC) * 1.0e3;
    let fn_min = w_payload / (2.0 * MU_GRIP);
    let f_cap = 2.0 * MU_GRIP * fn_each;
    let sf = f_cap / w_payload;
    let gap_each_mm = ((X_JAW0 - 0.5 * JAW_THICK) - 0.5 * W_PAYLOAD) * 1.0e3;
    let z_lifted = 0.5 * H_PAYLOAD + LIFT_H;

    let desc = format!(
        "A two-jaw parallel gripper (Palm 0.80 kg on vertical WristLift actuator; symmetric prismatic \
         JawL and JawR, 0.15 kg each, inner faces at x = +-45 mm, mu = {MU_GRIP:.2}) coupled by a \
         bilateral Mimic Joint (GripperMimic, ratio = -1.0, k_p = 20 kN/m, k_d = 60 N·s/m) smoothly \
         grasps and lifts a rigid {M_PAYLOAD:.2} kg Payload block (60 x 60 x 80 mm, weight W = \
         {w_payload:.3} N) off a Floor under Chrono NSC (APGD) Coulomb friction-cone contact. \
         JawMaster (Force-mode linear actuator on JawL along +X) ramps closing force from 0 to \
         F_cmd = {F_CMD:.1} N over t in [0.05, 0.55] s, closing both jaws symmetrically by \
         {gap_each_mm:.1} mm onto Payload; WristLift then lifts Palm by +{LIFT_H:.3} m over \
         t in [0.70, 1.30] s and holds suspended until t = 1.60 s. \
         Analytic checks (g = {G:.2} m/s^2): \
         (1) Symmetric closure: q_master -> +{gap_each_mm:.1} mm and q_slave -> -{gap_each_mm:.1} mm \
         keeping Payload centered near x = 0; \
         (2) Bilateral virtual-work force split: static equilibrium gives normal pinch \
         F_n = F_cmd / 2 = {fn_each:.2} N on each jaw (JawL_Contact | fn, JawR_Contact | fn) and \
         steady-state mimic error e = q_slave + q_master = F_n / k_p = {e_mm:.2} mm (< 1 mm); \
         (3) Coulomb lift condition: 2*mu*F_n = {f_cap:.2} N >= W = {w_payload:.3} N \
         (F_n,min = {fn_min:.3} N, safety factor {sf:.2}), lifting Payload | position z cleanly from \
         0.040 m to {z_lifted:.3} m with zero hold creep and vertical jaw shear |f_z| = W/2 = \
         {fz_each:.3} N per jaw. Plot GripperMimic | master_coord, slave_coord, error, \
         JawL_Contact | fn, JawR_Contact | fn and Payload | position z.",
        fz_each = 0.5 * w_payload,
    );

    let mut b = B::new(
        "Parallel-jaw gripper with bilateral mimic joint - grasp and lift (NSC)",
        &desc,
    );
    b.note(
        40.0,
        20.0,
        "JawMaster (Force ramp 0->20 N) + bilateral GripperMimic (ratio = -1) close JawL and JawR symmetrically (F_n = 10 N/jaw, |e| = 0.50 mm), then WristLift raises Payload +80 mm under NSC Coulomb contact.",
    );

    // Table floor (top surface at z = 0)
    let floor = b.add(
        "floor",
        "Floor",
        100.0,
        360.0,
        &[("friction", n(0.4)), ("restitution", n(0.0))],
    );
    b.set_geom(floor, box_asset("Floor", [0.0, 0.0, -0.02], [0.60, 0.60, 0.04], [0.0; 3]));

    // Rigid payload block resting flush on Floor
    let payload = b.add(
        "body",
        "Payload",
        780.0,
        360.0,
        &[
            ("mass", n(M_PAYLOAD)),
            ("pos", v3(0.0, 0.0, 0.5 * H_PAYLOAD)),
            ("collide", yes()),
            ("friction", n(MU_GRIP)),
            ("restitution", n(0.0)),
        ],
    );
    b.set_geom(
        payload,
        box_asset("Payload", [0.0; 3], [W_PAYLOAD, W_PAYLOAD, H_PAYLOAD], [0.0; 3]),
    );
    b.p.comp_mut(payload).unwrap().material = Some("brass_c360".into());

    // Light grounded gantry column behind the gripper carriage (touching Floor at z = 0)
    let gantry = b.add("body", "GantryColumn", 100.0, 140.0, &[("fixed", yes()), ("pos", v3(0.0, -0.10, 0.0))]);
    b.set_geom(gantry, gantry_asset());
    b.p.comp_mut(gantry).unwrap().material = Some("steel_s355".into());

    // Gripper palm body + rear guide collar riding on GantryColumn
    // mass properties of the union of a 0.18 x 0.06 x 0.03 m bar and a 0.05 x 0.11 x 0.028 m arm toward the column
    let palm = b.add(
        "body",
        "Palm",
        340.0,
        220.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M_PALM)),
            ("com", v3(0.0, -0.017981651, 0.0)),
            ("inertia", v3(0.0010942652, 0.0017059645, 0.0026842028)),
            ("pos", v3(0.0, 0.0, Z_PALM)),
        ],
    );
    b.set_geom(palm, palm_asset());
    b.p.comp_mut(palm).unwrap().material = Some("al_6061_t6".into());

    let lift = b.add(
        "motor_lin",
        "WristLift",
        200.0,
        280.0,
        &[
            ("mode", ch("Position")),
            ("guide", ch("Prismatic")),
            ("pos", v3(0.0, 0.0, Z_PALM)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("fn", f(FnSpec::Step { t0: 0.70, y0: 0.0, t1: 1.30, y1: LIFT_H })),
        ],
    );
    b.con(lift, "slider", palm, "frame");
    b.con(lift, "guide", floor, "frame");

    // Two symmetric parallel jaws (top extended +14 mm into Palm guide slot -> 0 mm air gap, bottom clearance unchanged)
    let jaw_geom = b.add_geom(box_asset("Jaw", [0.0, 0.0, 0.007], [JAW_THICK, 0.050, 0.104], [0.0; 3]));

    let jaw_l = b.add(
        "body",
        "JawL",
        640.0,
        140.0,
        &[
            ("mass", n(M_JAW)),
            ("pos", v3(-X_JAW0, 0.0, Z_JAW)),
            ("collide", yes()),
            ("friction", n(MU_GRIP)),
            ("restitution", n(0.0)),
        ],
    );
    b.bind_geom(jaw_l, jaw_geom);
    b.p.comp_mut(jaw_l).unwrap().material = Some("cfrp_t300_epoxy".into());

    let jaw_r = b.add(
        "body",
        "JawR",
        640.0,
        290.0,
        &[
            ("mass", n(M_JAW)),
            ("pos", v3(X_JAW0, 0.0, Z_JAW)),
            ("collide", yes()),
            ("friction", n(MU_GRIP)),
            ("restitution", n(0.0)),
        ],
    );
    b.bind_geom(jaw_r, jaw_geom);
    b.p.comp_mut(jaw_r).unwrap().material = Some("cfrp_t300_epoxy".into());

    // Master Force-mode linear actuator on JawL (+X closes inward) and slave prismatic joint on JawR
    let jaw_master = b.add(
        "motor_lin",
        "JawMaster",
        500.0,
        140.0,
        &[
            ("mode", ch("Force")),
            ("guide", ch("Prismatic")),
            ("pos", v3(-X_JAW0, 0.0, Z_JAW)),
            ("axis", v3(1.0, 0.0, 0.0)),
            ("fn", f(FnSpec::Step { t0: 0.05, y0: 0.0, t1: 0.55, y1: F_CMD })),
        ],
    );
    b.con(jaw_master, "slider", jaw_l, "frame");
    b.con(jaw_master, "guide", palm, "frame");

    let jaw_slave = b.add(
        "prismatic",
        "JawSlave",
        500.0,
        290.0,
        &[("pos", v3(X_JAW0, 0.0, Z_JAW)), ("axis", v3(1.0, 0.0, 0.0))],
    );
    b.con(jaw_slave, "A", jaw_r, "frame");
    b.con(jaw_slave, "B", palm, "frame");

    // Bilateral mimic joint enforcing q_slave = -q_master with exact virtual-work reaction on JawMaster
    let _mimic = b.add(
        "mimic_joint",
        "GripperMimic",
        500.0,
        420.0,
        &[
            ("master", txt("JawMaster")),
            ("slave", txt("JawSlave")),
            ("ratio", n(-1.0)),
            ("offset", n(0.0)),
            ("kp", n(KP_MIMIC)),
            ("kd", n(KD_MIMIC)),
            ("max_effort", n(0.0)),
            ("bilateral", yes()),
        ],
    );

    // Contact wrench sensors measuring pinch normal force and vertical lift shear on each jaw
    let sens_l = b.add(
        "sensor_contact",
        "JawL_Contact",
        840.0,
        140.0,
        &[("counterpart", txt("Payload")), ("rate", n(0.0))],
    );
    b.con(sens_l, "body", jaw_l, "frame");

    let sens_r = b.add(
        "sensor_contact",
        "JawR_Contact",
        840.0,
        290.0,
        &[("counterpart", txt("Payload")), ("rate", n(0.0))],
    );
    b.con(sens_r, "body", jaw_r, "frame");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.contact_method = ContactMethod::Nsc;
    s.integrator = Integrator::EulerImplicitLinearized;
    s.solver = Some(LinearSolver::Apgd);
    s.solver_qr = false;
    s.max_iters = 200;
    s.gravity = [0.0, 0.0, -G];
    s.t_end = 1.6;
    s.dt = 5e-4;
    s.out_dt = 5e-3;
    b.p
}
