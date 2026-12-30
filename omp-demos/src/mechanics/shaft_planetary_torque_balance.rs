use crate::prelude::*;

/// Planetary gear set driven at the sun and the ring, loaded at the carrier. Willis relation with the carrier held,
/// t0 = ω_sun/ω_ring = −2.5: ω_sun = t0·ω_ring + (1 − t0)·ω_carrier. Torque balance: T_ring = −t0·T_sun,
/// T_carrier = −(1 − t0)·T_sun, hence T_sun + T_ring + T_carrier = 0 and T_sun·ω_sun + T_ring·ω_ring + T_carrier·ω_carrier = 0.
pub fn build() -> Project {
    let t0 = -2.5;
    let (ws, wr) = (100.0, 20.0);
    let wc = (ws - t0 * wr) / (1.0 - t0);
    let mut b = B::new(
        "Planetary gear set - torque balance of sun, ring and carrier",
        &format!(
            "A planetary set with t0 = ω_sun/ω_ring (carrier held) = {t0}. The sun is driven at {ws} rad/s and the ring at {wr} rad/s by two speed sources, so the carrier turns at ω_c = (ω_s − t0·ω_r)/(1 − t0) = {wc:.3} rad/s; a −5 N·m torque source on the carrier takes the power out. \
Check (steady state, so the shaft inertias do not matter): the gear torque on the carrier is 5 N·m, on the ring −3.5714 N·m and on the sun −1.4286 N·m. The ratios are T_ring/T_sun = −t0 = 2.5 and T_carrier/T_sun = −(1 − t0) = −3.5, the torques sum to zero (no torque is held by the housing), and the gear does no net work: ΣT·ω = 214.29 − 71.43 − 142.86 = 0 W. The sun source delivers 142.86 W, the ring source 71.43 W and the load takes 214.29 W."
        ),
    );
    let sun = b.add("shaft", "Sun", 200.0, 20.0, &[("inertia", n(0.01)), ("speed0", n(ws))]);
    let ring = b.add("shaft", "Ring", 200.0, 220.0, &[("inertia", n(0.05)), ("speed0", n(wr))]);
    let car = b.add("shaft", "Carrier", 600.0, 120.0, &[("inertia", n(0.02)), ("speed0", n(wc))]);
    let gear = b.add(
        "planetary",
        "Gear",
        400.0,
        120.0,
        &[
            ("sizing", ch("Module & teeth")),
            ("tooth_form", ch("Spur")),
            ("teeth_sun", i(24)),
            ("teeth_ring", i(60)),
            ("n_planets", i(3)),
            ("module_mm", n(2.5)),
            ("pressure_angle_deg", n(20.0)),
            ("face_width_mm", n(22.0)),
            ("profile_shift_a", n(0.0)),
            ("profile_shift_b", n(0.0)),
            ("profile_shift_ring", n(0.0)),
            ("backlash_mm", n(0.08)),
            ("tip_relief_um", n(12.0)),
            ("tip_relief_b_um", n(12.0)),
            ("lead_crowning_um", n(8.0)),
            ("edge_chamfer_mm", n(0.3)),
        ],
    );
    let sd = b.add("motor_speed", "SunDrive", 40.0, 20.0, &[("speed", fc(ws))]);
    let rd = b.add("motor_speed", "RingDrive", 40.0, 220.0, &[("speed", fc(wr))]);
    let load = b.add("torque_source", "Load", 780.0, 120.0, &[("torque", fc(-5.0))]);
    b.con(gear, "sun", sun, "shaft");
    b.con(gear, "ring", ring, "shaft");
    b.con(gear, "carrier", car, "shaft");
    b.con(sd, "out", sun, "shaft");
    b.con(rd, "out", ring, "shaft");
    b.con(load, "out", car, "shaft");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.5;
    s.dt = 1e-3;
    s.out_dt = 0.05;
    b.p
}
