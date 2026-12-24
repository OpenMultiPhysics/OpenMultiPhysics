use crate::prelude::*;

/// Vibratory feeder tray (linear conveyor): a flat tray shaken along a line inclined at β = 30° to the tray surface,
/// x(t) = A·cos β·sin(2πft), z(t) = A·sin β·sin(2πft), with f = 50 Hz and A = 0.7 mm (7 g peak acceleration).
/// Throw number Γ = A·ω²·sin β / g = 0.7e-3·(2π·50)²·0.5 / 9.81 = 3.5 > 1: the parts leave the tray on every cycle (or every
/// second cycle) and land further along +X, so they hop forward at about 0.1 to 0.2 m/s: a rigid-body hop model with
/// restitution 0.2 and μ = 0.5 gives 0.17 m/s, the contact simulation 0.14 m/s (the sliding impact is not instantaneous).
pub fn build() -> Project {
    let (freq, amp, beta) = (50.0_f64, 0.7e-3, 30.0_f64.to_radians());
    let mut b = B::new(
        "Vibratory feeder",
        "Small parts (60 x 40 x 30 mm, 72 g) dropped on a vibrating tray are conveyed along +X: the tray is a real body that a Prescribed Motion shakes at 50 Hz with 0.7 mm amplitude along a line inclined 30° to its surface (tilted forward and up, as the leaf springs of an electromagnetic feeder do), so the parts visibly hop. Throw number Γ = A·ω²·sin β / g = 3.5 (> 1: the parts leave the tray, peak tray acceleration 69 m/s², 7 g); the hops are 1.0 to 1.5 mm high and last about 30 ms. Expected conveying speed: a rigid-body hop model (restitution 0.2, μ = 0.5) gives about 0.17 m/s, and the run gives 0.14 m/s (8 m/min) once the parts have settled into a steady hop pattern (a hop on every cycle, alternately higher and lower), the same for all three parts; the speed depends on the amplitude, the throw number, the friction and the restitution, and cannot exceed the tray's horizontal speed amplitude A·ω·cos β = 0.19 m/s. Non-smooth contact (NSC) with a 0.1 ms step resolves the 20 ms period. The 'Vibratory feeder (virtual vibration, ChFeeder)' example conveys the parts with the tray standing still. The Base below the tray (leaf springs, electromagnet) is drawn only and does not move with it.",
    );
    let plate = b.add(
        "body",
        "Plate",
        200.0,
        320.0,
        &[("density", n(2700.0)), ("pos", v3(0.0, 0.0, -0.025)), ("collide", Value::Bool(true)), ("friction", n(0.5)), ("restitution", n(0.2))],
    );
    b.set_geom(plate, box_asset("Plate", [0.0; 3], [1.2, 0.4, 0.05], [0.0; 3]));
    // the tray follows x(t), z(t): the prescribed motion keeps it to the line however the parts load it
    let drive = b.add(
        "prescribed_motion",
        "Drive",
        60.0,
        320.0,
        &[
            ("x", f(FnSpec::Sine { amp: amp * beta.cos(), freq, phase: 0.0, offset: 0.0 })),
            ("y", f(FnSpec::Const { v: 0.0 })),
            ("z", f(FnSpec::Sine { amp: amp * beta.sin(), freq, phase: 0.0, offset: 0.0 })),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("angle", f(FnSpec::Const { v: 0.0 })),
        ],
    );
    b.con(drive, "to", plate, "frame");
    // drawn only: the drive below the tray, with leaf springs inclined at 30 degrees and the electromagnet
    let base = b.add("body", "Base", 200.0, 460.0, &[("fixed", yes())]);
    import_step(&mut b, base, "feeder_base");
    let part_geom = b.add_geom(box_asset("Part", [0.0; 3], [0.06, 0.04, 0.03], [0.0; 3]));
    for (k, x) in [-0.45f64, -0.3, -0.15].iter().enumerate() {
        let part = b.add(
            "body",
            &format!("Part {}", k + 1),
            120.0 + 120.0 * k as f32,
            120.0,
            &[("density", n(1000.0)), ("pos", v3(*x, 0.0, 0.05)), ("collide", Value::Bool(true)), ("friction", n(0.5)), ("restitution", n(0.2))],
        );
        b.bind_geom(part, part_geom);
    }
    let s = &mut b.p.study;
    s.t_end = 4.0;
    // 200 steps per vibration period
    s.dt = 1e-4;
    s.out_dt = 1e-3;
    s.contact_method = omp_core::model::ContactMethod::Nsc;
    // small parts: small collision envelope and margin
    s.collision_envelope = 0.002;
    s.collision_margin = 0.002;
    s.solver = Some(omp_core::model::LinearSolver::BarzilaiBorwein);
    s.solver_qr = false;
    b.p
}
