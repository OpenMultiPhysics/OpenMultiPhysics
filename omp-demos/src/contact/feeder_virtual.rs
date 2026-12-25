use crate::prelude::*;

pub fn build() -> Project {
    let mut b = B::new(
        "Vibratory feeder (virtual vibration, ChFeeder)",
        "After demo_MBS_feeder: small parts dropped on a fixed plate are carried along X by a vibratory feeder (ChFeeder). The plate does not move and the parts do not hop: the feeder modifies the non-smooth (NSC) contacts as if the surface vibrated at high frequency along an inclined line (0.2 m/s along X, 0.1 m/s normal), so the parts drift at the commanded 0.2 m/s along X without any visible vibration. This avoids resolving a 50 Hz oscillation; the 'Vibratory feeder' example moves a real tray instead and shows the parts hopping. Check: once resting on the plate (centre 0.015 m above it) each part moves at exactly the commanded 0.2 m/s along X while the plate stays at rest (run: 0.200 m/s for all three parts from 0.5 s on, plate position 0).",
    );
    let plate = b.add("body", "Plate", 200.0, 320.0, &[("density", n(2700.0)), ("pos", v3(0.0, 0.0, -0.025)), ("collide", Value::Bool(true)), ("friction", n(0.5))]);
    b.set_geom(plate, box_asset("Plate", [0.0; 3], [1.2, 0.4, 0.05], [0.0; 3]));
    b.fix(plate, "frame", 60.0, 320.0);
    let fd = b.add("feeder", "Feeder", 380.0, 320.0, &[("v", v3(0.2, 0.0, 0.1))]);
    b.con(fd, "body", plate, "frame");
    // drawn only: the drive below the plate
    let base = b.add("body", "Base", 200.0, 460.0, &[("fixed", yes())]);
    import_step(&mut b, base, "feeder_base");
    let part_geom = b.add_geom(box_asset("Part", [0.0; 3], [0.06, 0.04, 0.03], [0.0; 3]));
    for (k, x) in [-0.45f64, -0.3, -0.15].iter().enumerate() {
        let part = b.add(
            "body",
            &format!("Part {}", k + 1),
            120.0 + 120.0 * k as f32,
            120.0,
            &[("density", n(1000.0)), ("pos", v3(*x, 0.0, 0.05)), ("collide", Value::Bool(true)), ("friction", n(0.5))],
        );
        b.bind_geom(part, part_geom);
    }
    let s = &mut b.p.study;
    s.t_end = 3.0;
    s.dt = 2e-3;
    s.out_dt = 0.02;
    s.contact_method = omp_core::model::ContactMethod::Nsc;
    // small parts: small collision envelope and margin, as in demo_MBS_feeder
    s.collision_envelope = 0.002;
    s.collision_margin = 0.002;
    s.solver = Some(omp_core::model::LinearSolver::BarzilaiBorwein);
    s.solver_qr = false;
    b.p
}
