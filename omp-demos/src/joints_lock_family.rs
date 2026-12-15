#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

/// Six single-body mechanisms that each use one reduced-DOF lock joint (and a relative probe), integrated with Newmark.
pub fn build() -> Project {
    let mut b = B::new(
        "Lock-formulation joints: point-line, point-plane, Oldham, parallel, distance and revolute-prismatic",
        "Six independent one-body mechanisms, each held by one lock-formulation joint that removes only some of the six relative degrees of freedom (a joint with an unwired interface B is attached to the ground). Newmark integration, dt = 1 ms, gravity -z; the run lasts 2 s and the checks below quote the values at t = 1 s (read them from the time series). The joint axis is the z axis of the joint frame; for the axis (sin 30 deg, 0, cos 30 deg) the free x direction of the frame is (cos 30 deg, 0, -sin 30 deg), a 30 degree incline.\n\
         1. Bead on a 'Point on Line' joint along the 30 degree incline: accelerates at a = g sin 30 deg = 4.905 m/s2, so after 1 s it has moved s = a t^2 / 2 = 2.4525 m, i.e. x = s cos 30 deg = 2.124 m and z = -s sin 30 deg = -1.226 m (run: 2.1218 m, -1.2250 m); it keeps y = 2 m and does not rotate.\n\
         2. Puck on a 'Point on Plane' joint (plane normal = the same axis): the plane only keeps the puck's z in the joint frame, so it slides down the plane like the bead and also keeps its initial 0.3 m/s along y (y = 4.300 m at 1 s).\n\
         3. Slider on an 'Oldham coupling' (z and all rotations locked, x and y free) under a 1 N m twist about z: moves on at its initial (0.4, 0.2) m/s (x = 0.400 m, y = 6.200 m at 1 s), z stays 0, the yaw stays 0 and the joint carries the weight (|Fz| = 9.81 N) and the twist (Tz = 1.000 N m).\n\
         4. Panel on a 'Parallel axes' joint (the two axes stay parallel, translation free) under a 1 N m moment about x: falls freely, z = -g t^2 / 2 = -4.905 m at 1 s (run: -4.900 m), does not tilt, the joint carries Tx = 1.000 N m and no force.\n\
         5. Carriage on a 'Distance Along Axis' joint with distance 0 (the z of the two frames stay equal): keeps z = 0.5 m while it coasts at 0.5 m/s in x (x = 0.5 m at 1 s) and the joint carries Fz = m g = 9.81 N.\n\
         6. Rod (1 kg, 1 m, centre of mass 0.5 m from the end at the origin) on a 'Revolute-Prismatic' joint (rotation about y and translation along x free, so its end slides on a frictionless rail): there is no horizontal force, so the centre of mass falls straight down 0.5 m while the rod swings to the vertical, all its energy is rotation about the centre of mass, omega_max = sqrt(2 g (0.5) / (I/m)) = sqrt(12 g) = 10.849 rad/s (run: 10.848 rad/s). A relative probe between the far end of the rod and the point (1, 0, 0) measures the distance d(theta)^2 = 1.25 - 0.5 cos(theta) - 0.75 cos(theta)^2, whose maximum, at cos(theta) = -1/3, is 2/sqrt(3) = 1.1547 m (run: 1.1546 m).\n\
         Note: the distance joint holds with the body as frame A and the ground as frame B; with the roles exchanged a non-zero distance starts with a violation.",
    );
    let body = |b: &mut B, name: &str, y: f32, m: f64, i: (f64, f64, f64), pos: (f64, f64, f64), vel: Option<(f64, f64, f64)>| -> u32 {
        let mut p = vec![
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(m)),
            ("inertia", v3(i.0, i.1, i.2)),
            ("pos", v3(pos.0, pos.1, pos.2)),
        ];
        if let Some(v) = vel {
            p.push(("vel", v3(v.0, v.1, v.2)));
        }
        b.add("body", name, 300.0, y, &p)
    };
    let phi = 30.0f64.to_radians();
    let ax = v3(phi.sin(), 0.0, phi.cos());
    let iso = (0.01, 0.01, 0.01);

    // 1 point on line
    let bead = body(&mut b, "Bead", 80.0, 1.0, iso, (0.0, 2.0, 0.0), None);
    b.set_geom(bead, sphere_asset("Bead", [0.0; 3], 0.08));
    let wire = b.add("point_line", "Wire", 560.0, 80.0, &[("pos", v3(0.0, 2.0, 0.0)), ("axis", ax.clone())]);
    b.con(wire, "A", bead, "frame");

    // 2 point on plane
    let puck = body(&mut b, "Puck", 190.0, 1.0, iso, (0.0, 4.0, 0.0), Some((0.0, 0.3, 0.0)));
    b.set_geom(puck, cyl_asset("Puck", [-0.01, 0.0, 0.0], [0.01, 0.0, 0.0], 0.1));
    let slope = b.add("point_plane", "Slope", 560.0, 190.0, &[("pos", v3(0.0, 4.0, 0.0)), ("axis", ax)]);
    b.con(slope, "A", puck, "frame");

    // 3 Oldham coupling with a twisting moment
    let slide = body(&mut b, "Slide", 300.0, 1.0, iso, (0.0, 6.0, 0.0), Some((0.4, 0.2, 0.0)));
    b.set_geom(slide, box_asset("Slide", [0.0; 3], [0.2, 0.2, 0.05], [0.0; 3]));
    let old = b.add("oldham", "Oldham", 560.0, 300.0, &[("pos", v3(0.0, 6.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0))]);
    b.con(old, "A", slide, "frame");
    let twist = b.add("force", "Twist", 80.0, 300.0, &[("type", ch("Moment")), ("dir", v3(0.0, 0.0, 1.0)), ("point", v3(0.0, 6.0, 0.0))]);
    b.con(twist, "to", slide, "frame");

    // 4 parallel axes with a tipping moment
    let panel = body(&mut b, "Panel", 410.0, 1.0, iso, (0.0, 8.0, 0.0), None);
    b.set_geom(panel, box_asset("Panel", [0.0; 3], [0.3, 0.3, 0.03], [0.0; 3]));
    let level = b.add("parallel", "Level", 560.0, 410.0, &[("pos", v3(0.0, 8.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0))]);
    b.con(level, "A", panel, "frame");
    let tip = b.add("force", "Tip", 80.0, 410.0, &[("type", ch("Moment")), ("dir", v3(1.0, 0.0, 0.0)), ("point", v3(0.0, 8.0, 0.0))]);
    b.con(tip, "to", panel, "frame");

    // 5 distance along the axis (distance 0)
    let carriage = body(&mut b, "Carriage", 520.0, 1.0, iso, (0.0, 10.0, 0.5), Some((0.5, 0.0, 0.0)));
    b.set_geom(carriage, box_asset("Carriage", [0.0; 3], [0.3, 0.2, 0.1], [0.0; 3]));
    let gap = b.add("distance_z", "Gap", 560.0, 520.0, &[("pos", v3(0.0, 10.0, 0.5)), ("axis", v3(0.0, 0.0, 1.0)), ("distance", n(0.0))]);
    b.con(gap, "A", carriage, "frame");

    // 6 revolute-prismatic with a relative probe
    let rod = body(&mut b, "Rod", 630.0, 1.0, (0.0005, 1.0 / 12.0, 1.0 / 12.0), (0.5, 0.0, 0.0), None);
    b.set_geom(rod, box_asset("Rod", [0.0; 3], [1.0, 0.04, 0.04], [0.0; 3]));
    let slot = b.add("rev_prismatic", "Slot", 560.0, 630.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 1.0, 0.0))]);
    b.con(slot, "A", rod, "frame");
    let ground = b.add("ground", "Ground", 800.0, 700.0, &[]);
    let probe = b.add("relative_probe", "Tip distance", 800.0, 630.0, &[("pa", v3(0.5, 0.0, 0.0)), ("pb", v3(1.0, 0.0, 0.0))]);
    b.con(probe, "A", rod, "frame");
    b.con(probe, "B", ground, "frame");

    let s = &mut b.p.study;
    s.t_end = 2.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.integrator = Integrator::Newmark;
    b.p
}
