use crate::prelude::*;

/// Hydraulic cylinder driven by a flow source and protected by a relief valve: extension, end stop and relief.
pub fn build() -> Project {
    let mut b = B::new(
        "Hydraulic cylinder with relief valve - extension against a load, end stop and relief",
        "Double-acting cylinder (50 mm bore, 28 mm rod, 200 mm stroke, 5 kg piston, 500 N s/m viscous and 50 N Coulomb friction) lifting a constant 10 kN load (the cylinder attribute 'External force': a prescribed force, so the load has no mass or dynamics of its own and the bench isolates the hydraulics), fed by an ideal 10 L/min displacement pump on the cap side; the rod side returns to the tank; a direct-acting relief valve (cracking 80 bar, full flow at 100 bar, 10 mm seat, 3 mm lift, damping ratio 5 as the damping orifice of a real valve) protects the line. Analytic checks: (1) extension speed v = Q/A_A = 10 L/min / 19.63 cm2 = 0.0849 m/s (Cylinder | speed) and the 200 mm stroke takes 2.36 s (Cylinder | position); (2) pressure while moving: p_A A_A = F_load + F_visc + F_coulomb + p_B A_B (gauge), 10 000 + 42 + 50 N plus the rod-side back pressure (A_B = 13.48 cm2 at 1 bar), so p_A = 52.4 bar (Cylinder | pressure A, hydraulic force 10 092 N); the relief valve stays closed; (3) at the end stop the whole pump flow goes over the relief valve: it lifts until the poppet force balance holds, p = p_crack + (p_full - p_crack) x / x_max with the orifice law Q = Cd pi d x sqrt(2 dp / rho) for Q = 10 L/min: lift about 0.06 mm and p_A = 81.4 bar (Relief | lift, Relief | flow = 10 L/min, Cylinder | pressure A); (4) flow balance: pump flow = cylinder volume rate + relief flow at all times (liquid network | largest mass residual below 1e-8 kg/s). The pump and tank carry the same liquid, hydraulic oil ISO VG 46.",
    );
    let pump = b.add("hyd_ambient", "Pump", 0.0, 0.0, &[("mode", ch("Flow source")), ("q", f(FnSpec::Const { v: 10.0 })), ("T", f(FnSpec::Const { v: 300.0 })), ("fluid", ch("Hydraulic oil ISO VG 46"))]);
    let ja = b.add("hyd_junction", "LineA", 220.0, 0.0, &[]);
    let cyl = b.add(
        "hyd_cylinder",
        "Cylinder",
        480.0,
        0.0,
        &[("bore", n(50.0)), ("rod_d", n(28.0)), ("stroke", n(200.0)), ("m_piston", n(5.0)), ("c_visc", n(500.0)), ("f_coul", n(50.0)), ("f_ext", n(10000.0)), ("v_dead", n(20.0))],
    );
    let jb = b.add("hyd_junction", "LineB", 740.0, 0.0, &[]);
    let relief = b.add("hyd_relief_valve", "Relief", 220.0, -200.0, &[("p_crack", n(80.0)), ("p_full", n(100.0)), ("d_seat", n(10.0)), ("x_max", n(3.0)), ("zeta", n(5.0))]);
    let tank = b.add("hyd_tank", "Tank", 740.0, -200.0, &[("T0", n(300.0)), ("fluid", ch("Hydraulic oil ISO VG 46"))]);
    b.con(pump, "node", ja, "node");
    b.con(ja, "node", cyl, "a");
    b.con(cyl, "b", jb, "node");
    b.con(ja, "node", relief, "in");
    b.con(relief, "out", tank, "node");
    b.con(jb, "node", tank, "node");
    b.add("ctl_sensor", "CapPressureBar", 320.0, 140.0, &[("meas", txt("Cylinder | pressure A")), ("scale", n(1e-5))]);
    b.add("ctl_sensor", "RodPressureBar", 460.0, 140.0, &[("meas", txt("Cylinder | pressure B")), ("scale", n(1e-5))]);
    b.add("ctl_sensor", "StrokeMm", 600.0, 140.0, &[("meas", txt("Cylinder | position"))]);
    b.add("ctl_sensor", "SpeedMs", 740.0, 140.0, &[("meas", txt("Cylinder | speed"))]);
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 5.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.gravity = [0.0; 3];
    b.p
}
