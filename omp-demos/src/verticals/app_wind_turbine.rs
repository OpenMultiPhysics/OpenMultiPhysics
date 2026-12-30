//! Small wind turbine drivetrain: aerodynamic wind rotor (`wind_rotor`) → compliant low-speed
//! shaft → 1:6 gear → brake disc → induction generator on a 400 V / 50 Hz grid.
use crate::prelude::*;

// Sizing (2 kW class, 4.4 m diameter / R = 2.20 m rotor):
//  * rotor: three 2.20 m blades + hub → J_rotor = 25 kg·m²; rated rotor speed 27.1 rad/s (258 rpm,
//    tip speed ratio λ = 7.9 at 7.50 m/s -> Cp = 0.479, T_aero = 70 N·m; gust to 8.282 m/s ->
//    λ = 7.19, Cp = 0.460, T_aero = 90.0 N·m, P_aero = 2.44 kW);
//  * 1:6 gear (ω_HSS = 6·ω_rotor) to a 4-pole 2.2 kW induction generator (synchronous 157.1 rad/s);
//    generator rotor + brake disc 0.05 kg·m² on the high-speed shaft, gear input 0.1 kg·m²;
//  * low-speed shaft k = 1e5 N·m/rad: drivetrain mode f = √(k·(J1 + J2')/(J1·J2'))/2π with
//    J2' = 0.1 + 6²·0.05 = 1.9 kg·m² → 37.9 Hz, lightly damped by the generator's slip torque
//    (dT/dω ≈ 14 N·m / (0.04·157 rad/s) ≈ 2.2 N·m·s at the generator, 80 N·m·s at the rotor: ζ ≈ 0.09).
pub fn build() -> Project {
    let mut b = B::new(
        "Wind turbine drivetrain with a grid-connected induction generator",
        "How does the drivetrain of a small wind turbine respond when the wind suddenly picks up? The plots show rotor and generator speed, shaft and generator torque and the power fed to the grid. A 4.4 m (R = 2.20 m), 2 kW-class lumped aerodynamic wind rotor (`wind_rotor`, Heier/Slootweg Cp(λ,β), J = 25 kg·m²) drives a 2.2 kW four-pole induction generator on a stiff 400 V / 50 Hz grid through a compliant low-speed shaft (1e5 N·m/rad) and a 1:6 gear. Wind speed ramps to 7.50 m/s (λ = 7.88, Cp = 0.479, T_aero = 70 N·m), then steps to 8.282 m/s within 1 ms at 2 s (a test step that rings the drivetrain; a real gust builds over seconds) (λ = 7.19, Cp = 0.460, T_aero = 90.0 N·m). Results: the generator runs 3.4 % above synchronous speed (162.4 rad/s) at −15.0 N·m electromagnetic torque and feeds 2.11 kW into the grid (electrical power negative = generating) from 2.44 kW of rotor power (η ≈ 86 %, copper losses); the step rings the drivetrain at 38.6 Hz, against 37.9 Hz from the two-inertia formula √(k·(J1 + J2')/(J1·J2'))/2π (the generator's slip torque adds a little stiffness). The Cp curve gives 0.48 at its best, the optimistic end for a rotor of this size (0.35 to 0.45 is common).",
    );
    // electrical row: grid (star, 230 V phase RMS) and generator
    let vpk = 400.0 * (2.0f64).sqrt() / (3.0f64).sqrt();
    let gnd = b.add("el_ground", "N", 60.0, 300.0, &[]);
    let mut grid = vec![];
    for (k, (ph, deg)) in [("a", 0.0), ("b", -120.0), ("c", 120.0)].iter().enumerate() {
        grid.push(b.add("el_vsource", &format!("Grid{}", ph.to_uppercase()), 60.0, 60.0 + 80.0 * k as f32, &[("wave", ch("Sine")), ("amp", n(vpk)), ("freq", n(50.0)), ("phase", n(*deg))]));
    }
    let genr = b.add("el_induction", "Generator", 210.0, 140.0, &[]);
    for (k, ph) in ["a", "b", "c"].iter().enumerate() {
        b.con(grid[k], "p", genr, ph);
        b.con(grid[k], "n", gnd, "p");
    }
    // shaft row: wind rotor → rotor inertia → low-speed shaft → gear → high-speed shaft (generator rotor + brake disc)
    let ws = 157.08 / 6.0;
    let wind_v = FnSpec::Table {
        pts: vec![[0.0, 0.0], [0.2, 0.0], [0.7, 7.4987], [2.0, 7.4987], [2.001, 8.2823], [3.5, 8.2823]],
    };
    let rotor = b.add("shaft", "Rotor", 360.0, 60.0, &[("inertia", n(25.0)), ("speed0", n(ws))]);
    let wind = b.add(
        "wind_rotor",
        "WindRotor",
        360.0,
        180.0,
        &[
            ("radius", n(2.20)),
            ("rho", n(1.225)),
            ("wind_speed", f(wind_v)),
            ("axis", v3(1.0, 0.0, 0.0)),
            ("pitch", n(0.0)),
            ("v_cut_in", n(0.0)),
        ],
    );
    let lss = b.add("torsion_spring", "LowSpeedShaft", 510.0, 60.0, &[("k", n(1e5)), ("c", n(1.0))]);
    let gin = b.add("shaft", "GearInput", 660.0, 60.0, &[("inertia", n(0.1)), ("speed0", n(ws))]);
    let gear = b.add(
        "gear",
        "Gearbox",
        810.0,
        60.0,
        &[
            ("sizing", ch("Module & teeth")),
            ("tooth_form", ch("Helical")),
            ("internal", yes()),
            ("teeth_in", i(120)),
            ("teeth_out", i(20)),
            ("module_mm", n(2.5)),
            ("pressure_angle_deg", n(20.0)),
            ("helix_angle_deg", n(15.0)),
            ("face_width_mm", n(30.0)),
            ("profile_shift_a", n(0.0)),
            ("profile_shift_b", n(0.0)),
            ("backlash_mm", n(0.10)),
            ("tip_relief_um", n(15.0)),
            ("tip_relief_b_um", n(15.0)),
            ("profile_crowning_um", n(4.0)),
            ("lead_crowning_um", n(10.0)),
            ("edge_chamfer_mm", n(0.3)),
        ],
    );
    let hss = b.add("shaft", "HighSpeedShaft", 960.0, 60.0, &[("inertia", n(0.05)), ("speed0", n(157.08))]);
    b.add("energy_probe", "Energy", 960.0, 180.0, &[]);
    b.con(wind, "shaft", rotor, "shaft");
    b.con(lss, "A", rotor, "shaft");
    b.con(lss, "B", gin, "shaft");
    b.con(gear, "in", gin, "shaft");
    b.con(gear, "out", hss, "shaft");
    b.con(genr, "shaft", hss, "shaft");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 3.5;
    s.dt = 2e-4;
    s.out_dt = 1e-3;
    b.p
}
