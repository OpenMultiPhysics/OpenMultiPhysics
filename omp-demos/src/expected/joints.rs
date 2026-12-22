//! Expected values of the joint and spring-oscillator examples (topics "Joints" and "Springs").
use super::*;

#[rustfmt::skip]
pub const ENTRIES: &[Expected] = &[
    // --- revolute joint with ±45 deg (±0.785 rad) angle limits: 0.8 m, 1.28 kg uniform rod released horizontally
    // settles against the lower stop at 0.785 rad: z_cm = -0.4 sin(0.785) = -0.28273 m, F_z = -m g = -12.5568 N,
    // T_y = m g * 0.4 cos(0.785) = 3.5530 N m.
    ex("rev_limits", 0, "LimitedHinge", "relative rotation z (joint frame)", Stat::Final, 0.785, Tol::Rel(1e-3), "revolute lower stop at 0.785 rad (45 deg)"),
    ex("rev_limits", 0, "Pendulum", "position z", Stat::Final, -0.282730, Tol::Rel(2e-3), "CM height -L/2 sin(0.785 rad)"),
    ex("rev_limits", 0, "LimitedHinge", "reaction Fz", Stat::Final, -1.28 * 9.81, Tol::Rel(2e-3), "static hinge vertical reaction -m g"),
    ex("rev_limits", 0, "LimitedHinge", "reaction Ty", Stat::Final, 3.553013, Tol::Rel(2e-3), "static stop torque m g (L/2) cos(0.785 rad)"),
    // --- prismatic joint along a 45 deg incline with ±0.5 m stop: 5 kg block starts at (0, 0, 1.0), accelerates at g sin 45 deg,
    // hits the stop at s = 0.5 m (x = 0.5/sqrt(2) = 0.35355 m, z = 1 - 0.5/sqrt(2) = 0.64645 m); peak speed sqrt(2 g s sin 45) = 2.633 m/s.
    ex("prismatic_limits", 0, "Rail", "relative displacement z (joint frame)", Stat::Final, 0.5, Tol::Rel(1e-4), "prismatic upper travel limit s = 0.5 m"),
    ex("prismatic_limits", 0, "Block", "position x", Stat::Final, 0.5 * std::f64::consts::FRAC_1_SQRT_2, Tol::Rel(1e-4), "x = s cos 45 deg = 0.35355 m"),
    ex("prismatic_limits", 0, "Block", "position z", Stat::Final, 1.0 - 0.5 * std::f64::consts::FRAC_1_SQRT_2, Tol::Rel(1e-4), "z = 1 - s sin 45 deg = 0.64645 m"),
    // --- Cardan universal joint at shaft angle alpha = 30 deg, input speed omega_1 = pi rad/s:
    // Cardan velocity law: omega_2 ranges between pi cos 30 deg = 2.7207 rad/s and pi / cos 30 deg = 3.6276 rad/s (span 0.90690 rad/s).
    ex("ujoint", 0, "OutputShaft", "angular speed |ω|", Stat::Max, 3.627599, Tol::Rel(2e-3), "Cardan law peak output speed omega_1 / cos(30 deg)"),
    ex("ujoint", 0, "OutputShaft", "angular speed |ω|", Stat::PeakToPeak(0.5, 4.0), 0.906900, Tol::Rel(5e-3), "Cardan law output speed swing omega_1 (1/cos 30 - cos 30)"),
    // --- planar joint: puck constrained to z = 0 plane throughout the motion
    ex("planar", 0, "Puck", "position z", Stat::MaxAbs, 0.0, Tol::Abs(1e-9), "planar joint keeps puck in z = 0 plane"),
    // --- undamped 1-DOF Leapfrog symplectic oscillator (m = 1 kg, k = 100 N/m, x0 = 0.1 m, g = 0):
    // omega_0 = 10 rad/s, period T = 2 pi / 10 = 0.628319 s, conserved mechanical energy E_0 = 0.5 k x0^2 = 0.500 J.
    // Start crossing window after t = 0.2 s so an odd number of crossings (2 full cycles) cancels the non-integer-cycle mean bias.
    ex("mbs_leapfrog_oscillator", 0, "Mass", "position x", Stat::Period(0.2), 2.0 * std::f64::consts::PI / 10.0, Tol::Rel(2e-3), "T = 2 pi sqrt(m / k) = 0.62832 s"),
    ex("mbs_leapfrog_oscillator", 0, "Energy", "total mechanical energy", Stat::Final, 0.5, Tol::Rel(5e-4), "symplectic Leapfrog preserves E_0 = 0.5 k x0^2 = 0.5 J"),
    ex("mbs_leapfrog_oscillator", 0, "Energy", "total mechanical energy", Stat::PeakToPeak(0.0, 2.0), 0.0, Tol::Abs(2e-4), "bounded symplectic energy oscillation ~ (omega_0 dt)^2 / 4"),
    // --- damped spring-mass sweep (m = 10 kg, c = 20 N s/m, k = 2000 / 5000 / 15000 N/m in cases 0 / 1 / 2):
    // damped periods T_d = 2 pi / (sqrt(k / m) sqrt(1 - zeta^2)) = 0.4454, 0.2812, 0.1623 s;
    // ratio T_d(case 1) / T_d(case 0) = 0.6313.
    ex("spring_mass_cases", 0, "Mass", "position z", Stat::Period(0.6), 0.4454, Tol::Rel(2e-2), "damped period T_d for k = 2000 N/m"),
    ex("spring_mass_cases", 1, "Mass", "position z", Stat::Period(0.6), 0.2812, Tol::Rel(2e-2), "damped period T_d for k = 5000 N/m"),
    ex("spring_mass_cases", 2, "Mass", "position z", Stat::Period(0.6), 0.1623, Tol::Rel(2e-2), "damped period T_d for k = 15000 N/m"),
    ex("spring_mass_cases", 1, "Mass", "position z", Stat::CaseRatio(0, &Stat::Period(0.6)), 0.2812 / 0.4454, Tol::Rel(2e-2), "stiffness scaling of damped oscillation period across cases"),
    // --- six lock-formulation joints (Newmark, dt = 1 ms, out_dt = 10 ms):
    // 1. Bead on 30 deg point-line: s(1) = g sin 30 / 2 = 2.4525 m -> x = 2.12393 m, z = -1.22625 m.
    // 2. Puck on 30 deg point-plane with v_y0 = 0.3 m/s: y(1) = 4.300 m.
    // 3. Slide on Oldham coupling: x(1) = 0.400 m, z = 0.
    // 4. Panel on parallel-axes joint: free fall z(1) = -g / 2 = -4.905 m.
    // 5. Carriage on distance_z = 0 joint: z = 0.500 m.
    // 6. Rod (1 kg, 1 m, I = 1/12) on revolute-prismatic: omega_max = sqrt(12 g) = 10.84989 rad/s (0.3 % covers 10 ms output sampling),
    //    probe max distance = 2 / sqrt(3) = 1.15470 m.
    ex("joints_lock_family", 0, "Bead", "position x", Stat::At(1.0), 2.123927, Tol::Rel(2e-3), "point-line on 30 deg incline: x(1 s) = (g sin 30 / 2) cos 30"),
    ex("joints_lock_family", 0, "Bead", "position z", Stat::At(1.0), -1.226250, Tol::Rel(2e-3), "point-line on 30 deg incline: z(1 s) = -(g sin 30 / 2) sin 30"),
    ex("joints_lock_family", 0, "Puck", "position y", Stat::At(1.0), 4.300, Tol::Abs(1e-4), "point-plane keeps initial lateral velocity y(1 s) = 4 + 0.3"),
    ex("joints_lock_family", 0, "Slide", "position x", Stat::At(1.0), 0.400, Tol::Abs(1e-4), "Oldham coupling free x coasting: x(1 s) = 0.4 m"),
    ex("joints_lock_family", 0, "Slide", "position z", Stat::MaxAbs, 0.0, Tol::Abs(1e-9), "Oldham coupling locks axial translation z = 0"),
    ex("joints_lock_family", 0, "Panel", "position z", Stat::At(1.0), -4.905, Tol::Rel(2e-3), "parallel-axes joint allows free vertical fall z(1 s) = -g t^2 / 2"),
    ex("joints_lock_family", 0, "Carriage", "position z", Stat::Final, 0.500, Tol::Abs(1e-6), "distance_z = 0 joint holds carriage height at z = 0.5 m"),
    ex("joints_lock_family", 0, "Rod", "angular speed |ω|", Stat::Max, 10.849885, Tol::Rel(3e-3), "revolute-prismatic rod energy balance omega_max = sqrt(12 g)"),
    ex("joints_lock_family", 0, "Tip distance", "distance", Stat::Max, 1.154701, Tol::Rel(2e-3), "maximum probe distance 2 / sqrt(3) at cos(theta) = -1/3"),
    // --- 10 kg block at 2 m/s (E = 20 J, g = 0) into k = 1e5 N/m bushing (cases: Plastic yield 200 N vs elastic Mate):
    // Plastic: x_y = 0.002 m, x_max = 0.002 + (20 - 0.2) / 200 = 0.101 m, permanent set x_max - x_y = 0.099 m.
    // Mate: undamped harmonic oscillation A = v sqrt(m / k) = 0.020 m, period T = 2 pi sqrt(m / k) = 62.832 ms.
    ex("bushing_plastic_mate", 0, "Block", "position x", Stat::Max, 0.101, Tol::Rel(2e-3), "plastic bushing peak travel x_y + (E - 0.5 k x_y^2) / F_y"),
    ex("bushing_plastic_mate", 0, "Block", "position x", Stat::Mean(0.4, 0.6), 0.099, Tol::Rel(3e-3), "plastic bushing permanent set x_max - x_y = 0.099 m"),
    ex("bushing_plastic_mate", 1, "Block", "position x", Stat::Max, 0.020, Tol::Rel(2e-3), "elastic mate bushing positive amplitude v sqrt(m / k)"),
    ex("bushing_plastic_mate", 1, "Block", "position x", Stat::Min, -0.020, Tol::Rel(2e-3), "elastic mate bushing negative amplitude -v sqrt(m / k)"),
    ex("bushing_plastic_mate", 1, "Block", "position x", Stat::Period(0.05), 0.0628319, Tol::Rel(3e-3), "elastic mate bushing harmonic period 2 pi sqrt(m / k)"),
];
