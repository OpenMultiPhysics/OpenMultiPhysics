//! Expected values of the mechanism examples (topic "Mechanisms").
use super::*;

pub const ENTRIES: &[Expected] = &[
    // --- rotary angle motor to 1.57 rad, force-driven 2 kg slider on a 200 N/m spring (c = 5 N s/m, zeta = c / (2 sqrt(k m)) = 0.125, 50 N step), position motor 0.2 sin(pi t).
    ex("motors", 0, "Arm", "orientation yaw (Z)", Stat::Final, 89.9544, Tol::Abs(0.01), "angle motor target 1.57 rad = 89.954 deg"),
    // First overshoot of a step response, (F / k) (1 + exp(-pi zeta / sqrt(1 - zeta^2))) = 0.25 * 1.6731 = 0.41828 m.
    ex("motors", 0, "Slider", "position x", Stat::Max, 0.41828, Tol::Rel(5e-3), "damped step response overshoot"),
    ex("motors", 0, "Shuttle", "position x", Stat::Max, 0.2, Tol::Abs(1e-3), "position motor amplitude 0.2 m"),
    ex("motors", 0, "Shuttle", "position x", Stat::Min, -0.2, Tol::Abs(1e-3), "position motor amplitude 0.2 m"),
    ex("motors", 0, "Shuttle", "speed |v|", Stat::Max, 0.628319, Tol::Rel(2e-3), "peak speed 0.2 pi m/s of 0.2 sin(pi t)"),
    // --- guided bar and block (a = F / m = 5 m/s^2, bar centre on a circle of radius 0.2 m at 2 pi rad/s, free fall z = 1 - g t^2 / 2). Implicit Euler at 1 ms
    // lags the exact fall by 0.13 % at 1 s and the block by 0.1 %, hence 0.5 %.
    ex("motor_guides_cases", 0, "Block", "position x", Stat::Final, 2.5, Tol::Rel(5e-3), "x = F t^2 / (2 m) at 1 s"),
    ex("motor_guides_cases", 0, "Block", "position x", Stat::At(0.5), 0.625, Tol::Rel(5e-3), "x = F t^2 / (2 m) at 0.5 s"),
    ex("motor_guides_cases", 0, "Bar", "position z", Stat::Final, 1.0, Tol::Abs(1e-3), "revolute guide holds the bar at z = 1 m"),
    ex("motor_guides_cases", 0, "Bar", "position x", Stat::Max, 0.2, Tol::Abs(2e-3), "bar centre circles the axis at radius 0.2 m"),
    ex("motor_guides_cases", 1, "Bar", "position z", Stat::Final, -3.905, Tol::Rel(5e-3), "axial slide: free fall z = 1 - g t^2 / 2 at 1 s"),
    ex("motor_guides_cases", 1, "Bar", "position z", Stat::At(0.5), -0.226, Tol::Abs(5e-3), "axial slide: free fall z = 1 - g t^2 / 2 at 0.5 s"),
    ex("motor_guides_cases", 1, "Bar", "position x", Stat::Max, 0.2, Tol::Abs(2e-3), "the bar still circles the axis"),
    ex("motor_guides_cases", 2, "Bar", "position z", Stat::Final, -3.905, Tol::Rel(5e-3), "free guide: the bar falls freely"),
    ex("motor_guides_cases", 2, "Bar", "position x", Stat::Final, 0.2, Tol::Abs(1e-3), "free guide: centre of mass keeps x = 0.2 m"),
    ex("motor_guides_cases", 2, "Bar", "position y", Stat::Final, 0.0, Tol::Abs(1e-3), "free guide: centre of mass keeps y = 0"),
    ex("motor_guides_cases", 2, "Block", "position z", Stat::Final, -3.905, Tol::Rel(5e-3), "free linear guide: the block falls freely"),
    // --- imposed motion: x from a table (0.5 m after 1 s), z = 0.1 sin(2 pi t), yaw ramp of 1 rad/s (3 rad = 171.887 deg at 3 s).
    ex("imposed_motion", 0, "Follower", "position x", Stat::Max, 0.5, Tol::Abs(1e-4), "table value 0.5 m from 1 s to 2 s"),
    ex("imposed_motion", 0, "Follower", "position x", Stat::At(0.25), 0.125, Tol::Abs(1e-4), "table value 0.125 m at 0.25 s"),
    ex("imposed_motion", 0, "Follower", "position x", Stat::Final, 0.0, Tol::Abs(1e-4), "table returns to 0 at 3 s"),
    ex("imposed_motion", 0, "Follower", "position z", Stat::At(0.25), 0.1, Tol::Abs(1e-4), "z = 0.1 sin(2 pi t) at 0.25 s"),
    ex("imposed_motion", 0, "Follower", "orientation yaw (Z)", Stat::Final, 171.887, Tol::Abs(0.01), "yaw ramp 1 rad/s over 3 s"),
    // --- torque-free T-handle (I = 5.337e-4, 1.513e-4, 6.697e-4 kg m^2), omega_0 = (25, 0.25, 0): T = sum I w^2 / 2 = 0.166786 J conserved; the stem flips every
    // 0.6647 s (Euler's equations plus attitude integrated independently with RK4: tip x crosses zero at 0.33219, 0.99719, ... 2.99116 s, full period 1.32948 s).
    ex("dzhanibekov_effect", 0, "Energy", "total mechanical energy", Stat::Max, 0.166786, Tol::Rel(1e-4), "kinetic energy T = sum I w^2 / 2 conserved"),
    ex("dzhanibekov_effect", 0, "Energy", "total mechanical energy", Stat::Min, 0.166786, Tol::Rel(1e-4), "kinetic energy conserved over the flips"),
    ex("dzhanibekov_effect", 0, "StemTip", "position x", Stat::CrossDown(0.0), 0.33219, Tol::Abs(2e-3), "first flip of the stem (Euler's equations integrated with RK4)"),
    ex("dzhanibekov_effect", 0, "StemTip", "position x", Stat::Period(0.0), 1.32948, Tol::Rel(3e-3), "full flip period 2 T_flip of the intermediate-axis rotation"),
    // --- block and tackle with a 10 kg load, haul 0.6 m: lift s / 2 = 0.3 m (z from -1.2 to -0.9 m), haul force and tension M g / 2 = 49.05 N, wrap 3 pi / 2.
    ex("tendon_block_and_tackle", 0, "LoadBlock", "position z", Stat::Final, -0.9, Tol::Abs(1e-3), "2:1 displacement ratio, lift s / 2"),
    ex("tendon_block_and_tackle", 0, "HaulDrive", "force", Stat::Final, 49.05, Tol::Rel(2e-3), "F_pull = M g / 2 at rest"),
    ex("tendon_block_and_tackle", 0, "TackleTendon", "tension_end", Stat::Final, 49.05, Tol::Rel(2e-3), "frictionless tendon: tension = M g / 2"),
    ex("tendon_block_and_tackle", 0, "TackleTendon", "wrap_angle", Stat::Final, 4.71239, Tol::Rel(1e-4), "180 deg under the pulley plus 90 deg over the sheave = 3 pi / 2"),
    ex("tendon_block_and_tackle", 0, "HaulDrive", "position", Stat::Final, 0.6, Tol::Abs(1e-3), "pull of s = 0.6 m"),
    // --- gear train 20 : 40 and toothed belt 40 : 30 driven at 6 rad/s: |w_B| = 3 rad/s, |w_C| = 4 rad/s.
    ex("gears", 0, "GearB", "angular speed |ω|", Stat::Final, 3.0, Tol::Rel(1e-3), "w_B = w_A 20 / 40"),
    ex("gears", 0, "WheelC", "angular speed |ω|", Stat::Final, 4.0, Tol::Rel(1e-3), "w_C = w_B 40 / 30"),
    // --- slider crank, r = 0.2 m, l = 0.5 m, 1 rev/s: x = r cos(th) + sqrt(l^2 - r^2 sin^2 th) from 0.7 m to 0.3 m; peak speed max |dx/dth| 2 pi = 1.35534 m/s (numerical derivative).
    ex("slider_crank", 0, "Piston", "position x", Stat::Max, 0.7, Tol::Abs(1e-3), "x = l + r at the crank at 0"),
    ex("slider_crank", 0, "Piston", "position x", Stat::Min, 0.3, Tol::Abs(1e-3), "x = l - r at the crank at pi"),
    ex("slider_crank", 0, "Piston", "speed |v|", Stat::Max, 1.35534, Tol::Rel(5e-3), "peak piston speed of the crank-slider kinematics"),
];
