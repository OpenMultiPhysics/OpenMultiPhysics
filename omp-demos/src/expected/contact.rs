//! Expected values of the contact and friction examples (topic "Contact").
use super::*;

pub const ENTRIES: &[Expected] = &[
    // --- block on a carriage driven at 0.5 m/s, mu = 0.5: a = mu g = 4.905 m/s^2, the block grips after v / a = 0.102 s having slipped s = v^2 / (2 a) = 25.48 mm
    ex("contact_motor_carriage", 0, "Carriage", "position x", Stat::Final, 0.5, Tol::Rel(1e-6), "speed-mode motor: x = v t = 0.5 m at t = 1 s"),
    ex("contact_motor_carriage", 0, "Block", "velocity x", Stat::Final, 0.5, Tol::Rel(1e-3), "block has gripped: same speed as the carriage"),
    ex("contact_motor_carriage", 0, "Block", "position x", Stat::Final, 0.5 - 0.5 * 0.5 / (2.0 * 0.5 * 9.81), Tol::Abs(5e-4), "block lags the carriage by s = v^2 / (2 mu g) = 25.5 mm (0.5 mm covers the grip transient of the contact)"),
    // --- cube on a 30 deg slope with PlainCoulomb friction, mu = 0.3: a = g (sin 30 - mu cos 30) = 2.3563 m/s^2 (rate between 1 s and 3 s, after the stick-slip start)
    ex("contact_plain_coulomb_incline", 0, "Block", "velocity x", Stat::Slope(1.0, 3.0), 9.81 * (0.5 - 0.3 * 0.8660254037844386), Tol::Rel(2e-3), "sliding block: a = g (sin a - mu cos a)"),
    // --- virtual vibratory feeder: parts drift at exactly the commanded 0.2 m/s, the plate stays at rest
    ex("feeder_virtual", 0, "Part 1", "velocity x", Stat::Mean(1.0, 3.0), 0.2, Tol::Rel(1e-3), "commanded feeder speed along x"),
    ex("feeder_virtual", 0, "Part 3", "velocity x", Stat::Mean(1.0, 3.0), 0.2, Tol::Rel(1e-3), "commanded feeder speed along x"),
    ex("feeder_virtual", 0, "Plate", "position x", Stat::MaxAbs, 0.0, Tol::Abs(1e-9), "the plate does not move"),
    // --- 250 grains of radius 12 mm and density 2500 kg/m^3 rest on the dome and the floor: weight 250 m g = 44.38 N; a few grains still lean on the dome at 1.5 s (3 %)
    ex("particles_conveyor", 0, "Floor", "contact force z", Stat::Final, -44.379, Tol::Rel(0.03), "weight of 250 grains, N = 250 (4/3) pi r^3 rho g"),
    // --- steel and aluminium layers (10 mm each, E = 200 / 70 GPa, nu = 0.3 / 0.33) bonded by a tied mortar interface, top face dragged by 10 um (plane strain):
    // two layers in series carry the same shear stress, T = L t delta / (H1/G1 + H2/G2) = 9.804e5 N; the finite strip ends lower it by 0.6 to 0.7 % (2 %)
    ex("solid_bonded_strip_dual_multiplier_cases", 0, "Bonded strip", "tangential contact force T", Stat::Metric, 980392.0, Tol::Rel(0.02), "layers in series in simple shear, standard multipliers"),
    ex("solid_bonded_strip_dual_multiplier_cases", 1, "Bonded strip", "tangential contact force T", Stat::Metric, 980392.0, Tol::Rel(0.02), "layers in series in simple shear, dual multipliers"),
    ex("solid_bonded_strip_dual_multiplier_cases", 2, "Bonded strip", "tangential contact force T", Stat::Metric, 980392.0, Tol::Rel(0.02), "layers in series in simple shear, dual multipliers, plane stress"),
    ex("solid_bonded_strip_dual_multiplier_cases", 0, "Bonded strip", "normal contact force N", Stat::Metric, 10000.0, Tol::Rel(1e-6), "0.2 MPa over 1 m x 50 mm"),
    // --- resin pad (k = 5, rho c = 2.5e6) sliding on cast iron (k = 50, rho c = 3.6e6) at 0.1 m/s, mu = 0.4, N = 4000 N: T = mu N = 1600 N, Q = T v = 160 W.
    // Partition by the effusivity ratio f = sqrt(k rho c)_pad / (sum) = 0.20856 (33.37 W into the pad); with a constant interface conductance h A = 100 W/K
    // q_pad = Q (f + hA R_disc) / (1 + hA (R_pad + R_disc)) with R = H / (k A), R_pad = 1 K/W, R_disc = 0.1 K/W: 14.715 W.
    ex("solid_sliding_contact_conductance_cases", 0, "Pad on disc", "tangential contact force T", Stat::Metric, 1600.0, Tol::Rel(1e-3), "T = mu N"),
    ex("solid_sliding_contact_conductance_cases", 0, "Pad on disc", "frictional power Q", Stat::Metric, 160.0, Tol::Rel(1e-3), "Q = mu N v"),
    ex("solid_sliding_contact_conductance_cases", 0, "Pad on disc", "heat partition into body 1", Stat::Metric, 0.2085622, Tol::Rel(1e-3), "effusivity ratio"),
    ex("solid_sliding_contact_conductance_cases", 0, "Pad on disc", "heat out through the block top", Stat::Metric, 33.36995, Tol::Rel(1e-3), "insulated interface: all of f Q leaves through the pad top"),
    ex("solid_sliding_contact_conductance_cases", 1, "Pad on disc", "heat out through the block top", Stat::Metric, 14.71504, Tol::Rel(1e-3), "constant conductance 5e4 W/(m^2 K): series thermal resistances"),
    ex("solid_sliding_contact_conductance_cases", 1, "Pad on disc", "energy balance (heat out − Q) / Q", Stat::Metric, 0.0, Tol::Abs(1e-9), "all frictional heat leaves through the two sinks"),
    // given heat partition f = 0.1 ... 0.9 into the pad, insulated interface: heat out through the pad top f Q = 16, 48, 80, 112, 144 W
    ex("solid_sliding_contact_given_heat_partition_cases", 0, "Pad on disc", "heat out through the block top", Stat::Metric, 16.0, Tol::Rel(1e-3), "f Q with f = 0.1"),
    ex("solid_sliding_contact_given_heat_partition_cases", 1, "Pad on disc", "heat out through the block top", Stat::Metric, 48.0, Tol::Rel(1e-3), "f Q with f = 0.3"),
    ex("solid_sliding_contact_given_heat_partition_cases", 2, "Pad on disc", "heat out through the block top", Stat::Metric, 80.0, Tol::Rel(1e-3), "f Q with f = 0.5"),
    ex("solid_sliding_contact_given_heat_partition_cases", 3, "Pad on disc", "heat out through the block top", Stat::Metric, 112.0, Tol::Rel(1e-3), "f Q with f = 0.7"),
    ex("solid_sliding_contact_given_heat_partition_cases", 4, "Pad on disc", "heat out through the block top", Stat::Metric, 144.0, Tol::Rel(1e-3), "f Q with f = 0.9"),
    ex("solid_sliding_contact_given_heat_partition_cases", 4, "Pad on disc", "heat out through the base bottom", Stat::Metric, 16.0, Tol::Rel(1e-3), "(1 - f) Q with f = 0.9"),
];
