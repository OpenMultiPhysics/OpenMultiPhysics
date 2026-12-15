//! Expected values of the beam, bar and spring examples (topic "FEA beams").
use super::*;

pub const ENTRIES: &[Expected] = &[
    // --- Saint-Venant torsion of a 1 m, d = 10 mm Cosserat rod twisted by 0.5 rad: G = E / (2 (1 + nu)) = 76.923 GPa, J = pi d^4 / 32, T = G J theta / L = 37.760 N m.
    ex("rod_cosserat_twist", 0, "TwistMotor", "torque", Stat::Final, 37.7596, Tol::Rel(2e-3), "T = G J theta / L"),
    ex("rod_cosserat_twist", 0, "Rod", "section torque T (peak)", Stat::Max, 37.7596, Tol::Rel(2e-3), "uniform torque along the rod, T = G J theta / L"),
    // --- linear buckling of a clamped 1 m column (E = 210 GPa, 10 x 20 mm, weak axis I = 1.6667e-9 m^4) under 100 N: P_n = (2n - 1)^2 pi^2 E I / (4 L^2), P_1 = 863.6 N.
    // Strong-axis mode (I four times larger): 4 P_1. Ten Euler elements resolve the higher modes to 0.05 %.
    ex("fea_buckling_column", 0, "study", "load factor 1", Stat::Metric, 8.636, Tol::Rel(2e-3), "lambda_1 = pi^2 E I / (4 L^2) / 100 N (weak axis)"),
    ex("fea_buckling_column", 0, "study", "load factor 2", Stat::Metric, 34.54, Tol::Rel(2e-3), "lambda_2 = 4 lambda_1 (strong axis, I four times larger)"),
    ex("fea_buckling_column", 0, "study", "load factor 3", Stat::Metric, 77.72, Tol::Rel(2e-3), "lambda_3 = 9 lambda_1 (second weak-axis mode)"),
    ex("fea_buckling_column", 0, "study", "load factor 4", Stat::Metric, 215.9, Tol::Rel(2e-3), "lambda_4 = 25 lambda_1 (third weak-axis mode)"),
    // --- 1 m steel cantilever (50 x 50 mm, E = 210 GPa), 1 kN tip load: delta = F L^3 / (3 E I) = 3.0476 mm plus shear F L / (kappa G A) = 0.006 mm.
    ex("beams_static", 0, "Cantilever", "end B displacement z", Stat::Final, -0.0030535, Tol::Rel(2e-3), "Timoshenko tip deflection, bending plus shear"),
    // --- Warren truss of 20 mm bars (E = 210 GPa), 10 kN at mid-span: virtual work gives 1.05 mm, the centre top-chord bar carries 12.5 kN, each support 5 kN.
    ex("truss", 0, "Truss", "mid displacement z", Stat::Final, -0.00105, Tol::Rel(1e-2), "virtual work, sum N^2 L / (E A F) = 1.05 mm"),
    ex("truss", 0, "Truss", "section axial force N (peak)", Stat::Min, -12500.0, Tol::Rel(1e-3), "largest bar force, centre top chord: M / h = 12.5 kN"),
    ex("truss", 0, "Support1", "reaction Fz", Stat::Final, 5000.0, Tol::Rel(1e-3), "half of the 10 kN load"),
    ex("truss", 0, "Roller", "reaction Fz", Stat::Final, 5000.0, Tol::Rel(1e-3), "half of the 10 kN load"),
    // --- ten springs of 5000 N/m in series (500 N/m) with a 5 kg mass released unstretched: sag m g / k = 0.0981 m, swing to 2 m g / k = 0.1962 m, T = 2 pi sqrt(m / k) = 0.628 s.
    // The small structural damping removes about 1 % of the swing, so 2 %.
    ex("spring_chain", 0, "Chain", "end B displacement z", Stat::Min, -0.1962, Tol::Rel(2e-2), "swing to twice the static sag 2 m g / k"),
    ex("spring_chain", 0, "Mass", "position z", Stat::Period(0.0), 0.6283, Tol::Rel(1e-2), "T = 2 pi sqrt(m / k) with k = 500 N/m"),
    // --- helical spring: G = E / (2 (1 + nu)) = 80.8 GPa, d = 4 mm, D = 60 mm, n = 6: k = G d^4 / (8 D^3 n) = 1.995 kN/m; the 1 kg mass released unstretched swings to
    // 2 m g / k = 9.83 mm. The mesh is about 2 % too stiff and the coil weight adds 0.3 mm to the static deflection, so 3 %.
    ex("helix_spring", 0, "Coil", "bottom displacement z", Stat::Min, -0.00983, Tol::Rel(3e-2), "swing to twice the static deflection 2 m g / k"),
    // --- tapered rotating blade (rho A = 16.2 kg/m, r from 0.2 to 3.2 m) at 20 rad/s: tip speed Omega r_tip = 64 m/s, root tension rho A Omega^2 (r_tip^2 - r_root^2) / 2 = 33.0 kN.
    ex("beams_rotor", 0, "Blade", "end B velocity |v|", Stat::Max, 64.0, Tol::Rel(1e-2), "Omega r_tip = 20 rad/s * 3.2 m"),
    ex("beams_rotor", 0, "Blade", "section axial force N (peak)", Stat::Max, 33000.0, Tol::Rel(1e-2), "centrifugal tension at the root"),
    // --- clamped steel beam (20 x 20 mm, E = 200 GPa, own weight q = 30.61 N/m) propped at a = 0.75 m: R = q (6 L^2 - 4 L a + a^2) / (8 a) = 18.17 N, clamp q L - R = 12.43 N.
    // Ten cubic elements: the description reports 1.3 % below the Euler-Bernoulli value, so 3 %.
    ex("beam_sleeve_propped", 0, "Sleeve", "reaction Fz", Stat::Final, -18.172, Tol::Rel(3e-2), "prop reaction R of the beam propped at 0.75 m (reaction sign opposes the weight)"),
    ex("beam_sleeve_propped", 0, "Support1", "reaction Fz", Stat::Final, 12.435, Tol::Rel(3e-2), "clamp carries the rest of the weight, q L - R"),
];
