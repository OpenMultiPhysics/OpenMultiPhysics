//! Expected values of the beam, bar and spring examples (topic "FEA beams").
use super::*;

pub const ENTRIES: &[Expected] = &[
    // --- Saint-Venant torsion of a 1 m, d = 10 mm Cosserat rod twisted by 0.5 rad: G = E / (2 (1 + nu)) = 76.923 GPa, J = pi d^4 / 32, T = G J theta / L = 37.760 N m.
    ex("rod_cosserat_twist", 0, "TwistMotor", "torque", Stat::Final, 37.7596, Tol::Rel(2e-3), "T = G J theta / L"),
    ex(
        "rod_cosserat_twist",
        0,
        "Rod",
        "section torque T (peak)",
        Stat::Max,
        37.7596,
        Tol::Rel(2e-3),
        "uniform torque along the rod, T = G J theta / L",
    ),
    // --- linear buckling of a clamped 1 m column (E = 210 GPa, 10 x 20 mm, weak axis I = 1.6667e-9 m^4) under 100 N: P_n = (2n - 1)^2 pi^2 E I / (4 L^2), P_1 = 863.6 N.
    // Strong-axis mode (I four times larger): 4 P_1. Ten Euler elements resolve the higher modes to 0.05 %.
    ex(
        "fea_buckling_column",
        0,
        "study",
        "load factor 1",
        Stat::Metric,
        8.636,
        Tol::Rel(2e-3),
        "lambda_1 = pi^2 E I / (4 L^2) / 100 N (weak axis)",
    ),
    ex(
        "fea_buckling_column",
        0,
        "study",
        "load factor 2",
        Stat::Metric,
        34.54,
        Tol::Rel(2e-3),
        "lambda_2 = 4 lambda_1 (strong axis, I four times larger)",
    ),
    ex(
        "fea_buckling_column",
        0,
        "study",
        "load factor 3",
        Stat::Metric,
        77.72,
        Tol::Rel(2e-3),
        "lambda_3 = 9 lambda_1 (second weak-axis mode)",
    ),
    ex(
        "fea_buckling_column",
        0,
        "study",
        "load factor 4",
        Stat::Metric,
        215.9,
        Tol::Rel(2e-3),
        "lambda_4 = 25 lambda_1 (third weak-axis mode)",
    ),
    // --- 1 m steel cantilever (50 x 50 mm, E = 210 GPa), 1 kN tip load: delta = F L^3 / (3 E I) = 3.0476 mm plus shear F L / (kappa G A) = 0.006 mm.
    ex(
        "beams_static",
        0,
        "Cantilever",
        "end B displacement z",
        Stat::Final,
        -0.0030535,
        Tol::Rel(2e-3),
        "Timoshenko tip deflection, bending plus shear",
    ),
    // --- Warren truss of 20 mm bars (E = 210 GPa), 10 kN at mid-span: virtual work gives 1.05 mm, the centre top-chord bar carries 12.5 kN, each support 5 kN.
    ex(
        "truss",
        0,
        "Truss",
        "mid displacement z",
        Stat::Final,
        -0.00105,
        Tol::Rel(1e-2),
        "virtual work, sum N^2 L / (E A F) = 1.05 mm",
    ),
    ex(
        "truss",
        0,
        "Truss",
        "section axial force N (peak)",
        Stat::Min,
        -12500.0,
        Tol::Rel(1e-3),
        "largest bar force, centre top chord: M / h = 12.5 kN",
    ),
    ex("truss", 0, "Support1", "reaction Fz", Stat::Final, 5000.0, Tol::Rel(1e-3), "half of the 10 kN load"),
    ex("truss", 0, "Roller", "reaction Fz", Stat::Final, 5000.0, Tol::Rel(1e-3), "half of the 10 kN load"),
    // --- ten springs of 5000 N/m in series (500 N/m) with a 5 kg mass released unstretched: sag m g / k = 0.0981 m, swing to 2 m g / k = 0.1962 m, T = 2 pi sqrt(m / k) = 0.628 s.
    // The small structural damping removes about 1 % of the swing, so 2 %.
    ex(
        "spring_chain",
        0,
        "Chain",
        "end B displacement z",
        Stat::Min,
        -0.1962,
        Tol::Rel(2e-2),
        "swing to twice the static sag 2 m g / k",
    ),
    ex(
        "spring_chain",
        0,
        "Mass",
        "position z",
        Stat::Period(0.0),
        0.6283,
        Tol::Rel(1e-2),
        "T = 2 pi sqrt(m / k) with k = 500 N/m",
    ),
    // --- helical spring: G = E / (2 (1 + nu)) = 80.8 GPa, d = 4 mm, D = 60 mm, n = 6: k = G d^4 / (8 D^3 n) = 1.995 kN/m; the 1 kg mass released unstretched swings to
    // 2 m g / k = 9.83 mm. The mesh is about 2 % too stiff and the coil weight adds 0.3 mm to the static deflection, so 3 %.
    ex(
        "helix_spring",
        0,
        "Coil",
        "bottom displacement z",
        Stat::Min,
        -0.00983,
        Tol::Rel(3e-2),
        "swing to twice the static deflection 2 m g / k",
    ),
    // --- tapered rotating blade (rho A = 16.2 kg/m, r from 0.2 to 3.2 m) at 20 rad/s: tip speed Omega r_tip = 64 m/s, root tension rho A Omega^2 (r_tip^2 - r_root^2) / 2 = 33.0 kN.
    ex(
        "beams_rotor",
        0,
        "Blade",
        "end B velocity |v|",
        Stat::Max,
        64.0,
        Tol::Rel(1e-2),
        "Omega r_tip = 20 rad/s * 3.2 m",
    ),
    ex(
        "beams_rotor",
        0,
        "Blade",
        "section axial force N (peak)",
        Stat::Max,
        33000.0,
        Tol::Rel(1e-2),
        "centrifugal tension at the root",
    ),
    // --- clamped steel beam (20 x 20 mm, E = 200 GPa, own weight q = 30.61 N/m) propped at a = 0.75 m: R = q (6 L^2 - 4 L a + a^2) / (8 a) = 18.17 N, clamp q L - R = 12.43 N.
    // Ten cubic elements: the description reports 1.3 % below the Euler-Bernoulli value, so 3 %.
    ex(
        "beam_sleeve_propped",
        0,
        "Sleeve",
        "reaction Fz",
        Stat::Final,
        -18.172,
        Tol::Rel(3e-2),
        "prop reaction R of the beam propped at 0.75 m (reaction sign opposes the weight)",
    ),
    ex(
        "beam_sleeve_propped",
        0,
        "Support1",
        "reaction Fz",
        Stat::Final,
        12.435,
        Tol::Rel(3e-2),
        "clamp carries the rest of the weight, q L - R",
    ),
    // --- L-shaped Euler beam frame (L1 = 0.6 m vertical, L2 = 0.5 m horizontal, 12 x 25 mm, E = 200 GPa, rho = 7800 kg/m^3, tip load +50 N y, -50 N z, own weight on):
    // lateral (+y) deflection decouples from gravity: F_y (L1^3 + L2^3) / (3 EI_y) + F_y L2^2 L1 / (G J) = 17.581 mm (EI_y = 720, GJ = 774.2 N m^2);
    // vertical equilibrium: mean clamp reaction Fz equals 50 N tip load + self-weight rho A g (L1 + L2) = 50 + 25.251 = 75.251 N;
    // vertical (-z) static deflection including arm self-weight q = 22.955 N/m is -3.400 mm (light damping rings about -3.54 mm, ~4.3 % larger as noted for corotational beam).
    ex(
        "beams_euler",
        0,
        "Frame",
        "end B displacement y",
        Stat::Mean(0.2, 1.0),
        0.017581,
        Tol::Rel(2e-2),
        "Euler-Bernoulli bending + Saint-Venant torsion mean tip deflection y = 17.58 mm",
    ),
    ex(
        "beams_euler",
        0,
        "Frame",
        "end B displacement z",
        Stat::Mean(0.2, 1.0),
        -0.003400,
        Tol::Rel(5e-2),
        "Euler-Bernoulli mean tip deflection z including horizontal-arm self-weight",
    ),
    ex(
        "beams_euler",
        0,
        "Support1",
        "reaction Fz",
        Stat::Mean(0.2, 1.0),
        75.251,
        Tol::Rel(2e-2),
        "vertical force balance: 50 N tip load + 25.25 N frame weight",
    ),
    // --- tensioned IGA Cosserat rod (L = 1 m, d = 10 mm, E = 200 MPa, nu = 0.3, F_t = 3.5 N) twisted past Michell's helical buckling torque:
    // EI = 0.098175 N m^2, GJ = 0.075519 N m^2; infinite-rod Michell T_cr = 2 sqrt(EI F_t) = 1.1724 N m (theta = 15.524 rad at t = 1.556 s);
    // clamped-clamped T_cr,cc = sqrt(T_cr^2 + (8.9868 EI / L)^2) = 1.4673 N m (theta = 19.429 rad at t = 1.812 s; Greenhill 1883, Michell 1890, Thompson & Champneys 1996).
    // Before buckling at t = 1.4 s (theta = 13.0 rad): Saint-Venant torque GJ theta / L = 0.9818 N m (viscous damping adds ~0.8 %) and lateral |u| < 0.5 mm;
    // lateral pop-out through 1 mm occurs at t = 1.672 s, inside the [1.556, 1.812] s window corresponding to [T_cr, T_cr,cc].
    ex(
        "rod_michell_buckling",
        0,
        "TwistMotor",
        "torque",
        Stat::At(1.4),
        0.98175,
        Tol::Rel(2e-2),
        "pre-buckling Saint-Venant torsion T = G J theta / L at theta = 13.0 rad (t = 1.4 s)",
    ),
    ex(
        "rod_michell_buckling",
        0,
        "MidDeflection",
        "node displacement |u|",
        Stat::At(1.4),
        0.0,
        Tol::Abs(5e-4),
        "rod remains straight (|u| < 0.5 mm) below Michell critical torque",
    ),
    ex(
        "rod_michell_buckling",
        0,
        "MidDeflection",
        "node displacement |u|",
        Stat::CrossUp(0.001),
        1.6840,
        Tol::Abs(0.128),
        "helical buckling onset between infinite-rod T_cr (1.556 s) and clamped-clamped T_cr,cc (1.812 s)",
    ),
];
