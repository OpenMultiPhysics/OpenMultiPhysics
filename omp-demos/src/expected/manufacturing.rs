//! Expected values of the manufacturing process examples (topic "Manufacturing").
use super::*;

pub const ENTRIES: &[Expected] = &[
    // --- 3D Goldak double-ellipsoid butt weld (P = 3200 W, eta = 0.85, Q_eff = 2720 W, v = 8 mm/s):
    // exact first-law global energy conservation across the thermal finite-element step.
    ex(
        "mfg_butt_weld_goldak_thermal",
        0,
        "ButtWeld",
        "energy_balance_rel_err",
        Stat::Metric,
        0.0,
        Tol::Abs(1e-9),
        "3D Goldak weld thermal solver global energy conservation",
    ),
    // --- raised-face bolted pipe flange (VDI 2230 / Shigley joint diagram):
    // M16 stud preload F_0 = 40 kN locked at 0.15 s, stiffness factor Phi = k_b / (k_b + k_c) = 0.25, external thrust F_ext = 24 kN:
    // 1D joint diagram gives F_b = F_0 + Phi F_ext = 46.0 kN (3D Hex20 end compliance yields 45.2 kN, within 2.5 %).
    ex(
        "mfg_bolted_flange_step_assembly",
        0,
        "BoltPreload",
        "bolt force",
        Stat::At(0.15),
        40000.0,
        Tol::Rel(1e-2),
        "locked bolt preload F_0 = 40 kN before external thrust",
    ),
    ex(
        "mfg_bolted_flange_step_assembly",
        0,
        "BoltPreload",
        "bolt force",
        Stat::Final,
        46000.0,
        Tol::Rel(3e-2),
        "VDI 2230 joint diagram F_b = F_0 + Phi F_ext = 46 kN",
    ),
    // --- CNC slant-bed lathe turning AISI 1045 steel bar (D = 40 mm, L = 0.200 m, E = 210 GPa, I = 1.2566e-7 m^4):
    // Kienzle (1952) with k_c1.1 = 1800 MPa, m_c = 0.25, a_p = 2.0 mm, f = 0.25 mm/rev:
    // F_c = 1800 * 0.25^(-0.25) * 2.0 * 0.25 = 1272.79 N (-Z), F_p = 0.4 F_c = 509.12 N (+Y), F_f = 0.3 F_c = 381.84 N (-X);
    // root bending moments M_y = F_c L = 254.56 N m, M_z = F_p L = 101.82 N m;
    // Timoshenko tip deflection delta_z = -F_c L^3 / (3 E I) - F_c L / (kappa G A) = -0.1314 mm.
    ex(
        "mfg_cnc_lathe_turning_forces",
        0,
        "WorkpieceBar",
        "section shear force Vz (peak)",
        Stat::Final,
        -1272.79,
        Tol::Rel(2e-3),
        "Kienzle main tangential cutting force -F_c = -1272.8 N",
    ),
    ex(
        "mfg_cnc_lathe_turning_forces",
        0,
        "WorkpieceBar",
        "section bending moment My (peak)",
        Stat::Final,
        1272.79 * 0.2,
        Tol::Rel(2e-3),
        "cantilever root moment M_y = F_c L = 254.6 N m",
    ),
    ex(
        "mfg_cnc_lathe_turning_forces",
        0,
        "WorkpieceBar",
        "section bending moment Mz (peak)",
        Stat::Final,
        0.4 * 1272.79 * 0.2,
        Tol::Rel(2e-3),
        "cantilever radial root moment M_z = F_p L = 101.8 N m",
    ),
    ex(
        "mfg_cnc_lathe_turning_forces",
        0,
        "WorkpieceBar",
        "end B displacement z",
        Stat::Final,
        -1.314e-4,
        Tol::Rel(1e-2),
        "Timoshenko cantilever deflection under Kienzle cutting load",
    ),
];
