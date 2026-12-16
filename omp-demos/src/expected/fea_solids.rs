//! Expected values of the solid finite-element examples (topic "FEA solids").
use super::*;

pub const ENTRIES: &[Expected] = &[
    // --- 1 m clamped aluminium bar (0.1 x 0.1 m, E = 70 GPa, rho = 2700 kg/m^3), quadratic 20-node hexahedra (Hexa 20):
    // Euler-Bernoulli 1st bending pair f_1 = 1.8751^2 / (2 pi L^2) sqrt(E h^2 / (12 rho)) = 82.25 Hz (3D solid gives 82.19 Hz).
    ex(
        "hexa20",
        0,
        "",
        "",
        Stat::ModeFreq(0),
        82.252,
        Tol::Rel(5e-3),
        "Euler-Bernoulli 1st bending mode of 1 m aluminium bar (Hexa 20)",
    ),
    ex("hexa20", 0, "", "", Stat::ModeFreq(1), 82.252, Tol::Rel(5e-3), "symmetric bending pair (Hexa 20)"),
    // --- 0.5 x 0.05 x 0.05 m ANCF 3843 brick cantilever (E = 100 MPa, nu = 0, P = 10 N):
    // Euler-Bernoulli P L^3 / (3 E I) = 8.00 mm (with shear + 10 elements: -7.76 mm, so 4 %).
    ex(
        "hexa_ancf_3843_static",
        0,
        "Bar",
        "tip mean displacement z",
        Stat::Final,
        -0.008,
        Tol::Rel(4e-2),
        "Euler-Bernoulli tip deflection P L^3 / (3 E I) = 8.00 mm",
    ),
    ex(
        "hexa_ancf_3843_static",
        0,
        "Support1",
        "reaction Fz",
        Stat::Final,
        10.0,
        Tol::Rel(1e-4),
        "vertical force equilibrium: clamp reaction equals 10 N load",
    ),
    // --- incompressible Mooney-Rivlin rubber bar (0.1 x 0.01 x 0.01 m, C10 = 0.4 MPa, C01 = 0.1 MPa, nominal stress P = 0.6 MPa):
    // uniaxial Mooney-Rivlin P = 2 (lambda - lambda^-2)(C10 + C01 / lambda) => lambda = 1.25777, u_tip = 25.78 mm; total force F = P A = 60 N.
    ex(
        "fea_mooney_rivlin_bar",
        0,
        "Strip",
        "tip mean displacement x",
        Stat::Final,
        0.025777,
        Tol::Rel(5e-3),
        "incompressible uniaxial Mooney-Rivlin tip elongation",
    ),
    ex(
        "fea_mooney_rivlin_bar",
        0,
        "Support1",
        "reaction Fx",
        Stat::Final,
        -60.0,
        Tol::Rel(1e-4),
        "axial equilibrium: reaction equals -P A = -0.6 MPa * 1e-4 m^2",
    ),
    // --- J2 elastoplastic steel bar (0.2 x 0.02 x 0.02 m, E = 200 GPa, sigma_y = 250 MPa, H = 20 GPa), traction ramped to 300 MPa and unloaded:
    // small-strain uniaxial J2 gives residual plastic elongation L (sigma - sigma_y) / H = 0.500 mm (finite-strain 2nd PK gives 0.475 mm, ~5 % lower).
    ex(
        "fea_j2_plastic_bar",
        0,
        "Bar",
        "tip mean displacement x",
        Stat::Final,
        0.0005,
        Tol::Rel(6e-2),
        "permanent plastic elongation L (sigma - sigma_y) / H after unloading",
    ),
    ex(
        "fea_j2_plastic_bar",
        0,
        "Support1",
        "reaction Fx",
        Stat::Min,
        -120000.0,
        Tol::Rel(1e-3),
        "peak axial reaction -sigma_max A = -300 MPa * 4e-4 m^2 = -120 kN",
    ),
    // --- RBE3 distributing coupling on a 1 x 0.05 x 0.05 m steel cantilever (E = 210 GPa, nu = 0.3, F = 1 kN):
    // Timoshenko tip deflection F L^3 / (3 E I) + F L / (kappa G A) = 3.054 mm (Hexa 8 coarse mesh gives 2.939 mm, ~3.8 % stiffer).
    ex(
        "fea_rbe3_cantilever",
        0,
        "Bar",
        "tip mean displacement z",
        Stat::Final,
        -0.0030536,
        Tol::Rel(5e-2),
        "Timoshenko tip deflection with RBE3 load distribution",
    ),
    ex(
        "fea_rbe3_cantilever",
        0,
        "Support1",
        "reaction Fz",
        Stat::Final,
        1000.0,
        Tol::Rel(1e-4),
        "vertical equilibrium: clamp reaction equals 1 kN load",
    ),
    // --- RBE3 offset moment (load offset a = 0.1 m beyond tip face -> M = 100 N m):
    // extra bending deflection M L^2 / (2 E I) = 0.457 mm, total 3.511 mm (Hexa 8 gives 3.380 mm, ~3.7 % stiffer).
    ex(
        "tie_rbe3_offset_moment",
        0,
        "Bar",
        "tip mean displacement z",
        Stat::Final,
        -0.0035107,
        Tol::Rel(5e-2),
        "Timoshenko deflection plus offset moment M L^2 / (2 E I)",
    ),
    ex(
        "tie_rbe3_offset_moment",
        0,
        "Support1",
        "reaction Fz",
        Stat::Final,
        1000.0,
        Tol::Rel(1e-4),
        "vertical equilibrium: clamp reaction equals 1 kN",
    ),
    // --- RBE2 rigid tip pad carrying a 20 kg mass on a 1 x 0.05 x 0.05 m steel cantilever (m_beam = 19.5 kg):
    // Rayleigh frequency 1 / (2 pi) sqrt(3 E I / ((M + 33/140 m_beam) L^3)) = 18.38 Hz (Hexa 8 gives 18.68 Hz, +1.6 %).
    ex(
        "tie_rbe2_tip_mass_modal",
        0,
        "",
        "",
        Stat::ModeFreq(0),
        18.382,
        Tol::Rel(3e-2),
        "Rayleigh 1st bending frequency of cantilever with 20 kg tip mass",
    ),
    // --- 2D plate with central hole (a/W = 0.1, Heywood finite-width stress concentration K_t = 3.032):
    // refined submodel converges within 2 % of Heywood's analytical K_t.
    ex(
        "solid_plate_hole_submodel",
        0,
        "Plate",
        "K_t (submodel)",
        Stat::Metric,
        3.0322,
        Tol::Rel(2e-2),
        "Heywood finite-width stress concentration factor K_t",
    ),
    // --- 2D centre-cracked panel (a/b = 0.5, sigma = 100 MPa), quarter-point Q8 spider mesh:
    // Tada, Paris & Irwin (2000) p. 2.2: K_I = sigma sqrt(pi a) (1 - 0.025 lam^2 + 0.06 lam^4) sqrt(sec(pi lam / 2)) = 47.014 MPa sqrt(m);
    // K_II = 0 by symmetry and K_I is domain-independent.
    ex(
        "solid_centre_crack_tada",
        0,
        "Cracked panel",
        "K_I (interaction integral)",
        Stat::Metric,
        47.0143e6,
        Tol::Rel(2e-3),
        "Tada, Paris & Irwin (2000) centre-crack K_I at a/b = 0.5",
    ),
    ex(
        "solid_centre_crack_tada",
        0,
        "Cracked panel",
        "K_II (interaction integral)",
        Stat::Metric,
        0.0,
        Tol::Abs(1e3),
        "mode-I symmetry: K_II vanishes",
    ),
    ex(
        "solid_centre_crack_tada",
        0,
        "Cracked panel",
        "domain dependence of K_I (max − min) / mean",
        Stat::Metric,
        0.0,
        Tol::Abs(1e-3),
        "path independence of the interaction integral",
    ),
    // --- 2D single-edge-cracked panel (b = 0.1 m, sigma = 100 MPa) at a = 20, 40, 60 mm (cases 0, 1, 2):
    // Tada, Paris & Irwin (2000) p. 2.11: K_I = 34.26, 74.73, 175.54 MPa sqrt(m).
    ex(
        "solid_edge_crack_tada_cases",
        0,
        "Edge-cracked panel",
        "K_I (interaction integral)",
        Stat::Metric,
        34.257e6,
        Tol::Rel(5e-3),
        "Tada edge-crack K_I at a/b = 0.2",
    ),
    ex(
        "solid_edge_crack_tada_cases",
        1,
        "Edge-cracked panel",
        "K_I (interaction integral)",
        Stat::Metric,
        74.725e6,
        Tol::Rel(5e-3),
        "Tada edge-crack K_I at a/b = 0.4",
    ),
    ex(
        "solid_edge_crack_tada_cases",
        2,
        "Edge-cracked panel",
        "K_I (interaction integral)",
        Stat::Metric,
        175.54e6,
        Tol::Rel(5e-3),
        "Tada edge-crack K_I at a/b = 0.6",
    ),
];
