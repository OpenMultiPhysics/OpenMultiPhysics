//! Expected values of the solid finite-element examples (topic "FEA solids").
use super::*;

#[rustfmt::skip]
pub const ENTRIES: &[Expected] = &[
    // --- 1 m clamped aluminium bar (0.1 x 0.1 m, E = 70 GPa, rho = 2700 kg/m^3), quadratic 20-node hexahedra (Hexa 20):
    // Euler-Bernoulli 1st bending pair f_1 = 1.8751^2 / (2 pi L^2) sqrt(E h^2 / (12 rho)) = 82.25 Hz (3D solid gives 82.19 Hz).
    ex("hexa20", 0, "", "", Stat::ModeFreq(0), 82.252, Tol::Rel(5e-3), "Euler-Bernoulli 1st bending mode of 1 m aluminium bar (Hexa 20)"),
    ex("hexa20", 0, "", "", Stat::ModeFreq(1), 82.252, Tol::Rel(5e-3), "symmetric bending pair (Hexa 20)"),
    // --- 0.5 x 0.05 x 0.05 m ANCF 3843 brick cantilever (E = 100 MPa, nu = 0, P = 10 N):
    // Euler-Bernoulli P L^3 / (3 E I) = 8.00 mm (with shear + 10 elements: -7.76 mm, so 4 %).
    ex("hexa_ancf_3843_static", 0, "Bar", "tip mean displacement z", Stat::Final, -0.008, Tol::Rel(4e-2), "Euler-Bernoulli tip deflection P L^3 / (3 E I) = 8.00 mm"),
    ex("hexa_ancf_3843_static", 0, "Support1", "reaction Fz", Stat::Final, 10.0, Tol::Rel(1e-4), "vertical force equilibrium: clamp reaction equals 10 N load"),
    // --- incompressible Mooney-Rivlin rubber bar (0.1 x 0.01 x 0.01 m, C10 = 0.4 MPa, C01 = 0.1 MPa, nominal stress P = 0.6 MPa):
    // uniaxial Mooney-Rivlin P = 2 (lambda - lambda^-2)(C10 + C01 / lambda) => lambda = 1.25777, u_tip = 25.78 mm; total force F = P A = 60 N.
    ex("fea_mooney_rivlin_bar", 0, "Strip", "tip mean displacement x", Stat::Final, 0.025777, Tol::Rel(5e-3), "incompressible uniaxial Mooney-Rivlin tip elongation"),
    ex("fea_mooney_rivlin_bar", 0, "Support1", "reaction Fx", Stat::Final, -60.0, Tol::Rel(1e-4), "axial equilibrium: reaction equals -P A = -0.6 MPa * 1e-4 m^2"),
    // --- J2 elastoplastic steel bar (0.2 x 0.02 x 0.02 m, E = 200 GPa, sigma_y = 250 MPa, H = 20 GPa), traction ramped to 300 MPa and unloaded:
    // small-strain uniaxial J2 gives residual plastic elongation L (sigma - sigma_y) / H = 0.500 mm (finite-strain 2nd PK gives 0.475 mm, ~5 % lower).
    ex("fea_j2_plastic_bar", 0, "Bar", "tip mean displacement x", Stat::Final, 0.0005, Tol::Rel(6e-2), "permanent plastic elongation L (sigma - sigma_y) / H after unloading"),
    ex("fea_j2_plastic_bar", 0, "Support1", "reaction Fx", Stat::Min, -120000.0, Tol::Rel(1e-3), "peak axial reaction -sigma_max A = -300 MPa * 4e-4 m^2 = -120 kN"),
    // --- RBE3 distributing coupling on a 1 x 0.05 x 0.05 m steel cantilever (E = 210 GPa, nu = 0.3, F = 1 kN):
    // Timoshenko tip deflection F L^3 / (3 E I) + F L / (kappa G A) = 3.054 mm (Hexa 8 coarse mesh gives 2.939 mm, ~3.8 % stiffer).
    ex("fea_rbe3_cantilever", 0, "Bar", "tip mean displacement z", Stat::Final, -0.0030536, Tol::Rel(5e-2), "Timoshenko tip deflection with RBE3 load distribution"),
    ex("fea_rbe3_cantilever", 0, "Support1", "reaction Fz", Stat::Final, 1000.0, Tol::Rel(1e-4), "vertical equilibrium: clamp reaction equals 1 kN load"),
    // --- RBE3 offset moment (load offset a = 0.1 m beyond tip face -> M = 100 N m):
    // extra bending deflection M L^2 / (2 E I) = 0.457 mm, total 3.511 mm (Hexa 8 gives 3.380 mm, ~3.7 % stiffer).
    ex("tie_rbe3_offset_moment", 0, "Bar", "tip mean displacement z", Stat::Final, -0.0035107, Tol::Rel(5e-2), "Timoshenko deflection plus offset moment M L^2 / (2 E I)"),
    ex("tie_rbe3_offset_moment", 0, "Support1", "reaction Fz", Stat::Final, 1000.0, Tol::Rel(1e-4), "vertical equilibrium: clamp reaction equals 1 kN"),
    // --- RBE2 rigid tip pad carrying a 20 kg mass on a 1 x 0.05 x 0.05 m steel cantilever (m_beam = 19.5 kg):
    // Rayleigh frequency 1 / (2 pi) sqrt(3 E I / ((M + 33/140 m_beam) L^3)) = 18.38 Hz (Hexa 8 gives 18.68 Hz, +1.6 %).
    ex("tie_rbe2_tip_mass_modal", 0, "", "", Stat::ModeFreq(0), 18.382, Tol::Rel(3e-2), "Rayleigh 1st bending frequency of cantilever with 20 kg tip mass"),
    // --- 2D plate with central hole (a/W = 0.1, Heywood finite-width stress concentration K_t = 3.032):
    // refined submodel converges within 2 % of Heywood's analytical K_t.
    ex("solid_plate_hole_submodel", 0, "Plate", "K_t (submodel)", Stat::Metric, 3.0322, Tol::Rel(2e-2), "Heywood finite-width stress concentration factor K_t"),
    // --- 2D centre-cracked panel (a/b = 0.5, sigma = 100 MPa), quarter-point Q8 spider mesh:
    // Tada, Paris & Irwin (2000) p. 2.2: K_I = sigma sqrt(pi a) (1 - 0.025 lam^2 + 0.06 lam^4) sqrt(sec(pi lam / 2)) = 47.014 MPa sqrt(m);
    // K_II = 0 by symmetry and K_I is domain-independent.
    ex("solid_centre_crack_tada", 0, "Cracked panel", "K_I (interaction integral)", Stat::Metric, 47.0143e6, Tol::Rel(2e-3), "Tada, Paris & Irwin (2000) centre-crack K_I at a/b = 0.5"),
    ex("solid_centre_crack_tada", 0, "Cracked panel", "K_II (interaction integral)", Stat::Metric, 0.0, Tol::Abs(1e3), "mode-I symmetry: K_II vanishes"),
    ex("solid_centre_crack_tada", 0, "Cracked panel", "domain dependence of K_I (max − min) / mean", Stat::Metric, 0.0, Tol::Abs(1e-3), "path independence of the interaction integral"),
    // --- 2D single-edge-cracked panel (b = 0.1 m, sigma = 100 MPa) at a = 20, 40, 60 mm (cases 0, 1, 2):
    // Tada, Paris & Irwin (2000) p. 2.11: K_I = 34.26, 74.73, 175.54 MPa sqrt(m).
    ex("solid_edge_crack_tada_cases", 0, "Edge-cracked panel", "K_I (interaction integral)", Stat::Metric, 34.257e6, Tol::Rel(5e-3), "Tada edge-crack K_I at a/b = 0.2"),
    ex("solid_edge_crack_tada_cases", 1, "Edge-cracked panel", "K_I (interaction integral)", Stat::Metric, 74.725e6, Tol::Rel(5e-3), "Tada edge-crack K_I at a/b = 0.4"),
    ex("solid_edge_crack_tada_cases", 2, "Edge-cracked panel", "K_I (interaction integral)", Stat::Metric, 175.54e6, Tol::Rel(5e-3), "Tada edge-crack K_I at a/b = 0.6"),
    // --- 2D square plate with central hole (d/W = 0.1, sigma = 100 MPa, 32 x 20 mesh, no submodel):
    // Analytical reference: Heywood (1952) finite-width stress concentration factor
    // K_t = [2 + (1 - d/W)^3] / (1 - d/W) = 3.0322 (Pilkey & Pilkey, Peterson's SCF, Eq. 4.2).
    // Michell (1899): traction-only in-plane stresses are independent of Poisson's ratio, so plane stress and plane strain
    // coincide (ratio = 1.0). The finite height of the square plate lies ~1.8% above Heywood's infinite-strip formula;
    // tolerances cover both that geometric difference and the coarse Q4 bilinear plane-strain discretization error
    // (which vanishes under mesh refinement: 1.023 on 32x20 -> 1.003 on 64x40).
    ex(
        "solid_plate_hole_element_plane_cases",
        0,
        "Plate",
        "K_t (global)",
        Stat::Metric,
        3.0322,
        Tol::Rel(3e-2),
        "Heywood (1952) finite-width K_t = [2 + (1 - d/W)^3] / (1 - d/W) = 3.0322 (Q8 quadratic, plane stress on 32 x 20 mesh)",
    ),
    ex(
        "solid_plate_hole_element_plane_cases",
        1,
        "Plate",
        "K_t (global)",
        Stat::Metric,
        3.0322,
        Tol::Rel(5e-2),
        "Heywood (1952) finite-width K_t = 3.0322 (Q4 bilinear, plane stress on 32 x 20 mesh)",
    ),
    ex(
        "solid_plate_hole_element_plane_cases",
        2,
        "Plate",
        "K_t (global)",
        Stat::Metric,
        3.0322,
        Tol::Rel(3e-2),
        "Heywood (1952) finite-width K_t = 3.0322 (Q8 quadratic, plane strain on 32 x 20 mesh)",
    ),
    ex(
        "solid_plate_hole_element_plane_cases",
        3,
        "Plate",
        "K_t (global)",
        Stat::Metric,
        3.0322,
        Tol::Rel(8e-2),
        "Heywood (1952) finite-width K_t = 3.0322 (Q4 bilinear, plane strain on 32 x 20 mesh)",
    ),
    ex(
        "solid_plate_hole_element_plane_cases",
        3,
        "Plate",
        "K_t (global)",
        Stat::CaseRatio(1, &Stat::Metric),
        1.0,
        Tol::Rel(3e-2),
        "Michell (1899): traction-only plane-strain and plane-stress K_t coincide (ratio = 1.0; tolerance accommodates coarse 32 x 20 Q4 locking at effective nu = 0.43)",
    ),
    ex(
        "solid_plate_hole_element_plane_cases",
        2,
        "Plate",
        "K_t (global)",
        Stat::CaseRatio(0, &Stat::Metric),
        1.0,
        Tol::Rel(5e-3),
        "Michell (1899): traction-only plane-strain and plane-stress K_t coincide (Q8)",
    ),
    // --- 2D single-edge-cracked aluminium panel (b = 0.1 m, E = 70 GPa, nu = 0.33, sigma = 100 MPa), plane strain (0..2) vs plane stress (3..5):
    // Tada, Paris & Irwin (2000) p. 2.11: K_I = sigma sqrt(pi a) (1.122 - 0.231 l + 10.55 l^2 - 21.71 l^3 + 30.382 l^4) = 34.409, 74.654, 174.95 MPa sqrt(m);
    // J = K_I^2 / E' => J(plane stress) / J(plane strain) = 1 / (1 - nu^2) = 1.122209 (Anderson, Fracture Mechanics, ch. 2).
    ex(
        "solid_edge_crack_plane_stress_and_strain_cases",
        0,
        "Edge-cracked panel",
        "K_I (interaction integral)",
        Stat::Metric,
        34.40927e6,
        Tol::Rel(1e-2),
        "Tada edge-crack K_I at a/b = 0.2 (plane strain)",
    ),
    ex(
        "solid_edge_crack_plane_stress_and_strain_cases",
        1,
        "Edge-cracked panel",
        "K_I (interaction integral)",
        Stat::Metric,
        74.65360e6,
        Tol::Rel(1e-2),
        "Tada edge-crack K_I at a/b = 0.4 (plane strain)",
    ),
    ex(
        "solid_edge_crack_plane_stress_and_strain_cases",
        2,
        "Edge-cracked panel",
        "K_I (interaction integral)",
        Stat::Metric,
        174.94712e6,
        Tol::Rel(1e-2),
        "Tada edge-crack K_I at a/b = 0.6 (plane strain)",
    ),
    ex(
        "solid_edge_crack_plane_stress_and_strain_cases",
        3,
        "Edge-cracked panel",
        "K_I (interaction integral)",
        Stat::CaseRatio(0, &Stat::Metric),
        1.0,
        Tol::Rel(1e-3),
        "Michell invariance: K_I under remote tension is identical in plane stress and plane strain",
    ),
    ex(
        "solid_edge_crack_plane_stress_and_strain_cases",
        3,
        "Edge-cracked panel",
        "J integral",
        Stat::CaseRatio(0, &Stat::Metric),
        1.0 / (1.0 - 0.33 * 0.33),
        Tol::Rel(1e-3),
        "J(plane stress) / J(plane strain) = 1 / (1 - nu^2) at a = 20 mm",
    ),
    ex(
        "solid_edge_crack_plane_stress_and_strain_cases",
        4,
        "Edge-cracked panel",
        "J integral",
        Stat::CaseRatio(1, &Stat::Metric),
        1.0 / (1.0 - 0.33 * 0.33),
        Tol::Rel(1e-3),
        "J(plane stress) / J(plane strain) = 1 / (1 - nu^2) at a = 40 mm",
    ),
    ex(
        "solid_edge_crack_plane_stress_and_strain_cases",
        5,
        "Edge-cracked panel",
        "J integral",
        Stat::CaseRatio(2, &Stat::Metric),
        1.0 / (1.0 - 0.33 * 0.33),
        Tol::Rel(1e-3),
        "J(plane stress) / J(plane strain) = 1 / (1 - nu^2) at a = 60 mm",
    ),
    // --- Mode-I carbon/epoxy double cantilever beam (h = 1.5 mm, b = 20 mm, a0 = 30 mm, E11 = 135.3 GPa, G_Ic = 280 J/m^2, a_stop = 60 mm):
    // Williams (1989) corrected beam theory: chi = 1.8349, C_0 = 8 (a0 + chi h)^3 / (E11 b h^3) = 3.0776e-5 m/N,
    // P_peak = b sqrt(E11 h^3 G_Ic / 12) / (a0 + chi h) = 63.032 N; energy balance G_Ic b (a_stop - a0) = 0.1680 J (0.1689 J to final crack 60.2 mm;
    // the finite cohesive process zone ahead of the crack tip adds ~2 % dissipation, so 3 %).
    // Case 0 (displacement control) takes ~70 s and is marked Need::Slow; cases 1 and 2 (arc length) take ~12 s each.
    ex_need(
        Need::Slow,
        "solid_dcb_path_control_cases",
        0,
        "DCB specimen",
        "peak load",
        Stat::Metric,
        63.0321,
        Tol::Rel(1e-2),
        "Williams (1989) corrected beam theory DCB peak load (displacement control)",
    ),
    ex("solid_dcb_path_control_cases", 1, "DCB specimen", "peak load", Stat::Metric, 63.0321, Tol::Rel(1e-2), "Williams (1989) corrected beam theory DCB peak load (dissipation arc length)"),
    ex(
        "solid_dcb_path_control_cases",
        1,
        "DCB specimen",
        "initial compliance",
        Stat::Metric,
        3.0776e-5,
        Tol::Rel(1e-2),
        "Williams (1989) corrected beam theory initial compliance C_0 = 8 (a0 + chi h)^3 / (E11 b h^3)",
    ),
    ex(
        "solid_dcb_path_control_cases",
        1,
        "DCB specimen",
        "dissipated energy",
        Stat::Metric,
        0.1680,
        Tol::Rel(3e-2),
        "fracture energy balance G_Ic b (a_stop - a0) = 280 * 0.02 * 0.03 = 0.168 J (finite cohesive zone adds ~2.6 %)",
    ),
    ex("solid_dcb_path_control_cases", 2, "DCB specimen", "peak load", Stat::Metric, 63.0321, Tol::Rel(1e-2), "Williams (1989) corrected beam theory DCB peak load (arc length + viscosity)"),
];
