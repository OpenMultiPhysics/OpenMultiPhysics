//! Expected values of the composite mechanics, homogenization, draping and cure examples (topic "Composites").
use super::*;

#[rustfmt::skip]
pub const ENTRIES: &[Expected] = &[
    // --- unidirectional glass/epoxy RVE (E_f = 72 GPa, k_f = 1 W/(m K); E_m = 3.5 GPa, k_m = 0.2 W/(m K), voxel v_f = 0.520):
    // exact Voigt rule of mixtures along fibre axis: E_1 = v_f E_f + (1 - v_f) E_m = 39.12 GPa, k_11 = v_f k_f + (1 - v_f) k_m = 0.616 W/(m K).
    // Rayleigh square-array transverse conductivity k_22 = 0.4155 W/(m K) (20^3 voxel cell within 1.5 %).
    ex("solid_rve_fibre_composite", 0, "Glass-epoxy RVE", "E1", Stat::Metric, 39.12e9, Tol::Rel(2e-3), "rule of mixtures E_1 = v_f E_f + (1 - v_f) E_m (Poisson mismatch adds +0.06 %)"),
    ex("solid_rve_fibre_composite", 0, "Glass-epoxy RVE", "k11", Stat::Metric, 0.616, Tol::Rel(1e-6), "exact parallel rule of mixtures k_11 = v_f k_f + (1 - v_f) k_m"),
    ex("solid_rve_fibre_composite", 0, "Glass-epoxy RVE", "k22", Stat::Metric, 0.4155, Tol::Rel(2e-2), "Rayleigh square-array transverse conductivity (20^3 voxels)"),
    // --- layered inclusion RVE (case 1 'Layers', voxel fraction v_f = 1/3):
    // Backus (1962) exact effective stiffness of a layered medium; k_in-plane = (1/3)*1 + (2/3)*0.2 = 0.46667 W/(m K);
    // k_normal = 1 / ((1/3)/1 + (2/3)/0.2) = 0.27273 W/(m K).
    ex("solid_rve_inclusion_geometry_cases", 1, "Glass-epoxy RVE", "max |C − C_Backus| / C11", Stat::Metric, 0.0, Tol::Abs(1e-9), "layered periodic cell reproduces Backus (1962) exact stiffness"),
    ex("solid_rve_inclusion_geometry_cases", 1, "Glass-epoxy RVE", "k11", Stat::Metric, 7.0 / 15.0, Tol::Rel(1e-6), "exact in-plane parallel conductivity v_f k_f + (1 - v_f) k_m = 7/15"),
    ex("solid_rve_inclusion_geometry_cases", 1, "Glass-epoxy RVE", "k33", Stat::Metric, 3.0 / 11.0, Tol::Rel(1e-6), "exact through-thickness series conductivity (v_f/k_f + (1 - v_f)/k_m)^-1 = 3/11"),
    // --- fishnet draping on a hemisphere (R = 100 mm): continuous Chebyshev net (Mack & Taylor 1956) satisfies (s f')' = cos f;
    // covered fraction = 1.0 and node shear angles match the Chebyshev net within 0.1 deg for K u v <= 1.2.
    ex("solid_drape_hemisphere", 0, "Dome ply", "covered surface fraction", Stat::Metric, 1.0, Tol::Abs(1e-6), "hemisphere fully covered by draped ply"),
    ex(
        "solid_drape_hemisphere",
        0,
        "Dome ply",
        "max |γ − γ_Chebyshev| (K u v ≤ 1.2)",
        Stat::Metric,
        0.0,
        Tol::Abs(0.1),
        "fishnet node shear agrees with continuous Chebyshev net on sphere (0.1 deg, as stated above)",
    ),
    // --- fishnet draping on a developable half cylinder (warp 0 deg and 90 deg): Gaussian curvature K = 0 => zero shear identically,
    // and laminate thickness remains flat (1.00 mm).
    ex("solid_drape_half_cylinder_developable_zero_shear_cases", 0, "Cylinder ply", "max shear angle", Stat::Metric, 0.0, Tol::Abs(1e-6), "developable cylinder (K = 0): zero shear at warp 0 deg"),
    ex("solid_drape_half_cylinder_developable_zero_shear_cases", 2, "Cylinder ply", "max shear angle", Stat::Metric, 0.0, Tol::Abs(1e-6), "developable cylinder (K = 0): zero shear at warp 90 deg"),
    ex(
        "solid_drape_half_cylinder_developable_zero_shear_cases",
        0,
        "Cylinder ply",
        "laminate thickness draped (most sheared)",
        Stat::Metric,
        1e-3,
        Tol::Rel(1e-6),
        "zero shear preserves flat 1.00 mm laminate thickness",
    ),
    // --- epoxy cure cycle (Kamal-Sourour + diffusion): isothermal n-th order check matches exact closed form to machine precision;
    // chemical shrinkage at full cure (v_sh = 0.06): (1 - 0.06)^(1/3) - 1 = -0.020414.
    ex("solid_cure_cycle", 0, "Isothermal check", "deviation from the closed form", Stat::Metric, 0.0, Tol::Abs(1e-12), "RK4 integration reproduces exact isothermal n-th order cure solution"),
    ex("solid_cure_cycle", 0, "Epoxy resin", "final resin modulus", Stat::Metric, 3.5e9, Tol::Rel(1e-3), "CHILE glassy modulus E_glass = 3.5 GPa at full cure"),
    // --- adiabatic epoxy cure runaway (H_r = 400 kJ/kg, c_p = 1500 J/(kg K)):
    // energy conservation: Delta T = H_r / c_p = 266.667 K independent of initial temperature T0 (330 K in case 0, 360 K in case 3).
    ex("solid_cure_adiabatic_runaway_cases", 0, "Epoxy resin", "adiabatic temperature rise", Stat::Metric, 400e3 / 1500.0, Tol::Rel(1e-4), "energy balance Delta T = H_r / c_p = 266.67 K"),
    ex("solid_cure_adiabatic_runaway_cases", 3, "Epoxy resin", "adiabatic temperature rise", Stat::Metric, 400e3 / 1500.0, Tol::Rel(1e-4), "energy balance Delta T = H_r / c_p = 266.67 K"),
    ex("solid_cure_adiabatic_runaway_cases", 3, "Epoxy resin", "energy balance (T − T0) − (H_r/c_p)(α − α0)", Stat::Metric, 0.0, Tol::Abs(1e-9), "adiabatic energy balance residual vanishes"),
    ex(
        "solid_cure_adiabatic_runaway_cases",
        3,
        "Epoxy resin",
        "temperature",
        Stat::CaseDiff(0, &Stat::Final),
        30.0,
        Tol::Rel(1e-4),
        "final temperature shift equals initial shift T0(3) - T0(0) = 360 - 330 = 30 K",
    ),
    ex("solid_cure_adiabatic_runaway_cases", 3, "Epoxy resin", "final shrinkage strain", Stat::Metric, -0.02041389, Tol::Rel(1e-4), "isotropic chemical shrinkage (1 - v_sh)^(1/3) - 1 = -2.0414 %"),
    // --- ENF mode-II delamination with dissipation arc-length control: propagation branch follows LEFM beam theory within 3 %.
    ex(
        "solid_enf_arc_length_snapback",
        0,
        "ENF specimen",
        "propagation branch: max |δ / δ_LEFM(P) − 1|",
        Stat::Metric,
        0.0,
        Tol::Abs(0.03),
        "arc-length propagation curve tracks closed-form ENF LEFM compliance",
    ),
];
