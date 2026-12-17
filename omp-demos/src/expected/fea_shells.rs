//! Expected values of the shell finite-element examples (topic "FEA shells").
use super::*;

pub const ENTRIES: &[Expected] = &[
    // --- 0.6 x 0.4 x 0.004 m aluminium cantilever plate (E = 70 GPa, nu = 0.33, rho = 2700 kg/m^3), Reissner 4-node shells:
    // Leissa clamped-free plate (a/b = 1.5, lambda_1 = 3.47): f_1 = lambda_1 / (2 pi L^2) sqrt(D / (rho h)) = 9.555 Hz (coarse mesh gives 9.458 Hz, -1.0 %).
    ex(
        "plate_modal",
        0,
        "",
        "",
        Stat::ModeFreq(0),
        9.555,
        Tol::Rel(2e-2),
        "Leissa clamped-free plate 1st bending mode",
    ),
    // --- 1.0 x 0.1 m [0/90]s carbon/epoxy laminate strip (h = 2.0 mm, AS4/3501-6), tip load chosen by CLT to give delta = 20.0 mm.
    ex(
        "fea_laminate_strip",
        0,
        "Strip",
        "tip mean displacement z",
        Stat::Final,
        -0.020,
        Tol::Rel(2e-3),
        "classical laminate theory tip deflection delta = P L^3 (D^-1)_11 / (3 b) + shear",
    ),
    ex(
        "fea_laminate_strip",
        0,
        "Support1",
        "reaction Fz",
        Stat::Final,
        0.521167,
        Tol::Rel(1e-3),
        "vertical equilibrium: clamp reaction equals applied CLT tip load",
    ),
    // --- 0.5 x 0.05 x 0.005 m orthotropic cantilever strip (Ex = 100 GPa, Ey = 10 GPa, G = 5 GPa, P = 12 N):
    // Euler-Bernoulli delta = P L^3 / (3 E I) with I = b t^3 / 12 = 5.2083e-10 m^4:
    // case 0 (0 deg, E = 100 GPa) -> 9.600 mm; case 1 (90 deg, E = 10 GPa) -> 96.00 mm; ratio = Ex / Ey = 10.0.
    ex(
        "fe_shell_orthotropic_strip_cases",
        0,
        "Strip",
        "tip mean displacement z",
        Stat::Final,
        -0.0096,
        Tol::Rel(5e-3),
        "Euler-Bernoulli tip deflection along stiff fibre direction (Ex = 100 GPa)",
    ),
    ex(
        "fe_shell_orthotropic_strip_cases",
        1,
        "Strip",
        "tip mean displacement z",
        Stat::Final,
        -0.096,
        Tol::Rel(5e-3),
        "Euler-Bernoulli tip deflection across fibres (Ey = 10 GPa)",
    ),
    ex(
        "fe_shell_orthotropic_strip_cases",
        1,
        "Strip",
        "tip mean displacement z",
        Stat::CaseRatio(0, &Stat::Final),
        10.0,
        Tol::Rel(5e-3),
        "orthotropic stiffness ratio Ex / Ey = 100 GPa / 10 GPa = 10",
    ),
    ex(
        "fe_shell_orthotropic_strip_cases",
        0,
        "Support1",
        "reaction Fz",
        Stat::Final,
        12.0,
        Tol::Rel(1e-4),
        "vertical force equilibrium: clamp reaction equals 12 N tip load",
    ),
    ex(
        "fe_shell_orthotropic_strip_cases",
        0,
        "Support1",
        "reaction Ty",
        Stat::Final,
        -6.0,
        Tol::Rel(1e-4),
        "moment equilibrium: root bending moment -P L = -12 * 0.5 = -6 N m",
    ),
    // --- 1.0 x 0.2 x 0.01 m ANCF 3443 nonlinear static cantilever (E = 100 MPa, nu = 0, P = 1 N):
    // small-deflection Euler-Bernoulli P L^3 / (3 E I) = 200 mm; geometrically exact elastica at P L^2 / (E I) = 0.6 gives -191.5 mm (10 elements give -190.0 mm).
    ex(
        "shells_ancf_3443_static",
        0,
        "Strip",
        "tip mean displacement z",
        Stat::Final,
        -0.1915,
        Tol::Rel(2e-2),
        "elastica tip deflection of nonlinear cantilever at P L^2 / (E I) = 0.6",
    ),
    ex(
        "shells_ancf_3443_static",
        0,
        "Support1",
        "reaction Fz",
        Stat::Final,
        1.0,
        Tol::Rel(1e-4),
        "vertical equilibrium: clamp reaction equals 1 N load",
    ),
    // --- 0.5 m clamped square steel plate (t = 2 mm, E = 210 GPa, nu = 0.3, rho = 7800 kg/m^3, D = 153.85 N m) hit by a 5 ms, 200 Pa pulse:
    // Leissa (1969) clamped square plate fundamental frequency f_1 = 35.99 / (2 pi a^2) sqrt(D / (rho t)) = 71.954 Hz -> period T_1 = 0.013898 s;
    // static centre deflection w_st = 0.00126 p a^4 / D = 0.10238 mm (Timoshenko & Woinowsky-Krieger), 1-DOF rectangular-pulse DAF = 2 sin(pi f_1 t_p) = 1.8094 -> w_peak = 0.1852 mm.
    ex(
        "plate_pressure",
        0,
        "Panel",
        "part mean displacement z",
        Stat::Period(0.006),
        1.0 / 71.954,
        Tol::Rel(2e-2),
        "Leissa clamped square plate fundamental period 1 / f_1 (10 x 10 Reissner mesh)",
    ),
    ex(
        "plate_pressure",
        0,
        "Panel",
        "part max displacement |u|",
        Stat::Max,
        0.0001852,
        Tol::Rel(3e-2),
        "peak centre deflection w_st * 2 sin(pi f_1 t_p) for 5 ms 200 Pa pulse",
    ),
    // --- 0.6 m square Kirchhoff BST thin shell hinged at two corners of one edge and released horizontally under gravity:
    // rigid-plate swing to opposite horizontal gives free-edge travel 2 L = 1.20 m (flexibility and damping reduce peak to 1.186 m, -1.2 %).
    ex(
        "shells_bst",
        0,
        "Sheet",
        "part max displacement |u|",
        Stat::Max,
        1.20,
        Tol::Rel(2e-2),
        "rigid-hinge free-edge swing travel 2 L = 1.20 m",
    ),
];
