//! Expected values of the acoustics, vibro-acoustics and frequency-response examples
//! (topics "Acoustics", "Exhaust acoustics", "Vibro-acoustics" and "Frequency response").
use super::*;

#[rustfmt::skip]
pub const ENTRIES: &[Expected] = &[
    // --- 2D rectangular room (5 m x 4 m, rigid walls, c_0 = 343 m/s), Helmholtz eigenproblem:
    // f_{m,n} = (c_0 / 2) sqrt((m / 5)^2 + (n / 4)^2) -> (0,0) = 0, (1,0) = 34.300, (0,1) = 42.875,
    // (1,1) = 54.9068, (2,0) = 68.600, (2,1) = 80.8964 Hz.
    ex("pde_room_modes_2d", 0, "Room", "f 2", Stat::Metric, 34.3000, Tol::Rel(1e-4), "room mode (1,0): c_0 / (2 L_x) = 343 / 10"),
    ex("pde_room_modes_2d", 0, "Room", "f 3", Stat::Metric, 42.8750, Tol::Rel(1e-4), "room mode (0,1): c_0 / (2 L_y) = 343 / 8"),
    ex("pde_room_modes_2d", 0, "Room", "f 4", Stat::Metric, 54.9068, Tol::Rel(1e-4), "room mode (1,1): (c_0 / 2) sqrt(1/25 + 1/16)"),
    ex("pde_room_modes_2d", 0, "Room", "f 5", Stat::Metric, 68.6000, Tol::Rel(1e-4), "room mode (2,0): c_0 / L_x"),
    ex("pde_room_modes_2d", 0, "Room", "f 6", Stat::Metric, 80.8964, Tol::Rel(2e-4), "room mode (2,1): (c_0 / 2) sqrt(4/25 + 1/16)"),
    // --- 1D plane-wave expansion chamber (m = A_2 / A_1 = (120 / 40)^2 = 9, L = 0.3 m, c = 343.24 m/s):
    // Munjal / Kinsler: TL(f) = 10 log10(1 + 1/4 (m - 1/m)^2 sin^2(k L)):
    // peak TL = 10 log10(1 + (9 - 1/9)^2 / 4) = 13.1708 dB at odd multiples of c / (4 L) = 286.03 Hz (5th: 1430.2 Hz);
    // passband zero TL = 0 dB at c / (2 L) = 572.07 Hz.
    ex("ac1d_expansion_chamber_tl", 0, "Source", "peak transmission loss", Stat::Metric, 13.17082, Tol::Rel(1e-3), "plane-wave expansion chamber 10 log10(1 + 1/4 (m - 1/m)^2) for m = 9"),
    ex("ac1d_expansion_chamber_tl", 0, "Source", "frequency of peak transmission loss", Stat::Metric, 5.0 * 343.24 / (4.0 * 0.3), Tol::Rel(5e-3), "5th quarter-wave peak 5 c / (4 L) = 1430.2 Hz"),
    ex_curve("ac1d_expansion_chamber_tl", 0, "Source", "transmission loss", Stat::At(343.24 / (4.0 * 0.3)), 13.17082, Tol::Rel(5e-3), "1st peak TL at c / (4 L) = 286.0 Hz"),
    ex_curve("ac1d_expansion_chamber_tl", 0, "Source", "transmission loss", Stat::At(343.24 / (2.0 * 0.3)), 0.0, Tol::Abs(0.1), "half-wave passband zero TL = 0 dB at c / (2 L) = 572.1 Hz"),
    // --- side-branch resonators (air c = 343.24 m/s): closed quarter-wave tube L = 0.25 m peaks at f = c / (4 L) = 343.24 Hz.
    ex(
        "ac1d_side_branch_resonators",
        0,
        "Source",
        "frequency of peak transmission loss",
        Stat::Metric,
        343.24 / (4.0 * 0.25),
        Tol::Rel(5e-3),
        "quarter-wave side-branch resonance c / (4 L) = 343.24 Hz",
    ),
    // --- baffled circular piston (a = 50 mm, v_n = 1 m/s) Rayleigh integral:
    // rms velocity = 1 / sqrt(2) = 0.70711 m/s; at high k a -> radiation efficiency approaches 1.0;
    // at 50 Hz (k a = 0.04577): low-frequency radiation efficiency sigma = (k a)^2 / 2 = 0.001047.
    ex_spec("ac1d_baffled_radiation", 0, "Piston", "surface velocity (rms)", Stat::At(50.0), std::f64::consts::FRAC_1_SQRT_2, Tol::Rel(1e-3), "uniform harmonic piston rms velocity 1 / sqrt(2)"),
    ex_spec("ac1d_baffled_radiation", 0, "Piston", "radiation efficiency", Stat::At(50.0), 0.00104716, Tol::Rel(5e-2), "Rayleigh low-frequency baffled piston sigma = (k a)^2 / 2"),
    // --- simply supported aluminium panel (0.5 x 0.4 x 0.001 m, E = 70 GPa, nu = 0.3, rho = 2700 kg/m^3) over air cavity:
    // Kirchhoff plate modes f_{m,n} = (pi / 2) sqrt(D / (rho h)) ((m/a)^2 + (n/b)^2): (1,1) = 24.808 Hz, (2,1) = 53.853 Hz, (1,2) = 70.190 Hz.
    ex("vac_plate_cavity", 0, "", "", Stat::ModeFreq(0), 24.8084, Tol::Rel(1e-2), "simply supported plate (1,1) bending mode"),
    ex("vac_plate_cavity", 0, "", "", Stat::ModeFreq(1), 53.8525, Tol::Rel(1e-2), "simply supported plate (2,1) bending mode"),
    ex("vac_plate_cavity", 0, "", "", Stat::ModeFreq(2), 70.1897, Tol::Rel(1e-2), "simply supported plate (1,2) bending mode"),
    // --- tuned vibration absorber (machine 100 kg on k_1 = 400 kN/m, c_1 = 200 N s/m; absorber 5 kg on k_2 = 20 kN/m, c_2 = 5 N s/m):
    // exact damped 2-DOF Den Hartog response at f_0 = sqrt(k_2 / m_2) / (2 pi) = 10.06584 Hz:
    // |X_1(f_0)| = |F_0 Z_22 / (Z_11 Z_22 - Z_12^2)| = 7.8265e-5 m (absorber damping c_2 = 5 N s/m lifts the notch above zero;
    // 3 % tolerance covers linear interpolation across the 400-point frequency sweep at the sharp notch).
    ex_spec(
        "vibration_absorber",
        0,
        "Machine",
        "position z amplitude",
        Stat::At(10.06584),
        7.82646e-5,
        Tol::Rel(3e-2),
        "damped Den Hartog 2-DOF anti-resonance amplitude at 10.066 Hz (c_2 = 5 N s/m)",
    ),
    // --- X-band WR-90 rectangular waveguide (broad wall a = 22.86 mm, lossless dielectric slab eps_r = 4.0):
    // TE10 cutoff f_c = c_0 / (2 a) = 6.55714 GHz; lossless passivity |S11|^2 + |S21|^2 = 1.0.
    ex("rf_wr90_waveguide_pml_sparams", 0, "WR90_Waveguide", "cutoff frequency", Stat::Metric, 299792458.0 / (2.0 * 22.86e-3), Tol::Rel(1e-5), "WR-90 TE10 cutoff f_c = c_0 / (2 a)"),
    ex("rf_wr90_waveguide_pml_sparams", 0, "WR90_Waveguide", "mid-band passivity |S11|^2+|S21|^2", Stat::Metric, 1.0, Tol::Rel(5e-3), "lossless waveguide energy conservation |S11|^2 + |S21|^2 = 1"),
    // --- closed-closed 1 m air organ pipe (20 C, c = 343.2 m/s): midpoint x = 0.5 m is a pressure node of the fundamental;
    // fundamental period T_1 = 2 L / c = 5.827 ms (oscillating freely after the 3-cycle burst ends ~18 ms).
    ex("gas_organ_pipe", 0, "Pipe", "pressure a", Stat::Period(0.025), 2.0 / 343.24, Tol::Rel(2e-2), "closed-closed pipe fundamental period T_1 = 2 L / c = 5.83 ms"),
    // --- 1 m, 40 mm tube (a = 20 mm, 20 C air: c = 343.24 m/s, rho = 1.2041 kg/m^3, Z_0 = rho c / S = 3.2889e5 Pa s/m^3)
    // with six terminations (1 Hz sweep 20..400 Hz): anechoic Z_in = Z_0; quarter-wave peaks (phase CrossDown(0))
    // at c / (4 L) = 85.81 Hz (pressure release), c / (4 (L + 0.8216 a)) = 84.42 Hz (flanged),
    // c / (4 (L + 0.6133 a)) = 84.77 Hz (unflanged, Levine & Schwinger 1948); rigid wall half-wave pole at c / (2 L) = 171.62 Hz;
    // prescribed impedance zeta = 2 swings between Z_0 / 2 and 2 Z_0. 0.6 Hz tolerance covers the 1 Hz frequency grid.
    ex_curve(
        "ac1d_duct_terminations_input_impedance",
        0,
        "Source",
        "input impedance",
        Stat::At(100.0),
        3.28890e5,
        Tol::Rel(1e-3),
        "anechoic termination: flat characteristic impedance Z_0 = rho c / S",
    ),
    ex_curve("ac1d_duct_terminations_input_impedance", 1, "Source", "input impedance phase", Stat::CrossDown(0.0), 84.423, Tol::Abs(0.6), "flanged open end quarter-wave pole c / (4 (L + 0.8216 a))"),
    ex_curve(
        "ac1d_duct_terminations_input_impedance",
        2,
        "Source",
        "input impedance phase",
        Stat::CrossDown(0.0),
        84.770,
        Tol::Abs(0.6),
        "unflanged open end quarter-wave pole c / (4 (L + 0.6133 a)), Levine & Schwinger (1948)",
    ),
    ex_curve("ac1d_duct_terminations_input_impedance", 3, "Source", "input impedance phase", Stat::CrossDown(0.0), 171.620, Tol::Abs(0.6), "rigid closed end half-wave pole c / (2 L)"),
    ex_curve("ac1d_duct_terminations_input_impedance", 4, "Source", "input impedance phase", Stat::CrossDown(0.0), 85.810, Tol::Abs(0.6), "ideal pressure-release quarter-wave pole c / (4 L)"),
    ex_curve("ac1d_duct_terminations_input_impedance", 5, "Source", "input impedance", Stat::Max, 2.0 * 3.28890e5, Tol::Rel(2e-3), "prescribed impedance zeta = 2: standing-wave maximum 2 Z_0"),
    ex_curve("ac1d_duct_terminations_input_impedance", 5, "Source", "input impedance", Stat::Min, 0.5 * 3.28890e5, Tol::Rel(2e-3), "prescribed impedance zeta = 2: standing-wave minimum Z_0 / 2"),
    // --- 5 m rectangular duct (50 x 20 mm, r_h = 2 A / P = 14.286 mm, 20 C air) with matched ends:
    // lossless TL = 0 dB; Kirchhoff (1868) / Stinson (1991) wide-duct attenuation TL = 8.6859 alpha L with
    // alpha = (1 / (r_h c)) sqrt(nu w / 2) (1 + (gamma - 1) / sqrt(Pr)) -> 1.422 / 2.011 / 2.844 / 4.022 / 4.926 dB.
    ex_curve("ac1d_rectangular_duct_viscothermal_losses_cases", 0, "Source", "transmission loss", Stat::MaxAbs, 0.0, Tol::Abs(1e-9), "lossless matched rectangular duct has zero transmission loss"),
    ex_curve(
        "ac1d_rectangular_duct_viscothermal_losses_cases",
        1,
        "Source",
        "transmission loss",
        Stat::At(250.0),
        1.4219,
        Tol::Rel(1e-3),
        "Kirchhoff boundary-layer attenuation TL = 8.686 alpha L at 250 Hz",
    ),
    ex_curve(
        "ac1d_rectangular_duct_viscothermal_losses_cases",
        1,
        "Source",
        "transmission loss",
        Stat::At(500.0),
        2.0109,
        Tol::Rel(1e-3),
        "Kirchhoff boundary-layer attenuation TL = 8.686 alpha L at 500 Hz",
    ),
    ex_curve(
        "ac1d_rectangular_duct_viscothermal_losses_cases",
        1,
        "Source",
        "transmission loss",
        Stat::At(1000.0),
        2.8438,
        Tol::Rel(1e-3),
        "Kirchhoff boundary-layer attenuation TL = 8.686 alpha L at 1000 Hz",
    ),
    ex_curve(
        "ac1d_rectangular_duct_viscothermal_losses_cases",
        1,
        "Source",
        "transmission loss",
        Stat::At(2000.0),
        4.0218,
        Tol::Rel(1e-3),
        "Kirchhoff boundary-layer attenuation TL = 8.686 alpha L at 2000 Hz",
    ),
    ex_curve(
        "ac1d_rectangular_duct_viscothermal_losses_cases",
        1,
        "Source",
        "transmission loss",
        Stat::At(3000.0),
        4.9257,
        Tol::Rel(1e-3),
        "Kirchhoff boundary-layer attenuation TL = 8.686 alpha L at 3000 Hz",
    ),
    // --- 0.5 m narrow conical transition (1 mm to 2 mm bore, 24-step staircase, 20 C air):
    // extra loss (lossy minus lossless case 0) vs WKB integral 8.686 int Im(k(r(x))) dx:
    // Kirchhoff closed form 8.686 B L ln(r2/r1)/(r2 - r1); LNS via Zwikker-Kosten / Stinson Bessel wavenumber;
    // 2.5 % tolerance covers the 24-step staircase discretization and weak internal reflections.
    ex_curve(
        "ac1d_conical_transition_viscothermal_losses_cases",
        1,
        "Source",
        "transmission loss",
        Stat::CaseDiff(0, &Stat::At(250.0)),
        2.8160,
        Tol::Rel(2.5e-2),
        "WKB Kirchhoff attenuation integral along 1..2 mm cone at 250 Hz",
    ),
    ex_curve(
        "ac1d_conical_transition_viscothermal_losses_cases",
        1,
        "Source",
        "transmission loss",
        Stat::CaseDiff(0, &Stat::At(500.0)),
        3.9824,
        Tol::Rel(2.5e-2),
        "WKB Kirchhoff attenuation integral along 1..2 mm cone at 500 Hz",
    ),
    ex_curve(
        "ac1d_conical_transition_viscothermal_losses_cases",
        1,
        "Source",
        "transmission loss",
        Stat::CaseDiff(0, &Stat::At(1000.0)),
        5.6320,
        Tol::Rel(2.5e-2),
        "WKB Kirchhoff attenuation integral along 1..2 mm cone at 1000 Hz",
    ),
    ex_curve(
        "ac1d_conical_transition_viscothermal_losses_cases",
        1,
        "Source",
        "transmission loss",
        Stat::CaseDiff(0, &Stat::At(3000.0)),
        9.7549,
        Tol::Rel(2.5e-2),
        "WKB Kirchhoff attenuation integral along 1..2 mm cone at 3000 Hz",
    ),
    ex_curve(
        "ac1d_conical_transition_viscothermal_losses_cases",
        2,
        "Source",
        "transmission loss",
        Stat::CaseDiff(0, &Stat::At(250.0)),
        3.2722,
        Tol::Rel(2.5e-2),
        "WKB LNS (Zwikker-Kosten / Stinson) attenuation integral at 250 Hz",
    ),
    ex_curve(
        "ac1d_conical_transition_viscothermal_losses_cases",
        2,
        "Source",
        "transmission loss",
        Stat::CaseDiff(0, &Stat::At(500.0)),
        4.4259,
        Tol::Rel(2.5e-2),
        "WKB LNS (Zwikker-Kosten / Stinson) attenuation integral at 500 Hz",
    ),
    ex_curve(
        "ac1d_conical_transition_viscothermal_losses_cases",
        2,
        "Source",
        "transmission loss",
        Stat::CaseDiff(0, &Stat::At(750.0)),
        5.3153,
        Tol::Rel(2.5e-2),
        "WKB LNS (Zwikker-Kosten / Stinson) attenuation integral at 750 Hz",
    ),
    ex_curve(
        "ac1d_conical_transition_viscothermal_losses_cases",
        2,
        "Source",
        "transmission loss",
        Stat::CaseDiff(0, &Stat::At(1000.0)),
        6.0665,
        Tol::Rel(2.5e-2),
        "WKB LNS (Zwikker-Kosten / Stinson) attenuation integral at 1000 Hz",
    ),
    // --- 20 mm, 0.25 m side tube on a 40 mm duct (S_b / S_m = 1/4, 20 C air, 1 Hz sweep):
    // open flanged branch with exact baffled-piston radiation impedance Z_rad = (rho c / S_b)(R_1(2ka) + j X_1(2ka))
    // peaks at 664.1 Hz (25.17 dB), 1329.1 Hz (14.71 dB), and 1995.6 Hz (9.79 dB); 1.5 Hz covers the 1 Hz grid.
    ex(
        "ac1d_open_flanged_side_tube_cases",
        1,
        "Source",
        "frequency of peak transmission loss",
        Stat::Metric,
        664.10,
        Tol::Abs(1.5),
        "first half-wave open-flanged side-branch resonance (baffled-piston radiation impedance)",
    ),
    ex(
        "ac1d_open_flanged_side_tube_cases",
        1,
        "Source",
        "peak transmission loss",
        Stat::Metric,
        25.1715,
        Tol::Rel(5e-3),
        "radiation-resistance-limited peak TL at the 1st open-flanged side-branch mode",
    ),
    ex_curve(
        "ac1d_open_flanged_side_tube_cases",
        1,
        "Source",
        "transmission loss",
        Stat::At(1329.0),
        14.7148,
        Tol::Rel(5e-3),
        "2nd open-flanged side-branch peak TL (exact Bessel-Struve transfer matrix)",
    ),
    ex_curve(
        "ac1d_open_flanged_side_tube_cases",
        1,
        "Source",
        "transmission loss",
        Stat::At(1996.0),
        9.7926,
        Tol::Rel(5e-3),
        "3rd open-flanged side-branch peak TL (exact Bessel-Struve transfer matrix)",
    ),
    // --- 2D rigid circular cylinder scattering of a unit plane wave (a = 0.5 m, rho = 1.225 kg/m^3, c = 340 m/s):
    // exact modal series p = sum eps_n i^n [J_n(kr) - J_n'(ka)/H_n^(1)'(ka) H_n^(1)(kr)] cos(n theta)
    // (Morse & Ingard, Theoretical Acoustics, sec. 8.2), SPL re 20 uPa rms at illuminated (-1, 0, 0) and shadow (1, 0, 0).
    ex_spec("wbm_cyl_rigid", 0, "Acoustics", "SPL at (-1, 0, 0)", Stat::At(20.0), 91.3621, Tol::Abs(0.01), "rigid cylinder modal series SPL at (-1, 0, 0), 20 Hz"),
    ex_spec("wbm_cyl_rigid", 0, "Acoustics", "SPL at (-1, 0, 0)", Stat::At(216.0), 86.5439, Tol::Abs(0.01), "rigid cylinder modal series SPL at (-1, 0, 0), 216 Hz"),
    ex_spec("wbm_cyl_rigid", 0, "Acoustics", "SPL at (-1, 0, 0)", Stat::At(412.0), 93.4847, Tol::Abs(0.01), "rigid cylinder modal series SPL at (-1, 0, 0), 412 Hz"),
    ex_spec("wbm_cyl_rigid", 0, "Acoustics", "SPL at (-1, 0, 0)", Stat::At(608.0), 92.6320, Tol::Abs(0.01), "rigid cylinder modal series SPL at (-1, 0, 0), 608 Hz"),
    ex_spec("wbm_cyl_rigid", 0, "Acoustics", "SPL at (-1, 0, 0)", Stat::At(804.0), 89.2078, Tol::Abs(0.01), "rigid cylinder modal series SPL at (-1, 0, 0), 804 Hz"),
    ex_spec("wbm_cyl_rigid", 0, "Acoustics", "SPL at (-1, 0, 0)", Stat::At(1000.0), 94.6836, Tol::Abs(0.01), "rigid cylinder modal series SPL at (-1, 0, 0), 1000 Hz"),
    ex_spec("wbm_cyl_rigid", 0, "Acoustics", "SPL at (1, 0, 0)", Stat::At(20.0), 90.9838, Tol::Abs(0.01), "rigid cylinder modal series SPL at (1, 0, 0), 20 Hz"),
    ex_spec("wbm_cyl_rigid", 0, "Acoustics", "SPL at (1, 0, 0)", Stat::At(216.0), 89.1865, Tol::Abs(0.01), "rigid cylinder modal series SPL at (1, 0, 0), 216 Hz"),
    ex_spec("wbm_cyl_rigid", 0, "Acoustics", "SPL at (1, 0, 0)", Stat::At(412.0), 87.6552, Tol::Abs(0.01), "rigid cylinder modal series SPL at (1, 0, 0), 412 Hz"),
    ex_spec("wbm_cyl_rigid", 0, "Acoustics", "SPL at (1, 0, 0)", Stat::At(608.0), 86.5198, Tol::Abs(0.01), "rigid cylinder modal series SPL at (1, 0, 0), 608 Hz"),
    ex_spec("wbm_cyl_rigid", 0, "Acoustics", "SPL at (1, 0, 0)", Stat::At(804.0), 85.6092, Tol::Abs(0.01), "rigid cylinder modal series SPL at (1, 0, 0), 804 Hz"),
    ex_spec("wbm_cyl_rigid", 0, "Acoustics", "SPL at (1, 0, 0)", Stat::At(1000.0), 84.8444, Tol::Abs(0.01), "rigid cylinder modal series SPL at (1, 0, 0), 1000 Hz"),
    // --- 3D rigid sphere scattering of a unit plane wave (a = 0.5 m, c = 340 m/s):
    // exact Rayleigh spherical-wave series p = sum (2n + 1) i^n [j_n(kr) - j_n'(ka)/h_n^(1)'(ka) h_n^(1)(kr)] P_n(cos theta).
    ex_spec("wbm_sphere_rigid", 0, "Acoustics", "SPL at (-1, 0, 0)", Stat::At(20.0), 91.0081, Tol::Abs(0.01), "rigid sphere modal series SPL at (-1, 0, 0), 20 Hz"),
    ex_spec("wbm_sphere_rigid", 0, "Acoustics", "SPL at (-1, 0, 0)", Stat::At(176.0), 89.1386, Tol::Abs(0.01), "rigid sphere modal series SPL at (-1, 0, 0), 176 Hz"),
    ex_spec("wbm_sphere_rigid", 0, "Acoustics", "SPL at (-1, 0, 0)", Stat::At(332.0), 92.8678, Tol::Abs(0.01), "rigid sphere modal series SPL at (-1, 0, 0), 332 Hz"),
    ex_spec("wbm_sphere_rigid", 0, "Acoustics", "SPL at (-1, 0, 0)", Stat::At(488.0), 88.9149, Tol::Abs(0.01), "rigid sphere modal series SPL at (-1, 0, 0), 488 Hz"),
    ex_spec("wbm_sphere_rigid", 0, "Acoustics", "SPL at (-1, 0, 0)", Stat::At(644.0), 92.7832, Tol::Abs(0.01), "rigid sphere modal series SPL at (-1, 0, 0), 644 Hz"),
    ex_spec("wbm_sphere_rigid", 0, "Acoustics", "SPL at (-1, 0, 0)", Stat::At(800.0), 90.1260, Tol::Abs(0.01), "rigid sphere modal series SPL at (-1, 0, 0), 800 Hz"),
    ex_spec("wbm_sphere_rigid", 0, "Acoustics", "SPL at (1, 0, 0)", Stat::At(20.0), 90.9883, Tol::Abs(0.01), "rigid sphere modal series SPL at (1, 0, 0), 20 Hz"),
    ex_spec("wbm_sphere_rigid", 0, "Acoustics", "SPL at (1, 0, 0)", Stat::At(176.0), 91.8678, Tol::Abs(0.01), "rigid sphere modal series SPL at (1, 0, 0), 176 Hz"),
    ex_spec("wbm_sphere_rigid", 0, "Acoustics", "SPL at (1, 0, 0)", Stat::At(332.0), 92.4509, Tol::Abs(0.01), "rigid sphere modal series SPL at (1, 0, 0), 332 Hz"),
    ex_spec("wbm_sphere_rigid", 0, "Acoustics", "SPL at (1, 0, 0)", Stat::At(488.0), 92.7816, Tol::Abs(0.01), "rigid sphere modal series SPL at (1, 0, 0), 488 Hz"),
    ex_spec("wbm_sphere_rigid", 0, "Acoustics", "SPL at (1, 0, 0)", Stat::At(644.0), 92.9972, Tol::Abs(0.01), "rigid sphere modal series SPL at (1, 0, 0), 644 Hz"),
    ex_spec("wbm_sphere_rigid", 0, "Acoustics", "SPL at (1, 0, 0)", Stat::At(800.0), 93.1418, Tol::Abs(0.01), "rigid sphere modal series SPL at (1, 0, 0), 800 Hz"),
    // --- 2D cylinder scattering across boundary conditions (case 0 Rigid, case 1 Sound-soft, case 2 Absorbing rho c):
    // exact modal series (Morse & Ingard, sec. 8.2) at 412 Hz and 1000 Hz.
    ex_spec("wbm_cylinder_boundary_conditions_cases", 0, "Acoustics", "SPL at (-1, 0, 0)", Stat::At(1000.0), 94.6836, Tol::Abs(0.01), "rigid cylinder modal series SPL at (-1, 0, 0), 1000 Hz"),
    ex_spec("wbm_cylinder_boundary_conditions_cases", 0, "Acoustics", "SPL at (1, 0, 0)", Stat::At(1000.0), 84.8444, Tol::Abs(0.01), "rigid cylinder modal series SPL at (1, 0, 0), 1000 Hz"),
    ex_spec("wbm_cylinder_boundary_conditions_cases", 1, "Acoustics", "SPL at (-1, 0, 0)", Stat::At(412.0), 91.4994, Tol::Abs(0.01), "sound-soft cylinder modal series SPL at (-1, 0, 0), 412 Hz"),
    ex_spec("wbm_cylinder_boundary_conditions_cases", 1, "Acoustics", "SPL at (1, 0, 0)", Stat::At(412.0), 73.7730, Tol::Abs(0.01), "sound-soft cylinder modal series SPL at (1, 0, 0), 412 Hz"),
    ex_spec("wbm_cylinder_boundary_conditions_cases", 1, "Acoustics", "SPL at (-1, 0, 0)", Stat::At(1000.0), 84.8509, Tol::Abs(0.01), "sound-soft cylinder modal series SPL at (-1, 0, 0), 1000 Hz"),
    ex_spec("wbm_cylinder_boundary_conditions_cases", 1, "Acoustics", "SPL at (1, 0, 0)", Stat::At(1000.0), 69.6120, Tol::Abs(0.01), "sound-soft cylinder modal series SPL at (1, 0, 0), 1000 Hz"),
    ex_spec(
        "wbm_cylinder_boundary_conditions_cases",
        2,
        "Acoustics",
        "SPL at (-1, 0, 0)",
        Stat::At(412.0),
        91.0679,
        Tol::Abs(0.01),
        "absorbing (rho c) cylinder modal series SPL at (-1, 0, 0), 412 Hz",
    ),
    ex_spec("wbm_cylinder_boundary_conditions_cases", 2, "Acoustics", "SPL at (1, 0, 0)", Stat::At(412.0), 79.9467, Tol::Abs(0.01), "absorbing (rho c) cylinder modal series SPL at (1, 0, 0), 412 Hz"),
    ex_spec(
        "wbm_cylinder_boundary_conditions_cases",
        2,
        "Acoustics",
        "SPL at (-1, 0, 0)",
        Stat::At(1000.0),
        90.9516,
        Tol::Abs(0.01),
        "absorbing (rho c) cylinder modal series SPL at (-1, 0, 0), 1000 Hz",
    ),
    ex_spec(
        "wbm_cylinder_boundary_conditions_cases",
        2,
        "Acoustics",
        "SPL at (1, 0, 0)",
        Stat::At(1000.0),
        74.9911,
        Tol::Abs(0.01),
        "absorbing (rho c) cylinder modal series SPL at (1, 0, 0), 1000 Hz",
    ),
    // --- 2D pulsating circular cylinder (a = 0.3 m, v_n = 1 mm/s, rho = 1.225 kg/m^3, c = 340 m/s):
    // exact Hankel radiation field |p(r)| = rho c v_n |H_0^(1)(kr)| / |H_1^(1)(ka)| at r = 1.0 m.
    ex_spec("wbm_pulsating_cyl", 0, "Acoustics", "SPL at (1, 0, 0)", Stat::At(20.0), 69.4044, Tol::Abs(0.005), "pulsating cylinder exact Hankel field |p| = rho c v |H_0(kr)| / |H_1(ka)|, 20 Hz"),
    ex_spec("wbm_pulsating_cyl", 0, "Acoustics", "SPL at (1, 0, 0)", Stat::At(216.0), 77.3242, Tol::Abs(0.005), "pulsating cylinder exact Hankel field, 216 Hz"),
    ex_spec("wbm_pulsating_cyl", 0, "Acoustics", "SPL at (1, 0, 0)", Stat::At(412.0), 77.8554, Tol::Abs(0.005), "pulsating cylinder exact Hankel field, 412 Hz"),
    ex_spec("wbm_pulsating_cyl", 0, "Acoustics", "SPL at (1, 0, 0)", Stat::At(608.0), 77.9962, Tol::Abs(0.005), "pulsating cylinder exact Hankel field, 608 Hz"),
    ex_spec("wbm_pulsating_cyl", 0, "Acoustics", "SPL at (1, 0, 0)", Stat::At(804.0), 78.0522, Tol::Abs(0.005), "pulsating cylinder exact Hankel field, 804 Hz"),
    ex_spec("wbm_pulsating_cyl", 0, "Acoustics", "SPL at (1, 0, 0)", Stat::At(1000.0), 78.0798, Tol::Abs(0.005), "pulsating cylinder exact Hankel field, 1000 Hz"),
    // --- 2D anechoic duct (v_n = 1 mm/s, rho = 1.225 kg/m^3, c = 340 m/s):
    // pure travelling plane wave |p| = rho c v = 0.4165 Pa -> SPL = 20 log10(0.4165 / (sqrt(2) * 20e-6)) = 83.3614 dB.
    ex_spec("wbm_duct2d", 0, "Acoustics", "SPL at (1.5, 0.15, 0)", Stat::At(20.0), 83.3614, Tol::Abs(0.005), "anechoic duct travelling plane wave |p| = rho c v = 0.4165 Pa, 20 Hz"),
    ex_spec("wbm_duct2d", 0, "Acoustics", "SPL at (1.5, 0.15, 0)", Stat::At(1000.0), 83.3614, Tol::Abs(0.005), "anechoic duct travelling plane wave |p| = rho c v = 0.4165 Pa, 1000 Hz"),
    // --- free 0.3 x 0.2 x 0.01 m aluminium shell plate (1.62 kg) driven at 10 N, 120 Hz, baffled Rayleigh radiation (20 C air):
    // rigid-piston velocity v = F / (m w) = 8.187 mm/s; double Rayleigh integral gives Lw = 75.755 dB (re 1 pW),
    // on-axis SPL = 73.829 dB (0.5 m) and 67.945 dB (1.0 m), radiation efficiency sigma = 0.04528 / 0.17194 / 0.55995 / 1.05356
    // at 120 / 240 / 480 / 960 Hz (0.1 dB covers 0.4 % FE elasticity and finite Hann-window leakage).
    ex_spec("rayl_fe_shell_plate_radiation", 0, "Radiator", "sound power level", Stat::At(120.0), 75.7554, Tol::Abs(0.1), "baffled rectangular piston Rayleigh sound power level at 120 Hz"),
    ex_spec("rayl_fe_shell_plate_radiation", 0, "Radiator", "SPL at point 1", Stat::At(120.0), 73.8293, Tol::Abs(0.1), "baffled rectangular piston Rayleigh on-axis SPL at z = 0.5 m, 120 Hz"),
    ex_spec("rayl_fe_shell_plate_radiation", 0, "Radiator", "SPL at point 2", Stat::At(120.0), 67.9446, Tol::Abs(0.1), "baffled rectangular piston Rayleigh on-axis SPL at z = 1.0 m, 120 Hz"),
    ex_spec(
        "rayl_fe_shell_plate_radiation",
        0,
        "Radiator",
        "radiation efficiency",
        Stat::At(120.0),
        0.04528,
        Tol::Rel(1e-2),
        "double Rayleigh integral radiation efficiency of 0.3 x 0.2 m piston at 120 Hz",
    ),
    ex_spec(
        "rayl_fe_shell_plate_radiation",
        0,
        "Radiator",
        "radiation efficiency",
        Stat::At(240.0),
        0.17194,
        Tol::Rel(1e-2),
        "double Rayleigh integral radiation efficiency of 0.3 x 0.2 m piston at 240 Hz",
    ),
    ex_spec(
        "rayl_fe_shell_plate_radiation",
        0,
        "Radiator",
        "radiation efficiency",
        Stat::At(480.0),
        0.55995,
        Tol::Rel(1e-2),
        "double Rayleigh integral radiation efficiency of 0.3 x 0.2 m piston at 480 Hz",
    ),
    ex_spec(
        "rayl_fe_shell_plate_radiation",
        0,
        "Radiator",
        "radiation efficiency",
        Stat::At(960.0),
        1.05356,
        Tol::Rel(1e-2),
        "double Rayleigh integral radiation efficiency of 0.3 x 0.2 m piston at 960 Hz",
    ),
    // --- plate-backed air cavity (0.5 x 0.4 x 0.1 m, c = 343 m/s) across P2/P1 elements and rigid/impedance walls:
    // rigid-wall box modes c/2 sqrt((l/Lx)^2 + (m/Ly)^2 + (n/Lz)^2) = 343.00, 428.75, 549.07 Hz;
    // coupled plate-cavity modes of Dowell, Gorman & Smith (1977, J. Sound Vib. 52:519): 51.68, 68.14, 82.86, 97.32, 112.17 Hz;
    // P1 and P2 coupled modes agree within 1 %; relative power balance closes to machine precision (< 1e-11) in all 4 cases.
    ex(
        "vac_plate_cavity_walls_elements_cases",
        0,
        "Air cavity",
        "cavity f 2 (rigid walls)",
        Stat::Metric,
        343.000,
        Tol::Rel(1e-3),
        "rigid-wall cavity mode (1,0,0): c / (2 L_x) = 343.0 Hz (P2 Tet10)",
    ),
    ex(
        "vac_plate_cavity_walls_elements_cases",
        0,
        "Air cavity",
        "cavity f 3 (rigid walls)",
        Stat::Metric,
        428.750,
        Tol::Rel(1e-3),
        "rigid-wall cavity mode (0,1,0): c / (2 L_y) = 428.75 Hz (P2 Tet10)",
    ),
    ex(
        "vac_plate_cavity_walls_elements_cases",
        0,
        "Air cavity",
        "cavity f 4 (rigid walls)",
        Stat::Metric,
        549.068,
        Tol::Rel(1e-3),
        "rigid-wall cavity mode (1,1,0): (c / 2) sqrt(1/0.25 + 1/0.16) (P2 Tet10)",
    ),
    ex("vac_plate_cavity_walls_elements_cases", 0, "Air cavity", "coupled f 1", Stat::Metric, 51.68, Tol::Rel(1e-2), "coupled plate-cavity mode 1, Dowell, Gorman & Smith (1977)"),
    ex("vac_plate_cavity_walls_elements_cases", 0, "Air cavity", "coupled f 2", Stat::Metric, 68.14, Tol::Rel(1e-2), "coupled plate-cavity mode 2, Dowell, Gorman & Smith (1977)"),
    ex("vac_plate_cavity_walls_elements_cases", 0, "Air cavity", "coupled f 3", Stat::Metric, 82.86, Tol::Rel(1e-2), "coupled plate-cavity mode 3, Dowell, Gorman & Smith (1977)"),
    ex("vac_plate_cavity_walls_elements_cases", 0, "Air cavity", "coupled f 4", Stat::Metric, 97.32, Tol::Rel(1e-2), "coupled plate-cavity mode 4, Dowell, Gorman & Smith (1977)"),
    ex("vac_plate_cavity_walls_elements_cases", 0, "Air cavity", "coupled f 5", Stat::Metric, 112.17, Tol::Rel(1e-2), "coupled plate-cavity mode 5, Dowell, Gorman & Smith (1977)"),
    ex("vac_plate_cavity_walls_elements_cases", 1, "Air cavity", "coupled f 1", Stat::CaseRatio(0, &Stat::Metric), 1.0, Tol::Rel(1e-2), "P1 Tet4 and P2 Tet10 coupled mode 1 agree within 1 %"),
    ex("vac_plate_cavity_walls_elements_cases", 1, "Air cavity", "coupled f 5", Stat::CaseRatio(0, &Stat::Metric), 1.0, Tol::Rel(1e-2), "P1 Tet4 and P2 Tet10 coupled mode 5 agree within 1 %"),
    ex("vac_plate_cavity_walls_elements_cases", 0, "Air cavity", "power balance error (relative)", Stat::Metric, 0.0, Tol::Abs(1e-11), "vibroacoustic power conservation (P2, rigid walls)"),
    ex("vac_plate_cavity_walls_elements_cases", 1, "Air cavity", "power balance error (relative)", Stat::Metric, 0.0, Tol::Abs(1e-11), "vibroacoustic power conservation (P1, rigid walls)"),
    ex("vac_plate_cavity_walls_elements_cases", 2, "Air cavity", "power balance error (relative)", Stat::Metric, 0.0, Tol::Abs(1e-11), "vibroacoustic power conservation (P2, impedance walls)"),
    ex("vac_plate_cavity_walls_elements_cases", 3, "Air cavity", "power balance error (relative)", Stat::Metric, 0.0, Tol::Abs(1e-11), "vibroacoustic power conservation (P1, impedance walls)"),
    // --- floating half-submerged TDPF sphere (R = 5 m, m = 261.8 t, equilibrium CoM z = -2 m):
    // case 0 still water (RIRF convolution) settles to hydrostatic equilibrium z = -2.0 m (2 mm covers BEM panelized volume);
    // case 1 state-space radiation matches convolution across the 400 s heave decay within 0.02 m (4 % of 0.5 m release);
    // cases 2 & 3 (JONSWAP / Pierson-Moskowitz, H_s = 2.0 m): Gaussian sea elevation rms sigma = H_s / 4 = 0.50 m
    // (6 % tolerance covers single-realization sampling scatter ~ 1 / sqrt(2 N_w) over ~65 waves in 400 s).
    ex("hydro_sphere_free_decay_irregular_seas", 0, "Sphere", "position z", Stat::Final, -2.0, Tol::Abs(2e-3), "half-submerged sphere hydrostatic heave equilibrium z = -2.0 m"),
    ex("hydro_sphere_free_decay_irregular_seas", 1, "Sphere", "position z", Stat::CaseMaxAbsDiff(0), 0.0, Tol::Abs(0.02), "state-space radiation reproduces RIRF convolution across 400 s free decay"),
    ex("hydro_sphere_free_decay_irregular_seas", 2, "Waves", "wave elevation", Stat::Rms(0.0, 400.0), 0.50, Tol::Rel(6e-2), "JONSWAP sea elevation rms sigma = H_s / 4 = 0.50 m for H_s = 2.0 m"),
    ex(
        "hydro_sphere_free_decay_irregular_seas",
        3,
        "Waves",
        "wave elevation",
        Stat::Rms(0.0, 400.0),
        0.50,
        Tol::Rel(6e-2),
        "Pierson-Moskowitz sea elevation rms sigma = H_s / 4 = 0.50 m for H_s = 2.0 m",
    ),
    ex_spec(
        "klippel_nonlinear_woofer_binaural",
        0,
        "Radiation",
        "SPL at (1, 0, 0)",
        Stat::At(60.0),
        88.67,
        Tol::Abs(1.0),
        "closed-form Thiele-Small piston velocity u0(w) = Bl*V_in / (Z_e*Z_m + Bl^2) = 1.610 m/s peak (R_e = 5.6 Ohm, L_e = 0.6 mH, Bl = 7.4 T*m, M_tot = 19.37 g, K_tot = 4008 N/m, R_ms = 1.1 N*s/m) and monopole far-field |p_rms| = rho*w*S_d*u0_rms / (4*pi*r) at r = 1 m, 60 Hz",
    ),
    ex_spec(
        "klippel_nonlinear_woofer_binaural",
        1,
        "Radiation",
        "SPL at (1, 0, 0)",
        Stat::CaseDiff(0, &Stat::At(60.0)),
        -0.36,
        Tol::Abs(0.2),
        "closed-form Thiele-Small thermal compression at 60 Hz (below f_c = 72.4 Hz): hot R_e(85 C) = 6.910 Ohm gives u0 = 1.544 m/s vs cold 1.610 m/s, -0.36 dB",
    ),
    ex(
        "klippel_nonlinear_woofer_binaural",
        0,
        "CoilCurrent",
        "RMS current",
        Stat::Metric,
        0.539,
        Tol::Rel(0.12),
        "closed-form small-signal Thiele-Small RMS current |(V_in - Bl*u0) / Z_e| / sqrt(2) = 0.539 A at 14 V peak, 60 Hz (tolerance allows ~8% rise from large-signal Bl(x) roll-off)",
    ),
];
