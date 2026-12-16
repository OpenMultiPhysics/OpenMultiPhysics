//! Expected values of the acoustics, vibro-acoustics and frequency-response examples
//! (topics "Acoustics", "Exhaust acoustics", "Vibro-acoustics" and "Frequency response").
use super::*;

pub const ENTRIES: &[Expected] = &[
    // --- 2D rectangular room (5 m x 4 m, rigid walls, c_0 = 343 m/s), Helmholtz eigenproblem:
    // f_{m,n} = (c_0 / 2) sqrt((m / 5)^2 + (n / 4)^2) -> (0,0) = 0, (1,0) = 34.300, (0,1) = 42.875,
    // (1,1) = 54.9068, (2,0) = 68.600, (2,1) = 80.8964 Hz.
    ex(
        "pde_room_modes_2d",
        0,
        "Room",
        "f 2",
        Stat::Metric,
        34.3000,
        Tol::Rel(1e-4),
        "room mode (1,0): c_0 / (2 L_x) = 343 / 10",
    ),
    ex(
        "pde_room_modes_2d",
        0,
        "Room",
        "f 3",
        Stat::Metric,
        42.8750,
        Tol::Rel(1e-4),
        "room mode (0,1): c_0 / (2 L_y) = 343 / 8",
    ),
    ex(
        "pde_room_modes_2d",
        0,
        "Room",
        "f 4",
        Stat::Metric,
        54.9068,
        Tol::Rel(1e-4),
        "room mode (1,1): (c_0 / 2) sqrt(1/25 + 1/16)",
    ),
    ex("pde_room_modes_2d", 0, "Room", "f 5", Stat::Metric, 68.6000, Tol::Rel(1e-4), "room mode (2,0): c_0 / L_x"),
    ex(
        "pde_room_modes_2d",
        0,
        "Room",
        "f 6",
        Stat::Metric,
        80.8964,
        Tol::Rel(2e-4),
        "room mode (2,1): (c_0 / 2) sqrt(4/25 + 1/16)",
    ),
    // --- 1D plane-wave expansion chamber (m = A_2 / A_1 = (120 / 40)^2 = 9, L = 0.3 m, c = 343.24 m/s):
    // Munjal / Kinsler: TL(f) = 10 log10(1 + 1/4 (m - 1/m)^2 sin^2(k L)):
    // peak TL = 10 log10(1 + (9 - 1/9)^2 / 4) = 13.1708 dB at odd multiples of c / (4 L) = 286.03 Hz (5th: 1430.2 Hz);
    // passband zero TL = 0 dB at c / (2 L) = 572.07 Hz.
    ex(
        "ac1d_expansion_chamber_tl",
        0,
        "Source",
        "peak transmission loss",
        Stat::Metric,
        13.17082,
        Tol::Rel(1e-3),
        "plane-wave expansion chamber 10 log10(1 + 1/4 (m - 1/m)^2) for m = 9",
    ),
    ex(
        "ac1d_expansion_chamber_tl",
        0,
        "Source",
        "frequency of peak transmission loss",
        Stat::Metric,
        5.0 * 343.24 / (4.0 * 0.3),
        Tol::Rel(5e-3),
        "5th quarter-wave peak 5 c / (4 L) = 1430.2 Hz",
    ),
    ex_curve(
        "ac1d_expansion_chamber_tl",
        0,
        "Source",
        "transmission loss",
        Stat::At(343.24 / (4.0 * 0.3)),
        13.17082,
        Tol::Rel(5e-3),
        "1st peak TL at c / (4 L) = 286.0 Hz",
    ),
    ex_curve(
        "ac1d_expansion_chamber_tl",
        0,
        "Source",
        "transmission loss",
        Stat::At(343.24 / (2.0 * 0.3)),
        0.0,
        Tol::Abs(0.1),
        "half-wave passband zero TL = 0 dB at c / (2 L) = 572.1 Hz",
    ),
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
    ex_spec(
        "ac1d_baffled_radiation",
        0,
        "Piston",
        "surface velocity (rms)",
        Stat::At(50.0),
        std::f64::consts::FRAC_1_SQRT_2,
        Tol::Rel(1e-3),
        "uniform harmonic piston rms velocity 1 / sqrt(2)",
    ),
    ex_spec(
        "ac1d_baffled_radiation",
        0,
        "Piston",
        "radiation efficiency",
        Stat::At(50.0),
        0.00104716,
        Tol::Rel(5e-2),
        "Rayleigh low-frequency baffled piston sigma = (k a)^2 / 2",
    ),
    // --- simply supported aluminium panel (0.5 x 0.4 x 0.001 m, E = 70 GPa, nu = 0.3, rho = 2700 kg/m^3) over air cavity:
    // Kirchhoff plate modes f_{m,n} = (pi / 2) sqrt(D / (rho h)) ((m/a)^2 + (n/b)^2): (1,1) = 24.808 Hz, (2,1) = 53.853 Hz, (1,2) = 70.190 Hz.
    ex(
        "vac_plate_cavity",
        0,
        "",
        "",
        Stat::ModeFreq(0),
        24.8084,
        Tol::Rel(1e-2),
        "simply supported plate (1,1) bending mode",
    ),
    ex(
        "vac_plate_cavity",
        0,
        "",
        "",
        Stat::ModeFreq(1),
        53.8525,
        Tol::Rel(1e-2),
        "simply supported plate (2,1) bending mode",
    ),
    ex(
        "vac_plate_cavity",
        0,
        "",
        "",
        Stat::ModeFreq(2),
        70.1897,
        Tol::Rel(1e-2),
        "simply supported plate (1,2) bending mode",
    ),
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
    ex(
        "rf_wr90_waveguide_pml_sparams",
        0,
        "WR90_Waveguide",
        "cutoff frequency",
        Stat::Metric,
        299792458.0 / (2.0 * 22.86e-3),
        Tol::Rel(1e-5),
        "WR-90 TE10 cutoff f_c = c_0 / (2 a)",
    ),
    ex(
        "rf_wr90_waveguide_pml_sparams",
        0,
        "WR90_Waveguide",
        "mid-band passivity |S11|^2+|S21|^2",
        Stat::Metric,
        1.0,
        Tol::Rel(5e-3),
        "lossless waveguide energy conservation |S11|^2 + |S21|^2 = 1",
    ),
    // --- closed-closed 1 m air organ pipe (20 C, c = 343.2 m/s): midpoint x = 0.5 m is a pressure node of the fundamental;
    // fundamental period T_1 = 2 L / c = 5.827 ms (oscillating freely after the 3-cycle burst ends ~18 ms).
    ex(
        "gas_organ_pipe",
        0,
        "Pipe",
        "pressure a",
        Stat::Period(0.025),
        2.0 / 343.24,
        Tol::Rel(2e-2),
        "closed-closed pipe fundamental period T_1 = 2 L / c = 5.83 ms",
    ),
];
