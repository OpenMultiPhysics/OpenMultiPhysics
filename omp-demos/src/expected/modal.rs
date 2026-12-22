//! Expected values of the modal and model-reduction examples (topic "Modal").
use super::*;

#[rustfmt::skip]
pub const ENTRIES: &[Expected] = &[
    // --- 6 m Euler cantilever (0.05 x 0.30 m, E = 100 MPa, rho = 1000 kg/m^3):
    // f_n = (beta_n L)^2 / (2 pi L^2) sqrt(E I / (rho A)) with beta_1 L = 1.87510, beta_2 L = 4.69409, beta_3 L = 7.85476
    // Weak axis (h = 0.05 m): f_1 = 0.070949 Hz, f_2 = 0.44463 Hz, f_3 = 1.2450 Hz; strong axis (h = 0.30 m): f_1 = 6 * 0.070949 = 0.42570 Hz.
    ex("cantilever_modal", 0, "", "", Stat::ModeFreq(0), 0.070949, Tol::Rel(5e-4), "Euler-Bernoulli 1st weak-axis bending mode"),
    ex("cantilever_modal", 0, "", "", Stat::ModeFreq(1), 0.425695, Tol::Rel(5e-4), "Euler-Bernoulli 1st strong-axis bending mode (6 x weak)"),
    ex("cantilever_modal", 0, "", "", Stat::ModeFreq(2), 0.444631, Tol::Rel(2e-3), "Euler-Bernoulli 2nd weak-axis bending mode"),
    ex("cantilever_modal", 0, "", "", Stat::ModeFreq(3), 1.244981, Tol::Rel(5e-3), "Euler-Bernoulli 3rd weak-axis bending mode (shear softens higher modes)"),
    // --- Craig-Bampton reduced 10 m Euler cantilever (0.1 x 0.2 m, E = 1 GPa, rho = 1000 kg/m^3):
    // weak f_1 = 0.16154 Hz, strong f_1 = 0.32308 Hz, weak f_2 = 1.0124 Hz, strong f_2 = 2.0247 Hz.
    ex("modal_reduction", 0, "", "", Stat::ModeFreq(0), 0.16154, Tol::Rel(5e-4), "Euler-Bernoulli 1st weak-axis mode of 10 m Craig-Bampton cantilever"),
    ex("modal_reduction", 0, "", "", Stat::ModeFreq(1), 0.32308, Tol::Rel(5e-4), "Euler-Bernoulli 1st strong-axis mode (2 x weak)"),
    ex("modal_reduction", 0, "", "", Stat::ModeFreq(2), 1.0124, Tol::Rel(2e-3), "Euler-Bernoulli 2nd weak-axis mode"),
    ex("modal_reduction", 0, "", "", Stat::ModeFreq(3), 2.0247, Tol::Rel(2e-3), "Euler-Bernoulli 2nd strong-axis mode"),
    // --- two identical 2 m steel cantilevers (50 x 50 mm, E = 210 GPa, rho = 7800 kg/m^3), full FE vs Herting reduced:
    // both beams in both planes give four identical fundamental modes at f_1 = 10.477 Hz (Timoshenko shear shifts slightly to 10.453 Hz).
    ex("modal_herting_vs_full", 0, "", "", Stat::ModeFreq(0), 10.4774, Tol::Rel(1e-3), "Euler-Bernoulli 1st bending mode (full/Herting pair 1)"),
    ex("modal_herting_vs_full", 0, "", "", Stat::ModeFreq(3), 10.4774, Tol::Rel(1e-3), "Euler-Bernoulli 1st bending mode (full/Herting pair 4 coincides)"),
    ex("modal_herting_vs_full", 0, "", "", Stat::ModeFreq(4), 65.6606, Tol::Rel(5e-3), "Euler-Bernoulli 2nd bending mode (rotary inertia and shear lower by ~1.2 %)"),
    // --- two identical 0.6 x 0.4 x 0.004 m aluminium plates (E = 70 GPa, nu = 0.33, rho = 2700 kg/m^3), full Reissner shell vs Herting reduced:
    // Leissa clamped-free plate a/b = 1.5, lambda_1 = 3.47 -> f_1 = 9.555 Hz (mesh 0.05 m gives 9.458 Hz for both full and reduced).
    ex("modal_herting_shell_vs_full", 0, "", "", Stat::ModeFreq(0), 9.555, Tol::Rel(2e-2), "Leissa cantilevered plate 1st mode (full shell)"),
    ex("modal_herting_shell_vs_full", 0, "", "", Stat::ModeFreq(1), 9.555, Tol::Rel(2e-2), "Leissa cantilevered plate 1st mode (Herting reduced matches full)"),
    // --- slewing Craig-Bampton beam: hub slews smoothly to 1.5 rad = 85.9437 deg at 2 s; 1.5 m arm rings at f_1 = 1.829 Hz (T = 0.547 s).
    ex("slewing_beam", 0, "SlewMotor", "angle", Stat::Final, 1.5, Tol::Rel(1e-4), "prescribed slew angle 1.5 rad"),
    ex("slewing_beam", 0, "Hub", "orientation yaw (Z)", Stat::Final, 1.5 * 180.0 / std::f64::consts::PI, Tol::Rel(1e-4), "1.5 rad = 85.9437 deg"),
    // --- free steel ring (r = 90..100 mm, R = 95 mm, t = 10 mm, E = 210 GPa, rho = 7850 kg/m^3), cyclic symmetry (12 sectors):
    // thin-ring extensional breathing mode k = 0: f_0 = 1 / (2 pi R) sqrt(E / rho) = 8665.1 Hz;
    // in-plane bending (Love / Blevins) f_k = k (k^2 - 1) / (2 pi sqrt(k^2 + 1)) sqrt(E t^2 / (12 rho R^4)): k = 2 -> 706.52 Hz, k = 3 -> 1998.3 Hz, k = 4 -> 3831.6 Hz.
    ex("solid_ring_cyclic_modes", 0, "Ring sector", "f k=0 mode 2", Stat::Metric, 8665.06, Tol::Rel(5e-3), "thin-ring breathing mode 1/(2 pi R) sqrt(E/rho)"),
    ex("solid_ring_cyclic_modes", 0, "Ring sector", "f k=2 mode 1", Stat::Metric, 706.518, Tol::Rel(1e-2), "Love/Blevins in-plane bending mode k = 2"),
    ex("solid_ring_cyclic_modes", 0, "Ring sector", "f k=3 mode 1", Stat::Metric, 1998.335, Tol::Rel(2e-2), "Love/Blevins in-plane bending mode k = 3 (thick-ring shear lowers by 1.2 %)"),
    ex("solid_ring_cyclic_modes", 0, "Ring sector", "f k=4 mode 1", Stat::Metric, 3831.633, Tol::Rel(3e-2), "Love/Blevins in-plane bending mode k = 4 (thick-ring shear lowers by 2.3 %)"),
    // --- 6 m hanging Euler beam under own-weight gravity tension T(s) = rho A g s (0.05 x 0.30 m, E = 100 MPa, rho = 1000 kg/m^3, modal preload):
    // 8-term polynomial Ritz solution of EI w'''' - (T(x) w')' = rho A omega^2 w (clamped top, free bottom):
    // weak plane (EI = 312.5 N m^2): f_1 = 0.26170 Hz, f_2 = 0.74064 Hz, f_3 = 1.5989 Hz (20 elements give 0.2615, 0.7377, 1.5882 Hz);
    // strong plane (EI = 11250 N m^2): f_1 = 0.49617 Hz (20 elements give 0.4957 Hz).
    ex("modal_hanging_beam", 0, "", "", Stat::ModeFreq(0), 0.26170, Tol::Rel(5e-3), "Ritz 1st weak-plane mode of gravity-tensioned hanging Euler beam"),
    ex("modal_hanging_beam", 0, "", "", Stat::ModeFreq(1), 0.49617, Tol::Rel(5e-3), "Ritz 1st strong-plane mode of gravity-tensioned hanging Euler beam"),
    ex("modal_hanging_beam", 0, "", "", Stat::ModeFreq(2), 0.74064, Tol::Rel(1e-2), "Ritz 2nd weak-plane mode of gravity-tensioned hanging Euler beam (20 elements)"),
    ex("modal_hanging_beam", 0, "", "", Stat::ModeFreq(3), 1.59893, Tol::Rel(1.5e-2), "Ritz 3rd weak-plane mode of gravity-tensioned hanging Euler beam (20 elements)"),
];
