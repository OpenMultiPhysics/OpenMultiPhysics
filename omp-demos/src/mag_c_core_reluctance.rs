#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Saturable M19 silicon-steel C-core with a 1 mm air gap driven by a 24 V step winding.
/// Analytic check: steady current I = V / R = 24 / 2 = 12 A, MMF F = N * I = 2400 A*turns;
/// gap reluctance R_g = g / (mu_0 * A) = 1.989e6 1/H (unsaturated inductance L_0 = N^2 / R_g + L_end = 21.1 mH).
/// Because linear-gap flux density B_lin = mu_0 * N * I / g = 3.016 T exceeds core saturation,
/// solving H_core(B_c) * l_c + (B_g / mu_0) * g = N * I with B_c = B_g / k_stack gives B_g ~ 1.65 T,
/// core flux density B_c ~ 1.74 T, flux Phi ~ 0.66 mWb, and gap energy W_g = 0.5 * R_g * Phi^2 ~ 0.43 J.
pub fn build() -> Project {
    let mut b = B::new(
        "Saturable C-core with air gap (0D reluctance network)",
        "0D coupled electrical–magnetic reluctance network (Transient study, 0.15 s): a 24 V step drives a 200-turn coil (R = 2 Ω, L_end = 1 mH) wound on a saturable Silicon steel M19 C-core (l_c = 0.24 m, A_c = 4 cm², k_stack = 0.95) in series with a 1 mm air gap (A_g = 4 cm², R_g = g/(μ₀·A_g) = 1.989×10⁶ H⁻¹). Analytic check: steady current settles to I = V/R = 12 A (MMF = 2400 A·turns). An unsaturated core would reach B_lin = μ₀·N·I/g = 3.016 T (L₀ = 21.1 mH), whereas M19 core saturation limits the equilibrium to H(B_c)·l_c + (B_g/μ₀)·g = 2400 A·turns, yielding B_g ≈ 1.65 T (B_c ≈ 1.74 T), flux Φ ≈ 0.66 mWb, and air-gap stored energy W_g = ½ R_g Φ² ≈ 0.43 J. Observe the current-rise acceleration as the core saturates (dropping incremental inductance).",
    );

    let sup = b.add(
        "el_vsource",
        "Supply",
        60.0,
        120.0,
        &[
            ("wave", ch("Function")),
            ("fn", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 1e-3, y1: 24.0 })),
        ],
    );
    let gnd_el = b.add("el_ground", "GND_el", 60.0, 260.0, &[]);

    let winding = b.add(
        "mag_mmf",
        "Winding",
        240.0,
        180.0,
        &[
            ("mode", ch("Electrical winding")),
            ("N", n(200.0)),
            ("r", n(2.0)),
            ("l_end", n(1e-3)),
            ("alpha_r", n(0.00393)),
            ("T_ref", n(25.0)),
        ],
    );
    let core = b.add(
        "mag_core",
        "Core",
        420.0,
        180.0,
        &[
            ("length", n(0.24)),
            ("area", n(4e-4)),
            ("k_stack", n(0.95)),
            ("material", ch("Non-oriented electrical steel (M19-class)")),
            ("loss_model", ch("Bertotti")),
        ],
    );
    let gap = b.add(
        "mag_reluctance",
        "AirGap",
        600.0,
        180.0,
        &[
            ("model", ch("Geometry")),
            ("gap", n(1e-3)),
            ("area", n(4e-4)),
        ],
    );
    let probe = b.add("mag_flux_probe", "FluxProbe", 760.0, 180.0, &[("area", n(4e-4))]);
    let gnd_mag = b.add("mag_ground", "MagRef", 420.0, 320.0, &[]);

    b.con(sup, "p", winding, "p");
    b.con(winding, "n", gnd_el, "p");
    b.con(sup, "n", gnd_el, "p");

    b.con(gnd_mag, "m", winding, "a");
    b.con(winding, "b", core, "a");
    b.con(core, "b", gap, "a");
    b.con(gap, "b", probe, "a");
    b.con(probe, "b", gnd_mag, "m");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.15;
    s.dt = 5e-4;
    s.out_dt = 1e-3;
    s.gravity = [0.0; 3];
    b.p
}
