#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Permanent magnet in a 0D magnetic circuit with a temperature step on its 'heat' interface.
/// Parameters: B_r = 1.2 T at 25 C with alpha_Br = -0.0012 1/K, mu_rec = 1.05, l_m = 10 mm, A = 4 cm^2, 2 mm air gap.
/// Analytic check: the operating point is B_m = B_r(T) / (1 + mu_rec g / l_m) with B_r(T) = B_r (1 + alpha (T - 25 C)):
/// 0.9917 T at 25 C and 0.9025 T at 100 C, H_m = (B_m - B_r(T)) / (mu0 mu_rec) = -1.578e5 A/m at 25 C.
pub fn build() -> Project {
    let mut b = B::new(
        "Permanent magnet and air gap with a temperature step (0D magnetics + heat)",
        "An NdFeB-class magnet (B_r = 1.2 T at 25 °C, α_Br = −0.12 %/K, μ_rec = 1.05, l_m = 10 mm, A = 4 cm²) drives a 2 mm air gap with a series flux probe. A temperature source on the magnet's 'heat' interface holds 25 °C and steps to 100 °C at 5 ms. Analytic check: the operating point is B_m = B_r(T) / (1 + μ_rec g / l_m) with B_r(T) = B_r [1 + α_Br (T − 25 °C)], so B_m = 0.9917 T before the step and 0.9025 T after it (flux 0.397 mWb → 0.361 mWb), the magnet field is H_m = (B_m − B_r(T)) / (μ₀ μ_rec) = −1.578·10⁵ A/m at 25 °C, and the demagnetization flag stays 0 (H_cj is far from the operating point).",
    );

    let magnet = b.add(
        "mag_pm",
        "Magnet",
        120.0,
        100.0,
        &[
            ("grade", ch("Custom")),
            ("Br", n(1.2)),
            ("mu_rec", n(1.05)),
            ("Hcj", n(1.0e6)),
            ("alpha_Br", n(-0.0012)),
            ("alpha_Hcj", n(-0.0055)),
            ("T_ref", n(25.0)),
            ("length", n(0.01)),
            ("area", n(4.0e-4)),
        ],
    );
    let gap = b.add("mag_reluctance", "Gap", 320.0, 100.0, &[("gap", n(2.0e-3)), ("area", n(4.0e-4))]);
    let probe = b.add("mag_flux_probe", "Probe", 500.0, 100.0, &[("area", n(4.0e-4))]);
    let mref = b.add("mag_ground", "MagRef", 320.0, 260.0, &[]);
    let temp = b.add(
        "th_temperature",
        "Temperature",
        120.0,
        -60.0,
        &[("T", f(FnSpec::Step { t0: 0.005, y0: 298.15, t1: 0.0051, y1: 373.15 }))],
    );

    b.con(mref, "m", magnet, "a");
    b.con(magnet, "b", gap, "a");
    b.con(gap, "b", probe, "a");
    b.con(probe, "b", mref, "m");
    b.con(magnet, "heat", temp, "node");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.01;
    s.dt = 1.0e-4;
    s.out_dt = 1.0e-4;
    s.gravity = [0.0; 3];
    b.p
}
