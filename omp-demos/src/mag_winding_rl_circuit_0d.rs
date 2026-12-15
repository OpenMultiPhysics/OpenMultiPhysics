#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Voltage step on a winding of a linear 0D reluctance circuit (electrical pins p / n of `mag_mmf` wired to a source).
/// Closed form: with N = 200, R = 10 Ohm, a linear iron path (mu_r = 2000, l = 0.2 m, k_stack = 0.95, A = 4 cm2) in series with
/// a 0.5 mm gap (A = 4 cm2): R_core = l / (mu_0 mu_r k A) = 2.094e5 1/H, R_gap = g / (mu_0 A) = 9.947e5 1/H,
/// L = N^2 / (R_core + R_gap) = 33.2 mH and tau = L / R = 3.32 ms, so i(t) = (V / R) (1 - exp(-t / tau)) with V / R = 1 A.
pub fn build() -> Project {
    let mut b = B::new(
        "Winding on a linear reluctance circuit - voltage step (0D)",
        "A 10 V step drives a 200-turn winding (R = 10 Ω) wired through its electrical pins p / n to a linear 0D reluctance circuit: an iron core (μr = 2000, \
l = 0.2 m, A = 4 cm², stacking factor 0.95) in series with a 0.5 mm air gap (4 cm²), closed through a flux probe and the magnetic reference. \
The circuit sees the winding as a Thevenin companion built from the magnetic network, so the current follows the RL step response. \
Analytic check: R_core = l/(μ₀ μr k A) = 2.094×10⁵ 1/H and R_gap = g/(μ₀ A) = 9.947×10⁵ 1/H give L = N²/(R_core + R_gap) = 33.2 mH, τ = L/R = 3.32 ms, \
i(t) = (V/R)(1 − e^(−t/τ)) with V/R = 1 A, flux Φ = N i / R_total (final 1.66×10⁻⁴ Wb) and the back-EMF N dΦ/dt = V − R i. \
Energy balance: the source energy equals the stored magnetic energy ½ N i Φ (16.6 mJ) plus the resistive loss ∫R i² dt.",
    );

    let sup = b.add(
        "el_vsource",
        "Supply",
        60.0,
        120.0,
        &[("wave", ch("Function")), ("fn", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 1e-6, y1: 10.0 }))],
    );
    let gnd_el = b.add("el_ground", "GND", 60.0, 260.0, &[]);
    let winding = b.add(
        "mag_mmf",
        "Winding",
        260.0,
        120.0,
        &[
            ("mode", ch("Electrical winding")),
            ("N", n(200.0)),
            ("r", n(10.0)),
            ("l_end", n(0.0)),
            ("i_src", f(FnSpec::Const { v: 0.0 })),
        ],
    );
    let mu0 = 4.0e-7 * std::f64::consts::PI;
    let mu_r = 2000.0;
    let linear_bh = FnSpec::Table {
        pts: vec![
            [0.0, 0.0],
            [500.0, mu_r * mu0 * 500.0],
            [1000.0, mu_r * mu0 * 1000.0],
            [1.0e5, mu_r * mu0 * 1000.0 + mu0 * 10.0 * 99000.0],
        ],
    };
    let core = b.add(
        "mag_core",
        "Core",
        460.0,
        120.0,
        &[
            ("length", n(0.2)),
            ("area", n(4e-4)),
            ("k_stack", n(0.95)),
            ("material", ch("Custom")),
            ("bh_curve", f(linear_bh)),
        ],
    );
    let gap = b.add("mag_reluctance", "Gap", 660.0, 120.0, &[("model", ch("Geometry")), ("gap", n(0.5e-3)), ("area", n(4e-4))]);
    let probe = b.add("mag_flux_probe", "FluxProbe", 820.0, 120.0, &[("area", n(4e-4))]);
    let gnd_mag = b.add("mag_ground", "MagRef", 460.0, 280.0, &[]);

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
    s.t_end = 0.02;
    s.dt = 2e-5;
    s.out_dt = 1e-4;
    s.gravity = [0.0; 3];
    b.p
}
