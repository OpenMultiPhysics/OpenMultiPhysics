#![allow(unused_imports)]
use super::*;
use omp_core::model::{DcSweepSettings, FnSpec, Project, StudyKind, Value};

/// Complementary 180 nm CMOS inverter: DC voltage transfer characteristic (VTC) across supply voltages.
///
/// Matched sizing (`W_p / W_n = mu_n / mu_p = 3.0`, `W_n = 1 um`, `W_p = 3 um`, `L = 180 nm`,
/// `|V_th0| = 0.45 V`) sets `k_n = k_p` and switching threshold
/// `V_M = (V_DD - |V_tp| + sqrt(k_n / k_p) * V_tn) / (1 + sqrt(k_n / k_p)) = V_DD / 2 = 0.90 V`
/// at `V_DD = 1.8 V`. With `C_L = 100 fF`, dynamic switching energy per cycle in Transient is
/// `E_dyn = C_L * V_DD^2 = 0.324 pJ`.
pub fn build() -> Project {
    let mut b = B::new(
        "CMOS inverter - DC voltage transfer characteristic",
        "180 nm complementary CMOS inverter (EKV v2.6 MP + MN, matched W_p/W_n = μ_n/μ_p = 3 with W_n = 1 µm, W_p = 3 µm, L = 180 nm, |V_th0| = 0.45 V, C_L = 100 fF). DC Sweep varies Vin from 0 to 1.8 V across supply family V_DD ∈ {1.2, 1.5, 1.8} V. Analytic check: V_M = (V_DD − |V_tp| + √(k_n/k_p)·V_tn)/(1 + √(k_n/k_p)) ≈ V_DD/2 = 0.90 V at V_DD = 1.8 V; switch Study to Transient for dynamic switching energy E_dyn = C_L·V_DD² = 0.324 pJ/cycle.",
    );

    let vdd = b.add("el_vsource", "Vdd", 80.0, 100.0, &[("wave", ch("DC")), ("dc", n(1.8))]);
    let vin = b.add("el_vsource", "Vin", 220.0, 220.0, &[("wave", ch("DC")), ("dc", n(0.0))]);
    let gnd_in = b.add("el_ground", "GND1", 80.0, 360.0, &[]);

    let mp = b.add(
        "el_pmos",
        "MP",
        380.0,
        100.0,
        &[("preset", ch("Generic 180 nm PMOS")), ("w", n(3e-6)), ("l", n(180e-9)), ("vth0", n(-0.45))],
    );
    let mn = b.add(
        "el_nmos",
        "MN",
        380.0,
        280.0,
        &[("preset", ch("Generic 180 nm NMOS")), ("w", n(1e-6)), ("l", n(180e-9)), ("vth0", n(0.45))],
    );
    let cl = b.add("el_capacitor", "Cload", 560.0, 190.0, &[("c", n(100e-15))]);
    let vout = b.add("el_voltmeter", "Vout", 720.0, 190.0, &[]);
    let gnd_out = b.add("el_ground", "GND2", 560.0, 360.0, &[]);

    b.con(vdd, "p", mp, "s");
    b.con(mp, "s", mp, "b");
    b.con(vdd, "n", gnd_in, "p");

    b.con(vin, "p", mp, "g");
    b.con(mp, "g", mn, "g");
    b.con(vin, "n", gnd_in, "p");

    b.con(mp, "d", mn, "d");
    b.con(mn, "d", cl, "p");
    b.con(cl, "p", vout, "p");

    b.con(mn, "s", mn, "b");
    b.con(mn, "s", gnd_out, "p");
    b.con(cl, "n", gnd_out, "p");
    b.con(vout, "n", gnd_out, "p");

    let s = &mut b.p.study;
    s.kind = StudyKind::DcSweep;
    s.dc_sweep = DcSweepSettings {
        primary_comp: "Vin".into(),
        primary_attr: "dc".into(),
        start: 0.0,
        stop: 1.8,
        steps: 91,
        log: false,
        secondary_enabled: true,
        secondary_comp: "Vdd".into(),
        secondary_attr: "dc".into(),
        secondary_values: vec![1.2, 1.5, 1.8],
    };
    s.t_end = 4e-9;
    s.dt = 10e-12;
    s.out_dt = 10e-12;
    s.gravity = [0.0; 3];
    b.p
}
