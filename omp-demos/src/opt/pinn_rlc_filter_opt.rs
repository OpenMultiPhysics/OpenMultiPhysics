use crate::prelude::*;
use omp_core::opt::schema::{CmpOp, Constraint, DesignVar, DoeSampler, Objective, OptGoal, OptMethod, OptSettings, OptSetup, SurrogateConfig, SurrogateKind, VarKind};

/// RLC low-pass filter tuning with a PINN surrogate: target 1 kHz Butterworth response with stopband attenuation.
/// Analytic check: LC = 1 / (2*pi*1000)^2 = 2.533e-8 s^2, damping ratio zeta = 1/sqrt(2) yields -3.01 dB at 1 kHz,
/// flat passband (<= 0.5 dB peaking), and ~ -40 dB stopband attenuation at 10 kHz.
pub fn build() -> Project {
    let mut b = B::new(
        "RLC low-pass filter tuning with a PINN surrogate",
        "AC frequency-sweep tuning of a series RLC low-pass filter driving a 1 kΩ load resistor using MultiFidelity optimization with an MlpPinn surrogate over [r_filt], [l_filt] (log-scaled), and [c_filt] (log-scaled). Minimizes squared deviation from the −3.01 dB 1 kHz cutoff and 0 dB passband at 100 Hz, subject to stopband attenuation ≤ −35 dB at 10 kHz and passband peaking ≤ 0.5 dB. Analytic check: LC = 1/(2π·1000)² = 2.533×10⁻⁸ s² and ζ = 1/√2 give −3.01 dB at 1 kHz, a flat passband, and ≈ −40 dB at 10 kHz.",
    );
    let vin = b.add("el_vsource", "Vin", 60.0, 180.0, &[("ac_mag", n(1.0))]);
    let rfilt = b.add("el_resistor", "Rfilt", 220.0, 60.0, &[("r", Value::Param("r_filt".into()))]);
    let lfilt = b.add("el_inductor", "Lfilt", 380.0, 60.0, &[("l", Value::Param("l_filt".into()))]);
    let cfilt = b.add("el_capacitor", "Cfilt", 540.0, 180.0, &[("c", Value::Param("c_filt".into()))]);
    let rload = b.add("el_resistor", "Rload", 700.0, 180.0, &[("r", n(1000.0))]);
    let vout = b.add("el_voltmeter", "Vout", 860.0, 180.0, &[]);
    let gnd = b.add("el_ground", "GND", 460.0, 320.0, &[]);

    b.con(vin, "p", rfilt, "p");
    b.con(rfilt, "n", lfilt, "p");
    b.con(lfilt, "n", cfilt, "p");
    b.con(lfilt, "n", rload, "p");
    b.con(lfilt, "n", vout, "p");
    b.con(vin, "n", gnd, "p");
    b.con(cfilt, "n", gnd, "p");
    b.con(rload, "n", gnd, "p");
    b.con(vout, "n", gnd, "p");

    b.p.cases.cases = vec![Case { name: "Nominal".into(), active: true }];
    b.p.cases.params = vec![
        CaseParam { name: "r_filt".into(), unit: "Ω".into(), description: "series filter resistance".into(), values: vec![100.0] },
        CaseParam { name: "l_filt".into(), unit: "H".into(), description: "series filter inductance".into(), values: vec![0.1125] },
        CaseParam { name: "c_filt".into(), unit: "F".into(), description: "shunt filter capacitance".into(), values: vec![2.25e-7] },
    ];
    b.p.opt = Some(OptSetup {
        vars: vec![
            DesignVar { param: "r_filt".into(), kind: VarKind::Continuous { lo: 10.0, hi: 400.0, log_scale: false }, unit: "Ω".into(), initial: Some(100.0) },
            DesignVar { param: "l_filt".into(), kind: VarKind::Continuous { lo: 5e-3, hi: 1.0, log_scale: true }, unit: "H".into(), initial: Some(0.1125) },
            DesignVar { param: "c_filt".into(), kind: VarKind::Continuous { lo: 1e-8, hi: 2e-6, log_scale: true }, unit: "F".into(), initial: Some(2.25e-7) },
        ],
        objectives: vec![Objective {
            name: "Butterworth 1 kHz response error".into(),
            expr: "pow(spectrum_at(\"Vout.voltage magnitude\", 1000.0) + 3.01, 2) + 0.25 * pow(spectrum_at(\"Vout.voltage magnitude\", 100.0), 2)".into(),
            goal: OptGoal::Minimize,
            weight: 1.0,
            unit: "dB²".into(),
        }],
        constraints: vec![
            Constraint {
                name: "Stopband attenuation (10 kHz <= -35 dB)".into(),
                expr: "spectrum_at(\"Vout.voltage magnitude\", 10000.0)".into(),
                op: CmpOp::Le,
                limit: -35.0,
                tol: 0.0,
            },
            Constraint {
                name: "Passband peaking <= 0.5 dB".into(),
                expr: "spectrum_max(\"Vout.voltage magnitude\")".into(),
                op: CmpOp::Le,
                limit: 0.5,
                tol: 0.0,
            },
        ],
        settings: OptSettings {
            method: OptMethod::MultiFidelity,
            doe_sampler: DoeSampler::MaximinLhs,
            // 40 DOE points in 3 variables (32 training points per 5-fold split): with 14 points the surrogate of the
            // skewed squared-dB objective (0.03 .. 1018 dB^2) reached a leave-one-out Q^2 of only 0.26.
            doe_samples: 40,
            max_evals: 60,
            surrogate: SurrogateConfig { kind: SurrogateKind::MlpPinn, verify_top_k: 4, ..Default::default() },
            ..Default::default()
        },
    });
    let s = &mut b.p.study;
    s.kind = StudyKind::Frequency;
    s.f_min = 10.0;
    s.f_max = 1e5;
    s.n_freq = 161;
    s.freq_log = true;
    s.gravity = [0.0; 3];
    b.p
}
