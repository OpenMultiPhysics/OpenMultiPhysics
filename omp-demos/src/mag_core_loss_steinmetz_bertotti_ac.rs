#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// Imposed-MMF drive (300 A*turns peak, 100 Hz ... 10 kHz) through an M19 silicon-steel core (l = 0.2 m, A = 4 cm^2, stacking factor 0.95, volume
/// 7.6e-5 m^3) in series with a 1e6 1/H air-gap reluctance. The small-signal flux is Phi = F / (R_gap + R_core) = 0.281 mWb (R_core = 6.6e4 1/H at the
/// origin of the B-H curve), i.e. B_pk = Phi / (k A) = 0.740 T at every frequency. Core loss: Steinmetz (ks = 10, alpha = 1.6, beta = 2)
/// P = ks f^alpha B^beta V = 0.66 / 4.17 / 26.3 / 166 / 1046 W at 100 / 316 / 1000 / 3162 / 10000 Hz, Bertotti (kh = 100, kc = 0.2, ke = 1,
/// alpha = 1.6) P = V (kh f B^alpha + kc (f B)^2 + ke (f B)^1.5) = 0.60 / 2.59 / 14.6 / 107 / 928 W.
pub fn build() -> Project {
    let mut b = B::new(
        "Core loss of a gapped M19 core in an AC sweep - Steinmetz and Bertotti models (cases)",
        "Frequency-domain study of core loss in a 0D reluctance network: an imposed-MMF source (300 A·turns peak, AC magnitude of the winding / MMF component) drives an M19 silicon-steel core (path length 0.2 m, area 4 cm², stacking factor 0.95, volume 7.6e-5 m³) in series with a 1×10⁶ H⁻¹ air-gap reluctance (Direct reluctance model) and a flux probe. The sweep runs 100 Hz … 10 kHz (5 log-spaced points). Three cases (Case Setup choice parameter [loss]) select the core-loss model of the core: None, Steinmetz (k_s = 10 W/(m³·Hz^α·T^β), α = 1.6, β = 2) and Bertotti (k_h = 100, k_c = 0.2, k_e = 1, α = 1.6). Analytic check: the linearized network gives the flux amplitude Φ = F/(R_gap + R_core) = 0.281 mWb (R_core ≈ 6.6×10⁴ H⁻¹ at the origin of the B–H curve), so B_pk = Φ/(k_stack·A) = 0.740 T at every frequency (the gap dominates). Steinmetz: P = k_s·f^α·B_pk^β·V = 0.66, 4.17, 26.3, 166 and 1046 W at 100, 316, 1000, 3162 and 10000 Hz (a power law of slope 1.6); Bertotti: P = V·(k_h·f·B_pk^α + k_c·(f·B_pk)² + k_e·(f·B_pk)^1.5) = 0.60, 2.59, 14.6, 107 and 928 W (hysteresis dominates at 100 Hz, the eddy-current term at 10 kHz); the None case reports 0 W. Read the spectrum \"Core | core loss\".",
    );
    let drive = b.add("mag_mmf", "Drive", 60.0, 200.0, &[("mode", ch("Imposed MMF")), ("mmf", f(FnSpec::Sine { amp: 300.0, freq: 1000.0, phase: 0.0, offset: 0.0 })), ("ac_mag", n(300.0)), ("ac_phase", n(0.0))]);
    let core = b.add("mag_core", "Core", 300.0, 200.0, &[("length", n(0.2)), ("area", n(0.0004)), ("k_stack", n(0.95)), ("material", ch("Non-oriented electrical steel (M19-class)")), ("loss_model", Value::Param("loss".into())), ("ks", n(10.0)), ("alpha", n(1.6)), ("beta", n(2.0)), ("kh", n(100.0)), ("kc", n(0.2)), ("ke", n(1.0))]);
    let gap = b.add("mag_reluctance", "Gap", 520.0, 200.0, &[("model", ch("Direct reluctance")), ("R_mag", n(1000000.0))]);
    let fluxprobe = b.add("mag_flux_probe", "FluxProbe", 720.0, 200.0, &[("area", n(0.00038))]);
    let magref = b.add("mag_ground", "MagRef", 300.0, 340.0, &[]);
    b.con(magref, "m", drive, "a");
    b.con(drive, "b", core, "a");
    b.con(core, "b", gap, "a");
    b.con(gap, "b", fluxprobe, "a");
    b.con(fluxprobe, "b", magref, "m");
    b.p.cases.cases = vec![
        Case { name: "None".into(), active: true },
        Case { name: "Steinmetz".into(), active: true },
        Case { name: "Bertotti".into(), active: true },
    ];
    b.p.cases.choice_params = vec![
        ChoiceCaseParam { name: "loss".into(), description: "core loss model of the M19 core".into(), options: vec!["Bertotti".into(), "None".into(), "Steinmetz".into()], values: vec!["None".into(), "Steinmetz".into(), "Bertotti".into()] },
    ];
    let s = &mut b.p.study;
    s.kind = StudyKind::Frequency;
    s.f_min = 100.0;
    s.f_max = 10000.0;
    s.n_freq = 5;
    s.freq_log = true;
    b.p
}
