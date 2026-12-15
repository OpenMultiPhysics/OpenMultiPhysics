#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// Imposed-MMF sine (1000 A*turns peak, 1 kHz) through an M19 core (l = 0.2 m, A = 4 cm^2, k_stack = 0.95, V = 7.6e-5 m^3) in series with a 5e6 1/H air gap.
/// Bertotti (transient): P = V (kc (f B)^2 + ke (f B)^1.5) = 5.0 W at B_pk = 0.519 T. Jiles-Atherton: the loop is the B-H hysteresis of the J-A
/// differential model (Ms = 1.55e6 A/m, a = 220 A/m, alpha = 3e-4, k = 160 A/m, c = 0.2); its area gives the hysteresis loss P_h = f V oint H dB = 12.9 W.
pub fn build() -> Project {
    let mut b = B::new(
        "Hysteresis loop and core loss of an M19 core - Bertotti and Jiles-Atherton models (cases)",
        "Core loss and hysteresis in a 0D reluctance network driven in the time domain: an imposed-MMF sine source (1000 A·turns peak, 1 kHz) drives an M19 silicon-steel core (path 0.2 m, area 4 cm², stacking factor 0.95, volume 7.6e-5 m³) in series with a 5×10⁶ H⁻¹ air-gap reluctance (Direct reluctance model) and a flux probe. Three cases (Case Setup choice parameter [loss]) select the core-loss model: None (lossless, anhysteretic B-H curve), Bertotti (k_h = 100, k_c = 0.2, k_e = 1, α = 1.6) and Jiles-Atherton (Ms = 1.55×10⁶ A/m, a = 220 A/m, α = 3×10⁻⁴, k = 160 A/m, c = 0.2). Analytic check: the transient Bertotti loss is the eddy-current and excess part, P = V·(k_c·(f·B_pk)² + k_e·(f·B_pk)^1.5); with the simulated B_pk = 0.519 T, f = 1 kHz and V = 7.6×10⁻⁵ m³ this is 4.1 + 0.9 = 5.0 W, and the None case reports 0 W. In the Jiles-Atherton case the B-H loop (plot \"Core | flux density\" over \"Core | field\") opens: the energy per cycle equals the loop area, so the hysteresis power is P_h = f·V·∮H dB = 12.9 W (the area of the periodic loop, B_pk = 0.507 T, H_pk = 188 A/m); the loss channel additionally contains the eddy and excess terms. The loop is periodic from the second cycle on. Reference model: Jiles and Atherton, J. Magn. Magn. Mater. 61 (1986) 48; Bertotti, IEEE Trans. Magn. 24 (1988) 621.",
    );
    let drive = b.add("mag_mmf", "Drive", 60.0, 200.0, &[("mode", ch("Imposed MMF")), ("mmf", f(FnSpec::Sine { amp: 1000.0, freq: 1000.0, phase: 0.0, offset: 0.0 }))]);
    let core = b.add("mag_core", "Core", 300.0, 200.0, &[("length", n(0.2)), ("area", n(0.0004)), ("k_stack", n(0.95)), ("material", ch("Non-oriented electrical steel (M19-class)")), ("loss_model", Value::Param("loss".into())), ("kh", n(100.0)), ("kc", n(0.2)), ("ke", n(1.0)), ("alpha", n(1.6)), ("Ms", n(1550000.0)), ("a", n(220.0)), ("alpha_ja", n(0.0003)), ("k_ja", n(160.0)), ("c_ja", n(0.2))]);
    let gap = b.add("mag_reluctance", "Gap", 520.0, 200.0, &[("model", ch("Direct reluctance")), ("R_mag", n(5000000.0))]);
    let fluxprobe = b.add("mag_flux_probe", "FluxProbe", 720.0, 200.0, &[("area", n(0.00038))]);
    let magref = b.add("mag_ground", "MagRef", 300.0, 340.0, &[]);
    b.con(magref, "m", drive, "a");
    b.con(drive, "b", core, "a");
    b.con(core, "b", gap, "a");
    b.con(gap, "b", fluxprobe, "a");
    b.con(fluxprobe, "b", magref, "m");
    b.p.cases.cases = vec![
        Case { name: "None".into(), active: true },
        Case { name: "Bertotti".into(), active: true },
        Case { name: "Jiles-Atherton".into(), active: true },
    ];
    b.p.cases.choice_params = vec![
        ChoiceCaseParam { name: "loss".into(), description: "core loss model of the M19 core".into(), options: vec!["Bertotti".into(), "Jiles-Atherton".into(), "None".into()], values: vec!["None".into(), "Bertotti".into(), "Jiles-Atherton".into()] },
    ];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.006;
    s.dt = 5e-06;
    s.out_dt = 5e-06;
    b.p
}
