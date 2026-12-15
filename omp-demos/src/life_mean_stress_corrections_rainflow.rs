#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// Constant-amplitude stress 100 MPa + 200 MPa sin(2 pi 10 t) for 2 s (20 cycles) in a Basquin S-N curve sigma_a = 900 MPa (2N)^-0.09,
/// Su = 600 MPa, Sy = 450 MPa. Equivalent fully reversed amplitude: None 200, Goodman sigma_a/(1 - sigma_m/Su) = 240, Gerber sigma_a/(1 - (sigma_m/Su)^2) = 205.7,
/// Soderberg sigma_a/(1 - sigma_m/Sy) = 257.1, Morrow sigma_a/(1 - sigma_m/sigma_f') = 225, Walker sigma_max^(1-g) sigma_a^g = 244.9 MPa (g = 0.5);
/// life N = 0.5 (sigma_eq/sigma_f')^(1/b) and the damage is n/N with n = 19.5 equivalent cycles.
pub fn build() -> Project {
    let mut b = B::new(
        "Mean-stress corrections of a rainflow fatigue monitor - Goodman, Gerber, Soderberg, Morrow and Walker (cases)",
        "Mean-stress correction of the Palmgren-Miner damage of a rainflow fatigue monitor (ctl_life_fatigue, Rainflow + S-N): a signal block provides a constant-amplitude stress channel σ = 200 MPa·sin(2π·10 Hz·t) (the monitor adds the static mean stress σ_m = 100 MPa through its Offset) for 2 s, i.e. 20 cycles. The S-N curve is the Basquin law σ_a = σ_f′·(2N)^b with σ_f′ = 900 MPa and b = −0.09; the ultimate and yield strengths are S_u = 600 MPa and S_y = 450 MPa. Cases (Case Setup choice parameter [mc]) select the correction: None, Goodman, Gerber, Soderberg, Morrow and Walker (γ = 0.5). Analytic check: the fully reversed amplitude equivalent to (σ_a, σ_m) = (200, 100) MPa is None 200 MPa, Goodman σ_a/(1 − σ_m/S_u) = 240 MPa, Gerber σ_a/(1 − (σ_m/S_u)²) = 205.7 MPa, Soderberg σ_a/(1 − σ_m/S_y) = 257.1 MPa, Morrow σ_a/(1 − σ_m/σ_f′) = 225 MPa and Walker σ_max^(1−γ)·σ_a^γ = 244.9 MPa. The life is N = ½·(σ_eq/σ_f′)^(1/b) and the damage D = n/N with n = 19.5 equivalent full-amplitude cycles (the run starts and ends at the mean stress, so the first and last half cycles count half): None 2.15e-06, Goodman 1.63e-05, Gerber 2.95e-06, Soderberg 3.51e-05, Morrow 7.97e-06, Walker 2.05e-05. The order of the damage (None < Gerber < Morrow < Goodman < Walker < Soderberg) is the order of the equivalent amplitude raised to the power 1/|b| = 11.1. Read \"Fatigue | damage\" and \"cycles counted\".",
    );
    b.add("ctl_math", "Stress", 60.0, 200.0, &[("op", ch("CustomExpr")), ("expr", txt("200e6*sin(2*pi*10*t)"))]);
    b.add("ctl_life_fatigue", "Fatigue", 420.0, 200.0, &[("meas", txt("Stress | out")), ("scale", n(1.0)), ("offset", n(100000000.0)), ("method", ch("Rainflow + S-N (time history)")), ("sn_source", ch("Basquin (σf', b)")), ("sf", n(900000000.0)), ("b", n(-0.09)), ("su", n(600000000.0)), ("sy", n(450000000.0)), ("mean_corr", Value::Param("mc".into())), ("walker_gamma", n(0.5))]);
    b.p.cases.cases = vec![
        Case { name: "None".into(), active: true },
        Case { name: "Goodman".into(), active: true },
        Case { name: "Gerber".into(), active: true },
        Case { name: "Soderberg".into(), active: true },
        Case { name: "Morrow".into(), active: true },
        Case { name: "Walker".into(), active: true },
    ];
    b.p.cases.choice_params = vec![
        ChoiceCaseParam { name: "mc".into(), description: "mean-stress correction".into(), options: vec!["Gerber".into(), "Goodman".into(), "Morrow".into(), "None".into(), "Soderberg".into(), "Walker".into()], values: vec!["None".into(), "Goodman".into(), "Gerber".into(), "Soderberg".into(), "Morrow".into(), "Walker".into()] },
    ];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 2.0;
    s.dt = 0.001;
    s.out_dt = 0.001;
    b.p
}
