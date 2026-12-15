#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Integrator, Project, StudyKind, Value};

/// A 100 m, 20 mm steel line (roughness 0.15 mm) feeds an orifice (8 mm, C_d = 0.65) from a 4 bar supply into a 1 bar drain; the Darcy friction factor correlation of the pipe is the case parameter.
pub fn build() -> Project {
    let mut b = B::new(
        "Pipe friction correlations - Colebrook-White, Churchill and Haaland in series with an orifice",
        "Steady liquid flow through a 100 m long, 20 mm diameter pipe (absolute roughness 0.15 mm, water at 20 °C) in series with a sharp-edged orifice (d = 8 mm, C_d = 0.65) between a 4 bar supply and a 1 bar drain. The pipe's friction factor correlation is a case parameter: the iterative Colebrook-White equation, the explicit all-regime Churchill (1977) fit and the explicit Haaland (1983) approximation of Colebrook-White. Check: the total pressure difference of 3 bar splits into the Darcy loss Δp_pipe = f·(L/D)·ρ·v²/2 and the orifice loss Δp_or = ρ·Q²/(2·(C_d·A_o)²). With ρ = 998.2 kg/m³, μ = 1.002e-3 Pa·s the flow follows from Δp_pipe + Δp_or = 3 bar, with f from the correlation at the Reynolds number of the flow (Re about 29 000, relative roughness 0.0075): 27.80 L/min (Colebrook-White), 27.67 L/min (Churchill) and 27.82 L/min (Haaland). The pipe takes about 2.0 bar and the orifice about 1.0 bar. The three correlations agree within 0.5 % of the flow, the Churchill fit sitting lowest at this Re / roughness. Read 'Line | flow' and 'Line | pressure drop' per case; the simulated flows are 27.77, 27.65 and 27.80 L/min (0.1 % from the hand calculation).",
    );
    let c1 = b.add("hyd_ambient", "Supply", 118.0, 110.0, &[("p", fc(4.0)), ("T", fc(293.15))]);
    let c2 = b.add("hyd_pipe", "Line", 290.0, 110.0, &[("len", n(100.0)), ("d", n(20.0)), ("rough", n(150.0)), ("corr", Value::Param("corr".into()))]);
    let c3 = b.add("hyd_orifice", "Orifice", 462.0, 110.0, &[("d", n(8.0)), ("cd", n(0.65))]);
    let c4 = b.add("hyd_ambient", "Drain", 634.0, 110.0, &[("p", fc(1.0)), ("T", fc(293.15))]);
    b.con(c1, "node", c2, "in");
    b.con(c2, "out", c3, "in");
    b.con(c3, "out", c4, "node");
    b.p.cases.cases = ["Colebrook-White", "Churchill", "Haaland"].iter().map(|c| Case { name: c.to_string(), active: true }).collect();
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "corr".into(),
        description: "".into(),
        options: vec!["Colebrook–White", "Churchill (all regimes)", "Haaland"].into_iter().map(String::from).collect(),
        values: vec!["Colebrook–White", "Churchill (all regimes)", "Haaland"].into_iter().map(String::from).collect(),
    }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1.0;
    s.dt = 0.1;
    s.out_dt = 0.5;
    s.gravity = [0.0; 3];
    b.p
}
