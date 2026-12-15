#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// A 2.3 Ah cell is cycled at +-1 C (+-2.3 A square wave, 2 h period) for one day, so the charge throughput is 2.3 A * 24 h = 55.2 Ah less the rounded edges of the wave (54.2 Ah).
/// Cycle fade (Wang et al. 2011): loss = B(c) exp[(-31700 + 370.3 c)/(R T)] Ah^0.55 with B(1 C) = 31630 + (1 - 0.5)/(2 - 0.5)(21681 - 31630) = 28314;
/// calendar fade (Schmalstieg form, 3.7 V): loss = 100 (7.543 V - 23.75) 1e6 exp(-6976/T) t_days^0.75. At 15 / 25 / 45 degC: cycle 0.5325 / 0.8257 / 1.8277 %, calendar 0.01273 / 0.02868 / 0.12483 %.
pub fn build() -> Project {
    let mut b = B::new(
        "Li-ion capacity fade of a continuously cycled 2.3 Ah cell - cycle and calendar laws at three temperatures",
        "Capacity-fade monitor (ctl_life_battery, post-processing) of a 2.3 Ah Li-ion cell cycled continuously between charge and discharge at 1 C: the cell current is a ±2.3 A square wave (signal block, 2 h period, tanh-rounded edges) over one day, 24 h of simulated time. Cases (numeric Case Setup parameter [Tcell]) set the cell temperature to 15, 25 and 45 °C. Analytic check: the throughput is 2.3 A·24 h = 55.2 Ah less the rounded edges of the wave, Ah = 54.2 Ah (1.0 C; the sign of the current does not matter). Cycle fade after Wang et al. (J. Power Sources 196, 2011): loss = B(c)·exp[(−31700 + 370.3·c)/(R·T)]·Ah^0.55 with R = 8.314 J/(mol·K), B(1 C) = 28 314 (linear between the tabulated B(0.5 C) = 31 630 and B(2 C) = 21 681); calendar fade of the form of Schmalstieg et al. (J. Power Sources 257, 2014) at the 3.7 V storage voltage: loss = 100·(7.543·V − 23.75)·10⁶·exp(−6976/T)·t_days^0.75. Expected capacity loss at 15 / 25 / 45 °C: cycle 0.5325 / 0.8257 / 1.8277 % (rises with temperature) and calendar 0.01273 / 0.02868 / 0.12483 %, so the remaining capacity is 2.3 Ah·(1 − loss/100) = 2.287 / 2.280 / 2.255 Ah. The monitor also reports the repeats of this day until 20 % capacity loss: both laws advance by equivalent throughput / age, so the repeats are solved from Q(r) = Q_cyc·r^0.55 + Q_cal·r^0.75 = 20 %. The two laws are empirical fits of specific cell chemistries (LiFePO4 for the cycle law); scale factors calibrate other cells.",
    );
    b.add("ctl_math", "CellCurrent", 60.0, 200.0, &[("op", ch("CustomExpr")), ("expr", txt("2.3*tanh(50*sin(2*pi*t/7200))"))]);
    b.add("ctl_life_battery", "Cell", 420.0, 200.0, &[("meas", txt("CellCurrent | out")), ("t_cell", Value::Param("Tcell".into())), ("cap_ah", n(2.3)), ("eol", n(20.0)), ("calendar", yes()), ("v_cal", n(3.7))]);
    b.p.cases.cases = vec![
        Case { name: "15 C".into(), active: true },
        Case { name: "25 C".into(), active: true },
        Case { name: "45 C".into(), active: true },
    ];
    b.p.cases.params = vec![
        CaseParam { name: "Tcell".into(), unit: "".into(), description: "cell temperature [degC]".into(), values: vec![15.0, 25.0, 45.0] },
    ];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 86400.0;
    s.dt = 60.0;
    s.out_dt = 60.0;
    b.p
}
