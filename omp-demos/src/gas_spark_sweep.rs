#![allow(unused_imports)]
use super::engine_kit::{self as ek, Engine};
use super::*;
use omp_core::model::{Case, CaseParam, FnSpec, Project, Value};

/// Spark-timing sweep of a single-cylinder engine at fixed speed and wide-open throttle (cases).
pub fn build() -> Project {
    let mut b = B::new(
        "Spark timing sweep - MBT, peak pressure and knock (cases)",
        "Single-cylinder 0.5 L spark-ignition engine (86 × 86 mm, compression ratio 11) held at 3000 rpm (crank interface open: fixed speed) at wide-open throttle, with a port fuel injector, a spark plug and an ECU (speed-density fueling at the target equivalence ratio, closed-loop λ off, constant spark advance). Six cases sweep the spark advance from 0 to 50° before TDC (Case Setup parameter [adv]); compare IMEP, peak pressure and its angle, CA50 and the knock integral of the end gas in the Summary: torque peaks at the minimum advance for best torque (MBT, CA50 ≈ 8–10° after TDC), more advance raises the peak pressure and the knock integral (knock when it reaches 1; natural gas, octane ≈ 120). Change [phi] to repeat the sweep lean or rich.",
    );
    let eng = Engine { bore: 0.086, stroke: 0.086, rod: 0.145, cr: 11.0, valves: [(0.032, 0.009), (0.028, 0.0085)], runner: (0.3, 0.036), primary: (0.45, 0.032), inj_rate: 4e-3, fuel: "CH4", burn_dur: 42.0 };
    let (thr, plen) = ek::intake(&mut b, 60.0, 300.0, 0.05, 1.5e-3);
    let ecu = ek::ecu(
        &mut b,
        520.0,
        80.0,
        thr,
        plen,
        FnSpec::Const { v: 100.0 },
        &[("adv_mode", ch("Constant")), ("advance", Value::Param("adv".into())), ("phi_target", Value::Param("phi".into())), ("closed_loop", Value::Bool(false)), ("dfco", Value::Bool(false))],
    );
    let (cyl, prim) = ek::cylinder(&mut b, &eng, 1, 0.0, 560.0, 300.0, plen, ecu, None);
    let _ = cyl;
    if let Some(c) = b.p.components.iter_mut().find(|c| c.id == cyl) {
        c.params.insert("rpm".into(), n(3000.0));
    }
    // steady fueling for a timing study: no port wall film transient
    if let Some(c) = b.p.components.iter_mut().find(|c| c.name == "Injector1") {
        c.params.insert("film_x".into(), n(0.0));
    }
    ek::exhaust(&mut b, "", 1100.0, 300.0, &[prim], Some(ecu), 0.04, eng.fuel);
    let adv = [0.0, 10.0, 20.0, 30.0, 40.0, 50.0];
    b.p.cases.cases = adv.iter().map(|a| Case { name: format!("{a}° BTDC"), active: true }).collect();
    b.p.cases.params = vec![
        CaseParam { name: "adv".into(), unit: "deg BTDC".into(), description: "spark advance".into(), values: adv.to_vec() },
        CaseParam { name: "phi".into(), unit: "-".into(), description: "target equivalence ratio".into(), values: vec![1.0; adv.len()] },
    ];
    ek::finish(&mut b, 0.25, 2e-4);
    b.p
}
