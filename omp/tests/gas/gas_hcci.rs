//! HCCI example: a lean propane–air charge compressed at CR 18 auto-ignites with the detailed kinetics of Cantera
//! (GRI-Mech 3.0), without any spark or burn-rate model.

use crate::common::*;

fn metric(r: &CaseResult, comp: &str, name: &str) -> f64 {
    r.metrics
        .iter()
        .find(|m| m.0 == comp && m.1 == name)
        .unwrap_or_else(|| {
            panic!("metric {comp}:{name} in {:?}", r.metrics.iter().map(|m| (&m.0, &m.1)).collect::<Vec<_>>())
        })
        .2
}

#[test]
fn hcci_auto_ignition() {
    if !crate::require_cantera() {
        return;
    }
    let p = demo_id("gas_hcci");
    let r = run(&p, 0);
    // compression alone gives about 1100 K at TDC: the burned gas is far hotter
    let t = channel(&r, "Cylinder", "temperature");
    let tmax = t.iter().cloned().fold(f64::MIN, f64::max);
    assert!(tmax > 1500.0, "no auto-ignition: peak temperature {tmax} K");
    let q = channel(&r, "Cylinder", "heat release rate");
    let qmax = q.iter().cloned().fold(f64::MIN, f64::max);
    assert!(qmax > 1e3, "heat release rate {qmax} W");
    // positive net work in the last complete cycle
    let imep = metric(&r, "Cylinder", "IMEP (net, last cycle)");
    assert!(imep > 0.0 && imep < 12.0, "IMEP {imep} bar");
    // pressure rise above the motored peak (~45 bar at CR 18), near TDC
    let pmax = metric(&r, "Cylinder", "peak pressure");
    assert!(pmax > 55.0 && pmax < 200.0, "peak pressure {pmax} bar");
    let apk = metric(&r, "Cylinder", "angle of peak pressure");
    assert!(apk > -15.0 && apk < 30.0, "peak pressure at {apk}°");
    // the fuel is consumed: propane in the cylinder after combustion (species output) is far below the initial value
    let xf = channel(&r, "Cylinder", "X C3H8");
    let x0 = xf.iter().cloned().fold(f64::MIN, f64::max);
    let xmin = xf.iter().cloned().fold(f64::MAX, f64::min);
    assert!(x0 > 0.005 && xmin < 0.05 * x0, "propane mole fraction {x0} → {xmin}");
}
