//! Single-cylinder four-stroke SI engine example: the cycle metrics (IMEP, indicated efficiency, peak pressure and its
//! phasing) are plausible for a 10:1 methane engine at 3000 rpm and the tail pipe microphone hears the exhaust.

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
fn single_cylinder_si_engine() {
    let p = demo_id("gas_engine_single");
    let r = run(&p, 0);
    let cr: f64 = 10.0;
    let imep = metric(&r, "Cylinder", "IMEP (net, last cycle)");
    measure("imep_bar", imep, f64::NAN);
    assert!(imep > 5.0 && imep < 14.0, "IMEP {imep} bar");
    // indicated efficiency below the air-standard Otto limit (γ = 1.3: the hot burned gas of a real cycle)
    let eta = metric(&r, "Cylinder", "indicated efficiency");
    let otto = 1.0 - cr.powf(1.0 - 1.3);
    measure("indicated_efficiency", eta, otto);
    // A real indicated cycle (heat loss, finite burn time, dissociation) delivers a large fraction of the air-standard
    // Otto efficiency, 0.7 to 0.9 of it for a spark-ignition engine (Heywood, Internal Combustion Engine
    // Fundamentals); the run gives 0.79. The lower bound is 0.6 of the Otto value.
    assert!(eta > 0.6 * otto && eta < otto, "indicated efficiency {eta} (Otto {otto})");
    // power = IMEP·V_d·n/2 at 3000 rpm (± speed drift of the flywheel)
    let w = metric(&r, "Cylinder", "indicated work per cycle");
    let pw = metric(&r, "Cylinder", "indicated power");
    let vd = 0.25 * std::f64::consts::PI * 0.086f64.powi(2) * 0.086;
    assert!(rel(w, imep * 1e5 * vd) < 1e-3, "work {w} vs IMEP·Vd {}", imep * 1e5 * vd);
    measure("indicated_power_w", pw, f64::NAN);
    assert!(pw > 8e3 && pw < 20e3, "indicated power {pw} W");
    // peak pressure: tens of bar, a few to ~30° after TDC
    let pmax = metric(&r, "Cylinder", "peak pressure");
    let apk = metric(&r, "Cylinder", "angle of peak pressure");
    measure("peak_pressure_bar", pmax, f64::NAN);
    measure("peak_pressure_angle_deg", apk, f64::NAN);
    assert!(pmax > 30.0 && pmax < 90.0, "peak pressure {pmax} bar");
    assert!(apk > 0.0 && apk < 30.0, "peak pressure at {apk}° after TDC");
    // combustion phasing: CA50 slightly after TDC
    let ca50 = metric(&r, "Cylinder", "CA50");
    measure("ca50_deg", ca50, f64::NAN);
    assert!(ca50 > -5.0 && ca50 < 25.0, "CA50 {ca50}");
    // the flywheel stays near 3000 rpm
    let rpm = channel(&r, "Flywheel", "speed (rpm)");
    let (lo, hi) = rpm.iter().fold((f64::MAX, f64::MIN), |a, v| (a.0.min(*v), a.1.max(*v)));
    assert!(lo > 2500.0 && hi < 3600.0, "speed {lo} … {hi} rpm");
    // radiated exhaust noise: finite and well above the background
    let spl = metric(&r, "TailMic", "overall sound pressure level");
    assert!(spl.is_finite() && spl > 60.0, "SPL {spl} dB");
    // the exhaust valve lets the burned gas out: pressure in the tail pipe pulses above ambient
    let pe = channel(&r, "TailPipe", "pressure a");
    let pm = pe.iter().cloned().fold(f64::MIN, f64::max);
    assert!(pm > 1.05e5, "tail pipe peak pressure {pm}");
}
