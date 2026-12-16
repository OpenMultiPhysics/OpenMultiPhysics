//! Industry examples of the gas and refrigeration domains, checked against their headline balances:
//! engine cooling (steady state: radiator heat = coolant heat = cylinder wall heat, a plausible fraction of the fuel
//! energy), micro gas-turbine genset (turbine power = compressor + generator + spool acceleration power) and a
//! −20 °C cold room (energy balance of the room: C·ΔT = ∫(UA·(T_a − T) + door load − cooling) dt).

use crate::common::*;

fn mean_after(t: &[f64], y: &[f64], t0: f64) -> f64 {
    let v: Vec<f64> = t.iter().zip(y).filter(|(t, _)| **t >= t0).map(|(_, y)| *y).collect();
    v.iter().sum::<f64>() / v.len() as f64
}

#[test]
fn industry_examples_balance() {
    // ---------------------------------------------------------------- engine cooling
    let r = run(&demo_id("gas_engine_cooling"), 0);
    let t_end = *r.time.last().unwrap();
    let t0 = t_end - 0.2; // five engine cycles at 3000 rpm
    let q_wall = mean_after(&r.time, &channel(&r, "Cylinder", "wall heat loss (step mean)"), t0);
    let q_cond = mean_after(&r.time, &channel(&r, "WallToCoolant", "heat flow"), t0);
    let q_rad = mean_after(&r.time, &channel(&r, "RadiatorAir", "heat flow"), t0);
    let fuel = r.metrics.iter().find(|m| m.0 == "Cylinder" && m.1 == "fuel energy supplied per cycle").unwrap().2
        * 3000.0
        / 120.0;
    let t_cool = last(&r, "CoolantJacket", "temperature");
    eprintln!(
        "engine cooling: wall {q_wall:.0} W, metal→coolant {q_cond:.0} W, radiator {q_rad:.0} W, fuel {fuel:.0} W ({:.1} %), coolant {:.1} °C, metal {:.1} °C",
        100.0 * q_wall / fuel,
        t_cool - 273.15,
        last(&r, "LinerAndHead", "temperature") - 273.15
    );
    assert!(rel(q_cond, q_wall) < 0.05, "metal to coolant {q_cond} W vs wall heat {q_wall} W");
    assert!(rel(q_rad, q_wall) < 0.05, "radiator {q_rad} W vs wall heat {q_wall} W");
    assert!(q_wall / fuel > 0.15 && q_wall / fuel < 0.30, "coolant share of the fuel energy {}", q_wall / fuel);
    assert!(t_cool > 330.0 && t_cool < 380.0, "coolant {t_cool} K");

    // ---------------------------------------------------------------- micro gas-turbine genset
    let r = run(&demo_id("gas_microturbine_genset"), 0);
    let (pt, pc) = (last(&r, "Turbine", "power"), last(&r, "Compressor", "power"));
    let (p_el, i) = (last(&r, "LoadBank", "power"), last(&r, "LoadBank", "current"));
    let p_gen = p_el + i * i * 0.05;
    let (w, a) = (last(&r, "Spool", "speed"), last(&r, "Spool", "acceleration"));
    let p_acc = 4e-4 * w * a;
    let eta_el = p_el / (0.006 * 50.0e6);
    eprintln!(
        "genset: turbine {pt:.0} W, compressor {pc:.0} W, generator {p_gen:.0} W, spool {p_acc:.0} W, electrical {p_el:.0} W (η_el {eta_el:.3}), PR {:.2}, TIT {:.0} K, {:.0} rpm",
        last(&r, "Compressor", "pressure ratio"),
        last(&r, "Combustor", "temperature"),
        w * 30.0 / std::f64::consts::PI
    );
    assert!(
        rel(pt, pc + p_gen + p_acc) < 0.03,
        "turbine {pt} W vs compressor {pc} + generator {p_gen} + spool {p_acc} W"
    );
    assert!(eta_el > 0.08 && eta_el < 0.2, "electrical efficiency {eta_el}");
    let pr = last(&r, "Compressor", "pressure ratio");
    assert!(pr > 3.0 && pr < 4.5, "pressure ratio {pr}");

    // ---------------------------------------------------------------- cold room
    if !omp::gas::cantera::available() {
        if std::env::var("OMP_REQUIRE_CANTERA").as_deref() == Ok("1") {
            panic!("Cantera is not available (OMP_REQUIRE_CANTERA=1)");
        }
        eprintln!("skipped: Cantera not available (ref_cold_room)");
        return;
    }
    let (c, g, ta) = (400e3, 35.0, 303.15);
    let r = run(&demo_id("ref_cold_room"), 0);
    let t = channel(&r, "RoomAndGoods", "temperature");
    let qc = channel(&r, "Compressor", "cooling capacity");
    let on = channel(&r, "Compressor", "running");
    // trapezoidal energy balance of the room over the run
    let mut e = 0.0;
    for k in 1..t.len() {
        let dt = r.time[k] - r.time[k - 1];
        let f = |j: usize| g * (ta - t[j]) - qc[j];
        e += 0.5 * (f(k) + f(k - 1)) * dt;
    }
    // door pulses: 60 s at 4 kW per opening (1 s ramps)
    let n_doors = (0..8).filter(|k| 4.0 * 3600.0 + 1800.0 * *k as f64 + 61.0 < 8.0 * 3600.0).count() as f64;
    e += n_doors * 4000.0 * 60.0;
    let du = c * (t[t.len() - 1] - t[0]);
    let scale = c * (t[0] - t[t.len() - 1]);
    // outputs every 10 s against the thermostat switching within an interval: a few percent
    assert!((du - e).abs() < 0.05 * scale, "room energy change {du} J vs heat balance {e} J");
    let k20 = t.iter().position(|x| *x < 253.15).expect("pull-down to −20 °C");
    let t_pull = r.time[k20];
    let after: Vec<f64> =
        (0..t.len()).filter(|k| r.time[*k] > t_pull + 600.0 && r.time[*k] < 4.0 * 3600.0).map(|k| on[k]).collect();
    let duty = after.iter().sum::<f64>() / after.len().max(1) as f64;
    let tmin_late = (0..t.len()).filter(|k| r.time[*k] > 4.0 * 3600.0).map(|k| t[k]).fold(f64::MAX, f64::min);
    let tmax_late = (0..t.len()).filter(|k| r.time[*k] > 4.0 * 3600.0).map(|k| t[k]).fold(f64::MIN, f64::max);
    let cop = r.metrics.iter().find(|m| m.0 == "Compressor" && m.1 == "mean COP cooling").unwrap().2;
    eprintln!(
        "cold room: pull-down to −20 °C after {:.0} min, duty before the door openings {:.0} %, room {:.1} … {:.1} °C with doors, mean COP {cop:.2}",
        t_pull / 60.0,
        100.0 * duty,
        tmin_late - 273.15,
        tmax_late - 273.15
    );
    assert!(t_pull > 3600.0 && t_pull < 4.0 * 3600.0, "pull-down time {t_pull} s");
    assert!(duty > 0.2 && duty < 0.95, "steady duty {duty}");
    assert!(tmax_late < 263.15 && tmin_late > 245.0, "room {tmin_late} … {tmax_late} K with door openings");
    assert!(cop > 1.0 && cop < 3.0, "mean COP {cop}");
}
