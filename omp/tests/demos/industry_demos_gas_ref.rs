//! Industry examples of the gas and refrigeration domains, checked against their headline balances:
//! engine cooling (steady state: radiator heat = coolant heat = cylinder wall heat, a plausible fraction of the fuel
//! energy), micro gas-turbine genset (turbine power = compressor + generator + spool acceleration power) and a
//! −20 °C cold room (energy balance of the room: C·ΔT = ∫(UA·(T_a − T) + door load − cooling) dt; the steady duty
//! follows from the same balance, and the COP stays below the Carnot value of the room and ambient temperatures). The
//! genset efficiency stays below the air-standard Brayton and Carnot efficiencies. Bands without a closed form (coolant
//! share, coolant temperature, pressure ratio, efficiency range) are literature ranges; the observed values are
//! recorded with `measure` for each run.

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
    // Heat-flow balance of the cooling loop at steady state (the window is five cycles of the engine; the cyclic wall
    // heat loss leaves the window mean slightly off the steady value: observed -4.3e-3 for the metal to coolant flow and
    // -9e-4 for the radiator, so the bounds are 1 % and 0.2 %).
    measure("engine_cond_over_wall", q_cond / q_wall, 1.0);
    measure("engine_rad_over_wall", q_rad / q_wall, 1.0);
    // The coolant share of the fuel energy of a spark-ignition engine is 0.2 to 0.3 (Heywood, Internal Combustion
    // Engine Fundamentals, 2nd ed., heat-balance chapter; observed 0.211); no closed form exists, so the band is the
    // literature range. The coolant of a thermostat-controlled loop runs at 350 to 375 K (observed 364.6 K).
    measure("engine_coolant_share", q_wall / fuel, f64::NAN);
    measure("engine_t_coolant", t_cool, f64::NAN);
    assert!(rel(q_cond, q_wall) < 0.01, "metal to coolant {q_cond} W vs wall heat {q_wall} W");
    assert!(rel(q_rad, q_wall) < 0.002, "radiator {q_rad} W vs wall heat {q_wall} W");
    assert!(q_wall / fuel > 0.20 && q_wall / fuel < 0.30, "coolant share of the fuel energy {}", q_wall / fuel);
    assert!(t_cool > 350.0 && t_cool < 375.0, "coolant {t_cool} K");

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
    let pr = last(&r, "Compressor", "pressure ratio");
    let tit = last(&r, "Combustor", "temperature");
    measure("genset_shaft_balance", pt / (pc + p_gen + p_acc), 1.0);
    measure("genset_eta_el", eta_el, f64::NAN);
    measure("genset_pressure_ratio", pr, f64::NAN);
    measure("genset_tit", tit, f64::NAN);
    // observed 9e-6: the shaft power balance closes to the output precision of the channels
    assert!(
        rel(pt, pc + p_gen + p_acc) < 2e-5,
        "turbine {pt} W vs compressor {pc} + generator {p_gen} + spool {p_acc} W"
    );
    // simple-cycle micro-turbine without recuperator at 50 kW fuel input (observed 0.127, PR 3.64, TIT 974 K)
    assert!(eta_el > 0.10 && eta_el < 0.2, "electrical efficiency {eta_el}");
    assert!(pr > 3.0 && pr < 4.5, "pressure ratio {pr}");
    // Second-law and cycle bounds for the simple cycle (no recuperator, ambient 288.15 K): the electrical efficiency
    // stays below the air-standard Brayton efficiency 1 - PR^(-(gamma - 1) / gamma) at the delivered pressure ratio
    // (gamma = 1.4), and below the Carnot efficiency between ambient and the turbine inlet temperature.
    let brayton = 1.0 - pr.powf(-(1.4_f64 - 1.0) / 1.4);
    let carnot = 1.0 - 288.15 / tit;
    assert!(eta_el < brayton, "electrical efficiency {eta_el} above the air-standard Brayton bound {brayton}");
    assert!(eta_el < carnot, "electrical efficiency {eta_el} above the Carnot bound {carnot}");

    // ---------------------------------------------------------------- cold room
    if !crate::common::require_cantera() {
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
    // Duty fixed by the first law of the room over the same window: the mean cooling that must be delivered is the
    // mean leak g (T_a - T) minus the storage rate C dT/dt, and the compressor delivers the mean capacity while it runs.
    // The window ends before the first door opening (4 h). Outputs every 10 s against the thermostat switching within
    // an interval: observed -3.2e-3 on the mean cooling (bound 6e-3) and 4.9e-3 absolute on the duty (bound 1e-2).
    let win: Vec<usize> = (0..t.len()).filter(|k| r.time[*k] > t_pull + 600.0 && r.time[*k] < 4.0 * 3600.0).collect();
    assert!(win.len() > 100, "window between the pull-down and the first door opening holds {} samples", win.len());
    let (w0, w1) = (win[0], win[win.len() - 1]);
    let span = r.time[w1] - r.time[w0];
    let mean_of = |f: &dyn Fn(usize) -> f64| win.iter().map(|k| f(*k)).sum::<f64>() / win.len() as f64;
    let q_leak = mean_of(&|k| g * (ta - t[k]));
    let q_req = q_leak - c * (t[w1] - t[w0]) / span;
    let q_mean = mean_of(&|k| qc[k]);
    let n_on = win.iter().filter(|k| on[**k] > 0.5).count().max(1) as f64;
    let q_on = win.iter().filter(|k| on[**k] > 0.5).map(|k| qc[*k]).sum::<f64>() / n_on;
    let duty_balance = q_req / q_on;
    measure("room_mean_cooling_over_required", q_mean / q_req, 1.0);
    measure("room_duty", duty, duty_balance);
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
    assert!(rel(q_mean, q_req) < 6e-3, "mean cooling {q_mean} W vs required by the room balance {q_req} W");
    assert!((duty - duty_balance).abs() < 1e-2, "steady duty {duty} vs first-law duty {duty_balance} (q_on {q_on} W)");
    assert!(tmax_late < 263.15 && tmin_late > 245.0, "room {tmin_late} … {tmax_late} K with door openings");
    assert!(cop > 1.0 && cop < 3.0, "mean COP {cop}");
    // Second law: a refrigeration cycle between the room (evaporator colder) and the ambient (condenser hotter) cannot
    // exceed the Carnot COP T_room / (T_a - T_room) of the mean room temperature.
    let t_room = mean_of(&|k| t[k]);
    let cop_carnot = t_room / (ta - t_room);
    measure("room_cop", cop, cop_carnot);
    assert!(cop < cop_carnot, "mean COP {cop} above the Carnot bound {cop_carnot}");
    // The cooling energy reported by the run equals the time integral of the cooling capacity channel.
    let e_cool_metric = r.metrics.iter().find(|m| m.0 == "Compressor" && m.1 == "cooling energy").unwrap().2 * 3.6e6;
    let mut e_cool = 0.0;
    for k in 1..t.len() {
        e_cool += 0.5 * (qc[k] + qc[k - 1]) * (r.time[k] - r.time[k - 1]);
    }
    // Trapezoidal integral on the 10 s outputs vs exact solver-step integral (dt = 2 s):
    // one output interval of peak cooling (10 s * 12.5 kW = 125 kJ) over E_cool = 69.39 MJ gives
    // an aliasing bound of dt_out * q_peak / E_cool ≈ 1.8e-3 (observed 69.49 vs 69.39 MJ, 103 kJ delta).
    measure("room_cooling_energy", e_cool_metric, e_cool);
    assert!(
        rel(e_cool_metric, e_cool) < 2.5e-3,
        "cooling energy {e_cool_metric} J vs integral of the capacity {e_cool} J"
    );
}
