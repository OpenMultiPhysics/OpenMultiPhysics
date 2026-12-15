#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Room air conditioner over a summer day: variable-speed compressor under PID control (room A) versus
/// the same plant with a fixed-speed compressor under on/off thermostat control (room B).
pub fn build() -> Project {
    let mut b = B::new("Room air conditioner - PID variable speed versus on-off thermostat",
        "Two identical rooms (1.5 MJ/K, envelope UA = 120 W/K) on the same hot summer day (outdoor 26 °C at midnight, 24 °C at 6 am, 36 °C at 2 pm, 33 °C at 6 pm, table over 24 h; 150 W internal load, 650 W from 2 pm to 8 pm) are cooled by the same R-134a split air conditioner (25 cm³ compressor, η_is = 0.65, condenser UA = 400 W/K with 0.5 kg/s of outdoor air, evaporator UA = 300 W/K with 0.15 kg/s of room air, receiver and thermostatic valve, quasi-steady cycle). Room A: an inverter compressor whose speed a PID controller sets from the room temperature (reverse action, K_p = 2000 rpm/K, K_i = 2 rpm/(K·s)) to hold 24 °C. The speed range is 900–4500 rpm: the minimum is 20 % of the maximum, as in real inverter units, which cannot run slower and switch off instead (a compressor without a minimum speed would run at a few hundred rpm with an unrealistic COP above 20). The PID is set to 'Below the output minimum: Switch off': the compressor stops when the demand has fallen 600 rpm below the minimum (0.3 K of room temperature at K_p = 2000 rpm/K) and restarts when the demand has risen back to 900 rpm, so that it restarts at its minimum speed; the integral term centres the cycle on the 24.0 °C set-point (a band of 0.3 K). A stopped compressor is not restarted within 180 s and not stopped within 60 s (typical protection times). Room B: a fixed-speed compressor (4000 rpm) switched by a thermostat at 24.5 / 23.5 °C; the same stopped-compressor behaviour (the pressures equalize at once in the quasi-steady cycle). At 900 rpm the unit delivers 1.1–1.2 kW at a COP of about 7.8 (145–150 W electric), more than the load at night: 120 W/K·(T_out − 24 °C) + 150 W is 390 W at midnight and 150 W at 6 am, i.e. 13–35 % of the minimum capacity. Without the switch-off ('Hold minimum', the unit keeps running at 900 rpm) the room would be over-cooled to 17.6 °C at night (measured with this climate, duty cycle 100 %); with it, room A cycles: 26 compressor starts per day, running 62.7 % of the time (duty cycle metric of CompressorA), room A between 23.8 and 24.1 °C during the night cycles (period 49 min at 6 am). From about 11 am (outdoor above 32 °C, load above the 1.1 kW minimum capacity) the unit runs continuously and modulates up to 2320 rpm at the afternoon peak (about 2:40 pm), holding 24.0 °C within 0.2 K. Over 24 h the variable-speed unit has a mean COP of 5.1 and uses 4.7 kWh; the on/off unit runs 34 % of the time at full speed with a mean COP of 2.9 and uses 8.2 kWh, and room B swings between 23.5 and 24.5 °C. The simple model has no cycling losses (no start-up energy, no pressure equalization losses) and no modulation below the minimum speed. Look at RoomA/RoomB | temperature (°C), CompressorA | speed, SpeedControllerA | output and enabled, and the compressors' energy input, duty cycle and COP metrics.",);
    let day = FnSpec::Table { pts: vec![[0.0, 299.15], [21600.0, 297.15], [50400.0, 309.15], [64800.0, 306.15], [86400.0, 299.15]] };
    let load = FnSpec::Table { pts: vec![[0.0, 150.0], [50400.0, 150.0], [50460.0, 650.0], [72000.0, 650.0], [72060.0, 150.0], [86400.0, 150.0]] };
    let outdoor = b.add("th_temperature", "Outdoor", 0.0, 0.0, &[("T", f(day))]);
    let plant = |b: &mut B, tag: &str, y: f32, pid: bool| {
        let room = b.add("th_mass", &format!("Room{tag}"), 450.0, y, &[("c", n(1.5e6)), ("T0", n(301.15))]);
        let env = b.add("th_conduction", &format!("Envelope{tag}"), 150.0, y, &[("mode", ch("Thermal conductance")), ("g", n(120.0))]);
        let occ = b.add("th_heat_source", &format!("Occupants{tag}"), 600.0, y, &[("P", f(load.clone()))]);
        b.con(env, "a", room, "node");
        b.con(env, "b", outdoor, "node");
        b.con(occ, "node", room, "node");
        let mut cp = vec![("fluid", ch("R-134a (HFC-134a)")), ("model", ch("Quasi-steady cycle")), ("disp", n(25.0)), ("eta_is", n(0.65)), ("eta_motor", n(0.9)), ("tau", n(30.0))];
        if pid {
            cp.extend([("drive", ch("Speed over time")), ("rpm", f(FnSpec::Const { v: 3000.0 }))]);
        } else {
            cp.extend([("drive", ch("Thermostat on / off (sensor interface)")), ("rpm_on", n(4000.0)), ("T_cut_in", n(297.65)), ("T_cut_out", n(296.65))]);
        }
        let comp = b.add("ref_compressor", &format!("Compressor{tag}"), 300.0, y + 120.0, &cp);
        let cond = b.add("ref_condenser", &format!("Condenser{tag}"), 450.0, y + 240.0, &[("ua", n(400.0)), ("ua1", n(0.45)), ("vol", n(0.6)), ("flow", n(0.5)), ("cp", n(1006.0))]);
        let rec = b.add("ref_receiver", &format!("Receiver{tag}"), 600.0, y + 240.0, &[]);
        let txv = b.add("ref_valve", &format!("TXV{tag}"), 750.0, y + 120.0, &[("mode", ch("Thermostatic (superheat setpoint)")), ("superheat", n(5.0))]);
        let evap = b.add("ref_evaporator", &format!("Evaporator{tag}"), 600.0, y + 120.0, &[("ua", n(300.0)), ("ua1", n(0.4)), ("vol", n(0.5)), ("flow", n(0.15)), ("cp", n(1006.0))]);
        b.con(comp, "out", cond, "in");
        b.con(cond, "out", rec, "in");
        b.con(rec, "out", txv, "in");
        b.con(txv, "out", evap, "in");
        b.con(evap, "out", comp, "in");
        b.con(cond, "heat", outdoor, "node");
        b.con(evap, "heat", room, "node");
        if pid {
            b.add(
                "ctl_pid",
                &format!("SpeedController{tag}"),
                150.0,
                y + 120.0,
                &[
                    ("meas", Value::Text(format!("Room{tag} | temperature"))),
                    ("sp", f(FnSpec::Const { v: 297.15 })),
                    ("target", Value::Text(format!("Compressor{tag} | rpm"))),
                    ("action", ch(omp_core::control::ACTIONS[1])),
                    ("kp", n(2000.0)),
                    ("ki", n(2.0)),
                    ("u_min", n(900.0)),
                    ("u_max", n(4500.0)),
                    ("below_min", ch(omp_core::control::BELOW_MIN[1])),
                    ("off_margin", n(600.0)),
                    ("on_margin", n(0.0)),
                    ("min_off", n(180.0)),
                    ("min_on", n(60.0)),
                ],
            );
        } else {
            b.con(comp, "sensor", room, "node");
        }
    };
    plant(&mut b, "A", -240.0, true);
    plant(&mut b, "B", 240.0, false);
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 86400.0;
    s.dt = 10.0;
    s.out_dt = 60.0;
    s.gravity = [0.0; 3];
    b.p
}
