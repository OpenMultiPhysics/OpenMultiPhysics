//! Model files written in earlier formats still open, migrate, run, save and reload.
//!
//! The three files in `fixtures/` are small frozen models in the layout of formats 0, 2 and 3. They
//! are synthetic: they were written by hand from the documented format history (old attribute
//! spellings and the old connection key in format 0, body `shape` / `size` before geometry assets in
//! format 2, no baseline stamp in format 3), not saved by an older release. Each is opened with the
//! file reader the program uses, migrated, run against a closed-form result, saved with its
//! results, reloaded and run again.
//!
//! References and tolerances:
//!   * gas blowdown (format 0): 10 L air tank at 10 bar, 300 K, 5 mm orifice with Cd = 0.8 into 1 atm.
//!     Choked flow m = Cd A p0 sqrt(g/(R T0)) (2/(g+1))^((g+1)/(2(g-1))) with g = 1.4, R = 287.05 J/kg/K
//!     gives 0.03666 kg/s; the peak of the run must be within 1 % (the gas model uses temperature
//!     dependent properties, the formula constant ones; the example measures 0.2 %). The adiabatic
//!     tank ends at the isentropic temperature T0 (p_amb / p0)^((g-1)/g) = 156.0 K within 1.5 % (the
//!     example measures 0.4 %) and at ambient pressure within 0.1 %.
//!   * free fall (format 2): z(t) = z0 - g t^2 / 2 with z0 = 10 m, g = 9.81 m/s^2, x = 2 t;
//!     tolerance 2e-3 m for the implicit integrator at dt = 0.1 ms (first-order error, measured 5e-4 m).
//!   * RC step (format 3): v_C(t) = 5 (1 - exp(-t / RC)), RC = 1 ms; 1e-3 V at t = 5 ms (output step
//!     50 us, implicit integration).
//! After saving with results and reloading, the model must equal the migrated one, migrating again
//! must change nothing, and a second run of the reloaded model must give the same channels
//! (tolerance 1e-12 of the channel range: the same computation on the same numbers).

use crate::common::*;
use omp::model::FORMAT;
use std::path::PathBuf;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/core/fixtures")).join(name)
}

struct Temp(PathBuf);

impl Temp {
    fn new(tag: &str) -> Self {
        Temp(std::env::temp_dir().join(format!("omp_fixture_{}_{}.ompr", tag, std::process::id())))
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Opens a fixture as the program does: read, then migrate.
fn open(name: &str) -> (Project, u32, Vec<String>) {
    let (mut p, results) = omp::run::load_file(&fixture(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
    assert!(results.is_empty(), "{name}: a plain model file has no results");
    let before = p.format;
    let log = omp::migrate::migrate(&mut p);
    (p, before, log)
}

fn num(p: &Project, comp: &str, key: &str) -> Option<f64> {
    match p.components.iter().find(|c| c.name == comp)?.params.get(key)? {
        Value::Num(v) => Some(*v),
        _ => None,
    }
}

/// Saves with results, reloads, and checks the model survives and the second run agrees.
fn save_reload_rerun(tag: &str, p: &Project, r: &CaseResult, channels: &[(&str, &str)]) {
    let tmp = Temp::new(tag);
    omp::run::save_file(&tmp.0, p, Some(std::slice::from_ref(r))).unwrap();
    let (mut q, rs) = omp::run::load_file(&tmp.0).unwrap();
    assert_eq!(rs.len(), 1, "{tag}: results stored: 1, loaded: {}", rs.len());
    assert_eq!(&q, p, "{tag}: the model changed in the saved file");
    let log = omp::migrate::migrate(&mut q);
    assert_eq!(&q, p, "{tag}: migrating the reloaded model changed it (log: {log:?})");
    assert_eq!(q.format, FORMAT, "{tag}: the saved file has format {}, current is {FORMAT}", q.format);
    let r2 = run(&q, 0);
    for (comp, name) in channels {
        let (a, b) = (channel(r, comp, name), channel(&r2, comp, name));
        assert_eq!(a.len(), b.len(), "{tag}: {comp}:{name} sample count");
        let range =
            a.iter().cloned().fold(f64::NEG_INFINITY, f64::max) - a.iter().cloned().fold(f64::INFINITY, f64::min);
        let dev = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max) / range.max(1e-300);
        assert!(
            dev <= 1e-12,
            "{tag}: {comp}:{name} differs between the run of the migrated file and the run of the reloaded file by {dev:.3e} of its range (limit 1e-12)"
        );
    }
}

#[test]
fn format0_gas_blowdown_opens_migrates_runs_and_saves() {
    let (p, before, log) = open("format0_gas_blowdown.json");
    assert_eq!(before, 0, "the fixture is a format-0 file");
    assert_eq!(p.format, FORMAT);
    assert!(log.iter().any(|l| l.contains("renamed")), "migration log does not mention the renamed names: {log:?}");
    // old spellings are gone, new ones carry the values
    assert_eq!(num(&p, "Tank", "T_wall"), Some(350.0), "t_wall -> T_wall");
    assert!(
        p.components.iter().find(|c| c.name == "Tank").unwrap().params.get("t_wall").is_none(),
        "t_wall left behind"
    );
    let ambient = p.components.iter().find(|c| c.name == "Atmosphere").unwrap().id;
    assert!(
        p.connections
            .iter()
            .any(|k| (k.b.comp == ambient && k.b.interface == "node")
                || (k.a.comp == ambient && k.a.interface == "node")),
        "the ambient connection did not move to interface 'node'"
    );
    assert!(
        !p.connections.iter().any(|k| k.a.interface == "port" || k.b.interface == "port"),
        "an old 'port' interface name is left"
    );
    // same physics as the current example
    let cur = demo_id("gas_blowdown");
    for (comp, key) in [("Tank", "v"), ("Tank", "p0"), ("Tank", "T0"), ("Orifice", "d"), ("Orifice", "cd")] {
        assert_eq!(
            num(&p, comp, key),
            num(&cur, comp, key),
            "{comp}.{key} differs from the current gas_blowdown example"
        );
    }
    // closed forms
    let r = run(&p, 0);
    let (g, rgas, a, cd, p0, t0) = (1.4_f64, 287.05_f64, std::f64::consts::PI * 0.0025_f64.powi(2), 0.8, 1.0e6, 300.0);
    let choked = cd * a * p0 * (g / (rgas * t0)).sqrt() * (2.0 / (g + 1.0)).powf((g + 1.0) / (2.0 * (g - 1.0)));
    let peak = channel(&r, "Orifice", "mass flow").into_iter().fold(0.0, f64::max);
    assert_rel_close(peak, choked, 0.01, "peak orifice mass flow vs choked-flow formula");
    let t_isen = t0 * (101325.0_f64 / p0).powf((g - 1.0) / g);
    assert_rel_close(last(&r, "Tank", "temperature"), t_isen, 0.015, "final tank temperature vs isentropic blowdown");
    assert_rel_close(last(&r, "Tank", "pressure"), 101325.0, 1e-3, "final tank pressure vs ambient");
    save_reload_rerun("f0", &p, &r, &[("Tank", "pressure"), ("Tank", "temperature"), ("Orifice", "mass flow")]);
}

#[test]
fn format2_free_fall_sphere_opens_migrates_runs_and_saves() {
    let (p, before, log) = open("format2_free_fall_sphere.json");
    assert_eq!(before, 2, "the fixture is a format-2 file");
    assert_eq!(p.format, FORMAT);
    let ball = p.components.iter().find(|c| c.name == "Ball").unwrap();
    assert!(
        !ball.params.contains_key("size") && !ball.params.contains_key("shape"),
        "legacy shape / size attributes left on the body (log: {log:?})"
    );
    assert!(ball.geom.is_some(), "the body has no geometry asset after migration (log: {log:?})");
    let r = run(&p, 0);
    let t = *r.time.last().unwrap();
    assert!((t - 1.0).abs() < 1e-9, "end time {t}");
    close(last(&r, "Ball", "position z"), 10.0 - 0.5 * 9.81 * t * t, 2e-3, "z(t) = z0 - g t^2 / 2");
    close(last(&r, "Ball", "position x"), 2.0 * t, 1e-6, "x(t) = 2 t");
    save_reload_rerun("f2", &p, &r, &[("Ball", "position z"), ("Ball", "position x")]);
}

#[test]
fn format3_rc_step_opens_migrates_runs_and_saves() {
    let (p, before, _log) = open("format3_rc_step.json");
    assert_eq!(before, 3, "the fixture is a format-3 file");
    assert_eq!(p.format, FORMAT);
    assert_eq!(p.physics_flags.baseline_version, "0.4.0-legacy", "a file older than the stamp is marked as legacy");
    let r = run(&p, 0);
    let t = *r.time.last().unwrap();
    close(last(&r, "C1", "voltage"), 5.0 * (1.0 - (-t / 1e-3).exp()), 1e-3, "v_C at the end of the RC step");
    save_reload_rerun("f3", &p, &r, &[("C1", "voltage")]);
}

#[test]
fn migration_is_idempotent_for_every_fixture() {
    for name in [
        "format0_gas_blowdown.json",
        "format1_spring_mass.json",
        "format2_free_fall_sphere.json",
        "format3_rc_step.json",
        "format4_thermal_rc_material_table.json",
    ] {
        let (mut p, _, _) = open(name);
        let once = p.clone();
        let log = omp::migrate::migrate(&mut p);
        assert_eq!(p, once, "{name}: a second migration changed the model (log: {log:?})");
    }
}
