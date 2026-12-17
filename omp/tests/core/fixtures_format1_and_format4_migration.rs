//! Frozen format-1 and format-4 model files open, migrate cleanly, reproduce closed-form physics,
//! round-trip through `.ompr` save/reload, and satisfy strict migration idempotency.
//!
//! Format history note:
//! * Format 1 introduced post-v1 `interface` keys and unified attribute names (between format 0
//!   and format 2, prior to subassemblies and shared geometry assets; no public release tag emitted
//!   format 1, as v0.5.0 onward writes format 4). The synthetic `format1_spring_mass.json` fixture
//!   exercises the format-1 path: `renames_v1` must not run, legacy inline `body` `shape`/`size`
//!   attributes must migrate to a `GeometryAsset` (`Sphere`, radius 0.05 m), and `baseline_version`
//!   is stamped `"0.4.0-legacy"`.
//! * Format 4 (`FORMAT = 4`) is the current model format, adding project-level `materials`,
//!   1D/2D/3D `tables`, and explicit `physics_flags.baseline_version`. The frozen
//!   `format4_thermal_rc_material_table.json` fixture verifies that loading and migrating a current
//!   format-4 model leaves the project and its `physics_flags`, `materials`, and `tables` untouched
//!   with an empty migration log, and that save/reload preserves them losslessly.
//!
//! Independent closed-form references and tolerances:
//! * Spring-mass oscillator (format 1): $m = 1\text{ kg}$, $k = 100\text{ N/m}$, $c = 0$,
//!   $l_0 = 1\text{ m}$, released from $z_0 = -1\text{ m}$ under $g = 9.81\text{ m/s}^2$.
//!   Exact vertical motion:
//!   $$z(t) = -1 - \frac{mg}{k}\bigl(1 - \cos(\omega t)\bigr), \qquad \omega = \sqrt{\frac{k}{m}} = 10\text{ rad/s}.$$
//!   Minimum elevation $z_{\min} = -1 - 2mg/k = -1.1962\text{ m}$ (tolerance $2 \times 10^{-4}\text{ m}$);
//!   at $t = 1.0\text{ s}$, $z(1) = -1.180313\text{ m}$ and $v_z(1) = -(mg/\omega)\sin(10) = 0.533685\text{ m/s}$
//!   (tolerances $5 \times 10^{-4}\text{ m}$ and $1 \times 10^{-3}\text{ m/s}$ for HHT-$\alpha$ at
//!   $\Delta t = 5 \times 10^{-4}\text{ s}$, $\omega \Delta t = 5 \times 10^{-3}$).
//! * Lumped thermal RC with format-4 material and 1D table (format 4): $P = 10\text{ W}$,
//!   $C = 50\text{ J/K}$, $R = 2\text{ K/W}$ ($\tau = RC = 100\text{ s}$), $T_a = 300\text{ K}$.
//!   Exact temperature and resistor heat flow:
//!   $$T(t) = T_a + P R \bigl(1 - e^{-t/\tau}\bigr), \qquad Q_R(t) = P\bigl(1 - e^{-t/\tau}\bigr).$$
//!   At $t = \tau = 100\text{ s}$, $T(\tau) = 312.6424\text{ K}$ (tolerance $0.05\text{ K}$ for
//!   implicit Euler at $\Delta t / \tau = 5 \times 10^{-3}$, first-order error $\approx 0.018\text{ K}$);
//!   at $t = 5\tau = 500\text{ s}$, $T(500) = 319.8652\text{ K}$ (tolerance $5 \times 10^{-3}\text{ K}$)
//!   and $Q_R(500) = 9.9326\text{ W}$ (tolerance $5 \times 10^{-3}\text{ W}$).
//!   Project-level material `custom_copper_alloy` resolves `k_th` via `Table1D("k_alloy", "T")` to
//!   exactly $395.0\text{ W/(m}\cdot\text{K)}$ at $T = 350\text{ K}$ and `youngs` via `Poly` to
//!   $1.2 \times 10^{11} - 4 \times 10^7 (350 - 293.15) = 1.17726 \times 10^{11}\text{ Pa}$
//!   (tolerance $10^{-12}$ relative, exact arithmetic).

use crate::common::*;
use omp::geom::{GeomOp, ParamNum};
use omp::materials::MaterialState;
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

fn open_raw(name: &str) -> Project {
    let (p, results) = omp::run::load_file(&fixture(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
    assert!(results.is_empty(), "{name}: plain model fixture must not embed results");
    p
}

fn save_reload_rerun(tag: &str, p: &Project, r: &CaseResult, channels: &[(&str, &str)]) {
    let tmp = Temp::new(tag);
    omp::run::save_file(&tmp.0, p, Some(std::slice::from_ref(r))).unwrap();
    let (mut q, rs) = omp::run::load_file(&tmp.0).unwrap();
    assert_eq!(rs.len(), 1, "{tag}: expected 1 stored result, loaded {}", rs.len());
    assert_eq!(&q, p, "{tag}: model changed across .ompr save/reload");
    let log = omp::migrate::migrate(&mut q);
    assert!(log.is_empty(), "{tag}: migrating reloaded model produced log entries: {log:?}");
    assert_eq!(&q, p, "{tag}: migrating reloaded model changed it");
    assert_eq!(q.format, FORMAT, "{tag}: reloaded format {} != current {FORMAT}", q.format);
    let r2 = run(&q, 0);
    for (comp, name) in channels {
        let (a, b) = (channel(r, comp, name), channel(&r2, comp, name));
        assert_eq!(a.len(), b.len(), "{tag}: {comp}:{name} sample count mismatch");
        let range =
            a.iter().cloned().fold(f64::NEG_INFINITY, f64::max) - a.iter().cloned().fold(f64::INFINITY, f64::min);
        let dev = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max) / range.max(1e-300);
        assert!(dev <= 1e-12, "{tag}: {comp}:{name} differs after reload by {dev:.3e} of range (limit 1e-12)");
    }
}

#[test]
fn format1_spring_mass_opens_migrates_runs_and_saves() {
    let mut p = open_raw("format1_spring_mass.json");
    assert_eq!(p.format, 1, "fixture must be format 1");
    assert!(p.subs.is_empty(), "format-1 fixture has no subassemblies");
    assert!(p.geometries.is_empty(), "format-1 fixture has no geometry assets before migration");

    let log = omp::migrate::migrate(&mut p);
    assert_eq!(p.format, FORMAT, "format 1 must upgrade to current FORMAT {FORMAT}");
    assert!(!log.iter().any(|l| l.contains("renamed")), "format-1 file must not trigger format-0 renames_v1: {log:?}");
    assert_eq!(
        p.physics_flags.baseline_version, "0.4.0-legacy",
        "format-1 migration must stamp legacy baseline_version"
    );

    let mass = p.components.iter().find(|c| c.name == "Mass").expect("Mass component missing");
    assert!(
        !mass.params.contains_key("shape") && !mass.params.contains_key("size"),
        "legacy body shape/size attributes remained after migration: {:?}",
        mass.params
    );
    let geom_ref = mass.geom.as_ref().expect("Mass did not receive a GeometryAsset");
    let asset = p.geometry(geom_ref.asset_id).expect("Mass GeometryAsset missing from project");
    assert!(
        matches!(
            asset.features.first().map(|f| &f.shape),
            Some(GeomOp::Sphere { radius: ParamNum::Num(r), .. }) if (*r - 0.05).abs() < 1e-12
        ),
        "expected Sphere(radius = 0.05) after format-1 migration, got {:?}",
        asset.features
    );

    // Second migration is strictly idempotent.
    let migrated_once = p.clone();
    let log2 = omp::migrate::migrate(&mut p);
    assert!(log2.is_empty(), "format-1 second migration logged changes: {log2:?}");
    assert_eq!(p, migrated_once, "format-1 second migration mutated the project");

    // Closed-form spring-mass verification.
    let r = run(&p, 0);
    let t = *r.time.last().unwrap();
    assert!((t - 1.0).abs() < 1e-9, "unexpected end time {t}");
    let (m, k, g) = (1.0_f64, 100.0_f64, 9.81_f64);
    let omega = (k / m).sqrt();
    let z_exact = -1.0 - (m * g / k) * (1.0 - (omega * t).cos());
    let vz_exact = -(m * g / omega) * (omega * t).sin();
    let z_min_exact = -1.0 - 2.0 * m * g / k;
    let z_series = channel(&r, "Mass", "position z");
    let z_min = z_series.iter().cloned().fold(f64::INFINITY, f64::min);
    close(z_min, z_min_exact, 2e-4, "spring-mass minimum elevation z_min");
    close(last(&r, "Mass", "position z"), z_exact, 5e-4, "spring-mass z(t_end)");
    close(last(&r, "Mass", "velocity z"), vz_exact, 1e-3, "spring-mass vz(t_end)");

    save_reload_rerun("f1", &p, &r, &[("Mass", "position z"), ("Mass", "velocity z")]);
}

#[test]
fn format4_thermal_rc_material_table_roundtrips_and_is_idempotent() {
    assert_eq!(FORMAT, 5, "fixture targets previous FORMAT = 4 migrating to current FORMAT = 5");

    let raw = open_raw("format4_thermal_rc_material_table.json");
    assert_eq!(raw.format, 4, "fixture must be format 4");
    assert_eq!(raw.physics_flags.baseline_version, "0.6.0");
    assert_eq!(raw.materials.len(), 1, "expected 1 project-level MaterialDef");
    assert_eq!(raw.tables.len(), 1, "expected 1 project-level TableAsset");

    let mut p = raw.clone();
    let log = omp::migrate::migrate(&mut p);
    assert!(log.is_empty(), "migrating a frozen format-4 fixture without CAD assemblies must emit no log entries: {log:?}");
    assert_eq!(p.format, FORMAT, "migrating format-4 fixture must bump format to {FORMAT}");
    let mut expected = raw.clone();
    expected.format = FORMAT;
    assert_eq!(p, expected, "migrating a frozen format-4 fixture must preserve all fields except format");
    assert_eq!(p.physics_flags.baseline_version, "0.6.0", "explicit format-4 baseline_version must be preserved");

    // Second migration is strictly idempotent.
    let migrated_once = p.clone();
    let log2 = omp::migrate::migrate(&mut p);
    assert!(log2.is_empty(), "second format-4 migration logged entries: {log2:?}");
    assert_eq!(p, migrated_once, "second format-4 migration mutated the project");

    // Verify format-4 material and table asset evaluation.
    let mat = p.material("custom_copper_alloy").expect("custom_copper_alloy material missing");
    let st350 = MaterialState::at_temp_k(350.0);
    let k_350 = mat.eval_prop("k_th", &st350, &p.tables).expect("k_th table evaluation failed");
    close(k_350, 395.0, 1e-12, "Table1D k_th(350 K)");
    let e_350 = mat.eval_prop("youngs", &st350, &p.tables).expect("youngs Poly evaluation failed");
    let e_ref = 1.2e11 - 4.0e7 * (350.0 - 293.15);
    assert_rel_close(e_350, e_ref, 1e-12, "Poly youngs(350 K)");

    // Closed-form lumped thermal RC verification.
    let r = run(&p, 0);
    let (pw, c_th, r_th, ta) = (10.0_f64, 50.0_f64, 2.0_f64, 300.0_f64);
    let tau = r_th * c_th;
    let temp = channel(&r, "M", "temperature");
    let k_tau = r.time.iter().position(|x| *x >= tau - 1e-9).expect("t = tau sample missing");
    let t_tau_exact = ta + pw * r_th * (1.0 - (-r.time[k_tau] / tau).exp());
    close(temp[k_tau], t_tau_exact, 0.05, "thermal RC T(tau)");

    let t_end = *r.time.last().unwrap();
    assert!((t_end - 500.0).abs() < 1e-9, "unexpected end time {t_end}");
    let t_end_exact = ta + pw * r_th * (1.0 - (-t_end / tau).exp());
    let q_end_exact = pw * (1.0 - (-t_end / tau).exp());
    close(last(&r, "M", "temperature"), t_end_exact, 5e-3, "thermal RC T(5*tau)");
    close(last(&r, "R", "heat flow"), q_end_exact, 5e-3, "thermal RC Q_R(5*tau)");

    save_reload_rerun("f4", &p, &r, &[("M", "temperature"), ("R", "heat flow")]);
}
