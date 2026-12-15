//! Nonstandard perturbation and stress-test suite for OpenMultiPhysics.
//!
//! All tests in this module are marked `#[ignore]` so routine `cargo test` runs remain fast.
//!
//! The fast, deterministic checks of this suite that have a closed-form or conservation-law reference also run by
//! default in their physics modules: HHT against Newmark on constrained mechanisms (`solver/robust_hht_newmark_*`),
//! solver swap parity (`solver/robust_*_solver_swap_*`), multi-rate energy closure
//! (`solver/robust_multirate_energy_closure`) and first- and second-law efficiency bounds
//! (`core/efficiency_bounds_*`). The tests kept here are the registry-wide sweeps (time budget: roughly 30 to 60
//! minutes per sweep in release mode, each eligible example runs once; narrow it with `OMP_PERTURB_FILTER`), the
//! optimization runs and the long (5x) transients.
//! Run the entire suite on demand with:
//! ```text
//! cargo test --release -p omp --test perturbation -- --ignored
//! ```
//! Or run a single submodule / test filter, e.g.:
//! ```text
//! cargo test --release -p omp --test perturbation -- --ignored run_setup_solvers
//! OMP_PERTURB_FILTER=spring_chain cargo test --release -p omp --test perturbation -- --ignored sweep_dt_half
//! ```

#[path = "../common/mod.rs"]
mod common;

use common::*;
use omp::audit::{AuditStatus, PhysicsAudit, audit_case};

/// Returns all validation error messages (`issue.error == true`) of `p`.
pub fn validation_error_texts(p: &Project) -> Vec<String> {
    omp::validate::validate(p)
        .into_iter()
        .filter(|i| i.error)
        .map(|i| i.text(p))
        .collect()
}

/// Returns all validation warning messages (`issue.error == false`) of `p`.
pub fn validation_warning_texts(p: &Project) -> Vec<String> {
    omp::validate::validate(p)
        .into_iter()
        .filter(|i| !i.error)
        .map(|i| i.text(p))
        .collect()
}

/// Asserts that every time sample, channel series, metric, curve, spectrum, and mode in `r` is finite.
pub fn assert_all_finite(label: &str, r: &CaseResult) {
    assert!(
        r.time.iter().all(|t| t.is_finite()),
        "{label}: non-finite time sample"
    );
    for (ch, series) in r.channels.iter().zip(&r.data) {
        assert!(
            series.iter().all(|v| v.is_finite()),
            "{label}: non-finite value in channel '{} | {}'",
            ch.comp,
            ch.name
        );
    }
    for (comp, name, val, _) in &r.metrics {
        assert!(
            val.is_finite(),
            "{label}: non-finite metric '{comp} | {name}' = {val}"
        );
    }
    for cv in &r.curves {
        assert!(
            cv.x.iter().all(|v| v.is_finite()) && cv.y.iter().all(|v| v.is_finite()),
            "{label}: non-finite curve '{} | {}'",
            cv.comp,
            cv.name
        );
    }
    for sp in &r.spectra {
        assert!(
            sp.freq.iter().all(|v| v.is_finite()) && sp.data.iter().all(|v| v.is_finite()),
            "{label}: non-finite spectrum '{} | {}'",
            sp.comp,
            sp.name
        );
    }
    for (k, m) in r.modes.iter().enumerate() {
        assert!(
            m.freq.is_finite() && m.damping.is_finite(),
            "{label}: non-finite mode {}: freq={}, damping={}",
            k + 1,
            m.freq,
            m.damping
        );
    }
}

/// Runs [`audit_case`] and asserts [`AuditStatus::Pass`].
pub fn assert_audit_pass(label: &str, p: &Project, r: &CaseResult) -> PhysicsAudit {
    let audit = audit_case(p, r);
    assert_eq!(
        audit.status,
        AuditStatus::Pass,
        "{label}: physics audit expected Pass, got {:?} ({})",
        audit.status,
        audit.summary
    );
    audit
}

/// Runs [`audit_case`] and asserts the audit status is not [`AuditStatus::Fail`].
pub fn assert_audit_not_fail(label: &str, p: &Project, r: &CaseResult) -> PhysicsAudit {
    let audit = audit_case(p, r);
    assert_ne!(
        audit.status,
        AuditStatus::Fail,
        "{label}: physics audit failed ({})",
        audit.summary
    );
    audit
}

/// Maximum absolute value in a slice (0.0 if empty).
pub fn max_abs(xs: &[f64]) -> f64 {
    xs.iter().copied().map(f64::abs).fold(0.0_f64, f64::max)
}

/// Scales numeric component attributes (and any positive `Vec3` inertia entries) matching `keys` by `factor`.
/// Also scales case parameters referenced via `Value::Param(name)` by the same factor.
pub fn scale_param_keys(p: &mut Project, keys: &[&str], factor: f64) {
    let mut param_names: Vec<String> = Vec::new();
    for c in &mut p.components {
        for &k in keys {
            if let Some(val) = c.params.get_mut(k) {
                match val {
                    Value::Num(x) if x.is_finite() && *x > 0.0 => *x *= factor,
                    Value::Vec3(v) if k == "inertia" => {
                        for xi in v.iter_mut() {
                            if xi.is_finite() && *xi > 0.0 {
                                *xi *= factor;
                            }
                        }
                    }
                    Value::Param(name) => {
                        if !param_names.contains(name) {
                            param_names.push(name.clone());
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    for cp in &mut p.cases.params {
        if param_names.contains(&cp.name) {
            for v in &mut cp.values {
                if v.is_finite() && *v > 0.0 {
                    *v *= factor;
                }
            }
        }
    }
}

/// Zeroes damping attributes matching `keys` (including referenced case parameters).
pub fn zero_param_keys(p: &mut Project, keys: &[&str]) {
    let mut param_names: Vec<String> = Vec::new();
    for c in &mut p.components {
        for &k in keys {
            if let Some(val) = c.params.get_mut(k) {
                match val {
                    Value::Num(x) if x.is_finite() && *x > 0.0 => *x = 0.0,
                    Value::Param(name) => {
                        if !param_names.contains(name) {
                            param_names.push(name.clone());
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    for cp in &mut p.cases.params {
        if param_names.contains(&cp.name) {
            for v in &mut cp.values {
                if v.is_finite() && *v > 0.0 {
                    *v = 0.0;
                }
            }
        }
    }
}

/// Returns `Some(reason)` if any energy-efficiency channel or metric in `r` lies outside
/// `[-1e-3, 1.001]` (scaled by `0.01` when unit is `"%"`), i.e., exceeds `100.1%` or drops below
/// `-0.1%`. Excludes non-energy ratios whose physical values can legitimately exceed unity
/// (`"inefficiency"`, `"radiation efficiency"`, `"volumetric efficiency"`, `"stroke efficiency"`).
pub fn check_energy_efficiencies_le_100(r: &CaseResult) -> Option<String> {
    fn is_energy_efficiency(name: &str, unit: &str) -> bool {
        let u = unit.trim();
        if u != "-" && u != "%" && !u.is_empty() {
            return false;
        }
        let n = name.to_lowercase();
        if n.contains("inefficiency")
            || n.contains("radiation efficiency")
            || n.contains("volumetric efficiency")
            || n.contains("stroke efficiency")
        {
            return false;
        }
        n.contains("efficiency") || n.contains("eff_pct")
    }

    for (ch, series) in r.channels.iter().zip(&r.data) {
        if !is_energy_efficiency(&ch.name, &ch.unit) {
            continue;
        }
        let scale = if ch.unit.trim() == "%" { 0.01 } else { 1.0 };
        for &v in series {
            if !v.is_finite() {
                continue;
            }
            let e = v * scale;
            if !(-1e-3..=1.001).contains(&e) {
                return Some(format!(
                    "energy efficiency channel '{} | {}' [{}] = {:.6} (normalized {:.6}) outside [-1e-3, 1.001]",
                    ch.comp, ch.name, ch.unit, v, e
                ));
            }
        }
    }

    for (comp, name, val, unit) in &r.metrics {
        if !val.is_finite() || !is_energy_efficiency(name, unit) {
            continue;
        }
        let scale = if unit.trim() == "%" { 0.01 } else { 1.0 };
        let e = *val * scale;
        if !(-1e-3..=1.001).contains(&e) {
            return Some(format!(
                "energy efficiency metric '{comp} | {name}' [{unit}] = {val:.6} (normalized {e:.6}) outside [-1e-3, 1.001]"
            ));
        }
    }

    None
}

/// Asserts that every finite energy-efficiency channel sample and metric in `r` lies within
/// `[-1e-3, 1.001]` (strictly `<= 100.1%` after `%` -> dimensionless scaling).
pub fn assert_energy_efficiencies_le_100(label: &str, r: &CaseResult) {
    if let Some(msg) = check_energy_efficiencies_le_100(r) {
        panic!("{label}: {msg}");
    }
}

/// Extends a transient study duration by `5x` (`t_end *= 5.0`), disables early periodic
/// auto-stopping (`auto_stop_periodic = false`), and leaves `dt` untouched. Only caps `out_dt`
/// for heavy 3D field/particle component kinds (`cfd_*`, `sph_*`, `mpm_*`, `vbd_*`, `fe_solid`,
/// `dem_cloud`, `particle_cloud`) when `t_end / out_dt > 600.0` so frame/field memory stays bounded.
pub fn extend_transient_5x(p: &mut Project) {
    p.study.t_end *= 5.0;
    p.study.auto_stop_periodic = false;
    let is_heavy_3d = p.components.iter().any(|c| {
        let k = c.kind.as_str();
        k.starts_with("cfd_")
            || k.starts_with("sph_")
            || k.starts_with("mpm_")
            || k.starts_with("vbd_")
            || matches!(k, "fe_solid" | "dem_cloud" | "particle_cloud")
    });
    if is_heavy_3d
        && p.study.t_end > 0.0
        && (p.study.out_dt <= 0.0 || p.study.t_end / p.study.out_dt > 600.0)
    {
        p.study.out_dt = (p.study.t_end / 600.0).max(p.study.dt);
    }
}

/// Sets a single parameter on the first component whose `name` matches `comp_name`.
pub fn set_comp_attr(p: &mut Project, comp_name: &str, key: &str, v: Value) {
    let c = p
        .components
        .iter_mut()
        .find(|c| c.name == comp_name)
        .unwrap_or_else(|| panic!("component '{comp_name}' not found in '{}'", p.name));
    c.params.insert(key.into(), v);
}

mod circuit_nonstandard_regimes;
mod contact_fea_and_mechanics_extremes;
mod continuum_mpm_vbd_hydroelastic;
mod demo_sweep_perturbations;
mod electrochem_fluids_and_verticals;
mod new_features_perturbation;
mod run_setup_integrators;
mod run_setup_multirate_adaptive;
mod run_setup_solvers;
mod sph_and_liquid_viz;
mod staggered_coupling_perturbations;
mod tendon_robotics_sensors_and_formats;
mod thermal_and_refrig_extremes;
mod time_extend_and_efficiency;
mod topopt_perturbations_and_sensitivity;
