//! Nonstandard perturbation and stress-test suite for OpenMultiPhysics.
//!
//! All tests in this module are marked `#[ignore]` so routine `cargo test` runs remain fast.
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
mod run_setup_integrators;
mod run_setup_multirate_adaptive;
mod run_setup_solvers;
mod sph_and_liquid_viz;
mod tendon_robotics_sensors_and_formats;
mod thermal_and_refrig_extremes;
mod topopt_perturbations_and_sensitivity;
