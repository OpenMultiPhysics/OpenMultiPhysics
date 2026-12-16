//! Parametric field ROM: POD of the training fields plus one regressor per POD coefficient
//! (Gaussian process, polynomial chaos, RBF or MLP from [`crate::opt::surrogate`]), predicting the
//! field and its standard deviation at a new parameter vector.
//!
//! `x(μ) ≈ x̄ + Σ_k φ_k â_k(μ)` with `â_k` the regressor of coefficient `k` trained on
//! `a_k(μ_j) = φ_kᵀ W (x(μ_j) − x̄)` (Hesthaven & Ubbiali 2018, *J. Comput. Phys.* 363, 55–78,
//! "POD-NN"; Guo & Hesthaven 2018, *CMAME* 341, 807–826, "POD-GPR"). The coefficients of a POD basis
//! are uncorrelated over the training set, so the regressors are fitted independently and the
//! predictive variance of the field is `Var x_i = Σ_k φ_ik² σ_k²(μ) + τ_i`, where `σ_k` is the GP
//! standard deviation of coefficient `k` (0 for deterministic regressors) and `τ_i` the mean squared
//! projection residual of the training fields at degree of freedom `i` (truncation floor).
//!
//! Prediction cost: `r` regressor evaluations plus one GEMV of the `n × r` basis (and a second pass for
//! the standard deviation), parallel over node blocks: about 1 ms for `n = 10⁵`, `r = 20`.

use super::pod::{Pod, PodOptions};
use super::snapshots::{FieldMesh, FieldMeta, SnapshotSet};
use crate::opt::schema::{SurrogateConfig, SurrogateDiagnostics, SurrogateKind};
use crate::opt::surrogate::SurrogateModel;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Regressor family of the POD coefficients.
pub fn parse_kind(s: &str) -> Result<SurrogateKind, String> {
    match s.trim().to_ascii_lowercase().replace(['-', ' '], "_").as_str() {
        "" | "auto" | "gp" | "gpr" | "kriging" | "gp_matern52" | "gpmatern52" | "pod_gp" => {
            Ok(SurrogateKind::GpMatern52)
        }
        "pce" | "pod_pce" | "polynomial_chaos" => Ok(SurrogateKind::Pce),
        "rbf" | "pod_rbf" => Ok(SurrogateKind::Rbf),
        "pinn" | "mlp" | "nn" | "pod_nn" | "mlppinn" | "mlp_pinn" => Ok(SurrogateKind::MlpPinn),
        other => Err(format!("unknown ROM regressor '{other}' (auto, gp, pce, rbf, mlp)")),
    }
}

/// Options of [`FieldRom::train`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FieldRomOptions {
    pub pod: PodOptions,
    pub kind: SurrogateKind,
    pub surrogate: SurrogateConfig,
    pub seed: u64,
    /// add the training projection residual to the predictive variance
    pub truncation_variance: bool,
}

impl Default for FieldRomOptions {
    fn default() -> Self {
        FieldRomOptions {
            pod: PodOptions::default(),
            kind: SurrogateKind::GpMatern52,
            surrogate: SurrogateConfig::default(),
            seed: 1,
            truncation_variance: true,
        }
    }
}

/// Serializable content of a [`FieldRom`]: basis, training coefficients and settings. The regressors are
/// refitted from it on load (deterministic seeds), which keeps the file independent of their internals.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FieldRomFile {
    pub format: u32,
    pub meta: FieldMeta,
    pub param_names: Vec<String>,
    #[serde(default)]
    pub param_units: Vec<String>,
    pub bounds: Vec<(f64, f64)>,
    pub pod: Pod,
    pub train_params: Vec<Vec<f64>>,
    /// POD coefficients of every training field (`train_coeffs[j][k]`)
    pub train_coeffs: Vec<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trunc_var: Option<Vec<f64>>,
    pub opts: FieldRomOptions,
}

/// Current version of the field ROM file format.
pub const FIELD_ROM_FORMAT: u32 = 1;

/// A trained parametric field ROM.
#[derive(Clone, Debug)]
pub struct FieldRom {
    meta: FieldMeta,
    param_names: Vec<String>,
    param_units: Vec<String>,
    bounds: Vec<(f64, f64)>,
    pod: Pod,
    regressors: Vec<SurrogateModel>,
    train_params: Vec<Vec<f64>>,
    train_coeffs: Vec<Vec<f64>>,
    trunc_var: Option<Vec<f64>>,
    opts: FieldRomOptions,
    stochastic: bool,
}

impl FieldRom {
    /// Trains a field ROM on fields `fields[j]` computed at parameters `params[j]` (order of `param_names`).
    /// `bounds`: the design range of every parameter (`None`: the range of the samples).
    pub fn train(
        params: &[Vec<f64>],
        fields: &[Vec<f64>],
        param_names: Vec<String>,
        bounds: Option<Vec<(f64, f64)>>,
        meta: FieldMeta,
        opts: &FieldRomOptions,
    ) -> Result<FieldRom, String> {
        let m = params.len();
        if m < 2 || fields.len() != m {
            return Err(format!(
                "a field ROM needs at least 2 samples with one field each (got {m} parameter sets, {} fields)",
                fields.len()
            ));
        }
        let d = param_names.len();
        if d == 0 {
            return Err("a field ROM needs at least one parameter".into());
        }
        if let Some((j, p)) = params.iter().enumerate().find(|(_, p)| p.len() != d) {
            return Err(format!("sample {j} has {} parameters, expected {d}", p.len()));
        }
        let bounds = match bounds {
            Some(b) if b.len() == d => b,
            Some(b) => return Err(format!("{} bounds for {d} parameters", b.len())),
            None => {
                let mut b = vec![(f64::INFINITY, f64::NEG_INFINITY); d];
                for p in params {
                    for k in 0..d {
                        b[k].0 = b[k].0.min(p[k]);
                        b[k].1 = b[k].1.max(p[k]);
                    }
                }
                b
            }
        };
        let pod = Pod::fit(fields, &opts.pod)?;
        let train_coeffs: Vec<Vec<f64>> = fields.iter().map(|f| pod.project(f)).collect();
        let trunc_var = if opts.truncation_variance && pod.rank < fields.len() {
            let n = pod.n_dof;
            let mut tv = vec![0.0_f64; n];
            for (f, a) in fields.iter().zip(&train_coeffs) {
                let xr = pod.reconstruct(a);
                for i in 0..n {
                    let e = f[i] - xr[i];
                    tv[i] += e * e;
                }
            }
            let inv = 1.0 / m as f64;
            tv.iter_mut().for_each(|v| *v *= inv);
            if tv.iter().any(|v| *v > 0.0) { Some(tv) } else { None }
        } else {
            None
        };
        let file = FieldRomFile {
            format: FIELD_ROM_FORMAT,
            meta,
            param_names,
            param_units: vec![],
            bounds,
            pod,
            train_params: params.to_vec(),
            train_coeffs,
            trunc_var,
            opts: opts.clone(),
        };
        FieldRom::from_file(file)
    }

    /// Trains on a snapshot set (one field per snapshot, the snapshot parameters as inputs).
    pub fn from_snapshots(
        set: &SnapshotSet,
        bounds: Option<Vec<(f64, f64)>>,
        opts: &FieldRomOptions,
    ) -> Result<FieldRom, String> {
        let mut rom =
            FieldRom::train(&set.params, &set.snapshots, set.param_names.clone(), bounds, set.meta.clone(), opts)?;
        rom.param_units = set.param_units.clone();
        Ok(rom)
    }

    /// Rebuilds the ROM from its file content (fits the regressors).
    pub fn from_file(f: FieldRomFile) -> Result<FieldRom, String> {
        let r = f.pod.rank;
        let d = f.param_names.len();
        if f.bounds.len() != d {
            return Err(format!("field ROM file: {} bounds for {d} parameters", f.bounds.len()));
        }
        if f.train_coeffs.len() != f.train_params.len() || f.train_coeffs.iter().any(|a| a.len() != r) {
            return Err("field ROM file: training coefficients do not match the basis".into());
        }
        let x_unit: Vec<Vec<f64>> = f.train_params.iter().map(|p| encode(&f.bounds, p)).collect();
        let kind = f.opts.kind;
        let cfg = f.opts.surrogate.clone();
        let seed = f.opts.seed;
        let regressors: Vec<SurrogateModel> = (0..r)
            .into_par_iter()
            .map(|k| {
                let y: Vec<f64> = f.train_coeffs.iter().map(|a| a[k]).collect();
                SurrogateModel::fit_unit(kind, &x_unit, &y, &cfg, seed.wrapping_add(k as u64))
                    .map_err(|e| format!("POD coefficient {k}: {e}"))
            })
            .collect::<Result<_, _>>()?;
        let stochastic = regressors.iter().any(|m| matches!(m, SurrogateModel::Gp(_) | SurrogateModel::CoKriging(_)));
        Ok(FieldRom {
            meta: f.meta,
            param_names: f.param_names,
            param_units: f.param_units,
            bounds: f.bounds,
            pod: f.pod,
            regressors,
            train_params: f.train_params,
            train_coeffs: f.train_coeffs,
            trunc_var: f.trunc_var,
            opts: f.opts,
            stochastic,
        })
    }

    /// The serializable content.
    pub fn to_file(&self) -> FieldRomFile {
        FieldRomFile {
            format: FIELD_ROM_FORMAT,
            meta: self.meta.clone(),
            param_names: self.param_names.clone(),
            param_units: self.param_units.clone(),
            bounds: self.bounds.clone(),
            pod: self.pod.clone(),
            train_params: self.train_params.clone(),
            train_coeffs: self.train_coeffs.clone(),
            trunc_var: self.trunc_var.clone(),
            opts: self.opts.clone(),
        }
    }

    /// Writes the ROM as gzip-compressed JSON (`.omprom`).
    pub fn save(&self, path: &Path) -> Result<(), String> {
        super::io::write_gz_json(path, &super::io::RomFile::Field(self.to_file()))
    }

    /// Reads a ROM written by [`FieldRom::save`].
    pub fn load(path: &Path) -> Result<FieldRom, String> {
        match super::io::read_gz_json(path)? {
            super::io::RomFile::Field(f) => FieldRom::from_file(f),
            _ => Err(format!("{} holds a dynamic ROM, not a field ROM", path.display())),
        }
    }

    /// Predicted field at `params` and, when the ROM has one (GP regressors or truncation variance), its
    /// standard deviation (same length and location as the field).
    pub fn predict(&self, params: &[f64]) -> (Vec<f64>, Option<Vec<f64>>) {
        let n = self.pod.n_dof;
        let mut f = vec![0.0; n];
        if self.has_std() {
            let mut s = vec![0.0; n];
            self.predict_into(params, &mut f, Some(s.as_mut_slice()));
            (f, Some(s))
        } else {
            self.predict_into(params, &mut f, None);
            (f, None)
        }
    }

    /// [`FieldRom::predict`] into preallocated buffers of length [`FieldRom::n_dof`] (no allocation
    /// of field-sized vectors).
    pub fn predict_into(&self, params: &[f64], field: &mut [f64], std: Option<&mut [f64]>) {
        let (a, var) = self.predict_coeffs(params);
        match std {
            Some(s) => self.pod.reconstruct_with_std_into(&a, &var, self.trunc_var.as_deref(), field, s),
            None => self.pod.reconstruct_into(&a, field),
        }
    }

    /// POD coefficients at `params`: (mean, variance) per mode.
    pub fn predict_coeffs(&self, params: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let x = encode(&self.bounds, params);
        let mut a = Vec::with_capacity(self.regressors.len());
        let mut v = Vec::with_capacity(self.regressors.len());
        for m in &self.regressors {
            let (mu, sd) = m.predict(&x);
            a.push(mu);
            v.push(sd * sd);
        }
        (a, v)
    }

    /// The prediction has a standard deviation.
    pub fn has_std(&self) -> bool {
        self.stochastic || self.trunc_var.is_some()
    }

    pub fn param_names(&self) -> &[String] {
        &self.param_names
    }

    pub fn param_units(&self) -> &[String] {
        &self.param_units
    }

    pub fn bounds(&self) -> &[(f64, f64)] {
        &self.bounds
    }

    /// Mid point of every parameter range.
    pub fn defaults(&self) -> Vec<f64> {
        self.bounds.iter().map(|(a, b)| 0.5 * (a + b)).collect()
    }

    pub fn meta(&self) -> &FieldMeta {
        &self.meta
    }

    /// Surface mesh the field lives on, when the snapshots came with one.
    pub fn mesh(&self) -> Option<&FieldMesh> {
        self.meta.mesh.as_ref()
    }

    /// Attaches a surface mesh (for example the FE surface of a 3D part) for display.
    pub fn set_mesh(&mut self, mesh: FieldMesh) {
        self.meta.mesh = Some(mesh);
    }

    pub fn n_dof(&self) -> usize {
        self.pod.n_dof
    }

    pub fn rank(&self) -> usize {
        self.pod.rank
    }

    pub fn pod(&self) -> &Pod {
        &self.pod
    }

    pub fn regressors(&self) -> &[SurrogateModel] {
        &self.regressors
    }

    /// Leave-one-out diagnostics of every coefficient regressor.
    pub fn diagnostics(&self) -> Vec<SurrogateDiagnostics> {
        self.regressors.iter().enumerate().map(|(k, m)| m.diagnostics(&format!("POD coefficient {k}"))).collect()
    }
}

/// Parameters to the unit cube of the bounds (degenerate ranges map to 0.5).
fn encode(bounds: &[(f64, f64)], p: &[f64]) -> Vec<f64> {
    bounds
        .iter()
        .enumerate()
        .map(|(k, (lo, hi))| {
            let v = p.get(k).copied().unwrap_or(0.5 * (lo + hi));
            let span = hi - lo;
            if span.abs() > 1e-300 { (v - lo) / span } else { 0.5 }
        })
        .collect()
}
