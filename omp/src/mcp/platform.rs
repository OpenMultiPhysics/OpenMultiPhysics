//! Platform tools: spec-to-verified-model synthesis (`validate_spec`, `synthesize_from_spec`), reduced-order models
//! (`train_rom`, `predict_rom`, `train_field_rom`, `train_pino`, `predict_pino`, `save_rom`, `export_rom`), evidence packs (`attest_model`, formerly `certify_model`), packages (`pkg_search`, `pkg_install`) and
//! remote workers (`run_on_workers`).
//!
//! `synthesize_from_spec` runs the deterministic part of the pipeline with the existing tools (set_study,
//! define_optimization, run_optimization, promote_and_verify, apply_design, run_study, the conservation audit,
//! save_model, evidence pack). Building the model from the words of a spec needs the language model: while the open
//! model is empty the tool returns the plan and a build brief for the assistant instead of guessing.
//!
//! Everything that lives in other modules (ROM training, evidence packs, packages, workers) is reached through the
//! small functions of [`ext`], the one place to adapt when those modules change.

use super::spec::{self, Spec};
use super::tools::{Access, Effect, ToolEntry, arg, b_arg, call_tool, f_arg, s_arg, u_arg};
use serde_json::{Value as Json, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

/// A trained reduced-order model, as the tools use it (see [`ext::rom_train`]).
pub trait RomHandle: Send + Sync {
    /// prediction at a parameter vector: (outputs, standard deviation per output when the model has one)
    fn predict(&self, x: &[f64]) -> (Vec<f64>, Option<Vec<f64>>);
    fn param_names(&self) -> &[String];
    fn bounds(&self) -> &[(f64, f64)];
    /// the field ROM behind the handle (what save_rom / export_rom write)
    fn field(&self) -> Option<&crate::rom::FieldRom> {
        None
    }
    /// the reduced dynamical system behind the handle (OpInf / DMD)
    fn system(&self) -> Option<&crate::rom::ReducedSystem> {
        None
    }
    /// the physics-informed neural operator ROM behind the handle
    fn pino(&self) -> Option<&crate::rom::PinoModel> {
        None
    }
}

/// Handle wrapper around a reduced dynamical system (`opinf` or `dmd`).
struct DynamicRomHandle {
    sys: crate::rom::ReducedSystem,
    param_names: Vec<String>,
    bounds: Vec<(f64, f64)>,
}

impl DynamicRomHandle {
    fn new(sys: crate::rom::ReducedSystem, t_bounds: (f64, f64), u_bounds: Vec<(f64, f64)>) -> Self {
        let mut param_names = Vec::with_capacity(1 + sys.input_names.len());
        param_names.push("t".to_string());
        param_names.extend(sys.input_names.iter().cloned());
        let mut bounds = Vec::with_capacity(1 + u_bounds.len());
        bounds.push(t_bounds);
        bounds.extend(u_bounds);
        Self { sys, param_names, bounds }
    }
}

impl RomHandle for DynamicRomHandle {
    fn predict(&self, x: &[f64]) -> (Vec<f64>, Option<Vec<f64>>) {
        let t = x.first().copied().unwrap_or(0.0).max(0.0);
        let u = if x.len() > 1 { &x[1..] } else { &[] };
        let mut state = self.sys.x0.clone();
        if t > 0.0 {
            self.sys.step(&mut state, u, t);
        }
        let y = self.sys.reconstruct(&state).unwrap_or_else(|| self.sys.output(&state, u));
        (y, None)
    }
    fn param_names(&self) -> &[String] {
        &self.param_names
    }
    fn bounds(&self) -> &[(f64, f64)] {
        &self.bounds
    }
    fn system(&self) -> Option<&crate::rom::ReducedSystem> {
        Some(&self.sys)
    }
}

/// Training data handed to [`ext::rom_train`]: `inputs[i]` are the parameters (in the order of `param_names`) of
/// sample `i`, `outputs[i]` the values the model learns (in the order of `output_names`).
pub struct RomData {
    pub param_names: Vec<String>,
    pub bounds: Vec<(f64, f64)>,
    pub output_names: Vec<String>,
    pub inputs: Vec<Vec<f64>>,
    pub outputs: Vec<Vec<f64>>,
    /// "auto" or a method name of the ROM module
    pub kind: String,
}

/// Adapters to the platform modules (ROM, evidence packs, packages, workers): one call each.
mod ext {
    use super::{RomData, RomHandle};
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    impl RomHandle for crate::rom::FieldRom {
        fn predict(&self, x: &[f64]) -> (Vec<f64>, Option<Vec<f64>>) {
            crate::rom::FieldRom::predict(self, x)
        }
        fn param_names(&self) -> &[String] {
            crate::rom::FieldRom::param_names(self)
        }
        fn bounds(&self) -> &[(f64, f64)] {
            crate::rom::FieldRom::bounds(self)
        }
        fn field(&self) -> Option<&crate::rom::FieldRom> {
            Some(self)
        }
    }

    impl RomHandle for crate::rom::PinoModel {
        fn predict(&self, x: &[f64]) -> (Vec<f64>, Option<Vec<f64>>) {
            if self.param_names().is_empty() && x.len() == self.grid().len() * self.config().in_channels {
                (crate::rom::PinoModel::predict(self, x), None)
            } else {
                crate::rom::PinoModel::predict_from_params(self, x)
            }
        }
        fn param_names(&self) -> &[String] {
            crate::rom::PinoModel::param_names(self)
        }
        fn bounds(&self) -> &[(f64, f64)] {
            crate::rom::PinoModel::bounds(self)
        }
        fn pino(&self) -> Option<&crate::rom::PinoModel> {
            Some(self)
        }
    }

    /// Trains a reduced-order model on the data.
    pub fn rom_train(data: &RomData) -> Result<Arc<dyn RomHandle>, String> {
        let rom = crate::rom::train_vector_rom(
            data.param_names.clone(),
            data.bounds.clone(),
            data.output_names.clone(),
            &data.inputs,
            &data.outputs,
            &data.kind,
        )?;
        Ok(Arc::new(rom))
    }

    /// Bundles model, results and manifest of the model file into an evidence pack; returns the pack path.
    pub fn attest(model_path: &Path, check_set: &str) -> Result<PathBuf, String> {
        crate::attest::run_pack(model_path, check_set)
    }

    /// One line per matching package: "id version  description".
    pub fn pkg_search(query: &str, limit: usize) -> Result<String, String> {
        crate::pkg::pkg_search(query, limit)
    }

    /// Installs a package (or, when `dry_run`, shows its versions, dependencies and files without installing).
    pub fn pkg_install(id: &str, version: Option<&str>, dry_run: bool) -> Result<String, String> {
        if dry_run {
            let spec = match version.map(str::trim).filter(|v| !v.is_empty()) {
                Some(v) => format!("{id}@{v}"),
                None => id.to_string(),
            };
            return crate::pkg::cli(&["info".to_string(), spec]);
        }
        crate::pkg::pkg_install(id, version, false)
    }

    /// Runs the cases of a model file on remote workers; returns a short report.
    pub fn run_on_workers(
        model: &Path,
        workers: &[String],
        cases: Option<&[usize]>,
        timeout_s: f64,
    ) -> Result<String, String> {
        crate::cloud::run_on_workers(model, workers, cases, timeout_s)
    }
}

type RomStore = Mutex<BTreeMap<String, Arc<dyn RomHandle>>>;

/// The stored reduced-order models of the session behind `acc` (each model session has its own).
fn roms(acc: &dyn Access) -> Arc<RomStore> {
    omp_core::ops::extensions_of(acc).get::<RomStore>()
}

/// Tool registrations contributed to [`super::tools::tool_defs`].
pub(super) fn entries() -> Vec<ToolEntry> {
    use Effect::*;
    let spec_arg = "the requirements spec: a JSON object (or its JSON text); see omp/examples/requirements/requirements_schema.json";
    vec![
        ToolEntry::direct_access(
            "validate_spec",
            ReadOnly,
            "Check a requirements spec (requirements.json): targets with units and tolerances, constraints, design variables with bounds, physics scope, study and verification settings. Names every offending field, checks units and measurement expressions, and with check_model also that the components of the design variables exist in the open model. Give 'spec' (object or JSON text) or 'path' (a .json file).",
            crate::mcp_tool_args! {
                spec: any => spec_arg,
                path: string => "path of a requirements.json file (used when 'spec' is not given)",
                check_model: boolean => "also check design-variable components against the open model (default false)",
            },
            validate_spec,
        ),
        ToolEntry::direct(
            "synthesize_from_spec",
            Runs,
            "Turn a requirements spec into a verified model: validate the spec -> plan -> (build: when the open model is empty this returns a build brief for you to execute with the normal tools, then call this tool again) -> apply (set_study, define_optimization from the design variables / targets, bind \"[name]\" case parameters to the attributes they drive) -> optimize (run_optimization, promote_and_verify, apply_design) -> verify (run_study, every target and constraint evaluated with its tolerance, conservation audit of every case) -> save -> attest (attest_model when the spec asks for it and everything passed). Returns a compact report with a PASS / FAIL result per criterion against the spec, followed by the statement that it is a verification & validation benchmark report and not a regulatory certification. Stages: 'plan' only plans; 'apply', 'optimize', 'verify' run that one step; 'all' (default) runs the rest of the pipeline.",
            crate::mcp_tool_args! {
                spec: any => spec_arg,
                path: string => "path of a requirements.json file (used when 'spec' is not given)",
                stage: string => "plan | apply | optimize | verify | all (default all)",
                model_path: string => "where to save the verified model (.json); needed for the evidence pack when the model has no file yet",
                attest: boolean => "force or suppress the evidence pack (default: spec.verification.attest; `certify` is the former name)",
                skip_optimization: boolean => "do not run the optimizer even when the spec has design variables (default false)",
                timeout_s: number => "time limit of the verification run [s] (default 300)",
            },
            synthesize_from_spec,
        )
        .with_trace_run(),
        ToolEntry::direct_access(
            "train_rom",
            Runs,
            "Train a reduced-order model (ROM) of a parametric model or field and keep it under a name for predict_rom. Either give samples: 'param_names', 'bounds' ([[lo, hi], ...] in the units of the parameters), 'inputs' (one parameter vector per sample) and 'outputs' (one output vector per sample); or set from_doe to learn the objectives and constraints of the last run_doe / run_optimization.",
            crate::mcp_tool_args! {
                req name: string => "name to store the ROM under",
                from_doe: boolean => "train on the candidates of the last DOE / optimization run (needs no other sample arguments)",
                param_names: array(string) => "parameter names, in the order of the vectors in 'inputs'",
                bounds: array(array(number)) => "[[lo, hi], ...] per parameter, in the units of the parameter",
                inputs: array(array(number)) => "parameter vectors, one per sample",
                outputs: array(array(number)) => "output vectors, one per sample",
                output_names: array(string) => "names of the outputs, one per value of an output vector (default y1, y2, ...)",
                kind: string => "ROM method: auto (default) or a method name of the ROM module",
            },
            train_rom,
        ),
        ToolEntry::direct_access(
            "predict_rom",
            ReadOnly,
            "Evaluate a trained ROM at a parameter point (milliseconds, no physics run). Returns the outputs and, when the ROM provides it, their standard deviation; warns when the point is outside the training bounds. ROM predictions are not simulation results: confirm a chosen design with run_study or promote_and_verify.",
            crate::mcp_tool_args! {
                req name: string => "name given to train_rom",
                req params: any => "parameter values: an object {name: value} or a list in the order of the ROM's parameters",
            },
            predict_rom,
        ),
        ToolEntry::direct_access(
            "train_field_rom",
            Runs,
            "Train a parametric reduced-order model of a whole field (POD basis + regression of the coefficients on the case parameters) from the results of the last run_study over several cases, and keep it under a name for predict_rom / save_rom / export_rom. Needs results of at least 2 cases of a case-parametric model (add_case / set_case_param with \"[name]\" attributes, then run_study for all cases) or, for one transient case, time_as_param = true (the ROM then takes t as its only parameter). 'source' selects the field: pde_field (node field of a pde_field_2d component; 'comp' names it, default the first one), node_field (scalar node field of the 3D FE parts), part_temperature ('part' index of a multiphysics part), stress ('part' index of a stress part, von Mises per element) or channels ('channels': result channel names 'Component | channel', a plain vector of values). Predictions are surrogate values, not simulation results.",
            crate::mcp_tool_args! {
                req name: string => "name to store the ROM under",
                source: enum ["pde_field", "node_field", "part_temperature", "stress", "channels"] => "which result field to learn (default pde_field)",
                comp: string => "pde_field_2d component name (source pde_field; default: the first one with a field)",
                part: integer => "part index (source part_temperature or stress; default 0)",
                channels: array(string) => "result channels 'Component | channel' forming the field vector (source channels)",
                kind: string => "regressor of the POD coefficients: auto / gp (default), pce, rbf, mlp",
                energy: number => "captured POD energy fraction in (0, 1] that fixes the number of modes (default 0.99999)",
                max_rank: integer => "most POD modes kept (0 = no limit, default)",
                last_only: boolean => "one snapshot per case: its last frame (steady or end-of-run fields; default false)",
                every: integer => "keep every n-th frame (default 1)",
                t_min: number => "keep frames with t >= t_min [s]",
                t_max: number => "keep frames with t <= t_max [s]",
                time_as_param: boolean => "append the frame time [s] as the last parameter 't' (transient field ROMs; default false)",
                dynamic: enum ["opinf", "dmd"] => "optional reduced dynamical system trainer instead of static POD+regression: 'opinf' (operator inference across case trajectories) or 'dmd' (exact DMD of the first case)",
                inputs: array(string) => "result channels 'Component | channel' that drive a dynamic OpInf ROM (when dynamic='opinf')",
            },
            train_field_rom,
        ),
        ToolEntry::direct_access(
            "train_pino",
            Runs,
            "Train a Physics-Informed Neural Operator (PINO / FNO, Li et al. 2021) 1D or 2D field ROM and store it under 'name' for predict_pino, predict_rom, save_rom (.omprom), and export_rom (format='c99'). Two modes: (a) from the open model's case-parametric run_study results ('source': pde_field | node_field | part_temperature | stress | channels, plus grid dimensions 'nx', optional 'ny', and optional PDE residual 'pde'), or (b) standalone operator learning from explicit 'inputs' grid arrays (and optional 'targets', coarse 'target_nx'/'target_ny', 'ic_values', 'bc_constraints', and 'pde' for coarse-data + fine-PDE or PDE-only training). Predictions are surrogate approximations, not high-fidelity simulation results.",
            crate::mcp_tool_args! {
                req name: string => "name to store the PINO ROM under",
                source: enum ["pde_field", "node_field", "part_temperature", "stress", "channels"] => "result field source when training from open model run_study snapshots (default pde_field when 'inputs' is omitted)",
                comp: string => "pde_field_2d component name (source='pde_field'; default: first component with a field)",
                part: integer => "part index (source='part_temperature' or 'stress'; default 0)",
                channels: array(string) => "result channels 'Component | channel' forming the field vector (source='channels')",
                last_only: boolean => "snapshot collection: keep only the last frame per case (default false)",
                every: integer => "snapshot collection: keep every n-th frame (default 1)",
                t_min: number => "snapshot collection: keep frames with t >= t_min [s]",
                t_max: number => "snapshot collection: keep frames with t <= t_max [s]",
                time_as_param: boolean => "snapshot collection: append frame time [s] as the last scalar parameter 't' (default false)",
                inputs: array(array(number)) => "explicit training input grid fields (point-major [idx * in_channels + c] per sample); switches to standalone operator training",
                targets: array => "optional explicit target fields per sample (array of number arrays or null for PDE-only samples)",
                target_nx: integer => "optional coarse target grid axis-0 size for multi-resolution coarse-data + fine-PDE training (>= 2)",
                target_ny: integer => "optional coarse target grid axis-1 size for 2D multi-resolution training (>= 2)",
                ic_values: array => "optional per-sample initial-condition arrays along axis 0 at t=0 (for 2D space-time PDEs)",
                bc_constraints: array => "optional pointwise BC constraints: [{idx, channel?, value, is_neumann?, axis?, sign?}] shared by all samples, or one list per sample",
                in_channels: integer => "number of input field channels (standalone mode; default: inferred from inputs[0].len() / grid_pts)",
                out_channels: integer => "number of output field channels (standalone mode; default: inferred from targets or 1)",
                field_name: string => "field label for standalone PINO metadata (default 'u')",
                field_unit: string => "SI unit text for standalone PINO metadata (default '')",
                nx: integer => "grid points along axis 0 (>= 2; default: inferred from snapshot DOF or inputs[0] length in 1D)",
                ny: integer => "optional grid points along axis 1 (>= 2; setting ny selects a 2D grid)",
                domain_x: array(number) => "physical axis-0 interval [x0, x1] [m] (default [0, 1])",
                domain_y: array(number) => "physical axis-1 interval [y0, y1] [m or s] for 2D grids (default [0, 1])",
                periodic_x: boolean => "periodic boundary along axis 0 (default false)",
                periodic_y: boolean => "periodic boundary along axis 1 in 2D (default false)",
                modes: integer => "Fourier modes retained per axis (sets modes_x and modes_y; default 8)",
                modes_x: integer => "optional axis-0 Fourier mode count override",
                modes_y: integer => "optional axis-1 Fourier mode count override (2D)",
                width: integer => "hidden channel width of Fourier layers (default 16, <= 128)",
                proj_width: integer => "projection MLP hidden width (default 2*width or 32, <= 256)",
                layers: integer => "number of Fourier integral layers (default 3, <= 12)",
                pad: integer => "spatial padding cells on non-periodic axes (default 4, <= 64)",
                pad_mode: enum ["none", "zero", "reflect"] => "padding mode on non-periodic axes (default reflect)",
                activation: enum ["gelu", "silu", "tanh"] => "smooth activation function (default gelu)",
                append_grid: boolean => "append normalized [-1, 1] grid coordinates to lifted input (default true)",
                pde: string => "optional PDE residual spec, e.g. 'none', 'steady_heat_1d:diffusivity=1,source=2', 'transient_heat_1d:alpha=0.1', 'burgers_1d:nu=0.01', 'wave_1d:c=1,damping=0', 'darcy_2d:forcing=1', 'poisson_2d:diffusivity=1,source=1', 'advection_diffusion_2d:vx=1,vy=0,alpha=0.05', 'navier_stokes_vorticity_2d:nu=0.01,amp=4,k=4'",
                diff_method: enum ["spectral", "finite_diff", "hybrid"] => "differentiation stencil for PDE/Neumann residuals (default hybrid)",
                epochs: integer => "AdamW training epochs (default 300, <= 5000)",
                lr: number => "AdamW initial learning rate (default 5e-3)",
                weight_decay: number => "AdamW decoupled weight decay (default 1e-5)",
                lbfgs_iters: integer => "L-BFGS-B polish iterations after AdamW (default 50, <= 500)",
                lambda_data: number => "data loss weight (default 1.0)",
                lambda_pde: number => "PDE residual loss weight (default 1.0 when 'pde' is active, else 0.0)",
                lambda_ic: number => "initial-condition loss weight (default 10.0)",
                lambda_bc: number => "boundary-condition loss weight (default 10.0)",
                relative_l2_data: boolean => "use relative L2 data loss instead of MSE (default true)",
                seed: integer => "deterministic RNG seed (default 42)",
            },
            train_pino,
        ),
        ToolEntry::direct_access(
            "predict_pino",
            ReadOnly,
            "Evaluate a named PINO ROM (trained with train_pino) on scalar 'params' (for snapshot-trained parametric PINOs) or an explicit point-major 'input' grid field, with optional zero-shot super-resolution ('target_nx', 'target_ny') and optional single-instance test-time optimization ('tto_steps', 'tto_lbfgs_iters', 'lambda_pde', 'ic_values', 'bc_constraints'). Returns compact JSON with field summary statistics, PDE residual RMSE before/after TTO, and the surrogate disclaimer.",
            crate::mcp_tool_args! {
                req name: string => "name given to train_pino",
                params: any => "scalar case parameter values ({name: value} object or list in ROM parameter order) for snapshot-trained PINOs",
                input: array(number) => "explicit flat point-major input grid field (length eval_grid_pts * in_channels)",
                target_nx: integer => "optional target axis-0 grid resolution for zero-shot super-resolution (>= 2)",
                target_ny: integer => "optional target axis-1 grid resolution for 2D zero-shot super-resolution (>= 2)",
                tto_steps: integer => "AdamW iterations for test-time optimization (0 = disabled, <= 2000)",
                tto_lbfgs_iters: integer => "L-BFGS-B iterations for test-time optimization (0 = disabled, <= 300)",
                tto_lr: number => "TTO AdamW learning rate (default 2e-3)",
                lambda_pde: number => "TTO PDE residual loss weight (default 1.0)",
                lambda_ic: number => "TTO initial-condition loss weight (default 10.0)",
                lambda_bc: number => "TTO boundary-condition loss weight (default 10.0)",
                anchor_weight: number => "TTO anchor penalty keeping prediction close to pretrained operator (default 0.05)",
                ic_values: array(number) => "optional initial-condition values along axis 0 at t=0 for TTO",
                bc_constraints: array(object) => "optional pointwise Dirichlet/Neumann BC constraints [{idx, channel?, value, is_neumann?, axis?, sign?}] for TTO",
                include_values: boolean => "include predicted field values in JSON (capped at 256 entries; default: auto when <= 32 values)",
            },
            predict_pino,
        ),
        ToolEntry::direct_access(
            "save_rom",
            Files,
            "Write a ROM trained with train_rom / train_field_rom / train_pino to a .omprom file (gzip JSON). Field and dynamic ROMs load in a ctl_rom block (attribute 'file') and the ROM explorer; PINO ROMs load in PinoModel::load and run_inverse(pino_rom_path=...). Give a path ending in .omprom (a path ending in .json writes plain JSON; without extension .omprom is appended).",
            crate::mcp_tool_args! {
                req name: string => "name given to train_rom / train_field_rom / train_pino",
                req path: string => "destination file",
            },
            save_rom,
        ),
        ToolEntry::direct_access(
            "export_rom",
            Files,
            "Export a trained ROM as an embeddable model: for POD field ROMs exports the decoder (field = mean + Φ a) as 'c99' or 'onnx'; for dynamic OpInf/DMD ROMs exports the step function as 'c99' or 'onnx'; for PINO ROMs exports a self-contained allocation-free 'c99' header ({prefix}_predict).",
            crate::mcp_tool_args! {
                req name: string => "name given to train_rom / train_field_rom / train_pino",
                req format: enum ["c99", "onnx"] => "export format (PINO ROMs support 'c99')",
                req path: string => "destination file (.h for c99, .onnx for onnx)",
                prefix: string => "C identifier prefix of the generated header (c99 only; default: the ROM name)",
                dt: number => "step size [s] for exporting a continuous-time dynamic ROM to ONNX",
            },
            export_rom,
        ),
        ToolEntry::direct_access(
            "attest_model",
            Files,
            "Run check sets on a model file and bundle model, results and manifest into a hash-signed evidence pack (what `omp-cli attest run` does; `certify_model` is the former name). Without 'path' the open model is saved first. The pack documents what was computed; it is a verification & validation benchmark report, not a regulatory certification. Returns the pack path.",
            crate::mcp_tool_args! {
                path: string => "model file (.json / .ompr); default: the open model, saved first",
                check_set: string => "check set(s), comma separated, or 'all' (default 'basic': tool identification, physics audit, reproducibility); `omp-cli attest list` shows the sets",
            },
            attest_model,
        )
        .with_trace_run(),
        ToolEntry::direct_args(
            "pkg_search",
            ReadOnly,
            "Search the package index (component libraries, material sets, example models, templates) for packages matching words.",
            crate::mcp_tool_args! {
                req query: string => "words to search for",
                limit: integer => "most results (default 20)",
            },
            pkg_search,
        ),
        ToolEntry::direct_args(
            "pkg_install",
            Files,
            "Install a package found with pkg_search. With dry_run lists what would be installed without changing anything.",
            crate::mcp_tool_args! {
                req id: string => "package id from pkg_search",
                version: string => "version (default: latest)",
                dry_run: boolean => "only list what would happen (default false)",
            },
            pkg_install,
        ),
        ToolEntry::direct_args(
            "run_on_workers",
            Runs,
            "Run the cases of a saved model file on remote omp-worker processes (cases are distributed, results come back as one file). Use for long parametric / DOE case lists; save_model first.",
            crate::mcp_tool_args! {
                req model_path: string => "model file to run (save_model first)",
                workers: array(string) => "worker addresses; default: the workers configured for the app",
                cases: array(integer) => "case indices to run (default: all active)",
                timeout_s: number => "time limit per case [s] (default 300)",
            },
            run_on_workers,
        ),
    ]
}

// ---------------------------------------------------------------------------------------------
// specs
// ---------------------------------------------------------------------------------------------

fn load_spec(a: &Json) -> Result<Json, String> {
    if let Some(s) = arg(a, "spec") {
        return match s {
            Json::String(t) => serde_json::from_str(t).map_err(|e| format!("'spec' is text but not valid JSON: {e}")),
            other => Ok(other.clone()),
        };
    }
    let p = s_arg(a, "path").ok_or("give 'spec' (the requirements object) or 'path' (a requirements.json file)")?;
    let text = std::fs::read_to_string(p).map_err(|e| format!("cannot read {p}: {e}"))?;
    serde_json::from_str(&text).map_err(|e| format!("{p} is not valid JSON: {e}"))
}

/// (components in the open model, model name, saved path, component names)
fn model_state(acc: &dyn Access) -> Result<(usize, String, Option<String>, Vec<String>), String> {
    let j = acc.edit(
        "spec model state",
        Box::new(|c| {
            Ok(json!({
                "n": c.project.components.len(),
                "name": c.project.name,
                "path": c.path.as_ref().map(|p| p.display().to_string()),
                "components": c.project.components.iter().map(|x| x.name.clone()).collect::<Vec<_>>()
            }))
        }),
    )?;
    Ok((
        j["n"].as_u64().unwrap_or(0) as usize,
        j["name"].as_str().unwrap_or("").to_string(),
        j["path"].as_str().map(str::to_string),
        j["components"].as_array().into_iter().flatten().filter_map(|x| x.as_str().map(str::to_string)).collect(),
    ))
}

fn validate_spec(acc: &dyn Access, a: &Json) -> Result<String, String> {
    let j = load_spec(a)?;
    let mut rep = spec::validate(&j);
    if b_arg(a, "check_model")?.unwrap_or(false)
        && let Some(sp) = &rep.spec
    {
        let (n, _, _, names) = model_state(acc)?;
        if n == 0 {
            rep.warnings
                .push("check_model: the open model is empty, nothing to check the design variables against".into());
        } else {
            for (i, d) in sp.design_variables.iter().enumerate() {
                if let Some(c) = &d.component
                    && !names.iter().any(|x| x.eq_ignore_ascii_case(c))
                {
                    rep.errors.push(format!(
                        "spec.design_variables[{i}].component '{c}' is not in the model; components: {}",
                        names.join(", ")
                    ));
                }
            }
        }
    }
    let text = rep.text();
    if rep.ok() { Ok(text) } else { Err(text) }
}

fn plan_text(sp: &Spec, model_empty: bool, attest: bool) -> String {
    let op = sp.opt_plan();
    let mut s = format!("PLAN for '{}'\n", sp.name);
    s += "  1. validate spec: done\n";
    s += &format!(
        "  2. build model: {}\n",
        if model_empty {
            "needed (the open model is empty): the assistant builds it from the brief below"
        } else {
            "the open model is used"
        }
    );
    s += &format!(
        "  3. apply: set_study{}; {} case-parameter binding(s)\n",
        if sp.needs_optimization() { ", define_optimization" } else { "" },
        op.bindings.len()
    );
    if sp.needs_optimization() {
        let method = sp.budget.as_ref().and_then(|b| b.method.clone()).unwrap_or_else(|| "auto".into());
        s += &format!(
            "  4. optimize: run_optimization ({method}) over {} variable(s), {} objective(s), {} constraint(s); promote_and_verify; apply_design\n",
            sp.design_variables.len(),
            op.define["objectives"].as_array().map_or(0, |a| a.len()),
            op.define["constraints"].as_array().map_or(0, |a| a.len())
        );
    } else {
        s += "  4. optimize: skipped (no design variables)\n";
    }
    s += &format!(
        "  5. verify: run_study; {} target(s) and {} constraint(s) with tolerances; conservation audit per case\n",
        sp.targets.len(),
        sp.constraints.len()
    );
    s += &format!(
        "  6. attest: {}\n",
        if attest { "attest_model on the verified, saved model" } else { "not requested" }
    );
    for n in &op.notes {
        s += &format!("  note: {n}\n");
    }
    s
}

fn synthesize_from_spec(acc: &dyn Access, a: &Json, cancel: &Arc<AtomicBool>) -> Result<String, String> {
    let j = load_spec(a)?;
    let rep = spec::validate(&j);
    if !rep.ok() {
        return Err(rep.text());
    }
    let sp = rep.spec.clone().ok_or("the spec could not be read")?;
    let stage = s_arg(a, "stage").map(|s| s.trim().to_lowercase()).unwrap_or_else(|| "all".into());
    if !matches!(stage.as_str(), "plan" | "apply" | "optimize" | "verify" | "all") {
        return Err(format!("stage '{stage}': use plan, apply, optimize, verify or all"));
    }
    let attest = b_arg(a, "attest")?.unwrap_or(sp.verification.as_ref().is_some_and(|v| v.attest));
    let (n_comp, _name, _path, names) = model_state(acc)?;
    let empty = n_comp == 0;
    let mut out = rep.warnings.iter().map(|w| format!("warning: {w}\n")).collect::<String>();
    out += &plan_text(&sp, empty, attest);
    if stage == "plan" {
        return Ok(format!("{out}\n{}", sp.brief()));
    }
    if empty {
        return Ok(format!(
            "{out}\nSTATUS: NEEDS_BUILD. The open model is empty. Build it now with the normal tools, then call synthesize_from_spec again with the same spec.\n\
             Build steps: list_components / describe_component (never guess attribute keys or interface names; list_examples may hold a close starting point), add_component + set_params + connect, \
             set_model_info (purpose, main parameters, the hand-calculated check value), arrange_layout (main components larger, few crossings), validate_model. \
             The channels named by the spec's expressions must exist: check them with describe_component's result channels. \
             Name the components that the design variables drive exactly as the spec's 'component' fields do.\n\n{}",
            sp.brief()
        ));
    }
    let do_apply = matches!(stage.as_str(), "apply" | "all");
    let do_opt = matches!(stage.as_str(), "optimize" | "all")
        && !b_arg(a, "skip_optimization")?.unwrap_or(false)
        && sp.needs_optimization();
    let do_verify = matches!(stage.as_str(), "verify" | "all");
    let plan = sp.opt_plan();
    let mut fail = false;

    if do_apply {
        out += "\nAPPLY\n";
        if let Some(stu) = &sp.study {
            let mut args = json!({});
            if let Some(k) = &stu.kind {
                args["kind"] = json!(k.to_lowercase().replace([' ', '-'], "_"));
            }
            for (k, v) in [("t_end", stu.t_end), ("dt", stu.dt), ("out_dt", stu.out_dt)] {
                if let Some(v) = v {
                    args[k] = json!(v);
                }
            }
            match call_tool(acc, "set_study", &args, cancel) {
                Ok(_) => out += &format!("  set_study {args}: ok\n"),
                Err(e) => return Ok(format!("{out}  set_study failed: {e}\nSTATUS: FAILED at apply\n")),
            }
        }
        if sp.needs_optimization() {
            match call_tool(acc, "define_optimization", &plan.define, cancel) {
                Ok(r) => out += &format!("  define_optimization: ok ({})\n", clip_line(&r, 240)),
                Err(e) => return Ok(format!("{out}  define_optimization failed: {e}\nSTATUS: FAILED at apply\n")),
            }
            for (param, comp, attr) in &plan.bindings {
                if !names.iter().any(|x| x.eq_ignore_ascii_case(comp)) {
                    return Ok(format!(
                        "{out}  binding {param}: no component '{comp}' in the model; components: {}\nSTATUS: FAILED at apply (rename the component or fix the spec)\n",
                        names.join(", ")
                    ));
                }
                let args = json!({"component": comp, "key": attr, "value": format!("[{param}]")});
                match call_tool(acc, "set_param", &args, cancel) {
                    Ok(_) => out += &format!("  bound {comp}.{attr} = [{param}]\n"),
                    Err(e) => {
                        return Ok(format!("{out}  binding {comp}.{attr} failed: {e}\nSTATUS: FAILED at apply\n"));
                    }
                }
            }
        }
        match call_tool(acc, "validate_model", &json!({}), cancel) {
            Ok(r) => out += &format!("  {}\n", clip_line(&r, 300)),
            Err(e) => out += &format!("  validate_model: {e}\n"),
        }
    }

    if do_opt {
        out += "\nOPTIMIZE\n";
        match call_tool(acc, "run_optimization", &plan.run, cancel) {
            Ok(r) => out += &format!("  run_optimization: {}\n", clip_line(&r, 500)),
            Err(e) => return Ok(format!("{out}  run_optimization failed: {e}\nSTATUS: FAILED at optimize\n")),
        }
        let best = acc.edit(
            "spec best design",
            Box::new(|c| {
                let Some(r) = c.opt_result.as_ref() else { return Ok(Json::Null) };
                let cand = r.best_index.and_then(|i| r.candidates.get(i));
                Ok(cand.map_or(Json::Null, |k| json!({"id": k.id, "feasible": k.feasible, "params": k.params, "vars": r.var_names, "max_violation": k.max_violation})))
            }),
        )?;
        if best.is_null() {
            out += "  no best candidate (no feasible design found): verifying the current parameters; widen the bounds or the budget\n";
            fail = true;
        } else {
            let id = best["id"].as_u64().unwrap_or(0);
            out += &format!("  best candidate #{id}: feasible={} params={}\n", best["feasible"], best["params"]);
            if best["feasible"].as_bool() != Some(true) {
                out += &format!("  warning: best design violates a constraint by {}\n", best["max_violation"]);
            }
            match call_tool(acc, "promote_and_verify", &json!({"candidate_ids": [id]}), cancel) {
                Ok(r) => out += &format!("  promote_and_verify: {}\n", clip_line(&r, 300)),
                Err(e) => out += &format!("  promote_and_verify failed: {e}\n"),
            }
            match call_tool(acc, "apply_design", &json!({"candidate_id": id, "mode": "update_case", "case": 0}), cancel)
            {
                Ok(_) => out += "  apply_design: parameters of the best design written to case 0\n",
                Err(e) => {
                    out += &format!("  apply_design failed: {e}\n");
                    fail = true;
                }
            }
        }
    }

    let mut verdict_pass = !fail;
    if do_verify {
        out += "\nVERIFY\n";
        let timeout = super::tools::f_arg(a, "timeout_s")?.unwrap_or(300.0).max(1.0);
        match call_tool(acc, "run_study", &json!({"timeout_s": timeout, "max_channels": 6}), cancel) {
            Ok(_) => {}
            Err(e) => return Ok(format!("{out}  run_study failed: {e}\nSTATUS: FAILED at verify\n")),
        }
        let spec_c = sp.clone();
        let ev = acc.edit(
            "spec evaluate",
            Box::new(move |c| {
                let mut cases = vec![];
                for r in c.results.iter() {
                    let params: Vec<(String, f64)> = c.project.cases.params.iter().map(|p| (p.name.clone(), p.values.get(r.case).copied().unwrap_or(0.0))).collect();
                    let outcomes = if r.error.is_none() { spec_c.evaluate(r, &params) } else { vec![] };
                    let audit = r.audit.as_ref().map(|au| {
                        json!({
                            "status": au.status.label(),
                            "summary": au.summary,
                            "issues": au.checks.iter().filter(|k| k.status != crate::audit::AuditStatus::Pass).map(|k| format!("{} {} | {}: {}", k.status.label(), k.category, k.name, k.detail)).collect::<Vec<_>>()
                        })
                    });
                    cases.push(json!({
                        "case": r.case,
                        "name": r.case_name,
                        "error": r.error,
                        "audit": audit,
                        "criteria": outcomes.iter().map(|o| json!({"id": o.id, "role": o.role, "measured": o.measured, "passed": o.passed, "requirement": o.requirement, "error": o.error})).collect::<Vec<_>>()
                    }));
                }
                Ok(json!(cases))
            }),
        )?;
        let cases = ev.as_array().cloned().unwrap_or_default();
        if cases.is_empty() {
            out += "  no results to evaluate\n";
            verdict_pass = false;
        }
        let warn_ok = sp.audit_threshold_warn();
        for k in &cases {
            out += &format!("  case {} '{}':\n", k["case"], k["name"].as_str().unwrap_or(""));
            if let Some(e) = k["error"].as_str() {
                out += &format!("    RUN ERROR: {e}\n");
                verdict_pass = false;
                continue;
            }
            for o in k["criteria"].as_array().into_iter().flatten() {
                let ok = o["passed"].as_bool() == Some(true);
                if !ok {
                    verdict_pass = false;
                }
                let m = match (o["measured"].as_f64(), o["error"].as_str()) {
                    (Some(v), _) => format!("{v:.6e}"),
                    (None, Some(e)) => format!("not evaluated ({})", clip_line(e, 160)),
                    _ => "n/a".into(),
                };
                out += &format!(
                    "    {} {} {}: measured {} required {}\n",
                    if ok { "PASS" } else { "FAIL" },
                    o["role"].as_str().unwrap_or(""),
                    o["id"].as_str().unwrap_or(""),
                    m,
                    o["requirement"].as_str().unwrap_or("")
                );
            }
            match k["audit"].as_object() {
                Some(au) => {
                    let status = au.get("status").and_then(|s| s.as_str()).unwrap_or("PASS");
                    let ok = status == "PASS" || (status == "WARN" && warn_ok);
                    if !ok {
                        verdict_pass = false;
                    }
                    out += &format!(
                        "    audit {status}: {}\n",
                        clip_line(au.get("summary").and_then(|s| s.as_str()).unwrap_or(""), 200)
                    );
                    for i in au.get("issues").and_then(|i| i.as_array()).into_iter().flatten().take(6) {
                        out += &format!("      {}\n", clip_line(i.as_str().unwrap_or(""), 200));
                    }
                }
                None => out += "    audit: not available for this study\n",
            }
        }
    }

    if stage == "all" {
        // save
        let (_, _, cur_path, _) = model_state(acc)?;
        let target = s_arg(a, "model_path").map(str::to_string).or(cur_path);
        let mut saved: Option<String> = None;
        if let Some(p) = target {
            out += "\nSAVE\n";
            match call_tool(acc, "save_model", &json!({"path": p}), cancel) {
                Ok(r) => {
                    out += &format!("  {}\n", clip_line(&r, 200));
                    saved = Some(p);
                }
                Err(e) => out += &format!("  save_model failed: {e}\n"),
            }
        } else {
            out += "\nSAVE\n  skipped: give model_path to keep the verified model\n";
        }
        if attest {
            out += "\nATTEST\n";
            if !verdict_pass {
                out += "  skipped: not everything passed; fix the failures first\n";
            } else if let Some(p) = &saved {
                let set = sp
                    .verification
                    .as_ref()
                    .and_then(|v| v.check_set.clone())
                    .unwrap_or_else(|| crate::attest::checks::DEFAULT_CHECK_SET.into());
                match ext::attest(Path::new(p), &set) {
                    Ok(pack) => out += &format!("  evidence pack: {}\n", pack.display()),
                    Err(e) => {
                        out += &format!("  evidence pack failed: {e}\n");
                        verdict_pass = false;
                    }
                }
            } else {
                out += "  skipped: the model has no file; pass model_path\n";
            }
        }
    }

    out += &match (do_verify, verdict_pass) {
        (true, true) => format!(
            "\nVERDICT: PASS. All targets and constraints are met within tolerance and the conservation audit is clean.\n{}\n",
            crate::attest::DISCLAIMER
        ),
        (true, false) => format!(
            "\nVERDICT: FAIL. See the FAIL lines above: change the model, the bounds or the budget, and call synthesize_from_spec with stage 'verify' (or 'all').\n{}\n",
            crate::attest::DISCLAIMER
        ),
        (false, _) => {
            format!("\nSTAGE {stage} done. Next: call synthesize_from_spec with the next stage (or 'all').\n")
        }
    };
    Ok(out)
}

fn clip_line(s: &str, max: usize) -> String {
    let one: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    super::summary::clip(&one, max)
}

// ---------------------------------------------------------------------------------------------
// ROMs
// ---------------------------------------------------------------------------------------------

fn num_matrix(v: &Json, what: &str) -> Result<Vec<Vec<f64>>, String> {
    let rows = v.as_array().ok_or_else(|| format!("'{what}' must be a list of lists of numbers"))?;
    rows.iter()
        .enumerate()
        .map(|(i, r)| {
            r.as_array()
                .ok_or_else(|| format!("{what}[{i}] must be a list of numbers"))?
                .iter()
                .map(|x| {
                    x.as_f64()
                        .filter(|f| f.is_finite())
                        .ok_or_else(|| format!("{what}[{i}] holds a value that is not a finite number"))
                })
                .collect()
        })
        .collect()
}

fn str_list(v: Option<&Json>, what: &str) -> Result<Vec<String>, String> {
    match v {
        None => Ok(vec![]),
        Some(x) => x
            .as_array()
            .ok_or_else(|| format!("'{what}' must be a list of strings"))?
            .iter()
            .map(|s| s.as_str().map(str::to_string).ok_or_else(|| format!("'{what}' must hold strings")))
            .collect(),
    }
}

fn rom_data_from_args(acc: &dyn Access, a: &Json) -> Result<RomData, String> {
    let kind = s_arg(a, "kind").unwrap_or("auto").to_string();
    if b_arg(a, "from_doe")?.unwrap_or(false) {
        let j = acc.edit(
            "train_rom from doe",
            Box::new(|c| {
                let Some(r) = c.opt_result.as_ref() else { return Err("no DOE / optimization result; call run_doe or run_optimization first, or give samples".into()) };
                let ok: Vec<&crate::opt::schema::Candidate> = r.candidates.iter().filter(|k| k.params.iter().chain(k.objectives.iter()).chain(k.constraints.iter()).all(|x| x.is_finite())).collect();
                Ok(json!({
                    "names": r.var_names,
                    "out_names": r.obj_names.iter().chain(r.con_names.iter()).cloned().collect::<Vec<_>>(),
                    "inputs": ok.iter().map(|k| k.params.clone()).collect::<Vec<_>>(),
                    "outputs": ok.iter().map(|k| k.objectives.iter().chain(k.constraints.iter()).copied().collect::<Vec<f64>>()).collect::<Vec<_>>()
                }))
            }),
        )?;
        let inputs = num_matrix(&j["inputs"], "inputs")?;
        let outputs = num_matrix(&j["outputs"], "outputs")?;
        let names = str_list(j.get("names"), "names")?;
        let bounds = (0..names.len())
            .map(|d| {
                let lo = inputs.iter().map(|r| r[d]).fold(f64::INFINITY, f64::min);
                let hi = inputs.iter().map(|r| r[d]).fold(f64::NEG_INFINITY, f64::max);
                (lo, hi)
            })
            .collect();
        return Ok(RomData {
            param_names: names,
            bounds,
            output_names: str_list(j.get("out_names"), "out_names")?,
            inputs,
            outputs,
            kind,
        });
    }
    let names = str_list(arg(a, "param_names"), "param_names")?;
    if names.is_empty() {
        return Err("give 'param_names', 'bounds', 'inputs' and 'outputs' (or from_doe=true)".into());
    }
    let inputs = num_matrix(arg(a, "inputs").ok_or("'inputs' is required (or from_doe=true)")?, "inputs")?;
    let outputs = num_matrix(arg(a, "outputs").ok_or("'outputs' is required (or from_doe=true)")?, "outputs")?;
    let b = num_matrix(arg(a, "bounds").ok_or("'bounds' is required: [[lo, hi], ...] per parameter")?, "bounds")?;
    if b.len() != names.len() || b.iter().any(|p| p.len() != 2 || p[0] >= p[1]) {
        return Err(format!("'bounds' must hold {} pairs [lo, hi] with lo < hi", names.len()));
    }
    Ok(RomData {
        param_names: names,
        bounds: b.iter().map(|p| (p[0], p[1])).collect(),
        output_names: str_list(arg(a, "output_names"), "output_names")?,
        inputs,
        outputs,
        kind,
    })
}

fn train_rom(acc: &dyn Access, a: &Json) -> Result<String, String> {
    let name = s_arg(a, "name").ok_or("'name' is required")?.trim().to_string();
    if name.is_empty() {
        return Err("'name' must not be empty".into());
    }
    let mut d = rom_data_from_args(acc, a)?;
    let dim = d.param_names.len();
    if d.inputs.len() != d.outputs.len() {
        return Err(format!(
            "{} input vectors but {} output vectors; give one of each per sample",
            d.inputs.len(),
            d.outputs.len()
        ));
    }
    if d.inputs.len() < dim + 1 {
        return Err(format!(
            "{} sample(s) for {dim} parameter(s): need at least {}; run run_doe with more samples",
            d.inputs.len(),
            dim + 1
        ));
    }
    if let Some(i) = d.inputs.iter().position(|r| r.len() != dim) {
        return Err(format!("inputs[{i}] has {} values, expected {dim} (param_names)", d.inputs[i].len()));
    }
    let n_out = d.outputs.first().map_or(0, |r| r.len());
    if n_out == 0 || d.outputs.iter().any(|r| r.len() != n_out) {
        return Err("every output vector must have the same, non-zero length".into());
    }
    if d.output_names.is_empty() {
        d.output_names = (1..=n_out).map(|k| format!("y{k}")).collect();
    } else if d.output_names.len() != n_out {
        return Err(format!(
            "{} 'output_names' for output vectors of {n_out} value(s); give one name per output or none",
            d.output_names.len()
        ));
    }
    let rom = ext::rom_train(&d)?;
    let msg = format!(
        "ROM '{name}' trained on {} sample(s): {dim} parameter(s) [{}] -> {n_out} output(s); bounds {:?}",
        d.inputs.len(),
        d.param_names.join(", "),
        rom.bounds()
    );
    roms(acc).lock().unwrap_or_else(|e| e.into_inner()).insert(name, rom);
    Ok(msg)
}

fn predict_rom(acc: &dyn Access, a: &Json) -> Result<String, String> {
    let name = s_arg(a, "name").ok_or("'name' is required")?;
    let rom = {
        let store = roms(acc);
        let g = store.lock().unwrap_or_else(|e| e.into_inner());
        g.get(name).cloned().ok_or_else(|| {
            format!(
                "no ROM '{name}'; trained ROMs: {}",
                if g.is_empty() {
                    "(none, call train_rom)".to_string()
                } else {
                    g.keys().cloned().collect::<Vec<_>>().join(", ")
                }
            )
        })?
    };
    let names = rom.param_names();
    if rom.pino().is_some() && names.is_empty() {
        return Err(format!(
            "PINO ROM '{name}' expects a grid input field rather than scalar case parameters; call predict_pino with 'input'"
        ));
    }
    let p = arg(a, "params").ok_or("'params' is required")?;
    let x: Vec<f64> = match p {
        Json::Object(m) => names
            .iter()
            .map(|n| {
                m.get(n)
                    .and_then(|v| v.as_f64())
                    .ok_or_else(|| format!("params lacks a number for '{n}'; parameters: {}", names.join(", ")))
            })
            .collect::<Result<_, _>>()?,
        Json::Array(v) => v.iter().map(|x| x.as_f64().ok_or("params must be numbers")).collect::<Result<_, _>>()?,
        _ => return Err("'params' is an object {name: value} or a list of numbers".into()),
    };
    if x.len() != names.len() {
        return Err(format!(
            "{} value(s) given, the ROM has {} parameter(s): {}",
            x.len(),
            names.len(),
            names.join(", ")
        ));
    }
    let mut out = String::new();
    for ((n, v), (lo, hi)) in names.iter().zip(&x).zip(rom.bounds()) {
        if v < lo || v > hi {
            out += &format!(
                "warning: {n} = {v} is outside the training bounds [{lo}, {hi}]; the prediction extrapolates\n"
            );
        }
    }
    let (y, sd) = rom.predict(&x);
    if y.len() <= 32 {
        out += &format!("ROM '{name}' prediction: {y:?}\n");
        if let Some(sd) = sd {
            out += &format!("standard deviation: {sd:?}\n");
        }
    } else {
        // a field: summarize instead of printing every value
        let stats = |v: &[f64]| {
            let (mut lo, mut hi, mut sum) = (f64::INFINITY, f64::NEG_INFINITY, 0.0);
            for x in v {
                lo = lo.min(*x);
                hi = hi.max(*x);
                sum += x;
            }
            (lo, hi, sum / v.len() as f64)
        };
        let (lo, hi, mean) = stats(&y);
        let meta = rom.field().map(|f| f.meta().clone()).or_else(|| rom.pino().map(|p| p.meta().clone()));
        let (fname, unit) = meta.map(|m| (m.name, m.unit)).unwrap_or_default();
        out += &format!(
            "ROM '{name}' predicted field '{fname}' [{unit}] with {} values: min {lo:.6e}, max {hi:.6e}, mean {mean:.6e}\n",
            y.len()
        );
        if let Some(sd) = sd {
            let (_, smax, smean) = stats(&sd);
            out += &format!("standard deviation: mean {smean:.3e}, max {smax:.3e}\n");
        }
        out += "save_rom writes the ROM for the ROM explorer (the field on its mesh) and ctl_rom\n";
    }
    out += "this is a surrogate prediction, not a simulation result; confirm with run_study / promote_and_verify\n";
    Ok(out)
}

fn rom_field_options(a: &Json) -> Result<crate::rom::FieldRomOptions, String> {
    let mut opts = crate::rom::FieldRomOptions {
        kind: crate::rom::parse_kind(s_arg(a, "kind").unwrap_or("auto"))?,
        ..Default::default()
    };
    if let Some(e) = f_arg(a, "energy")? {
        if !(e > 0.0 && e <= 1.0) {
            return Err("'energy' must be in (0, 1]".into());
        }
        opts.pod.energy = e;
    }
    if let Some(r) = u_arg(a, "max_rank")? {
        opts.pod.max_rank = r;
    }
    Ok(opts)
}

fn train_field_rom(acc: &dyn Access, a: &Json) -> Result<String, String> {
    use crate::rom::{CollectOptions, FieldSource};
    let name = s_arg(a, "name").ok_or("'name' is required")?.trim().to_string();
    if name.is_empty() {
        return Err("'name' must not be empty".into());
    }
    let part = u_arg(a, "part")?.unwrap_or(0);
    let src = match s_arg(a, "source").unwrap_or("pde_field") {
        "pde_field" => FieldSource::PdeField { comp: s_arg(a, "comp").unwrap_or("").to_string() },
        "node_field" => FieldSource::NodeField,
        "part_temperature" => FieldSource::PartTemperature { part },
        "stress" => FieldSource::Stress { part },
        "channels" => {
            let names = str_list(arg(a, "channels"), "channels")?;
            if names.is_empty() {
                return Err("source 'channels' needs 'channels': result channel names such as \"Block | temperature\" (see get_results)".into());
            }
            FieldSource::Channels { names }
        }
        other => {
            return Err(format!(
                "unknown source '{other}'; use pde_field, node_field, part_temperature, stress or channels"
            ));
        }
    };
    let mut copts = CollectOptions::default();
    if let Some(n) = u_arg(a, "every")? {
        copts.every = n.max(1);
    }
    if let Some(t) = f_arg(a, "t_min")? {
        copts.t_min = t;
    }
    if let Some(t) = f_arg(a, "t_max")? {
        copts.t_max = t;
    }
    copts.last_only = b_arg(a, "last_only")?.unwrap_or(false);
    copts.time_as_param = b_arg(a, "time_as_param")?.unwrap_or(false);
    let dynamic = s_arg(a, "dynamic").map(|s| s.trim().to_ascii_lowercase());
    if let Some(d_mode) = dynamic.as_deref() {
        if !matches!(d_mode, "opinf" | "dmd") {
            return Err(format!("unknown dynamic '{d_mode}'; use opinf or dmd"));
        }
        if arg(a, "inputs").is_some() {
            copts.inputs = str_list(arg(a, "inputs"), "inputs")?;
        }
        let mut pod_opts = crate::rom::PodOptions::default();
        if let Some(e) = f_arg(a, "energy")? {
            if !(e > 0.0 && e <= 1.0) {
                return Err("'energy' must be in (0, 1]".into());
            }
            pod_opts.energy = e;
        }
        if let Some(r) = u_arg(a, "max_rank")? {
            pod_opts.max_rank = r;
        }
        let slot: Arc<Mutex<Option<DynamicRomHandle>>> = Arc::new(Mutex::new(None));
        let out = slot.clone();
        let mode = d_mode.to_string();
        let info = acc.edit(
            "train_field_rom",
            Box::new(move |c| {
                if c.results.is_empty() {
                    return Err("no results: run_study on a transient model first, then train_field_rom with dynamic".into());
                }
                let set = crate::rom::collect(c.project, c.results, &src, &copts)?;
                let (sys, t_bounds, u_bounds) = if mode == "opinf" {
                    let pod = crate::rom::Pod::fit(&set.snapshots, &pod_opts)?;
                    let sys = crate::rom::opinf_from_snapshots(&set, pod, &crate::rom::OpInfOptions::default())?;
                    let t_lo = set.times.iter().copied().fold(f64::INFINITY, f64::min);
                    let t_hi = set.times.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let ub = (0..sys.m)
                        .map(|j| {
                            let lo = set.inputs.iter().filter_map(|u| u.get(j).copied()).fold(f64::INFINITY, f64::min);
                            let hi = set.inputs.iter().filter_map(|u| u.get(j).copied()).fold(f64::NEG_INFINITY, f64::max);
                            if lo.is_finite() && hi.is_finite() { (lo, hi) } else { (0.0, 0.0) }
                        })
                        .collect();
                    (sys, (0.0, (t_hi - t_lo).max(0.0)), ub)
                } else {
                    let first = set.trajectory.first().copied().unwrap_or(0);
                    let idx: Vec<usize> = (0..set.len()).filter(|&j| set.trajectory[j] == first).collect();
                    if idx.len() < 3 {
                        return Err("DMD needs at least 3 time frames in the first case".into());
                    }
                    let snaps: Vec<Vec<f64>> = idx.iter().map(|&j| set.snapshots[j].clone()).collect();
                    let span = set.times[idx[idx.len() - 1]] - set.times[idx[0]];
                    let dt = span / (idx.len() - 1) as f64;
                    let d = crate::rom::Dmd::fit(
                        &snaps,
                        dt,
                        &crate::rom::DmdOptions {
                            rank: pod_opts.max_rank,
                            energy: pod_opts.energy,
                            ..Default::default()
                        },
                    )?;
                    (d.to_reduced_system(&snaps[0]), (0.0, span.max(0.0)), Vec::new())
                };
                let msg = format!(
                    "dynamic {mode} ROM from {} snapshot(s) of {} value(s): rank {}, {} input(s) [{}], mode {:?}",
                    set.len(),
                    set.n_dof,
                    sys.r,
                    sys.m,
                    sys.input_names.join(", "),
                    sys.mode
                );
                *out.lock().unwrap_or_else(|e| e.into_inner()) = Some(DynamicRomHandle::new(sys, t_bounds, u_bounds));
                Ok(Json::String(msg))
            }),
        )?;
        let handle = slot.lock().unwrap_or_else(|e| e.into_inner()).take().ok_or("training produced no dynamic ROM")?;
        roms(acc).lock().unwrap_or_else(|e| e.into_inner()).insert(name.clone(), Arc::new(handle));
        return Ok(format!(
            "dynamic ROM '{name}' trained ({})\nnext: predict_rom (evaluate at t and inputs), save_rom (.omprom), export_rom (c99 / onnx step)\n",
            info.as_str().unwrap_or("")
        ));
    }
    let opts = rom_field_options(a)?;
    let slot: Arc<Mutex<Option<crate::rom::FieldRom>>> = Arc::new(Mutex::new(None));
    let out = slot.clone();
    let info = acc.edit(
        "train_field_rom",
        Box::new(move |c| {
            if c.results.is_empty() {
                return Err("no results: run_study for all cases of a case-parametric model first (add_case / set_case_param), then train_field_rom".into());
            }
            let set = crate::rom::collect(c.project, c.results, &src, &copts)?;
            if set.param_names.is_empty() && !copts.time_as_param {
                return Err("the model has no case parameters, so there is nothing to regress on: add cases with parameters (set_case_param with \"[name]\" attributes) and run all of them, or set time_as_param = true to learn one transient run".into());
            }
            let bounds = set.param_bounds();
            let rom = crate::rom::FieldRom::from_snapshots(&set, Some(bounds), &opts)?;
            let msg = format!(
                "{} snapshot(s) of {} value(s) from {} case(s); parameters [{}]; field '{}' [{}]; POD rank {} capturing {:.4} % of the energy; bounds {:?}",
                set.len(),
                set.n_dof,
                set.trajectories().len(),
                set.param_names.join(", "),
                set.meta.name,
                set.meta.unit,
                rom.rank(),
                rom.pod().energy * 100.0,
                rom.bounds()
            );
            *out.lock().unwrap_or_else(|e| e.into_inner()) = Some(rom);
            Ok(Json::String(msg))
        }),
    )?;
    let rom = slot.lock().unwrap_or_else(|e| e.into_inner()).take().ok_or("training produced no ROM")?;
    roms(acc).lock().unwrap_or_else(|e| e.into_inner()).insert(name.clone(), Arc::new(rom));
    Ok(format!(
        "field ROM '{name}' trained on {}\nnext: predict_rom (summary of a predicted field), save_rom (.omprom for ctl_rom and the ROM explorer), export_rom (c99 / onnx decoder)\n",
        info.as_str().unwrap_or("")
    ))
}

fn stored_rom(acc: &dyn Access, name: &str) -> Result<Arc<dyn RomHandle>, String> {
    let store = roms(acc);
    let g = store.lock().unwrap_or_else(|e| e.into_inner());
    g.get(name).cloned().ok_or_else(|| {
        format!(
            "no ROM '{name}'; trained ROMs: {}",
            if g.is_empty() {
                "(none, call train_rom, train_field_rom or train_pino)".to_string()
            } else {
                g.keys().cloned().collect::<Vec<_>>().join(", ")
            }
        )
    })
}

fn num_vec(v: &Json, what: &str) -> Result<Vec<f64>, String> {
    let arr = v.as_array().ok_or_else(|| format!("'{what}' must be a list of numbers"))?;
    arr.iter()
        .enumerate()
        .map(|(i, x)| {
            super::params::num_of(x)
                .filter(|f| f.is_finite())
                .ok_or_else(|| format!("{what}[{i}] must be a finite number"))
        })
        .collect()
}

fn parse_domain_pair(a: &Json, key: &str, default: (f64, f64)) -> Result<(f64, f64), String> {
    let Some(v) = arg(a, key) else {
        return Ok(default);
    };
    let pair = num_vec(v, key)?;
    if pair.len() != 2 || pair[0] >= pair[1] {
        return Err(format!("'{key}' must be [lo, hi] with finite lo < hi"));
    }
    Ok((pair[0], pair[1]))
}

fn parse_pino_activation(s: &str) -> Result<crate::rom::PinoActivation, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "gelu" => Ok(crate::rom::PinoActivation::Gelu),
        "silu" | "swish" => Ok(crate::rom::PinoActivation::Silu),
        "tanh" => Ok(crate::rom::PinoActivation::Tanh),
        other => Err(format!("unknown activation '{other}'; expected gelu, silu, or tanh")),
    }
}

fn parse_pad_mode(s: &str) -> Result<crate::rom::PadMode, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "none" => Ok(crate::rom::PadMode::None),
        "zero" => Ok(crate::rom::PadMode::Zero),
        "reflect" => Ok(crate::rom::PadMode::Reflect),
        other => Err(format!("unknown pad_mode '{other}'; expected none, zero, or reflect")),
    }
}

fn parse_diff_method(s: &str) -> Result<crate::rom::DiffMethod, String> {
    match s.trim().to_ascii_lowercase().replace(['-', ' '], "_").as_str() {
        "spectral" => Ok(crate::rom::DiffMethod::Spectral),
        "finite_diff" | "finitediff" | "fd" => Ok(crate::rom::DiffMethod::FiniteDiff),
        "hybrid" => Ok(crate::rom::DiffMethod::Hybrid),
        other => Err(format!("unknown diff_method '{other}'; expected spectral, finite_diff, or hybrid")),
    }
}

fn parse_pino_bc_point(v: &Json, ctx: &str) -> Result<crate::rom::PinoBcPoint, String> {
    let o = v.as_object().ok_or_else(|| format!("{ctx} must be an object"))?;
    let idx_f = o
        .get("idx")
        .and_then(super::params::num_of)
        .filter(|x| *x >= 0.0 && x.fract() == 0.0)
        .ok_or_else(|| format!("{ctx}: 'idx' must be a non-negative integer"))?;
    let channel = match o.get("channel").filter(|x| !x.is_null()) {
        None => 0usize,
        Some(c) => c
            .as_u64()
            .ok_or_else(|| format!("{ctx}: 'channel' must be a non-negative integer"))? as usize,
    };
    let value = o
        .get("value")
        .and_then(super::params::num_of)
        .filter(|x| x.is_finite())
        .ok_or_else(|| format!("{ctx}: 'value' must be a finite number"))?;
    let is_neumann = o.get("is_neumann").and_then(super::params::bool_of).unwrap_or(false);
    let axis = match o.get("axis").filter(|x| !x.is_null()) {
        None => 0usize,
        Some(ax) => ax
            .as_u64()
            .ok_or_else(|| format!("{ctx}: 'axis' must be a non-negative integer"))? as usize,
    };
    let sign = o.get("sign").and_then(super::params::num_of).filter(|x| x.is_finite()).unwrap_or(1.0);
    Ok(crate::rom::PinoBcPoint { idx: idx_f as usize, channel, value, is_neumann, axis, sign })
}

fn parse_pino_bc_list(v: &Json, n_samples: usize) -> Result<Vec<Vec<crate::rom::PinoBcPoint>>, String> {
    let arr = v.as_array().ok_or("'bc_constraints' must be an array")?;
    if arr.is_empty() {
        return Ok(vec![Vec::new(); n_samples]);
    }
    if arr[0].is_array() {
        if arr.len() != n_samples {
            return Err(format!(
                "'bc_constraints' has {} per-sample list(s), expected {n_samples}",
                arr.len()
            ));
        }
        let mut out = Vec::with_capacity(n_samples);
        for (j, item) in arr.iter().enumerate() {
            let sub = item.as_array().ok_or_else(|| format!("bc_constraints[{j}] must be an array"))?;
            let pts = sub
                .iter()
                .enumerate()
                .map(|(k, p)| parse_pino_bc_point(p, &format!("bc_constraints[{j}][{k}]")))
                .collect::<Result<Vec<_>, _>>()?;
            out.push(pts);
        }
        Ok(out)
    } else {
        let shared = arr
            .iter()
            .enumerate()
            .map(|(k, p)| parse_pino_bc_point(p, &format!("bc_constraints[{k}]")))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(vec![shared; n_samples])
    }
}

fn build_pino_grid(
    nx: usize,
    ny: Option<usize>,
    domain_x: (f64, f64),
    domain_y: (f64, f64),
    periodic_x: bool,
    periodic_y: bool,
) -> Result<crate::rom::PinoGrid, String> {
    if nx < 2 {
        return Err(format!("PINO grid requires nx >= 2 (got {nx})"));
    }
    if !domain_x.0.is_finite() || !domain_x.1.is_finite() || domain_x.0 >= domain_x.1 {
        return Err(format!("domain_x must be finite with x0 < x1 (got {domain_x:?})"));
    }
    match ny {
        Some(ny_val) => {
            if ny_val < 2 {
                return Err(format!("2D PINO grid requires ny >= 2 (got {ny_val})"));
            }
            if !domain_y.0.is_finite() || !domain_y.1.is_finite() || domain_y.0 >= domain_y.1 {
                return Err(format!("domain_y must be finite with y0 < y1 (got {domain_y:?})"));
            }
            Ok(crate::rom::PinoGrid::Grid2d { nx, ny: ny_val, domain_x, domain_y, periodic_x, periodic_y })
        }
        None => Ok(crate::rom::PinoGrid::Grid1d { n: nx, domain: domain_x, periodic: periodic_x }),
    }
}

fn parse_pino_config_base(a: &Json, grid: crate::rom::PinoGrid) -> Result<crate::rom::PinoConfig, String> {
    let mut cfg = crate::rom::PinoConfig { grid, ..Default::default() };
    if let Some(m) = u_arg(a, "modes")? {
        if m == 0 {
            return Err("'modes' must be >= 1".into());
        }
        cfg.modes_x = m;
        cfg.modes_y = m;
    }
    if let Some(mx) = u_arg(a, "modes_x")? {
        if mx == 0 {
            return Err("'modes_x' must be >= 1".into());
        }
        cfg.modes_x = mx;
    }
    if let Some(my) = u_arg(a, "modes_y")? {
        if my == 0 {
            return Err("'modes_y' must be >= 1".into());
        }
        cfg.modes_y = my;
    }
    if let Some(w) = u_arg(a, "width")? {
        if w == 0 || w > 128 {
            return Err("'width' must be in 1..=128".into());
        }
        cfg.width = w;
        if arg(a, "proj_width").is_none() {
            cfg.proj_width = (2 * w).max(16);
        }
    }
    if let Some(pw) = u_arg(a, "proj_width")? {
        if pw == 0 || pw > 256 {
            return Err("'proj_width' must be in 1..=256".into());
        }
        cfg.proj_width = pw;
    }
    if let Some(l) = u_arg(a, "layers")? {
        if l == 0 || l > 12 {
            return Err("'layers' must be in 1..=12".into());
        }
        cfg.n_layers = l;
    }
    if let Some(p) = u_arg(a, "pad")? {
        if p > 64 {
            return Err("'pad' must be <= 64".into());
        }
        cfg.pad = p;
    }
    if let Some(s) = s_arg(a, "pad_mode") {
        cfg.pad_mode = parse_pad_mode(s)?;
    }
    if let Some(s) = s_arg(a, "activation") {
        cfg.activation = parse_pino_activation(s)?;
    }
    if let Some(b) = b_arg(a, "append_grid")? {
        cfg.append_grid = b;
    }
    if let Some(s) = s_arg(a, "pde") {
        cfg.pde = crate::rom::parse_pino_pde(s)?;
    }
    if let Some(s) = s_arg(a, "diff_method") {
        cfg.diff_method = parse_diff_method(s)?;
    }
    if let Some(ep) = u_arg(a, "epochs")? {
        if ep > 5000 {
            return Err("'epochs' exceeds cap 5000".into());
        }
        cfg.epochs = ep;
    }
    if let Some(lr) = f_arg(a, "lr")? {
        if !(lr > 0.0 && lr.is_finite()) {
            return Err("'lr' must be finite and > 0".into());
        }
        cfg.lr = lr;
    }
    if let Some(wd) = f_arg(a, "weight_decay")? {
        if !(wd >= 0.0 && wd.is_finite()) {
            return Err("'weight_decay' must be finite and >= 0".into());
        }
        cfg.weight_decay = wd;
    }
    if let Some(it) = u_arg(a, "lbfgs_iters")? {
        if it > 500 {
            return Err("'lbfgs_iters' exceeds cap 500".into());
        }
        cfg.lbfgs_iters = it;
    }
    if let Some(v) = f_arg(a, "lambda_data")? {
        if !(v >= 0.0 && v.is_finite()) {
            return Err("'lambda_data' must be finite and >= 0".into());
        }
        cfg.lambda_data = v;
    }
    if let Some(v) = f_arg(a, "lambda_pde")? {
        if !(v >= 0.0 && v.is_finite()) {
            return Err("'lambda_pde' must be finite and >= 0".into());
        }
        cfg.lambda_pde = v;
    } else if !matches!(cfg.pde, crate::rom::PinoPde::None) {
        cfg.lambda_pde = 1.0;
    }
    if let Some(v) = f_arg(a, "lambda_ic")? {
        if !(v >= 0.0 && v.is_finite()) {
            return Err("'lambda_ic' must be finite and >= 0".into());
        }
        cfg.lambda_ic = v;
    }
    if let Some(v) = f_arg(a, "lambda_bc")? {
        if !(v >= 0.0 && v.is_finite()) {
            return Err("'lambda_bc' must be finite and >= 0".into());
        }
        cfg.lambda_bc = v;
    }
    if let Some(b) = b_arg(a, "relative_l2_data")? {
        cfg.relative_l2_data = b;
    }
    if let Some(seed) = u_arg(a, "seed")? {
        cfg.seed = seed as u64;
    }
    Ok(cfg)
}

fn grid_summary_json(g: &crate::rom::PinoGrid) -> Json {
    match *g {
        crate::rom::PinoGrid::Grid1d { n, domain, periodic } => json!({
            "dim": 1,
            "nx": n,
            "ny": 1,
            "domain_x": [domain.0, domain.1],
            "periodic_x": periodic,
        }),
        crate::rom::PinoGrid::Grid2d { nx, ny, domain_x, domain_y, periodic_x, periodic_y } => json!({
            "dim": 2,
            "nx": nx,
            "ny": ny,
            "domain_x": [domain_x.0, domain_x.1],
            "domain_y": [domain_y.0, domain_y.1],
            "periodic_x": periodic_x,
            "periodic_y": periodic_y,
        }),
    }
}

fn field_stats_json(values: &[f64]) -> Json {
    if values.is_empty() {
        return json!({"min": null, "max": null, "mean": null, "rms": null, "l2_norm": 0.0});
    }
    let (mut lo, mut hi, mut sum, mut sum_sq) = (f64::INFINITY, f64::NEG_INFINITY, 0.0, 0.0);
    for &x in values {
        lo = lo.min(x);
        hi = hi.max(x);
        sum += x;
        sum_sq += x * x;
    }
    let n = values.len() as f64;
    json!({
        "min": lo,
        "max": hi,
        "mean": sum / n,
        "rms": (sum_sq / n).sqrt(),
        "l2_norm": sum_sq.sqrt(),
    })
}

fn train_pino(acc: &dyn Access, a: &Json) -> Result<String, String> {
    use crate::rom::{CollectOptions, FieldLocation, FieldMeta, FieldSource, PinoGrid, PinoModel, PinoPde, PinoSample};
    let name = s_arg(a, "name").ok_or("'name' is required")?.trim().to_string();
    if name.is_empty() {
        return Err("'name' must not be empty".into());
    }
    let domain_x = parse_domain_pair(a, "domain_x", (0.0, 1.0))?;
    let domain_y = parse_domain_pair(a, "domain_y", (0.0, 1.0))?;
    let periodic_x = b_arg(a, "periodic_x")?.unwrap_or(false);
    let periodic_y = b_arg(a, "periodic_y")?.unwrap_or(false);
    let ny_arg = u_arg(a, "ny")?;

    let model = if let Some(inputs_val) = arg(a, "inputs") {
        let inputs_raw = num_matrix(inputs_val, "inputs")?;
        if inputs_raw.is_empty() {
            return Err("'inputs' must contain at least one sample".into());
        }
        let first_len = inputs_raw[0].len();
        if first_len == 0 || inputs_raw.iter().any(|r| r.len() != first_len) {
            return Err("every sample in 'inputs' must have the same non-zero length".into());
        }
        let n_samples = inputs_raw.len();
        let nx = match u_arg(a, "nx")? {
            Some(n) => n,
            None => {
                if ny_arg.is_some() {
                    return Err("'nx' is required when 'ny' is set for a 2D PINO grid".into());
                }
                let ic_hint = u_arg(a, "in_channels")?.unwrap_or(1);
                if ic_hint == 0 || first_len % ic_hint != 0 {
                    return Err(format!(
                        "inputs[0] length ({first_len}) is not divisible by in_channels ({ic_hint}); pass 'nx'"
                    ));
                }
                first_len / ic_hint
            }
        };
        let grid = build_pino_grid(nx, ny_arg, domain_x, domain_y, periodic_x, periodic_y)?;
        let n_pts = grid.len();
        let in_channels = match u_arg(a, "in_channels")? {
            Some(ic) => {
                if ic == 0 || first_len != n_pts * ic {
                    return Err(format!(
                        "inputs[0] has {first_len} values, expected {} (grid points {n_pts} * in_channels {ic})",
                        n_pts * ic
                    ));
                }
                ic
            }
            None => {
                if first_len % n_pts != 0 {
                    return Err(format!(
                        "inputs[0] has {first_len} values, which is not a multiple of grid size {n_pts}; check nx/ny"
                    ));
                }
                first_len / n_pts
            }
        };

        let target_grid = match (u_arg(a, "target_nx")?, u_arg(a, "target_ny")?) {
            (None, None) => None,
            (tnx, tny) => match grid {
                PinoGrid::Grid1d { n, domain, periodic } => {
                    if tny.is_some() {
                        return Err("'target_ny' is only valid for 2D PINO grids (set 'ny')".into());
                    }
                    let tn = tnx.unwrap_or(n);
                    if tn < 2 {
                        return Err(format!("'target_nx' must be >= 2 (got {tn})"));
                    }
                    Some(PinoGrid::Grid1d { n: tn, domain, periodic })
                }
                PinoGrid::Grid2d { nx: gx, ny: gy, domain_x, domain_y, periodic_x, periodic_y } => {
                    let tn_x = tnx.unwrap_or(gx);
                    let tn_y = tny.unwrap_or(gy);
                    if tn_x < 2 || tn_y < 2 {
                        return Err(format!("2D target grid requires target_nx >= 2 and target_ny >= 2 (got {tn_x}x{tn_y})"));
                    }
                    Some(PinoGrid::Grid2d { nx: tn_x, ny: tn_y, domain_x, domain_y, periodic_x, periodic_y })
                }
            },
        };
        let tgt_pts = target_grid.as_ref().unwrap_or(&grid).len();

        let targets_opt: Vec<Option<Vec<f64>>> = match arg(a, "targets") {
            None => vec![None; n_samples],
            Some(tv) => {
                let arr = tv.as_array().ok_or("'targets' must be an array matching 'inputs'")?;
                if arr.len() != n_samples {
                    return Err(format!("'targets' has {} item(s), expected {n_samples} to match 'inputs'", arr.len()));
                }
                arr.iter()
                    .enumerate()
                    .map(|(j, item)| {
                        if item.is_null() {
                            Ok(None)
                        } else {
                            Ok(Some(num_vec(item, &format!("targets[{j}]"))?))
                        }
                    })
                    .collect::<Result<Vec<_>, String>>()?
            }
        };

        let out_channels = match u_arg(a, "out_channels")? {
            Some(oc) if oc >= 1 => oc,
            Some(_) => return Err("'out_channels' must be >= 1".into()),
            None => {
                if let Some(first_tgt) = targets_opt.iter().flatten().next() {
                    if first_tgt.is_empty() || first_tgt.len() % tgt_pts != 0 {
                        return Err(format!(
                            "target length ({}) is not a multiple of target grid size ({tgt_pts}); check target_nx/target_ny or out_channels",
                            first_tgt.len()
                        ));
                    }
                    first_tgt.len() / tgt_pts
                } else {
                    1
                }
            }
        };

        let ic_opt: Vec<Option<Vec<f64>>> = match arg(a, "ic_values") {
            None => vec![None; n_samples],
            Some(iv) => {
                let arr = iv.as_array().ok_or("'ic_values' must be an array matching 'inputs'")?;
                if arr.len() != n_samples {
                    return Err(format!("'ic_values' has {} item(s), expected {n_samples}", arr.len()));
                }
                arr.iter()
                    .enumerate()
                    .map(|(j, item)| {
                        if item.is_null() {
                            Ok(None)
                        } else {
                            Ok(Some(num_vec(item, &format!("ic_values[{j}]"))?))
                        }
                    })
                    .collect::<Result<Vec<_>, String>>()?
            }
        };
        let bcs = match arg(a, "bc_constraints") {
            None => vec![Vec::new(); n_samples],
            Some(bv) => parse_pino_bc_list(bv, n_samples)?,
        };

        let mut cfg = parse_pino_config_base(a, grid)?;
        cfg.in_channels = in_channels;
        cfg.out_channels = out_channels;
        let has_any_target = targets_opt.iter().any(Option::is_some);
        if !has_any_target && (matches!(cfg.pde, PinoPde::None) || cfg.lambda_pde <= 0.0) {
            return Err(
                "no 'targets' provided and no active PDE residual: supply 'targets' or set 'pde' (e.g. 'burgers_1d:nu=0.01') with lambda_pde > 0"
                    .into(),
            );
        }

        let samples: Vec<PinoSample> = inputs_raw
            .into_iter()
            .zip(targets_opt)
            .zip(ic_opt)
            .zip(bcs)
            .map(|(((input, target), ic_values), bc_constraints)| PinoSample {
                input,
                target,
                target_grid: target_grid.clone(),
                ic_values,
                bc_constraints,
            })
            .collect();
        let meta = FieldMeta {
            name: s_arg(a, "field_name").unwrap_or("u").to_string(),
            unit: s_arg(a, "field_unit").unwrap_or("").to_string(),
            location: FieldLocation::Nodes,
            mesh: None,
            labels: Vec::new(),
        };
        PinoModel::train(&samples, cfg, meta)?
    } else {
        let part = u_arg(a, "part")?.unwrap_or(0);
        let src = match s_arg(a, "source").unwrap_or("pde_field") {
            "pde_field" => FieldSource::PdeField { comp: s_arg(a, "comp").unwrap_or("").to_string() },
            "node_field" => FieldSource::NodeField,
            "part_temperature" => FieldSource::PartTemperature { part },
            "stress" => FieldSource::Stress { part },
            "channels" => {
                let names = str_list(arg(a, "channels"), "channels")?;
                if names.is_empty() {
                    return Err("source 'channels' needs 'channels': result channel names such as \"Block | temperature\"".into());
                }
                FieldSource::Channels { names }
            }
            other => {
                return Err(format!(
                    "unknown source '{other}'; use pde_field, node_field, part_temperature, stress, or channels"
                ));
            }
        };
        let mut copts = CollectOptions::default();
        if let Some(n) = u_arg(a, "every")? {
            copts.every = n.max(1);
        }
        if let Some(t) = f_arg(a, "t_min")? {
            copts.t_min = t;
        }
        if let Some(t) = f_arg(a, "t_max")? {
            copts.t_max = t;
        }
        copts.last_only = b_arg(a, "last_only")?.unwrap_or(false);
        copts.time_as_param = b_arg(a, "time_as_param")?.unwrap_or(false);

        let snap_slot: Arc<Mutex<Option<crate::rom::SnapshotSet>>> = Arc::new(Mutex::new(None));
        let snap_out = snap_slot.clone();
        acc.edit(
            "train_pino collect",
            Box::new(move |c| {
                if c.results.is_empty() {
                    return Err(
                        "no results: run_study on a case-parametric model first (add_case / set_case_param), or pass explicit 'inputs' (and optional 'targets'/'pde') to train_pino"
                            .into(),
                    );
                }
                let set = crate::rom::collect(c.project, c.results, &src, &copts)?;
                if set.param_names.is_empty() && !copts.time_as_param {
                    return Err(
                        "the model has no case parameters to regress on: add case parameters (set_case_param) and run all cases, or set time_as_param=true"
                            .into(),
                    );
                }
                *snap_out.lock().unwrap_or_else(|e| e.into_inner()) = Some(set);
                Ok(Json::Null)
            }),
        )?;
        let set = snap_slot
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .ok_or("snapshot collection produced no data")?;
        let nx = match u_arg(a, "nx")? {
            Some(n) => n,
            None => {
                if ny_arg.is_some() {
                    return Err("'nx' is required when 'ny' is set for a 2D PINO grid".into());
                }
                set.n_dof
            }
        };
        let grid = build_pino_grid(nx, ny_arg, domain_x, domain_y, periodic_x, periodic_y)?;
        let cfg = parse_pino_config_base(a, grid.clone())?;
        PinoModel::from_snapshots(&set, grid, cfg)?
    };

    let summary = model.summary();
    let payload = json!({
        "name": name,
        "summary": summary,
        "grid": grid_summary_json(model.grid()),
        "in_channels": model.config().in_channels,
        "out_channels": model.config().out_channels,
        "param_names": model.param_names(),
        "bounds": model.bounds(),
        "pde": format!("{:?}", model.config().pde),
        "n_params": model.n_params(),
        "n_train": model.diagnostics().n_train,
        "train_rel_l2": model.train_rel_l2(),
        "train_pde_rmse": model.train_pde_rmse(),
        "loss_initial": model.loss_history().first().copied(),
        "loss_final": model.loss_history().last().copied(),
        "next": [
            "predict_pino (evaluate with optional zero-shot super-resolution target_nx/target_ny or test-time optimization tto_steps)",
            "save_rom (write .omprom file)",
            "export_rom (format='c99' allocation-free header)"
        ],
        "disclaimer": format!(
            "Surrogate model only (predictions are not high-fidelity physics simulation results); confirm chosen designs with run_study or promote_and_verify. {}",
            crate::attest::DISCLAIMER
        ),
    });
    roms(acc).lock().unwrap_or_else(|e| e.into_inner()).insert(name, Arc::new(model));
    serde_json::to_string(&payload).map_err(|e| e.to_string())
}

fn predict_pino(acc: &dyn Access, a: &Json) -> Result<String, String> {
    let name = s_arg(a, "name").ok_or("'name' is required")?;
    let rom = stored_rom(acc, name)?;
    let pino = rom.pino().ok_or_else(|| {
        format!("ROM '{name}' is not a PINO model; use predict_rom for POD/vector/dynamic ROMs or train_pino to train a PINO ROM")
    })?;

    let eval_grid = match *pino.grid() {
        crate::rom::PinoGrid::Grid1d { n, domain, periodic } => {
            if u_arg(a, "target_ny")?.is_some() {
                return Err(format!("PINO ROM '{name}' is 1D; 'target_ny' is only valid for 2D PINO ROMs"));
            }
            let tn = u_arg(a, "target_nx")?.unwrap_or(n);
            if tn < 2 {
                return Err(format!("'target_nx' must be >= 2 (got {tn})"));
            }
            crate::rom::PinoGrid::Grid1d { n: tn, domain, periodic }
        }
        crate::rom::PinoGrid::Grid2d { nx, ny, domain_x, domain_y, periodic_x, periodic_y } => {
            let tn_x = u_arg(a, "target_nx")?.unwrap_or(nx);
            let tn_y = u_arg(a, "target_ny")?.unwrap_or(ny);
            if tn_x < 2 || tn_y < 2 {
                return Err(format!("2D super-resolution requires target_nx >= 2 and target_ny >= 2 (got {tn_x}x{tn_y})"));
            }
            crate::rom::PinoGrid::Grid2d { nx: tn_x, ny: tn_y, domain_x, domain_y, periodic_x, periodic_y }
        }
    };

    let n_pts = eval_grid.len();
    let ic = pino.config().in_channels;
    let oc = pino.config().out_channels;
    let expected_in = n_pts * ic;
    let mut warnings: Vec<String> = Vec::new();

    let input_field = if let Some(iv) = arg(a, "input") {
        let v = num_vec(iv, "input")?;
        if v.len() != expected_in {
            let (nx, ny) = eval_grid.shape();
            return Err(format!(
                "'input' has {} values, expected {expected_in} for grid {nx}x{ny} with {ic} input channel(s)",
                v.len()
            ));
        }
        v
    } else if let Some(pv) = arg(a, "params") {
        let names = pino.param_names();
        if names.is_empty() {
            return Err(format!(
                "PINO ROM '{name}' was trained on grid input fields, not scalar case parameters; pass 'input' with {expected_in} values"
            ));
        }
        let x: Vec<f64> = match pv {
            Json::Object(m) => names
                .iter()
                .map(|n| {
                    m.get(n)
                        .and_then(super::params::num_of)
                        .ok_or_else(|| format!("params lacks a finite number for '{n}'; parameters: {}", names.join(", ")))
                })
                .collect::<Result<_, _>>()?,
            Json::Array(arr) => arr
                .iter()
                .map(|v| super::params::num_of(v).ok_or_else(|| "params must contain finite numbers".to_string()))
                .collect::<Result<_, _>>()?,
            _ => return Err("'params' must be an object {name: value} or a list of numbers".into()),
        };
        if x.len() != names.len() {
            return Err(format!(
                "{} parameter value(s) given, expected {} ({})",
                x.len(),
                names.len(),
                names.join(", ")
            ));
        }
        for ((pname, &val), &(lo, hi)) in names.iter().zip(&x).zip(pino.bounds()) {
            if val < lo || val > hi {
                warnings.push(format!("{pname} = {val} is outside training bounds [{lo}, {hi}]; extrapolating"));
            }
        }
        let mut field = vec![0.0; expected_in];
        for p in 0..n_pts {
            for c in 0..ic {
                field[p * ic + c] = x.get(c).copied().unwrap_or(0.0);
            }
        }
        field
    } else {
        return Err("give either 'params' (for snapshot-trained parametric PINOs) or 'input' (grid input field)".into());
    };

    let tto_steps = u_arg(a, "tto_steps")?.unwrap_or(0);
    let tto_lbfgs = u_arg(a, "tto_lbfgs_iters")?.unwrap_or(0);
    if tto_steps > 2000 {
        return Err("'tto_steps' exceeds cap 2000".into());
    }
    if tto_lbfgs > 300 {
        return Err("'tto_lbfgs_iters' exceeds cap 300".into());
    }
    let do_tto = tto_steps > 0 || tto_lbfgs > 0;
    let super_resolution = eval_grid != *pino.grid();

    let (field, pde_rmse_before, pde_rmse_after, tto_info) = if do_tto {
        let mut tto_cfg = crate::rom::PinoTtoConfig {
            steps: tto_steps,
            lbfgs_iters: tto_lbfgs,
            ..Default::default()
        };
        if let Some(lr) = f_arg(a, "tto_lr")? {
            if !(lr > 0.0 && lr.is_finite()) {
                return Err("'tto_lr' must be finite and > 0".into());
            }
            tto_cfg.lr = lr;
        }
        if let Some(v) = f_arg(a, "lambda_pde")? {
            if !(v >= 0.0 && v.is_finite()) {
                return Err("'lambda_pde' must be finite and >= 0".into());
            }
            tto_cfg.lambda_pde = v;
        }
        if let Some(v) = f_arg(a, "lambda_ic")? {
            if !(v >= 0.0 && v.is_finite()) {
                return Err("'lambda_ic' must be finite and >= 0".into());
            }
            tto_cfg.lambda_ic = v;
        }
        if let Some(v) = f_arg(a, "lambda_bc")? {
            if !(v >= 0.0 && v.is_finite()) {
                return Err("'lambda_bc' must be finite and >= 0".into());
            }
            tto_cfg.lambda_bc = v;
        }
        if let Some(v) = f_arg(a, "anchor_weight")? {
            if !(v >= 0.0 && v.is_finite()) {
                return Err("'anchor_weight' must be finite and >= 0".into());
            }
            tto_cfg.anchor_weight = v;
        }
        let ic_values = match arg(a, "ic_values") {
            None => None,
            Some(v) => Some(num_vec(v, "ic_values")?),
        };
        let bc_constraints = match arg(a, "bc_constraints") {
            None => Vec::new(),
            Some(v) => {
                let arr = v.as_array().ok_or("'bc_constraints' must be an array of BC objects")?;
                arr.iter()
                    .enumerate()
                    .map(|(k, p)| parse_pino_bc_point(p, &format!("bc_constraints[{k}]")))
                    .collect::<Result<Vec<_>, _>>()?
            }
        };
        let sample = crate::rom::PinoSample {
            input: input_field,
            target: None,
            target_grid: Some(eval_grid.clone()),
            ic_values,
            bc_constraints,
        };
        let res = pino.test_time_optimize(&sample, &tto_cfg)?;
        let info = json!({
            "enabled": true,
            "steps": tto_steps,
            "lbfgs_iters": tto_lbfgs,
            "loss_initial": res.loss_history.first().copied(),
            "loss_final": res.loss_history.last().copied(),
        });
        (res.field, res.pde_rmse_before, Some(res.pde_rmse_after), info)
    } else {
        let pred = if super_resolution {
            pino.predict_at_resolution(&input_field, &eval_grid)?
        } else {
            pino.predict(&input_field)
        };
        let rmse = pino.eval_pde_rmse_at(&eval_grid, &input_field, &pred);
        (pred, rmse, None, json!({"enabled": false}))
    };

    let (tnx, tny) = pino.grid().shape();
    let mut payload = json!({
        "name": name,
        "field_name": pino.meta().name,
        "unit": pino.meta().unit,
        "grid": grid_summary_json(&eval_grid),
        "trained_grid": [tnx, tny],
        "super_resolution": super_resolution,
        "out_channels": oc,
        "n_values": field.len(),
        "stats": field_stats_json(&field),
        "pde_rmse_before": pde_rmse_before,
        "pde_rmse_after": pde_rmse_after,
        "tto": tto_info,
        "warnings": warnings,
        "disclaimer": format!(
            "Surrogate prediction only (not a high-fidelity physics simulation result); confirm critical designs with run_study or promote_and_verify. {}",
            crate::attest::DISCLAIMER
        ),
    });
    if oc > 1 {
        let per_ch: Vec<Json> = (0..oc)
            .map(|c| {
                let slice: Vec<f64> = (0..n_pts).map(|p| field[p * oc + c]).collect();
                json!({"channel": c, "stats": field_stats_json(&slice)})
            })
            .collect();
        payload["per_channel"] = Json::Array(per_ch);
    }
    let include_values = b_arg(a, "include_values")?.unwrap_or(field.len() <= 32);
    if include_values {
        const MAX_VALS: usize = 256;
        if field.len() > MAX_VALS {
            payload["values"] = json!(&field[..MAX_VALS]);
            payload["values_truncated"] = Json::Bool(true);
        } else {
            payload["values"] = json!(field);
        }
    }
    serde_json::to_string(&payload).map_err(|e| e.to_string())
}

fn save_rom(acc: &dyn Access, a: &Json) -> Result<String, String> {
    let name = s_arg(a, "name").ok_or("'name' is required")?;
    let raw = s_arg(a, "path").ok_or("'path' is required (a .omprom file)")?;
    let rom = stored_rom(acc, name)?;
    let mut path = PathBuf::from(raw);
    if path.extension().is_none() {
        path.set_extension("omprom");
    }
    if let Some(f) = rom.field() {
        f.save(&path)?;
        return Ok(format!(
            "ROM '{name}' written to {} ({} parameter(s), POD rank {}, {} value(s) per field); use it in a ctl_rom block (attribute 'file') or open it in the ROM explorer\n",
            path.display(),
            f.param_names().len(),
            f.rank(),
            f.n_dof()
        ));
    }
    if let Some(sys) = rom.system() {
        crate::rom::io::save_system(&path, sys)?;
        return Ok(format!(
            "dynamic ROM '{name}' written to {} (rank {}, {} input(s), mode {:?}); use it in ctl_rom / rom_thermal / rom_shaft\n",
            path.display(),
            sys.r,
            sys.m,
            sys.mode
        ));
    }
    if let Some(p) = rom.pino() {
        p.save(&path)?;
        let (nx, ny) = p.grid().shape();
        return Ok(format!(
            "PINO ROM '{name}' written to {} ({}D grid {nx}x{ny}, {} -> {} ch, {} params, rel L2 = {:.4e}, PDE RMSE = {:.4e}); load with PinoModel::load or run_inverse(pino_rom_path=...)\n",
            path.display(),
            p.grid().dim(),
            p.config().in_channels,
            p.config().out_channels,
            p.n_params(),
            p.train_rel_l2(),
            p.train_pde_rmse()
        ));
    }
    Err("this ROM cannot be saved".into())
}

fn export_rom(acc: &dyn Access, a: &Json) -> Result<String, String> {
    let name = s_arg(a, "name").ok_or("'name' is required")?;
    let raw = s_arg(a, "path").ok_or("'path' is required")?;
    let rom = stored_rom(acc, name)?;
    let format = s_arg(a, "format").ok_or("'format' is required: c99 or onnx")?.trim().to_ascii_lowercase();
    let path = PathBuf::from(raw);
    let (bytes, desc): (Vec<u8>, String) = if let Some(f) = rom.field() {
        let bytes = match format.as_str() {
            "c99" | "c" => {
                let prefix = s_arg(a, "prefix").unwrap_or(name);
                crate::rom::export_c::pod_decoder_c99(f.pod(), prefix, &f.meta().name).into_bytes()
            }
            "onnx" => crate::rom::export_onnx::pod_decoder_onnx(f.pod()),
            other => return Err(format!("unknown format '{other}'; use c99 or onnx")),
        };
        (
            bytes,
            format!(
                "POD decoder of ROM '{name}' ({} modes, {} values) written to {} as {format}",
                f.rank(),
                f.n_dof(),
                path.display()
            ),
        )
    } else if let Some(sys) = rom.system() {
        let dt = match sys.mode {
            crate::rom::TimeMode::Discrete { dt } => f_arg(a, "dt")?.unwrap_or(dt),
            crate::rom::TimeMode::Continuous { max_step } => f_arg(a, "dt")?.unwrap_or(max_step),
        };
        let bytes = match format.as_str() {
            "c99" | "c" => {
                let prefix = s_arg(a, "prefix").unwrap_or(name);
                crate::rom::export_c::reduced_system_c99(sys, prefix).into_bytes()
            }
            "onnx" => crate::rom::export_onnx::reduced_system_step_onnx(sys, dt),
            other => return Err(format!("unknown format '{other}'; use c99 or onnx")),
        };
        (
            bytes,
            format!(
                "dynamic ROM '{name}' (rank {}, {} input(s), dt={dt} s) written to {} as {format}",
                sys.r,
                sys.m,
                path.display()
            ),
        )
    } else if let Some(p) = rom.pino() {
        let bytes = match format.as_str() {
            "c99" | "c" => {
                let prefix = s_arg(a, "prefix").unwrap_or(name);
                p.export_c99(prefix).into_bytes()
            }
            "onnx" => {
                return Err(
                    "ONNX export is not supported for PINO ROMs; use format='c99' for an allocation-free C99 header or save_rom for a .omprom file"
                        .into(),
                );
            }
            other => return Err(format!("unknown format '{other}'; use c99 or onnx")),
        };
        let (nx, ny) = p.grid().shape();
        (
            bytes,
            format!(
                "PINO ROM '{name}' ({}D grid {nx}x{ny}, {} params) written to {} as c99",
                p.grid().dim(),
                p.n_params(),
                path.display()
            ),
        )
    } else {
        return Err("this ROM cannot be exported".into());
    };
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
    }
    std::fs::write(&path, &bytes).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    Ok(format!("{desc} ({} bytes)\n", bytes.len()))
}

// ---------------------------------------------------------------------------------------------
// evidence packs, packages, workers
// ---------------------------------------------------------------------------------------------

fn attest_model(acc: &dyn Access, a: &Json) -> Result<String, String> {
    let set = s_arg(a, "check_set").unwrap_or(crate::attest::checks::DEFAULT_CHECK_SET).to_string();
    let cancel = Arc::new(AtomicBool::new(false));
    let path: PathBuf = match s_arg(a, "path") {
        Some(p) => PathBuf::from(p),
        None => {
            let (_, _, cur, _) = model_state(acc)?;
            let p = cur.ok_or("the open model has no file yet; save_model first or give 'path'")?;
            call_tool(acc, "save_model", &json!({"path": p, "with_results": p.ends_with(".ompr")}), &cancel)?;
            PathBuf::from(p)
        }
    };
    if !path.is_file() {
        return Err(format!("{} is not a file", path.display()));
    }
    let pack = ext::attest(&path, &set)?;
    Ok(format!("evidence pack ({set}) written: {}\n{}", pack.display(), crate::attest::DISCLAIMER))
}

fn pkg_search(a: &Json) -> Result<String, String> {
    let q = s_arg(a, "query").ok_or("'query' is required")?;
    ext::pkg_search(q, u_arg(a, "limit")?.unwrap_or(20).clamp(1, 100))
}

fn pkg_install(a: &Json) -> Result<String, String> {
    let id = s_arg(a, "id").ok_or("'id' is required")?;
    ext::pkg_install(id, s_arg(a, "version"), b_arg(a, "dry_run")?.unwrap_or(false))
}

fn run_on_workers(a: &Json) -> Result<String, String> {
    let model = PathBuf::from(s_arg(a, "model_path").ok_or("'model_path' is required (save_model first)")?);
    if !model.is_file() {
        return Err(format!("{} is not a file; save_model first", model.display()));
    }
    let workers = str_list(arg(a, "workers"), "workers")?;
    let cases: Option<Vec<usize>> = match arg(a, "cases") {
        None => None,
        Some(v) => Some(
            v.as_array()
                .ok_or("'cases' must be a list of case indices")?
                .iter()
                .map(|x| x.as_u64().map(|n| n as usize).ok_or("'cases' must hold non-negative integers"))
                .collect::<Result<_, _>>()?,
        ),
    };
    let t = super::tools::f_arg(a, "timeout_s")?.unwrap_or(300.0).max(1.0);
    ext::run_on_workers(&model, &workers, cases.as_deref(), t)
}
