//! Model-order reduction: snapshot collection, POD, DMD, operator inference, parametric field ROMs
//! and their export (native `ctl_rom` block, C99 source, ONNX, `.omprom` files).
//!
//! | Submodule | Responsibility |
//! |---|---|
//! | [`snapshots`] | run results (transient / parametric cases) → snapshot matrix with parameters, times, inputs, mesh |
//! | [`pod`] | thin-SVD POD with energy truncation and a diagonal (mass / area) inner product, GEMV reconstruction |
//! | [`dmd`] | exact DMD (Tu et al. 2014) with optimal amplitudes (Jovanović et al. 2014), continuous exponents |
//! | [`opinf`] | operator inference (Peherstorfer & Willcox 2016) of `c + A x + H (x⊗x) + B u` with Tikhonov regularization; [`ReducedSystem`] |
//! | [`field_rom`] | [`FieldRom`]: POD + GP / PCE / RBF / MLP regressors of [`crate::opt::surrogate`] → field mean and standard deviation |
//! | [`export_c`] | standalone C99 header (operators as `const` arrays, step / output functions; POD decoder) |
//! | [`export_onnx`] | ONNX step graph of a reduced system and POD decoder graph |
//! | [`block`] | `ctl_rom` signal-graph block runtime (dynamic or field ROM) |
//! | [`interface`] | ROMs with physical interfaces: training on full-order data, implicit step admittance, steady map, passivity check |
//! | [`couple`] | `rom_thermal` / `rom_shaft` components: ROMs on heat interfaces (lumped network) and shaft interfaces (Chrono) |
//! | [`cli`] | `omp-cli rom train / info / export` |
//! | [`io`] | `.omprom` files (gzip JSON) |
//! | [`linalg`] | small dense algebra shared with [`crate::assimilate`] |

pub mod block;
pub mod cli;
pub mod couple;
pub mod dmd;
pub mod export_c;
pub mod export_onnx;
pub mod field_rom;
pub mod interface;
pub mod io;
pub mod linalg;
pub mod opinf;
pub mod pino;
pub mod pod;
pub mod rt_compile;
pub mod snapshots;

pub use couple::{channel_notes, defs, specific_help, validate};
pub use dmd::{Dmd, DmdOptions};
pub use field_rom::{FieldRom, FieldRomFile, FieldRomOptions, parse_kind};
pub use interface::{InterfaceData, InterfaceRomOptions, Passivity, fit_interface_rom, passivity};
pub use opinf::{OpInfOptions, OutputMap, ReducedSystem, TimeMode, Trajectory, opinf_fit, opinf_from_snapshots};
pub use pino::{
    DiffMethod, PINO_FORMAT, PadMode, PinoActivation, PinoBcPoint, PinoConfig, PinoFile, PinoGrid,
    PinoInverseConfig, PinoInverseResult, PinoLayerWeights, PinoModel, PinoObservation, PinoPde, PinoSample,
    PinoTtoConfig, PinoTtoResult, parse_pino_pde, sample_grid_field,
};
pub use pod::{Pod, PodOptions};
pub use rt_compile::{
    AeroForceSurrogate, AeroSample, AeroSurrogateBundle, BakedThermalRom, DomainValidation, MvemCalibrationPoint,
    MvemEngineModel, MvemGeometry, MvemState, MvemStepResult, RtCompileCandidate, RtCompileConfig, RtCompiledModel,
    ThermalNetworkData, ThermalPort, bake_cfd_aero_surrogate, bake_motor_machine_lut, bake_passive_thermal_rom,
    bake_passive_thermal_rom_for_solid, compile_for_realtime, enforce_spd_thermal_passivity,
    inspect_rt_compile_candidates,
};
pub use snapshots::{CollectOptions, FieldLocation, FieldMesh, FieldMeta, FieldSource, SnapshotSet, collect};

/// Trains a field ROM on scalar or vector outputs `outputs[j]` at parameters `inputs[j]` (e.g. the
/// assistant's `train_rom` tool): the outputs are one "field" of named values.
pub fn train_vector_rom(
    param_names: Vec<String>,
    bounds: Vec<(f64, f64)>,
    output_names: Vec<String>,
    inputs: &[Vec<f64>],
    outputs: &[Vec<f64>],
    kind: &str,
) -> Result<FieldRom, String> {
    let mut opts = FieldRomOptions { kind: parse_kind(kind)?, ..Default::default() };
    // few outputs: keep every mode, no truncation floor beyond round-off
    opts.pod.energy = 1.0;
    if let Some((j, o)) = outputs.iter().enumerate().find(|(_, o)| o.len() != output_names.len()) {
        return Err(format!("sample {j} has {} outputs, expected {}", o.len(), output_names.len()));
    }
    let meta = FieldMeta {
        name: "outputs".into(),
        unit: String::new(),
        location: FieldLocation::Values,
        mesh: None,
        labels: output_names,
    };
    let b = if bounds.is_empty() { None } else { Some(bounds) };
    FieldRom::train(inputs, outputs, param_names, b, meta, &opts)
}
