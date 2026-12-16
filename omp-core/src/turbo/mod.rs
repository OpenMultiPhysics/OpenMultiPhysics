//! Turbomachinery, positive-displacement compressors, and aeroelastic wing/blade flutter.

pub mod flutter;
pub mod pd_compressor;

pub use flutter::{
    FlutterBranchPoint, FlutterCurve, FlutterResult, TypicalSectionParams, solve_flutter_pk, solve_flutter_vg,
    static_divergence_speed, theodorsen_c,
};
pub use pd_compressor::{
    CompressorEfficiencyPoint, CompressorKind, PdCompressorConfig, PdCompressorCycleResult, RootsLobeGeometry,
    ScrollGeometry, evaluate_efficiency_map, simulate_pd_compressor_cycle,
};
