//! Electrochemistry, exhaust aftertreatment, and carbon-capture physics cores.
//!
//! * [`aftertreatment`] — 1D monolith `CatalystBrick` plug-flow/washcoat solver for Diesel
//!   Oxidation Catalysts (DOC, Voltz Langmuir–Hinshelwood kinetics) and $\text{NH}_3$-SCR
//!   (standard/fast/$\text{NO}_2$ SCR + surface storage/slip), plus `WallFlowDpf` soot filtration,
//!   Darcy wall/cake pressure drop, and passive/active thermal regeneration.
//! * [`dac`] — Direct Air Capture (DAC) packed-bed sorbent column solver with Langmuir and Toth
//!   temperature-dependent $\text{CO}_2$ isotherms, Linear Driving Force (LDF) mass transfer,
//!   exothermic adsorption energy balance, and full TSA cycle KPIs ($\text{GJ}/\text{tCO}_2$).
//! * [`p2d`] — Doyle–Fuller–Newman 1D Pseudo-2D (P2D) and Single-Particle Model with Electrolyte
//!   (SPMe) Li-ion cell electrochemical-thermal solvers (spherical solid diffusion, Butler–Volmer,
//!   Bruggeman electrolyte transport, entropic + ohmic/overpotential heating).
//! * [`fuel_cell`] — 0D/1D PEMFC, SOFC, and PEMWE electrochemical stack/channel solvers
//!   (Nernst reversible potential, Butler–Volmer activation, Springer 1991 membrane hydration,
//!   limiting-current concentration loss, Faraday stoichiometry, thermoneutral heat & BoP efficiency).
//!
//! All quantities use SI units (m, s, K, Pa, mol, kg, A, V, W, J).

pub mod aftertreatment;
pub mod comps;
pub mod dac;
pub mod fuel_cell;
pub mod p2d;
pub use comps::{channel_notes, defs, specific_help, validate};

pub const R_GAS: f64 = 8.314_462_618_153_24;
pub const FARADAY: f64 = 96_485.332_123_310_02;

pub use aftertreatment::{
    AftertreatmentTrainResult, CatalystBrick, CatalystKind, CatalystStepResult, DocKinetics, DpfConfig, DpfStepResult,
    ExhaustGas, MonolithGeometry, ScrKinetics, WallFlowDpf,
};
pub use dac::{DacBedConfig, DacColumnSolver, DacCycleResult, DacStepResult, IsothermModel, SorbentMaterial};
pub use fuel_cell::{
    FuelCell1dResult, FuelCellChannel1d, FuelCellConfig, FuelCellPointResult, FuelCellSolver, FuelCellTech,
    springer_lambda, springer_sigma_s_m,
};
pub use p2d::{
    ElectrolyteTransportLaw, LiIonCellParams, LiIonChemistry, P2dBatterySolver, P2dResult, P2dStepOutput,
    SpmeBatterySolver,
};
