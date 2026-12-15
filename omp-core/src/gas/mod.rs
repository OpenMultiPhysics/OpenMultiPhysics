//! Gas dynamics, combustion and engines: a network of 0D volumes (plenums, combustors, engine
//! cylinders), quasi-1D compressible pipes and ducts (intake / exhaust systems, mufflers,
//! resonators, detonation annuli) and quasi-steady flow elements (valves, orifices, nozzles,
//! turbines, compressors), with thermodynamics, kinetics, equilibrium and transport from Cantera
//! mechanisms, co-simulated with Chrono crank shafts, piston bodies and spools, and a
//! frequency-domain plane-wave acoustic analysis (transmission loss, radiated sound).

pub mod acoustic;
pub mod cantera;
pub mod chem;
pub mod defs;
pub mod engine;
pub mod equil;
pub mod link;
pub mod net;
pub mod nozzle;
pub mod nozzle_fv;
pub mod rotary;
pub mod thermo;
pub mod viz;

pub use defs::{defs, is_gas, notes};
