//! Verification tests for pure-Rust 3D Panel BEM -> HydroChrono BEMIO `.h5` export
//! and live Chrono thermo-elastic `fe_solid` -> STOP optical ray-tracing bridges.

#[path = "../common/mod.rs"]
mod common;

mod bem_h5_and_rirf;
mod stop_fe_bridge;
