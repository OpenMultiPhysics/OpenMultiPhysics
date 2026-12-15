//! System-level multiphysics application solvers, analysis utilities and screening tools:
//!
//! * [`battery_safety`]: multi-stage Hatchard/Kim/Feng Li-ion thermal runaway kinetics,
//!   burst-disc cell venting, enclosure overpressure/shell stress margin, mechanical
//!   crush-to-internal-short trigger, module propagation and UL 9540A evidence-pack helpers.
//! * [`datacenter`]: AI data-center liquid cooling pod helpers — GPU training workload trace
//!   generation and CSV parsing, ASHRAE W-class facility-water boundaries, multi-rack CDU
//!   redundant N+1 pump failover transients, manifold hydraulic balance, dry cooler and
//!   waste-heat-reuse branch KPIs (PUE, ERE, exergy, junction margin).

pub mod battery_safety;
pub mod datacenter;
