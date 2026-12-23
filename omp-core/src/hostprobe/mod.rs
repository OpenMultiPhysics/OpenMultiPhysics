//! Probes of the machine and of the system libraries that need no other part of the solver: memory and
//! processor cores ([`host`]), and versions of graphics drivers, system frameworks and external tools ([`sys`]).
//! The capabilities report is built from these; `exec`, `preflight` and `versions` use them directly.

pub mod host;
pub mod sys;
