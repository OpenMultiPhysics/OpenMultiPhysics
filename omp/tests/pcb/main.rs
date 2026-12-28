//! Fast-loop PCB layout & 2.5D/3D chiplet packaging physics engine integration tests.

#[path = "../common/mod.rs"]
mod common;

mod ecad_roundtrip;
mod l0_transmission_and_ampacity;
mod l1_field_solvers;
mod l2_si_pi_and_adjoint;
mod pcb_3d_rlc_extraction;
mod pcb_chiplet_emi_and_design_review;
