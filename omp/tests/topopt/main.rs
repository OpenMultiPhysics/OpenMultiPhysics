//! Implicit and multi-physics topology optimization (`omp::topopt`) integration tests.

#[path = "../common/mod.rs"]
mod common;
#[path = "../common/component_support.rs"]
mod support;

mod fluid_cht_adjoint_and_bend;
mod geometry_outputs_all_study_types;
mod implicit_lights_out_rebuild;
mod ipm_motor_wltc_cascade;
mod lame_cyclic_centrifugal_stress;
mod map_workflow_wiring;
mod mma_filters_and_langelaar_am;
mod simp_topopt_mbb;
mod topopt_component_adjoint_fd;
mod topopt_options_and_constraints;
mod topopt_simp_2d_component;
mod topopt_solid_3d_uniform_compliance_scaling;
mod topopt_uniform_bar_is_the_optimum;
mod wave_wirtinger_adjoint;
