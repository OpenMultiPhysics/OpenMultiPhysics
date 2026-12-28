//! Continuum PDE toolkit tests (`omp::pde`): sparse linear algebra, Krylov solvers, preconditioners and AMG,
//! and the finite-element core (quadrature, P1/P2, Nedelec, RT0, eigen, BDF2, pde_field_2d component),
//! the unstructured finite-volume flow solver (omp::pde::fvm), and the small-strain solid toolkit
//! (omp::pde::solid: contact, fracture, RVE, draping, cure, cyclic symmetry, submodeling).

#[path = "../common/mod.rs"]
mod common;

/// Gate for the GPU solver tests: the adapter information, or `None` after a recorded skip when the machine has no
/// usable adapter (or the GPU path is switched off). `OMP_REQUIRE_DEVICE` (`1` or `gpu`) turns that skip into a
/// failure. Any other error (device creation, shader compilation, limits) on an adapter that exists fails the test.
pub(crate) fn require_pde_gpu() -> Option<omp::pde::gpu::GpuInfo> {
    use omp::pde::gpu::GpuError;
    match omp::pde::gpu::status() {
        Ok(info) => Some(info),
        Err(e @ (GpuError::NoAdapter(_) | GpuError::Disabled)) => {
            let required = common::env_flag("OMP_REQUIRE_DEVICE")
                || std::env::var("OMP_REQUIRE_DEVICE").is_ok_and(|v| v.trim().eq_ignore_ascii_case("gpu"));
            assert!(!required, "no GPU adapter for the PDE solvers ({e}), but OMP_REQUIRE_DEVICE is set");
            common::skip_note(&format!(
                "no GPU adapter for the PDE solvers ({e}); set OMP_REQUIRE_DEVICE=1 to fail instead of skip"
            ));
            None
        }
        Err(e) => panic!("the PDE GPU backend failed on an existing adapter: {e}"),
    }
}

mod field_and_electrochem_options;
mod fvm_adjoint_fd_check;
mod fvm_backward_step_geko;
mod fvm_backward_step_rsm;
mod fvm_backward_step_sst;
mod fvm_cavitation_buoyancy_and_age;
mod fvm_cavitation_dilatation;
mod fvm_cavitation_orifice_trend;
mod fvm_cavitation_rayleigh_growth;
mod fvm_cavity_ghia_re100;
mod fvm_choice_label_migration;
mod fvm_ddes_shielding;
mod fvm_de_vahl_davis_cavity;
mod fvm_do_gray_slab;
mod fvm_do_square_enclosure;
mod fvm_flat_plate_turbulent_cf;
mod fvm_geko_channel_loglaw;
mod fvm_heated_channel_nusselt;
mod fvm_mass_conservation;
mod fvm_options_and_wall_treatments;
mod fvm_plates_3d_hex_tet;
mod fvm_poiseuille_quads;
mod fvm_poiseuille_triangles;
mod fvm_radiation_conduction_slab;
mod fvm_radiation_gray_plates;
mod fvm_rbf_morph_rigid_linear;
mod fvm_rpi_wall_boiling_partition;
mod fvm_rsm_channel_loglaw;
mod fvm_sst_channel_loglaw;
mod fvm_t3a_transition;
mod fvm_transient_startup_bdf2;
mod fvm_twofluid_bartolomei_boiling;
mod fvm_twofluid_bubble_column_holdup;
mod gpu_cg_bicgstab_vs_cpu;
mod gpu_f64_native;
mod gpu_policy_fallback;
mod gpu_spmv_matches_cpu;
mod pde_amg_cycles_and_nullspace;
mod pde_ams_curlcurl_h_independent;
mod pde_convection_diffusion_gmres_bicgstab;
mod pde_dg_sipg_convergence;
mod pde_fe_bdf2_time_order;
mod pde_fe_component_coax_static;
mod pde_fe_component_heat_transient;
mod pde_fe_component_room_modes;
mod pde_fe_dual64_sensitivity;
mod pde_fe_heat_p1_mms_amg;
mod pde_fe_nedelec_cube_cavity;
mod pde_fe_nedelec_square_cavity;
mod pde_fe_p1_p2_convergence;
mod pde_fe_quadrature_exactness;
mod pde_fe_robin_bc_convergence;
mod pde_fe_rt0_mixed_poisson;
mod pde_fe_tet_p1_p2_convergence;
mod pde_fe_tri6_vs_tri3_coax;
mod pde_field2d_linear_solver_choice;
mod pde_field2d_sipg_and_weak_form;
mod pde_field2d_user_source_matches_expression;
mod pde_helmholtz_complex_shifted;
mod pde_iluk_fill_and_residual;
mod pde_joule_series_bar_piecewise_section;
mod pde_krylov_exact_vs_direct;
mod pde_poisson2d_amg_h_independent;
mod pde_poisson3d_amg_million;
mod pde_rsamg_poisson_h_independent;
mod pde_vibroacoustic_cavity_component;
mod pde_vibroacoustic_piston_tube;
mod pde_weakform_ast_dual64;
mod solid_center_crack_ki_tada;
mod solid_contact_frictional_heating;
mod solid_contact_tcc_ecc_series_resistance;
mod solid_crack_interaction_integral_williams;
mod solid_cure_kamal_sourour;
mod solid_cyclic_ring_sector_modes;
mod solid_czm_arc_length_snapback;
mod solid_czm_dcb_beam_theory;
mod solid_czm_enf_arc_length_lefm;
mod solid_drape_hemisphere_fishnet;
mod solid_hertz_cylinder_contact;
mod solid_mortar_contact_patch_test;
mod solid_mortar_coulomb_friction_slip;
mod solid_rve_fibre_composite_bounds;
mod solid_short_fibre_mori_tanaka_orientation;
mod solid_submodel_plate_hole;
mod solid_thermal_interface_wiring;
mod electro_thermal_3d_fe_joule_heating;
mod fvm_twofluid_wired_inlet_and_probe;
mod fvm_vof_hysing_rising_bubble;
mod naca0012_high_re_cgrid;
