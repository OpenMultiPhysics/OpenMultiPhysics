//! Every registered example builds cleanly with a valid title, description and non-empty component
//! list, passes `omp::subassembly::validate` (which validates both flat models and flattened
//! hierarchical subassemblies) with zero errors and no unexpected warnings, and keeps the expected
//! case-table counts on the thermal-management flagship examples.

use crate::common::*;

/// Warnings an example may show on purpose (a part of the message). A new warning on an example is
/// either a model mistake to fix or an intended note to add here with its reason.
const EXPECTED_WARNINGS: &[(&str, &str)] = &[
    // ANCF elements are only accurate on regular meshes: the examples use rectangular / brick geometry on purpose
    ("shells_ancf", "ANCF shells assume rectangular elements"),
    ("shells_ancf_3833", "ANCF shells assume rectangular elements"),
    ("hexa_ancf", "ANCF hexahedra assume brick-shaped elements"),
    ("hexa_ancf_plastic", "ANCF hexahedra assume brick-shaped elements"),
    // compliant honeycomb landing-gear bushings intentionally decelerate the lander from initial touchdown velocity against stationary terrain
    ("pbr_lunar_south_pole_lander", "connects a part at rest to one that starts at"),
    // periodic closed-loop duct holds the air at T0 = 298.15 K (passive_t would trap 20 W indefinitely and prevent steady state)
    ("cfd_fan_heatsink_3d", "its fluid has no temperature field"),
    // the cow's hooves are placed 1 cm into the ground plane (z = 0) on purpose so there is no gap under them
    ("cfd_cow", "the shape reaches"),
    // demos intentionally run with linearized Euler for fast cable / spring / explicit-SMC-contact / co-simulated motor execution
    ("ancf_slope_clamp", "Euler implicit, linearized"),
    ("cable_mass", "Euler implicit, linearized"),
    ("cables_sparse_direct", "Euler implicit, linearized"),
    ("spring_chain", "Euler implicit, linearized"),
    ("fea_contacts", "Euler implicit, linearized"),
    // ball launched horizontally into a brick wall (not sliding along a surface)
    ("bricks", "Anitescu–Tasora"),
    // coarse linear solid meshes kept fast for demo runtime (fea_basic explicitly documents Tet4 shear locking; thermo_bar is uniaxial thermal expansion)
    ("block_modal", "shear (parasitic bending) locking"),
    ("fea_basic", "shear (parasitic bending) locking"),
    ("fea_contacts", "shear (parasitic bending) locking"),
    ("fea_contacts_nsc", "shear (parasitic bending) locking"),
    ("thermo_bar", "shear (parasitic bending) locking"),
    // uniaxial bar under axial load with a clamped, fully constrained end: no bending, so the Hexa 8 thickness resolution is irrelevant
    ("fea_j2_plastic_bar", "shear (parasitic bending) locking"),
    // axial wave in a bar (explicit Leapfrog, mass lumping study): the mode is extension, with no bending to lock; the 40 x 2 x 2 mesh keeps the 1600-step run short
    ("fea_explicit_bar_lumping", "shear (parasitic bending) locking"),
    // bolt pretension: the head and nut halves are compressed axially by the clamp load (no bending), and the clamped-member spring and the guide act on the FE nodes through a rigid connector frame, as in the other FE-coupled examples
    ("fea_bolt_pretension", "shear (parasitic bending) locking"),
    // AMR LiDAR intentionally scans rigid aisle walls and obstacles while the FE weld plate is observed by WeldCamera with render_fe_thermal = true
    ("mfg_virtual_welding_cell_flagship", "FE parts and particle clouds are not visible to cameras, lidars and radars"),
    // RBE2 / RBE3 comparison of a thin plate: the RBE2 plate is in uniaxial strain (no bending), its tip deflection equals P t / (M A) to 4 digits;
    // both plates share the mesh, and a 5-element thickness on the 100 x 100 mm face would mean 12 500 elements per plate for no gain
    ("fea_rbe2_rigid_pad", "shear (parasitic bending) locking"),
    // FE slab under a uniform hydrostatic pressure, clamped on its whole underside: compression with no bending; 20 mm tetrahedra keep the VOF coupling cheap
    ("cfd_vof_fe_hydrostatic_slab_3d", "shear (parasitic bending) locking"),
    // FW-H of a sphere wake at U = 0.2274 m/s (Mach 6.6e-4): the free-stream convection of the sound is negligible at this Mach number
    ("cfd_fwh_sphere_wake_3d", "assumes a medium at rest"),
    // droplets evaporate in a still, isothermal chamber at T0 (d^2-law with constant D_v and the droplet temperature given): the gas temperature does not enter the check
    ("cfd_spray_droplets_evaporation_erosion", "has no temperature field"),
    ("cfd_droplet_wet_bulb_cases", "has no temperature field"),
    // ANCF cable inclined-slope clamp cases deliberately include a linear static baseline alongside nonlinear static
    ("ancf_slope_clamp_inclined_cases", "linear Static study ignores nonlinear/geometric stiffness"),
    // ANCF shell 3443 static benchmark intentionally exercises the 4-node 3443 element on rectangular geometry
    ("shells_ancf_3443_static", "ANCF shells assume rectangular elements"),
    ("shells_ancf_3443_static", "uses full 3D continuum elasticity and full quadrature without EAS/ANS/SRI"),
    // damped forced oscillator runs explicit Euler II at tiny ω·dt = 1.3e-3 specifically to showcase automatic periodic-stop
    ("forced_oscillator_periodic", "explicit Euler is unconditionally unstable for undamped oscillation"),
    // Hooke stiff-contact rebound demo intentionally showcases DAE-safe Newmark (γ = 0.6, β = 0.32) vs HHT-α
    ("contact_hooke_stiff", "Newmark (γ = 0.6, β = 0.32)"),
    // ANCF hexahedron static and Drucker-Prager plasticity demos intentionally use single/regular brick geometry
    ("hexa_ancf_3843_static", "ANCF hexahedra assume brick-shaped elements"),
    ("fea_follower_pressure_cantilever", "ANCF hexahedra assume brick-shaped elements"),
    ("fe_drucker_prager_triaxial", "ANCF hexahedra assume brick-shaped elements"),
    ("fe_drucker_prager_uniaxial_tension_cases", "ANCF hexahedra assume brick-shaped elements"),
    ("fe_drucker_prager_cap_compaction", "ANCF hexahedra assume brick-shaped elements"),
    // FEA node-to-segment and shell-beam contact demos intentionally use linearized Euler (and coarse Tet4 / rectangular ANCF shell) for fast contact execution
    ("fea_contacts_node_segments", "shear (parasitic bending) locking"),
    ("fea_contacts_node_segments", "Euler implicit, linearized"),
    ("fe_contact_shell_beam_surface_node_cases", "ANCF shells assume rectangular elements"),
    ("fe_contact_shell_beam_surface_node_cases", "Euler implicit, linearized"),
    // sedan coastdown brake-template case study compares Shafts brakes against Simple brakes on purpose
    ("sedan_coastdown_brake_templates_cases", "Shafts brakes: with the direct solvers and ADMM"),
    // 3D edge-element ring-coil case study compares pure Regularized gauge against Tree-cotree gauge
    ("mag_ring_coil_edge_3d_cases", "pure 'Regularized' edge gauge without tree-cotree elimination"),
    // closed-reactor composition/motoring/chemistry demos intentionally run closed cylinders (zero valve lift) and isolated vessels (including a frozen-chemistry reference case)
    ("gas_composition_forms_closed_elements", "an unconnected valve interface opens to the ambient"),
    (
        "gas_cylinder_motored_adiabatic_closed_cycle_heat_transfer_cases",
        "an unconnected valve interface opens to the ambient",
    ),
    ("gas_chemistry_models_closed_reactors", "no gas interface is connected and the chemistry is frozen"),
    // chiplet Si-on-ABF bilayer: coarse Hexa 8 layers on purpose, locking deficit (-7 %) quantified by a mesh study
    ("pcb_chiplet_2p5d_tsv_thermal_warpage", "parasitic bending"),
    ("gas_chemistry_models_closed_reactors", "both ends are closed and nothing is connected"),
    // two-fluid heated-wall case study includes an unheated reference case (Heated side walls = None) in case 0
    ("twofluid_heated_wall_side_fixed_bubble_cases", "boiling without heated walls"),
    // switching-converter demos whose output interval intentionally tracks mechanical / grid-frequency / NVH envelope timescales
    // while the circuit solver substeps internally at >= 30 steps per PWM period (efficiency/losses use micro-step integrated energy channels)
    ("grid_sic_sst_bess_hum_fault", "is sampled only"),
    ("sic_edrive_800v_nvh_life", "is sampled only"),
    // floating wind turbine: the platform and mooring response is recorded at 25 Hz; of the 50 Hz grid sources only the exported power matters
    ("fowt_15mw_bem_tdpf_moorings", "is sampled only"),
    // Modal demos keep the excitation of the Frequency / Transient variant on the map; their descriptions say it is inactive in Modal
    ("torsional_modal", "is ignored by the Modal study"),
    ("tie_rbe2_tip_mass_modal", "is ignored by the Modal study"),
    // the one-way reference lane is meant to stay at rest (no drag reaction on the fluid)
    ("cfd_particles_two_way", "nothing drives the flow"),
    // the transient run carries the rotor on its journal bearings, which act on beam nodes through rigid connector frames
    ("turbine_rotor_rotordynamics", "acts on FEA nodes through an automatic rigid connector frame"),
    // uniaxial thermo-elastic bars (nu = 0, pure axial expansion / compression, zero bending): 2 x 2 Hexa 8 cross-section has no bending to lock
    ("th_fe_thermoelastic_bars_network_heated", "shear (parasitic bending) locking"),
    // laminated composite shell strip reports section-equivalent stress in 3D view; ply-by-ply failure is evaluated via post_structural clt_laminate
    ("fea_laminate_strip", "homogeneous section-equivalent stress"),
    // hypersonic Mach 5.5 cylinder intentionally demonstrates calorically perfect ideal-gas comp=1 with an adiabatic rigid cylinder
    ("cfd_hypersonic_cylinder_2d", "calorically perfect ideal gas"),
    ("cfd_hypersonic_cylinder_2d", "adiabatic immersed bodies"),
    // companion standalone analyses coexisting with other active physics (merged into the case result)
    ("dac_thermal_swing_sorbent_bed", "will run as a companion standalone analysis"),
    ("dac_thermal_swing_sorbent_bed", "one-way parameter-donor wire(s)"),
    ("mfg_butt_weld_goldak_thermal", "one-way parameter-donor wire(s)"),
    ("mfg_fibre_laser_cutting_distortion", "one-way parameter-donor wire(s)"),
    ("mfg_tjoint_weld_distortion", "one-way parameter-donor wire(s)"),
    ("mfg_waam_robot_cell_deposition", "one-way parameter-donor wire(s)"),
    ("moving_coil_induction_hardening", "one-way parameter-donor wire(s)"),
    ("pde_coax_electrostatics", "will run as a companion standalone analysis"),
    ("pneumatic_soft_gripper_bending", "will run as a companion standalone analysis"),
    ("pneumatic_soft_gripper_bending", "one-way parameter-donor wire(s)"),
    ("rf_wr90_waveguide_pml_sparams", "will run as a companion standalone analysis"),
    ("rf_wr90_waveguide_pml_sparams", "one-way parameter-donor wire(s)"),
    ("smr_passive_decay_heat_loop", "will run as a companion standalone analysis"),
    ("smr_passive_decay_heat_loop", "one-way parameter-donor wire(s)"),
    ("topopt_coldplate_cht", "one-way parameter-donor wire(s)"),
    ("topopt_coldplate_cht_3d", "one-way parameter-donor wire(s)"),
    ("topopt_compliant_gripper", "one-way parameter-donor wire(s)"),
    ("topopt_ipm_motor_wltc", "one-way parameter-donor wire(s)"),
    // fully developed PbLi duct flow: the unresolved 2D cross-section profile is switched off, the 1D MHD relations give the results
    ("fusion_pbli_mhd_blanket_cht", "solver is disabled ('solve_2d_profile' is off)"),
];

/// Thermal-management flagship examples with fixed case-table counts (`cases.len().max(1)`).
const FLAGSHIP_CASE_COUNTS: &[(&str, usize)] = &[
    ("ev_battery_pack_runaway_propagation", 2),
    ("ev_battery_pole_impact_crush", 2),
    ("ev_multiloop_thermal_wltp", 1),
    ("r290_monobloc_heat_pump_scop", 4),
    ("industrial_steam_hp_pcm_tes", 1),
    ("ai_datacenter_liquid_cooling_pod", 3),
];

#[test]
fn all_demos_are_valid() {
    let all = demos();
    let skip_sensor_err = omp::chrono::sensor_available() == 0;
    let mut problems: Vec<String> = vec![];
    let mut fired_expected = vec![false; EXPECTED_WARNINGS.len()];
    for d in &all {
        let p = (d.build)();
        if p.name.is_empty() || p.name.ends_with('.') {
            problems.push(format!("{}: invalid demo title '{}'", d.id, p.name));
        }
        if p.components.is_empty() {
            problems.push(format!("{}: empty component list", d.id));
        }
        if p.description.trim().len() < 30 {
            problems.push(format!(
                "{}: model description too short ({} chars, need >= 30)",
                d.id,
                p.description.trim().len()
            ));
        }
        if let Some(&(_, expected_cases)) = FLAGSHIP_CASE_COUNTS.iter().find(|(id, _)| *id == d.id) {
            let n_cases = p.cases.cases.len().max(1);
            if n_cases != expected_cases {
                problems.push(format!("{}: expected {expected_cases} case(s), got {n_cases}", d.id));
            }
        }
        let issues = omp::subassembly::validate(&p);
        let errs: Vec<String> = issues
            .iter()
            .filter(|i| i.error)
            .map(|i| i.text(&p))
            .filter(|m| !(skip_sensor_err && m.contains("Chrono::Sensor")))
            .collect();
        if !errs.is_empty() {
            problems.push(format!("{}: errors {:?}", d.id, errs));
        }
        let warnings: Vec<String> = issues.iter().filter(|i| !i.error).map(|i| i.text(&p)).collect();
        for (idx, &(exp_id, exp_part)) in EXPECTED_WARNINGS.iter().enumerate() {
            if exp_id == d.id && warnings.iter().any(|t| t.contains(exp_part)) {
                fired_expected[idx] = true;
            }
        }
        let unexpected: Vec<String> = warnings
            .into_iter()
            .filter(|t| {
                !t.contains("no compute device found")
                    && !t.contains("omp-lbm CFD helper")
                    && !t.contains("multithreaded direct solver")
                    && !(t.contains("disconnected physics groups") && crate::demo_coupling_guard::is_allowlisted(d.id))
            })
            .filter(|t| !EXPECTED_WARNINGS.iter().any(|(id, part)| *id == d.id && t.contains(part)))
            .collect();
        if !unexpected.is_empty() {
            problems.push(format!("{}: unexpected model-check warnings {:?}", d.id, unexpected));
        }
    }
    for (idx, &(exp_id, exp_part)) in EXPECTED_WARNINGS.iter().enumerate() {
        if !fired_expected[idx] {
            problems.push(format!("{exp_id}: stale EXPECTED_WARNINGS entry (no longer fires): '{exp_part}'"));
        }
    }
    for &(id, _) in FLAGSHIP_CASE_COUNTS {
        if !all.iter().any(|d| d.id == id) {
            problems.push(format!("{id}: flagship demo listed in FLAGSHIP_CASE_COUNTS is not registered"));
        }
    }
    assert!(
        problems.is_empty(),
        "fix the examples, or list intended warnings in EXPECTED_WARNINGS with the reason:\n{}",
        problems.join("\n")
    );
}
