//! all demos are valid: no errors, and no warnings other than the known, intended ones.

use crate::common::*;

/// Warnings an example may show on purpose (a part of the message). A new warning on an example is
/// either a model mistake to fix or an intended note to add here with its reason.
const EXPECTED_WARNINGS: &[(&str, &str)] = &[
    // ANCF elements are only accurate on regular meshes: the examples use rectangular / brick geometry on purpose
    ("shells_ancf", "ANCF shells assume rectangular elements"),
    ("shells_ancf_3833", "ANCF shells assume rectangular elements"),
    ("hexa_ancf", "ANCF hexahedra assume brick-shaped elements"),
    ("hexa_ancf_plastic", "ANCF hexahedra assume brick-shaped elements"),
    // the JSON vehicle runs with its default direct solver; its brakes are not the point (the tracked M113 runs with the
    // Barzilai-Borwein solver at dt = 0.5 ms, so it validates without warnings)
    ("json_vehicle", "direct solvers treat clutch / brake friction limits as rigid"),
    // bearings of the scooter act on FE nodes through a rigid connector frame
    ("nami_scooter", "acts on FEA nodes through an automatic rigid connector frame"),
    // periodic closed-loop duct holds the air at T0 = 298.15 K (passive_t would trap 20 W indefinitely and prevent steady state)
    ("cfd_fan_heatsink_3d", "its fluid has no temperature field"),
    // Semenov thermal explosion benchmark isolates the hydrodynamic wake at fixed gas temperature T0 = 500 K
    ("cfd_reactive_particles_2d", "its fluid has no temperature field"),
    // the cow's hooves are placed 1 cm into the ground plane (z = 0) on purpose so there is no gap under them
    ("cfd_cow", "the shape reaches"),
    // the quadcopter air lattice has no temperature field (cooling uses the local propeller-wash convection correlation at T0)
    ("cfd_drone", "its fluid has no temperature field"),
    // demos intentionally run with linearized Euler for fast cable / spring / explicit-SMC-contact / co-simulated motor execution
    ("cable_mass", "Euler implicit, linearized"),
    ("cables_sparse_direct", "Euler implicit, linearized"),
    ("spring_chain", "Euler implicit, linearized"),
    ("fea_contacts", "Euler implicit, linearized"),
    ("mag_motor_torque_vib", "Euler implicit, linearized"),
    // ball launched horizontally into a brick wall (not sliding along a surface)
    ("bricks", "Anitescu–Tasora"),
    // coarse linear solid meshes kept fast for demo runtime (fea_basic explicitly documents Tet4 shear locking; thermo_bar is uniaxial thermal expansion)
    ("block_modal", "shear (parasitic bending) locking"),
    ("fea_basic", "shear (parasitic bending) locking"),
    ("csg_bracket", "shear (parasitic bending) locking"),
    ("fea_contacts", "shear (parasitic bending) locking"),
    ("fea_contacts_nsc", "shear (parasitic bending) locking"),
    ("thermo_bar", "shear (parasitic bending) locking"),
    // rubber compression benchmark at ν = 0.45 using multiphysics Hexa 8
    ("hyperelastic", "volumetric locking"),
    // 1 kHz eddy-current shield uses coarse Tri3 mesh (0.0025 m vs δ ≈ 2.09 mm) kept fast for demo runtime
    ("mag_transformer_eddy", "electromagnetic skin depth"),
];

#[test]
fn all_demos_are_valid() {
    let mut problems: Vec<String> = vec![];
    for d in demos() {
        let p = (d.build)();
        let issues = omp::validate::validate(&p);
        let errs: Vec<String> = issues.iter().filter(|i| i.error).map(|i| i.text(&p)).collect();
        if !errs.is_empty() {
            problems.push(format!("{}: errors {:?}", d.id, errs));
        }
        let unexpected: Vec<String> = issues
            .iter()
            .filter(|i| !i.error)
            .map(|i| i.text(&p))
            .filter(|t| !t.contains("no compute device found") && !t.contains("omp-lbm CFD helper"))
            .filter(|t| !EXPECTED_WARNINGS.iter().any(|(id, part)| *id == d.id && t.contains(part)))
            .collect();
        if !unexpected.is_empty() {
            problems.push(format!("{}: unexpected model-check warnings {:?}", d.id, unexpected));
        }
    }
    assert!(problems.is_empty(), "fix the examples, or list intended warnings in EXPECTED_WARNINGS with the reason:\n{}", problems.join("\n"));
}
