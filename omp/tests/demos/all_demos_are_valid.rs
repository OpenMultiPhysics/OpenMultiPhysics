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
    // uniaxial bar under axial load with a clamped, fully constrained end: no bending, so the Hexa 8 thickness resolution is irrelevant
    ("fea_j2_plastic_bar", "shear (parasitic bending) locking"),
    // axial wave in a bar (explicit Leapfrog, mass lumping study): the mode is extension, with no bending to lock; the 40 x 2 x 2 mesh keeps the 1600-step run short
    ("fea_explicit_bar_lumping", "shear (parasitic bending) locking"),
    // bolt pretension: the head and nut halves are compressed axially by the clamp load (no bending), and the clamped-member spring and the guide act on the FE nodes through a rigid connector frame, as in the other FE-coupled examples
    ("fea_bolt_pretension", "shear (parasitic bending) locking"),
    ("fea_bolt_pretension", "acts on FEA nodes through an automatic rigid connector frame"),
    // RBE2 / RBE3 comparison of a thin plate: the RBE2 plate is in uniaxial strain (no bending), its tip deflection equals P t / (M A) to 4 digits;
    // both plates share the mesh, and a 5-element thickness on the 100 x 100 mm face would mean 12 500 elements per plate for no gain
    ("fea_rbe2_rigid_pad", "shear (parasitic bending) locking"),
    // Ogden rubber strip: the preset's nu = 0.4995 is a vestige, the model uses the bulk modulus kappa = 20 MPa (K/G = 47) because the Hexa 8 element locks at the
    // preset's 200 MPa; the remaining locking costs about 2 % of the tip stretch (32.0 mm against 32.7 mm of the incompressible theory), which the description states
    ("fea_ogden_treloar", "volumetric locking"),
    // FE slab under a uniform hydrostatic pressure, clamped on its whole underside: compression with no bending; 20 mm tetrahedra keep the VOF coupling cheap
    ("cfd_vof_fe_hydrostatic_slab_3d", "shear (parasitic bending) locking"),
    // FW-H of a sphere wake at U = 0.2274 m/s (Mach 6.6e-4): the free-stream convection of the sound is negligible at this Mach number
    ("cfd_fwh_sphere_wake_3d", "assumes a medium at rest"),
    // droplets evaporate in a still, isothermal chamber at T0 (d^2-law with constant D_v and the droplet temperature given): the gas temperature does not enter the check
    ("cfd_spray_droplets_evaporation_erosion", "has no temperature field"),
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
            .filter(|t| !t.contains("no compute device found") && !t.contains("omp-lbm CFD helper") && !t.contains("multithreaded direct solver"))
            .filter(|t| !EXPECTED_WARNINGS.iter().any(|(id, part)| *id == d.id && t.contains(part)))
            .collect();
        if !unexpected.is_empty() {
            problems.push(format!("{}: unexpected model-check warnings {:?}", d.id, unexpected));
        }
    }
    assert!(problems.is_empty(), "fix the examples, or list intended warnings in EXPECTED_WARNINGS with the reason:\n{}", problems.join("\n"));
}
