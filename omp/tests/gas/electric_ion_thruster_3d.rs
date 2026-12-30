//! Five-domain multiphysics validation for `electric_ion_thruster_3d`
//! (30 cm ring-cusp gridded electrostatic xenon ion rocket thruster: PPU HV circuit,
//! 3D Tetra 4_P ion-optics electrostatics with Child-Langmuir space charge, 2D axisymmetric
//! thermally-derated 3-ring-cusp SmCo magnets, 3 K deep-space radiative thermal network,
//! and 3D gimballed spacecraft thrust & TVC attitude control).

use crate::common::*;

#[test]
fn electric_ion_thruster_3d_multiphysics_throttle_cases() {
    let p = demo_id("electric_ion_thruster_3d");
    let issues = omp::validate::validate(&p);
    let msgs: Vec<String> = issues.iter().map(|i| i.text(&p)).collect();
    assert!(msgs.is_empty(), "expected zero model-check issues, got: {msgs:?}");

    // Case 0: TH0 Low-Power Cruise (0.52 kW, V_b = 650 V, V_a = -150 V, I_b = 0.51 A)
    let r0 = run(&p, 0);
    let vb0 = *channel(&r0, "ScreenVoltmeter", "voltage").last().unwrap();
    let va0 = *channel(&r0, "AccelVoltmeter", "voltage").last().unwrap();
    let ib0 = *channel(&r0, "BeamAmmeter", "current").last().unwrap();
    let ve0 = *channel(&r0, "ExhaustVelocity", "out").last().unwrap();
    let t0 = *channel(&r0, "ThrustLaw", "out").last().unwrap();
    let vx0 = *channel(&r0, "SpacecraftBus", "velocity x").last().unwrap();
    let emean0 = *channel(&r0, "IonOpticsGap", "electric field |E| mean").last().unwrap();
    let emax0 = *channel(&r0, "IonOpticsGap", "electric field |E| max").last().unwrap();
    let c0 = *channel(&r0, "ScreenGrid", "self capacitance").last().unwrap();

    measure("ion_th0_ve_m_s", ve0, 30_900.0);
    measure("ion_th0_thrust_n", t0, 0.02059);
    measure("ion_th0_dv_m_s", vx0, 0.000446);
    assert!((vb0 - 649.7).abs() < 2.0, "TH0 screen voltage {vb0:.2} V");
    assert!((va0 - (-150.0)).abs() < 1.0, "TH0 accel voltage {va0:.2} V");
    assert!((ib0 - 0.51).abs() < 1e-3, "TH0 beam current {ib0:.4} A");
    assert!((ve0 - 30_900.0).abs() < 150.0, "TH0 Xe+ exhaust speed {ve0:.1} m/s");
    assert!((t0 - 0.02059).abs() < 3e-4, "TH0 thrust {t0:.5} N");
    assert!((vx0 - 0.000446).abs() < 2e-5, "TH0 10 s spacecraft delta-v {vx0:.6} m/s");
    assert!((c0 - 8.8542e-13).abs() < 1e-15, "IonOpticsGap vacuum capacitance {c0:.5e} F");
    assert!(emax0 > emean0 + 5_000.0, "Child-Langmuir space charge must raise peak |E| ({emax0:.0} > {emean0:.0} V/m)");

    // Case 1: TH15 Full-Power Burn (2.33 kW, V_b = 1100 V, V_a = -180 V, I_b = 1.76 A)
    let r1 = run(&p, 1);
    let vb1 = *channel(&r1, "ScreenVoltmeter", "voltage").last().unwrap();
    let va1 = *channel(&r1, "AccelVoltmeter", "voltage").last().unwrap();
    let ib1 = *channel(&r1, "BeamAmmeter", "current").last().unwrap();
    let ve1 = *channel(&r1, "ExhaustVelocity", "out").last().unwrap();
    let t1 = *channel(&r1, "ThrustLaw", "out").last().unwrap();
    let vx1 = *channel(&r1, "SpacecraftBus", "velocity x").last().unwrap();
    let emean1 = *channel(&r1, "IonOpticsGap", "electric field |E| mean").last().unwrap();
    let emax1 = *channel(&r1, "IonOpticsGap", "electric field |E| max").last().unwrap();
    let b_cusp = channel(&r1, "CuspWallProbe", "|B|");
    let b_core = *channel(&r1, "CorePlasmaProbe", "|B|").last().unwrap();
    let t_ch = channel(&r1, "DischargeChamber", "temperature");
    let t_grids = *channel(&r1, "IonOpticsGrids", "temperature").last().unwrap();
    let q_rad = *channel(&r1, "ChamberRad", "heat flow").last().unwrap()
        + *channel(&r1, "GridRad", "heat flow").last().unwrap()
        + *channel(&r1, "RadiatorSpace", "heat flow").last().unwrap();

    measure("ion_th15_ve_m_s", ve1, 40_190.0);
    measure("ion_th15_thrust_n", t1, 0.09241);
    measure("ion_th15_dv_m_s", vx1, 0.00200);
    measure("ion_th15_chamber_temp_k", *t_ch.last().unwrap(), 373.0);

    assert!((vb1 - 1099.1).abs() < 3.0, "TH15 screen voltage {vb1:.2} V");
    assert!((va1 - (-180.0)).abs() < 1.0, "TH15 accel voltage {va1:.2} V");
    assert!((ib1 - 1.76).abs() < 2e-3, "TH15 beam current {ib1:.4} A");
    assert!((ve1 - 40_190.0).abs() < 200.0, "TH15 Xe+ exhaust speed {ve1:.1} m/s");
    assert!((t1 - 0.09241).abs() < 1e-3, "TH15 thrust {t1:.5} N");
    assert!((vx1 - 0.00200).abs() < 8e-5, "TH15 10 s spacecraft delta-v {vx1:.6} m/s");
    assert!(emax1 > emean1 + 15_000.0 && emax1 < 2.0e6, "TH15 optics peak |E| = {emax1:.0} V/m");

    // 2D axisymmetric 3-ring-cusp SmCo magnetic confinement + live thermal derating from DischargeChamber
    let b0 = b_cusp[0];
    let bf = *b_cusp.last().unwrap();
    let dt_ch = *t_ch.last().unwrap() - t_ch[0];
    assert!(b0 > 0.12 && bf > 0.12, "ring-cusp wall field must exceed 0.12 T (b0={b0:.4}, bf={bf:.4} T)");
    assert!(b_core < 5.0e-3, "magnetic-bucket core must remain field-free (< 5 mT, got {:.3} mT)", b_core * 1e3);
    let rel_drop = (bf - b0) / b0;
    let exp_drop = -0.0004 * dt_ch;
    assert!(
        (rel_drop - exp_drop).abs() < 2e-3,
        "SmCo thermal derating ({:.3}%) should match alpha_Br * dT ({:.3}%)",
        rel_drop * 100.0,
        exp_drop * 100.0
    );

    // Deep-space 3 K radiative heating & energy rejection
    assert!(*t_ch.last().unwrap() > 360.0 && t_grids > 365.0, "TH15 chamber/grids must warm substantially");
    assert!(q_rad > 500.0 && q_rad < 600.0, "TH15 total 3 K radiated heat ({q_rad:.1} W) approaching 580 W input");
}
