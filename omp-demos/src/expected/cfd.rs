//! Expected values of the CFD (LBM), SPH, MPM and hydrodynamic FSI examples
//! (topics "Flow past bodies", "Fluid–structure interaction" and "Free surface and particles").
//! Examples that invoke `omp-lbm` are tagged `Need::Lbm`.
use super::*;

pub const ENTRIES: &[Expected] = &[
    // --- hydrodynamic added mass of two 10 kg bodies (added mass diag(30, 10, 10) kg), Body B rotated 90 deg about z,
    // each pulled by F_x = 10 N for 2 s:
    // case 0 ('Inertial axes'): both bodies have m_eff = 10 + 30 = 40 kg -> a = 0.25 m/s^2, v(2 s) = 0.50 m/s, x(2 s) = 0.50 m;
    // case 1 ('Body axes'): rotated Body B aligns its 10 kg transverse added mass with x -> m_eff = 20 kg -> v(2 s) = 1.00 m/s (2x case 0).
    ex(
        "hydro_added_mass_inertial_and_body_axes_rotated_body_cases",
        0,
        "Body A",
        "velocity x",
        Stat::Final,
        0.5,
        Tol::Rel(2e-3),
        "F t / (m + m_ax) = 10 * 2 / (10 + 30) = 0.5 m/s",
    ),
    ex(
        "hydro_added_mass_inertial_and_body_axes_rotated_body_cases",
        0,
        "Body B",
        "velocity x",
        Stat::Final,
        0.5,
        Tol::Rel(2e-3),
        "inertial axes: rotation does not change added-mass diagonal",
    ),
    ex(
        "hydro_added_mass_inertial_and_body_axes_rotated_body_cases",
        1,
        "Body B",
        "velocity x",
        Stat::Final,
        1.0,
        Tol::Rel(2e-3),
        "body axes: 90 deg rotation maps transverse m_ay = 10 kg onto x -> v = 20 / 20 = 1.0 m/s",
    ),
    ex(
        "hydro_added_mass_inertial_and_body_axes_rotated_body_cases",
        1,
        "Body B",
        "velocity x",
        Stat::CaseRatio(0, &Stat::Final),
        2.0,
        Tol::Rel(2e-3),
        "body-frame vs inertial-frame effective mass ratio 40 / 20 = 2.0",
    ),
    // --- 2D DFSPH hydrostatic water column (H = 0.100 m, rho = 998.2 kg/m^3, g = 9.81 m/s^2):
    // p(y) = rho g (H - y) at y = 0.01, 0.03, 0.05, 0.07 m -> 881.3, 685.5, 489.6, 293.8 Pa (SPH kernel smoothing near boundaries ~4-5 %).
    ex(
        "sph_hydrostatic_tank",
        0,
        "Probe 1",
        "pressure",
        Stat::Mean(0.4, 0.6),
        998.2 * 9.81 * 0.09,
        Tol::Rel(6e-2),
        "hydrostatic pressure rho g (H - y) at y = 0.01 m",
    ),
    ex(
        "sph_hydrostatic_tank",
        0,
        "Probe 2",
        "pressure",
        Stat::Mean(0.4, 0.6),
        998.2 * 9.81 * 0.07,
        Tol::Rel(6e-2),
        "hydrostatic pressure rho g (H - y) at y = 0.03 m",
    ),
    ex(
        "sph_hydrostatic_tank",
        0,
        "Probe 3",
        "pressure",
        Stat::Mean(0.4, 0.6),
        998.2 * 9.81 * 0.05,
        Tol::Rel(6e-2),
        "hydrostatic pressure rho g (H - y) at y = 0.05 m",
    ),
    // --- 2D SPH inlet jet (u = 1.0 m/s, width 0.04 m, depth 0.02 m, rho = 998.2 kg/m^3, t_end = 0.3 s):
    // jet probe tracks 1.0 m/s; continuum injected mass m_dot * t_end = 0.239568 kg (within +/-1 discrete 8 g layer).
    ex(
        "sph_inlet_mass_flow",
        0,
        "Jet probe",
        "speed",
        Stat::Final,
        1.0,
        Tol::Rel(2e-2),
        "inlet jet velocity u = 1.0 m/s",
    ),
    ex(
        "sph_inlet_mass_flow",
        0,
        "Open box",
        "final liquid mass",
        Stat::Metric,
        998.2 * 1.0 * 0.04 * 0.02 * 0.30,
        Tol::Rel(4e-2),
        "injected liquid mass conservation m_dot * t_end across SPH nozzle (+/- 1 discrete layer)",
    ),
    // --- SPH liquid-metal sump calorimetry (C_block = 70 J/K at 333.15 K, sump M c_p = 67.6 J/K at 293.15 K, adiabatic walls):
    // exact calorimetric equilibrium T_eq = (70 * 333.15 + 67.6 * 293.15) / (70 + 67.6) = 313.499 K.
    ex(
        "sph_sump_heat_balance",
        0,
        "Block heat capacity",
        "temperature",
        Stat::Final,
        (70.0 * 333.15 + 67.6 * 293.15) / (70.0 + 67.6),
        Tol::Rel(2e-3),
        "adiabatic mixing equilibrium (C_b T_b0 + C_f T_f0) / (C_b + C_f)",
    ),
    // --- MPM 1D elastic column oedometer (H = 0.20 m, rho = 1000 kg/m^3, E = 200 kPa, nu = 0.3):
    // constrained modulus M = E (1 - nu) / ((1 + nu)(1 - 2 nu)) = 269.23 kPa;
    // released unstretched under gravity, CoM oscillates to 2 * rho g H^2 / (3 M) below H/2 = 0.100 m -> min com_z = 0.099028 m.
    ex(
        "mpm_elastic_column_oedometer",
        0,
        "Sand",
        "com_z",
        Stat::Min,
        0.1 - 2.0 * 1000.0 * 9.81 * 0.04 / (3.0 * 200e3 * 0.7 / (1.3 * 0.4)),
        Tol::Rel(2e-3),
        "1D elastic oedometer peak dynamic compression H/2 - 2 rho g H^2 / (3 M)",
    ),
    // --- 3D LBM Young-Laplace droplet (R = 5.0 mm, sigma = 0.0728 N/m, zero gravity):
    // Young-Laplace pressure jump Delta p = 2 sigma / R = 29.12 Pa (36^3 mesh gives 29.65 Pa, +1.8 %);
    // sphere volume 4/3 pi R^3 = 5.2360e-7 m^3 (voxelized: 5.206e-7 m^3).
    ex_need(
        Need::Lbm,
        "cfd_droplet_laplace_3d",
        0,
        "Center probe",
        "pressure difference",
        Stat::Final,
        2.0 * 0.0728 / 0.005,
        Tol::Rel(3e-2),
        "Young-Laplace capillary jump Delta p = 2 sigma / R = 29.12 Pa",
    ),
    ex_need(
        Need::Lbm,
        "cfd_droplet_laplace_3d",
        0,
        "Droplet box",
        "liquid volume",
        Stat::Final,
        5.235988e-7,
        Tol::Rel(2e-2),
        "spherical droplet volume 4/3 pi R^3 conservation",
    ),
    // --- 3D LBM two-way coupled Stokes/Schiller-Naumann sphere settling (d = 2.2 mm, rho_p = 7800, rho_f = 1260, mu = 1.26 Pa s):
    // relative terminal velocity v_t = 0.01351 m/s + Peskin wake ~0.0020 m/s => lab-frame settling speed ~ 0.0155 m/s.
    ex_need(
        Need::Lbm,
        "cfd_particles_settling",
        0,
        "Settling sphere",
        "mean vy",
        Stat::Final,
        -0.0155,
        Tol::Rel(5e-2),
        "Schiller-Naumann terminal velocity + two-way Peskin wake entrainment",
    ),
    // --- 2D LBM Darcy-Forchheimer porous filter + inline axial fan (case 0 passive, case 1 fan-boosted):
    // passive filter: Delta p_filter = 0.96 U + 0.96 U^2 ~ 1.74..1.82 Pa, Delta p_fan = 0 Pa;
    // fan-boosted: inline fan adds Delta p_fan = 5.0 - 1.5 U^2 ~ 3.36 Pa and accelerates flow U > U_passive.
    ex_need(
        Need::Lbm,
        "cfd_porous_filter_2d",
        0,
        "Inlet",
        "pressure difference",
        Stat::Final,
        1.78,
        Tol::Rel(6e-2),
        "Darcy-Forchheimer filter pressure drop (mu/K + rho C_2 U) U L_f",
    ),
    ex_need(
        Need::Lbm,
        "cfd_porous_filter_2d",
        0,
        "Outlet",
        "pressure difference",
        Stat::Final,
        0.0,
        Tol::Abs(0.05),
        "passive case: inline fan off so zero pressure jump across fan zone",
    ),
    ex_need(
        Need::Lbm,
        "cfd_porous_filter_2d",
        1,
        "Outlet",
        "pressure difference",
        Stat::Final,
        3.36,
        Tol::Rel(5e-2),
        "fan-boosted case: inline fan jump Delta p_0 - k_fan U^2 ~ 3.36 Pa",
    ),
    // --- 2D LBM Carreau-Yasuda shear-thinning duct (case 0 Newtonian, case 1 Carreau-Yasuda):
    // Newtonian planar Poiseuille Delta p = 8 rho nu_0 U_cl L / H_eff^2 ~ 1.64 Pa at U_cl = 0.64 m/s;
    // shear-thinning cuts pressure drop to ~ 0.33 of Newtonian (case 1 / case 0 ratio).
    ex_need(
        Need::Lbm,
        "cfd_carreau_yasuda_duct_2d",
        0,
        "Up",
        "pressure difference",
        Stat::Final,
        1.64152,
        Tol::Rel(5e-2),
        "Newtonian planar Poiseuille pressure drop 8 rho nu U_cl L / H_eff^2",
    ),
    ex_need(
        Need::Lbm,
        "cfd_carreau_yasuda_duct_2d",
        1,
        "Up",
        "pressure difference",
        Stat::CaseRatio(0, &Stat::Final),
        0.33,
        Tol::Rel(1.5e-1),
        "Carreau-Yasuda shear-thinning strongly reduces duct pressure drop vs Newtonian",
    ),
];
