//! Expected values of the heat-transfer and thermo-elastic examples (topics "Heat transfer" and "Thermo-elastic").
use super::*;

#[rustfmt::skip]
pub const ENTRIES: &[Expected] = &[
    // --- 1D steady conduction along a 1 x 0.5 x 0.1 m slab (A = 0.05 m^2, k = 200 W/(m K)), cold face at 300 K, hot flux 20 kW/m^2:
    // Fourier's law: T_hot = T_cold + q'' L / k = 300 + 20000 * 1 / 200 = 400 K, T_mean = 350 K, Q = q'' A = 1000 W.
    ex("thermal", 0, "Slab", "hot temperature mean", Stat::Final, 400.0, Tol::Rel(1e-4), "1D Fourier conduction T_hot = T_cold + q'' L / k"),
    ex("thermal", 0, "Slab", "part temperature mean", Stat::Final, 350.0, Tol::Rel(1e-4), "linear profile mean (300 + 400) / 2 = 350 K"),
    ex("thermal", 0, "Heater", "heat flow into part", Stat::Final, 1000.0, Tol::Rel(1e-4), "Q = q'' A = 20000 * 0.05 = 1000 W"),
    // --- multi-path heatsink network (120 W chip, T_amb = 298.15 K, R_tim = 0.20, R_conv = 1/(40*0.12) = 0.208333, R_pcb = 5.5 K/W):
    // R_pri = 0.408333 K/W, R_eq = 0.380113 K/W -> T_chip = 343.7635 K, Q_pri = 111.7066 W, Q_pcb = 8.2934 W, T_hs = 321.4222 K.
    ex("opt_thermal_adjoint_heatsink", 0, "Chip", "peak temperature", Stat::Metric, 343.7635, Tol::Rel(1e-4), "parallel thermal divider T_amb + Q R_eq"),
    ex("opt_thermal_adjoint_heatsink", 0, "Heatsink", "peak temperature", Stat::Metric, 321.4222, Tol::Rel(1e-4), "T_amb + Q_pri / (h_conv a_hs)"),
    ex(
        "opt_thermal_adjoint_heatsink",
        0,
        "Network",
        "sum of parallel heat paths",
        Stat::SumChannels(&[("TIM", "heat flow"), ("PcbPath", "heat flow")], &Stat::Metric),
        120.0,
        Tol::Rel(1e-6),
        "first law: Q_pri + Q_pcb = Q_chip = 120 W",
    ),
    // --- PINO parametric heat conduction and inverse heat transfer demos (baseline forward-run checks):
    ex("pino_heat_conduction_operator", 0, "HeatedPlate", "T max", Stat::Metric, 425.0, Tol::Rel(1e-4), "1D parabola 300 + q_vol L^2 / (8 k_0)"),
    ex("pino_heat_conduction_operator", 0, "HeatedPlate", "heat inflow left", Stat::Metric, -2000.0, Tol::Rel(1e-4), "energy balance -0.5 q_vol L_x L_y"),
    ex("inverse_heat_wall_flux", 0, "HeatedWall", "T probe", Stat::Metric, 330.0, Tol::Rel(1e-4), "initial guess q_wall = 1500: 300 + 15 + 15"),
    ex("inverse_heat_wall_flux", 0, "HeatedWall", "T min", Stat::Metric, 315.0, Tol::Rel(1e-4), "initial guess convective face 300 + q_wall / h_conv"),
    ex("inverse_thermal_initial_cond", 0, "ThermalBar", "T probe", Stat::Final, 324.4199, Tol::Rel(2e-3), "initial guess 300 + 40 * exp(-0.1 pi^2 * 0.5)"),
    // --- surface-to-surface radiation between two large parallel gray plates (100 x 100 m, gap 0.1 m, eps1 = 0.8 at 400 K, eps2 = 0.5 at 300 K):
    // infinite parallel plates: Q_12 = sigma A (T1^4 - T2^4) / (1/eps1 + 1/eps2 - 1) = 4.4103 MW (finite gap edge loss lowers by 0.24 %).
    ex("th_s2s_parallel_plates", 0, "Plates [bottom-top]", "heat flow", Stat::Metric, 4.4103e6, Tol::Rel(5e-3), "Stefan-Boltzmann gray parallel plates sigma A (T1^4 - T2^4) / (1/e1 + 1/e2 - 1)"),
    // --- 1 m gray cube enclosure (eps = 0.8), x0 = 600 K, x1 = 300 K, four adiabatic reradiating side walls:
    // by symmetry, reradiating wall temperature T_r = ((600^4 + 300^4) / 2)^(1/4) = 512.2430 K;
    // total heat leaving x0 = sigma (600^4 - 300^4) / (2*(1-eps)/eps + 1/(0.2 + 0.4)) = 3179.77 W.
    ex("th_s2s_cube_reradiating", 0, "Cube [y0]", "peak temperature", Stat::Metric, 512.2430, Tol::Rel(1e-4), "symmetric reradiating wall temperature ((T1^4 + T2^4) / 2)^(1/4)"),
    ex(
        "th_s2s_cube_reradiating",
        0,
        "Cube",
        "total radiative heat leaving hot face x0",
        Stat::SumChannels(
            &[
                ("Cube [x0-x1]", "heat flow"),
                ("Cube [x0-y0]", "heat flow"),
                ("Cube [x0-y1]", "heat flow"),
                ("Cube [x0-z0]", "heat flow"),
                ("Cube [x0-z1]", "heat flow"),
            ],
            &Stat::Metric,
        ),
        3179.77,
        Tol::Rel(1e-3),
        "gray-cube radiosity network total heat transfer with reradiating walls",
    ),
    // --- horizontal 1 m^2 solar-heated plate (alpha_s = 0.9, eps = 0.85, q_inc = 800 cos(30 deg) = 692.82 W/m^2, T_env = 293.15 K):
    // radiative equilibrium T_eq = (T_env^4 + alpha_s q_inc / (eps sigma))^(1/4) = 377.561 K.
    ex("th_s2s_solar_plate", 0, "Plate [s1]", "temperature", Stat::Final, 377.561, Tol::Rel(1e-3), "radiative equilibrium (T_env^4 + alpha q_s / (eps sigma))^(1/4)"),
    // --- 2D steady Laplace conduction in a 0.4 x 0.2 m plate (SIPG DG): bottom/sides 300 K, top 300 + 50 sin(pi x / 0.4) K:
    // exact separation of variables at centre (0.2, 0.1): T = 300 + 50 / (2 cosh(pi / 4)) = 318.8738 K; boundary inflows sum to 0.
    ex("pde_sipg_plate_laplace", 0, "Plate", "T probe", Stat::Metric, 318.8738, Tol::Rel(1e-4), "exact Fourier solution 300 + 25 / cosh(pi / 4) at plate centre"),
    ex("pde_sipg_plate_laplace", 0, "Plate", "balance error (relative)", Stat::Metric, 0.0, Tol::Abs(1e-9), "steady-state global heat conservation"),
    ex(
        "pde_sipg_plate_laplace",
        0,
        "Plate",
        "net boundary heat inflow",
        Stat::SumChannels(
            &[
                ("Plate", "heat inflow left"),
                ("Plate", "heat inflow right"),
                ("Plate", "heat inflow bottom"),
                ("Plate", "heat inflow top"),
            ],
            &Stat::Metric,
        ),
        0.0,
        Tol::Abs(1e-6),
        "steady conduction energy balance: sum of all 4 boundary inflows = 0",
    ),
    // --- 2D anisotropic conduction (0.4 x 0.1 m, k_x = 7, k_y = 0.7 W/(m K), top 300 + 50 sin(pi x / 0.4) K):
    // exact solution at centre (0.2, 0.05): T = 300 + 25 / cosh(sqrt(10) pi / 8) = 313.3304 K.
    ex("pde_weak_form_anisotropic", 0, "Laminate", "u probe", Stat::Metric, 313.3304, Tol::Rel(1e-4), "exact anisotropic Laplace solution 300 + 25 / cosh(sqrt(10) pi / 8)"),
    ex("pde_weak_form_anisotropic", 0, "Laminate", "balance error (relative)", Stat::Metric, 0.0, Tol::Abs(1e-9), "steady-state global flux balance"),
    // --- thermo-elastic bars (0.4 x 0.02 x 0.02 m, Al, E = 70 GPa, nu = 0, alpha = 23e-6 /K, C_bar = C_node = 388.8 J/K) coupled to a lumped node:
    // case 0 (T_node0 = 400 K, T_bar0 = 300 K) -> equilibrium T = 350 K, free end expansion alpha L dT = +0.460 mm, clamped axial reaction E A alpha dT = 32.2 kN;
    // case 1 (T_node0 = 200 K) -> equilibrium T = 250 K, contraction -0.460 mm (exact ratio -1.0 vs case 0).
    ex("th_fe_thermoelastic_bars_network_heated", 0, "FreeBar", "x1 temperature mean", Stat::Final, 350.0, Tol::Rel(1e-3), "equal-capacity thermal equilibrium (300 + 400) / 2 = 350 K"),
    ex("th_fe_thermoelastic_bars_network_heated", 0, "FreeBar", "x1 mean displacement x", Stat::Final, 4.6e-4, Tol::Rel(2e-3), "free thermal expansion u = alpha L dT = 23e-6 * 0.4 * 50"),
    ex("th_fe_thermoelastic_bars_network_heated", 0, "ClampA", "reaction Fx", Stat::Final, 32200.0, Tol::Rel(2e-3), "clamped thermal force F = E A alpha dT = 70e9 * 4e-4 * 23e-6 * 50"),
    ex(
        "th_fe_thermoelastic_bars_network_heated",
        0,
        "ClampedBar",
        "sum of axial clamp reactions",
        Stat::SumChannels(&[("ClampA", "reaction Fx"), ("ClampB", "reaction Fx")], &Stat::Final),
        0.0,
        Tol::Abs(1e-2),
        "horizontal force equilibrium: ClampA + ClampB = 0",
    ),
    ex(
        "th_fe_thermoelastic_bars_network_heated",
        1,
        "FreeBar",
        "x1 mean displacement x",
        Stat::CaseRatio(0, &Stat::Final),
        -1.0,
        Tol::Rel(2e-3),
        "cooling by -50 K contracts by exact opposite of +50 K heating",
    ),
    // --- 1D steady conduction with uniform generation in a 0.1 m slab (k = 10 W/(m K), g = 5e4 W/m^3, left q_in = 2000 W/m^2, right h = 50 W/(m^2 K) to 300 K):
    // Incropera et al. plane wall with generation: T(L) = 300 + (2000 + 5000) / 50 = 440.000 K,
    // T(0) = 440 + (2000 * 0.1 + 5e4 * 0.01 / 2) / 10 = 485.000 K, mean = 440 + (100 + 500 / 3) / 10 = 466.667 K.
    // P2 (cases 3, 4) reproduces the quadratic profile exactly; P1 (cases 0..2) has 0.033 K O(h^2) error at x = 0; all linear solvers agree.
    ex("pde_slab_flux_robin_solvers", 0, "Slab", "u probe", Stat::Metric, 485.0, Tol::Rel(2e-4), "1D plane wall with generation T(0) = 485 K (P1 direct LU, 0.033 K O(h^2) error)"),
    ex("pde_slab_flux_robin_solvers", 1, "Slab", "u probe", Stat::CaseDiff(0, &Stat::Metric), 0.0, Tol::Abs(1e-6), "CG + RS-AMG agrees with direct LU on P1 mesh"),
    ex("pde_slab_flux_robin_solvers", 2, "Slab", "u probe", Stat::CaseDiff(0, &Stat::Metric), 0.0, Tol::Abs(1e-6), "CG + SA-AMG agrees with direct LU on P1 mesh"),
    ex("pde_slab_flux_robin_solvers", 3, "Slab", "u probe", Stat::Metric, 485.0, Tol::Rel(1e-6), "P2 quadratic element reproduces exact T(0) = 485.000 K (direct LU)"),
    ex("pde_slab_flux_robin_solvers", 3, "Slab", "u min", Stat::Metric, 440.0, Tol::Rel(1e-6), "P2 quadratic element reproduces exact convective face T(L) = 440.000 K"),
    ex_curve("pde_slab_flux_robin_solvers", 3, "Slab", "u along y = 0.01 m", Stat::Mean(0.0, 0.1), 466.666667, Tol::Rel(1e-5), "exact spatial mean temperature 466.667 K of quadratic profile (P2)"),
    ex("pde_slab_flux_robin_solvers", 3, "Slab", "balance error (relative)", Stat::Metric, 0.0, Tol::Abs(1e-10), "steady-state global energy conservation (P2 direct LU)"),
    ex("pde_slab_flux_robin_solvers", 4, "Slab", "u probe", Stat::Metric, 485.0, Tol::Rel(1e-6), "P2 quadratic element reproduces exact T(0) = 485.000 K (CG + Jacobi)"),
    ex("pde_slab_flux_robin_solvers", 4, "Slab", "balance error (relative)", Stat::Metric, 0.0, Tol::Abs(1e-9), "steady-state global energy conservation (P2 CG + Jacobi)"),
    // --- 100 x 10 x 10 mm FE rod (k = 2 W/(m K), q = 3e5 W/m^3 -> 3 W) with T(0) = 300 K and radiating end (eps = 0.8, T_env = 300 K):
    // 1D steady radiation balance q L / 2 - k (T_L - T_c) / L = eps sigma (T_L^4 - T_env^4) gives T(L) = 653.840 K,
    // T_max = 706.154 K at x = 73.59 mm, Q_rad = -0.79232 W, Q_cold = -2.20768 W (total outflow -3.000 W).
    // Linear-element boundary flux omits half the first element's source q A dx / 2 = 0.075 W (-2.5 % on total outflow), so 3 % on the sum.
    ex("th_fe_volumetric_heating_radiating_rod", 0, "Rod", "end temperature mean", Stat::Final, 653.8401, Tol::Rel(1e-3), "1D nonlinear radiation balance T(L) = 653.840 K"),
    ex("th_fe_volumetric_heating_radiating_rod", 0, "Rod", "part temperature max", Stat::Final, 706.1543, Tol::Rel(1e-3), "interior temperature maximum T_max = 706.154 K at x = 73.6 mm (5 mm mesh)"),
    ex("th_fe_volumetric_heating_radiating_rod", 0, "RadiatingEnd", "heat flow into part", Stat::Final, -0.792320, Tol::Rel(1e-3), "Stefan-Boltzmann radiation outflow -eps sigma A (T_L^4 - T_env^4)"),
    ex("th_fe_volumetric_heating_radiating_rod", 0, "JouleHeating", "heat power", Stat::Final, 3.0, Tol::Rel(1e-5), "volume integral of volumetric heat generation q V = 3e5 * 1e-5 = 3 W"),
    ex(
        "th_fe_volumetric_heating_radiating_rod",
        0,
        "Rod",
        "sum of boundary heat outflows (cold + radiating)",
        Stat::SumChannels(&[("ColdEnd", "heat flow into part"), ("RadiatingEnd", "heat flow into part")], &Stat::Final),
        -3.0,
        Tol::Rel(3e-2),
        "steady energy balance Q_cold + Q_rad = -3 W (linear-element boundary flux omits q A dx / 2 = 0.075 W)",
    ),
    // --- heat pipe (capillary limit 30 W) feeding a 1D PCM slab (m = 0.4 kg, L = 165 kJ/kg -> 66 kJ latent, C_pcm = 800 J/K) from a 200 J/K block for 5400 s:
    // first law (adiabatic system): E_block + E_pcm = P * 5400 s = 81 kJ (15 W), 135 kJ (25 W), 194.4 kJ (36 W);
    // fully molten latent energy = m L = 66 kJ (cases 1, 2); case 1 steady post-melt heat split Q_hp = 25 * 800 / (200 + 800) = 20 W;
    // case 2 (36 W) caps heat pipe at 30 W, leaving 36 - 30 = 6 W net input to the evaporator block.
    ex(
        "th_heat_pipe_pcm_slab_buffer",
        0,
        "System",
        "total stored thermal energy (block + PCM)",
        Stat::SumChannels(&[("EvaporatorBlock", "stored thermal energy"), ("PCMSlab", "stored energy")], &Stat::Final),
        15.0 * 5400.0,
        Tol::Rel(1e-4),
        "first law of thermodynamics: E_block + E_pcm = P t = 15 W * 5400 s = 81 kJ",
    ),
    ex(
        "th_heat_pipe_pcm_slab_buffer",
        1,
        "System",
        "total stored thermal energy (block + PCM)",
        Stat::SumChannels(&[("EvaporatorBlock", "stored thermal energy"), ("PCMSlab", "stored energy")], &Stat::Final),
        25.0 * 5400.0,
        Tol::Rel(1e-4),
        "first law of thermodynamics: E_block + E_pcm = 25 W * 5400 s = 135 kJ",
    ),
    ex("th_heat_pipe_pcm_slab_buffer", 1, "PCMSlab", "latent energy stored", Stat::Final, 66000.0, Tol::Rel(1e-4), "full PCM latent capacity m L = 0.4 kg * 165 kJ/kg = 66 kJ (25 W case)"),
    ex("th_heat_pipe_pcm_slab_buffer", 1, "HeatPipe", "heat flow", Stat::Final, 20.0, Tol::Rel(1e-3), "post-melt sensible capacity split P * C_pcm / (C_blk + C_pcm) = 25 * 800 / 1000 = 20 W"),
    ex(
        "th_heat_pipe_pcm_slab_buffer",
        2,
        "System",
        "total stored thermal energy (block + PCM)",
        Stat::SumChannels(&[("EvaporatorBlock", "stored thermal energy"), ("PCMSlab", "stored energy")], &Stat::Final),
        36.0 * 5400.0,
        Tol::Rel(1e-4),
        "first law of thermodynamics: E_block + E_pcm = 36 W * 5400 s = 194.4 kJ",
    ),
    ex("th_heat_pipe_pcm_slab_buffer", 2, "PCMSlab", "latent energy stored", Stat::Final, 66000.0, Tol::Rel(1e-4), "full PCM latent capacity m L = 0.4 kg * 165 kJ/kg = 66 kJ (36 W case)"),
    ex("th_heat_pipe_pcm_slab_buffer", 2, "HeatPipe", "heat flow", Stat::Max, 30.0, Tol::Rel(1e-4), "heat pipe saturates at capillary limit q_max = 30 W"),
    ex("th_heat_pipe_pcm_slab_buffer", 2, "EvaporatorBlock", "net heat input", Stat::Final, 6.0, Tol::Rel(1e-4), "block power balance above capillary limit: P_heater - q_max = 36 - 30 = 6 W"),
];
