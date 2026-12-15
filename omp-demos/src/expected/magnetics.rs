//! Expected values of the magnetic-field and magnetic-circuit examples (topic "Magnetics").
use super::*;

pub const ENTRIES: &[Expected] = &[
    // --- line current 100 A in a disc of radius R = 0.2 m, A_z = 0 on the rim: A_z(r) = (mu_0 I / 2 pi) ln(R / r) (Ampere); 2 % covers the 6 mm mesh and the finite wire radius.
    ex("mag_wire_vector_potential_probe", 0, "Az_r30mm", "Az", Stat::Final, 3.79424e-05, Tol::Rel(0.02), "A_z = (mu_0 I / 2 pi) ln(R / r), 20 uWb/m x ln(0.2 / 0.03)"),
    ex("mag_wire_vector_potential_probe", 0, "Az_r60mm", "Az", Stat::Final, 2.40795e-05, Tol::Rel(0.02), "A_z = (mu_0 I / 2 pi) ln(R / r), 20 uWb/m x ln(0.2 / 0.06)"),
    ex("mag_wire_vector_potential_probe", 0, "Az_r120mm", "Az", Stat::Final, 1.02165e-05, Tol::Rel(0.02), "A_z = (mu_0 I / 2 pi) ln(R / r), 20 uWb/m x ln(0.2 / 0.12)"),
    ex("mag_wire_vector_potential_probe", 0, "Az_r30mm", "By", Stat::Final, 6.66667e-4, Tol::Rel(0.02), "B_phi = mu_0 I / (2 pi r) at r = 30 mm"),
    ex("mag_wire_vector_potential_probe", 0, "Az_r60mm", "By", Stat::Final, 3.33333e-4, Tol::Rel(0.02), "B_phi = mu_0 I / (2 pi r) at r = 60 mm"),
    // --- Halbach ring, bore field B_r 2/(mu+1) ln(r_o/r_i) / [1 - ((mu-1)/(mu+1))^2 (r_i/r_o)^2] (Halbach 1980, 2D multipole matching); cases N42, SmCo, ferrite, Alnico. Quadratic 4 mm elements: 0.5 %.
    ex("mag_halbach_cylinder_grades", 0, "Bore", "Bx", Stat::Final, 0.86572, Tol::Rel(0.005), "uniform bore field of the Halbach ring, N42: B_r = 1.28 T, mu_rec = 1.05"),
    ex("mag_halbach_cylinder_grades", 1, "Bore", "Bx", Stat::Final, 0.73045, Tol::Rel(0.005), "uniform bore field of the Halbach ring, SmCo: B_r = 1.08 T, mu_rec = 1.05"),
    ex("mag_halbach_cylinder_grades", 2, "Bore", "Bx", Stat::Final, 0.25760, Tol::Rel(0.005), "uniform bore field of the Halbach ring, ferrite Y30: B_r = 0.39 T, mu_rec = 1.1"),
    ex("mag_halbach_cylinder_grades", 3, "Bore", "Bx", Stat::Final, 0.51893, Tol::Rel(0.005), "uniform bore field of the Halbach ring, Alnico 5: B_r = 1.25 T, mu_rec = 2.5"),
    // --- permanent magnet closed through a 2 mm gap: Norton branch Phi_c = B_r A = 0.512 mWb, R_m = l / (mu_0 mu_rec A), gap flux Phi = Phi_c R_m / (R_m + R_g) with the fringing-corrected R_g (cases: square pole, McLyman, Carter).
    ex("mag_pm_air_gap_fringing_models", 0, "Gap", "flux", Stat::Final, 4.36282e-04, Tol::Rel(0.005), "gap flux Phi_c R_m / (R_m + R_g): square pole, A_eff = (a + g)(b + g)"),
    ex("mag_pm_air_gap_fringing_models", 0, "Gap", "reluctance", Stat::Final, 3.28833e+06, Tol::Rel(0.005), "R_g with the fringing model: square pole, A_eff = (a + g)(b + g)"),
    ex("mag_pm_air_gap_fringing_models", 1, "Gap", "flux", Stat::Final, 4.40775e-04, Tol::Rel(0.005), "gap flux Phi_c R_m / (R_m + R_g): McLyman, A_eff = A (1 + g / sqrt(A) ln(2 G / g))"),
    ex("mag_pm_air_gap_fringing_models", 1, "Gap", "reluctance", Stat::Final, 3.06168e+06, Tol::Rel(0.005), "R_g with the fringing model: McLyman, A_eff = A (1 + g / sqrt(A) ln(2 G / g))"),
    ex("mag_pm_air_gap_fringing_models", 2, "Gap", "flux", Stat::Final, 4.18008e-04, Tol::Rel(0.005), "gap flux Phi_c R_m / (R_m + R_g): Carter, k_c = tau / (tau - gamma g)"),
    ex("mag_pm_air_gap_fringing_models", 2, "Gap", "reluctance", Stat::Final, 4.26039e+06, Tol::Rel(0.005), "R_g with the fringing model: Carter, k_c = tau / (tau - gamma g)"),
    // --- thick axisymmetric solenoid, 1000 A turns (Jackson sec. 5.5, current sheet integrated over the winding): B_z = 5.619 mT at the centre, 5.202 mT at z = 50 mm. Only the Kelvin far-field cases converge to the free-space value (the A = 0 box is a flux-confining shell, -10 %); Tri6: 1.5 %, Tri3: 4 % (still converging with the mesh).
    ex("mag_axi_solenoid_far_field_cases", 3, "CentreBz", "Bz", Stat::Final, 5.619e-3, Tol::Rel(0.015), "on-axis field of the thick solenoid, Tri6 + Kelvin"),
    ex("mag_axi_solenoid_far_field_cases", 3, "Axis50mm", "Bz", Stat::Final, 5.202e-3, Tol::Rel(0.015), "on-axis field at z = 50 mm, Tri6 + Kelvin"),
    ex("mag_axi_solenoid_far_field_cases", 1, "CentreBz", "Bz", Stat::Final, 5.619e-3, Tol::Rel(0.04), "on-axis field of the thick solenoid, Tri3 + Kelvin"),
    ex("mag_axi_solenoid_far_field_cases", 1, "Axis50mm", "Bz", Stat::Final, 5.202e-3, Tol::Rel(0.04), "on-axis field at z = 50 mm, Tri3 + Kelvin"),
    // --- analytic 3D coil primitives, Tet4 10 mm (the probe returns the field of the element that holds the point): coaxial solenoid sheet R = 40 mm, L = 200 mm, 400 A turns: B_z = mu_0 n I (cos a1 - cos a2) / 2
    ex("mag_biot_savart_solenoid_rect_loop_3d", 0, "SolCentre", "Bz", Stat::Final, 2.33352e-3, Tol::Rel(0.01), "mu_0 N I / sqrt(L^2 + 4 R^2) at the centre"),
    ex("mag_biot_savart_solenoid_rect_loop_3d", 0, "SolQuarter", "Bz", Stat::Final, 2.19548e-3, Tol::Rel(0.01), "sheet solenoid on the axis at z = 50 mm"),
    ex("mag_biot_savart_solenoid_rect_loop_3d", 0, "SolEnd", "Bz", Stat::Final, 1.23223e-3, Tol::Rel(0.06), "sheet solenoid at the end face: steepest gradient, so the piecewise-constant probe is within 6 % at 10 mm elements"),
    // rectangular loop of centre-line half sides 50 mm x 30 mm, 50 turns at 2 A (sum of four finite segments)
    ex("mag_biot_savart_solenoid_rect_loop_3d", 0, "RectCentre", "Bz", Stat::Final, 1.55492e-3, Tol::Rel(0.015), "mu_0 N I sqrt(a^2 + b^2) / (pi a b)"),
    ex("mag_biot_savart_solenoid_rect_loop_3d", 0, "Rect20mm", "Bz", Stat::Final, 1.08434e-3, Tol::Rel(0.025), "four finite segments at z = 20 mm"),
    ex("mag_biot_savart_solenoid_rect_loop_3d", 0, "Rect40mm", "Bz", Stat::Final, 5.46369e-4, Tol::Rel(0.03), "four finite segments at z = 40 mm"),
    // --- conducting rod in a suddenly energised solenoid, axis field B(0,t) / B(inf) = 1 - 2 sum exp(-j_n^2 t / tau_0) / (j_n J1(j_n)), tau_0 = mu_0 sigma R^2 = 1.571 ms (Smythe). Time measured from the middle of the 50 us current ramp; normalised by the field at 2 ms (the series at 2 ms - 25 us). 50 us steps and the coil ramp: 2 %.
    ex("mag_axi_conducting_rod_field_diffusion", 0, "RodAxis", "Bz", Stat::AtOverFinal(4.0e-04), 0.59864, Tol::Rel(0.02), "rod axis field B(t) / B(2 ms) from the Bessel series at t = 0.4 ms"),
    ex("mag_axi_conducting_rod_field_diffusion", 0, "RodAxis", "Bz", Stat::AtOverFinal(6.0e-04), 0.80804, Tol::Rel(0.02), "rod axis field B(t) / B(2 ms) from the Bessel series at t = 0.6 ms"),
    ex("mag_axi_conducting_rod_field_diffusion", 0, "RodAxis", "Bz", Stat::AtOverFinal(8.0e-04), 0.90865, Tol::Rel(0.02), "rod axis field B(t) / B(2 ms) from the Bessel series at t = 0.8 ms"),
    ex("mag_axi_conducting_rod_field_diffusion", 0, "RodAxis", "Bz", Stat::AtOverFinal(1.0e-03), 0.95684, Tol::Rel(0.02), "rod axis field B(t) / B(2 ms) from the Bessel series at t = 1.0 ms"),
    ex("mag_axi_conducting_rod_field_diffusion", 0, "RodAxis", "Bz", Stat::AtOverFinal(1.2e-03), 0.97991, Tol::Rel(0.02), "rod axis field B(t) / B(2 ms) from the Bessel series at t = 1.2 ms"),
    ex("mag_axi_conducting_rod_field_diffusion", 0, "RodAxis", "Bz", Stat::AtOverFinal(1.4e-03), 0.99096, Tol::Rel(0.02), "rod axis field B(t) / B(2 ms) from the Bessel series at t = 1.4 ms"),
    // --- sphere in a suddenly applied field, B(0,t) / B(inf) = 1 + 2 sum (-1)^n exp(-n^2 t / tau_1), tau_1 = mu_0 sigma a^2 / pi^2 = 4.01 ms, t from the middle of the 0.5 ms ramp; the series assumes a uniform field, the ring field is not, so the early values run high by 0.09 at 4 ms, 0.01 at 12 ms: checked from 12 ms on, 0.015.
    ex("mag_sphere_field_diffusion_edge_transient_3d", 0, "SphereCentre", "Bz", Stat::AtOverFinal(1.2e-02), 0.89327, Tol::Abs(0.015), "sphere centre field B(t) / B(40 ms) from the eigenvalue series at t = 12 ms"),
    ex("mag_sphere_field_diffusion_edge_transient_3d", 0, "SphereCentre", "Bz", Stat::AtOverFinal(1.6e-02), 0.96069, Tol::Abs(0.015), "sphere centre field B(t) / B(40 ms) from the eigenvalue series at t = 16 ms"),
    ex("mag_sphere_field_diffusion_edge_transient_3d", 0, "SphereCentre", "Bz", Stat::AtOverFinal(2.0e-02), 0.98556, Tol::Abs(0.015), "sphere centre field B(t) / B(40 ms) from the eigenvalue series at t = 20 ms"),
    ex("mag_sphere_field_diffusion_edge_transient_3d", 0, "SphereCentre", "Bz", Stat::AtOverFinal(3.0e-02), 0.99890, Tol::Abs(0.015), "sphere centre field B(t) / B(40 ms) from the eigenvalue series at t = 30 ms"),
    // --- round-wire pair, skin effect: P = I^2 R_ac / 2, R_ac / R_dc = Re[(ka/2) J0(ka) / J1(ka)], k = (1 - j) / delta, R_dc = 2 / (sigma pi a^2) = 0.1098 mohm, I = 100 A peak; the return wire adds a proximity effect of 0.2 to 1.5 % (2.5 % allowed).
    ex_spec("mag_solid_wire_skin_effect", 0, "WireDomain", "eddy loss", Stat::At(20.0), 0.55120, Tol::Rel(0.025), "isolated round wire at 20 Hz: R_ac / R_dc = 1.0044"),
    ex_spec("mag_solid_wire_skin_effect", 0, "WireDomain", "eddy loss", Stat::At(40.0), 0.55827, Tol::Rel(0.025), "isolated round wire at 40 Hz: R_ac / R_dc = 1.0172"),
    ex_spec("mag_solid_wire_skin_effect", 0, "WireDomain", "eddy loss", Stat::At(80.0), 0.58515, Tol::Rel(0.025), "isolated round wire at 80 Hz: R_ac / R_dc = 1.0662"),
    ex_spec("mag_solid_wire_skin_effect", 0, "WireDomain", "eddy loss", Stat::At(160.0), 0.67474, Tol::Rel(0.025), "isolated round wire at 160 Hz: R_ac / R_dc = 1.2295"),
    ex_spec("mag_solid_wire_skin_effect", 0, "WireDomain", "eddy loss", Stat::At(320.0), 0.88558, Tol::Rel(0.025), "isolated round wire at 320 Hz: R_ac / R_dc = 1.6136"),
    // --- core loss in a frequency sweep: flux amplitude Phi = F / (R_gap + R_core) = 300 / (1e6 + 6.6e4) = 0.2814 mWb, B_pk = Phi / (k_stack A) = 0.7406 T, V = 7.6e-5 m^3 (cases: None, Steinmetz, Bertotti)
    ex_spec("mag_core_loss_steinmetz_bertotti_ac", 1, "Core", "core loss", Stat::At(100.0), 0.66065, Tol::Rel(0.01), "Steinmetz P = k_s f^1.6 B_pk^2 V at 100 Hz"),
    ex_spec("mag_core_loss_steinmetz_bertotti_ac", 1, "Core", "core loss", Stat::At(316.227766), 4.16845, Tol::Rel(0.01), "Steinmetz P = k_s f^1.6 B_pk^2 V at 316 Hz"),
    ex_spec("mag_core_loss_steinmetz_bertotti_ac", 1, "Core", "core loss", Stat::At(1000.0), 26.30114, Tol::Rel(0.01), "Steinmetz P = k_s f^1.6 B_pk^2 V at 1000 Hz"),
    ex_spec("mag_core_loss_steinmetz_bertotti_ac", 1, "Core", "core loss", Stat::At(3162.27766), 165.94895, Tol::Rel(0.01), "Steinmetz P = k_s f^1.6 B_pk^2 V at 3162 Hz"),
    ex_spec("mag_core_loss_steinmetz_bertotti_ac", 1, "Core", "core loss", Stat::At(10000.0), 1047.06706, Tol::Rel(0.01), "Steinmetz P = k_s f^1.6 B_pk^2 V at 10000 Hz"),
    ex_spec("mag_core_loss_steinmetz_bertotti_ac", 2, "Core", "core loss", Stat::At(100.0), 0.60185, Tol::Rel(0.01), "Bertotti P = V (k_h f B^1.6 + k_c (f B)^2 + k_e (f B)^1.5) at 100 Hz"),
    ex_spec("mag_core_loss_steinmetz_bertotti_ac", 2, "Core", "core loss", Stat::At(316.227766), 2.59250, Tol::Rel(0.01), "Bertotti P = V (k_h f B^1.6 + k_c (f B)^2 + k_e (f B)^1.5) at 316 Hz"),
    ex_spec("mag_core_loss_steinmetz_bertotti_ac", 2, "Core", "core loss", Stat::At(1000.0), 14.56912, Tol::Rel(0.01), "Bertotti P = V (k_h f B^1.6 + k_c (f B)^2 + k_e (f B)^1.5) at 1000 Hz"),
    ex_spec("mag_core_loss_steinmetz_bertotti_ac", 2, "Core", "core loss", Stat::At(3162.27766), 106.84680, Tol::Rel(0.01), "Bertotti P = V (k_h f B^1.6 + k_c (f B)^2 + k_e (f B)^1.5) at 3162 Hz"),
    ex_spec("mag_core_loss_steinmetz_bertotti_ac", 2, "Core", "core loss", Stat::At(10000.0), 929.13241, Tol::Rel(0.01), "Bertotti P = V (k_h f B^1.6 + k_c (f B)^2 + k_e (f B)^1.5) at 10000 Hz"),
    ex_spec("mag_core_loss_steinmetz_bertotti_ac", 0, "Core", "core loss", Stat::MaxAbs, 0.0, Tol::Abs(1e-9), "no loss model: no core loss"),
    // --- induction heating of a billet: skin depth 3.56 mm at 10 kHz, Bessel eddy-loss formula with the coil field H_0 = 6420 A/m gives about 49 W (the finite-coil factor is an estimate: 5 %)
    ex_spec("mag_induction_heating", 0, "HeaterDomain", "eddy loss", Stat::At(10000.0), 49.0, Tol::Rel(0.05), "cylindrical Bessel eddy-loss formula at 10 kHz, H_0 = 6420 A/m"),
];
