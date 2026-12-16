//! Structural, fluid/CHT, electromagnetic, and wave topology optimization example models.

crate::demo_group! {
    topopt_ipm_motor_wltc: "2D", "Electrical drives", "EV IPM traction motor rotor topology optimization - WLTC efficiency vs magnet mass", "", Flagship;
    topopt_implicit_gearbox_3d: "3D", "FEA solids", "3D implicit gearbox housing and graded Gyroid TPMS panel - lights-out topology optimization", "", Flagship;
    topopt_coldplate_cht: "2D", "Convective heat transfer", "Fluid and CHT topology optimization 2D - cold plate, 90 deg pipe bend and diffuser", "", Flagship;
    topopt_bracket_stress_am: "2D", "FEA solids", "Advanced solid and thermal topology optimization 2D - AM overhang, stress, modal and heat spreader", "", Advanced;
    topopt_compliant_gripper: "2D", "Mechanisms", "Compliant force inverter and micro-gripper topology optimization 2D", "", Advanced;
    topopt_wave_inverse_design: "2D", "Frequency response", "RF waveguide and acoustic muffler wave inverse design 2D (Wirtinger adjoint)", "", Advanced;
    topopt_bracket_3d_stress_am: "3D", "FEA solids", "3D continuum structural topology optimization - Hex8 SIMP compliance, stress and 45 deg AM overhang", "", Flagship;
    topopt_coldplate_cht_3d: "3D", "Convective heat transfer", "3D fluid and CHT topology optimization - volumetric cold plate and manifold splitter", "", Flagship;
}
