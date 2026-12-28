//! Structural, fluid/CHT, electromagnetic, and wave topology optimization example models.

crate::demo_group! {
    topopt_ipm_motor_wltc: "2D", "Electrical drives", "IPM traction motor rotor - drive-cycle efficiency against magnet mass", "", Flagship;
    topopt_implicit_gearbox_3d: "3D", "FEA solids", "3D gearbox housing and graded gyroid panel - mass against stiffness", "", Flagship;
    topopt_coldplate_cht: "2D", "Convective heat transfer", "Fluid and heat topology optimization in 2D - power-module cold plate, pipe bend and diffuser", "", Flagship;
    topopt_bracket_stress_am: "2D", "FEA solids", "Advanced solid and thermal topology optimization 2D - AM overhang, stress, modal and heat spreader", "", Advanced;
    topopt_compliant_gripper: "2D", "Mechanisms", "Compliant force inverter and gripper topology optimization 2D", "", Advanced;
    topopt_wave_inverse_design: "2D", "Frequency response", "RF waveguide and acoustic muffler wave inverse design 2D (Wirtinger adjoint)", "", Advanced;
    topopt_bracket_3d_stress_am: "3D", "FEA solids", "3D topology optimization of a cantilever bracket - stiffness, stress check and 45 deg overhang", "", Flagship;
    topopt_coldplate_cht_3d: "3D", "Convective heat transfer", "Fluid and heat topology optimization in 3D - cold plate and flow splitter", "", Flagship;
    topopt_michell_cantilever_3d: "3D", "FEA solids", "3D Michell cantilever topology optimization - compliance vs Sigmund-Aage-Andreassen", "", Advanced;
}
