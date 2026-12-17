//! Acoustics, exhaust acoustics, and vibro-acoustics example models.

crate::demo_group! {
    el_loudspeaker_radiation: "0D+3D", "Acoustics (WBM)", "Loudspeaker in a baffle - amplifier to radiated sound", "", Advanced;
    pde_room_modes_2d: "2D", "Acoustics", "2D room acoustic modes - rectangular room eigenfrequencies (P2 FEM)", "", Simple;
    gas_muffler_tl: "1D", "Exhaust acoustics", "Expansion chamber muffler - transmission loss", "", Simple;
    gas_open_end_terminations_quarter_wave_cases: "1D", "Exhaust acoustics", "Open-end terminations of a quarter-wave pipe - unflanged, flanged and pressure release (cases)", "";
    gas_horn_profiles_cutoff_cases: "1D", "Exhaust acoustics", "Horn profiles - exponential horn cut-off, area table and cone resonances (cases)", "";
    gas_exhaust_tl: "1D", "Exhaust acoustics", "Exhaust system - muffler, resonator, tail pipe noise", "";
    ac1d_expansion_chamber_tl: "1D", "Exhaust acoustics", "Expansion chamber muffler - transfer-matrix transmission loss (analytic)", "", Simple;
    ac1d_duct_terminations_input_impedance: "1D", "Exhaust acoustics", "Duct terminations - input impedance of a 1 m tube with six end conditions (end corrections, closed, open, impedance)", "";
    ac1d_area_change_chamber_source_impedances: "1D", "Exhaust acoustics", "Expansion chamber from two area transitions - transmission loss against source impedance", "";
    ac1d_side_branch_resonators: "1D", "Exhaust acoustics", "Duct side branches - Helmholtz resonator and quarter-wave tube (transfer matrices)", "";
    ac1d_extended_tube_perforated_silencers: "1D", "Exhaust acoustics", "Silencers - extended-tube chamber and perforated concentric resonator (transfer matrices)", "";
    ac1d_narrow_tube_lns_losses: "1D", "Exhaust acoustics", "Narrow duct thermoviscous losses - LNS (Zwikker-Kosten / Stinson) versus Kirchhoff", "";
    ac1d_rectangular_duct_viscothermal_losses_cases: "1D", "Exhaust acoustics", "Rectangular duct thermoviscous losses - lossless, Kirchhoff and LNS (cases)", "";
    ac1d_conical_transition_viscothermal_losses_cases: "1D", "Exhaust acoustics", "Conical area change in a narrow duct - Kirchhoff and LNS losses of the transition (cases)", "";
    ac1d_stub_chamber_viscothermal_losses: "1D", "Exhaust acoustics", "Quarter-wave stub and expansion chamber - lossless, Kirchhoff and LNS viscothermal losses", "";
    ac1d_open_flanged_side_tube_cases: "1D", "Exhaust acoustics", "Side tube on a duct - closed quarter-wave and open flanged branch (cases)", "";
    ac1d_baffled_radiation: "3D", "Vibro-acoustics", "Baffled piston and plate - Rayleigh integral radiation (analytic checks)", "";
    acoustics_plate_fluid_loading: "3D", "Vibro-acoustics", "Baffled plate in water - wet versus dry modal frequencies (two-way fluid loading)", "", Advanced;
    rayl_fe_shell_plate_radiation: "3D", "Vibro-acoustics", "Free plate driven by a point force - Rayleigh radiation of an FE shell (Hann window, logarithmic frequencies)", "";
    vac_plate_cavity: "3D", "Vibro-acoustics", "Plate-backed air cavity - two-way vibroacoustic modes (Dowell)", "";
    vac_plate_cavity_walls_elements_cases: "3D", "Vibro-acoustics", "Plate-backed air cavity - P1 / P2 pressure elements and rigid / impedance walls (vibroacoustic cavity, cases)", "";
    vac_plate_cavity_x_min_point_source_cases: "3D", "Vibro-acoustics", "Plate-backed air cavity on the x min face - point source in the cavity, linear and logarithmic sweeps (vibroacoustic cavity, cases)", "";
    klippel_nonlinear_woofer_binaural: "0D+3D", "Acoustics", "Nonlinear Klippel woofer - binaural stereo, polar directivity and thermal compression", "", Flagship;
}
