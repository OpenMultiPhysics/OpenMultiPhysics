//! Lumped and finite-element heat transfer and reduced-order thermal example models.

crate::demo_group! {
    thermal: "3D", "Heat transfer", "Heat conduction in a plate (Tetra 4_P)", "demo_FEA_thermal", Simple;
    th_fe_volumetric_heating_radiating_rod: "3D", "Heat transfer", "FE rod with volumetric heating and a radiating end", "";
    th_resistor_heatsink: "0D", "Heat transfer", "Power resistor on a heat sink (conduction, convection, radiation)", "", Simple;
    th_fe_heatsink_plate: "0D+3D", "Heat transfer", "Resistor heating an FE heat-sink plate (lumped-FE coupling)", "";
    th_fe_inflated_wall: "3D", "Heat transfer", "Boundary-layer inflation on a heated FE wall (semi-infinite solid check)", "";
    th_ev_cable_cooling: "0D", "Applications", "Liquid-cooled EV charging cable - oil loop, pump, radiator, pin heating", "", Advanced;
    th_delphi_datacenter_rack: "0D", "Applications", "Electronics DELPHI packages and data-center cooling loop", "", Advanced;
    th_s2s_parallel_plates: "0D", "Heat transfer", "S2S radiation between two large parallel plates", "", Simple;
    th_s2s_cube_reradiating: "0D", "Heat transfer", "S2S radiation in a cube with reradiating walls", "";
    th_s2s_solar_plate: "0D", "Heat transfer", "Sunlit plate radiating to the sky (S2S solar load)", "";
    th_pcm_thermal_battery: "0D", "Heat transfer", "PCM thermal battery - paraffin charge and discharge", "";
    th_heat_pipe_pcm_slab_buffer: "0D", "Heat transfer", "Heat pipe with capillary limit feeding a 1D PCM slab - thermal buffer for a pulsed load", "";
    th_room_thermostat: "0D", "Applications", "Room heating with a thermostat over a winter day", "";
    pde_heat_slab_cooling: "2D", "Heat transfer", "Aluminium slab quenched at both faces - transient conduction (P2 FEM, BDF2)", "", Simple;
    pde_slab_flux_robin_solvers: "2D", "Heat transfer", "Slab with heat generation, flux and convection sides - P1 / P2 elements and four linear solvers (PDE, cases)", "", Simple;
    pde_sipg_plate_laplace: "2D", "Heat transfer", "Plate with a sinusoidal edge temperature - SIPG discontinuous Galerkin (analytic check)", "", Simple;
    pde_weak_form_anisotropic: "2D", "Heat transfer", "Anisotropic laminate conduction - custom weak form (analytic check)", "", Simple;
    rom_heat_spreader_cases: "2D", "Heat transfer", "Heat spreader - 16-case training set for a parametric field ROM (P2 FEM)", "", Simple;
    rom_thermal_wall: "0D", "Heat transfer", "Brick wall - 3-state OpInf ROM on heat interfaces vs the 8-slice RC wall", "", Intermediate;
    th_moist_coil_defrost_modes_cases: "0D", "Applications", "Moist-air coil defrost modes - off, timed interval and on air flow loss (cases)", "", Advanced;
    moving_coil_induction_hardening: "0D+2D+3D", "Heat transfer", "Moving-coil induction hardening - 2D axisymmetric MQS, Curie cutback and spray-quench CHT", "", Advanced;
    dac_thermal_swing_sorbent_bed: "1D", "Heat transfer", "DAC sorbent bed - thermal-swing adsorption and desorption cycle", "";
    fusion_pbli_mhd_blanket_cht: "1D+2D", "Heat transfer", "Liquid-metal blanket duct CHT - MHD pressure drop and heat removal", "", Flagship;
    th_coolant_cooling_and_reversed_pump: "0D", "Heat transfer", "Coolant stream cooling and warming a volume - pump turning backwards, mirrored heat exchange", "", Intermediate;
    th_fe_parallel_plates_radiation_cases: "0D+3D", "Heat transfer", "Facing FE plates exchanging surface-to-surface radiation - heat flows both ways (cases)", "", Intermediate;
    th_two_fe_parts_via_conduction: "0D+3D", "Heat transfer", "Two FE blocks joined through a Conduction - hot part to cold part on one heat network (cases)", "", Intermediate;
    th_two_identical_units_one_node: "0D", "Heat transfer", "Two identical units on one heat node - resistors into a thermal mass, convections from a held plate", "", Simple;
    th_fe_thermoelastic_bars_network_heated: "0D+3D", "Thermo-elastic", "Thermo-elastic bars heated through the heat network - free expansion and clamped thermal stress (cases)", "", Intermediate;
    th_fe_spherical_pressure_vessel: "3D", "Thermo-elastic", "Spherical pressure vessel - transient thermo-elastic ramp (1/8 octant)", "", Intermediate;
}
