//! Refrigeration cycles, heat pumps, and compressor example models.

crate::demo_group! {
    ref_fridge_r134a: "0D", "Applications", "Household refrigerator (R-134a) - capillary tube, thermostat cycling", "";
    ref_co2_heat_pump: "0D", "Applications", "Transcritical CO2 heat pump water heater - optimum gas cooler pressure (cases)", "";
    ref_cascade_freezer: "0D", "Applications", "CO2 and R-134a cascade freezer - cold store pull-down", "", Advanced;
    ref_cold_room: "0D", "Applications", "Cold room at -20 C - R-134a condensing unit, pull-down and door openings", "";
    ref_ecompressor_ac: "0D", "Applications", "Electric AC compressor - DC motor, shaft and R-134a cycle cooling a cabin", "", Advanced;
    ref_heat_pump_pid: "0D", "Applications", "Room air conditioner - PID variable speed versus on-off thermostat", "";
    ref_ashp_frost_defrost: "0D", "Applications", "Air-source heat pump - outdoor coil frosting and defrost", "", Advanced;
    ref_ahri_eev_superheat: "0D", "Refrigeration", "AHRI 540 compressor map with electronic expansion valve - superheat setpoint steps", "", Advanced;
    ref_r290_vs_r32_heat_pump: "0D", "Refrigeration", "R-290 vs R-32 water-to-water heat pump - same compressor and exchangers", "";
    ref_r134a_parallel_flow_eev_equal_percentage: "0D", "Refrigeration", "R-134a water-to-water heat pump - parallel against counter flow exchangers, equal-percentage electronic valve", "", Advanced;
    ref_r1233zd_high_temp_heat_pump: "0D", "Applications", "High-temperature heat pump with R-1233zd(E) - waste heat to 120 C process water", "", Advanced;
    ref_r454b_heat_pump_glide: "0D", "Refrigeration", "R-454B heat pump with temperature glide - next to R-32 with the same compressor and exchangers", "", Advanced;
    scroll_compressor_pv_leakage_map: "0D", "Refrigeration", "Variable-speed scroll compressor - PMSM FOC drive, R-134a EEV loop and bearing L10", "", Advanced;
    ref_orc_waste_heat_r1233zd: "0D", "Applications", "Organic Rankine cycle with R-1233zd(E) - waste heat to electricity, turbine and generator on one shaft", "", Advanced;
    ref_steam_rankine_cycle: "0D", "Refrigeration", "Steam Rankine cycle - superheated boiler, wet-expansion warning, hand-calculated efficiency", "";
}
