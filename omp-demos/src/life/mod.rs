//! Reliability, fatigue, aging, and lifetime monitor example models.

crate::demo_group! {
    life_cantilever_fatigue: "0D+3D", "Reliability & fatigue", "Cantilever bending fatigue - rainflow, S-N and Miner monitor", "";
    life_mission_profile_aging_bondwire_bearing: "0D", "Reliability & fatigue", "Life monitors on a mission profile - capacitor and insulation aging, bond-wire power cycling, bearing L10", "";
    life_li_ion_capacity_fade_cycling: "0D", "Reliability & fatigue", "Li-ion capacity fade of a continuously cycled 2.3 Ah cell - cycle and calendar laws at three temperatures", "";
    life_mean_stress_corrections_rainflow: "0D", "Reliability & fatigue", "Mean-stress corrections of a rainflow fatigue monitor - Goodman, Gerber, Soderberg, Morrow and Walker (cases)", "";
    life_sn_curve_sources_and_endurance_limit_treatment_cases: "0D", "Reliability & fatigue", "S-N curve definitions and treatment below the endurance limit (cases)", "";
    life_random_vibration_spectral_fatigue_methods: "0D", "Reliability & fatigue", "Random-vibration fatigue - Dirlik, narrow band, Tovo-Benasciutti and Steinberg three-band monitors", "";
    life_igbt_power_cycling: "0D", "Reliability & fatigue", "Inverter power module power cycling - bond-wire LESIT life and solder fatigue", "";
    life_solder_cycling_presets_cases: "0D", "Reliability & fatigue", "Solder joint thermal cycling life - Coffin-Manson, Norris-Landzberg and custom constants (cases)", "";
    life_gearbox_bearing_l10: "0D", "Reliability & fatigue", "Gearbox input bearing life - ISO 281 L10 and L10m", "";
    life_power_module_alt: "0D", "Reliability & fatigue", "SiC power module electro-thermal reliability, ALT and LUT mission profile", "", Advanced;
    life_creep_crack_gear_wear: "0D", "Reliability & fatigue", "Life monitors for creep, fatigue crack growth, gears and wear - closed-form checks of five damage laws", "";
}
