//! Cross-domain flagship and industry application example models.

crate::demo_group! {
    nami_scooter: "3D", "Applications", "Electric scooter over a bump - steering column loads (Nami Burn-E)", "nami_stem (Nami-Simulator)", Flagship;
    app_wind_turbine: "0D", "Applications", "Wind turbine drivetrain with a grid-connected induction generator", "", Advanced;
    app_elevator_hoist: "0D+3D", "Applications", "Elevator hoist - PMSM drive lifting a car one floor", "", Advanced;
    app_washing_machine: "0D+3D", "Applications", "Washing machine spin cycle - unbalanced drum on a suspended tub", "", Advanced;
    hyd_refrig_motor_coupled: "0D", "Applications", "Motor-driven hydraulic pump and refrigerant chiller - shared electro-thermal loop", "", Advanced;
    ev_battery_pack_runaway_propagation: "0D+3D", "Applications", "EV battery pack thermal runaway - 6-cell liquid-cooled module, vent gas, lid overpressure and spacer mitigation", "", Flagship;
    ev_battery_pole_impact_crush: "0D+3D", "Applications", "EV battery pole-impact crush - 3D elastoplastic indentation to internal short and thermal runaway", "", Flagship;
    ev_multiloop_thermal_wltp: "0D", "Applications", "EV multi-loop thermal management - battery, drive unit and dual-zone cabin heat pump (WLTP)", "", Flagship;
    r290_monobloc_heat_pump_scop: "0D", "Applications", "R-290 monobloc heat pump - AHRI 540 map, EEV, frosting defrost, hydronic loop and EN 14825 SCOP sweep", "", Flagship;
    industrial_steam_hp_pcm_tes: "0D", "Applications", "Industrial 150 C heat pump with 1D Stefan-front PCM storage - R-1233zd(E) charge and discharge", "", Flagship;
    ai_datacenter_liquid_cooling_pod: "0D", "Applications", "AI data-center liquid cooling pod - 4x120 kW racks, closed-loop N+1 CDU failover and heat reuse", "", Flagship;
    grid_sic_sst_bess_hum_fault: "0D+3D", "Applications", "1 MW SiC solid-state transformer and BESS bay - LVRT fault, cooling, hum and lifetime", "", Flagship;
    sic_edrive_800v_nvh_life: "0D+3D", "Applications", "800 V SiC electric drive - IPM motor, 2-stage gearbox, cooling jacket, NVH and lifetime", "", Flagship;
    electric_wheel_loader_dig_cycle: "0D+3D", "Applications", "Autonomous electric wheel loader - 3D DEM soil dig cycle and LiDAR/Camera/IMU", "", Flagship;
    wind_gearbox_grid_fault_wec: "0D+3D", "Applications", "Wind 3-stage gearbox under Kaimal inflow, LVRT grid fault and WEC bearing/tooth fatigue", "", Flagship;
    fowt_15mw_bem_tdpf_moorings: "0D+1D+3D", "Applications", "15 MW floating offshore wind turbine - 3D BEM, ANCF catenary moorings and flexible tower", "", Flagship;
    euro7_doc_scr_dpf_cycle: "1D", "Reactive heat transfer", "Exhaust aftertreatment train - DOC exotherm, SCR monolith and DPF pressure drop", "", Advanced;
    nitinol_stent_pulsatile_fsi: "3D", "Fluid–structure interaction", "Superelastic Nitinol vascular stent - RRF/COF deployment hysteresis (37 C vs 22 C)", "", Flagship;
    aeroelastic_wing_flutter_vg: "2D+3D", "Fluid–structure interaction", "Aeroelastic flexible wing flutter - 3D LBM airflow and Reissner shell IBM FSI", "", Flagship;
    pbr_lunar_south_pole_lander: "3D", "Applications", "Lunar south pole lander - Hapke regolith and grazing-sun PBR", "", Flagship;
    gearbox_housing_cms_nvh: "0D+2D+3D", "Power-train", "Gearbox housing CMS reduction and helical whine NVH", "", Flagship;
}
