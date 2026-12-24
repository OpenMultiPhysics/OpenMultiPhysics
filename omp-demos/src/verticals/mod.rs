//! Cross-domain flagship and industry application example models.

crate::demo_group! {
    nami_scooter: "3D", "Applications", "Electric scooter over a speed bump - steering column load", "nami_stem (Nami-Simulator)", Flagship;
    app_wind_turbine: "0D", "Applications", "Wind turbine drivetrain with a grid-connected induction generator", "", Advanced;
    app_elevator_hoist: "0D+3D", "Applications", "Elevator hoist - PMSM drive lifting a car one floor", "", Advanced;
    app_washing_machine: "0D+3D", "Applications", "Washing machine spin cycle - unbalanced drum on a suspended tub", "", Advanced;
    hyd_refrig_motor_coupled: "0D+3D", "Applications", "Motor-driven hydraulic pump and refrigerant chiller - shared electro-thermal loop", "", Advanced;
    ev_battery_pack_runaway_propagation: "0D+3D", "Applications", "EV battery pack thermal runaway - 6-cell liquid-cooled module, vent gas and spacer mitigation", "", Flagship;
    ev_battery_pole_impact_crush: "0D+3D", "Applications", "EV battery pole-impact crush - 3D elastoplastic indentation to internal short and thermal runaway", "", Flagship;
    ev_multiloop_thermal_wltp: "0D", "Applications", "EV multi-loop thermal management - battery, drive unit and cabin heat pump in winter", "", Flagship;
    r290_monobloc_heat_pump_scop: "0D", "Applications", "R-290 monobloc heat pump - compressor map, defrost and part load at four outdoor temperatures", "", Flagship;
    industrial_steam_hp_pcm_tes: "0D", "Applications", "Industrial 150 C heat pump with PCM thermal storage - R-1233zd(E) charge and discharge", "", Flagship;
    ai_datacenter_liquid_cooling_pod: "0D", "Applications", "AI data-center liquid cooling pod - 4x120 kW racks, coolant pump trips and heat reuse", "", Flagship;
    grid_sic_sst_bess_hum_fault: "0D+3D", "Applications", "1 MW SiC solid-state transformer bay: grid sag, battery isolation and reactor hum", "", Flagship;
    sic_edrive_800v_nvh_life: "0D+3D", "Applications", "800 V SiC electric drive - IPM motor, 2-stage gearbox, cooling jacket, NVH and lifetime", "", Flagship;
    electric_wheel_loader_dig_cycle: "0D+3D", "Applications", "Electric wheel loader dig cycle - DEM soil, traction drive and LiDAR/camera/IMU", "", Flagship;
    wind_gearbox_grid_fault_wec: "0D+3D", "Applications", "Wind gearbox torque reversal during a grid voltage dip", "", Flagship;
    fowt_15mw_bem_tdpf_moorings: "0D+1D+3D", "Applications", "15 MW floating offshore wind turbine - 3D BEM, ANCF catenary moorings and flexible tower", "", Flagship;
    euro7_doc_scr_dpf_cycle: "1D", "Reactive heat transfer", "Exhaust aftertreatment train - DOC exotherm, SCR monolith and DPF pressure drop", "", Advanced;
    nitinol_stent_pulsatile_fsi: "3D", "FEA solids", "Superelastic Nitinol stent - crimp and deployment hysteresis at 37 C and 22 C", "", Flagship;
    aeroelastic_wing_flutter_vg: "2D+3D", "Fluid–structure interaction", "Flexible wing toward flutter and divergence - 3D airflow and shell FSI at four airspeeds", "", Flagship;
    pbr_lunar_south_pole_lander: "3D", "Applications", "Lunar south polar lander - touchdown loads and low-sun rendering", "", Flagship;
    gearbox_housing_cms_nvh: "0D+2D+3D", "Power-train", "Gearbox whine on a bolted mounting panel: CMS reduction and radiated sound", "", Flagship;
}
