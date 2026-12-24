//! Ground vehicle dynamics, tires, brakes, and terrain example models.

crate::demo_group! {
    hmmwv: "3D", "Vehicle", "HMMWV acceleration on rigid terrain", "demo_VEH_HMMWV";
    sedan_lane_change: "3D", "Vehicle", "Sedan double lane change (path follower)", "demo_VEH_paths";
    sedan_tire_models_cornering_cases: "3D", "Vehicle", "Sedan on a circle - TMeasy, TMsimple and Pacejka 02 tires (cases)", "";
    sedan_coastdown_brake_templates_cases: "3D", "Vehicle", "Sedan coast-down - Simple and Shafts brake templates with the brake released (cases)", "", Simple;
    scm_vehicle: "3D", "Vehicle", "HMMWV on SCM deformable soil", "demo_VEH_SCMTerrain_WheeledVehicle", Advanced;
    json_vehicle: "3D", "Vehicle", "Vehicle from JSON specification files", "demo_VEH_WheeledJSON";
    m113: "3D", "Vehicle", "Tracked vehicle - pull-away on rigid ground", "demo_VEH_M113", Advanced;
    truck_payload: "3D", "Vehicle", "Truck with a payload on a spring mount", "";
    truck_engine_templates_cases: "3D", "Vehicle", "Truck acceleration - Simple map and Simple engine templates (cases)", "";
    gator_driveline_rwd_cases: "3D", "Vehicle", "Utility vehicle launch - rear-wheel-drive and simple drivelines (cases)", "";
    assembled_vehicle: "3D", "Vehicle", "Vehicle assembled from subsystem templates", "demo_VEH_WheeledJSON", Advanced;
    veh_chassis_payload: "3D", "Vehicle", "Payload on the chassis interface of a JSON vehicle - mount force and tire loads", "";
    veh_assembled_payload: "3D", "Vehicle", "Assembled vehicle with a payload on the chassis interface and a performance analysis", "";
    veh_tracked_payload: "3D", "Vehicle", "Payload welded to the chassis interface of the M113 tracked vehicle", "";
}
