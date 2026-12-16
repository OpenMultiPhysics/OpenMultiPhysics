//! Rigid and deformable contact, friction, granular, and VBD example models.

crate::demo_group! {
    bouncing_balls: "3D", "Contact", "Bouncing balls (SMC contact)", "demo_MBS_collisionSMC", Simple;
    newtons_cradle: "3D", "Contact", "Newton's cradle - five steel spheres (SMC Hertz contact)", "";
    domino_spiral_topple: "3D", "Contact", "Domino spiral topple - wave propagation on an Archimedean spiral (NSC, APGD)", "";
    sensor_contact_force_plate: "3D", "Contact", "Contact force plate - drop, slide and static weight", "", Simple;
    sensor_camera_lidar_raw_capture: "3D", "Contact", "Perception mast - raw Color, Depth camera and LiDAR capture", "", Simple;
    conveyor_friction_force: "3D", "Contact", "Conveyor belt friction - Coulomb slip-to-stick transition and traction force", "", Simple;
    heightfield_bouncing_spheres: "3D", "Contact", "Heightfield terrain - bouncing and rolling sphere, capsule and cone (SMC Hertz)", "";
    hydroelastic_nut_bolt_thread: "3D", "Contact", "Hydroelastic nut-on-bolt thread rundown (ISO M20x3)", "";
    vbd_cloth_drape_contact: "3D", "Contact", "VBD cloth sheet drape over a rigid sphere (GPU)", "";
    cloth_bending_stiffness: "3D", "Contact", "VBD cloth cantilever bending stiffness sweep (Peirce drape, cases)", "";
    vbd_cable_piling_self_contact: "3D", "Contact", "VBD elastic cable piling with self-collision (GPU)", "";
    vbd_cable_bundle_friction: "3D", "Contact", "VBD elastic cable bundle pushed on a frictional floor (GPU)", "";
    vbd_soft_block_pinch_carry: "3D", "Contact", "VBD soft hyperelastic block pinch and vertical lift (GPU)", "";
    collision_nsc: "3D", "Contact", "Bouncing balls (NSC contact)", "demo_MBS_collisionNSC", Simple;
    contact_flores_drop: "3D", "Contact", "Drop and rebound - Flores contact model", "", Simple;
    contact_hooke_stiff: "3D", "Contact", "Drop and rebound - Hooke contact, stiff contact, Newmark", "";
    contact_plain_coulomb_incline: "3D", "Contact", "Block on a 30 degree incline - plain Coulomb friction", "", Simple;
    contact_motor_carriage: "3D", "Contact", "Linear speed motor and a block carried by friction", "", Simple;
    feeder: "3D", "Contact", "Vibratory feeder - parts hop along a shaken tray", "";
    feeder_virtual: "3D", "Contact", "Vibratory feeder (ChFeeder, NSC)", "demo_MBS_feeder";
    bricks: "3D", "Contact", "Falling stack of bricks", "demo_MBS_bricks";
    friction: "3D", "Contact", "Rolling and sliding friction", "demo_MBS_friction", Simple;
    conveyor: "3D", "Contact", "Conveyor belt", "demo_MBS_conveyor";
    spinning_top: "3D", "Contact", "Spinning top", "demo_MBS_spinning_tops", Simple;
    particles_conveyor: "3D", "Contact", "Particle cloud poured on a sphere", "";
    granular_settling: "3D", "Contact", "Granular settling (Chrono Multicore)", "btest_MCORE_settling";
    solid_hertz_contact: "2D", "Contact", "Roller on a plate - mortar contact versus Hertz", "", Simple;
    solid_sliding_frictional_heating: "2D", "Contact", "Sliding pad - frictional heat μ·p·v split by effusivity, contact conductance", "";
    solid_sliding_contact_conductance_cases: "2D", "Contact", "Brake pad on a disc - thermal contact conductance: none, constant and Cooper-Mikic-Yovanovich (cases)", "";
    solid_sliding_contact_given_heat_partition_cases: "2D", "Contact", "Sliding contact - frictional heat partition given as a fraction (cases)", "";
    solid_bonded_strip_dual_multiplier_cases: "2D", "Contact", "Bonded steel-aluminium strip in shear - tied mortar interface, standard and dual multipliers (cases)", "";
    vbd_hanging_cable_catenary: "3D", "Contact", "VBD hanging cable - elastic catenary sag", "", Simple;
    vbd_soft_column_self_weight: "3D", "Contact", "VBD soft column - compression under self weight", "", Simple;
    hydroelastic_sphere_on_plane: "3D", "Contact", "Hydroelastic sphere on a plane - normal force from the pressure field", "", Simple;
}
