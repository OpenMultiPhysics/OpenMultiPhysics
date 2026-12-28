//! Magnetic circuits, actuators, hysteresis, and induction example models.

crate::demo_group! {
    mag_c_core_reluctance: "0D", "Magnetics", "Saturable C-core with air gap (0D reluctance network)", "";
    mag_solenoid_actuator: "0D+3D", "Magnetics", "Solenoid actuator - plunger pull-in and 3D guide", "";
    mag_core_loss_steinmetz_bertotti_ac: "0D", "Magnetics", "Core loss of a gapped M19 core in an AC sweep - Steinmetz and Bertotti models (cases)", "";
    mag_core_jiles_atherton_hysteresis_loop: "0D", "Magnetics", "Hysteresis loop and core loss of an M19 core - Bertotti and Jiles-Atherton models (cases)", "";
    mag_pm_air_gap_fringing_models: "0D", "Magnetics", "Permanent-magnet circuit with air-gap fringing - Square pole, McLyman and Carter (cases)", "";
    el_solenoid_flux_lut_pull_in_saturation: "0D", "Magnetics", "Solenoid with a 2D flux-linkage table psi(i, x) - pull-in against a hard stop with core saturation", "";
    mag_transformer_eddy: "2D", "Magnetics", "E-core transformer - skin depth and eddy-current loss (2D MQS)", "";
    mag_pm_dipole_force: "2D+3D", "Magnetics", "Permanent magnet dipole attraction (2D + 3D mechanics)", "", Advanced;
    mag_induction_heating: "2D", "Magnetics", "Induction heating of a cylindrical billet (2D axi MQS)", "", Advanced;
    mag_axi_solenoid_far_field_cases: "2D", "Magnetics", "Finite solenoid in free space - Tri3 / Tri6 elements and Kelvin far-field versus A = 0 boundary (axisymmetric, cases)", "";
    mag_halbach_cylinder_grades: "2D", "Magnetics", "Halbach dipole cylinder - bore field for four magnet grades (2D, Tri6, Kelvin far-field, cases)", "";
    mag_solid_wire_skin_effect: "2D", "Magnetics", "Skin effect in a round-wire pair - solid conductor winding, eddy loss versus frequency (2D, Tri6)", "";
    mag_axi_conducting_rod_field_diffusion: "2D", "Magnetics", "Field diffusion into a conducting rod after a current step (2D axisymmetric, transient MQS)", "";
    mag_wire_vector_potential_probe: "2D", "Magnetics", "Vector-potential probes around a straight wire (2D planar magnetostatics)", "";
    mag_motor_torque_vib: "0D+2D+3D", "Magnetics", "SPM motor (4-pole, 6-slot) - sliding-band torque and vibro-acoustics", "", Advanced;
    mag_helmholtz_3d: "3D", "Magnetics", "Helmholtz coil pair - uniform 3D axial field (scalar phi_r + Biot-Savart)", "";
    mag_biot_savart_solenoid_rect_loop_3d: "3D", "Magnetics", "Coaxial solenoid and rectangular loop - Biot-Savart sources on the axis (3D scalar potential, closed forms)", "";
    mag_sphere_helmholtz_tet4_tet10_cases: "3D", "Magnetics", "Magnetizable sphere in a Helmholtz field - Tet4 and Tet10 elements on coarse meshes (3D magnetostatics, cases)", "";
    mag_ring_coil_edge_3d_cases: "3D", "Magnetics", "Ring coil in free space - edge-element gauges, CG + AMS solver and outer boundary conditions (3D magnetostatics, cases)", "", Advanced;
    mag_sphere_eddy_loss_edge_harmonic_3d: "3D", "Magnetics", "Aluminium sphere in a ring-coil field - eddy loss versus frequency (3D edge elements, time-harmonic MQS)", "", Advanced;
    mag_sphere_field_diffusion_edge_transient_3d: "3D", "Magnetics", "Field diffusion into an aluminium sphere after a coil current step (3D edge elements, transient MQS)", "", Advanced;
    mag_winding_rl_circuit_0d: "0D", "Magnetics", "Winding on a linear reluctance circuit - voltage step (0D)", "";
    mag_free_housing_reaction: "2D+3D", "Magnetics", "Electromagnet torque between a rotor and a free housing (2D + 3D mechanics)", "", Advanced;
    mag_free_stator_shaft_reaction: "2D", "Magnetics", "Electromagnet torque between a rotor shaft and a free stator shaft (2D + 1D shafts)", "", Advanced;
    mag_reluctance_rotary_on_shaft: "0D", "Magnetics", "Reluctance torque on a spring-loaded shaft (0D + 1D shafts)", "";
    mag_reluctance_plunger_on_body: "0D+3D", "Magnetics", "Reluctance force on a spring-loaded plunger (0D + 3D mechanics)", "";
    mag_winding_heat_0d: "0D", "Magnetics", "Winding copper loss heating a thermal mass (0D magnetics + heat)", "";
    mag_core_loss_heat_0d: "0D", "Magnetics", "Core eddy loss heating a thermal mass (0D magnetics + heat)", "";
    mag_pm_circuit_0d: "0D", "Magnetics", "Permanent magnet and air gap with a temperature step (0D magnetics + heat)", "";
    mag_armature_spring_equilibrium: "2D+3D", "Magnetics", "Electromagnet pulling a spring-mounted armature (2D + 3D mechanics)", "", Advanced;
    mag_solenoid_housing_recoil: "0D+3D", "Magnetics", "Solenoid plunger recoil on a free housing (circuit + shaft + 3D body)", "";
    mag_flux_regulation_loop_0d: "0D", "Magnetics", "Flux regulation through a probe signal (0D magnetics + control)", "";
    mag_field_regulation_loop_2d: "2D", "Magnetics", "Field regulation through a probe signal (2D planar magnetostatics + control)", "", Advanced;
    mag_winding_rl_circuit_2d: "0D+2D", "Magnetics", "Finite-element winding on a voltage source - RL step (0D circuit + 2D magnetics)", "", Advanced;
    mag_fe_winding_moving_rotor: "0D+2D+3D", "Magnetics", "FE magnetic winding on a live circuit with moving rotor and free housing", "", Advanced;
    mag_winding_heat_2d: "2D", "Magnetics", "Finite-element winding copper loss heating a thermal mass (2D magnetics + heat)", "";
    mag_magnet_temperature_2d: "2D", "Magnetics", "Permanent magnet field at a temperature step (2D magnetostatics + heat)", "";
    mag_axi_eddy_loss_heat: "2D", "Magnetics", "Axisymmetric eddy-current loss heating a thermal mass (2D axisymmetric + heat)", "", Advanced;
    mag_edge_3d_eddy_loss_heat: "3D", "Magnetics", "3D edge-element eddy-current loss heating a thermal mass (3D + heat)", "", Advanced;
    mag_voltage_forced_coil_3d: "0D+3D", "Magnetics", "Voltage-forced 3D stranded coil - step RL transient (0D circuit + 3D edge elements)", "", Advanced;
}
