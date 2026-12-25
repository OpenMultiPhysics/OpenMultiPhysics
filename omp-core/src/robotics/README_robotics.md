# Robotics Dynamics, Kinematics, Trajectory Optimization, and Reinforcement Learning

[Root README](../../../README.md) · [User Manual](../../README.md) · [Bibliography](../../../BIBLIOGRAPHY.md)

This manual covers OpenMultiPhysics's pure-Rust robotics stack (`omp-core/src/robotics/`), live robotics control blocks (`ctl_ik`, `ctl_diff_ik`, `ctl_osc`, `ctl_onnx` in `omp-core/src/control/blocks.rs`), turnkey robot description import (URDF, MJCF, and OpenUSD `UsdPhysics`), and Python vectorized reinforcement learning with zero-copy DLPack perception (`pyomp.VecEnv`). All formulations are clean-room implementations of open peer-reviewed literature in SI units (`m`, `kg`, `s`, `rad`, `N`, `N·m`, `kg·m²`).

---

## Featherstone 6D spatial dynamics and analytical derivatives (`featherstone.rs`)

Pure-Rust articulated rigid-body dynamics for serial manipulator and leg chains up to `MAX_DOF = 8` revolute (`JointType::Revolute`) and prismatic (`JointType::Prismatic`) joints (`SerialChain`), with built-in chain presets (`Custom JSON`, `Planar 2R`, `3R Spatial`, `6R Articulated`):

* **6D spatial Plücker algebra** (Featherstone 2008): motion and force spatial transforms (`spatial_xform_motion`, `spatial_xform_inv_motion`), spatial cross-product operators (`crm`, `crf`), 6×6 link spatial inertia matrices (`spatial_inertia`), Rodrigues rotations, Euler XYZ conversions, and exact $\mathrm{SO}(3)$ logarithm (`so3_log`).
* **Kinematics & Jacobians:** forward kinematics (`FkState`: world link frames, TCP pose, parent-to-child spatial transforms) and world-frame 6×$n$ TCP task Jacobian (`TaskJacobian`: `[linear(3); angular(3)]` so $\dot{\mathbf{x}} = [\mathbf{v}; \boldsymbol{\omega}] = \mathbf{J}(q)\dot{q}$).
* **Dynamics algorithms:**
  * **RNEA** (Recursive Newton–Euler Algorithm): $O(n)$ inverse dynamics $\boldsymbol{\tau} = \mathbf{M}(q)\ddot{q} + \mathbf{C}(q,\dot{q})\dot{q} + \mathbf{g}(q)$.
  * **CRBA** (Composite Rigid Body Algorithm): symmetric positive-definite joint-space mass matrix $\mathbf{M}(q)$.
  * **ABA** (Articulated Body Algorithm): $O(n)$ forward dynamics $\ddot{q} = \mathbf{M}(q)^{-1}(\boldsymbol{\tau} - \mathbf{C}(q,\dot{q})\dot{q} - \mathbf{g}(q))$.
* **Analytical dynamics derivatives** (Carpentier & Mansard 2018): exact analytical partial derivatives `RneaDerivatives` ($\partial\boldsymbol{\tau}/\partial q$, $\partial\boldsymbol{\tau}/\partial\dot{q}$) and `AbaDerivatives` ($\partial\ddot{q}/\partial q$, $\partial\ddot{q}/\partial\dot{q}$, $\partial\ddot{q}/\partial\boldsymbol{\tau}$), powering fast analytical trajectory optimization without finite-difference noise.

---

## Inverse kinematics and operational-space control (`ik.rs`, `osc.rs`, `ctl_*`)

Three wired signal-graph control blocks expose the robotics algorithms live inside any Transient Chrono simulation (supporting up to 8-DOF serial chains via `preset` or `chain_json`):

### Nonlinear Inverse Kinematics (`ctl_ik`, `solve_ik`)

Solves 3D position or 6D pose ($\mathrm{SO}(3)$ geodesic orientation error $\log(\mathbf{R}_d \mathbf{R}(q)^T)$) inverse kinematics via Levenberg–Marquardt damped least squares ($(\mathbf{J}^T \mathbf{W} \mathbf{J} + \lambda^2 \mathbf{I})\Delta q = \mathbf{J}^T \mathbf{W}\mathbf{e}$) with active-set joint limit clamping and null-space posture regularization toward `q0`.

* **Inputs:** `tx`, `ty`, `tz` [m]; optional orientation `rx`, `ry`, `rz` [rad] (`use_orientation = true`).
* **Outputs:** solved joint targets `out1..out8` [rad or m].
* **Key attributes:** `preset` / `chain_json`, `n_dof`, `use_orientation`, `rot_mode`, `damping` ($\lambda = 10^{-3}$), `max_iters` (`30`), `tol` ($10^{-6}$), `posture_weight` (`0.01`), `q0`, optional live warm-start `q_meas` channels.

### Null-Space Differential IK (`ctl_diff_ik`, `solve_diff_ik`)

Velocity-level inverse kinematics mapping a desired 3D linear velocity or 6D spatial TCP twist (`in1..in6` = $[v_x, v_y, v_z, \omega_x, \omega_y, \omega_z]$) to joint velocity commands (`out1..out8`) using damped pseudoinverse plus null-space posture feedback:

$$\dot{q} = \mathbf{J}^\dagger_\lambda \dot{\mathbf{x}}_d + (\mathbf{I} - \mathbf{J}^\dagger_\lambda \mathbf{J})\,k_{\text{null}}(q_{\text{nom}} - q), \qquad \mathbf{J}^\dagger_\lambda = \mathbf{J}^T(\mathbf{J}\mathbf{J}^T + \lambda^2\mathbf{I})^{-1}$$

* **Key attributes:** `preset` / `chain_json`, `n_dof`, `use_orientation` (`true`), `damping` ($\lambda = 10^{-3}$), `posture_weight` ($k_{\text{null}}$ [1/s]), `clamp_vel` (`true`, clamps to `qd_max`), `q0`, optional `q_meas` channels.

### Khatib Operational-Space Hybrid Force/Motion Control (`ctl_osc`, `compute_osc_torque`)

Computes dynamically decoupled joint torques/forces (`out1..out8`) following Khatib (1987):

$$\boldsymbol{\tau} = \mathbf{J}(q)^T\big(\mathbf{F}_{\text{motion}} + \mathbf{F}_{\text{force}}\big) + \mathbf{h}(q,\dot{q}) + \mathbf{N}(q)^T\boldsymbol{\tau}_{\text{null}}, \qquad \boldsymbol{\Lambda} = (\mathbf{J}\mathbf{M}^{-1}\mathbf{J}^T + \lambda^2\mathbf{I})^{-1}$$

where $\mathbf{S} = \operatorname{diag}(s_x, s_y, s_z) \in [0, 1]^3$ selects motion axes ($1$) vs. force axes ($0$), $\mathbf{h}(q,\dot{q}) = \mathbf{C}(q,\dot{q})\dot{q} + \mathbf{g}(q)$ (plus $\dot{\mathbf{J}}\dot{q}$ when `compensate_coriolis = true`, or gravity-only when `false`), and $\mathbf{N}^T = \mathbf{I} - \mathbf{J}^T \bar{\mathbf{J}}^T$ ($\bar{\mathbf{J}} = \mathbf{M}^{-1}\mathbf{J}^T\boldsymbol{\Lambda}$) projects null-space posture control dynamically consistently without disturbing the task.

* **Inputs:** target TCP `tx`, `ty`, `tz` [m], desired force magnitude `fd` [N], measured contact force `fx`, `fy`, `fz` [N] (wires directly to `sensor_contact` with `measured_is_reaction = true`).
* **Key attributes:** `selection` (`"1, 1, 1"`), `use_orientation`, `x_target`, `r_target`, `f_target`, `kp_pos`/`kd_pos`, `kp_rot`/`kd_rot`, `kp_force`/`ki_force`/`kd_vel_force`, `damping`, `posture_kp`/`posture_kd`, `compensate_coriolis`, `tau_limit`, `q_meas`, `qd_meas`, `f_meas`.

---

## Analytical trajectory optimization (`trajopt.rs`)

Differentiable trajectory optimization for `SerialChain` manipulators and legs using exact RK4 sensitivities (`rk4_step_and_sens`) built from analytical ABA derivatives:

* **Control-Limited iLQR / DDP (`solve_ilqr`, `IlqrConfig`, `IlqrResult`):** regularized shooting iLQR (Tassa, Erez & Todorov 2012) with Projected-Newton box-constrained backward Riccati passes (Tassa, Mansard & Todorov 2014) enforcing torque/force bounds `[u_min, u_max]`. Supports quadratic running/terminal joint tracking, running and terminal 3D TCP targets (`tcp_targets`, `tcp_target_f`), TCP minimum-$z$ obstacle clearance (`tcp_z_min`, `w_obstacle`), and Levenberg–Marquardt regularization schedules.
* **Hermite–Simpson Direct Collocation (`solve_direct_collocation`, `CollocationConfig`, `CollocationResult`):** implicit cubic-spline collocation (Hargraves & Paris 1987; Kelly 2017) solved via Augmented Lagrangian outer iterations with Projected Gauss–Newton inner passes. Enforces Hermite–Simpson midpoint dynamics defects (`hermite_simpson_defects`), fixed start/end states, exact periodic gait boundary conditions (`periodic_q`, `periodic_qd`), joint position/velocity/effort bounds, control smoothness (`w_du`), TCP targets, and obstacle clearance.

---

## Turnkey robot import: URDF, MJCF, and OpenUSD (`import_robot.rs`)

Unified robot importer (`import_robot_from_path`, `import_robot_from_str`, `omp-cli cad`) converting standard robot descriptions into validated OpenMultiPhysics projects:

* **MJCF (`.xml` / `.mjcf`):** parses bodies, geoms, explicit/synthesized inertias, joints, actuators, equality constraints, `<option>` gravity and time step, collision/friction attributes, `<worldbody>` floor planes (`floor`), `<tendon><spatial>` (`spatial_tendon`), and `<tendon><fixed>` (`mimic_joint`).
* **URDF (`.urdf`):** imports links, visual/collision meshes and primitives, inertias, and articulated joints with collision enabled on dynamic rigid links.
* **OpenUSD `UsdPhysics` (`.usda`):** pure-Rust ASCII `.usda` parser supporting `upAxis`, `metersPerUnit`, `kilogramsPerUnit`, `PhysicsRigidBodyAPI`, `PhysicsMassAPI`, `PhysicsCollisionAPI`, joints, and drives.
* **Optional turnkey scaffolding (`RobotImportOptions`):**
  * `add_contact_sensors`: automatically locates leaf end-effectors, fingertips, or feet and attaches `sensor_contact` components.
  * `controller`: optionally generates either a live `ctl_ik` + `ctl_pid_gs` velocity-servo lane (`RobotControllerKind::Ik`) or a `ctl_onnx` placeholder MLP policy lane (`RobotControllerKind::Onnx`) wired to the discovered serial chain (up to 8 DOF).

---

## Neural & ONNX policies (`ctl_onnx`)

`ctl_onnx` executes learned feedback policies inside the control signal graph with zero-step or configurable delayed sim-to-real timing:

* **Runtimes:** loads float32/float64 `.onnx` models via dynamically loaded ONNX Runtime (searching working folder and `OMP_ONNX_DIR`), or runs pure-Rust JSON MLP weights (`.json` file or inline `weights_json` supporting `tanh`, `relu`, `sigmoid`, `silu`, `elu`, `gelu`, `linear` activations, optional `obs_mean`/`obs_std` normalization, and `act_scale`/`act_bias`) with zero external runtime dependency.
* **Ports & timing:** up to 8 wired observation inputs (`in1..in8`, configured by `n_in`) and up to 8 action outputs (`out1..out8`, configured by `n_out`). Supports policy update decimation (`rate` [Hz], ZOH between ticks; `0` = every step), action scaling and clamping (`action_scale`, `action_min`, `action_max`), and a discrete latency ring buffer (`delay_steps` policy ticks, zero-initialized) to model inference and actuator delay.

---

## Vectorized reinforcement learning and DLPack perception (`pyomp.VecEnv`)

`pyomp` (`pyomp/python/pyomp/_api.py`, `pyomp/src/lib.rs`) exposes Rayon-parallel vectorized simulation for RL training and sim-to-real evaluation:

* **`pyomp.VecEnv`:** owns `num_envs` (`1..=256`) independent `CoSim` instances stepped and reset in parallel across CPU cores in Rust via Rayon with the Python GIL released, using fast in-place $t = 0$ state resets whenever supported (`can_reset_in_place`).
  * `reset(indices=None, seed=None, options=None) -> (obs, infos)` with `obs` of shape `(num_envs, obs_dim)`.
  * `step(actions) -> (obs, rewards, terminateds, truncateds, infos)` returning stacked NumPy arrays (`float64` observations/rewards, `bool` terminations/truncations), with optional `action_repeat`, `auto_reset`, custom vectorized `reward(obs, actions, times)` callback, and domain-randomization setters (`set_gravity`, `set_case_param`, `set_param`).
  * Exposes `observation_space`, `action_space`, `single_observation_space`, and `single_action_space` without requiring Gymnasium, plus `as_gymnasium()` to wrap directly as a `gymnasium.vector.VectorEnv`.
* **Raw perception & zero-copy DLPack (`as_dlpack`, `CpuTensor`):** when a model includes `sens_camera` or `sens_lidar` with `store_raw = true`, `VecEnv` exposes `sensor_names()`, `camera_rgba(name, stack=True)` `(num_envs, H, W, 4)` `uint8`, `camera_depth(name, stack=True)` `(num_envs, H, W)` `float32`, and `lidar_points(name, stack=True)` `(num_envs, N, 4)` `float32`. `pyomp.as_dlpack(arr)` wraps NumPy observation and perception tensors as standard DLPack producers (`__dlpack__`, `__dlpack_device__`) for zero-copy handoff into `numpy.from_dlpack`, `torch.from_dlpack`, and `jax.dlpack.from_dlpack`.

---

## Examples

| Example ID | Highlights |
|---|---|
| `humanoid_leg_actuator_codesign` | Flagship 3-DOF humanoid leg squatting with a payload on the floor: 48 V Li-ion pack, three FOC PMSM drives with reducers (`omp-core/src/drivetrain/actuator.rs`), cases for payload and knee reduction, bearing life from the hip joint load, and a winding-to-housing thermal network |
| `robot_quadruped_onnx_policy` | 12-DOF quadruped driven by a 100 Hz inline pure-Rust `ctl_onnx` MLP policy with 1-tick (`10 ms`) actuation latency ring buffer, torso push rejection, and 1.5 Hz diagonal trot |
| `robot_quadruped_soft_soil` | 12-DOF quadruped standing and stepping on two-way coupled MPM Drucker–Prager granular sand |
| `robot_quadruped_trot` | 12-DOF quadruped diagonal trot gait |
| `robot_ik_pose_tracking` | Planar 2R arm tracking a cycloidal circular TCP path via live `ctl_ik` + wired `ctl_pid_gs` velocity servos ($< 0.5\text{ mm}$ error) |
| `robot_diff_ik_circle` | Redundant 3R arm circular tracking with null-space `ctl_diff_ik` |
| `robot_hybrid_force_polishing` | Planar 2R arm hybrid force/motion surface polishing coupling `sensor_contact` into `ctl_osc` |
| `robot_7dof_pick_place`, `robot_ik_cube_stacking` | 7-DOF redundant arm live IK pick-and-lift and FSM + live IK SMC cube stacking |
| `opt_robot_swingup_ilqr` | Vertical 2R arm swing-up solved by Control-Limited iLQR (`solve_ilqr`) and replayed in Chrono |
| `robot_cartpole_onnx_policy`, `robot_cartpole_lqr`, `robot_ballbot_lqr`, `robot_humanoid_balance` | Stabilizing ONNX MLP and LQR/IMU state-space feedback controllers |
| `robot_tendon_driven_arm`, `mimic_parallel_gripper` | Antagonistic `spatial_tendon` arm and bilateral `mimic_joint` parallel-jaw gripper |
| `robot_dexterous_hand_grasp`, `robot_closed_loop_biped_leg`, `robot_arm_flexible_cable` | 4-finger NSC grasp, parallel closed-loop pushrod biped leg, and 4-axis arm with ANCF flexible cable |
| `robot_arm6_pick_place`, `robot_6dof_arm_trajectory`, `robot_scara`, `robot_delta`, `robot_diff_drive`, `robot_mecanum_omniwheel`, `robot_two_link_pd`, `robot_joint_impedance_cases` | Industrial manipulators, mobile bases, and joint impedance benchmarks |
| `cad_urdf_robot_import` | Turnkey URDF 3-DOF articulated robot arm import |
