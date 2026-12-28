# Multibody Mechanics, Contact, Vehicles, Drivetrains, Sensors, and Control

[Root README](../../README.md) · [User Manual](../README.md) · [Bibliography](../../BIBLIOGRAPHY.md)

This manual covers OpenMultiPhysics's multibody dynamics and mechatronics capabilities: Chrono::Multicore granular/contact acceleration, extended Chrono joints and links, rolling and hydrodynamic journal bearings, floating-body hydrodynamics (`hydro_body`), Chrono::Vehicle, body and contact sensors (`sens_*`, `sensor_contact`), sampled-data and wired control blocks (`ctl_*`), pure-Rust hydroelastic pressure-patch contact (`hydroelastic_contact`), spatial routed tendons and mimic joint couplers (`spatial_tendon`, `mimic_joint`), 3D involute gear rating and NVH (`omp-core/src/gears/`), off-highway excavation and wind-drivetrain WEC modules (`omp-core/src/drivetrain/`), and valvetrain dynamics (`vt_*`). All quantities use SI units unless noted otherwise.

---

## Chrono::Multicore

Models with many contacting rigid bodies (granular media, mixers, hoppers, bins) run on **ChSystemMulticoreSMC / NSC**, combining parallel broad- and narrow-phase collision detection with an iterative contact solver.

* **Selection (Run Setup → *Multicore*):**
  * **Auto** (default): automatically selects Chrono::Multicore for transient models composed exclusively of rigid bodies, floors, granular material, kinematic joints, speed motors, and probes with at least 64 colliding bodies.
  * **On:** forces Chrono::Multicore (the model check rejects incompatible components).
  * **Off:** always runs on the standard OpenMP-parallel `ChSystem`.
* **Threading:** *Threads* = 0 uses all cores on standard `ChSystem`, and allocates roughly one thread per 1250 bodies on Chrono::Multicore (where thread synchronization dominates on small body counts).
* **Granular Material component:** fills a box with spherical rigid bodies (`ChBody`) inside an optional walled bin and reports bed height, speeds, and kinetic energy. The `granular_settling` example (after Chrono's `btest_MCORE_settling`, ~1200 spheres) runs about 50× faster on Chrono::Multicore than on `ChSystemSMC`.
* **Contact forces:** SMC populates per-body contact forces during the step; NSC computes them from contact impulses once per output sample (`CalculateContactForces`), so body and floor contact forces and torques are reported with both methods.
* **Welded collision families:** bodies rigidly welded together through fixed joints or fully fixed supports cannot move relative to each other, so internal self-collisions within a welded cluster are automatically suppressed. Immobile welded clusters share collision family 14 (matching Chrono::Vehicle's rigid terrain, non-self-colliding). Mobile welded clusters with two or more colliding bodies each receive a distinct unused collision family in 1–13 with self-collision disabled (falling back to a broadphase pair filter if more than 13 mobile clusters exist or a member uses a custom family), eliminating spurious internal contact forces and spin-braking torque while keeping full collision with the floor and all other bodies.

---

## Extended Chrono classes

Beyond standard joints, springs, motors, and 1D power-train elements in the component library, the bridge exposes:

* **Lock-formulation links:** `ChLinkLockBrake` (joint brake), `ChLinkLockClearance` (revolute joint with radial clearance), `ChLinkLockLinActuator`, `ChLinkLockPointSpline`, and `ChLinkLockTrajectory`.
* **Driveline motors:** `ChLinkMotorRotationDriveline` and `ChLinkMotorLinearDriveline`, directly coupled to 1D Chrono shafts.
* **Clouds, loads, and bushings:** `ChParticleCloud`, `ChLoadBodyInertia`, `ChLoadHydrodynamics` (`hydro_added_mass`), and plastic / mate 6-DOF bushings. `ChFeeder` is omitted because it requires NSC contact whereas OpenMultiPhysics defaults to SMC (use a Conveyor component instead).
* **Attribute notes:**
  * *Hydraulic Actuator:* piston and rod diameters `piston_d` / `rod_d` ($A_1 = \pi D^2/4$, $A_2 = \pi(D^2 - d^2)/4$) and initial working load `f0` (sets piston-side pressure so $p_1 A_1 - p_2 A_2 = f_0$).
  * *Universal Joint:* `axis_b` specifies body B's shaft direction for angled Cardan joints (`[0, 0, 0]` selects perpendicular cross arms).
  * *Body:* contact parameters are grouped under *Contact* and apply to both SMC and NSC contact methods.
* **Example (`spinning_top`):** a steel disc ($r = 4\text{ cm}$, $0.39\text{ kg}$, CoM $4\text{ cm}$ above a $3\text{ mm}$ ball tip) spun at $120\text{ rad/s}$ and tilted $15^\circ$ on a frictional floor precesses at $4.2 \to 5.5\text{ rad/s}$ as air drag slows spin (within 5% of $\Omega = m g l / (I_3 \omega_3)$) and tips over below the sleeping threshold $\sqrt{4 I_1 m g l}/I_3 = 70\text{ rad/s}$ (~5 s).

---

## Bearings (`bearing_rolling`, `bearing_journal`)

Bearing force elements connect a shaft / inner ring (interface `A`) to a housing / outer ring (interface `B`). Each acts as a body–body load in the local load frame ($z$ along the bearing axis) with a numerical Jacobian contributing stiffness and damping matrices, so it requires a direct linear solver or ADMM (not Barzilai–Borwein, APGD, or PSOR).

* **Rolling Bearing (`bearing_rolling`):** deep-groove ball, angular-contact ball, cylindrical roller, and tapered roller types with 5 DOFs (radial, axial, tilt). Sums Hertzian ball contacts ($Q = K \delta^{3/2}$) or roller line contacts ($Q = K \delta^{10/9}$) across the *Number of rolling elements*, accounting for diametral radial clearance, nominal contact angle, load zone, groove conformity (balls) or effective roller length, and Hertz/Palmgren stiffness (or explicit override). Enabling *Elements move with the cage* orbits elements at cage speed $\frac{1}{2}(1 - D \cos\alpha / d_m)$ of shaft speed to capture varying compliance at the ball-pass frequency. Positive lubricant viscosity computes minimum EHL film thickness at the most heavily loaded inner-race contact (Hamrock–Dowson for balls, Pan–Hamrock for rollers). Deep-groove bearings carry bidirectional axial load; angular-contact and tapered bearings carry `+axis` axial load only; cylindrical roller bearings carry radial load only. Channels: radial force $F_r$, axial force $F_a$, bearing-frame forces/moments, max element load $Q_{\max}$, loaded element count, radial/axial displacement, max contact pressure, min film thickness, speed [rpm]. Feeds directly into `ctl_life_bearing` ($L_{10}$ / $L_{10m}$).
* **Journal Bearing (`bearing_journal`):** plain hydrodynamic oil-film bearing solving the Reynolds equation for a moving journal, naturally capturing film stiffness, damping, attitude angle, and oil whirl. *Film model:* **Short bearing** (Ocvirk closed form with Gümbel $\pi$-film, fast, valid up to $L/D \le 0.5$) or **Finite length** (2D grid Reynolds solver with Reynolds cavitation boundary condition, arbitrary $L/D$; model check warns if $L/D > 0.5$ with Short model). Optional axial/tilt support stiffness and viscous friction torque. Channels: $F_r$, bearing-frame forces, eccentricity ratio, attitude angle, min film thickness, Sommerfeld number, friction torque, power loss, speed [rpm].
* **Examples:** `bearing_ball_rotor`, `bearing_journal_rotor`, `bearing_journal_finite`, `bearing_types_cases`, `life_gearbox_bearing_l10`.

---

## Hydrodynamics of floating bodies (`hydro_body`)

Applies wave excitation, hydrostatic restoring, and radiation damping forces to the rigid body wired to `body` using linear time-domain potential-flow theory (Cummins equation via Chrono::FSI-TDPF / HydroChrono):

$$\mathbf{F} = \mathbf{F}_{\text{hydrostatic}} + \mathbf{F}_{\text{excitation}}(t) + \mathbf{F}_{\text{radiation}}(t)$$
$$\mathbf{F}_{\text{hydrostatic}} = -\mathbf{C}_{\text{hs}}\mathbf{x}, \qquad \mathbf{F}_{\text{excitation}} = \operatorname{Re}\!\left[\sum_k \mathbf{X}(\omega_k, \beta) A_k e^{i(\omega_k t + \phi_k)}\right], \qquad \mathbf{F}_{\text{radiation}} = -\mathbf{A}_\infty \ddot{\mathbf{x}} - \int_0^t \mathbf{K}(t - \tau)\dot{\mathbf{x}}(\tau)\,d\tau$$

Hydrodynamic coefficients ($\mathbf{C}_{\text{hs}}$, $\mathbf{A}_\infty$, radiation impulse response $\mathbf{K}$, excitation $\mathbf{X}$) are loaded from a HydroChrono / BEMIO `.h5` file generated by a boundary-element solver (WAMIT, NEMOH, Capytaine); relative paths search the working directory, `OMP_HYDRO_DIR`, and Chrono's data folder.

* **Wave states:** still water, regular Airy wave ($H, T$), or irregular JONSWAP / Pierson–Moskowitz sea ($H_s, T_p$, `n_omega` components, random `seed`), with wave heading, water depth (`0` = file value), and start-up ramp.
* **Radiation:** direct RIRF convolution or state-space approximation (faster for long runs), with optional truncation. All joints, moorings, springs, dampers, and power take-off units belong to the standard Chrono model; equilibrium holds when body weight equals file buoyancy.
* **Channels:** surge, sway, heave [m] (relative to start), roll, pitch, yaw [deg], hydro force $x/y/z$ [N], hydro torque $x/y/z$ [N·m], wave elevation [m], and wave velocity $x/y/z$ [m/s] at the body.
* **Requirements & limits:** Transient study only; fixed time step (model check warns below 20 steps per wave period); all `hydro_body` components in a model share one `.h5` file, sea state, and radiation method; linear potential-flow assumption (small motions around mean wetted surface, no viscous drag or slamming). Requires Chrono compiled with `-DCH_ENABLE_HDF5=ON -DCH_ENABLE_MODULE_FSI=ON -DCH_ENABLE_MODULE_FSI_TDPF=ON` (and SEA-Stack with `SEASTACK_ENABLE_MOORING=OFF`). Examples: `hydro_sphere_regular_waves`, `fowt_15mw_bem_tdpf_moorings`.

---

## Chrono::Vehicle

Full wheeled and tracked vehicle dynamics built on Chrono::Vehicle:

* **Predefined wheeled vehicles (19 models):** HMMWV, Sedan, UAZ, Gator, CityBus, MAN 5t/7t/10t, FEDA, Cherokee, BMW E90, ARTcar, Duro, G500, U401, MTV, LMTV, and M-Role, with configurable tire, engine, transmission, driveline, brake, and steering templates and Chrono visualization meshes.
* **JSON & map-assembled vehicles:** load arbitrary Chrono JSON vehicle specifications, or assemble vehicles graphically on the model map by wiring chassis, axles (suspension/wheels/brakes), steering, driveline, engine, transmission, and tire template components to an *Assembled Wheeled Vehicle*.
* **Tracked vehicles, terrains, and drivers:** tracked vehicles (M113, Marder); rigid terrains (flat, box, mesh, heightmap) and deformable SCM soil; open-loop, path-follower (straight, circle, double-lane-change), and data-file drivers. The chassis is a standard Chrono rigid body so payloads, trailers, sensors, or FE parts wire directly to it.
* **Performance & channels:** the **Vehicle Performance Analysis** component logs vehicle-frame accelerations, yaw rate, acceleration time, stopping distance, peak lateral acceleration/roll/yaw rate, and ride RMS acceleration. Vehicles support aerodynamic drag (`cd`, `frontal_area`, `air_density`; `SetAerodynamicDrag`, off for `cd = 0`) with an *aerodynamic drag force* channel, plus chassis roll/pitch rate, per-wheel tire camber and deflection, automatic torque-converter slippage/torques/speed, max track-shoe tension, and per-wheel SCM soil sinkage.
* **Modeling notes:**
  * *Initial speed (`init_speed`):* wheeled vehicles initialize rolling with zero initial slip (chassis, suspension, steering, spinning wheels/axle shafts, deformable tire nodes, and consistent powertrain shaft speeds); set initial height so tires touch the ground. Tracked vehicles initialize with lower track shoes stationary on the ground, upper run at $2v$, and consistent sprocket/road-wheel/driveline speeds. Give attached payloads or sensors matching initial velocity to prevent startup impulses.
  * *Brakes:* no ABS is modeled; brake pedal inputs above ~0.5 lock wheels on 4000 N·m road brakes (slip = $-1$), lengthening stopping distances by 70–90%.
  * *Path follower:* dynamically extends the path to cover the run (target speed capped at 70 m/s × study duration + 30 m) using a PI speed controller ($K_p = 0.6$, $K_i = 0.5\text{ s}^{-1}$, integral cleared when speed error exceeds 1 m/s).
  * *Tracked vehicle numerics:* M113 and Marder (Marder uses a simple driveline requiring Simple map engine + Automatic simple-map transmission) require linearized implicit Euler integration (auto-selected by model check), $\Delta t \le 0.5\text{ ms}$ with SMC contact (stiff sprocket–shoe contact), and the Barzilai–Borwein iterative solver (direct solvers treat braked-differential lock clutches as rigid and block steering).
* **Examples:** `hmmwv`, `sedan_lane_change`, `assembled_vehicle`, `scm_vehicle`, `vehicle_launch`, `truck_payload`.

---

## Sensors (`sens_*`, `sensor_contact`)

Body-mounted sensors (`omp-core/src/sensors/`) attach to a rigid body via `body` in Transient studies. Chrono::Sensor components take `offset` [m] in the body frame (plus `yaw` and `pitch` [deg], positive pitch downward, on optical/RF sensors), sample at `rate` [Hz] (at most once per study step), and hold between samples.

| Kind | Model & readings | Result channels | Signal outputs (`Domain::Signal`) |
|---|---|---|---|
| `sens_imu` | Accelerometer specific force $\mathbf{f} = \mathbf{a}_P - \mathbf{g}$ [m/s²] (+$g$ up at rest, 0 in free fall) and body-frame gyroscope $\boldsymbol{\omega}$ [rad/s]; reproducible seeded Gaussian noise (`acc_noise`, `gyro_noise`, `seed`) | `acceleration x/y/z`, `angular velocity x/y/z`, `sample time` | `ax`, `ay`, `az`, `wx`, `wy`, `wz` |
| `sens_gps` | Position on spherical Earth ($R = 6\,371\,000\text{ m}$) about `(lat0, lon0, alt0)` with model $x$ = east, $y$ = north, $z$ = up; seeded Gaussian position noise (`noise`, `seed`) | `latitude`, `longitude`, `altitude`, `east`, `north`, `up`, `sample time` | `lat`, `lon`, `alt`, `east`, `north`, `up` |
| `sens_camera` | Ray-traced `Color (RGBA)` or `Depth` camera looking along sensor $+x$; configurable `width`, `height`, `fov`, `light` position; optional `store_raw` | Color: mean R/G/B, min/max luminance, frames; Depth: mean/min/max depth, valid hit fraction, frames | — |
| `sens_lidar` | Spinning ray-traced LiDAR (scan axis along body $z$, zero azimuth along sensor $+x$): `h_samples` × `v_channels` over `hfov`, `[v_min, v_max]`, `max_dist`; optional `store_raw` | returns, mean/nearest/farthest range, mean intensity, scans | — |
| `sens_radar` | Ray-traced Doppler radar (view along sensor $+x$): `h_samples` × `v_samples` beams over `hfov` × `vfov` up to `max_dist` | detections, mean/nearest/farthest range, mean relative speed (Doppler magnitude), mean amplitude, scans | — |
| `sensor_contact` | Pure Chrono `ChContactContainer` contact wrench sensor on a rigid body (optionally filtered to a single `counterpart` body); requires no `Chrono::Sensor` or ray-tracing backend | `fn`, `ft`, `fx`, `fy`, `fz` [N], `tx`, `ty`, `tz` [N·m] (about body CoM), `n_contacts` [-] | `fn`, `ft`, `fx`, `fy`, `fz` |

* **Raw buffer capture (`store_raw`):** disabled by default to keep result files compact. When `store_raw = true` on `sens_camera` or `sens_lidar`, every captured `CameraRgbaFrame` (packed `u8` RGBA8), `CameraDepthFrame` (`f32` ray distances [m]), or `LidarPointCloud` (`[x, y, z, intensity]` `f32` in sensor frame) is stored in `CaseResult::sensor_raw` (`SensorRawCapture`), accessible from `pyomp` (including zero-copy DLPack export) and file export.
* **Backend requirements:** `sens_camera`, `sens_lidar`, and `sens_radar` require Chrono built with `-DCH_ENABLE_MODULE_SENSOR=ON` and a ray-tracing backend (`-DCH_USE_SENSOR_METAL_RT=ON` on macOS, `-DCH_USE_SENSOR_OPTIX=ON`, or `-DCH_USE_SENSOR_VULKAN_RT=ON`). Optical/RF sensors render rigid-body shapes only (FE meshes, particle clouds, and point masses are invisible to them; the model check warns). `sens_imu` and `sens_gps` need `Chrono::Sensor` without ray tracing, and `sensor_contact` works in every build.
* **Examples:** `sens_imu_gps_spring_mass`, `sens_depth_camera_lidar_ranges`, `sens_lidar_camera_wall_ranges`, `sens_radar_target`, `sensor_camera_lidar_raw_capture`, `sensor_contact_force_plate`.

---

## Control blocks (`ctl_*`)

OpenMultiPhysics provides both a wireless cross-domain **PID Controller** (`ctl_pid`, `omp-core/src/control/mod.rs`) and a full wired/wireless **Control Signal Graph** palette (`omp-core/src/control/blocks.rs`).

### Cross-domain PID Controller (`ctl_pid`)

`ctl_pid` has no interfaces: it specifies a measured channel (`meas`: `'Component | channel'`), a time-function setpoint (`sp`), and a driven input (`target`: `'Component | attribute'`). Every Run Setup step (or sampling interval `ts`), it evaluates:

$$u = \text{bias} + K_p e + K_i \int e\,dt - K_d \frac{dy}{dt}$$

with zero-order hold, *direct* ($e = r - y$) or *reverse* action, derivative on measurement (no setpoint kick, optional low-pass filter `kd_tau`), output limits `[u_min, u_max]`, and anti-windup. The first sample omits integral and derivative terms; non-finite measurements hold state and log a warning.

Whitelisted `target` inputs:

| Target component | Attribute | Driven quantity |
|---|---|---|
| `th_heat_source` | `P` | Heat flow [W] |
| `th_flow` | `speed` | Pump speed fraction [-] |
| `th_temperature` | `T` | Fixed temperature [K] |
| `th_convection` | `h` | Lumped convection HTC $h$ [W/(m²·K)] (not on painted FE faces) |
| `el_vsource` / `el_isource` | `dc` | DC voltage [V] / DC current [A] |
| `el_foc` / `el_dc_ctrl` | `ref` | Speed [rpm] or torque [N·m] reference |
| `el_vhz` | `f_ref` | Stator frequency reference [Hz] |
| `ref_compressor` | `rpm` | Compressor speed [rpm] (*Speed over time* drive) |
| `ref_valve` | `opening` | Expansion valve opening fraction (0–5, dynamic loop only) |
| `gas_orifice` / `gas_valve` / `gas_throttle` | `open` / `f` / `pos` | Opening fraction (0–1) or throttle position [%] |
| `motor_rot` / `motor_lin` | `fn` | Speed or Torque / Force setpoint (not Angle / Position trajectory) |
| `motor_speed` | `speed` | Relative shaft speed [rad/s] |
| `torque_source`, `applied_torque` | `torque` | Shaft torque [N·m] |

*Minimum-speed switch-off (`below_min = Switch off` vs. default `Hold minimum`):* implements a two-state hysteresis cycle for variable-speed machines (inverters, compressors, fans) that cannot operate below `u_min`. Using unclamped demand $v = \text{bias} + K_p e + I - K_d dy/dt$, the controller switches OFF when $v < u_{\min} - \text{off\_margin}$ (after `min_on`) and restarts ON when $v \ge u_{\min} + \text{on\_margin}$ (after `min_off`), outputting `off_value` (0) and setting channel `enabled = 0` while OFF. Anti-windup clamps at $u_{\min} - \text{off\_margin}$ so the integral remains continuous and can climb back across the restart threshold. Result channels: `setpoint`, `measurement`, `error`, `output`, `integral`, `enabled`.

### Wired & wireless control signal graph (`omp-core/src/control/blocks.rs`)

Blocks connect via `Domain::Signal` interfaces (plus named wireless broadcast tags `ctl_wireless_tx` / `ctl_wireless_rx`). Kahn's topological sort executes acyclic chains with zero-step latency inside each time step and deterministically breaks algebraic loops via previous-step ZOH outputs:

* **Bridge & math:** `ctl_sensor` (channel tap), `ctl_actuator` (target driver), `ctl_gain`, `ctl_sum`, `ctl_math`, `ctl_mux`, `ctl_lut1d`, `ctl_lut2d`, `ctl_lut3d`.
* **Dynamics & nonlinearities:** `ctl_filter` (Tustin bilinear 1st/2nd-order & lead-lag), `ctl_state_space` (RK4 or Crank–Nicolson $\dot{x}=Ax+Bu, y=Cx+Du$), `ctl_delay` (linearly interpolated transport delay), `ctl_rate_limit`, `ctl_saturate`, `ctl_relay`, `ctl_switch`, `ctl_state_machine`, `ctl_pid_gs` (gain-scheduled PID with relay-feedback auto-tuning `auto_tune_pid_zn`).
* **Grid & power electronics:** `ctl_dq0` (amplitude- or power-invariant Clarke–Park), `ctl_pll` (SRF-PLL), `ctl_grid_fault`.
* **External models & learned policies:** `ctl_fmu` (FMI co-simulation), `ctl_rom` (reduced-order model), `ctl_wasm` (WebAssembly user controller), `ctl_onnx` (ONNX Runtime `.onnx` or pure-Rust JSON MLP with rate decimation and `delay_steps` ring buffer).
* **Robotics kinematics & dynamics:** `ctl_ik`, `ctl_diff_ik`, and `ctl_osc` (documented in [Robotics Manual](../../omp-core/src/robotics/README_robotics.md)).
* **Examples:** `ctl_cruise_control`, `ctl_pump_flow_cooling`, `ctl_wired_cascade_and_wireless`, `ctl_smith_predictor_dead_time`, `ctl_thermostat_relay_state_machine`, `ctl_wasm_pi_thermal`, `ctl_grid_pll_lvrt_dq0`, `ref_heat_pump_pid`.

---

## Hydroelastic pressure-patch contact (`hydroelastic_contact`)

Pure-Rust compliant surface-patch contact (`omp-core/src/hydroelastic/`) computing smooth contact wrenches between two rigid bodies (or ground) via analytical 3D Signed Distance Fields or narrow-band voxelized CAD/STL mesh SDFs (`SparseVoxelSdf`).

### Governing equations

* **Hydroelastic pressure field** (Elandt et al. 2019; Masterjohn et al. 2022) with **Hunt–Crossley (1975)** normal dissipation:
  $$p(\mathbf{x}) = E_h \frac{\max(0, -\phi(\mathbf{x}))}{d_{\text{ref}}}, \qquad \dot{\delta}_n = -\mathbf{v}_{\text{rel}}\cdot\hat{\mathbf{n}}, \qquad p_{\text{eff}} = p \max(0,\, 1 + d\cdot \dot{\delta}_n)$$
* **Patch quadrature and regularized Coulomb friction:**
  $$\mathbf{F}_n = \sum_i p_{\text{eff},i} A_{\text{eff},i}\hat{\mathbf{n}}_i, \qquad \mathbf{F}_t = \sum_i -\mu\, p_{\text{eff},i} A_{\text{eff},i} \tanh\!\left(\frac{\|\mathbf{v}_{t,i}\|}{v_\varepsilon}\right)\hat{\mathbf{v}}_{t,i}$$
  Exact linear and angular action–reaction closure ($\mathbf{F}_A + \mathbf{F}_B = \mathbf{0}$, $\mathbf{M}_A^{(O)} + \mathbf{M}_B^{(O)} = \mathbf{0}$) is enforced via shared 6-DOF local-frame Chrono `body_load` accumulators.

### Shapes, parameters, and channels

* **Supported shapes (`shape_a`, `shape_b`):** `FromGeom` (auto-extracts primitive or builds a `SparseVoxelSdf` with generalized winding numbers from any closed CAD/STL triangle mesh; Jacobson et al. 2013), `Box`, `Sphere`, `Cylinder`, `Capsule`, `Plane`, and analytical helical ISO-metric `ThreadedBolt` / `ThreadedNut` (eliminating faceted polygon snagging along threads).
* **Key attributes:** `body_a`, `body_b` (default `"ground"`), `dims_a`/`dims_b`, `plane_offset_a`/`b`, `hydro_modulus` ($E_h$, default $10^6\text{ Pa}$), `d_ref` (`0` = auto half-thickness), `dissipation` ($d$, default $0.2\text{ s/m}$), `friction` ($\mu$, default $0.3$), `v_eps` (default $10^{-3}\text{ m/s}$), `pitch` ($P$, default $0.003\text{ m}$), `samples` (quadrature density, default `16`).
* **Result channels:** `fn`, `ft`, `fx`, `fy`, `fz` [N], `tx`, `ty`, `tz` [N·m], `patch_area` [m²], `peak_pressure` [Pa], `max_penetration` [m]. Control-signal outputs: `fn`, `ft`, `fx`, `fy`, `fz`, `patch_area`, `peak_pressure`, `max_penetration`.
* **Example:** `hydroelastic_nut_bolt_thread` (ISO M20×3 nut-on-bolt rundown verifying exact helical lead $\Delta z = P$, axial load balance, and V-thread mechanical advantage $|\tau|/F_z = r_m \tan(\lambda + \phi')$).

---

## Spatial routed tendons and mimic couplers (`spatial_tendon`, `mimic_joint`)

Pure-Rust tendon routing and kinematic joint coupling (`omp-core/src/tendon/`) integrated with Chrono rigid bodies and 1D shafts.

### Spatial Tendon (`spatial_tendon`)

Models a massless, unilateral elastic cable routed through an ordered JSON array (`path_json`) of $N \ge 2$ waypoints on rigid bodies or ground:

* **Waypoint kinds:** terminal `anchor` (first and last waypoints), sliding `pinhole` eyelet (deflection angle $\theta_i$ and friction $\mu_i$), and circular `roller` pulley (center `pos`, `axis`, `radius`, wrap `side` `0/+1/-1`, optional extra `turns` / `capstan` wrap). Adjacent rollers converge via fixed-point tangent iteration.
* **Constitutive tension & winch coupling:** with active reel-in $\Delta L_{\text{winch}} = r_{\text{winch}}(\theta_{\text{shaft}} - \theta_{\text{shaft},0}) + p_{\text{cmd}}(t)$ (driven by optional `shaft` interface, time function `payout`, or `ctl_actuator`/`ctl_pid` targeting `Tendon | payout`):
  $$T_{\text{base}} = \max\!\big(0,\; k(L - L_{\text{rest,eff}}) + c(\dot{L} + \dot{p}_{\text{winch}})\big)$$
  The wired shaft receives exact energy-conserving reaction torque $-r_{\text{winch}} T_0$.
* **Euler–Eytelwein capstan friction:** smoothly regularized across interior guides via $s_i = \tanh(v_{\text{slip},i}/v_\varepsilon)$, $g_i = g_{i-1}\exp(s_i \mu_i \theta_i)$, $T_e = (g_e / \bar{g}) T_{\text{base}}$, preserving series axial compliance, exact $T_i / T_{i-1} = \exp(s_i \mu_i \theta_i)$, roller spin friction torque $R_i(T_i - T_{i-1})\sigma_i \hat{\mathbf{a}}_i$, and machine-precision global linear and angular momentum conservation.
* **Attributes:** `path_json`, `stiffness` ($10^4\text{ N/m}$), `damping` ($50\text{ N·s/m}$), `rest_length` ($\le 0$ = auto $t=0$ path length), `v_eps` ($10^{-3}\text{ m/s}$), `winch_radius` ($0.02\text{ m}$), `payout`.
* **Channels & signals:** `length` [m], `length_rate` [m/s], `tension_start` [N], `tension_end` [N], `capstan_ratio` [-], `wrap_angle` [rad], `winch_torque` [N·m]; signal outputs `tension`, `length`.

### Mimic Joint (`mimic_joint`)

Couples any two existing 1-DOF joints (`master` and `slave`: `revolute`, `prismatic`, `motor_rot`, or `motor_lin`) so $q_2 = k\,q_1 + b$ without introducing redundant kinematic constraints:

$$e = q_2 - (k q_1 + b), \qquad Q = -\operatorname{clamp}(k_p e + k_d \dot{e},\, -Q_{\max},\, Q_{\max})$$

When `bilateral = true` (default), the master joint receives the exact virtual-work reaction $Q_1 = -k Q$, guaranteeing passive energy dissipation $\mathcal{P} = Q\dot{e} = -\frac{d}{dt}(\frac{1}{2}k_p e^2) - k_d \dot{e}^2 \le 0$ and exact momentum balance across all coupled bodies.

* **Attributes:** `master`, `slave`, `ratio` ($k$, default `1.0`; e.g. `-1.0` for opposing parallel jaws), `offset` ($b$, default `0.0`), `kp` ($10^4$), `kd` ($10^2$), `max_effort` (`0` = unlimited), `bilateral` (`true`).
* **Channels & signals:** `master_coord`, `slave_coord`, `error`, `error_rate`, `effort`, `master_reaction`; signal outputs `error`, `effort`.
* **Examples:** `tendon_atwood_pinhole`, `tendon_block_and_tackle`, `tendon_capstan_benchmark`, `tendon_3d_continuum_mast`, `mimic_parallel_gripper`, `robot_tendon_driven_arm`.

---

## 3D involute gears and e-drive NVH (`omp-core/src/gears/`)

Pure-Rust gear macro/micro-geometry, time-varying mesh stiffness, analytical tooth rating, and structural-acoustic NVH synthesis (in addition to Chrono's 3D kinematic `gear_3d` / `ChLinkLockGear` and 1D `gear` / `elastic_gear` / `gearbox` components):

* **Involute macro/micro-geometry & slice mesh stiffness (`involute.rs`):** computes transverse module, operating pressure angle, operating center distance, transverse/overlap contact ratios ($\varepsilon_\alpha, \varepsilon_\beta, \varepsilon_\gamma$) for spur and helical gears (Litvin & Fuentes 2004). Models tooth bending, shear, axial compression, rim fillet foundation compliance (Weber & Banaschek 1953; Sainsot, Velex & Duverger 2004), and Hertzian line contact across $N_s$ axial slices with micro-geometry modifications (tip/root relief, profile/lead crowning, helix slope / shaft misalignment). Solves unilateral contact equilibrium over the mesh cycle for static transmission error (STE), peak-to-peak transmission error (PPTE), time-varying mesh stiffness $k_m(\phi)$, and face load distribution factor $K_{H\beta}$.
* **Analytical tooth-root and flank rating (`iso6336.rs`):** open-literature ISO 6336-style formulation derived from Hertz (1882), Lewis (1892), Dolan & Broghamer (1942), Heywood (1952), and Niemann & Winter. Evaluates Hertzian flank contact stress ($\sigma_H, S_H$) and $30^\circ$-tangent tooth-root bending stress ($\sigma_F, S_F$), includes an open-literature FZG Type-C back-to-back gear preset, and links time-varying torque/speed histories directly to ASTM E1049 rainflow + Palmgren–Miner durability in `omp-core/src/life/`.
* **Coupled gear + EM NVH and psychoacoustics (`nvh.rs`):** drives a structural housing modal FRF $H(\omega)$ with gear-mesh whine orders ($h \cdot z_1$), electromagnetic radial/tangential stator force orders, and optional PWM carrier sidebands ($f_{\text{sw}} \pm n f_e$); computes Rayleigh baffled-surface radiated sound power $W_{\text{rad}}(f)$ and hemispherical SPL; synthesizes RPM run-up time histories for Campbell / order-tracking waterfalls and psychoacoustic loudness, sharpness, roughness, and tonality metrics.
* **Example:** `sic_edrive_800v_nvh_life` (800 V SiC IPM electric drive with 2-stage gearbox, cooling jacket, NVH, and durability).

---

## Drivetrain, wind WEC, and off-highway excavation (`omp-core/src/drivetrain/`)

* **Off-highway excavation terramechanics (`excavation.rs`):** implements the McKyes & Ali (1977) 3D passive earthmoving soil-wedge limit-equilibrium model for narrow blades and buckets (`SoilProps` presets `dry_sand()`, `loam()`, `stiff_clay()`; `BladeTool`), minimizing total wedge cutting force $P$ over failure plane angle to return horizontal draft $F_H$, vertical force $F_V$, and full dig-cycle energy accounting (`simulate_dig_cycle`). Example: `electric_wheel_loader_dig_cycle`.
* **Wind turbulence & bearing White-Etching-Crack (WEC) assessment (`wind_wec.rs`):** implements IEC 61400-1 Kaimal 3-component wind PSDs ($S_u, S_v, S_w$, $\Lambda_1 = \min(0.7 z_{\text{hub}}, 42\text{ m})$), deterministic multi-harmonic Shinozuka & Deodatis (1991) turbulent wind synthesis (`synthesize_kaimal_wind`), and the Kruhöffer & Loos (2017) roller-sliding frictional energy density criterion for cylindrical roller bearings under grid-fault torque reversals, linked to `omp-core/src/bearing/` and `omp-core/src/life/`. Example: `wind_gearbox_grid_fault_wec`.
* **Robotics actuator reducer & thermal co-design (`actuator.rs`):** models Quasi-Direct-Drive (6:1), planetary (20:1), harmonic/strain-wave (80:1), and cycloidal reducers (`ActuatorReducer`) with reflected inertia $J_{\text{refl}} = N^2 J_m + J_g$, torsional compliance/backlash deadband, forward/backdrive efficiencies, and winding-to-housing motor thermal duty-cycle derating (`simulate_actuator_duty_cycle`). Example: `humanoid_leg_actuator_codesign`.

---

## Valvetrain dynamics (`vt_*`)

Lumped-parameter dynamic valvetrain domain (`omp-core/src/valvetrain/`) modeling masses, stiffnesses, clearances (lash), hydraulic chambers, and unilateral compressive contacts along the motion chain from camshaft to poppet valve, sub-stepping internally ($\approx 0.1/\omega_{\max}$ and $\le 0.04^\circ$ cam rotation per substep) to resolve impact, valve float, and seat bounce.

| Component kind | Name | Role and modeling details |
|---|---|---|
| `vt_cam` | Cam | Prescribed lift $h(\phi)$ driven by a Chrono shaft (`shaft`, loading the shaft with reaction cam torque) or a speed function. Families: `Polynomial 3-4-5`, `Polynomial 4-5-6-7 (zero jerk)`, `Polydyne (high speed)`, `Cycloidal`, `Harmonic` (each with quintic clearance ramps), or periodic cubic-spline `Lift table / data file` (optional Hann smoothing). Performs undercut curvature and Hertzian contact stress checks. |
| `vt_tappet` | Tappet / Follower | Lumped bucket/lifter mass with unilateral cam contact, lash, optional Hydraulic Lash Adjuster (HLA leak-down and oil-gallery refill), and flat, crowned, or roller face geometry. |
| `vt_pushrod` | Pushrod | Axial spring ($E A / L$) and split end masses for OHV trains; reports compression and ratio to Euler pinned-end buckling load $\pi^2 E I / (K L)^2$. |
| `vt_rocker` | Rocker Arm / Finger Follower | Lever ratio $l_{\text{out}}/l_{\text{in}}$, pivot inertia ($J / l_{\text{in}}^2$), arm bending stiffness, unilateral contact, and lash/HLA. |
| `vt_desmo` | Desmodromic Closing Arm | Positive mechanical closing rocker driven by a closing cam, bounding valve lift from above through a closing collar clearance. |
| `vt_hydraulic` | Hydraulic Lost-Motion Link | Compressible oil chamber ($\dot{p} = (K/V)(-\dot{V} + Q_{\text{in}} - Q_{\text{out}})$) with solenoid spill-valve timing window (`Solenoid window` for early valve closing / variable valve actuation, or `Closed` rigid oil column), refill check valve, and soft-landing hydraulic snubber. |
| `vt_valve` | Poppet Valve | Valve + retainer mass, stiff damped unilateral seat contact, optional gas pressure force vs. cam angle, and float / seating-velocity / bounce diagnostics. Wiring `lift` to a `gas_cylinder` intake/exhaust valve interface drives the cylinder flow area directly from the simulated lift. |
| `vt_spring` | Valve Spring | `Linear coil spring`, `Coil spring with coil bind`, `Force over compression (table)` (progressive/beehive), or `Pneumatic (gas spring)` ($F = A(p_0(V_0/(V_0 - A x))^\gamma - p_{\text{atm}})$), with 1/3 coil mass added to the valve and parallel multi-spring support. |
| `vt_actuator` | Camless Valve Actuator | Electro-hydraulic supply/drain spool valves switched at crank angles (first-order spool lag $\tau$) with soft-landing drain throttling for fully variable camless actuation. |

* **Examples:** `vt_ohv_pushrod`, `vt_desmodromic`, `vt_hydraulic_vva`, `vt_closed_oil_column_lift_ratio`, `vt_camless_actuator_spring_types`, `vt_camless_actuator_crankshaft_timing`, `vt_engine_cylinder`, `vt_cam_profile_laws_flat_follower_cases`, `vt_follower_faces_hertz_cases`.
