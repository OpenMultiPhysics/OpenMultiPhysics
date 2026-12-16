[← OpenMultiPhysics](../../../README.md) · [omp Manual](../../README.md) · [Bibliography](../../../BIBLIOGRAPHY.md)

# Magnetics, Liquid-Metal MHD, STOP Optics & RF Waveguides

OpenMultiPhysics includes pure-Rust solvers for 0D/2D/3D low-frequency magnetics (`omp-core/src/mag/`), liquid-metal MHD blanket ducts and general-purpose academic point kinetics (`omp-core/src/mhd/`), Structural-Thermal-Optical Performance / STOP analysis (`omp-core/src/optics/`), and 2D frequency-domain RF waveguides and wave inverse design (`omp-core/src/pde/rf.rs`, `omp-core/src/pde/rf_topopt_comps.rs`, `omp-core/src/topopt/`).

---

## Magnetics (`mag_*`)

Components of kind `mag_*` (library folder *Magnetics (0D reluctance, 2D / 3D FEA)*, pure-Rust numerical core in `omp-core/src/mag/`) model 0D reluctance networks and 2D planar, 2D axisymmetric, and 3D magnetic finite-element domains using `faer` 0.24 sparse direct solvers and `num-complex` phasors, coupled implicitly or explicitly to electrical circuits (`el_*`), thermal networks (`th_*`), control blocks (`ctl_pid`), and Project Chrono mechanics.

* **Materials & core losses** (`materials.rs`, `loss.rs`):
  * *Nonlinear $B(H)$ curves*: odd cubic regularization near $B = 0$ joined to Fritsch–Carlson $C^1$ monotone piecewise cubic Hermite interpolation (PCHIP) with an asymptotic $\mu_0$ slope above $H_{\max}$, guaranteeing a strictly symmetric positive-definite differential reluctivity tensor $\nu\,\mathbf{I} + 2\nu'\,\mathbf{B}\mathbf{B}^T$. Built-in presets are generic class-level analytic Fröhlich–Kennelly-type fits (values from open sources, cited in the code): *Silicon steel M19* (non-oriented electrical steel, M19-class), *M270-35A* (0.35 mm class), *Ferrite N87* (MnZn power ferrite), *1018 Steel*, *Permendur 49* (Fe-49Co-2V), *Cast iron*, or a `Custom` $B(H)$ table.
  * *Permanent magnets*: linear recoil model $\mathbf{B} = \mu_0 \mu_{\text{rec}}(\mathbf{H} + \mathbf{M}_{\text{eq}})$ with temperature-dependent remanence $B_r(T)$ and intrinsic coercivity $H_{cJ}(T)$, plus demagnetization margin tracking ($H_\parallel < -H_{cJ}(T)$). Built-in grades: *N42 NdFeB* (sintered NdFeB, N42 class), *SmCo*, *Ferrite Y30*, *Alnico 5*, or *Custom*.
  * *Core loss & hysteresis*: classic Steinmetz ($p = k_s f^\alpha B_{\text{pk}}^\beta$) and Improved Generalized Steinmetz Equation (iGSE) for arbitrary waveforms, Bertotti 3-term separation (hysteresis $k_h$, classical eddy $k_c$, excess $k_e$), and a scalar Jiles–Atherton hysteresis ODE with minor-loop $\delta_M$ protection.
* **Tier 0 — 0D Reluctance Networks (`reluctance.rs`)**:
  * Modified Magnetic Nodal Analysis (MMNA) over magnetic scalar potential nodes $\mathcal{U}$ [A·turns] and winding branch equations, supporting Static DC equilibrium, AC small-signal phasor linearization, and implicit transient stepping (Backward Euler, Trapezoidal, BDF2, TR-BDF2). Every connected 0D island requires at least one *Magnetic Reference* (`mag_ground`, $\mathcal{U} = 0$); 0D nodes and FE domain pins cannot be mixed on the same magnetic node.
  * *Components*: `mag_ground`, `mag_mmf` (*Winding / MMF Source*: coupled implicitly to `el_*` via Thevenin companion matrix $v = R(T)\,i + L_{\text{end}}\,di/dt + N\,d\Phi/dt$, or driven by `i_src(t)` / imposed MMF; `heat` exports $I^2 R$ and reads $R(T)$), `mag_reluctance` (*Air Gap / Reluctance*: geometry $g_0, A$ or direct $\mathcal{R}$, *Square pole* / *McLyman* / *Carter* fringing, `mech` / `shaft` gap modulation $g(x) = g_0 + \text{stroke\_scale}\cdot x$ with virtual-work force/torque $F = -\frac{1}{2}\Phi^2\,d\mathcal{R}/dx$ applied to Chrono), `mag_core` (*Saturable Magnetic Core*: length, area, stacking factor $k_{\text{stack}}$, PCHIP $B(H)$, Steinmetz/iGSE/Bertotti/Jiles–Atherton, `heat` export), `mag_pm` (*Permanent Magnet (0D)*: Norton recoil branch with thermal demagnetization check), and `mag_flux_probe` (zero-MMF-drop $\Phi$, $B = \Phi/A$, $d\Phi/dt$, `out` signal interface: the flux $\Phi$ [Wb] feeds the control blocks it is wired to, as the value of the last completed step like the signals of sensors).
* **Tier 1 — 2D Planar & Axisymmetric FEM (`fem2d.rs`, `axi.rs`, `sliding.rs`, `force.rs`)**:
  * `mag_domain_2d`: 2D planar vector potential $A_z$ on `Tri3` and `Tri6` multi-region meshes (from a bound `GeometryAsset` or inline `regions` JSON), supporting *Magnetostatic*, *Time-harmonic (MQS)*, and *Transient (MQS)* formulations with exact consistent Newton–Raphson + Armijo backtracking line search, Dirichlet $A = 0$ or Kelvin far-field Robin outer boundaries.
  * `mag_domain_axi`: 2D axisymmetric singularity-free modified flux $u = r\,A_\phi$ in meridional $(r \ge 0, z)$ coordinates on `Tri3` / `Tri6` (L'Hôpital axis $B_z$ recovery on `Tri6`).
  * *Sliding-band mortar coupling* (`sliding.rs`): fixed-topology 1D circular and linear air-gap mortar Lagrange-multiplier projection (`sliding_band` on `mag_motion_link`) across stationary stator and moving rotor sub-meshes, eliminating remeshing sawtooth noise in torque/force waveforms.
  * *Force & torque*: Arkkio air-gap torque, Maxwell Stress Tensor (MST), Coulomb–Eggs virtual work, and distributed nodal Maxwell/Lorentz forces mapped onto Chrono structural FE parts (`map_fe_loads`).
* **Tier 2 — 3D FEM & Biot–Savart (`biotsavart.rs`, `fem3d_scalar.rs`, `gauge.rs`, `fem3d_edge.rs`)**:
  * `mag_domain_3d` on `Tet4` / `Tet10` meshes dispatches between:
    * *Scalar potential ($\phi_m / \phi_r$)*: total $\phi_m$, reduced $\phi_r$ ($\mathbf{H} = \mathbf{H}_s - \nabla\phi_r$), and coupled two-potential $\phi_m$–$\phi_r$ with analytic / semi-analytic Biot–Savart coil source fields (Hanson–Hirshman straight segments, elliptic-integral circular loops, coaxial solenoids, rectangular coil blocks).
    * *Edge elements ($H(\mathrm{curl})$ $\mathbf{A}$–$V$)*: first-order Nédélec Whitney 1-forms on `Tet4` with tree-cotree gauge (`Tree-cotree`, `Regularized`, `Tree-cotree + reg`), discretely solenoidal coil currents $\mathbf{J}_s = -\sigma_c \nabla\phi_c$, and *Magnetostatic*, *Time-harmonic (MQS)*, and *Transient (MQS)* solves.
* **Shared FE components & cross-domain couplings (`link.rs`, `viz.rs`)**:
  * `mag_winding` (*FE Winding / Coil*): stranded or solid massive conductor bound to named mesh regions (with optional `return_region`) or 3D Biot–Savart coil primitives (`Circular loop`, `Coaxial solenoid`, `Rect loop`), wired to `el_*` pins or prescribed `i_src(t)`, and exporting copper + eddy losses to `heat`.
  * `mag_magnet` (*FE Permanent Magnet Region*): `Uniform`, `Radial`, or `Halbach` magnetization patterns with $B_r(T)$, $H_{cJ}(T)$, and `demag margin` tracking.
  * `mag_motion_link` (*Magnetic–Mechanical Motion Link*): couples moving regions to Chrono 3D rigid bodies, 1D shafts, or structural FE parts.
    The field force `F` and torque `T` (about the fixed world point `origin`) act on the part wired to `body` / `shaft`: the force at `origin` plus the pure torque, all in the world frame (`wrench.rs`). The opposite wrench acts on the part wired to `stator_body` / `stator_shaft`; with both open the stator is ground, which takes the reaction. Do not wire the stator interfaces when a second link already computes the field wrench on the stator; the link detects this case, skips its reaction and notes it in the run log.
  * `mag_field_probe` (*Spatial Field Probe*): samples `|B|`, `Bx`, `By`, `Bz`, `|H|`, `Jz` and `Az` at a point, feeding control blocks such as `ctl_pid` through its `out` signal interface, which carries the quantity selected by `component` (its `signal` channel, in T, A/m, A/m² or Wb/m / Wb). `Az` is the out-of-plane vector potential [Wb/m] in 2D planar domains and the flux function $r A_\phi$ [Wb] in axisymmetric domains; it is not defined in 3D domains (model-check error).
  * *Visualization & results*: exports `MagViz` / `Mag3dViz` field overlays, scalar metrics (`peak |B|`, `stored energy`, `eddy loss`, `core loss`, `copper loss`, `electromagnetic force |F|`, `electromagnetic torque |T|`), and harmonic `FieldResult` outputs in *Steady State* studies.
  * *Assumptions*: MQS formulations neglect displacement current $\partial\mathbf{D}/\partial t$ (quasi-static regime, geometry small compared to wavelength); 2D planar models neglect end-winding fields unless `r_end` / `l_end` are supplied on `mag_winding`.
  * *IPM rotor topology optimization*: `topopt_ipm_motor` wires `machine` [Magnetic] to `mag_domain_2d` (and `shaft` [Shaft] to `shaft`) using the standard model-map workflow (`topopt_ipm_motor_wltc`; see [Topology optimization](../fe/README_fea.md#model-map-components-and-examples)).

### Built-in magnetics examples

* 0D reluctance: `mag_c_core_reluctance`, `mag_solenoid_actuator`, `mag_core_loss_steinmetz_bertotti_ac`, `mag_core_jiles_atherton_hysteresis_loop`, `mag_pm_air_gap_fringing_models`, `el_solenoid_flux_lut_pull_in_saturation`.
* 2D planar & axisymmetric FEA: `mag_transformer_eddy`, `mag_pm_dipole_force`, `mag_induction_heating`, `mag_axi_solenoid_far_field_cases`, `mag_halbach_cylinder_grades`, `mag_solid_wire_skin_effect`, `mag_axi_conducting_rod_field_diffusion`, `mag_wire_vector_potential_probe`, `mag_motor_torque_vib`.
* 3D FEA & Biot–Savart: `mag_helmholtz_3d`, `mag_biot_savart_solenoid_rect_loop_3d`, `mag_sphere_helmholtz_tet4_tet10_cases`, `mag_ring_coil_edge_3d_cases`, `mag_sphere_eddy_loss_edge_harmonic_3d`, `mag_sphere_field_diffusion_edge_transient_3d`.

---

## Liquid-metal MHD & academic point kinetics (`omp-core/src/mhd/`)

`omp-core/src/mhd/` provides two standalone study components (`mhd_blanket_duct` and `th_point_kinetics`; each runs on its own without wiring to other families) grounded in open textbook and peer-reviewed literature:

| Kind | Physics Core | Key Parameters (defaults) | Primary Outputs |
|---|---|---|---|
| `mhd_blanket_duct` | Liquid-metal / molten-salt MHD duct CHT (`hartmann.rs`) | `fluid` (`Pb-17Li`, `NaK-78`, `FLiBe`), `b_field` (`4.0 T`), `length` (`2.0 m`), `half_height_a` (`0.05 m`), `half_width_b` (`0.05 m`), `wall_conductance` $c_H$ (`0.0`), `mass_flow` (`20.0 kg/s`), `t_inlet` (`600 K`), `wall_heat_flux` (`2.5e5 W/m²`), `vol_heat` (`0 W/m³`), `n_axial` (`40`), `solve_2d_profile` (`false`) | `Hartmann number`, Stuart $N$, $Re_m$, MHD `pressure drop (Pa)`, pumping power, axial $T_{\text{bulk}}(x)$ & $T_{\text{wall}}(x)$, 1D Hartmann velocity, optional 2D $(u, b_x)$ jet profile |
| `th_point_kinetics` | Academic 6-group point kinetics + passive thermosyphon (`point_kinetics.rs`) | `mode` (`Reactivity step (ROS2 + feedback)` / `Decay-heat thermosyphon (shutdown)`), `p0` (`1e6 W`), `rho_step_dollars` (`0.25 $`, $< 0.99\$$), `alpha_fuel` (`-2.5e-5 1/K`), `alpha_coolant` (`-1.5e-4 1/K`), `lambda_gen` (`5e-5 s`), `t_operation` (`86400 s`), `loop_height` (`6.0 m`), `loop_length` (`18.0 m`), `flow_area` (`0.05 m²`), `k_loss` (`12.0`), `hx_ua` (`5e4 W/K`), `t_sink` (`313.15 K`), `duration` (`60 s`), `dt` (`0.1 s`) | `normalized power`, `coolant T (K)`, `fuel T (K)`, `natural circulation flow (kg/s)`, reactivity, Inhour / prompt-jump / steady thermosyphon references |

### Governing models & validity ranges

* **MHD blanket duct (`mhd_blanket_duct`, `hartmann.rs`)**:
  * *Coolants*: open-literature thermophysical and electrical conductivity correlations for `Pb-17Li` (Jauch et al. 1986), `NaK-78`, and `FLiBe` (Serrano-López et al. 2013).
  * *Dimensionless groups*: Hartmann number $Ha = B a \sqrt{\sigma/\mu}$, Stuart (interaction) number $N = Ha^2 / Re$, and magnetic Reynolds number $Re_m = \mu_0 \sigma \bar{u} a$.
  * *Pressure drop & velocity*: exact 1D Hartmann (1937) parallel-plate profile and Hunt (1965) analytical rectangular-duct series for conducting Hartmann walls (conductance ratio $c_H$), reducing identically to Shercliff (1953) for electrically insulating walls ($c_H = 0$). Enabling `solve_2d_profile` solves the coupled 2D quarter-duct $(u, b_x)$ momentum–induction system by sparse FVM (`faer`) to resolve Hunt side-wall M-shaped jets.
  * *Heat transfer*: axial energy balance $\dot{m} c_p\,dT_b/dx = q''_w P_w + q''' A$ with an MHD Nusselt correlation bridging laminar Poiseuille ($Nu = 8.235$) to Hartmann plug flow ($Nu = 12$) with magnetic turbulence suppression and Lyon turbulent Peclet enhancement.
  * *Assumptions*: fully developed laminar/magnetically damped inertialess ($N \gg 1$, $Re_m \ll 1$) transverse-field duct flow; entry/exit 3D fringing pressure drops are not modeled.
* **Academic point kinetics & passive thermosyphon (`th_point_kinetics`, `point_kinetics.rs`)**:
  * *Point kinetics*: general-purpose textbook 6-group delayed-neutron equations (Duderstadt & Hamilton 1976; Keepin et al. 1957 U-235 6-group constants)
    $$\frac{dn}{dt} = \frac{\rho(t) - \beta}{\Lambda} n + \sum_{i=1}^6 \lambda_i C_i, \qquad \frac{dC_i}{dt} = \frac{\beta_i}{\Lambda} n - \lambda_i C_i,$$
    with linear Doppler and coolant temperature reactivity feedback $\rho = \rho_{\text{ext}} + \alpha_f(T_f - T_{f,0}) + \alpha_c(T_c - T_{c,0})$, integrated by implicit Backward Euler or L-stable 2-stage Rosenbrock ROS2, checked against the Inhour root and prompt-jump ratio. Validation restricts external steps to delayed-critical regimes ($\rho_{\text{step}} < 0.99\$$).
  * *Passive thermosyphon*: open Way–Wigner (1948) empirical decay-heat curve driving a single-phase Boussinesq natural-circulation loop (Todreas & Kazimi 2011):
    $$\frac{L}{A}\frac{d\dot{m}}{dt} = g \rho_0 \beta_{\text{th}} (T_{\text{hot}} - T_{\text{cold}})\Delta z - \frac{K}{2\rho_0 A^2}\dot{m}|\dot{m}|,$$
    with exact steady-state reference $\dot{m}_{\text{ss}} = (2 g \rho_0^2 \beta_{\text{th}} Q \Delta z A^2 / (c_p K))^{1/3}$.

### Built-in MHD & thermal-hydraulics examples

* `fusion_pbli_mhd_blanket_cht` — liquid-metal blanket duct CHT: MHD pressure drop and heat removal.
* `smr_passive_decay_heat_loop` — passive natural-circulation thermosyphon with textbook point kinetics and decay-heat removal.

---

## Structural-Thermal-Optical Performance — STOP (`omp-core/src/optics/`)

`omp-core/src/optics/` couples Chrono thermo-elastic finite-element deformations and temperature fields to sequential 3D geometric ray-tracing, Zernike wavefront decomposition, Fourier-optics PSF / MTF evaluation, and focus athermalization:

* **Sequential 3D ray-tracing (`raytrace.rs`)**: traces rays (`Ray`, `OpticalSystem`, `PupilTraceResult`) through spherical, conic/aspheric, and FE-deformed (`FeSagGrid`) surfaces (`SurfaceShape`, `SurfaceInteraction`). Built-in dispersion and thermo-optic media (`OpticalMaterial`) evaluate 3-term Sellmeier dispersion $n(\lambda, T)$ plus linear $dn/dT$ and CTE: `Vacuum`, `Air`, `Bk7`, `FusedSilica` (Malitson 1965), `CaF2` (Malitson 1963), `ZnSe` (Tatian 1984), `CustomSellmeier`, and `Constant` (Ghosh 1998; Born & Wolf 1999).
* **Thermo-elastic FE bridge (`fe_bridge.rs`)**: `evaluate_stop_from_fe_result` / `extract_surface_sag_grid_from_fe` projects deformed 3D `fe_solid` surface nodes onto regular `FeSagGrid` sag maps (default `65 × 65`) via global 2D Thin-Plate Spline (TPS) interpolation augmented with a quadratic polynomial basis $[1, u, v, u^2, uv, v^2]$ (Duchon 1977; Bookstein 1989), automatically switching to local weighted quadratic MLS above `1500` surface nodes. Supports explicit or auto-detected `FeSurfaceFrame`, configurable `StopFeOptions` (field angle, wavelength, reference temperature, pupil grid `31 × 31`, optional active image-plane refocusing, and piston/tilt removal).
* **Zernike wavefront fitting (`zernike.rs`)**: orthonormal least-squares Zernike decomposition (`fit_zernike` → `ZernikeFit`) over pupil samples in both **OSA/ANSI Z80.28** (`Z_0`–`Z_15`, 0-based; Thibos et al. 2002) and **Noll** (`Z_1`–`Z_15`, 1-based; Noll 1976) conventions, returning RMS wavefront error (with and without piston/tilt), peak-to-valley OPD, fit residual, and Maréchal Strehl ratio (`marechal_strehl`, valid in the small-aberration regime $\sigma_\phi \lesssim 0.1\,\lambda$).
* **2D FFT PSF / MTF & athermalization (`mtf.rs`)**: `compute_mtf` computes the 2D coherent impulse response, normalized incoherent PSF, exact PSF Strehl ratio, and tangential/sagittal MTF curves up to the incoherent cutoff $\nu_c = 1/(\lambda\,\text{F/\#})$ against the closed-form unobstructed circular-aperture diffraction limit $\text{MTF}_{\text{DL}}(u) = \frac{2}{\pi}(\arccos u - u\sqrt{1 - u^2})$ (Goodman 2017; Born & Wolf 1999). `athermalize_defocus` optimizes axial focus shift to minimize thermally induced defocus across temperature excursions.
* **Assumptions**: sequential geometric ray-tracing through smooth refractive/reflective interfaces (no stray-light ghosting or polarization birefringence); scalar Fourier optics assumes paraxial exit-pupil diffraction.

### Built-in STOP examples

* `lidar_telescope_stop_athermalization` — LiDAR optical barrel thermo-elastic STOP athermalization comparing Al 6061-T6 vs Invar-36.
* `opt_lidar_stop_athermal_adjoint` — LiDAR optical barrel athermalization optimizing STOP defocus and mass.

---

## RF waveguides & wave inverse design (`rf_waveguide_2d`, `topopt_wave`)

Two 2D frequency-domain wave study components (`omp-core/src/pde/rf.rs`, `omp-core/src/pde/rf_topopt_comps.rs`, `omp-core/src/topopt/eval_wave.rs`, `omp-core/src/topopt/comps/`) handle high-frequency electromagnetics and wave-based topology optimization. `rf_waveguide_2d` runs either standalone or wired via `domain` [Magnetic] to `topopt_wave`; `topopt_wave` follows the model-map workflow (not standalone — wire the waveguide or acoustic domain and its excitations first, then wire `topopt_wave` to the domain):

| Kind | Model-map wiring | Physics Core | Key Parameters (defaults) | Primary Outputs |
|---|---|---|---|---|
| `rf_waveguide_2d` | Standalone or `domain` [Magnetic] $\to$ `topopt_wave.waveguide` | 2D complex Helmholtz FEM + UPML + TF/SF wave ports (`pde/rf.rs`) | `width_a` (`0.02286 m`, WR-90), `length_l` (`0.06 m`), `polarization` (`TE (Ez)` / `TM (Hz)`), `mode` $m$ (`1`), `slab_eps_r` (`4.0`), `slab_mu_r` (`1.0`), `slab_sigma` (`0 S/m`), `slab_length` (`0.010 m`), `f_start`..`f_stop` (`8..12 GHz`), `n_freq` (`11`), `nx_phys` (`48`), `ny` (`12`), `pml_cells` (`10`) | $|S_{11}|$ [dB], $|S_{21}|$ [dB], $S_{21}$ phase [deg], passivity $|S_{11}|^2 + |S_{21}|^2$, cutoff $f_c$, analytic Fabry–Pérot comparison, 2D mid-band complex field |
| `topopt_wave` | `waveguide` [Magnetic] $\to$ `rf_waveguide_2d.domain` (RF) and/or `acoustic` [Acoustic] $\to$ `ac_domain.boundaries` (with wired acoustic sources/mics) | 2D complex Helmholtz UPML + Wirtinger adjoint inverse design (`topopt/eval_wave.rs`) | `problem` (`RF WR-90 Bandpass Filter`, `RF WR-90 Mode Converter (TE10->TE20)`, `RF 90-deg Dielectric Bend`, `Acoustic Reactive Muffler 2D`, `Acoustic Sound Barrier 2D`), `nx` (`28`), `ny` (`14`), `vol_frac` (`0.50`), `max_iter` (`25`) | Initial/final $|S_{21}|^2$, $|S_{11}|^2$, acoustic TL / attenuation [dB], MMA convergence history, 2D permittivity/density field & `TopOptStudyResult` |

### Governing equations & references

* **2D RF rectangular waveguide (`rf_waveguide_2d`, Jin 2014 Ch. 8–9; Gedney 1996; Pozar 2011)**: under $e^{+j\omega t}$ phasor convention, solves the stretched-coordinate Uniaxial Perfectly Matched Layer (UPML) Helmholtz equation for $\text{TE}_{m0}$ ($E_z = 0$ on PEC walls $y = 0, a$, $m \ge 1$) or $\text{TM}_m$ / TEM ($\partial_n H_z = 0$, $m \ge 0$):
  $$\nabla \cdot \left(\frac{1}{\mu_r}\tilde{\mathbf{A}}\nabla E_z\right) + k_0^2 \varepsilon_{r,\text{eff}} s_x s_y E_z = 0, \qquad f_c = \frac{m c_0}{2 a \sqrt{\varepsilon_r \mu_r}}.$$
  Total-Field / Scattered-Field (TF/SF) excitation and two-slice directional modal projection extract $(S_{11}, S_{21})$. Lossless passive discontinuities satisfy $|S_{11}|^2 + |S_{21}|^2 = 1$, and a full-height dielectric slab matches the exact analytical Fabry–Pérot transfer matrix.
* **Wave inverse design (`topopt_wave`, Sigmund & Jensen 2003; Christiansen & Sigmund 2021)**: solves $\mathbf{A}(\bar{\rho})\mathbf{u} = \mathbf{b}$ with cone density filtering, smooth Heaviside projection continuation, and MMA updates driven by exact Wirtinger adjoint sensitivities:
  $$\frac{\mathrm{d}J}{\mathrm{d}\bar{\rho}_e} = 2\,\mathrm{Re}\!\left(\boldsymbol{\lambda}^T \frac{\partial\mathbf{A}}{\partial\bar{\rho}_e}\mathbf{u}\right),$$
  targeting RF waveguide S-parameters ($|S_{21}|^2$, $|S_{11}|^2$) or 2D acoustic transmission loss $\mathrm{TL} = -10\log_{10}|t|^2$ [dB] and listener-zone attenuation.

### Built-in RF & wave inverse-design examples

* `rf_wr90_waveguide_pml_sparams` — WR-90 $\text{TE}_{10}$ S-parameter sweep from 8 to 12 GHz with a centered dielectric slab against Fabry–Pérot theory.
* `topopt_wave_inverse_design` — 2D RF waveguide and acoustic muffler wave inverse design with exact Wirtinger adjoints.
