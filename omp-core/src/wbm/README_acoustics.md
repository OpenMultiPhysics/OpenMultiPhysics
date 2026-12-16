# Acoustics, Vibroacoustics, Audio Synthesis & Psychoacoustics

[OpenMultiPhysics](../../../README.md) · [Engine & Modeling Reference](../../README.md) · [Bibliography](../../../BIBLIOGRAPHY.md) · [WBM Crate Reference](../../../wbm/README.md)

OpenMultiPhysics spans five acoustic and vibroacoustic modeling layers plus audio playback and psychoacoustic evaluation:

1. **Wave Based Method (WBM) in OMP (`wbm_acoustics`, `ac_*`)** — 2D/3D steady-state interior and exterior radiation/scattering, hybrid FE–WB near fields, multi-level obstacles, and CFD rotor tone scattering (full solver formulation in [`wbm/README.md`](../../../wbm/README.md)).
2. **1D Duct Acoustics & Rayleigh Radiation (`omp-core/src/acoustics1d/`, `duct_*`, `rayl_radiator`)** — plane-wave transfer-matrix method (TMM) with mean flow, Kirchhoff and Zwikker–Kosten / Stinson thermoviscous losses, baffled-surface Rayleigh radiation with optional two-way modal fluid loading, plus airfoil self-noise (`bpm.rs`) and nonlinear Klippel transducers (`transducer.rs`).
3. **Two-Way Modal–FE Vibroacoustic Cavity (`vibroacoustic_cavity`)** — coupled structural-mode / P1–P2 tetrahedral acoustic-cavity eigenmodes and harmonic frequency response.
4. **Audio Synthesis (`omp-core/src/acoustics/audio.rs`, Audio tab, `omp-cli audio`)** — band-limited time-signal playback, rotor tone synthesis, minimum-phase filter excitation of spectra, optional realism synthesis, and WAV export.
5. **Psychoacoustics, NVH DSP & Binaural HRTF (`omp-core/src/acoustics/psychoacoustics.rs`)** — ISO 532-1 Zwicker loudness, DIN 45692 sharpness, roughness, fluctuation strength, tonality, 14 CFR Part 36 EPNL, tachometric order tracking, PWM sidebands, Welch FRF, and KEMAR binaural spatialization with Doppler.

---

## 1. Wave Based Method (WBM) inside OpenMultiPhysics (`wbm_acoustics`, `ac_*`)

See [`wbm/README.md`](../../../wbm/README.md) for the mathematical formulation of Trefftz wave functions, truncation rules, multi-level expansions, and hybrid FE–WB coupling. Inside OpenMultiPhysics (`omp-core/src/wbm/link.rs`, `map_model.rs`), the **Acoustics (WBM)** component (`wbm_acoustics`) runs after the Chrono or CFD study in four modes (`mode`):

* **Radiation of the connected body (rigid or FE solid):** Fourier-transforms translational and angular velocities (or FE surface velocities) from a **Transient** study over `[t_from, t_end]` (`Rectangular` or `Hann` window) and solves exterior hybrid FE–WB radiation at `n_freq` frequencies across `[f_min, f_max]`.
* **Acoustic model built on the map:** Wires `ac_*` components to an **Acoustic Fluid Domain** (`ac_domain`, connected to `wbm_acoustics.model`):
  * `ac_domain` — 2D or 3D fluid (`c`, `rho`, loss factor `eta`), region `Unbounded`, `Bounded (cavity)` (bound Geometry Asset or wired `ac_block` subdomains), or `Unbounded with FE near field` (3D hybrid FE–WB), automatic/sector partitioning, single or multi-level expansions.
  * `ac_obstacle`, `ac_block`, `ac_wall` — scattering bodies, convex cavity subdomains, and boundary conditions (`Rigid`, `Sound-soft`, `Impedance`, `Normal velocity`, `Absorbing (ρc)`). Excitations (`vn`, `strength`, `amp`) can be constant, Fourier-transformed time functions, or Fourier-transformed **Study output channels** (`Component | channel`).
  * `ac_baffle` (semi-unbounded image plane, optional 2D slit), `ac_level` (extra multi-level expansion), `ac_source` (monopole), `ac_plane_wave`, `ac_mic` (field evaluation points).
  * **CFD rotor coupling:** Wiring a `cfd_rotor`'s `acoustic` interface to `ac_domain.boundaries` solves the WBM model directly at the rotor's blade-passing harmonics within `[f_min, f_max]`, scattering the compact FW-H tones around obstacles and baffles.
* **WBM example model / WBM model file (JSON):** Sweeps any built-in `wbm` benchmark or JSON file directly.
* **Outputs:** Microphone SPL spectra, radiated sound power, and complex 2D/3D cut-plane and boundary pressure fields (`FieldResult`) for the Fields viewer.
* **Examples:** `wbm_cylinder_boundary_conditions_cases`, `wbm_duct_end_rigid_soft_cases`, `wbm_example_models_cases`, `wbm_pulsating_sphere_transient_sources_cases`, `wbm_plane_wave_cylinder_transient_sources_cases`, `wbm_monopole_transient_sources_cases`, `wbm_baffle_piston_transient_sources_cases`, `cfd_propeller`.

---

## 2. 1D duct acoustics & Rayleigh radiation (`omp-core/src/acoustics1d/`)

### Plane-wave transfer-matrix method (`duct_*`, `tmm.rs`, `lns.rs`)

Components of kind `duct_*` wire `in` $\to$ `out` (domain `Duct`) into a self-contained chain between `duct_source` and `duct_end` (no Chrono system required) and run in the **Steady State** frequency-sweep study, reporting **Transmission Loss (TL)** (always anechoic both ends), **Insertion Loss (IL)** (using source impedance $Z_s$ and termination $Z_L$), **Noise Reduction (NR)**, and input impedance.

Every element is a complex $2\times 2$ transfer matrix $[p;\,Q]_{\text{in}} = \mathbf{T}[p;\,Q]_{\text{out}}$ (harmonic $e^{j\omega t}$, plane wave $e^{-jkx}$, Munjal 2014):

| Component | Kind | Model details |
|---|---|---|
| Duct Source | `duct_source` | Sets ideal-gas air state ($T$, $p_0$, Sutherland viscosity), inlet mean-flow Mach number $M < 0.9$ (incompressible mean volume flow along chain), and source impedance (`Anechoic`, `Constant pressure`, `Constant velocity`, or custom $\zeta = Z_s S / (\rho c)$). |
| Duct (straight pipe) | `duct_pipe` | Circular (`d`), rectangular (`w`, `h`), or parallel-plate slit (`w`, `h`) of length `len` with convected plane-wave matrix $e^{-jMkL/(1-M^2)}\begin{bmatrix}\cos k_c L & jZ_c \sin k_c L \\ j\sin(k_c L)/Z_c & \cos k_c L\end{bmatrix}$, $k_c = k/(1 - M^2)$. Valid below first cross-mode cut-on. |
| Duct Area Change | `duct_transition` | Abrupt (`len = 0`: continuity of perturbation mass flux and stagnation enthalpy with mean flow) or conical (`len > 0`: 24-segment staircase). |
| Expansion Chamber | `duct_chamber` | Circular chamber (`d_in`, `d_c`, `d_out`, `len`) with non-overlapping extended inlet/outlet tubes (`ext_in`, `ext_out`, Munjal) creating annular quarter-wave side branches peaking at $f = c/(4 L_{\text{ext}})$. |
| Helmholtz Resonator | `duct_helmholtz` | Shunt admittance $Y = (R + j\omega\rho l_{\text{eff}}/S_n + \rho c^2/(j\omega V))^{-1}$, $l_{\text{eff}} = l + \varepsilon a$ (`end_corr`), optional Ingard (1953) viscous neck resistance $R = \sqrt{2\omega\rho\mu}/S_n \cdot (l/a + 2)$. |
| Side Tube | `duct_stub` | Closed quarter-wave branch ($Y = \tanh(jkL)/Z_c$) or open flanged branch with optional `end_corr`. |
| Perforated Tube in a Cavity | `duct_perforated` | Concentric perforated inner tube in a closed cavity (Sullivan & Crocker 1978), wall impedance $\zeta = [0.006 + jk(t_w + 0.75 d_h)]/\sigma$ (or custom), integrated exactly via matrix exponential (mean flow ignored inside element). |
| Duct Termination | `duct_end` | `Anechoic`, `Flanged open end` (exact Rayleigh piston impedance), `Unflanged open end` (Levine–Schwinger 1948 / Norris–Sheng 1989 fit valid to $ka \approx 3.8$), `Closed`, `Pressure release`, or custom impedance $\zeta$. |

**Thermoviscous wall losses (`losses`, `lns.rs`):**
* `None`: lossless $k = \omega/c$, $Z_c = \rho c$.
* `Kirchhoff (wide duct)`: boundary-layer attenuation $\alpha = (r_h c)^{-1}\sqrt{\nu\omega/2}\,[1 + (\gamma - 1)/\sqrt{\text{Pr}}]$, $k = \omega/c + \alpha(1 - j)$.
* `LNS (narrow duct, Zwikker-Kosten / Stinson)`: low-reduced-frequency linearized Navier–Stokes (Zwikker & Kosten 1949; Stinson 1991) computing complex effective density $\rho_{\text{eff}} = \rho_0/(1 - F_v)$ and bulk modulus $K_{\text{eff}} = \gamma p_0/(1 + (\gamma - 1)F_t)$ via exact Bessel $2J_1(\lambda)/(\lambda J_0(\lambda))$ (circular/rectangular via hydraulic radius) or $\tanh(\lambda)/\lambda$ (parallel-plate slit), capturing the transition from Poiseuille/isothermal narrow tubes to Kirchhoff wide ducts.

### Rayleigh integral radiator (`rayl_radiator`, `rayleigh.rs`)

Computes half-space sound pressure $p(\mathbf{x}) = (j\omega\rho/2\pi)\int_S v_n(\mathbf{x}')e^{-jkR}/R\,dS'$, radiated sound power $W$, and radiation efficiency $\sigma$ for a surface in an infinite rigid baffle (Rayleigh 1877; Fahy & Gardonio 2007, ch. 5):

* **Velocity sources (`source`):** Analytic `Baffled circular piston` ($\sigma = 1 - 2J_1(2ka)/(2ka)$), analytic `Simply supported plate mode (m, n)`, or `FE surface of the connected part` (wired via `body` to a Chrono FE solid/shell; uses frequency-response velocities or Fourier-transformed transient velocities). Mesh triangles should be $\lesssim \lambda/6$.
* **Two-way modal fluid loading (`fluid_loading = true`, Modal study on FE surface):** Assembles the symmetric panel radiation impedance matrix $Z_{ij} = (j\omega\rho/2\pi)\iint e^{-jkR}/R\,dS\,dS'$ (closed-form singular self-integral + Strang–Fix interior quadrature) projected onto the in-vacuo structural modes ($\mathbf{Z}^\varphi = \Phi^T \mathbf{Z} \Phi$), solving $[m_n(\omega_n^2(1+j\eta) - \omega^2)\delta_{mn} + j\omega Z^\varphi_{mn}]q_n = F_m$ for wet natural frequencies (added mass) and radiation-damped point-force response.

### Additional acoustic library modules (`bpm.rs`, `transducer.rs`)

* **Airfoil broadband self-noise (`omp-core/src/acoustics1d/bpm.rs`):** Brooks–Pope–Marcolini semi-empirical model (NASA RP-1218, 1989) across 28 ANSI S1.11 1/3-octave bands (25 Hz–12.5 kHz): pressure/suction/separated turbulent trailing-edge noise, laminar boundary-layer vortex shedding (with `Untripped`/`LightTrip`/`HeavyTrip`), trailing-edge bluntness shedding, and rounded/square blade-tip vortex noise, feeding directly into ISO 532-1 loudness and 14 CFR Part 36 EPNL.
* **Nonlinear electro-dynamic transducer (`omp-core/src/acoustics1d/transducer.rs`):** Klippel (2006) nonlinear loudspeaker / micro-speaker / LRA ODEs with polynomial $Bl(x)$, $K_{ms}(x)$, and $L_e(x, i)$ (exact co-energy reluctance force), passive 2-element Beranek time-domain and exact Rayleigh frequency-domain radiation coupling, THD/IMD distortion, piston polar directivity, and psychoacoustic/binaural rendering.

**Examples:** `ac1d_expansion_chamber_tl`, `ac1d_duct_terminations_input_impedance`, `ac1d_area_change_chamber_source_impedances`, `ac1d_side_branch_resonators`, `ac1d_extended_tube_perforated_silencers`, `ac1d_narrow_tube_lns_losses`, `ac1d_rectangular_duct_viscothermal_losses_cases`, `ac1d_conical_transition_viscothermal_losses_cases`, `ac1d_stub_chamber_viscothermal_losses`, `ac1d_open_flanged_side_tube_cases`, `ac1d_baffled_radiation`, `rayl_fe_shell_plate_radiation`.

---

## 3. Two-way modal–FE vibroacoustic cavity (`vibroacoustic_cavity`)

The **Vibroacoustic Cavity (two-way)** component (`omp-core/src/pde/vibroacoustic_cavity.rs`, `vibroacoustic.rs`) couples a rectangular fluid cavity `origin + [0, lx] × [0, ly] × [0, lz]` meshed with `P1 (Tet4)` (~10 elements/$\lambda$) or `P2 (Tet10)` (~4 elements/$\lambda$) tetrahedra (up to 300 000 cells) to the in-vacuo modes of a Chrono FE shell or solid part wired to `body` (whose wetted surface lies on the selected `face`: `z max`, `z min`, `x min`, `x max`, `y min`, `y max`). Runs in the **Modal** study:

* **Coupled eigenmodes (rigid walls):** Builds the interface coupling matrix $C_{nj} = \int_\Gamma \phi_n N_j\,d\Gamma$ and solves the symmetric modal–modal coupled eigenproblem (`n_cavity_modes` plus optional residual flexibility `residual` of truncated cavity modes), reporting in-vacuo structural frequencies, rigid-cavity frequencies, coupled natural frequencies (`coupled f n`), and structural kinetic energy share (`structural fraction n`) — capturing both trapped-air stiffening of breathing modes and fluid added mass.
* **Monolithic frequency response (`excitation`):** Optionally sweeps `[f_min, f_max]` (`Linear` or `Logarithmic`) under a `Point force on the structure` or a `Point source in the cavity (volume velocity)`, supporting structural loss factor `eta` and rigid or locally reacting impedance walls ($p = \zeta \rho c v_n$) on the five non-interface faces. Reports probe SPL (`SPL at probe n`), pressure, drive-point velocity, and an interface power balance (input, structural dissipation, interface power, wall absorption, energy-balance error metric).
* **Examples:** `vac_plate_cavity` (Dowell plate–cavity benchmark), `vac_plate_cavity_walls_elements_cases`, `vac_plate_cavity_x_min_point_source_cases`.

---

## 4. Audio from acoustic results (`omp-core/src/acoustics/audio.rs`)

Every run with acoustics can be auditioned in the **Audio** tab or rendered headlessly via CLI:

```text
omp-cli audio <saved.ompr | demo | model.json> [out_dir] [--source TEXT] [--seconds S]
  [--speed X] [--from T] [--excitation impulse|white|pink|sweep|harmonic] [--f0 HZ] [--rate HZ]
  [--calibrated PA] [--dry] [--variation PCT] [--noise-db DB] [--room PCT]
```

*(Omit `out_dir` to list available acoustic sources.)*

* **Time signals:** Gas-network pressures (microphone sound pressure, pipe probes/ends, cylinder and plenum pressures) record at every study step when finer than the output interval (e.g., 50 kHz for engine examples); other pressure channels record at the output interval. Signals are band-limited resampled (windowed sinc) to 22–96 kHz with adjustable playback speed (slow motion shifts pitch so detonation waves become audible), start-time skip, high-pass filter, and normalized ($-1\text{ dBFS}$) or calibrated (`--calibrated PA`) scaling. Short periodic runs extend seamlessly by concatenating autocorrelation-matched **whole cycles** from the steady tail; non-periodic transients play once. Microphones represent radiated sound; internal duct/volume pressures are labeled as internal.
* **Rotor tones:** A `cfd_rotor` with a microphone synthesizes one continuous-phase track (*sound pressure, tonal noise (steady loading + thickness, no broadband)*) across blade-passing harmonics up to 20 kHz directly from the CFD exchange loads and shaft speed, smoothly tracking RPM ramps (no synthesized broadband flow noise is added by Realism).
* **Realism:** Simulation signals contain deterministic pulsation up to the grid cutoff ($\approx c/(10\Delta x)$, shown per source). With *Realism* on (default; `--dry` disables), audio synthesis adds labeled cycle-to-cycle variation (default 3%), envelope-modulated turbulent flow noise (250 Hz–4 kHz, default $-12\text{ dB}$ re signal), and small-room reflections (default 20%); harmonic tones of frequency responses receive gentle fundamental wander and cycle variation.
* **Frequency responses:** Acoustic magnitude spectra (gas-network / WBM SPL, TL, sound power) convert into minimum-phase filters (real cepstrum, or complex phase when present) excited by an `impulse`, `white`/`pink` noise, exponential sine `sweep`, or `harmonic` tone (`--f0`).
* **Playback & export:** Plays via system tools (`afplay` on macOS; `pw-play`/`paplay`/`aplay`/`ffplay` on Linux; .NET SoundPlayer on Windows — zero linked audio dependencies) and writes 16-bit PCM WAV files individually or per case.

---

## 5. Psychoacoustics, NVH DSP & binaural HRTF (`omp-core/src/acoustics/psychoacoustics.rs`)

Pure-Rust acoustic post-processing and sound-quality library (built on `num_complex::Complex64`, reference $p_0 = 20\ \mu\text{Pa}$):

* **Spectral & time–frequency DSP:** Arbitrary-length $O(N\log N)$ `fft`/`ifft`/`rfft`/`irfft` (radix-2 Cooley–Tukey + Bluestein chirp-Z); `Rectangular`, `Hann`, `Hamming`, `BlackmanHarris`, `FlatTop`, and `Kaiser` windows with exact coherent gain and ENBW; STFT spectrograms (`compute_stft`); IEC 61672-1 A/B/C/Z weightings (`weighting_db`, `equivalent_level`); and ANSI S1.11 / IEC 61260-1 1/1- and 1/3-octave band spectra (`octave_band_spectrum`, `third_octave_spectrum`) via ENBW-matched 6th-order Chebyshev bandpass filters.
* **ISO 532-1 / DIN 45631 Zwicker loudness:** Stationary loudness (`zwicker_loudness`, `zwicker_loudness_from_bands`) for `Free` and `Diffuse` fields with `sone_to_phon` / `phon_to_sone` (tables from Zwicker et al., *J. Acoust. Soc. Jpn. (E)* 12(1), 1991), plus time-varying loudness (`loudness_time_varying`, 2 ms frames, post-masking temporal decay $\tau_1 = 2\text{ ms}$, $\tau_2 = 75\text{ ms}$) producing $N(t)$, $N_5$, $N_{50}$, and $N_{\max}$.
* **Sound-quality & annoyance metrics:**
  * **Sharpness** (`sharpness`, DIN 45692 / Bismarck, in acum).
  * **Roughness** (`roughness`, Daniel & Weber 1997, in asper; 47 overlapping 1-Bark bands, 70 Hz modulation filter, $i \pm 2$ cross-correlation).
  * **Fluctuation strength** (`fluctuation_strength`, Fastl & Zwicker, in vacil; 4 Hz modulation weighting).
  * **Tonality** (`analyze_tonality`): ECMA-74 Tone-to-Noise Ratio (TNR) and Prominence Ratio (PR), tonal audibility $\Delta L_{ta}$ with a user-supplied `TonalAdjustmentRule` ($K_T$ rule, no proprietary table embedded), and Aures / ECMA-418-2 tonality (`tu`).
  * **EPNL** (`compute_epnl`, `compute_epnl_from_frames`): 14 CFR Part 36 Appendix A Effective Perceived Noise Level (EPNdB) with Table A36-3 Noy lookup, PNL, 10-step tone correction $C(k) \to \text{PNLT}$, and 10 dB-down duration correction $D$ (engineering evaluation metric; not a regulatory certification verdict).
* **NVH & rotating machinery:** Tachometric order tracking (`order_tracking`, `order_tracking_from_phase`) with constant-angle cubic Lagrange resampling, Campbell RPM–order maps, and order cuts; electric-drive PWM sideband analyzer (`pwm_sideband_analysis`) at $m f_{\text{sw}} \pm n f_e$; Welch averaged $H_1$/$H_2$ FRF and ordinary coherence $\gamma^2$ (`compute_frf`).
* **Binaural HRTF & Doppler spatialization:** `HrtfModel::SphericalKemar` (Woodworth–Schlosberg ITD, Brown & Duda 1998 spherical head-shadow IIR filter, elevation pinna/concha/front-back cues), custom CSV/JSON `HrirTable` loader with spherical bilinear interpolation, retarded-time Doppler, $1/r$ geometric spreading, ISO 9613-1 atmospheric absorption, stereo moving-source/trajectory rendering (`render_binaural_moving_source`, `render_binaural_trajectory`), and 16-bit stereo PCM WAV export (`write_stereo_wav`).
