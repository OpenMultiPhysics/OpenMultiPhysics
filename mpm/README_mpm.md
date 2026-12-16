# GPU Material Point Method (`omp-mpm` / `mpm_domain`)

[Root README](../README.md) · [User Manual](../omp/README.md) · [Bibliography](../BIBLIOGRAPHY.md) · [Helper Protocol](PROTOCOL.md)

`omp-mpm` is OpenMultiPhysics's pure-Rust 3D Moving Least Squares Material Point Method (MLS-MPM / APIC) continuum and granular solver (`mpm/`), dual-licensed `MIT OR Apache-2.0`. It accelerates particle-to-grid (P2G), grid momentum solve, and grid-to-particle (G2P) updates across GPU vendors via **CubeCL `0.11.4`** (`wgpu` Metal / Vulkan / DX12 and `cuda`), with an automatic exact `f64` **Rayon CPU** reference fallback. Models access the engine through the `mpm_domain` component (`omp-core/src/mpm/`) with full two-way Project Chrono rigid-body coupling. All quantities use SI units (`m`, `kg`, `s`, `Pa`, `N`, `N·m`, `J`, `deg` where noted).

---

## Formulation and numerical methods

* **MLS-MPM / APIC transfer** (Hu et al. 2018): quadratic B-spline weights on a uniform Eulerian background grid of spacing $\Delta x$, storing per-particle position $\mathbf{x}_p$, velocity $\mathbf{v}_p$, deformation gradient $\mathbf{F}_p$, and APIC affine velocity matrix $\mathbf{C}_p$. Preserves both linear and angular momentum during P2G/G2P transfers without PIC numerical dissipation or FLIP ringing.
* **3×3 SVD:** branch-minimized polar/SVD factorization (McAdams et al. 2011) executed in both the `f64` CPU engine and GPU kernels.
* **Time integration (`solver_mode`):**
  * **Explicit (`"explicit"`, default):** CFL-limited sub-stepping controlled by `cfl` (default `0.4`) against elastic wave speed and particle velocity.
  * **Implicit (`"implicit"`):** linearized backward-Euler grid momentum solve $(\mathbf{M} + \Delta t^2 \alpha \mathbf{K})\mathbf{v}^{n+1} = \mathbf{M}\mathbf{v}^*$ using matrix-free Jacobi-PCG on CPU and damped Jacobi / matrix-free iterations on GPU, where $\mathbf{K}$ is a rotationally invariant Q1 symmetric strain-rate stiffness operator with orthogonal hourglass stabilization whose nullspace contains all rigid translations and rotations ($\mathbf{v} = \mathbf{v}_0 + \boldsymbol{\omega} \times \mathbf{r}$). Stabilizes stiff elastomers at larger time steps while preserving linear and angular momentum.

---

## Constitutive material models

| `mpm_domain` choice | Protocol `material` | Constitutive law & reference | Key parameters |
|---|---|---|---|
| `Sand (Drucker-Prager)` | `"sand"` | Hencky log-strain elastoplastic Drucker–Prager yield cone projection (Klar et al. 2016) | `rho`, `young`, `nu`, `friction_angle` ($\phi$ [deg]) |
| `Snow (Compaction)` | `"snow"` | Fixed-corotated elasticity with singular-value compression/stretch clamping and exponential compaction hardening (Stomakhin et al. 2013) | `rho`, `young`, `nu`, `hardening` ($\xi$) |
| `Soft Solid (Neo-Hookean)` | `"soft_solid"` | Compressible Neo-Hookean hyperelastic solid (Bonet & Wood 1997; Hu et al. 2018) | `rho`, `young`, `nu` |
| `Viscous Continuum` | `"viscous"` | Weakly-compressible Tait equation of state + Newtonian deviatoric viscous shear stress (Hu et al. 2018) | `rho`, `young`, `nu`, `viscosity` ($\mu$ [Pa·s]) |

Domain boundary friction (`wall_friction`): values $\ge 0$ set explicit Coulomb friction on all six walls of `[box_min, box_max]`; `< 0` (default `-1.0`) auto-selects $\tan\phi$ for Sand, `0.2` for Snow, and `0.0` for Soft Solid and Viscous Continuum.

---

## Two-way Chrono rigid-body and `SparseVoxelSdf` coupling

Listing semicolon-separated Chrono rigid-body component names in `coupled_bodies` enables bidirectional momentum-exchange coupling on every study step:

* **Analytic SDF primitives:** `"box"`, `"sphere"`, `"cylinder"`, `"ellipsoid"`, and `"plane"` bodies evaluate exact body-local signed distance and surface normals directly on the Eulerian grid.
* **Arbitrary triangle-mesh CAD/STL bodies (`SparseVoxelSdf`):** rigid bodies with bound CAD or triangle meshes (`TriSurf`) are voxelized once at assembly using `omp::hydroelastic::sdf::SparseVoxelSdf` into a regular body-local `MeshSdfGrid` (`mesh_sdfs` in `init`), sampled by trilinear interpolation on the grid during each substep (`kind: "mesh_sdf"`).
* **Action–reaction closure:** grid nodes penetrating a rigid collider ($\phi < 0$) apply Coulomb contact friction with the collider's surface velocity $\mathbf{v}_b + \boldsymbol{\omega}_b \times \mathbf{r}$; the equal-and-opposite impulse integrated over all substeps is returned as step-averaged world force $\mathbf{F}$ [N] and torque $\mathbf{T}$ [N·m] (`wrenches`) and applied onto the Chrono rigid body.

---

## Component attributes and result channels (`mpm_domain`)

Requires a **Transient** study.

| Attribute | Meaning | Default |
|---|---|---|
| `material` | Constitutive model preset | `Sand (Drucker-Prager)` |
| `box_min`, `box_max` | Eulerian domain bounding box [m] | `[0, 0, 0]`, `[1, 1, 0.8]` |
| `dx` | Grid cell spacing $\Delta x$ [m] | `0.04` |
| `seed_min`, `seed_max` | Initial particle seeding box [m] | `[0.35, 0.35, 0]`, `[0.65, 0.65, 0.30]` |
| `init_vel` | Initial particle velocity [m/s] | `[0, 0, 0]` |
| `rho`, `young`, `nu` | Rest density [kg/m³], Young's modulus [Pa], Poisson's ratio [-] | `1800`, `5e5`, `0.25` |
| `friction_angle`, `hardening`, `viscosity` | Sand $\phi$ [deg], Snow $\xi$ [-], Viscous $\mu$ [Pa·s] | `30`, `10`, `1.0` |
| `wall_friction` | Domain wall Coulomb friction (`-1` = material default) | `-1.0` |
| `ppc`, `cfl` | Particles per cell, CFL stability factor | `8`, `0.4` |
| `coupled_bodies` | Semicolon-separated Chrono rigid body names | `""` |
| `solver_mode` | `Explicit` or `Implicit` grid momentum solve | `Explicit` |
| `backend` | `Auto (GPU)`, `GPU`, or `CPU` | `Auto (GPU)` |

* **Result channels:** `particle_count` [-], `total_mass` [kg], `kinetic_energy` [J], `com_x`, `com_y`, `com_z` [m], `max_speed` [m/s], `rigid_fx`, `rigid_fy`, `rigid_fz` [N].
* **3D visualization:** live particle coordinates are streamed via `get_particles` (deterministically downsampled to at most 20 000 particles per domain in snapshots).

---

## Standalone helper CLI, protocol, and verification

`omp-mpm` is discovered automatically from `OMP_MPM_DIR`, `lib/mpm/`, package roots, and `target/{release,debug}`. When invoked without flags, it runs the UTF-8 JSON-line stdin/stdout co-simulation loop (`hello`, `init`, `step`, `particles`, `get_particles`, `quit`) documented in [PROTOCOL.md](PROTOCOL.md).

```bash
# Inspect CubeCL runtimes (wgpu / cuda) and enumerated GPU devices
omp-mpm --info

# Run 3D Drucker-Prager sand-column slump verification on CPU and all GPU devices
omp-mpm --selftest
omp-mpm --selftest --require-device   # Fail if no GPU compute device is found
```

### Built-in verification and benchmarks

* **`--selftest`:** simulates a $0.28\text{ m}$ cube of Drucker–Prager sand ($\phi = 30^\circ$, $\Delta x = 0.04\text{ m}$, `ppc = 8`) slumping for $0.25\text{ s}$ on both the `f64` Rayon CPU reference and every enumerated CubeCL GPU device, checking relative mass conservation ($< 10^{-12}$ on CPU), physical angle of repose ($15^\circ\text{–}48^\circ$), and GPU/CPU consistency.
* **Unit tests (`mpm/src/lib.rs`):** verify 3×3 SVD orthogonality and reconstruction ($< 10^{-12}$), P2G and total mass conservation ($< 10^{-12}$), free-fall linear momentum conservation ($< 10^{-12}$) and parabola trajectory, APIC rigid-spin angular momentum and rotational kinetic energy conservation, and Neo-Hookean elastic rebound.

---

## Examples

* `mpm_granular_sand_slump` — Drucker–Prager granular sand column slump and two-way rigid sphere impact.
* `mpm_bucket_mesh_excavation` — Curved watertight excavator bucket blade (`SparseVoxelSdf` mesh SDF) digging through Drucker–Prager sand, verifying horizontal digging draft and vertical scoop reaction.
* `mpm_snowball_impact` — Compaction-hardening elastoplastic snowball impacting a rigid wall.
* `mpm_granular_hopper_repose` — Granular sand hopper discharge and angle-of-repose benchmark.
* `robot_quadruped_soft_soil` — 12-DOF quadruped robot standing and stepping on two-way coupled MPM granular sand.
