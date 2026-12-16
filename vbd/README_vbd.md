# GPU Vertex Block Descent (`omp-vbd` / `vbd_body`)

[Root README](../README.md) · [User Manual](../omp/README.md) · [Bibliography](../BIBLIOGRAPHY.md) · [Helper Protocol](PROTOCOL.md)

`omp-vbd` is OpenMultiPhysics's standalone cross-vendor GPU/CPU Unified Vertex Block Descent (VBD / AVBD) deformable-body solver (`vbd/`), dual-licensed `MIT OR Apache-2.0`. It executes atomic-free graph-colored primal $3 \times 3$ Newton–Raphson sweeps on GPUs via **CubeCL `0.11.4`** (`wgpu` Metal / Vulkan / DX12 and `cuda`), with an in-process multi-core **Rayon CPU** fallback. Models instantiate deformable cloth sheets, soft hyperelastic tetrahedral blocks, and elastic cables/rods via `vbd_body` (`omp-core/src/vbd/`) with two-way Project Chrono rigid-body contact and friction coupling. All quantities use SI units (`m`, `kg`, `s`, `Pa`, `N`, `N·m`, `J`).

---

## Solver architecture

* **Primal Vertex Block Descent (Chen et al. 2024; Giles et al. 2025):** minimizes the implicit backward-Euler incremental potential per vertex by assembling each vertex's exact $3 \times 3$ gradient $\mathbf{g}_i$ and positive-definite Hessian block $\mathbf{H}_i$ across all incident elastic, Rayleigh-damping, and contact potentials, then solving $\mathbf{H}_i \Delta \mathbf{x}_i = -\mathbf{g}_i$ directly in closed form.
* **Atomic-free GPU graph coloring (`coloring.rs`):** partitions vertices using Welsh–Powell largest-degree-first greedy graph coloring over all element cliques (stretch edges, 4-vertex cloth dihedral hinges, 4-vertex tetrahedra, and 3-vertex cable bending triplets). Because no two vertices in the same color class share an element stencil, every GPU workgroup (64 threads) updates vertices in parallel with **zero atomic operations** during solver sweeps; a single atomic CAS pass at the end of each substep accumulates contact reaction wrenches onto coupled rigid colliders.
* **Objective stiffness-proportional damping (`damping`):** damps internal elastic deformation rates with zero artificial drag on rigid-body translation or rotation.

---

## Deformable body types and constitutive laws

| `vbd_body` choice | Protocol `kind` | Discretization & elastic energies | `dims` meaning |
|---|---|---|---|
| `Cloth Sheet` | `"cloth"` | Triangulated membrane (`nx` × `ny`) with Van Gelder (1998) edge stretch springs + Grinspun et al. (2003) / Bridson et al. (2003) **Discrete Shells** dihedral bending | `[width, height, thickness]` [m] |
| `Soft Tet Block` | `"soft_tet"` | Structured `Tet4` volumetric mesh (`nx` × `ny` × `nz`) with inversion-safe **Stable Neo-Hookean** elasticity (Smith, de Goes & Kim 2018) | `[lx, ly, lz]` [m] |
| `Cable Rod` | `"cable_rod"` | 1D segmented rod (`nx` segments) with axial stretch + 3-node discrete curvature bending | `[length, radius, axis (0=X, 1=Y, 2=Z)]` |

Boundary kinematic pins (`pin_mode`): `Two Corners` (`"two_corners"`), `Top Edge` (`"top_edge"`), `Start End` (`"start_end"`), `Both Ends` (`"both_ends"`), or `None` (`"none"`).

---

## Self-collision, friction, and two-way Chrono coupling

* **Spatial-hash self-collision & IRLS friction:** enabling `self_collision = true` activates deterministic 3D spatial hashing (Teschner et al. 2003) with cell size $2 \times \text{contact\_thickness}$ (default `contact_thickness = 0.008 m`), graph-distance-2 topological exclusion so adjacent mesh elements do not self-collide, and convex iteratively reweighted least-squares (IRLS) tangential sliding friction (Li et al. 2020) for cloth-on-cloth and rod-on-rod contact.
* **Floor half-space contact:** supports horizontal floor plane $z = \text{floor\_z}$ with Coulomb friction coefficient `friction`.
* **Two-way Chrono rigid-body contact (`coupled_bodies`):** list semicolon-separated Chrono rigid-body names (`box`, `sphere`, `cylinder`, `capsule`). On each step, `omp-vbd` advances `substeps` implicit VBD substeps with `iterations` full color sweeps per substep against dynamic collider poses and velocities, and returns world-frame reaction wrenches `[Fx, Fy, Fz, Tx, Ty, Tz]` acting **on** each collider (equal and opposite to the normal + Coulomb friction forces applied to the deformable vertices), which `VbdRt` injects back into Chrono.

---

## Component attributes and result channels (`vbd_body`)

Requires a **Transient** study.

| Attribute | Meaning | Default |
|---|---|---|
| `kind` | `Cloth Sheet`, `Soft Tet Block`, or `Cable Rod` | `Cloth Sheet` |
| `dims`, `pos` | Body dimensions [m] and world origin/center [m] | `[1, 1, 0.002]`, `[0, 0, 1]` |
| `nx`, `ny`, `nz` | Mesh subdivisions along X, Y, Z | `8`, `8`, `1` |
| `rho`, `young`, `nu` | Density [kg/m³], Young's modulus [Pa], Poisson's ratio [-] | `400`, `1e5`, `0.3` |
| `bending`, `damping` | Flexural rigidity [N·m], objective Rayleigh damping [s] | `1e-3`, `0.002` |
| `substeps`, `iterations` | Implicit VBD substeps per step, color sweeps per substep | `4`, `10` |
| `pin_mode` | Kinematic boundary pin configuration | `Two Corners` |
| `friction`, `floor_z` | Floor Coulomb friction [-], floor elevation [m] | `0.3`, `0.0` |
| `self_collision`, `contact_thickness` | Enable spatial-hash self-collision, clearance diameter [m] | `false`, `0.008` |
| `coupled_bodies` | Semicolon-separated Chrono rigid-body collider names | `""` |
| `backend` | `Auto (GPU)`, `GPU`, or `CPU` | `Auto (GPU)` |

* **Result channels:** `vertex_count` [-], `kinetic_energy` [J], `elastic_energy` [J], `com_x`, `com_y`, `com_z` [m], `max_disp` [m], `rigid_fx`, `rigid_fy`, `rigid_fz` [N].
* **3D visualization:** live deformed vertex positions and displacement magnitudes $\|\mathbf{x} - \mathbf{x}_0\|$ stream via `get_positions` for 3D rendering and scalar displacement coloring.

---

## Standalone helper CLI, protocol, and self-test

`omp-vbd` is searched in `OMP_VBD_DIR`, `lib/vbd/`, package roots, and `target/{release,debug}`. Without flags, it serves the stdin/stdout JSON-line protocol (`hello`, `devices`, `init`, `step`, `state`, `get_positions`, `quit`) documented in [PROTOCOL.md](PROTOCOL.md).

```bash
# List available CubeCL runtimes and GPU/compute devices
omp-vbd --info

# Run analytical checks plus GPU/CPU cloth drape and soft-cube bounce verification
omp-vbd --selftest
omp-vbd --selftest --require-device   # Fail if no GPU compute device is found
```

---

## Examples

* `vbd_cloth_drape_contact` — $0.80 \times 0.80\text{ m}$ woven cloth sheet draping over a fixed Chrono rigid sphere, verifying free-fall touchdown time ($t_{\text{hit}} = 0.090\text{ s}$) and full static weight transfer (`rigid_fz = -m g = -5.023 N`).
* `vbd_soft_block_pinch_carry` — Stable Neo-Hookean `Soft Tet Block` pinched and lifted vertically between two rigid gripper jaws via two-way contact friction.
* `vbd_cable_piling_self_contact` — Elastic `Cable Rod` piling onto a floor with 3D spatial-hash self-collision and IRLS friction.
* `vbd_cable_bundle_friction` — Multi-strand elastic cable bundle pushed across a frictional floor.
