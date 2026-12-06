# `omp-lbm` helper protocol (version 3)

OpenMultiPhysics runs its lattice Boltzmann engine (`omp-lbm`, Rust + CubeCL `0.11.4`, MIT license) as a separate helper executable driven step by step over binary-safe pipes. A single `omp-lbm` executable replaces the four compile-time FluidX3D variant binaries of Protocol v2 (`omp/cfd/PROTOCOL.md`): the lattice (`D2Q9`, `D3Q19`, `D3Q27`), precision (`FP32`, `FP16S`), thermal lattice (`D2Q5`/`D3Q7`), LES subgrid model, free surface, particles, runtime (`wgpu` / `cuda`), and multi-GPU / intra-GPU domain decomposition are configured dynamically at `INIT`.

Protocol v3 is a **strict backward-compatible superset of Protocol v2**: every v2 command, argument order, unit convention, and reply payload works identically, so unmodified v2 clients (`omp/src/cfd/*.rs`) operate unchanged until Phase 8 exposes v3 features.

All quantities use the SRT collision operator (TRT was evaluated across every CFD validation model and rejected; see the v2 evaluation notes in `omp/cfd/PROTOCOL.md`: at $\tau \approx 0.93$, TRT moved natural convection from $+6\%$ to $+9\%$ above Morgan's correlation and fan thrust from $-0.6\%$ to $-5.9\%$, with identical stability and conduction). The client warns in the run log above $\tau = 1.2$.

**OMP Physics Conventions and Alterations (preserved from v2):**
1. **Galilean-invariant momentum exchange** (Wen et al., *JCP* 266, 2014): summed over links of solid cells (`TYPE_S`) to fluid/equilibrium cells with the moving-wall term $\mathbf{c}_i(2\tilde{f}_i^{\text{in}} - d_i) - \mathbf{u}_w d_i$.
2. **Pure Boussinesq buoyancy**: thermal runs apply $-\mathbf{f} \cdot \beta \cdot (T - 1)$ only (without the $\mathbf{f} \cdot 1$ hydrostatic weight that would drain fluid through open far-field faces).
3. **Thermal moving-wall bounce-back**: fluid cells loading temperature DDFs from a moving solid add $T_w (\mathbf{c}_i \cdot \mathbf{u}_w)$, where $T_w$ is the receiving fluid cell's temperature as of the last field update (`update_fields()` before each re-voxelization block).
4. **DDF access and cache invalidation**: `RESTORE` resets time step parities and invalidates any cached macroscopic field state across all sub-domains.
5. **Factor-of-2 thermal diffusivity convention**: D2Q5 and D3Q7 temperature lattices have speed of sound squared $c_{s,T}^2 = \frac{1}{4}$ and relax with $\tau_T = 2\,\alpha_{\text{arg}} + \frac{1}{2}$, so their effective diffusivity is $\alpha_{\text{eff}} = c_{s,T}^2(\tau_T - \frac{1}{2}) = \alpha_{\text{arg}}/2$. Clients therefore pass `alpha = 2 * alpha_lat` to `INIT`, matching Protocol v2 (`omp/src/cfd/link.rs:1561`).

---

## Transport

* Commands are read from **stdin** (binary mode on Windows) as single UTF-8 lines with space-separated tokens ending in `\n` (trailing `\r` stripped). Selected commands are immediately followed by a raw little-endian `float32` binary payload.
* Protocol replies are written to **stdout** (binary mode, flushed after every `@@OMP END` or `@@OMP ERR` line). All diagnostic/console logs go to **stderr**.
* Every protocol line starts with `@@OMP ` and ends with `\n`. Binary payloads immediately follow the reply line announcing their byte count.
* Every command receives exactly one reply block ending with `@@OMP END`, or a single `@@OMP ERR <message>` line.
* **All quantities are in lattice units** ($\Delta x = 1$, $\Delta t = 1$, $\rho_0 = 1$, $T_0 = 1$). Coordinates are **cell coordinates** of the global box $[0, N_x] \times [0, N_y] \times [0, N_z]$: cell $(x, y, z)$ spans $[x, x+1) \times [y, y+1) \times [z, z+1)$ with center $(x + 0.5, y + 0.5, z + 0.5)$ (2D: $N_z = 1$, $z = 0.5$).

---

## Commands

### `HELLO`
Reports engine identity, protocol version, compiled/available runtimes, supported lattices/precisions, and all capability flags (strict superset of v2):
```
@@OMP HELLO proto=3 engine=omp-lbm/<version> runtimes=<wgpu[,cuda]> lattices=D2Q9,D3Q19,D3Q27 fp=FP32,FP16S fs=1 part=1 mgpu=1 volume=1 ibm=2 gforce=1 species=1 react=1 heat=2 ibmp=1 save=1
@@OMP END
```
* `runtimes`: comma-separated list of operational backends on this host (`wgpu` always present; `cuda` appended when the CUDA driver/NVRTC libraries load successfully).
* `fs=1`: free-surface VOF commands (`FILL`, `SURFTENS`, `FS` reply, `phi` plane in `FIELD`/`VOLUME`). (`CONTACT` is not included in v3.0.)
* `part=1`: Lagrangian particle commands (`PSEED`, `PREMOVE`, `PART` reply).
* `mgpu=1`: multi-GPU and intra-GPU sub-domain decomposition (`devices=`, `split=`, `DOMAINS`/`DOMAIN` lines on `START`).
* All v2 flags (`volume=1 ibm=2 gforce=1 species=1 react=1 heat=2 ibmp=1 save=1`) retain their exact v2 semantics.

---

### `DEVICES`
Enumerates compute devices across all available runtimes without allocating lattice buffers (returns `DEVICES 0` rather than `ERR` if none are present):
```
@@OMP DEVICES <n>
@@OMP DEVICE <id> <memory MB> <compute units> <is_gpu 0|1> <name ...> runtime=<wgpu|cuda> backend=<cuda|metal|vulkan|dx12|gl|cpu>
...
@@OMP END
```
* **v2 compatibility:** Fields `0..3` (`<id>`, `<memory MB>`, `<compute units>`, `<is_gpu>`) and field `4..` (`<name...>`) match v2 token positions exactly, so v2 parsers (`omp/src/cfd/helper.rs:318`) treat the trailing `runtime=` and `backend=` tokens as part of the name suffix without error, while v3 parsers extract them explicitly.
* **Device ordering & multi-runtime deduplication:** NVIDIA devices discovered under `cuda` appear first with `runtime=cuda` (default choice for `-1` when CUDA is available), followed by `wgpu` adapters (`metal`, `vulkan`, `dx12`, software `cpu` such as lavapipe/WARP). Compute units report `0` when a backend exposes no SM/CU count. On Linux/Windows NVIDIA systems, the same physical GPU is listed once under `runtime=cuda` (`is_gpu=1`) and once under `runtime=wgpu` (`is_gpu=1`) so explicit `device=<id>` or runtime-agreement runs can target either backend; host auto-schedulers (`omp/src/run.rs` `cfd_devices` when `OMP_CFD_DEVICES` is unset) must deduplicate physical GPUs across runtimes (preferring `runtime=cuda` over `runtime=wgpu` whenever `cuda` devices exist) rather than treating one physical GPU as two independent devices.

---

### `INIT Nx Ny Nz nu fx fy fz alpha beta device [key=value ...]`
Creates the lattice (and any intra-/inter-GPU sub-domains).

* **Positional arguments (v2 compatible):**
  - `Nx Ny Nz`: global cell dimensions ($\ge 1$, $\le 65536$ per axis; total cells constrained by available device VRAM).
  - `nu`: kinematic lattice viscosity ($> 0$, $\tau_0 = 3\nu + \frac{1}{2}$).
  - `fx fy fz`: uniform volume force (non-thermal) or gravity vector for Boussinesq buoyancy $-\mathbf{f}\beta(T - 1)$ (thermal). In 2D, `fz` must be `0`.
  - `alpha`: **twice** the desired thermal diffusivity ($\alpha_{\text{arg}} = 2\,\alpha_{\text{lat}} \ge 0$, so $\tau_T = 2\,\alpha_{\text{arg}} + \frac{1}{2} = 4\,\alpha_{\text{lat}} + \frac{1}{2}$). Must be `0` when `thermal=0`.
  - `beta`: thermal expansion coefficient (must be `0` when `thermal=0`).
  - `device`: single device id from `DEVICES` (`-1` = automatic fastest GPU, preferring `cuda` if present; ignored when `devices=` is provided).
* **Optional `key=value` extensions (v3):**
  - `lattice=<D2Q9|D3Q19|D3Q27>`: defaults to `D2Q9` if `Nz == 1`, `D3Q19` if `Nz > 1`. (`D2Q9` requires `Nz == 1`; `D3Q19`/`D3Q27` require `Nz > 1`).
  - `fp=<FP32|FP16S>`: defaults to `FP32` in 2D (`Nz == 1`) and `FP16S` in 3D (`Nz > 1`). If an adapter lacks `SHADER_F16` and uses FP32 fallback, `OK` reports the actual `device bytes per cell`.
  - `thermal=<0|1>`: defaults to `1` if `alpha > 0 || beta != 0`, else `0`.
  - `les=<0|1>`: Smagorinsky–Lilly LES ($C_s = 0.1$); defaults to `0` in 2D and `1` in 3D.
  - `fs=<0|1>`: free-surface VOF LBM; defaults to `0`. Mutually exclusive with `thermal=1` (`ERR`).
  - `devices=<id0,id1,...>`: comma-separated list of device ids for multi-GPU decomposition (all sub-domains of a domain run on one runtime; mixing `cuda` and `wgpu` device ids returns `ERR`).
  - `split=<Dx,Dy,Dz>`: explicit Cartesian sub-domain split (`Dx * Dy * Dz >= num_devices`; `Dz = 1` in 2D). When omitted, `omp-lbm` automatically splits along the longest axes to satisfy the device count, CubeCL element index cap ($< 2^{31}$), and adapter `max_storage_buffer_binding_size` / `max_buffer_size` limits.

Reply:
```
@@OMP OK <Nx> <Ny> <Nz> <device id> <device memory MB> <host bytes per cell> <device bytes per cell> <device name …>
@@OMP END
```

---

### v2 Flow, Solid, Scalar, Reaction, IBM, and Output Commands (Unchanged)

The following commands keep their exact Protocol v2 syntax, semantics, payloads, and reply lines (`omp/cfd/PROTOCOL.md`):
* `BOUNDARY face type ux uy uz rho T` (`periodic | wall | farfield | twall`)
* `INITFLOW ux uy uz T` (before `START`)
* `FARFIELD ux uy uz`
* `GFORCE fx fy fz` (non-thermal only; `ERR` when `thermal=1`)
* `BUDGET` (`@@OMP BUDGET ...` + optional `@@OMP SCALBUDGET ...`; when `fs=1`, `m` sums $\sum_{\text{FS\_FLUID}} \rho + \sum_{\text{FS\_INTERFACE}} m$ and excludes `FS_GAS`)
* `OBJECT id kind marker` (`mesh` + `MESH <ntri>` + `ntri × 9 f32`; `poly` + `POLY <nvert>` + `nvert × 2 f32`)
* `POSE id cx cy cz qw qx qy qz vx vy vz wx wy wz` (`ERR` if nonzero `v`/`w` before or after `START` when `fs=1`)
* `TWALL id T [T1]`, `TWALL id off` (`thermal=1` only)
* `SCALARS ns nt Dy Dt`, `SPINIT Y1 … Yns`, `SPFACE face Y1 … Yns` (`SCALARS` returns `ERR` when `fs=1`)
* `SOURCE id n m h T Y1 … Yns` + `n × 3 f32` (`ERR` when `fs=1`)
* `QWALL id h` (`ERR` when `fs=1`)
* `REACT nr p dt cap th_lo th_hi winv_rest smax` + `(64 + ns + nr*(10 + ns)) f32`
* `PROBES n` + `n × 3 f32`
* `VFORCE id n` + `n × 6 f32`
* `IBM id n cx cy cz vx vy vz wx wy wz mode` + `n × 10 f32` (`ERR` when `fs=1`)
* `IBMCFG iters h`
* `SLICE axis index w h`
* `VOLUME w h d`
* `SAVE`, `RESTORE` (`ERR` when `fs=1`, moving solids, `TWALL`, `SOURCE`, `QWALL`, `SCALARS`, or `REACT`; snapshots, checks id/count parity on `RESTORE`, and restores all active `PSEED` particle sets alongside `IBM` sets)
* `QUIT`

---

### Free-Surface Commands (`fs=1` only; `ERR` if `fs=0`)

#### `FILL clear`
Resets the initial liquid region to empty gas ($\varphi = 0$) before `START`.

#### `FILL box x0 y0 z0 x1 y1 z1` (before `START`)
Marks the axis-aligned box $[x_0, x_1] \times [y_0, y_1] \times [z_0, z_1]$ (global cell coordinates; in 2D, `z0` and `z1` are ignored) as liquid, setting each cell's fill fraction $\varphi$ to the geometric overlap fraction with the box and taking $\max(\varphi, \varphi_{\text{box}})$ across multiple `FILL` commands.

#### `FILL mesh` + `MESH <ntri>` + payload (before `START`)
Payload: `ntri × 9` little-endian `float32` (`p0, p1, p2` in global box cell coordinates; 3D only). Sets $\varphi = 1$ inside the closed mesh (via ray-parity voxelization) and computes sub-cell surface fill on boundary cells.

#### `FILL poly` + `POLY <nvert>` + payload (before `START`)
Payload: `nvert × 2` little-endian `float32` (`x, y` vertices of a closed polygon in global box cell coordinates; 2D only). Sets $\varphi = 1$ inside the polygon.

#### `SURFTENS sigma` (before or after `START`)
Sets the lattice surface tension coefficient $\sigma \ge 0$ (default `0.0`). Used at `FS_INTERFACE` cells to apply the Laplace boundary density $\rho_B = 1 + 3\sigma\kappa$ from Height-Function / PLIC curvature $\kappa$.

*(Note: `CONTACT` angle is excluded from Protocol v3.0; solid walls apply neutral $90^\circ$ static wetting via mirrored $\varphi$. `CONTACT` is reserved for a future `contact=1` v3.1 extension.)*

---

### Lagrangian Particle Commands

#### `PSEED id n mode rho_p [d=<diam> vx=<vx> vy=<vy> vz=<vz> e=<rest> stride=<k>]` + payload
Seeds or replaces particle set `id` (`0 … 255`, its own id space) with `n` particles (`n = 0` removes the set with no payload). Allowed before or after `START`.
* `mode`: `passive` (RK2 trilinear fluid tracer advection) or `coupled` (two-way Schiller–Naumann / Stokes drag + Peskin trilinear force spreading into `F`; returns `ERR` if `fs=1`).
* `rho_p`: particle-to-fluid density ratio $\tilde{\rho}_p = \rho_p / \rho_f > 0$.
* Optional `key=value` parameters:
  - `d=<diam>`: particle diameter in lattice cells ($> 0$, default `0.25`; sub-grid validity $d \lesssim 0.5$).
  - `vx, vy, vz`: initial lattice velocity components (default `0`, ignored for `passive` which tracks fluid velocity).
  - `e=<rest>`: solid-wall normal restitution coefficient $\in [0, 1]$ (default `1.0`).
  - `stride=<k>`: decimation stride for `PART` output ($\ge 1$, default `1`).
* Payload (`n > 0`): `n × 3` little-endian `float32` `(x, y, z)` positions in global box cell coordinates (in 2D, $z$ is clamped to `0.5`).

#### `PREMOVE id`
Removes particle set `id` and subtracts any remaining two-way force contributions from `F`. Returns `ERR` if `id` is unknown.

---

### `START`
Applies boundaries, initial flow, initial liquid `FILL` (if `fs=1`, establishing the 1-cell `FS_INTERFACE` barrier), objects, and allocates device buffers across all sub-domains:
```
@@OMP STARTED <total device memory MB>
@@OMP DOMAINS <count> <Dx> <Dy> <Dz>
@@OMP DOMAIN <sub_id> <device_id> <runtime> <x0> <y0> <z0> <nx> <ny> <nz> <memory MB>
...
@@OMP END
```
* A v2 client sees `STARTED <memory MB>` and waits for `END` (ignoring `DOMAINS`/`DOMAIN`).
* A v3 client reads the sub-domain layout: sub-domain `sub_id` owns interior global cell box `[x0, x0+nx) × [y0, y0+ny) × [z0, z0+nz)` on `device_id` (`runtime` ∈ `{wgpu, cuda}`).

---

### `STEP n revox field`
Advances the lattice by `n` LBM time steps (re-voxelizing moving objects every `revox` steps, updating `FS`, `PART`, `SCAL`, `REACT`, `IBM`, `TWALL`, `QWALL`, and `F`). Reply block (in order):
```
@@OMP STEP <t (total LBM steps)> <max |u| of the fluid> <MLUPs of this call>
@@OMP HEAT <Σ (T − 1) over fluid cells>                  thermal=1, field=1 only
@@OMP TRANGE <tmin> <tmax>                                 thermal=1, 3D global cadence
@@OMP FS <liquid volume (cells)> <liquid mass> <interface area (cells^2)>   fs=1 only
@@OMP SCAL <substeps> <F_1> … <F_ns+nt>                    SCALARS only
@@OMP SCALIN <G_1> … <G_ns+nt>                             SCALARS only
@@OMP CHEM <substeps> <B_1> … <B_nr>                       REACT only
@@OMP F <id> <fx> <fy> <fz> <tx> <ty> <tz> <q>             one per object
@@OMP IBMT <id> <fx> <fy> <fz> <tx> <ty> <tz>              one per IBM marker set
@@OMP IBMP <id> <V> <P0x> <P0y> <P0z> <L0x> <L0y> <L0z> <P1x> <P1y> <P1z> <L1x> <L1y> <L1z>   IBM mode bit 4
@@OMP IBMF <id> <n> <bytes>                                one per IBM set, followed by payload
@@OMP PART <id> <n_out> <bytes> [<stride>]                 one per particle set, followed by payload
@@OMP P <i> <rho> <ux> <uy> <uz> <T> [<Y_1> … <Y_ns>]      one per probe
@@OMP FIELD <w> <h> <bytes>                                field=1 only, followed by payload
@@OMP VOLUME <w> <h> <d> <bytes>                           field=1 and VOLUME set, followed by payload
@@OMP END
```

#### v3 Reply Details
* **`FS`** (emitted when `fs=1`):
  - `liquid volume`: $\sum_{\text{active}} \varphi$ in lattice cells.
  - `liquid mass`: $\sum_{\text{FS\_FLUID}} \rho + \sum_{\text{FS\_INTERFACE}} m$ in lattice mass units.
  - `interface area`: estimated surface area $\sum_{\text{non-solid}} |\nabla_{\text{PY}} \varphi|$ (summed over the fluid, interface, and adjacent gas band excluding `TYPE_S`, in cells²; in 2D, interface perimeter in cells), using the normalized Parker–Youngs weights ($1/32$ denominator for 3D $4/2/1$ weights, $1/8$ denominator for 2D $2/1$ weights).
* **`PART`** (emitted per active `PSEED` set):
  - `n_out`: number of active particles emitted after applying `stride` (`0` if empty or all exited).
  - `bytes`: `n_out * 6 * 4`. When `bytes > 0`, immediately followed by `n_out × 6` little-endian `float32`: `(x, y, z, vx, vy, vz)` per emitted particle in global cell coordinates and lattice velocity units.
  - *Phase 8 client note:* `omp/src/cfd/helper.rs` must route `PART` binary payloads into a dedicated `Reply` field (mirroring `IBMF` $\to$ `Reply.ibm`) rather than `Reply.payload` / `Reply.more` so `PART` payloads do not displace `FIELD` or `VOLUME`.
* **`FIELD` and `VOLUME` payloads when `fs=1`:**
  - The 6 standard flow planes/volumes (`u_a, u_b, u_n, rho, T, solid` for `FIELD`; `u_x, u_y, u_z, rho, T, solid` for `VOLUME`) are followed immediately by **1 additional plane/volume `phi`** (`w × h` or `w × h × d` `float32`): box-filtered mean liquid fill fraction $\varphi \in [0, 1]$ over non-solid cells of the block (`0.0` in blocks that are all solid).
  - With `SCALARS` (`fs=0`), species planes follow `solid` exactly as in v2.

---

### `QUIT`
Exits cleanly with status `0` (no reply). EOF on `stdin` also exits cleanly.

---

## Errors

* `@@OMP ERR <message>` is emitted for any invalid command, out-of-range parameter, unknown `id`, incompatible feature combination (Section 12 of `docs/design/lbm_engine.md`), GPU initialization/allocation failure, or shader compilation failure.
* Unlike FluidX3D (which called `exit()` inside domain construction or OpenCL failures), `omp-lbm` **never terminates on protocol or domain errors**; the process keeps running so the client can read `@@OMP ERR` cleanly without scraping `stderr`. Only an unrecoverable binary payload framing error (`FramingError`, stdin stream desynchronized) emits `@@OMP ERR ...` and exits with non-zero status.
