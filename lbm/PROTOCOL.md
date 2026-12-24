# `omp-lbm` helper protocol (version 3)

OpenMultiPhysics runs its pure-Rust lattice Boltzmann engine (`omp-lbm`, Rust + CubeCL `0.11.4`, MIT OR Apache-2.0) as a standalone helper executable driven step by step over binary-safe pipes. A single `omp-lbm` executable configures the lattice (`D2Q9`, `D3Q19`, `D3Q27`), precision (`FP32`, `FP16S`), thermal lattice (`D2Q5`/`D3Q7`), Smagorinsky–Lilly LES subgrid model, free surface, Lagrangian particles, compute runtime (`wgpu` / `cuda`), and multi-GPU / intra-GPU domain decomposition dynamically at `INIT`.

Protocol v3 preserves backward-compatible command syntax, argument ordering, lattice-unit conventions, and `@@OMP` reply framing for all core flow, solid, scalar, reaction, IBM, and checkpointing commands while adding dynamic `INIT` options, VOF free surface (`fs=1`), Lagrangian particles (`part=1`), and multi-GPU domain reporting (`mgpu=1`).

All quantities use the SRT collision operator (TRT was evaluated across every CFD validation model and rejected: at $\tau \approx 0.93$, TRT moved natural convection from $+6\%$ to $+9\%$ above Morgan's correlation and fan thrust from $-0.6\%$ to $-5.9\%$, with identical stability and conduction). The client warns in the run log above $\tau = 1.2$.

**Physics and Numerical Conventions:**
1. **Galilean-invariant momentum exchange** (Wen et al., *J. Comput. Phys.* 266, 2014): summed over links of solid wall cells to fluid/equilibrium cells with the moving-wall term $\mathbf{c}_i(2\tilde{f}_i^{\text{in}} - d_i) - \mathbf{u}_w d_i$.
2. **Pure Boussinesq buoyancy**: thermal runs apply $-\mathbf{f} \cdot \beta \cdot (T - 1)$ only (without the $\mathbf{f} \cdot 1$ hydrostatic weight that would drain fluid through open far-field faces).
3. **Thermal moving-wall bounce-back**: fluid cells loading temperature DDFs from a moving solid add $T_w (\mathbf{c}_i \cdot \mathbf{u}_w)$, where $T_w$ is the receiving fluid cell's temperature as of the last field update (the macroscopic update before each re-voxelization block).
4. **DDF access and cache invalidation**: `RESTORE` resets time step parities and invalidates any cached macroscopic field state across all sub-domains.
5. **Factor-of-2 thermal diffusivity convention**: D2Q5 and D3Q7 temperature lattices have speed of sound squared $c_{s,T}^2 = \frac{1}{4}$ and relax with $\tau_T = 2\,\alpha_{\text{arg}} + \frac{1}{2}$, so their effective diffusivity is $\alpha_{\text{eff}} = c_{s,T}^2(\tau_T - \frac{1}{2}) = \alpha_{\text{arg}}/2$. Clients therefore pass `alpha = 2 * alpha_lat` to `INIT`.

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
Reports engine identity, protocol version, compiled/available runtimes, supported lattices/precisions, and all capability flags:
```
@@OMP HELLO proto=3 engine=omp-lbm/<version> runtimes=<wgpu[,cuda]> lattices=D2Q9,D3Q19,D3Q27 fp=FP32,FP16S fs=1 part=1 mgpu=1 volume=1 ibm=2 gforce=1 species=1 react=1 heat=2 ibmp=1 save=1 frozen=1 porous=1 rheo=1 contact=1 wave=1 wdecomp=1 startup=1 mhd=1 dep=1 shm=1 pstats=1 comp=1 bulk=1 ibb=2 ibbmass=1 probe=2 level=2
@@OMP END
```
* `runtimes`: comma-separated list of operational backends on this host (`wgpu` always present; `cuda` appended when the CUDA driver/NVRTC libraries load successfully).
* `fs=1`: free-surface VOF commands (`FILL`, `SURFTENS`, `CONTACT_ANGLE`, `WAVE`, `FS` reply, `phi` plane in `FIELD`/`VOLUME`).
* `part=1`: Lagrangian particle commands (`PSEED`, `PREMOVE`, `DEP_FIELD`, `PART` reply).
* `mgpu=1`: multi-GPU and intra-GPU sub-domain decomposition (`devices=`, `split=`, `DOMAINS`/`DOMAIN` lines on `START`).
* `wdecomp=1`: performance-weighted heterogeneous multi-GPU domain decomposition (`weights=auto|uniform|w0,w1,...` on `INIT`, per-device buffer cap validation).
* `startup=1`: `STARTUP` command (smooth startup ramp of the far field, the initial flow and the fan force of porous zones, hydrostatic initial density, Young–Laplace initial pressure of free-surface drops and bubbles). Clients that do not send `STARTUP` keep the previous impulsive start.
* `mhd=1`: magnetohydrodynamic Lorentz braking and electric forcing (`MHD`).
* `dep=1`: dielectrophoretic particle drift/forcing (`DEP_FIELD`).
* `comp=1`: compressible ideal-gas Navier–Stokes–Fourier GPU solver (`INIT comp=1`, `gamma=`, `pr=`, `theta0=`, `suth=`, `BOUNDARY supersonic_outflow`).
* `bulk=1`: bulk viscosity of the isothermal collision set apart from the shear viscosity (`INIT bulk=`), with a damping default for free-surface lattices.
* `probe=2`: interpolated flow probes (bilinear in 2D, trilinear in 3D, wall-aware) by default and `PROBEMODE linear|nearest`. Helpers without the flag sample the cell that contains each probe.
* `level=1`: static grid refinement (`LEVEL`): boxes of the lattice run at half the cell size and half the time step, coupled to the lattice around them. Helpers without the flag answer `LEVEL` with `ERR`.
* `level=2`: as `level=1`, and objects that lie inside a level are simulated on it (their curved-wall links, momentum exchange and `IBB STATS` counts come from the level).
* `ibb=2`: curved-wall interpolated bounce-back (`INIT ibb=`, `IBB 0|1`) on single- and multi-domain lattices, with the per-object switch `IBB OBJ id 0|1` and the link statistics `IBB STATS`. Helpers without the flag (or with `ibb=1`) only know `INIT ibb=` and `IBB 0|1`, single-domain.
* `ibbmass=1`: the mass correction of curved-wall links in closed or periodic boxes (`IBB MASS 0|1`, on by default) and the third field `removed` of the `IBB` line of `IBB STATS`. Helpers without the flag leave the mass the links add or remove in the fluid and print two fields.
* Capability flags `volume=1 ibm=2 gforce=1 species=1 react=1 heat=2 ibmp=1 save=1 frozen=1 porous=1 rheo=1 contact=1 wave=1` indicate support for 3D volume output, multi-direct-forcing IBM (`IBMCFG`), dynamic body force (`GFORCE`), finite-volume species (`SCALARS`), one-step Arrhenius reactions (`REACT`), Robin/ramp wall heat (`TWALL`), enclosed-fluid reporting (`IBMP`), strong-coupling checkpoints (`SAVE`/`RESTORE`), frozen-flow transient thermal/scalar stepping (`FROZEN_FLOW`), Darcy–Forchheimer / fan-curve porous zones (`POROUS`), Carreau–Yasuda non-Newtonian viscosity (`RHEOLOGY`), VOF static wall wetting (`CONTACT_ANGLE`), and VOF wave-maker inlets (`WAVE`).

---

### `DEVICES`
Enumerates compute devices across all available runtimes without allocating lattice buffers (returns `DEVICES 0` rather than `ERR` if none are present):
```
@@OMP DEVICES <n>
@@OMP DEVICE <id> <memory MB> <compute units> <is_gpu 0|1> <name ...> runtime=<wgpu|cuda> backend=<cuda|metal|vulkan|dx12|gl|cpu>
...
@@OMP END
```
* **Device ordering & multi-runtime deduplication:** NVIDIA devices discovered under `cuda` appear first with `runtime=cuda` (default choice for `-1` when CUDA is available), followed by `wgpu` adapters (`metal`, `vulkan`, `dx12`, software `cpu` such as lavapipe/WARP). Compute units report `0` when a backend exposes no SM/CU count. On Linux/Windows NVIDIA systems, the same physical GPU is listed once under `runtime=cuda` (`is_gpu=1`) and once under `runtime=wgpu` (`is_gpu=1`) so explicit `device=<id>` or runtime-agreement runs can target either backend; host auto-schedulers (`omp-core/src/run.rs` `cfd_devices` when `OMP_CFD_DEVICES` is unset) deduplicate physical GPUs across runtimes (preferring `runtime=cuda` over `runtime=wgpu` whenever `cuda` devices exist) rather than treating one physical GPU as two independent devices.

---

### `INIT Nx Ny Nz nu fx fy fz alpha beta device [key=value ...]`
Creates the lattice (and any intra-/inter-GPU sub-domains).

* **Positional arguments:**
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
  - `fs=<0|1>`: free-surface VOF LBM; defaults to `0`. Mutually exclusive with `thermal=1` and `comp=1` (`ERR`).
  - `bulk=<bgk|nu_b>`: lattice bulk viscosity $\nu_b$ of the isothermal collision (`thermal=0`, `comp=0`; `ERR` otherwise), set apart from the shear viscosity by relaxing the trace of the non-equilibrium momentum flux $T = \sum_i |\mathbf c_i|^2 f_i^{\text{neq}} + \mathbf u\cdot\mathbf F$ with its own rate $\omega_b = 1/\tau_b$, $\tau_b = \tfrac{3D}{2}\nu_b + \tfrac12$ (two-relaxation-rate collision; Dellar 2001, *Phys. Rev. E* 64:031203; Lallemand & Luo 2000, *Phys. Rev. E* 61:6546): after the BGK step every population gets $\delta f_i = A\,w_i(|\mathbf c_i|^2 - D/3)$, $A = \tfrac{9}{2D}(\omega - \omega_b)\,T$, which carries no mass, momentum or deviatoric stress. Sound then decays at the amplitude rate $\Gamma = \tfrac12 k^2\left(\tfrac{2(D-1)}{D}\nu + \nu_b\right)$ while $\omega(\tau_b - \tfrac12) \ll 1$ ($\omega$ in rad/step); shear flow and incompressible flow ($\nabla\cdot\mathbf u = 0$) are unchanged. `bgk` (or the key left out with `fs=0`) keeps the single-relaxation-time collision ($\nu_b = \tfrac{2}{D}\nu$); `nu_b` must be in $(0, 100]$. Default with `fs=1`: $\tau_b = 6.5$ ($\nu_b = 2$ in 2D, $4/3$ in 3D). The free-surface liquid carries standing pressure waves between its surface and the walls whose frequency is set by the lattice sound speed, so they are artefacts of the weakly compressible scheme; BGK damps them only at $\nu k^2$, and a body moved by the lattice forces (`POSE` from a host structural solver) couples to them. The default damps periods from a few tens to thousands of steps at 20–40 times the BGK rate (2D, $\tau_b = 6.5$: 98 % of $\Gamma$ above at a period of 105 steps, 76 % at 50 steps, where the trace no longer relaxes within a period and the mode stiffens); a larger $\tau_b$ moves the damping to longer periods. Older hosts that send no `bulk=` get the BGK collision with `fs=0` and the default with `fs=1`.
  - `ibb=<0|1>`: curved-wall Bouzidi interpolated bounce-back with force-consistent reflected momentum exchange on placed solid objects (single- and multi-domain; not with `fs=1` or `comp=1`, where all objects keep halfway bounce-back and `stderr` notes it once); defaults to `0` (halfway staircase bounce-back, exact mass conservation). Same as `IBB 0|1`; see there for the link rules.
  - `comp=<0|1>`: compressible ideal-gas Navier–Stokes–Fourier mode (`D2Q9`, `D3Q19`, `D3Q27` with factorized variable-temperature equilibrium, HRR-filtered 2nd-order projection, Jameson/Ducros shock sensor, density-only MUSCL shortfall stabilizer gated in smooth subsonic flow, and conservative total-energy FVM); defaults to `0`. Mutually exclusive with `fs=1`, `thermal=1` (`alpha > 0` or `beta != 0`), `RHEOLOGY`, and `FROZEN_FLOW 1` (`ERR`). Forces `FP32` DDF storage (prints a notice to `stderr` if `FP16S` was requested), allocates no thermal `gi` DDFs, adds `36 B/cell` for `(t_buf, comp_e, comp_ss, comp_rho_tmp, comp_u_tmp, comp_t_tmp, comp_e_tmp)`, and requires halo width `h >= 2` when split across devices. Note: single-relaxation-time collision fixes the bulk viscosity to the lattice/Stokes response rather than an independently tunable $\mu_b = (\frac{5}{3} - \gamma)\mu$ for polyatomic gases ($\gamma \ne \frac{5}{3}$).
  - `gamma=<f32>`: ideal-gas heat-capacity ratio (`[1.02, 1.67]`, default `1.4`; used when `comp=1`).
  - `pr=<f32>`: Prandtl number (`> 0`, default `0.71`; used when `comp=1`).
  - `theta0=<f32>`: lattice reference temperature $\theta_0 = c_{0,\text{lat}}^2 / \gamma$ (`(0.0, 0.35]`, default `1/3`; used when `comp=1`). Normalized temperature buffer stores $\tilde{T} = T/T_0 = \theta/\theta_0$.
  - `suth=<f32>`: normalized Sutherland constant $S/T_0$ (`>= 0`, default `0.0` which disables Sutherland's law; used when `comp=1`).
  - `devices=<id0,id1,...>`: comma-separated list of device ids for multi-GPU decomposition (all sub-domains of a domain run on one runtime; mixing `cuda` and `wgpu` device ids returns `ERR`).
  - `split=<Dx,Dy,Dz>`: explicit Cartesian sub-domain split (`Dx * Dy * Dz >= num_devices`; `Dz = 1` in 2D). When omitted, `omp-lbm` automatically splits along the longest axes to satisfy the device count, CubeCL element index cap ($< 2^{31}$), and adapter `max_storage_buffer_binding_size` / `max_buffer_size` limits.
  - `weights=<auto|uniform|w0,w1,...>`: relative per-device throughput weights for heterogeneous multi-GPU domain decomposition (`wdecomp=1`, default `auto`). `auto` uses uniform slabs for homogeneous or intra-GPU (`0,0`) runs and estimates relative throughput from device class (discrete GPU / integrated GPU / CPU), compute units, and VRAM for heterogeneous device lists; `uniform` forces equal slabs; an explicit comma-separated list of positive finite numbers must match the length of `devices=`. Non-uniform weights partition the primary (or outermost) split axis via largest-remainder rounding with minimum interior $\ge 4$ cells per slab and validate each sub-domain against its own device buffer limits.

Reply:
```
@@OMP OK <Nx> <Ny> <Nz> <device id> <device memory MB> <host bytes per cell> <device bytes per cell> <device name …>
@@OMP END
```

---

### Flow, Boundary, Solid, Scalar, Reaction, IBM, and Output Commands

* `BOUNDARY face type ux uy uz rho T` (or 3-token shorthand `BOUNDARY face supersonic_outflow` / `outflow` defaulting `ux=uy=uz=0, rho=1, T=1`): sets domain face `face` (`x0 | x1 | y0 | y1 | z0 | z1`) to `periodic | wall | farfield | twall | parabolic | outlet | supersonic_outflow` (alias `outflow` for `supersonic_outflow`) with lattice velocity `(ux, uy, uz)`, density `rho > 0`, and temperature `T` (`twall` requires `thermal=1` or `comp=1`; `supersonic_outflow` requires `comp=1`; in 2D `uz` is forced to `0`). In `comp=1`, `farfield` applies 1D Riemann invariants / supersonic inflow-outflow using the stored face reference state, `supersonic_outflow` extrapolates interior state and relaxes pressure to $\rho_{bc} = (\rho_{\text{ref}}\theta_{\text{ref}})/\theta_{\text{in}}$ when total speed $|u| < c$ (so oblique supersonic wakes/outflows with subsonic normal component extrapolate cleanly without artificial pressure-reflection shocks), and `twall` sets `CELL_TEMP_FIXED` on the depth-0 solid face layer for half-cell Dirichlet conduction $-2\kappa_i(\theta_w - \theta_i)$ (with $\kappa_i$ capped at half the interior limit). May be called before or after `START`.
* `INITFLOW ux uy uz T` (before `START`, `comp=0`) or `INITFLOW ux uy uz [rho [T_tilde]]` (`comp=1`, defaulting omitted `rho=1.0`, `T_tilde=1.0`): sets uniform initial velocity, density (`comp=1`), and normalized temperature across fluid cells.
* `FARFIELD ux uy uz` (`comp=0`) or `FARFIELD ux uy uz [rho [T_tilde]]` (`comp=1`): updates `(ux, uy, uz)` (and optional `rho`, `T_tilde` when `comp=1`) on all `farfield` / `parabolic` faces (before or after `START`).
* `GFORCE fx fy fz`: updates the uniform volume force on non-thermal lattices (`ERR` when `thermal=1`).
* `IBB <0|1>`: enables (`1`) or disables (`0`) curved-wall Bouzidi interpolated bounce-back on placed solid objects with exact reflected momentum exchange ($\mathbf{c}_i(f_i^{\text{in}} + f_i^{\text{refl}}) - \mathbf{u}_w(f_i^{\text{in}} - f_i^{\text{refl}})$); defaults to `0` (or the `INIT ibb=` value). Supported on single- and multi-domain lattices; ignored with `fs=1` and `comp=1` (halfway bounce-back on all objects, one `stderr` notice).
  - **Links.** A link joins a fluid cell $\mathbf{x}_f$ to a solid cell $\mathbf{x}_f + \mathbf{c}_i$ of the object; $q = |\mathbf{x}_w - \mathbf{x}_f| / |\mathbf{c}_i| \in [10^{-3}, 1]$ is the wall distance along the link, from the exact object geometry (ray–triangle or ray–segment intersection, periodic images included; clamped below at $10^{-3}$). The voxelization uses the geometry shifted by a fixed offset of at most 0.0045 cells (it keeps faces and edges off the cell-centre rays), so a node that close to the surface can be voxelized on the other side of the exact surface; its links then take the exact crossing just outside the link (searched up to 0.01 of the link length beyond either end), clamped: $q = 1$ for a node voxelized solid just outside the surface, $q = 10^{-3}$ for a fluid node just inside it. A link without any crossing (geometry thinner than a cell, an open mesh) is applied as a halfway link $q = \frac12$ so that every link of the object reflects within the step, and counts as a fallback. Linear interpolation of Bouzidi, Firdaouss and Lallemand (Phys. Fluids 13, 2001) with the moving-wall term of Ladd: $q \ge \frac12$ uses the fluid cell only, $f_{\bar i}(\mathbf{x}_f) = \frac{1}{2q} f_i^*(\mathbf{x}_f) + \frac{2q-1}{2q} f_{\bar i}^*(\mathbf{x}_f) - \frac{1}{q}\, w_i \frac{\mathbf{c}_i\cdot\mathbf{u}_w}{c_s^2}$; $q < \frac12$ also uses the next cell $\mathbf{x}_f - \mathbf{c}_i$, $f_{\bar i}(\mathbf{x}_f) = 2q f_i^*(\mathbf{x}_f) + (1-2q) f_i^*(\mathbf{x}_f - \mathbf{c}_i) - 2 w_i \frac{\mathbf{c}_i\cdot\mathbf{u}_w}{c_s^2}$, and falls back to halfway bounce-back $f_{\bar i}(\mathbf{x}_f) = f_i^*(\mathbf{x}_f) - 2 w_i \frac{\mathbf{c}_i\cdot\mathbf{u}_w}{c_s^2}$ when that cell is not fluid (gaps narrower than two cells). Neither branch divides by a small $q$ (lattice density $\rho_0 = 1$ in the wall terms).
  - **Moving objects.** Links are rebuilt at every re-voxelization. On every moving object (curved-wall or halfway bounce-back; not with `fs=1` or `comp=1`), a fluid cell covered by the object and a solid cell uncovered by it carry the moving-wall term exactly once: the populations a newly covered cell sends back into the fluid are the bounce-back of the ones it receives, and a refilled cell's populations from a still-solid neighbor are the equilibrium minus the wall term that the next step adds. The impulse of a re-voxelization is the change of the cell populations over a box around the object; on curved-wall links the populations sent into the wall are reflected within the step, so the copies left in solid cells are not counted (halfway objects hold them for one step and count them as their bounce-back). The force on a moving object is then Galilean invariant: a cylinder of radius 8 moving with a uniform stream at 0.05 feels $7\times10^{-6}\,\rho u_0^2 R$ when it is re-voxelized every step, $1.4\times10^{-3}$ every 4 steps and $4.9\times10^{-3}$ every 8 steps, and a towed cylinder in a far-field box (Re = 40, 16 cells per diameter) the drag of the fixed one within +0.30 %, $-0.15$ % and $-0.22$ %. Between re-voxelizations the links keep the wall distance of the last one while the wall moves on; in a periodic box, without the mass correction (`IBB MASS 0`) this changes the fluid mass by about $10^{-3}$ per step at a wall speed of 0.05 and re-voxelization every 4 steps for a cylinder of radius 8, with the correction by about $10^{-7}$ per step ($1.5\times10^{-11}$ of the fluid mass).
  - **Multi-domain.** A link belongs to the sub-domain that owns its fluid cell and is applied after the halo exchange; a halo of one cell carries all data it reads. Forces, torques, probes and link counts equal the single-domain run (forces up to the FP32 summation order).
  - `stderr` at the first link build after `START` or after a switch: `omp-lbm: precise walls: <links> links, fallback <share> %` (fallback links in % of all links).
* `IBB MASS <0|1>` (`ibbmass=1`, before or after `START`; default `1`): mass correction of curved-wall links. An interpolated link sets the population a fluid cell receives from the wall by interpolation instead of returning the population it sent, so each link adds or removes a little mass against halfway bounce-back; on a fixed cylinder in a closed lid-driven cavity the fluid gains $2.4\times10^{-8}$ of its mass per step (2.4 % over $10^6$ steps), and links of a moving object between re-voxelizations change it far more (see **Moving objects**). With `1` the helper sums the change of all links in each step, after the momentum exchange of the objects, and takes it out of the fluid cells of the curved-wall links in equal shares, each share with the equilibrium shape at the cell velocity ($\delta f_i = -w_i\,\delta m\,(1 + 3\,\mathbf{c}_i\cdot\mathbf{u} + \frac92(\mathbf{c}_i\cdot\mathbf{u})^2 - \frac32 u^2)$), so it moves neither the momentum nor the forces; the share a cell cannot take in FP32 is carried to the next step. The mass then changes by about $5\times10^{-12}$ of the fluid mass per step in the cavity, as with halfway walls. In a body-force channel inclined to the lattice the uncorrected loss lowered the density by $6.9\times10^{-5}$ over the run and, through the dynamic viscosity $\rho\nu$, the velocity error from $5.7\times10^{-4}$ to $5.0\times10^{-4}$; the corrected value is the error of the scheme. The correction runs only in boxes without open faces (no `farfield`, `parabolic`, `outlet` or `supersonic` face): with an open face the mass the links change is carried out of the box by the flow, and putting it back at the wall would add a mass source on the body instead (on a cylinder of 8 cells radius in a far-field box at Re = 133 the links remove $4.3\times10^{-3}$ per step, $10^{-6}$ of the fluid mass and 40 times the cavity's rate, and correcting it raised the drag by 0.3 %). Open boxes therefore give the results of the uncorrected links whatever `IBB MASS` says, and `removed` stays 0. Applies on single-domain lattices, on multi-domain lattices and on levels (`level=2`). The total change is summed in 64-bit fixed point (units of $2^{-48}$), which does not depend on the order of the sum, so a multi-domain run takes out the total of the single-domain run (`removed`, a running FP32 sum per sub-domain, agrees to $2\times10^{-5}$ of itself) and its forces stay within $4\times10^{-7}$ of the largest force of the single-domain run, its probes within $4\times10^{-9}$. Curved-wall links of the lattice whose fluid cell lies under a level are applied as halfway links. `0` turns the correction off and prints `omp-lbm: warning: curved-wall mass correction off (IBB MASS 0): the links change the mass` on `stderr`.
* `IBB OBJ id <0|1>` (`ibb=2`): per-object switch (`id` in `0..255`, before or after `START`; default `1`). `0` keeps halfway bounce-back on object `id` while the others use curved-wall links (when `IBB 1`); `1` restores the default. The setting is kept when the object is redefined.
* `IBB STATS` (`ibb=2`): curved-wall link counts of the current link set (rebuilt first when stale):
  ```
  @@OMP IBB <links> <fallbacks> <removed>    removed only with ibbmass=1
  @@OMP IBBOBJ <id> <links> <fallbacks>       one per object with links, ascending id
  @@OMP END
  ```
  `links` counts the links whose solid cell belongs to the object, `fallbacks` the $q < \frac12$ links among them whose second fluid cell is missing and the links without a surface crossing (halfway links). `removed` is the mass taken out of the fluid by the correction of `IBB MASS` (0 in boxes with open faces) since `START`, or since the last `IBB MASS 1` after `IBB MASS 0` (lattice units, $\sum\rho$ over lattice cells; levels count $2^{-D}$ per fine cell; negative when mass was put back). `IBB 0 0 0` and no `IBBOBJ` lines with `IBB 0`, `fs=1`, `comp=1`, or before `START`.
* `STARTUP [ramp=<steps>] [farfield=<0|1>] [hydro=<0|1>] [laplace=<0|1>]` (before `START`, `startup=1`): all keys optional, defaults `ramp=0 farfield=1 hydro=0 laplace=0` (the impulsive start of earlier versions).
  - `ramp=<steps>`: the fluid starts at rest and the `farfield` faces at zero velocity. Over the first `steps` LBM flow steps the `farfield` faces carry $s(t/T)\,\mathbf{u}_{ff}$ with the quintic smooth step $s(x) = 10x^3 - 15x^4 + 6x^5$, and every cell gets the uniform force density $\mathbf{u}_0\,\mathrm{d}s/\mathrm{d}t$ of the frame acceleration that brings the fluid to the `INITFLOW` velocity $\mathbf{u}_0$ (added to the force field, so it acts on thermal, free-surface and immersed-boundary lattices alike). Both are updated at most 128 times over the ramp (`STEP` blocks end at the updates; the far field holds $s$ at the middle of each interval, the force is the interval's mean acceleration, so the fluid reaches $s\,\mathbf{u}_0$ at each interval's end exactly). The first block after the ramp sets the far field to $\mathbf{u}_{ff}$ and removes the force. The force goes to the owned cells of every sub-domain only (halo layers of the force field stay zero). A `STEP` inside an interval that is already applied changes nothing, and multi-domain runs update all far-field faces in one field update. `FARFIELD` / `BOUNDARY` during the ramp set the target $\mathbf{u}_{ff}$; the faces keep the ramped fraction. The fan force $(f_x, f_y, f_z)$ of every `POROUS` zone follows the same $s$ (updated with the far field; the resistance coefficients `c1`, `c2`, `kf` are not ramped). `wave` faces, objects, `IBM` markers and `SOURCE` / `VFORCE` amounts are not ramped (they are the client's). A far-field cell that a moving object vacates during the ramp gets the ramped velocity back. `SAVE` / `RESTORE` include the ramp state.
  - `farfield=0`: the far field and `INITFLOW` are not ramped (they start at their own value, e.g. a free stream that starts from zero by itself); `ramp` then acts on the fan force only.
  - `hydro=1`: non-thermal lattices with a nonzero `INIT` volume force $\mathbf{f}$ start in hydrostatic equilibrium $c_s^2 \nabla\rho = \mathbf{f}$. Single phase: $\rho \mathrel{+}= 3\,\mathbf{f}\cdot(\mathbf{x} - \mathbf{x}_c)$ about the box center $\mathbf{x}_c$ on all non-solid cells (far-field cells included, on top of their prescribed density). Free surface (`fs=1`): per column along the dominant axis of $\mathbf{f}$, a run of liquid cells resting on a solid cell gets $\rho = 1 + 3|f_a|\,d$ with $d$ the depth below the free surface: its own top (interface fill $\varphi$ from below) when the run ends at gas, the mean free-surface level of the open runs of its connected liquid region when a solid caps it (liquid under a floating hull or an overhang; the lid itself in a full closed tank); $m = \rho$ / $\varphi\rho$; unsupported liquid (free fall) keeps $\rho = 1$. Ignored on thermal lattices (pure Boussinesq buoyancy carries no hydrostatic weight).
  - `laplace=1`: free-surface lattices (`fs=1`) with `SURFTENS` $\sigma > 0$ start every connected liquid region (face-connected `FS_FLUID` / `FS_INTERFACE` cells) at the Young–Laplace pressure of its surface, $\rho \mathrel{+}= 3\sigma\bar\kappa$, the density the free-surface step imposes at the interface ($\kappa = \nabla\cdot\hat{\mathbf n}$, $\hat{\mathbf n}$ out of the liquid: $\bar\kappa = 2/R$ for a 3D drop, $1/R$ in 2D, negative for a bubble). $\bar\kappa$ is the cell-weighted mean over the connected pieces of the region's surface: a closed sphere / circle (interface cells within 1.25 cells of their mean radius, no solid or box face next to them) takes $R$ from its enclosed liquid or gas volume, any other piece the mean height-function curvature of its cells. Added after the `hydro=1` profile (a drop on a wall: hydrostatic plus Laplace; a free drop: uniform). $|\Delta\rho| \le 0.5$. A region that crosses a periodic face counts as two. Ignored without `fs=1` or with $\sigma = 0$.
  - `ERR` after `START`, for unknown keys, `ramp < 0`, or `farfield` / `hydro` / `laplace` other than `0`/`1`.
* `OBJECT id kind marker` followed by `MESH <ntri>` + `ntri × 9` little-endian `f32` (`p0, p1, p2` in cell coordinates; 3D only) or `POLY <nvert>` + `nvert × 2` little-endian `f32` (`x, y`; 2D only): registers or updates solid object `id` (`0..255`) with `marker` (`0..3`). Modifying voxelized objects after `START` returns `ERR` when `fs=1`.
* `POSE id cx cy cz qw qx qy qz vx vy vz wx wy wz`: sets object center `(cx, cy, cz)`, unit quaternion `(qw, qx, qy, qz)`, linear velocity `(vx, vy, vz)`, and angular velocity `(wx, wy, wz)`. Supported for both static and moving 6-DOF bodies when `fs=1` (fluid–structure forces/torques are evaluated on wetted boundary links and liquid mass is conserved across moving solid boundaries).
* `FROZEN_FLOW <0|1>`: toggles frozen-flow transient thermal/scalar mode (`ERR` if `fs=1`). When enabled (`1`), `STEP` skips momentum collision/streaming/voxelization/moving-solid updates and advances only thermal, passive-scalar, and reaction lattices using the frozen velocity field `u` (and frozen turbulent diffusivity $\omega_{t,\text{frozen}}$ when `les=1`).
* `POROUS id x0 y0 z0 x1 y1 z1 c1 c2 fx fy fz kf`: registers or updates (`0..254` active slots) an axis-aligned porous/fan resistance zone over `[x0,x1] × [y0,y1] × [z0,z1]` in global cell coordinates (`c1` Darcy linear coefficient [lattice 1/step], `c2` Forchheimer quadratic coefficient [lattice 1/cell], `(fx, fy, fz)` fan pressure-gradient force [lattice accel], `kf` fan slope coefficient [lattice 1/cell]). Removing or zeroing (`c1=c2=kf=0, |f|=0`, or degenerate bounds) clears slot `id`.
* `RHEOLOGY nu0 nu_inf lambda n a`: enables Carreau–Yasuda shear-dependent non-Newtonian viscosity $\nu(\dot{\gamma}) = \nu_\infty + (\nu_0 - \nu_\infty)[1 + (\lambda \dot{\gamma})^a]^{(n-1)/a}$ in lattice units (`nu0 > 0, nu_inf > 0, lambda >= 0, n >= 0, a > 0`), clamped to $\tau \in [0.51, 5.0]$.
* `TWALL id T [T1]` or `TWALL id off` (`thermal=1` or `comp=1`): enables a constant (`T`) or per-step linearly ramped (`T` to `T1`) Dirichlet wall temperature shell around object `id`, or disables it (`off`, or single-argument `T < 0`). In `comp=1`, `q_s` accumulates lattice total-energy injection $E_{\text{target}} - E_{\text{old}} = \rho \frac{\theta_0}{\gamma - 1}(\tilde{T}_w - \tilde{T}_{\text{old}})$ per step; physical power is $\dot{Q} = q_s \rho_0 \Delta x^5 / \Delta t^3 = q_s (p_0 / \theta_0) \Delta x^3 / \Delta t$. When already `START`ed and placed, replies with `@@OMP TWALL <id> <cells>` before `@@OMP END`.
* `SCALARS ns nt Dy Dt` (`ERR` when `fs=1`): enables `ns` (`0..16`) transported chemical mass fractions and `nt` (`0 | 1`) passive temperature scalar with lattice diffusivities `Dy` and `Dt`. Must be called before `START`; replies with `@@OMP SCALARS <ns> <nt> <bytes_per_cell>` before `@@OMP END`. Resets any active `REACT` table.
* `SPINIT Y1 … Yns`: sets initial domain species mass fractions (before `START`).
* `SPFACE face Y1 … Yns`: sets `farfield` face species mass fractions (`x0 | x1 | y0 | y1 | z0 | z1`).
* `SOURCE id n m h T Y1 … Yns` followed by `n × 3` little-endian `f32` `(x, y, z)` cell centers (`ERR` when `fs=1`): registers, updates, or removes (`n = 0`) volumetric mass/enthalpy/species source `id` (`0..65534`). When `START`ed, replies with `@@OMP SOURCE <id> <cells>` before `@@OMP END`.
* `QWALL id h` (`ERR` when `fs=1`, requires `thermal=0` or passive scalar temperature): registers, updates, or removes (`h = 0`) heat transfer into fluid cells adjacent to object `id`. When `START`ed, replies with `@@OMP QWALL <id> <cells>` before `@@OMP END`.
* `REACT nr p dt cap th_lo th_hi winv_rest smax` + binary payload of `64 + ns + nr * (10 + ns)` `f32` values (empty payload when `nr = 0`; `ERR` when `fs=1` or `nr > 4`): installs up to 4 global one-step Arrhenius reactions with temperature lookup table `T(theta)` (`64` floats over `[th_lo, th_hi]`), inverse molar masses `1/W_k` (`ns` floats), and per-reaction parameters + stoichiometry rows.
* `IBMCFG iters h`: sets multi-direct-forcing iteration count (`1..8`, default `3`) and two-sided pressure probe offset `h` (`0.5..8` cells, default `2.0`). In `comp=1`, `iters > 1` is clamped to `1` (with a `stderr` notice) because the GPU IBM force kernel samples cached Pass-3 velocities.
* `IBM id n cx cy cz vx vy vz wx wy wz mode` + `n × 10` `f32` (`x, y, z, vx, vy, vz, area, nx, ny, nz`; `ERR` when `fs=1`): registers, updates, or removes (`n = 0`) immersed-boundary marker set `id` (`0..255`). `mode` bitmask: `1` = log-law wall model, `2` = two-sided pressure probes, `4` = closed body (`IBMP` enclosed-fluid momentum reporting).
* `PROBES n` + `n × 3` `f32` `(x, y, z)`: sets flow probe positions in global cell coordinates (cell `(i, j, k)` spans `[i, i+1) × [j, j+1) × [k, k+1)`, its centre at `i + 1/2`). By default (`probe=2`) a probe interpolates linearly between the centres of the 4 (2D) or 8 (3D) cells around it; solid cells and free-surface gas cells are left out and the remaining weights are renormalized; cells beyond a non-periodic domain face are left out and periodic faces wrap. A probe at a cell centre returns that cell's value exactly. A probe whose own cell is solid or gas, or whose remaining weights vanish, returns its own cell's value (nearest-cell sampling). The interpolation is second order in the cell size, nearest-cell sampling first order (plane Poiseuille flow, a quarter cell off the centres: 2.9e-3, 7.4e-4, 1.9e-4 of the peak speed at 16, 32, 64 cells across against 5.0e-2, 2.4e-2, 1.2e-2). Near a wall the interpolation is first order: the stencil of a probe closer than $\sqrt{D}$ cells to a wall (1.42 in 2D, 1.74 in 3D) can contain solid cells, which are dropped, so the probe returns a weighted average of fluid cells that lie farther from the wall than the probe itself, with an error of up to one cell times the wall-normal gradient. One cell off the stagnation point of a cylinder of 40 cells per diameter the pressure difference to the free stream is 1.6 % low with interpolation and 0.3 % low with nearest-cell sampling. Place probes at least 1.5 cells (2D) or 1.75 cells (3D) off a wall, or extrapolate to the wall from two probes farther out. Multi-domain runs return the single-domain values (each sub-domain adds the cells it owns). Each probe emits 5 base channels `[rho, ux, uy, uz, T]` (plus `ns` species channels when `SCALARS` is active); in `comp=1`, `T` holds normalized temperature $\tilde{T} = T/T_0 = \theta/\theta_0$. `STEP` also emits `TRANGE` and populates the temperature channel of `FIELD`/`VOLUME` with $\tilde{T}$ in `comp=1`.
* `LEVEL x0 y0 z0 x1 y1 z1` (`level=1`, before `START`): refines the box $[x_0, x_1) \times [y_0, y_1) \times [z_0, z_1)$ (coarse cell indices; in 2D `z0 = 0`, `z1 = 1`) by a factor of two. One level per lattice; `LEVEL clear` removes it.
  - **Scheme.** Acoustic scaling: $\Delta x_f = \Delta x/2$, $\Delta t_f = \Delta t/2$, equal lattice velocities and densities, $\tau_f - \frac12 = 2(\tau - \frac12)$, half the `INIT` volume force; two fine steps per `STEP` step. The coupling is cell-centred (Dupuis & Chopard, *Phys. Rev. E* 67, 066707, 2003) with the complete non-equilibrium populations carried between the levels and rescaled by $s = \tau_f / (2\tau)$ (Lagrava et al., *J. Comput. Phys.* 231, 4808, 2012): the lattice keeps running under the level and its cells there receive the average of their $2^D$ fine children after every step, $f = f^{eq}(\bar\rho, \bar{\mathbf{j}}) + \bar f^{neq}_f / s$; the fine cells of the outermost layer of the level are filled before each fine step with $f^{eq} + (1 - 1/\tau_f)\, s\, f^{neq}$ rebuilt from the surrounding coarse cells (linear in space about the parent cell, linear in time between $t$ and $t + 1$). The first moment $-\mathbf{F}/2$ of $f^{neq}$ is exchanged with the force of the receiving level; with `les=1` the local Smagorinsky relaxation time is used on both sides. When the uniform force changes (the `INIT` force at the first step, the frame acceleration of a `STARTUP` ramp at each of its updates) the Guo velocity $(\mathbf{j} + \mathbf{F}/2)/\rho$ of each level moves by half its own force change; the level's populations receive the momentum $\Delta\mathbf{F}/4$ (in lattice units of the lattice) so that both levels keep the same velocity. `STARTUP ramp=` and `hydro=1` run with levels: the far-field faces are boundary data of the lattice, the frame acceleration reaches the level as half the lattice's force, and a level started hydrostatic continues the lattice's density profile. A fluid accelerated uniformly stays uniform across a level to FP32 rounding (a few $10^{-6}$ of the velocity).
  - **Accuracy.** Second order: on a force-driven channel with a refined square (2D and 3D), the velocity jump along a line across the level face is $3.9 \cdot 10^{-3}$ and $9.8 \cdot 10^{-4}$ of the centre velocity at channel widths 16 and 32. The transfer between the levels alone changes the mass by $-3.9 \cdot 10^{-8}$ (width 16) and $-4.7 \cdot 10^{-9}$ (width 32) of the total per step on that channel (third order); a correction after every step removes it: the mass the level gained beyond what the lattice moved into the cells under it (and the difference left by the previous restriction and by the rounding of the previous correction) is taken out of the non-solid fine cells next to the ghost layer as $w_i\,\delta\rho$, which leaves their momentum and non-equilibrium part unchanged. With the correction the composite mass of `LEVEL STATS` stays within FP32 rounding of that of the lattice without the level: on the channel above, $|\Delta m|/m$ below $10^{-11}$ per step after the start-up and $4 \cdot 10^{-7}$ over $2 \cdot 10^5$ steps at width 32 (without the correction $10^{-3}$), $5 \cdot 10^{-12}$ per step in 3D, and on a lid-driven cavity with a level in its centre the same $10^{-11}$ per step as without the level, also with a staircase object on the level. The correction moves the velocity by less than the discretization error (channel and Couette errors unchanged, second order). A uniform flow stays uniform up to FP32 rounding, which accumulates as a drift of the total momentum of a few $10^{-8}$ of itself per step in a closed periodic box.
  - **Where.** On a refined axis the box keeps 3 cells from the lattice faces; an axis that the box spans completely on a periodic lattice is periodic on the level as well (no interface on that axis). All cells within 3 cells of the box are plain fluid (no wall, inlet or outlet face, no solid cell), except the cells of objects that lie inside the level (`level=2`). The rule per object, on the refined axes with cell indices $i$: the object is on the level when all its cells satisfy $x_0 + 3 \le i < x_1 - 3$; it is outside and does not matter when none of its cells satisfies $x_0 - 3 \le i < x_1 + 3$ on every refined axis; otherwise (it is cut by the box, or lies partly or wholly in the 3-cell band inside or outside a face) the refinement is off and `stderr` reports `refinement off: object <id> crosses the level face ...`. Solid cells that belong to no object always count as not plain fluid. On a lattice that does not meet these conditions, or that is thermal, compressible, free-surface, multi-domain, carries scalars, IBM markers, particles, `RHEOLOGY`, `MHD`, `POROUS`, `VFORCE`, `bulk=`, `FROZEN_FLOW 1`, or a moving object, the refinement is off and `stderr` reports `omp-lbm: refinement off: <reason>` once; the run continues on the lattice. A feature added after `START` (for example an object moved next to the level) switches the refinement off at the next `STEP` the same way, and the lattice continues from its complete state. `stderr` at `START`: `omp-lbm: refinement: <n> level(s), <cells> fine cells`.
  - **Objects on a level** (`level=2`). An object posed before `START` whose cells lie inside a level is voxelized on the level with its geometry scaled by two about the level origin (same velocity, half the angular velocity in fine units); its curved-wall links (`ibb=1`) or staircase links are evaluated in every fine step and its force and torque are the momentum exchange on the level, averaged over the fine steps of the `STEP` block and returned in lattice units ($\mathbf{F} = 2^{1-D}\,\mathbf{F}_f$, $\mathbf{T} = 2^{-D}\,\mathbf{T}_f$). The lattice cells under the object stay solid and are not restricted. `IBB STATS` counts the links of such objects on the level (about $2^{D-1}$ times their number on the lattice). Measured on the Schäfer-Turek 2D-1 cylinder (Re = 20, peak lattice velocity 0.03): $C_D$ is 5.703 on a lattice of 10 cells per diameter, 5.596 with a level around the cylinder and its near wake, 5.621 on a uniform lattice of 20 cells per diameter (reference 5.5795, Schäfer & Turek 1996); an inclined channel whose walls lie on a level converges at second order. An object entering or leaving a level, posed again or changed after `START`, and moving objects switch the refinement off with a reason. The mass the curved-wall links of a level change is corrected at the wall in closed and periodic boxes (`IBB MASS`) and stays in the fluid in boxes with open faces, where it leaves with the flow as on the lattice; the level's mass correction leaves it alone (on the Schäfer-Turek 2D-1 case with a level, `removed` of `LEVEL STATS` is $-0.25$ over $3.4\times10^4$ steps, $2.8\times10^{-5}$ of the lattice mass, instead of $-1.23$ when it also put back the change of the links).
  - **Outputs.** Probes inside a level (at least a quarter cell from its faces on refined axes) are sampled on the level; `FIELD`, `VOLUME` and `BUDGET` use the lattice, whose cells under a level hold the restricted level solution. `SAVE` / `RESTORE` include the levels.
* `LEVEL STATS` (`level=1`, after `START`): replies
  ```
  @@OMP LEVELS <n> <mass>
  @@OMP LEVEL <id> <x0> <y0> <z0> <x1> <y1> <z1> <cells> <level_mass> <removed>     one per active level
  @@OMP END
  ```
  `cells` counts the fine cells of the level (ghost layer excluded), `level_mass` their density sum over $2^D$, `removed` the mass taken out of the level by the conservation correction since `START` (lattice units; negative when mass was added), and `mass` the composite mass: the fluid cells of the lattice outside the levels plus the level masses. `LEVELS 0` when the refinement is off.
* `PROBEMODE linear|nearest` (`probe=2`, before or after `START`): `nearest` samples the cell that contains each probe (the behavior of helpers without `probe=2`); `linear` (default) restores the interpolation.
* `VFORCE id n` + `n × 6` `f32` `(x, y, z, fx, fy, fz)`: registers, updates, or removes (`n = 0`) volume force field set `id`.
* `SLICE axis index w h`: configures 2D `FIELD` plane output along `axis` (`x | y | z`) at slice `index`, box-filtered to `w × h` pixels (2D forces `axis=z`, `index=0`).
* `VOLUME w h d`: configures 3D `VOLUME` output box-filtered to `w × h × d` blocks (`0 0 0` disables; 3D only).
* `SAVE` / `RESTORE`: takes zero arguments. `SAVE` snapshots the lattice state (including `CompressibleCfg`, `comp_e`, and `t_buf` when `comp=1`), `IBM` sets, `PSEED` particle sets, and `VFORCE` sets in memory and replies with `@@OMP SAVED <bytes>` before `@@OMP END` (codec version 3). Returns `ERR` when `fs=1`, moving voxelized objects, `TWALL`, `SOURCE`, `QWALL`, `SCALARS`, or `REACT` are active. `RESTORE` verifies matching lattice configuration plus `IBM`/`PSEED` set parity and restores the snapshot.
* `BUDGET`: takes zero arguments (requires `START`). Replies with `@@OMP BUDGET <m> <px> <py> <pz> <m_pool> <px_pool> <py_pool> <pz_pool> [<th_excess> <th_pool>]` (when `fs=1`, `m` sums $\sum_{\text{FS\_FLUID}} \rho + \sum_{\text{FS\_INTERFACE}} m$ and excludes `FS_GAS`; when `comp=1`, the last two entries report total fluid energy $\sum E_{\text{tot}}$) plus `@@OMP SCALBUDGET <S_1> … <S_{ns+nt}>` when `SCALARS` is active, followed by `@@OMP END`. The `_pool` entries add, for each solid cell, the populations its fluid neighbors sent into it as the bounce-back they become; solid cells of objects with curved-wall links add none (their links reflect within the step).
* `QUIT`: exits cleanly with status `0` (no reply). EOF on `stdin` also exits cleanly.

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

#### `CONTACT_ANGLE deg` (before or after `START`)
Sets the static wall wetting contact angle $\theta_w \in [0^\circ, 180^\circ]$ (default `90.0` = neutral) used when adjusting interface normals at `FS_INTERFACE` cells adjacent to solid wall cells prior to curvature calculation.

#### `WAVE face amp period depth jonswap_gamma n_comp` (before `START`, `fs=1` only)
Configures a numerical wave-maker boundary on domain face `face` (`x0 | x1 | y0 | y1 | z0 | z1`) with wave amplitude `amp` [cells], peak period `period` [steps], still-water depth `depth` [cells], JONSWAP peak enhancement `jonswap_gamma` (`<= 0` or `n_comp <= 1` for regular monochromatic Airy wave), and spectral component count `n_comp` (`1..=256`). Uses Airy dispersion + Wheeler stretching + 1-period cosine ramp to prescribe time-varying free-surface elevation $\eta(t)$ and orbital velocity $(u_n, u_v)$ along the boundary layer.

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

#### `DEP_FIELD id <off | alpha uniform gx gy gz | alpha grid nxg nyg nzg>` (+ grid payload)
Attaches or removes a dielectrophoretic force field $\mathbf{F}_{\text{DEP}} = \alpha_{\text{lat}} \nabla |\mathbf{E}|^2$ on particle set `id` (`0 … 255`), allowed before or after `START`.
* `alpha` is a signed finite `f64` prefactor $2\pi r^3 \varepsilon_m \operatorname{Re}[f_{\text{CM}}] \Delta t^2 / (\rho_0 \Delta x^4)$ (negative values select negative DEP, nDEP).
* `uniform gx gy gz` applies uniform $\nabla |\mathbf{E}|^2$ in `f64` pre-multiplied on the host (`alpha * grad`) to avoid `f32` underflow.
* `grid nxg nyg nzg` reads a binary SoA payload of `3 × nxg × nyg × nzg` little-endian `float32` values (`[gx, gy, gz]`), normalizes on the host against $\max|\nabla|\mathbf{E}|^2|$, and samples trilinearly on each sub-domain.

---

### Magnetohydrodynamic Lorentz Forcing

#### `MHD <Bx> <By> <Bz> <sigma_lat> [Ex=<f> Ey=<f> Ez=<f> wc=<c_w>]` | `MHD off`
Enables semi-implicit Guo-consistent Sherman–Morrison Lorentz body forcing $\mathbf{F}_L = \sigma_{\text{lat}} (\mathbf{E}_{\text{tot}} + \mathbf{u} \times \mathbf{B}) \times \mathbf{B}$ inside the hydrodynamic collision and macroscopic velocity kernels (`ERR` if `fs=1`).
* `Bx, By, Bz`: magnetic induction $\mathbf{B}$ in Tesla (`T`), `sigma_lat = sigma_phys * dt / rho_0 >= 0`.
* `Ex, Ey, Ez`: fixed lattice-scaled electric field $\mathbf{E}_{\text{phys}}\,\Delta t / \Delta x$ (default `0`).
* `wc`: Hartmann wall conductance ratio $c_w = \sigma_w t_w / (\sigma L)$. `wc = -1` (default) uses fixed `E`; `wc >= 0` adds the dynamic induced transverse field $-\frac{1}{1+c_w}(\bar{\mathbf{u}} \times \mathbf{B})$ from the domain-averaged fluid velocity $\bar{\mathbf{u}}$.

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
* Clients read the sub-domain layout from `DOMAINS`/`DOMAIN`: sub-domain `sub_id` owns interior global cell box `[x0, x0+nx) × [y0, y0+ny) × [z0, z0+nz)` on `device_id` (`runtime` ∈ `{wgpu, cuda}`).

---

### `STEP n revox field`
Advances the lattice by `n` LBM time steps (re-voxelizing moving objects every `revox` steps, updating `FS`, `PART`, `SCAL`, `REACT`, `IBM`, `TWALL`, `QWALL`, and `F`). Reply block (in order):
```
@@OMP STEP <t (total LBM steps)> <max |u| of the fluid> <MLUPs of this call>
@@OMP HEAT <Σ (T − 1) over fluid cells>                  thermal=1, field=1 only
@@OMP TRANGE <tmin> <tmax>                                 thermal=1 or comp=1, 3D global cadence
@@OMP COMP <rho_min> <rho_max> <ma_max>                    comp=1, fluid/moving extrema cadence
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
  - `interface area`: estimated surface area $\sum_{\text{non-solid}} |\nabla_{\text{PY}} \varphi|$ (summed over the fluid, interface, and adjacent gas band excluding solid wall cells, in cells²; in 2D, interface perimeter in cells), using the normalized Parker–Youngs weights ($1/32$ denominator for 3D $4/2/1$ weights, $1/8$ denominator for 2D $2/1$ weights).
* **`PART`** (emitted per active `PSEED` set):
  - `n_out`: number of active particles emitted after applying `stride` (`0` if empty or all exited).
  - `bytes`: `n_out * 6 * 4`. When `bytes > 0`, immediately followed by `n_out × 6` little-endian `float32`: `(x, y, z, vx, vy, vz)` per emitted particle in global cell coordinates and lattice velocity units.
  - `PART` binary payloads are routed by `omp-core/src/cfd/helper.rs` into a dedicated `Reply` field (`Reply.part`, mirroring `IBMF` $\to$ `Reply.ibm`) so `PART` payloads do not displace `FIELD` or `VOLUME`.
* **`FIELD` and `VOLUME` payloads when `fs=1`:**
  - The 6 standard flow planes/volumes (`u_a, u_b, u_n, rho, T, solid` for `FIELD`; `u_x, u_y, u_z, rho, T, solid` for `VOLUME`) are followed immediately by **1 additional plane/volume `phi`** (`w × h` or `w × h × d` `float32`): box-filtered mean liquid fill fraction $\varphi \in [0, 1]$ over non-solid cells of the block (`0.0` in blocks that are all solid).
  - With `SCALARS` (`fs=0`), species planes follow `solid` directly.

---

### `QUIT`
Exits cleanly with status `0` (no reply). EOF on `stdin` also exits cleanly.

---

## Errors

* `@@OMP ERR <message>` is emitted for any invalid command, out-of-range parameter, unknown `id`, incompatible feature combination (see the feature compatibility rules above), GPU initialization/allocation failure, or shader compilation failure.
* `omp-lbm` **never terminates on protocol or domain errors**; the process keeps running so the client can read `@@OMP ERR` cleanly without scraping `stderr`. Only an unrecoverable binary payload framing error (`FramingError`, stdin stream desynchronized) emits `@@OMP ERR ...` and exits with non-zero status.
