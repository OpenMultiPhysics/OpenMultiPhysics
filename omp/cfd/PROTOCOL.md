# omp-fluidx3d helper protocol (version 2)

OpenMultiPhysics runs [FluidX3D](https://github.com/ProjectPhysX/FluidX3D) (git submodule `fluidx3d/`, pinned at the
v3.9 release) in a separate helper executable that it drives step by step over pipes. FluidX3D configures its
physics at compile time (`defines.hpp`), calls `exit()` on errors and prints to the console, so a helper process
keeps all of that out of the application and allows several configurations side by side:

| Executable                    | Lattice | Precision | Extensions                                                             |
|-------------------------------|---------|-----------|------------------------------------------------------------------------|
| `omp-fluidx3d-2d`             | D2Q9    | FP32      | VOLUME_FORCE, FORCE_FIELD, EQUILIBRIUM_BOUNDARIES, MOVING_BOUNDARIES   |
| `omp-fluidx3d-2d-thermal`     | D2Q9    | FP32      | the same + TEMPERATURE                                                 |
| `omp-fluidx3d-3d`             | D3Q19   | FP16S     | the same + SUBGRID (Smagorinsky–Lilly LES)                             |
| `omp-fluidx3d-3d-thermal`     | D3Q19   | FP16S     | the same + SUBGRID + TEMPERATURE                                       |

All use the SRT collision operator and no GRAPHICS. (TRT was evaluated on every CFD test model and example: it removes most
of the τ dependence of the bounce-back wall — Stokes sphere with 8 cells across at τ = 0.7 / 0.93 / 1.5: SRT +0.8 / −3.7 /
−13.2 %, TRT −3.0 / −3.7 / −5.3 % — but near τ ≈ 0.93, where the examples run, it is not more accurate everywhere: the
resolved natural-convection film coefficient moves from +6 % to +9 % above Morgan's correlation, the fan thrust of the
heat-sink example from −0.6 % to −5.9 % of the value it states (2000 rpm), the cylinder at Re = 100 from St 0.167 to 0.169
(C_d 1.45 → 1.43), the propeller thrust from 2.81 to 2.88 N, the sinking cylinder from −3.9 to −3.1 % (history-force
estimate −4.1 %); moving-body drag, Stokes drag at τ ≈ 0.93, conduction and stability are the same. SRT is kept; the run
log warns above τ = 1.2.) They are built by `omp/cfd/CMakeLists.txt`
(`scripts/build_fluidx3d.sh`) from a copy of `fluidx3d/src` whose `defines.hpp` is rewritten for the variant
(altered build configuration, marked as such in the generated file) and whose `kernel.cpp` / `lbm.cpp` are altered
copies (marked as such): `update_force_field()` does the Galilean-invariant momentum exchange over the links of solid
cells to fluid cells, with the moving-wall term (Wen et al. 2014; the original sums all DDFs of a solid cell, which
is wrong on moving solids), and the thermal variants apply the Boussinesq buoyancy alone, `−f·β·(T−1)`, instead of
`f·(1 − β·(T−1))` (the constant part would make the fluid fall through open far-field faces), and add a moving-wall term
`T_w·(c_i·u_w)` (D3Q7; `T_w` the temperature of the receiving fluid cell as of the last `update_fields()`, which the
helper calls before every re-voxelization block of moving objects) to the temperature DDFs that a cell next to a moving
solid loads from it (without it a moving body does not push the heat of the volume it sweeps: heat piles up ahead of it,
and the temperature field of a body moving at `u_lat` = 0.1 through fluid at a uniform temperature grew without bound; with
a fixed `T_w = 1` it made a heat sink of `(T − 1)·u_w` ahead of a body in warm fluid and a source behind it). `main.cpp` and
`setup.cpp` of FluidX3D are replaced by `omp/cfd/omp_fluidx3d.cpp`. The immersed boundary kernels of the `IBM` command
(`omp/cfd/omp_ibm.cl`) are spliced into the OpenCL C code of the altered `kernel.cpp`, and an altered `lbm.hpp` gives
the helper access to a domain's DDFs and device for them. Output: `build/fluidx3d/bin/`; packages: `lib/fluidx3d/`.

## Transport

* The helper reads commands from **stdin** (C stdio, binary mode on Windows) and writes protocol messages to
  **stdout** (C stdio, binary mode, flushed after every message block). Everything FluidX3D prints (`std::cout`) is
  redirected to **stderr**, which OpenMultiPhysics shows in the run log. `std::cin` is detached (empty), so a
  FluidX3D `wait()` / "Press Enter to exit" returns at once.
* Commands are single text lines, tokens separated by spaces, terminated by `\n`. Some commands are followed by a
  binary payload of little-endian `float32`.
* Every protocol line the helper writes starts with `@@OMP ` and ends with `\n`. Some replies are followed by a
  binary payload (sizes given in the line). Lines without the prefix may be ignored by the client.
* Every command gets exactly one reply block that ends with `@@OMP END` (or a single `@@OMP ERR <message>` line,
  after which the helper may exit). A FluidX3D fatal error ends the process; the client then reports stderr.
* **All quantities are in lattice units** (cell size 1, LBM time step 1, fluid density 1, temperature 1 = reference).
  OpenMultiPhysics does every unit conversion. Coordinates are **cell coordinates** of the box: cell `(x, y, z)`
  spans `[x, x+1)`, so the box is `[0, Nx] × [0, Ny] × [0, Nz]` and the center of cell `n` is `(x+0.5, y+0.5, z+0.5)`.
  (FluidX3D's `Mesh` / `position()` use box-centered coordinates: the helper converts.) 2D runs have `Nz = 1` and
  use only x, y (z of positions is 0.5).

## Commands

### `HELLO`
```
@@OMP HELLO proto=2 fluidx3d=v3.9 dim=<2|3> thermal=<0|1> fp=<FP32|FP16S> volume=1 ibm=2 gforce=1 species=1 react=1 heat=2 ibmp=1 save=1
@@OMP END
```

`ibmp=1`: marker sets take mode bit 4 (closed surface) and `STEP` reports their enclosed fluid (`IBMP`). `save=1`: `SAVE`
and `RESTORE` (the lattice of a strongly coupled fluid–structure step).

`heat=2`: the heat of thermal shells is summed over every LBM step (not sampled once per re-voxelization block), `TWALL`
takes a ramp and replies with the shell size, `STEP … 1` adds the `HEAT` line (thermal variants), `QWALL` cells follow
objects that move within a call, and the moving-wall term of the temperature DDFs uses the local fluid temperature.

Version 2 adds the transported scalars and sources (`SCALARS`, `SPINIT`, `SPFACE`, `SOURCE`, `QWALL`, the `SCAL` and
`SCALBUDGET` replies, species values on `P` lines and species planes after the six of `FIELD` / `VOLUME`), advertised by
`species=1`. Without `SCALARS`, sources or `QWALL` every reply is as in version 1. Reactions of the transported species
(`REACT`, the `CHEM` reply) and the far-field inflow of the scalars (`SCALIN`) are advertised by `react=1`; they add lines,
so clients that do not know them can ignore them.

### `DEVICES`
Lists the OpenCL devices (without creating a context on them; no error when there are none).
```
@@OMP DEVICES <n>
@@OMP DEVICE <id> <memory MB> <compute units> <is_gpu 0|1> <name with spaces to end of line>
...
@@OMP END
```

### `INIT Nx Ny Nz nu fx fy fz alpha beta device`
Creates the lattice (`LBM(Nx, Ny, Nz, nu, fx, fy, fz, 0, alpha, beta)`; `alpha`, `beta` are ignored / must be 0 in
the non-thermal variants; note that FluidX3D's D3Q7 temperature lattice diffuses with `alpha/2` (its relaxation time is
`2·alpha + 1/2` with a lattice speed of sound of 1/2), so OpenMultiPhysics sends twice the diffusivity it wants; 2D variants need `Nz = 1`). `fx fy fz`: volume force per cell (the thermal variants use it
as the gravity of the Boussinesq buoyancy `−f·β·(T−1)`; send 0 otherwise). `device`: OpenCL device id, `-1` =
FluidX3D's automatic choice (fastest device). All cells start as fluid at rest, `rho = 1`, `T = 1`.
```
@@OMP OK <Nx> <Ny> <Nz> <device id> <device memory MB> <host bytes per cell> <device bytes per cell> <device name …>
@@OMP END
```

### `BOUNDARY face type ux uy uz rho T`
Sets one face layer of cells (`face` ∈ `x0 x1 y0 y1 z0 z1`; `z0 z1` ignored in 2D):

* `periodic` — nothing (FluidX3D is periodic by default)
* `wall` — `TYPE_S` (no-slip; with `ux uy uz` ≠ 0 a moving wall: the cells get that velocity)
* `farfield` — `TYPE_E` with `rho`, velocity `(ux, uy, uz)` (free stream / inflow / outflow); in the thermal variants
  also `TYPE_T` with temperature `T` (free-stream temperature)
* `twall` (thermal variants) — `TYPE_S` on the face layer and `TYPE_T` with temperature `T` on the layer inside it

Applied at the next `START` (before) or immediately (after; then rewritten on the device).

### `INITFLOW ux uy uz T`
Initial velocity (and temperature) of all fluid cells (before `START` only).

### `FARFIELD ux uy uz`
New velocity of every `farfield` face cell (after `START`: the face slabs are rewritten on the device; the interior
is untouched).

### `GFORCE fx fy fz` (non-thermal variants)
Uniform volume force on every fluid cell (lattice units, per cell; FluidX3D's `set_f`), e.g. the fictitious force
`−a·Δt²/Δx` of a box that accelerates with a followed body. Takes effect at the next time step. The thermal variants
answer `ERR` (their volume force is the gravity of the Boussinesq buoyancy, set by `INIT`). Advertised by `gforce=1`.

### `BUDGET` (diagnostics)
Total mass and momentum of the fluid cells (neither solid nor far-field), lattice units, summed in double precision on
the host (reads the whole density and velocity fields: slow on large lattices), and the same for the whole lattice's
"pool" (see `POSE`: the fluid cells' DDFs with the moving-wall term plus the DDFs on their way through solid cells,
counted as reflected), which streaming, collision, bounce-back and re-placements conserve. After `START`.
```
@@OMP BUDGET <Σρ> <Σρ·u_x> <Σρ·u_y> <Σρ·u_z> <pool mass> <pool momentum x> <y> <z> [<ΣT> <heat pool>]
@@OMP END
```
The thermal variants add the heat of the fluid cells (Σ T) and the heat pool of the lattice (temperature × cell volume).
With transported scalars a second line `@@OMP SCALBUDGET <I_1> … <I_ns+nt>` gives their inventories Σ ρ·Y over the fluid
cells (passive temperature: Σ ρ·θ).

### `OBJECT id kind marker`
Declares object `id` (0 … 255): `kind` = `mesh` (3D: triangle mesh, payload follows) or `poly` (2D: polygon, payload
follows). Payload:
* `mesh`: next line `MESH <ntri>`, then `ntri × 9` float32: triangles (p0, p1, p2) in **object-local lattice
  coordinates** (the object's reference point at the origin).
* `poly`: next line `POLY <nvert>`, then `nvert × 2` float32: a closed polygon (x, y) in object-local lattice
  coordinates (orientation arbitrary).

`marker`: `0` = plain `TYPE_S`, `1` = `TYPE_S|TYPE_X`, `2` = `TYPE_S|TYPE_Y`, `3` = `TYPE_S|TYPE_X|TYPE_Y`
(FluidX3D's voxelizer keeps objects of different markers apart, but releases every solid cell of the marker whose
velocity matches the one it would set there). The helper keeps the owner object of every solid object cell and, around
every voxelization, gives the solid cells of the marker that the object does not own (other objects, resting walls of
marker 0) a NaN velocity, so they are never released; force sums, thermal shells and re-placements use the owned cells
only. Any number of objects may share a marker; objects that overlap physically take each other's cells (the one
placed later owns them).

### `POSE id cx cy cz qw qx qy qz vx vy vz wx wy wz`
Pose of an object: reference point `c` (cell coordinates), orientation quaternion `q` (object-local → box), linear
velocity `v` of the reference point and angular velocity `w` (lattice units, box frame). The helper places the
object there with FluidX3D's device voxelizer (`voxelize_mesh_on_device(mesh, flag, c, v, w)`; 3D: the transformed
mesh; 2D: the polygon extruded into a prism with rays along z, so cells whose center is inside the polygon become
solid): solid cells get the velocity `v + w × (p − c)`, cells a moving object leaves become fluid with equilibrium
DDFs at that velocity, then the moving-boundary flags are updated. A moving object is moved in two voxelizer passes
over the union of its old and new bounds: the new shape with the old velocities (so exactly the old cells outside the
new shape match their stored velocity and become fluid, while the cells that stay solid keep their DDFs), then the new
shape with the new velocities. The cells it leaves get equilibrium DDFs at the old wall velocity and the mean density
of their fluid neighbors, both as the DDFs they send out at the next time step and as those arriving from their solid
neighbors. The move is conservative: the fluid content of the cells around the object (the DDFs its fluid cells load at
the next step, moving-wall term included, plus the DDFs on their way through solid cells, counted as reflected) is
summed before and after the move; the momentum difference goes into the object's force as an impulse (exact momentum
balance of fluid and object), and the mass is corrected per changed cell so that a covered fluid cell takes exactly 1
from the fluid and a cell left gives exactly 1 (the moving bounce-back, with FluidX3D's wall density 1, puts the swept
volume at density 1 into the fluid ahead and takes it behind); the rest of the covered cell's mass, or the missing
mass of a refilled one, is put on or taken from the fluid cells around it at rest. An object whose bounds reach a pair of
periodic faces is also voxelized as its periodic images (shifted by the box size; FluidX3D's voxelizer does not wrap), so it
can cross a periodic face; forces, re-placements and thermal shells run over the images, torques use the nearest image.
Face cells (far field, walls, the fixed-temperature layer of a temperature wall) that a moving object covered and leaves
get their face back (the voxelizer would leave plain fluid there: holes in walls, lost far-field cells). Where a wall cell keeps being solid but
gets a new velocity (an accelerating or turning object), the DDFs already on their way through it keep the moving-wall
term of its old velocity, with which the momentum exchange has booked their reflection. In the thermal variants the temperature DDFs are treated the same way
(their pool: the temperature the fluid cells load, moving-wall term at the reference temperature 1 included, plus the
temperature DDFs on their way through solid cells; a covered cell takes its own heat and a cell left gives its refill heat,
the heat the moving-wall term added in the block beyond the reference temperature 1 is taken back and the remainder of
those targets is shared by the events, so that the block and the move change the heat exactly as with the reference
temperature (a covered cell 1, a cell left 1); the rest goes to or comes from the fluid cells around them), so an
adiabatic body moving through a closed box keeps its heat. A closed box therefore keeps its
mass up to the change of the object's cell count. A resting object is removed first (a voxelization of an empty mesh over its bounding
box) and placed again. Objects with `v = w = 0` are voxelized once and kept static until the next `POSE`; a `POSE` of a resting object at its
current pose (OpenMultiPhysics poses every object at every exchange) leaves it as it is.
Objects and face layers: a wall face takes the cells of an object in its layer (they are wall cells, owned by no object);
an object keeps its solid cells in a far-field layer (a body that reaches out of the box, e.g. a ground slab, stays solid up
to the face at any resolution; the far field comes back with its values when the object leaves the cells). The cells of the
layers of non-periodic faces are left out of every object's force and torque: their lattice links across the face wrap to
the opposite face (FluidX3D's neighbors are periodic), so their momentum exchange would count links that do not exist.
Between two `POSE` commands a moving object is advanced by the helper itself (constant `v`, `w`) every `revox` time
steps (see `STEP`). Sent before `START` for the initial placement.

### `TWALL id T [T1]`, `TWALL id off` (thermal variants)
Resolved heat transfer of object `id`: after every voxelization the fluid cells next to the object (6-neighborhood)
become `TYPE_T` cells (its thermal shell), those of the previous placement are released (`T` left as is, flag cleared).
Before every LBM step of the next `STEP n …` call the shell cells get the wall temperature
`T + (T1 − T)·(s + ½)/n` (step `s` = 0 … n−1; without `T1` constant `T`; after the call `T1` holds) and the heat they give
the fluid in that step is added to per-cell sums on the device (kernel `omp_shell_step`, Kahan-compensated, read once per
call and before every rebuild of the shell). A new value does not rebuild the shell. `TWALL id off`, or a single temperature below 0 (`TWALL id -1`, as in version 1),
switches it off again (adiabatic object). With a ramp (`T1` given) every finite lattice temperature is a wall
temperature, also below 0 (a wall colder than T0 by more than the temperature scale): OpenMultiPhysics always sends
the ramp form. Reply when the object is placed (after `START`):
```
@@OMP TWALL <id> <shell cells>
@@OMP END
```

### `SCALARS ns nt Dy Dt` (before `START`)
Transported scalars: `ns` species mass fractions (0 … 16) and, with `nt = 1` (non-thermal variants only), a passive
temperature θ = T − 1 (no buoyancy); `Dy`, `Dt`: their lattice diffusivities. They are advanced by conservative finite
volumes on the links of the velocity set with the lattice's own mass fluxes (`J_i`: the DDF a cell sends along `c_i` minus
the one it receives back; links to solids carry nothing), Lax-Wendroff van Leer limiter shared by all species and their
rest, diffusion over the axis links, after every block of at most 8 LBM steps with substeps from the positivity limit
(kernels `omp_sc_*` in `omp_ibm.cl`). Every species stays within 0 … 1 and Σ Y_k ≤ 1 (the rest is the lumped
remainder); a uniform field stays uniform; species mass and heat are conserved up to the lattice's own density change
(acoustic transients). Far-field cells hold their composition and temperature (inflow), and the links to them carry
the convective flux only (Danckwerts conditions: an inflow face supplies exactly `J·Y_far`, an outflow face takes `J·Y`
with zero gradient, no diffusive exchange through the far field); walls and solids: no flux. Initial composition 0 (see `SPINIT`), initial θ from `INITFLOW`, far-field θ from
`BOUNDARY … T`. Device memory: 8·(ns + nt) + 6 bytes per cell.
```
@@OMP SCALARS <ns> <nt> <device bytes per cell>
@@OMP END
```

### `SPINIT Y1 … Yns` (before `START`)
Species composition of the initial fluid and of far-field faces without `SPFACE` (each 0 … 1, together ≤ 1).

### `SPFACE face Y1 … Yns`
Species composition of the far-field cells of a face (the inflow there). After `START` the face cells are rewritten.

### `SOURCE id n m h T Y1 … Yns` + payload
`n × 3` float32: points (cell coordinates); the source acts on the fluid cells nearest to them (each once, non-fluid cells
dropped). After every LBM step it adds the mass `m` (lattice, the whole set, split equally over its cells) at rest to the
DDFs of its cells (`omp_add_mass`); in the thermal variants it adds the heat `m·T + h` (temperature × cell volume) to their
temperature DDFs (`omp_add_heat`); the transported scalars get the mass with composition `Y` and temperature θ = T − 1
plus the heat `h` (passive temperature) as source terms. `id` 0 … 65534; `n = 0` removes it. Sources make `STEP` run step
by step. A source of the same points keeps its cells (new values only). Jet momentum: a `VFORCE` on the same points.
```
@@OMP SOURCE <id> <cells>
@@OMP END
```

### `QWALL id h`
Heat `h` per LBM step (temperature × cell volume) into the fluid cells next to object `id` (6-neighborhood of its own solid
cells, not fixed-temperature or far-field cells; found again where the object moved, also after every re-voxelization
inside a `STEP` call): the thermal variants' temperature lattice (cells that are not fluid any more are skipped), or the
passive temperature (needs `SCALARS … 1 …`). `h = 0` removes it.
```
@@OMP QWALL <id> <cells>
@@OMP END
```

### `REACT nr p dt cap th_lo th_hi winv_rest smax` + payload (after `SCALARS`; `react=1`)
Reactions of the transported species: `nr` global one-step reactions (0 … 4; `0` removes them, no payload), each burning a
fuel species with O2, advanced in every fluid cell after each update of the scalars over the same LBM steps (operator
splitting; kernel `omp_ch_react` in `omp_ibm.cl`). Payload: `64 + ns + nr·(10 + ns)` float32:

* the temperature [K] at 64 lattice temperatures θ evenly from `th_lo` to `th_hi` (θ = the passive temperature, or
  `T − 1` of the temperature lattice; the temperature of the rates is interpolated, clamped at the ends);
* `1/W_k` [kmol/kg] of the `ns` species (`winv_rest`: of the lumped rest);
* per reaction: `ln A` (rate ω = A·exp(−Ta/T)·c_F^m·c_O^n in kmol/(m³·s), concentrations c = ρ_g·Y/W in kmol/m³ of the
  ideal gas ρ_g = p/(R_u·T·Σ Y/W) at the pressure `p` [Pa]), `Ta` [K], `m`, `n`, the species indices of the fuel and of
  O2 (0 … ns−1, as float), `W_F`, `W_O` [kg/kmol], `s_O` (O2 mass per fuel mass), `dθ` (lattice temperature rise per unit
  fuel mass fraction burned; 0: the temperature is left alone) and the mass change of every species per unit fuel mass
  burned (`ns` values: −1 for the fuel, −`s_O` for O2, the products positive).

`dt`: seconds per LBM step; `cap`: the largest rise of θ by one reaction in a chemistry substep; `smax`: substeps per cell
and update at most (1 … 4096; the last one takes the rest of the time). Per substep h the fuel equivalent of the limiting
reactant Z = min(Y_F, Y_O/s_O) decays as Z·exp(−λ·h), λ = ω·W_F/(ρ_g·Z), with λ at the midpoint state of the substep
(second order; never more burns than is there, every Y stays ≥ 0), and h is short enough that no reaction raises θ by
more than `cap`. The heat goes into the passive temperature (`SCALARS … 1 …`) or, thermal variants, into the temperature
DDFs of the cell (cell mass × Δθ, temperature × cell volume; fixed-temperature cells do not react); without either the
kinetics run at θ = 0. Far-field and solid cells do not react. Allowed before and after `START` (sent again after a
`SCALARS`, which clears the reactions).
```
@@OMP END
```

### `PROBES n` + payload
`n × 3` float32: sample points (cell coordinates). Replaces the previous list. Sampled after every `STEP`
(nearest cell; 2D: z ignored).

### `VFORCE id n` + payload
`n × 6` float32: `x y z fx fy fz`, a volume force (lattice units, per cell) on the cell nearest to each point (cell
coordinates; forces of points in the same cell add up). Replaces the previous set of the same `id` (`n = 0` removes
it). The forces stay in FluidX3D's force field `F` of those fluid cells (`FORCE_FIELD`) until replaced, also across
re-voxelizations of objects. Used for actuator disks. Before or after `START`.

### `IBM id n cx cy cz vx vy vz wx wy wz mode` + payload
Immersed boundary marker set `id` (0 … 255, its own id space): `n × 10` float32 `x y z vx vy vz a nx ny nz` per marker —
position (cell coordinates) and velocity (lattice units, box frame) at the upload, the surface area the marker stands for
(cells²; 2D: a length in cells, the marker volume is `a × 1` cell) and its unit normal (zero: no probes). `mode`: bit 1
log-law wall model, bit 2 two-sided surface (shells), bit 4 closed surface with outward normals (`ibmp=1`: the enclosed
fluid is reported, `IBMP`). `c`, `v`, `w`: rigid motion of the set at the upload
(reference point, its velocity, angular velocity; box frame). After `k` LBM steps a marker is at
`X = c + v·k + R(w·k)·(X0 − c + vr·k)` with the velocity `V = v + w × (X − c − v·k) + R(w·k)·vr`, where
`vr = V0 − (v + w × (X0 − c))` is its own (deformation) velocity in the upload frame; spinning markers stay on their
circles between two uploads.

Before every LBM time step (while a set exists, `STEP` runs step by step) the kernel `omp_ibm_force` interpolates the
density and the velocity at each marker (trilinear over the 8 cells around it, 2D: bilinear; fluid cells from their DDFs
with half the force field — the Guo-forcing velocity —, solid and equilibrium cells from their stored velocity) and
updates the marker's force density `f ← f + 2ρ(V − u)` (direct forcing in incremental form: exactly the explicit
direct forcing of an isolated marker, overlapping markers converge to it over the steps); `omp_ibm_spread` takes the
previous spreading `f_old·a` back out of the force field `F` and spreads `f·a` with the same weights onto the fluid
cells around the marker (renormalized over them; solid and equilibrium cells get none). `IBMCFG` sets how many such
passes run per time step (multi-direct forcing: each pass corrects the forces with the velocity the previous one left).

Periodic faces: marker positions need not lie in the box. The cells of a stencil (and of the enclosed-fluid box below)
are wrapped across the faces as the lattice streams, so a set that straddles or crosses a pair of periodic faces keeps
its whole stencil (send the positions unwrapped, e.g. the body's position in the box frame). Across a face that is not
periodic the wrapped cell lies in a wall or far-field face layer (not fluid): such a cell is left out, as a cell outside
the box was before.

Probes: markers with a normal sample the density at `X + h·n` (two-sided: also `X − h·n`), `h` from `IBMCFG`, outside the
diffuse forcing band. Wall model (mode bit 1): the tangential fluid velocity relative to the marker at `X + h·n` gives the
friction velocity of the log law (κ = 0.41, B = 5.2); where the probe lies outside the viscous sublayer (laminar
estimate y+ > 11) the marker's target velocity gets the log-law slip velocity at half a cell from the wall instead of
the no-slip velocity. `F` keeps every other force
(`VFORCE` updates its cells by differences; the cells of a removed or moved object lose only their solid force).

The same `n` as the previous upload keeps the marker forces reached so far (the markers are the same material points:
warm start); another `n` starts the set over; `n = 0` removes it (its forces are taken out of the fluid). Before
`START`, sets are kept and start at `START`.

Enclosed fluid (mode bit 4): at the start and at the end of every `STEP` call the kernel `omp_ibm_enclosed` sums
`φ·(1, ρu, (x − c_k) × ρu)` over the fluid cells of the markers' bounding box (two cells around it, at most one box length, wrapped across
periodic faces with each cell taken at its image next to the markers), `c_k = c + v·k` the
moving reference point, `ρu` the Guo-forcing momentum of the cell, and `φ ∈ [0, 1]` the inside fraction of the cell
center from the generalized winding number of the markers (Jacobson, Kavan & Sorkine-Hornung 2013), regularized over
the diffuse band (ε² = ¼ cell²):
`φ = Σ_k a_k (X_k − x)·n_k / (4π (|X_k − x|² + ε²)^{3/2})` (3D), `Σ_k a_k (X_k − x)·n_k / (2π (|X_k − x|² + ε²))` (2D).
Per-work-group partial sums are added in double precision on the host. The markers also accelerate the fluid inside,
whose momentum change belongs to the structure (Kempe & Fröhlich 2012): over a call the structure gets the impulse
`IBMT_F·n + (P1 − P1')` and the angular impulse about `c_m = c + v·n/2`
`IBMT_T·n + (L1_abs − L1_abs') − c_m × (P1 − P1')`, with `L_abs = L + c_k × P` about the lattice origin and `'` the
values at the end of the previous call that stepped the lattice (the first call: `P0`, `L0`). Then the momentum of the
structure and the fluid outside it is conserved exactly; the rate form `F = IBMT_F + (P1 − P0)/n` misses the fluid the
re-upload at the new pose takes into or out of the enclosed set (`P0 − P1'`). Cost: two kernel runs per call over
(box cells × markers) pair terms.

### `IBMCFG iters h`
Forcing passes per LBM step of all marker sets (1 … 8, default 1) and the distance of the pressure / wall-model probes
from the surface in cells (0.5 … 8, default 2).

### `SLICE axis index w h`
Field output plane of the `STEP … field` replies: `axis` ∈ `x y z` (normal of the plane; 2D: always `z`, `index` 0),
`index` = cell index along that axis, `w × h` = output size (box filter of the cells of the plane; ≤ the plane's
size in cells). Plane axes: normal z → (x, y), normal y → (x, z), normal x → (y, z).

### `VOLUME w h d`
Volume output of the `STEP … field` replies (3D variants only; `0 0 0` switches it off): the box box-filtered to
`w × h × d` blocks (≤ the lattice size). Advertised by `volume=1` in the `HELLO` reply.

### `START`
Applies boundaries, initial flow, objects, then `lbm.run(0)` (initialization: data to the device).
```
@@OMP STARTED <memory MB used on the device>
@@OMP END
```

### `SAVE`, `RESTORE` (`save=1`)
`SAVE` keeps a copy of the lattice on the device (DDFs, temperature DDFs, force, velocity, density, temperature fields,
flags) and on the host (the time step, the markers, rigid motions and applied forces of every marker set, the `VFORCE`
sets); reply `@@OMP SAVED <bytes>` (device memory of the copy, about one more lattice). `RESTORE` returns the lattice to
it (the saved state stays for further `RESTORE`s; a new `SAVE` replaces it). The marker sets must be the same as at the
`SAVE` (ids, marker counts). Both are refused (ERR) while an object moves (re-voxelization), with thermal shells,
sources, transported scalars or reactions. Used for the sub-iterations of a strongly coupled fluid–structure step: the
client saves at the start of the study step, and restores before each further iteration.

### `STEP n revox field`
Runs `n` LBM time steps, re-voxelizing moving objects every `revox` steps (≥ 1) with their poses advanced by
`v·k`, `w·k`. Forces and torques of all objects are evaluated after **every** LBM step: moving objects on the host
(their force jumps at each re-voxelization; a sample per block would be phase-biased), resting objects on the device
(kernel `omp_force_rest` adds the momentum exchange of their own cells, one list for all resting objects, to per-cell
sums after every step; a sample per block
would alias the lattice's high-frequency force oscillations: the mean of a call would depend on where its steps fall in
the block); the heat of thermal shells after every step. With objects, sources, marker sets or thermal shells the call runs step by step. All are **averaged** over the evaluations of the call (the fresh-cell impulses of the moves included). `field` = 1 also returns the slice. Reply:
```
@@OMP STEP <t (total LBM steps)> <max |u| of the fluid> <MLUPs of this call>
@@OMP HEAT <Σ (T − 1) over the fluid cells>                thermal variants, field = 1 only
@@OMP SCAL <substeps> <F_1> … <F_ns+nt>                 with SCALARS only
@@OMP SCALIN <G_1> … <G_ns+nt>                          with SCALARS only
@@OMP CHEM <substeps> <B_1> … <B_nr>                    with REACT only
@@OMP F <id> <fx> <fy> <fz> <tx> <ty> <tz> <q>          one per object
@@OMP IBMT <id> <fx> <fy> <fz> <tx> <ty> <tz>          one per marker set
@@OMP IBMP <id> <V> <P0x> <P0y> <P0z> <L0x> <L0y> <L0z> <P1x> <P1y> <P1z> <L1x> <L1y> <L1z>   closed sets (mode bit 4)
@@OMP IBMF <id> <n> <bytes>                             one per marker set, then the payload
@@OMP P <i> <rho> <ux> <uy> <uz> <T> [<Y_1> … <Y_ns>]   one per probe
@@OMP FIELD <w> <h> <bytes>                             only when field = 1, then the payload
@@OMP VOLUME <w> <h> <d> <bytes>                        only when field = 1 and a VOLUME is set, then its payload
@@OMP END
```
* `STEP`: the largest fluid speed needs the whole velocity field on the host: it is evaluated at every call on
  lattices of up to 2²⁰ cells, else with `field = 1` and at every 16th call (the last value in between); `nan` when the
  lattice diverged.
* `F`: force of the fluid on the object (sum of FluidX3D's `F` over the object's solid cells, `update_force_field()`),
  torque about the object's current reference point `c`, and the heat `q = Σ (T_wall − T_in)` that the TYPE_T cells
  of the object's thermal shell add to the fluid per time step, summed over every LBM step of the call and divided by `n`
  (so `q·n` is exactly the heat the lattice got in the call) (`T_in`: the temperature the thermal DDFs streaming
  into a shell cell carry before the cell is reset to `T_wall`; exact energy balance of the lattice, conduction and
  advection; 0 without `TWALL`). OpenMultiPhysics turns it into a heat flow `Q = ρ·c_p·T_scale·Δx³·q/Δt`.
* `IBMT`: force of the fluid on marker set `id` (−Σ f·a) and its torque about the moving reference point `c + v·k`,
  box frame, averaged over the LBM steps of the call (the last values when the call ran none).
* `IBMP`: enclosed fluid of a closed set: volume (Σ φ, cells) at the end of the call, momentum `P` and angular momentum `L`
  about the moving reference point at the start (0) and the end (1) of the call, lattice units (see `IBM`).
* `IBMF` payload: `n × 5` float32 per marker, means over the call: the force of the fluid on the marker in the frame of
  the upload (each step's force turned back by `R(−w·k)`: material directions of a spinning set), and the gauge
  density `ρ − 1` of the probe on the + side and on the − side (0 without probes / one-sided).
* `SCALIN`: for every scalar what entered the box through far-field links over the call (the links whose flux of that scalar
  pointed into the box, positive; convective only, see `SCALARS`); `SCAL` is the net flux (out − in).
* `CHEM`: the most chemistry substeps of a cell in an update of the call, and for every reaction the fuel it burned over the
  call (lattice mass × Y: Σ over the cells of the cell mass times the burned mass fraction); its heat is `B·q_F` with the
  heat of reaction per fuel mass the client used for `dθ`.
* `SCAL`: the most substeps per LBM step of the scalar updates of the call, and for every scalar what left the box through
  far-field links over the call (lattice: mass × Y, mass × θ; inflow negative).
* `P`: with transported species their mass fractions follow; `T` is the passive temperature (1 + θ) when there is one.
* `FIELD` payload: 6 planes of `w × h` float32, row-major (row = second plane axis): `u_a`, `u_b`, `u_n` (velocity
  along the two plane axes and the normal), `rho`, `T` (the passive temperature, else 1, in the non-thermal variants),
  `solid` (fraction of solid cells of the box-filter block, 0 … 1), then one plane per transported species (`Y_k`, mean of
  the fluid cells of the block).
* `VOLUME` payload: 6 volumes of `w × h × d` float32 (x fastest, then y, then z): `u_x`, `u_y`, `u_z`, `rho`, `T`,
  `solid`, then the species volumes, box-filtered like the plane.

### `QUIT`
Exits (no reply). End of stdin also exits.

## Errors
`@@OMP ERR <message>` for a malformed or invalid command (unknown id, wrong payload size, a command needing `START`
before it, …); the helper keeps running when it can. A FluidX3D error (no OpenCL device, not enough memory, OpenCL
compile error) prints to stderr and ends the process with exit code ≠ 0.
