# `omp-mpm` helper protocol (version 1)

OpenMultiPhysics runs its pure-Rust Moving Least Squares Material Point Method engine (`omp-mpm`, Rust + CubeCL `0.11.4` + Rayon CPU reference, MIT OR Apache-2.0) as a standalone helper executable driven step by step over UTF-8 JSON-line pipes (`stdin` / `stdout`).

All quantities are in **SI units** (`m`, `kg`, `s`, `Pa`, `N`, `N·m`, `J`, `deg` where noted).

---

## Transport

* Requests are single UTF-8 JSON objects terminated by `\n` on **stdin** (trailing `\r` stripped).
* Replies are single UTF-8 JSON objects terminated by `\n` on **stdout**, flushed immediately after every command.
* Diagnostic messages and GPU compilation logs go strictly to **stderr**.
* Invalid commands or simulation errors return `{"ok":false,"error":"<message>"}` without terminating the process, unless `stdin` hits EOF or unrecoverable stream framing error.

---

## Commands

### `hello`
Reports engine identity, protocol version, available CubeCL compute runtimes (`wgpu`, `cuda`), and enumerated devices.

Request:
```json
{"cmd":"hello"}
```

Reply:
```json
{"ok":true,"proto":1,"engine":"omp-mpm/0.5.0","runtimes":["wgpu"],"devices":[{"id":0,"runtime":"wgpu","backend":"metal","memory_mb":16384,"compute_units":0,"is_gpu":true,"shader_float32_atomic":true,"name":"Apple M3 Pro"}]}
```

### `init`
Initializes the Eulerian background grid, seeds particles inside `[seed_min, seed_max]`, selects the execution backend (`auto`, `gpu`, `cpu`), and allocates device/host buffers.

Request:
```json
{
  "cmd":"init",
  "backend":"auto",
  "device":-1,
  "params":{
    "material":"sand",
    "box_min":[0.0,0.0,0.0],
    "box_max":[1.4,1.4,0.8],
    "seed_min":[0.5,0.5,0.0],
    "seed_max":[0.9,0.9,0.4],
    "dx":0.04,
    "rho":1800.0,
    "young":500000.0,
    "nu":0.25,
    "friction_angle":30.0,
    "hardening":10.0,
    "viscosity":1.0,
    "wall_friction":-1.0,
    "ppc":8,
    "cfl":0.4,
    "gravity":[0.0,0.0,-9.81],
    "init_vel":[0.0,0.0,0.0],
    "solver_mode":"explicit"
  },
  "mesh_sdfs":[]
}
```
* `material`: `"sand"` (Drucker–Prager, Klar et al. 2016), `"snow"` (Stomakhin et al. 2013), `"soft_solid"` (compressible Neo-Hookean), `"viscous"` (weakly-compressible Tait + Newtonian viscous stress).
* `solver_mode`: `"explicit"` (default, CFL-limited) or `"implicit"` (linearized backward-Euler grid momentum solve via matrix-free PCG on CPU / damped Jacobi on GPU).
* `mesh_sdfs`: optional list of static body-local 3D regular SDF grids `{"origin":[ox,oy,oz],"h":0.01,"dims":[nx,ny,nz],"values":[...]}` referenced by `mesh_sdf_id` in `"step"` bodies.
* `wall_friction`: `>= 0.0` sets explicit Coulomb friction on all 6 domain walls; `< 0.0` picks material-appropriate automatic friction (`tan(phi)` for sand, `0.2` for snow, `0.0` for soft solid and viscous fluid).
* `backend`: `"auto"` (prefers fastest CubeCL GPU, falls back to Rayon CPU), `"gpu"` (requires CubeCL GPU), or `"cpu"` (forces Rayon CPU reference solver).

Reply:
```json
{"ok":true,"backend":"gpu","runtime":"wgpu","device_backend":"metal","device_name":"Apple M3 Pro","particle_count":8000,"total_mass":115.2,"grid_dims":[42,42,27],"dt_sub":0.0004}
```

### `step`
Advances the MLS-MPM simulation across study interval `dt` [s] (automatically subdividing into `substeps >= 1` CFL-stable steps) while applying two-way analytic SDF collision and momentum-exchange against coupled rigid bodies.

Request:
```json
{
  "cmd":"step",
  "dt":0.01,
  "include_particles":false,
  "bodies":[
    {
      "id":0,
      "kind":"sphere",
      "pos":[0.7,0.7,0.45],
      "quat":[1.0,0.0,0.0,0.0],
      "vel":[0.0,0.0,-1.0],
      "angvel":[0.0,0.0,0.0],
      "dims":[0.1,0.0,0.0],
      "offset":[0.0,0.0,0.0],
      "mu":0.5
    }
  ]
}
```
* `kind`: `"box"` (`dims = [hx, hy, hz]` half-extents), `"sphere"` (`dims = [radius, 0, 0]`), `"cylinder"` (`dims = [radius, half_length, axis_index]`), `"ellipsoid"` (`dims = [rx, ry, rz]`), `"mesh_sdf"` (with `mesh_sdf_id` referencing `init.mesh_sdfs` or inline `mesh_sdf`), `"plane"` (`dims = [nx, ny, nz]` outward normal).
* `pos`, `quat`: body reference origin position [m] and unit quaternion `[qw, qx, qy, qz]` in world coordinates.
* `offset`: shape center offset in body-local coordinates [m].
* `wrenches`: step-averaged reaction force [N] and torque [N·m] about `pos` acting **on** each rigid body (equal and opposite to the momentum impulse transferred to the continuum).

Reply:
```json
{
  "ok":true,
  "t":0.01,
  "substeps":25,
  "particle_count":8000,
  "total_mass":115.2,
  "kinetic_energy":0.576,
  "com":[0.7,0.7,0.1995],
  "max_speed":0.0981,
  "wrenches":[{"id":0,"force":[0.0,0.0,12.4],"torque":[0.0,0.0,0.0]}]
}
```

### `particles`
Reads current particle positions and velocities (`[x, y, z, vx, vy, vz]` per particle).

Request:
```json
{"cmd":"particles"}
```

Reply:
```json
{"ok":true,"particles":[[0.51,0.51,0.01,0.0,0.0,0.0]]}
```

### `get_particles`
Reads current particle positions `[[x, y, z], ...]` for live 3D visualization, deterministically downsampled to at most `max_particles` (default and upper cap `20000`).

Request:
```json
{"cmd":"get_particles","max_particles":20000}
```

Reply:
```json
{"ok":true,"particles":[[0.51,0.51,0.01]],"total_count":8000}
```

### `quit`
Replies `{"ok":true}` and exits cleanly with status `0`.
