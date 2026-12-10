# `omp-vbd` Helper Protocol (Version 1)

`omp-vbd` is OpenMultiPhysics's standalone cross-vendor GPU/CPU Unified Vertex Block Descent (VBD / AVBD) solver binary (`CubeCL 0.11.4` `wgpu` Metal/Vulkan/DX12 + `cuda`, plus multi-core `rayon` CPU fallback).

## Transport

- **Requests:** Single-line UTF-8 JSON objects written to **stdin**, terminated by `\n`.
- **Replies:** Single-line UTF-8 JSON objects written to **stdout**, terminated by `\n` and flushed after every reply.
- Diagnostic logs and `--info` / `--selftest` summaries go to **stderr** (or **stdout** for CLI subcommands `--info` and `--selftest`).
- All physical quantities are in **SI units** (`m`, `kg`, `s`, `Pa`, `N`, `N·m`, `J`).

---

## CLI Modes

- `omp-vbd` (no flags): runs the stdin/stdout JSON-line protocol loop until `{"cmd":"quit"}` or EOF.
- `omp-vbd --info`: prints engine version, available CubeCL runtimes, and enumerated compute devices.
- `omp-vbd --selftest [--require-device]`: runs analytical verification checks plus GPU/CPU cloth drape and Neo-Hookean soft-cube bounce checks on enumerated compute devices.

---

## JSON-Line Commands

### 1. `hello`
Request:
```json
{"cmd":"hello"}
```
Reply:
```json
{"ok":true,"proto":1,"engine":"omp-vbd/0.5.0","runtimes":["wgpu"],"devices":[...]}
```

### 2. `devices`
Request:
```json
{"cmd":"devices"}
```
Reply:
```json
{"ok":true,"devices":[{"id":0,"name":"Apple M3 Max","runtime":"wgpu","backend":"metal","memory_mb":49152,"is_gpu":true}]}
```

### 3. `init`
Creates a VBD deformable body instance indexed by `id` (defaults to `0`).
Request:
```json
{
  "cmd":"init",
  "id":0,
  "backend":"auto",
  "device":-1,
  "spec":{
    "kind":"cloth",
    "dims":[1.0,1.0,0.002],
    "pos":[0.0,0.0,1.0],
    "nx":8,
    "ny":8,
    "nz":1,
    "rho":400.0,
    "young":100000.0,
    "nu":0.3,
    "bending":0.001,
    "damping":0.002,
    "substeps":4,
    "iterations":10,
    "pin_mode":"two_corners",
    "friction":0.3,
    "floor_z":0.0,
    "self_collision":false,
    "contact_thickness":0.008
  }
}
```
- `kind`: `"cloth"` | `"soft_tet"` | `"cable_rod"`
- `pin_mode`: `"two_corners"` | `"top_edge"` | `"start_end"` | `"both_ends"` | `"none"`
- `backend`: `"auto"` | `"gpu"` | `"cpu"`
- `self_collision` (optional, default `false`): enables deterministic 3D spatial-hash self-collision (`cell_size = 2 * contact_thickness`) with graph-distance-2 topological exclusion and convex IRLS sliding friction.
- `contact_thickness` (optional, default `0.008` m): self-collision clearance diameter [m].
Reply:
```json
{"ok":true,"id":0,"backend":"gpu","device_name":"Apple M3 Max","vertex_count":81,"num_colors":6,"stats":{...}}
```

### 4. `step`
Advances body `id` by `dt` seconds against gravity and dynamic rigid-body colliders (`box`, `sphere`, `cylinder`, `capsule`).
Request:
```json
{
  "cmd":"step",
  "id":0,
  "dt":0.01,
  "gravity":[0.0,0.0,-9.81],
  "colliders":[
    {"id":1,"kind":"sphere","pos":[0.0,0.0,0.5],"quat":[1.0,0.0,0.0,0.0],"vel":[0.0,0.0,-1.0],"angvel":[0.0,0.0,0.0],"dims":[0.2,0.0,0.0],"friction":0.3}
  ],
  "want_positions":false
}
```
Reply:
```json
{
  "ok":true,
  "id":0,
  "stats":{
    "vertex_count":81,
    "kinetic_energy":0.123,
    "elastic_energy":0.045,
    "com":[0.0,0.0,0.82],
    "max_disp":0.18,
    "min_det_f":1.0
  },
  "wrenches":[[0.0,0.0,-7.85,0.0,0.0,0.0]],
  "positions":null
}
```
- `wrenches[k]` is `[Fx, Fy, Fz, Tx, Ty, Tz]` in world coordinates acting **on collider `k`** about its reference origin `colliders[k].pos`, equal and opposite to the summed normal + Coulomb friction forces exerted on the deformable vertices.

### 5. `state`
Queries current statistics (and optionally vertex positions `[x,y,z]`) for body `id`.
Request:
```json
{"cmd":"state","id":0,"want_positions":true}
```
Reply:
```json
{"ok":true,"id":0,"stats":{...},"positions":[[...],...]}
```

### 6. `get_positions`
Returns live deformed vertex coordinates paired with displacement magnitude `||x - x0||` [m] for 3D snapshot streaming and scalar displacement coloring.
Request:
```json
{"cmd":"get_positions","id":0}
```
Reply:
```json
{"ok":true,"id":0,"positions":[[x,y,z,disp],...]}
```

### 7. `quit`
Request:
```json
{"cmd":"quit"}
```
Reply:
```json
{"ok":true}
```
Exits cleanly with status `0`.

### Error Reply
Any invalid command or runtime failure returns:
```json
{"ok":false,"error":"..."}
```
