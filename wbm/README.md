
# WBM Acoustics

A Rust application for steady-state 2D and 3D acoustics problems using the **wave based method**
(WBM), as described in B. Pluymers, *Wave based modelling methods for steady-state
vibro-acoustics*, PhD thesis, Katholieke Universiteit Leuven, 2006 (cited as Pluymers 2006), extended with the
unbounded-problem techniques of B. Bergen, *Wave based modelling techniques for unbounded
acoustic problems*, PhD thesis, Katholieke Universiteit Leuven, 2010 (cited as Bergen 2010). Section, equation and figure numbers
below refer to these two works.

## Running

This crate lives in `wbm/` of the OpenMultiPhysics workspace. From the repository root:

```bash
cargo run --release -p wbm --bin wbm                 # interactive GUI
cargo run --release -p wbm --bin wbm-cli -- list
cargo test --release -p wbm                          # unit tests + validation against exact solutions
```

OpenMultiPhysics (`omp/`) uses this crate as a library: its **Acoustics (WBM)** component runs any
model of this crate, or an acoustic model built on the model map, as an additional analysis (see
[`../omp/README.md`](../omp/README.md#additional-analyses-and-outputs)).

## What is implemented

| Thesis | Implementation |
|---|---|
| §3.2.1 convex subdomain partitioning | `build2d` (sector partition, automatic ear-clipping + Hertel–Mehlhorn convex partition), `build3d` (box assemblies with automatic face splitting, hexahedra, sector partition around convex polyhedra) |
| §3.2.2 wave functions, eq. 3.7–3.15, A.19–A.22 | `wavefun::WaveSet::cartesian` (2D r/s-sets, 3D r/s/t-sets, bounding-box wave numbers, evanescent scaling) |
| §4.2.2 frequency dependent truncation | `Settings::n_trunc` (plus a geometric resolution rule, see below) |
| §3.2.3 Galerkin weighted residuals, eq. 3.21–3.44 | `solver::solve` (velocity, impedance, pressure BCs; point/line sources and incident plane waves as particular solutions) |
| ch. 5 impedance coupling, eq. 5.10–5.18 | interface rows in `solver::face_contribution`, coupling factor `Z_int` (default ρc) |
| ch. 6 unbounded problems, eq. 6.4–6.8 | 2D Hankel set on a truncation circle; 3D outgoing spherical wave functions on a truncation sphere (the 3D extension Pluymers 2006 lists as future work) |
| §3.2.5 post-processing | pressure, velocity, intensity, far-field pattern, scattering cross-section, radiated power, boundary-residual error indicator |

### Extensions from Bergen (2010)

| Bergen | Implementation |
|---|---|
| ch. 4 unbounded WBM, impedance sphere, C-shape | 2D/3D outgoing expansions; `impedance_sphere`, `c_shape` examples |
| ch. 5 semi-unbounded problems | `Model::baffle` + `Exterior::half`: baffle-symmetric wave functions (2D `cos nθ`, 3D `n+m` even), mirrored sources, reflected incident wave; `HalfSphere` faces. Two half-spaces on either side of a baffle are separate level groups, coupled through bounded subdomains in the aperture |
| ch. 6 multi-level WBM | any number of unbounded subdomains (`Model::exteriors`); in the shared unbounded region the field is the superposition of all expansions, and residuals on `Γ_t,i` are weighted with level-i functions (eq. 6.9) |
| ch. 7 hybrid FE–WB | `fe.rs`: trilinear hexahedral FE region coupled to the spherical WB exterior (eq. 7.13–7.18). FE unknowns are condensed with a sparse LU (eq. 7.19–7.22) |

**Meshing complex 3D geometry.** The FE mesh is generated automatically with no external mesher (TetGen
was avoided because of its AGPL licence). The core is an axis-aligned box of cubic voxels, with the
voxels inside the solid removed; the shell from the box to the truncation sphere is extruded radially.
The solid is a union of primitives (box, cylinder, sphere) minus cut primitives, and/or a closed
triangle surface mesh in **OBJ** (each `o`/`g` name becomes a boundary patch) or **STL** (each `solid`).
Each obstacle face takes the boundary condition of the nearest patch. The obstacle surface is a voxel
staircase, so use an element size `h` small compared with the wavelength (≈ 8 elements per wavelength).
In the GUI, *File → Import surface mesh* builds such a model from any closed mesh. The Model tab lets you
set the boundary condition of every patch (rigid, velocity magnitude/phase, impedance, absorbing).

**Geometric truncation rule (addition).** Pluymers (2006) notes that at low frequency the N·k rule gives
too few wave functions (§4.2.2). Each bounded subdomain therefore uses a truncation wave number of at
least `f_geo·π/h`, where `h` is its smallest opening, excited face or interface. Without this, the
Helmholtz resonator example has no resonance peak at all; with it (f_geo = 2) the peak lies within
about 1 dB of the converged result.

**Sparse FE solver.** The FE region is condensed with a sparse direct solve of its complex
symmetric matrix against the n + 1 right-hand sides [C_FE-WB | f_FE] (`sparse.rs`). The backend is
the fastest available (or `WBM_SPARSE=faer|accelerate|pardiso`):

* **Apple Accelerate** (macOS): Accelerate's sparse solvers are real-only, so A = Ar + i·Ai is
  solved as the real symmetric system [Ar Ai; Ai −Ar] [xr; −xi] = [br; bi] of twice the size with
  its multithreaded LDLᵀ — unpivoted (≈ 1.8× faster than faer on the engine block), with the
  complex residual checked and a fallback to threshold partial pivoting.
* **Intel oneMKL Pardiso** (x86_64 builds with `MKLROOT` set at build time, linked through
  `mkl_rt`): complex symmetric (mtype 6), multithreaded.
* **faer** sparse LU (portable), right-hand sides solved in parallel blocks.

The symbolic analysis depends only on the sparsity pattern, which is the same at every
frequency: it is computed once per prepared model and reused (`Prepared::fe_cache`).
`Prepared::with_patches` swaps the patch boundary conditions of a prepared model without
rebuilding its mesh, so sweeps with frequency-dependent patch velocities reuse mesh and
analysis. A patch may carry a velocity *vector* (`PatchBc::vel`): each voxel face then takes the
vector's component along its own normal, which keeps the volume flux of a vibrating surface right
on the voxel staircase (a uniform normal velocity over the staircase, whose area exceeds the true
surface, overestimates it). `OMP_WBM_TIMING=1` prints the timing of each phase.

## Validation (`wbm-cli validate`)

Relative L2 pressure error against exact modal-series solutions, for truncation factor N = 1 / 2 / 3:

| problem | N=1 | N=2 | N=3 |
|---|---|---|---|
| rigid cylinder, 500 Hz | 5e-2 | 2e-5 | 6e-9 |
| rigid sphere, 400 Hz | 2e-2 | 3e-5 | 1e-8 |
| pulsating cylinder / sphere, two-subdomain duct | machine precision | | |

Bergen extensions at their default settings:

| problem | relative error |
|---|---|
| impedance sphere (Z = 2ρc) | 2.7e-5 |
| rigid hemisphere on a baffle | 3.4e-5 |
| 2D piston in a baffle (Rayleigh integral) | 2.5e-3 |
| multi-level: rigid cylinder + transparent level | 7.2e-5 |
| hybrid FE–WB: monopole in the FE region | 3.4e-3 |
| hybrid FE–WB: rigid sphere (voxel staircase surface) | 1.4e-3 |

## Examples

2D scattering: rigid and soft cylinders, rigid square cylinder, two cylinders, Helmholtz resonator,
3×3 sonic crystal. 2D radiation: noise barrier, bass-reflex loudspeaker (Pluymers 2006, §6.4), pulsating
cylinder. 2D interior: car-like cavity (Pluymers 2006, §4.3), anechoic duct. 3D: rigid and soft sphere, rigid
cube, monopole next to a cube, pulsating sphere, room with absorbing wall, two rooms coupled by a
doorway, and the non-convex 3D cavity of Pluymers 2006, §5.3.

Bergen extensions: C-shaped scatterer, impedance sphere; multi-level models (cylinder plus a
transparent level, a 5×5 sonic crystal with one level per cylinder, two square cylinders, three
spheres); semi-unbounded models (piston in a baffle, hemisphere on a baffle, slit in a baffle,
outdoor noise barrier on rigid ground); hybrid FE–WB models of meshed 3D geometry:

- **Engine block** (`models/engine_block.obj`, 10 patches). The oil pan, valve cover and timing cover
  vibrate with different amplitudes and phases; the rest is rigid. About 25 000 FE nodes; ~2 s per frequency.
- **Ribbed gearbox housing** (`models/gearbox.obj`, 5 patches).
- **Cat's eye** (CSG: sphere minus an octant), plus validation models for a rigid sphere and a monopole.

The OBJ files are written by `wbm-cli export-mesh engine_block models/engine_block.obj`; `wbm-cli solve
<file.obj|file.stl>` solves any closed surface mesh directly. `wbm-cli slice <id> out.png --axis y --pos 0`
renders a cut through a 3D solution.

## Defining your own problems

Models are JSON (File → Save/Open in the GUI, the Model tab's editor, or `wbm-cli export <id> f.json`).
A model lists convex subdomains as boundary faces (`Segment`/`Arc` in 2D; `Polygon`, `SpherePatch`,
`SectorWall`, `Sphere` in 3D). Each face has a boundary condition: `Rigid`, `Velocity{vn}` (into the
fluid), `Impedance{z}`, `Absorbing`, `Pressure{p}`, or `Interface`. Interface faces are matched to
their neighbours automatically. Complex numbers are written `[re, im]`. See [`models/duct2d.json`](models/duct2d.json).

## Known limitations

- Convergence is slow near re-entrant corners: the singular corner fields limit the accuracy of
  Cartesian wave functions (Pluymers 2006, §6.3.5). Use the Convergence tab to check a result.
- Fluid damping (complex sound speed) is supported only in bounded problems.
- Structural (plate) coupling from appendix A is not implemented. Membranes are prescribed-velocity pistons.
- The hybrid FE region is 3D-only and cannot be combined with a baffle. Imported meshes must be closed
  (each shell is tested for inside/outside by ray parity). Shells may overlap; the solid is their union.
- Hybrid models factorise a sparse FE matrix at every frequency (about 1 s per frequency for the
  engine block with Accelerate; OpenMultiPhysics solves the frequencies of a sweep in parallel).

## License

MIT OR Apache-2.0, as the rest of OpenMultiPhysics ([LICENSE-MIT](../LICENSE-MIT), [LICENSE-APACHE](../LICENSE-APACHE)). Third-party software (Intel oneMKL, Apple
Accelerate, Rust crates): [third-party notices](../THIRD_PARTY_NOTICES.md).

