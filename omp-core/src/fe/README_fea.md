# Finite Element Analysis, Solid Mechanics, and Topology Optimization

[Root README](../../../README.md) · [User Manual](../../README.md) · [Bibliography](../../../BIBLIOGRAPHY.md)

This manual covers OpenMultiPhysics's structural and continuum finite-element capabilities: Chrono::FEA line, shell, and solid parts (geometry, meshing, contact, electrostatics, and modal reduction), Peridynamics, rigid and distributing couplings (RBE2/RBE3), the pure-Rust small-strain solid structural toolkit (`solid_*`), composite laminate mechanics (Classical Laminate Theory), ASME BPVC Section VIII Division 2 stress linearization and structural post-processing, fatigue/life/reliability monitors (`ctl_life_*`), crashworthiness and Johnson–Cook viscoplasticity (`omp-core/src/impact/`), soft robotics and superelastic Nitinol (`omp-core/src/soft/`), multi-physics topology optimization (`omp-core/src/topopt/` and `omp-core/src/topopt/pde_kernel.rs`), and the pure-Rust continuum PDE toolkit (`omp-core/src/pde/`). All quantities use SI units unless noted otherwise.

---

## Finite element parts

**FE Line / Shell / Solid Parts** (`fe_line`, `fe_shell`, `fe_solid`) expose every element type of Chrono::FEA:

| Part | Elements |
|---|---|
| Line (`fe_line`) | `ChElementBeamEuler`, `ChElementBeamIGA` (B-spline order), `ChElementBeamTaperedTimoshenko`, `ChElementBeamTaperedTimoshenkoFPM`, `ChElementBeamANCF_3243`, `ChElementBeamANCF_3333`, `ChElementCableANCF`, `ChElementBar`, `ChElementSpring` |
| Shell (`fe_shell`) | `ChElementShellReissner4`, `ChElementShellANCF_3423`, `ChElementShellANCF_3443`, `ChElementShellANCF_3833`, `ChElementShellBST`; isotropic or orthotropic Reissner / Kirchhoff / ANCF materials, multi-ply laminates via `layup` |
| Solid (`fe_solid`) | `ChElementTetraCorot_4`, `ChElementTetraCorot_10`, `ChElementHexaCorot_8`, `ChElementHexaCorot_20`, `ChElementHexaANCF_3813`, `ChElementHexaANCF_3813_9`, `ChElementHexaANCF_3843`, `ChElementTetraCorot_4_P` (scalar heat conduction / electrostatics); multiphysics thermal, thermo-elastic, J2 elastoplastic, and Neo-Hookean (`ChFEModel*` with `ChFieldElementTetrahedron4` / `Hexahedron8`) |

### Geometry, meshing, and boundary quality

* **Geometry (Step 1):** primitives (1D line, arc, polyline, helix, spline, CSV points; 2D rectangle, circle, ellipse, polygon, regular polygon, NACA 4-digit airfoil, Bezier/spline sketch; 3D box, sphere, cylinder, cone, torus, ellipsoid, extrude, revolve) combined with `Union` / `Subtract` / `Intersect` / multi-region `Partition`, `Transform`, `Fillet` / `Chamfer` (OpenCASCADE), imported closed STL / OBJ surfaces (usable in booleans), imported shell surfaces, point files, ready volume meshes (Gmsh `.msh` v2/v4, Abaqus `.inp`, TetGen `.node/.ele`), and CAD files (STEP / IGES / BREP, evaluated by OpenCASCADE when available with pure-Rust SDF/CSG fallback; also usable for rigid bodies, peridynamics, CFD, and WBM). Imported bytes are embedded in the asset for portability.
* **Meshing (Step 2, optional per asset):** enabled when needed by FE or multi-region consumers; controls element type and order (quadratic elements project mid-edge nodes onto the geometry), element size, minimum size, and growth rate.
  * **Tetrahedra and triangles** come from a Kuhn lattice refined by Rivara longest-edge bisection toward the boundary; multi-region assets produce conforming shared nodes and facets across internal region boundaries. Tetrahedral meshes are fitted to the surface by isosurface stuffing (lattice vertices near the surface move onto it and crossing elements are cut along it), so every boundary node lies on the exact CSG surface; sharp edges and corners are recovered (no boundary face spans two faces of the solid) and elements are smoothed; quadratic mid-edge nodes of boundary edges lie on the surface or edge curve. Shell meshes are fitted to the outline the same way in the plane.
  * **Hexahedra** use a uniform grid core with one layer of hexahedra between the core and the surface: every surface patch (face of a primitive, edge, corner) is recognized so sharp edges and corners (convex and concave, straight and curved) become element edges and nodes, boundary nodes lie on their patch, edge curve, or corner, and shape-quality relaxation (Escobar et al. 2003, with a size term) untangles and smooths elements. Where a patch would touch the mesh with a single face at an edge or over a large angle at a corner, one extra element layer under that patch adds a strip of faces along its boundary (about 10–50% more elements on curved parts). On a 38-mesh test suite across 14 solids, the hexahedral mesher produced zero inverted or flat elements, corner scaled Jacobian ≥ 0.15 (minimum 0.08 on a concave round of 2.5 elements radius), exact surface boundary nodes, sharp-edge preservation on every resolved case, deterministic output, and 584k elements in a few seconds. **Limits:** geometry thinner than about two element sizes has no core and is refused with a diagnostic (use tetrahedra or a smaller size); features smaller than about two element sizes fall back to free surface nodes (valid elements with a reported jagged boundary); an imported surface (STEP / STL / OBJ) is treated as one patch by the hexahedral mesher (its surface patches serve selections only); graded hexahedra are not offered. Single boxes and rectangles receive exact structured meshes. Line meshes place nodes (and mid-nodes of 3-node elements) of arcs and helices exactly on the curve.
* **Boundary quality:** tetrahedral meshes are checked for a **jagged boundary** — boundary faces far from the true surface (curvature too strong for the element size) and surface regions with no mesh boundary near them (holes or gaps narrower than the elements). The mesher automatically refines toward the boundary (halving minimum size up to three times) until the boundary follows the geometry; boundary faces crossing a sharp edge are also counted. Unresolved regions are reported in the Geometry Editor, the run log, and the model check with a suggested element size.
* **Shells:** unstructured meshes of curved outlines are quad-dominant (triangles paired into quadrilaterals, avoiding membrane/shear locking of Reissner shells on curved edges such as a clamped circular plate). **BST shells** (`ChElementShellBST`, Kirchhoff triangles with translational DOFs only) recover constant curvature exactly on any mesh. Boundary edges are simply supported unless a fixed support with constrained rotations clamps them. Structured BST triangle meshes split along parallel diagonals (avoiding alternating "union-jack" soft bending modes); a simply supported square plate deflects 1.011 / 1.002 / 1.000 × the plate-theory solution at $a/12.5$, $a/25$, and $a/50$. Large shell and solid models solve efficiently with the default direct solver, including redundant constraints; unsupported rigid-body motions fall back to sparse QR on small models and stop with an error above 6000 unknowns, naming the free motion in the run log.

### Interfaces, surface patches, contact, and materials

* **Interfaces and connection areas:** defined in the Geometry Editor using Step 1 topological/geometric selectors (`CadFace`, `CadEdge`, `CadVertex`, `Tangent`, `TangentEdge`, `Plane`, `Box`, `Sphere`, `Nearest`, `Region`, `All`, or surface patches of imported solids) plus optional Step 2 node-level add/remove overrides directly on the mesh. Each interface projects onto bound components on the model map. Because the mesher tracks the surface patch of every boundary face, a brush, box, or sphere selects complete faces on hit patches without spilling onto adjacent thin faces. For a spherical selector centered on a bore of radius $r$ in a plate of thickness $t$, set the sphere radius to at least $\sqrt{r^2 + (t/2)^2}$ to capture the full bore.
* **Surface patches of imported solids** (`omp-core/src/fe/patch.rs`): STEP / IGES / BREP imports yield one patch per B-rep face; grouped OBJ (`g` / `o`) or multi-`solid` STL files yield one patch per group in file order; ungrouped OBJ/STL meshes are segmented into smooth regions where adjacent face normals differ by less than the **crease angle** (`crease`, default 30°). Regions below 0.2% of total area merge into the neighbor with the longest shared boundary; patches are numbered by decreasing area and labeled (plane, cylinder, cone, sphere, other).
* **Contact:** per part, a boundary triangle mesh (`ChContactSurfaceMesh`, supporting mesh–mesh contact including multiphysics parts), a node cloud (`ChContactSurfaceNodeCloud`), or beam/cable segments (`ChContactSurfaceSegmentSet`), using SMC contact materials.
* **Materials and FEM-specific conditions:** Rayleigh $\alpha$ / $\beta$ damping (`ChContinuumElastic`), Rayleigh beam sections (rotary inertia), lumped Cosserat plasticity for IGA beams (`ChPlasticityCosseratLumped`), finite-strain J2 / Drucker–Prager (cap) plasticity on `ChElementHexaANCF_3813_9`, node-to-face ties between non-matching meshes (`ChLinkNodeFace`), slope clamps for ANCF nodes (`ChLinkNodeSlopeFrame`; a translation-only Fixed Support pins an ANCF node while a full support clamps its slope), and IGA beam sleeves (`ChLinkBeamIGAFrame`). Standalone `ChContinuumPlasticVonMises` / `ChContinuumDruckerPrager` classes are not exposed because Chrono elements embed plasticity directly in the element/section formulations above.
* **Model reduction:** optional Craig–Bampton / Herting modal reduction via Chrono::Modal (`ChModalAssembly`), retaining connection-area nodes as boundary DOFs.

### Electrostatics and electro-quasistatics

FE Solid parts with physics *Scalar field: electrostatics (Tetra 4_P)* (`omp-core/src/fe/electro.rs`) solve $-\nabla \cdot (\varepsilon \nabla V) = \rho$ with $\mathbf{E} = -\nabla V$, permittivity $\varepsilon = \varepsilon_r \varepsilon_0$ ($\varepsilon_0 = 8.854 \times 10^{-12}\text{ F/m}$), and conductivity $\sigma$ [S/m] (0 = ideal insulator). At least one electrode is required; boundary conditions and region materials wire to connection areas:

| Component | Behavior and channels |
|---|---|
| Electrode (`voltage_bc`) | Imposes $V(t)$ [V] on the area. With its `pin` interface wired to a circuit node, $V$ is taken from the circuit node (referenced to circuit ground) and the part couples back into the circuit. Channels: mean potential, charge $Q$, current into the part, conduction current (conducting parts), self and mutual capacitances. |
| Space Charge (`space_charge`) | Injected volume charge density $\rho(t)$ [C/m³] in a volume area. Channels: applied density, effective density, total charge. |
| Surface Charge (`surface_charge`) | Injected surface charge density $\sigma_s(t)$ [C/m²] on boundary faces ($\mathbf{D}\cdot\mathbf{n} = \sigma_s$). Same channels. |
| Dielectric Region (`dielectric_region`) | Overrides permittivity and conductivity on elements of a volume area (layered insulation, inserts, dielectric in air). |

Solve modes (auto-selected from materials and logged):

* **Electrostatic ($\sigma = 0$ everywhere):** instantaneous Poisson solve.
* **Uniform $\tau$ ($\sigma/\varepsilon$ constant everywhere):** injected space charge relaxes with single time constant $\tau = \varepsilon/\sigma$; electrodes carry both conduction ($G V$) and displacement currents.
* **Conductive ($\sigma/\varepsilon$ varies across regions, `ChContinuumConductiveDielectric`):** captures interfacial Maxwell–Wagner charge buildup; Static studies solve the DC conduction limit, while Transient studies initialize from the consistent electrostatic state.

Linear P1 tetrahedra provide an upper bound on discrete energy and capacitance; electrode charge is evaluated as the residual of constrained electrode rows so global charge balances to round-off. Part channels include stored energy $W$, max and mean $|\mathbf{E}|$ (with per-element $|\mathbf{E}|$ stored for 3D visualization), total free charge, Joule power (conducting parts), and two-electrode $C$, $G$, and $\tau$.

*Circuit coupling:* wired electrodes reduce the field domain to an equivalent multi-port network of capacitances $-C_{jk}$ in parallel with leakage conductances (exact for Electrostatic and Uniform $\tau$, approximate for Conductive multi-time-constant domains) plus space-charge current sources. The circuit advances first each step and the field solves with the updated node voltages (no lag, no iteration); AC analyses use the same port branches.

*Caveats:* (1) regions outside the mesh act as $\varepsilon = 0$ (mesh surrounding air when fringing capacitance matters); (2) peak $|\mathbf{E}|$ is singular at sharp electrode corners (monitor mean $|\mathbf{E}|$, $Q$, or $C$ for mesh convergence); (3) because the equation is first-order in time, Transient studies using HHT or Newmark automatically fall back to linearized implicit Euler when an electrostatics part is present; Modal and Frequency studies skip the electrostatic solve. Example: `electrostatics` (Laplace, space charge, and two-material Maxwell–Wagner relaxation $\tau = 0.25\text{ s}$).

---

## Peridynamics

The **Peridynamic Solid / Liquid** component (Chrono::Peridynamics) populates the bound 3D Geometry Asset with particles bonded within a finite horizon:

* Bond-based (`ChMatterPeriBB`, implicit `ChMatterPeriBBimplicit`)
* State-based linear elastic (`ChMatterPeriLinearElastic`)
* Breakable springs (`ChMatterPeriSprings`)
* Liquid (`ChMatterPeriLiquid`)

Bonds break above a critical stretch to model fracture; result channels report bond counts, broken-bond fraction, and particle speeds. Surface particles collide with rigid bodies, floors, and FE parts. A Fixed Support wired to a projected interface (or the `region` interface) clamps particles within that region. Run Setup gravity acts on the particles unless **Gravity (self weight)** is turned off.

---

## Rigid and distributing couplings (RBE2, RBE3)

Both couplings tie a face or connection area of an FE part (interface `nodes`) to a reference rigid body (interface `ref`) and report reaction forces and moments on the reference body about its origin:

* **Distributing Coupling (`fe_rbe3`):** constrains the reference body to follow the weighted mean motion of the coupled nodes without stiffening the face. An applied force $\mathbf{F}$ and moment $\mathbf{M}$ on the reference body distribute to $n$ translational FE nodes as $\mathbf{f}_i = (\mathbf{F} + (\mathbf{J}^{-1}\mathbf{M}) \times \mathbf{r}_i)/n$. Requires translational solid nodes (corotational / ANCF solids). Examples: `fea_rbe3_cantilever`, `fea_bolt_pretension`.
* **Rigid Coupling (`fe_rbe2`):** slaves the coupled nodes rigidly to the reference body (translations, plus rotations on beam and shell nodes). The **Constrained components (CM)** parameter follows Nastran digit notation in the reference body frame (`1`–`3` translations $x, y, z$; `4`–`6` rotations about $x, y, z$; default `123456`). Ideal for stiff load introductions, bolt spiders, and rigid flanges. Example: `fea_rbe2_rigid_pad`.

---

## Solid structural toolkit (`solid_*`)

Pure-Rust small-strain solid mechanics (`omp-core/src/pde/solid/`) for specialized analyses outside the Chrono FEA bridge. Components run standalone (no Chrono system or interfaces) on parameterized specimens, emitting analytic comparisons, curves, channels, and nodal fields for the Fields view:

| Kind | Capability | Study | Example |
|---|---|---|---|
| `solid_elastic_2d` | 2D plane elasticity: plate with a hole plus finer O-grid **submodel** taking cut-boundary displacements from the global solution (checked against Heywood's $K_t$); **cyclic symmetry** modal analysis of a free ring from one sector per nodal diameter (checked against thin-ring theory) | Static, Modal | `solid_plate_hole_submodel`, `solid_ring_cyclic_modes` |
| `solid_contact_2d` | Segment-to-segment mortar contact (frictionless, Coulomb friction, or tied; standard or dual Lagrange multipliers; Hertz cylinder, sliding blocks), frictional heating partitioned by thermal effusivity, and thermal contact conductance | Static | `solid_hertz_contact`, `solid_sliding_frictional_heating` |
| `solid_crack_2d` | Linear elastic fracture mechanics: $J$-integral and stress intensity factors $K_I, K_{II}$ via interaction integral on collapsed quarter-point Q8 crack tips (center and edge cracks) | Static | `solid_centre_crack_tada` |
| `solid_cohesive_2d` | Delamination of DCB (Mode I) and ENF (Mode II) specimens with cohesive zone interface elements (bilinear mixed-mode Benzeggagh–Kenane law); **Path control:** displacement control (+ viscous regularization $\eta$), **arc length (dissipation)**, or arc length + viscous $\eta$ | Static | `solid_enf_arc_length_snapback` |
| `solid_rve` | Periodic voxel **RVE** homogenization of effective elasticity tensor and thermal conductivity (fibers, spheres, layers) plus short-fiber Mori–Tanaka with orientation averaging | Static | `solid_rve_fibre_composite` |
| `solid_drape` | Kinematic fishnet **draping** of a woven ply over a hemisphere or half cylinder: shear angles, per-element fiber orientations, and draped $\mathbf{ABD}$ stiffness matrix | Static | `solid_drape_hemisphere` |
| `solid_cure` | Thermoset **cure** modeling: Kamal–Sourour cure kinetics, DiBenedetto glass-transition temperature $T_g(\alpha)$, CHILE modulus evolution, and chemical shrinkage (isothermal, cure cycle, or adiabatic) | Transient | `solid_cure_cycle` |

For `solid_cohesive_2d`, dissipation-based arc-length path control (`arc_dlambda` initial load increment $\Delta P$, `arc_dtau` initial dissipation increment $\Delta\tau \approx G_c b h / 50$, `arc_steps`, `arc_iter`, `a_stop`) constrains incremental fracture energy dissipation per step (Gutiérrez 2004; Verhoosel, Remmers & Gutiérrez 2009), tracing snap-back and snap-through equilibrium paths that displacement control cannot traverse.

---

## Composite laminates (Classical Laminate Theory)

Composite laminate mechanics (`omp-core/src/comp.rs`) serves both Chrono multi-ply `fe_shell` elements (via the `layup` attribute) and standalone post-processing via CLI (`omp-cli post --mode clt`) and MCP (`post_structural` with `action: "clt_laminate"`).

### Governing equations and layup schema

* **Orthotropic plane-stress lamina** in material axes $(1, 2)$ (1 = fiber, 2 = transverse):
  $$\nu_{21} = \nu_{12}\frac{E_2}{E_1}, \qquad \Delta = 1 - \nu_{12}\nu_{21}, \qquad Q_{11} = \frac{E_1}{\Delta},\quad Q_{22} = \frac{E_2}{\Delta},\quad Q_{12} = \frac{\nu_{12}E_2}{\Delta},\quad Q_{66} = G_{12}$$
* **Laminate stiffness matrices ($\mathbf{A}, \mathbf{B}, \mathbf{D}$) and Mindlin–Reissner shear stiffness ($\mathbf{A}_s$):** with ply $k$ rotated by $\theta_k$ (CCW from global $x$ to fiber axis 1) spanning $[z_{k-1}, z_k]$:
  $$\begin{bmatrix}\mathbf{N}\\ \mathbf{M}\end{bmatrix} = \begin{bmatrix}\mathbf{A} & \mathbf{B}\\ \mathbf{B} & \mathbf{D}\end{bmatrix}\begin{bmatrix}\boldsymbol{\varepsilon}^0\\ \boldsymbol{\kappa}\end{bmatrix}, \qquad A_{ij} = \sum_k \bar{Q}_{ij}^{(k)}(z_k - z_{k-1}), \quad B_{ij} = \frac{1}{2}\sum_k \bar{Q}_{ij}^{(k)}(z_k^2 - z_{k-1}^2), \quad D_{ij} = \frac{1}{3}\sum_k \bar{Q}_{ij}^{(k)}(z_k^3 - z_{k-1}^3)$$
  with $5/6$ transverse shear correction in $\mathbf{A}_s$, effective laminate engineering moduli $(E_x, E_y, G_{xy}, \nu_{xy})$, and ply-by-ply top/bottom material-axis stress/strain recovery. Optional shell layer plasticity maps to Chrono `ChPlasticityReissner` / `ChPlasticityKirchhoff`.
* **Stacking notation parser:** supports standard composite shorthand such as `[0/45/-45/90]s`, `[0/±45/90]2s`, `[0_2/90_bar]s`, as well as explicit per-line ply definitions on `fe_shell`'s `layup` attribute.
* **Built-in ply presets:**
  * `carbon_epoxy` — AS4/3501-6 carbon/epoxy ($E_1 = 147\text{ GPa}$, $E_2 = 10.3\text{ GPa}$, $G_{12} = 7.0\text{ GPa}$, $\nu_{12} = 0.27$, Daniel & Ishai)
  * `e_glass` / `e_glass_epoxy` — E-glass/epoxy ($E_1 = 41\text{ GPa}$, $E_2 = 10.4\text{ GPa}$, $G_{12} = 4.3\text{ GPa}$, $\nu_{12} = 0.28$)
  * `nafems_r0031` — NAFEMS R0031/1 benchmark lamina ($E_1 = 100\text{ GPa}$, $E_2 = 5\text{ GPa}$, $G_{12} = G_{13} = 3\text{ GPa}$, $G_{23} = 2\text{ GPa}$, $\nu_{12} = 0.4$)
  * Custom plies (`custom:E1:E2:G12:nu12:rho` on `fe_shell`, or full JSON `PlyMaterial` objects via MCP)
* **First-ply failure (FPF) criteria:**
  * **Tsai–Wu (`tsai_wu`):** interactive quadratic tensor criterion with exact quadratic strength ratio / reserve factor.
  * **Hashin 2D (`hashin`):** four distinct failure modes — fiber tension, fiber compression, matrix tension, and matrix compression.
  * **Puck 2D (`puck`):** fiber failure (FF) and inter-fiber failure (IFF Modes A, B, C) with fracture-plane angle evaluation.
  * **Maximum Stress (`max_stress`)** and **Maximum Strain (`max_strain`)**.
* **CLI & Examples:** `omp-cli post --mode clt --material nafems_r0031 --criterion hashin ...`; shell examples `fea_laminate_strip` (deflection verified within 0.1% of CLT) and `fe_shell_orthotropic_strip_cases`.

---

## ASME BPVC Sec. VIII Div. 2 Stress Classification Lines and structural post-processing

Pure-Rust structural post-processing (`omp-core/src/post.rs`) is accessible from the GUI Structural Post-Processing utility, `omp-cli post`, and the MCP tool `post_structural`.

### Stress Classification Line (SCL) linearization

Along a through-thickness line from $\mathbf{p}_{\text{start}}$ ($x = -t/2$) to $\mathbf{p}_{\text{end}}$ ($x = +t/2$) of wall thickness $t = \|\mathbf{p}_{\text{end}} - \mathbf{p}_{\text{start}}\|$, `linearize_stress_path` and `linearize_fe_stress_path` decompose the 6-component Voigt stress tensor $\boldsymbol{\sigma} = [\sigma_{xx}, \sigma_{yy}, \sigma_{zz}, \tau_{xy}, \tau_{yz}, \tau_{xz}]$ [Pa] following ASME BPVC Section VIII Division 2 Annex 5-A:

$$\sigma_{m,ij} = \frac{1}{t}\int_{-t/2}^{t/2} \sigma_{ij}(x)\,dx, \qquad \sigma_{b,ij} = \frac{6}{t^2}\int_{-t/2}^{t/2} \sigma_{ij}(x)\,x\,dx$$
$$\sigma_{m+b,ij}(\pm t/2) = \sigma_{m,ij} \pm \sigma_{b,ij}, \qquad \sigma_{F,ij}(\pm t/2) = \sigma_{ij}(\pm t/2) - (\sigma_{m,ij} \pm \sigma_{b,ij})$$

* **Quadrature:** composite Simpson 1/3 rule (default 51 sample points; trailing Simpson 3/8 for even counts), integrating constant, linear, and quadratic stress profiles to machine precision.
* **Stress invariants:** exact closed-form sorted principal stresses $\sigma_1 \ge \sigma_2 \ge \sigma_3$ via Smith (1961), Tresca stress intensity $S_{\text{int}} = \sigma_1 - \sigma_3$, von Mises equivalent stress $\sigma_{\text{vM}}$, and hydrostatic stress $(\sigma_{xx}+\sigma_{yy}+\sigma_{zz})/3$ are computed independently for membrane ($P_m$), bending ($P_b$), membrane+bending ($P_m \pm P_b$), peak ($F$), and total stress at both end surfaces and every sample point.
* **Note:** Stress linearization outputs are verification and engineering analysis quantities; they do not constitute regulatory code certification or replace Professional Engineer (PE) sign-off.

### Load-case combinations, modal correlation, and mesh field expressions

* **Load-case combinations (`combine_load_cases`, `combine_fe_fields`):** superposes channels, curves, scalar metrics, nodal displacements, and Voigt stress tensors under `Linear`, `Srss`, `Abs`, `Min`, and `Max` rules, recomputing combined principal and von Mises stresses from the superposed stress tensor rather than scalar stress addition.
* **Modal and FRF correlation (`mac_matrix`, `mac_matrix_complex`, `comac`, `frac`):** real and complex Modal Assurance Criterion (MAC), Coordinate MAC (COMAC), and Frequency Response Assurance Criterion (FRAC), available via `omp-cli post <file.ompr> --mode mac`.
* **Mesh field expressions (`eval_mesh_field_expr`):** compiles arbitrary arithmetic/function expressions over nodal or elemental FE mesh fields (`omp-cli post <file.ompr> --mode expr`), returning derived field arrays and min/max/mean/RMS statistics.

---

## Fatigue, life, and reliability monitors (`ctl_life_*`)

Life monitors (`omp-core/src/life/`) name a result channel (`Component | channel`) and post-process its time history once the run finishes, emitting cumulative damage, predicted life, and model-specific metrics plus a damage-history channel. They have no interfaces and do not feed back into the simulation.

| Kind | Input channel | Model |
|---|---|---|
| `ctl_life_fatigue` | stress, or any load scaled to Pa | ASTM E1049 rainflow counting, Basquin S–N curve (Goodman / Gerber / Soderberg / Morrow / Walker mean-stress corrections, endurance limit, Marin factors) and Palmgren–Miner accumulation; spectral Dirlik, narrow-band, and Tovo–Benasciutti; Steinberg three-band |
| `ctl_life_solder` | temperature | Rainflow with Coffin–Manson / Norris–Landzberg (SnPb, SAC; custom constants for die attach) |
| `ctl_life_bondwire` | junction temperature | Rainflow with LESIT (Held et al. 1997: $A = 3.025 \times 10^5$, $\alpha = -5.039$, $E_a = 9.89 \times 10^{-20}\text{ J}$) or Bayerer et al. (2008, CIPS) power-cycling life |
| `ctl_life_aging` | temperature | Arrhenius / 10 K rule thermal aging of insulation and electrolytic capacitors |
| `ctl_life_bearing` | radial (axial) load, speed | Basic $L_{10}$ and Modified $L_{10m}$ with life-modification factor $a_1 \cdot a_{\text{life}}$ ($a_1$ from Weibull form with slope `weibull_e`, default 1.5, or `a1_user`; user-supplied `a_life`, default 1; no proprietary catalog tables embedded) |
| `ctl_life_battery` | current (temperature, voltage) | Wang (2011) cycle fade and Schmalstieg-type calendar fade |

The same fatigue engine can analyze any saved channel via MCP (`fatigue_analysis`) or CLI (`omp-cli life <saved.ompr> '<json>'`), accepting `channel`, `method` (`rainflow`, `dirlik`, `narrow_band`, `tovo_benasciutti`, `steinberg`), `scale`/`offset`, `t_skip`, `gate`, Basquin parameters (`sf`, `b`, `su`, `se`, `mean_correction`), and spectral options (`psd_segments`, `f_min`, `f_max`, `z_allow`, `n_ref`, `steinberg_b`, `natural_frequency`). Examples: `life_cantilever_fatigue`, `life_igbt_power_cycling`, `life_gearbox_bearing_l10`.

---

## Crashworthiness and Johnson–Cook viscoplasticity (`omp-core/src/impact/`)

Civilian automotive and EV crashworthiness toolkit providing rate- and temperature-dependent metal plasticity, high-rate calibration, and progressive axial tube crush:

* **Johnson–Cook viscoplasticity and damage (`johnson_cook.rs`):** implements flow stress (Johnson & Cook 1983)
  $$\sigma_y(\varepsilon_p, \dot{\varepsilon}_p, T) = (A + B \varepsilon_p^n)\left(1 + C \ln\frac{\dot{\varepsilon}_p}{\dot{\varepsilon}_0}\right)\left(1 - (T^*)^m\right), \qquad T^* = \operatorname{clamp}\!\left(\frac{T - T_{\text{ref}}}{T_{\text{melt}} - T_{\text{ref}}},\,0,\,1\right)$$
  with Taylor–Quinney adiabatic plastic heating ($\beta_{\text{TQ}} = 0.90$ default) and Johnson–Cook (1985) cumulative triaxiality/rate/temperature fracture damage $\varepsilon_f = (D_1 + D_2 e^{D_3 \sigma^*})(1 + D_4 \ln\dot{\varepsilon}^*)(1 + D_5 T^*)$. Provides 1D (`step_jc_uniaxial`, `simulate_adiabatic_uniaxial_jc`) and 3D (`step_jc_3d`) incremental return-mapping solvers, with open-literature presets `ofhc_copper()`, `al_6061_t6()`, and `steel_4340()`.
* **Taylor anvil high-rate calibration (`crush.rs`):** `simulate_taylor_anvil_impact` integrates the 1D Taylor (1948) rigid-plastic anvil impact momentum and plastic-wave ODEs alongside the Wilkins–Guinan (1973) closed-form length ratio and incompressible mushroom-foot radius, checking plastic-work vs. kinetic-energy balance.
* **Progressive axial crash-tube crush (`crush.rs`):** `simulate_crash_tube_impact` models rigid-barrier sled impacts on square-box and circular thin-walled crash rails (`CrashTubeGeometry::SquareBox`, `CrashTubeGeometry::Circular`) using Abramowicz & Jones (1984) progressive folding mean crush forces:
  * Square box: $P_m = 52.22\,M_0 (c/t)^{1/3}$, $M_0 = \frac{1}{4}\sigma_0 t^2$
  * Circular tube: $P_m = (20.79\sqrt{D/t} + 11.90)\,M_0$
* **Examples:** `crash_tube_johnson_cook_taylor` (3D dynamic axial impact of an Al 6061-T6 `Hexa 8` J2 elastoplastic crash rail) and `ev_battery_pole_impact_crush` (3D elastoplastic pole indentation coupled to internal short and thermal runaway).

---

## Soft robotics, superelastic Nitinol, and pulsatile FSI (`omp-core/src/soft/`)

Pure-Rust constitutive and coupled study modules for elastomeric soft actuators, shape-memory alloy (SMA) stents, and vascular fluid–structure interaction:

* **Pneumatic soft bending actuator (`soft_pneumatic_actuator`, `pneumatic_cavity.rs`, `cavity_link.rs`):** couples an internal compressible ideal-gas chamber ($P_{\text{abs}} V(\kappa) = m R T$) to a hyperelastic extensible membrane wall (incompressible Neo-Hookean or $N$-term Ogden; presets `ecoflex_0030` at $\mu = 45\text{ kPa}$ and `dragon_skin_10` at $\mu = 150\text{ kPa}$) on an inextensible neutral layer (Polygerinos et al. 2015; Ogden 1997). Solves quasi-static pressure sweeps or transient RK2 choked/subsonic isentropic orifice charging ($\gamma = 1.4$) with follower-pressure bending equilibrium $M_{\text{el}}(\kappa) = P_{\text{gauge}} A_{\text{cav}} e_{\text{arm}}$ and curvature-dependent volume $V(\kappa) = V_0(1 + \alpha_V \kappa L)$. `PneumaticCavityDriver` also provides programmatic step-level coupling between `gas_volume` and `fe_shell`. Outputs: gauge pressure, curvature, tip angle, cavity volume, gas mass, and blocked tip force. Example: `pneumatic_soft_gripper_bending`.
* **Superelastic Nitinol SMA (`soft_nitinol_stent`, `nitinol.rs`):** 1D Brinson (1993) / Auricchio & Taylor (1997) incremental strain-driven return-mapping superelasticity with Reuss compliance $S(\xi) = (1-\xi)/E_A + \xi/E_M$, martensite fraction $\xi \in [0, 1]$, and Clausius–Clapeyron temperature-dependent forward ($A \to M$) and reverse ($M \to A$) transformation plateaus. Default medical-grade NiTi parameters are calibrated for body temperature ($310.15\text{ K}$, $E_A = 60\text{ GPa}$, $E_M = 28\text{ GPa}$, $\varepsilon_L = 0.05$, $C_M = C_A = 7\text{ MPa/K}$; Duerig et al. 1999). `NitinolStent` integrates through-thickness strut fibers over rectangular V-crown hinges to compute crimping Radial Resistive Force (RRF), self-expanding Chronic Outward Force (COF), radial contact pressure, martensite fraction, and hysteresis dissipation. Example: `nitinol_stent_pulsatile_fsi` (static crimp and release, no blood flow).
* **Pulsatile arterial FSI (`pulsatile_fsi.rs`):** couples a 3-element RCR Windkessel systemic load (Westerhof et al. 2009) and exact complex Womersley oscillatory flow / wall shear stress harmonics (Womersley 1955) to a compliant or Nitinol-stented arterial segment. Library functions only: no component or example model uses them.

---

## Topology optimization (`omp-core/src/topopt/` & `omp-core/src/topopt/pde_kernel.rs`)

OpenMultiPhysics provides both a structured-grid SIMP solver (`omp-core/src/topopt/pde_kernel.rs`) and a unified multi-physics implicit & continuum topology optimization platform (`omp-core/src/topopt/`).

### Four unified parametrizations (`TopOptMode`)

| Mode | Parametrization | Typical dimension | Primary use cases |
|---|---|---|---|
| **Mode A (`ImplicitMmv`)** | Parametric implicit SDF primitives & Moving Morphable Components / Voids (MMC/MMV) with $C^2$ fillet-by-construction `smin`/`smax` booleans | $d = 5\text{–}60$ | IPM motor flux barriers, cast ribbed housings, discrete cooling channels, surrogate/Bayesian multi-objective search (`Batch cEHVI BO`, `Surrogate NSGA-II`, `CMA-ES`, `Hybrid BO + Polish`) |
| **Mode B (`ImplicitLevelSet`)** | Free-form spectral / B-spline / RBF implicit level-set fields $\phi(\mathbf{x}) = \sum_j c_j \psi_j(\mathbf{x})$ | $d = 20\text{–}200$ | Arbitrary hole nucleation, merging, and splitting with smooth boundaries |
| **Mode C (`ContinuumSimp`)** | Unstructured (`Tri3`/`Tri6`, `Tet4`/`Tet10`) or structured (`Q4`/`H8`) element-wise SIMP / RAMP density fields with exact discrete adjoints | $d = 10^3\text{–}10^5$ | Stress-constrained brackets, AM overhang-constrained parts, compliant mechanisms, modal frequency maximization, fluid/CHT, wave inverse design |
| **Mode D (`GradedTpms`)** | Spatially graded implicit triply periodic minimal surface (TPMS) lattices: **Gyroid**, **Schwarz-P**, **Diamond**, and **Lidinoid** | low-dimensional grading fields | Lightweight cellular panels and infill structures (Schoen 1970; Maskery et al. 2018) |

### Filtering, manufacturing constraints, and optimizers (`mma.rs`, `pde/topopt.rs`)

* **Optimizers:** Optimality Criteria (`Oc`) bisection on structured grids (`pde/topopt.rs`) and generalized multi-constraint Method of Moving Asymptotes / Globally Convergent MMA (`MmaSolver`, Svanberg 1987) with move limits and continuation schedules (`BetaSchedule`).
* **Regularization & projections:** radial cone sensitivity/density filters (Sigmund 2001; Bourdin 2001), unstructured Helmholtz PDE density filter $-r^2 \nabla^2 \tilde{x} + \tilde{x} = x$ (Lazarov & Sigmund 2011), smoothed Heaviside projection, and 3-field robust (eroded/intermediate/dilated) projections (Wang, Lazarov & Sigmund 2011).
* **Manufacturing filters:** Langelaar (2016, 2017) 45° additive-manufacturing overhang filter (`LangelaarAmFilter`, exact chain-rule adjoint sensitivities along arbitrary `BuildDirection`) and casting draw-direction filter (`DrawDirectionFilter`).
* **Physics evaluators:**
  * Solid/thermal (`eval_solid.rs`): compliance, $qp$-relaxed KS / $P$-norm von Mises stress, compliant-mechanism output displacement, RAMP/Pedersen soft-min eigenfrequency, steady thermal conduction, thermo-elasticity, and $k=0$ cyclic-symmetry centrifugal rotor stress.
  * Fluid & conjugate heat transfer (`eval_fluid_cht.rs`): 2D staggered-MAC Darcy–Brinkman momentum + advection–diffusion energy with Borrvall–Petersson (2003) impermeability and exact coupled discrete adjoints.
  * IPM traction motor (`eval_motor.rs`): 4-stage cascaded feasibility-first optimization (Stage 0 SDF bridge thickness DFM $\to$ Stage 1 overspeed centrifugal stress $\to$ Stage 2 MTPA/field-weakening torque and hot demagnetization $\to$ Stage 3 WLTC Class 3b cycle efficiency vs. magnet mass).
  * Wave inverse design (`eval_wave.rs`): 2D complex-Helmholtz UPML finite elements with exact Wirtinger adjoint sensitivities for RF S-parameters ($|S_{21}|^2, |S_{11}|^2$) and acoustic transmission loss / barrier attenuation.

### Model-map components and examples

All six `topopt_*` analysis components declare domain-typed interfaces and follow the standard OpenMultiPhysics model-map workflow (they do **not** run standalone): place the physics part or domain and its boundary conditions, loads, or excitations on the map, wire them together, and then wire the `topopt_*` component to the target part/domain being optimized.

| Component kind | Required model-map wiring (`port` [Domain] $\to$ target) | Solver core & capabilities | Examples |
|---|---|---|---|
| `topopt_simp_2d` | `part` [Mech] $\to$ `fe_solid` / `fe_shell` with wired `fixed_support` + `force` | Structured 2D Q4 SIMP compliance minimization (OC vs. MMA, cone & Helmholtz filters) | `simp_topopt_mbb_bracket` |
| `topopt_solid_adv` | `part` [Mech] $\to$ `fe_solid` / `fe_shell` with wired `fixed_support`, `force`, `tsda`, `temperature_bc`, `heat_source` | Unstructured 2D `Tri3` multi-constraint MMA: KS stress, Langelaar AM overhang, compliant force inverter, modal cantilever, thermal heat spreader | `topopt_bracket_stress_am`, `topopt_compliant_gripper` |
| `topopt_implicit_housing` | `part` [Mech] $\to$ `fe_solid` with wired `fixed_support` + `force` (+ optional `cad_link`) | 3D implicit ribbed gearbox housing and spatially graded TPMS panels (Gyroid, Schwarz-P, Diamond) with conforming `Tet4` FE & watertight STL export | `topopt_implicit_gearbox_3d` |
| `topopt_fluid_cht` | `fluid` [Fluid] $\to$ `cfd_domain`; optional `heat` [Heat] $\to$ `th_mass` / `th_heat_source` | 2D staggered-MAC Darcy–Brinkman fluid & CHT (cold plate, 90° pipe bend, diffuser, implicit MMV channels) | `topopt_coldplate_cht` |
| `topopt_ipm_motor` | `machine` [Magnetic] $\to$ `mag_domain_2d`; optional `shaft` [Shaft] $\to$ `shaft` | Cascaded 4-stage IPM traction motor rotor (MMV capsules or B-spline level-set) | `topopt_ipm_motor_wltc` |
| `topopt_wave` | `waveguide` [Magnetic] $\to$ `rf_waveguide_2d.domain` (RF) and/or `acoustic` [Acoustic] $\to$ `ac_domain.boundaries` (acoustic) | 2D complex-Helmholtz UPML RF waveguide filters/bends/mode converters & acoustic mufflers/barriers | `topopt_wave_inverse_design` |

---

## Continuum PDE toolkit (`omp-core/src/pde/`)

Pure-Rust sparse linear algebra backbone and finite-element / finite-volume discretization library supporting real (`f64`) and complex (`C64`) systems up to $10^5\text{–}10^6$ unknowns:

* **Sparse linear algebra & solvers:**
  * `sparse`: CSR matrix (`CsrMatrix`) with Rayon-parallel SpMV/SpGEMM, triplet assembly, Dirichlet elimination, `faer` 0.24 `SparseColMat` conversion, and sparse direct LU/Cholesky (`direct`).
  * `krylov` & `precond`: CG, COCG, GMRES($m$), BiCGStab, and MINRES with Jacobi, SSOR, ILU(0), and ILU($k$) preconditioners, unified via `linsolve::solve` spec strings (e.g. `"cg+amg"`, `"gmres(30)+ilu(1)"`).
  * `amg`, `rsamg`, `ams`: smoothed-aggregation and classical Ruge–Stüben algebraic multigrid (`Amg`), plus Hiptmair–Xu Auxiliary-Space Maxwell preconditioner (`Ams`) for Nédélec $H(\text{curl})$ systems.
  * `gpu`: `wgpu` GPU-resident CSR SpMV and Jacobi-CG / BiCGStab (`f64` where supported, `f32` + iterative refinement elsewhere) with automatic size-threshold CPU fallback.
* **Finite-element spaces and assemblers:**
  * `mesh`, `quad`, `space`: simplex meshes (`Tri3`/`Tet4` with optional curved P2 edges), exact Gauss quadrature on segments/triangles/tetrahedra, Lagrange P1/P2, Nédélec $H(\text{curl})$, and Raviart–Thomas RT0 $H(\text{div})$ spaces.
  * `weakform`, `weakform_ast`, `assembly`, `eigen`: coefficient-form and expression-AST weak forms generic over `f64` and `Dual64` (exact forward sensitivities), stationary / BDF2 transient / shift-invert block subspace eigensolvers.
  * `maxwell`, `mixed`, `dg`, `rf`: curl-curl assembly and PEC cavity eigenmodes with gradient deflation, RT0–P0 mixed Poisson, broken P1/P2 SIPG/upwind discontinuous Galerkin, and RF waveguide S-parameter analysis (`rf_wr90_waveguide_pml_sparams`).
  * `vibroacoustic` / `vibroacoustic_cavity`: two-way coupled structural-modal / acoustic-FE cavity modes and monolithic harmonic response with interface power balance (`vac_plate_cavity`).
  * `field2d` & `fvm`: custom 2D PDE component (`pde_field_2d`) and unstructured cell-centered incompressible finite-volume flow (`fvm_flow_2d`: SIMPLEC/PISO, Rhie–Chow, $k$-$\omega$ SST, Boussinesq energy).
