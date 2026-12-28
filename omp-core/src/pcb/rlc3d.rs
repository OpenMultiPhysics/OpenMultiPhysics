//! 3D Multi-Conductor Parasitic `R_DC`, `L_DC`, `R_AC(f)`, `L_AC(f)`, and Electrostatic `C` Extraction.
//!
//! Combines the 3D `H(curl)` $\mathbf{A}$–$V$ edge-element solver ([`crate::mag::fem3d_edge`]) with
//! the 3D Lagrange P1 scalar Poisson solver ([`crate::pde::assembly`]) on a shared `Tet4` mesh:
//!
//! * **DC resistance & inductance (`R_DC`, `L_DC`):** Solves $-\nabla\cdot(\sigma\nabla\phi) = 0$
//!   for terminal-driven conductors to obtain $\mathbf{G}_{\text{DC}}$ and $\mathbf{R}_{\text{DC}} = \mathbf{G}_{\text{DC}}^{-1}$
//!   (or $\int \sigma^{-1} \mathbf{j}_i \cdot \mathbf{j}_j\, d\Omega$ for closed loops), then solves
//!   3D magnetostatic edge-FEM $\mathbf{K}\mathbf{a}_j = \mathbf{f}_j$ for
//!   $L_{\text{DC},ij} = \mathbf{f}_i^T \mathbf{a}_j$ ($W_m = \frac{1}{2}\mathbf{I}^T\mathbf{L}_{\text{DC}}\mathbf{I}$).
//! * **AC skin & proximity impedance (`R_AC(f)`, `L_AC(f)`, `Z(f)`):** Solves the linear
//!   time-harmonic 3D $\mathbf{A}$–$V$ system across arbitrary frequencies (reusing the symbolic
//!   complex LU ordering and affine $(\mathbf{K}_{\text{real}}, \mathbf{M}_{\text{imag}})$ decomposition),
//!   inverting the weak-form terminal admittance $\mathbf{Z}(\omega) = \mathbf{Y}(\omega)^{-1}$ so
//!   $P_{\text{loss}} = \frac{1}{2}\mathbf{I}^H \mathbf{R}_{\text{AC}} \mathbf{I}$ and
//!   $W_m = \frac{1}{4}\mathbf{I}^H \mathbf{L}_{\text{AC}} \mathbf{I}$.
//! * **3D Maxwell capacitance matrix (`C`):** Solves $-\nabla\cdot(\varepsilon_0\varepsilon_r\nabla\phi_j) = 0$
//!   in the dielectric exterior with $\phi_j = 1$ V on conductor $j$ and $0$ V on all other conductors
//!   and ground boundaries, evaluating $C_{ij} = \boldsymbol{\phi}_i^T \mathbf{K}_\varepsilon \boldsymbol{\phi}_j$
//!   ($W_e = \frac{1}{2}\mathbf{V}^T \mathbf{C} \mathbf{V}$).
//!
//! Reference: classical 3D PEEC / edge-FEM parasitic extraction (Qian et al., 2003; Bíró & Preis, 1989).
//!
//! All quantities are in SI units: coordinates [m], conductivity $\sigma$ [S/m], frequency [Hz],
//! resistance [$\Omega$], inductance [H], impedance [$\Omega$], capacitance [F].

pub use crate::mag::fem3d_edge::{ConductorPort3d, EdgeRlMatrix, EdgeRlSweepResult};

use super::l0::EPS0;
use crate::fe::{ElemShape, Mesh};
use crate::mag::fem3d_edge::{EdgeDirichletBc, EdgeGauge, EdgeRegionSpec, extract_3d_rl_sweep};
use crate::mag::gauge::EdgeMesh;
use crate::mag::materials::MagMaterial;
use crate::pde::assembly::assemble_scalar;
use crate::pde::direct::{DirectSolver, Reduction};
use crate::pde::mesh::SimplexMesh;
use crate::pde::space::{Space, SpaceKind};
use crate::pde::weakform::{Coef, ScalarPde};
use num_complex::Complex64;
use std::collections::HashSet;

/// Dielectric and electrostatic ground-boundary specification for 3D capacitance extraction.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Dielectric3dSpec {
    /// Relative permittivity $\varepsilon_r$ indexed by mesh region ID (missing entries default to `1.0`).
    pub region_eps_r: Vec<f64>,
    /// Explicit grounded boundary nodes ($\phi = 0$ V, e.g., reference ground planes or shield box).
    pub ground_boundary_nodes: Vec<u32>,
    /// If `true`, pins all outer mesh boundary nodes not belonging to a signal conductor to `0` V.
    pub outer_boundary_grounded: bool,
}

/// Configuration for unified 3D `R_DC`, `L_DC`, `R_AC(f)`, `L_AC(f)`, and optional `C` extraction.
#[derive(Clone, Debug)]
pub struct Rlc3dConfig {
    /// Gauge enforcement for the 3D `H(curl)` edge-element solver.
    pub gauge: EdgeGauge,
    /// Magnetic Dirichlet boundary conditions ($\mathbf{n}\times\mathbf{A}$).
    pub dirichlet_a: Vec<EdgeDirichletBc>,
    /// Positive AC extraction frequencies [Hz] (empty extracts DC `R_DC`, `L_DC`, and optional `C` only).
    pub freqs_hz: Vec<f64>,
    /// Optional electrostatic dielectric specification enabling 3D Maxwell capacitance extraction.
    pub dielectric: Option<Dielectric3dSpec>,
}

impl Default for Rlc3dConfig {
    fn default() -> Self {
        Self {
            gauge: EdgeGauge::TreeCotree,
            dirichlet_a: Vec::new(),
            freqs_hz: Vec::new(),
            dielectric: None,
        }
    }
}

/// Complete 3D multi-conductor parasitic `R(f)`, `L(f)`, `Z(f)`, and optional `C` extraction result.
#[derive(Clone, Debug, PartialEq)]
pub struct Rlc3dResult {
    pub port_names: Vec<String>,
    /// DC resistance matrix $\mathbf{R}_{\text{DC}}$ [Ω].
    pub r_dc_ohm: Vec<Vec<f64>>,
    /// DC inductance matrix $\mathbf{L}_{\text{DC}}$ [H].
    pub l_dc_h: Vec<Vec<f64>>,
    /// Evaluated positive AC frequencies [Hz].
    pub freqs_hz: Vec<f64>,
    /// Frequency-dependent AC resistance matrices $\mathbf{R}_{\text{AC}}(f)$ [Ω].
    pub r_ac_ohm: Vec<Vec<Vec<f64>>>,
    /// Frequency-dependent AC inductance matrices $\mathbf{L}_{\text{AC}}(f)$ [H].
    pub l_ac_h: Vec<Vec<Vec<f64>>>,
    /// Frequency-dependent complex impedance matrices $\mathbf{Z}(f) = \mathbf{R}_{\text{AC}}(f) + j\omega\mathbf{L}_{\text{AC}}(f)$ [Ω].
    pub z_ac_ohm: Vec<Vec<Vec<Complex64>>>,
    /// Symmetric Maxwell capacitance matrix $\mathbf{C}$ [F] (`W_e = 0.5 * V^T C V`), if requested.
    pub c_maxwell_f: Option<Vec<Vec<f64>>>,
    /// Circuit/SPICE mutual capacitance matrix [F] (diagonal = self-to-ground, off-diagonal = `-C_ij >= 0`).
    pub c_mutual_f: Option<Vec<Vec<f64>>>,
}

/// Converts a symmetric Maxwell capacitance matrix to circuit/mutual form:
/// $C_{ii}^{\text{mut}} = \sum_j C_{ij}^{\text{Max}}$ (capacitance to ground) and
/// $C_{ij}^{\text{mut}} = -C_{ij}^{\text{Max}}$ for $i \neq j$.
pub fn maxwell_to_mutual_capacitance(c_maxwell: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = c_maxwell.len();
    let mut out = vec![vec![0.0; n]; n];
    for i in 0..n {
        let mut row_sum = 0.0;
        for j in 0..n {
            if j < c_maxwell[i].len() {
                row_sum += c_maxwell[i][j];
                if i != j {
                    out[i][j] = -c_maxwell[i][j];
                }
            }
        }
        out[i][i] = row_sum;
    }
    out
}

/// Collects sorted, deduplicated mesh node indices associated with each [`ConductorPort3d`]
/// from its `region_ids` (falling back to terminal nodes if `region_ids` is empty).
pub fn port_conductor_nodes(mesh: &Mesh, ports: &[ConductorPort3d]) -> Vec<Vec<u32>> {
    ports
        .iter()
        .map(|port| {
            let mut set: HashSet<u32> = HashSet::new();
            if !port.region_ids.is_empty() {
                let reg_set: HashSet<u32> = port.region_ids.iter().copied().collect();
                for (ei, e) in mesh.elems.iter().enumerate() {
                    if reg_set.contains(&mesh.elem_region_of(ei)) {
                        for &nd in e {
                            set.insert(nd);
                        }
                    }
                }
            } else {
                for &nd in port.inlet_nodes.iter().chain(port.outlet_nodes.iter()) {
                    set.insert(nd);
                }
            }
            let mut nodes: Vec<u32> = set.into_iter().collect();
            nodes.sort_unstable();
            nodes
        })
        .collect()
}

/// Extracts the 3D electrostatic Maxwell capacitance matrix $\mathbf{C}$ [F] on a `Tet4` mesh
/// by reusing the 3D Lagrange P1 scalar Poisson assembler in [`crate::pde::assembly`].
///
/// Each conductor in `conductor_node_sets` is held sequentially at $\phi_j = 1$ V while all other
/// conductors and ground boundary nodes are held at $0$ V. Because $\nabla\phi = 0$ on tetrahedra
/// strictly inside a conductor, the global stiffness quadratic form
/// $C_{ij} = \boldsymbol{\phi}_i^T \mathbf{K}_\varepsilon \boldsymbol{\phi}_j$ equals the exact
/// dielectric electrostatic energy coupling.
pub fn extract_3d_capacitance_matrix(
    mesh: &Mesh,
    conductor_node_sets: &[Vec<u32>],
    dielectric: &Dielectric3dSpec,
) -> Result<Vec<Vec<f64>>, String> {
    if mesh.shape != ElemShape::Tet4 {
        return Err(format!("extract_3d_capacitance_matrix requires a Tet4 mesh, got {:?}", mesh.shape));
    }
    if conductor_node_sets.is_empty() {
        return Err("extract_3d_capacitance_matrix requires at least one conductor".into());
    }
    let n_nodes = mesh.nodes.len();
    let n_cond = conductor_node_sets.len();

    let mut cells = Vec::with_capacity(mesh.elems.len());
    let mut regions = Vec::with_capacity(mesh.elems.len());
    let mut used = vec![false; n_nodes];
    let mut max_reg = 0usize;
    for (ei, e) in mesh.elems.iter().enumerate() {
        if e.len() < 4 {
            return Err(format!("element {ei} has fewer than 4 nodes"));
        }
        cells.push([e[0], e[1], e[2], e[3]]);
        for &nd in &e[..4] {
            let i = nd as usize;
            if i >= n_nodes {
                return Err(format!("element {ei} references out-of-range node {i}"));
            }
            used[i] = true;
        }
        let r = mesh.elem_region_of(ei);
        max_reg = max_reg.max(r as usize);
        regions.push(r);
    }

    let mut eps_vec = vec![EPS0; max_reg + 1];
    for (r, &er) in dielectric.region_eps_r.iter().enumerate() {
        if !er.is_finite() || er <= 0.0 {
            return Err(format!("dielectric region {r} relative permittivity must be finite and > 0, got {er}"));
        }
        if r < eps_vec.len() {
            eps_vec[r] = er * EPS0;
        }
    }

    let smesh = SimplexMesh::new(3, mesh.nodes.clone(), cells, regions)?;
    let space = Space::new(&smesh, SpaceKind::P1);
    let pde = ScalarPde::poisson(Coef::Region(eps_vec), Coef::zero());
    let sys = assemble_scalar(&smesh, &space, &pde, 0.0, false)?;
    let k_full = sys.full_k();

    // Classify signal conductors (taking precedence over outer_boundary_grounded so conductors
    // terminating flush on open end-cap walls retain their Dirichlet V = 1 V excitation).
    let mut owner: Vec<Option<usize>> = vec![None; n_nodes];
    let mut fixed = vec![false; n_nodes];
    for (ci, nodes) in conductor_node_sets.iter().enumerate() {
        if nodes.is_empty() {
            return Err(format!("conductor {ci} has an empty node set"));
        }
        for &nd in nodes {
            let i = nd as usize;
            if i >= n_nodes {
                return Err(format!("conductor {ci} node {i} out of bounds ({n_nodes})"));
            }
            if let Some(prev) = owner[i]
                && prev != ci
            {
                return Err(format!("node {i} is assigned to both conductor {prev} and conductor {ci}"));
            }
            owner[i] = Some(ci);
            fixed[i] = true;
        }
    }

    if dielectric.outer_boundary_grounded {
        for bf in smesh.boundary_facets(None) {
            for v in smesh.facet_vertices(bf.facet as usize) {
                let i = v as usize;
                if owner[i].is_none() {
                    fixed[i] = true;
                }
            }
        }
        for (i, &is_b) in mesh.boundary.iter().enumerate() {
            if is_b && i < n_nodes && owner[i].is_none() {
                fixed[i] = true;
            }
        }
    }
    for &nd in &dielectric.ground_boundary_nodes {
        let i = nd as usize;
        if i >= n_nodes {
            return Err(format!("ground boundary node {i} out of bounds ({n_nodes})"));
        }
        if owner[i].is_some() {
            return Err(format!("ground boundary node {i} overlaps a signal conductor"));
        }
        fixed[i] = true;
    }

    // Pin any vertex unreferenced by tetrahedra so it cannot produce a zero row in K_red.
    for (i, &is_used) in used.iter().enumerate() {
        if !is_used {
            fixed[i] = true;
        }
    }

    let red = Reduction::new(&fixed);
    let k_red = red.restrict(&k_full);
    let solver = DirectSolver::factor(red.n_free(), &k_red, true)?;

    let mut phi_cols: Vec<Vec<f64>> = Vec::with_capacity(n_cond);
    for ci in 0..n_cond {
        let mut u = vec![0.0; n_nodes];
        for &nd in &conductor_node_sets[ci] {
            u[nd as usize] = 1.0;
        }
        let rhs = red.lifted_rhs(&k_full, &sys.f, &u);
        let xr = solver.solve(&rhs);
        if xr.iter().any(|v| !v.is_finite()) {
            return Err("3D electrostatic stiffness matrix is singular (provide a ground boundary)".into());
        }
        red.scatter(&xr, &mut u);
        phi_cols.push(u);
    }

    let mut c_mat = vec![vec![0.0; n_cond]; n_cond];
    for &(r, c, v) in &k_full {
        let ri = r as usize;
        let ci = c as usize;
        for i in 0..n_cond {
            let pi = phi_cols[i][ri];
            if pi == 0.0 {
                continue;
            }
            for j in 0..n_cond {
                c_mat[i][j] += pi * v * phi_cols[j][ci];
            }
        }
    }
    for i in 0..n_cond {
        for j in (i + 1)..n_cond {
            let avg = 0.5 * (c_mat[i][j] + c_mat[j][i]);
            c_mat[i][j] = avg;
            c_mat[j][i] = avg;
        }
    }
    Ok(c_mat)
}

/// Performs unified 3D parasitic extraction returning `R_DC`, `L_DC`, wideband `R_AC(f)`, `L_AC(f)`,
/// `Z(f)`, and optional 3D electrostatic Maxwell and mutual capacitance matrices `C`.
pub fn extract_3d_rlc(
    mesh: &Mesh,
    edge_mesh: &EdgeMesh,
    materials: &[MagMaterial],
    regions: &[EdgeRegionSpec],
    ports: &[ConductorPort3d],
    cfg: &Rlc3dConfig,
) -> Result<Rlc3dResult, String> {
    let rl = extract_3d_rl_sweep(
        mesh,
        edge_mesh,
        materials,
        regions,
        cfg.gauge,
        &cfg.dirichlet_a,
        ports,
        &cfg.freqs_hz,
    )?;

    let (c_maxwell_f, c_mutual_f) = if let Some(diel) = &cfg.dielectric {
        let cond_nodes = port_conductor_nodes(mesh, ports);
        let c_max = extract_3d_capacitance_matrix(mesh, &cond_nodes, diel)?;
        let c_mut = maxwell_to_mutual_capacitance(&c_max);
        (Some(c_max), Some(c_mut))
    } else {
        (None, None)
    };

    let mut freqs_hz = Vec::with_capacity(rl.ac.len());
    let mut r_ac_ohm = Vec::with_capacity(rl.ac.len());
    let mut l_ac_h = Vec::with_capacity(rl.ac.len());
    let mut z_ac_ohm = Vec::with_capacity(rl.ac.len());
    for m in rl.ac {
        freqs_hz.push(m.freq_hz);
        r_ac_ohm.push(m.r_ohm);
        l_ac_h.push(m.l_h);
        z_ac_ohm.push(m.z_ohm);
    }

    Ok(Rlc3dResult {
        port_names: rl.dc.port_names,
        r_dc_ohm: rl.dc.r_ohm,
        l_dc_h: rl.dc.l_h,
        freqs_hz,
        r_ac_ohm,
        l_ac_h,
        z_ac_ohm,
        c_maxwell_f,
        c_mutual_f,
    })
}
