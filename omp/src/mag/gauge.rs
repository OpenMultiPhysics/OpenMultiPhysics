//! Canonical `Tet4` edge extraction, Dirichlet-prioritized tree-cotree gauging, and
//! discretely solenoidal coil current ($\mathbf{J}_s = -\sigma_c\nabla\phi_c$) solver.
//!
//! References:
//! * Manges & Cendes (1995), *A generalized tree-cotree gauge for magnetic field computation*,
//!   IEEE Trans. Magn. 31(3), 1342–1347.
//! * Biro & Preis (1989/1990), *On the use of the magnetic vector potential in the finite element
//!   analysis of three-dimensional eddy currents*, IEEE Trans. Magn. 25(4), 3145–3159.
//!
//! All quantities are in SI units: coordinates [m], conductivity $\sigma_c$ [S/m], potential
//! $\phi_c$ [V], current $I$ [A], current density $\mathbf{J}_s$ [A/m²].

use crate::fe::{ElemShape, Mesh};
use crate::mag::fem3d_scalar::tet4_grad_vol;
use faer::linalg::solvers::Solve;
use faer::sparse::linalg::solvers::{Llt, Lu, SymbolicLlt, SymbolicLu};
use faer::sparse::{SparseColMat, Triplet};
use faer::{MatMut, Side};
use std::collections::{HashMap, VecDeque};

/// Local edge vertex pairs of a `Tet4` element (matching `ElemShape::Tet10.mid_edges()`).
pub const TET_EDGES: [[usize; 2]; 6] = [[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]];

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Canonical edge topology and element-edge incidence for a `Tet4` (or corner-extracted) mesh.
#[derive(Clone, Debug)]
pub struct EdgeMesh {
    pub n_nodes: usize,
    /// Canonical edges `[u, v]` with `u < v`, sorted lexicographically.
    pub edges: Vec<[u32; 2]>,
    /// Global edge indices for each of the 6 local edges of every element.
    pub elem_edges: Vec<[usize; 6]>,
    /// Orientation sign (`+1.0` if local `a -> b` matches canonical `u -> v`, `-1.0` otherwise).
    pub elem_edge_signs: Vec<[f64; 6]>,
    /// True for edges lying on the outer mesh boundary (`mesh.bfaces` or unmatched tet faces).
    pub boundary_edges: Vec<bool>,
}

impl EdgeMesh {
    /// Extract canonical edges, orientation signs, and boundary flags from a `Tet4` (or `Tet10` corner) mesh.
    pub fn from_tet4_mesh(mesh: &Mesh) -> Result<Self, String> {
        match mesh.shape {
            ElemShape::Tet4 | ElemShape::Tet10 => {}
            other => {
                return Err(format!(
                    "EdgeMesh requires a Tet4 (or Tet10 corner) mesh, got {other:?}"
                ));
            }
        }
        if mesh.elems.is_empty() {
            return Err("cannot extract edges from an empty mesh".into());
        }
        let n_nodes = mesh.nodes.len();
        let n_elems = mesh.elems.len();

        // Collect all unique canonical edges (u < v).
        let mut unique: Vec<[u32; 2]> = Vec::with_capacity(n_elems * 2);
        let mut face_counts: HashMap<[u32; 3], usize> = HashMap::with_capacity(n_elems * 2);
        let tet_faces = ElemShape::Tet4.faces();

        for (ei, e) in mesh.elems.iter().enumerate() {
            if e.len() < 4 {
                return Err(format!("element {ei} has fewer than 4 corner nodes"));
            }
            for &[la, lb] in &TET_EDGES {
                let a = e[la];
                let b = e[lb];
                if a as usize >= n_nodes || b as usize >= n_nodes {
                    return Err(format!("element {ei} references out-of-range node"));
                }
                unique.push([a.min(b), a.max(b)]);
            }
            for f in tet_faces {
                let mut key = [e[f[0]], e[f[1]], e[f[2]]];
                key.sort_unstable();
                *face_counts.entry(key).or_insert(0) += 1;
            }
        }
        unique.sort_unstable();
        unique.dedup();

        let n_edges = unique.len();
        let lookup = |u: u32, v: u32| -> (usize, f64) {
            let (key, sign) = if u < v { ([u, v], 1.0) } else { ([v, u], -1.0) };
            let idx = unique.binary_search(&key).expect("edge inserted above");
            (idx, sign)
        };

        let mut elem_edges = Vec::with_capacity(n_elems);
        let mut elem_edge_signs = Vec::with_capacity(n_elems);
        for e in &mesh.elems {
            let mut ee = [0usize; 6];
            let mut es = [0.0f64; 6];
            for (le, &[la, lb]) in TET_EDGES.iter().enumerate() {
                let (idx, sign) = lookup(e[la], e[lb]);
                ee[le] = idx;
                es[le] = sign;
            }
            elem_edges.push(ee);
            elem_edge_signs.push(es);
        }

        let mut boundary_edges = vec![false; n_edges];
        if !mesh.bfaces.is_empty() {
            for bf in &mesh.bfaces {
                if bf.nodes.len() >= 3 {
                    for &(a, b) in &[
                        (bf.nodes[0], bf.nodes[1]),
                        (bf.nodes[1], bf.nodes[2]),
                        (bf.nodes[2], bf.nodes[0]),
                    ] {
                        let key = [a.min(b), a.max(b)];
                        if let Ok(idx) = unique.binary_search(&key) {
                            boundary_edges[idx] = true;
                        }
                    }
                }
            }
        } else {
            for (tri, count) in face_counts {
                if count == 1 {
                    for &(a, b) in &[(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                        let key = [a.min(b), a.max(b)];
                        if let Ok(idx) = unique.binary_search(&key) {
                            boundary_edges[idx] = true;
                        }
                    }
                }
            }
        }

        Ok(Self {
            n_nodes,
            edges: unique,
            elem_edges,
            elem_edge_signs,
            boundary_edges,
        })
    }

    pub fn n_edges(&self) -> usize {
        self.edges.len()
    }

    /// Look up canonical edge `(u, v)` returning `(edge_index, orientation_sign)` relative to `u -> v`.
    #[inline]
    pub fn find_edge(&self, u: u32, v: u32) -> Option<(usize, f64)> {
        let (key, sign) = if u < v { ([u, v], 1.0) } else { ([v, u], -1.0) };
        self.edges.binary_search(&key).ok().map(|idx| (idx, sign))
    }

    /// Select boundary edges whose midpoint satisfies `pred`.
    pub fn boundary_edges_matching<F>(&self, mesh: &Mesh, pred: F) -> Vec<bool>
    where
        F: Fn([f64; 3]) -> bool,
    {
        self.edges
            .iter()
            .enumerate()
            .map(|(ei, &[u, v])| {
                if !self.boundary_edges[ei] {
                    return false;
                }
                let mid = scale3(add3(mesh.nodes[u as usize], mesh.nodes[v as usize]), 0.5);
                pred(mid)
            })
            .collect()
    }

    /// Discrete gradient operator $\mathbf{G}\phi$: returns $g_e = \phi_v - \phi_u$ per edge.
    pub fn discrete_gradient(&self, phi: &[f64]) -> Vec<f64> {
        self.edges
            .iter()
            .map(|&[u, v]| phi[v as usize] - phi[u as usize])
            .collect()
    }

    /// Discrete transpose gradient operator $\mathbf{G}^T \mathbf{f}_{\text{edge}}$ (weak divergence check).
    pub fn discrete_div_transpose(&self, f_edge: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.n_nodes];
        for (&[u, v], &fe) in self.edges.iter().zip(f_edge.iter()) {
            out[v as usize] += fe;
            out[u as usize] -= fe;
        }
        out
    }
}

/// Tree-cotree gauge partition of mesh edges.
#[derive(Clone, Debug)]
pub struct SpanningTreeGauge {
    /// True if edge belongs to the spanning tree $\mathcal{T}$.
    pub is_tree_edge: Vec<bool>,
    /// True if edge is fixed by a Dirichlet BC ($\mathbf{n}\times\mathbf{A}$).
    pub is_dirichlet_edge: Vec<bool>,
    /// Maps global edge index to cotree unknown index `0..n_cotree_dofs` (`None` if tree or Dirichlet).
    pub cotree_dof: Vec<Option<usize>>,
    /// Global edge indices of free cotree unknowns in DOF order.
    pub cotree_edges: Vec<usize>,
    pub n_tree_edges: usize,
    pub n_cotree_dofs: usize,
}

/// Build a BFS spanning tree $\mathcal{T}$ prioritizing `dirichlet_edges` first so boundary-fixed
/// edges form a valid forest before extending across interior edges.
///
/// Suitable for magnetostatic edge problems ($\mathbf{A}$ only). For $\mathbf{A}$–$V$ MQS problems
/// with two or more disconnected fixed-$V$ terminals, use [`build_spanning_tree_av`].
pub fn build_spanning_tree(edge_mesh: &EdgeMesh, dirichlet_edges: &[bool]) -> SpanningTreeGauge {
    let empty_v = vec![false; edge_mesh.n_nodes];
    build_spanning_tree_av(edge_mesh, dirichlet_edges, &empty_v)
}

/// Build a Dirichlet-prioritized BFS spanning tree $\mathcal{T}$ for coupled $\mathbf{A}$–$V$ MQS.
///
/// When `v_fixed_nodes` has two or more fixed-voltage nodes (e.g. disconnected terminal faces
/// $V = V_1$ and $V = V_2$), those nodes are pre-unified in the gauge quotient graph so the tree
/// never forms an $a_e = 0$ bridge between distinct $V$-terminals, keeping inter-terminal inductive
/// EMF paths in the cotree.
pub fn build_spanning_tree_av(
    edge_mesh: &EdgeMesh,
    dirichlet_edges: &[bool],
    v_fixed_nodes: &[bool],
) -> SpanningTreeGauge {
    let n_nodes = edge_mesh.n_nodes;
    let n_edges = edge_mesh.edges.len();
    let mut is_dir = vec![false; n_edges];
    for i in 0..n_edges.min(dirichlet_edges.len()) {
        is_dir[i] = dirichlet_edges[i];
    }

    let mut parent: Vec<usize> = (0..n_nodes).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }

    // Pre-union fixed-V terminal nodes so no tree bridge freezes inter-terminal EMF.
    let mut first_v_fixed: Option<usize> = None;
    for (ni, &fixed) in v_fixed_nodes.iter().enumerate().take(n_nodes) {
        if fixed {
            match first_v_fixed {
                None => first_v_fixed = Some(ni),
                Some(r0) => {
                    let ra = find(&mut parent, r0);
                    let rb = find(&mut parent, ni);
                    if ra != rb {
                        parent[rb] = ra;
                    }
                }
            }
        }
    }

    let mut adj_dir: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_nodes];
    let mut adj_int: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_nodes];
    for (ei, &[u, v]) in edge_mesh.edges.iter().enumerate() {
        let (uu, vv) = (u as usize, v as usize);
        if is_dir[ei] {
            adj_dir[uu].push((vv, ei));
            adj_dir[vv].push((uu, ei));
        } else {
            adj_int[uu].push((vv, ei));
            adj_int[vv].push((uu, ei));
        }
    }

    let mut is_tree_edge = vec![false; n_edges];
    let mut visited = vec![false; n_nodes];
    let mut q = VecDeque::new();

    // Pass 1: BFS spanning forest on Dirichlet edges first.
    for start in 0..n_nodes {
        if !visited[start] && !adj_dir[start].is_empty() {
            visited[start] = true;
            q.push_back(start);
            while let Some(u) = q.pop_front() {
                for &(v, ei) in &adj_dir[u] {
                    let ru = find(&mut parent, u);
                    let rv = find(&mut parent, v);
                    if ru != rv {
                        parent[ru] = rv;
                        is_tree_edge[ei] = true;
                        if !visited[v] {
                            visited[v] = true;
                            q.push_back(v);
                        }
                    }
                }
            }
        }
    }

    // Pass 2: Multi-source BFS from all Dirichlet-visited nodes across interior edges.
    for (v, &vis) in visited.iter().enumerate() {
        if vis {
            q.push_back(v);
        }
    }
    for start in 0..n_nodes {
        if !visited[start] && !adj_int[start].is_empty() {
            visited[start] = true;
            q.push_back(start);
        }
        while let Some(u) = q.pop_front() {
            for &(v, ei) in &adj_int[u] {
                let ru = find(&mut parent, u);
                let rv = find(&mut parent, v);
                if ru != rv {
                    parent[ru] = rv;
                    is_tree_edge[ei] = true;
                    if !visited[v] {
                        visited[v] = true;
                        q.push_back(v);
                    }
                }
            }
        }
    }

    let mut cotree_dof = vec![None; n_edges];
    let mut cotree_edges = Vec::new();
    let mut n_tree_edges = 0usize;
    for ei in 0..n_edges {
        if is_tree_edge[ei] {
            n_tree_edges += 1;
        } else if !is_dir[ei] {
            let dof = cotree_edges.len();
            cotree_dof[ei] = Some(dof);
            cotree_edges.push(ei);
        }
    }
    let n_cotree_dofs = cotree_edges.len();

    SpanningTreeGauge {
        is_tree_edge,
        is_dirichlet_edge: is_dir,
        cotree_dof,
        cotree_edges,
        n_tree_edges,
        n_cotree_dofs,
    }
}

/// Output of the discrete solenoidal coil current solver.
#[derive(Clone, Debug)]
pub struct SolenoidalCoilResult {
    /// Nodal coil potential $\phi_c$ [V] on all mesh nodes (0 outside coil).
    pub phi_c: Vec<f64>,
    /// Solenoidal source current density $\mathbf{J}_s$ [A/m²] per mesh element (zero outside coil).
    pub elem_js: Vec<[f64; 3]>,
    /// Unscaled current [A] produced by a 1 V terminal/cut potential difference.
    pub raw_current: f64,
    /// Scale factor applied to match `target_current`.
    pub scale_factor: f64,
    /// Max discrete weak divergence $|\mathbf{G}^T \mathbf{f}|$ [A] across free coil nodes.
    pub max_div_residual: f64,
}

/// Reusable CSC value buffer and symbolic Cholesky / LU cache for repeated solenoidal coil
/// Laplace solves on a fixed coil mesh topology.
#[derive(Default)]
pub struct CoilLaplaceCache {
    n: usize,
    csc: Option<SparseColMat<usize, f64>>,
    slot_map: Vec<usize>,
    slot_coords: Vec<(usize, usize)>,
    sym_llt: Option<SymbolicLlt<usize>>,
    sym_lu: Option<SymbolicLu<usize>>,
}

impl CoilLaplaceCache {
    pub fn invalidate(&mut self) {
        self.csc = None;
        self.slot_map.clear();
        self.slot_coords.clear();
        self.sym_llt = None;
        self.sym_lu = None;
    }

    /// Solves the SPD (or general fallback) coil Laplace system, reusing cached CSC storage and
    /// symbolic factorization whenever the sparsity pattern is unchanged.
    pub fn solve(
        &mut self,
        n: usize,
        trips: &[Triplet<usize, usize, f64>],
        rhs: &[f64],
    ) -> Result<Vec<f64>, String> {
        if n == 0 {
            return Ok(Vec::new());
        }
        let mut reused = false;
        if self.n == n
            && let Some(csc) = self.csc.as_mut()
        {
            let (symbolic, vals) = csc.parts_mut();
            vals.fill(0.0);
            let mut ok = true;
            let mut fallback_from = 0usize;
            if trips.len() == self.slot_map.len() {
                let mut matched = true;
                for (k, t) in trips.iter().enumerate() {
                    if (t.row, t.col) == self.slot_coords[k] {
                        vals[self.slot_map[k]] += t.val;
                    } else {
                        fallback_from = k;
                        matched = false;
                        break;
                    }
                }
                if matched {
                    reused = true;
                }
            }
            if !reused {
                for t in &trips[fallback_from..] {
                    if t.row >= n || t.col >= n {
                        ok = false;
                        break;
                    }
                    let range = symbolic.col_range(t.col);
                    let rows = &symbolic.row_idx()[range.clone()];
                    if let Ok(pos) = rows.binary_search(&t.row) {
                        vals[range.start + pos] += t.val;
                    } else {
                        ok = false;
                        break;
                    }
                }
                reused = ok;
            }
        }
        if !reused {
            let mat = SparseColMat::<usize, f64>::try_new_from_triplets(n, n, trips)
                .map_err(|e| format!("coil Laplace sparse assembly failed: {e:?}"))?;
            let symbolic = mat.symbolic();
            let mut slot_map = Vec::with_capacity(trips.len());
            let mut slot_coords = Vec::with_capacity(trips.len());
            for t in trips {
                let range = symbolic.col_range(t.col);
                let rows = &symbolic.row_idx()[range.clone()];
                let pos = rows.binary_search(&t.row).expect("triplet present in freshly built CSC");
                slot_map.push(range.start + pos);
                slot_coords.push((t.row, t.col));
            }
            self.sym_llt = SymbolicLlt::try_new(mat.symbolic(), Side::Lower).ok();
            self.sym_lu = None;
            self.n = n;
            self.csc = Some(mat);
            self.slot_map = slot_map;
            self.slot_coords = slot_coords;
        }
        let mat = self.csc.as_ref().unwrap();
        let mut out = rhs.to_vec();
        if let Some(s) = self.sym_llt.as_ref()
            && let Ok(llt) = Llt::try_new_with_symbolic(s.clone(), mat.as_ref(), Side::Lower)
        {
            llt.solve_in_place(MatMut::from_column_major_slice_mut(&mut out, n, 1));
            return Ok(out);
        }
        if self.sym_lu.is_none() {
            self.sym_lu = Some(
                SymbolicLu::try_new(mat.symbolic())
                    .map_err(|e| format!("coil Laplace symbolic LU failed: {e:?}"))?,
            );
        }
        let lu = Lu::try_new_with_symbolic(self.sym_lu.as_ref().unwrap().clone(), mat.as_ref())
            .map_err(|e| format!("coil Laplace LU failed: {e:?}"))?;
        lu.solve_in_place(MatMut::from_column_major_slice_mut(&mut out, n, 1));
        Ok(out)
    }
}

fn solve_spd_sparse(
    n: usize,
    trips: &[Triplet<usize, usize, f64>],
    rhs: &[f64],
) -> Result<Vec<f64>, String> {
    let mut cache = CoilLaplaceCache::default();
    cache.solve(n, trips, rhs)
}

fn compute_coil_div_residual(
    mesh: &Mesh,
    edge_mesh: &EdgeMesh,
    coil_elems: &[usize],
    elem_js: &[[f64; 3]],
    active_node_mask: &[bool],
    ignore_nodes: &[bool],
) -> Result<f64, String> {
    let mut f_edge = vec![0.0; edge_mesh.edges.len()];
    for &ei in coil_elems {
        let e = &mesh.elems[ei];
        let xe: [[f64; 3]; 4] = std::array::from_fn(|k| mesh.nodes[e[k] as usize]);
        let (g, vol) = tet4_grad_vol(xe)?;
        let js = elem_js[ei];
        for (m, &[ia, ib]) in TET_EDGES.iter().enumerate() {
            let edge_id = edge_mesh.elem_edges[ei][m];
            let s = edge_mesh.elem_edge_signs[ei][m];
            f_edge[edge_id] += s * (vol / 4.0) * dot3(js, sub3(g[ib], g[ia]));
        }
    }
    let gt_f = edge_mesh.discrete_div_transpose(&f_edge);
    let mut max_res = 0.0f64;
    for (ni, &val) in gt_f.iter().enumerate() {
        if active_node_mask[ni] && !ignore_nodes[ni] {
            max_res = max_res.max(val.abs());
        }
    }
    Ok(max_res)
}

/// Compute discretely solenoidal $\mathbf{J}_s = -\sigma_c \nabla\phi_c$ on an open coil region
/// with inlet/outlet terminal nodes.
///
/// Solves $-\nabla\cdot(\sigma_c\nabla\phi_c) = 0$ on `coil_elems` (`Tet4`) with $\phi_c = 1$ on
/// `inlet_nodes` and $\phi_c = 0$ on `outlet_nodes`, then scales $\mathbf{J}_s$ so the net
/// terminal current equals `target_current` [A] (or $N I$ [A·turns]).
pub fn solve_solenoidal_coil_terminals(
    mesh: &Mesh,
    edge_mesh: &EdgeMesh,
    coil_elems: &[usize],
    sigma_c: f64,
    inlet_nodes: &[u32],
    outlet_nodes: &[u32],
    target_current: f64,
) -> Result<SolenoidalCoilResult, String> {
    if coil_elems.is_empty() {
        return Err("coil_elems must not be empty".into());
    }
    if !(sigma_c > 0.0) {
        return Err(format!("coil conductivity sigma_c must be positive, got {sigma_c}"));
    }
    if inlet_nodes.is_empty() || outlet_nodes.is_empty() {
        return Err("coil terminal solver requires non-empty inlet_nodes and outlet_nodes".into());
    }

    let n_nodes = mesh.nodes.len();
    let n_elems = mesh.elems.len();
    let mut active = vec![false; n_nodes];
    for &ei in coil_elems {
        for &nd in &mesh.elems[ei][..4] {
            active[nd as usize] = true;
        }
    }

    let mut is_inlet = vec![false; n_nodes];
    let mut is_outlet = vec![false; n_nodes];
    let mut fixed = vec![false; n_nodes];
    let mut phi_c = vec![0.0; n_nodes];
    for &nd in inlet_nodes {
        let i = nd as usize;
        if i < n_nodes && active[i] {
            is_inlet[i] = true;
            fixed[i] = true;
            phi_c[i] = 1.0;
        }
    }
    for &nd in outlet_nodes {
        let i = nd as usize;
        if i < n_nodes && active[i] {
            if is_inlet[i] {
                return Err(format!("node {i} is in both inlet_nodes and outlet_nodes"));
            }
            is_outlet[i] = true;
            fixed[i] = true;
            phi_c[i] = 0.0;
        }
    }
    if !is_inlet.iter().any(|&b| b) || !is_outlet.iter().any(|&b| b) {
        return Err("inlet_nodes and outlet_nodes must touch coil_elems".into());
    }

    let mut free_map = vec![None; n_nodes];
    let mut n_free = 0usize;
    for i in 0..n_nodes {
        if active[i] && !fixed[i] {
            free_map[i] = Some(n_free);
            n_free += 1;
        }
    }

    let mut trips = Vec::with_capacity(coil_elems.len() * 16);
    let mut rhs = vec![0.0; n_free];
    let mut grads = Vec::with_capacity(coil_elems.len());
    for &ei in coil_elems {
        let e = &mesh.elems[ei];
        let xe: [[f64; 3]; 4] = std::array::from_fn(|k| mesh.nodes[e[k] as usize]);
        let (g, vol) = tet4_grad_vol(xe)?;
        grads.push((ei, g, vol));
        let w = sigma_c * vol;
        for a in 0..4 {
            let na = e[a] as usize;
            if let Some(da) = free_map[na] {
                for b in 0..4 {
                    let nb = e[b] as usize;
                    let ke = w * dot3(g[a], g[b]);
                    if let Some(db) = free_map[nb] {
                        trips.push(Triplet::new(da, db, ke));
                    } else {
                        rhs[da] -= ke * phi_c[nb];
                    }
                }
            }
        }
    }

    let sol = solve_spd_sparse(n_free, &trips, &rhs)?;
    for (i, fm) in free_map.iter().enumerate() {
        if let Some(d) = *fm {
            phi_c[i] = sol[d];
        }
    }

    // Raw current entering coil from inlet_nodes: sum_{i in inlet} (K_sigma * phi_c)_i.
    let mut raw_current = 0.0;
    for &(ei, g, vol) in &grads {
        let e = &mesh.elems[ei];
        let mut grad_phi = [0.0; 3];
        for a in 0..4 {
            grad_phi = add3(grad_phi, scale3(g[a], phi_c[e[a] as usize]));
        }
        let w = sigma_c * vol;
        for a in 0..4 {
            let na = e[a] as usize;
            if is_inlet[na] {
                raw_current += w * dot3(grad_phi, g[a]);
            }
        }
    }
    if raw_current.abs() <= 1e-30 {
        return Err("coil Laplace solve produced zero current between terminals".into());
    }
    let scale_factor = target_current / raw_current;
    for v in &mut phi_c {
        *v *= scale_factor;
    }

    let mut elem_js = vec![[0.0; 3]; n_elems];
    for &(ei, g, _) in &grads {
        let e = &mesh.elems[ei];
        let mut grad_phi = [0.0; 3];
        for a in 0..4 {
            grad_phi = add3(grad_phi, scale3(g[a], phi_c[e[a] as usize]));
        }
        elem_js[ei] = scale3(grad_phi, -sigma_c);
    }

    let max_div_residual =
        compute_coil_div_residual(mesh, edge_mesh, coil_elems, &elem_js, &active, &fixed)?;

    Ok(SolenoidalCoilResult {
        phi_c,
        elem_js,
        raw_current,
        scale_factor,
        max_div_residual,
    })
}

/// Compute discretely solenoidal $\mathbf{J}_s$ on a **closed-loop** coil (no terminal faces) using
/// a periodic cut-plane potential jump $\Delta V$ across `cut_point` / `cut_normal`.
///
/// Positive `target_current` [A] circulates along `+cut_normal`. Elements whose centroid lies
/// within `cut_gate` (if provided) and across the `cut_normal` plane form a watertight conforming
/// cut surface $\Sigma_{\text{cut}}$ where $\mathbf{G}^T \mathbf{f} = 0$ holds at every coil node.
#[allow(clippy::too_many_arguments)]
pub fn solve_solenoidal_coil_cut(
    mesh: &Mesh,
    edge_mesh: &EdgeMesh,
    coil_elems: &[usize],
    sigma_c: f64,
    cut_point: [f64; 3],
    cut_normal: [f64; 3],
    cut_gate: Option<&dyn Fn([f64; 3]) -> bool>,
    target_current: f64,
) -> Result<SolenoidalCoilResult, String> {
    if coil_elems.is_empty() {
        return Err("coil_elems must not be empty".into());
    }
    if !(sigma_c > 0.0) {
        return Err(format!("coil conductivity sigma_c must be positive, got {sigma_c}"));
    }
    let n_len = dot3(cut_normal, cut_normal).sqrt();
    if n_len <= 1e-30 {
        return Err("cut_normal must be nonzero".into());
    }
    let n_hat = scale3(cut_normal, 1.0 / n_len);

    let n_nodes = mesh.nodes.len();
    let n_elems = mesh.elems.len();
    let mut is_coil_elem = vec![false; n_elems];
    let mut active = vec![false; n_nodes];
    let mut elem_side = HashMap::<usize, i8>::with_capacity(coil_elems.len());

    for &ei in coil_elems {
        is_coil_elem[ei] = true;
        let e = &mesh.elems[ei];
        let mut cen = [0.0; 3];
        for &nd in &e[..4] {
            let ni = nd as usize;
            active[ni] = true;
            cen = add3(cen, mesh.nodes[ni]);
        }
        cen = scale3(cen, 0.25);
        let in_gate = cut_gate.is_none_or(|g| g(cen));
        if in_gate {
            let s = dot3(sub3(cen, cut_point), n_hat);
            elem_side.insert(ei, if s >= 0.0 { 1 } else { -1 });
        }
    }

    // Identify conforming cut triangles separating +1 and -1 coil elements.
    let tet_faces = ElemShape::Tet4.faces();
    let mut face_map: HashMap<[u32; 3], Vec<usize>> = HashMap::new();
    for &ei in coil_elems {
        let e = &mesh.elems[ei];
        for f in tet_faces {
            let mut key = [e[f[0]], e[f[1]], e[f[2]]];
            key.sort_unstable();
            face_map.entry(key).or_default().push(ei);
        }
    }

    let mut cut_nodes = vec![false; n_nodes];
    let mut has_cut = false;
    for (tri, list) in face_map {
        if list.len() == 2 {
            let s0 = elem_side.get(&list[0]).copied().unwrap_or(0);
            let s1 = elem_side.get(&list[1]).copied().unwrap_or(0);
            if s0 * s1 == -1 {
                has_cut = true;
                for &nd in &tri {
                    cut_nodes[nd as usize] = true;
                }
            }
        }
    }
    if !has_cut {
        return Err("cut plane did not intersect the closed coil mesh inside cut_gate".into());
    }

    // Pin one reference coil node (prefer one not on cut) to remove the additive constant nullspace.
    let pin = (0..n_nodes)
        .find(|&i| active[i] && !cut_nodes[i])
        .or_else(|| (0..n_nodes).find(|&i| active[i]))
        .ok_or_else(|| "no active nodes in coil".to_string())?;

    let mut free_map = vec![None; n_nodes];
    let mut n_free = 0usize;
    for i in 0..n_nodes {
        if active[i] && i != pin {
            free_map[i] = Some(n_free);
            n_free += 1;
        }
    }

    let dv_jump = 1.0;
    let mut trips = Vec::with_capacity(coil_elems.len() * 16);
    let mut rhs = vec![0.0; n_free];
    let mut grads = Vec::with_capacity(coil_elems.len());
    let mut minus_cut_elems: Vec<(usize, [f64; 4])> = Vec::new();

    for &ei in coil_elems {
        let e = &mesh.elems[ei];
        let xe: [[f64; 3]; 4] = std::array::from_fn(|k| mesh.nodes[e[k] as usize]);
        let (g, vol) = tet4_grad_vol(xe)?;
        grads.push((ei, g, vol));
        let is_minus = elem_side.get(&ei).copied().unwrap_or(0) == -1;
        let jump_e: [f64; 4] = std::array::from_fn(|k| {
            if is_minus && cut_nodes[e[k] as usize] {
                -dv_jump
            } else {
                0.0
            }
        });
        let has_jump = jump_e.iter().any(|&v| v != 0.0);
        if has_jump {
            minus_cut_elems.push((ei, jump_e));
        }

        let w = sigma_c * vol;
        for a in 0..4 {
            let na = e[a] as usize;
            if let Some(da) = free_map[na] {
                for b in 0..4 {
                    let nb = e[b] as usize;
                    let ke = w * dot3(g[a], g[b]);
                    if let Some(db) = free_map[nb] {
                        trips.push(Triplet::new(da, db, ke));
                    }
                    if has_jump {
                        rhs[da] -= ke * jump_e[b];
                    }
                }
            }
        }
    }

    let sol = solve_spd_sparse(n_free, &trips, &rhs)?;
    let mut phi_c = vec![0.0; n_nodes];
    for (i, fm) in free_map.iter().enumerate() {
        if let Some(d) = *fm {
            phi_c[i] = sol[d];
        }
    }

    // Compute raw current crossing the cut surface in +cut_normal direction.
    let jump_map: HashMap<usize, [f64; 4]> = minus_cut_elems.into_iter().collect();
    let mut raw_current = 0.0;
    for &(ei, g, vol) in &grads {
        if let Some(jump_e) = jump_map.get(&ei) {
            let e = &mesh.elems[ei];
            let mut grad_phi = [0.0; 3];
            for a in 0..4 {
                grad_phi = add3(grad_phi, scale3(g[a], phi_c[e[a] as usize] + jump_e[a]));
            }
            let w = sigma_c * vol;
            for a in 0..4 {
                if cut_nodes[e[a] as usize] {
                    // On minus side, grad N_a points in +cut_normal toward cut face,
                    // and J = -sigma grad_phi, so J . grad N_a = -w * grad_phi . grad N_a > 0!
                    raw_current -= w * dot3(grad_phi, g[a]);
                }
            }
        }
    }
    if raw_current.abs() <= 1e-30 {
        return Err("closed-loop coil cut solve produced zero current".into());
    }
    let scale_factor = target_current / raw_current;
    for v in &mut phi_c {
        *v *= scale_factor;
    }

    let mut elem_js = vec![[0.0; 3]; n_elems];
    for &(ei, g, _) in &grads {
        let e = &mesh.elems[ei];
        let jump_e = jump_map.get(&ei).copied().unwrap_or([0.0; 4]);
        let mut grad_phi = [0.0; 3];
        for a in 0..4 {
            grad_phi = add3(
                grad_phi,
                scale3(g[a], phi_c[e[a] as usize] + scale_factor * jump_e[a]),
            );
        }
        elem_js[ei] = scale3(grad_phi, -sigma_c);
    }

    // No fixed nodes should be ignored: closed-loop discrete divergence must vanish at EVERY coil node!
    let no_ignore = vec![false; n_nodes];
    let max_div_residual =
        compute_coil_div_residual(mesh, edge_mesh, coil_elems, &elem_js, &active, &no_ignore)?;

    Ok(SolenoidalCoilResult {
        phi_c,
        elem_js,
        raw_current,
        scale_factor,
        max_div_residual,
    })
}
