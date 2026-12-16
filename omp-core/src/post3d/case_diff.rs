//! Case-to-case field difference.
//!
//! The difference `d = f_A - f_B` of a nodal field of two cases is evaluated on the mesh of case A.
//! When both cases use the same mesh (identical coordinates and connectivity) the difference is the
//! plain node-wise one, so two identical cases give exactly zero. Otherwise the field of B is first
//! mapped onto the nodes of A with [`super::mapper`] (default: consistent shape-function
//! interpolation, which is the natural choice for intensive fields such as temperature or
//! displacement; use a conservative method for densities that must keep their integral).
//!
//! Norms are volume-weighted with the lumped nodal volumes `w_a` of mesh A, $V = \sum w_a$:
//! $\|d\|_1 = \sum w_a |d_a| / V$ (mean absolute difference), $\|d\|_2 = \sqrt{\sum w_a d_a^2 / V}$,
//! $\|d\|_\infty = \max |d_a|$, and the relative norm $\|d\|_2 / \|f_A\|_2$.

use super::mapper::{MapMethod, map_nodal};
use super::{TetMesh, V3, norm, sub};

/// True when the two meshes have identical connectivity and node coordinates (to 1e-12 of the size).
pub fn same_mesh(a: &TetMesh, b: &TetMesh) -> bool {
    if a.nodes.len() != b.nodes.len() || a.tets != b.tets {
        return false;
    }
    let (lo, hi) = a.bbox();
    let tol = 1e-12 * norm(sub(hi, lo)).max(1e-300);
    a.nodes.iter().zip(&b.nodes).all(|(p, q)| (0..3).all(|k| (p[k] - q[k]).abs() <= tol))
}

#[derive(Clone, Debug)]
pub struct DiffReport {
    pub field: String,
    pub same_mesh: bool,
    /// "direct" for identical meshes, else the mapping method
    pub method: String,
    /// `f_A - f_B` at the nodes of mesh A
    pub diff: Vec<f64>,
    pub l1: f64,
    pub l2: f64,
    pub linf: f64,
    /// `l2 / ||f_A||_2` (`l2` if `f_A` is zero)
    pub rel_l2: f64,
    /// location and signed value of the largest absolute difference
    pub max_at: V3,
    pub max_value: f64,
    /// target nodes of A outside mesh B (mapped differences)
    pub n_outside: usize,
}

/// Difference of the nodal fields `fa` (on `a`) and `fb` (on `b`).
pub fn diff_field(
    name: &str,
    a: &TetMesh,
    fa: &[f64],
    b: &TetMesh,
    fb: &[f64],
    method: Option<MapMethod>,
) -> Result<DiffReport, String> {
    if fa.len() != a.n_nodes() || fb.len() != b.n_nodes() {
        return Err("field sizes do not match their meshes".into());
    }
    let same = same_mesh(a, b);
    let (fb_on_a, n_outside, mname): (Vec<f64>, usize, String) = if same {
        (fb.to_vec(), 0, "direct".to_string())
    } else {
        let m = method.unwrap_or(MapMethod::Consistent);
        let r = map_nodal(b, fb, a, m, None)?;
        (r.values, r.n_outside, m.name().to_string())
    };
    let diff: Vec<f64> = fa.iter().zip(&fb_on_a).map(|(x, y)| x - y).collect();
    let w = a.lumped_mass();
    let vtot: f64 = w.iter().sum::<f64>().max(1e-300);
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut sref = 0.0;
    let mut linf = 0.0f64;
    let mut imax = 0usize;
    for i in 0..diff.len() {
        let d = diff[i];
        s1 += w[i] * d.abs();
        s2 += w[i] * d * d;
        sref += w[i] * fa[i] * fa[i];
        if d.abs() > linf {
            linf = d.abs();
            imax = i;
        }
    }
    let l2 = (s2 / vtot).sqrt();
    let ref_l2 = (sref / vtot).sqrt();
    Ok(DiffReport {
        field: name.to_string(),
        same_mesh: same,
        method: mname,
        l1: s1 / vtot,
        l2,
        linf,
        rel_l2: if ref_l2 > 0.0 { l2 / ref_l2 } else { l2 },
        max_at: a.nodes.get(imax).copied().unwrap_or([0.0; 3]),
        max_value: diff.get(imax).copied().unwrap_or(0.0),
        diff,
        n_outside,
    })
}
