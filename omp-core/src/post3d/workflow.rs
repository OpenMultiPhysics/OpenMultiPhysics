//! Thermal-field-to-structural-mesh workflow: temperatures solved on a thermal FE mesh are mapped
//! to the (different) structural FE mesh and turned into equivalent nodal thermal loads.
//!
//! With the thermal strain $\varepsilon_0 = \alpha\,(T - T_{ref})\,[1,1,1,0,0,0]$ the initial stress of
//! an isotropic material is $\sigma_0 = D\varepsilon_0 = \frac{E\alpha\Delta T}{1-2\nu}[1,1,1,0,0,0]$ and
//! the equivalent nodal force of a P1 tetrahedron is
//! $$f_a = \int_{V_e} B_a^T \sigma_0\, dV = V_e\,\frac{E\,\alpha\,\Delta T_e}{1-2\nu}\,\nabla\phi_a \quad[\mathrm{N}],$$
//! with $\Delta T_e$ the mean temperature rise of the element. The loads of every element sum to
//! zero (rigid-body equilibrium) and vanish at interior nodes of a uniformly heated body.
//!
//! [`thermal_to_structural_demo`] runs the whole chain on a 1D conduction problem with volumetric
//! heat generation whose analytic solution is known:
//! $T(x) = T_0 + (T_1 - T_0)\,x/L + \frac{q}{2k}\,x\,(L - x)$.

use super::mapper::{MapMethod, map_nodal};
use super::{TetMesh, V3, scale};
use crate::fe::geom::norm;

/// Equivalent nodal thermal loads [N] of the nodal temperature field `temp` [K] on `mesh` for an
/// isotropic material (`alpha` [1/K], `young` [Pa], `nu`) relative to `t_ref` [K].
pub fn thermal_load_vector(mesh: &TetMesh, temp: &[f64], t_ref: f64, alpha: f64, young: f64, nu: f64) -> Vec<V3> {
    let mut f = vec![[0.0; 3]; mesh.n_nodes()];
    let vol = mesh.volumes();
    for e in 0..mesh.tets.len() {
        let bm = super::BaryMap::new(&mesh.tet_points(e));
        if bm.degenerate {
            continue;
        }
        let g = bm.grads();
        let t = mesh.tets[e];
        let dt = 0.25 * (temp[t[0] as usize] + temp[t[1] as usize] + temp[t[2] as usize] + temp[t[3] as usize]) - t_ref;
        let c = vol[e] * young * alpha * dt / (1.0 - 2.0 * nu);
        for a in 0..4 {
            let fa = scale(g[a], c);
            for k in 0..3 {
                f[t[a] as usize][k] += fa[k];
            }
        }
    }
    f
}

/// Results of [`thermal_to_structural_demo`].
#[derive(Clone, Debug)]
pub struct ThermalMapDemo {
    pub n_thermal_nodes: usize,
    pub n_struct_nodes: usize,
    /// mean temperature `int T dV / V` on the thermal mesh [K]
    pub mean_t_thermal: f64,
    /// the same after conservative L2 / lumped / consistent mapping to the structural mesh [K]
    pub mean_t_l2: f64,
    pub mean_t_lumped: f64,
    pub mean_t_consistent: f64,
    /// largest nodal deviation of the consistent-mapped temperature from the analytic field [K]
    pub max_err_consistent: f64,
    /// the same for a purely linear temperature field (exact: round-off)
    pub max_err_consistent_linear: f64,
    /// norm of the sum of the nodal thermal loads [N] and the largest nodal load magnitude [N]
    pub load_sum: f64,
    pub load_max: f64,
    /// free thermal elongation of the bar `alpha * mean(dT) * L` [m] (analytic, from the mapped mean)
    pub free_elongation: f64,
}

/// Maps the temperature of a coarse thermal mesh of a steel bar onto a finer, differently split
/// structural mesh and builds the thermal load vector.
pub fn thermal_to_structural_demo() -> Result<ThermalMapDemo, String> {
    let (l, w) = (0.2, 0.05);
    let (t0, t1, q, k) = (400.0, 300.0, 2.0e5, 50.0);
    let (alpha, young, nu, t_ref) = (12.0e-6, 210.0e9, 0.3, 293.15);
    let thermal = TetMesh::box_mesh([8, 2, 2], [0.0; 3], [l, w, w], 0.15, 11, false);
    let structural = TetMesh::box_mesh([13, 3, 3], [0.0; 3], [l, w, w], 0.15, 23, true);
    let analytic = |x: V3| t0 + (t1 - t0) * x[0] / l + q / (2.0 * k) * x[0] * (l - x[0]);
    let temp: Vec<f64> = thermal.nodes.iter().map(|p| analytic(*p)).collect();
    let lin: Vec<f64> = thermal.nodes.iter().map(|p| t0 + (t1 - t0) * p[0] / l).collect();

    let vol = thermal.volume();
    let mean_t_thermal = thermal.integrate_nodal(&temp) / vol;
    let l2 = map_nodal(&thermal, &temp, &structural, MapMethod::ConservativeL2, None)?;
    let lumped = map_nodal(&thermal, &temp, &structural, MapMethod::ConservativeLumped, None)?;
    let cons = map_nodal(&thermal, &temp, &structural, MapMethod::Consistent, None)?;
    let cons_lin = map_nodal(&thermal, &lin, &structural, MapMethod::Consistent, None)?;
    let vs = structural.volume();
    let max_err = structural.nodes.iter().zip(&cons.values).map(|(p, t)| (t - analytic(*p)).abs()).fold(0.0, f64::max);
    let max_err_lin = structural
        .nodes
        .iter()
        .zip(&cons_lin.values)
        .map(|(p, t)| (t - (t0 + (t1 - t0) * p[0] / l)).abs())
        .fold(0.0, f64::max);

    let loads = thermal_load_vector(&structural, &l2.values, t_ref, alpha, young, nu);
    let mut sum = [0.0; 3];
    let mut lmax = 0.0f64;
    for f in &loads {
        for c in 0..3 {
            sum[c] += f[c];
        }
        lmax = lmax.max(norm(*f));
    }
    let mean_l2 = structural.integrate_nodal(&l2.values) / vs;
    Ok(ThermalMapDemo {
        n_thermal_nodes: thermal.n_nodes(),
        n_struct_nodes: structural.n_nodes(),
        mean_t_thermal,
        mean_t_l2: mean_l2,
        mean_t_lumped: structural.integrate_nodal(&lumped.values) / vs,
        mean_t_consistent: structural.integrate_nodal(&cons.values) / vs,
        max_err_consistent: max_err,
        max_err_consistent_linear: max_err_lin,
        load_sum: norm(sum),
        load_max: lmax,
        free_elongation: alpha * (mean_l2 - t_ref) * l,
    })
}

/// Text report of the demo (for the CLI / MCP).
pub fn demo_report_text(d: &ThermalMapDemo) -> String {
    format!(
        "thermal -> structural mapping of a steel bar (0.2 x 0.05 x 0.05 m, T(x) = 400 K -> 300 K plus 0.2 MW/m3 heating)\n\
         thermal mesh {} nodes, structural mesh {} nodes (different resolution and tet split)\n\
         mean temperature: thermal {:.9} K | conservative L2 {:.9} K | lumped {:.9} K | consistent {:.6} K\n\
         consistent mapping: max error vs analytic {:.3e} K (linear field {:.3e} K)\n\
         thermal load vector: |sum| {:.3e} N (equilibrium), max nodal load {:.3e} N\n\
         free elongation alpha*mean(dT)*L = {:.6e} m\n",
        d.n_thermal_nodes,
        d.n_struct_nodes,
        d.mean_t_thermal,
        d.mean_t_l2,
        d.mean_t_lumped,
        d.mean_t_consistent,
        d.max_err_consistent,
        d.max_err_consistent_linear,
        d.load_sum,
        d.load_max,
        d.free_elongation
    )
}
