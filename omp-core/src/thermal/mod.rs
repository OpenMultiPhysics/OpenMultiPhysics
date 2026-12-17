//! Thermal network, radiation, phase-change materials, psychrometrics, and DELPHI thermal models.

pub mod delphi_dc;
pub mod docs;
pub mod net;
pub mod params;
pub mod pcm;
pub mod psychro;
pub mod radiation;

pub use docs::{channel_notes, specific_help};

use crate::comp_def::CompDef;
use crate::issue::Issue;
use crate::model::Project;

/// All component library definitions contributed by the thermal domain (`thermal_net`, `delphi_dc`,
/// and `radiation` S2S enclosures).
pub fn all_defs() -> Vec<CompDef> {
    let mut v = net::defs();
    v.extend(delphi_dc::delphi_defs());
    v.extend(radiation::s2s_defs());
    v
}

/// Alias of [`all_defs`] matching the standard domain-registry hook name.
pub fn defs() -> Vec<CompDef> {
    all_defs()
}

/// Unified model validation hook for the thermal domain (lumped thermal network, DELPHI compact
/// models, and S2S radiation enclosures).
pub fn validate(p: &Project, out: &mut Vec<Issue>) {
    net::validate(p, out);
    delphi_dc::validate_delphi(p, out);
    radiation::validate_s2s(p, out);
}

/// Fourier conduction heat-flux field $\mathbf{q} = -k \nabla T$ [W/m²] evaluated over an FE
/// thermal solid mesh (Tet4, Hex8, Wedge6, Pyr5).
#[derive(Clone, Debug, Default)]
pub struct FeHeatFluxField {
    /// Element centroid heat-flux vectors $\mathbf{q}_e = -k \nabla T_e$ [W/m²].
    pub elem_q: Vec<[f64; 3]>,
    /// Element centroid heat-flux magnitudes $|\mathbf{q}_e|$ [W/m²].
    pub elem_q_mag: Vec<f64>,
    /// Nodal area/count-averaged heat-flux magnitudes $|\mathbf{q}_n|$ [W/m²] (length = `n_nodes`).
    pub node_q_mag: Vec<f64>,
    /// Peak element heat-flux magnitude $\max_e |\mathbf{q}_e|$ [W/m²].
    pub max_q_mag: f64,
    /// Mean element heat-flux magnitude [W/m²].
    pub mean_q_mag: f64,
}

#[inline]
fn inv3x3(m: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if det.abs() < 1e-30 {
        return None;
    }
    let inv = 1.0 / det;
    let c10 = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]);
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]);
    let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c21 = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]);
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    Some([
        [c00 * inv, c10 * inv, c20 * inv],
        [c01 * inv, c11 * inv, c21 * inv],
        [c02 * inv, c12 * inv, c22 * inv],
    ])
}

/// Evaluates centroid Fourier heat flux $\mathbf{q} = -k \nabla T$ [W/m²] for every solid element
/// (`Tet4`: 4 nodes, `Hex8`: 8 nodes, `Wedge6`: 6 nodes, `Pyr5`: 5 nodes) from nodal coordinates
/// `xyz` [m], nodal temperatures `temps` [K], and isotropic thermal conductivity `k` [W/(m·K)].
///
/// For `Tet4` the linear shape-function gradient is exact throughout the element; for `Hex8`,
/// `Wedge6`, and `Pyr5` the isoparametric Jacobian is evaluated at the element centroid (using
/// exact trilinear / prism / pyramid shape derivatives).
pub fn compute_fe_heat_flux(
    xyz: &[[f64; 3]],
    elems: &[Vec<usize>],
    temps: &[f64],
    k: f64,
) -> FeHeatFluxField {
    let n_nodes = xyz.len();
    let n_elem = elems.len();
    let mut elem_q = vec![[0.0_f64; 3]; n_elem];
    let mut elem_q_mag = vec![0.0_f64; n_elem];
    let mut node_sum = vec![0.0_f64; n_nodes];
    let mut node_cnt = vec![0_u32; n_nodes];
    if !(k > 0.0 && k.is_finite()) || n_elem == 0 || temps.len() < n_nodes {
        return FeHeatFluxField {
            elem_q,
            elem_q_mag,
            node_q_mag: vec![0.0; n_nodes],
            max_q_mag: 0.0,
            mean_q_mag: 0.0,
        };
    }

    let mut max_q = 0.0_f64;
    let mut sum_q = 0.0_f64;
    let mut valid_e = 0usize;

    for (ei, conn) in elems.iter().enumerate() {
        let grad_t: Option<[f64; 3]> = match conn.len() {
            4 | 10 => {
                // Tet4 (or Tet10 corner vertices 0..4): exact linear Jacobian J_{ij} = x_{j+1,i} - x_{0,i}
                let (i0, i1, i2, i3) = (conn[0], conn[1], conn[2], conn[3]);
                if i0 >= n_nodes || i1 >= n_nodes || i2 >= n_nodes || i3 >= n_nodes {
                    None
                } else {
                    let p0 = xyz[i0];
                    let j_mat = [
                        [xyz[i1][0] - p0[0], xyz[i1][1] - p0[1], xyz[i1][2] - p0[2]],
                        [xyz[i2][0] - p0[0], xyz[i2][1] - p0[1], xyz[i2][2] - p0[2]],
                        [xyz[i3][0] - p0[0], xyz[i3][1] - p0[1], xyz[i3][2] - p0[2]],
                    ];
                    let dt = [temps[i1] - temps[i0], temps[i2] - temps[i0], temps[i3] - temps[i0]];
                    inv3x3(j_mat).map(|ji| {
                        [
                            ji[0][0] * dt[0] + ji[0][1] * dt[1] + ji[0][2] * dt[2],
                            ji[1][0] * dt[0] + ji[1][1] * dt[1] + ji[1][2] * dt[2],
                            ji[2][0] * dt[0] + ji[2][1] * dt[1] + ji[2][2] * dt[2],
                        ]
                    })
                }
            }
            8 | 20 => {
                // Hex8 (or Hex20 corner vertices 0..8) at centroid (xi = eta = zeta = 0):
                // dN_a/d(xi,eta,zeta) = (s_xi, s_eta, s_zeta) / 8
                const S: [[f64; 3]; 8] = [
                    [-1.0, -1.0, -1.0],
                    [1.0, -1.0, -1.0],
                    [1.0, 1.0, -1.0],
                    [-1.0, 1.0, -1.0],
                    [-1.0, -1.0, 1.0],
                    [1.0, -1.0, 1.0],
                    [1.0, 1.0, 1.0],
                    [-1.0, 1.0, 1.0],
                ];
                if conn[..8].iter().any(|&v| v >= n_nodes) {
                    None
                } else {
                    let mut j_mat = [[0.0_f64; 3]; 3];
                    let mut dt_ref = [0.0_f64; 3];
                    for a in 0..8 {
                        let p = xyz[conn[a]];
                        let ta = temps[conn[a]];
                        for r in 0..3 {
                            let dnr = 0.125 * S[a][r];
                            dt_ref[r] += dnr * ta;
                            for c in 0..3 {
                                j_mat[r][c] += dnr * p[c];
                            }
                        }
                    }
                    inv3x3(j_mat).map(|ji| {
                        [
                            ji[0][0] * dt_ref[0] + ji[0][1] * dt_ref[1] + ji[0][2] * dt_ref[2],
                            ji[1][0] * dt_ref[0] + ji[1][1] * dt_ref[1] + ji[1][2] * dt_ref[2],
                            ji[2][0] * dt_ref[0] + ji[2][1] * dt_ref[1] + ji[2][2] * dt_ref[2],
                        ]
                    })
                }
            }
            6 => {
                // Wedge6 at centroid (xi = 1/3, eta = 1/3, zeta = 0):
                // dN/dxi = [-1/2, 1/2, 0, -1/2, 1/2, 0], dN/deta = [-1/2, 0, 1/2, -1/2, 0, 1/2],
                // dN/dzeta = [-1/6, -1/6, -1/6, 1/6, 1/6, 1/6]
                const DN: [[f64; 3]; 6] = [
                    [-0.5, -0.5, -1.0 / 6.0],
                    [0.5, 0.0, -1.0 / 6.0],
                    [0.0, 0.5, -1.0 / 6.0],
                    [-0.5, -0.5, 1.0 / 6.0],
                    [0.5, 0.0, 1.0 / 6.0],
                    [0.0, 0.5, 1.0 / 6.0],
                ];
                if conn.iter().any(|&v| v >= n_nodes) {
                    None
                } else {
                    let mut j_mat = [[0.0_f64; 3]; 3];
                    let mut dt_ref = [0.0_f64; 3];
                    for a in 0..6 {
                        let p = xyz[conn[a]];
                        let ta = temps[conn[a]];
                        for r in 0..3 {
                            dt_ref[r] += DN[a][r] * ta;
                            for c in 0..3 {
                                j_mat[r][c] += DN[a][r] * p[c];
                            }
                        }
                    }
                    inv3x3(j_mat).map(|ji| {
                        [
                            ji[0][0] * dt_ref[0] + ji[0][1] * dt_ref[1] + ji[0][2] * dt_ref[2],
                            ji[1][0] * dt_ref[0] + ji[1][1] * dt_ref[1] + ji[1][2] * dt_ref[2],
                            ji[2][0] * dt_ref[0] + ji[2][1] * dt_ref[1] + ji[2][2] * dt_ref[2],
                        ]
                    })
                }
            }
            _ => None,
        };

        if let Some(gt) = grad_t {
            let q = [-k * gt[0], -k * gt[1], -k * gt[2]];
            let qm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt();
            if qm.is_finite() {
                elem_q[ei] = q;
                elem_q_mag[ei] = qm;
                max_q = max_q.max(qm);
                sum_q += qm;
                valid_e += 1;
                for &ni in conn {
                    if ni < n_nodes {
                        node_sum[ni] += qm;
                        node_cnt[ni] += 1;
                    }
                }
            }
        }
    }

    let node_q_mag: Vec<f64> =
        node_sum.into_iter().zip(node_cnt).map(|(s, c)| if c > 0 { s / (c as f64) } else { 0.0 }).collect();
    let mean_q_mag = if valid_e > 0 { sum_q / (valid_e as f64) } else { 0.0 };
    FeHeatFluxField { elem_q, elem_q_mag, node_q_mag, max_q_mag: max_q, mean_q_mag }
}

/// Convenience wrapper evaluating [`compute_fe_heat_flux`] directly from a Chrono multiphysics
/// `mp_nodes` flat buffer `[x0, y0, z0, T0, x1, y1, z1, T1, ...]`.
pub fn compute_fe_heat_flux_from_mp_nodes(
    mp_nodes: &[f64],
    elems: &[Vec<usize>],
    k: f64,
) -> FeHeatFluxField {
    let n = mp_nodes.len() / 4;
    let mut xyz = Vec::with_capacity(n);
    let mut temps = Vec::with_capacity(n);
    for chunk in mp_nodes.chunks_exact(4) {
        xyz.push([chunk[0], chunk[1], chunk[2]]);
        temps.push(chunk[3]);
    }
    compute_fe_heat_flux(&xyz, elems, &temps, k)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fe_heat_flux_exact_on_linear_temperature_gradient() {
        // Unit cube split into 1 Hex8 and a Tet4 with T(x,y,z) = 300 + 100*x - 50*y + 25*z, k = 40 W/(m*K)
        // Exact q = -k * [100, -50, 25] = [-4000, 2000, -1000] W/m^2
        let k = 40.0;
        let xyz = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ];
        let temps: Vec<f64> = xyz.iter().map(|p| 300.0 + 100.0 * p[0] - 50.0 * p[1] + 25.0 * p[2]).collect();
        let hex = compute_fe_heat_flux(&xyz, &[vec![0, 1, 2, 3, 4, 5, 6, 7]], &temps, k);
        let q_expected = (4000.0_f64.powi(2) + 2000.0_f64.powi(2) + 1000.0_f64.powi(2)).sqrt();
        assert!((hex.elem_q[0][0] + 4000.0).abs() < 1e-9);
        assert!((hex.elem_q[0][1] - 2000.0).abs() < 1e-9);
        assert!((hex.elem_q[0][2] + 1000.0).abs() < 1e-9);
        assert!((hex.max_q_mag - q_expected).abs() < 1e-9);

        let tet = compute_fe_heat_flux(&xyz, &[vec![0, 1, 3, 4]], &temps, k);
        assert!((tet.elem_q[0][0] + 4000.0).abs() < 1e-9);
        assert!((tet.elem_q[0][1] - 2000.0).abs() < 1e-9);
        assert!((tet.elem_q[0][2] + 1000.0).abs() < 1e-9);
        assert!((tet.mean_q_mag - q_expected).abs() < 1e-9);
    }
}
