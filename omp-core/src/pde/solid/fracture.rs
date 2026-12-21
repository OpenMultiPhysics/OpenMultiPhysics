//! Linear elastic fracture mechanics in 2D: domain J-integral and interaction integral.
//!
//! * Domain form of the J-integral (Li, Shih & Needleman 1985, "A comparison of methods for
//!   calculating energy release rates", Eng. Fract. Mech. 21, 405–421; Shih, Moran & Nakamura 1986):
//!   J = ∫_A (σ_ij ∂u_i/∂x_1 − W δ_1j) ∂q/∂x_j dA, in crack-tip coordinates (x_1 along the crack
//!   extension direction), q = 1 at the tip, 0 on the outer contour of the domain, W = ½ σ_ij ε_ij.
//!   With q decreasing outwards this gives J ≥ 0 for an opening crack.
//! * Interaction integral (Yau, Wang & Corten 1980, J. Appl. Mech. 47, 335–341; Moran & Shih 1987):
//!   I = ∫_A (σ_ij u^aux_i,1 + σ^aux_ij u_i,1 − σ_ik ε^aux_ik δ_1j) q,_j dA,
//!   K_I = E′ I(K_I^aux = 1) / 2, K_II = E′ I(K_II^aux = 1) / 2, E′ = E (plane stress) or E/(1 − ν²).
//! * Auxiliary fields: Williams (1957) near-tip fields (Anderson 2005, "Fracture Mechanics", Table 2.1
//!   and 2.2), u = K/(2μ) √(r/2π) g(θ, κ).
//!
//! The domain is homogeneous and isotropic with no crack-face tractions, body forces or thermal
//! strains (path independence). `symmetric_half` handles mode-I half models (J and I doubled, K_II = 0).

use super::elem2d;
use super::mat::{PlaneKind, e_prime, kolosov};
use super::solid2d::Solid2d;

/// Crack tip position and unit crack-extension direction (from the crack faces towards the ligament).
#[derive(Clone, Copy, Debug)]
pub struct CrackTip {
    pub tip: [f64; 2],
    pub dir: [f64; 2],
}

/// Fracture parameters of one integration domain.
#[derive(Clone, Copy, Debug, Default)]
pub struct SifResult {
    /// J-integral (J/m² = N/m)
    pub j: f64,
    /// stress intensity factors from the interaction integral (Pa·√m)
    pub k1: f64,
    pub k2: f64,
    /// J recomputed from the SIFs, (K_I² + K_II²)/E′
    pub j_from_k: f64,
}

/// Williams near-tip field in crack-tip coordinates at (r, θ) for (K_I, K_II): displacement,
/// stress [σ11, σ22, σ12] and displacement gradient H[i][j] = ∂u_i/∂x_j.
pub fn williams(k1: f64, k2: f64, mu: f64, kappa: f64, r: f64, th: f64) -> ([f64; 2], [f64; 3], [[f64; 2]; 2]) {
    let (s2, c2) = (0.5 * th).sin_cos();
    let (s32, c32) = (1.5 * th).sin_cos();
    let (s, c) = th.sin_cos();
    let a1 = k1 / (2.0 * mu * (2.0 * std::f64::consts::PI).sqrt());
    let a2 = k2 / (2.0 * mu * (2.0 * std::f64::consts::PI).sqrt());
    // g and dg/dθ of the four displacement components
    let g1i = c2 * (kappa - c);
    let g2i = s2 * (kappa - c);
    let g1ii = s2 * (kappa + 2.0 + c);
    let g2ii = -c2 * (kappa - 2.0 + c);
    let d1i = -0.5 * s2 * (kappa - c) + c2 * s;
    let d2i = 0.5 * c2 * (kappa - c) + s2 * s;
    let d1ii = 0.5 * c2 * (kappa + 2.0 + c) - s2 * s;
    let d2ii = 0.5 * s2 * (kappa - 2.0 + c) + c2 * s;
    let sr = r.sqrt();
    let g = [a1 * g1i + a2 * g1ii, a1 * g2i + a2 * g2ii];
    let dg = [a1 * d1i + a2 * d1ii, a1 * d2i + a2 * d2ii];
    let u = [sr * g[0], sr * g[1]];
    let mut h = [[0.0f64; 2]; 2];
    for i in 0..2 {
        let dur = g[i] / (2.0 * sr);
        let dut = sr * dg[i];
        h[i][0] = c * dur - s / r * dut;
        h[i][1] = s * dur + c / r * dut;
    }
    let f = 1.0 / (2.0 * std::f64::consts::PI * r).sqrt();
    let sig = [
        f * (k1 * c2 * (1.0 - s2 * s32) - k2 * s2 * (2.0 + c2 * c32)),
        f * (k1 * c2 * (1.0 + s2 * s32) + k2 * s2 * c2 * c32),
        f * (k1 * s2 * c2 * c32 + k2 * c2 * (1.0 - s2 * s32)),
    ];
    (u, sig, h)
}

/// J-integral and K_I / K_II over the annular domain r_in ≤ r ≤ r_out around the tip (q linear in r
/// between them, interpolated with the element shape functions).
pub fn domain_integrals(
    solid: &Solid2d,
    u: &[f64],
    tip: &CrackTip,
    r_in: f64,
    r_out: f64,
    e: f64,
    nu: f64,
    plane: PlaneKind,
    symmetric_half: bool,
) -> SifResult {
    domain_integrals_thermal(solid, u, tip, r_in, r_out, e, nu, plane, symmetric_half, None)
}

/// Thermo-elastic domain J-integral and interaction integral over `r_in <= r <= r_out`
/// (Shih, Moran & Nakamura 1986, *Int. J. Fract.* 30:79–102; Walters, Paulino & Dodds 2005).
///
/// When `thermal = Some((nodal_delta_t, alpha))` with nodal temperature change $\Delta T$ [K] and
/// isotropic thermal expansion coefficient $\alpha$ [1/K]:
/// * Elastic stress is $\boldsymbol{\sigma} = \mathbf{D}(\boldsymbol{\varepsilon} - \boldsymbol{\varepsilon}_{\text{th}}^{\text{eff}})$
///   with $\boldsymbol{\varepsilon}_{\text{th}}^{\text{eff}} = \alpha\Delta T[1,1,0]^T$ (plane stress) or
///   $(1+\nu)\alpha\Delta T[1,1,0]^T$ (plane strain).
/// * Mechanical strain energy density $W = \frac{1}{2}\sigma_{ij}(\varepsilon_{ij} - \alpha\Delta T\delta_{ij})$
///   includes $\sigma_{33} = \nu(\sigma_{11}+\sigma_{22}) - E\alpha\Delta T$ in plane strain so that
///   $J$ remains strictly path-independent under arbitrary spatial temperature fields.
/// * The domain integral gains $+\sigma_{kk}\,\alpha\,\frac{\partial(\Delta T)}{\partial x_1}\,q$
///   (with $\sigma_{kk} = \sigma_{11}+\sigma_{22}$ in plane stress and $\sigma_{11}+\sigma_{22}+\sigma_{33}$
///   in plane strain).
/// * The interaction integral gains $+\sigma^{\text{aux}}_{kk}\,\alpha\,\frac{\partial(\Delta T)}{\partial x_1}\,q$
///   where $\sigma^{\text{aux}}_{kk} = \sigma^{\text{aux}}_{11}+\sigma^{\text{aux}}_{22}$ (plane stress)
///   or $(1+\nu)(\sigma^{\text{aux}}_{11}+\sigma^{\text{aux}}_{22})$ (plane strain, since $\Delta T^{\text{aux}} = 0$).
#[allow(clippy::too_many_arguments)]
pub fn domain_integrals_thermal(
    solid: &Solid2d,
    u: &[f64],
    tip: &CrackTip,
    r_in: f64,
    r_out: f64,
    e: f64,
    nu: f64,
    plane: PlaneKind,
    symmetric_half: bool,
    thermal: Option<(&[f64], f64)>,
) -> SifResult {
    let mesh = &solid.mesh;
    let nn = mesh.kind.n_nodes();
    let dl = tip.dir[0].hypot(tip.dir[1]).max(1e-300);
    let e1 = [tip.dir[0] / dl, tip.dir[1] / dl];
    let e2 = [-e1[1], e1[0]];
    let to_local = |v: [f64; 2]| [e1[0] * v[0] + e1[1] * v[1], e2[0] * v[0] + e2[1] * v[1]];
    let qf = |p: [f64; 2]| {
        let r = (p[0] - tip.tip[0]).hypot(p[1] - tip.tip[1]);
        if r <= r_in {
            1.0
        } else if r >= r_out {
            0.0
        } else {
            (r_out - r) / (r_out - r_in)
        }
    };
    let mu = e / (2.0 * (1.0 + nu));
    let kappa = kolosov(nu, plane);
    let is_plane_strain = plane == PlaneKind::Strain;
    let alpha_eff_fac = if is_plane_strain { 1.0 + nu } else { 1.0 };
    let (mut jsum, mut i1, mut i2) = (0.0f64, 0.0f64, 0.0f64);
    for el in 0..mesh.elems.len() {
        let q: Vec<f64> = mesh.elems[el].iter().map(|&n| qf(mesh.nodes[n])).collect();
        let (qmin, qmax) = q.iter().fold((f64::MAX, f64::MIN), |a, &v| (a.0.min(v), a.1.max(v)));
        // Include elements inside the inner plateau (q == 1) when thermal body-gradient terms are active.
        if thermal.is_none() && qmax - qmin < 1e-14 {
            continue;
        }
        if qmax <= 0.0 {
            continue;
        }
        let ue = solid.elem_u(el, u);
        let d = &solid.d[mesh.mat[el]];
        for g in solid.elem_gauss(el) {
            let hg = elem2d::grad_u(&g, nn, &ue);
            let mut ep_tot = elem2d::strain(&g, nn, &ue);
            let (dt_q, ddt_dx1, q_val, alpha) = if let Some((nodal_dt, alpha)) = thermal {
                let mut dt_val = 0.0;
                let mut ddt = [0.0f64; 2];
                let mut qv = 0.0;
                for a in 0..nn {
                    let t_a = nodal_dt[mesh.elems[el][a]];
                    dt_val += g.n[a] * t_a;
                    ddt[0] += g.dndx[a][0] * t_a;
                    ddt[1] += g.dndx[a][1] * t_a;
                    qv += g.n[a] * q[a];
                }
                let eps_th_eff = alpha_eff_fac * alpha * dt_val;
                ep_tot[0] -= eps_th_eff;
                ep_tot[1] -= eps_th_eff;
                let ddt_l = to_local(ddt);
                (dt_val, ddt_l[0], qv, alpha)
            } else {
                (0.0, 0.0, 0.0, 0.0)
            };
            let sg = elem2d::stress(d, &ep_tot);
            let mut dq = [0.0f64; 2];
            for a in 0..nn {
                dq[0] += q[a] * g.dndx[a][0];
                dq[1] += q[a] * g.dndx[a][1];
            }
            // rotate to crack coordinates: H' = R H Rᵀ, σ' = R σ Rᵀ, ∇q' = R ∇q
            let r = [e1, e2];
            let mut h = [[0.0f64; 2]; 2];
            let st = [[sg[0], sg[2]], [sg[2], sg[1]]];
            let mut sl = [[0.0f64; 2]; 2];
            for i in 0..2 {
                for j in 0..2 {
                    for k in 0..2 {
                        for l in 0..2 {
                            h[i][j] += r[i][k] * hg[k][l] * r[j][l];
                            sl[i][j] += r[i][k] * st[k][l] * r[j][l];
                        }
                    }
                }
            }
            let dql = to_local(dq);
            let (w_dens, th_j_term) = if thermal.is_some() {
                let eps_th = alpha * dt_q;
                let tr_s_2d = sl[0][0] + sl[1][1];
                let s33 = if is_plane_strain { nu * tr_s_2d - e * eps_th } else { 0.0 };
                let w = 0.5
                    * (sl[0][0] * (h[0][0] - eps_th)
                        + sl[1][1] * (h[1][1] - eps_th)
                        + s33 * (-eps_th)
                        + sl[0][1] * (h[0][1] + h[1][0]));
                let sig_kk = tr_s_2d + s33;
                (w, sig_kk * alpha * ddt_dx1 * q_val)
            } else {
                let w = 0.5 * (sl[0][0] * h[0][0] + sl[1][1] * h[1][1] + sl[0][1] * (h[0][1] + h[1][0]));
                (w, 0.0)
            };
            let f1 = sl[0][0] * h[0][0] + sl[1][0] * h[1][0] - w_dens;
            let f2 = sl[0][1] * h[0][0] + sl[1][1] * h[1][0];
            jsum += (f1 * dql[0] + f2 * dql[1] + th_j_term) * g.w * solid.thickness;
            // interaction integrals
            let xl = to_local([g.x[0] - tip.tip[0], g.x[1] - tip.tip[1]]);
            let rr = xl[0].hypot(xl[1]);
            if rr <= 0.0 {
                continue;
            }
            let th = xl[1].atan2(xl[0]);
            for (mode, acc) in [(0usize, &mut i1), (1usize, &mut i2)] {
                let (ka, kb) = if mode == 0 { (1.0, 0.0) } else { (0.0, 1.0) };
                let (_, sa, ha) = williams(ka, kb, mu, kappa, rr, th);
                let sat = [[sa[0], sa[2]], [sa[2], sa[1]]];
                let ea = [[ha[0][0], 0.5 * (ha[0][1] + ha[1][0])], [0.5 * (ha[0][1] + ha[1][0]), ha[1][1]]];
                let mut se = 0.0f64;
                for i in 0..2 {
                    for k in 0..2 {
                        se += sl[i][k] * ea[i][k];
                    }
                }
                let mut term = [0.0f64; 2];
                for j in 0..2 {
                    let mut v = 0.0f64;
                    for i in 0..2 {
                        v += sl[i][j] * ha[i][0] + sat[i][j] * h[i][0];
                    }
                    if j == 0 {
                        v -= se;
                    }
                    term[j] = v;
                }
                let th_i_term = if thermal.is_some() {
                    let sig_aux_kk = alpha_eff_fac * (sa[0] + sa[1]);
                    sig_aux_kk * alpha * ddt_dx1 * q_val
                } else {
                    0.0
                };
                *acc += (term[0] * dql[0] + term[1] * dql[1] + th_i_term) * g.w * solid.thickness;
            }
        }
    }
    let t = solid.thickness.max(1e-300);
    let (mut j, mut ia, mut ib) = (jsum / t, i1 / t, i2 / t);
    if symmetric_half {
        j *= 2.0;
        ia *= 2.0;
        ib = 0.0;
    }
    let ep = e_prime(e, nu, plane);
    let k1 = 0.5 * ep * ia;
    let k2 = 0.5 * ep * ib;
    SifResult { j, k1, k2, j_from_k: (k1 * k1 + k2 * k2) / ep }
}

/// K_I from J for pure mode I: K = √(E′ J).
pub fn k_from_j(j: f64, e: f64, nu: f64, plane: PlaneKind) -> f64 {
    (e_prime(e, nu, plane) * j.max(0.0)).sqrt()
}

/// Geometry factor F(a/b) of a centre crack of length 2a in a plate of width 2b under remote tension,
/// K_I = σ √(πa) F (Tada, Paris & Irwin 2000, "The Stress Analysis of Cracks Handbook", p. 2.2,
/// Feddersen's secant formula with Tada's correction, accurate to 0.1 % for any a/b).
pub fn tada_center_crack(a_over_b: f64) -> f64 {
    let l = a_over_b;
    (1.0 - 0.025 * l * l + 0.06 * l.powi(4)) * (1.0 / (0.5 * std::f64::consts::PI * l).cos()).sqrt()
}

/// Geometry factor of a single edge crack of depth a in a plate of width b under remote tension,
/// K_I = σ √(πa) F (Tada et al. 2000, p. 2.10, 0.5 % for a/b ≤ 0.6).
pub fn tada_edge_crack(a_over_b: f64) -> f64 {
    let l = a_over_b;
    1.122 - 0.231 * l + 10.55 * l * l - 21.71 * l.powi(3) + 30.382 * l.powi(4)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn williams_gradient_matches_finite_difference() {
        let (mu, kappa) = (80e9, 1.8);
        let (r, th) = (0.01f64, 2.0f64);
        let (_, _, h) = williams(1.0e6, 0.5e6, mu, kappa, r, th);
        let x = [r * th.cos(), r * th.sin()];
        let eps = 1e-7;
        for j in 0..2 {
            let mut xp = x;
            let mut xm = x;
            xp[j] += eps;
            xm[j] -= eps;
            let up = williams(1.0e6, 0.5e6, mu, kappa, xp[0].hypot(xp[1]), xp[1].atan2(xp[0])).0;
            let um = williams(1.0e6, 0.5e6, mu, kappa, xm[0].hypot(xm[1]), xm[1].atan2(xm[0])).0;
            for i in 0..2 {
                let fd = (up[i] - um[i]) / (2.0 * eps);
                assert!((fd - h[i][j]).abs() < 1e-6 * h[0][0].abs().max(h[1][1].abs()));
            }
        }
    }
}
