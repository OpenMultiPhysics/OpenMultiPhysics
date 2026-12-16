//! Mean-field micromechanics and fibre-orientation averaging.
//!
//! * Eshelby tensor of a spheroidal inclusion (axis x1, aspect ratio α = length / diameter) in an
//!   isotropic matrix (Tandon & Weng 1984, Polym. Compos. 5, 327–333; Mura 1987, §11).
//! * Mori–Tanaka (Mori & Tanaka 1973; Benveniste 1987, Mech. Mater. 6, 147–157):
//!   C = Cm + c_f (Cf − Cm) A [(1 − c_f) I + c_f A]⁻¹, A = [I + S Cm⁻¹ (Cf − Cm)]⁻¹ (dilute strain
//!   concentration). For spheres it equals the Hashin–Shtrikman bound on the side of the matrix.
//! * Halpin–Tsai (Halpin & Kardos 1976), rules of mixtures, Hashin–Shtrikman bounds.
//! * Exact layered (laminate) averaging (Backus 1962; Postma 1955): in-plane strains and out-of-plane
//!   stresses are continuous across the layers.
//! * Orientation averaging of a transversely isotropic unit cell (Advani & Tucker 1987, J. Rheol. 31,
//!   751–784, Eq. 47), closures (linear, quadratic, hybrid: Advani & Tucker 1990) and the Folgar–Tucker
//!   orientation equation (Folgar & Tucker 1984).
//! * Mori–Tanaka effective conductivity with spheroid depolarization factors (Hatta & Taya 1986).
//!
//! Tensors in 6 × 6 form use Voigt order [11, 22, 33, 23, 13, 12]. Stiffness matrices are Voigt (as in
//! [`super::mat`]); internal products use Mandel scaling (√2 on shear) so that 4th-order contractions
//! are matrix products.

use super::mat::{C6, inv6, mul6};

const VOIGT: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)];
const SQ2: f64 = std::f64::consts::SQRT_2;

fn w(i: usize) -> f64 {
    if i < 3 { 1.0 } else { SQ2 }
}

/// Voigt stiffness → Mandel.
pub fn to_mandel(c: &C6) -> C6 {
    let mut m = [[0.0f64; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            m[i][j] = c[i][j] * w(i) * w(j);
        }
    }
    m
}

/// Mandel → Voigt stiffness.
pub fn from_mandel(m: &C6) -> C6 {
    let mut c = [[0.0f64; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            c[i][j] = m[i][j] / (w(i) * w(j));
        }
    }
    c
}

fn ident6() -> C6 {
    let mut i6 = [[0.0f64; 6]; 6];
    for (i, r) in i6.iter_mut().enumerate() {
        r[i] = 1.0;
    }
    i6
}

/// Eshelby tensor (Mandel form) of a spheroid with axis x1 and aspect ratio `alpha` in an isotropic
/// matrix of Poisson ratio `nu`. α = 1 sphere, α → ∞ continuous fibre, α < 1 oblate (platelet).
pub fn eshelby_spheroid(nu: f64, alpha: f64) -> C6 {
    let mut s = [[0.0f64; 4]; 4]; // tensor components S_iijj in (i, j) with shear S_ijij stored separately
    let (s1111, s1122, s2211, s2222, s2233, s2323, s1212);
    if (alpha - 1.0).abs() < 1e-6 {
        let d = 15.0 * (1.0 - nu);
        s1111 = (7.0 - 5.0 * nu) / d;
        s1122 = (5.0 * nu - 1.0) / d;
        s2211 = s1122;
        s2222 = s1111;
        s2233 = s1122;
        s2323 = (4.0 - 5.0 * nu) / d;
        s1212 = s2323;
    } else {
        let a2 = alpha * alpha;
        let g = if alpha > 1.0 {
            alpha / (a2 - 1.0).powf(1.5) * (alpha * (a2 - 1.0).sqrt() - alpha.acosh())
        } else {
            alpha / (1.0 - a2).powf(1.5) * (alpha.acos() - alpha * (1.0 - a2).sqrt())
        };
        let q = a2 - 1.0;
        let c = 1.0 / (1.0 - nu);
        s1111 = 0.5 * c * (1.0 - 2.0 * nu + (3.0 * a2 - 1.0) / q - (1.0 - 2.0 * nu + 3.0 * a2 / q) * g);
        s2222 = 3.0 / 8.0 * c * a2 / q + 0.25 * c * (1.0 - 2.0 * nu - 9.0 / (4.0 * q)) * g;
        s2233 = 0.25 * c * (a2 / (2.0 * q) - (1.0 - 2.0 * nu + 3.0 / (4.0 * q)) * g);
        s2211 = -0.5 * c * a2 / q + 0.25 * c * (3.0 * a2 / q - (1.0 - 2.0 * nu)) * g;
        s1122 = -0.5 * c * (1.0 - 2.0 * nu + 1.0 / q) + 0.5 * c * (1.0 - 2.0 * nu + 3.0 / (2.0 * q)) * g;
        s2323 = 0.25 * c * (a2 / (2.0 * q) + (1.0 - 2.0 * nu - 3.0 / (4.0 * q)) * g);
        s1212 = 0.25 * c * (1.0 - 2.0 * nu - (a2 + 1.0) / q - 0.5 * (1.0 - 2.0 * nu - 3.0 * (a2 + 1.0) / q) * g);
    }
    s[0][0] = s1111;
    s[0][1] = s1122;
    s[0][2] = s1122;
    s[1][0] = s2211;
    s[2][0] = s2211;
    s[1][1] = s2222;
    s[2][2] = s2222;
    s[1][2] = s2233;
    s[2][1] = s2233;
    let mut m = [[0.0f64; 6]; 6];
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] = s[i][j];
        }
    }
    // Mandel shear: S_M[I][I] = 2 S_ijij
    m[3][3] = 2.0 * s2323;
    m[4][4] = 2.0 * s1212;
    m[5][5] = 2.0 * s1212;
    m
}

/// Mori–Tanaka effective stiffness (Voigt) of aligned spheroids (axis x1) of stiffness `cf` and volume
/// fraction `vf` in a matrix `cm`, with the Eshelby tensor `s_mandel` of the matrix.
pub fn mori_tanaka(cm: &C6, cf: &C6, vf: f64, s_mandel: &C6) -> Result<C6, String> {
    let (m, f) = (to_mandel(cm), to_mandel(cf));
    let mut dc = [[0.0f64; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            dc[i][j] = f[i][j] - m[i][j];
        }
    }
    let t = mul6(&mul6(s_mandel, &inv6(&m)?), &dc);
    let mut ia = ident6();
    for i in 0..6 {
        for j in 0..6 {
            ia[i][j] += t[i][j];
        }
    }
    let a = inv6(&ia)?;
    let mut den = [[0.0f64; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            den[i][j] = vf * a[i][j] + if i == j { 1.0 - vf } else { 0.0 };
        }
    }
    let p = mul6(&mul6(&dc, &a), &inv6(&den)?);
    let mut out = m;
    for i in 0..6 {
        for j in 0..6 {
            out[i][j] += vf * p[i][j];
        }
    }
    // symmetrize (MT is symmetric for aligned identical inclusions)
    for i in 0..6 {
        for j in 0..i {
            let v = 0.5 * (out[i][j] + out[j][i]);
            out[i][j] = v;
            out[j][i] = v;
        }
    }
    Ok(from_mandel(&out))
}

/// Isotropic Voigt stiffness from bulk and shear moduli.
pub fn iso_kg(k: f64, g: f64) -> C6 {
    let e = 9.0 * k * g / (3.0 * k + g);
    let nu = (3.0 * k - 2.0 * g) / (2.0 * (3.0 * k + g));
    super::mat::iso3d(e, nu)
}

/// Bulk and shear modulus from E and ν.
pub fn kg_from_enu(e: f64, nu: f64) -> (f64, f64) {
    (e / (3.0 * (1.0 - 2.0 * nu)), e / (2.0 * (1.0 + nu)))
}

/// Hashin–Shtrikman bounds of an isotropic two-phase composite (Hashin & Shtrikman 1963): returns
/// ((K_lower, G_lower), (K_upper, G_upper)) for phases (k1, g1) with fraction c1 and (k2, g2).
pub fn hashin_shtrikman(k1: f64, g1: f64, c1: f64, k2: f64, g2: f64) -> ((f64, f64), (f64, f64)) {
    let c2 = 1.0 - c1;
    let hs = |ka: f64, ga: f64, ca: f64, kb: f64, gb: f64, cb: f64| {
        // reference phase a
        let k = ka + cb / (1.0 / (kb - ka) + 3.0 * ca / (3.0 * ka + 4.0 * ga));
        let g = ga + cb / (1.0 / (gb - ga) + 6.0 * ca * (ka + 2.0 * ga) / (5.0 * ga * (3.0 * ka + 4.0 * ga)));
        (k, g)
    };
    let a = hs(k1, g1, c1, k2, g2, c2);
    let b = hs(k2, g2, c2, k1, g1, c1);
    if g1 <= g2 { (a, b) } else { (b, a) }
}

/// Halpin–Tsai estimate p = p_m (1 + ξ η v_f)/(1 − η v_f), η = (p_f/p_m − 1)/(p_f/p_m + ξ)
/// (ξ = 2 for E2 of circular fibres, ξ = 1 for G12).
pub fn halpin_tsai(p_f: f64, p_m: f64, vf: f64, xi: f64) -> f64 {
    let r = p_f / p_m;
    let eta = (r - 1.0) / (r + xi);
    p_m * (1.0 + xi * eta * vf) / (1.0 - eta * vf)
}

/// Voigt rule of mixtures.
pub fn rule_of_mixtures(p_f: f64, p_m: f64, vf: f64) -> f64 {
    vf * p_f + (1.0 - vf) * p_m
}

/// Reuss (inverse) rule of mixtures.
pub fn inverse_rule_of_mixtures(p_f: f64, p_m: f64, vf: f64) -> f64 {
    1.0 / (vf / p_f + (1.0 - vf) / p_m)
}

/// Exact effective stiffness (Voigt) of a laminate of homogeneous layers with stiffness `c[i]` and
/// volume fractions `f[i]` stacked along the axis `normal` (0, 1 or 2).
pub fn layered_stiffness(c: &[C6], f: &[f64], normal: usize) -> Result<C6, String> {
    // out-of-plane Voigt components (continuous stresses) and in-plane ones (continuous strains)
    let out: [usize; 3] = match normal {
        0 => [0, 5, 4],
        1 => [1, 3, 5],
        _ => [2, 3, 4],
    };
    let inn: Vec<usize> = (0..6).filter(|i| !out.contains(i)).collect();
    let sub = |m: &C6, r: &[usize], s: &[usize]| -> Vec<Vec<f64>> {
        r.iter().map(|&i| s.iter().map(|&j| m[i][j]).collect()).collect()
    };
    let mm = |a: &[Vec<f64>], b: &[Vec<f64>]| -> Vec<Vec<f64>> {
        (0..a.len()).map(|i| (0..b[0].len()).map(|j| (0..b.len()).map(|k| a[i][k] * b[k][j]).sum()).collect()).collect()
    };
    let mut avg_ooi = vec![vec![0.0f64; 3]; 3]; // <Coo⁻¹>
    let mut avg_ooi_oi = vec![vec![0.0f64; 3]; 3]; // <Coo⁻¹ Coi>
    let mut avg_io_ooi = vec![vec![0.0f64; 3]; 3]; // <Cio Coo⁻¹>
    let mut avg_ii = vec![vec![0.0f64; 3]; 3]; // <Cii − Cio Coo⁻¹ Coi>
    for (ci, &fi) in c.iter().zip(f) {
        let coo = sub(ci, &out, &out);
        let coi = sub(ci, &out, &inn);
        let cio = sub(ci, &inn, &out);
        let cii = sub(ci, &inn, &inn);
        let ooi = super::mat::invert(&coo)?;
        let a = mm(&ooi, &coi);
        let b = mm(&cio, &ooi);
        let cc = mm(&cio, &a);
        for i in 0..3 {
            for j in 0..3 {
                avg_ooi[i][j] += fi * ooi[i][j];
                avg_ooi_oi[i][j] += fi * a[i][j];
                avg_io_ooi[i][j] += fi * b[i][j];
                avg_ii[i][j] += fi * (cii[i][j] - cc[i][j]);
            }
        }
    }
    // σo = P (ε̄o + <Coo⁻¹Coi> εi), P = <Coo⁻¹>⁻¹; σ̄i = <Cio Coo⁻¹> σo + <Cii − Cio Coo⁻¹ Coi> εi
    let p = super::mat::invert(&avg_ooi)?;
    let p_a = mm(&p, &avg_ooi_oi);
    let b_p = mm(&avg_io_ooi, &p);
    let b_p_a = mm(&avg_io_ooi, &p_a);
    let mut ce = [[0.0f64; 6]; 6];
    for (a, &oa) in out.iter().enumerate() {
        for (b, &ob) in out.iter().enumerate() {
            ce[oa][ob] = p[a][b];
        }
        for (b, &ib) in inn.iter().enumerate() {
            ce[oa][ib] = p_a[a][b];
        }
    }
    for (a, &ia) in inn.iter().enumerate() {
        for (b, &ob) in out.iter().enumerate() {
            ce[ia][ob] = b_p[a][b];
        }
        for (b, &ib) in inn.iter().enumerate() {
            ce[ia][ib] = b_p_a[a][b] + avg_ii[a][b];
        }
    }
    Ok(ce)
}

/// 4th-order orientation tensor a_ijkl.
pub type A4 = [[[[f64; 3]; 3]; 3]; 3];

fn kd(i: usize, j: usize) -> f64 {
    if i == j { 1.0 } else { 0.0 }
}

/// Closure approximation of a_ijkl from a_ij.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Closure {
    /// exact for random 3D orientation
    Linear,
    /// exact for perfect alignment
    Quadratic,
    /// (1 − f) linear + f quadratic, f = 1 − 27 det(a) (Advani & Tucker 1990)
    Hybrid,
}

/// a_ijkl from a_ij with a closure.
pub fn closure(a: &[[f64; 3]; 3], kind: Closure) -> A4 {
    let mut lin = [[[[0.0f64; 3]; 3]; 3]; 3];
    let mut quad = [[[[0.0f64; 3]; 3]; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                for l in 0..3 {
                    lin[i][j][k][l] = -(kd(i, j) * kd(k, l) + kd(i, k) * kd(j, l) + kd(i, l) * kd(j, k)) / 35.0
                        + (a[i][j] * kd(k, l)
                            + a[i][k] * kd(j, l)
                            + a[i][l] * kd(j, k)
                            + a[k][l] * kd(i, j)
                            + a[j][l] * kd(i, k)
                            + a[j][k] * kd(i, l))
                            / 7.0;
                    quad[i][j][k][l] = a[i][j] * a[k][l];
                }
            }
        }
    }
    let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    let f = match kind {
        Closure::Linear => 0.0,
        Closure::Quadratic => 1.0,
        Closure::Hybrid => (1.0 - 27.0 * det).clamp(0.0, 1.0),
    };
    let mut out = lin;
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                for l in 0..3 {
                    out[i][j][k][l] = (1.0 - f) * lin[i][j][k][l] + f * quad[i][j][k][l];
                }
            }
        }
    }
    out
}

/// Orientation-averaged stiffness (Voigt) of a transversely isotropic unit stiffness `c_ud` (fibre
/// along x1) for orientation tensors a_ij, a_ijkl (Advani & Tucker 1987, Eq. 47).
pub fn orientation_average(c_ud: &C6, a2: &[[f64; 3]; 3], a4: &A4) -> C6 {
    let t = |i: usize, j: usize, k: usize, l: usize| -> f64 {
        let vi = VOIGT.iter().position(|&(p, q)| (p, q) == (i.min(j), i.max(j))).unwrap_or(0);
        let vj = VOIGT.iter().position(|&(p, q)| (p, q) == (k.min(l), k.max(l))).unwrap_or(0);
        c_ud[vi][vj]
    };
    let b1 = t(0, 0, 0, 0) + t(1, 1, 1, 1) - 2.0 * t(0, 0, 1, 1) - 4.0 * t(0, 1, 0, 1);
    let b2 = t(0, 0, 1, 1) - t(1, 1, 2, 2);
    let b3 = t(0, 1, 0, 1) + 0.5 * (t(1, 1, 2, 2) - t(1, 1, 1, 1));
    let b4 = t(1, 1, 2, 2);
    let b5 = 0.5 * (t(1, 1, 1, 1) - t(1, 1, 2, 2));
    let mut c = [[0.0f64; 6]; 6];
    for (p, &(i, j)) in VOIGT.iter().enumerate() {
        for (q, &(k, l)) in VOIGT.iter().enumerate() {
            c[p][q] = b1 * a4[i][j][k][l]
                + b2 * (a2[i][j] * kd(k, l) + a2[k][l] * kd(i, j))
                + b3 * (a2[i][k] * kd(j, l) + a2[i][l] * kd(j, k) + a2[j][l] * kd(i, k) + a2[j][k] * kd(i, l))
                + b4 * kd(i, j) * kd(k, l)
                + b5 * (kd(i, k) * kd(j, l) + kd(i, l) * kd(j, k));
        }
    }
    c
}

/// Effective stiffness of a short-fibre composite: Mori–Tanaka unit cell of aligned spheroids (aspect
/// ratio `aspect`, volume fraction `vf`, isotropic phases) averaged over the orientation tensor `a2`
/// with the closure `cl` (two-step method, Camacho et al. 1990).
pub fn short_fibre_stiffness(
    em: f64,
    num: f64,
    ef: f64,
    nuf: f64,
    vf: f64,
    aspect: f64,
    a2: &[[f64; 3]; 3],
    cl: Closure,
) -> Result<C6, String> {
    let cm = super::mat::iso3d(em, num);
    let cf = super::mat::iso3d(ef, nuf);
    let ud = mori_tanaka(&cm, &cf, vf, &eshelby_spheroid(num, aspect))?;
    Ok(orientation_average(&ud, a2, &closure(a2, cl)))
}

/// Right-hand side of the Folgar–Tucker equation for the velocity gradient L_ij = ∂v_i/∂x_j:
/// Da/Dt = W a − a W + λ (D a + a D − 2 a4:D) + 2 C_I γ̇ (I − 3a), λ = (r² − 1)/(r² + 1),
/// γ̇ = √(2 D:D).
pub fn folgar_tucker_rate(a: &[[f64; 3]; 3], l: &[[f64; 3]; 3], ci: f64, lambda: f64, cl: Closure) -> [[f64; 3]; 3] {
    let mut wt = [[0.0f64; 3]; 3];
    let mut d = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            wt[i][j] = 0.5 * (l[i][j] - l[j][i]);
            d[i][j] = 0.5 * (l[i][j] + l[j][i]);
        }
    }
    let gd =
        (2.0 * (0..3).flat_map(|i| (0..3).map(move |j| (i, j))).map(|(i, j)| d[i][j] * d[i][j]).sum::<f64>()).sqrt();
    let a4 = closure(a, cl);
    let mut r = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut v = 0.0f64;
            for k in 0..3 {
                v += wt[i][k] * a[k][j] - a[i][k] * wt[k][j] + lambda * (d[i][k] * a[k][j] + a[i][k] * d[k][j]);
            }
            let mut a4d = 0.0f64;
            for k in 0..3 {
                for m in 0..3 {
                    a4d += a4[i][j][k][m] * d[k][m];
                }
            }
            v -= 2.0 * lambda * a4d;
            v += 2.0 * ci * gd * (kd(i, j) - 3.0 * a[i][j]);
            r[i][j] = v;
        }
    }
    r
}

/// Integrates the Folgar–Tucker equation with classical RK4 for a constant velocity gradient.
pub fn folgar_tucker(
    a0: &[[f64; 3]; 3],
    l: &[[f64; 3]; 3],
    ci: f64,
    aspect: f64,
    cl: Closure,
    t_end: f64,
    n_steps: usize,
) -> [[f64; 3]; 3] {
    let lambda = (aspect * aspect - 1.0) / (aspect * aspect + 1.0);
    let n = n_steps.max(1);
    let h = t_end / n as f64;
    let mut a = *a0;
    let add = |a: &[[f64; 3]; 3], k: &[[f64; 3]; 3], s: f64| {
        let mut o = *a;
        for i in 0..3 {
            for j in 0..3 {
                o[i][j] += s * k[i][j];
            }
        }
        o
    };
    for _ in 0..n {
        let k1 = folgar_tucker_rate(&a, l, ci, lambda, cl);
        let k2 = folgar_tucker_rate(&add(&a, &k1, 0.5 * h), l, ci, lambda, cl);
        let k3 = folgar_tucker_rate(&add(&a, &k2, 0.5 * h), l, ci, lambda, cl);
        let k4 = folgar_tucker_rate(&add(&a, &k3, h), l, ci, lambda, cl);
        for i in 0..3 {
            for j in 0..3 {
                a[i][j] += h / 6.0 * (k1[i][j] + 2.0 * k2[i][j] + 2.0 * k3[i][j] + k4[i][j]);
            }
        }
    }
    a
}

/// Depolarization factor along the axis of a spheroid with aspect ratio α (L_axial; the transverse
/// factors are (1 − L)/2). Sphere 1/3, needle → 0, disc → 1.
pub fn depolarization_axial(alpha: f64) -> f64 {
    if (alpha - 1.0).abs() < 1e-6 {
        return 1.0 / 3.0;
    }
    if alpha > 1.0 {
        let e = (1.0 - 1.0 / (alpha * alpha)).sqrt();
        (1.0 - e * e) / (e * e * e) * (e.atanh() - e)
    } else {
        let e = (1.0 / (alpha * alpha) - 1.0).sqrt();
        (1.0 + e * e) / (e * e * e) * (e - e.atan())
    }
}

/// Mori–Tanaka effective conductivity [k_axial, k_transverse, k_transverse] of aligned spheroids
/// (Hatta & Taya 1986, J. Appl. Phys. 59, 1851).
pub fn mori_tanaka_conductivity(km: f64, kf: f64, vf: f64, alpha: f64) -> [f64; 3] {
    let l1 = depolarization_axial(alpha);
    let lt = 0.5 * (1.0 - l1);
    let k = |l: f64| {
        let a = 1.0 / (1.0 + l * (kf - km) / km);
        km + vf * (kf - km) * a / ((1.0 - vf) + vf * a)
    };
    [k(l1), k(lt), k(lt)]
}

/// Rayleigh (1892) transverse conductivity of a square array of cylinders, accurate to ~1 % up to
/// v_f ≈ 0.6 for moderate contrast: k/k_m = 1 + 2 v_f / (1/β − v_f − 0.3058 β v_f⁴), β = (k_f − k_m)/(k_f + k_m).
pub fn rayleigh_square_array(km: f64, kf: f64, vf: f64) -> f64 {
    let beta = (kf - km) / (kf + km);
    km * (1.0 + 2.0 * vf / (1.0 / beta - vf - 0.3058 * beta * vf.powi(4)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eshelby_limits() {
        let nu = 0.3;
        let s = eshelby_spheroid(nu, 1.0 + 1e-3);
        let d = 15.0 * (1.0 - nu);
        assert!((s[0][0] - (7.0 - 5.0 * nu) / d).abs() < 1e-3);
        let s = eshelby_spheroid(nu, 1e5);
        assert!(s[0][0].abs() < 1e-3 && (s[1][1] - (5.0 - 4.0 * nu) / (8.0 * (1.0 - nu))).abs() < 1e-3);
    }
}
