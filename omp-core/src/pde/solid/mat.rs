//! Linear elastic material tensors and small dense linear algebra.
//!
//! Voigt conventions (engineering shear strains):
//! * 2D: σ = [σxx, σyy, τxy] = D [εxx, εyy, γxy], D in Pa.
//! * 3D: σ = [σxx, σyy, σzz, τyz, τxz, τxy] = C [εxx, εyy, εzz, γyz, γxz, γxy], C in Pa.
//!
//! Plane reductions follow Zienkiewicz & Taylor (2000), "The Finite Element Method", Vol. 1, §4.2;
//! orthotropic compliance from Jones (1999), "Mechanics of Composite Materials", Eq. 2.21.

/// Plane stress (σzz = 0) or plane strain (εzz = 0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaneKind {
    Stress,
    Strain,
}

/// 2D constitutive matrix (Voigt [xx, yy, xy], Pa).
pub type D2 = [[f64; 3]; 3];
/// 3D constitutive matrix (Voigt [xx, yy, zz, yz, xz, xy], Pa).
pub type C6 = [[f64; 6]; 6];

/// Isotropic 2D constitutive matrix (Young's modulus `e` in Pa, Poisson ratio `nu`).
pub fn iso_plane(e: f64, nu: f64, kind: PlaneKind) -> D2 {
    match kind {
        PlaneKind::Stress => {
            let c: f64 = e / (1.0 - nu * nu);
            [[c, c * nu, 0.0], [c * nu, c, 0.0], [0.0, 0.0, c * (1.0 - nu) / 2.0]]
        }
        PlaneKind::Strain => {
            let c: f64 = e / ((1.0 + nu) * (1.0 - 2.0 * nu));
            [[c * (1.0 - nu), c * nu, 0.0], [c * nu, c * (1.0 - nu), 0.0], [0.0, 0.0, c * (1.0 - 2.0 * nu) / 2.0]]
        }
    }
}

/// Effective modulus E' of LEFM (E for plane stress, E / (1 − ν²) for plane strain), Pa.
pub fn e_prime(e: f64, nu: f64, kind: PlaneKind) -> f64 {
    match kind {
        PlaneKind::Stress => e,
        PlaneKind::Strain => e / (1.0 - nu * nu),
    }
}

/// Kolosov constant κ (3 − 4ν plane strain, (3 − ν) / (1 + ν) plane stress).
pub fn kolosov(nu: f64, kind: PlaneKind) -> f64 {
    match kind {
        PlaneKind::Stress => (3.0 - nu) / (1.0 + nu),
        PlaneKind::Strain => 3.0 - 4.0 * nu,
    }
}

/// Isotropic 3D stiffness.
pub fn iso3d(e: f64, nu: f64) -> C6 {
    let lam: f64 = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let mu: f64 = e / (2.0 * (1.0 + nu));
    let mut c = [[0.0f64; 6]; 6];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = lam;
        }
        c[i][i] = lam + 2.0 * mu;
        c[i + 3][i + 3] = mu;
    }
    c
}

/// Orthotropic 3D stiffness from engineering constants in the material axes (1, 2, 3):
/// moduli `e` = [E1, E2, E3], Poisson ratios ν12, ν13, ν23 (ν_ij = −ε_j / ε_i under σ_i), shear moduli
/// `g` = [G23, G13, G12]. Errors if the compliance is not positive definite.
pub fn orthotropic3d(e: [f64; 3], nu12: f64, nu13: f64, nu23: f64, g: [f64; 3]) -> Result<C6, String> {
    let mut s = [[0.0f64; 6]; 6];
    s[0][0] = 1.0 / e[0];
    s[1][1] = 1.0 / e[1];
    s[2][2] = 1.0 / e[2];
    s[0][1] = -nu12 / e[0];
    s[1][0] = s[0][1];
    s[0][2] = -nu13 / e[0];
    s[2][0] = s[0][2];
    s[1][2] = -nu23 / e[1];
    s[2][1] = s[1][2];
    s[3][3] = 1.0 / g[0];
    s[4][4] = 1.0 / g[1];
    s[5][5] = 1.0 / g[2];
    let c = inv6(&s)?;
    for i in 0..6 {
        if !(c[i][i] > 0.0) {
            return Err("orthotropic constants violate positive definiteness".into());
        }
    }
    Ok(c)
}

/// 2D constitutive matrix of a 3D stiffness `c` in the x-y plane.
pub fn plane_from_3d(c: &C6, kind: PlaneKind) -> Result<D2, String> {
    let idx = [0usize, 1, 5];
    match kind {
        PlaneKind::Strain => {
            let mut d = [[0.0f64; 3]; 3];
            for (a, &i) in idx.iter().enumerate() {
                for (b, &j) in idx.iter().enumerate() {
                    d[a][b] = c[i][j];
                }
            }
            Ok(d)
        }
        PlaneKind::Stress => {
            let s = inv6(c)?;
            let mut sp = [[0.0f64; 3]; 3];
            for (a, &i) in idx.iter().enumerate() {
                for (b, &j) in idx.iter().enumerate() {
                    sp[a][b] = s[i][j];
                }
            }
            inv3(&sp)
        }
    }
}

/// Rotates a 2D constitutive matrix given in material axes by `angle_deg` (counter-clockwise from x
/// to material axis 1), D̄ = Tεᵀ D Tε (same convention as `crate::comp::transformed_stiffness_qbar`).
pub fn rotate_plane(d: &D2, angle_deg: f64) -> D2 {
    let (s, c) = angle_deg.to_radians().sin_cos();
    let t: [[f64; 3]; 3] = [[c * c, s * s, c * s], [s * s, c * c, -c * s], [-2.0 * c * s, 2.0 * c * s, c * c - s * s]];
    let mut out = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut v = 0.0f64;
            for k in 0..3 {
                for l in 0..3 {
                    v += t[k][i] * d[k][l] * t[l][j];
                }
            }
            out[i][j] = v;
        }
    }
    out
}

/// Engineering constants of an orthotropic 3D stiffness (axes = coordinate axes).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Engineering {
    /// [E1, E2, E3] Pa
    pub e: [f64; 3],
    /// ν12, ν13, ν23
    pub nu12: f64,
    pub nu13: f64,
    pub nu23: f64,
    /// [G23, G13, G12] Pa
    pub g: [f64; 3],
}

/// Engineering constants from the compliance S = C⁻¹.
pub fn engineering_constants(c: &C6) -> Result<Engineering, String> {
    let s = inv6(c)?;
    Ok(Engineering {
        e: [1.0 / s[0][0], 1.0 / s[1][1], 1.0 / s[2][2]],
        nu12: -s[0][1] / s[0][0],
        nu13: -s[0][2] / s[0][0],
        nu23: -s[1][2] / s[1][1],
        g: [1.0 / s[3][3], 1.0 / s[4][4], 1.0 / s[5][5]],
    })
}

/// Inverse of a dense square matrix (Gauss–Jordan with partial pivoting).
pub fn invert(a: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, String> {
    let n = a.len();
    let mut m: Vec<Vec<f64>> = a.to_vec();
    let mut inv: Vec<Vec<f64>> = (0..n).map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect()).collect();
    let scale: f64 = a.iter().flat_map(|r| r.iter()).fold(0.0f64, |s, v| s.max(v.abs())).max(1e-300);
    for col in 0..n {
        let mut p = col;
        for r in col + 1..n {
            if m[r][col].abs() > m[p][col].abs() {
                p = r;
            }
        }
        if !(m[p][col].abs() > 1e-14 * scale) {
            return Err("singular matrix".into());
        }
        m.swap(col, p);
        inv.swap(col, p);
        let piv: f64 = m[col][col];
        for j in 0..n {
            m[col][j] /= piv;
            inv[col][j] /= piv;
        }
        for r in 0..n {
            if r != col {
                let f: f64 = m[r][col];
                if f != 0.0 {
                    for j in 0..n {
                        m[r][j] -= f * m[col][j];
                        inv[r][j] -= f * inv[col][j];
                    }
                }
            }
        }
    }
    Ok(inv)
}

/// Solves the dense system A x = b (partial pivoting).
pub fn solve_dense(a: &[Vec<f64>], b: &[f64]) -> Result<Vec<f64>, String> {
    let inv = invert(a)?;
    Ok(inv.iter().map(|r| r.iter().zip(b).map(|(x, y)| x * y).sum()).collect())
}

/// Inverse of a 6 × 6 matrix.
pub fn inv6(c: &C6) -> Result<C6, String> {
    let v: Vec<Vec<f64>> = c.iter().map(|r| r.to_vec()).collect();
    let i = invert(&v)?;
    let mut out = [[0.0f64; 6]; 6];
    for r in 0..6 {
        for s in 0..6 {
            out[r][s] = i[r][s];
        }
    }
    Ok(out)
}

/// Inverse of a 3 × 3 matrix.
pub fn inv3(a: &[[f64; 3]; 3]) -> Result<[[f64; 3]; 3], String> {
    let det: f64 = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    let scale: f64 = a.iter().flat_map(|r| r.iter()).fold(0.0f64, |s, v| s.max(v.abs()));
    if !(det.abs() > 1e-14 * scale * scale * scale) {
        return Err("singular 3x3 matrix".into());
    }
    let mut r = [[0.0f64; 3]; 3];
    r[0][0] = (a[1][1] * a[2][2] - a[1][2] * a[2][1]) / det;
    r[0][1] = (a[0][2] * a[2][1] - a[0][1] * a[2][2]) / det;
    r[0][2] = (a[0][1] * a[1][2] - a[0][2] * a[1][1]) / det;
    r[1][0] = (a[1][2] * a[2][0] - a[1][0] * a[2][2]) / det;
    r[1][1] = (a[0][0] * a[2][2] - a[0][2] * a[2][0]) / det;
    r[1][2] = (a[0][2] * a[1][0] - a[0][0] * a[1][2]) / det;
    r[2][0] = (a[1][0] * a[2][1] - a[1][1] * a[2][0]) / det;
    r[2][1] = (a[0][1] * a[2][0] - a[0][0] * a[2][1]) / det;
    r[2][2] = (a[0][0] * a[1][1] - a[0][1] * a[1][0]) / det;
    Ok(r)
}

/// Matrix product of 6 × 6 matrices.
pub fn mul6(a: &C6, b: &C6) -> C6 {
    let mut c = [[0.0f64; 6]; 6];
    for i in 0..6 {
        for k in 0..6 {
            if a[i][k] != 0.0 {
                for j in 0..6 {
                    c[i][j] += a[i][k] * b[k][j];
                }
            }
        }
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plane_stress_from_3d_matches_closed_form() {
        let (e, nu) = (70e9, 0.33);
        let d = plane_from_3d(&iso3d(e, nu), PlaneKind::Stress).unwrap();
        let r = iso_plane(e, nu, PlaneKind::Stress);
        for i in 0..3 {
            for j in 0..3 {
                assert!((d[i][j] - r[i][j]).abs() < 1e-6 * e);
            }
        }
        let ec = engineering_constants(&iso3d(e, nu)).unwrap();
        assert!((ec.e[1] - e).abs() < 1e-6 * e && (ec.nu23 - nu).abs() < 1e-12);
    }
}
