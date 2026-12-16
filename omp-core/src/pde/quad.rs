//! Quadrature rules on the reference segment, triangle and tetrahedron.
//!
//! Reference cells: segment [0, 1]; triangle with vertices (0,0), (1,0), (0,1) (area 1/2);
//! tetrahedron with vertices (0,0,0), (1,0,0), (0,1,0), (0,0,1) (volume 1/6). The weights of a
//! rule sum to the measure of its reference cell.
//!
//! * Triangles, degree ≤ 5: the symmetric rules of Strang & Fix (1973, 3 points, degree 2) and
//!   Dunavant (1985, "High degree efficient symmetrical Gaussian quadrature rules for the triangle",
//!   IJNME 21, Table I: 6 points degree 4, 7 points degree 5).
//! * Tetrahedra, degree ≤ 2: centroid rule and the 4-point rule of Keast (1986, CMAME 55).
//! * Any higher degree: the collapsed (Duffy / Stroud conical product) Gauss–Legendre rules,
//!   x = s, y = t(1 − s) [, z = u(1 − s)(1 − t)], exact for polynomials of the requested degree
//!   with positive weights (Stroud 1971, "Approximate calculation of multiple integrals", §2.4).
//!
//! All rules were checked against the exact monomial integrals p! q! r! / (p + q + r + d)! to
//! round-off (prototype: worst error 5e-16 up to degree 8 on triangles and 6 on tetrahedra).

/// Points (reference coordinates, unused components zero) and weights of a quadrature rule.
#[derive(Clone, Debug)]
pub struct QuadRule {
    pub pts: Vec<[f64; 3]>,
    pub w: Vec<f64>,
}

impl QuadRule {
    pub fn len(&self) -> usize {
        self.w.len()
    }
    pub fn is_empty(&self) -> bool {
        self.w.is_empty()
    }
}

/// Gauss–Legendre points and weights on [0, 1] (n ≥ 1 points, exact to degree 2n − 1).
/// Newton iteration on the Legendre three-term recurrence (Golub & Welsch 1969 give the same nodes).
pub fn gauss_legendre01(n: usize) -> (Vec<f64>, Vec<f64>) {
    let n = n.max(1);
    let mut x = vec![0.0; n];
    let mut w = vec![0.0; n];
    for i in 0..n {
        // Tricomi initial guess of root i of P_n on [-1, 1]
        let mut z = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut dp = 1.0;
        for _ in 0..100 {
            let (p, d) = legendre(n, z);
            dp = d;
            let dz = p / d;
            z -= dz;
            if dz.abs() < 1e-16 {
                break;
            }
        }
        let (_, d) = legendre(n, z);
        if d.is_finite() {
            dp = d;
        }
        x[i] = 0.5 * (1.0 - z);
        w[i] = 1.0 / ((1.0 - z * z) * dp * dp);
    }
    (x, w)
}

/// Legendre polynomial P_n(z) and its derivative.
fn legendre(n: usize, z: f64) -> (f64, f64) {
    let (mut p0, mut p1) = (1.0, z);
    if n == 0 {
        return (1.0, 0.0);
    }
    for k in 2..=n {
        let kf = k as f64;
        let p2 = ((2.0 * kf - 1.0) * z * p1 - (kf - 1.0) * p0) / kf;
        p0 = p1;
        p1 = p2;
    }
    let d = n as f64 * (z * p1 - p0) / (z * z - 1.0);
    (p1, d)
}

/// Gauss–Legendre rule on the reference segment [0, 1], exact to degree `deg`.
pub fn segment(deg: usize) -> QuadRule {
    let (x, w) = gauss_legendre01(deg / 2 + 1);
    QuadRule { pts: x.iter().map(|&s| [s, 0.0, 0.0]).collect(), w }
}

/// Rule on the reference triangle exact to degree `deg`.
pub fn triangle(deg: usize) -> QuadRule {
    let tri = |pts: &[[f64; 2]], w: &[f64]| QuadRule {
        pts: pts.iter().map(|p| [p[0], p[1], 0.0]).collect(),
        w: w.iter().map(|x| 0.5 * x).collect(),
    };
    match deg {
        0 | 1 => tri(&[[1.0 / 3.0, 1.0 / 3.0]], &[1.0]),
        2 => tri(&[[1.0 / 6.0, 1.0 / 6.0], [2.0 / 3.0, 1.0 / 6.0], [1.0 / 6.0, 2.0 / 3.0]], &[1.0 / 3.0; 3]),
        3 | 4 => {
            let (a, wa) = (0.445_948_490_915_965, 0.223_381_589_678_011);
            let (b, wb) = (0.091_576_213_509_771, 0.109_951_743_655_322);
            tri(
                &[[a, a], [1.0 - 2.0 * a, a], [a, 1.0 - 2.0 * a], [b, b], [1.0 - 2.0 * b, b], [b, 1.0 - 2.0 * b]],
                &[wa, wa, wa, wb, wb, wb],
            )
        }
        5 => {
            let (a1, b1, w1) = (0.059_715_871_789_770, 0.470_142_064_105_115, 0.132_394_152_788_506);
            let (a2, b2, w2) = (0.797_426_985_353_087, 0.101_286_507_323_456, 0.125_939_180_544_827);
            tri(
                &[[1.0 / 3.0, 1.0 / 3.0], [b1, b1], [a1, b1], [b1, a1], [b2, b2], [a2, b2], [b2, a2]],
                &[0.225, w1, w1, w1, w2, w2, w2],
            )
        }
        _ => {
            let n = (deg + 3) / 2;
            let (s, ws) = gauss_legendre01(n);
            let mut pts = Vec::with_capacity(n * n);
            let mut w = Vec::with_capacity(n * n);
            for i in 0..n {
                for j in 0..n {
                    pts.push([s[i], s[j] * (1.0 - s[i]), 0.0]);
                    w.push(ws[i] * ws[j] * (1.0 - s[i]));
                }
            }
            QuadRule { pts, w }
        }
    }
}

/// Rule on the reference tetrahedron exact to degree `deg`.
pub fn tetrahedron(deg: usize) -> QuadRule {
    match deg {
        0 | 1 => QuadRule { pts: vec![[0.25; 3]], w: vec![1.0 / 6.0] },
        2 => {
            let (a, b) = (0.585_410_196_624_968_5, 0.138_196_601_125_010_5);
            QuadRule { pts: vec![[b, b, b], [a, b, b], [b, a, b], [b, b, a]], w: vec![1.0 / 24.0; 4] }
        }
        _ => {
            let n = (deg + 4) / 2;
            let (s, ws) = gauss_legendre01(n);
            let mut pts = Vec::with_capacity(n * n * n);
            let mut w = Vec::with_capacity(n * n * n);
            for i in 0..n {
                for j in 0..n {
                    for k in 0..n {
                        let x = s[i];
                        let y = s[j] * (1.0 - x);
                        let z = s[k] * (1.0 - x) * (1.0 - s[j]);
                        pts.push([x, y, z]);
                        w.push(ws[i] * ws[j] * ws[k] * (1.0 - x) * (1.0 - x) * (1.0 - s[j]));
                    }
                }
            }
            QuadRule { pts, w }
        }
    }
}

/// Rule on the reference simplex of dimension `dim` (1, 2 or 3) exact to degree `deg`.
pub fn simplex(dim: usize, deg: usize) -> QuadRule {
    match dim {
        1 => segment(deg),
        2 => triangle(deg),
        _ => tetrahedron(deg),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fact(n: usize) -> f64 {
        (1..=n).map(|k| k as f64).product()
    }

    #[test]
    fn triangle_rules_integrate_monomials() {
        for deg in 1..=9 {
            let q = triangle(deg);
            for p in 0..=deg {
                for r in 0..=(deg - p) {
                    let exact = fact(p) * fact(r) / fact(p + r + 2);
                    let num: f64 =
                        q.pts.iter().zip(&q.w).map(|(x, w)| w * x[0].powi(p as i32) * x[1].powi(r as i32)).sum();
                    assert!((num - exact).abs() < 1e-14, "deg {deg} x^{p} y^{r}: {num} vs {exact}");
                }
            }
        }
    }

    #[test]
    fn tetrahedron_rules_integrate_monomials() {
        for deg in 1..=6 {
            let q = tetrahedron(deg);
            for p in 0..=deg {
                for r in 0..=(deg - p) {
                    for s in 0..=(deg - p - r) {
                        let exact = fact(p) * fact(r) * fact(s) / fact(p + r + s + 3);
                        let num: f64 = q
                            .pts
                            .iter()
                            .zip(&q.w)
                            .map(|(x, w)| w * x[0].powi(p as i32) * x[1].powi(r as i32) * x[2].powi(s as i32))
                            .sum();
                        assert!((num - exact).abs() < 1e-14, "deg {deg}: {num} vs {exact}");
                    }
                }
            }
        }
    }
}
