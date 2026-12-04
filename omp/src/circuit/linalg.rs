//! Small dense linear algebra for the circuit engine: LU factorization with partial pivoting
//! (real and complex) and a few helpers for the 2×2 / 4×4 machine models.

use num_complex::Complex64;

/// Row-major dense square matrix.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Mat {
    pub n: usize,
    pub a: Vec<f64>,
}

impl Mat {
    pub fn zeros(n: usize) -> Mat {
        Mat { n, a: vec![0.0; n * n] }
    }
    pub fn identity(n: usize) -> Mat {
        let mut m = Mat::zeros(n);
        for i in 0..n {
            m.a[i * n + i] = 1.0;
        }
        m
    }
    #[inline]
    pub fn at(&self, i: usize, j: usize) -> f64 {
        self.a[i * self.n + j]
    }
    #[inline]
    pub fn add(&mut self, i: usize, j: usize, v: f64) {
        self.a[i * self.n + j] += v;
    }
    pub fn set(&mut self, i: usize, j: usize, v: f64) {
        self.a[i * self.n + j] = v;
    }
    pub fn clear(&mut self) {
        self.a.iter_mut().for_each(|v| *v = 0.0);
    }
    /// y = A x
    pub fn mul_vec(&self, x: &[f64]) -> Vec<f64> {
        (0..self.n).map(|i| (0..self.n).map(|j| self.at(i, j) * x[j]).sum()).collect()
    }
    /// C = A B
    pub fn mul(&self, b: &Mat) -> Mat {
        let n = self.n;
        let mut c = Mat::zeros(n);
        for i in 0..n {
            for k in 0..n {
                let v = self.at(i, k);
                if v != 0.0 {
                    for j in 0..n {
                        c.a[i * n + j] += v * b.at(k, j);
                    }
                }
            }
        }
        c
    }
    pub fn scaled(&self, s: f64) -> Mat {
        Mat { n: self.n, a: self.a.iter().map(|v| v * s).collect() }
    }
    pub fn plus(&self, o: &Mat) -> Mat {
        Mat { n: self.n, a: self.a.iter().zip(&o.a).map(|(a, b)| a + b).collect() }
    }
    pub fn minus(&self, o: &Mat) -> Mat {
        Mat { n: self.n, a: self.a.iter().zip(&o.a).map(|(a, b)| a - b).collect() }
    }
    /// Inverse (small matrices); None if singular.
    pub fn inverse(&self) -> Option<Mat> {
        let n = self.n;
        let lu = Lu::factor(self)?;
        let mut inv = Mat::zeros(n);
        for j in 0..n {
            let mut e = vec![0.0; n];
            e[j] = 1.0;
            lu.solve_in_place(&mut e);
            for i in 0..n {
                inv.a[i * n + j] = e[i];
            }
        }
        Some(inv)
    }
}

/// LU factors (partial pivoting).
#[derive(Clone, Debug)]
pub struct Lu {
    n: usize,
    lu: Vec<f64>,
    piv: Vec<usize>,
}

impl Lu {
    pub fn factor(m: &Mat) -> Option<Lu> {
        Self::factor_tol(m, 1e-18)
    }

    /// LU factorization with partial pivoting; `tol`: size of the smallest accepted pivot relative to the largest
    /// entry of its column in the original matrix.
    pub fn factor_tol(m: &Mat, tol: f64) -> Option<Lu> {
        let n = m.n;
        let mut lu = m.a.clone();
        let mut piv: Vec<usize> = (0..n).collect();
        // scales for the singularity test, one per column: a pivot is compared with the size of its own unknown's
        // coefficients, not with the largest entry of the whole matrix (unknowns of very different magnitude, e.g. a
        // thermal mass of 1e9 J/K next to a node without heat capacity, are not a singular system)
        let scale: Vec<f64> = (0..n).map(|j| (0..n).fold(0.0f64, |a, i| a.max(lu[i * n + j].abs()))).collect();
        for k in 0..n {
            let mut p = k;
            let mut best = lu[k * n + k].abs();
            for i in k + 1..n {
                let v = lu[i * n + k].abs();
                if v > best {
                    best = v;
                    p = i;
                }
            }
            if best <= tol * scale[k] {
                return None;
            }
            if p != k {
                for j in 0..n {
                    lu.swap(k * n + j, p * n + j);
                }
                piv.swap(k, p);
            }
            let d = lu[k * n + k];
            for i in k + 1..n {
                let f = lu[i * n + k] / d;
                lu[i * n + k] = f;
                if f != 0.0 {
                    for j in k + 1..n {
                        lu[i * n + j] -= f * lu[k * n + j];
                    }
                }
            }
        }
        Some(Lu { n, lu, piv })
    }

    pub fn solve_in_place(&self, b: &mut Vec<f64>) {
        let n = self.n;
        let mut x: Vec<f64> = (0..n).map(|i| b[self.piv[i]]).collect();
        for i in 0..n {
            let mut s = x[i];
            for j in 0..i {
                s -= self.lu[i * n + j] * x[j];
            }
            x[i] = s;
        }
        for i in (0..n).rev() {
            let mut s = x[i];
            for j in i + 1..n {
                s -= self.lu[i * n + j] * x[j];
            }
            x[i] = s / self.lu[i * n + i];
        }
        *b = x;
    }

    pub fn solve(&self, b: &[f64]) -> Vec<f64> {
        let mut x = b.to_vec();
        self.solve_in_place(&mut x);
        x
    }
}

/// Complex dense matrix solve A x = b (Gaussian elimination with partial pivoting). Like `Lu::factor_tol`, a pivot is
/// compared with the largest entry of its own column of the original matrix, so unknowns of very different magnitude
/// (a 1e9 S short next to a 1e-12 S leakage conductance) are not mistaken for a singular system.
pub fn solve_complex(n: usize, a: &mut [Complex64], b: &mut [Complex64]) -> Option<Vec<Complex64>> {
    let scale: Vec<f64> = (0..n).map(|j| (0..n).fold(0.0f64, |m, i| m.max(a[i * n + j].norm()))).collect();
    for k in 0..n {
        let mut p = k;
        let mut best = a[k * n + k].norm();
        for i in k + 1..n {
            let v = a[i * n + k].norm();
            if v > best {
                best = v;
                p = i;
            }
        }
        if best <= 1e-18 * scale[k] {
            return None;
        }
        if p != k {
            for j in 0..n {
                a.swap(k * n + j, p * n + j);
            }
            b.swap(k, p);
        }
        let d = a[k * n + k];
        for i in k + 1..n {
            let f = a[i * n + k] / d;
            if f.norm() != 0.0 {
                for j in k..n {
                    let t = a[k * n + j];
                    a[i * n + j] -= f * t;
                }
                let t = b[k];
                b[i] -= f * t;
            }
        }
    }
    let mut x = vec![Complex64::new(0.0, 0.0); n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for j in i + 1..n {
            s -= a[i * n + j] * x[j];
        }
        x[i] = s / a[i * n + i];
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Unknowns of very different magnitude are not a singular system: the pivot test is relative to the
    /// column of the unknown (a thermal mass of 1e9 J/K next to a node with the minimum capacity 1e-9 J/K
    /// used to be rejected, the ratio being exactly the tolerance 1e-18).
    #[test]
    fn badly_scaled_regular_matrix_is_not_singular() {
        let mut m = Mat::zeros(3);
        m.set(0, 0, 1e9);
        m.set(1, 1, 1e-9);
        m.set(2, 2, 1.0);
        m.set(0, 2, 2.0);
        let lu = Lu::factor(&m).expect("regular matrix");
        let x = lu.solve(&[1e9 + 6.0, 5e-9, 3.0]);
        for (a, b) in x.iter().zip([1.0, 5.0, 3.0]) {
            assert!((a - b).abs() < 1e-12 * b, "{a} vs {b}");
        }
    }

    /// Complex solve: a 1e9 S conductance next to a 1e-12 S leakage conductance is a regular system (the pivot test is
    /// relative to the column of the unknown, like in the real factorization).
    #[test]
    fn complex_solve_badly_scaled_matrix() {
        let c = |re: f64, im: f64| Complex64::new(re, im);
        let mut a = vec![c(1e9, 0.0), c(0.0, 0.0), c(0.0, 0.0), c(1e-12, 1e-13)];
        let mut b = vec![c(1e9, 0.0), c(1e-12, 1e-13)];
        let x = solve_complex(2, &mut a, &mut b).expect("regular matrix");
        assert!((x[0] - c(1.0, 0.0)).norm() < 1e-12 && (x[1] - c(1.0, 0.0)).norm() < 1e-12, "{x:?}");
        let mut a = vec![c(1.0, 0.0), c(0.0, 0.0), c(3.0, 0.0), c(0.0, 0.0)];
        let mut b = vec![c(1.0, 0.0), c(1.0, 0.0)];
        assert!(solve_complex(2, &mut a, &mut b).is_none(), "zero column");
    }

    /// A column of zeros (an unknown without any equation) and a dependent row are still detected.
    #[test]
    fn singular_matrices_are_rejected() {
        let mut m = Mat::zeros(2);
        m.set(0, 0, 1.0);
        m.set(1, 0, 3.0);
        assert!(Lu::factor(&m).is_none(), "zero column");
        let mut m = Mat::zeros(2);
        m.set(0, 0, 1.0);
        m.set(0, 1, 2.0);
        m.set(1, 0, 2.0);
        m.set(1, 1, 4.0);
        assert!(Lu::factor(&m).is_none(), "dependent rows");
    }
}
