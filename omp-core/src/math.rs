//! Pure 3D math, quaternion, mesh orientation, and parsing kernel helpers.
//!
//! Pure `kernel` layer: zero dependencies on other `omp-core` modules.

use faer::Mat;
use faer::linalg::solvers::Solve;
use num_complex::Complex64;
use std::collections::HashMap;

/// Solves a dense real linear system `A x = b` (`a` row-major `n × n`, `b` length `n`) via `faer`
/// partial-pivoting LU. Returns `Err(k)` if pivot `k` is singular (`|U_kk| <= tol` or non-finite).
pub fn solve_dense_real_tol(a: &[f64], b: &[f64], n: usize, tol: f64) -> Result<Vec<f64>, usize> {
    if n == 0 {
        return Ok(Vec::new());
    }
    let mat = Mat::<f64>::from_fn(n, n, |i, j| a[i * n + j]);
    let rhs = Mat::<f64>::from_fn(n, 1, |i, _| b[i]);
    let lu = mat.partial_piv_lu();
    let u = lu.U();
    for k in 0..n {
        let diag = u[(k, k)].abs();
        if !diag.is_finite() || diag <= tol {
            return Err(k);
        }
    }
    let sol = Solve::solve(&lu, &rhs);
    Ok((0..n).map(|i| sol[(i, 0)]).collect())
}

/// Solves a dense real linear system `A x = b` (`a` row-major `n × n`, `b` length `n`) via `faer`
/// partial-pivoting LU, returning `None` for singular or non-finite systems.
pub fn solve_dense_real(a: &[f64], b: &[f64], n: usize) -> Option<Vec<f64>> {
    solve_dense_real_tol(a, b, n, 1.0e-300).ok()
}

/// Solves a dense complex linear system `A x = b` (`a` row-major `n × n`, `b` length `n`) via
/// `faer` partial-pivoting LU. Returns `Err(k)` if pivot `k` is singular (`|U_kk| <= tol` or
/// non-finite).
pub fn solve_dense_complex_tol(a: &[Complex64], b: &[Complex64], n: usize, tol: f64) -> Result<Vec<Complex64>, usize> {
    if n == 0 {
        return Ok(Vec::new());
    }
    let mat = Mat::<Complex64>::from_fn(n, n, |i, j| a[i * n + j]);
    let rhs = Mat::<Complex64>::from_fn(n, 1, |i, _| b[i]);
    let lu = mat.partial_piv_lu();
    let u = lu.U();
    for k in 0..n {
        let diag = u[(k, k)].norm();
        if !diag.is_finite() || diag <= tol {
            return Err(k);
        }
    }
    let sol = Solve::solve(&lu, &rhs);
    Ok((0..n).map(|i| sol[(i, 0)]).collect())
}

/// Solves a dense real linear system `A x = b` given as rows (`Vec<Vec<f64>>` / slice of rows) via
/// `faer` partial-pivoting LU. Returns `None` if dimensions are invalid or the matrix is singular.
pub fn solve_dense_rows(a: &[Vec<f64>], b: &[f64]) -> Option<Vec<f64>> {
    let n = b.len();
    if a.len() != n || a.iter().any(|row| row.len() != n) {
        return None;
    }
    let mut flat = Vec::with_capacity(n * n);
    for row in a {
        flat.extend_from_slice(row);
    }
    solve_dense_real(&flat, b, n)
}

/// Converts Cardan Z-Y-X Euler angles `[roll, pitch, yaw]` in degrees to a unit quaternion
/// `[w, x, y, z]` (`q = qz * qy * qx`, rotating about X, then Y, then Z in the absolute frame).
pub fn euler_quat(deg: [f64; 3]) -> [f64; 4] {
    let h = |a: f64| (a.to_radians() * 0.5).sin_cos();
    let (sx, cx) = h(deg[0]);
    let (sy, cy) = h(deg[1]);
    let (sz, cz) = h(deg[2]);
    // q = qz * qy * qx (rotate about X, then Y, then Z in the absolute frame)
    let qx = [cx, sx, 0.0, 0.0];
    let qy = [cy, 0.0, sy, 0.0];
    let qz = [cz, 0.0, 0.0, sz];
    qmul(qz, qmul(qy, qx))
}

/// Hamilton product of two quaternions `[w, x, y, z]`.
#[inline]
pub fn qmul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

/// Rotates `v` by unit quaternion `q` (`[w, x, y, z]`).
#[inline]
pub fn qrot(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let r = qmul(qmul(q, [0.0, v[0], v[1], v[2]]), qconj(q));
    [r[1], r[2], r[3]]
}

/// Quaternion conjugate `[w, -x, -y, -z]` (inverse for unit quaternions).
#[inline]
pub fn qconj(q: [f64; 4]) -> [f64; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}

/// Roll, pitch, yaw (Cardan Z-Y-X) in degrees from unit quaternion `[w, x, y, z]`.
pub fn quat_euler(q: [f64; 4]) -> [f64; 3] {
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    let roll = (2.0 * (w * x + y * z)).atan2(1.0 - 2.0 * (x * x + y * y));
    let pitch = (2.0 * (w * y - z * x)).clamp(-1.0, 1.0).asin();
    let yaw = (2.0 * (w * z + x * y)).atan2(1.0 - 2.0 * (y * y + z * z));
    [roll.to_degrees(), pitch.to_degrees(), yaw.to_degrees()]
}

/// 3D vector subtraction `a - b`.
#[inline]
pub fn v3_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// 3D vector addition `a + b`.
#[inline]
pub fn v3_add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// 3D scalar multiplication `a * s`.
#[inline]
pub fn v3_scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

/// Euclidean norm `|a|` of a 3D vector.
#[inline]
pub fn v3_norm(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

/// Cross product `a × b` of two 3D vectors.
#[inline]
pub fn v3_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// Dot product `a · b` of two 3D vectors.
#[inline]
pub fn v3_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Dot product of two equally long slices, summed in index order (over the shorter one if the lengths differ).
#[inline]
pub fn dot_slices(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Smooth ramp `x² (3 - 2x)` of `x` clamped to `[0, 1]` (0 at `x <= 0`, 1 at `x >= 1`).
#[inline]
pub fn smoothstep(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Euclidean norm of a slice, `sqrt(sum x²)` accumulated in index order.
#[inline]
pub fn l2_norm(a: &[f64]) -> f64 {
    a.iter().map(|&x| x * x).sum::<f64>().sqrt()
}

/// Sorts three values into descending order with a fixed compare-and-swap network.
#[inline]
pub fn sort_desc3(v: &mut [f64; 3]) {
    if v[0] < v[1] {
        v.swap(0, 1);
    }
    if v[1] < v[2] {
        v.swap(1, 2);
    }
    if v[0] < v[1] {
        v.swap(0, 1);
    }
}

/// Product `m v` of a row-major 3x3 matrix and a 3D vector.
#[inline]
pub fn m3_mul_v(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [v3_dot(m[0], v), v3_dot(m[1], v), v3_dot(m[2], v)]
}

/// Default RGB visual palette color for index `i`.
pub fn palette(i: usize) -> [u8; 3] {
    const P: [[u8; 3]; 8] = [
        [94, 156, 236],
        [236, 132, 84],
        [120, 200, 120],
        [210, 110, 200],
        [230, 200, 80],
        [90, 200, 200],
        [200, 90, 100],
        [160, 160, 230],
    ];
    P[i % P.len()]
}

/// Points written as `"x y z; x y z; …"`.
pub fn parse_points(t: &str) -> Vec<[f64; 3]> {
    t.split(';')
        .filter_map(|s| {
            let v: Vec<f64> = s
                .split(|c: char| c == ',' || c.is_whitespace())
                .filter(|x| !x.is_empty())
                .filter_map(|x| x.parse().ok())
                .collect();
            (v.len() >= 3).then(|| [v[0], v[1], v[2]])
        })
        .collect()
}

/// Orients the triangles of closed surfaces outward: consistent winding across shared edges
/// (each edge traversed in opposite directions by its two triangles), then each connected shell
/// flipped if its enclosed volume is negative.
pub fn orient_outward(tris: &mut [[u32; 3]], x: &[[f64; 3]]) {
    let mut edges: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    for (i, t) in tris.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            edges.entry((a.min(b), a.max(b))).or_default().push(i);
        }
    }
    let has = |t: &[u32; 3], a: u32, b: u32| (0..3).any(|k| t[k] == a && t[(k + 1) % 3] == b);
    let mut shell = vec![usize::MAX; tris.len()];
    let mut nshell = 0;
    for start in 0..tris.len() {
        if shell[start] != usize::MAX {
            continue;
        }
        shell[start] = nshell;
        let mut stack = vec![start];
        while let Some(i) = stack.pop() {
            let t = tris[i];
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                for &j in &edges[&(a.min(b), a.max(b))] {
                    if j == i || shell[j] != usize::MAX {
                        continue;
                    }
                    // a consistent neighbor runs the shared edge as b → a
                    if has(&tris[j], a, b) {
                        tris[j].swap(1, 2);
                    }
                    shell[j] = nshell;
                    stack.push(j);
                }
            }
        }
        nshell += 1;
    }
    let mut vol = vec![0.0f64; nshell];
    for (i, t) in tris.iter().enumerate() {
        let (p, q, r) = (x[t[0] as usize], x[t[1] as usize], x[t[2] as usize]);
        vol[shell[i]] += p[0] * (q[1] * r[2] - q[2] * r[1]) - p[1] * (q[0] * r[2] - q[2] * r[0])
            + p[2] * (q[0] * r[1] - q[1] * r[0]);
    }
    for (i, t) in tris.iter_mut().enumerate() {
        if vol[shell[i]] < 0.0 {
            t.swap(1, 2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v3_dot_matches_the_componentwise_sum() {
        assert_eq!(v3_dot([1.0, 2.0, 3.0], [4.0, -5.0, 6.0]), 12.0);
        assert_eq!(v3_dot([0.5, 0.0, -2.0], [0.0, 7.0, 0.0]), 0.0);
        let a = [0.1, 0.2, 0.3];
        assert_eq!(v3_norm(a), v3_dot(a, a).sqrt());
    }

    #[test]
    fn dot_slices_sums_in_index_order() {
        assert_eq!(dot_slices(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]), 32.0);
        assert_eq!(dot_slices(&[], &[]), 0.0);
        assert_eq!(dot_slices(&[1.0, 2.0, 3.0], &[2.0, 2.0]), 6.0);
        let (a, b) = ([0.1, 0.2, 0.3], [0.4, 0.5, 0.6]);
        assert_eq!(dot_slices(&a, &b), v3_dot(a, b));
    }

    #[test]
    fn smoothstep_clamps_and_is_symmetric() {
        assert_eq!(smoothstep(-3.0), 0.0);
        assert_eq!(smoothstep(0.0), 0.0);
        assert_eq!(smoothstep(0.5), 0.5);
        assert_eq!(smoothstep(1.0), 1.0);
        assert_eq!(smoothstep(7.0), 1.0);
        assert!((smoothstep(0.25) + smoothstep(0.75) - 1.0).abs() < 1e-15);
    }

    #[test]
    fn l2_norm_sums_squares_in_index_order() {
        assert_eq!(l2_norm(&[3.0, 4.0]), 5.0);
        assert_eq!(l2_norm(&[]), 0.0);
        assert_eq!(l2_norm(&[1.0, 2.0, 2.0]), 3.0);
    }

    #[test]
    fn sort_desc3_orders_every_permutation() {
        let vals = [1.0, 2.0, 3.0];
        for perm in [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
            let mut v = [vals[perm[0]], vals[perm[1]], vals[perm[2]]];
            sort_desc3(&mut v);
            assert_eq!(v, [3.0, 2.0, 1.0]);
        }
        let mut ties = [2.0, 2.0, 1.0];
        sort_desc3(&mut ties);
        assert_eq!(ties, [2.0, 2.0, 1.0]);
    }

    #[test]
    fn m3_mul_v_applies_rows_to_the_vector() {
        let m = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]];
        assert_eq!(m3_mul_v(m, [1.0, 0.0, -1.0]), [-2.0, -2.0, -2.0]);
        let id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert_eq!(m3_mul_v(id, [0.3, -0.7, 5.0]), [0.3, -0.7, 5.0]);
    }
}
