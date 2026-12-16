//! Pure 3D math, quaternion, mesh orientation, and parsing kernel helpers.
//!
//! Pure `kernel` layer: zero dependencies on other `omp-core` modules.

use std::collections::HashMap;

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
pub fn qmul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

/// Rotates `v` by unit quaternion `q` (`[w, x, y, z]`).
pub fn qrot(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let r = qmul(qmul(q, [0.0, v[0], v[1], v[2]]), qconj(q));
    [r[1], r[2], r[3]]
}

/// Quaternion conjugate `[w, -x, -y, -z]` (inverse for unit quaternions).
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
pub fn v3_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// 3D vector addition `a + b`.
pub fn v3_add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// 3D scalar multiplication `a * s`.
pub fn v3_scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

/// Euclidean norm `|a|` of a 3D vector.
pub fn v3_norm(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

/// Cross product `a × b` of two 3D vectors.
pub fn v3_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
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
