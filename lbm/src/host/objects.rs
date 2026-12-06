//! Host object state, quaternion kinematics, periodic image shifts, and GPU voxelization helpers
//! (`OBJECT`, `POSE`, `F`, `docs/design/lbm_engine.md` §8).

use std::collections::HashSet;

use cubecl::prelude::*;

use crate::gpu::staging::HostStaging;
use crate::host::engine::{FaceConfig, FaceType};
use crate::kernels::voxel::{launch_voxelize_mesh_box, launch_voxelize_poly_box};

/// Tiny fixed vertex jitter preventing co-planar mesh/polygon faces and edges from aligning
/// with half-integer cell-center rays (`docs/design/lbm_engine.md` §8.1).
const JITTER: [f32; 3] = [0.00314159_f32, 0.00271828_f32, 0.00141421_f32];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quat {
    pub w: f32,
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Default for Quat {
    fn default() -> Self {
        Self {
            w: 1.0,
            x: 0.0,
            y: 0.0,
            z: 0.0,
        }
    }
}

impl Quat {
    pub fn normalized(self) -> Option<Self> {
        let n2 = (self.w as f64).powi(2)
            + (self.x as f64).powi(2)
            + (self.y as f64).powi(2)
            + (self.z as f64).powi(2);
        if !(n2 > 0.0) {
            return None;
        }
        let inv = 1.0 / n2.sqrt();
        Some(Self {
            w: (self.w as f64 * inv) as f32,
            x: (self.x as f64 * inv) as f32,
            y: (self.y as f64 * inv) as f32,
            z: (self.z as f64 * inv) as f32,
        })
    }

    pub fn mul(self, b: Self) -> Self {
        Self {
            w: self.w * b.w - self.x * b.x - self.y * b.y - self.z * b.z,
            x: self.w * b.x + self.x * b.w + self.y * b.z - self.z * b.y,
            y: self.w * b.y - self.x * b.z + self.y * b.w + self.z * b.x,
            z: self.w * b.z + self.x * b.y - self.y * b.x + self.z * b.w,
        }
    }

    pub fn exp_rot(w: [f32; 3], dt: f64) -> Self {
        let wl = ((w[0] as f64).powi(2) + (w[1] as f64).powi(2) + (w[2] as f64).powi(2)).sqrt();
        if wl == 0.0 || dt == 0.0 {
            return Self::default();
        }
        let half = 0.5 * wl * dt;
        let s = half.sin() / wl;
        Self {
            w: half.cos() as f32,
            x: (w[0] as f64 * s) as f32,
            y: (w[1] as f64 * s) as f32,
            z: (w[2] as f64 * s) as f32,
        }
    }

    pub fn rotate_vec(self, v: [f32; 3]) -> [f32; 3] {
        let u = [self.x, self.y, self.z];
        let t = scale3(cross3(u, v), 2.0);
        add3(add3(v, scale3(t, self.w)), cross3(u, t))
    }
}

#[inline]
pub fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub fn is_zero3(v: [f32; 3]) -> bool {
    v[0] == 0.0 && v[1] == 0.0 && v[2] == 0.0
}

#[derive(Clone, Debug)]
pub struct Placement {
    pub c: [f32; 3],
    pub q: Quat,
    pub v: [f32; 3],
    pub w: [f32; 3],
    pub pmin: [f32; 3],
    pub pmax: [f32; 3],
}

impl Placement {
    pub fn moving(&self) -> bool {
        !is_zero3(self.v) || !is_zero3(self.w)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectGeomKind {
    Mesh,
    Poly,
}

#[derive(Clone, Debug)]
pub struct LbmObject {
    pub id: u16,
    pub kind: ObjectGeomKind,
    pub marker: u8,
    pub geom: Vec<f32>,
    pub posed: bool,
    pub c0: [f32; 3],
    pub q0: Quat,
    pub v: [f32; 3],
    pub w: [f32; 3],
    pub t_pose: u64,
    pub vox: Option<Placement>,
    pub cells: Vec<u32>,
    pub force_cells: Vec<u32>,
    pub s_f: [f64; 3],
    pub s_t: [f64; 3],
    pub n_f: u64,
    pub f_p: [f64; 3],
    pub f_l: [f64; 3],
    pub last_f: [f32; 3],
    pub last_tq: [f32; 3],
}

impl LbmObject {
    pub fn new(id: u16, kind: ObjectGeomKind, marker: u8, geom: Vec<f32>) -> Self {
        Self {
            id,
            kind,
            marker,
            geom,
            posed: false,
            c0: [0.0; 3],
            q0: Quat::default(),
            v: [0.0; 3],
            w: [0.0; 3],
            t_pose: 0,
            vox: None,
            cells: Vec::new(),
            force_cells: Vec::new(),
            s_f: [0.0; 3],
            s_t: [0.0; 3],
            n_f: 0,
            f_p: [0.0; 3],
            f_l: [0.0; 3],
            last_f: [0.0; 3],
            last_tq: [0.0; 3],
        }
    }

    pub fn moving(&self) -> bool {
        !is_zero3(self.v) || !is_zero3(self.w)
    }

    pub fn vox_moving(&self) -> bool {
        self.vox.as_ref().is_some_and(Placement::moving)
    }

    pub fn pose_at(&self, t: u64) -> ([f32; 3], Quat) {
        let dt = t.saturating_sub(self.t_pose) as f64;
        let c = [
            (self.c0[0] as f64 + (self.v[0] as f64) * dt) as f32,
            (self.c0[1] as f64 + (self.v[1] as f64) * dt) as f32,
            (self.c0[2] as f64 + (self.v[2] as f64) * dt) as f32,
        ];
        let q = Quat::exp_rot(self.w, dt)
            .mul(self.q0)
            .normalized()
            .unwrap_or_default();
        (c, q)
    }
}

/// Transformed, jittered object geometry in global protocol cell coordinates.
pub enum WorldGeom {
    Tris(Vec<f32>),
    Poly(Vec<f32>),
}

pub fn build_world_geom(obj: &LbmObject, c: [f32; 3], q: Quat) -> (WorldGeom, [f32; 3], [f32; 3]) {
    let mut pmin = [f32::INFINITY; 3];
    let mut pmax = [f32::NEG_INFINITY; 3];

    match obj.kind {
        ObjectGeomKind::Mesh => {
            let mut out = Vec::with_capacity(obj.geom.len());
            for v in obj.geom.chunks_exact(3) {
                let r = q.rotate_vec([v[0], v[1], v[2]]);
                let p = [
                    c[0] + r[0] + JITTER[0],
                    c[1] + r[1] + JITTER[1],
                    c[2] + r[2] + JITTER[2],
                ];
                for a in 0..3 {
                    pmin[a] = pmin[a].min(p[a]);
                    pmax[a] = pmax[a].max(p[a]);
                }
                out.extend_from_slice(&p);
            }
            (WorldGeom::Tris(out), pmin, pmax)
        }
        ObjectGeomKind::Poly => {
            let mut out = Vec::with_capacity(obj.geom.len());
            for v in obj.geom.chunks_exact(2) {
                let r = q.rotate_vec([v[0], v[1], 0.0]);
                let p = [c[0] + r[0] + JITTER[0], c[1] + r[1] + JITTER[1]];
                for a in 0..2 {
                    pmin[a] = pmin[a].min(p[a]);
                    pmax[a] = pmax[a].max(p[a]);
                }
                out.extend_from_slice(&p);
            }
            pmin[2] = 0.0;
            pmax[2] = 1.0;
            (WorldGeom::Poly(out), pmin, pmax)
        }
    }
}

#[inline]
pub fn periodic_axis(faces: &[FaceConfig; 6], nz: u32, a: usize) -> bool {
    let dim = if nz == 1 { 2 } else { 3 };
    a < dim && faces[2 * a].kind == FaceType::Periodic && faces[2 * a + 1].kind == FaceType::Periodic
}

#[inline]
pub fn on_closed_face(faces: &[FaceConfig; 6], nx: u32, ny: u32, nz: u32, x: u32, y: u32, z: u32) -> bool {
    if !periodic_axis(faces, nz, 0) && (x == 0 || x == nx - 1) {
        return true;
    }
    if !periodic_axis(faces, nz, 1) && (y == 0 || y == ny - 1) {
        return true;
    }
    nz > 1 && !periodic_axis(faces, nz, 2) && (z == 0 || z == nz - 1)
}

#[inline]
pub fn arm(
    faces: &[FaceConfig; 6],
    nx: u32,
    ny: u32,
    nz: u32,
    x: u32,
    y: u32,
    z: u32,
    c: [f32; 3],
) -> [f64; 3] {
    let mut r = [
        (x as f64) + 0.5 - (c[0] as f64),
        (y as f64) + 0.5 - (c[1] as f64),
        (if nz == 1 { 0.5 } else { (z as f64) + 0.5 }) - (c[2] as f64),
    ];
    let dims = [nx as f64, ny as f64, nz as f64];
    let dim = if nz == 1 { 2 } else { 3 };
    for a in 0..dim {
        if periodic_axis(faces, nz, a) {
            r[a] -= dims[a] * (r[a] / dims[a]).round();
        }
    }
    r
}

#[inline]
pub fn wall_velocity_at(
    faces: &[FaceConfig; 6],
    nx: u32,
    ny: u32,
    nz: u32,
    x: u32,
    y: u32,
    z: u32,
    c: [f32; 3],
    v: [f32; 3],
    w: [f32; 3],
) -> [f32; 3] {
    if is_zero3(v) && is_zero3(w) {
        return [0.0; 3];
    }
    let r = arm(faces, nx, ny, nz, x, y, z, c);
    let u = [
        v[0] as f64 + (w[1] as f64) * r[2] - (w[2] as f64) * r[1],
        v[1] as f64 + (w[2] as f64) * r[0] - (w[0] as f64) * r[2],
        v[2] as f64 + (w[0] as f64) * r[1] - (w[1] as f64) * r[0],
    ];
    [
        u[0] as f32,
        u[1] as f32,
        if nz == 1 { 0.0 } else { u[2] as f32 },
    ]
}

#[inline]
pub fn cell_at(
    faces: &[FaceConfig; 6],
    nx: u32,
    ny: u32,
    nz: u32,
    x: i64,
    y: i64,
    z: i64,
) -> Option<u32> {
    let mut c = [x, y, z];
    let dims = [nx as i64, ny as i64, nz as i64];
    for a in 0..3 {
        if c[a] >= 0 && c[a] < dims[a] {
            continue;
        }
        if !periodic_axis(faces, nz, a) {
            return None;
        }
        c[a] = c[a].rem_euclid(dims[a]);
    }
    Some(((c[2] * dims[1] + c[1]) * dims[0] + c[0]) as u32)
}

#[inline]
pub fn coords(n: u32, nx: u32, ny: u32) -> (u32, u32, u32) {
    let nxy = (nx as u64) * (ny as u64);
    let nu = n as u64;
    let z = (nu / nxy) as u32;
    let rem = nu % nxy;
    let y = (rem / (nx as u64)) as u32;
    let x = (rem % (nx as u64)) as u32;
    (x, y, z)
}

pub fn image_shifts(
    faces: &[FaceConfig; 6],
    nx: u32,
    ny: u32,
    nz: u32,
    pmin: [f32; 3],
    pmax: [f32; 3],
) -> Vec<[f32; 3]> {
    let mut sh = vec![[0.0_f32; 3]];
    let dims = [nx as f64, ny as f64, nz as f64];
    let dim = if nz == 1 { 2 } else { 3 };
    for a in 0..dim {
        if !periodic_axis(faces, nz, a) {
            continue;
        }
        let n_len = dims[a];
        let k0 = ((-pmax[a] as f64 - 4.0) / n_len).ceil() as i32;
        let k1 = ((n_len - pmin[a] as f64 + 4.0) / n_len).floor() as i32;
        let mut next = Vec::new();
        for t0 in &sh {
            for k in k0..=k1 {
                let mut t = *t0;
                t[a] += (k as f64 * n_len) as f32;
                next.push(t);
            }
        }
        sh = next;
    }
    sh
}

/// Half-open cell box `[box_min, box_max)` whose cell centers `(x+0.5, y+0.5, z+0.5)` lie within
/// `[pmin - margin, pmax + margin]`. Returns `None` if empty.
pub fn box_of_protocol(
    nx: u32,
    ny: u32,
    nz: u32,
    pmin: [f32; 3],
    pmax: [f32; 3],
    margin: i32,
) -> Option<([u32; 3], [u32; 3])> {
    let dims = [nx, ny, nz];
    let mut bmin = [0_u32; 3];
    let mut bmax = [0_u32; 3];
    let dim = if nz == 1 { 2 } else { 3 };
    for a in 0..dim {
        let lo = (pmin[a] as f64 - margin as f64 - 0.5).ceil().max(0.0);
        let hi_incl = (pmax[a] as f64 + margin as f64 - 0.5)
            .floor()
            .min((dims[a] - 1) as f64);
        if lo > hi_incl {
            return None;
        }
        bmin[a] = lo as u32;
        bmax[a] = (hi_incl as u32) + 1;
    }
    if nz == 1 {
        bmin[2] = 0;
        bmax[2] = 1;
    }
    Some((bmin, bmax))
}

/// Collects deduplicated global cell indices within `margin` of `[pmin, pmax]` across periodic
/// image shifts.
pub fn image_box_cells(
    faces: &[FaceConfig; 6],
    nx: u32,
    ny: u32,
    nz: u32,
    pmin: [f32; 3],
    pmax: [f32; 3],
    margin: i32,
) -> Vec<u32> {
    let mut seen = HashSet::new();
    let mut cl = Vec::new();
    let nxy = (nx as usize) * (ny as usize);
    let nxu = nx as usize;
    for sh in image_shifts(faces, nx, ny, nz, pmin, pmax) {
        let Some((bmin, bmax)) = box_of_protocol(nx, ny, nz, add3(pmin, sh), add3(pmax, sh), margin)
        else {
            continue;
        };
        for z in (bmin[2] as usize)..(bmax[2] as usize) {
            for y in (bmin[1] as usize)..(bmax[1] as usize) {
                for x in (bmin[0] as usize)..(bmax[0] as usize) {
                    let n = (z * nxy + y * nxu + x) as u32;
                    if seen.insert(n) {
                        cl.push(n);
                    }
                }
            }
        }
    }
    cl
}

/// Runs the GPU voxelizer across every periodic image shift and returns the deduplicated set of
/// global cell indices inside the object.
pub fn voxelize_inside_cells(
    client: &Client,
    faces: &[FaceConfig; 6],
    nx: u32,
    ny: u32,
    nz: u32,
    geom: &WorldGeom,
    pmin: [f32; 3],
    pmax: [f32; 3],
) -> Result<HashSet<u32>, String> {
    let mut inside = HashSet::new();
    let nxy = (nx as usize) * (ny as usize);
    let nxu = nx as usize;

    for sh in image_shifts(faces, nx, ny, nz, pmin, pmax) {
        let Some((bmin, bmax)) = box_of_protocol(nx, ny, nz, add3(pmin, sh), add3(pmax, sh), 1)
        else {
            continue;
        };
        let bx = (bmax[0] - bmin[0]) as usize;
        let by = (bmax[1] - bmin[1]) as usize;
        let bz = (bmax[2] - bmin[2]) as usize;
        let mask_len = bx * by * bz;
        if mask_len == 0 {
            continue;
        }
        let zeros = vec![0_u32; mask_len];
        let mask_handle = HostStaging::upload_slice(client, &zeros);

        match geom {
            WorldGeom::Tris(tris) => {
                let mut shifted = Vec::with_capacity(tris.len());
                for p in tris.chunks_exact(3) {
                    shifted.push(p[0] + sh[0]);
                    shifted.push(p[1] + sh[1]);
                    shifted.push(p[2] + sh[2]);
                }
                let n_tris = (shifted.len() / 9) as u32;
                let tri_handle = HostStaging::upload_slice(client, &shifted);
                launch_voxelize_mesh_box(
                    client,
                    nx,
                    ny,
                    nz,
                    bmin,
                    bmax,
                    &tri_handle,
                    n_tris,
                    &mask_handle,
                );
            }
            WorldGeom::Poly(verts) => {
                let mut shifted = Vec::with_capacity(verts.len());
                for p in verts.chunks_exact(2) {
                    shifted.push(p[0] + sh[0]);
                    shifted.push(p[1] + sh[1]);
                }
                let n_verts = (shifted.len() / 2) as u32;
                let vert_handle = HostStaging::upload_slice(client, &shifted);
                launch_voxelize_poly_box(
                    client,
                    nx,
                    ny,
                    [bmin[0], bmin[1]],
                    [bmax[0], bmax[1]],
                    &vert_handle,
                    n_verts,
                    &mask_handle,
                );
            }
        }

        HostStaging::sync(client)?;
        let mask: Vec<u32> = HostStaging::read_typed(client, mask_handle)?;
        for dz in 0..bz {
            let z = bmin[2] as usize + dz;
            for dy in 0..by {
                let y = bmin[1] as usize + dy;
                for dx in 0..bx {
                    let x = bmin[0] as usize + dx;
                    let m_idx = (dz * by + dy) * bx + dx;
                    if mask[m_idx] != 0 {
                        inside.insert((z * nxy + y * nxu + x) as u32);
                    }
                }
            }
        }
    }

    Ok(inside)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arm_wraps_across_periodic_axes() {
        let mut faces = [FaceConfig::default(); 6];
        faces[2].kind = FaceType::Wall;
        faces[3].kind = FaceType::Wall;
        // x periodic (len 32), y wall (len 16)
        let r = arm(&faces, 32, 16, 1, 31, 4, 0, [1.0, 4.5, 0.5]);
        assert!((r[0] - (-1.5)).abs() < 1e-12);
        assert!((r[1] - 0.0).abs() < 1e-12);
    }

    #[test]
    fn quat_exp_rot_90deg_z() {
        let q = Quat::exp_rot([0.0, 0.0, std::f32::consts::FRAC_PI_2], 1.0);
        let v = q.rotate_vec([1.0, 0.0, 0.0]);
        assert!(v[0].abs() < 1e-5);
        assert!((v[1] - 1.0).abs() < 1e-5);
    }
}
