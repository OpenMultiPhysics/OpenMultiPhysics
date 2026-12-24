//! Host object state, quaternion kinematics, periodic image shifts, and GPU voxelization helpers
//! (`OBJECT`, `POSE`, `F`).

use std::collections::HashSet;

use cubecl::prelude::*;

use crate::flags::is_fluid_or_moving;
use crate::gpu::staging::HostStaging;
use crate::host::engine::{FaceConfig, FaceType};
use crate::kernels::voxel::{IBB_Q_MIN, launch_rasterize_mesh_to_cells, launch_rasterize_poly_to_cells};
use crate::lattice::LatticeKind;

/// Tiny fixed vertex jitter preventing co-planar mesh/polygon faces and edges from aligning
/// with half-integer cell-center rays (voxelization only; wall distances use the exact geometry).
const JITTER: [f32; 3] = [0.00314159_f32, 0.00271828_f32, 0.00141421_f32];

/// Parameter tolerance of a regular link intersection (`t in [-T, 1 + T]`, then clamped to `[0, 1]`).
const RAY_T_TIGHT: f64 = 1.0e-6;
/// Widened parameter window for a fluid-solid pair whose exact surface crossing lies just outside the
/// link because the voxelization used the jittered geometry: a node within `|JITTER|` (0.0045 cells) of
/// the surface can be voxelized on the other side of the exact surface. Larger than `|JITTER|` with room
/// for FP32 vertex rounding, small against a cell.
const RAY_T_WIDE: f64 = 0.01;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quat {
    pub w: f32,
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Default for Quat {
    fn default() -> Self {
        Self { w: 1.0, x: 0.0, y: 0.0, z: 0.0 }
    }
}

impl Quat {
    pub fn normalized(self) -> Option<Self> {
        let n2 = (self.w as f64).powi(2) + (self.x as f64).powi(2) + (self.y as f64).powi(2) + (self.z as f64).powi(2);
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
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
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

/// Packed sub-grid curved-wall link connecting a fluid cell to an adjacent object solid cell
/// along discrete velocity `dir = dir_and_flag & 0xFF` (`fluid_cell -> solid_cell`).
///
/// Bit `0x100` in `dir_and_flag` flags an active geometric surface intersection; `q` stores the
/// normalized wall distance in `[IBB_Q_MIN, 1]` (`0.5` when no intersection was found).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct CurvedWallLink {
    pub fluid_cell: u32,
    pub solid_cell: u32,
    pub dir_and_flag: u32,
    pub q: f32,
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
    pub ibb_links: Vec<CurvedWallLink>,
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
            ibb_links: Vec::new(),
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
        let q = Quat::exp_rot(self.w, dt).mul(self.q0).normalized().unwrap_or_default();
        (c, q)
    }
}

/// Transformed, jittered object geometry in global protocol cell coordinates.
pub enum WorldGeom {
    Tris(Vec<f32>),
    Poly(Vec<f32>),
}

pub fn build_world_geom(obj: &LbmObject, c: [f32; 3], q: Quat) -> (WorldGeom, [f32; 3], [f32; 3]) {
    build_world_geom_impl(obj, c, q, true)
}

/// Exact (un-jittered) object geometry in global protocol cell coordinates for geometric ray-surface
/// intersections (curved-wall Bouzidi IBB), keeping parity jitter strictly on voxel rasterization.
pub fn build_world_geom_exact(obj: &LbmObject, c: [f32; 3], q: Quat) -> (WorldGeom, [f32; 3], [f32; 3]) {
    build_world_geom_impl(obj, c, q, false)
}

fn build_world_geom_impl(obj: &LbmObject, c: [f32; 3], q: Quat, apply_jitter: bool) -> (WorldGeom, [f32; 3], [f32; 3]) {
    let mut pmin = [f32::INFINITY; 3];
    let mut pmax = [f32::NEG_INFINITY; 3];
    let jit = if apply_jitter { JITTER } else { [0.0; 3] };

    match obj.kind {
        ObjectGeomKind::Mesh => {
            let mut out = Vec::with_capacity(obj.geom.len());
            for v in obj.geom.chunks_exact(3) {
                let r = q.rotate_vec([v[0], v[1], v[2]]);
                let p = [c[0] + r[0] + jit[0], c[1] + r[1] + jit[1], c[2] + r[2] + jit[2]];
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
                let p = [c[0] + r[0] + jit[0], c[1] + r[1] + jit[1]];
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

/// Per axis, `-1` / `+1` when cell `(x, y, z)` lies in the layer of a `slip` face on the low / high side of that
/// axis, else `0`.
pub fn slip_layer_sides(faces: &[FaceConfig; 6], nx: u32, ny: u32, nz: u32, x: u32, y: u32, z: u32) -> [i32; 3] {
    let dims = [nx, ny, nz];
    let p = [x, y, z];
    let n_axes = if nz == 1 { 2 } else { 3 };
    let mut out = [0; 3];
    for a in 0..n_axes {
        if dims[a] < 3 || periodic_axis(faces, nz, a) {
            continue;
        }
        if p[a] == 0 && faces[2 * a].kind == FaceType::Slip {
            out[a] = -1;
        } else if p[a] == dims[a] - 1 && faces[2 * a + 1].kind == FaceType::Slip {
            out[a] = 1;
        }
    }
    out
}

/// Adds to the cells `inside` of an object their mirror images in the layers of the `slip` faces: the layer cell
/// next to an object cell across a slip face (and, at an edge or a corner of slip faces, the images across two or
/// three of them). In the mirrored problem the object continues there, so the fluid next to the face meets it as
/// across the symmetry plane. Layer cells that also lie on a closed face (a corner with a `wall` face) are left out.
pub fn add_slip_images(faces: &[FaceConfig; 6], nx: u32, ny: u32, nz: u32, inside: &mut HashSet<u32>) {
    let dims = [nx, ny, nz];
    let n_axes = if nz == 1 { 2 } else { 3 };
    let mut toward = [[false; 2]; 3];
    for a in 0..n_axes {
        if dims[a] >= 3 && !periodic_axis(faces, nz, a) {
            toward[a] = [faces[2 * a].kind == FaceType::Slip, faces[2 * a + 1].kind == FaceType::Slip];
        }
    }
    if !toward.iter().any(|t| t[0] || t[1]) {
        return;
    }
    let (sx, sy) = (nx as usize, ny as usize);
    let mut images = Vec::new();
    for &n in inside.iter() {
        let (x, y, z) = coords(n, nx, ny);
        let p = [x, y, z];
        // per axis, the offset toward an adjacent slip layer (0: none)
        let mut off = [0_i64; 3];
        for a in 0..n_axes {
            if toward[a][0] && p[a] == 1 {
                off[a] = -1;
            } else if toward[a][1] && p[a] == dims[a] - 2 {
                off[a] = 1;
            }
        }
        if off == [0; 3] {
            continue;
        }
        for mask in 1..8_usize {
            if (0..3).any(|a| mask & (1 << a) != 0 && off[a] == 0) {
                continue;
            }
            let q: [u32; 3] =
                std::array::from_fn(|a| if mask & (1 << a) != 0 { (p[a] as i64 + off[a]) as u32 } else { p[a] });
            if on_closed_face(faces, nx, ny, nz, q[0], q[1], q[2]) {
                continue;
            }
            images.push(((q[2] as usize * sy + q[1] as usize) * sx + q[0] as usize) as u32);
        }
    }
    inside.extend(images);
}

#[inline]
pub fn on_closed_face(faces: &[FaceConfig; 6], nx: u32, ny: u32, nz: u32, x: u32, y: u32, z: u32) -> bool {
    // an object cell in the layer of a slip face takes the populations of the fluid next to it, and the force
    // they carry (the specular images of links into the object across the face)
    let closed = |a: usize, v: u32, n: u32| {
        let side = if v == 0 {
            2 * a
        } else if v == n - 1 {
            2 * a + 1
        } else {
            return false;
        };
        !periodic_axis(faces, nz, a) && faces[side].kind != FaceType::Slip
    };
    closed(0, x, nx) || closed(1, y, ny) || (nz > 1 && closed(2, z, nz))
}

#[inline]
pub fn arm(faces: &[FaceConfig; 6], nx: u32, ny: u32, nz: u32, x: u32, y: u32, z: u32, c: [f32; 3]) -> [f64; 3] {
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
    let sides = slip_layer_sides(faces, nx, ny, nz, x, y, z);
    if sides != [0; 3] {
        // a cell in a slip layer moves as the mirror image of the cell across the face
        let m = [x, y, z];
        let m: [u32; 3] = std::array::from_fn(|a| (m[a] as i64 - sides[a] as i64) as u32);
        let u = wall_velocity_at(faces, nx, ny, nz, m[0], m[1], m[2], c, v, w);
        return std::array::from_fn(|a| if sides[a] != 0 { -u[a] } else { u[a] });
    }
    let r = arm(faces, nx, ny, nz, x, y, z, c);
    let u = [
        v[0] as f64 + (w[1] as f64) * r[2] - (w[2] as f64) * r[1],
        v[1] as f64 + (w[2] as f64) * r[0] - (w[0] as f64) * r[2],
        v[2] as f64 + (w[0] as f64) * r[1] - (w[1] as f64) * r[0],
    ];
    [u[0] as f32, u[1] as f32, if nz == 1 { 0.0 } else { u[2] as f32 }]
}

#[inline]
pub fn cell_at(faces: &[FaceConfig; 6], nx: u32, ny: u32, nz: u32, x: i64, y: i64, z: i64) -> Option<u32> {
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
        let hi_incl = (pmax[a] as f64 + margin as f64 - 0.5).floor().min((dims[a] - 1) as f64);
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
        let Some((bmin, bmax)) = box_of_protocol(nx, ny, nz, add3(pmin, sh), add3(pmax, sh), margin) else {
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
pub fn rasterize_inside_cells(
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
        let Some((bmin, bmax)) = box_of_protocol(nx, ny, nz, add3(pmin, sh), add3(pmax, sh), 1) else {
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
                launch_rasterize_mesh_to_cells(client, nx, ny, nz, bmin, bmax, &tri_handle, n_tris, &mask_handle);
            }
            WorldGeom::Poly(verts) => {
                let mut shifted = Vec::with_capacity(verts.len());
                for p in verts.chunks_exact(2) {
                    shifted.push(p[0] + sh[0]);
                    shifted.push(p[1] + sh[1]);
                }
                let n_verts = (shifted.len() / 2) as u32;
                let vert_handle = HostStaging::upload_slice(client, &shifted);
                launch_rasterize_poly_to_cells(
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
    add_slip_images(faces, nx, ny, nz, &mut inside);

    Ok(inside)
}

#[inline]
fn dot64(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// Möller–Trumbore ray-triangle intersection returning the unclamped `t in [-tol, 1 + tol]` along
/// `o + t * d`.
#[inline]
fn ray_tri_hit_t(o: [f64; 3], d: [f64; 3], v0: [f64; 3], v1: [f64; 3], v2: [f64; 3], tol: f64) -> Option<f64> {
    let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
    let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
    let h = cross64(d, e2);
    let a = dot64(e1, h);
    if a.abs() < 1.0e-12 {
        return None;
    }
    let f = 1.0 / a;
    let s = [o[0] - v0[0], o[1] - v0[1], o[2] - v0[2]];
    let u = f * dot64(s, h);
    if !(-1.0e-7..=1.0 + 1.0e-7).contains(&u) {
        return None;
    }
    let q = cross64(s, e1);
    let v = f * dot64(d, q);
    if v < -1.0e-7 || u + v > 1.0 + 1.0e-7 {
        return None;
    }
    let t = f * dot64(e2, q);
    (-tol..=1.0 + tol).contains(&t).then_some(t)
}

/// 2D ray-segment intersection returning the unclamped `t in [-tol, 1 + tol]` along `o + t * d`.
#[inline]
fn ray_seg_hit_t(o: [f64; 2], d: [f64; 2], a: [f64; 2], b: [f64; 2], tol: f64) -> Option<f64> {
    let ex = b[0] - a[0];
    let ey = b[1] - a[1];
    let det = ex * d[1] - ey * d[0];
    if det.abs() < 1.0e-12 {
        return None;
    }
    let aox = a[0] - o[0];
    let aoy = a[1] - o[1];
    let inv_det = 1.0 / det;
    let t = (ex * aoy - ey * aox) * inv_det;
    let s = (d[0] * aoy - d[1] * aox) * inv_det;
    ((-1.0e-7..=1.0 + 1.0e-7).contains(&s) && (-tol..=1.0 + tol).contains(&t)).then_some(t)
}

/// Best crossing of a link among the candidate parameters `t` (each within `[-RAY_T_WIDE, 1 + RAY_T_WIDE]`):
/// the smallest `t` inside `[-RAY_T_TIGHT, 1 + RAY_T_TIGHT]` (the wall nearest the fluid cell), otherwise the
/// crossing nearest the link (voxelized and exact surface on different sides of a node).
#[derive(Default)]
struct LinkHit {
    inside: Option<f64>,
    near: Option<(f64, f64)>,
}

impl LinkHit {
    #[inline]
    fn add(&mut self, t: f64) {
        if (-RAY_T_TIGHT..=1.0 + RAY_T_TIGHT).contains(&t) {
            if self.inside.is_none_or(|cur| t < cur) {
                self.inside = Some(t);
            }
        } else {
            let dist = if t < 0.0 { -t } else { t - 1.0 };
            if self.near.is_none_or(|(d, _)| dist < d) {
                self.near = Some((dist, t));
            }
        }
    }

    /// `(flag bit, q)`: `q` in `[IBB_Q_MIN, 1]` with bit `0x100` for a crossing, `(0, 0.5)` without one.
    #[inline]
    fn q(&self) -> (u32, f32) {
        match self.inside.or(self.near.map(|(_, t)| t)) {
            Some(t) => (0x100_u32, (t.clamp(0.0, 1.0) as f32).clamp(IBB_Q_MIN, 1.0_f32)),
            None => (0, 0.5_f32),
        }
    }
}

struct SpatialBins {
    lo: [f64; 3],
    inv_step: [f64; 3],
    dims: [usize; 3],
    offsets: Vec<u32>,
    prims: Vec<u32>,
}

impl SpatialBins {
    fn build(aabbs: &[([f64; 3], [f64; 3])], is_2d: bool) -> Self {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for &(a, b) in aabbs {
            for k in 0..3 {
                lo[k] = lo[k].min(a[k]);
                hi[k] = hi[k].max(b[k]);
            }
        }
        let max_axis = if is_2d { 32_usize } else { 24_usize };
        let mut dims = [1_usize; 3];
        let mut inv_step = [0.0_f64; 3];
        for k in 0..(if is_2d { 2 } else { 3 }) {
            let span = (hi[k] - lo[k]).max(1.0e-6);
            let n = (span.ceil() as usize).clamp(1, max_axis);
            dims[k] = n;
            inv_step[k] = (n as f64) / span;
        }
        let n_bins = dims[0] * dims[1] * dims[2];
        let mut counts = vec![0_u32; n_bins];
        for &(a, b) in aabbs {
            let (i0, i1) = Self::range(a[0], b[0], lo[0], inv_step[0], dims[0]);
            let (j0, j1) = Self::range(a[1], b[1], lo[1], inv_step[1], dims[1]);
            let (k0, k1) = if is_2d { (0, 0) } else { Self::range(a[2], b[2], lo[2], inv_step[2], dims[2]) };
            for kk in k0..=k1 {
                for jj in j0..=j1 {
                    let row = (kk * dims[1] + jj) * dims[0];
                    for ii in i0..=i1 {
                        counts[row + ii] += 1;
                    }
                }
            }
        }
        let mut offsets = vec![0_u32; n_bins + 1];
        for i in 0..n_bins {
            offsets[i + 1] = offsets[i] + counts[i];
        }
        let mut cursor = offsets[..n_bins].to_vec();
        let mut prims = vec![0_u32; offsets[n_bins] as usize];
        for (p_idx, &(a, b)) in aabbs.iter().enumerate() {
            let (i0, i1) = Self::range(a[0], b[0], lo[0], inv_step[0], dims[0]);
            let (j0, j1) = Self::range(a[1], b[1], lo[1], inv_step[1], dims[1]);
            let (k0, k1) = if is_2d { (0, 0) } else { Self::range(a[2], b[2], lo[2], inv_step[2], dims[2]) };
            for kk in k0..=k1 {
                for jj in j0..=j1 {
                    let row = (kk * dims[1] + jj) * dims[0];
                    for ii in i0..=i1 {
                        let dst = &mut cursor[row + ii];
                        prims[*dst as usize] = p_idx as u32;
                        *dst += 1;
                    }
                }
            }
        }
        Self { lo, inv_step, dims, offsets, prims }
    }

    #[inline]
    fn range(a: f64, b: f64, lo: f64, inv_step: f64, dim: usize) -> (usize, usize) {
        if dim <= 1 {
            return (0, 0);
        }
        let max_i = (dim - 1) as isize;
        let i0 = ((a - lo) * inv_step).floor() as isize;
        let i1 = ((b - lo) * inv_step).floor() as isize;
        (i0.clamp(0, max_i) as usize, i1.clamp(0, max_i) as usize)
    }

    fn visit(&self, a: [f64; 3], b: [f64; 3], is_2d: bool, mut f: impl FnMut(usize)) {
        let (i0, i1) = Self::range(a[0], b[0], self.lo[0], self.inv_step[0], self.dims[0]);
        let (j0, j1) = Self::range(a[1], b[1], self.lo[1], self.inv_step[1], self.dims[1]);
        let (k0, k1) =
            if is_2d { (0, 0) } else { Self::range(a[2], b[2], self.lo[2], self.inv_step[2], self.dims[2]) };
        for kk in k0..=k1 {
            for jj in j0..=j1 {
                let row = (kk * self.dims[1] + jj) * self.dims[0];
                for ii in i0..=i1 {
                    let bin = row + ii;
                    let s = self.offsets[bin] as usize;
                    let e = self.offsets[bin + 1] as usize;
                    for &p in &self.prims[s..e] {
                        f(p as usize);
                    }
                }
            }
        }
    }
}

/// `(flag bit, q)` of the link from the fluid-cell centre `o` along `d`, with `probe(o, d)` the crossings of the
/// exact surface along `o + t d`. Without a crossing in or just beyond the link, a node that the voxelization put
/// on the other side of the exact surface is recognised exactly: the jittered geometry classifies a point `p` as
/// the exact geometry classifies `p - JITTER`, so the node is misclassified when the segment from `p` to
/// `p - JITTER` crosses the exact surface. The wall then lies within `|JITTER|` of that node: `q = 1` at a solid
/// node outside the surface (along a link nearly tangent to the surface the crossing can lie far beyond the
/// node), `q = IBB_Q_MIN` at a fluid node inside it.
fn link_q(probe: &impl Fn([f64; 3], [f64; 3]) -> LinkHit, o: [f64; 3], d: [f64; 3], two_d: bool) -> (u32, f32) {
    let hit = probe(o, d);
    if hit.inside.is_some() || hit.near.is_some() {
        return hit.q();
    }
    let j = [-(JITTER[0] as f64), -(JITTER[1] as f64), if two_d { 0.0 } else { -(JITTER[2] as f64) }];
    let solid = [o[0] + d[0], o[1] + d[1], o[2] + d[2]];
    if probe(solid, j).inside.is_some() {
        return (0x100_u32, 1.0_f32);
    }
    if probe(o, j).inside.is_some() {
        return (0x100_u32, IBB_Q_MIN);
    }
    (0, 0.5_f32)
}

/// Computes exact sub-grid curved-wall links `(fluid_cell, solid_cell, dir_and_flag, q)` for all
/// fluid cells adjacent to `obj_cells` along lattice links `1..Q` (Möller–Trumbore ray-triangle
/// intersection in 3D, segment-ray intersection in 2D).
///
/// Each returned link points from `fluid_cell` toward `solid_cell` along `dir = dir_and_flag & 0xFF`.
/// Bit `0x100` marks a valid geometric hit, with `q` clamped to `[IBB_Q_MIN, 1]`. A pair whose exact crossing
/// lies just outside the link (within `RAY_T_WIDE`, the voxelization used the jittered geometry) takes that
/// crossing, clamped (`q = 1` for a node voxelized solid just outside the surface, `IBB_Q_MIN` for a fluid
/// node just inside it); pairs without any crossing fall back to `q = 0.5` with bit `0x100` clear.
pub fn compute_object_ibb_links(
    faces: &[FaceConfig; 6],
    nx: u32,
    ny: u32,
    nz: u32,
    lattice: LatticeKind,
    geom: &WorldGeom,
    pmin: [f32; 3],
    pmax: [f32; 3],
    obj_cells: &[u32],
    host_flags: &[u32],
) -> Vec<CurvedWallLink> {
    if obj_cells.is_empty() {
        return Vec::new();
    }
    let vels = lattice.velocities();
    let shifts = image_shifts(faces, nx, ny, nz, pmin, pmax);
    let mut links = Vec::new();

    // Collect candidate links touching fluid cells first so interiors incur zero ray work.
    let mut raw_links: Vec<(u32, u32, u32, [f64; 3], [f64; 3])> = Vec::new();
    for &s_cell in obj_cells {
        let (sx, sy, sz) = coords(s_cell, nx, ny);
        for (dir_i, c) in vels.iter().enumerate().skip(1) {
            let Some(xf_cell) = cell_at(
                faces,
                nx,
                ny,
                nz,
                sx as i64 - c[0] as i64,
                sy as i64 - c[1] as i64,
                sz as i64 - c[2] as i64,
            ) else {
                continue;
            };
            if !is_fluid_or_moving(host_flags[xf_cell as usize]) {
                continue;
            }
            let (fx, fy, fz) = coords(xf_cell, nx, ny);
            let mut o = [fx as f64 + 0.5, fy as f64 + 0.5, if nz == 1 { 0.5 } else { fz as f64 + 0.5 }];
            let mut d = [c[0] as f64, c[1] as f64, c[2] as f64];
            // a link into a slip layer meets the object's mirror image there: the mirrored link meets the object
            let sides = slip_layer_sides(faces, nx, ny, nz, sx, sy, sz);
            let dims = [nx as f64, ny as f64, nz as f64];
            for a in 0..3 {
                if sides[a] != 0 {
                    let plane = if sides[a] < 0 { 1.0 } else { dims[a] - 1.0 };
                    o[a] = 2.0 * plane - o[a];
                    d[a] = -d[a];
                }
            }
            raw_links.push((xf_cell, s_cell, dir_i as u32, o, d));
        }
    }
    if raw_links.is_empty() {
        return links;
    }
    links.reserve(raw_links.len());

    // the box of a link covers the widened parameter window (|d| <= sqrt(3))
    let eps = 2.0 * RAY_T_WIDE;
    match geom {
        WorldGeom::Tris(tris) => {
            let mut prim_verts: Vec<[[f64; 3]; 3]> = Vec::with_capacity((tris.len() / 9) * shifts.len());
            let mut aabbs: Vec<([f64; 3], [f64; 3])> = Vec::with_capacity(prim_verts.capacity());
            for sh in &shifts {
                let s0 = sh[0] as f64;
                let s1 = sh[1] as f64;
                let s2 = sh[2] as f64;
                for t in tris.chunks_exact(9) {
                    let v0 = [t[0] as f64 + s0, t[1] as f64 + s1, t[2] as f64 + s2];
                    let v1 = [t[3] as f64 + s0, t[4] as f64 + s1, t[5] as f64 + s2];
                    let v2 = [t[6] as f64 + s0, t[7] as f64 + s1, t[8] as f64 + s2];
                    let a = [
                        v0[0].min(v1[0]).min(v2[0]),
                        v0[1].min(v1[1]).min(v2[1]),
                        v0[2].min(v1[2]).min(v2[2]),
                    ];
                    let b = [
                        v0[0].max(v1[0]).max(v2[0]),
                        v0[1].max(v1[1]).max(v2[1]),
                        v0[2].max(v1[2]).max(v2[2]),
                    ];
                    prim_verts.push([v0, v1, v2]);
                    aabbs.push((a, b));
                }
            }
            let bins = (prim_verts.len() > 64).then(|| SpatialBins::build(&aabbs, false));
            let probe = |o: [f64; 3], d: [f64; 3]| {
                let ra = [o[0].min(o[0] + d[0]) - eps, o[1].min(o[1] + d[1]) - eps, o[2].min(o[2] + d[2]) - eps];
                let rb = [o[0].max(o[0] + d[0]) + eps, o[1].max(o[1] + d[1]) + eps, o[2].max(o[2] + d[2]) + eps];
                let mut best = LinkHit::default();
                let mut test_tri = |idx: usize| {
                    let (a, b) = aabbs[idx];
                    if b[0] < ra[0] || a[0] > rb[0] || b[1] < ra[1] || a[1] > rb[1] || b[2] < ra[2] || a[2] > rb[2] {
                        return;
                    }
                    let [v0, v1, v2] = prim_verts[idx];
                    if let Some(t_hit) = ray_tri_hit_t(o, d, v0, v1, v2, RAY_T_WIDE) {
                        best.add(t_hit);
                    }
                };
                if let Some(ref bgrid) = bins {
                    bgrid.visit(ra, rb, false, &mut test_tri);
                } else {
                    for idx in 0..prim_verts.len() {
                        test_tri(idx);
                    }
                }
                best
            };
            for (xf, s_cell, dir_u, o, d) in raw_links {
                let (bit, q) = link_q(&probe, o, d, false);
                links.push(CurvedWallLink { fluid_cell: xf, solid_cell: s_cell, dir_and_flag: dir_u | bit, q });
            }
        }
        WorldGeom::Poly(verts) => {
            let n_v = verts.len() / 2;
            let mut segs: Vec<[[f64; 2]; 2]> = Vec::with_capacity(n_v * shifts.len());
            let mut aabbs: Vec<([f64; 3], [f64; 3])> = Vec::with_capacity(segs.capacity());
            for sh in &shifts {
                let s0 = sh[0] as f64;
                let s1 = sh[1] as f64;
                for k in 0..n_v {
                    let kn = if k + 1 == n_v { 0 } else { k + 1 };
                    let a = [verts[2 * k] as f64 + s0, verts[2 * k + 1] as f64 + s1];
                    let b = [verts[2 * kn] as f64 + s0, verts[2 * kn + 1] as f64 + s1];
                    segs.push([a, b]);
                    aabbs.push((
                        [a[0].min(b[0]), a[1].min(b[1]), 0.0],
                        [a[0].max(b[0]), a[1].max(b[1]), 1.0],
                    ));
                }
            }
            let bins = (segs.len() > 64).then(|| SpatialBins::build(&aabbs, true));
            let probe = |o: [f64; 3], d: [f64; 3]| {
                let o2 = [o[0], o[1]];
                let d2 = [d[0], d[1]];
                let ra = [o[0].min(o[0] + d[0]) - eps, o[1].min(o[1] + d[1]) - eps, 0.0];
                let rb = [o[0].max(o[0] + d[0]) + eps, o[1].max(o[1] + d[1]) + eps, 1.0];
                let mut best = LinkHit::default();
                let mut test_seg = |idx: usize| {
                    let (a, b) = aabbs[idx];
                    if b[0] < ra[0] || a[0] > rb[0] || b[1] < ra[1] || a[1] > rb[1] {
                        return;
                    }
                    let [p0, p1] = segs[idx];
                    if let Some(t_hit) = ray_seg_hit_t(o2, d2, p0, p1, RAY_T_WIDE) {
                        best.add(t_hit);
                    }
                };
                if let Some(ref bgrid) = bins {
                    bgrid.visit(ra, rb, true, &mut test_seg);
                } else {
                    for idx in 0..segs.len() {
                        test_seg(idx);
                    }
                }
                best
            };
            for (xf, s_cell, dir_u, o, d) in raw_links {
                let (bit, q) = link_q(&probe, o, d, true);
                links.push(CurvedWallLink { fluid_cell: xf, solid_cell: s_cell, dir_and_flag: dir_u | bit, q });
            }
        }
    }

    links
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

    #[test]
    fn ray_intersections_recover_subgrid_q_in_2d_and_3d() {
        // 2D vertical edge at x = 2.23, ray from fluid center (1.5, 1.5) to solid (2.5, 1.5)
        let t2 = ray_seg_hit_t([1.5, 1.5], [1.0, 0.0], [2.23, 0.0], [2.23, 3.0], RAY_T_TIGHT).unwrap();
        assert!((t2 - 0.73).abs() < 1e-12);
        assert!(ray_seg_hit_t([1.5, 1.5], [1.0, 0.0], [3.0, 0.0], [3.0, 3.0], RAY_T_WIDE).is_none());

        // 3D triangle plane at x = 1.77, ray from fluid center (1.5, 1.5, 1.5) to solid (2.5, 1.5, 1.5)
        let t3 = ray_tri_hit_t(
            [1.5, 1.5, 1.5],
            [1.0, 0.0, 0.0],
            [1.77, 0.0, 0.0],
            [1.77, 4.0, 0.0],
            [1.77, 0.0, 4.0],
            RAY_T_TIGHT,
        )
        .unwrap();
        assert!((t3 - 0.27).abs() < 1e-12);
    }

    #[test]
    fn link_crossing_just_outside_the_link_is_kept() {
        // solid node 0.003 cells outside the exact surface (voxelized with the jittered geometry): the crossing
        // at t = 1.003 is taken as q = 1; a fluid node 0.002 inside the surface gets IBB_Q_MIN
        let mut h = LinkHit::default();
        h.add(ray_seg_hit_t([1.5, 1.5], [1.0, 0.0], [2.503, 0.0], [2.503, 3.0], RAY_T_WIDE).unwrap());
        assert_eq!(h.q(), (0x100, 1.0));
        let mut h = LinkHit::default();
        h.add(ray_seg_hit_t([1.5, 1.5], [1.0, 0.0], [1.498, 0.0], [1.498, 3.0], RAY_T_WIDE).unwrap());
        assert_eq!(h.q(), (0x100, IBB_Q_MIN));
        // a crossing inside the link wins over one just outside it; none at all stays a miss
        let mut h = LinkHit::default();
        h.add(1.004);
        h.add(0.6);
        assert_eq!(h.q(), (0x100, 0.6));
        assert_eq!(LinkHit::default().q(), (0, 0.5));
        assert!(ray_seg_hit_t([1.5, 1.5], [1.0, 0.0], [2.52, 0.0], [2.52, 3.0], RAY_T_WIDE).is_none());
    }
}
