//! GPU geometry paths: mesh shaders (`ms`), compute + indirect draw (`cx`) and the CPU projection that
//! both replace, on the same meshlet data (`meshlet`).
//!
//! Every stage is written once in WGSL and wrapped twice, as a mesh-shader entry (MS) and as a compute entry (CX):
//!
//! | stage | shader | host |
//! |---|---|---|
//! | meshlet culling, FE displacement x scale, node value to colormap | `geom_common.wgsl` + `geom_ms.wgsl` / `geom_cx.wgsl` | [`engine`], [`ms`], [`cx`] |
//! | marching tetrahedra on a [`VolumeGpu`](super::volume::VolumeGpu) (bricks skipped by min / max) | `mc_common.wgsl` + `mc_ms.wgsl` / `mc_cx.wgsl` | [`iso`] |
//! | streamline tubes, vector glyphs, particle impostors | `geom_expand.wgsl` + `geom_expand_ms.wgsl` / `geom_expand_cx.wgsl` | [`expand`] |
//!
//! The CX outputs are plain triangle buffers that read back as world triangles (`readback_triangles` of [`engine`], [`iso`],
//! [`expand`]) for the BVH of the path tracer. [`select`] chooses MS, CX or the CPU projection, [`check`] compares the paths, `bench`
//! times the three paths on one mesh.
//!
//! Only `ms.rs`, `iso.rs` and `expand.rs` call `create_mesh_pipeline` / `draw_mesh_tasks`, so a wgpu upgrade touches three files.

pub mod bench;
pub mod check;
pub mod cx;
pub mod engine;
pub mod expand;
pub mod iso;
pub mod meshlet;
pub mod ms;
pub mod select;

use super::device::RenderDevice;
use super::scene::RenderScene;
use super::spike::SpikeScene;
use super::util::{buffer_empty, buffer_with};
use bytemuck::{Pod, Zeroable};
use meshlet::{MeshletCache, MeshletParams, Meshlets, build_meshlets};
use std::sync::Arc;

/// Column-major 4x4 matrix: `m[column][row]`, `clip = m * v`.
pub type Mat4 = [[f32; 4]; 4];

pub fn mat_mul(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut r = [[0.0f32; 4]; 4];
    for (c, col) in r.iter_mut().enumerate() {
        for (row, cell) in col.iter_mut().enumerate() {
            *cell = (0..4).map(|k| a[k][row] * b[c][k]).sum();
        }
    }
    r
}

pub fn transform(m: &Mat4, v: [f32; 4]) -> [f32; 4] {
    let mut o = [0.0f32; 4];
    for (row, cell) in o.iter_mut().enumerate() {
        *cell = (0..4).map(|k| m[k][row] * v[k]).sum();
    }
    o
}

fn norm3(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-20);
    [v[0] / l, v[1] / l, v[2] / l]
}
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Right-handed look-at view matrix.
pub fn look_at(eye: [f32; 3], target: [f32; 3], up: [f32; 3]) -> Mat4 {
    let f = norm3([target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]]);
    let s = norm3(cross3(f, up));
    let u = cross3(s, f);
    [
        [s[0], u[0], -f[0], 0.0],
        [s[1], u[1], -f[1], 0.0],
        [s[2], u[2], -f[2], 0.0],
        [-dot3(s, eye), -dot3(u, eye), dot3(f, eye), 1.0],
    ]
}

/// Right-handed perspective projection to the wgpu clip volume (z in 0..1).
pub fn perspective(fovy: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
    let f = 1.0 / (0.5 * fovy).tan();
    let mut m = [[0.0f32; 4]; 4];
    m[0][0] = f / aspect;
    m[1][1] = f;
    m[2][2] = far / (near - far);
    m[2][3] = -1.0;
    m[3][2] = near * far / (near - far);
    m
}

/// The six frustum planes of a view-projection matrix (normals pointing inside, normalized): left, right, bottom,
/// top, near, far (Gribb and Hartmann, for a clip volume with z in 0..1).
pub fn frustum_planes(m: &Mat4) -> [[f32; 4]; 6] {
    let row = |r: usize| [m[0][r], m[1][r], m[2][r], m[3][r]];
    let (r0, r1, r2, r3) = (row(0), row(1), row(2), row(3));
    let add = |a: [f32; 4], b: [f32; 4], s: f32| [a[0] + s * b[0], a[1] + s * b[1], a[2] + s * b[2], a[3] + s * b[3]];
    let mut p = [add(r3, r0, 1.0), add(r3, r0, -1.0), add(r3, r1, 1.0), add(r3, r1, -1.0), r2, add(r3, r2, -1.0)];
    for pl in p.iter_mut() {
        let l = (pl[0] * pl[0] + pl[1] * pl[1] + pl[2] * pl[2]).sqrt().max(1e-20);
        *pl = [pl[0] / l, pl[1] / l, pl[2] / l, pl[3] / l];
    }
    p
}

/// The camera of the geometry spike: the view of the path-tracer spike (render space, scene radius 1).
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub eye: [f32; 3],
    pub view_proj: Mat4,
    pub planes: [[f32; 4]; 6],
}

impl Camera {
    pub fn orbit(aspect: f32) -> Self {
        let fov = 30.0f32.to_radians();
        let dir = norm3([0.62, -0.78, 0.50]);
        let dist = 1.02 / (0.5 * fov).sin();
        let eye = [dir[0] * dist, dir[1] * dist, dir[2] * dist];
        let view = look_at(eye, [0.0; 3], [0.0, 0.0, 1.0]);
        let proj = perspective(fov, aspect, 0.25, 12.0);
        let view_proj = mat_mul(&proj, &view);
        Self { eye, view_proj, planes: frustum_planes(&view_proj) }
    }
}

/// Uniform block of the geometry shaders (`GeoParams` in `geom_draw.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GeoParams {
    pub mvp: [[f32; 4]; 4],
    pub cam: [f32; 4],
    /// scalar lo, 1 / (hi - lo), displacement scale, largest displacement
    pub range: [f32; 4],
    /// meshlets, vertices, flags ([`CULL_FRUSTUM`], [`CULL_CONE`], [`NODE_VALUES`]), unused
    pub counts: [u32; 4],
    pub planes: [[f32; 4]; 6],
    /// xyz normalized direction towards the key light (in the space of the vertices)
    pub light: [f32; 4],
    /// precomputed orthonormal studio up vector
    pub up_s: [f32; 4],
    /// precomputed studio view direction
    pub view_dir: [f32; 4],
    /// precomputed studio fill light direction
    pub l_fill: [f32; 4],
    /// precomputed studio rim light direction
    pub l_rim: [f32; 4],
    /// precomputed softbox 1 reflection lobe direction
    pub box1: [f32; 4],
    /// precomputed softbox 2 reflection lobe direction
    pub box2: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GeoParams>() == 320);

impl GeoParams {
    /// Builds [`GeoParams`] with normalized studio key/fill/rim/view/softbox basis vectors
    /// precomputed on the CPU so `geom_frag.wgsl` avoids per-fragment orthonormalization.
    pub fn new(
        mvp: [[f32; 4]; 4],
        cam: [f32; 4],
        range: [f32; 4],
        counts: [u32; 4],
        planes: [[f32; 4]; 6],
        light_raw: [f32; 3],
    ) -> Self {
        let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let cross = |a: [f32; 3], b: [f32; 3]| [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ];
        let norm_or = |v: [f32; 3], fb: [f32; 3]| {
            let l2 = dot(v, v);
            if l2 > 1.0e-12 {
                let inv = l2.sqrt().recip();
                [v[0] * inv, v[1] * inv, v[2] * inv]
            } else {
                fb
            }
        };
        let comb = |a: f32, u: [f32; 3], b: f32, v: [f32; 3], c: f32, w: [f32; 3]| {
            [a * u[0] + b * v[0] + c * w[0], a * u[1] + b * v[1] + c * w[1], a * u[2] + b * v[2] + c * w[2]]
        };
        let l_key = norm_or(light_raw, [0.0, 0.0, 1.0]);
        let up_ref = if l_key[2].abs() > 0.99 { [0.0, 1.0, 0.0] } else { [0.0, 0.0, 1.0] };
        let right_s = norm_or(cross(up_ref, l_key), [1.0, 0.0, 0.0]);
        let up_s = cross(l_key, right_s);
        let view_dir = norm_or(comb(0.84, l_key, 0.32, right_s, -0.44, up_s), l_key);
        let l_fill = norm_or(comb(0.55, l_key, 0.78, right_s, -0.25, up_s), right_s);
        let l_rim = norm_or(comb(-0.52, l_key, 0.45, right_s, 0.72, up_s), up_s);
        let box1 = norm_or(comb(0.46, l_key, -0.28, right_s, 0.84, up_s), up_s);
        let box2 = norm_or(comb(0.20, l_key, 0.72, right_s, 0.36, up_s), right_s);
        let v4 = |v: [f32; 3]| [v[0], v[1], v[2], 0.0];
        GeoParams {
            mvp,
            cam,
            range,
            counts,
            planes,
            light: v4(l_key),
            up_s: v4(up_s),
            view_dir: v4(view_dir),
            l_fill: v4(l_fill),
            l_rim: v4(l_rim),
            box1: v4(box1),
            box2: v4(box2),
        }
    }
}

/// Cull meshlets outside the frustum.
pub const CULL_FRUSTUM: u32 = 1;
/// Cull meshlets that face away from the viewer. Only valid for closed, undeformed surfaces (the cone is made from the rest
/// normals and the viewer sees both sides of an open surface).
pub const CULL_CONE: u32 = 2;
/// The scalar of a vertex is the node value of the frame (`w` of the displacement buffer) instead of the static one.
pub const NODE_VALUES: u32 = 4;

/// The light of the spike scenes (render space).
pub const SPIKE_LIGHT: [f32; 3] = [0.35, -0.55, 0.76];

/// A finite float that carries an opaque vertex color in the `w` of a normal (the shaders' `unpack_vcolor`).
pub fn pack_color(rgb: [u8; 3]) -> f32 {
    f32::from_bits(0x3F00_0000 | rgb[0] as u32 | (rgb[1] as u32) << 8 | (rgb[2] as u32) << 16)
}

/// The turbo colormap as the 256-entry table of the shaders (gamma-encoded, alpha 1): the 5th-order polynomial approximation
/// of Anton Mikhailov, "Turbo, An Improved Rainbow Colormap for Visualization" (Google AI Blog, 2019), Apache License 2.0,
/// Copyright 2019 Google LLC (see THIRD_PARTY_NOTICES.md).
pub fn default_lut() -> Vec<[f32; 4]> {
    (0..256)
        .map(|i| {
            let t = i as f32 / 255.0;
            let r = 0.13572138
                + t * (4.61539260 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943))));
            let g = 0.09140261
                + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604))));
            let b = 0.10667330
                + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973))));
            [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0), 1.0]
        })
        .collect()
}

/// A colormap of the render scene (`None`: the default blue-red map) as the 256-entry table of the shaders.
pub fn lut_of(cmap: Option<wbm::render::Colormap>) -> Vec<[f32; 4]> {
    (0..256)
        .map(|i| {
            let c = super::scene::apply_cmap(cmap, i as f32 / 255.0);
            [c.r() as f32 / 255.0, c.g() as f32 / 255.0, c.b() as f32 / 255.0, 1.0]
        })
        .collect()
}

/// The camera uniform (binding 0) and the colormap table (binding 10) that every geometry shader reads.
#[derive(Clone)]
pub struct FrameUniforms {
    pub params: wgpu::Buffer,
    pub lut: wgpu::Buffer,
}

impl FrameUniforms {
    pub fn new(rd: &RenderDevice, lut: &[[f32; 4]]) -> Self {
        let mut table = lut.to_vec();
        table.resize(256, [1.0; 4]);
        Self {
            params: buffer_empty(
                rd,
                "geom params",
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                std::mem::size_of::<GeoParams>() as u64,
            ),
            lut: buffer_with(rd, "geom colormap", wgpu::BufferUsages::UNIFORM, bytemuck::cast_slice(&table)),
        }
    }

    pub fn write(&self, rd: &RenderDevice, p: &GeoParams) {
        rd.queue.write_buffer(&self.params, 0, bytemuck::bytes_of(p));
    }

    pub fn set_lut(&self, rd: &RenderDevice, lut: &[[f32; 4]]) {
        let mut table = lut.to_vec();
        table.resize(256, [1.0; 4]);
        rd.queue.write_buffer(&self.lut, 0, bytemuck::cast_slice(&table));
    }

    /// Bind group layout entries 0 and 10 of the fragment shader (and the vertex stage for the matrix).
    pub fn draw_layout_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
        let uniform = |binding: u32, visibility: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        vec![
            uniform(0, wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT),
            uniform(10, wgpu::ShaderStages::FRAGMENT),
        ]
    }

    pub fn draw_bind_entries(&self) -> Vec<wgpu::BindGroupEntry<'_>> {
        vec![
            wgpu::BindGroupEntry { binding: 0, resource: self.params.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 10, resource: self.lut.as_entire_binding() },
        ]
    }
}

/// View-projection matrix of a pixel camera ([`Cam`](super::project::Cam), perspective) for vertices given relative to the
/// eye (`p - cam.eye`): clip = M * p with the depth of the standard 0..1 clip volume between `near` and `far`.
pub fn mvp_of_cam(cam: &super::project::Cam, w: f32, h: f32, near: f32, far: f32) -> Mat4 {
    let f = cam.focal as f32;
    let (cx, cy) = (cam.c.x, cam.c.y);
    let mut proj = [[0.0f32; 4]; 4];
    proj[0][0] = 2.0 * f / w;
    proj[2][0] = 2.0 * cx / w - 1.0;
    proj[1][1] = 2.0 * f / h;
    proj[2][1] = 1.0 - 2.0 * cy / h;
    proj[2][2] = far / (far - near);
    proj[3][2] = -near * far / (far - near);
    proj[2][3] = 1.0;
    let (r, u, fw) = (cam.r.map(|v| v as f32), cam.u.map(|v| v as f32), cam.f.map(|v| v as f32));
    let view: Mat4 =
        [[r[0], u[0], fw[0], 0.0], [r[1], u[1], fw[1], 0.0], [r[2], u[2], fw[2], 0.0], [0.0, 0.0, 0.0, 1.0]];
    mat_mul(&proj, &view)
}

/// A mesh prepared for the geometry paths, in render space.
pub struct GeoMesh {
    /// Built once per topology (see [`MeshletCache`]).
    pub meshlets: Arc<Meshlets>,
    /// xyz rest position, w scalar
    pub rest: Vec<[f32; 4]>,
    pub normals: Vec<[f32; 4]>,
    /// synthetic displacement mode (a stand-in for the nodal displacements of an FE result)
    pub disp: Vec<[f32; 4]>,
    pub max_disp: f32,
    pub scalar_range: (f32, f32),
    pub triangles: Vec<[u32; 3]>,
    /// colormap table of the shaders
    pub lut: Vec<[f32; 4]>,
    /// direction towards the light
    pub light: [f32; 3],
    /// world position of the render-space origin (the positions of the mesh are `world - origin`)
    pub origin: [f64; 3],
}

impl GeoMesh {
    /// Render-space copy of the scene without its floors (center and radius from the scene bounds) with its meshlets.
    pub fn from_scene(scene: &SpikeScene, params: MeshletParams, amplitude: f32) -> Self {
        Self::from_scene_cached(scene, params, amplitude, None)
    }

    /// [`from_scene`](Self::from_scene) taking the meshlets from `cache` when the topology is known.
    pub fn from_scene_cached(
        scene: &SpikeScene,
        params: MeshletParams,
        amplitude: f32,
        cache: Option<&mut MeshletCache>,
    ) -> Self {
        let nf = scene.floor_from.min(scene.positions.len()).max(1);
        let rs = super::accel::RenderSpace::from_points(scene.positions[..nf].iter());
        let pos: Vec<[f32; 3]> = scene.positions[..nf].iter().map(|p| rs.to_render(*p)).collect();
        let rest: Vec<[f32; 4]> = pos.iter().zip(&scene.scalar).map(|(p, s)| [p[0], p[1], p[2], *s]).collect();
        let normals: Vec<[f32; 4]> = scene.normals[..nf].iter().map(|n| [n[0], n[1], n[2], 0.0]).collect();
        let triangles: Vec<[u32; 3]> =
            scene.triangles.iter().copied().filter(|t| t.iter().all(|&i| (i as usize) < nf)).collect();
        let disp = synthetic_mode(&pos, &normals, amplitude);
        let meshlets = match cache {
            Some(c) => c.get_or_build(&pos, &triangles, params).0,
            None => Arc::new(build_meshlets(&pos, &triangles, params)),
        };
        Self {
            meshlets,
            rest,
            normals,
            disp,
            max_disp: amplitude.abs(),
            scalar_range: scene.scalar_range,
            triangles,
            lut: default_lut(),
            light: SPIKE_LIGHT,
            origin: [0.0; 3],
        }
    }

    /// The opaque triangles of a render scene as one indexed mesh, in coordinates relative to `origin` (world position of
    /// the render-space origin, e.g. the eye of the camera). Corners that agree in position, normal, color and field value
    /// are welded, so the meshlets share vertices. Field-colored corners (`val` finite) keep their normalized value (the
    /// colormap of the scene goes to [`lut`](Self::lut)), the others carry their color in the normal's `w`; a flat
    /// triangle without normals gets a zero normal (unshaded). Translucent triangles are left out (this path does not blend)
    /// and so are the metallic-roughness parameters (the GPU raster keeps them). `amplitude` is the largest synthetic
    /// displacement along the normals (a stand-in for FE displacements; 0 for none).
    pub fn from_render_scene(
        scene: &RenderScene,
        origin: [f64; 3],
        params: MeshletParams,
        amplitude: f32,
        cache: Option<&mut MeshletCache>,
    ) -> Self {
        use std::collections::HashMap;
        let mut index: HashMap<[u32; 8], u32> = HashMap::new();
        let mut rest: Vec<[f32; 4]> = Vec::new();
        let mut normals: Vec<[f32; 4]> = Vec::new();
        let mut triangles: Vec<[u32; 3]> = Vec::new();
        for t in scene.tris.iter().filter(|t| !t.blend) {
            let mut tri = [0u32; 3];
            for k in 0..3 {
                let p = [0, 1, 2].map(|a| (t.v[k][a] - origin[a]) as f32);
                let n = if t.shade {
                    let l = (t.n[k][0] * t.n[k][0] + t.n[k][1] * t.n[k][1] + t.n[k][2] * t.n[k][2]).sqrt();
                    if l > 0.0 { t.n[k].map(|c| (c / l) as f32) } else { [0.0; 3] }
                } else {
                    [0.0; 3]
                };
                let val = t.val[k];
                let colored = !val.is_finite();
                let color = if colored { pack_color([t.col[k].r(), t.col[k].g(), t.col[k].b()]) } else { 0.0 };
                let scalar = if colored { 0.0 } else { val };
                let key = [
                    p[0].to_bits(),
                    p[1].to_bits(),
                    p[2].to_bits(),
                    n[0].to_bits(),
                    n[1].to_bits(),
                    n[2].to_bits(),
                    color.to_bits(),
                    scalar.to_bits(),
                ];
                tri[k] = *index.entry(key).or_insert_with(|| {
                    rest.push([p[0], p[1], p[2], scalar]);
                    normals.push([n[0], n[1], n[2], color]);
                    rest.len() as u32 - 1
                });
            }
            triangles.push(tri);
        }
        let mut radius = 1e-9f32;
        let mut lo = [f32::MAX; 3];
        let mut hi = [f32::MIN; 3];
        for r in &rest {
            for a in 0..3 {
                lo[a] = lo[a].min(r[a]);
                hi[a] = hi[a].max(r[a]);
            }
        }
        if !rest.is_empty() {
            radius = 0.5 * ((hi[0] - lo[0]).powi(2) + (hi[1] - lo[1]).powi(2) + (hi[2] - lo[2]).powi(2)).sqrt();
        }
        let pos: Vec<[f32; 3]> = rest.iter().map(|r| [r[0], r[1], r[2]]).collect();
        // a smooth field of the position: welded corners at hard edges share a position but not a normal, so displacing along
        // the normals would tear the surface
        let disp = smooth_mode(&pos, amplitude * radius, radius);
        let meshlets = match cache {
            Some(c) => c.get_or_build(&pos, &triangles, params).0,
            None => Arc::new(build_meshlets(&pos, &triangles, params)),
        };
        let l = scene.light;
        Self {
            meshlets,
            rest,
            normals,
            disp,
            max_disp: (amplitude * radius).abs(),
            scalar_range: (0.0, 1.0),
            triangles,
            lut: lut_of(scene.cmap),
            light: [l[0] as f32, l[1] as f32, l[2] as f32],
            origin,
        }
    }

    pub fn params(&self, cam: &Camera, disp_scale: f32, flags: u32) -> GeoParams {
        self.params_for(cam.view_proj, cam.eye, cam.planes, disp_scale, flags)
    }

    /// The uniform block for a view-projection matrix (its frustum planes are taken from it).
    pub fn params_for(
        &self,
        view_proj: Mat4,
        eye: [f32; 3],
        planes: [[f32; 4]; 6],
        disp_scale: f32,
        flags: u32,
    ) -> GeoParams {
        let (lo, hi) = self.scalar_range;
        GeoParams::new(
            view_proj,
            [eye[0], eye[1], eye[2], 0.0],
            [lo, 1.0 / (hi - lo).max(1e-30), disp_scale, self.max_disp],
            [self.meshlets.meshlets.len() as u32, self.rest.len() as u32, flags, 0],
            planes,
            self.light,
        )
    }

    /// Per-frame data of the vertices: displacement (xyz) and node value (w). This is all that changes from frame to frame.
    pub fn frame_data(&self) -> &[[f32; 4]] {
        &self.disp
    }
}

/// Smooth displacement field of the position, wavelength about a third of the scene `radius` (a stand-in for the nodal
/// displacements of an FE result that keeps the surface closed).
fn smooth_mode(pos: &[[f32; 3]], amplitude: f32, radius: f32) -> Vec<[f32; 4]> {
    let k = 6.0 / radius.max(1e-9);
    pos.iter()
        .map(|p| {
            let (x, y, z) = (k * p[0], k * p[1], k * p[2]);
            [amplitude * (y + 0.5 * z).sin(), amplitude * (z + 0.3 * x).sin(), amplitude * (x + 0.7 * y).sin(), 0.0]
        })
        .collect()
}

/// Smooth bending-like mode along the normals (a stand-in for the nodal displacements of an FE result).
fn synthetic_mode(pos: &[[f32; 3]], normals: &[[f32; 4]], amplitude: f32) -> Vec<[f32; 4]> {
    pos.iter()
        .zip(normals)
        .map(|(p, n)| {
            let a = amplitude * (0.5 + 0.5 * (4.0 * (p[0] + 0.7 * p[1] + 0.4 * p[2])).sin());
            [n[0] * a, n[1] * a, n[2] * a, 0.0]
        })
        .collect()
}

/// The mesh data on the device (bindings 1..6 of the geometry shaders), the parameter uniform (binding 0) and the colormap
/// table (binding 10).
pub struct GeoGpu {
    pub params: wgpu::Buffer,
    pub lut: wgpu::Buffer,
    pub rest: wgpu::Buffer,
    pub normals: wgpu::Buffer,
    pub disp: wgpu::Buffer,
    pub meshlets: wgpu::Buffer,
    pub mverts: wgpu::Buffer,
    pub mtris: wgpu::Buffer,
    pub n_meshlets: u32,
    pub n_vertices: u32,
}

impl GeoGpu {
    pub fn upload(rd: &RenderDevice, g: &GeoMesh) -> Self {
        let st = wgpu::BufferUsages::STORAGE;
        let frame = FrameUniforms::new(rd, &g.lut);
        Self {
            params: frame.params,
            lut: frame.lut,
            rest: buffer_with(rd, "geom rest", st, bytemuck::cast_slice(&g.rest)),
            normals: buffer_with(rd, "geom normals", st, bytemuck::cast_slice(&g.normals)),
            disp: buffer_with(rd, "geom disp", st, bytemuck::cast_slice(&g.disp)),
            meshlets: buffer_with(rd, "geom meshlets", st, bytemuck::cast_slice(&g.meshlets.meshlets)),
            mverts: buffer_with(rd, "geom meshlet vertices", st, bytemuck::cast_slice(&g.meshlets.vertices)),
            mtris: buffer_with(rd, "geom meshlet triangles", st, bytemuck::cast_slice(&g.meshlets.triangles)),
            n_meshlets: g.meshlets.meshlets.len() as u32,
            n_vertices: g.rest.len() as u32,
        }
    }

    /// The camera uniform and the colormap as a [`FrameUniforms`] (shared buffers, not copies).
    pub fn frame(&self) -> FrameUniforms {
        FrameUniforms { params: self.params.clone(), lut: self.lut.clone() }
    }

    pub fn write_params(&self, rd: &RenderDevice, p: &GeoParams) {
        rd.queue.write_buffer(&self.params, 0, bytemuck::bytes_of(p));
    }

    /// Uploads the displacements and node values of a frame (`xyz` displacement, `w` node value). The topology, the rest
    /// positions and the meshlets are not touched.
    pub fn write_frame(&self, rd: &RenderDevice, disp: &[[f32; 4]]) {
        let n = disp.len().min(self.n_vertices as usize);
        rd.queue.write_buffer(&self.disp, 0, bytemuck::cast_slice(&disp[..n]));
    }

    /// Bind group layout entries 0..6 shared by the CX and MS shaders, visible to `vis`.
    pub fn common_layout_entries(vis: wgpu::ShaderStages) -> Vec<wgpu::BindGroupLayoutEntry> {
        (0..7u32)
            .map(|b| wgpu::BindGroupLayoutEntry {
                binding: b,
                visibility: vis,
                ty: wgpu::BindingType::Buffer {
                    ty: if b == 0 {
                        wgpu::BufferBindingType::Uniform
                    } else {
                        wgpu::BufferBindingType::Storage { read_only: true }
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect()
    }

    /// Bind group entries 0..6 (extra entries can be appended by the caller).
    pub fn common_bind_entries(&self) -> Vec<wgpu::BindGroupEntry<'_>> {
        let bufs = [&self.params, &self.rest, &self.normals, &self.disp, &self.meshlets, &self.mverts, &self.mtris];
        bufs.iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() })
            .collect()
    }
}

/// Shader source of a geometry path: the shared functions, then the path's entry points.
pub fn source(parts: &[&str]) -> String {
    parts.join("\n")
}

/// Camera, light and colormap (`geom_draw.wgsl`): the first part of every geometry shader.
pub const DRAW_WGSL: &str = include_str!("../shaders/geom_draw.wgsl");
pub const COMMON_WGSL: &str = include_str!("../shaders/geom_common.wgsl");
/// Fragment stage of every path (needs `field_color` and `light_dir` of [`DRAW_WGSL`]).
pub const FRAG_WGSL: &str = include_str!("../shaders/geom_frag.wgsl");
