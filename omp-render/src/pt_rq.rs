//! Tier T2 of the path tracer: hardware ray queries (`EXPERIMENTAL_RAY_QUERY`, wgpu 30; Vulkan and Metal report it) in place of the
//! compute-shader BVH traversal. The integrator and every shading file are shared with T1; only `intersect` and `occluded`
//! differ (`shaders/pt_trace_bvh.wgsl`, `shaders/pt_trace_rq.wgsl`).
//!
//! Acceleration structures of a scene ([`RqScene`]):
//! * one triangle BLAS over the triangles in the leaf order of the T1 BVH. Their buffer (16-byte records, three per triangle) is the
//!   vertex buffer, so the primitive index of a hit is the slot that `fetch_surface` expects. Opaque geometry.
//! * one procedural BLAS of axis-aligned boxes, the spheres in leaf order and then the capsules. The shader intersects a candidate
//!   box with the exact sphere / capsule test of T1 and commits it. With [`RqPipes::procedural`] false the spheres and capsules stay
//!   on the T1 BVH and the shader keeps the closest hit of both parts (`OMP_RENDER_RQ_PROCEDURAL=0`; a fallback for drivers that
//!   mishandle procedural geometry).
//! * a TLAS of at most two identity instances (triangles mask 1, boxes mask 2). The scene geometry is static in world space, so it is
//!   built once with the scene; instanced meshes rebuild only the TLAS per frame.
//!
//! The fallback to T1 on missing features or any device or validation error is in [`super::pt::PathTracer`]: pipeline and scene
//! creation run in error scopes, a failed T2 render is repeated with T1 and disables T2 for the process.
//!
//! [`check_g3`] is the acceptance check of the tier: T2 against T1.

use super::accel::BuildQuality;
use super::device::RenderDevice;
use super::export::write_png;
use super::pt::{self, ColorMode, PathTracer, PtCamera, PtOptions, PtRender, RayHit, Tier, TierChoice};
use super::pt_scene::{
    self, Environment, HdriMap, PtCapsule, PtCpu, PtGeometry, PtLighting, PtMaterial, PtSphere, PtTri, Stage, SunLight,
};
use super::util::{buffer_with, with_error_scopes};
use serde_json::{Value, json};
use std::borrow::Cow;
use std::f64::consts::PI;
use std::path::Path;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

// ------------------------------------------------------------------------------------------------ pipelines

/// The T2 compute pipelines of a device: the integrator and the lazily-compiled closest-hit kernel with ray-query traversal.
pub struct RqPipes {
    pub(super) bgl: wgpu::BindGroupLayout,
    layout: wgpu::PipelineLayout,
    module: wgpu::ShaderModule,
    pub(super) pt_pipe_rgb: wgpu::ComputePipeline,
    pt_pipe_spec: OnceLock<Result<wgpu::ComputePipeline, String>>,
    trace_pipe: OnceLock<Result<wgpu::ComputePipeline, String>>,
    /// spheres and capsules as procedural box geometry (else on the T1 BVH)
    pub procedural: bool,
    pub compile_ms: f64,
}

impl RqPipes {
    /// Compiles the T2 RGB integrator pipeline in error scopes; any validation error is returned (the tracer then stays on T1).
    /// The spectral `pt_main` specialization and diagnostic `trace_main` entry point are compiled lazily on first use.
    pub(super) fn new(rd: &RenderDevice, procedural: bool) -> Result<Self, String> {
        let t0 = Instant::now();
        let rd_only = wgpu::BufferBindingType::Storage { read_only: true };
        let rw = wgpu::BufferBindingType::Storage { read_only: false };
        let mut entries = PathTracer::layout_entries(rd_only, rw);
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: 10,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::AccelerationStructure { vertex_return: false },
            count: None,
        });
        let source = pt::shader_source(Some(procedural), false);
        let (bgl, layout, module, pt_pipe_rgb) = with_error_scopes(rd, || {
            let bgl = rd.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("pt rq bgl"),
                entries: &entries,
            });
            let layout = rd.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("pt rq layout"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
            let module = rd.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("pt rq"),
                source: wgpu::ShaderSource::Wgsl(Cow::Owned(source)),
            });
            let pt_pipe_rgb = rd.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("pt_main"),
                layout: Some(&layout),
                module: &module,
                entry_point: Some("pt_main"),
                compilation_options: Default::default(),
                cache: None,
            });
            (bgl, layout, module, pt_pipe_rgb)
        })
        .map_err(|e| format!("pt_trace_rq.wgsl: {e}"))?;
        Ok(RqPipes {
            bgl,
            layout,
            module,
            pt_pipe_rgb,
            pt_pipe_spec: OnceLock::new(),
            trace_pipe: OnceLock::new(),
            procedural,
            compile_ms: t0.elapsed().as_secs_f64() * 1e3,
        })
    }

    /// Compiles and returns the T2 spectral (`SPEC_ON = true`) `pt_main` pipeline on first use.
    pub(super) fn pt_pipe_spec(&self, rd: &RenderDevice) -> Result<&wgpu::ComputePipeline, String> {
        let res = self.pt_pipe_spec.get_or_init(|| {
            let source = pt::shader_source(Some(self.procedural), true);
            with_error_scopes(rd, || {
                let module = rd.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("pt rq spec"),
                    source: wgpu::ShaderSource::Wgsl(Cow::Owned(source)),
                });
                rd.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("pt_main spec"),
                    layout: Some(&self.layout),
                    module: &module,
                    entry_point: Some("pt_main"),
                    compilation_options: Default::default(),
                    cache: None,
                })
            })
            .map_err(|e| format!("pt_trace_rq.wgsl spectral: {e}"))
        });
        res.as_ref().map_err(|e| e.clone())
    }

    /// Compiles and returns the T2 `trace_main` pipeline on first use.
    pub(super) fn trace_pipe(&self, rd: &RenderDevice) -> Result<&wgpu::ComputePipeline, String> {
        let res = self.trace_pipe.get_or_init(|| {
            with_error_scopes(rd, || {
                rd.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("trace_main"),
                    layout: Some(&self.layout),
                    module: &self.module,
                    entry_point: Some("trace_main"),
                    compilation_options: Default::default(),
                    cache: None,
                })
            })
            .map_err(|e| format!("pt_trace_rq.wgsl trace_main: {e}"))
        });
        res.as_ref().map_err(|e| e.clone())
    }
}

// ------------------------------------------------------------------------------------------------ acceleration structures

/// The acceleration structures of one scene.
pub struct RqScene {
    pub(super) tlas: wgpu::Tlas,
    blas_tri: Option<wgpu::Blas>,
    blas_box: Option<wgpu::Blas>,
    tri_size: wgpu::BlasTriangleGeometrySizeDescriptor,
    box_size: wgpu::BlasAABBGeometrySizeDescriptor,
    /// vertex buffer of the triangle BLAS (the triangle records of the scene)
    tri_buf: wgpu::Buffer,
    boxes_buf: Option<wgpu::Buffer>,
    procedural: bool,
    pub build_ms: f64,
    pub triangles: usize,
    /// boxes of the procedural BLAS (spheres then capsules)
    pub boxes: usize,
}

const IDENTITY_3X4: [f32; 12] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];

/// Boxes of the procedural BLAS (spheres, then capsules), padded by a few ulp of the scene extent (render space is the unit ball).
fn box_data(cpu: &PtCpu) -> Vec<[f32; 6]> {
    let pad = |r: f32| 1e-6 + 1e-3 * r;
    let mut aabbs: Vec<[f32; 6]> = Vec::with_capacity(cpu.spheres.len() + cpu.capsules.len());
    for s in &cpu.spheres {
        let e = s.radius + pad(s.radius);
        aabbs.push([
            s.center[0] - e,
            s.center[1] - e,
            s.center[2] - e,
            s.center[0] + e,
            s.center[1] + e,
            s.center[2] + e,
        ]);
    }
    for c in &cpu.capsules {
        let e = c.radius + pad(c.radius);
        let lo = [0, 1, 2].map(|k| c.pa[k].min(c.pb[k]) - e);
        let hi = [0, 1, 2].map(|k| c.pa[k].max(c.pb[k]) + e);
        aabbs.push([lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]]);
    }
    aabbs
}

impl RqScene {
    /// Builds the BLASes and the TLAS of `cpu` on the device (blocking). `tris` is the triangle buffer of the scene, created with
    /// `BLAS_INPUT`. Runs in error scopes: a validation error (size limits, unsupported geometry) is returned as `Err`.
    pub(super) fn build(rd: &RenderDevice, pipes: &RqPipes, cpu: &PtCpu, tris: &wgpu::Buffer) -> Result<Self, String> {
        let t0 = Instant::now();
        let mut out = with_error_scopes(rd, || Self::build_inner(rd, pipes, cpu, tris))
            .and_then(|r| r)
            .map_err(|e| format!("acceleration structures: {e}"))?;
        out.build_ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok(out)
    }

    fn build_inner(rd: &RenderDevice, pipes: &RqPipes, cpu: &PtCpu, tris: &wgpu::Buffer) -> Result<Self, String> {
        let n_tri = cpu.tris.len();
        let n_box = if pipes.procedural { cpu.spheres.len() + cpu.capsules.len() } else { 0 };
        if n_tri == 0 && n_box == 0 {
            return Err("no geometry for the acceleration structures".to_string());
        }
        let blas_desc = |label| wgpu::CreateBlasDescriptor {
            label: Some(label),
            flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
        };

        // triangles: the `tris` records are (x y z i) vertices, three per triangle, stride 16
        let tri_size = wgpu::BlasTriangleGeometrySizeDescriptor {
            vertex_format: wgpu::VertexFormat::Float32x3,
            vertex_count: 3 * n_tri as u32,
            index_format: None,
            index_count: None,
            flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
        };
        let blas_tri = (n_tri > 0).then(|| {
            rd.device.create_blas(
                &blas_desc("pt triangles"),
                wgpu::BlasGeometrySizeDescriptors::Triangles { descriptors: vec![tri_size.clone()] },
            )
        });

        // spheres, then capsules
        let aabbs: Vec<[f32; 6]> = if n_box > 0 { box_data(cpu) } else { Vec::new() };
        let box_size = wgpu::BlasAABBGeometrySizeDescriptor {
            primitive_count: n_box as u32,
            flags: wgpu::AccelerationStructureGeometryFlags::empty(),
        };
        let box_buf = (n_box > 0)
            .then(|| buffer_with(rd, "pt boxes", wgpu::BufferUsages::BLAS_INPUT, bytemuck::cast_slice(&aabbs)));
        let blas_box = (n_box > 0).then(|| {
            rd.device.create_blas(
                &blas_desc("pt boxes"),
                wgpu::BlasGeometrySizeDescriptors::AABBs { descriptors: vec![box_size.clone()] },
            )
        });

        let n_inst = blas_tri.is_some() as u32 + blas_box.is_some() as u32;
        let mut tlas = rd.device.create_tlas(&wgpu::CreateTlasDescriptor {
            label: Some("pt tlas"),
            max_instances: n_inst,
            flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
        });
        let mut k = 0;
        if let Some(b) = &blas_tri {
            tlas[k] = Some(wgpu::TlasInstance::new(b, IDENTITY_3X4, 0, 1));
            k += 1;
        }
        if let Some(b) = &blas_box {
            tlas[k] = Some(wgpu::TlasInstance::new(b, IDENTITY_3X4, 1, 2));
        }

        let out = RqScene {
            tlas,
            blas_tri,
            blas_box,
            tri_size,
            box_size,
            tri_buf: tris.clone(),
            boxes_buf: box_buf,
            procedural: pipes.procedural,
            build_ms: 0.0,
            triangles: n_tri,
            boxes: n_box,
        };
        let mut enc = rd
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("pt acceleration structures") });
        {
            let entries = out.entries();
            enc.build_acceleration_structures(entries.iter(), std::iter::once(&out.tlas));
        }
        rd.queue.submit([enc.finish()]);
        rd.wait_timeout(Duration::from_secs(15))?;
        Ok(out)
    }

    /// The build entries of the BLASes (triangles, then boxes).
    fn entries(&self) -> Vec<wgpu::BlasBuildEntry<'_>> {
        let mut entries: Vec<wgpu::BlasBuildEntry<'_>> = vec![];
        if let Some(b) = &self.blas_tri {
            entries.push(wgpu::BlasBuildEntry {
                blas: b,
                geometry: wgpu::BlasGeometries::TriangleGeometries(vec![wgpu::BlasTriangleGeometry {
                    size: &self.tri_size,
                    vertex_buffer: &self.tri_buf,
                    first_vertex: 0,
                    vertex_stride: 16,
                    index_buffer: None,
                    first_index: None,
                    transform_buffer: None,
                    transform_buffer_offset: None,
                }]),
            });
        }
        if let (Some(b), Some(buf)) = (&self.blas_box, &self.boxes_buf) {
            entries.push(wgpu::BlasBuildEntry {
                blas: b,
                geometry: wgpu::BlasGeometries::AabbGeometries(vec![wgpu::BlasAabbGeometry {
                    size: &self.box_size,
                    stride: 24,
                    aabb_buffer: buf,
                    primitive_offset: 0,
                }]),
            });
        }
        entries
    }

    /// Records the rebuild of the BLASes and the TLAS into `enc` after the triangle buffer and the primitives of `cpu` moved (same
    /// counts, the animation frames of one model): the triangle buffer was rewritten by the caller, the boxes are written here.
    /// Nothing is submitted or waited for; the next submission carries the writes and the builds.
    pub(super) fn record_update(&self, rd: &RenderDevice, enc: &mut wgpu::CommandEncoder, cpu: &PtCpu) {
        if let Some(buf) = &self.boxes_buf {
            let aabbs = box_data(cpu);
            if aabbs.len() == self.boxes {
                rd.queue.write_buffer(buf, 0, bytemuck::cast_slice(&aabbs));
            }
        }
        let entries = self.entries();
        enc.build_acceleration_structures(entries.iter(), std::iter::once(&self.tlas));
    }

    /// Whether the spheres and capsules are in the procedural BLAS.
    pub fn procedural(&self) -> bool {
        self.procedural
    }
}

// ------------------------------------------------------------------------------------------------ tier check

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64* (the generator of the BVH check, so the scenes and rays are the same)
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn f(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.f()
    }
    fn unit(&mut self) -> [f64; 3] {
        let z = self.range(-1.0, 1.0);
        let p = self.range(0.0, 2.0 * PI);
        let r = (1.0 - z * z).sqrt();
        [r * p.cos(), r * p.sin(), z]
    }
}

fn norm3(a: [f64; 3]) -> [f64; 3] {
    let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    [a[0] / l, a[1] / l, a[2] / l]
}

fn white() -> [u8; 4] {
    [255, 255, 255, 255]
}

/// Random triangles, spheres and capsules in the cube [-1, 1]^3 (the geometry of the BVH check).
fn random_geom(rng: &mut Rng, nt: usize, ns: usize, nc: usize) -> PtGeometry {
    let mut g = PtGeometry::default();
    for _ in 0..nt {
        let c = [rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)];
        let s = rng.range(0.03, 0.25);
        let mut v = [[0.0; 3]; 3];
        for p in &mut v {
            let o = rng.unit();
            *p = [c[0] + s * o[0], c[1] + s * o[1], c[2] + s * o[2]];
        }
        g.tris.push(PtTri {
            v,
            n: [[0.0, 0.0, 1.0]; 3],
            rgba: [white(); 3],
            val: [f32::NAN; 3],
            mat: 0,
            unlit: false,
            no_shadow: false,
        });
    }
    for _ in 0..ns {
        let c = [rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)];
        g.spheres.push(PtSphere { c, r: rng.range(0.02, 0.12), q: [1.0, 0.0, 0.0, 0.0], rgba: [white(); 2], mat: 0 });
    }
    for _ in 0..nc {
        let a = [rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)];
        let d = rng.unit();
        let l = rng.range(0.05, 0.5);
        g.capsules.push(PtCapsule {
            a,
            b: [a[0] + l * d[0], a[1] + l * d[1], a[2] + l * d[2]],
            r: rng.range(0.01, 0.06),
            rgba: white(),
            mat: 0,
        });
    }
    g
}

/// The counts of a comparison of two closest-hit results over the same rays.
#[derive(Default)]
struct RayCmp {
    rays: usize,
    hits_t1: usize,
    hit_miss_mismatch: usize,
    id_mismatch: usize,
    /// id mismatches whose two hits are not at the same distance (1e-5 relative): a different surface was found
    id_mismatch_not_tie: usize,
    max_rel_t: f64,
    t_over_tol: usize,
}

/// Relative distance difference above which two hits of the same primitive count as different.
const T_TOL: f64 = 1e-4;

fn compare_rays(t1: &[RayHit], t2: &[RayHit]) -> RayCmp {
    let mut c = RayCmp { rays: t1.len(), ..Default::default() };
    for (a, b) in t1.iter().zip(t2) {
        let (ha, hb) = (a.kind != pt_scene::NONE, b.kind != pt_scene::NONE);
        c.hits_t1 += ha as usize;
        match (ha, hb) {
            (false, false) => {}
            (true, true) => {
                let dt = ((a.t - b.t).abs() / a.t.max(1e-6)) as f64;
                if a.kind != b.kind || a.slot != b.slot {
                    c.id_mismatch += 1;
                    if dt > 1e-5 {
                        c.id_mismatch_not_tie += 1;
                    }
                } else {
                    c.max_rel_t = c.max_rel_t.max(dt);
                    c.t_over_tol += (dt > T_TOL) as usize;
                }
            }
            _ => c.hit_miss_mismatch += 1,
        }
    }
    c
}

/// A few mismatches per 10^5 rays are allowed: rays that graze a sphere or pass within rounding of a shared triangle edge are decided
/// differently by two correct traversals.
fn ray_budget(rays: usize) -> usize {
    ((rays as f64 * 5e-5).ceil() as usize).max(3)
}

struct RaySet {
    name: &'static str,
    cmp: RayCmp,
    t1_ms: f64,
    t2_ms: f64,
    boxes: usize,
    rq_build_ms: f64,
}

/// T1 against T2 on the rays of one scene of the BVH check: the same kind of closest hit, the same primitive, the same distance.
fn ray_case(
    t1: &PathTracer,
    t2: &PathTracer,
    name: &'static str,
    nt: usize,
    ns: usize,
    nc: usize,
    nrays: usize,
    seed: u64,
) -> Result<RaySet, String> {
    let mut rng = Rng(seed);
    let geom = random_geom(&mut rng, nt, ns, nc);
    let light = PtLighting::uniform([1.0; 3]);
    let sc1 = t1.prepare(&geom, &light, BuildQuality::High)?;
    let sc2 = t2.prepare_with_rq(&geom, &light, BuildQuality::High)?;
    if !sc2.has_rq() {
        return Err(format!(
            "{name}: no acceleration structures ({})",
            sc2.rq_error.as_deref().unwrap_or("unknown reason")
        ));
    }
    let space = sc1.space();
    let mut rays: Vec<([f32; 3], [f32; 3])> = Vec::with_capacity(nrays);
    for i in 0..nrays {
        let o = [rng.range(-1.6, 1.6), rng.range(-1.6, 1.6), rng.range(-1.6, 1.6)];
        // half aimed at random points in the box (many hits), half random directions
        let d = if i % 2 == 0 {
            let p = [rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)];
            norm3([p[0] - o[0], p[1] - o[1], p[2] - o[2]])
        } else {
            rng.unit()
        };
        rays.push((space.to_render([o[0] as f32, o[1] as f32, o[2] as f32]), {
            let d = norm3(d);
            [d[0] as f32, d[1] as f32, d[2] as f32]
        }));
    }
    // the first trace of each tier warms it up, the second is timed
    let a = t1.trace_rays_tier(Tier::T1, &sc1, &rays)?;
    let tm = Instant::now();
    t1.trace_rays_tier(Tier::T1, &sc1, &rays)?;
    let t1_ms = tm.elapsed().as_secs_f64() * 1e3;
    let b = t2.trace_rays_tier(Tier::T2, &sc2, &rays)?;
    let tm = Instant::now();
    t2.trace_rays_tier(Tier::T2, &sc2, &rays)?;
    let t2_ms = tm.elapsed().as_secs_f64() * 1e3;
    Ok(RaySet {
        name,
        cmp: compare_rays(&a, &b),
        t1_ms,
        t2_ms,
        boxes: sc2.rq.as_ref().map_or(0, |r| r.boxes),
        rq_build_ms: sc2.rq_build_ms(),
    })
}

fn rays_check(t1: &PathTracer, t2: &PathTracer, quick: bool) -> Result<Value, String> {
    let s = if quick { 1 } else { 6 };
    let nrays = 20_000 * s;
    // with the spheres and capsules on the BVH, a scene without triangles has no acceleration structure: T2 renders it with the T1
    // traversal, so there is nothing to compare
    let bvh_layout = !t2.rq_procedural().unwrap_or(true);
    let cases: [(&'static str, usize, usize, usize, u64); 4] = [
        ("triangles", 1000 * s, 0, 0, 11),
        ("spheres", 0, 400 * s, 0, 12),
        ("capsules", 0, 0, 300 * s, 13),
        ("mixed", 600 * s, 250 * s, 200 * s, 14),
    ];
    let mut sets = Vec::new();
    let mut skipped = Vec::new();
    for (name, nt, ns, nc, seed) in cases {
        if bvh_layout && nt == 0 {
            skipped.push(name);
            continue;
        }
        sets.push(ray_case(t1, t2, name, nt, ns, nc, nrays, seed)?);
    }
    let mut pass = true;
    let rows: Vec<Value> = sets
        .iter()
        .map(|r| {
            let budget = ray_budget(r.cmp.rays);
            let ok = r.cmp.hit_miss_mismatch <= budget && r.cmp.id_mismatch_not_tie <= budget && r.cmp.t_over_tol <= budget;
            pass &= ok;
            json!({"scene": r.name, "rays": r.cmp.rays, "hits_t1": r.cmp.hits_t1, "hit_miss_mismatch": r.cmp.hit_miss_mismatch, "id_mismatch": r.cmp.id_mismatch,
                   "id_mismatch_not_a_tie": r.cmp.id_mismatch_not_tie, "max_rel_t_same_id": r.cmp.max_rel_t, "t_over_tolerance": r.cmp.t_over_tol, "allowed_mismatches": budget,
                   "t1_trace_ms": r.t1_ms, "t2_trace_ms": r.t2_ms, "speedup_t2": r.t1_ms / r.t2_ms.max(1e-9), "boxes": r.boxes, "rq_build_ms": r.rq_build_ms, "pass": ok})
        })
        .collect();
    Ok(
        json!({"pass": pass, "procedural_boxes": t2.rq_procedural(), "tolerance_rel_t": T_TOL, "cases": rows, "skipped_without_triangles": skipped}),
    )
}

/// A camera of the viewer type for the scene `g` looking from `eye` at `target` (z up), 48 degrees field of view over the height.
fn camera_for(g: &PtGeometry, eye: [f64; 3], target: [f64; 3], w: u32, h: u32) -> PtCamera {
    let space = g.render_space();
    let f = norm3([target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]]);
    let r = norm3([f[1], -f[0], 0.0]);
    let up = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]];
    let to_r = |p: [f64; 3]| {
        [
            ((p[0] - space.center[0]) / space.radius) as f32,
            ((p[1] - space.center[1]) / space.radius) as f32,
            ((p[2] - space.center[2]) / space.radius) as f32,
        ]
    };
    let v = |a: [f64; 3]| [a[0] as f32, a[1] as f32, a[2] as f32];
    let focal = (h as f64 * 0.5) / (24f64.to_radians()).tan();
    PtCamera {
        o: to_r(eye),
        f: v(f),
        r: v(r),
        u: v(up),
        c: [w as f32 * 0.5, h as f32 * 0.5],
        scale: focal as f32,
        ortho: false,
        width: w,
        height: h,
    }
}

fn ground(g: &mut PtGeometry, half: f64, rgb: [u8; 3]) {
    let c = [[-half, -half, 0.0], [half, -half, 0.0], [half, half, 0.0], [-half, half, 0.0]];
    for idx in [[0, 1, 2], [0, 2, 3]] {
        g.tris.push(PtTri {
            v: idx.map(|i| c[i]),
            n: [[0.0, 0.0, 1.0]; 3],
            rgba: [[rgb[0], rgb[1], rgb[2], 255]; 3],
            val: [f32::NAN; 3],
            mat: 0,
            unlit: false,
            no_shadow: false,
        });
    }
}

/// Spheres of every material kind, a capsule, a ground plane, a Sun and an environment map (the demo scene of the checks).
fn scene_demo(w: u32, h: u32) -> (PtGeometry, PtLighting, PtCamera) {
    let mut g = PtGeometry::default();
    let rgba = |c: [u8; 3]| [c[0], c[1], c[2], 255];
    ground(&mut g, 6.0, [170, 170, 165]);
    let sph = |g: &mut PtGeometry, c: [f64; 3], r: f64, col: [u8; 3], m: PtMaterial| {
        let mat = g.add_material(m);
        g.spheres.push(PtSphere { c, r, q: [1.0, 0.0, 0.0, 0.0], rgba: [rgba(col); 2], mat });
    };
    sph(&mut g, [-2.2, 0.0, 0.8], 0.8, [200, 60, 50], PtMaterial::LAMBERT);
    sph(&mut g, [-0.7, -0.6, 0.8], 0.8, [240, 190, 90], PtMaterial::pbr(1.0, 0.25));
    sph(&mut g, [1.1, 0.2, 0.8], 0.8, [255, 255, 255], PtMaterial::glass(1.5));
    sph(&mut g, [2.6, -0.5, 0.5], 0.5, [90, 150, 230], PtMaterial::pbr(0.0, 0.35));
    sph(&mut g, [0.2, 1.8, 2.4], 0.3, [255, 255, 255], PtMaterial::emissive([14.0, 11.0, 7.0]));
    let m = g.add_material(PtMaterial::pbr(0.0, 0.6));
    g.capsules.push(PtCapsule {
        a: [-2.8, -1.6, 0.15],
        b: [2.8, -1.6, 0.15],
        r: 0.15,
        rgba: rgba([90, 200, 120]),
        mat: m,
    });
    let th = 40f64.to_radians();
    let ph = 120f64.to_radians();
    let light = PtLighting {
        sun: Some(SunLight {
            dir: [th.sin() * ph.cos(), th.sin() * ph.sin(), th.cos()],
            irradiance: 2.0,
            radius: pt_scene::SUN_RADIUS,
            color: [1.0, 0.96, 0.9],
        }),
        env: Environment::Hdri(Arc::new(HdriMap::procedural(256, 128))),
        stage: Stage::default(),
    };
    let cam = camera_for(&g, [3.5, -7.5, 3.2], [0.0, 0.0, 0.7], w, h);
    (g, light, cam)
}

/// A colormapped sphere mesh over a ground plane with a translucent square between it and the Sun, and a capsule: the triangle path
/// of the ray queries (candidates of translucent triangles in the shadow rays, hardware barycentrics for the colormap).
fn scene_mesh(w: u32, h: u32) -> (PtGeometry, PtLighting, PtCamera) {
    let mut g = PtGeometry::default();
    ground(&mut g, 6.0, [190, 190, 185]);
    // octahedron refined 4 times, pushed onto the unit sphere about (0, 0, 1)
    let ax = [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]];
    let faces = [[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]];
    let mut tris: Vec<[[f64; 3]; 3]> = faces.iter().map(|f| f.map(|i| ax[i])).collect();
    for _ in 0..4 {
        let mut next = Vec::with_capacity(tris.len() * 4);
        for t in &tris {
            let m = |a: [f64; 3], b: [f64; 3]| norm3([a[0] + b[0], a[1] + b[1], a[2] + b[2]]);
            let (ab, bc, ca) = (m(t[0], t[1]), m(t[1], t[2]), m(t[2], t[0]));
            next.extend([[t[0], ab, ca], [ab, t[1], bc], [ca, bc, t[2]], [ab, bc, ca]]);
        }
        tris = next;
    }
    for t in tris {
        let v = t.map(|p| [p[0], p[1], p[2] + 1.0]);
        g.tris.push(PtTri {
            v,
            n: t.map(|p| [p[0] as f32, p[1] as f32, p[2] as f32]),
            rgba: [white(); 3],
            val: v.map(|p| (0.5 * p[2]) as f32),
            mat: 0,
            unlit: false,
            no_shadow: false,
        });
    }
    // translucent square above the sphere
    let c = [[-1.4, -1.4, 2.6], [1.4, -1.4, 2.6], [1.4, 1.4, 2.6], [-1.4, 1.4, 2.6]];
    for idx in [[0, 1, 2], [0, 2, 3]] {
        g.tris.push(PtTri {
            v: idx.map(|i| c[i]),
            n: [[0.0, 0.0, 1.0]; 3],
            rgba: [[230, 120, 60, 110]; 3],
            val: [f32::NAN; 3],
            mat: 0,
            unlit: false,
            no_shadow: false,
        });
    }
    g.capsules.push(PtCapsule { a: [-3.0, 1.8, 0.2], b: [3.0, 1.2, 0.2], r: 0.2, rgba: [70, 120, 210, 255], mat: 0 });
    g.spheres.push(PtSphere {
        c: [2.4, -1.2, 0.5],
        r: 0.5,
        q: [1.0, 0.0, 0.0, 0.0],
        rgba: [[240, 200, 80, 255]; 2],
        mat: 0,
    });
    let light = PtLighting::key_light(norm3([0.35, -0.25, 0.9]));
    let cam = camera_for(&g, [5.0, -6.5, 4.0], [0.0, 0.0, 1.0], w, h);
    (g, light, cam)
}

/// Statistics of the difference of two renders over the red, green and blue sums per sample.
struct Diff {
    rms: f64,
    l1: f64,
    mean: f64,
    /// samples per pixel whose camera ray hit geometry in one and not the other (fraction of all samples)
    coverage: f64,
}

fn diff(a: &PtRender, b: &PtRender) -> Diff {
    let (spp_a, spp_b) = (a.spp.max(1) as f64, b.spp.max(1) as f64);
    let (mut s2, mut s1, mut sm, mut cov) = (0f64, 0f64, 0f64, 0f64);
    let n = (a.width * a.height) as f64;
    for (pa, pb) in a.accum.chunks_exact(4).zip(b.accum.chunks_exact(4)) {
        for k in 0..3 {
            let d = pa[k] as f64 / spp_a - pb[k] as f64 / spp_b;
            s2 += d * d;
            s1 += d.abs();
            sm += d;
        }
        cov += (pa[3] as f64 / spp_a - pb[3] as f64 / spp_b).abs();
    }
    Diff { rms: (s2 / (3.0 * n)).sqrt(), l1: s1 / (3.0 * n), mean: sm / (3.0 * n), coverage: cov / n }
}

fn diff_png(out: &Path, a: &PtRender, b: &PtRender) -> Result<(), String> {
    let (spp_a, spp_b) = (a.spp.max(1) as f32, b.spp.max(1) as f32);
    let mut rgba = vec![255u8; (a.width * a.height * 4) as usize];
    for (i, (pa, pb)) in a.accum.chunks_exact(4).zip(b.accum.chunks_exact(4)).enumerate() {
        for k in 0..3 {
            // 16 times the difference of the mean radiance
            let d = 16.0 * (pa[k] / spp_a - pb[k] / spp_b).abs();
            rgba[4 * i + k] = (d.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        }
    }
    write_png(out, a.width, a.height, &rgba)
}

/// One image scene: four renders at one sample count (T1 and T2, two seeds each), the noise level from the two T1 seeds.
fn image_case(
    pt: &PathTracer,
    name: &str,
    scene: (PtGeometry, PtLighting, PtCamera),
    mode: ColorMode,
    exposure_note: &str,
    spp: u32,
    out: &Path,
) -> Result<Value, String> {
    let (geom, light, cam) = scene;
    let sc = pt.prepare_with_rq(&geom, &light, BuildQuality::Medium)?;
    if !sc.has_rq() {
        return Err(format!(
            "{name}: no acceleration structures ({})",
            sc.rq_error.as_deref().unwrap_or("unknown reason")
        ));
    }
    let render = |tier: TierChoice, seed: u32| {
        pt.render(&sc, &cam, &PtOptions { spp, max_depth: 8, seed, mode, exposure_ev: 0.0, tier, ..Default::default() })
    };
    let a1 = render(TierChoice::T1, 1)?;
    let a2 = render(TierChoice::T1, 2)?;
    let b1 = render(TierChoice::T2, 1)?;
    let b2 = render(TierChoice::T2, 2)?;
    let noise = diff(&a1, &a2); // two independent T1 estimates: the noise level of a difference
    let same = diff(&b1, &a1); // same random numbers: only the traversal differs
    let cross = diff(&b2, &a1); // independent: noise plus any bias
    let noise_t2 = diff(&b1, &b2);
    let n_px = (a1.width * a1.height) as f64;
    // the mean difference of independent images has the standard deviation noise_rms / sqrt(pixels)
    let bias_limit = 5.0 * noise.rms / n_px.sqrt();
    let ok_same = same.rms < noise.rms;
    let ok_cross = cross.l1 <= 1.1 * noise.l1 && cross.rms <= 1.25 * noise.rms;
    let ok_bias = cross.mean.abs() <= bias_limit.max(1e-7);
    let ok_cov = same.coverage < 1e-4;
    let ok = ok_same && ok_cross && ok_bias && ok_cov && a1.stats.bad_samples == 0 && b1.stats.bad_samples == 0;
    let png = |tag: &str| out.join(format!("g3_{name}_{tag}.png"));
    let bg = [236, 239, 245];
    write_png(&png("t1"), a1.width, a1.height, &a1.to_rgba8(bg, mode, 0.0))?;
    write_png(&png("t2"), b1.width, b1.height, &b1.to_rgba8(bg, mode, 0.0))?;
    diff_png(&png("diff16"), &a1, &b1)?;
    Ok(json!({
        "scene": name, "image": [a1.width, a1.height], "spp": spp, "color_mode": mode, "note": exposure_note,
        "noise_rms_t1_vs_t1": noise.rms, "noise_rms_t2_vs_t2": noise_t2.rms, "noise_l1_t1_vs_t1": noise.l1,
        "same_seed_rms_t2_vs_t1": same.rms, "same_seed_over_noise": same.rms / noise.rms.max(1e-30),
        "cross_seed_rms": cross.rms, "cross_seed_l1": cross.l1, "cross_over_noise_rms": cross.rms / noise.rms.max(1e-30), "cross_over_noise_l1": cross.l1 / noise.l1.max(1e-30),
        "mean_difference": cross.mean, "mean_difference_limit_5_sigma": bias_limit, "coverage_difference_per_sample": same.coverage,
        "criteria": {"same_seed_rms_below_noise": ok_same, "cross_seed_consistent_with_noise": ok_cross, "no_bias": ok_bias, "coverage_equal": ok_cov},
        "t1": {"gpu_ms": a1.stats.gpu_ms, "ms_per_spp": a1.stats.ms_per_spp_median, "mrays_per_s": a1.stats.mrays_per_s, "rays": a1.stats.rays, "tier": a1.stats.tier, "bad_samples": a1.stats.bad_samples},
        "t2": {"gpu_ms": b1.stats.gpu_ms, "ms_per_spp": b1.stats.ms_per_spp_median, "mrays_per_s": b1.stats.mrays_per_s, "rays": b1.stats.rays, "tier": b1.stats.tier, "bad_samples": b1.stats.bad_samples},
        "speedup_t2_gpu": a1.stats.gpu_ms / b1.stats.gpu_ms.max(1e-9),
        "rq_build_ms": sc.rq_build_ms(), "triangles": sc.stats().triangles, "spheres": sc.stats().spheres, "capsules": sc.stats().capsules,
        "png": {"t1": png("t1").display().to_string(), "t2": png("t2").display().to_string(), "diff_x16": png("diff16").display().to_string()},
        "pass": ok,
    }))
}

fn images_check(pt: &PathTracer, quick: bool, out: &Path) -> Result<Value, String> {
    let spp = if quick { 256 } else { 4096 };
    let (w, h) = (192u32, 108u32);
    let cases = [
        image_case(
            pt,
            "demo",
            scene_demo(w, h),
            ColorMode::Cinematic,
            "every material kind, Sun and environment map, spheres and a capsule as procedural boxes",
            spp,
            out,
        )?,
        image_case(
            pt,
            "mesh",
            scene_mesh(w, h),
            ColorMode::DataFaithful,
            "colormapped triangles, translucent square (shadow-ray candidates), capsule and sphere",
            spp,
            out,
        )?,
    ];
    let pass = cases.iter().all(|c| c["pass"].as_bool().unwrap_or(false));
    Ok(
        json!({"pass": pass, "spp": spp, "criterion": "same-seed T2 vs T1 RMS below the noise (RMS of two T1 seeds); independent seeds consistent with the noise (L1 within 10 %, RMS within 25 %); mean difference within 5 sigma; equal coverage", "cases": cases}),
    )
}

/// The ray-query tier against the compute-shader tier.
///
/// * `rays`: the four scenes of the BVH check (triangles, spheres, capsules, mixed) with the same random rays (120 000 per scene,
///   20 000 with `quick`): hit / miss, primitive and distance of T2 against T1, for the procedural-box layout and for the layout with
///   the spheres and capsules on the BVH (`rays_bvh_spheres`).
/// * `images`: a demo scene and a colormapped mesh scene at 4096 spp (256 with `quick`), T1 and T2 with two seeds each: the
///   difference of T2 and T1 is below the noise level estimated from the two T1 seeds.
///
/// `render_check.json`-style output goes to `out/g3_check.json`; the images to `out/g3_*.png` (T1, T2 and 16 times the difference).
/// Without ray queries on the adapter (or with `OMP_RENDER_NO_RQ=1`) the result is `{"pass": true, "skipped": true, ...}`.
pub fn check_g3(out: &Path, quick: bool) -> Value {
    let t0 = Instant::now();
    let report = (|| -> Result<Value, String> {
        std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
        let pt = pt::shared()?;
        let adapter = pt.adapter();
        if !pt.rd.request.ray_queries || pt.rd.caps.overrides.no_rq {
            return Ok(json!({"pass": true, "skipped": true, "adapter": adapter, "reason": pt.rq_error(), "caps": pt.rd.caps.summary_line()}));
        }
        if let Err(e) = pt.ensure_rq_pipes() {
            return Ok(json!({"pass": false, "adapter": adapter, "error": format!("the device has ray queries but the T2 pipelines failed: {e}")}));
        }
        let main_procedural = pt.rq_procedural().unwrap_or(true);
        // the other placement of the spheres and capsules, on the same device
        let alt = PathTracer::with_procedural(pt.rd.clone(), !main_procedural)?;
        let rays_main = rays_check(&pt, &pt, quick).unwrap_or_else(|e| json!({"pass": false, "error": e}));
        let rays_alt = match alt.ensure_rq_pipes() {
            Ok(_) => rays_check(&pt, &alt, quick).unwrap_or_else(|e| json!({"pass": false, "error": e})),
            Err(e) => json!({"pass": false, "error": e}),
        };
        let images = images_check(&pt, quick, out).unwrap_or_else(|e| json!({"pass": false, "error": e}));
        let (rays_proc, rays_bvh) = if main_procedural { (rays_main, rays_alt) } else { (rays_alt, rays_main) };
        let pass = rays_proc["pass"].as_bool().unwrap_or(false) && rays_bvh["pass"].as_bool().unwrap_or(false) && images["pass"].as_bool().unwrap_or(false);
        Ok(json!({
            "pass": pass, "quick": quick, "adapter": adapter, "backend": pt.rd.caps.adapter.backend,
            "default_placement": if main_procedural { "procedural boxes" } else { "spheres and capsules on the BVH" },
            "rays": rays_proc, "rays_bvh_spheres": rays_bvh, "images": images,
        }))
    })()
    .unwrap_or_else(|e| json!({"pass": false, "error": e}));
    let mut report = report;
    report["seconds"] = json!(t0.elapsed().as_secs_f64());
    let _ = std::fs::write(out.join("g3_check.json"), serde_json::to_string_pretty(&report).unwrap_or_default());
    report
}
