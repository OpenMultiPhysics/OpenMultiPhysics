//! The mesh geometry path of one mesh on one device: meshlets and per-frame data on the GPU, the MS or CX wrapper that the
//! selection ([`select`](super::select)) picked, and the readback of the deformed mesh as world triangles.
//!
//! FE meshes keep their topology over a run, so [`GeoMesh`] gets its meshlets from a [`MeshletCache`] once and only the
//! displacements and node values ([`MeshGeometry::write_frame`]) and the 224-byte parameter block
//! ([`MeshGeometry::write_params`]) are uploaded per frame.

use super::cx::Cx;
use super::ms::Ms;
use super::select::{PathChoice, select_path};
use super::{GeoGpu, GeoMesh, GeoParams};
use crate::device::RenderDevice;
use crate::gpu_caps::GeometryPath;
use std::sync::OnceLock;

pub struct MeshGeometry {
    choice: PathChoice,
    geo: GeoGpu,
    ms: Option<Ms>,
    cx: OnceLock<Result<Cx, String>>,
    triangles: Vec<[u32; 3]>,
    formats: (wgpu::TextureFormat, wgpu::TextureFormat, u32),
    /// world position of the origin of the mesh coordinates
    pub origin: [f64; 3],
}

impl MeshGeometry {
    /// Uploads `mesh` and builds the pipelines of the selected path (falling back from MS to CX to CPU when a pipeline does
    /// not build). With the CPU path no pipeline exists: [`record`](Self::record) fails and the caller projects on the CPU.
    pub fn new(
        rd: &RenderDevice,
        mesh: &GeoMesh,
        color: wgpu::TextureFormat,
        depth: wgpu::TextureFormat,
        samples: u32,
    ) -> Self {
        Self::with_choice(rd, mesh, color, depth, samples, select_path(rd))
    }

    pub fn with_choice(
        rd: &RenderDevice,
        mesh: &GeoMesh,
        color: wgpu::TextureFormat,
        depth: wgpu::TextureFormat,
        samples: u32,
        mut choice: PathChoice,
    ) -> Self {
        let geo = GeoGpu::upload(rd, mesh);
        let mut ms = None;
        let cx = OnceLock::new();
        let n_tris = mesh.triangles.len() as u32;
        if choice.path == GeometryPath::Ms {
            match Ms::new_msaa(rd, &geo, color, depth, samples) {
                Ok(m) => ms = Some(m),
                Err(e) => choice = choice.fallback(GeometryPath::Cx, &e),
            }
        }
        if choice.path == GeometryPath::Cx {
            match Cx::new_msaa(rd, &geo, n_tris, color, depth, samples) {
                Ok(c) => {
                    let _ = cx.set(Ok(c));
                }
                Err(e) => choice = choice.fallback(GeometryPath::Cpu, &e),
            }
        }
        Self {
            choice,
            geo,
            ms,
            cx,
            triangles: mesh.triangles.clone(),
            formats: (color, depth, samples),
            origin: mesh.origin,
        }
    }

    /// The path in use after the fallbacks, with the reason.
    pub fn choice(&self) -> &PathChoice {
        &self.choice
    }

    pub fn path(&self) -> GeometryPath {
        self.choice.path
    }

    /// Status line text of the 3D view.
    pub fn status(&self) -> String {
        self.choice.status()
    }

    pub fn write_params(&self, rd: &RenderDevice, p: &GeoParams) {
        self.geo.write_params(rd, p);
    }

    /// Uploads the displacements and node values of a frame (the only per-frame mesh data).
    pub fn write_frame(&self, rd: &RenderDevice, disp: &[[f32; 4]]) {
        self.geo.write_frame(rd, disp);
    }

    pub fn gpu(&self) -> &GeoGpu {
        &self.geo
    }

    /// The CX stage, built on first use (the path tracer needs its output also on devices that draw with MS).
    fn cx(&self, rd: &RenderDevice) -> Result<&Cx, String> {
        let (color, depth, samples) = self.formats;
        let n_tris = self.triangles.len() as u32;
        self.cx
            .get_or_init(|| Cx::new_msaa(rd, &self.geo, n_tris, color, depth, samples))
            .as_ref()
            .map_err(|e| e.clone())
    }

    /// Records one frame into `color` / `depth` (multisampled `color` resolves into `resolve`). Err on the CPU path.
    pub fn record(
        &self,
        rd: &RenderDevice,
        enc: &mut wgpu::CommandEncoder,
        color: &wgpu::TextureView,
        resolve: Option<&wgpu::TextureView>,
        depth: &wgpu::TextureView,
        clear: wgpu::Color,
    ) -> Result<(), String> {
        match self.choice.path {
            GeometryPath::Ms => {
                self.ms
                    .as_ref()
                    .ok_or("the MS path was not built")?
                    .record_resolve(rd, enc, color, resolve, depth, clear);
                Ok(())
            }
            GeometryPath::Cx => {
                self.cx(rd)?.record_resolve(rd, enc, color, resolve, depth, clear);
                Ok(())
            }
            GeometryPath::Cpu => Err("CPU path: project on the CPU".to_string()),
        }
    }

    /// Visible meshlets of the last frame (MS: from the task stage, CX: from the culling pass).
    pub fn read_visible(&self, rd: &RenderDevice) -> Option<u32> {
        match self.choice.path {
            GeometryPath::Ms => self.ms.as_ref()?.read_visible(rd).ok(),
            GeometryPath::Cx => self.cx(rd).ok()?.read_counts(rd).ok().map(|c| c.1),
            GeometryPath::Cpu => None,
        }
    }

    /// The deformed mesh as triangles in the coordinates of the mesh (`origin` + this = world): the whole mesh, no culling,
    /// with the displacement scale and displacements of the last [`write_params`](Self::write_params) /
    /// [`write_frame`](Self::write_frame). This is the input of the BVH of the path tracer; it runs the CX deformation pass
    /// also on devices that draw with mesh shaders.
    pub fn readback_triangles(&self, rd: &RenderDevice) -> Result<Vec<[[f32; 3]; 3]>, String> {
        let verts = self.cx(rd)?.read_deformed(rd)?;
        Ok(self
            .triangles
            .iter()
            .filter(|t| t.iter().all(|&i| (i as usize) < verts.len()))
            .map(|t| t.map(|i| [verts[i as usize][0], verts[i as usize][1], verts[i as usize][2]]))
            .collect())
    }
}
