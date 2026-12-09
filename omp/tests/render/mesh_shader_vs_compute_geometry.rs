//! TODO mesh-shader against compute geometry (also: culling is conservative, GPU against CPU isosurface): the mesh-shader geometry path (MS) and the compute-shader fallback (CX) give the same image, culling does
//! not change the image, and the GPU marching cubes matches the CPU isosurface. Not written yet: the checks are being added
//! by another work item, and this file must not call an API that does not exist.
//!
//! Plan.
//! * MS vs CX: the raster preset of `fea_basic`, `fourbar`, `csg_bracket` and `mag_helmholtz_3d` through both paths
//!   (`OMP_RENDER_NO_MS=1` selects CX); require equal images, or at most 1/255 per channel on the edge pixels of the MSAA
//!   resolve, and no difference in the interior. Skips when the adapter does not report `EXPERIMENTAL_MESH_SHADER` (CI's
//!   lavapipe among them); the CX path alone runs everywhere with an adapter.
//! * Culling: the same scene with the meshlet culling on and off must give identical images (conservative culling).
//! * Meshlet builder (CPU, no adapter): every triangle is in exactly one meshlet, the caps on vertices and triangles hold, and
//!   bounds and normal cones contain their triangles; use the octasphere, the random soup and the example meshes of the other
//!   tests in this module.
//! * GPU vs CPU isosurface: the same scalar field and level through the GPU marching cubes and the CPU isosurface of
//!   `cfd3d.rs` give the same triangle count and a Hausdorff distance below 1e-4 of the domain size.

#[test]
#[ignore = "TODO: needs a check of the GPU geometry path (mesh shaders and compute fallback)"]
fn mesh_shader_and_compute_geometry_give_the_same_image() {
    unimplemented!("see the plan in the module documentation");
}
