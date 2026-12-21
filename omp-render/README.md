# `omp-render`: OpenMultiPhysics GPU Renderer & Compute Backends

`omp-render` provides the `wgpu`-based 3D visualization, offline path tracer, denoiser, HUD compositor, and native GPU compute backends for OpenMultiPhysics.

Keeping `wgpu`, `obvhs`, `exr`, and WGSL shaders in `omp-render` lets `omp-core` and `omp-fmu` build without GPU or graphics dependencies.

## What It Provides

* **3D scene, path tracing & spectral PBR (`src/scene.rs`, `src/pt_scene.rs`, `src/pt.rs`, `src/pt_rq.rs`, `src/spectral.rs`, `src/accel.rs`, `src/shaders/`):** world-space scene extraction, BVH construction (`obvhs`), compute path tracing with optional hardware ray queries, **4-wavelength stratified hero spectral PBR transport** (`pt_spectral.wgsl`, AM0/D65 solar spectra, Cauchy dispersion, thin-film iridescence, Hapke planetary regolith BRDF), anti-flash playback accumulation, HDR environments (`src/env.rs`), and camera paths (`src/camera_path.rs`).
* **Geometry, raster & volume rendering (`src/geom/`, `src/raster.rs`, `src/volume.rs`, `src/cpu_raster.rs`, `src/live.rs`, `src/preview.rs`):** GPU mesh/compute geometry rendering, volumetric fields, and a CPU raster fallback when no GPU adapter is available.
* **Denoising & export (`src/denoise.rs`, `src/oidn.rs`, `src/hud.rs`, `src/export.rs`, `src/gif.rs`):** real-time à-trous + temporal denoising, optional runtime-loaded Intel Open Image Denoise (OIDN), HUD compositing, and PNG, multi-layer OpenEXR, GIF, and MP4 export.
* **GPU solver backends (`src/pde_gpu/`, `src/sph_gpu.rs`):** native `wgpu` WGSL compute kernels for continuum PDE sparse CSR/Krylov solvers and DFSPH fluid simulation.

## Runtime Registration & Fallback

Binaries that include `omp-render` call `omp_render::register()` once at startup (see `src/lib.rs`). This registers:

1. `omp_render::pde_gpu` with `omp_core::pde::gpu::register_backend`
2. `omp_render::sph_gpu` with `omp_core::sph::gpu::register_backend`
3. Runtime `wgpu` adapter probing with `omp_core::preflight::register_gpu_probe`

All GPU hardware features are detected at runtime; if hardware ray queries or a compute adapter are unavailable, the renderer falls back to compute shaders and then to the CPU rasterizer.

## Testing

```bash
cargo test --release -p omp --test render
```

## License

Dual-licensed under the [MIT License](../LICENSE-MIT) or the [Apache License 2.0](../LICENSE-APACHE), at your option (SPDX: `MIT OR Apache-2.0`). Third-party graphics algorithms, colormaps, HDR environments, and optional OIDN notices are documented in [`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).
