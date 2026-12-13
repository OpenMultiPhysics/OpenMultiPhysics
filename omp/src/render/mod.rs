//! GPU rendering of results: world-space render scene, compute path tracer (BVH traversal, optional hardware ray
//! queries), GPU geometry (mesh shaders with a compute fallback), volumes, denoising and offline export.
//!
//! Every hardware feature is optional: the renderer detects the adapter's capabilities at run time and falls back to
//! compute shaders, then to the CPU raster of the 3D viewer.

pub mod accel;
pub mod baseline;
pub mod camera_path;
pub mod cpu_raster;
pub mod denoise;
pub mod device;
pub mod env;
pub mod export;
pub mod geom;
pub mod gif;
pub mod gpu_caps;
pub mod hud;
pub mod live;
pub mod oidn;
pub mod preview;
pub mod project;
pub mod pt;
pub mod pt_check;
pub mod pt_rq;
pub mod pt_scene;
pub mod raster;
pub mod scene;
pub mod spike;
pub mod util;
pub mod volume;
