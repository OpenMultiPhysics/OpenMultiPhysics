//! Choice of the geometry path mesh shaders (MS) if the device has them and they are not disabled, else
//! compute + indirect draw (CX), else the CPU projection of the 3D viewer.
//!
//! Environment (read once per call, all optional):
//! * `OMP_RENDER_NO_MS=1`: no mesh shaders (applied by `gpu_caps`, the device is created without them).
//! * `OMP_RENDER_NO_CX=1`: no compute geometry, use the CPU projection.
//! * `OMP_RENDER_GEOM=ms|cx|cpu`: ask for one path. A path the device cannot run falls back along MS, CX, CPU, and the
//!   reason says so.

use crate::device::RenderDevice;
use crate::gpu_caps::GeometryPath;
use serde::Serialize;

pub const ENV_FORCE: &str = "OMP_RENDER_GEOM";
pub const ENV_NO_CX: &str = "OMP_RENDER_NO_CX";

/// The path in use and why.
#[derive(Clone, Debug, Serialize)]
pub struct PathChoice {
    pub path: GeometryPath,
    /// one line: what decided (the status line of the 3D view shows [`status`](Self::status))
    pub reason: String,
    /// the value of `OMP_RENDER_GEOM`, if it was set
    pub requested: Option<String>,
}

impl PathChoice {
    pub fn label(&self) -> &'static str {
        match self.path {
            GeometryPath::Ms => "MS",
            GeometryPath::Cx => "CX",
            GeometryPath::Cpu => "CPU",
        }
    }

    /// The text of the status line, e.g. `geometry: MS (mesh shaders)`.
    pub fn status(&self) -> String {
        let what = match self.path {
            GeometryPath::Ms => "mesh shaders",
            GeometryPath::Cx => "compute + indirect draw",
            GeometryPath::Cpu => "CPU projection",
        };
        format!("geometry: {} ({what})", self.label())
    }

    /// The same path with another reason (when a path that was chosen failed to build).
    pub fn fallback(&self, path: GeometryPath, why: &str) -> PathChoice {
        PathChoice {
            path,
            reason: format!("{} failed ({why}); {}", self.label(), self.reason),
            requested: self.requested.clone(),
        }
    }
}

fn env_on(key: &str) -> bool {
    std::env::var(key).is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
}

/// The path for `rd` with the environment overrides.
pub fn select_path(rd: &RenderDevice) -> PathChoice {
    select_path_with(rd, std::env::var(ENV_FORCE).ok().as_deref(), env_on(ENV_NO_CX))
}

/// The path for `rd`; `force` is a requested path name (`ms`, `cx`, `cpu`), `no_cx` disables the compute paths.
pub fn select_path_with(rd: &RenderDevice, force: Option<&str>, no_cx: bool) -> PathChoice {
    let requested = force.map(|s| s.trim().to_ascii_lowercase()).filter(|s| !s.is_empty());
    let ms_ok = rd.request.mesh_shaders && rd.caps.geometry_path == GeometryPath::Ms && !no_cx;
    let cx_ok = rd.caps.features.compute_shaders && rd.caps.features.indirect_execution && !no_cx;
    let why_no_ms = if no_cx {
        format!("{ENV_NO_CX}=1")
    } else if rd.caps.overrides.no_ms {
        "OMP_RENDER_NO_MS=1".to_string()
    } else if !rd.request.mesh_shaders {
        "the device was created without mesh shaders".to_string()
    } else {
        "mesh shaders are not available".to_string()
    };
    let why_no_cx = if no_cx {
        format!("{ENV_NO_CX}=1")
    } else {
        "the adapter has no compute shaders with indirect execution".to_string()
    };
    let want = match requested.as_deref() {
        Some("ms") => GeometryPath::Ms,
        Some("cx") => GeometryPath::Cx,
        Some("cpu") => GeometryPath::Cpu,
        _ => GeometryPath::Ms,
    };
    let bad = requested.as_deref().filter(|r| !matches!(*r, "ms" | "cx" | "cpu"));
    let (path, reason) = match want {
        GeometryPath::Ms if ms_ok => (GeometryPath::Ms, "mesh shaders available".to_string()),
        GeometryPath::Ms | GeometryPath::Cx if cx_ok => {
            (GeometryPath::Cx, format!("no mesh shaders ({why_no_ms}); compute + indirect draw"))
        }
        GeometryPath::Cpu => (GeometryPath::Cpu, format!("{ENV_FORCE}=cpu")),
        _ => (GeometryPath::Cpu, format!("no mesh shaders ({why_no_ms}) and no compute geometry ({why_no_cx})")),
    };
    let mut reason = match (&requested, bad) {
        (Some(r), None) if path != want => format!("{ENV_FORCE}={r} is not available: {reason}"),
        (Some(r), None) => format!("{ENV_FORCE}={r}: {reason}"),
        _ => reason,
    };
    if let Some(b) = bad {
        reason = format!("{ENV_FORCE}={b} is not one of ms, cx, cpu (ignored); {reason}");
    }
    PathChoice { path, reason, requested }
}
