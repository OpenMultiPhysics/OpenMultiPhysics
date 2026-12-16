//! Camera paths of an image sequence ([`super::export`]): one camera per frame from a fixed camera, an orbit (turntable) around the
//! fit target of the model, keyframes interpolated with a cubic Hermite spline (Catmull-Rom tangents), or a camera that follows a
//! body, a mesh or a particle cloud by name.
//!
//! A path never builds a [`super::project::Cam`]: it returns the [`CameraSpec`] of the frame (a [`CameraParams`] with explicit eye,
//! target, up and field of view for the animated paths), which the still renderer turns into the camera of the image size. Every
//! frame of an animated path uses the same target and distance, taken from the bounds of all frames of the job ([`PathCtx`]), so the
//! framing does not breathe with the moving parts.

use super::baseline;
use super::export::{CameraParams, CameraSpec};
use super::project::Cam;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Default yaw of the viewer's thumbnail camera [rad] (the start of an orbit).
const YAW0: f64 = -0.9;
/// Default pitch of the viewer's thumbnail camera [rad].
const PITCH0: f64 = 0.45;
/// Default field of view of the viewer [rad] over the smaller image side.
const FOV0: f64 = 0.8;

/// A camera at a simulation time of a keyframed path. `cam` may give the eye and target or the orbit (yaw, pitch, distance around the
/// target); what it leaves out comes from the fit of the model, as for `--camera`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CameraKey {
    /// simulation time [s]
    pub t: f64,
    pub cam: CameraParams,
}

/// Where the camera is in the frames of a sequence.
#[derive(Clone, Debug)]
pub enum CameraPath {
    /// one camera for all frames (the fit of each frame for [`CameraSpec::Fit`], as `--all-frames` has always done)
    Fixed(CameraSpec),
    /// turntable around the fit target at the distance of the thumbnail view: `turns` revolutions (negative: the other way) over the
    /// frames from the yaw of the thumbnail camera, at `elevation_deg` (default: the thumbnail pitch). With a whole number of turns
    /// the frames are spaced so that the sequence loops: the next frame after the last would be the first one.
    Orbit { turns: f64, elevation_deg: Option<f64> },
    /// the cameras at their simulation times; between them eye, target, up and field of view follow a cubic Hermite spline through the
    /// keys, outside the first and last key the camera rests
    Keyframes(Vec<CameraKey>),
    /// looks at the body, mesh or particle cloud called `body` (its pose in the frame) from the point `offset` [m] (world axes) away
    /// from it; a zero offset is the direction and distance of the thumbnail view
    Follow { body: String, offset: [f64; 3] },
}

impl Default for CameraPath {
    fn default() -> Self {
        CameraPath::Fixed(CameraSpec::Fit)
    }
}

/// What the paths need to know about the scene: the center of the bounds of all frames and the distance of the thumbnail view.
#[derive(Clone, Copy, Debug)]
pub struct PathCtx {
    pub center: [f64; 3],
    /// orbit distance [m]
    pub dist: f64,
}

impl PathCtx {
    /// From the bounding box `lo`, `hi` of the model over the frames.
    pub fn from_bounds(lo: [f64; 3], hi: [f64; 3]) -> PathCtx {
        let (center, fit) = baseline::fit_box(lo, hi);
        PathCtx { center, dist: fit * 0.62 }
    }
}

/// A camera pose: eye, target, up [m] and field of view [deg].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    pub eye: [f64; 3],
    pub target: [f64; 3],
    pub up: [f64; 3],
    pub fov: f64,
}

/// The pose that `p` describes for a scene with the context `ctx` (what the still renderer makes of it: eye and target when given,
/// else the orbit around the target, the default of every missing value from the thumbnail view).
pub fn pose_of(p: &CameraParams, ctx: &PathCtx) -> Pose {
    let target = p.target.unwrap_or(ctx.center);
    let eye = p.eye.unwrap_or_else(|| {
        Cam::basis(
            p.yaw.map_or(YAW0, f64::to_radians),
            p.pitch.map_or(PITCH0, f64::to_radians),
            p.dist.unwrap_or(ctx.dist),
            target,
        )
        .3
    });
    Pose { eye, target, up: p.up.unwrap_or([0.0, 0.0, 1.0]), fov: p.fov.unwrap_or(FOV0.to_degrees()) }
}

/// The orbit camera of the path parameter `s` (0 at the first frame, 1 after `turns` revolutions).
pub fn orbit_params(turns: f64, elevation_deg: Option<f64>, ctx: &PathCtx, s: f64) -> CameraParams {
    CameraParams {
        target: Some(ctx.center),
        yaw: Some(YAW0.to_degrees() + 360.0 * turns * s),
        pitch: Some(elevation_deg.unwrap_or(PITCH0.to_degrees())),
        dist: Some(ctx.dist),
        ..Default::default()
    }
}

impl CameraPath {
    /// Whether the cameras depend on the bounds of the model (everything but a fixed camera).
    pub fn needs_bounds(&self) -> bool {
        !matches!(self, CameraPath::Fixed(_))
    }

    /// The name of the followed object (None for the other paths).
    pub fn follow_name(&self) -> Option<&str> {
        match self {
            CameraPath::Follow { body, .. } => Some(body),
            _ => None,
        }
    }

    /// Checks the parameters of the path.
    pub fn validate(&self) -> Result<(), String> {
        match self {
            CameraPath::Fixed(_) => Ok(()),
            CameraPath::Orbit { turns, elevation_deg } => {
                if !turns.is_finite() {
                    return Err("orbit: turns must be a number".to_string());
                }
                match elevation_deg {
                    Some(e) if !(e.is_finite() && e.abs() < 90.0) => {
                        Err(format!("orbit: the elevation must be inside (-90, 90) degrees (got {e})"))
                    }
                    _ => Ok(()),
                }
            }
            CameraPath::Keyframes(keys) => {
                if keys.is_empty() {
                    return Err("keyframes: no keys".to_string());
                }
                if let Some(k) = keys.iter().find(|k| !k.t.is_finite()) {
                    return Err(format!("keyframes: a key time is not a number ({})", k.t));
                }
                let mut ts: Vec<f64> = keys.iter().map(|k| k.t).collect();
                ts.sort_by(f64::total_cmp);
                match ts.windows(2).find(|w| w[1] <= w[0]) {
                    Some(w) => Err(format!("keyframes: two keys at t = {} s", w[0])),
                    None => Ok(()),
                }
            }
            CameraPath::Follow { body, offset } => {
                if body.trim().is_empty() {
                    return Err("follow: the name of the body is empty".to_string());
                }
                if offset.iter().any(|v| !v.is_finite()) {
                    return Err("follow: the offset must be numbers".to_string());
                }
                Ok(())
            }
        }
    }

    /// The path parameter of frame `k` of `n`: 0..1 over the sequence. An orbit of whole turns spaces the frames by 1 / n (the
    /// sequence loops), every other path by 1 / (n - 1) (the last frame is at 1).
    pub fn param(&self, k: usize, n: usize) -> f64 {
        if n <= 1 {
            return 0.0;
        }
        match self {
            CameraPath::Orbit { turns, .. } if turns.fract() == 0.0 => k as f64 / n as f64,
            _ => k as f64 / (n - 1) as f64,
        }
    }

    /// The camera of one frame: `s` is its path parameter ([`param`](Self::param)), `t` the simulation time of the frame and `follow`
    /// the position of the followed object in that frame (for [`CameraPath::Follow`]).
    pub fn spec_at(&self, ctx: &PathCtx, s: f64, t: f64, follow: Option<[f64; 3]>) -> Result<CameraSpec, String> {
        match self {
            CameraPath::Fixed(spec) => Ok(spec.clone()),
            CameraPath::Orbit { turns, elevation_deg } => {
                Ok(CameraSpec::Custom(orbit_params(*turns, *elevation_deg, ctx, s)))
            }
            CameraPath::Keyframes(keys) => Ok(CameraSpec::Custom(keyframe_params(keys, ctx, t))),
            CameraPath::Follow { body, offset } => {
                let p = follow.ok_or_else(|| format!("follow: '{body}' has no pose in this frame"))?;
                let off = if offset.iter().all(|v| *v == 0.0) {
                    Cam::basis(YAW0, PITCH0, ctx.dist, [0.0; 3]).3
                } else {
                    *offset
                };
                Ok(CameraSpec::Custom(CameraParams {
                    eye: Some([p[0] + off[0], p[1] + off[1], p[2] + off[2]]),
                    target: Some(p),
                    ..Default::default()
                }))
            }
        }
    }

    /// Parses `--camera-path`: `orbit`, `orbit:<turns>` or `orbit:<turns>:<elevation deg>`; `follow:<name>` or
    /// `follow:<name>:<dx>,<dy>,<dz>` (offset [m]); else keyframes as JSON (inline, starting with `[`, or the path of a file): a list of
    /// `{"t": seconds, "cam": {eye, target, up, fov, yaw, pitch, dist}}`.
    pub fn parse(arg: &str) -> Result<CameraPath, String> {
        let a = arg.trim();
        let path = if let Some(rest) = a.strip_prefix("orbit").filter(|r| r.is_empty() || r.starts_with(':')) {
            let mut it = rest.trim_start_matches(':').split(':').filter(|p| !p.is_empty());
            let num = |s: &str, what: &str| {
                s.trim().parse::<f64>().map_err(|_| format!("orbit: {what} expects a number (got '{s}')"))
            };
            let turns = it.next().map_or(Ok(1.0), |s| num(s, "turns"))?;
            let elevation_deg = it.next().map(|s| num(s, "elevation")).transpose()?;
            if it.next().is_some() {
                return Err("orbit: expected orbit[:turns[:elevation]]".to_string());
            }
            CameraPath::Orbit { turns, elevation_deg }
        } else if let Some(rest) = a.strip_prefix("follow:") {
            let offset_of = |s: &str| -> Option<[f64; 3]> {
                let v: Vec<f64> = s.split(',').map(|x| x.trim().parse::<f64>()).collect::<Result<_, _>>().ok()?;
                (v.len() == 3).then(|| [v[0], v[1], v[2]])
            };
            match rest.rsplit_once(':').and_then(|(b, o)| offset_of(o).map(|o| (b, o))) {
                Some((b, o)) => CameraPath::Follow { body: b.to_string(), offset: o },
                None => CameraPath::Follow { body: rest.to_string(), offset: [0.0; 3] },
            }
        } else {
            let text = if a.starts_with('[') {
                a.to_string()
            } else {
                std::fs::read_to_string(Path::new(a))
                    .map_err(|e| format!("--camera-path: not orbit, follow or a keyframe file ('{a}': {e})"))?
            };
            let keys: Vec<CameraKey> = serde_json::from_str(&text).map_err(|e| format!("bad keyframe JSON: {e}"))?;
            CameraPath::Keyframes(keys)
        };
        path.validate()?;
        Ok(path)
    }
}

/// Cubic Hermite interpolation through `(ts[i], vs[i])` at `t` with the finite-difference (Catmull-Rom) tangents of the neighbors
/// (one-sided at the ends); constant outside the keys. The values at the keys are reproduced exactly.
fn hermite<const N: usize>(ts: &[f64], vs: &[[f64; N]], t: f64) -> [f64; N] {
    let n = ts.len();
    if n == 1 || t <= ts[0] {
        return vs[0];
    }
    if t >= ts[n - 1] {
        return vs[n - 1];
    }
    let i = ts.partition_point(|x| *x <= t).saturating_sub(1).min(n - 2);
    let tangent = |k: usize| -> [f64; N] {
        let (a, b) = (k.saturating_sub(1), (k + 1).min(n - 1));
        let dt = ts[b] - ts[a];
        std::array::from_fn(|c| (vs[b][c] - vs[a][c]) / dt)
    };
    let (m0, m1) = (tangent(i), tangent(i + 1));
    let h = ts[i + 1] - ts[i];
    let u = (t - ts[i]) / h;
    let (u2, u3) = (u * u, u * u * u);
    let (h00, h10, h01, h11) = (2.0 * u3 - 3.0 * u2 + 1.0, u3 - 2.0 * u2 + u, -2.0 * u3 + 3.0 * u2, u3 - u2);
    std::array::from_fn(|c| h00 * vs[i][c] + h10 * h * m0[c] + h01 * vs[i + 1][c] + h11 * h * m1[c])
}

/// The camera at time `t` of the keys (sorted by time here): eye, target, up and field of view interpolated, the orthographic setting of
/// the key nearest in time.
pub fn keyframe_params(keys: &[CameraKey], ctx: &PathCtx, t: f64) -> CameraParams {
    let mut sorted: Vec<&CameraKey> = keys.iter().collect();
    sorted.sort_by(|a, b| a.t.total_cmp(&b.t));
    let ts: Vec<f64> = sorted.iter().map(|k| k.t).collect();
    let vs: Vec<[f64; 10]> = sorted
        .iter()
        .map(|k| {
            let p = pose_of(&k.cam, ctx);
            [p.eye[0], p.eye[1], p.eye[2], p.target[0], p.target[1], p.target[2], p.up[0], p.up[1], p.up[2], p.fov]
        })
        .collect();
    let v = hermite(&ts, &vs, t);
    let mut up = [v[6], v[7], v[8]];
    let len = (up[0] * up[0] + up[1] * up[1] + up[2] * up[2]).sqrt();
    if len > 1e-12 {
        up = up.map(|c| c / len);
    } else {
        up = [0.0, 0.0, 1.0];
    }
    let nearest = sorted.iter().min_by(|a, b| (a.t - t).abs().total_cmp(&(b.t - t).abs())).map(|k| k.cam.ortho);
    CameraParams {
        eye: Some([v[0], v[1], v[2]]),
        target: Some([v[3], v[4], v[5]]),
        up: Some(up),
        fov: Some(v[9]),
        ortho: nearest.flatten(),
        ..Default::default()
    }
}
