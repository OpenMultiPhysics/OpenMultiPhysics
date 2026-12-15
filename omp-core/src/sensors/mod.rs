//! Body sensors: Chrono::Sensor components — IMU (`sens_imu`), GPS (`sens_gps`), camera (`sens_camera`), lidar
//! (`sens_lidar`) and radar (`sens_radar`) — plus the core Chrono contact wrench sensor (`sensor_contact`).
//!
//! Each sensor is mounted on a rigid body through its `body` interface (at a position `offset` in the body frame for
//! Chrono::Sensor components). Dynamic and contact sensors expose control-signal outputs (interfaces `ax` … `wz`,
//! `lat` … `up`, and `fn` … `fz` on `sensor_contact`) that can be wired directly to control blocks (`ctl_*`).
//!
//! # Readings (SI units)
//! * **IMU**: accelerometer, the specific force of the sensor point, `f = a_P − g` [m/s²] (a body at rest on a support
//!   reads +g upwards, a body in free fall reads zero), and gyroscope, the angular velocity of the body in the body frame
//!   [rad/s]. Both are sampled at `rate` and held between samples (zero-order hold). Noise: independent Gaussian
//!   noise of standard deviation `acc_noise` / `gyro_noise` added to every new sample, from a generator with the given
//!   `seed` (reproducible).
//! * **GPS**: position of the sensor point on a spherical Earth of radius R = 6 371 000 m about the reference
//!   (`lat0`, `lon0`, `alt0`): the model x axis points east, y north, z up, and
//!   `lat = lat0 + y/R`, `lon = lon0 + x/(R cos(lat))` (radians converted to degrees), `alt = alt0 + z`.
//!   The local offsets `east`, `north`, `up` [m] are recovered from the reading. Noise: Gaussian position error of
//!   standard deviation `noise` [m] per axis.
//! * **Camera / lidar / radar** (ray tracing backend needed, `omp_sensor_available() == 2`, except
//!   `sens_camera` with `render_fe_thermal = true` which also provides a portable pure-Rust software
//!   renderer): summary channels of the last frame (colour: mean RGB and luminance range; depth:
//!   mean, min, max depth and valid fraction; lidar: returns and range / intensity statistics; radar:
//!   detections, range statistics, mean relative speed and mean amplitude). When `store_raw` is
//!   enabled on a camera or lidar (off by default to keep results compact), each captured RGBA8/depth
//!   frame or XYZI point cloud is also retained in [`SensorRawCapture`] for `CaseResult::sensor_raw`,
//!   `pyomp` and export. By default Chrono::Sensor renders rigid bodies; enabling `render_fe_thermal`
//!   on `sens_camera` composites active FE/thermal meshes (colored over `[t_min_k, t_max_k]` via
//!   [`crate::colormap`]) directly into the camera RGBA and depth buffers.
//! * **Contact force sensor** (`sensor_contact`, works without `Chrono::Sensor`): per-body or per-body-pair contact
//!   wrench (`fn`, `ft`, `fx`, `fy`, `fz` [N], `tx`, `ty`, `tz` [N·m] about the body CoM, and `n_contacts` [-]) read
//!   directly from Chrono's `ChContactContainer`.

pub mod contact;
pub mod link;
pub mod vision;

pub use contact::CONTACT;
pub use vision::CTL_VISION_MEASURE;

use crate::library::{Cat, CompDef, Dim, Domain, ParamDef, Side, boolean, choice, int, interface, num, vec3};
use crate::model::{Project, StudyKind};
use crate::validate::Issue;

pub const IMU: &str = "sens_imu";
pub const GPS: &str = "sens_gps";
pub const CAMERA: &str = "sens_camera";
pub const LIDAR: &str = "sens_lidar";
pub const RADAR: &str = "sens_radar";

/// A captured raw RGBA8 camera frame (`sens_camera`, Color mode, `store_raw = true`).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct CameraRgbaFrame {
    /// Simulation time stamp when the frame was captured [s].
    pub t: f64,
    /// Image width [px].
    pub width: u32,
    /// Image height [px].
    pub height: u32,
    /// Packed RGBA8 pixels in row-major order (`4 * width * height` bytes, 0..=255 per channel).
    pub rgba: Vec<u8>,
}

/// A captured raw depth camera frame (`sens_camera`, Depth mode, `store_raw = true`).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct CameraDepthFrame {
    /// Simulation time stamp when the frame was captured [s].
    pub t: f64,
    /// Image width [px].
    pub width: u32,
    /// Image height [px].
    pub height: u32,
    /// Ray distance per pixel [m] in row-major order (`width * height` entries; misses hold camera `max_depth`).
    pub depth: Vec<f32>,
}

/// A captured raw LiDAR XYZI point cloud in the sensor frame (`sens_lidar`, `store_raw = true`).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct LidarPointCloud {
    /// Simulation time stamp when the scan was captured [s].
    pub t: f64,
    /// Valid returns as `[x, y, z, intensity]` (`x, y, z` in metres [m] in the sensor frame; `intensity` dimensionless [-]).
    pub points: Vec<[f32; 4]>,
}

/// Raw frame or point-cloud sequence captured by one sensor component when `store_raw = true`.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub enum SensorRawData {
    CameraRgba(Vec<CameraRgbaFrame>),
    CameraDepth(Vec<CameraDepthFrame>),
    Lidar(Vec<LidarPointCloud>),
}

/// Captured raw sensor buffers for one component, attached to `CaseResult::sensor_raw`.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct SensorRawCapture {
    /// Component name on the model map.
    pub comp: String,
    /// Component kind (`sens_camera` or `sens_lidar`).
    pub kind: String,
    /// Chronological sequence of captured frames or point clouds.
    pub data: SensorRawData,
}

impl SensorRawCapture {
    /// Number of captured frames or scans.
    pub fn len(&self) -> usize {
        match &self.data {
            SensorRawData::CameraRgba(v) => v.len(),
            SensorRawData::CameraDepth(v) => v.len(),
            SensorRawData::Lidar(v) => v.len(),
        }
    }

    /// Whether no frames or scans have been captured yet.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Most recently captured RGBA8 frame, if this capture holds color camera frames.
    pub fn latest_rgba(&self) -> Option<&CameraRgbaFrame> {
        match &self.data {
            SensorRawData::CameraRgba(v) => v.last(),
            _ => None,
        }
    }

    /// Most recently captured depth frame, if this capture holds depth camera frames.
    pub fn latest_depth(&self) -> Option<&CameraDepthFrame> {
        match &self.data {
            SensorRawData::CameraDepth(v) => v.last(),
            _ => None,
        }
    }

    /// Most recently captured LiDAR XYZI point cloud, if this capture holds LiDAR scans.
    pub fn latest_lidar(&self) -> Option<&LidarPointCloud> {
        match &self.data {
            SensorRawData::Lidar(v) => v.last(),
            _ => None,
        }
    }
}

/// Whether `kind` is a sensor component.
pub fn is_sensor(kind: &str) -> bool {
    matches!(kind, IMU | GPS | CAMERA | LIDAR | RADAR | CONTACT)
}

pub const CAMERA_MODES: &[&str] = &["Color (RGBA)", "Depth"];

/// Message of an unavailable Chrono::Sensor module.
pub const UNAVAILABLE: &str = "Chrono was built without Chrono::Sensor: reconfigure Chrono with -DCH_ENABLE_MODULE_SENSOR=ON, rebuild Chrono and the bridge";
/// Message of a missing ray tracing backend (camera, lidar).
pub const NO_RENDER: &str = "cameras, lidars and radars need a Chrono::Sensor ray tracing backend: reconfigure Chrono with -DCH_USE_SENSOR_METAL_RT=ON (macOS), -DCH_USE_SENSOR_OPTIX=ON (NVIDIA) or -DCH_USE_SENSOR_VULKAN_RT=ON, rebuild Chrono and the bridge. IMU and GPS work without a backend";

/// Control-signal interfaces of the readings of a sensor: (interface, result channel).
pub fn signal_outputs(kind: &str) -> &'static [(&'static str, &'static str)] {
    match kind {
        IMU => &[
            ("ax", "acceleration x"),
            ("ay", "acceleration y"),
            ("az", "acceleration z"),
            ("wx", "angular velocity x"),
            ("wy", "angular velocity y"),
            ("wz", "angular velocity z"),
        ],
        GPS => &[("lat", "latitude"), ("lon", "longitude"), ("alt", "altitude"), ("east", "east"), ("north", "north"), ("up", "up")],
        CONTACT => contact::SIGNALS,
        _ => &[],
    }
}

/// Result channel behind a signal interface of a sensor (for the control blocks that read it).
pub fn signal_channel(kind: &str, interface: &str) -> Option<&'static str> {
    signal_outputs(kind).iter().find(|(i, _)| *i == interface).map(|(_, c)| *c)
}

fn body_interface() -> crate::library::InterfaceDef {
    interface("body", Domain::Mech, false, Side::Left)
}

fn signal_interfaces(kind: &str) -> Vec<crate::library::InterfaceDef> {
    signal_outputs(kind).iter().map(|(i, _)| interface(i, Domain::Signal, true, Side::Right)).collect()
}

fn mount_params(orient: bool) -> Vec<ParamDef> {
    let mut p = vec![vec3("offset", "Mounting position (body frame)", "Mounting", "m", [0.0; 3]).help("Position of the sensor point relative to the body reference frame, in the body axes.")];
    if orient {
        p.push(num("yaw", "Mounting yaw", "Mounting", "deg", 0.0).help("Rotation of the view direction (sensor x axis) about the body z axis."));
        p.push(num("pitch", "Mounting pitch (down)", "Mounting", "deg", 0.0).help("Rotation of the view direction about the body y axis after the yaw: positive points the sensor down."));
    }
    p
}

/// Library entries.
pub fn defs() -> Vec<CompDef> {
    let mk = |kind: &'static str, name: &'static str, icon: &'static str, chrono: &'static str, description: &'static str, params: Vec<ParamDef>| CompDef {
        kind,
        name,
        dim: Dim::D3,
        cat: Cat::Analysis,
        also: &[],
        icon,
        chrono,
        description,
        interfaces: {
            let mut v = vec![body_interface()];
            v.extend(signal_interfaces(kind));
            v
        },
        params,
    };
    vec![
        mk(
            IMU,
            "IMU (accelerometer + gyroscope)",
            "⟳",
            "Chrono::Sensor ChAccelerometerSensor + ChGyroscopeSensor",
            "Inertial measurement unit on a rigid body: the accelerometer reads the specific force of the sensor point, a − g (m/s²; a body at rest reads +g up, a freely falling body reads zero) and the gyroscope the angular velocity in the body frame (rad/s). The readings are sampled at the sensor rate, held between samples, and can carry Gaussian noise (reproducible with the seed). The six readings are result channels and control-signal outputs (ax, ay, az, wx, wy, wz) for the control blocks. Needs a Transient study and Chrono::Sensor; the accelerometer follows Chrono's definition (the gravity term is rotated with the body), so for a rotating body read the angular velocity and the translational motion separately.",
            {
                let mut p = vec![
                    num("rate", "Sample rate", "Sampling", "Hz", 100.0).help("At most one sample per study step: choose a rate below 1 / step."),
                    num("acc_noise", "Accelerometer noise (σ)", "Noise", "m/s²", 0.0).help("Standard deviation of the Gaussian noise added to every new accelerometer sample (per axis)."),
                    num("gyro_noise", "Gyroscope noise (σ)", "Noise", "rad/s", 0.0).help("Standard deviation of the Gaussian noise added to every new gyroscope sample (per axis)."),
                    int("seed", "Random seed", "Noise", 1).help("Seed of the noise generator: the same seed gives the same noise."),
                ];
                p.extend(mount_params(false));
                p
            },
        ),
        mk(
            GPS,
            "GPS receiver",
            "⌖",
            "Chrono::Sensor ChGPSSensor",
            "GPS receiver on a rigid body: latitude, longitude (degrees) and altitude (m) of the sensor point on a spherical Earth about the reference position (model x east, y north, z up), plus the local east, north and up offsets (m). Sampled at the sensor rate and held between samples, with optional Gaussian position noise (reproducible with the seed). The six readings are result channels and control-signal outputs (lat, lon, alt, east, north, up). Needs a Transient study and Chrono::Sensor.",
            {
                let mut p = vec![
                    num("rate", "Sample rate", "Sampling", "Hz", 10.0).help("At most one sample per study step: choose a rate below 1 / step."),
                    num("lat0", "Reference latitude", "Reference", "deg", 43.07).help("Latitude of the model origin (positive north)."),
                    num("lon0", "Reference longitude", "Reference", "deg", -89.4).help("Longitude of the model origin (positive east)."),
                    num("alt0", "Reference altitude", "Reference", "m", 260.0).help("Altitude [m] above mean sea level at the model origin (z = 0); reported GPS altitude is alt0 + z."),
                    num("noise", "Position noise (σ)", "Noise", "m", 0.0).help("Standard deviation of the Gaussian position error per axis (east, north, up) of every new sample."),
                    int("seed", "Random seed", "Noise", 1).help("Seed of the noise generator: the same seed gives the same noise."),
                ];
                p.extend(mount_params(false));
                p
            },
        ),
        mk(
            CAMERA,
            "Camera",
            "◉",
            "Chrono::Sensor ChCameraSensor / ChDepthCamera + pure-Rust FE/thermal software overlay",
            "Camera on a rigid body that looks along the sensor x axis. Result channels are summaries of the last image: for colour the mean red, green and blue (0-255) and the darkest and brightest luminance, for depth the mean, nearest and farthest depth and the fraction of pixels with a hit, and the number of frames taken. Enable 'Store raw frames' (store_raw) to also retain the full RGBA8 or float depth buffers in CaseResult::sensor_raw for programmatic inspection or export (off by default to keep results compact). Enable 'Render FE / thermal overlay' (render_fe_thermal) to composite active finite-element meshes and nodal temperatures (mapped over [t_min_k, t_max_k]) onto the camera frames via a pure-Rust depth-buffered software rasterizer, which also acts as a portable software renderer when no Chrono::Sensor ray-tracing backend is available.",
            {
                let mut p = vec![
                    num("rate", "Frame rate", "Sampling", "Hz", 10.0).help("Camera capture rate [Hz] (must be > 0). At most one frame is captured per study step; choose a rate below 1 / step."),
                    choice("mode", "Image", "Camera", CAMERA_MODES, CAMERA_MODES[0]).help("Color (RGBA): 8-bit RGBA colour image with mean RGB and luminance summary channels. Depth: per-pixel ray distance [m] with nearest, farthest, mean depth and hit fraction."),
                    int("width", "Width", "Camera", 64).help("Image width in pixels."),
                    int("height", "Height", "Camera", 48).help("Image height in pixels."),
                    num("fov", "Horizontal field of view", "Camera", "deg", 60.0).help("Horizontal field of view [deg] of the pinhole camera lens (strictly between 0 and 180 deg); vertical FOV follows from the width/height aspect ratio."),
                    vec3("light", "Light position", "Scene", "m", [0.0, 0.0, 20.0]).help("Position of a white point light that lights the scene."),
                    boolean("store_raw", "Store raw frames", "Output", false).help("Retain every captured RGBA8 or float depth image buffer in CaseResult::sensor_raw (off by default so results stay small and fast)."),
                    boolean("render_fe_thermal", "Render FE / thermal overlay", "FE / Thermal", false).help("Composite active finite-element surface meshes and nodal temperatures (or weld-bead geometry) onto camera frames using a pure-Rust depth-buffered software rasterizer; also enables portable software rendering without a ray-tracing backend."),
                    num("t_min_k", "Thermal colormap min", "FE / Thermal", "K", 300.0).when("render_fe_thermal", &["true"]).help("Lower temperature bound [K] mapped to the cool end of the thermal colormap."),
                    num("t_max_k", "Thermal colormap max", "FE / Thermal", "K", 1800.0).when("render_fe_thermal", &["true"]).help("Upper temperature bound [K] mapped to the hot end of the thermal colormap."),
                ];
                p.extend(mount_params(true));
                p
            },
        ),
        mk(
            LIDAR,
            "Lidar",
            "☄",
            "Chrono::Sensor ChLidarSensor (ray tracing)",
            "Spinning lidar on a rigid body (scan axis along the body z axis, zero azimuth along the sensor x axis): a point cloud of h_samples x v_channels range measurements over the horizontal field of view and the vertical angle range up to the maximum distance. Result channels are summaries of the last scan: the number of returns, the mean, nearest and farthest range, the mean intensity and the number of scans. Enable 'Store raw point clouds' (store_raw) to also retain every captured XYZI point cloud in CaseResult::sensor_raw for programmatic inspection or export (off by default to keep results compact). Needs Chrono::Sensor with a ray tracing backend (Metal, OptiX or Vulkan) and a Transient study. The lidar sees the rigid bodies (their shapes); FE parts, particle clouds and point masses give no returns.",
            {
                let mut p = vec![
                    num("rate", "Scan rate", "Sampling", "Hz", 10.0).help("LiDAR scan update rate [Hz] (must be > 0). At most one scan is taken per study step; choose a rate below 1 / step."),
                    int("h_samples", "Horizontal samples", "Lidar", 90).help("Number of horizontal azimuth rays per vertical channel across the horizontal field of view (must be >= 1)."),
                    int("v_channels", "Vertical channels", "Lidar", 8).help("Number of vertical laser rings distributed evenly from v_min to v_max (must be >= 1)."),
                    num("hfov", "Horizontal field of view", "Lidar", "deg", 360.0).help("Horizontal angular span [deg] centered about the sensor +X axis (0 < hfov <= 360; 360 deg = full surround scan)."),
                    num("v_max", "Upper vertical angle", "Lidar", "deg", 15.0).help("Highest vertical elevation angle [deg] of the laser channels (positive upward; must exceed v_min)."),
                    num("v_min", "Lower vertical angle", "Lidar", "deg", -15.0).help("Lowest vertical elevation angle [deg] of the laser channels (negative downward; must be below v_max)."),
                    num("max_dist", "Maximum distance", "Lidar", "m", 100.0).help("Maximum detection range [m] (must be > 0); rays with no hit within this distance return no point."),
                    boolean("store_raw", "Store raw point clouds", "Output", false).help("Retain every captured XYZI point cloud in CaseResult::sensor_raw (off by default so results stay small and fast)."),
                ];
                p.extend(mount_params(true));
                p
            },
        ),
        mk(
            RADAR,
            "Radar",
            "◎",
            "Chrono::Sensor ChRadarSensor (ray tracing)",
            "Radar on a rigid body (view direction along the sensor x axis): h_samples x v_samples beams over the horizontal and vertical field of view up to the maximum distance, each beam that hits a target gives a detection with its position, the velocity of the target relative to the sensor (Doppler) and an amplitude. Result channels are summaries of the last scan: the number of detections, the mean, nearest and farthest range, the mean relative speed (magnitude of the Doppler velocity vector), the mean amplitude and the number of scans. The detection lists are not stored in the results and there is no viewer for them yet. Needs Chrono::Sensor with a ray tracing backend (Metal, OptiX or Vulkan) and a Transient study. The radar sees the rigid bodies (their shapes); FE parts, particle clouds and point masses give no detections.",
            {
                let mut p = vec![
                    num("rate", "Scan rate", "Sampling", "Hz", 10.0).help("Radar scan update rate [Hz] (must be > 0). At most one scan is taken per study step; choose a rate below 1 / step."),
                    int("h_samples", "Horizontal beams", "Radar", 64).help("Number of horizontal azimuth beams across hfov (must be >= 1)."),
                    int("v_samples", "Vertical beams", "Radar", 16).help("Number of vertical elevation beams across vfov (must be >= 1)."),
                    num("hfov", "Horizontal field of view", "Radar", "deg", 60.0).help("Horizontal angular span [deg] centered about the sensor +X axis (0 < hfov <= 360)."),
                    num("vfov", "Vertical field of view", "Radar", "deg", 20.0).help("Vertical angular span [deg] centered about the sensor +X axis (0 < vfov < 180)."),
                    num("max_dist", "Maximum distance", "Radar", "m", 100.0).help("Maximum radar detection range [m] (must be > 0); targets beyond this range are not detected."),
                ];
                p.extend(mount_params(true));
                p
            },
        ),
        contact::def(),
        vision::def(),
    ]
}

/// Model checks of the sensors.
pub fn validate(p: &Project, out: &mut Vec<Issue>) {
    for c in p.components.iter().filter(|c| is_sensor(&c.kind)) {
        let pp = crate::assemble::P { comp: c, project: p, case: 0 };
        let err = |out: &mut Vec<Issue>, msg: String| out.push(Issue { error: true, comp: Some(c.id), conn: None, msg });
        let warn = |out: &mut Vec<Issue>, msg: String| out.push(Issue { error: false, comp: Some(c.id), conn: None, msg });
        let num = |k: &str| pp.num(k).ok();
        let software_fe_cam = c.kind == CAMERA && pp.boolean("render_fe_thermal");
        let needs_chrono_sensor = c.kind != CONTACT && !software_fe_cam;
        let render = matches!(c.kind.as_str(), CAMERA | LIDAR | RADAR);
        if needs_chrono_sensor {
            let avail = crate::chrono::sensor_available();
            if avail == 0 {
                err(out, UNAVAILABLE.into());
            } else if render && avail < 2 {
                err(out, NO_RENDER.into());
            }
        }
        if p.study.kind != StudyKind::Transient {
            err(out, "sensors need a Transient study".into());
        }
        if !p.connections.iter().any(|k| (k.a.comp == c.id && k.a.interface == "body") || (k.b.comp == c.id && k.b.interface == "body")) {
            err(out, "wire 'body' to the rigid body that carries the sensor".into());
        }
        if c.kind == CONTACT {
            contact::validate(c, p, out);
            continue;
        }
        match num("rate") {
            Some(r) if !(r > 0.0) => err(out, "the sample rate must be > 0".into()),
            Some(r) if p.study.dt > 0.0 && r * p.study.dt > 1.0 + 1e-9 => warn(out, format!("the rate {r} Hz is above the study step rate {} Hz: the sensor samples once per step", crate::model::fmt_num(1.0 / p.study.dt))),
            _ => {}
        }
        for k in ["acc_noise", "gyro_noise", "noise"] {
            if num(k).is_some_and(|v| v < 0.0) {
                err(out, format!("the noise standard deviation '{k}' must be >= 0"));
            }
        }
        match c.kind.as_str() {
            GPS => {
                if num("lat0").is_some_and(|v| !(-89.0..=89.0).contains(&v)) {
                    err(out, "the reference latitude must be between -89 and 89 deg".into());
                }
                if num("lon0").is_some_and(|v| !(-180.0..=180.0).contains(&v)) {
                    err(out, "the reference longitude must be between -180 and 180 deg".into());
                }
            }
            CAMERA => {
                if pp.int("width").is_ok_and(|v| v < 1) || pp.int("height").is_ok_and(|v| v < 1) {
                    err(out, "the image size must be at least 1 x 1 pixel".into());
                }
                if num("fov").is_some_and(|v| !(v > 0.0 && v < 180.0)) {
                    err(out, "the field of view must be between 0 and 180 deg".into());
                }
                if software_fe_cam {
                    if let (Some(lo), Some(hi)) = (num("t_min_k"), num("t_max_k"))
                        && !(hi > lo && lo.is_finite() && hi.is_finite())
                    {
                        err(out, "thermal colormap max temperature (t_max_k) must exceed min temperature (t_min_k)".into());
                    }
                }
            }
            LIDAR => {
                if pp.int("h_samples").is_ok_and(|v| v < 1) || pp.int("v_channels").is_ok_and(|v| v < 1) {
                    err(out, "the lidar needs at least 1 horizontal sample and 1 vertical channel".into());
                }
                if num("hfov").is_some_and(|v| !(v > 0.0 && v <= 360.0)) {
                    err(out, "the horizontal field of view must be between 0 and 360 deg".into());
                }
                if let (Some(a), Some(b)) = (num("v_max"), num("v_min")) {
                    if !(a > b) {
                        err(out, "the upper vertical angle must exceed the lower one".into());
                    }
                }
                if num("max_dist").is_some_and(|v| !(v > 0.0)) {
                    err(out, "the maximum distance must be > 0".into());
                }
            }
            RADAR => {
                if pp.int("h_samples").is_ok_and(|v| v < 1) || pp.int("v_samples").is_ok_and(|v| v < 1) {
                    err(out, "the radar needs at least 1 horizontal and 1 vertical beam".into());
                }
                if num("hfov").is_some_and(|v| !(v > 0.0 && v <= 360.0)) {
                    err(out, "the horizontal field of view must be between 0 and 360 deg".into());
                }
                if num("vfov").is_some_and(|v| !(v > 0.0 && v < 180.0)) {
                    err(out, "the vertical field of view must be between 0 and 180 deg".into());
                }
                if num("max_dist").is_some_and(|v| !(v > 0.0)) {
                    err(out, "the maximum distance must be > 0".into());
                }
            }
            _ => {}
        }
        // Chrono::Sensor renders the visual shapes of rigid bodies; FE meshes are visible on cameras with render_fe_thermal
        if render && !software_fe_cam && p.components.iter().any(|o| o.kind.starts_with("fe_") || o.kind == "particle_cloud") {
            warn(out, "FE parts and particle clouds are not visible to cameras, lidars and radars unless 'render_fe_thermal' is enabled on a camera (Chrono::Sensor renders rigid bodies only)".into());
        }
    }
}
