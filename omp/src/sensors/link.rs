//! Runtime of the sensor components: creates Chrono::Sensor sensors and contact-wrench sensors at
//! assembly, updates them after every Chrono step, keeps held scalar readings in a shared buffer
//! read by result channels and control blocks, and optionally records raw RGBA/depth frames and
//! LiDAR point clouds when `store_raw = true`.

use super::contact::{ContactSensorItem, resolve_counterpart_body};
use super::{
    CAMERA, CAMERA_MODES, CONTACT, CameraDepthFrame, CameraRgbaFrame, GPS, IMU, LIDAR,
    LidarPointCloud, RADAR, SensorRawCapture, SensorRawData,
};
use crate::assemble::{Ctx, P, Probe, Target};
use crate::chrono::{FrameRef, Sim};
use crate::model::Project;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Radius of the spherical Earth of Chrono::Sensor [m].
const EARTH_RADIUS: f64 = 6_371_000.0;
const IDENTITY: [f64; 4] = [1.0, 0.0, 0.0, 0.0];

/// Deterministic normal random numbers (SplitMix64 and the Box-Muller transform).
#[derive(Clone, Debug)]
struct Rng {
    state: u64,
    spare: Option<f64>,
}

impl Rng {
    fn new(seed: i64, comp: u32) -> Self {
        Rng { state: (seed as u64) ^ (comp as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15), spare: None }
    }
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform number in (0, 1).
    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    /// Standard normal number.
    fn normal(&mut self) -> f64 {
        if let Some(s) = self.spare.take() {
            return s;
        }
        let (u, v) = (self.uniform(), self.uniform());
        let r = (-2.0 * u.ln()).sqrt();
        let a = std::f64::consts::TAU * v;
        self.spare = Some(r * a.sin());
        r * a.cos()
    }
}

#[derive(Clone, Debug)]
enum Kind {
    Imu { acc: i32, gyro: i32, sig_acc: f64, sig_gyro: f64 },
    Gps { id: i32, lat0: f64, lon0: f64, alt0: f64, sigma: f64 },
    Camera { id: i32, depth: bool, width: usize, height: usize, raw_idx: Option<usize> },
    Lidar { id: i32, max_pts: usize, max_dist: f64, raw_idx: Option<usize> },
    Radar { id: i32, max_pts: usize },
}

#[derive(Clone, Debug)]
struct Item {
    kind: Kind,
    /// first entry of the sensor in the buffer
    base: usize,
    /// time stamps of the last samples taken (accelerometer / gyroscope or the single sensor)
    stamp: [f64; 2],
    frames: u32,
    rng: Rng,
}

/// The sensors of a model (Chrono::Sensor items and `sensor_contact` wrenches).
pub struct SensorRt {
    has_chrono_sensor: bool,
    items: Vec<Item>,
    contacts: Vec<ContactSensorItem>,
    /// raw frames / point clouds for `sens_camera` / `sens_lidar` components with `store_raw = true`
    raw: Vec<SensorRawCapture>,
    /// when `true`, overwrite slot 0 in place instead of appending every captured frame/scan (used by `CoSim` RL rollouts)
    latest_only: bool,
    /// held readings of all sensors (the result channels read it through `Probe::Vt`)
    out: Vec<f64>,
    pub buf: Arc<Mutex<Vec<f64>>>,
    /// reusable scratch buffers for single-pass batched `sensor_contact` queries
    batch_idx: Vec<usize>,
    batch_bodies: Vec<i32>,
    batch_counterparts: Vec<i32>,
    batch_out: Vec<[f64; 9]>,
}

/// Channels of a sensor kind: (name, unit). Cameras take the second list for the depth mode.
pub fn channel_names(kind: &str, depth: bool) -> Vec<(&'static str, &'static str)> {
    match kind {
        IMU => vec![
            ("acceleration x", "m/s²"),
            ("acceleration y", "m/s²"),
            ("acceleration z", "m/s²"),
            ("angular velocity x", "rad/s"),
            ("angular velocity y", "rad/s"),
            ("angular velocity z", "rad/s"),
            ("sample time", "s"),
        ],
        GPS => vec![("latitude", "deg"), ("longitude", "deg"), ("altitude", "m"), ("east", "m"), ("north", "m"), ("up", "m"), ("sample time", "s")],
        CAMERA if depth => vec![("mean depth", "m"), ("nearest depth", "m"), ("farthest depth", "m"), ("valid pixel fraction", "-"), ("frames", "-")],
        CAMERA => vec![("mean red", "-"), ("mean green", "-"), ("mean blue", "-"), ("darkest luminance", "-"), ("brightest luminance", "-"), ("frames", "-")],
        RADAR => vec![("detections", "-"), ("mean range", "m"), ("nearest range", "m"), ("farthest range", "m"), ("mean relative speed", "m/s"), ("mean amplitude", "-"), ("scans", "-")],
        CONTACT => super::contact::CHANNELS.to_vec(),
        _ => vec![("returns", "-"), ("mean range", "m"), ("nearest range", "m"), ("farthest range", "m"), ("mean intensity", "-"), ("scans", "-")],
    }
}

/// Rotation of the view direction: yaw about z, then pitch (down) about y, as a quaternion (w, x, y, z).
fn mount_quat(yaw_deg: f64, pitch_deg: f64) -> [f64; 4] {
    let (hy, hp) = (0.5 * yaw_deg.to_radians(), 0.5 * pitch_deg.to_radians());
    let (qz, qy) = ([hy.cos(), 0.0, 0.0, hy.sin()], [hp.cos(), 0.0, hp.sin(), 0.0]);
    [
        qz[0] * qy[0] - qz[1] * qy[1] - qz[2] * qy[2] - qz[3] * qy[3],
        qz[0] * qy[1] + qz[1] * qy[0] + qz[2] * qy[3] - qz[3] * qy[2],
        qz[0] * qy[2] - qz[1] * qy[3] + qz[2] * qy[0] + qz[3] * qy[1],
        qz[0] * qy[3] + qz[1] * qy[2] - qz[2] * qy[1] + qz[3] * qy[0],
    ]
}

/// Local east, north, up offsets [m] of a GPS reading about the reference (the inverse of Chrono::Sensor's conversion).
pub fn gps_local(lat: f64, lon: f64, alt: f64, lat0: f64, lon0: f64, alt0: f64) -> [f64; 3] {
    let north = (lat - lat0).to_radians() * EARTH_RADIUS;
    let east = (lon - lon0).to_radians() * EARTH_RADIUS * lat.to_radians().cos();
    [east, north, alt - alt0]
}

/// Creates the sensors; None without sensor components.
pub(crate) fn build(
    cx: &mut Ctx,
    project: &Project,
    case: usize,
    mech_interfaces: &HashMap<(u32, String), FrameRef>,
    targets: &HashMap<(u32, String), Target>,
) -> Result<Option<SensorRt>, String> {
    let comps: Vec<&crate::model::Component> = project.components.iter().filter(|c| super::is_sensor(&c.kind)).collect();
    if comps.is_empty() {
        return Ok(None);
    }
    let has_chrono_sensor = comps.iter().any(|c| c.kind != CONTACT);
    let avail = if has_chrono_sensor {
        let a = crate::chrono::sensor_available();
        if a == 0 {
            let first = comps.iter().find(|c| c.kind != CONTACT).unwrap();
            return Err(format!("{}: {}", first.name, super::UNAVAILABLE));
        }
        cx.sim.sensor_manager_init(0, false)?;
        a
    } else {
        0
    };
    let mut items = vec![];
    let mut contacts = vec![];
    let mut raw: Vec<SensorRawCapture> = vec![];
    let mut out: Vec<f64> = vec![];
    let mut names: Vec<(String, Vec<(&'static str, &'static str)>, usize)> = vec![];
    for c in &comps {
        let p = P { comp: c, project, case };
        let ctx = |e: String| if e.starts_with(&c.name) { e } else { format!("{}: {e}", c.name) };
        let body = match mech_interfaces.get(&(c.id, "body".to_string())) {
            Some(FrameRef::Body(b)) if *b >= 0 => *b,
            _ => return Err(ctx("wire 'body' to a rigid body".into())),
        };
        if c.kind == CONTACT {
            let counterpart = resolve_counterpart_body(cx, project, targets, &p.text("counterpart")).map_err(ctx)?;
            let rate = p.num("rate").map_err(ctx)?.max(0.0);
            let chans = channel_names(CONTACT, false);
            let base = out.len();
            out.extend(std::iter::repeat_n(0.0, chans.len()));
            names.push((c.name.clone(), chans, base));
            super::contact::register_visuals(cx, c, body);
            contacts.push(ContactSensorItem { body, counterpart, base, rate, next_t: 0.0 });
            continue;
        }
        if matches!(c.kind.as_str(), CAMERA | LIDAR | RADAR) && avail < 2 {
            return Err(ctx(super::NO_RENDER.into()));
        }
        let rate = p.num("rate").map_err(ctx)? as f32;
        let off = p.vec3("offset").map_err(ctx)?;
        let seed = p.int("seed").unwrap_or(1) as i64;
        let mut depth = false;
        let kind = match c.kind.as_str() {
            IMU => {
                let acc = cx.sim.sensor_add_imu(0, body, rate, off, IDENTITY, None, None).map_err(ctx)?;
                let gyro = cx.sim.sensor_add_imu(1, body, rate, off, IDENTITY, None, None).map_err(ctx)?;
                Kind::Imu { acc, gyro, sig_acc: p.num("acc_noise").map_err(ctx)?.max(0.0), sig_gyro: p.num("gyro_noise").map_err(ctx)?.max(0.0) }
            }
            GPS => {
                let (lat0, lon0, alt0) = (p.num("lat0").map_err(ctx)?, p.num("lon0").map_err(ctx)?, p.num("alt0").map_err(ctx)?);
                // Chrono::Sensor takes the reference as (longitude, latitude, altitude)
                let id = cx.sim.sensor_add_gps(body, rate, off, IDENTITY, [lon0, lat0, alt0], None).map_err(ctx)?;
                Kind::Gps { id, lat0, lon0, alt0, sigma: p.num("noise").map_err(ctx)?.max(0.0) }
            }
            CAMERA => {
                depth = p.choice("mode") == CAMERA_MODES[1];
                let q = mount_quat(p.num("yaw").map_err(ctx)?, p.num("pitch").map_err(ctx)?);
                let fov = p.num("fov").map_err(ctx)?.to_radians() as f32;
                let w = p.int("width").map_err(ctx)?.max(1);
                let h = p.int("height").map_err(ctx)?.max(1);
                cx.sim.sensor_add_point_light(p.vec3("light").map_err(ctx)?, [1.0; 3], 500.0).map_err(ctx)?;
                let id = cx.sim.sensor_add_camera(body, rate, off, q, w, h, fov, depth).map_err(ctx)?;
                let raw_idx = if p.boolean("store_raw") {
                    let idx = raw.len();
                    let data = if depth {
                        SensorRawData::CameraDepth(vec![])
                    } else {
                        SensorRawData::CameraRgba(vec![])
                    };
                    raw.push(SensorRawCapture { comp: c.name.clone(), kind: c.kind.clone(), data });
                    Some(idx)
                } else {
                    None
                };
                Kind::Camera { id, depth, width: w as usize, height: h as usize, raw_idx }
            }
            RADAR => {
                let q = mount_quat(p.num("yaw").map_err(ctx)?, p.num("pitch").map_err(ctx)?);
                let (hs, vs) = (p.int("h_samples").map_err(ctx)?, p.int("v_samples").map_err(ctx)?);
                let id = cx
                    .sim
                    .sensor_add_radar(
                        body,
                        rate,
                        off,
                        q,
                        hs,
                        vs,
                        p.num("hfov").map_err(ctx)?.to_radians() as f32,
                        p.num("vfov").map_err(ctx)?.to_radians() as f32,
                        p.num("max_dist").map_err(ctx)? as f32,
                    )
                    .map_err(ctx)?;
                Kind::Radar { id, max_pts: (hs.max(1) as usize) * (vs.max(1) as usize) }
            }
            _ => {
                let q = mount_quat(p.num("yaw").map_err(ctx)?, p.num("pitch").map_err(ctx)?);
                let (hs, vc) = (p.int("h_samples").map_err(ctx)?, p.int("v_channels").map_err(ctx)?);
                let max_dist = p.num("max_dist").map_err(ctx)?.max(0.0);
                let id = cx
                    .sim
                    .sensor_add_lidar(
                        body,
                        rate,
                        off,
                        q,
                        hs,
                        vc,
                        p.num("hfov").map_err(ctx)?.to_radians() as f32,
                        p.num("v_max").map_err(ctx)?.to_radians() as f32,
                        p.num("v_min").map_err(ctx)?.to_radians() as f32,
                        max_dist as f32,
                    )
                    .map_err(ctx)?;
                let raw_idx = if p.boolean("store_raw") {
                    let idx = raw.len();
                    raw.push(SensorRawCapture {
                        comp: c.name.clone(),
                        kind: c.kind.clone(),
                        data: SensorRawData::Lidar(vec![]),
                    });
                    Some(idx)
                } else {
                    None
                };
                Kind::Lidar { id, max_pts: (hs.max(1) as usize) * (vc.max(1) as usize), max_dist, raw_idx }
            }
        };
        let chans = channel_names(&c.kind, depth);
        let base = out.len();
        out.extend(std::iter::repeat_n(0.0, chans.len()));
        // a GPS holds its reference position until the first sample
        if let Kind::Gps { lat0, lon0, alt0, .. } = &kind {
            out[base] = *lat0;
            out[base + 1] = *lon0;
            out[base + 2] = *alt0;
        }
        names.push((c.name.clone(), chans, base));
        items.push(Item { kind, base, stamp: [f64::NAN; 2], frames: 0, rng: Rng::new(seed, c.id) });
    }
    let buf = Arc::new(Mutex::new(out.clone()));
    for (name, chans, base) in names {
        for (i, (n, u)) in chans.iter().enumerate() {
            cx.ch(&name, n, u, Probe::Vt(buf.clone(), base + i));
        }
    }
    let total = items.len() + contacts.len();
    if has_chrono_sensor {
        cx.log.push(format!("sensors: {total} sensor(s) ({} Chrono::Sensor level {avail}, {} contact)", items.len(), contacts.len()));
    } else {
        cx.log.push(format!("sensors: {} contact force sensor(s)", contacts.len()));
    }
    let n_ct = contacts.len();
    Ok(Some(SensorRt {
        has_chrono_sensor,
        items,
        contacts,
        raw,
        latest_only: false,
        out,
        buf,
        batch_idx: Vec::with_capacity(n_ct),
        batch_bodies: Vec::with_capacity(n_ct),
        batch_counterparts: Vec::with_capacity(n_ct),
        batch_out: Vec::with_capacity(n_ct),
    }))
}

impl SensorRt {
    /// Controls whether raw camera frames and LiDAR scans (`store_raw = true`) overwrite slot 0 in
    /// place (`true`, bounding memory to one frame per sensor during long `CoSim` / RL rollouts) or
    /// accumulate full time history (`false`, default for batch `run.rs` studies).
    pub fn set_latest_only(&mut self, latest_only: bool) {
        self.latest_only = latest_only;
    }

    /// Returns `true` when this runtime only contains pure-Rust `sensor_contact` items (no
    /// Chrono::Sensor GPU manager) and can be reset cleanly in-place during `CoSim::reset_in_place`.
    pub fn can_reset_in_place(&self) -> bool {
        !self.has_chrono_sensor && self.items.is_empty()
    }

    /// Resets contact-only sensor sampling schedules and held outputs back to `t = 0`.
    pub fn reset_state(&mut self) {
        for ct in self.contacts.iter_mut() {
            ct.reset();
        }
        self.out.fill(0.0);
        if let Ok(mut b) = self.buf.lock() {
            b.fill(0.0);
        }
    }
    /// Captured raw camera frames and LiDAR point clouds (empty unless `store_raw = true`).
    pub fn raw_captures(&self) -> &[SensorRawCapture] {
        &self.raw
    }

    /// Moves all captured raw camera frames and LiDAR point clouds out of the runtime (zero-copy hand-off to `CaseResult`).
    pub fn take_raw_captures(&mut self) -> Vec<SensorRawCapture> {
        std::mem::take(&mut self.raw)
    }

    /// Latest captured RGBA8 frame for camera component `comp`, if `store_raw = true` and at least one frame arrived.
    pub fn latest_camera_rgba(&self, comp: &str) -> Option<&CameraRgbaFrame> {
        self.raw.iter().find(|r| r.comp == comp).and_then(SensorRawCapture::latest_rgba)
    }

    /// Latest captured depth frame for depth camera component `comp`, if `store_raw = true` and at least one frame arrived.
    pub fn latest_camera_depth(&self, comp: &str) -> Option<&CameraDepthFrame> {
        self.raw.iter().find(|r| r.comp == comp).and_then(SensorRawCapture::latest_depth)
    }

    /// Latest captured LiDAR XYZI point cloud for lidar component `comp`, if `store_raw = true` and at least one scan arrived.
    pub fn latest_lidar(&self, comp: &str) -> Option<&LidarPointCloud> {
        self.raw.iter().find(|r| r.comp == comp).and_then(SensorRawCapture::latest_lidar)
    }

    /// Updates Chrono::Sensor (if present) and all contact force sensors at the current Chrono time.
    pub fn update(&mut self, sim: &mut Sim) -> Result<(), String> {
        if self.has_chrono_sensor {
            sim.sensor_update()?;
        }
        for it in self.items.iter_mut() {
            let o = &mut self.out[it.base..];
            match it.kind.clone() {
                Kind::Imu { acc, gyro, sig_acc, sig_gyro } => {
                    if let Some(r) = sim.sensor_get_imu(acc)?
                        && r[3] != it.stamp[0]
                    {
                        it.stamp[0] = r[3];
                        for a in 0..3 {
                            o[a] = r[a] + sig_acc * it.rng.normal();
                        }
                        o[6] = o[6].max(r[3]);
                    }
                    if let Some(r) = sim.sensor_get_imu(gyro)?
                        && r[3] != it.stamp[1]
                    {
                        it.stamp[1] = r[3];
                        for a in 0..3 {
                            o[3 + a] = r[a] + sig_gyro * it.rng.normal();
                        }
                        o[6] = o[6].max(r[3]);
                    }
                }
                Kind::Gps { id, lat0, lon0, alt0, sigma } => {
                    if let Some(r) = sim.sensor_get_gps(id)?
                        && r[3] != it.stamp[0]
                    {
                        it.stamp[0] = r[3];
                        let (mut lat, mut lon, mut alt) = (r[0], r[1], r[2]);
                        if sigma > 0.0 {
                            lat += (sigma * it.rng.normal() / EARTH_RADIUS).to_degrees();
                            lon += (sigma * it.rng.normal() / (EARTH_RADIUS * lat.to_radians().cos())).to_degrees();
                            alt += sigma * it.rng.normal();
                        }
                        let l = gps_local(lat, lon, alt, lat0, lon0, alt0);
                        o[0] = lat;
                        o[1] = lon;
                        o[2] = alt;
                        o[3..6].copy_from_slice(&l);
                        o[6] = r[3];
                    }
                }
                Kind::Camera { id, depth, width, height, raw_idx } => {
                    if let Some(r) = sim.sensor_get_camera_summary(id)?
                        && r[7] != it.stamp[0]
                    {
                        it.stamp[0] = r[7];
                        it.frames += 1;
                        // colour: width, height, mean R, G, B, min / max luminance, stamp
                        // depth: width, height, mean, nearest, farthest, valid fraction, 0, stamp
                        let m = if depth { 4 } else { 5 };
                        o[..m].copy_from_slice(&r[2..2 + m]);
                        o[m] = it.frames as f64;
                        if let Some(ridx) = raw_idx {
                            if depth {
                                if let Some((w, h, ts, buf)) = sim.sensor_get_camera_depth(id, width * height)?
                                    && let SensorRawData::CameraDepth(frames) = &mut self.raw[ridx].data
                                {
                                    let frame = CameraDepthFrame { t: ts, width: w, height: h, depth: buf };
                                    if self.latest_only {
                                        if frames.is_empty() {
                                            frames.push(frame);
                                        } else {
                                            frames[0] = frame;
                                        }
                                    } else {
                                        frames.push(frame);
                                    }
                                }
                            } else if let Some((w, h, ts, buf)) = sim.sensor_get_camera_rgba(id, width * height * 4)?
                                && let SensorRawData::CameraRgba(frames) = &mut self.raw[ridx].data
                            {
                                let frame = CameraRgbaFrame { t: ts, width: w, height: h, rgba: buf };
                                if self.latest_only {
                                    if frames.is_empty() {
                                        frames.push(frame);
                                    } else {
                                        frames[0] = frame;
                                    }
                                } else {
                                    frames.push(frame);
                                }
                            }
                        }
                    }
                }
                Kind::Lidar { id, max_pts, max_dist, raw_idx } => {
                    let (pts, ts) = sim.sensor_get_lidar(id, max_pts)?;
                    // a scan without returns is a valid scan: only a missing buffer has no (finite) time stamp
                    if ts.is_finite() && ts != it.stamp[0] {
                        it.stamp[0] = ts;
                        it.frames += 1;
                        let (mut n, mut sum, mut lo, mut hi, mut isum) = (0usize, 0.0, f64::INFINITY, 0.0f64, 0.0);
                        let mut valid_pts: Vec<[f32; 4]> = if raw_idx.is_some() { Vec::with_capacity(pts.len()) } else { Vec::new() };
                        let r_cap = if max_dist > 0.0 { max_dist * 1.01 } else { 1.0e6 };
                        for q in &pts {
                            let d = ((q[0] as f64).powi(2) + (q[1] as f64).powi(2) + (q[2] as f64).powi(2)).sqrt();
                            if d.is_finite() && d > 1e-3 && d <= r_cap {
                                n += 1;
                                sum += d;
                                lo = lo.min(d);
                                hi = hi.max(d);
                                isum += q[3] as f64;
                                if raw_idx.is_some() {
                                    valid_pts.push(*q);
                                }
                            }
                        }
                        let nf = n.max(1) as f64;
                        o[0] = n as f64;
                        o[1] = sum / nf;
                        o[2] = if n > 0 { lo } else { 0.0 };
                        o[3] = hi;
                        o[4] = isum / nf;
                        o[5] = it.frames as f64;
                        if let Some(ridx) = raw_idx
                            && let SensorRawData::Lidar(scans) = &mut self.raw[ridx].data
                        {
                            let scan = LidarPointCloud { t: ts, points: valid_pts };
                            if self.latest_only {
                                if scans.is_empty() {
                                    scans.push(scan);
                                } else {
                                    scans[0] = scan;
                                }
                            } else {
                                scans.push(scan);
                            }
                        }
                    }
                }
                Kind::Radar { id, max_pts } => {
                    let (hits, ts) = sim.sensor_get_radar(id, max_pts)?;
                    // a scan without detections is a valid scan: only a missing buffer has no (finite) time stamp
                    if ts.is_finite() && ts != it.stamp[0] {
                        it.stamp[0] = ts;
                        it.frames += 1;
                        let (mut n, mut sum, mut lo, mut hi, mut vsum, mut asum) = (0usize, 0.0, f64::INFINITY, 0.0f64, 0.0, 0.0);
                        for h in &hits {
                            let d = ((h[0] as f64).powi(2) + (h[1] as f64).powi(2) + (h[2] as f64).powi(2)).sqrt();
                            if d.is_finite() && d > 1e-3 {
                                n += 1;
                                sum += d;
                                lo = lo.min(d);
                                hi = hi.max(d);
                                vsum += ((h[3] as f64).powi(2) + (h[4] as f64).powi(2) + (h[5] as f64).powi(2)).sqrt();
                                asum += h[6] as f64;
                            }
                        }
                        let nf = n.max(1) as f64;
                        o[0] = n as f64;
                        o[1] = sum / nf;
                        o[2] = if n > 0 { lo } else { 0.0 };
                        o[3] = hi;
                        o[4] = vsum / nf;
                        o[5] = asum / nf;
                        o[6] = it.frames as f64;
                    }
                }
            }
        }
        if !self.contacts.is_empty() {
            let t = sim.time();
            self.batch_idx.clear();
            self.batch_bodies.clear();
            self.batch_counterparts.clear();
            for (idx, ct) in self.contacts.iter().enumerate() {
                if ct.is_due(t) {
                    self.batch_idx.push(idx);
                    self.batch_bodies.push(ct.body);
                    self.batch_counterparts.push(ct.counterpart);
                }
            }
            if !self.batch_idx.is_empty() {
                self.batch_out.resize(self.batch_idx.len(), [0.0; 9]);
                sim.contact_wrenches_batch(
                    &self.batch_bodies,
                    &self.batch_counterparts,
                    &mut self.batch_out,
                )?;
                for (k, &idx) in self.batch_idx.iter().enumerate() {
                    self.contacts[idx].update_from_wrench(self.batch_out[k], t, &mut self.out);
                }
            }
        }
        if let Ok(mut b) = self.buf.lock() {
            b.clone_from(&self.out);
        }
        Ok(())
    }
}
