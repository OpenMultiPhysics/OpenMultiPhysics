//! Valvetrains in the 3D animation viewer. The `vt_*` parts are not Chrono bodies, so the recorded body poses carry
//! nothing for them: the valvetrain link stores per frame the channel values the drawing needs
//! (`Snapshot::scalars`: cam angle, cam lift, valve lift and the lifts of the follower parts) and the viewer draws
//! the parts from them with the geometry of this module.
//!
//! One [`Viz`] per valve, as a kinematic schematic in the x–z plane (z up, the camshaft along y):
//!
//! * the valve stands on its axis x = 0: seat ring at z = 0, head (disc and cone), stem, retainer and the valve spring
//!   as a helix between the fixed spring seat and the retainer; opening moves the valve down by its lift;
//! * the cam sits above the follower column with its real profile: the outline is the envelope of the follower face
//!   (flat: support function p = r_b + h, point p·u − h′·u⊥; roller: the pitch curve at r_b + r + h offset inward by
//!   the roller radius r), turned about the camshaft by the cam angle;
//! * followers (tappet, pushrod, hydraulic link) are stacked below the cam and move down by their lift; a rocker arm
//!   is a finger lever pivoting at x = −l_out whose input end (arm length l_in) carries the column above it and
//!   whose tip rests on the valve column, turned by asin(lift/l_in);
//! * a camless valve carries an actuator piston and housing above the stem;
//! * the closing side of a desmodromic valve is drawn opposite the opening rocker (+x): a collar on the stem above the
//!   spring retainer, the closing arm as a see-saw lever with its pivot l_out beyond the contact under the collar and
//!   its input end l_in beyond the pivot (the arm lift raises the input end, the contact under the collar moves down
//!   by lift·l_out/l_in), and the closing cam below the input end with its own cam angle, contact at the top.
//!
//! The drawing is pure geometry (world-space lines, triangles and tubes by [`Tone`]), so it can be tested without a
//! viewer. Lengths are metres, lifts in the snapshot values are millimetres and the cam angle degrees, as the result
//! channels.

use serde::{Deserialize, Serialize};
use std::f64::consts::{PI, TAU};

fn identity_quat() -> [f64; 4] {
    [1.0, 0.0, 0.0, 0.0]
}

/// Orientation of a valvetrain whose valve axis (the stem, from the head to the tip) points along `axis`, then turned
/// by `roll_deg` about that axis (it swings the camshaft direction). A zero axis and no roll is the identity: the stem
/// along +z and the camshaft along y.
pub fn placement_quat(axis: [f64; 3], roll_deg: f64) -> [f64; 4] {
    let l = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    if !(l > 1e-12) {
        return identity_quat();
    }
    let a = [axis[0] / l, axis[1] / l, axis[2] / l];
    // shortest rotation of +z onto the axis
    let q = if a[2] < -1.0 + 1e-12 {
        [0.0, 1.0, 0.0, 0.0]
    } else {
        let n = [1.0 + a[2], -a[1], a[0], 0.0];
        let m = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        [n[0] / m, n[1] / m, n[2] / m, 0.0]
    };
    let (s, c) = (0.5 * roll_deg.to_radians()).sin_cos();
    crate::assemble::qmul([c, s * a[0], s * a[1], s * a[2]], q)
}

/// Samples of the cam profile kept for drawing (equally spaced over one revolution: 0.5°).
pub const N_SAMPLES: usize = 720;
/// Values of a visual in `Snapshot::scalars`: cam angle [deg] (channel `angle`), cam lift [mm] (`lift` of the cam),
/// valve lift [mm] (`lift` of the valve), then the lift [mm] of every part that has one; a desmodromic valve appends
/// the angle of its closing cam and the lifts of its closing arms (positions in [`Viz::close_angle`] and
/// [`Part::lift`] of [`Viz::close_parts`]).
pub const V_ANGLE: usize = 0;
pub const V_CAM_LIFT: usize = 1;
pub const V_VALVE_LIFT: usize = 2;
pub const N_BASE: usize = 3;

/// Contact face of the follower on the cam.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Face {
    /// flat (also crowned) tappet face
    Flat,
    Roller,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PartKind {
    Tappet,
    Pushrod,
    Rocker,
    Hydraulic,
    /// closing arm of a desmodromic valve (see [`Viz::close_parts`])
    Desmo,
}

/// An element of the chain between a cam and the valve.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Part {
    pub kind: PartKind,
    /// index of the part's lift [mm] in the values of the visual (None: passive, it follows the part before it)
    pub lift: Option<usize>,
    /// rocker: input and output arm lengths [m]; pushrod: length and outer diameter [m]
    pub dims: [f64; 2],
}

/// A cam with the profile sampled for drawing.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CamViz {
    pub name: String,
    /// base circle radius [m]
    pub base_r: f64,
    /// contact width, the thickness of the drawn cam [m]
    pub width: f64,
    pub face: Face,
    /// roller radius, or face radius of a tappet [m]
    pub face_r: f64,
    /// follower lift [m] over the cam angle: `N_SAMPLES` samples over one revolution
    pub lift: Vec<f32>,
    /// dh/dφ [m/rad] at the same angles
    pub slope: Vec<f32>,
}

impl CamViz {
    /// Samples `lift` and `slope` (equal length, one revolution) down to [`N_SAMPLES`] points.
    pub fn from_samples(name: &str, base_r: f64, width: f64, face: Face, face_r: f64, h: &[f64], v: &[f64]) -> CamViz {
        let n = h.len().min(v.len());
        let step = (n / N_SAMPLES).max(1);
        let m = (n / step).max(1);
        CamViz {
            name: name.to_string(),
            base_r,
            width,
            face,
            face_r,
            lift: (0..m).map(|i| h.get(i * step).copied().unwrap_or(0.0) as f32).collect(),
            slope: (0..m).map(|i| v.get(i * step).copied().unwrap_or(0.0) as f32).collect(),
        }
    }

    /// Outline of the cam in its own frame (x, y) [m]: sample i is the contact at cam angle φ_i, when the follower
    /// direction (−z of the viewer plane) has the polar angle ψ = −π/2 − φ in the frame of the cam. Turning the cam by
    /// the angle α (counter-clockwise in the x–z plane) brings the contact of cam angle φ = α to the bottom.
    pub fn outline(&self) -> Vec<[f64; 2]> {
        let n = self.lift.len().min(self.slope.len());
        (0..n)
            .map(|i| {
                let phi = TAU * i as f64 / n as f64;
                let (s, c) = (-PI / 2.0 - phi).sin_cos();
                let (u, t) = ([c, s], [-s, c]);
                let (h, v) = (self.lift[i] as f64, self.slope[i] as f64);
                match self.face {
                    Face::Flat => {
                        let p = self.base_r + h;
                        [p * u[0] - v * t[0], p * u[1] - v * t[1]]
                    }
                    Face::Roller => {
                        let r = self.face_r;
                        let big = self.base_r + r + h;
                        let k = r / (big * big + v * v).sqrt();
                        [big * u[0] - k * (big * u[0] + v * t[0]), big * u[1] - k * (big * u[1] + v * t[1])]
                    }
                }
            })
            .collect()
    }
}

/// Everything the viewer needs to draw the valve of a valvetrain with its cam, followers and spring.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Viz {
    /// first value of this visual in `Snapshot::scalars`
    pub slot: usize,
    /// number of values: [`N_BASE`] plus the lifts of the parts
    pub n_values: usize,
    /// world position of the seat centre [m]
    pub origin: [f64; 3],
    /// orientation of the valvetrain (unit quaternion w, x, y, z): the local z axis (valve axis, the stem points up)
    /// and y axis (camshaft) are turned into the world frame about the origin; see [`placement_quat`]
    #[serde(default = "identity_quat")]
    pub quat: [f64; 4],
    /// head diameter of the valve [m]
    pub head_d: f64,
    /// number of valve springs (nested coils)
    pub springs: u8,
    /// cam of the opening chain (None: a camless valve with an actuator)
    pub cam: Option<CamViz>,
    /// parts of the opening chain from the cam to the valve
    pub parts: Vec<Part>,
    /// closing cam of a desmodromic valve (None: no closing chain)
    #[serde(default)]
    pub close_cam: Option<CamViz>,
    /// index of the closing cam angle [deg] in the values of the visual
    #[serde(default)]
    pub close_angle: Option<usize>,
    /// closing arms from the closing cam to the valve ([`PartKind::Desmo`]); the last one bears on the collar
    #[serde(default)]
    pub close_parts: Vec<Part>,
    /// bounds of everything drawn over the stroke (see [`Viz::finish`])
    pub lo: [f64; 3],
    pub hi: [f64; 3],
}

/// Role of a primitive (the viewer picks the color).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tone {
    Cam,
    /// outline of the cam
    Edge,
    /// marker of the cam nose
    Mark,
    Shaft,
    /// tappet, roller
    Follower,
    /// pushrod
    Rod,
    /// rocker arm, hydraulic link, actuator piston
    Arm,
    Valve,
    Spring,
    /// seat, guide, spring seat, pivot, actuator housing
    Fixed,
}

/// Primitives of one frame, in world coordinates.
#[derive(Clone, Debug, Default)]
pub struct Draw {
    pub lines: Vec<(Tone, Vec<[f64; 3]>)>,
    pub tris: Vec<(Tone, [[f64; 3]; 3])>,
    /// (tone, from, to, radius)
    pub tubes: Vec<(Tone, [f64; 3], [f64; 3], f64)>,
}

fn ring(c: [f64; 3], r: f64, n: usize) -> Vec<[f64; 3]> {
    (0..n)
        .map(|i| {
            let a = TAU * i as f64 / n as f64;
            [c[0] + r * a.cos(), c[1] + r * a.sin(), c[2]]
        })
        .collect()
}

fn closed(mut v: Vec<[f64; 3]>) -> Vec<[f64; 3]> {
    if let Some(&f) = v.first() {
        v.push(f);
    }
    v
}

/// Helix about the axis through `c` (x, y) from the height z0 to z1.
fn helix(c: [f64; 2], r: f64, z0: f64, z1: f64, turns: f64, per_turn: usize) -> Vec<[f64; 3]> {
    let n = ((turns * per_turn as f64).round() as usize).max(2);
    (0..=n)
        .map(|i| {
            let s = i as f64 / n as f64;
            let a = TAU * turns * s;
            [c[0] + r * a.cos(), c[1] + r * a.sin(), z0 + (z1 - z0) * s]
        })
        .collect()
}

impl Draw {
    /// Triangle fan from `c` over a closed ring.
    fn fan(&mut self, tone: Tone, c: [f64; 3], ring: &[[f64; 3]]) {
        let n = ring.len();
        for i in 0..n {
            self.tris.push((tone, [c, ring[i], ring[(i + 1) % n]]));
        }
    }

    /// Triangle band between two rings of equal length.
    fn band(&mut self, tone: Tone, a: &[[f64; 3]], b: &[[f64; 3]]) {
        let n = a.len().min(b.len());
        for i in 0..n {
            let j = (i + 1) % n;
            self.tris.push((tone, [a[i], a[j], b[j]]));
            self.tris.push((tone, [a[i], b[j], b[i]]));
        }
    }

    /// Prism of a polygon of the x–z plane (star-shaped about `c`) between y0 and y1, at the origin `o`.
    fn extrude(&mut self, tone: Tone, o: [f64; 3], c: [f64; 2], pts: &[[f64; 2]], y0: f64, y1: f64) {
        let p = |q: [f64; 2], y: f64| [o[0] + q[0], o[1] + y, o[2] + q[1]];
        let n = pts.len();
        for i in 0..n {
            let (a, b) = (pts[i], pts[(i + 1) % n]);
            self.tris.push((tone, [p(c, y1), p(a, y1), p(b, y1)]));
            self.tris.push((tone, [p(c, y0), p(b, y0), p(a, y0)]));
            self.tris.push((tone, [p(a, y0), p(b, y0), p(b, y1)]));
            self.tris.push((tone, [p(a, y0), p(b, y1), p(a, y1)]));
        }
    }

    /// Bounding box of all primitives.
    pub fn bounds(&self) -> ([f64; 3], [f64; 3]) {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        let mut add = |p: &[f64; 3], r: f64| {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k] - r);
                hi[k] = hi[k].max(p[k] + r);
            }
        };
        for (_, l) in &self.lines {
            for p in l {
                add(p, 0.0);
            }
        }
        for (_, t) in &self.tris {
            for p in t {
                add(p, 0.0);
            }
        }
        for (_, a, b, r) in &self.tubes {
            add(a, *r);
            add(b, *r);
        }
        (lo, hi)
    }
}

impl Viz {
    /// Length unit of the drawing: the base circle radius of the cam.
    pub fn unit(&self) -> f64 {
        self.cam.as_ref().map(|c| c.base_r).filter(|r| *r > 1e-6).unwrap_or(0.45 * self.head_d).max(1e-4)
    }

    /// Length of the stem from the seat plane to the tip at rest [m].
    pub fn stem_len(&self) -> f64 {
        (6.0 * self.unit()).max(2.4 * self.head_d)
    }

    /// Radius of the tappet body.
    fn tappet_r(&self, u: f64) -> f64 {
        match &self.cam {
            Some(c) if c.face == Face::Flat => c.face_r.clamp(0.5 * u, 1.1 * u),
            _ => 0.8 * u,
        }
    }

    fn part_h(p: &Part, u: f64) -> f64 {
        match p.kind {
            PartKind::Tappet => 1.2 * u,
            PartKind::Pushrod => p.dims[0].clamp(2.0 * u, 6.0 * u),
            PartKind::Hydraulic => u,
            PartKind::Rocker | PartKind::Desmo => 0.5 * u,
        }
    }

    /// A follower element standing on `z0` at x, `h` high.
    fn part(&self, d: &mut Draw, o: [f64; 3], p: &Part, x: f64, z0: f64, h: f64, u: f64) {
        let w = |x: f64, z: f64| [o[0] + x, o[1], o[2] + z];
        match p.kind {
            PartKind::Tappet => {
                let r = self.tappet_r(u);
                d.tubes.push((Tone::Follower, w(x, z0), w(x, z0 + h), r));
                for z in [z0, z0 + h] {
                    let rg = ring(w(x, z), r, 20);
                    d.fan(Tone::Follower, w(x, z), &rg);
                    d.lines.push((Tone::Edge, closed(rg)));
                }
            }
            PartKind::Pushrod => {
                let r = (0.5 * p.dims[1]).clamp(0.1 * u, 0.3 * u);
                d.tubes.push((Tone::Rod, w(x, z0), w(x, z0 + h), r));
            }
            PartKind::Hydraulic => {
                d.tubes.push((Tone::Arm, w(x, z0), w(x, z0 + 0.6 * h), 0.7 * u));
                d.tubes.push((Tone::Arm, w(x, z0 + 0.6 * h), w(x, z0 + h), 0.4 * u));
            }
            PartKind::Rocker => d.tubes.push((Tone::Arm, w(x, z0), w(x, z0 + h), 0.6 * u)),
            // drawn with the closing side of the valve ([`Viz::draw_closing`])
            PartKind::Desmo => {}
        }
    }

    /// A cam of the profile of `cam` on a camshaft along y through (x, z), turned by `angle` [rad]: the extruded
    /// outline, its edge, the shaft and a marker of the nose on the front face.
    fn draw_cam(d: &mut Draw, cam: &CamViz, x: f64, z: f64, angle: f64, u: f64) {
        let o = [0.0; 3];
        let w = |x: f64, y: f64, z: f64| [o[0] + x, o[1] + y, o[2] + z];
        let r_b = cam.base_r.max(1e-4);
        let outline = cam.outline();
        let (s, c) = angle.sin_cos();
        let rot = |q: [f64; 2]| [x + c * q[0] - s * q[1], z + s * q[0] + c * q[1]];
        let step = (outline.len() / 180).max(1);
        let pts: Vec<[f64; 2]> = outline.iter().step_by(step).map(|q| rot(*q)).collect();
        if pts.len() >= 3 {
            let half = 0.5 * cam.width.max(1e-4);
            d.extrude(Tone::Cam, o, [x, z], &pts, -half, half);
            let edge: Vec<[f64; 3]> = pts.iter().chain(pts.first()).map(|q| w(q[0], half + 3e-4, q[1])).collect();
            d.lines.push((Tone::Edge, edge));
            d.tubes.push((Tone::Shaft, w(x, -half - u, z), w(x, half + u, z), 0.28 * r_b));
            // marker of the nose on the front face
            let i_max =
                cam.lift.iter().enumerate().fold((0, f32::MIN), |b, (i, &h)| if h > b.1 { (i, h) } else { b }).0;
            if let Some(q) = outline.get(i_max) {
                let tip = rot(*q);
                d.lines.push((Tone::Mark, vec![w(x, half + 6e-4, z), w(tip[0], half + 6e-4, tip[1])]));
            }
        }
    }

    /// Closing side of a desmodromic valve: the collar on the stem, the closing arm and the closing cam. The arm is a
    /// see-saw lever (pivot at x = +l_out from the contact under the collar, input end l_in beyond the pivot) with the
    /// closing cam below its input end: the cam pushes the end up by the arm lift x, the contact under the collar moves
    /// down by x·l_out/l_in, which is the upper bound of the valve lift. The cam is turned by 180° with respect to the
    /// opening cam, so that its contact is at the top. `len` is the stem length, `lift` the valve lift [m].
    fn draw_closing(&self, d: &mut Draw, vals: &[f64], len: f64, lift: f64) {
        let (Some(cam), Some(arm)) = (&self.close_cam, self.close_parts.last()) else { return };
        let val = |k: usize| vals.get(k).copied().filter(|x| x.is_finite()).unwrap_or(0.0);
        let o = [0.0; 3];
        let w = |x: f64, y: f64, z: f64| [o[0] + x, o[1] + y, o[2] + z];
        let u = self.unit();
        let r_s = 0.09 * self.head_d.max(1e-4);
        let t_a = 0.4 * u;
        let (l_in, l_out) = (arm.dims[0].max(0.2 * u), arm.dims[1].max(0.2 * u));

        // collar on the stem, above the spring retainer; the lever pivot stays where the collar is at rest
        let z_cb0 = 0.84 * len + t_a;
        let (z_cb, z_ct) = (z_cb0 - lift, z_cb0 - lift + 0.04 * len);
        let r_col = 2.0 * r_s;
        d.tubes.push((Tone::Valve, w(0.0, 0.0, z_cb), w(0.0, 0.0, z_ct), r_col));
        for z in [z_cb, z_ct] {
            let rg = ring(w(0.0, 0.0, z), r_col, 20);
            d.fan(Tone::Valve, w(0.0, 0.0, z), &rg);
            d.lines.push((Tone::Edge, closed(rg)));
        }

        // closing arm
        let x_c = 1.6 * r_s;
        let x_p = x_c + l_out;
        let z_p = z_cb0 - 0.5 * t_a;
        let x_arm = arm.lift.map_or(0.0, |k| val(k) * 1e-3);
        let th = (x_arm / l_in).clamp(-0.9, 0.9).asin();
        let (s, c) = th.sin_cos();
        let at = |a: f64, b: f64| [x_p + c * a - s * b, z_p + s * a + c * b];
        let (a0, a1) = (-(l_out + 0.45 * r_s), l_in + 0.4 * u);
        let pts = [at(a0, -0.5 * t_a), at(a1, -0.5 * t_a), at(a1, 0.5 * t_a), at(a0, 0.5 * t_a)];
        d.extrude(Tone::Arm, o, at(0.5 * (a0 + a1), 0.0), &pts, -0.3 * u, 0.3 * u);
        d.tubes.push((Tone::Fixed, w(x_p, -0.6 * u, z_p), w(x_p, 0.6 * u, z_p), 0.22 * u));

        // closing cam below the input end of the arm, contact at the top
        let roller = cam.face == Face::Roller;
        let x_in = x_p + l_in;
        let z_in_bot = z_p - 0.5 * t_a;
        let r_b = cam.base_r.max(1e-4);
        let z_cc = z_in_bot - r_b - if roller { 2.0 * cam.face_r } else { 0.0 };
        let angle = self.close_angle.map_or(0.0, val).to_radians() + PI;
        Self::draw_cam(d, cam, x_in, z_cc, angle, u);
        if roller {
            let half = 0.45 * cam.width.max(1e-4);
            let zr = z_p + s * l_in - c * 0.5 * t_a - cam.face_r;
            d.tubes.push((Tone::Follower, w(x_in, -half, zr), w(x_in, half, zr), cam.face_r));
        }
    }

    /// Primitives of the valvetrain with the values of one frame (`vals` as laid out in the module documentation;
    /// missing or non-finite values count as 0, which draws the valvetrain at rest).
    pub fn draw(&self, vals: &[f64]) -> Draw {
        let mut d = self.draw_local(vals);
        let (o, q) = (self.origin, self.quat);
        let turn = q != identity_quat();
        let map = |p: &mut [f64; 3]| {
            let r = if turn { crate::assemble::qrot(q, *p) } else { *p };
            *p = [o[0] + r[0], o[1] + r[1], o[2] + r[2]];
        };
        for (_, l) in d.lines.iter_mut() {
            l.iter_mut().for_each(map);
        }
        for (_, t) in d.tris.iter_mut() {
            t.iter_mut().for_each(map);
        }
        for (_, a, b, _) in d.tubes.iter_mut() {
            map(a);
            map(b);
        }
        d
    }

    /// [`Viz::draw`] in the frame of the valvetrain (seat centre at the origin, stem along +z).
    fn draw_local(&self, vals: &[f64]) -> Draw {
        let val = |k: usize| vals.get(k).copied().filter(|x| x.is_finite()).unwrap_or(0.0);
        let angle = val(V_ANGLE).to_radians();
        let lift = val(V_VALVE_LIFT) * 1e-3;
        let o = [0.0; 3];
        let w = |x: f64, y: f64, z: f64| [o[0] + x, o[1] + y, o[2] + z];
        let u = self.unit();
        let hd = self.head_d.max(1e-4);
        let (r_h, r_s) = (0.5 * hd, 0.09 * hd);
        let len = self.stem_len();
        let mut d = Draw::default();

        // valve: head (face disc, margin, cone), stem, retainer
        let z_face = -lift;
        let face = ring(w(0.0, 0.0, z_face), r_h, 24);
        let rim = ring(w(0.0, 0.0, z_face + 0.05 * hd), r_h, 24);
        let neck = ring(w(0.0, 0.0, z_face + 0.45 * hd), r_s, 24);
        d.fan(Tone::Valve, w(0.0, 0.0, z_face), &face);
        d.band(Tone::Valve, &face, &rim);
        d.band(Tone::Valve, &rim, &neck);
        d.tubes.push((Tone::Valve, w(0.0, 0.0, z_face + 0.45 * hd), w(0.0, 0.0, len - lift), r_s));
        // fixed: seat ring and guide
        d.lines.push((Tone::Fixed, closed(ring(w(0.0, 0.0, 0.0), r_h, 32))));
        d.lines.push((Tone::Fixed, closed(ring(w(0.0, 0.0, 0.0), 1.12 * r_h, 32))));
        for z in [0.06 * len, 0.22 * len] {
            d.lines.push((Tone::Fixed, closed(ring(w(0.0, 0.0, z), 2.6 * r_s, 16))));
        }
        for k in 0..4 {
            let a = k as f64 * PI * 0.5;
            let (x, y) = (2.6 * r_s * a.cos(), 2.6 * r_s * a.sin());
            d.lines.push((Tone::Fixed, vec![w(x, y, 0.06 * len), w(x, y, 0.22 * len)]));
        }
        // valve spring between the fixed seat and the retainer that moves with the valve
        let r_c = 0.42 * hd;
        let (z_fix, z_ret) = (0.25 * len, (0.8 * len - lift).max(0.27 * len));
        d.lines.push((Tone::Fixed, closed(ring(w(0.0, 0.0, z_fix), 1.25 * r_c, 32))));
        let ret = ring(w(0.0, 0.0, z_ret), 1.1 * r_c, 24);
        d.fan(Tone::Valve, w(0.0, 0.0, z_ret), &ret);
        for k in 0..self.springs.min(3) {
            let r = r_c * (1.0 - 0.3 * k as f64);
            d.lines.push((Tone::Spring, helix([o[0], o[1]], r, o[2] + z_fix, o[2] + z_ret, 8.0, 12)));
        }

        let Some(cam) = &self.cam else {
            // camless valve: actuator piston on the stem in its housing
            let z_rod = 1.3 * len - lift;
            d.tubes.push((Tone::Arm, w(0.0, 0.0, len - lift), w(0.0, 0.0, z_rod), 1.3 * r_s));
            let pis = ring(w(0.0, 0.0, z_rod), 0.55 * hd, 24);
            d.fan(Tone::Arm, w(0.0, 0.0, z_rod), &pis);
            for z in [1.1 * len, 1.7 * len] {
                d.lines.push((Tone::Fixed, closed(ring(w(0.0, 0.0, z), 0.6 * hd, 24))));
            }
            for k in 0..4 {
                let a = k as f64 * PI * 0.5;
                let (x, y) = (0.6 * hd * a.cos(), 0.6 * hd * a.sin());
                d.lines.push((Tone::Fixed, vec![w(x, y, 1.1 * len), w(x, y, 1.7 * len)]));
            }
            return d;
        };

        // lifts [m] of the parts from the cam to the valve; a passive part follows the part before it
        let mut lifts: Vec<f64> = Vec::with_capacity(self.parts.len());
        let mut prev = val(V_CAM_LIFT) * 1e-3;
        for p in &self.parts {
            let x = p.lift.map(|k| val(k) * 1e-3).unwrap_or(prev);
            lifts.push(x);
            prev = x;
        }
        let top_lift = lifts.first().copied().unwrap_or(lift);
        let roller = cam.face == Face::Roller;
        let first_rocker = self.parts.iter().position(|p| p.kind == PartKind::Rocker);
        let split = first_rocker.map_or(0, |k| k + 1);
        let trim = if roller { 0.7 * cam.face_r } else { 0.0 };

        // the parts below the rocker (or all parts) stand on the valve tip
        let mut z = len;
        for i in (split..self.parts.len()).rev() {
            let h = Self::part_h(&self.parts[i], u);
            let h_draw = if i == 0 { (h - trim).max(0.1 * h) } else { h };
            self.part(&mut d, o, &self.parts[i], 0.0, z - lifts[i], h_draw, u);
            z += h;
        }
        let z_valve_top = z;

        // rocker arm as a finger lever: pivot at x = −l_out, input end at l_in, tip on the valve column
        let (x_col, z_col0) = match first_rocker {
            Some(k) => {
                let (l_in, l_out) = (self.parts[k].dims[0].max(0.2 * u), self.parts[k].dims[1].max(0.2 * u));
                let (x_p, t_a) = (-l_out, 0.5 * u);
                let z_p = z_valve_top + 0.5 * t_a;
                let th = (lifts[k] / l_in).clamp(-0.9, 0.9).asin();
                let (s, c) = th.sin_cos();
                let (s0, s1) = (-0.4 * u, l_in.max(l_out) + 0.4 * u);
                let at = |sl: f64, off: f64| [x_p + c * sl + s * off, z_p - s * sl + c * off];
                let pts = [at(s0, -0.5 * t_a), at(s1, -0.5 * t_a), at(s1, 0.5 * t_a), at(s0, 0.5 * t_a)];
                let mid = at(0.5 * (s0 + s1), 0.0);
                d.extrude(Tone::Arm, o, mid, &pts, -0.3 * u, 0.3 * u);
                d.tubes.push((Tone::Fixed, w(x_p, -0.6 * u, z_p), w(x_p, 0.6 * u, z_p), 0.22 * u));
                (x_p + l_in, z_p + 0.5 * t_a)
            }
            None => (0.0, z_valve_top),
        };
        // the parts above the rocker, under the cam
        let mut z = z_col0;
        for i in (0..first_rocker.unwrap_or(0)).rev() {
            let h = Self::part_h(&self.parts[i], u);
            let h_draw = if i == 0 { (h - trim).max(0.1 * h) } else { h };
            self.part(&mut d, o, &self.parts[i], x_col, z - lifts[i], h_draw, u);
            z += h;
        }
        let z_top = z;

        // the cam on the camshaft, turned by the cam angle, with the profile as drawn by its follower
        let r_b = cam.base_r.max(1e-4);
        let z_c = z_top + r_b;
        Self::draw_cam(&mut d, cam, x_col, z_c, angle, u);
        // roller of the follower on the cam
        if roller {
            let half = 0.45 * cam.width.max(1e-4);
            let zr = z_top - top_lift - cam.face_r;
            d.tubes.push((Tone::Follower, w(x_col, -half, zr), w(x_col, half, zr), cam.face_r));
        }
        self.draw_closing(&mut d, vals, len, lift);
        d
    }

    /// Fixes the bounds of the drawing over the strokes: `stroke` are the largest values [mm] in the layout of the frame
    /// values (the angle entry is ignored: the cam is drawn at 24 angles), taken at once as the far end of the stroke
    /// together with the rest position, so that the cam, every follower and the valve are inside at their largest lift.
    pub fn finish(mut self, stroke: &[f64]) -> Viz {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        let n = self.n_values.max(N_BASE);
        let rest = vec![0.0; n];
        let full: Vec<f64> =
            (0..n).map(|k| stroke.get(k).copied().filter(|x| x.is_finite()).unwrap_or(0.0).max(0.0)).collect();
        for vals in [rest, full] {
            for i in 0..24 {
                let a = 15.0 * i as f64;
                let mut v = vals.clone();
                v[V_ANGLE] = a;
                if let Some(k) = self.close_angle.filter(|k| *k < n) {
                    v[k] = a;
                }
                let (l, h) = self.draw(&v).bounds();
                for k in 0..3 {
                    lo[k] = lo[k].min(l[k]);
                    hi[k] = hi[k].max(h[k]);
                }
            }
        }
        // the cam is sampled every 15 degrees: a margin covers the sweep between the samples
        let pad = 0.02 * self.unit();
        self.lo = lo.map(|x| x - pad);
        self.hi = hi.map(|x| x + pad);
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Cam with a cosine lobe of the height `h_max` [m] centred at the cam angle `nose` [deg]: h = h_max (1 + cos(φ − φ_n)) / 2.
    fn lobe_cam(face: Face, base_r: f64, h_max: f64, nose_deg: f64) -> CamViz {
        let n = N_SAMPLES;
        let nose = nose_deg.to_radians();
        let h: Vec<f64> = (0..n).map(|i| 0.5 * h_max * (1.0 + (TAU * i as f64 / n as f64 - nose).cos())).collect();
        let v: Vec<f64> = (0..n).map(|i| -0.5 * h_max * (TAU * i as f64 / n as f64 - nose).sin()).collect();
        CamViz::from_samples("Cam", base_r, 0.012, face, if face == Face::Roller { 0.009 } else { 0.016 }, &h, &v)
    }

    fn viz(cam: Option<CamViz>, parts: Vec<Part>) -> Viz {
        let n_values = N_BASE + parts.iter().filter(|p| p.lift.is_some()).count();
        Viz {
            slot: 0,
            n_values,
            origin: [0.0; 3],
            quat: identity_quat(),
            head_d: 0.036,
            springs: 1,
            cam,
            parts,
            close_cam: None,
            close_angle: None,
            close_parts: vec![],
            lo: [0.0; 3],
            hi: [0.0; 3],
        }
    }

    fn tappet(k: usize) -> Part {
        Part { kind: PartKind::Tappet, lift: Some(k), dims: [0.0; 2] }
    }

    /// z of the end of the valve stem tube.
    fn stem_top(d: &Draw) -> f64 {
        d.tubes.iter().find(|t| t.0 == Tone::Valve).map(|t| t.2[2]).expect("stem tube")
    }

    fn spring_z_span(d: &Draw) -> f64 {
        let pts = &d.lines.iter().find(|l| l.0 == Tone::Spring).expect("spring helix").1;
        let (lo, hi) = pts.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |a, p| (a.0.min(p[2]), a.1.max(p[2])));
        hi - lo
    }

    #[test]
    fn a_constant_lift_draws_a_circle_of_the_lifted_radius() {
        for face in [Face::Flat, Face::Roller] {
            let cam = CamViz::from_samples("Cam", 0.016, 0.012, face, 0.009, &vec![0.004; 1440], &vec![0.0; 1440]);
            assert_eq!(cam.lift.len(), N_SAMPLES, "profile sampled down to {N_SAMPLES} points");
            for q in cam.outline() {
                assert!(((q[0] * q[0] + q[1] * q[1]).sqrt() - 0.016 - 0.004).abs() < 1e-7, "{face:?}: point {q:?}");
            }
        }
    }

    #[test]
    fn flat_follower_outline_is_enclosed_by_every_contact_line() {
        // support function p(φ): no point of the (convex) outline lies beyond the follower face line of any angle
        let cam = lobe_cam(Face::Flat, 0.016, 0.006, 150.0);
        let o = cam.outline();
        let n = o.len();
        for i in (0..n).step_by(9) {
            let psi = -PI / 2.0 - TAU * i as f64 / n as f64;
            let p = 0.016 + cam.lift[i] as f64;
            for q in &o {
                assert!(
                    q[0] * psi.cos() + q[1] * psi.sin() <= p + 1e-6,
                    "point {q:?} beyond the face line of sample {i}"
                );
            }
            // and the contact point of the sample lies on its line
            let q = o[i];
            assert!((q[0] * psi.cos() + q[1] * psi.sin() - p).abs() < 1e-6);
        }
    }

    #[test]
    fn roller_outline_keeps_the_roller_radius_from_every_pitch_point() {
        let cam = lobe_cam(Face::Roller, 0.016, 0.006, 150.0);
        let o = cam.outline();
        let n = o.len();
        let r = cam.face_r;
        for i in (0..n).step_by(9) {
            let psi = -PI / 2.0 - TAU * i as f64 / n as f64;
            let big = 0.016 + r + cam.lift[i] as f64;
            let c = [big * psi.cos(), big * psi.sin()];
            let dmin =
                o.iter().map(|q| ((q[0] - c[0]).powi(2) + (q[1] - c[1]).powi(2)).sqrt()).fold(f64::INFINITY, f64::min);
            assert!(
                (dmin - r).abs() < 2e-5,
                "sample {i}: closest cam point {dmin} m from the roller centre vs r = {r}"
            );
        }
    }

    #[test]
    fn the_nose_points_down_when_the_cam_angle_reaches_the_nose() {
        let nose = 50.0;
        let v = viz(Some(lobe_cam(Face::Flat, 0.016, 0.006, nose)), vec![tappet(3)]);
        let d = v.draw(&[nose, 0.0, 0.0, 0.0]);
        let (_, mark) = d.lines.iter().find(|l| l.0 == Tone::Mark).expect("nose marker");
        let (c, tip) = (mark[0], mark[1]);
        let ang = (tip[2] - c[2]).atan2(tip[0] - c[0]);
        assert!((ang + PI / 2.0).abs() < 1e-3, "nose at {} deg", ang.to_degrees());
        // 30 degrees later the nose has turned 30 degrees counter-clockwise (in the x–z plane) from the bottom
        let d = v.draw(&[nose + 30.0, 0.0, 0.0, 0.0]);
        let (_, mark) = d.lines.iter().find(|l| l.0 == Tone::Mark).unwrap();
        let ang = (mark[1][2] - mark[0][2]).atan2(mark[1][0] - mark[0][0]);
        assert!((ang - (-PI / 2.0 + 30f64.to_radians())).abs() < 1e-3, "nose at {} deg", ang.to_degrees());
    }

    #[test]
    fn valve_and_spring_follow_the_valve_lift() {
        let v = viz(Some(lobe_cam(Face::Flat, 0.016, 0.006, 180.0)), vec![tappet(3)]);
        let rest = v.draw(&[0.0; 4]);
        let open = v.draw(&[0.0, 0.0, 7.0, 0.0]);
        assert!((stem_top(&rest) - stem_top(&open) - 0.007).abs() < 1e-12, "stem moves down by the lift");
        assert!((spring_z_span(&rest) - spring_z_span(&open) - 0.007).abs() < 1e-12, "spring compresses by the lift");
        let head = |d: &Draw| {
            d.tris
                .iter()
                .filter(|t| t.0 == Tone::Valve)
                .flat_map(|t| t.1.iter().map(|p| p[2]))
                .fold(f64::INFINITY, f64::min)
        };
        assert!((head(&rest) - head(&open) - 0.007).abs() < 1e-12, "head moves down by the lift");
        // the head face is on the seat plane at rest
        assert!(head(&rest).abs() < 1e-12);
    }

    #[test]
    fn tappet_and_roller_follow_their_own_lift() {
        let mut cam = lobe_cam(Face::Roller, 0.016, 0.009, 180.0);
        cam.face_r = 0.009;
        let v = viz(Some(cam), vec![tappet(3)]);
        let roller_z = |d: &Draw| {
            d.tubes
                .iter()
                .find(|t| t.0 == Tone::Follower && (t.1[1] - t.2[1]).abs() > 1e-6 && t.1[1] < 0.0)
                .map(|t| t.1[2])
                .expect("roller")
        };
        let (a, b) = (v.draw(&[0.0, 0.0, 0.0, 0.0]), v.draw(&[0.0, 4.0, 0.0, 4.0]));
        assert!((roller_z(&a) - roller_z(&b) - 0.004).abs() < 1e-12, "roller follows the tappet lift");
    }

    #[test]
    fn rocker_input_end_follows_the_lift_and_tip_stays_on_the_valve() {
        let rocker = Part { kind: PartKind::Rocker, lift: Some(3), dims: [0.025, 0.040] };
        let v = viz(Some(lobe_cam(Face::Flat, 0.016, 0.006, 180.0)), vec![rocker]);
        let arm = |d: &Draw| {
            // arm prism: the extreme x of the triangles of the Arm tone is the tip end (s1 beyond the larger arm)
            let pts: Vec<[f64; 3]> = d.tris.iter().filter(|t| t.0 == Tone::Arm).flat_map(|t| t.1.to_vec()).collect();
            let hi = pts.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max);
            let lo = pts.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min);
            (lo, hi, pts.iter().map(|p| p[2]).fold(f64::INFINITY, f64::min))
        };
        let (rest, open) = (v.draw(&[0.0; 4]), v.draw(&[0.0, 5.0, 0.0, 5.0]));
        let (lo0, hi0, _) = arm(&rest);
        // pivot 40 mm to the left of the valve axis, arm from −0.4 u behind the pivot to 0.4 u beyond the longer arm
        let u = 0.016;
        assert!((lo0 - (-0.040 - 0.4 * u)).abs() < 1e-9, "arm start {lo0}");
        assert!((hi0 - (-0.040 + 0.040 + 0.4 * u)).abs() < 1e-9, "arm end {hi0}");
        // turning down by asin(5 mm / 25 mm) about the pivot lowers the arm
        let (_, _, z_rest) = arm(&rest);
        let (_, _, z_open) = arm(&open);
        assert!(z_open < z_rest - 0.005, "arm lowered: {z_rest} -> {z_open}");
    }

    #[test]
    fn camless_valve_has_an_actuator_and_no_cam() {
        let v = viz(None, vec![]);
        let d = v.draw(&[0.0; 3]);
        assert!(d.tris.iter().all(|t| t.0 != Tone::Cam) && d.lines.iter().all(|l| l.0 != Tone::Mark));
        assert!(d.tubes.iter().any(|t| t.0 == Tone::Arm), "actuator rod");
    }

    #[test]
    fn missing_values_draw_the_rest_pose() {
        let v = viz(Some(lobe_cam(Face::Flat, 0.016, 0.006, 180.0)), vec![tappet(3)]);
        let a = v.draw(&[]);
        let b = v.draw(&[0.0, 0.0, 0.0, 0.0]);
        assert_eq!(a.tris.len(), b.tris.len());
        assert_eq!(a.bounds(), b.bounds());
        let c = v.draw(&[f64::NAN, f64::NAN, f64::NAN, f64::NAN]);
        assert_eq!(a.bounds(), c.bounds());
    }

    fn tube_dir(d: &Draw, tone: Tone) -> [f64; 3] {
        let t = d.tubes.iter().find(|t| t.0 == tone).expect("tube");
        let v = [t.2[0] - t.1[0], t.2[1] - t.1[1], t.2[2] - t.1[2]];
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        [v[0] / l, v[1] / l, v[2] / l]
    }

    fn near(a: [f64; 3], b: [f64; 3]) -> bool {
        (0..3).all(|k| (a[k] - b[k]).abs() < 1e-9)
    }

    #[test]
    fn placement_quaternion_turns_z_onto_the_axis_and_rolls_about_it() {
        use crate::assemble::qrot;
        assert_eq!(placement_quat([0.0; 3], 30.0), [1.0, 0.0, 0.0, 0.0], "no axis: identity");
        for a in [[1.0f64, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 2.0, -2.0]] {
            let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
            let want = [a[0] / l, a[1] / l, a[2] / l];
            for roll in [0.0, 37.0] {
                let q = placement_quat(a, roll);
                assert!(
                    near(qrot(q, [0.0, 0.0, 1.0]), want),
                    "axis {a:?} roll {roll}: z -> {:?}",
                    qrot(q, [0.0, 0.0, 1.0])
                );
            }
        }
        // a roll of 90 deg about +z turns y to -x
        assert!(near(qrot(placement_quat([0.0, 0.0, 1.0], 90.0), [0.0, 1.0, 0.0]), [-1.0, 0.0, 0.0]));
    }

    #[test]
    fn placement_moves_and_turns_the_drawing() {
        let mut v = viz(Some(lobe_cam(Face::Flat, 0.016, 0.006, 180.0)), vec![tappet(3)]);
        let vals = [30.0, 2.0, 3.0, 2.0];
        let base = v.draw(&vals);
        assert!(
            near(tube_dir(&base, Tone::Valve), [0.0, 0.0, 1.0]) && near(tube_dir(&base, Tone::Shaft), [0.0, 1.0, 0.0])
        );
        v.origin = [1.0, 2.0, 3.0];
        let moved = v.draw(&vals);
        for (a, b) in base.tris.iter().zip(&moved.tris) {
            for k in 0..3 {
                assert!(
                    near([b.1[k][0] - 1.0, b.1[k][1] - 2.0, b.1[k][2] - 3.0], a.1[k]),
                    "triangle point not shifted by the origin"
                );
            }
        }
        // stem along +x
        v.quat = placement_quat([1.0, 0.0, 0.0], 0.0);
        let d = v.draw(&vals);
        assert!(near(tube_dir(&d, Tone::Valve), [1.0, 0.0, 0.0]), "stem direction {:?}", tube_dir(&d, Tone::Valve));
        // roll 90 deg about the stem axis (+z) swings the camshaft from y to -x; the seat ring stays centred on the origin
        v.quat = placement_quat([0.0, 0.0, 1.0], 90.0);
        let d = v.draw(&vals);
        assert!(
            near(tube_dir(&d, Tone::Shaft), [-1.0, 0.0, 0.0]),
            "camshaft direction {:?}",
            tube_dir(&d, Tone::Shaft)
        );
        let seat = &d.lines.iter().find(|l| l.0 == Tone::Fixed).unwrap().1;
        let mid = |k: usize| {
            let (lo, hi) = seat.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |a, p| (a.0.min(p[k]), a.1.max(p[k])));
            0.5 * (lo + hi)
        };
        assert!(near([mid(0), mid(1), mid(2)], [1.0, 2.0, 3.0]), "seat ring centred on the origin");
    }

    #[test]
    fn bounds_cover_the_placed_drawing_at_the_largest_strokes_of_every_part() {
        let rocker = Part { kind: PartKind::Rocker, lift: Some(4), dims: [0.025, 0.040] };
        let mut v = viz(Some(lobe_cam(Face::Roller, 0.016, 0.006, 180.0)), vec![tappet(3), rocker]);
        v.origin = [0.5, -0.2, 0.1];
        v.quat = placement_quat([0.0, 1.0, 0.0], 25.0);
        let stroke = [0.0, 6.0, 9.6, 6.0, 6.0];
        let v = v.finish(&stroke);
        for angle in [0.0, 47.0, 133.0, 200.0, 311.0] {
            for vals in [[angle, 0.0, 0.0, 0.0, 0.0], [angle, 6.0, 9.6, 6.0, 6.0], [angle, 3.0, 4.0, 2.0, 5.0]] {
                let d = v.draw(&vals);
                let (lo, hi) = d.bounds();
                for k in 0..3 {
                    assert!(
                        lo[k] >= v.lo[k] - 1e-9 && hi[k] <= v.hi[k] + 1e-9,
                        "angle {angle}, {vals:?}: axis {k} {} .. {} outside {} .. {}",
                        lo[k],
                        hi[k],
                        v.lo[k],
                        v.hi[k]
                    );
                }
            }
        }
    }

    #[test]
    fn old_viz_without_the_orientation_loads_as_the_identity() {
        let v = viz(None, vec![]);
        let mut j = serde_json::to_value(&v).unwrap();
        assert!(j.as_object_mut().unwrap().remove("quat").is_some());
        let old: Viz = serde_json::from_value(j).expect("viz without quat");
        assert_eq!(old.quat, [1.0, 0.0, 0.0, 0.0]);
    }

    /// Valve with a desmodromic closing side: values [angle, cam lift, valve lift, tappet lift, closing cam angle,
    /// closing arm lift].
    fn desmo_viz(face: Face) -> Viz {
        let mut v = viz(Some(lobe_cam(Face::Flat, 0.016, 0.006, 180.0)), vec![tappet(3)]);
        v.close_cam = Some(lobe_cam(face, 0.016, 0.009, 180.0));
        v.close_angle = Some(4);
        v.close_parts = vec![Part { kind: PartKind::Desmo, lift: Some(5), dims: [0.020, 0.020] }];
        v.n_values = N_BASE + 3;
        v
    }

    #[test]
    fn closing_side_draws_a_second_cam_that_turns_with_its_own_angle() {
        // `desmo_viz` places the closing cam lobe nose at 180 deg.
        let nose = 180.0;
        let v = desmo_viz(Face::Flat);
        let d = v.draw(&[0.0, 0.0, 0.0, 0.0, nose, 0.0]);
        let marks: Vec<&Vec<[f64; 3]>> = d.lines.iter().filter(|l| l.0 == Tone::Mark).map(|l| &l.1).collect();
        assert_eq!(marks.len(), 2, "opening and closing cam");
        // the contact of the closing cam is at the top: the nose points up when the closing cam angle reaches it
        let (c, tip) = (marks[1][0], marks[1][1]);
        let ang = (tip[2] - c[2]).atan2(tip[0] - c[0]);
        assert!((ang - PI / 2.0).abs() < 1e-3, "closing nose at {} deg", ang.to_degrees());
        // the closing cam is on the +x side of the valve axis, away from the opening chain
        assert!(c[0] > marks[0][0][0] + 0.02, "closing cam at x = {}, opening cam at x = {}", c[0], marks[0][0][0]);
        // the opening cam does not follow the closing cam angle
        let e = v.draw(&[0.0, 0.0, 0.0, 0.0, nose + 90.0, 0.0]);
        let marks_e: Vec<&Vec<[f64; 3]>> = e.lines.iter().filter(|l| l.0 == Tone::Mark).map(|l| &l.1).collect();
        assert_eq!(marks_e[0], marks[0]);
        assert_ne!(marks_e[1], marks[1]);
    }

    #[test]
    fn closing_arm_tip_goes_down_with_its_lift_and_the_collar_with_the_valve() {
        let v = desmo_viz(Face::Roller);
        let arm_z = |d: &Draw| {
            d.tris
                .iter()
                .filter(|t| t.0 == Tone::Arm)
                .flat_map(|t| t.1.iter().map(|p| p[2]))
                .fold(f64::INFINITY, f64::min)
        };
        let rest = v.draw(&[0.0; 6]);
        let open = v.draw(&[0.0, 0.0, 4.0, 0.0, 0.0, 4.0]);
        // x_arm = 4 mm on arms of 20 mm: the tip end sits about 4 mm lower than at rest (the lever is a little thicker
        // than a line, so only a lower bound)
        assert!(arm_z(&open) < arm_z(&rest) - 0.0035, "arm lowered: {} -> {}", arm_z(&rest), arm_z(&open));
        // the collar (the Valve tone tube of the largest radius) goes down with the valve
        let collar_z = |d: &Draw| {
            d.tubes.iter().filter(|t| t.0 == Tone::Valve).max_by(|a, b| a.3.total_cmp(&b.3)).map(|t| t.1[2]).unwrap()
        };
        assert!((collar_z(&rest) - collar_z(&open) - 0.004).abs() < 1e-12, "collar follows the valve lift");
    }

    #[test]
    fn closing_side_is_inside_the_bounds_and_survives_json() {
        let v = desmo_viz(Face::Roller).finish(&[0.0, 6.0, 9.0, 6.0, 0.0, 9.0]);
        for angle in [0.0, 70.0, 180.0, 290.0] {
            for vals in [[angle, 0.0, 0.0, 0.0, angle, 0.0], [angle, 6.0, 9.0, 6.0, angle, 9.0]] {
                let (lo, hi) = v.draw(&vals).bounds();
                for k in 0..3 {
                    assert!(lo[k] >= v.lo[k] - 1e-9 && hi[k] <= v.hi[k] + 1e-9, "angle {angle}: axis {k}");
                }
            }
        }
        let w: Viz = serde_json::from_str(&serde_json::to_string(&v).unwrap()).unwrap();
        assert_eq!((w.close_angle, w.close_parts.len()), (Some(4), 1));
        assert_eq!(w.close_cam.as_ref().map(|c| c.lift.len()), Some(N_SAMPLES));
        // old results without the closing side load as a plain valvetrain
        let mut j = serde_json::to_value(&v).unwrap();
        for k in ["close_cam", "close_angle", "close_parts"] {
            assert!(j.as_object_mut().unwrap().remove(k).is_some());
        }
        let old: Viz = serde_json::from_value(j).expect("viz without the closing side");
        assert!(old.close_cam.is_none() && old.close_parts.is_empty());
    }

    #[test]
    fn bounds_cover_the_stroke_and_survive_json() {
        let v = viz(Some(lobe_cam(Face::Flat, 0.016, 0.009, 180.0)), vec![tappet(3)]).finish(&[0.0, 9.0, 9.0, 9.0]);
        assert!(v.lo[2] <= -0.009 + 1e-9, "head at full lift inside the bounds: {:?}", v.lo);
        assert!(v.hi[2] > v.stem_len(), "cam above the stem");
        let s = serde_json::to_string(&v).unwrap();
        let w: Viz = serde_json::from_str(&s).unwrap();
        assert_eq!((w.slot, w.n_values, w.springs), (v.slot, v.n_values, v.springs));
        assert_eq!(w.cam.as_ref().map(|c| c.lift.len()), Some(N_SAMPLES));
        assert!(w.lo.iter().zip(&v.lo).all(|(a, b)| (a - b).abs() < 1e-12));
    }
}
