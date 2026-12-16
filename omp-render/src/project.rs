//! Camera and projection of a [`RenderScene`](super::scene::RenderScene) into the screen-space [`Scene`] that the
//! rasterizers of the 3D viewer draw: triangles with camera depths and shaded vertex colors, analytic spheres and
//! depth-tested line segments, plus the projected labels, value-tag anchors and overlay markers of the egui layer.
//!
//! The projection is where shading happens (the light and the material of each triangle are applied to the world
//! normals), so the same world scene can also go to a different renderer without being baked first.

use super::scene::{RenderScene, Stroke, WorldSeg, WorldSphere, WorldTri, add, cross, dot, norm, scale, sub};
use ecolor::Color32;
use emath::{Pos2, Rect, Vec2};
use rayon::prelude::*;

/// Perspective or orthographic camera with its viewport.
#[derive(Clone, Copy)]
pub struct Cam {
    pub eye: [f64; 3],
    pub r: [f64; 3],
    pub u: [f64; 3],
    pub f: [f64; 3],
    pub focal: f64,
    pub ortho: bool,
    pub ortho_scale: f64,
    pub ortho_inv_far: f64,
    /// screen position of the view axis (the center of `view`)
    pub c: Pos2,
    /// the viewport (points)
    pub view: Rect,
}

/// Near clipping distance of the camera.
pub const NEAR: f64 = 0.02;

impl Cam {
    /// Orbit camera looking at `target` from distance `dist`: right, up, forward vectors and the eye.
    pub fn basis(yaw: f64, pitch: f64, dist: f64, target: [f64; 3]) -> ([f64; 3], [f64; 3], [f64; 3], [f64; 3]) {
        let (cp, sp) = (pitch.cos(), pitch.sin());
        let (cy, sy) = (yaw.cos(), yaw.sin());
        let eye = add(target, scale([cp * cy, cp * sy, sp], dist));
        let f = norm(sub(target, eye));
        let r = norm(cross(f, [0.0, 0.0, 1.0]));
        let u = cross(r, f);
        (r, u, f, eye)
    }
    /// Focal length (points) of the 0.8 rad field of view the viewer uses for a viewport of `view`.
    pub fn default_focal(view: Rect) -> f64 {
        view.width().min(view.height()) as f64 * 0.5 / (0.5f64 * 0.8).tan()
    }
    /// The one light of the scene: from the upper left of the viewer.
    pub fn light(&self) -> [f64; 3] {
        norm(add(scale(self.f, -1.0), add(scale(self.u, 0.6), scale(self.r, -0.4))))
    }
    /// screen position and depth
    pub fn p(&self, w: [f64; 3]) -> Option<(Pos2, f64)> {
        let d = sub(w, self.eye);
        let z = dot(d, self.f);
        if z < 1e-6 {
            return None;
        }
        let x = dot(d, self.r);
        let y = dot(d, self.u);
        if self.ortho {
            Some((
                Pos2::new(
                    (self.c.x as f64 + x * self.ortho_scale) as f32,
                    (self.c.y as f64 - y * self.ortho_scale) as f32,
                ),
                z,
            ))
        } else {
            Some((
                Pos2::new((self.c.x as f64 + x / z * self.focal) as f32, (self.c.y as f64 - y / z * self.focal) as f32),
                z,
            ))
        }
    }
    /// depth along the view axis
    pub fn depth(&self, w: [f64; 3]) -> f64 {
        dot(sub(w, self.eye), self.f)
    }
    /// Whether a sphere around `w` can be seen (false only if it lies wholly outside the view frustum).
    pub fn visible(&self, w: [f64; 3], rad: f64) -> bool {
        let d = sub(w, self.eye);
        let (x, y, z) = (dot(d, self.r), dot(d, self.u), dot(d, self.f));
        if z + rad < NEAR {
            return false;
        }
        if self.ortho {
            let hx = (self.view.width() as f64 * 0.5 + 4.0) / self.ortho_scale;
            let hy = (self.view.height() as f64 * 0.5 + 4.0) / self.ortho_scale;
            return x.abs() <= hx + rad && y.abs() <= hy + rad;
        }
        // side planes through the eye (a few pixels of margin)
        let tx = (self.view.width() as f64 * 0.5 + 4.0) / self.focal;
        let ty = (self.view.height() as f64 * 0.5 + 4.0) / self.focal;
        let inside = |s: f64, t: f64| (s - z * t) / (1.0 + t * t).sqrt() <= rad;
        inside(x, tx) && inside(-x, tx) && inside(y, ty) && inside(-y, ty)
    }
    /// World point at depth `z` on the view ray through the screen point `p`.
    pub fn unproject(&self, p: Pos2, z: f64) -> [f64; 3] {
        if self.ortho {
            let (x, y) = ((p.x - self.c.x) as f64 / self.ortho_scale, (self.c.y - p.y) as f64 / self.ortho_scale);
            return add(self.eye, add(scale(self.r, x), add(scale(self.u, y), scale(self.f, z))));
        }
        let (x, y) = ((p.x - self.c.x) as f64 / self.focal, (self.c.y - p.y) as f64 / self.focal);
        add(self.eye, scale(add(self.f, add(scale(self.r, x), scale(self.u, y))), z))
    }
}

/// A projected triangle: screen points, camera depths and colors (already shaded) per vertex.
pub struct Tri {
    pub p: [Pos2; 3],
    pub d: [f32; 3],
    pub colors: [Color32; 3],
    pub comp: u32,
    /// drawn alpha-blended (after the opaque surfaces, no depth write) with the colors' alpha
    pub blend: bool,
}

/// A sphere drawn analytically (ray–sphere intersection per pixel) instead of as triangles:
/// models with thousands of spheres (granular beds, particle clouds) stay responsive.
pub struct Sphere {
    /// center in camera coordinates (right, up, forward)
    pub c: [f32; 3],
    pub r: f32,
    /// screen bounds (points)
    pub bounds: Rect,
    /// body axes in camera coordinates (octant bands show the rotation)
    pub axes: [[f32; 3]; 3],
    /// unshaded colors of the alternating octants (0..255)
    pub colors: [[f32; 3]; 2],
    pub comp: u32,
}

impl Sphere {
    /// Nearest intersection with the view ray (x, y, 1): depth and the vector from the center.
    #[inline]
    pub fn hit(&self, x: f32, y: f32) -> Option<(f32, [f32; 3])> {
        let c = self.c;
        let a = x * x + y * y + 1.0;
        let k = (x * c[0] + y * c[1] + c[2]) / a;
        // offset of the closest point of the ray from the center (stable for small, far spheres)
        let o = [k * x - c[0], k * y - c[1], k - c[2]];
        let h = self.r * self.r - (o[0] * o[0] + o[1] * o[1] + o[2] * o[2]);
        if h < 0.0 {
            return None;
        }
        let dt = (h / a).sqrt();
        Some((k - dt, [o[0] - dt * x, o[1] - dt * y, o[2] - dt]))
    }
    /// Nearest intersection with a parallel ray `(x, y, z)` in orthographic mode.
    #[inline]
    pub fn hit_ortho(&self, x: f32, y: f32) -> Option<(f32, [f32; 3])> {
        let dx = x - self.c[0];
        let dy = y - self.c[1];
        let h = self.r * self.r - (dx * dx + dy * dy);
        if h < 0.0 {
            return None;
        }
        let dt = h.sqrt();
        Some((self.c[2] - dt, [dx, dy, -dt]))
    }
}

/// A depth-tested line segment with round ends (a dot when both ends coincide).
pub struct Seg {
    /// end points (points) and their camera depths
    pub a: Pos2,
    pub b: Pos2,
    pub za: f32,
    pub zb: f32,
    /// half width (points)
    pub r: f32,
    /// unmultiplied sRGB color and alpha
    pub rgba: [u8; 4],
    /// packed pick id (`u32::MAX` when unpickable)
    pub id: u32,
}

fn shade_k(n: [f64; 3], light: [f64; 3]) -> f64 {
    let n = norm(n);
    let d = dot(n, light).abs();
    // diffuse + a little specular highlight
    0.32 + 0.6 * d + 0.12 * d.powi(24)
}

/// Shades base color `c` with normal `n` under `light` using metallic-roughness response.
/// Preserves alpha for translucent materials.
fn shade_mat(c: Color32, n: [f64; 3], light: [f64; 3], metallic: f32, roughness: f32) -> Color32 {
    let n = norm(n);
    let d = dot(n, light).abs();
    let m = (metallic as f64).clamp(0.0, 1.0);
    let r = (roughness as f64).clamp(0.04, 1.0);
    let gloss = 1.0 - r;
    let exp = 4.0 + 96.0 * gloss * gloss;
    let spec = (0.04 + 0.52 * gloss.powf(1.4)) * (0.55 + 0.45 * m) * d.powf(exp);
    let amb = 0.28 - 0.10 * m;
    let diff = (0.64 - 0.14 * m) * d + 0.12 * m * d * d;
    let k = amb + diff;
    let [cr, cg, cb, ca] = c.to_srgba_unmultiplied();
    let ch = |u: u8| -> u8 {
        let base = u as f64 / 255.0;
        let spec_tint = (1.0 - m) + m * (0.35 + 0.65 * base);
        ((base * k + spec * spec_tint).clamp(0.0, 1.0) * 255.0).round() as u8
    };
    Color32::from_rgba_unmultiplied(ch(cr), ch(cg), ch(cb), ca)
}

fn mul(c: Color32, k: f64) -> Color32 {
    let f = |x: u8| ((x as f64) * k).clamp(0.0, 255.0) as u8;
    let [r, g, b, a] = c.to_srgba_unmultiplied();
    Color32::from_rgba_unmultiplied(f(r), f(g), f(b), a)
}

/// Projected scene: what the rasterizers draw, plus the labels, value-tag anchors and overlay markers drawn on top by
/// egui.
pub struct Scene<'a> {
    pub cam: &'a Cam,
    pub tris: Vec<Tri>,
    pub spheres: Vec<Sphere>,
    pub segs: Vec<Seg>,
    /// markers drawn over the image (no depth test)
    pub overlay: Vec<(Vec<Pos2>, Stroke)>,
    pub labels: Vec<(Pos2, String, Color32)>,
    /// screen anchor of each component (for value tags), first one wins
    pub anchors: Vec<(u32, Pos2)>,
    pub light: [f64; 3],
}

/// Shades the base color `c` of a vertex with the world normal `n`: the metallic-roughness response of `mat`, or the
/// plain diffuse + highlight response.
fn shade(light: [f64; 3], mat: Option<(f32, f32)>, c: Color32, n: [f64; 3]) -> Color32 {
    if let Some((m, r)) = mat { shade_mat(c, n, light, m, r) } else { mul(c, shade_k(n, light)) }
}

/// Projects `rs` through `cam` (in parallel chunks; the order of the primitives is kept). The viewer builds `rs` with the
/// same camera, so view-dependent tessellation matches the projection.
pub fn project<'a>(rs: &RenderScene, cam: &'a Cam) -> Scene<'a> {
    let light = rs.light;
    let tris = par_collect(&rs.tris, 4096, |t, out| project_tri(cam, light, t, out));
    let spheres = par_collect(&rs.spheres, 2048, |s, out| project_sphere(cam, s, out));
    let segs = par_collect(&rs.segs, 4096, |s, out| project_seg(cam, s, out));
    let mut sc = Scene { cam, tris, spheres, segs, overlay: vec![], labels: vec![], anchors: vec![], light };
    for (c, p) in &rs.anchors {
        if let Some(s) = cam.p(*p) {
            sc.anchors.push((*c, s.0));
        }
    }
    for d in &rs.overlay {
        if let Some(s) = cam.p(d.p) {
            sc.overlay.push((vec![s.0, s.0 + Vec2::new(0.1, 0.0)], Stroke::new(d.size, d.color)));
        }
    }
    for (p, t, c) in &rs.labels {
        if let Some(s) = cam.p(*p) {
            sc.labels.push((s.0, t.clone(), *c));
        }
    }
    sc
}

/// `f` over `items` in chunks of `grain` run in parallel, the outputs concatenated in order.
fn par_collect<T: Sync, U: Send>(items: &[T], grain: usize, f: impl Fn(&T, &mut Vec<U>) + Sync) -> Vec<U> {
    if items.len() <= grain {
        let mut out = Vec::with_capacity(items.len());
        items.iter().for_each(|x| f(x, &mut out));
        return out;
    }
    let parts: Vec<Vec<U>> = items
        .par_chunks(grain)
        .map(|c| {
            let mut out = Vec::with_capacity(c.len());
            c.iter().for_each(|x| f(x, &mut out));
            out
        })
        .collect();
    let mut all = Vec::with_capacity(parts.iter().map(Vec::len).sum());
    parts.into_iter().for_each(|p| all.extend(p));
    all
}

fn push_tri(out: &mut Vec<Tri>, p: [(Pos2, f64); 3], colors: [Color32; 3], comp: u32, blend: bool) {
    out.push(Tri {
        p: p.map(|x| x.0),
        d: p.map(|x| x.1 as f32),
        colors,
        comp,
        blend: blend && colors.iter().any(|c| c.a() < 255),
    });
}

fn project_tri(cam: &Cam, light: [f64; 3], t: &WorldTri, out: &mut Vec<Tri>) {
    if t.raw {
        // colors as given, projected without clipping against the near plane
        if let (Some(pa), Some(pb), Some(pc)) = (cam.p(t.v[0]), cam.p(t.v[1]), cam.p(t.v[2])) {
            push_tri(out, [pa, pb, pc], t.col, t.comp, t.blend);
        }
        return;
    }
    let colors = if t.shade { [0, 1, 2].map(|i| shade(light, t.mat, t.col[i], t.n[i])) } else { t.col };
    push_clipped(out, cam, t.v, colors, t.comp, t.blend);
}

/// Projects a triangle (colors already shaded) into `out`, clipped against the near plane: a large triangle (the floor)
/// that reaches behind the camera keeps its visible part instead of being dropped whole.
fn push_clipped(out: &mut Vec<Tri>, cam: &Cam, v: [[f64; 3]; 3], colors: [Color32; 3], comp: u32, blend: bool) {
    let z = v.map(|p| cam.depth(p));
    if z.iter().all(|z| *z >= NEAR) {
        if let (Some(pa), Some(pb), Some(pc)) = (cam.p(v[0]), cam.p(v[1]), cam.p(v[2])) {
            push_tri(out, [pa, pb, pc], colors, comp, blend);
        }
        return;
    }
    if z.iter().all(|z| *z < NEAR) {
        return;
    }
    // Sutherland-Hodgman against z = NEAR (world point, color)
    let lerp = |a: Color32, b: Color32, t: f64| {
        let (a, b) = (a.to_array(), b.to_array());
        Color32::from_rgba_premultiplied(
            (a[0] as f64 + (b[0] as f64 - a[0] as f64) * t) as u8,
            (a[1] as f64 + (b[1] as f64 - a[1] as f64) * t) as u8,
            (a[2] as f64 + (b[2] as f64 - a[2] as f64) * t) as u8,
            (a[3] as f64 + (b[3] as f64 - a[3] as f64) * t) as u8,
        )
    };
    let mut poly: Vec<([f64; 3], Color32)> = vec![];
    for i in 0..3 {
        let j = (i + 1) % 3;
        let (zi, zj) = (z[i], z[j]);
        if zi >= NEAR {
            poly.push((v[i], colors[i]));
        }
        if (zi >= NEAR) != (zj >= NEAR) {
            let t = (NEAR - zi) / (zj - zi);
            poly.push((add(v[i], scale(sub(v[j], v[i]), t)), lerp(colors[i], colors[j], t)));
        }
    }
    for k in 1..poly.len().saturating_sub(1) {
        let (a, b, c) = (poly[0], poly[k], poly[k + 1]);
        if let (Some(pa), Some(pb), Some(pc)) = (cam.p(a.0), cam.p(b.0), cam.p(c.0)) {
            push_tri(out, [pa, pb, pc], [a.1, b.1, c.1], comp, blend);
        }
    }
}

/// Projects an analytic sphere; spheres wholly outside the view (or reaching the near plane, which the extraction draws
/// as triangles) are dropped.
fn project_sphere(cam: &Cam, s: &WorldSphere, out: &mut Vec<Sphere>) {
    let (center, radius, q) = (s.center, s.radius, s.q);
    let to_cam = |v: [f64; 3]| [dot(v, cam.r), dot(v, cam.u), dot(v, cam.f)];
    let c = to_cam(sub(center, cam.eye));
    if c[2] - radius < NEAR {
        return;
    }
    let ((x0, x1), (y0, y1)) = if cam.ortho {
        (
            ((c[0] - radius) * cam.ortho_scale, (c[0] + radius) * cam.ortho_scale),
            ((c[1] - radius) * cam.ortho_scale, (c[1] + radius) * cam.ortho_scale),
        )
    } else {
        // exact extent of the projected sphere along one screen axis (tangent planes)
        let den = c[2] * c[2] - radius * radius;
        let extent = |v: f64| {
            let s = radius * (v * v + den).max(0.0).sqrt();
            ((v * c[2] - s) / den * cam.focal, (v * c[2] + s) / den * cam.focal)
        };
        (extent(c[0]), extent(c[1]))
    };
    let bounds = Rect::from_min_max(
        Pos2::new(cam.c.x + x0 as f32, cam.c.y - y1 as f32),
        Pos2::new(cam.c.x + x1 as f32, cam.c.y - y0 as f32),
    );
    if !bounds.intersects(cam.view) {
        return;
    }
    let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        .map(|e| to_cam(omp_core::assemble::qrot(q, e)).map(|v| v as f32));
    let colors = s.colors.map(|k| [k.r() as f32, k.g() as f32, k.b() as f32]);
    out.push(Sphere { c: c.map(|v| v as f32), r: radius as f32, bounds, axes, colors, comp: s.comp });
}

/// Projects a segment, clipped against the near plane.
fn project_seg(cam: &Cam, s: &WorldSeg, out: &mut Vec<Seg>) {
    let (a, b, half, rgba, id) = (s.a, s.b, s.half, s.rgba, s.id);
    let (za, zb) = (cam.depth(a), cam.depth(b));
    if za < NEAR && zb < NEAR {
        return;
    }
    // the part in front of the near plane
    let cut = |p: [f64; 3], q: [f64; 3], zp: f64, zq: f64| add(p, scale(sub(q, p), (NEAR - zp) / (zq - zp)));
    let (a, b) = if za < NEAR {
        (cut(a, b, za, zb), b)
    } else if zb < NEAR {
        (a, cut(b, a, zb, za))
    } else {
        (a, b)
    };
    let (Some(pa), Some(pb)) = (cam.p(a), cam.p(b)) else { return };
    // translucent strokes keep the density of the former overlapping-disc rasterizer
    let alpha = if rgba[3] < 255 && pa.0.distance(pb.0) > 1e-3 {
        let x = rgba[3] as f32 / 255.0;
        ((1.0 - (1.0 - x) * (1.0 - x)) * 255.0).round() as u8
    } else {
        rgba[3]
    };
    out.push(Seg {
        a: pa.0,
        b: pb.0,
        za: pa.1 as f32,
        zb: pb.1 as f32,
        r: half,
        rgba: [rgba[0], rgba[1], rgba[2], alpha],
        id,
    });
}
