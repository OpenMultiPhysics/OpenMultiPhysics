//! Colour maps and simple software rasterisation of 2D fields (used by the GUI and for
//! PNG export).

use crate::geom::V3;
use crate::solver::{FieldPoint, Solution, spl};
use num_complex::Complex64 as C64;
use rayon::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Colormap {
    /// Diverging blue–white–red, for signed quantities.
    Diverging,
    /// Perceptually uniform sequential map, for magnitudes.
    Viridis,
    /// Rainbow-like map (as in the figures of Pluymers 2006).
    Turbo,
    /// Cyclic map for phase.
    Phase,
}

impl Colormap {
    pub const ALL: [Colormap; 4] = [Colormap::Diverging, Colormap::Viridis, Colormap::Turbo, Colormap::Phase];
    pub fn name(&self) -> &'static str {
        match self {
            Colormap::Diverging => "Diverging",
            Colormap::Viridis => "Viridis",
            Colormap::Turbo => "Turbo",
            Colormap::Phase => "Phase (cyclic)",
        }
    }

    /// Colour for `t ∈ [0, 1]`.
    // colormap control points (one of them happens to equal 1/π)
    #[allow(clippy::approx_constant)]
    pub fn eval(&self, t: f64) -> [u8; 3] {
        let t = if t.is_finite() { t.clamp(0.0, 1.0) } else { 0.0 };
        let stops: &[[f64; 3]] = match self {
            // blue-white-red diverging ramp: ColorBrewer RdBu (Cynthia Brewer and Mark Harrower, Pennsylvania State University,
            // Apache License 2.0, https://colorbrewer2.org)
            Colormap::Diverging => &[
                [0.019, 0.188, 0.380],
                [0.129, 0.400, 0.674],
                [0.403, 0.662, 0.811],
                [0.819, 0.898, 0.941],
                [0.968, 0.968, 0.968],
                [0.992, 0.858, 0.780],
                [0.956, 0.647, 0.509],
                [0.839, 0.376, 0.301],
                [0.403, 0.0, 0.121],
            ],
            // eleven samples of viridis (Stefan van der Walt and Nathaniel Smith, matplotlib 2015, CC0 1.0)
            Colormap::Viridis => &[
                [0.267, 0.005, 0.329],
                [0.283, 0.141, 0.458],
                [0.254, 0.265, 0.530],
                [0.207, 0.372, 0.553],
                [0.164, 0.471, 0.558],
                [0.128, 0.567, 0.551],
                [0.135, 0.659, 0.518],
                [0.267, 0.749, 0.441],
                [0.478, 0.821, 0.318],
                [0.741, 0.873, 0.150],
                [0.993, 0.906, 0.144],
            ],
            // ten samples of Turbo (Anton Mikhailov, Google AI Blog 2019, Apache License 2.0, Copyright 2019 Google LLC)
            Colormap::Turbo => &[
                [0.190, 0.072, 0.232],
                [0.276, 0.384, 0.843],
                [0.157, 0.672, 0.973],
                [0.098, 0.886, 0.718],
                [0.420, 0.990, 0.332],
                [0.776, 0.937, 0.208],
                [0.988, 0.733, 0.227],
                [0.957, 0.420, 0.110],
                [0.796, 0.165, 0.016],
                [0.480, 0.016, 0.010],
            ],
            Colormap::Phase => &[
                [0.85, 0.20, 0.35],
                [0.90, 0.60, 0.15],
                [0.55, 0.80, 0.20],
                [0.15, 0.70, 0.60],
                [0.25, 0.45, 0.90],
                [0.65, 0.30, 0.85],
                [0.85, 0.20, 0.35],
            ],
        };
        let x = t * (stops.len() - 1) as f64;
        let i = (x.floor() as usize).min(stops.len() - 2);
        let f = x - i as f64;
        let a = stops[i];
        let b = stops[i + 1];
        [
            ((a[0] + (b[0] - a[0]) * f) * 255.0) as u8,
            ((a[1] + (b[1] - a[1]) * f) * 255.0) as u8,
            ((a[2] + (b[2] - a[2]) * f) * 255.0) as u8,
        ]
    }
}

/// Which pressure component to display.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Component {
    Total,
    Scattered,
    Incident,
}

/// Scalar quantity derived from the complex pressure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quantity {
    /// Instantaneous pressure `Re(p e^{jωt})`.
    Real,
    Imag,
    Magnitude,
    Spl,
    Phase,
    /// Magnitude of the active intensity.
    Intensity,
}

impl Quantity {
    pub const ALL: [Quantity; 6] =
        [Quantity::Real, Quantity::Imag, Quantity::Magnitude, Quantity::Spl, Quantity::Phase, Quantity::Intensity];
    pub fn name(&self) -> &'static str {
        match self {
            Quantity::Real => "Re p (instantaneous)",
            Quantity::Imag => "Im p",
            Quantity::Magnitude => "|p| [Pa]",
            Quantity::Spl => "SPL [dB]",
            Quantity::Phase => "Phase [rad]",
            Quantity::Intensity => "|I| [W/m²]",
        }
    }
    pub fn signed(&self) -> bool {
        matches!(self, Quantity::Real | Quantity::Imag)
    }
    pub fn default_cmap(&self) -> Colormap {
        match self {
            Quantity::Real | Quantity::Imag => Colormap::Diverging,
            Quantity::Phase => Colormap::Phase,
            Quantity::Spl => Colormap::Turbo,
            _ => Colormap::Viridis,
        }
    }
}

/// Extract the complex pressure of the selected component.
pub fn component(fp: &FieldPoint, c: Component) -> (C64, [C64; 3]) {
    match c {
        Component::Total => (fp.p, fp.grad),
        Component::Incident => (fp.p_inc, fp.grad_inc),
        Component::Scattered => {
            (fp.p - fp.p_inc, [fp.grad[0] - fp.grad_inc[0], fp.grad[1] - fp.grad_inc[1], fp.grad[2] - fp.grad_inc[2]])
        }
    }
}

/// Scalar value for display; `phase` is `ωt` for animation.
pub fn scalar(fp: &FieldPoint, c: Component, q: Quantity, phase: f64, rho: f64, omega: f64) -> f64 {
    let (p, g) = component(fp, c);
    match q {
        Quantity::Real => (p * C64::from_polar(1.0, phase)).re,
        Quantity::Imag => p.im,
        Quantity::Magnitude => p.norm(),
        Quantity::Spl => spl(p),
        Quantity::Phase => p.arg(),
        Quantity::Intensity => {
            let fp2 = FieldPoint { p, grad: g, ..*fp };
            fp2.intensity(rho, omega).norm()
        }
    }
}

/// A regular grid of evaluated field points in a plane.
pub struct FieldGrid {
    pub nx: usize,
    pub ny: usize,
    /// Plane origin and in-plane axes: point(i, j) = origin + u·(i+½)/nx + v·(j+½)/ny.
    pub origin: V3,
    pub u: V3,
    pub v: V3,
    pub values: Vec<Option<FieldPoint>>,
}

impl FieldGrid {
    pub fn point(&self, i: usize, j: usize) -> V3 {
        self.origin + self.u * ((i as f64 + 0.5) / self.nx as f64) + self.v * ((j as f64 + 0.5) / self.ny as f64)
    }

    pub fn compute(sol: &Solution, origin: V3, u: V3, v: V3, nx: usize, ny: usize) -> FieldGrid {
        let mut g = FieldGrid { nx, ny, origin, u, v, values: vec![] };
        let pts: Vec<V3> = (0..ny).flat_map(|j| (0..nx).map(move |i| (i, j))).map(|(i, j)| g.point(i, j)).collect();
        g.values = sol.eval_many(&pts);
        g
    }

    /// Scalar values (NaN outside the fluid).
    pub fn scalars(&self, c: Component, q: Quantity, phase: f64, rho: f64, omega: f64) -> Vec<f64> {
        self.values
            .par_iter()
            .map(|v| v.as_ref().map(|fp| scalar(fp, c, q, phase, rho, omega)).unwrap_or(f64::NAN))
            .collect()
    }
}

/// Colour range for a set of scalars.
pub fn auto_range(vals: &[f64], q: Quantity) -> (f64, f64) {
    let mut lo = f64::MAX;
    let mut hi = f64::MIN;
    for v in vals.iter().filter(|v| v.is_finite()) {
        lo = lo.min(*v);
        hi = hi.max(*v);
    }
    if lo > hi {
        return (0.0, 1.0);
    }
    match q {
        Quantity::Real | Quantity::Imag => {
            let m = lo.abs().max(hi.abs()).max(1e-30);
            (-m, m)
        }
        Quantity::Phase => (-std::f64::consts::PI, std::f64::consts::PI),
        Quantity::Spl => (hi - 50.0_f64.min(hi - lo).max(1.0), hi),
        _ => (0.0, hi.max(1e-30)),
    }
}

/// RGBA image of scalar values (row 0 at the top, i.e. j = ny−1).
pub fn colorize(vals: &[f64], nx: usize, ny: usize, range: (f64, f64), cmap: Colormap, nan_rgba: [u8; 4]) -> Vec<u8> {
    let mut img = vec![0u8; nx * ny * 4];
    for j in 0..ny {
        for i in 0..nx {
            let v = vals[j * nx + i];
            let o = ((ny - 1 - j) * nx + i) * 4;
            if v.is_finite() {
                let t = (v - range.0) / (range.1 - range.0).max(1e-300);
                let c = cmap.eval(t);
                img[o..o + 4].copy_from_slice(&[c[0], c[1], c[2], 255]);
            } else {
                img[o..o + 4].copy_from_slice(&nan_rgba);
            }
        }
    }
    img
}

/// Draw a line into an RGBA buffer (simple DDA with thickness).
pub fn draw_line(img: &mut [u8], w: usize, h: usize, a: (f64, f64), b: (f64, f64), rgba: [u8; 4], thick: f64) {
    let len = ((b.0 - a.0).powi(2) + (b.1 - a.1).powi(2)).sqrt();
    let steps = (len * 2.0).ceil().max(1.0) as usize;
    let r = (thick / 2.0).ceil() as i64;
    for s in 0..=steps {
        let t = s as f64 / steps as f64;
        let x = a.0 + (b.0 - a.0) * t;
        let y = a.1 + (b.1 - a.1) * t;
        for dx in -r..=r {
            for dy in -r..=r {
                if ((dx * dx + dy * dy) as f64).sqrt() > thick / 2.0 + 0.3 {
                    continue;
                }
                let (px, py) = (x.round() as i64 + dx, y.round() as i64 + dy);
                if px >= 0 && py >= 0 && (px as usize) < w && (py as usize) < h {
                    let o = (py as usize * w + px as usize) * 4;
                    img[o..o + 4].copy_from_slice(&rgba);
                }
            }
        }
    }
}

/// Render a 2D solution to an RGBA image with subdomain outlines.
pub fn render_2d(
    sol: &Solution,
    view: [f64; 4],
    width: usize,
    q: Quantity,
    c: Component,
    outlines: bool,
) -> (Vec<u8>, usize, usize) {
    let (x0, y0, x1, y1) = (view[0], view[1], view[2], view[3]);
    let height = ((y1 - y0) / (x1 - x0) * width as f64).round() as usize;
    let grid = FieldGrid::compute(sol, V3::xy(x0, y0), V3::xy(x1 - x0, 0.0), V3::xy(0.0, y1 - y0), width, height);
    let vals = grid.scalars(c, q, 0.0, sol.rho, sol.omega);
    let range = auto_range(&vals, q);
    let mut img = colorize(&vals, width, height, range, q.default_cmap(), [90, 90, 90, 255]);
    if outlines {
        let map = |p: V3| ((p.x - x0) / (x1 - x0) * width as f64, (y1 - p.y) / (y1 - y0) * height as f64);
        for sd in &sol.prep.model.subdomains {
            for f in &sd.faces {
                for strip in f.geom.outline() {
                    for w in strip.windows(2) {
                        let col =
                            if f.bc == crate::model::Bc::Interface { [255, 255, 255, 110] } else { [0, 0, 0, 255] };
                        draw_line(&mut img, width, height, map(w[0]), map(w[1]), col, 1.0);
                    }
                }
            }
        }
        for ext in sol.prep.model.all_exteriors() {
            for f in &ext.faces {
                for strip in f.geom.outline() {
                    for w in strip.windows(2) {
                        draw_line(&mut img, width, height, map(w[0]), map(w[1]), [0, 0, 0, 255], 1.5);
                    }
                }
            }
        }
    }
    (img, width, height)
}
