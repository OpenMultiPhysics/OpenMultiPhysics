//! Built-in 2D geometries with named patches (structured quadrilateral blocks), inlet profiles,
//! inlet turbulence, and the reference data of the verification cases.
//!
//! Patch names: `inlet`, `outlet`, `wall`, `lid` (moving wall of the cavity), `floor` (wall downstream
//! of a backward-facing step), `symmetry`. Periodic channels have no inlet / outlet patch.

use super::mesh::{Mesh, V3, graded, graded_two_sided, growth_for_first_cell, structured_2d};

/// Ghia, Ghia & Shin 1982, J. Comput. Phys. 48:387–411, Table I: u/U along the vertical centreline
/// x = 0.5 of the lid-driven cavity at Re = 100 (y, u).
pub const GHIA_RE100_U: [(f64, f64); 17] = [
    (1.0, 1.0),
    (0.9766, 0.84123),
    (0.9688, 0.78871),
    (0.9609, 0.73722),
    (0.9531, 0.68717),
    (0.8516, 0.23151),
    (0.7344, 0.00332),
    (0.6172, -0.13641),
    (0.5, -0.20581),
    (0.4531, -0.21090),
    (0.2813, -0.15662),
    (0.1719, -0.10150),
    (0.1016, -0.06434),
    (0.0703, -0.04775),
    (0.0625, -0.04192),
    (0.0547, -0.03717),
    (0.0, 0.0),
];

/// Ghia et al. 1982, Table II: v/U along the horizontal centreline y = 0.5 at Re = 100 (x, v).
pub const GHIA_RE100_V: [(f64, f64); 17] = [
    (1.0, 0.0),
    (0.9688, -0.05906),
    (0.9609, -0.07391),
    (0.9531, -0.08864),
    (0.9453, -0.10313),
    (0.9063, -0.16914),
    (0.8594, -0.22445),
    (0.8047, -0.24533),
    (0.5, 0.05454),
    (0.2344, 0.17527),
    (0.2266, 0.17507),
    (0.1563, 0.16077),
    (0.0938, 0.12317),
    (0.0781, 0.10890),
    (0.0703, 0.10091),
    (0.0625, 0.09233),
    (0.0, 0.0),
];

/// Driver & Seegmiller 1985, AIAA J. 23(2):163–171: reattachment length x_r/h = 6.26 ± 0.10 behind a
/// backward-facing step at Re_h = 37 400, expansion ratio 1.125 (zero top-wall deflection).
pub const DRIVER_SEEGMILLER_XR: f64 = 6.26;

/// Fully developed laminar Nusselt number Nu = h D_h / k = 7.541 between parallel plates at equal
/// constant wall temperature (Shah & London 1978, *Laminar Flow Forced Convection in Ducts*, Table 104).
pub const NU_PLATES_T: f64 = 7.5407;
/// Same with equal constant heat flux on both walls (Shah & London 1978): Nu = 140/17 = 8.235.
pub const NU_PLATES_Q: f64 = 140.0 / 17.0;

/// ERCOFTAC T3A flat plate (Roach & Brierley 1992; Savill 1993, ERCOFTAC SIG T3 test cases): free-stream
/// velocity [m/s], kinematic viscosity [m²/s], turbulence intensity at the leading edge, and the measured
/// start of transition Re_x = U x / ν (≈ 1.4 × 10⁵, x ≈ 0.4 m).
pub const T3A_U: f64 = 5.4;
pub const T3A_NU: f64 = 1.5e-5;
pub const T3A_TU_LE: f64 = 0.033;
pub const T3A_ONSET_REX: f64 = 1.4e5;

/// Laminar skin friction of the Blasius boundary layer, C_f = 0.664 / √Re_x.
pub fn cf_blasius(re_x: f64) -> f64 {
    0.664 / re_x.max(1e-300).sqrt()
}

/// Turbulent skin friction of the smooth flat plate, C_f = (2 log₁₀ Re_x − 0.65)^−2.3 (Schlichting 1979,
/// *Boundary-Layer Theory*, 7th ed., ch. XXI; valid for Re_x < 10⁹).
pub fn cf_schlichting(re_x: f64) -> f64 {
    (2.0 * re_x.max(10.0).log10() - 0.65).powf(-2.3)
}

/// Turbulent skin friction C_f = 0.455 / ln²(0.06 Re_x) (White 2006, *Viscous Fluid Flow*, 3rd ed., §6-8).
pub fn cf_white(re_x: f64) -> f64 {
    0.455 / (0.06 * re_x.max(100.0)).ln().powi(2)
}

/// Zero-pressure-gradient flat plate: plate (`wall`) on y = 0 from the leading edge x = 0 to x = `l`,
/// slip plane (`symmetry`) on y = 0 upstream of the plate (inlet at x = −`l_up`) and on the top boundary
/// y = `h`, `inlet` and `outlet`. `y1`: height of the first cell on the plate [m]; cells cluster at the
/// leading edge (`dx_le`: first streamwise cell [m]).
pub fn flat_plate(
    l_up: f64,
    l: f64,
    h: f64,
    nx_up: usize,
    nx: usize,
    ny: usize,
    y1: f64,
    dx_le: f64,
    depth: f64,
) -> Result<Mesh, String> {
    if l_up <= 0.0 || l <= 0.0 || h <= 0.0 || y1 <= 0.0 || dx_le <= 0.0 {
        return Err("flat plate: lengths and first cell sizes must be positive".into());
    }
    let nx = nx.max(4);
    let nx_up = nx_up.max(2);
    let ny = ny.max(4);
    let qx = growth_for_first_cell(nx, l, dx_le);
    let xd = graded(nx, l, qx.powi(nx as i32 - 1));
    let qu = growth_for_first_cell(nx_up, l_up, dx_le);
    let xu: Vec<f64> = graded(nx_up, l_up, 1.0 / qu.powi(nx_up as i32 - 1)).iter().map(|x| x - l_up).collect();
    let xs = concat(&xu, &xd);
    let qy = growth_for_first_cell(ny, h, y1);
    let ys = graded(ny, h, qy.powi(ny as i32 - 1));
    let e = 1e-9 * (l + l_up);
    structured_2d(&xs, &ys, depth, &|_, _| true).build(
        &move |c: V3, _n: V3| {
            if c[0] < -l_up + e {
                "inlet".into()
            } else if c[0] > l - e {
                "outlet".into()
            } else if c[1] < e && c[0] > 0.0 {
                "wall".into()
            } else {
                "symmetry".into()
            }
        },
        &[],
    )
}

/// Inlet turbulence from the intensity I and length scale ℓ: k = 1.5 (I U)², ω = √k / (C_μ^¼ ℓ).
pub fn inlet_k_omega(u: f64, intensity: f64, ell: f64) -> (f64, f64) {
    let k = 1.5 * (intensity * u.abs()).powi(2);
    let k = k.max(1e-12);
    (k, k.sqrt() / (0.09f64.powf(0.25) * ell.max(1e-9)))
}

/// Inlet velocity profiles across an inlet of width `w` at distance `s` from one end (0 ≤ s ≤ w).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Profile {
    Uniform,
    /// u = 6 U s/w (1 − s/w): mean U
    Parabolic,
    /// u = U min(d/δ, 1)^(1/7), d the distance to the nearer end
    PowerLaw {
        delta: f64,
    },
}

impl Profile {
    pub fn value(&self, u_mean: f64, s: f64, w: f64) -> f64 {
        let s = s.clamp(0.0, w);
        match *self {
            Profile::Uniform => u_mean,
            Profile::Parabolic => 6.0 * u_mean * (s / w) * (1.0 - s / w),
            Profile::PowerLaw { delta } => {
                let d = s.min(w - s);
                u_mean * (d / delta.max(1e-12)).min(1.0).powf(1.0 / 7.0)
            }
        }
    }
}

fn concat(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut v = a.to_vec();
    let o = a.last().copied().unwrap_or(0.0) - b[0];
    for x in b.iter().skip(1) {
        v.push(x + o);
    }
    v
}

/// Straight channel [0, l] × [0, h]: `inlet` at x = 0, `outlet` at x = l (or a periodic pair),
/// `wall` at y = h and at y = 0 (`symmetry` at y = 0 for a half channel). `ratio`: centre / wall
/// cell size across the channel.
pub fn channel(
    l: f64,
    h: f64,
    nx: usize,
    ny: usize,
    ratio: f64,
    periodic: bool,
    half: bool,
    depth: f64,
) -> Result<Mesh, String> {
    if l <= 0.0 || h <= 0.0 {
        return Err("channel length and height must be positive".into());
    }
    let xs = graded(nx.max(if periodic { 2 } else { 1 }), l, 1.0);
    let ys = if half {
        graded(ny.max(1), h, 1.0 / ratio.max(1e-6))
    } else {
        graded_two_sided(ny.max(2), h, ratio.max(1e-6))
    };
    let e = 1e-9 * l.max(h);
    let cl = move |c: V3, _n: V3| -> String {
        if c[0] < e {
            if periodic { "periodic_in".into() } else { "inlet".into() }
        } else if c[0] > l - e {
            if periodic { "periodic_out".into() } else { "outlet".into() }
        } else if half && c[1] < e {
            "symmetry".into()
        } else {
            "wall".into()
        }
    };
    let per: Vec<(String, String, V3)> =
        if periodic { vec![("periodic_in".into(), "periodic_out".into(), [l, 0.0, 0.0])] } else { Vec::new() };
    structured_2d(&xs, &ys, depth, &|_, _| true).build(&cl, &per)
}

/// Lid-driven cavity [0, l] × [0, h]: `lid` at y = h, `wall` elsewhere; `ratio` = centre / wall cell size.
pub fn cavity(l: f64, h: f64, nx: usize, ny: usize, ratio: f64, depth: f64) -> Result<Mesh, String> {
    let xs = graded_two_sided(nx.max(2), l, ratio.max(1e-6));
    let ys = graded_two_sided(ny.max(2), h, ratio.max(1e-6));
    let e = 1e-9 * l.max(h);
    structured_2d(&xs, &ys, depth, &|_, _| true)
        .build(&move |c: V3, _n: V3| if c[1] > h - e { "lid".into() } else { "wall".into() }, &[])
}

/// Backward-facing step: step of height `hs` at x = 0 on the bottom wall, channel height `ht`
/// downstream (`ht − hs` upstream), inlet at x = −`l_up`, outlet at x = `l_down`. `n_step` cells across
/// the step; cells cluster at the walls, the step edge and the step corner. Patches `inlet`, `outlet`,
/// `floor` (bottom wall downstream of the step), `wall` (step face, upstream bottom, top wall).
pub fn backward_step(hs: f64, ht: f64, l_up: f64, l_down: f64, n_step: usize, depth: f64) -> Result<Mesh, String> {
    if hs <= 0.0 || ht <= hs || l_up <= 0.0 || l_down <= 0.0 {
        return Err("step: need 0 < step height < channel height and positive lengths".into());
    }
    let n = n_step.max(4) as f64;
    let sc = |base: f64, len_ratio: f64| ((base * n / 30.0 * len_ratio).round() as usize).max(4);
    let xu: Vec<f64> = graded(sc(24.0, (l_up / (4.0 * hs)).sqrt()), l_up, 0.15).iter().map(|x| x - l_up).collect();
    let xd = graded(sc(110.0, (l_down / (30.0 * hs)).sqrt()), l_down, 25.0);
    let xs = concat(&xu, &xd);
    let y1 = graded_two_sided(sc(30.0, 1.0), hs, 6.0);
    let y2: Vec<f64> =
        graded_two_sided(sc(70.0, ((ht - hs) / (8.0 * hs)).sqrt()), ht - hs, 12.0).iter().map(|y| y + hs).collect();
    let ys = concat(&y1, &y2);
    let ix0 = xu.len() - 1;
    let jy0 = y1.len() - 1;
    let e = 1e-9 * (l_up + l_down);
    structured_2d(&xs, &ys, depth, &|i, j| !(i < ix0 && j < jy0)).build(
        &move |c: V3, _n: V3| {
            if c[0] < -l_up + e {
                "inlet".into()
            } else if c[0] > l_down - e {
                "outlet".into()
            } else if c[1] < e && c[0] > 0.0 {
                "floor".into()
            } else {
                "wall".into()
            }
        },
        &[],
    )
}

/// Reattachment point: the last x where the wall shear τ_x(x) along a wall turns from negative
/// (reversed flow) to positive downstream of `x_min`; NaN if the flow never reattaches.
pub fn reattachment(samples: &[(f64, f64)], x_min: f64) -> f64 {
    let mut s = samples.to_vec();
    s.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut xr = f64::NAN;
    for w in s.windows(2) {
        let (x0, t0) = w[0];
        let (x1, t1) = w[1];
        if t0 < 0.0 && t1 >= 0.0 && x1 > x_min {
            xr = x0 + (x1 - x0) * (-t0) / (t1 - t0);
        }
    }
    xr
}
