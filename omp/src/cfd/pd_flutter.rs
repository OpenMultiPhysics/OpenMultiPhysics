//! Positive-displacement rotating-machine IBM geometry & pocket `p-V` indicator diagram extraction
//! (`Roots` epicycloid–hypocycloid lobes and orbiting involute scrolls), plus aero-elastic flutter
//! damping extraction (`log-decrement` and Hilbert-envelope tracking) for `cfd_flex_wing` runs.
//!
//! References:
//! - F. L. Litvin & A. Fuentes, *Gear Geometry and Applied Theory*, 2nd ed., Cambridge University
//!   Press, 2004 (Ch. 16: cycloidal Roots profiles; involute wrap conjugation).
//! - R. H. Scanlan & J. J. Tomko, "Airfoil and bridge deck flutter derivatives," *J. Eng. Mech. Div.*
//!   97(6), 1717–1737, 1971.
//! - S. L. Marple, "Computing the discrete-time 'analytic' signal via FFT," *IEEE Trans. Signal
//!   Process.* 47(9), 2600–2603, 1999.
//!
//! All quantities use SI units (m, rad, rad/s, s, Pa, m^3, J, Hz).

use super::fsi::{self, Markers};
use super::geom::{self, Tri, V3};
use super::viz::FieldFrame;
use crate::psychoacoustics::{fft, ifft};
use num_complex::Complex64;
use std::collections::VecDeque;
use std::f64::consts::PI;

// ---- Part 1: Positive-Displacement Lobe (Roots) & Orbiting Scroll Geometry ----------------------

/// Epicycloid–hypocycloid Roots blower rotor geometry in local x–y coordinates [m].
///
/// A conjugated pair has `z_lobes >= 2` lobes per rotor on pitch radius `pitch_radius_m`
/// (center separation `2 * pitch_radius_m`), with rolling circle radius `r_r = R_p / (2 * z)`.
/// Optional radial flank clearance `clearance_m` shrinks each rotor along its inward normal so
/// counter-rotating pairs maintain `min_distance >= clearance_m` cleanly under IBM discretization.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RootsLobeConfig {
    /// Number of lobes per rotor (`>= 2`, typically 2 or 3).
    pub z_lobes: usize,
    /// Pitch circle radius $R_p$ [m] (half of shaft center-to-center distance).
    pub pitch_radius_m: f64,
    /// Axial extrusion depth $L$ [m] for 3D meshes and pocket volume integration.
    pub depth_m: f64,
    /// Total inter-rotor running clearance [m] (each lobe offset inward by `0.5 * clearance_m`).
    pub clearance_m: f64,
}

impl RootsLobeConfig {
    /// Creates a symmetric Roots rotor pair from center-to-center shaft distance $A = 2 R_p$.
    pub fn from_center_distance(z_lobes: usize, center_dist_m: f64, depth_m: f64, clearance_m: f64) -> Self {
        Self {
            z_lobes: z_lobes.max(2),
            pitch_radius_m: 0.5 * center_dist_m,
            depth_m,
            clearance_m: clearance_m.max(0.0),
        }
    }

    #[inline]
    pub fn rolling_radius_m(&self) -> f64 {
        let z = self.z_lobes.max(2) as f64;
        self.pitch_radius_m / (2.0 * z)
    }

    /// Addendum (tip) outer radius $R_a = R_p (1 + 1/Z) - \tfrac{1}{2} c_{\text{gap}}$ [m].
    #[inline]
    pub fn tip_radius_m(&self) -> f64 {
        let z = self.z_lobes.max(2) as f64;
        self.pitch_radius_m * (1.0 + 1.0 / z) - 0.5 * self.clearance_m
    }

    /// Dedendum (root) inner radius $R_f = R_p (1 - 1/Z) - \tfrac{1}{2} c_{\text{gap}}$ [m].
    #[inline]
    pub fn root_radius_m(&self) -> f64 {
        let z = self.z_lobes.max(2) as f64;
        (self.pitch_radius_m * (1.0 - 1.0 / z) - 0.5 * self.clearance_m).max(1e-6)
    }
}

/// Instantaneous 2D rigid-body pose and velocity for a rotating/orbiting IBM member.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RigidPose2d {
    /// Center position `(x, y, z)` [m].
    pub center_m: V3,
    /// Rotation angle about `+z` [rad].
    pub angle_rad: f64,
    /// Linear velocity `(vx, vy, vz)` [m/s].
    pub vel_m_s: V3,
    /// Angular velocity `(0, 0, omega_z)` [rad/s].
    pub omega_rad_s: V3,
}

/// Generates closed counter-clockwise 2D polygon vertices `[x, y]` [m] of one cycloidal Roots lobe rotor.
///
/// The first lobe tip is centered along `+x` (`theta = 0`); consecutive points follow smooth
/// epicycloid/hypocycloid arcs with `samples_per_arc >= 6` samples per half-flank.
pub fn roots_lobe_polygon(cfg: &RootsLobeConfig, samples_per_arc: usize) -> Result<Vec<[f64; 2]>, String> {
    if cfg.z_lobes < 2 {
        return Err(format!("RootsLobeConfig: z_lobes must be >= 2, got {}", cfg.z_lobes));
    }
    if !(cfg.pitch_radius_m.is_finite() && cfg.pitch_radius_m > 0.0) {
        return Err("RootsLobeConfig: pitch_radius_m must be finite and > 0".into());
    }
    if !(cfg.clearance_m.is_finite() && cfg.clearance_m >= 0.0) {
        return Err("RootsLobeConfig: clearance_m must be finite and >= 0".into());
    }
    let z = cfg.z_lobes as f64;
    let rp = cfg.pitch_radius_m;
    let rr = rp / (2.0 * z);
    if 0.5 * cfg.clearance_m >= rr {
        return Err("RootsLobeConfig: clearance exceeds tooth addendum height".into());
    }
    let n_arc = samples_per_arc.max(6);
    let psi_max = PI / z;

    // Build half-period from tip (psi = 0, centered on +x epicycloid tip? Check orientation!)
    // On epicycloid: x_e(0) = Rp, y_e(0) = 0; at psi = psi_max = pi/z:
    // (2z + 1)*psi_max = 2*pi + pi/z => cos((2z+1)psi_max) = cos(pi/z), sin(...) = sin(pi/z)?
    // Wait: using signed angle phi measured from root -> pitch -> tip:
    // Epicycloid rolls outside base circle of radius Rp from phi = 0 (cusp on pitch circle) to tip:
    // x_e(t) = (Rp + rr)*cos(t) - rr*cos(((Rp + rr)/rr)*t), y_e(t) = (Rp + rr)*sin(t) - rr*sin(((Rp + rr)/rr)*t).
    // At t = pi/(2z) = pi*rr/Rp: ((Rp+rr)/rr)*t = (2z+1)*pi/(2z) = pi + pi/(2z) -> radial outward tip (Rp + 2*rr)!
    // Hypocycloid rolls inside pitch circle from phi = 0 (same pitch point!) toward valley:
    // x_h(t) = (Rp - rr)*cos(t) + rr*cos(((Rp - rr)/rr)*t), y_h(t) = (Rp - rr)*sin(t) - rr*sin(((Rp - rr)/rr)*t).
    // Note tangent flip direction at t=0: at t > 0 along hypocycloid, angle increases while radius drops to Rp - 2*rr at t = pi/(2z).
    // Shifting coordinates so lobe k = 0 tip lies on +x requires placing t = pi/(2z) at angle 0, or placing one lobe from -pi/z to +pi/z!
    // Even simpler: trace full sector theta in [0, 2*pi/z) starting at pitch point theta=0:
    // Segment 1 (0 .. pi/(2z) epicycloid -> tip, then pi/(2z) .. 0 reflected about angle pi/(2z)): full addendum lobe!
    // Segment 2 (hypocycloid valley over pi/(2z) width): full dedendum valley!
    // Total angular span per tooth = 2 * (pi/(2z)) + 2 * (pi/(2z)) = 2*pi/z!
    let k_ratio_e = (rp + rr) / rr; // = 2z + 1
    let k_ratio_h = (rp - rr) / rr; // = 2z - 1
    let half_ang = 0.5 * PI / z; // pi/(2z): angular width of one half-addendum or half-dedendum

    let epi = |t: f64| -> [f64; 2] {
        [
            (rp + rr) * t.cos() - rr * (k_ratio_e * t).cos(),
            (rp + rr) * t.sin() - rr * (k_ratio_e * t).sin(),
        ]
    };
    let hypo = |t: f64| -> [f64; 2] {
        [
            (rp - rr) * t.cos() + rr * (k_ratio_h * t).cos(),
            (rp - rr) * t.sin() - rr * (k_ratio_h * t).sin(),
        ]
    };
    let rot2 = |p: [f64; 2], a: f64| -> [f64; 2] {
        let (s, c) = a.sin_cos();
        [p[0] * c - p[1] * s, p[0] * s + p[1] * c]
    };

    // Build one symmetric period centered so the lobe tip lies on +x (angle 0):
    // - Tip sits at epi(half_ang), whose polar angle is +half_ang => rotate everything by -half_ang!
    // One full pitch period spans rotated angles [-pi/z, +pi/z]:
    //   1) Descending left valley flank (hypocycloid reflected from angle -pi/z to -half_ang)
    //   2) Rising epicycloid from -half_ang to tip at 0
    //   3) Falling epicycloid reflected from tip 0 to +half_ang
    //   4) Descending right valley flank (hypocycloid from +half_ang to +pi/z)
    //Wait: check exact continuity at angle -half_ang: epi(0) = [Rp, 0] rotated by -half_ang -> angle -half_ang, radius Rp!
    // And hypo(0) = [Rp, 0] -> rotated by +half_ang or -half_ang meets cleanly at pitch circle radius Rp!
    let mut base: Vec<[f64; 2]> = Vec::with_capacity(4 * n_arc * cfg.z_lobes);
    for m in 0..cfg.z_lobes {
        let sector_a = 2.0 * PI * (m as f64) / z;
        // 1) Left half-valley: rotated about -half_ang mirror (from t = half_ang down to t = 0)
        for j in 0..n_arc {
            let t = half_ang * (1.0 - (j as f64) / (n_arc as f64));
            let p_h = hypo(t);
            // hypo goes toward +theta as t increases, so mirror across +x gives -theta as t increases, then rotate by -half_ang:
            let p_mir = [p_h[0], -p_h[1]];
            let p_loc = rot2(p_mir, -half_ang);
            base.push(rot2(p_loc, sector_a));
        }
        // 2) Rising epicycloid: angle from -half_ang (t=0) to 0 (t=half_ang)
        for j in 0..n_arc {
            let t = half_ang * (j as f64) / (n_arc as f64);
            let p_loc = rot2(epi(t), -half_ang);
            base.push(rot2(p_loc, sector_a));
        }
        // 3) Falling epicycloid: angle from 0 (t=half_ang) to +half_ang (t=0), mirrored about t=half_ang (angle 0)
        for j in 0..n_arc {
            let t = half_ang * (1.0 - (j as f64) / (n_arc as f64));
            let p_tip = rot2(epi(t), -half_ang);
            let p_loc = [p_tip[0], -p_tip[1]];
            base.push(rot2(p_loc, sector_a));
        }
        // 4) Right half-valley: rotated to start at +half_ang (t=0) and end at +pi/z (t=half_ang)
        for j in 0..n_arc {
            let t = half_ang * (j as f64) / (n_arc as f64);
            let p_loc = rot2(hypo(t), half_ang);
            base.push(rot2(p_loc, sector_a));
        }
    }

    if cfg.clearance_m > 0.0 {
        let half_gap = 0.5 * cfg.clearance_m;
        let n = base.len();
        let mut offset_pts = Vec::with_capacity(n);
        for i in 0..n {
            let prev = base[(i + n - 1) % n];
            let next = base[(i + 1) % n];
            let tx = next[0] - prev[0];
            let ty = next[1] - prev[1];
            let len = tx.hypot(ty).max(1e-18);
            // Outward right-hand normal for CCW polygon is (ty, -tx) / len; move inward by half_gap:
            let nx_out = ty / len;
            let ny_out = -tx / len;
            offset_pts.push([base[i][0] - half_gap * nx_out, base[i][1] - half_gap * ny_out]);
        }
        base = offset_pts;
    }
    let _ = psi_max;
    Ok(base)
}

/// Closed 3D extruded triangle mesh of one Roots lobe rotor (`z in [-depth/2, depth/2]`).
pub fn roots_lobe_mesh(cfg: &RootsLobeConfig, samples_per_arc: usize) -> Result<Vec<Tri>, String> {
    if !(cfg.depth_m.is_finite() && cfg.depth_m > 0.0) {
        return Err("RootsLobeConfig: depth_m must be finite and > 0".into());
    }
    let poly = roots_lobe_polygon(cfg, samples_per_arc)?;
    Ok(geom::extrude(&poly, cfg.depth_m))
}

/// 2D immersed-boundary markers on a Roots rotor outline (`fsi::rigid_poly`).
pub fn roots_lobe_markers_2d(
    cfg: &RootsLobeConfig,
    samples_per_arc: usize,
    marker_spacing_m: f64,
) -> Result<Markers, String> {
    let poly = roots_lobe_polygon(cfg, samples_per_arc)?;
    Ok(fsi::rigid_poly(&poly, marker_spacing_m))
}

/// 3D immersed-boundary markers on an extruded Roots rotor surface (`fsi::rigid_mesh`).
pub fn roots_lobe_markers_3d(
    cfg: &RootsLobeConfig,
    samples_per_arc: usize,
    marker_spacing_m: f64,
) -> Result<Markers, String> {
    let mesh = roots_lobe_mesh(cfg, samples_per_arc)?;
    Ok(fsi::rigid_mesh(&mesh, marker_spacing_m))
}

/// Returns conjugate counter-rotating rigid kinematics `(rotor_a, rotor_b)` at time `t` [s].
///
/// Rotor A is centered at `(-R_p, 0, z0)` rotating by `theta0 + omega * t`; Rotor B is centered at
/// `(+R_p, 0, z0)` counter-rotating by `-(theta0 + omega * t) + pi / z_lobes` (when Rotor A's lobe
/// tip points `+x` toward Rotor B, Rotor B presents a root valley facing `-x`).
pub fn roots_paired_kinematics(
    cfg: &RootsLobeConfig,
    omega_rad_s: f64,
    t: f64,
    theta0_rad: f64,
    z0_m: f64,
) -> (RigidPose2d, RigidPose2d) {
    let z = cfg.z_lobes.max(2) as f64;
    let rp = cfg.pitch_radius_m;
    let theta_a = theta0_rad + omega_rad_s * t;
    // Notice lobe tips lie at m * 2*pi/z, valleys at (m + 0.5) * 2*pi/z = pi/z mod 2*pi/z.
    // Wait: at theta_a = 0, Rotor A's lobe 0 tip faces +x toward Rotor B!
    // Rotor B sits at +rp along +x, so its side facing Rotor A is its local -x (angle pi).
    // For Rotor B's valley to sit at angle pi - theta_b = (2k+1) * pi/z when theta_a = 0:
    // If z is even (e.g. z=2 -> valleys at +-pi/2; z=4 -> valleys at +-pi/4, +-3pi/4): pi is a TIP when theta_b = 0!
    // Wait: check general z! Angle on Rotor B pointing toward Rotor A in world coords is pi!
    // In Rotor B's local coords, world angle pi equals local angle (pi - theta_b).
    // Valleys of Rotor B lie at local angles (2k + 1) * pi / z!
    // As Rotor A rotates by +theta_a, contact point rotates along Rotor A by +theta_a -> local Rotor A angle -theta_a,
    // wait: world angle of Rotor A's meshing arm rotates? No, meshing happens along the line of centers (world angle 0 on A, pi on B)!
    // Point at world angle 0 on Rotor A has local angle `-theta_a`. Point at world angle pi on Rotor B has local angle `pi - theta_b`.
    // For Rotor B's valley `(pi / z)` to align when Rotor A has tip `(0)`, we need:
    // When `theta_a = 0`, local B angle `pi - theta_b == pi - (z - 1)*pi/z` -> or simply `pi - theta_b = pi + pi/z` => `theta_b = -pi/z`, Wait:
    // If `z = 2`: valley at `pi/2` or `3pi/2`. Local angle `pi - theta_b = pi/2` => `theta_b = +pi/2`! Notice `-(z-1)*pi/z` or `(1 - 1/z)*pi`? Let's check for ANY `z`!
    // If we choose `theta_b = pi - pi / z - (-theta_a)`? Check!
    // World angle `pi` on B corresponds to local B angle `phi_B = pi - theta_b`.
    // Let `phi_B = pi / z - (-theta_a)` = `pi / z + theta_a`? Wait: Rotor B counter-rotates with `-omega`, so `d(theta_b)/dt = -omega` => `theta_b = theta_b0 - theta_a`!
    // Substituting `theta_b = theta_b0 - theta_a`: local angle on B facing A is `phi_B = pi - theta_b0 + theta_a`.
    // Since Rotor A turns CCW (`+theta_a`), the local angle facing B sweeps clockwise (`phi_A = -theta_a`).
    // Gear mesh demands `phi_B` sweeps at equal & opposite sense relative to mesh normal, i.e., `d(phi_B)/dt = +omega` (`phi_B = phi_B0 + theta_a`, ALREADY satisfied when `d(theta_b)/dt = -omega`!!).
    // Verify at `theta_a = 0`: we want `phi_B0 = pi / z` (exact midpoint of Rotor B's first valley!) -> `pi - theta_b0 = pi / z` -> `theta_b0 = pi * (1.0 - 1.0 / z)`!
    let theta_b0 = PI * (1.0 - 1.0 / z);
    let theta_b = theta_b0 - theta_a;
    (
        RigidPose2d {
            center_m: [-rp, 0.0, z0_m],
            angle_rad: theta_a,
            vel_m_s: [0.0; 3],
            omega_rad_s: [0.0, 0.0, omega_rad_s],
        },
        RigidPose2d {
            center_m: [rp, 0.0, z0_m],
            angle_rad: theta_b,
            vel_m_s: [0.0; 3],
            omega_rad_s: [0.0, 0.0, -omega_rad_s],
        },
    )
}

/// Evaluates world coordinates of a rotor polygon transformed by `pose`.
pub fn transform_poly_2d(poly: &[[f64; 2]], pose: &RigidPose2d) -> Vec<[f64; 2]> {
    let (s, c) = pose.angle_rad.sin_cos();
    poly.iter()
        .map(|p| [pose.center_m[0] + p[0] * c - p[1] * s, pose.center_m[1] + p[0] * s + p[1] * c])
        .collect()
}

/// Exact minimum vertex-to-edge / vertex-to-vertex Euclidean gap [m] between two closed 2D polygons.
pub fn poly_min_distance_2d(poly_a: &[[f64; 2]], poly_b: &[[f64; 2]]) -> f64 {
    let mut min_d2 = f64::INFINITY;
    let point_seg_d2 = |p: [f64; 2], a: [f64; 2], b: [f64; 2]| -> f64 {
        let ab = [b[0] - a[0], b[1] - a[1]];
        let l2 = ab[0] * ab[0] + ab[1] * ab[1];
        if l2 <= 1e-30 {
            return (p[0] - a[0]).powi(2) + (p[1] - a[1]).powi(2);
        }
        let t = (((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / l2).clamp(0.0, 1.0);
        let qx = a[0] + t * ab[0];
        let qy = a[1] + t * ab[1];
        (p[0] - qx).powi(2) + (p[1] - qy).powi(2)
    };
    for &p in poly_a {
        for j in 0..poly_b.len() {
            min_d2 = min_d2.min(point_seg_d2(p, poly_b[j], poly_b[(j + 1) % poly_b.len()]));
        }
    }
    for &p in poly_b {
        for j in 0..poly_a.len() {
            min_d2 = min_d2.min(point_seg_d2(p, poly_a[j], poly_a[(j + 1) % poly_a.len()]));
        }
    }
    min_d2.sqrt()
}

/// Theoretical swept volume per full shaft revolution of a paired twin-rotor Roots blower [m^3/rev].
///
/// Each rotor traps `Z` pockets of cross-section `(pi * R_a^2 - A_rotor) / Z` per side -> total
/// displaced cross-section per revolution across both rotors = `2 * (pi * R_a^2 - A_rotor)`.
pub fn roots_swept_volume_per_rev(cfg: &RootsLobeConfig, samples_per_arc: usize) -> Result<f64, String> {
    let poly = roots_lobe_polygon(cfg, samples_per_arc)?;
    let (a_rotor, _) = geom::poly_area_perimeter(&poly);
    let r_casing = cfg.tip_radius_m() + 0.5 * cfg.clearance_m;
    let a_chamber = PI * r_casing * r_casing - a_rotor;
    Ok((2.0 * a_chamber.max(0.0)) * cfg.depth_m)
}

/// Involute wrap geometry for an orbiting scroll compressor/expander [m].
///
/// Centerline follows the involute of base circle radius `base_radius_m` with wall thickness
/// `wall_thickness_m` over `n_turns` turns. The theoretical conjugate orbit radius is
/// `r_orb = pi * base_radius_m - wall_thickness_m - clearance_m`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrbitingScrollConfig {
    /// Generating base circle radius $r_b$ [m].
    pub base_radius_m: f64,
    /// Scroll vane thickness $t_w$ [m] (must satisfy $t_w < \pi r_b$).
    pub wall_thickness_m: f64,
    /// Number of spiral turns (> 0.5).
    pub n_turns: f64,
    /// Starting involute unwrapping angle [rad] (typically `0.5 * pi` or `pi`).
    pub start_angle_rad: f64,
    /// Axial vane height $h$ [m] for 3D extrusion.
    pub depth_m: f64,
    /// Radial flank running clearance $c_{\text{gap}}$ [m].
    pub clearance_m: f64,
}

impl OrbitingScrollConfig {
    /// Pitch orbit radius $r_{\text{orb}} = \pi r_b - t_w - c_{\text{gap}}$ [m].
    #[inline]
    pub fn orbit_radius_m(&self) -> f64 {
        (PI * self.base_radius_m - self.wall_thickness_m - self.clearance_m).max(0.0)
    }
}

/// Generates closed counter-clockwise 2D polygon vertices `[x, y]` [m] of one involute scroll wrap.
///
/// Uses inner and outer involute offset angles $\pm \alpha = t_w / (2 r_b)$ along normal
/// $(\cos\theta, \sin\theta)$, capped cleanly with semicircular/straight vane ends.
pub fn scroll_vane_polygon(cfg: &OrbitingScrollConfig, samples: usize) -> Result<Vec<[f64; 2]>, String> {
    if !(cfg.base_radius_m.is_finite() && cfg.base_radius_m > 0.0) {
        return Err("OrbitingScrollConfig: base_radius_m must be finite and > 0".into());
    }
    if !(cfg.wall_thickness_m.is_finite()
        && cfg.wall_thickness_m > 0.0
        && cfg.wall_thickness_m + cfg.clearance_m < PI * cfg.base_radius_m)
    {
        return Err("OrbitingScrollConfig: require 0 < wall_thickness + clearance < pi * base_radius".into());
    }
    if !(cfg.n_turns.is_finite() && cfg.n_turns >= 0.5) {
        return Err("OrbitingScrollConfig: n_turns must be finite and >= 0.5".into());
    }
    let rb = cfg.base_radius_m;
    let alpha = 0.5 * cfg.wall_thickness_m / rb;
    let t0 = cfg.start_angle_rad.max(alpha + 0.2);
    let t1 = t0 + 2.0 * PI * cfg.n_turns;
    // Enforce <= 2 deg angular step so involute chord sagitta never intrudes into radial flank clearance.
    let n = samples.max((cfg.n_turns * 180.0).ceil() as usize).max(64);

    let involute_outer = |th: f64| -> [f64; 2] {
        let th_o = th - alpha;
        [
            rb * (th.cos() + th_o * th.sin()),
            rb * (th.sin() - th_o * th.cos()),
        ]
    };
    let involute_inner = |th: f64| -> [f64; 2] {
        let th_i = th + alpha;
        [
            rb * (th.cos() + th_i * th.sin()),
            rb * (th.sin() - th_i * th.cos()),
        ]
    };

    let mut poly = Vec::with_capacity(2 * (n + 1));
    for i in 0..=n {
        let th = t0 + (t1 - t0) * (i as f64) / (n as f64);
        poly.push(involute_outer(th));
    }
    for i in (0..=n).rev() {
        let th = t0 + (t1 - t0) * (i as f64) / (n as f64);
        poly.push(involute_inner(th));
    }
    // Ensure positive CCW signed area
    let n_pts = poly.len();
    let sa: f64 = (0..n_pts)
        .map(|i| poly[i][0] * poly[(i + 1) % n_pts][1] - poly[(i + 1) % n_pts][0] * poly[i][1])
        .sum();
    if sa < 0.0 {
        poly.reverse();
    }
    Ok(poly)
}

/// Closed 3D extruded triangle mesh of an involute scroll wrap (quad strip caps without star-fan assumptions).
pub fn scroll_vane_mesh(cfg: &OrbitingScrollConfig, samples: usize) -> Result<Vec<Tri>, String> {
    if !(cfg.depth_m.is_finite() && cfg.depth_m > 0.0) {
        return Err("OrbitingScrollConfig: depth_m must be finite and > 0".into());
    }
    let rb = cfg.base_radius_m;
    let alpha = 0.5 * cfg.wall_thickness_m / rb;
    let t0 = cfg.start_angle_rad.max(alpha + 0.2);
    let t1 = t0 + 2.0 * PI * cfg.n_turns;
    let n = samples.max((cfg.n_turns * 180.0).ceil() as usize).max(64);
    let (z0, z1) = (-0.5 * cfg.depth_m, 0.5 * cfg.depth_m);

    let outer: Vec<[f64; 2]> = (0..=n)
        .map(|i| {
            let th = t0 + (t1 - t0) * (i as f64) / (n as f64);
            let th_o = th - alpha;
            [rb * (th.cos() + th_o * th.sin()), rb * (th.sin() - th_o * th.cos())]
        })
        .collect();
    let inner: Vec<[f64; 2]> = (0..=n)
        .map(|i| {
            let th = t0 + (t1 - t0) * (i as f64) / (n as f64);
            let th_i = th + alpha;
            [rb * (th.cos() + th_i * th.sin()), rb * (th.sin() - th_i * th.cos())]
        })
        .collect();

    let mut tris = Vec::with_capacity(n * 8 + 4);
    let push_quad = |m: &mut Vec<Tri>, a: V3, b: V3, c: V3, d: V3| {
        m.push([a, b, c]);
        m.push([a, c, d]);
    };
    for i in 0..n {
        let (o0, o1) = (outer[i], outer[i + 1]);
        let (i0, i1) = (inner[i], inner[i + 1]);
        // Top cap (+z1), bottom cap (-z0), outer wall, inner wall
        push_quad(&mut tris, [o0[0], o0[1], z1], [o1[0], o1[1], z1], [i1[0], i1[1], z1], [i0[0], i0[1], z1]);
        push_quad(&mut tris, [o0[0], o0[1], z0], [i0[0], i0[1], z0], [i1[0], i1[1], z0], [o1[0], o1[1], z0]);
        push_quad(&mut tris, [o0[0], o0[1], z0], [o1[0], o1[1], z0], [o1[0], o1[1], z1], [o0[0], o0[1], z1]);
        push_quad(&mut tris, [i0[0], i0[1], z0], [i0[0], i0[1], z1], [i1[0], i1[1], z1], [i1[0], i1[1], z0]);
    }
    // End caps at t0 and t1
    push_quad(
        &mut tris,
        [inner[0][0], inner[0][1], z0],
        [outer[0][0], outer[0][1], z0],
        [outer[0][0], outer[0][1], z1],
        [inner[0][0], inner[0][1], z1],
    );
    push_quad(
        &mut tris,
        [outer[n][0], outer[n][1], z0],
        [inner[n][0], inner[n][1], z0],
        [inner[n][0], inner[n][1], z1],
        [outer[n][0], outer[n][1], z1],
    );
    Ok(tris)
}

/// 2D immersed-boundary markers on an involute scroll vane (`fsi::rigid_poly`).
pub fn scroll_markers_2d(
    cfg: &OrbitingScrollConfig,
    samples: usize,
    marker_spacing_m: f64,
) -> Result<Markers, String> {
    let poly = scroll_vane_polygon(cfg, samples)?;
    Ok(fsi::rigid_poly(&poly, marker_spacing_m))
}

/// 3D immersed-boundary markers on an extruded involute scroll wrap (`fsi::rigid_mesh`).
pub fn scroll_markers_3d(
    cfg: &OrbitingScrollConfig,
    samples: usize,
    marker_spacing_m: f64,
) -> Result<Markers, String> {
    let mesh = scroll_vane_mesh(cfg, samples)?;
    Ok(fsi::rigid_mesh(&mesh, marker_spacing_m))
}

/// Instantaneous orbiting-scroll kinematics (`orbiting` pure circular translation, `fixed` stationary 180° offset).
pub fn scroll_kinematics(
    cfg: &OrbitingScrollConfig,
    omega_rad_s: f64,
    t: f64,
    phi0_rad: f64,
    z0_m: f64,
) -> (RigidPose2d, RigidPose2d) {
    let r_orb = cfg.orbit_radius_m();
    let ang = phi0_rad + omega_rad_s * t;
    let fixed = RigidPose2d {
        center_m: [0.0, 0.0, z0_m],
        angle_rad: PI,
        vel_m_s: [0.0; 3],
        omega_rad_s: [0.0; 3],
    };
    let orbiting = RigidPose2d {
        center_m: [r_orb * ang.cos(), r_orb * ang.sin(), z0_m],
        angle_rad: 0.0,
        vel_m_s: [-r_orb * omega_rad_s * ang.sin(), r_orb * omega_rad_s * ang.cos(), 0.0],
        omega_rad_s: [0.0; 3],
    };
    (fixed, orbiting)
}

// ---- Part 2: Pocket Flood-Fill Segmentation & p-V Indicator Diagram Extractor ------------------

/// 2D pressure + solid-mask grid snapshot used for flood-fill pocket segmentation.
#[derive(Clone, Debug)]
pub struct PocketSnapshot {
    pub t: f64,
    pub w: usize,
    pub h: usize,
    /// Horizontal cell pitch $\Delta x$ [m].
    pub dx_m: f64,
    /// Vertical cell pitch $\Delta y$ [m].
    pub dy_m: f64,
    /// Extrusion / channel depth $L$ [m].
    pub depth_m: f64,
    /// Origin of pixel (0, 0) in plane coordinates [m].
    pub origin_m: [f64; 2],
    /// Gauge pressure $p$ [Pa] (length `w * h`, row-major `(row * w + col)`).
    pub p_gauge_pa: Vec<f32>,
    /// Solid fraction `0..=255` (`> threshold` treated as solid barrier).
    pub solid: Vec<u8>,
    /// Reference absolute pressure $p_{\text{ref}}$ added to `p_gauge_pa` [Pa].
    pub p_ref_pa: f64,
    /// Solid mask cutoff (`solid[idx] > solid_threshold` is impermeable wall).
    pub solid_threshold: u8,
}

impl PocketSnapshot {
    /// Wraps an LBM [`FieldFrame`] output slice (`viz.rs`) into a [`PocketSnapshot`].
    pub fn from_field_frame(
        frame: &FieldFrame,
        extent_m: [f64; 2],
        depth_m: f64,
        p_ref_pa: f64,
        solid_threshold: u8,
    ) -> Self {
        let w = frame.w.max(1);
        let h = frame.h.max(1);
        Self {
            t: frame.t,
            w,
            h,
            dx_m: extent_m[0] / w as f64,
            dy_m: extent_m[1] / h as f64,
            depth_m,
            origin_m: frame.origin,
            p_gauge_pa: frame.p.clone(),
            solid: frame.solid.clone(),
            p_ref_pa,
            solid_threshold,
        }
    }
}

/// Statistics of one connected fluid chamber / pocket detected in a snapshot.
#[derive(Clone, Debug, PartialEq)]
pub struct FluidPocket {
    pub cell_count: usize,
    /// Pocket volume $V = N_{\text{cell}}\,\Delta x\,\Delta y\,L$ [m^3].
    pub volume_m3: f64,
    /// Mean absolute pressure $\bar{p} = p_{\text{ref}} + \bar{p}_{\text{gauge}}$ [Pa].
    pub mean_pressure_pa: f64,
    pub min_pressure_pa: f64,
    pub max_pressure_pa: f64,
    /// Pocket centroid `[x, y]` [m].
    pub centroid_m: [f64; 2],
    /// True if any cell of the pocket touches the outer pixel border of the snapshot.
    pub touches_border: bool,
}

/// Performs 4-neighbor BFS flood-fill over fluid cells (`solid <= threshold`) and returns all pockets
/// sorted by descending cell count.
pub fn segment_fluid_pockets(snap: &PocketSnapshot, exclude_border: bool) -> Result<Vec<FluidPocket>, String> {
    let n = snap.w.checked_mul(snap.h).ok_or("PocketSnapshot dimensions overflow")?;
    if n == 0 || snap.p_gauge_pa.len() != n || snap.solid.len() != n {
        return Err(format!(
            "PocketSnapshot length mismatch: expected {n}, got p={} solid={}",
            snap.p_gauge_pa.len(),
            snap.solid.len()
        ));
    }
    let cell_vol = snap.dx_m * snap.dy_m * snap.depth_m;
    let mut visited = vec![false; n];
    let mut queue = VecDeque::new();
    let mut pockets = Vec::new();

    for start in 0..n {
        if visited[start] || snap.solid[start] > snap.solid_threshold {
            continue;
        }
        visited[start] = true;
        queue.push_back(start);
        let mut count = 0usize;
        let mut sum_p = 0.0_f64;
        let mut p_min = f64::INFINITY;
        let mut p_max = f64::NEG_INFINITY;
        let mut sum_x = 0.0_f64;
        let mut sum_y = 0.0_f64;
        let mut touches_border = false;

        while let Some(idx) = queue.pop_front() {
            let ix = idx % snap.w;
            let iy = idx / snap.w;
            if ix == 0 || iy == 0 || ix + 1 == snap.w || iy + 1 == snap.h {
                touches_border = true;
            }
            let p_abs = snap.p_ref_pa + snap.p_gauge_pa[idx] as f64;
            sum_p += p_abs;
            p_min = p_min.min(p_abs);
            p_max = p_max.max(p_abs);
            sum_x += snap.origin_m[0] + (ix as f64 + 0.5) * snap.dx_m;
            sum_y += snap.origin_m[1] + (iy as f64 + 0.5) * snap.dy_m;
            count += 1;

            if ix > 0 {
                let nb = idx - 1;
                if !visited[nb] && snap.solid[nb] <= snap.solid_threshold {
                    visited[nb] = true;
                    queue.push_back(nb);
                }
            }
            if ix + 1 < snap.w {
                let nb = idx + 1;
                if !visited[nb] && snap.solid[nb] <= snap.solid_threshold {
                    visited[nb] = true;
                    queue.push_back(nb);
                }
            }
            if iy > 0 {
                let nb = idx - snap.w;
                if !visited[nb] && snap.solid[nb] <= snap.solid_threshold {
                    visited[nb] = true;
                    queue.push_back(nb);
                }
            }
            if iy + 1 < snap.h {
                let nb = idx + snap.w;
                if !visited[nb] && snap.solid[nb] <= snap.solid_threshold {
                    visited[nb] = true;
                    queue.push_back(nb);
                }
            }
        }

        if exclude_border && touches_border {
            continue;
        }
        pockets.push(FluidPocket {
            cell_count: count,
            volume_m3: (count as f64) * cell_vol,
            mean_pressure_pa: sum_p / (count as f64),
            min_pressure_pa: p_min,
            max_pressure_pa: p_max,
            centroid_m: [sum_x / (count as f64), sum_y / (count as f64)],
            touches_border,
        });
    }

    pockets.sort_by(|a, b| b.cell_count.cmp(&a.cell_count));
    Ok(pockets)
}

/// One sample `(t, volume_m3, pressure_pa)` along a pocket `p-V` indicator loop.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PvPoint {
    pub t: f64,
    pub volume_m3: f64,
    pub pressure_pa: f64,
}

/// Extracted cycle `p-V` indicator summary from a sequence of [`PocketSnapshot`]s.
#[derive(Clone, Debug, PartialEq)]
pub struct IndicatorDiagram {
    pub points: Vec<PvPoint>,
    /// Closed trapezoidal contour integral $\oint p\,dV$ [J] (`> 0`: expander work; `< 0`: compressor).
    pub signed_pv_integral_j: f64,
    /// Compression shaft work $-\oint p\,dV$ [J] (`> 0` for positive-displacement compressors).
    pub indicated_work_j: f64,
    pub v_min_m3: f64,
    pub v_max_m3: f64,
    pub p_min_pa: f64,
    pub p_max_pa: f64,
}

/// Computes closed trapezoidal contour integral $\oint p\,dV$ [J] from ordered cycle points.
pub fn pv_signed_integral_j(points: &[PvPoint]) -> f64 {
    if points.len() < 3 {
        return 0.0;
    }
    let n = points.len();
    let mut sum = 0.0_f64;
    for i in 0..n {
        let j = (i + 1) % n;
        let p_avg = 0.5 * (points[i].pressure_pa + points[j].pressure_pa);
        sum += p_avg * (points[j].volume_m3 - points[i].volume_m3);
    }
    sum
}

/// Tracks the enclosed pocket closest to `seed_centroid_m` (or largest interior pocket if `None`)
/// across time-ordered snapshots and integrates the closed `p-V` cycle work.
pub fn extract_indicator_diagram(
    snapshots: &[PocketSnapshot],
    seed_centroid_m: Option<[f64; 2]>,
    exclude_border: bool,
) -> Result<IndicatorDiagram, String> {
    if snapshots.len() < 3 {
        return Err("extract_indicator_diagram requires at least 3 snapshots".into());
    }
    let mut points = Vec::with_capacity(snapshots.len());
    let mut prev_c = seed_centroid_m;
    for snap in snapshots {
        let pockets = segment_fluid_pockets(snap, exclude_border)?;
        if pockets.is_empty() {
            return Err(format!("no matching pocket found at t = {}", snap.t));
        }
        let chosen = if let Some(target) = prev_c {
            pockets
                .iter()
                .min_by(|a, b| {
                    let da = (a.centroid_m[0] - target[0]).hypot(a.centroid_m[1] - target[1]);
                    let db = (b.centroid_m[0] - target[0]).hypot(b.centroid_m[1] - target[1]);
                    da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                })
                .unwrap()
        } else {
            &pockets[0]
        };
        prev_c = Some(chosen.centroid_m);
        points.push(PvPoint {
            t: snap.t,
            volume_m3: chosen.volume_m3,
            pressure_pa: chosen.mean_pressure_pa,
        });
    }
    let signed_pv = pv_signed_integral_j(&points);
    let v_min = points.iter().map(|p| p.volume_m3).fold(f64::INFINITY, f64::min);
    let v_max = points.iter().map(|p| p.volume_m3).fold(f64::NEG_INFINITY, f64::max);
    let p_min = points.iter().map(|p| p.pressure_pa).fold(f64::INFINITY, f64::min);
    let p_max = points.iter().map(|p| p.pressure_pa).fold(f64::NEG_INFINITY, f64::max);
    Ok(IndicatorDiagram {
        points,
        signed_pv_integral_j: signed_pv,
        indicated_work_j: -signed_pv,
        v_min_m3: v_min,
        v_max_m3: v_max,
        p_min_pa: p_min,
        p_max_pa: p_max,
    })
}

/// Ideal Roots external-compression indicated work per trapped pocket: $(p_2 - p_1) V_p$ [J].
#[inline]
pub fn ideal_roots_pv_work_j(v_pocket_m3: f64, p_suction_pa: f64, p_discharge_pa: f64) -> f64 {
    (p_discharge_pa - p_suction_pa) * v_pocket_m3
}

/// Ideal isentropic/polytropic internal-compression work per pocket (zero clearance volume) [J]:
/// $W = \frac{k}{k - 1} p_1 V_1 \big[(p_2/p_1)^{(k-1)/k} - 1\big]$.
#[inline]
pub fn ideal_polytropic_pv_work_j(
    v_suction_m3: f64,
    p_suction_pa: f64,
    p_discharge_pa: f64,
    gamma: f64,
) -> f64 {
    if p_suction_pa <= 0.0 || p_discharge_pa <= 0.0 || v_suction_m3 <= 0.0 {
        return 0.0;
    }
    let pr = p_discharge_pa / p_suction_pa;
    if (gamma - 1.0).abs() < 1e-9 {
        p_suction_pa * v_suction_m3 * pr.ln()
    } else {
        (gamma / (gamma - 1.0)) * p_suction_pa * v_suction_m3 * (pr.powf((gamma - 1.0) / gamma) - 1.0)
    }
}

// ---- Part 3: Aero-Elastic Flutter Damping Ratio Tracker -----------------------------------------

/// Damping-ratio estimation algorithm selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlutterMethod {
    LogDecrement,
    HilbertEnvelope,
    AutoBest,
}

/// Extracted single-mode damped/growing aero-elastic oscillation diagnostics.
///
/// Follows the signed modal convention $x(t) - x_{\text{eq}} \approx A_0 e^{-\sigma t}\cos(\omega_d t + \phi)$
/// where $\sigma > 0$ / $\zeta > 0$ denotes stable decay and $\sigma < 0$ / $\zeta < 0$ denotes
/// post-critical aero-elastic flutter growth.
#[derive(Clone, Debug, PartialEq)]
pub struct FlutterAnalysis {
    pub equilibrium_offset: f64,
    pub frequency_hz: f64,
    pub omega_d_rad_s: f64,
    pub sigma_rad_s: f64,
    pub damping_ratio_log: f64,
    pub damping_ratio_hilbert: f64,
    pub damping_ratio: f64,
    pub n_extrema: usize,
    pub is_fluttering: bool,
}

/// One airspeed operating point of a flutter stability sweep $\zeta(U)$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlutterSweepPoint {
    pub speed_m_s: f64,
    pub damping_ratio: f64,
    pub frequency_hz: f64,
}

fn linear_slope(t: &[f64], y: &[f64]) -> Option<f64> {
    let n = t.len().min(y.len());
    if n < 2 {
        return None;
    }
    let nf = n as f64;
    let tm = t[..n].iter().sum::<f64>() / nf;
    let ym = y[..n].iter().sum::<f64>() / nf;
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for i in 0..n {
        let dt = t[i] - tm;
        num += dt * (y[i] - ym);
        den += dt * dt;
    }
    (den > 1e-24).then_some(num / den)
}

/// Detects parabolic-refined local maxima and minima `(t_ext, x_ext, is_max)` from `(t, x)`.
fn find_parabolic_extrema(t: &[f64], x: &[f64]) -> Vec<(f64, f64, bool)> {
    let mut out = Vec::new();
    let n = t.len().min(x.len());
    if n < 5 {
        return out;
    }
    for i in 1..(n - 1) {
        let is_max = x[i] > x[i - 1] && x[i] >= x[i + 1];
        let is_min = x[i] < x[i - 1] && x[i] <= x[i + 1];
        if !is_max && !is_min {
            continue;
        }
        // Parabolic 3-point fit for sub-sample vertex accuracy on uniform/smooth samples.
        let denom = x[i - 1] - 2.0 * x[i] + x[i + 1];
        let (t_ext, x_ext) = if denom.abs() > 1e-24 {
            let delta = (0.5 * (x[i - 1] - x[i + 1]) / denom).clamp(-0.5, 0.5);
            let dt = if delta >= 0.0 {
                t[i + 1] - t[i]
            } else {
                t[i] - t[i - 1]
            };
            let xv = x[i] - 0.25 * (x[i - 1] - x[i + 1]) * delta;
            (t[i] + delta * dt, xv)
        } else {
            (t[i], x[i])
        };
        if let Some(last) = out.last_mut() {
            let (_, _, last_max): &mut (f64, f64, bool) = last;
            if *last_max == is_max {
                // Keep sharper extremum if double peak occurs.
                let (_, lx, _) = *last;
                if (is_max && x_ext > lx) || (!is_max && x_ext < lx) {
                    *last = (t_ext, x_ext, is_max);
                }
                continue;
            }
        }
        out.push((t_ext, x_ext, is_max));
    }
    out
}

/// Estimates static equilibrium offset $x_{\text{eq}}$ from consecutive alternating peak-valley-peak
/// ratios $(E_1, E_2, E_3)$: $x_{\text{eq}} = (E_1 E_3 - E_2^2) / (E_1 - 2 E_2 + E_3)$.
fn estimate_equilibrium_offset(extrema: &[(f64, f64, bool)], x: &[f64]) -> f64 {
    let mut estimates = Vec::new();
    for w in extrema.windows(3) {
        if w[0].2 != w[1].2 && w[1].2 != w[2].2 {
            let (e1, e2, e3) = (w[0].1, w[1].1, w[2].1);
            let den = e1 - 2.0 * e2 + e3;
            if den.abs() > 1e-18 {
                let x_eq = (e1 * e3 - e2 * e2) / den;
                if x_eq.is_finite() {
                    estimates.push(x_eq);
                }
            }
        }
    }
    if !estimates.is_empty() {
        estimates.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        estimates[estimates.len() / 2]
    } else {
        x.iter().sum::<f64>() / (x.len().max(1) as f64)
    }
}

/// Discrete analytic signal $z(t) = x(t) + i \mathcal{H}\{x(t)\}$ via [`fft`] / [`ifft`] (Marple 1999).
fn analytic_signal(x_ac: &[f64]) -> Vec<Complex64> {
    let n = x_ac.len();
    let mut buf: Vec<Complex64> = x_ac.iter().map(|&v| Complex64::new(v, 0.0)).collect();
    if n < 2 {
        return buf;
    }
    fft(&mut buf);
    // Marple (1999) discrete Hilbert multiplier: DC and Nyquist unchanged (1x);
    // positive frequencies doubled (2x); negative frequencies zeroed (0x).
    let half = n / 2;
    for k in 1..half {
        buf[k] *= 2.0;
    }
    if n % 2 == 1 {
        buf[half] *= 2.0;
    }
    for k in (half + 1)..n {
        buf[k] = Complex64::new(0.0, 0.0);
    }
    ifft(&mut buf);
    buf
}

/// Extracts signed aero-elastic damping ratio $\zeta$, frequency $f_d$, decay/growth rate $\sigma$,
/// and equilibrium offset from time series `(t, x)` (supports static offset, positive damping, and
/// negative flutter growth).
pub fn extract_flutter_damping(
    t: &[f64],
    x: &[f64],
    method: FlutterMethod,
) -> Result<FlutterAnalysis, String> {
    let n = t.len().min(x.len());
    if n < 16 || t.len() != x.len() {
        return Err(format!("extract_flutter_damping: need matching slices of length >= 16, got {} vs {}", t.len(), x.len()));
    }
    for i in 1..n {
        if !(t[i].is_finite() && x[i].is_finite() && t[i] > t[i - 1]) {
            return Err("extract_flutter_damping: t must be strictly increasing finite values and x finite".into());
        }
    }

    // 1. Parabolic extrema and static offset removal (`cfd_flex_wing` static bend recovery)
    let extrema = find_parabolic_extrema(t, x);
    let x_eq = estimate_equilibrium_offset(&extrema, x);
    let x_ac: Vec<f64> = x.iter().map(|&v| v - x_eq).collect();

    // 2. Frequency estimation from half-cycle intervals (extrema) with FFT peak fallback
    let mut freq_hz = 0.0_f64;
    if extrema.len() >= 3 {
        let mut half_periods = Vec::new();
        for w in extrema.windows(2) {
            half_periods.push(w[1].0 - w[0].0);
        }
        let mean_hp = half_periods.iter().sum::<f64>() / (half_periods.len() as f64);
        if mean_hp > 0.0 {
            freq_hz = 0.5 / mean_hp;
        }
    }
    if freq_hz <= 0.0 {
        let dt = (t[n - 1] - t[0]) / ((n - 1) as f64);
        let mut spec: Vec<Complex64> = x_ac.iter().map(|&v| Complex64::new(v, 0.0)).collect();
        fft(&mut spec);
        let mut best_k = 1usize;
        let mut best_mag = -1.0_f64;
        for k in 1..=(n / 2) {
            let m = spec[k].norm();
            if m > best_mag {
                best_mag = m;
                best_k = k;
            }
        }
        freq_hz = (best_k as f64) / ((n as f64) * dt);
    }
    let omega_d = 2.0 * PI * freq_hz;

    // 3. Log-decrement decay slope -sigma on alternating extrema amplitudes ln|x(t_k) - x_eq|
    let mut sigma_log = 0.0_f64;
    let mut valid_log = false;
    if extrema.len() >= 3 {
        let mut te = Vec::with_capacity(extrema.len());
        let mut le = Vec::with_capacity(extrema.len());
        for &(ti, xi, _) in &extrema {
            let amp = (xi - x_eq).abs();
            if amp > 1e-18 {
                te.push(ti);
                le.push(amp.ln());
            }
        }
        if let Some(slope) = linear_slope(&te, &le) {
            // x_ac ~ A0 * exp(-sigma * t) => slope(ln|x_ac|) = -sigma
            sigma_log = -slope;
            valid_log = true;
        }
    }

    // 4. Hilbert analytic envelope regression on uniform-resampled grid (trimmed 12%..88% to drop FFT edge ringing)
    let dt_unif = (t[n - 1] - t[0]) / ((n - 1) as f64);
    let mut x_unif = Vec::with_capacity(n);
    let mut cursor = 0usize;
    for i in 0..n {
        let ti = t[0] + (i as f64) * dt_unif;
        while cursor + 2 < n && t[cursor + 1] < ti {
            cursor += 1;
        }
        let span = (t[cursor + 1] - t[cursor]).max(1e-24);
        let frac = ((ti - t[cursor]) / span).clamp(0.0, 1.0);
        x_unif.push(x_ac[cursor] * (1.0 - frac) + x_ac[cursor + 1] * frac);
    }
    let z = analytic_signal(&x_unif);
    let i_lo = (n as f64 * 0.12).floor() as usize;
    let i_hi = ((n as f64 * 0.88).ceil() as usize).min(n);
    let mut th = Vec::new();
    let mut lh = Vec::new();
    for i in i_lo..i_hi {
        let env = z[i].norm();
        if env > 1e-18 {
            th.push(t[0] + (i as f64) * dt_unif);
            lh.push(env.ln());
        }
    }
    let sigma_hilb = linear_slope(&th, &lh).map(|s| -s).unwrap_or(sigma_log);

    let to_zeta = |sigma: f64| -> f64 {
        let mag = sigma.hypot(omega_d);
        if mag > 1e-24 { sigma / mag } else { 0.0 }
    };
    let zeta_log = if valid_log { to_zeta(sigma_log) } else { to_zeta(sigma_hilb) };
    let zeta_hilb = to_zeta(sigma_hilb);

    let (sigma, zeta) = match method {
        FlutterMethod::LogDecrement => (if valid_log { sigma_log } else { sigma_hilb }, zeta_log),
        FlutterMethod::HilbertEnvelope => (sigma_hilb, zeta_hilb),
        FlutterMethod::AutoBest => {
            if valid_log && extrema.len() >= 4 {
                (sigma_log, zeta_log)
            } else {
                (sigma_hilb, zeta_hilb)
            }
        }
    };

    Ok(FlutterAnalysis {
        equilibrium_offset: x_eq,
        frequency_hz: freq_hz,
        omega_d_rad_s: omega_d,
        sigma_rad_s: sigma,
        damping_ratio_log: zeta_log,
        damping_ratio_hilbert: zeta_hilb,
        damping_ratio: zeta,
        n_extrema: extrema.len(),
        is_fluttering: zeta < 0.0,
    })
}

/// Linearly interpolates critical flutter airspeed $U_f$ where damping ratio $\zeta(U)$ crosses
/// from stable ($\ge 0$) to unstable ($< 0$).
pub fn critical_flutter_speed(sweep: &[FlutterSweepPoint]) -> Option<f64> {
    if sweep.len() < 2 {
        return None;
    }
    let mut pts = sweep.to_vec();
    pts.sort_by(|a, b| a.speed_m_s.partial_cmp(&b.speed_m_s).unwrap_or(std::cmp::Ordering::Equal));
    for w in pts.windows(2) {
        let (u0, z0) = (w[0].speed_m_s, w[0].damping_ratio);
        let (u1, z1) = (w[1].speed_m_s, w[1].damping_ratio);
        if z0 >= 0.0 && z1 < 0.0 {
            let frac = z0 / (z0 - z1);
            return Some(u0 + frac * (u1 - u0));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roots_conjugate_gap_and_swept_volume() {
        let cfg = RootsLobeConfig {
            z_lobes: 3,
            pitch_radius_m: 0.06,
            depth_m: 0.10,
            clearance_m: 0.0,
        };
        let poly = roots_lobe_polygon(&cfg, 24).unwrap();
        let v_swept = roots_swept_volume_per_rev(&cfg, 24).unwrap();
        assert!(v_swept > 1e-4);

        // Conjugate clearance stays tiny across full cycle (discretization bound ~1e-4 m).
        for step in 0..16 {
            let t = (step as f64) / 16.0;
            let (pa, pb) = roots_paired_kinematics(&cfg, 2.0 * PI, t, 0.0, 0.0);
            let wa = transform_poly_2d(&poly, &pa);
            let wb = transform_poly_2d(&poly, &pb);
            let gap = poly_min_distance_2d(&wa, &wb);
            assert!(gap < 5e-4, "step {step} conjugation gap {gap} too large");
        }
        // With clearance = 0.002 m, gap stays >= 0.0018 m throughout rotation.
        let cfg_gap = RootsLobeConfig {
            clearance_m: 0.002,
            ..cfg
        };
        let poly_gap = roots_lobe_polygon(&cfg_gap, 24).unwrap();
        for step in 0..8 {
            let t = (step as f64) / 8.0;
            let (pa, pb) = roots_paired_kinematics(&cfg_gap, 2.0 * PI, t, 0.0, 0.0);
            let gap = poly_min_distance_2d(&transform_poly_2d(&poly_gap, &pa), &transform_poly_2d(&poly_gap, &pb));
            assert!(gap >= 0.0017, "step {step} clearance violated: {gap}");
        }
    }

    #[test]
    fn pocket_flood_fill_and_pv_work() {
        let (w, h) = (64, 64);
        let dx = 1e-3;
        let depth = 0.05;
        let p_ref = 100_000.0;
        let (x0, y0) = (20, 44);
        let p1 = 100_000.0_f64;
        let p2 = 160_000.0_f64;
        let mut snaps = Vec::new();
        // Closed ideal Roots compressor cycle (positive compression work = -∮ p dV = (p2 - p1) * (V_max - V_min)):
        // k = 0..=11: suction stroke at p1 as y_piston increases monotonically from 16 (V_min) to 52 (V_max);
        // k = 12..=23: discharge stroke at p2 as y_piston decreases monotonically from 52 (V_max) to 16 (V_min),
        // with isochoric pressure steps at V_max (k = 11 -> 12) and V_min (k = 23 -> 0).
        for k in 0..24 {
            let (y_piston, p_abs) = if k < 12 {
                let f = (k as f64) / 11.0;
                ((16.0 + 36.0 * f).round() as usize, p1)
            } else {
                let f = ((k - 12) as f64) / 11.0;
                ((52.0 - 36.0 * f).round() as usize, p2)
            };
            let mut solid = vec![0_u8; w * h];
            let mut p_gauge = vec![0.0_f32; w * h];
            for iy in 0..h {
                for ix in 0..w {
                    let wall = ix < x0 || ix >= y0 || iy < 10 || iy >= y_piston;
                    let idx = iy * w + ix;
                    if wall {
                        solid[idx] = 255;
                    } else {
                        p_gauge[idx] = (p_abs - p_ref) as f32;
                    }
                }
            }
            snaps.push(PocketSnapshot {
                t: k as f64 * 0.001,
                w,
                h,
                dx_m: dx,
                dy_m: dx,
                depth_m: depth,
                origin_m: [0.0, 0.0],
                p_gauge_pa: p_gauge,
                solid,
                p_ref_pa: p_ref,
                solid_threshold: 127,
            });
        }
        let diag = extract_indicator_diagram(&snaps, None, true).unwrap();
        let expected_w = ideal_roots_pv_work_j(diag.v_max_m3 - diag.v_min_m3, p1, p2);
        let rel = (diag.indicated_work_j - expected_w).abs() / expected_w;
        assert!(rel < 1e-10, "indicated={} expected={expected_w}", diag.indicated_work_j);
    }

    #[test]
    fn flutter_damping_and_critical_speed() {
        let n = 600;
        let dt = 0.002;
        let t: Vec<f64> = (0..n).map(|i| i as f64 * dt).collect();
        let f0 = 8.0_f64;
        let wn = 2.0 * PI * f0;
        let x_eq = 0.042;
        let a0 = 0.012;

        // Stable damped run
        let zeta_true: f64 = 0.065;
        let wd = wn * (1.0 - zeta_true * zeta_true).sqrt();
        let sig = zeta_true * wn;
        let x_pos: Vec<f64> = t.iter().map(|&ti| x_eq + a0 * (-sig * ti).exp() * (wd * ti).cos()).collect();
        let res_pos = extract_flutter_damping(&t, &x_pos, FlutterMethod::AutoBest).unwrap();
        assert!((res_pos.equilibrium_offset - x_eq).abs() < 1e-6);
        assert!((res_pos.damping_ratio_log - zeta_true).abs() < 1e-4);
        assert!((res_pos.damping_ratio_hilbert - zeta_true).abs() < 2e-3);
        assert!(!res_pos.is_fluttering);

        // Post-critical growing flutter run (negative zeta)
        let zeta_neg: f64 = -0.045;
        let wd_neg = wn * (1.0 - zeta_neg * zeta_neg).sqrt();
        let sig_neg = zeta_neg * wn;
        let x_neg: Vec<f64> = t.iter().map(|&ti| x_eq + 0.002 * (-sig_neg * ti).exp() * (wd_neg * ti).cos()).collect();
        let res_neg = extract_flutter_damping(&t, &x_neg, FlutterMethod::AutoBest).unwrap();
        assert!((res_neg.damping_ratio_log - zeta_neg).abs() < 1e-4);
        assert!((res_neg.damping_ratio_hilbert - zeta_neg).abs() < 2e-3);
        assert!(res_neg.is_fluttering);

        let u_f = critical_flutter_speed(&[
            FlutterSweepPoint { speed_m_s: 20.0, damping_ratio: res_pos.damping_ratio, frequency_hz: res_pos.frequency_hz },
            FlutterSweepPoint { speed_m_s: 30.0, damping_ratio: res_neg.damping_ratio, frequency_hz: res_neg.frequency_hz },
        ])
        .unwrap();
        assert!((u_f - 25.909).abs() < 0.05);
    }
}
