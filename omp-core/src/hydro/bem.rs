//! Pure-Rust 3D Panel Boundary Element Method (BEM) for linear potential-flow hydrodynamics,
//! Gauss-theorem hydrostatics, Newman slow-drift QTF approximation, Morison member loads, and
//! quasi-static catenary mooring lines with seabed touchdown.
//!
//! # Conventions & Physics Scope
//! - Coordinate system: Cartesian `(x, y, z)` with `z = 0` at the calm free surface and `+z`
//!   pointing vertically upward; panels represent the wetted surface `S_w` (`z <= 0`) with
//!   unit normals pointing **outward from the body into the fluid**.
//! - Harmonic time dependence: `Re[phi(x) * exp(+i * omega * t)]` for angular frequency `omega`
//!   (rad/s), deep-water dispersion wavenumber `nu = omega^2 / g`, and outgoing Sommerfeld
//!   radiation behavior (`~ r^{-1/2} exp(-i * nu * r)`).
//! - Green's function (4*pi normalization):
//!   `G(x, xi) = 1 / |x - xi| + 1 / |x - xi'| + G_wave(x, xi; nu)` where `xi' = (xi_x, xi_y, -xi_z)`
//!   is the mirror image across `z = 0`. Rankine triangle single- and double-layer integrals are
//!   evaluated analytically following Hess–Smith / Newman (1986); the smooth deep-water free-surface
//!   wave part `G_wave` and its gradient use contour-rotated Gauss–Laguerre × Gauss–Legendre
//!   quadrature over `[0, pi/2]` (no pole on the rotated ray), integrated with the 7-point Dunavant
//!   rule on near-field panels (`dist < 3 sqrt(area)`) and panel midpoint in the far field.
//! - Irregular-frequency suppression: at finite frequencies where `nu * R_wp > 1.8`, `solve_bem`
//!   automatically appends overdetermined interior waterplane / shallow-interior CHIEF rows
//!   (Schenck, 1968, *J. Acoust. Soc. Am.* 44:41–58) validated by closed-surface solid angle and
//!   solves the augmented system with `faer` column-pivoted QR least squares.
//! - Boundary integral equations:
//!   `2*pi * phi_i - sum_j phi_j int_{S_j} (dG/dn_xi) dS = - sum_j (dphi/dn_j) int_{S_j} G dS`
//!   solved simultaneously for the 6 unit-velocity radiation potentials (`phi_1..6`, where
//!   `n_1..3 = n`, `n_4..6 = (x - x_ref) x n`) and the diffraction potential (`phi_7`, `dphi_7/dn = -dphi_0/dn`).
//! - Added mass and radiation damping:
//!   `A_jk(omega) = -rho * Re[ int_{S_w} phi_k n_j dS ]`,
//!   `B_jk(omega) = +omega * rho * Im[ int_{S_w} phi_k n_j dS ]`.
//! -Note on floating hemisphere vs submerged sphere added mass:
//!   By potential flow reflection across `z = 0`, for a **fully submerged sphere** of radius `R`
//!   (displaced volume `V = (4/3)*pi*R^3`) in an unbounded fluid, `A_33 = (1/2)*rho*V = (2/3)*pi*rho*R^3`.
//!   For a **half-submerged floating hemisphere** (`z <= 0`, `V = (2/3)*pi*R^3`), at `omega -> inf`
//!   (`phi = 0` on `z = 0`, anti-symmetric image) the heave velocity potential matches half of the
//!   full-sphere vertical dipole field, giving `A_33(inf) = (1/2)*rho*V_hemi = (1/3)*pi*rho*R^3`
//!   and `A_33(0) = 0.830951 * rho * V_hemi` (Hulme, 1982, *J. Fluid Mech.* 121:443–463).
//!
//! # References
//! - Newman, J. N. (1977). *Marine Hydrodynamics*. MIT Press.
//! - Newman, J. N. (1986). Distributions of sources and normal dipoles over a quadrilateral panel.
//!   *J. Eng. Math.* 20(2), 113–126.
//! - Hulme, A. (1982). The wave forces acting on a floating hemisphere undergoing forced periodic
//!   oscillations. *J. Fluid Mech.* 121, 443–463.
//! - Maruo, H. (1960). The drift of a body floating on waves. *J. Ship Res.* 4(3), 1–10.
//! - Newman, J. N. (1974). Second-order, slowly-varying forces on vessels in irregular waves.
//!   *Int. Symp. Dyn. Mar. Vehicles Struct. Waves*, 182–186.
//! - Faltinsen, O. M. (1990). *Sea Loads on Ships and Offshore Structures*. Cambridge Univ. Press.

use faer::Mat;
use faer::linalg::solvers::{Solve, SolveLstsq};
use num_complex::Complex64;
use rayon::prelude::*;
use std::f64::consts::PI;

const GRAVITY_DEFAULT: f64 = 9.80665;
const RHO_SEA_DEFAULT: f64 = 1025.0;

// 7-point degree-5 Dunavant symmetric quadrature on the reference triangle (lambda1, lambda2, weight summing to 1).
const TRI_DUNAVANT_7: [([f64; 3], f64); 7] = [
    ([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], 0.225),
    ([0.797426985353087, 0.101286507323456, 0.101286507323456], 0.125939180544827),
    ([0.101286507323456, 0.797426985353087, 0.101286507323456], 0.125939180544827),
    ([0.101286507323456, 0.101286507323456, 0.797426985353087], 0.125939180544827),
    ([0.059715871789770, 0.470142064105115, 0.470142064105115], 0.132394152788506),
    ([0.470142064105115, 0.059715871789770, 0.470142064105115], 0.132394152788506),
    ([0.470142064105115, 0.470142064105115, 0.059715871789770], 0.132394152788506),
];

// 12-point Gauss-Legendre nodes/weights on [-1, 1], mapped to theta in [0, pi/2].
const GL12_X: [f64; 12] = [
    -0.9815606342467192,
    -0.9041172563704749,
    -0.7699026741943047,
    -0.5873179542866175,
    -0.3678314989981802,
    -0.1252334085114689,
    0.1252334085114689,
    0.3678314989981802,
    0.5873179542866175,
    0.7699026741943047,
    0.9041172563704749,
    0.9815606342467192,
];
const GL12_W: [f64; 12] = [
    0.04717533638651183,
    0.10693932599531843,
    0.16007832854334622,
    0.20316742672306592,
    0.2334925365383548,
    0.24914704581340277,
    0.24914704581340277,
    0.2334925365383548,
    0.20316742672306592,
    0.16007832854334622,
    0.10693932599531843,
    0.04717533638651183,
];

// 16-point Gauss-Laguerre nodes/weights (integral_0^inf exp(-u) f(u) du).
const LAG16_U: [f64; 16] = [
    0.08764941047892784,
    0.46269632891508083,
    1.1410577748312269,
    2.1292836450983806,
    3.4370866338932066,
    5.078018614549768,
    7.070338535048234,
    9.438314336391939,
    12.214223368866159,
    15.441527368781617,
    19.180156856753135,
    23.515905693991908,
    28.57872974288214,
    34.583398702286626,
    41.94045264768833,
    51.70116033954332,
];
const LAG16_W: [f64; 16] = [
    0.206151714957801,
    0.3310578549508841,
    0.2657957776442142,
    0.13629693429637754,
    0.04732892869412522,
    0.011299900080339453,
    0.0018490709435263116,
    0.00020427191530827846,
    1.48445868739813e-05,
    6.828319330871199e-07,
    1.8810248410796733e-08,
    2.8623502429728816e-10,
    2.127079033224103e-12,
    6.297967002517867e-15,
    5.0504737000355125e-18,
    4.161462370372855e-22,
];

/// A single triangular panel with outward unit normal into the fluid.
#[derive(Clone, Copy, Debug)]
pub struct PanelTri {
    pub a: [f64; 3],
    pub b: [f64; 3],
    pub c: [f64; 3],
    pub center: [f64; 3],
    pub normal: [f64; 3],
    pub area: f64,
}

impl PanelTri {
    /// Construct a triangular panel with right-handed winding `(b - a) x (c - a)` defining the
    /// outward unit normal into the fluid. Returns `None` for degenerate near-zero-area triangles.
    pub fn from_vertices(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> Option<Self> {
        let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let cr = cross3(ab, ac);
        let len = norm3(cr);
        if len <= 1e-18 {
            return None;
        }
        let area = 0.5 * len;
        let normal = [cr[0] / len, cr[1] / len, cr[2] / len];
        let center = [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0];
        Some(Self { a, b, c, center, normal, area })
    }

    /// Flip vertex winding (`b <-> c`) so the panel normal points in the opposite direction.
    pub fn flipped(self) -> Self {
        Self {
            a: self.a,
            b: self.c,
            c: self.b,
            center: self.center,
            normal: [-self.normal[0], -self.normal[1], -self.normal[2]],
            area: self.area,
        }
    }

    /// Ensure the normal matches an approximate outward hint direction (`dot(normal, hint) >= 0`).
    pub fn oriented_like(self, hint: [f64; 3]) -> Self {
        if dot3(self.normal, hint) < 0.0 { self.flipped() } else { self }
    }
}

/// Triangulated wetted hull panel mesh with calm waterplane at `z = 0`.
#[derive(Clone, Debug, Default)]
pub struct WettedMesh {
    pub panels: Vec<PanelTri>,
}

impl WettedMesh {
    pub fn from_panels(panels: Vec<PanelTri>) -> Self {
        Self { panels }
    }

    /// Generate a closed sphere centered at `(0, 0, z_center)` of radius `r`.
    pub fn sphere_at(radius: f64, z_center: f64, n_lat: usize, n_lon: usize) -> Self {
        sphere_patch(radius, z_center, 0.0, PI, n_lat, n_lon)
    }

    /// Generate a fully submerged sphere centered at `(0, 0, 0)` of radius `r`.
    pub fn full_sphere(radius: f64, n_lat: usize, n_lon: usize) -> Self {
        Self::sphere_at(radius, 0.0, n_lat, n_lon)
    }

    /// Generate the submerged bottom hemisphere (`z <= 0`) of radius `r`.
    pub fn hemisphere(radius: f64, n_lat: usize, n_lon: usize) -> Self {
        sphere_patch(radius, 0.0, 0.5 * PI, PI, n_lat, n_lon)
    }

    /// Generate a vertical circular spar cylinder (`z in [-draft, 0]`) with flat bottom disk.
    pub fn spar_cylinder(radius: f64, draft: f64, n_theta: usize, n_r_bot: usize, n_z: usize) -> Self {
        let mut panels = Vec::new();
        append_vertical_cylinder(&mut panels, 0.0, 0.0, radius, -draft, 0.0, n_theta, n_z);
        append_horizontal_disk(&mut panels, 0.0, 0.0, radius, -draft, false, n_theta, n_r_bot);
        Self { panels }
    }

    /// Generate a closed circular cylinder extending from `-draft` up to `+freeboard` (for large-angle
    /// intact stability / GZ curves via waterplane clipping).
    pub fn closed_spar_hull(
        radius: f64,
        draft: f64,
        freeboard: f64,
        n_theta: usize,
        n_r_cap: usize,
        n_z: usize,
    ) -> Self {
        let mut panels = Vec::new();
        append_vertical_cylinder(&mut panels, 0.0, 0.0, radius, -draft, freeboard, n_theta, n_z);
        append_horizontal_disk(&mut panels, 0.0, 0.0, radius, -draft, false, n_theta, n_r_cap);
        append_horizontal_disk(&mut panels, 0.0, 0.0, radius, freeboard, true, n_theta, n_r_cap);
        Self { panels }
    }

    /// Generate a 4-column OC4 DeepCwind-style semi-submersible wetted hull (`z <= 0`):
    /// central main column plus three offset stabilizing columns at 0 deg, 120 deg, 240 deg
    /// with flared bottom heave plates.
    pub fn semisubmersible_oc4(
        center_col_r: f64,
        offset_col_r: f64,
        offset_pitch_radius: f64,
        draft: f64,
        heave_plate_r: f64,
        heave_plate_h: f64,
        n_theta: usize,
        n_z: usize,
    ) -> Self {
        let mut panels = Vec::new();
        let n_r = (n_theta / 6).max(2);
        // Center column (`z in [-draft, 0]`)
        append_vertical_cylinder(&mut panels, 0.0, 0.0, center_col_r, -draft, 0.0, n_theta, n_z);
        append_horizontal_disk(&mut panels, 0.0, 0.0, center_col_r, -draft, false, n_theta, n_r);

        // 3 offset columns at 0, 120, 240 deg with bottom heave plates of thickness `heave_plate_h`
        let hp_top = (-draft + heave_plate_h).min(-0.1);
        for k in 0..3 {
            let ang = 2.0 * PI * (k as f64) / 3.0;
            let cx = offset_pitch_radius * ang.cos();
            let cy = offset_pitch_radius * ang.sin();
            // Upper column from hp_top to z = 0
            append_vertical_cylinder(&mut panels, cx, cy, offset_col_r, hp_top, 0.0, n_theta, n_z);
            if heave_plate_r > offset_col_r + 1e-6 && heave_plate_h > 1e-6 {
                append_annular_disk(&mut panels, cx, cy, offset_col_r, heave_plate_r, hp_top, true, n_theta, n_r);
                append_vertical_cylinder(&mut panels, cx, cy, heave_plate_r, -draft, hp_top, n_theta, 2);
                append_horizontal_disk(&mut panels, cx, cy, heave_plate_r, -draft, false, n_theta, n_r);
            } else {
                append_horizontal_disk(&mut panels, cx, cy, offset_col_r, -draft, false, n_theta, n_r);
            }
        }
        Self { panels }
    }

    /// Translate all panels by `offset`.
    pub fn translated(&self, offset: [f64; 3]) -> Self {
        let panels = self
            .panels
            .iter()
            .filter_map(|p| PanelTri::from_vertices(add3(p.a, offset), add3(p.b, offset), add3(p.c, offset)))
            .collect();
        Self { panels }
    }

    /// Rotate all panels by angle `phi_rad` (right-handed rotation about the X-axis passing
    /// through `pivot`), then translate vertically by `dz`.
    pub fn rotated_roll_shifted(&self, pivot: [f64; 3], phi_rad: f64, dz: f64) -> Self {
        let (s, c) = phi_rad.sin_cos();
        let xform = |v: [f64; 3]| -> [f64; 3] {
            let y = v[1] - pivot[1];
            let z = v[2] - pivot[2];
            [v[0], pivot[1] + y * c - z * s, pivot[2] + y * s + z * c + dz]
        };
        let panels =
            self.panels.iter().filter_map(|p| PanelTri::from_vertices(xform(p.a), xform(p.b), xform(p.c))).collect();
        Self { panels }
    }

    /// Clip a closed or partly submerged mesh to the calm water half-space `z <= 0`.
    pub fn clip_below_waterplane(&self) -> Self {
        let mut out = Vec::with_capacity(self.panels.len());
        for &p in &self.panels {
            clip_tri_z_le_zero(p, &mut out);
        }
        Self { panels: out }
    }

    /// Total surface area of the panels `[m^2]`.
    pub fn surface_area(&self) -> f64 {
        self.panels.iter().map(|p| p.area).sum()
    }
}

/// Hydrostatic restoring properties derived via Gauss's divergence theorem on the wetted hull.
#[derive(Clone, Debug)]
pub struct HydrostaticsResult {
    /// Displaced fluid volume `V = int_{S_w} z * n_z dS` `[m^3]`.
    pub displaced_volume: f64,
    /// Displaced water mass `rho * V` `[kg]`.
    pub displaced_mass: f64,
    /// Center of buoyancy `(x_B, y_B, z_B)` `[m]`.
    pub center_of_buoyancy: [f64; 3],
    /// Waterplane area `A_wp = -int_{S_w} n_z dS` `[m^2]`.
    pub waterplane_area: f64,
    /// Center of flotation `(x_f, y_f)` on the waterplane `[m]`.
    pub center_of_flotation: [f64; 2],
    /// Transverse metacentric radius `BM_T = I_xx,f / V` `[m]`.
    pub bm_transverse: f64,
    /// Longitudinal metacentric radius `BM_L = I_yy,f / V` `[m]`.
    pub bm_longitudinal: f64,
    /// Transverse metacentric height `GM_T = z_B + BM_T - z_G` `[m]`.
    pub gm_transverse: f64,
    /// Longitudinal metacentric height `GM_L = z_B + BM_L - z_G` `[m]`.
    pub gm_longitudinal: f64,
    /// Heave hydrostatic restoring stiffness `C_33 = rho * g * A_wp` `[N/m]`.
    pub c33: f64,
    /// Roll hydrostatic restoring stiffness `C_44` about `cog` `[N*m/rad]`.
    pub c44: f64,
    /// Pitch hydrostatic restoring stiffness `C_55` about `cog` `[N*m/rad]`.
    pub c55: f64,
    /// 6x6 symmetric hydrostatic restoring stiffness matrix about `cog`
    /// (`DOFs: surge, sway, heave, roll, pitch, yaw`).
    pub restoring_6x6: [[f64; 6]; 6],
}

/// Compute exact Gauss-theorem hydrostatics on a wetted panel mesh (`z <= 0`).
pub fn compute_hydrostatics(wetted: &WettedMesh, cog: [f64; 3], rho: f64, g: f64) -> HydrostaticsResult {
    let mut vol = 0.0;
    let mut mx = 0.0;
    let mut my = 0.0;
    let mut mz = 0.0;
    let mut awp = 0.0;
    let mut ax = 0.0;
    let mut ay = 0.0;
    let mut ixx_o = 0.0;
    let mut iyy_o = 0.0;
    let mut ixy_o = 0.0;

    for p in &wetted.panels {
        let nz = p.normal[2];
        for &(lam, w) in &TRI_DUNAVANT_7 {
            let da = w * p.area;
            let x = lam[0] * p.a[0] + lam[1] * p.b[0] + lam[2] * p.c[0];
            let y = lam[0] * p.a[1] + lam[1] * p.b[1] + lam[2] * p.c[1];
            let z = lam[0] * p.a[2] + lam[1] * p.b[2] + lam[2] * p.c[2];

            // Divergence of (0,0,z)=1, (0,0,xz)=x, (0,0,yz)=y, (0,0,z^2/2)=z; cap at z=0 vanishes.
            let znz_da = z * nz * da;
            vol += znz_da;
            mx += x * znz_da;
            my += y * znz_da;
            mz += 0.5 * z * znz_da;

            // Divergence of (0,0,f(x,y)) = 0 => int_{S_wp} f(x,y) dA = -int_{S_w} f(x,y) * n_z dS.
            let m_nz_da = -nz * da;
            awp += m_nz_da;
            ax += x * m_nz_da;
            ay += y * m_nz_da;
            ixx_o += y * y * m_nz_da;
            iyy_o += x * x * m_nz_da;
            ixy_o += x * y * m_nz_da;
        }
    }

    let vol_safe = vol.max(1e-18);
    let xb = mx / vol_safe;
    let yb = my / vol_safe;
    let zb = mz / vol_safe;

    let awp_pos = awp.max(0.0);
    let (xf, yf) = if awp_pos > 1e-15 { (ax / awp_pos, ay / awp_pos) } else { (0.0, 0.0) };

    // Centroidal waterplane second moments about center of flotation (x_f, y_f) for BM_T, BM_L
    let ixx_cf = (ixx_o - awp_pos * yf * yf).max(0.0);
    let iyy_cf = (iyy_o - awp_pos * xf * xf).max(0.0);
    let bm_t = ixx_cf / vol_safe;
    let bm_l = iyy_cf / vol_safe;
    let gm_t = zb + bm_t - cog[2];
    let gm_l = zb + bm_l - cog[2];

    // Stiffness matrix about reference CoG (parallel-axis shifted to (cog[0], cog[1]))
    let ixx_g = ixx_o - 2.0 * cog[1] * ay + cog[1] * cog[1] * awp_pos;
    let iyy_g = iyy_o - 2.0 * cog[0] * ax + cog[0] * cog[0] * awp_pos;
    let ixy_g = ixy_o - cog[0] * ay - cog[1] * ax + cog[0] * cog[1] * awp_pos;

    let rg = rho * g;
    let c33 = rg * awp_pos;
    let c34 = rg * (ay - cog[1] * awp_pos);
    let c35 = -rg * (ax - cog[0] * awp_pos);
    let c44 = rg * (ixx_g + vol * (zb - cog[2]));
    let c55 = rg * (iyy_g + vol * (zb - cog[2]));
    let c45 = -rg * ixy_g;

    let mut restoring_6x6 = [[0.0; 6]; 6];
    restoring_6x6[2][2] = c33;
    restoring_6x6[2][3] = c34;
    restoring_6x6[3][2] = c34;
    restoring_6x6[2][4] = c35;
    restoring_6x6[4][2] = c35;
    restoring_6x6[3][3] = c44;
    restoring_6x6[4][4] = c55;
    restoring_6x6[3][4] = c45;
    restoring_6x6[4][3] = c45;
    restoring_6x6[3][5] = -rg * vol * (xb - cog[0]);
    restoring_6x6[4][5] = -rg * vol * (yb - cog[1]);

    HydrostaticsResult {
        displaced_volume: vol,
        displaced_mass: rho * vol,
        center_of_buoyancy: [xb, yb, zb],
        waterplane_area: awp_pos,
        center_of_flotation: [xf, yf],
        bm_transverse: bm_t,
        bm_longitudinal: bm_l,
        gm_transverse: gm_t,
        gm_longitudinal: gm_l,
        c33,
        c44,
        c55,
        restoring_6x6,
    }
}

/// Righting-arm point along a static heel curve.
#[derive(Clone, Copy, Debug)]
pub struct RightingArmPoint {
    pub heel_deg: f64,
    pub heave_sinkage_m: f64,
    pub cob_y_m: f64,
    pub gz_m: f64,
    pub volume_m3: f64,
}

/// Evaluate large-angle righting lever `GZ(phi)` at constant displacement on a **closed** hull
/// mesh (`closed_hull` extends both below `z = 0` and above into freeboard/deck).
/// For each heel angle about `+x` through `cog`, vertical sinkage `dz` is solved by bisection so
/// the submerged volume equals the upright displaced volume.
pub fn righting_curve_gz(
    closed_hull: &WettedMesh,
    cog: [f64; 3],
    heel_angles_deg: &[f64],
    rho: f64,
    g: f64,
) -> Vec<RightingArmPoint> {
    let upright = closed_hull.clip_below_waterplane();
    let v0 = compute_hydrostatics(&upright, cog, rho, g).displaced_volume;
    let (z_min, z_max) = closed_hull.panels.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| {
        let p_lo = p.a[2].min(p.b[2]).min(p.c[2]);
        let p_hi = p.a[2].max(p.b[2]).max(p.c[2]);
        (lo.min(p_lo), hi.max(p_hi))
    });
    let span = (z_max - z_min).max(1.0);

    heel_angles_deg
        .iter()
        .map(|&deg| {
            let phi = deg.to_radians();
            // Positive sinkage dz shifts hull upward (+z => smaller volume) or downward (-z => larger volume).
            let eval_at_dz = |dz: f64| -> (f64, [f64; 3]) {
                let wet = closed_hull.rotated_roll_shifted(cog, phi, dz).clip_below_waterplane();
                if wet.panels.is_empty() {
                    return (0.0, [cog[0], cog[1], cog[2]]);
                }
                let h = compute_hydrostatics(&wet, cog, rho, g);
                (h.displaced_volume, h.center_of_buoyancy)
            };
            let mut lo = -2.0 * span; // deep submergence -> larger volume
            let mut hi = 2.0 * span; // raised high -> smaller volume
            for _ in 0..42 {
                let mid = 0.5 * (lo + hi);
                let (v_mid, _) = eval_at_dz(mid);
                if v_mid > v0 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let dz_eq = 0.5 * (lo + hi);
            let (v_eq, cob) = eval_at_dz(dz_eq);
            // Under right-handed roll +phi around +x, stable body shifts CoB toward -y (so -(y_B - y_G) > 0).
            let gz = -(cob[1] - cog[1]);
            RightingArmPoint { heel_deg: deg, heave_sinkage_m: dz_eq, cob_y_m: cob[1], gz_m: gz, volume_m3: v_eq }
        })
        .collect()
}

/// Configuration for the 3D Panel BEM frequency sweep.
#[derive(Clone, Debug)]
pub struct BemConfig {
    /// Water density `[kg/m^3]` (default 1025).
    pub rho: f64,
    /// Gravitational acceleration `[m/s^2]` (default 9.80665).
    pub g: f64,
    /// Include calm free surface at `z = 0` (`false` solves unbounded infinite-fluid added mass).
    pub free_surface: bool,
    /// Reference point for moments and generalized normals `(n_4, n_5, n_6) = (x - x_ref) x n` `[m]`.
    pub ref_point: [f64; 3],
    /// Incident wave propagation heading from `+x` toward `+y` `[rad]`.
    pub wave_heading_rad: f64,
    /// 6x6 rigid-body mass/inertia matrix about `ref_point` `[kg, kg*m, kg*m^2]`.
    pub mass_6x6: [[f64; 6]; 6],
    /// Optional 6x6 hydrostatic stiffness override (`None` computes it from `compute_hydrostatics`).
    pub restoring_6x6: Option<[[f64; 6]; 6]>,
    /// Linear mooring / PTO external stiffness matrix `K_ext` `[N/m, N*m/rad]`.
    pub external_stiffness_6x6: [[f64; 6]; 6],
    /// Linear viscous / PTO external damping matrix `B_ext` `[N*s/m, N*m*s/rad]`.
    pub external_damping_6x6: [[f64; 6]; 6],
    /// Angular frequencies `[rad/s]` (`0.0` solves zero-frequency rigid-lid limit; `f64::INFINITY`
    /// solves infinite-frequency free-surface limit `phi = 0` on `z = 0`).
    pub omegas: Vec<f64>,
    /// Number of azimuthal angles for far-field Kochin mean drift integration (default 72).
    pub n_kochin_angles: usize,
}

impl Default for BemConfig {
    fn default() -> Self {
        Self {
            rho: RHO_SEA_DEFAULT,
            g: GRAVITY_DEFAULT,
            free_surface: true,
            ref_point: [0.0; 3],
            wave_heading_rad: 0.0,
            mass_6x6: [[0.0; 6]; 6],
            restoring_6x6: None,
            external_stiffness_6x6: [[0.0; 6]; 6],
            external_damping_6x6: [[0.0; 6]; 6],
            omegas: vec![0.4, 0.8, 1.2, 1.6],
            n_kochin_angles: 72,
        }
    }
}

/// Hydrodynamic results at one frequency `omega`.
#[derive(Clone, Debug)]
pub struct BemFreqPoint {
    pub omega: f64,
    pub wavenumber: f64,
    pub added_mass: [[f64; 6]; 6],
    pub damping: [[f64; 6]; 6],
    /// Wave excitation force/moment per unit wave amplitude `[N/m, N*m/m]` via Haskind identity.
    pub excitation_haskind: [Complex64; 6],
    /// Wave excitation force/moment per unit wave amplitude `[N/m, N*m/m]` via direct `phi_0 + phi_7`.
    pub excitation_direct: [Complex64; 6],
    /// 6-DOF complex Response Amplitude Operator `xi / A` (`[m/m, rad/m]`).
    pub rao: [Complex64; 6],
    /// Mean second-order wave drift force/yaw moment `(F_x, F_y, M_z)` per unit `A^2`
    /// (`[N/m^2, N/m^2, N*m/m^2]`), free-floating RAO response included.
    pub mean_drift_surge_sway_yaw: [f64; 3],
    /// Mean second-order wave drift force/yaw moment on the fixed body (`xi = 0`) per unit `A^2`.
    pub mean_drift_fixed_surge_sway_yaw: [f64; 3],
}

/// Full 3D Panel BEM output across all requested frequencies.
#[derive(Clone, Debug)]
pub struct BemResult {
    pub hydrostatics: HydrostaticsResult,
    pub points: Vec<BemFreqPoint>,
}

/// Solve the 3D linear potential-flow BEM across all frequencies in `cfg.omegas`.
///
/// Automatically appends overdetermined CHIEF interior-point equations at finite free-surface
/// frequencies with `nu * R_wp > 1.8` (`R_wp = sqrt(A_wp / pi)`) to suppress spurious irregular
/// frequencies.
pub fn solve_bem(mesh: &WettedMesh, cfg: &BemConfig) -> BemResult {
    solve_bem_with_lid_mode(mesh, cfg, None)
}

/// Solve the 3D linear potential-flow BEM with explicit control over CHIEF interior-lid
/// irregular-frequency suppression (`use_lid = true` enables it at all finite wave frequencies
/// `nu > 0`; `use_lid = false` solves the plain `N x N` BIE via LU).
pub fn solve_bem_with_lid(mesh: &WettedMesh, cfg: &BemConfig, use_lid: bool) -> BemResult {
    solve_bem_with_lid_mode(mesh, cfg, Some(use_lid))
}

const IRREGULAR_FREQ_K_RWP_THRESHOLD: f64 = 1.8;

fn solve_bem_with_lid_mode(mesh: &WettedMesh, cfg: &BemConfig, lid_override: Option<bool>) -> BemResult {
    let n = mesh.panels.len();
    assert!(n > 0, "BEM mesh must contain at least one panel");
    let hydro = compute_hydrostatics(mesh, cfg.ref_point, cfg.rho, cfg.g);
    let c_hs = cfg.restoring_6x6.unwrap_or(hydro.restoring_6x6);
    let r_wp = (hydro.waterplane_area / PI).max(0.0).sqrt();

    let need_chief = cfg.free_surface
        && cfg.omegas.iter().any(|&w| {
            let finite_wave = w.is_finite() && w.abs() > 1e-9 && w < 1e6;
            if !finite_wave {
                return false;
            }
            let nu = w * w / cfg.g;
            lid_override.unwrap_or(nu * r_wp > IRREGULAR_FREQ_K_RWP_THRESHOLD)
        });

    // Precompute generalized normal matrix N_6[j][k] (j in 0..N, k in 0..6)
    let mut gen_n = vec![[0.0_f64; 6]; n];
    for (j, p) in mesh.panels.iter().enumerate() {
        let rx = p.center[0] - cfg.ref_point[0];
        let ry = p.center[1] - cfg.ref_point[1];
        let rz = p.center[2] - cfg.ref_point[2];
        gen_n[j] = [
            p.normal[0],
            p.normal[1],
            p.normal[2],
            ry * p.normal[2] - rz * p.normal[1],
            rz * p.normal[0] - rx * p.normal[2],
            rx * p.normal[1] - ry * p.normal[0],
        ];
    }

    // Build real Rankine single- and double-layer influence matrices in parallel over rows.
    // For infinite-fluid unbounded solve, only raw Rankine `1/r` is used.
    // For free-surface solve, precompute `S^+ = S_0 + S_img`, `D^+ = D_0 + D_img`, and
    // `S^- = S_0 - S_img`, `D^- = D_0 - D_img`.
    let row_blocks: Vec<RowRankine> = (0..n)
        .into_par_iter()
        .map(|i| {
            let xi = mesh.panels[i].center;
            let mut s_plus = vec![0.0; n];
            let mut d_plus = vec![0.0; n];
            let mut s_minus = vec![0.0; n];
            let mut d_minus = vec![0.0; n];
            d_plus[i] = 2.0 * PI;
            d_minus[i] = 2.0 * PI;

            for (j, pj) in mesh.panels.iter().enumerate() {
                let (sl, dl) = rankine_tri_analytic(xi, pj);
                if cfg.free_surface {
                    let mirror = mirror_panel(pj);
                    let (sl_m, dl_m) = rankine_tri_analytic(xi, &mirror);
                    s_plus[j] = sl + sl_m;
                    d_plus[j] -= dl + dl_m;
                    s_minus[j] = sl - sl_m;
                    d_minus[j] -= dl - dl_m;
                } else {
                    s_plus[j] = sl;
                    d_plus[j] -= dl;
                }
            }
            RowRankine { s_plus, d_plus, s_minus, d_minus }
        })
        .collect();

    let chief_rows: Vec<ChiefRow> =
        if need_chief { build_chief_rows(mesh, &hydro) } else { Vec::new() };

    // Effective mass matrix fallback if caller passed zero mass (uses displaced mass so free RAO is nonsingular).
    let mut eff_mass = cfg.mass_6x6;
    let total_m: f64 = (0..3).map(|k| eff_mass[k][k]).sum();
    if total_m <= 0.0 {
        let md = hydro.displaced_mass;
        eff_mass[0][0] = md;
        eff_mass[1][1] = md;
        eff_mass[2][2] = md;
        let i_fallback = md * (hydro.bm_transverse.abs() + 1.0);
        eff_mass[3][3] = i_fallback;
        eff_mass[4][4] = i_fallback;
        eff_mass[5][5] = i_fallback;
    }

    let cos_b = cfg.wave_heading_rad.cos();
    let sin_b = cfg.wave_heading_rad.sin();

    let mut points = Vec::with_capacity(cfg.omegas.len());
    for &omega in &cfg.omegas {
        let is_inf = !cfg.free_surface || !omega.is_finite() || omega >= 1e6;
        let is_zero = cfg.free_surface && omega.abs() <= 1e-9;
        let nu = if cfg.free_surface && !is_inf && !is_zero { omega * omega / cfg.g } else { 0.0 };
        let use_chief = nu > 0.0
            && !chief_rows.is_empty()
            && lid_override.unwrap_or(nu * r_wp > IRREGULAR_FREQ_K_RWP_THRESHOLD);

        // Incident wave potential and normal derivative at panel centers (`A = 1 m`)
        let mut phi0 = vec![Complex64::new(0.0, 0.0); n];
        let mut dphi0_dn = vec![Complex64::new(0.0, 0.0); n];
        if cfg.free_surface && nu > 0.0 {
            let amp_factor = Complex64::new(0.0, cfg.g / omega);
            for (j, p) in mesh.panels.iter().enumerate() {
                let phase = -nu * (p.center[0] * cos_b + p.center[1] * sin_b);
                let exp_term = (nu * p.center[2]).exp() * Complex64::from_polar(1.0, phase);
                let val = amp_factor * exp_term;
                phi0[j] = val;
                let grad_dot_n = Complex64::new(nu * p.normal[2], -nu * (cos_b * p.normal[0] + sin_b * p.normal[1]));
                dphi0_dn[j] = grad_dot_n * val;
            }
        }

        // Assemble complex S and D matrices
        let (s_mat, d_mat) = if !cfg.free_surface || is_zero {
            (assemble_real_to_complex(&row_blocks, |r| &r.s_plus), assemble_real_to_complex(&row_blocks, |r| &r.d_plus))
        } else if is_inf {
            (
                assemble_real_to_complex(&row_blocks, |r| &r.s_minus),
                assemble_real_to_complex(&row_blocks, |r| &r.d_minus),
            )
        } else {
            assemble_wave_matrices(mesh, &row_blocks, nu)
        };

        // Right-hand sides: -S * [n_1..6, -dphi0/dn]
        let mut vn = Mat::<Complex64>::zeros(n, 7);
        for j in 0..n {
            for k in 0..6 {
                vn[(j, k)] = Complex64::new(gen_n[j][k], 0.0);
            }
            vn[(j, 6)] = -dphi0_dn[j];
        }
        let sol = if use_chief {
            let m = chief_rows.len();
            let mut d_aug = Mat::<Complex64>::zeros(n + m, n);
            let mut rhs_aug = Mat::<Complex64>::zeros(n + m, 7);
            for i in 0..n {
                for j in 0..n {
                    d_aug[(i, j)] = d_mat[(i, j)];
                }
                for col in 0..7 {
                    let mut acc = Complex64::new(0.0, 0.0);
                    for j in 0..n {
                        acc -= s_mat[(i, j)] * vn[(j, col)];
                    }
                    rhs_aug[(i, col)] = acc;
                }
            }
            let chief_wave: Vec<(Vec<Complex64>, Vec<Complex64>)> = chief_rows
                .par_iter()
                .map(|cr| {
                    let mut sw = Vec::with_capacity(n);
                    let mut dw = Vec::with_capacity(n);
                    for (j, pj) in mesh.panels.iter().enumerate() {
                        let (gw_a, gn_a) = wave_panel_integral(cr.pt, pj, nu);
                        sw.push(Complex64::new(cr.s_plus[j], 0.0) + gw_a);
                        dw.push(Complex64::new(cr.d_plus[j], 0.0) - gn_a);
                    }
                    (sw, dw)
                })
                .collect();
            for (r_idx, (sw, dw)) in chief_wave.iter().enumerate() {
                let row = n + r_idx;
                for j in 0..n {
                    d_aug[(row, j)] = dw[j];
                }
                for col in 0..7 {
                    let mut acc = Complex64::new(0.0, 0.0);
                    for j in 0..n {
                        acc -= sw[j] * vn[(j, col)];
                    }
                    rhs_aug[(row, col)] = acc;
                }
            }
            let qr = d_aug.col_piv_qr();
            SolveLstsq::solve_lstsq(&qr, &rhs_aug)
        } else {
            let mut rhs = Mat::<Complex64>::zeros(n, 7);
            for i in 0..n {
                for col in 0..7 {
                    let mut acc = Complex64::new(0.0, 0.0);
                    for j in 0..n {
                        acc -= s_mat[(i, j)] * vn[(j, col)];
                    }
                    rhs[(i, col)] = acc;
                }
            }
            let lu = d_mat.partial_piv_lu();
            Solve::solve(&lu, &rhs)
        };

        // Added mass & radiation damping
        let mut added_mass = [[0.0_f64; 6]; 6];
        let mut damping = [[0.0_f64; 6]; 6];
        for j_dof in 0..6 {
            for k_dof in 0..6 {
                let mut integral = Complex64::new(0.0, 0.0);
                for p_idx in 0..n {
                    let w = gen_n[p_idx][j_dof] * mesh.panels[p_idx].area;
                    integral += sol[(p_idx, k_dof)] * w;
                }
                added_mass[j_dof][k_dof] = -cfg.rho * integral.re;
                if cfg.free_surface && omega.is_finite() && omega > 0.0 {
                    damping[j_dof][k_dof] = omega * cfg.rho * integral.im;
                }
            }
        }

        // Excitation via Haskind & direct pressure integration
        let mut exc_haskind = [Complex64::new(0.0, 0.0); 6];
        let mut exc_direct = [Complex64::new(0.0, 0.0); 6];
        if cfg.free_surface && nu > 0.0 {
            let iw_rho = Complex64::new(0.0, omega * cfg.rho);
            for k_dof in 0..6 {
                let mut ih = Complex64::new(0.0, 0.0);
                let mut id = Complex64::new(0.0, 0.0);
                for p_idx in 0..n {
                    let area = mesh.panels[p_idx].area;
                    let nk = gen_n[p_idx][k_dof];
                    let phi_k = sol[(p_idx, k_dof)];
                    let phi_7 = sol[(p_idx, 6)];
                    ih += (phi0[p_idx] * nk - phi_k * dphi0_dn[p_idx]) * area;
                    id += (phi0[p_idx] + phi_7) * nk * area;
                }
                exc_haskind[k_dof] = iw_rho * ih;
                exc_direct[k_dof] = iw_rho * id;
            }
        }

        // Solve 6x6 RAO: [-omega^2 (M + A) + i omega (B + B_ext) + (C_hs + K_ext)] * xi = X
        let mut rao = [Complex64::new(0.0, 0.0); 6];
        if cfg.free_surface && nu > 0.0 {
            let mut dyn_mat = Mat::<Complex64>::zeros(6, 6);
            let mut rhs_rao = Mat::<Complex64>::zeros(6, 1);
            for j in 0..6 {
                rhs_rao[(j, 0)] = exc_haskind[j];
                for k in 0..6 {
                    let stiff = c_hs[j][k] + cfg.external_stiffness_6x6[j][k];
                    let mass = eff_mass[j][k] + added_mass[j][k];
                    let damp = damping[j][k] + cfg.external_damping_6x6[j][k];
                    dyn_mat[(j, k)] = Complex64::new(stiff - omega * omega * mass, omega * damp);
                }
            }
            let rao_sol = Solve::solve(&dyn_mat.partial_piv_lu(), &rhs_rao);
            for j in 0..6 {
                rao[j] = rao_sol[(j, 0)];
            }
        }

        // Far-field Kochin mean drift for fixed body and free-floating RAO body
        let mut drift_fixed = [0.0; 3];
        let mut drift_free = [0.0; 3];
        if cfg.free_surface && nu > 0.0 {
            drift_fixed = kochin_mean_drift(
                mesh,
                &cfg.ref_point,
                nu,
                cfg.rho,
                omega,
                cfg.wave_heading_rad,
                cfg.n_kochin_angles.max(36),
                &|p_idx| (-dphi0_dn[p_idx], sol[(p_idx, 6)]),
                0.0,
            );
            // Power absorbed in external damping: P_abs = 0.5 * omega^2 * Re(xi* B_ext xi)
            let mut p_abs = 0.0;
            for j in 0..6 {
                for k in 0..6 {
                    p_abs += 0.5
                        * omega
                        * omega
                        * (rao[j].conj() * Complex64::new(cfg.external_damping_6x6[j][k], 0.0) * rao[k]).re;
                }
            }
            let iw = Complex64::new(0.0, omega);
            drift_free = kochin_mean_drift(
                mesh,
                &cfg.ref_point,
                nu,
                cfg.rho,
                omega,
                cfg.wave_heading_rad,
                cfg.n_kochin_angles.max(36),
                &|p_idx| {
                    let mut dphi_tot = -dphi0_dn[p_idx];
                    let mut phi_tot = sol[(p_idx, 6)];
                    for k in 0..6 {
                        let factor = iw * rao[k];
                        dphi_tot += factor * gen_n[p_idx][k];
                        phi_tot += factor * sol[(p_idx, k)];
                    }
                    (dphi_tot, phi_tot)
                },
                p_abs,
            );
        }

        points.push(BemFreqPoint {
            omega,
            wavenumber: nu,
            added_mass,
            damping,
            excitation_haskind: exc_haskind,
            excitation_direct: exc_direct,
            rao,
            mean_drift_surge_sway_yaw: drift_free,
            mean_drift_fixed_surge_sway_yaw: drift_fixed,
        });
    }

    BemResult { hydrostatics: hydro, points }
}

/// Construct Newman difference-frequency QTF matrices `[M_s x M_s]` from diagonal mean-drift
/// coefficients `D(omega_m)` using both the arithmetic average `0.5 * (D_m + D_n)` and the
/// sign-preserving geometric mean (Standing–Brendling–Wilson) `sgn(D_m)*sqrt(|D_m*D_n|)` when
/// signs agree (else `0`).
pub fn newman_qtf_slow_drift(diag_drift: &[f64]) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let m = diag_drift.len();
    let mut arith = vec![vec![0.0; m]; m];
    let mut geom = vec![vec![0.0; m]; m];
    for i in 0..m {
        for j in 0..m {
            let di = diag_drift[i];
            let dj = diag_drift[j];
            arith[i][j] = 0.5 * (di + dj);
            if di * dj > 0.0 {
                geom[i][j] = di.signum() * (di.abs() * dj.abs()).sqrt();
            }
        }
    }
    (arith, geom)
}

/// Morison force per unit length `[N/m]` acting on a slender cylindrical member with unit axis
/// vector `axis_unit`:
/// `f = 0.5 * rho * C_D * D * |u_rel_perp| * u_rel_perp + rho * A_cs * (a_fluid_perp + C_a * (a_fluid_perp - a_body_perp))`
/// where `A_cs = pi * D^2 / 4`, `C_m = 1 + C_a` (with `ca = cm - 1`), and subscript `perp` denotes
/// projection perpendicular to `axis_unit`.
pub fn morison_cylinder_force_per_length(
    rho: f64,
    cd: f64,
    cm: f64,
    diameter: f64,
    axis_unit: [f64; 3],
    u_fluid: [f64; 3],
    du_fluid_dt: [f64; 3],
    u_body: [f64; 3],
    du_body_dt: [f64; 3],
) -> [f64; 3] {
    let u_rel = [u_fluid[0] - u_body[0], u_fluid[1] - u_body[1], u_fluid[2] - u_body[2]];
    let u_perp = perp_to_axis(u_rel, axis_unit);
    let u_mag = norm3(u_perp);

    let af_perp = perp_to_axis(du_fluid_dt, axis_unit);
    let ab_perp = perp_to_axis(du_body_dt, axis_unit);
    let area = 0.25 * PI * diameter * diameter;
    let ca = cm - 1.0;

    let drag_coef = 0.5 * rho * cd * diameter * u_mag;
    let mut f = [0.0; 3];
    for k in 0..3 {
        f[k] = drag_coef * u_perp[k] + rho * area * (af_perp[k] + ca * (af_perp[k] - ab_perp[k]));
    }
    f
}

/// Solution of an inextensible quasi-static catenary mooring line with optional seabed touchdown.
#[derive(Clone, Copy, Debug)]
pub struct CatenarySolution {
    /// Horizontal tension component `F_H` `[N]` (constant along the suspended line).
    pub horizontal_tension: f64,
    /// Vertical tension component at the fairlead `F_V` `[N]`.
    pub vertical_tension_fairlead: f64,
    /// Total fairlead tension `sqrt(F_H^2 + F_V^2)` `[N]`.
    pub total_tension_fairlead: f64,
    /// Vertical tension at the anchor `[N]` (`0` when part of line rests on the seabed).
    pub vertical_tension_anchor: f64,
    /// Length of line suspended in water `[m]`.
    pub suspended_length: f64,
    /// Length of line resting on the seabed `[m]`.
    pub laid_length_on_seabed: f64,
    /// True if seabed uplift force acts at the anchor (`laid_length_on_seabed == 0`).
    pub anchor_uplift: bool,
}

/// Solve the 3D inextensible quasi-static catenary equation from fixed `anchor` to `fairlead`
/// for unstretched line length `line_length` `[m]`, submerged weight per unit length `w_sub`
/// `[N/m]`, and horizontal seabed elevation `seabed_z` `[m]`.
pub fn solve_catenary_mooring(
    anchor: [f64; 3],
    fairlead: [f64; 3],
    line_length: f64,
    w_sub: f64,
    seabed_z: f64,
) -> Result<CatenarySolution, String> {
    if line_length <= 0.0 || w_sub <= 0.0 {
        return Err("catenary line_length and submerged weight w_sub must be positive".into());
    }
    let dx = fairlead[0] - anchor[0];
    let dy = fairlead[1] - anchor[1];
    let x_span = (dx * dx + dy * dy).sqrt();
    let z_anchor = (anchor[2] - seabed_z).max(0.0);
    let h = fairlead[2] - anchor[2];
    if h < 0.0 {
        return Err("fairlead elevation must be at or above anchor elevation".into());
    }
    let chord = (x_span * x_span + h * h).sqrt();
    if chord > line_length * (1.0 + 1e-12) {
        return Err(format!(
            "anchor-to-fairlead chord ({chord:.3} m) exceeds inextensible line length ({line_length:.3} m)"
        ));
    }
    if x_span <= 1e-12 {
        // Pure vertical slack/hang
        let s_susp = h.min(line_length);
        let laid = (line_length - s_susp).max(0.0);
        let fv = w_sub * s_susp;
        return Ok(CatenarySolution {
            horizontal_tension: 0.0,
            vertical_tension_fairlead: fv,
            total_tension_fairlead: fv,
            vertical_tension_anchor: if laid > 1e-9 { 0.0 } else { (fv - w_sub * line_length).max(0.0) },
            suspended_length: s_susp,
            laid_length_on_seabed: laid,
            anchor_uplift: laid <= 1e-9,
        });
    }

    // First check whether the anchor can rest horizontally on the seabed (`z_anchor == 0` and grounded residual):
    // Grounded equation with parameter `a = F_H / w_sub`:
    //   s_susp(a) = sqrt(h^2 + 2*a*h),  x_hang(a) = a * acosh(1 + h/a)
    //   resid_grounded(a) = x_span - ((line_length - s_susp(a)) + x_hang(a)) = 0
    if z_anchor <= 1e-6 && line_length > h {
        let a_liftoff = (line_length * line_length - h * h) / (2.0 * h.max(1e-12));
        let resid_grounded = |a: f64| -> f64 {
            if a <= 1e-12 {
                return x_span - (line_length - h);
            }
            let s_susp = (h * h + 2.0 * a * h).sqrt();
            let x_hang = a * (1.0 + h / a).acosh();
            x_span - (line_length - s_susp + x_hang)
        };
        let r_zero = resid_grounded(0.0);
        if r_zero <= 0.0 {
            // Very slack: hangs nearly straight vertically (`F_H = 0`)
            let fv = w_sub * h;
            return Ok(CatenarySolution {
                horizontal_tension: 0.0,
                vertical_tension_fairlead: fv,
                total_tension_fairlead: fv,
                vertical_tension_anchor: 0.0,
                suspended_length: h,
                laid_length_on_seabed: line_length - h,
                anchor_uplift: false,
            });
        }
        if resid_grounded(a_liftoff) <= 0.0 {
            // Monotonically decreasing root in `[0, a_liftoff]`
            let mut lo = 0.0;
            let mut hi = a_liftoff;
            for _ in 0..80 {
                let mid = 0.5 * (lo + hi);
                if resid_grounded(mid) > 0.0 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let a = 0.5 * (lo + hi);
            let s_susp = (h * h + 2.0 * a * h).sqrt();
            let laid = (line_length - s_susp).max(0.0);
            let fh = w_sub * a;
            let fv = w_sub * s_susp;
            return Ok(CatenarySolution {
                horizontal_tension: fh,
                vertical_tension_fairlead: fv,
                total_tension_fairlead: (fh * fh + fv * fv).sqrt(),
                vertical_tension_anchor: 0.0,
                suspended_length: s_susp,
                laid_length_on_seabed: laid,
                anchor_uplift: false,
            });
        }
    }

    // Fully lifted off seabed (`s_susp == line_length`):
    // Exact inextensible catenary identity (Faltinsen 1990 / Jonkman 2009):
    //   sqrt(L^2 - h^2) = 2 * a * sinh(x_span / (2*a))
    // Solve `f(a) = 2 * a * sinh(x_span / (2*a)) - sqrt(L^2 - h^2) = 0`, which decreases with `a`.
    let rhs_s = (line_length * line_length - h * h).max(0.0).sqrt();
    if (rhs_s - x_span).abs() <= 1e-12 * line_length {
        return Err("catenary is taut straight line; infinite inextensible tension".into());
    }
    let f_lifted = |a: f64| -> f64 {
        let u = (x_span / (2.0 * a)).min(40.0);
        2.0 * a * u.sinh() - rhs_s
    };
    let mut lo = 1e-6 * x_span;
    while f_lifted(lo) <= 0.0 {
        lo *= 0.5;
        if lo < 1e-12 {
            break;
        }
    }
    let mut hi = 10.0 * line_length.max(1.0);
    while f_lifted(hi) > 0.0 && hi < 1e12 {
        hi *= 2.0;
    }
    for _ in 0..90 {
        let mid = 0.5 * (lo + hi);
        if f_lifted(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let a = 0.5 * (lo + hi);
    let fh = w_sub * a;
    // Center location along curve where dy/dx = 0: sinh(u) = sinh(x/(2a)), s_1, s_2 split symmetrically
    // Using exact catenary relation: y2 - y1 = h, x2 - x1 = x_span:
    // v_mid = w_sub * (L/2) at midpoint + w_sub * h * coth(x/(2a)) / 2 ...
    // Actually: L = a*(sinh(u2) - sinh(u1)), h = a*(cosh(u2) - cosh(u1)) with u2 - u1 = x_span / a!
    // Using hyperbolic sum-to-product: L = 2a sinh((u2-u1)/2) cosh((u1+u2)/2), h = 2a sinh((u2-u1)/2) sinh((u1+u2)/2)
    // => tanh((u1+u2)/2) = h / L!
    let half_diff = x_span / (2.0 * a);
    let half_sum = (h / line_length).clamp(-0.999999999999, 0.999999999999).atanh();
    let u1 = half_sum - half_diff;
    let u2 = half_sum + half_diff;
    let fv_fair = fh * u2.sinh();
    let fv_anch = fh * u1.sinh();
    Ok(CatenarySolution {
        horizontal_tension: fh,
        vertical_tension_fairlead: fv_fair,
        total_tension_fairlead: (fh * fh + fv_fair * fv_fair).sqrt(),
        vertical_tension_anchor: fv_anch,
        suspended_length: line_length,
        laid_length_on_seabed: 0.0,
        anchor_uplift: fv_anch > 1e-6,
    })
}

// ================================================================================================
// Internal Geometry, Wilton Rankine Integrals, Contour-Rotated Green Function, Kochin Drift
// ================================================================================================

struct RowRankine {
    s_plus: Vec<f64>,
    d_plus: Vec<f64>,
    s_minus: Vec<f64>,
    d_minus: Vec<f64>,
}

struct ChiefRow {
    pt: [f64; 3],
    s_plus: Vec<f64>,
    d_plus: Vec<f64>,
}

/// Mirror a wetted panel across the calm free surface `z = 0`, swapping `(b, c)` so the reflected
/// vertex winding matches the outward mirror normal `(n_x, n_y, -n_z)`.
#[inline]
fn mirror_panel(pj: &PanelTri) -> PanelTri {
    PanelTri {
        a: [pj.a[0], pj.a[1], -pj.a[2]],
        b: [pj.c[0], pj.c[1], -pj.c[2]],
        c: [pj.b[0], pj.b[1], -pj.b[2]],
        center: [pj.center[0], pj.center[1], -pj.center[2]],
        normal: [pj.normal[0], pj.normal[1], -pj.normal[2]],
        area: pj.area,
    }
}

/// Generate validated CHIEF interior points (Schenck 1968) strictly inside `S_w U S_w'`, including
/// waterplane points (`z = 0`) and shallow interior points (`z < 0`) across single- or multi-column
/// hulls. Membership is verified by the exact closed-surface Rankine solid angle `sum (dl + dl_m) = -4*pi`.
fn build_chief_rows(mesh: &WettedMesh, hydro: &HydrostaticsResult) -> Vec<ChiefRow> {
    let n = mesh.panels.len();
    let r_wp = (hydro.waterplane_area / PI).max(0.0).sqrt();
    if n == 0 || r_wp <= 1e-9 {
        return Vec::new();
    }
    let h_panel = (mesh.surface_area() / (n as f64)).max(1e-18).sqrt();
    let z_min = mesh.panels.iter().fold(0.0_f64, |acc, p| acc.min(p.center[2]));
    let draft = (-z_min).max(0.0);
    if draft <= 1e-9 {
        return Vec::new();
    }
    let z_sub = -0.10 * draft.min(r_wp);
    let [xf, yf] = hydro.center_of_flotation;
    let max_lid = (n / 8).clamp(4, 14);
    let min_panel_dist = 0.25 * h_panel;
    let min_panel_dist2 = min_panel_dist * min_panel_dist;
    let min_pt_sep = 0.25 * r_wp.min(4.0 * h_panel);
    let min_pt_sep2 = min_pt_sep * min_pt_sep;

    let mut cands: Vec<[f64; 3]> = Vec::new();
    cands.push([xf, yf, 0.0]);
    cands.push([xf, yf, z_sub]);
    for k in 0..5 {
        let th = 0.27 + 2.0 * PI * (k as f64) / 5.0;
        let z = if k % 2 == 0 { 0.0 } else { z_sub };
        cands.push([xf + 0.35 * r_wp * th.cos(), yf + 0.35 * r_wp * th.sin(), z]);
    }
    for k in 0..7 {
        let th = 0.71 + 2.0 * PI * (k as f64) / 7.0;
        let z = if k % 2 == 0 { 0.0 } else { z_sub };
        cands.push([xf + 0.65 * r_wp * th.cos(), yf + 0.65 * r_wp * th.sin(), z]);
    }
    // Also seed candidates inward from near-waterline panels so multi-column hulls (e.g. semi-subs)
    // receive interior points inside offset columns rather than only near the center of flotation.
    let stride = (n / 32).max(1);
    for pj in mesh.panels.iter().step_by(stride) {
        let z_hi = pj.a[2].max(pj.b[2]).max(pj.c[2]);
        if z_hi < -0.05 * draft {
            continue;
        }
        let nh = pj.normal[0].hypot(pj.normal[1]);
        if nh < 0.2 {
            continue;
        }
        let nx = pj.normal[0] / nh;
        let ny = pj.normal[1] / nh;
        for &step_f in &[0.5, 1.5] {
            let s = (step_f * h_panel).min(0.45 * r_wp);
            cands.push([pj.center[0] - s * nx, pj.center[1] - s * ny, 0.0]);
        }
    }

    let mut accepted: Vec<ChiefRow> = Vec::new();
    for pt in cands {
        if accepted.len() >= max_lid {
            break;
        }
        if accepted.iter().any(|cr| {
            let d = sub3(pt, cr.pt);
            dot3(d, d) < min_pt_sep2
        }) {
            continue;
        }
        let too_close = mesh.panels.iter().any(|pj| {
            let dc = sub3(pt, pj.center);
            let da = sub3(pt, pj.a);
            let db = sub3(pt, pj.b);
            let dd = sub3(pt, pj.c);
            dot3(dc, dc) < min_panel_dist2
                || dot3(da, da) < min_panel_dist2
                || dot3(db, db) < min_panel_dist2
                || dot3(dd, dd) < min_panel_dist2
        });
        if too_close {
            continue;
        }
        let mut s_plus = vec![0.0; n];
        let mut d_plus = vec![0.0; n];
        let mut solid_ang = 0.0;
        for (j, pj) in mesh.panels.iter().enumerate() {
            let (sl, dl) = rankine_tri_analytic(pt, pj);
            let mirror = mirror_panel(pj);
            let (sl_m, dl_m) = rankine_tri_analytic(pt, &mirror);
            s_plus[j] = sl + sl_m;
            d_plus[j] = -(dl + dl_m);
            solid_ang += dl + dl_m;
        }
        // Strictly inside closed surface S_w U S_w' iff total solid angle equals -4*pi.
        if (solid_ang + 4.0 * PI).abs() < 0.15 {
            accepted.push(ChiefRow { pt, s_plus, d_plus });
        }
    }
    accepted
}

fn assemble_real_to_complex(rows: &[RowRankine], pick: fn(&RowRankine) -> &[f64]) -> Mat<Complex64> {
    let n = rows.len();
    Mat::from_fn(n, n, |i, j| Complex64::new(pick(&rows[i])[j], 0.0))
}

/// Integrate the smooth free-surface wave Green function `G_wave` and its normal derivative
/// `nabla_xi G_wave . n_xi` over panel `pj`. Uses 7-point degree-5 Dunavant quadrature in the
/// near field (`dist(x, center_j) < 3 * sqrt(area_j)`) and panel midpoint in the far field.
#[inline]
fn wave_panel_integral(x: [f64; 3], pj: &PanelTri, nu: f64) -> (Complex64, Complex64) {
    let d = sub3(x, pj.center);
    if dot3(d, d) < 9.0 * pj.area {
        let mut gw_acc = Complex64::new(0.0, 0.0);
        let mut gn_acc = Complex64::new(0.0, 0.0);
        for &(lam, w) in &TRI_DUNAVANT_7 {
            let xq = [
                lam[0] * pj.a[0] + lam[1] * pj.b[0] + lam[2] * pj.c[0],
                lam[0] * pj.a[1] + lam[1] * pj.b[1] + lam[2] * pj.c[1],
                lam[0] * pj.a[2] + lam[1] * pj.b[2] + lam[2] * pj.c[2],
            ];
            let (gw, gn) = g_wave_and_grad_n(x, xq, pj.normal, nu);
            gw_acc += gw * w;
            gn_acc += gn * w;
        }
        (gw_acc * pj.area, gn_acc * pj.area)
    } else {
        let (gw, gn) = g_wave_and_grad_n(x, pj.center, pj.normal, nu);
        (gw * pj.area, gn * pj.area)
    }
}

fn assemble_wave_matrices(mesh: &WettedMesh, rows: &[RowRankine], nu: f64) -> (Mat<Complex64>, Mat<Complex64>) {
    let n = mesh.panels.len();
    let wave_rows: Vec<(Vec<Complex64>, Vec<Complex64>)> = (0..n)
        .into_par_iter()
        .map(|i| {
            let x = mesh.panels[i].center;
            let mut sw_row = Vec::with_capacity(n);
            let mut dw_row = Vec::with_capacity(n);
            for (j, pj) in mesh.panels.iter().enumerate() {
                let (gw_a, gn_a) = wave_panel_integral(x, pj, nu);
                sw_row.push(Complex64::new(rows[i].s_plus[j], 0.0) + gw_a);
                dw_row.push(Complex64::new(rows[i].d_plus[j], 0.0) - gn_a);
            }
            (sw_row, dw_row)
        })
        .collect();

    let s_mat = Mat::from_fn(n, n, |i, j| wave_rows[i].0[j]);
    let d_mat = Mat::from_fn(n, n, |i, j| wave_rows[i].1[j]);
    (s_mat, d_mat)
}

/// Exact analytical Hess–Smith / Newman (1986, *J. Eng. Math.* 20(2):113–126) flat-triangle
/// Rankine `1/r` source and normal-dipole (solid angle) integrals:
/// `(int_{tri} 1/|p - xi| dS_xi, int_{tri} (p - xi) . n / |p - xi|^3 dS_xi)`.
fn rankine_tri_analytic(p: [f64; 3], tri: &PanelTri) -> (f64, f64) {
    tri_rankine_exact(p, tri.a, tri.b, tri.c, tri.normal)
}

/// Exact analytical single- and double-layer Rankine potential integrals over a planar triangle
/// `(a, b, c)` with unit normal `n`:
/// - `sl = int_{tri} 1 / |x - xi| dS_xi`
/// - `dl = int_{tri} (x - xi) . n / |x - xi|^3 dS_xi = int_{tri} d(1/|x - xi|)/dn_xi dS_xi`
/// Using Hess–Smith / Wilton (1984) / Newman (1986) contour reduction. Exact even when `p` lies in the panel plane.
fn tri_rankine_exact(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3], n: [f64; 3]) -> (f64, f64) {
    let e_scale = norm3(sub3(b, a)).max(norm3(sub3(c, b))).max(norm3(sub3(a, c))).max(1e-12);
    let tol = 1e-13 * e_scale;
    let d_plane = dot3(sub3(p, a), n);
    let abs_d = d_plane.abs();
    let sgn_d = if d_plane > 0.0 { 1.0 } else { -1.0 };
    let verts = [a, b, c];
    let mut val_sl = 0.0;
    let mut val_dl = 0.0;

    for k in 0..3 {
        let v1 = sub3(verts[k], p);
        let v2 = sub3(verts[(k + 1) % 3], p);
        let edge = sub3(v2, v1);
        let elen = norm3(edge);
        if elen <= 1e-15 * e_scale {
            continue;
        }
        let inv_e = 1.0 / elen;
        let t_hat = [edge[0] * inv_e, edge[1] * inv_e, edge[2] * inv_e];
        let m_hat = cross3(t_hat, n);

        let p0 = dot3(v1, m_hat);
        let s1 = dot3(v1, t_hat);
        let s2 = dot3(v2, t_hat);
        let r1 = (dot3(v1, v1) + 1e-30).sqrt();
        let r2 = (dot3(v2, v2) + 1e-30).sqrt();
        let r0_sq = p0 * p0 + d_plane * d_plane;

        if p0.abs() > tol {
            let ln_term = if s1 >= 0.0 && s2 >= 0.0 {
                ((r2 + s2) / (r1 + s1).max(1e-30)).max(1e-30).ln()
            } else if s1 <= 0.0 && s2 <= 0.0 {
                ((r1 - s1) / (r2 - s2).max(1e-30)).max(1e-30).ln()
            } else {
                ((r2 + s2) * (r1 - s1) / r0_sq.max(1e-30)).max(1e-30).ln()
            };
            val_sl += p0 * ln_term;
        }
        if abs_d > tol {
            let t2 = (p0 * s2).atan2(r0_sq + abs_d * r2);
            let t1 = (p0 * s1).atan2(r0_sq + abs_d * r1);
            let dt = t2 - t1;
            val_sl -= abs_d * dt;
            val_dl += sgn_d * dt;
        }
    }
    (val_sl, val_dl)
}

/// Deep-water free-surface wave Green function `G_wave(x, xi; nu)` (`4*pi` normalization,
/// `e^{+i*omega*t}` outgoing wave convention) and its normal derivative wrt source `xi`,
/// `nabla_xi G_wave . n_xi`.
fn g_wave_and_grad_n(x: [f64; 3], xi: [f64; 3], n_xi: [f64; 3], nu: f64) -> (Complex64, Complex64) {
    let dx = x[0] - xi[0];
    let dy = x[1] - xi[1];
    let z_sum = x[2] + xi[2]; // <= 0
    let r = dx.hypot(dy);
    if nu <= 0.0 || (z_sum.abs() < 1e-12 && r < 1e-12) {
        return (Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0));
    }

    const ALPHA: f64 = 0.3;
    let mut i_sum = Complex64::new(0.0, 0.0);
    let mut dz_sum = Complex64::new(0.0, 0.0);
    let mut dr_sum = Complex64::new(0.0, 0.0);
    let slope_p = Complex64::new(1.0, ALPHA);
    let slope_m = Complex64::new(1.0, -ALPHA);

    for k in 0..12 {
        let theta = 0.25 * PI * (GL12_X[k] + 1.0);
        let ct = theta.cos();
        let wt = 0.25 * PI * GL12_W[k];

        let pp = Complex64::new(-nu * z_sum, -nu * r * ct);
        let pm = Complex64::new(-nu * z_sum, nu * r * ct);

        let mut ip = Complex64::new(0.0, 0.0);
        let mut im_acc = Complex64::new(0.0, 0.0);
        for l in 0..16 {
            let u = LAG16_U[l];
            let w_lag = LAG16_W[l];
            let phase = Complex64::from_polar(1.0, -ALPHA * u);
            let ew_p = slope_p * w_lag * phase;
            let ew_m = slope_m * w_lag * phase.conj();
            ip += ew_p / (slope_p * u - pp);
            im_acc += ew_m / (slope_m * u - pm);
        }
        let exp_neg_pm = (-pm.re).exp() * Complex64::from_polar(1.0, -pm.im);
        let im = im_acc - Complex64::new(0.0, 2.0 * PI) * exp_neg_pm;

        let dip = -Complex64::new(1.0, 0.0) / pp - ip;
        let dim = -Complex64::new(1.0, 0.0) / pm - im;

        let inv_pi = wt / PI;
        i_sum += (ip + im) * inv_pi;
        dz_sum += (dip + dim) * (-nu * inv_pi);
        dr_sum += (dip * Complex64::new(0.0, -nu * ct) + dim * Complex64::new(0.0, nu * ct)) * inv_pi;
    }

    let gw = 2.0 * nu * i_sum;
    let dgw_dz = 2.0 * nu * dz_sum;
    let dgw_dr = 2.0 * nu * dr_sum;
    let inv_r = if r > 1e-12 { 1.0 / r } else { 0.0 };
    // grad_xi R = -(x - xi)_horiz / R => dot product with n_xi
    let gx = -dgw_dr * dx * inv_r;
    let gy = -dgw_dr * dy * inv_r;
    let gz = dgw_dz;
    let grad_n = gx * n_xi[0] + gy * n_xi[1] + gz * n_xi[2];
    (gw, grad_n)
}

/// Maruo (1960) / Newman (1967) far-field Kochin mean drift force and yaw moment per unit `A^2`.
fn kochin_mean_drift(
    mesh: &WettedMesh,
    ref_pt: &[f64; 3],
    nu: f64,
    rho: f64,
    omega: f64,
    beta_rad: f64,
    n_angles: usize,
    panel_pot: &dyn Fn(usize) -> (Complex64, Complex64),
    p_abs: f64,
) -> [f64; 3] {
    let dth = 2.0 * PI / (n_angles as f64);
    let mut h_vals = Vec::with_capacity(n_angles);
    let mut dh_vals = Vec::with_capacity(n_angles);

    for m in 0..n_angles {
        let th = (m as f64) * dth;
        let (st, ct) = th.sin_cos();
        let mut h_th = Complex64::new(0.0, 0.0);
        let mut dh_th = Complex64::new(0.0, 0.0);

        for (j, p) in mesh.panels.iter().enumerate() {
            let (dphi_dn, phi) = panel_pot(j);
            let rx = p.center[0] - ref_pt[0];
            let ry = p.center[1] - ref_pt[1];
            let z = p.center[2];
            let phase = nu * (rx * ct + ry * st);
            let e = (nu * z).exp() * Complex64::from_polar(1.0, phase);
            let dphase_dth = nu * (-rx * st + ry * ct);
            let de_dth = Complex64::new(0.0, dphase_dth) * e;

            let factor_n = Complex64::new(nu * p.normal[2], nu * (ct * p.normal[0] + st * p.normal[1]));
            let dfactor_dth = Complex64::new(0.0, nu * (-st * p.normal[0] + ct * p.normal[1]));
            let de_dn = factor_n * e;
            let d2e_dndth = dfactor_dth * e + factor_n * de_dth;

            h_th += (dphi_dn * e - phi * de_dn) * p.area;
            dh_th += (dphi_dn * de_dth - phi * d2e_dndth) * p.area;
        }
        h_vals.push(h_th);
        dh_vals.push(dh_th);
    }

    let cos_b = beta_rad.cos();
    let sin_b = beta_rad.sin();
    let mut fx_int = 0.0;
    let mut fy_int = 0.0;
    let mut mz_int = 0.0;
    for m in 0..n_angles {
        let th = (m as f64) * dth;
        let mag2 = h_vals[m].norm_sqr();
        fx_int += mag2 * (cos_b - th.cos()) * dth;
        fy_int += mag2 * (sin_b - th.sin()) * dth;
        mz_int += (h_vals[m].conj() * dh_vals[m]).im * dth;
    }

    // Group velocity c_g = g / (2*omega) in deep water
    let cg = omega / (2.0 * nu);
    let abs_momentum = if cg > 0.0 { p_abs / cg } else { 0.0 };
    let pre = rho * nu * nu / (8.0 * PI);
    [pre * fx_int + abs_momentum * cos_b, pre * fy_int + abs_momentum * sin_b, (rho * nu / (8.0 * PI)) * mz_int]
}

// ================================================================================================
// Mesh Primitives & Exact Plane Clipping
// ================================================================================================

fn sphere_patch(r: f64, z_center: f64, theta_start: f64, theta_end: f64, n_lat: usize, n_lon: usize) -> WettedMesh {
    let mut panels = Vec::new();
    let pt = |t: f64, p: f64| -> [f64; 3] { [r * t.sin() * p.cos(), r * t.sin() * p.sin(), z_center + r * t.cos()] };
    for i in 0..n_lat {
        let t0 = theta_start + (theta_end - theta_start) * (i as f64) / (n_lat as f64);
        let t1 = theta_start + (theta_end - theta_start) * ((i + 1) as f64) / (n_lat as f64);
        for j in 0..n_lon {
            let p0 = 2.0 * PI * (j as f64) / (n_lon as f64);
            let p1 = 2.0 * PI * ((j + 1) as f64) / (n_lon as f64);
            let v00 = pt(t0, p0);
            let v10 = pt(t1, p0);
            let v11 = pt(t1, p1);
            let v01 = pt(t0, p1);
            let tris = if (i + j) % 2 == 0 {
                [(v00, v10, v11), (v00, v11, v01)]
            } else {
                [(v00, v10, v01), (v10, v11, v01)]
            };
            for (a, b, c) in tris {
                if let Some(tri) = PanelTri::from_vertices(a, b, c) {
                    if tri.area > 1e-12 * r * r {
                        let hint = [tri.center[0], tri.center[1], tri.center[2] - z_center];
                        panels.push(tri.oriented_like(hint));
                    }
                }
            }
        }
    }
    WettedMesh { panels }
}

fn append_vertical_cylinder(
    out: &mut Vec<PanelTri>,
    cx: f64,
    cy: f64,
    r: f64,
    z0: f64,
    z1: f64,
    n_theta: usize,
    n_z: usize,
) {
    for iz in 0..n_z {
        let za = z0 + (z1 - z0) * (iz as f64) / (n_z as f64);
        let zb = z0 + (z1 - z0) * ((iz + 1) as f64) / (n_z as f64);
        for it in 0..n_theta {
            let t0 = 2.0 * PI * (it as f64) / (n_theta as f64);
            let t1 = 2.0 * PI * ((it + 1) as f64) / (n_theta as f64);
            let p00 = [cx + r * t0.cos(), cy + r * t0.sin(), za];
            let p10 = [cx + r * t1.cos(), cy + r * t1.sin(), za];
            let p11 = [cx + r * t1.cos(), cy + r * t1.sin(), zb];
            let p01 = [cx + r * t0.cos(), cy + r * t0.sin(), zb];
            let th_mid = 0.5 * (t0 + t1);
            let hint = [th_mid.cos(), th_mid.sin(), 0.0];
            let tris = if (iz + it) % 2 == 0 {
                [(p00, p10, p11), (p00, p11, p01)]
            } else {
                [(p00, p10, p01), (p10, p11, p01)]
            };
            for (a, b, c) in tris {
                if let Some(tri) = PanelTri::from_vertices(a, b, c) {
                    out.push(tri.oriented_like(hint));
                }
            }
        }
    }
}

fn append_horizontal_disk(
    out: &mut Vec<PanelTri>,
    cx: f64,
    cy: f64,
    r: f64,
    z: f64,
    normal_up: bool,
    n_theta: usize,
    n_r: usize,
) {
    append_annular_disk(out, cx, cy, 0.0, r, z, normal_up, n_theta, n_r);
}

fn append_annular_disk(
    out: &mut Vec<PanelTri>,
    cx: f64,
    cy: f64,
    r_in: f64,
    r_out: f64,
    z: f64,
    normal_up: bool,
    n_theta: usize,
    n_r: usize,
) {
    let hint = [0.0, 0.0, if normal_up { 1.0 } else { -1.0 }];
    for ir in 0..n_r {
        let ra = r_in + (r_out - r_in) * (ir as f64) / (n_r as f64);
        let rb = r_in + (r_out - r_in) * ((ir + 1) as f64) / (n_r as f64);
        for it in 0..n_theta {
            let t0 = 2.0 * PI * (it as f64) / (n_theta as f64);
            let t1 = 2.0 * PI * ((it + 1) as f64) / (n_theta as f64);
            let p00 = [cx + ra * t0.cos(), cy + ra * t0.sin(), z];
            let p10 = [cx + rb * t0.cos(), cy + rb * t0.sin(), z];
            let p11 = [cx + rb * t1.cos(), cy + rb * t1.sin(), z];
            let p01 = [cx + ra * t1.cos(), cy + ra * t1.sin(), z];
            for (a, b, c) in [(p00, p10, p11), (p00, p11, p01)] {
                if let Some(tri) = PanelTri::from_vertices(a, b, c) {
                    if tri.area > 1e-12 * r_out * r_out {
                        out.push(tri.oriented_like(hint));
                    }
                }
            }
        }
    }
}

/// Clip triangle `p` against `z <= 0` preserving normal orientation.
fn clip_tri_z_le_zero(p: PanelTri, out: &mut Vec<PanelTri>) {
    let verts = [p.a, p.b, p.c];
    let mut clipped = Vec::with_capacity(4);
    for i in 0..3 {
        let cur = verts[i];
        let nxt = verts[(i + 1) % 3];
        let in_cur = cur[2] <= 0.0;
        let in_nxt = nxt[2] <= 0.0;
        if in_cur {
            clipped.push(cur);
        }
        if in_cur != in_nxt {
            let denom = nxt[2] - cur[2];
            let t = if denom.abs() > 1e-18 { -cur[2] / denom } else { 0.5 }.clamp(0.0, 1.0);
            clipped.push([cur[0] + t * (nxt[0] - cur[0]), cur[1] + t * (nxt[1] - cur[1]), 0.0]);
        }
    }
    if clipped.len() >= 3 {
        for k in 1..(clipped.len() - 1) {
            if let Some(tri) = PanelTri::from_vertices(clipped[0], clipped[k], clipped[k + 1]) {
                out.push(tri.oriented_like(p.normal));
            }
        }
    }
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

#[inline]
fn perp_to_axis(v: [f64; 3], axis_unit: [f64; 3]) -> [f64; 3] {
    let para = dot3(v, axis_unit);
    [v[0] - para * axis_unit[0], v[1] - para * axis_unit[1], v[2] - para * axis_unit[2]]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unbounded_sphere_added_mass_matches_potential_flow() {
        let r = 5.0;
        let rho = 1025.0;
        let mesh = WettedMesh::full_sphere(r, 10, 20);
        let cfg = BemConfig { rho, free_surface: false, omegas: vec![1.0], ..Default::default() };
        let res = solve_bem(&mesh, &cfg);
        let exact = (2.0 / 3.0) * PI * rho * r.powi(3);
        let rel = (res.points[0].added_mass[2][2] - exact).abs() / exact;
        assert!(rel < 0.05, "full sphere A33 rel err = {rel}");
    }

    #[test]
    fn hemisphere_hydrostatics_hulme_haskind_and_catenary() {
        let r = 5.0;
        let rho = 1025.0;
        let g = 9.80665;
        let hemi = WettedMesh::hemisphere(r, 10, 20);
        let hydro = compute_hydrostatics(&hemi, [0.0, 0.0, -1.0], rho, g);
        let v_exact = (2.0 / 3.0) * PI * r.powi(3);
        let awp_exact = PI * r * r;
        assert!((hydro.displaced_volume - v_exact).abs() / v_exact < 0.03);
        assert!((hydro.waterplane_area - awp_exact).abs() / awp_exact < 0.03);
        assert!((hydro.c33 - rho * g * awp_exact).abs() / (rho * g * awp_exact) < 0.03);
        assert!((hydro.gm_transverse - 1.0).abs() < 0.04);

        // Haskind damping consistency and Hulme high/low limits
        let w_mid = (1.0 * g / r).sqrt();
        let cfg =
            BemConfig { rho, g, free_surface: true, omegas: vec![0.0, w_mid, f64::INFINITY], ..Default::default() };
        let res = solve_bem(&hemi, &cfg);
        let disp = rho * v_exact;
        // Floating hemisphere: A33(0) ~ 0.830951 * rho * V_hemi, A33(inf) = 0.5 * rho * V_hemi
        let a33_0_ratio = res.points[0].added_mass[2][2] / disp;
        let a33_inf_ratio = res.points[2].added_mass[2][2] / disp;
        assert!((a33_0_ratio - 0.830951).abs() < 0.03, "a33(0)/disp = {a33_0_ratio}");
        assert!((a33_inf_ratio - 0.5).abs() < 0.025, "a33(inf)/disp = {a33_inf_ratio}");

        // Haskind-Kochin damping at ka = 1.0
        let pt = &res.points[1];
        let b33_haskind = (pt.omega.powi(3) / (2.0 * rho * g.powi(3))) * pt.excitation_haskind[2].norm_sqr();
        assert!((pt.damping[2][2] - b33_haskind).abs() / b33_haskind < 0.02);

        // Exact large-angle sphere GZ(phi) = GM * sin(phi)
        let full = WettedMesh::full_sphere(r, 12, 24);
        let gz_pts = righting_curve_gz(&full, [0.0, 0.0, -1.0], &[30.0], rho, g);
        assert!((gz_pts[0].gz_m - 0.5).abs() < 0.04, "gz(30 deg) = {}", gz_pts[0].gz_m);

        // OC3-style catenary mooring tension
        let cat = solve_catenary_mooring([853.87, 0.0, -320.0], [5.2, 0.0, -70.0], 902.2, 777.07, -320.0).unwrap();
        assert!(!cat.anchor_uplift);
        assert!(cat.laid_length_on_seabed > 50.0);
        assert!(cat.total_tension_fairlead > cat.vertical_tension_fairlead);
    }
}
