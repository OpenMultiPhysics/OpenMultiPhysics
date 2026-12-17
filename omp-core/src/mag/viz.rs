//! Visualization data structures and compact serializers for Tier 0/1/2 Magnetics results:
//!
//! * [`MagViz`] — 2D planar & axisymmetric meshes, quantized/packed field frames ($A_z$/$u$,
//!   $\mathbf{B}$, $\mathbf{H}$, $|\mathbf{J}|$, loss/energy density), probes, and $B(H)$ hysteresis
//!   operating-point histories for the `Magnetics` tab (`mag_view.rs`).
//! * [`Mag3dViz`] — 3D surface/tet meshes with `QField` 16-bit delta-coded frames for `View3D`.
//! * Harmonic [`FieldResult`] builders (`omp/src/wbm/link.rs`) for the interactive 3D `Fields` tab.

use super::axi::{AxiHarmonicSolution, AxiModel, AxiSolution};
use super::fem2d::{Fem2dHarmonicSolution, Fem2dModel, Fem2dSolution};
use super::materials::BhCurve;
use crate::cfd::viz::{QField, packed};
use crate::wbm_link::FieldResult;
use serde::{Deserialize, Serialize};

/// Category of a magnetic sub-domain region for display styling and material outlines.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum MagRegionKind {
    #[default]
    Air,
    Core,
    Magnet,
    Winding,
    Conductor,
}

/// Spatial probe marker inside a 2D / axisymmetric magnetic domain.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MagProbeViz {
    pub name: String,
    pub pos: [f64; 2],
}

/// Time-history operating point `(t, H, B)` for a `mag_core` or FE core region B-H curve inset.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct BhOperatingSample {
    #[serde(default)]
    pub t: f64,
    pub h: f64,
    pub b: f64,
}

/// B-H curve and animated operating-point trajectory for the B-H sub-panel.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CoreBhViz {
    pub comp: String,
    /// Reference curve samples `[H [A/m], B [T]]` (symmetric `-H..+H` or `0..H`).
    pub curve: Vec<[f32; 2]>,
    pub history: Vec<BhOperatingSample>,
}

impl CoreBhViz {
    /// Samples `n_pts` points along `bh` from `-h_max` to `+h_max` (or table extent).
    pub fn from_bh_curve(comp: impl Into<String>, bh: &BhCurve, h_max: f64, n_pts: usize) -> Self {
        let h_lim = h_max.max(bh.points().last().map(|p| p[0]).unwrap_or(1e4).max(100.0));
        let n = n_pts.max(21);
        let mut curve = Vec::with_capacity(n);
        for i in 0..n {
            let s = 2.0 * (i as f64 / (n - 1) as f64) - 1.0;
            // Cluster samples softly near H = 0 to resolve the knee accurately
            let h = h_lim * s * s.abs();
            let b = bh.b_of_h(h);
            curve.push([h as f32, b as f32]);
        }
        Self { comp: comp.into(), curve, history: Vec::new() }
    }

    pub fn push_sample(&mut self, t: f64, h: f64, b: f64) {
        self.history.push(BhOperatingSample { t, h, b });
    }
}

/// One time or frequency frame of a 2D / axisymmetric magnetic domain.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MagFrame {
    pub t: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub freq: Option<f64>,
    /// Nodal potential $A_z$ [Wb/m] (planar) or $u = r A_\phi$ [Wb/(2π)] (axi); real part if harmonic.
    #[serde(with = "packed")]
    pub potential: Vec<f32>,
    /// Imaginary part of nodal potential for harmonic MQS frames.
    #[serde(default, with = "packed", skip_serializing_if = "Vec::is_empty")]
    pub potential_im: Vec<f32>,
    /// Element centroid $B_x$ or $B_r$ [T] (real part if harmonic).
    #[serde(with = "packed")]
    pub bx: Vec<f32>,
    /// Element centroid $B_y$ or $B_z$ [T] (real part if harmonic).
    #[serde(with = "packed")]
    pub by: Vec<f32>,
    /// Imaginary part of $B_x$ or $B_r$ [T] for harmonic MQS frames.
    #[serde(default, with = "packed", skip_serializing_if = "Vec::is_empty")]
    pub bx_im: Vec<f32>,
    /// Imaginary part of $B_y$ or $B_z$ [T] for harmonic MQS frames.
    #[serde(default, with = "packed", skip_serializing_if = "Vec::is_empty")]
    pub by_im: Vec<f32>,
    /// True complex magnitude $|B| = \sqrt{|B_x|^2 + |B_y|^2}$ [T] for harmonic MQS frames.
    #[serde(default, with = "packed", skip_serializing_if = "Vec::is_empty")]
    pub b_mag: Vec<f32>,
    /// Element centroid $H_x$ or $H_r$ [A/m] (real part if harmonic).
    #[serde(with = "packed")]
    pub hx: Vec<f32>,
    /// Element centroid $H_y$ or $H_z$ [A/m] (real part if harmonic).
    #[serde(with = "packed")]
    pub hy: Vec<f32>,
    /// Imaginary part of $H_x$ or $H_r$ [A/m] for harmonic MQS frames.
    #[serde(default, with = "packed", skip_serializing_if = "Vec::is_empty")]
    pub hx_im: Vec<f32>,
    /// Imaginary part of $H_y$ or $H_z$ [A/m] for harmonic MQS frames.
    #[serde(default, with = "packed", skip_serializing_if = "Vec::is_empty")]
    pub hy_im: Vec<f32>,
    /// Element centroid $|J_z|$ or $|J_\phi|$ [A/m²].
    #[serde(with = "packed")]
    pub j_mag: Vec<f32>,
    /// Signed element centroid current density $J_z$ or $J_\phi$ [A/m²] (real part if harmonic),
    /// preserving winding polarity.
    #[serde(default, with = "packed", skip_serializing_if = "Vec::is_empty")]
    pub j_signed: Vec<f32>,
    /// Imaginary part of signed current density $J_z$ or $J_\phi$ [A/m²] for harmonic MQS frames.
    #[serde(default, with = "packed", skip_serializing_if = "Vec::is_empty")]
    pub j_signed_im: Vec<f32>,
    /// Element volumetric loss density [W/m³].
    #[serde(with = "packed")]
    pub loss_density: Vec<f32>,
    /// Element magnetic energy density [J/m³] ($\frac{1}{2}\mathbf{B}\cdot\mathbf{H}$ static/transient,
    /// $\frac{1}{4}\operatorname{Re}(\tilde{\mathbf{B}}\cdot\tilde{\mathbf{H}}^*)$ time-averaged harmonic).
    #[serde(default, with = "packed", skip_serializing_if = "Vec::is_empty")]
    pub energy_density: Vec<f32>,
    /// Per-element permanent-magnet demagnetization margin $100(1 + H_\parallel / H_{cj})$ [%]
    /// (`100.0` for non-magnet elements; `< 0` indicates irreversible demagnetization).
    #[serde(default, with = "packed", skip_serializing_if = "Vec::is_empty")]
    pub demag_margin_pct: Vec<f32>,
    /// Sliding-band rotor rotation angle [rad] for moving rotor display.
    #[serde(default)]
    pub rotor_angle: f64,
    /// Sliding-band linear displacement [m] for moving mover display.
    #[serde(default)]
    pub translation: f64,
}

impl MagFrame {
    pub fn from_fem2d(t: f64, sol: &Fem2dSolution, rotor_angle: f64, translation: f64) -> Self {
        Self {
            t,
            freq: None,
            potential: sol.az.iter().map(|&v| v as f32).collect(),
            potential_im: Vec::new(),
            bx: sol.elem_b.iter().map(|b| b[0] as f32).collect(),
            by: sol.elem_b.iter().map(|b| b[1] as f32).collect(),
            hx: sol.elem_h.iter().map(|h| h[0] as f32).collect(),
            hy: sol.elem_h.iter().map(|h| h[1] as f32).collect(),
            j_mag: sol.elem_jz.iter().map(|j| j.abs() as f32).collect(),
            j_signed: sol.elem_jz.iter().map(|&j| j as f32).collect(),
            j_signed_im: Vec::new(),
            loss_density: sol.elem_eddy_loss.iter().map(|&p| p as f32).collect(),
            energy_density: sol
                .elem_b
                .iter()
                .zip(&sol.elem_h)
                .map(|(b, h)| (0.5 * (b[0] * h[0] + b[1] * h[1])) as f32)
                .collect(),
            demag_margin_pct: sol.elem_demag_margin_pct.iter().map(|&m| m as f32).collect(),
            rotor_angle,
            translation,
            ..Default::default()
        }
    }

    pub fn from_fem2d_harmonic(freq_hz: f64, sol: &Fem2dHarmonicSolution) -> Self {
        // Time-averaged magnetic energy density for peak phasors:
        // <w_m> = (1/4) Re(B_tilde · H_tilde*) = (1/4)(Bx_r Hx_r + Bx_i Hx_i + By_r Hy_r + By_i Hy_i) [J/m³].
        let energy_density: Vec<f32> = sol
            .elem_b
            .iter()
            .zip(&sol.elem_h)
            .map(|(b, h)| {
                let wm = 0.25
                    * (b[0].re * h[0].re + b[0].im * h[0].im + b[1].re * h[1].re + b[1].im * h[1].im);
                wm as f32
            })
            .collect();
        Self {
            t: 0.0,
            freq: Some(freq_hz),
            potential: sol.az.iter().map(|v| v.re as f32).collect(),
            potential_im: sol.az.iter().map(|v| v.im as f32).collect(),
            bx: sol.elem_b.iter().map(|b| b[0].re as f32).collect(),
            by: sol.elem_b.iter().map(|b| b[1].re as f32).collect(),
            bx_im: sol.elem_b.iter().map(|b| b[0].im as f32).collect(),
            by_im: sol.elem_b.iter().map(|b| b[1].im as f32).collect(),
            b_mag: sol.elem_b.iter().map(|b| (b[0].norm_sqr() + b[1].norm_sqr()).sqrt() as f32).collect(),
            hx: sol.elem_h.iter().map(|h| h[0].re as f32).collect(),
            hy: sol.elem_h.iter().map(|h| h[1].re as f32).collect(),
            hx_im: sol.elem_h.iter().map(|h| h[0].im as f32).collect(),
            hy_im: sol.elem_h.iter().map(|h| h[1].im as f32).collect(),
            j_mag: sol.elem_jz.iter().map(|j| j.norm() as f32).collect(),
            j_signed: sol.elem_jz.iter().map(|j| j.re as f32).collect(),
            j_signed_im: sol.elem_jz.iter().map(|j| j.im as f32).collect(),
            loss_density: sol.elem_eddy_loss.iter().map(|&p| p as f32).collect(),
            energy_density,
            demag_margin_pct: Vec::new(),
            rotor_angle: 0.0,
            translation: 0.0,
        }
    }

    pub fn from_axi(t: f64, sol: &AxiSolution) -> Self {
        Self {
            t,
            freq: None,
            potential: sol.u.iter().map(|&v| v as f32).collect(),
            potential_im: Vec::new(),
            bx: sol.elem_b.iter().map(|b| b[0] as f32).collect(),
            by: sol.elem_b.iter().map(|b| b[1] as f32).collect(),
            hx: sol.elem_h.iter().map(|h| h[0] as f32).collect(),
            hy: sol.elem_h.iter().map(|h| h[1] as f32).collect(),
            j_mag: sol.elem_jphi.iter().map(|j| j.abs() as f32).collect(),
            j_signed: sol.elem_jphi.iter().map(|&j| j as f32).collect(),
            j_signed_im: Vec::new(),
            loss_density: sol.elem_eddy_loss.iter().map(|&p| p as f32).collect(),
            energy_density: sol
                .elem_b
                .iter()
                .zip(&sol.elem_h)
                .map(|(b, h)| (0.5 * (b[0] * h[0] + b[1] * h[1])) as f32)
                .collect(),
            demag_margin_pct: sol.elem_demag_margin_pct.iter().map(|&m| m as f32).collect(),
            rotor_angle: 0.0,
            translation: 0.0,
            ..Default::default()
        }
    }

    pub fn from_axi_harmonic(freq_hz: f64, sol: &AxiHarmonicSolution) -> Self {
        let energy_density: Vec<f32> = sol
            .elem_b
            .iter()
            .zip(&sol.elem_h)
            .map(|(b, h)| {
                let wm = 0.25
                    * (b[0].re * h[0].re + b[0].im * h[0].im + b[1].re * h[1].re + b[1].im * h[1].im);
                wm as f32
            })
            .collect();
        Self {
            t: 0.0,
            freq: Some(freq_hz),
            potential: sol.u.iter().map(|v| v.re as f32).collect(),
            potential_im: sol.u.iter().map(|v| v.im as f32).collect(),
            bx: sol.elem_b.iter().map(|b| b[0].re as f32).collect(),
            by: sol.elem_b.iter().map(|b| b[1].re as f32).collect(),
            bx_im: sol.elem_b.iter().map(|b| b[0].im as f32).collect(),
            by_im: sol.elem_b.iter().map(|b| b[1].im as f32).collect(),
            b_mag: sol.elem_b.iter().map(|b| (b[0].norm_sqr() + b[1].norm_sqr()).sqrt() as f32).collect(),
            hx: sol.elem_h.iter().map(|h| h[0].re as f32).collect(),
            hy: sol.elem_h.iter().map(|h| h[1].re as f32).collect(),
            hx_im: sol.elem_h.iter().map(|h| h[0].im as f32).collect(),
            hy_im: sol.elem_h.iter().map(|h| h[1].im as f32).collect(),
            j_mag: sol.elem_jphi.iter().map(|j| j.norm() as f32).collect(),
            j_signed: sol.elem_jphi.iter().map(|j| j.re as f32).collect(),
            j_signed_im: sol.elem_jphi.iter().map(|j| j.im as f32).collect(),
            loss_density: sol.elem_eddy_loss.iter().map(|&p| p as f32).collect(),
            energy_density,
            demag_margin_pct: Vec::new(),
            rotor_angle: 0.0,
            translation: 0.0,
        }
    }
}

fn default_axis_z() -> [f64; 3] {
    [0.0, 0.0, 1.0]
}

fn is_default_axis_z(v: &[f64; 3]) -> bool {
    *v == [0.0, 0.0, 1.0]
}

fn is_zero_v3(v: &[f64; 3]) -> bool {
    *v == [0.0, 0.0, 0.0]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn norm_or3(v: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if l > 1e-12 && l.is_finite() { [v[0] / l, v[1] / l, v[2] / l] } else { fallback }
}

/// Right-handed orthonormal basis `(u, v, w)` where `w` aligns with `axis` (matching `mag3d`).
/// For default `axis = [0, 0, 1]`, returns `([1, 0, 0], [0, 1, 0], [0, 0, 1])`.
pub fn domain_ortho_basis(axis: [f64; 3]) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let w = norm_or3(axis, [0.0, 0.0, 1.0]);
    if w[0].abs() < 0.9 {
        let v = norm_or3(cross3(w, [1.0, 0.0, 0.0]), [0.0, 1.0, 0.0]);
        let u = cross3(v, w);
        (u, v, w)
    } else {
        let u = norm_or3(cross3([0.0, 1.0, 0.0], w), [0.0, 0.0, -1.0]);
        let v = cross3(w, u);
        (u, v, w)
    }
}

/// Returns `true` if `dom` represents a dedicated moving sliding-band rotor or mover mesh.
pub fn is_moving_domain(dom: &MagDomainViz) -> bool {
    dom.comp.ends_with(" (rotor)") || dom.comp.contains(" (mover ")
}

/// Returns `true` if element `elem_idx` belongs to a rotating rotor or translating mover region.
pub fn is_moving_elem(dom: &MagDomainViz, elem_idx: usize) -> bool {
    if is_moving_domain(dom) {
        return true;
    }
    let rid = dom.elem_region.get(elem_idx).copied().unwrap_or(0) as usize;
    dom.region_names.get(rid).is_some_and(|n| {
        let ln = n.to_ascii_lowercase();
        ln.contains("rotor") || ln.contains("mover") || ln.contains("plunger") || ln.contains("armature")
    })
}

fn motion_dir_2d(dom: &MagDomainViz) -> [f64; 2] {
    let l = dom.motion_axis[0].hypot(dom.motion_axis[1]);
    if l > 1e-9 { [dom.motion_axis[0] / l, dom.motion_axis[1] / l] } else { [1.0, 0.0] }
}

#[inline]
fn apply_motion_2d(p: [f64; 2], frame: &MagFrame, moving: bool, mdir: [f64; 2]) -> [f64; 2] {
    if !moving {
        return p;
    }
    let ang = frame.rotor_angle;
    let tr = frame.translation;
    if ang == 0.0 && tr == 0.0 {
        return p;
    }
    let (rx, ry) = if ang.abs() > 1e-12 {
        let (s, c) = ang.sin_cos();
        (p[0] * c - p[1] * s, p[0] * s + p[1] * c)
    } else {
        (p[0], p[1])
    };
    [rx + tr * mdir[0], ry + tr * mdir[1]]
}

fn node_is_moving(dom: &MagDomainViz, node_idx: usize) -> bool {
    if is_moving_domain(dom) {
        return true;
    }
    let target = node_idx as u32;
    dom.tris
        .iter()
        .enumerate()
        .any(|(ei, tri)| tri.contains(&target) && is_moving_elem(dom, ei))
}

/// Returns the 2D planar (`[x, y]`) or meridional (`[r, z]`) coordinate [m] of `node_idx` at `frame`,
/// applying `frame.rotor_angle` [rad] and `frame.translation` [m] (along `dom.motion_axis`) for
/// rotor/mover nodes.
pub fn transformed_node_xy(dom: &MagDomainViz, frame: &MagFrame, node_idx: usize) -> [f64; 2] {
    let Some(&p) = dom.nodes.get(node_idx) else {
        return [0.0, 0.0];
    };
    let p64 = [p[0] as f64, p[1] as f64];
    if dom.axisymmetric || (frame.rotor_angle.abs() <= 1e-12 && frame.translation.abs() <= 1e-12) {
        return p64;
    }
    apply_motion_2d(p64, frame, node_is_moving(dom, node_idx), motion_dir_2d(dom))
}

/// Returns the 3D world-space coordinate `[x, y, z]` [m] of `node_idx` at `frame`, applying rotor
/// rotation (`frame.rotor_angle`), linear translation (`frame.translation` along `dom.motion_axis`),
/// domain extrusion/symmetry `dom.axis`, and world `dom.origin`.
///
/// For planar domains with default `axis = [0, 0, 1]` and `origin = [0, 0, 0]`, returns `[x', y', 0]`.
/// For axisymmetric domains, maps meridional `[r, z]` onto `origin + r * u + z * w`.
pub fn transformed_node_xyz(dom: &MagDomainViz, frame: &MagFrame, node_idx: usize) -> [f64; 3] {
    let xy = transformed_node_xy(dom, frame, node_idx);
    let (u, v, w) = domain_ortho_basis(dom.axis);
    let o = dom.origin;
    if dom.axisymmetric {
        [
            o[0] + xy[0] * u[0] + xy[1] * w[0],
            o[1] + xy[0] * u[1] + xy[1] * w[1],
            o[2] + xy[0] * u[2] + xy[1] * w[2],
        ]
    } else {
        [
            o[0] + xy[0] * u[0] + xy[1] * v[0],
            o[1] + xy[0] * u[1] + xy[1] * v[1],
            o[2] + xy[0] * u[2] + xy[1] * v[2],
        ]
    }
}

/// Batch O(N + E) version of [`transformed_node_xyz`] returning world-space `[x, y, z]` [m] for all
/// nodes of `dom` at `frame` (preferred for VTU mesh export).
pub fn transformed_nodes_xyz(dom: &MagDomainViz, frame: &MagFrame) -> Vec<[f64; 3]> {
    let n = dom.nodes.len();
    let has_motion =
        !dom.axisymmetric && (frame.rotor_angle.abs() > 1e-12 || frame.translation.abs() > 1e-12);
    let mut moving = vec![false; n];
    if has_motion {
        if is_moving_domain(dom) {
            moving.fill(true);
        } else {
            for (ei, tri) in dom.tris.iter().enumerate() {
                if is_moving_elem(dom, ei) {
                    for &ni in tri {
                        if let Some(m) = moving.get_mut(ni as usize) {
                            *m = true;
                        }
                    }
                }
            }
        }
    }
    let mdir = motion_dir_2d(dom);
    let (u, v, w) = domain_ortho_basis(dom.axis);
    let o = dom.origin;
    dom.nodes
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            let xy = if has_motion {
                apply_motion_2d([p[0] as f64, p[1] as f64], frame, moving[i], mdir)
            } else {
                [p[0] as f64, p[1] as f64]
            };
            if dom.axisymmetric {
                [
                    o[0] + xy[0] * u[0] + xy[1] * w[0],
                    o[1] + xy[0] * u[1] + xy[1] * w[1],
                    o[2] + xy[0] * u[2] + xy[1] * w[2],
                ]
            } else {
                [
                    o[0] + xy[0] * u[0] + xy[1] * v[0],
                    o[1] + xy[0] * u[1] + xy[1] * v[1],
                    o[2] + xy[0] * u[2] + xy[1] * v[2],
                ]
            }
        })
        .collect()
}

/// Rotates an element-local 2D vector (e.g. `B` or `H`) of `elem_idx` into the stator/2D frame
/// by `frame.rotor_angle` when `elem_idx` belongs to a moving rotor.
pub fn transformed_vec_xy(dom: &MagDomainViz, frame: &MagFrame, elem_idx: usize, vec2: [f64; 2]) -> [f64; 2] {
    if dom.axisymmetric || frame.rotor_angle.abs() <= 1e-12 || !is_moving_elem(dom, elem_idx) {
        return vec2;
    }
    let (s, c) = frame.rotor_angle.sin_cos();
    [vec2[0] * c - vec2[1] * s, vec2[0] * s + vec2[1] * c]
}

/// Maps an element-local 2D vector (e.g. `B` or `H`) of `elem_idx` into 3D world space using
/// `frame.rotor_angle` and `dom.axis`.
pub fn transformed_vec_xyz(dom: &MagDomainViz, frame: &MagFrame, elem_idx: usize, vec2: [f64; 2]) -> [f64; 3] {
    let v2 = transformed_vec_xy(dom, frame, elem_idx, vec2);
    let (u, v, w) = domain_ortho_basis(dom.axis);
    if dom.axisymmetric {
        [
            v2[0] * u[0] + v2[1] * w[0],
            v2[0] * u[1] + v2[1] * w[1],
            v2[0] * u[2] + v2[1] * w[2],
        ]
    } else {
        [
            v2[0] * u[0] + v2[1] * v[0],
            v2[0] * u[1] + v2[1] * v[1],
            v2[0] * u[2] + v2[1] * v[2],
        ]
    }
}

/// One 2D planar or 2D axisymmetric domain mesh and its field frames.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MagDomainViz {
    pub comp: String,
    pub axisymmetric: bool,
    pub depth: f64,
    /// Out-of-plane extrusion axis (planar) or revolution symmetry axis (axisymmetric) in 3D world space.
    #[serde(default = "default_axis_z", skip_serializing_if = "is_default_axis_z")]
    pub axis: [f64; 3],
    /// World-space origin of the 2D / meridional coordinate frame.
    #[serde(default, skip_serializing_if = "is_zero_v3")]
    pub origin: [f64; 3],
    /// Linear translation axis in the 2D plane (defaults to `[1, 0, 0]` when zero).
    #[serde(default, skip_serializing_if = "is_zero_v3")]
    pub motion_axis: [f64; 3],
    /// Node coordinates `[x, y]` or `[r, z]` [m].
    pub nodes: Vec<[f32; 2]>,
    /// Corner triangles `[n0, n1, n2]` (one per element, matching `elem_region`).
    pub tris: Vec<[u32; 3]>,
    pub elem_region: Vec<u32>,
    pub region_names: Vec<String>,
    pub region_kinds: Vec<MagRegionKind>,
    /// Material interface and outer domain boundary segments for crisp outline rendering.
    pub boundary_edges: Vec<[[f32; 2]; 2]>,
    pub probes: Vec<MagProbeViz>,
    pub frames: Vec<MagFrame>,
}

impl MagDomainViz {
    pub fn from_fem2d(
        comp: impl Into<String>,
        model: &Fem2dModel,
        region_names: Vec<String>,
        region_kinds: Vec<MagRegionKind>,
        probes: Vec<MagProbeViz>,
    ) -> Self {
        let nodes: Vec<[f32; 2]> = model.nodes.iter().map(|p| [p[0] as f32, p[1] as f32]).collect();
        let tris: Vec<[u32; 3]> = model.elems.iter().map(|e| [e[0] as u32, e[1] as u32, e[2] as u32]).collect();
        let elem_region: Vec<u32> = (0..model.elems.len()).map(|ei| model.mesh.elem_region_of(ei)).collect();
        let boundary_edges = model
            .mesh
            .region_boundary_facets()
            .into_iter()
            .filter_map(|bf| {
                if bf.nodes.len() >= 2 {
                    Some([nodes[bf.nodes[0] as usize], nodes[bf.nodes[1] as usize]])
                } else {
                    None
                }
            })
            .collect();
        Self {
            comp: comp.into(),
            axisymmetric: false,
            depth: model.depth,
            axis: default_axis_z(),
            origin: [0.0; 3],
            motion_axis: [0.0; 3],
            nodes,
            tris,
            elem_region,
            region_names,
            region_kinds,
            boundary_edges,
            probes,
            frames: Vec::new(),
        }
    }

    pub fn from_axi(
        comp: impl Into<String>,
        model: &AxiModel,
        region_names: Vec<String>,
        region_kinds: Vec<MagRegionKind>,
        probes: Vec<MagProbeViz>,
    ) -> Self {
        let nodes: Vec<[f32; 2]> = model.nodes.iter().map(|p| [p[0] as f32, p[1] as f32]).collect();
        let tris: Vec<[u32; 3]> = model.elems.iter().map(|e| [e[0] as u32, e[1] as u32, e[2] as u32]).collect();
        let elem_region: Vec<u32> = (0..model.elems.len()).map(|ei| model.mesh.elem_region_of(ei)).collect();
        let boundary_edges = model
            .mesh
            .region_boundary_facets()
            .into_iter()
            .filter_map(|bf| {
                if bf.nodes.len() >= 2 {
                    Some([nodes[bf.nodes[0] as usize], nodes[bf.nodes[1] as usize]])
                } else {
                    None
                }
            })
            .collect();
        Self {
            comp: comp.into(),
            axisymmetric: true,
            depth: 1.0,
            axis: default_axis_z(),
            origin: [0.0; 3],
            motion_axis: [0.0; 3],
            nodes,
            tris,
            elem_region,
            region_names,
            region_kinds,
            boundary_edges,
            probes,
            frames: Vec::new(),
        }
    }
}

fn is_zero_f64(v: &f64) -> bool {
    *v == 0.0
}

/// Operating point or AC phasor state of one branch in a 0D reluctance island.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ReluctanceBranchViz {
    pub comp: String,
    pub kind: String,
    pub flux_wb: f64,
    #[serde(default, skip_serializing_if = "is_zero_f64")]
    pub flux_im_wb: f64,
    pub b_t: f64,
    pub h_am: f64,
    pub force_n: f64,
    pub energy_j: f64,
    pub demag_margin_pct: f64,
    pub demagnetized: bool,
}

/// One time or frequency frame of a 0D reluctance island.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ReluctanceFrameViz {
    pub t: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub freq: Option<f64>,
    pub stored_energy_j: f64,
    pub core_loss_w: f64,
    pub copper_loss_w: f64,
    pub peak_b_t: f64,
    pub min_demag_margin_pct: f64,
    pub demagnetized: bool,
    pub branches: Vec<ReluctanceBranchViz>,
}

/// 0D reluctance network summary & operating-point frames.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MagIslandViz {
    pub name: String,
    pub frames: Vec<ReluctanceFrameViz>,
}

/// Pin of a 0D magnetic reluctance component on the model-map schematic.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MagNetPin {
    pub name: String,
    pub pos: [f32; 2],
    pub dir: [f32; 2],
}

/// Component geometry of a 0D magnetic reluctance network on the model-map schematic.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MagNetComp {
    pub name: String,
    pub kind: String,
    pub pos: [f32; 2],
    pub size: [f32; 2],
    pub pins: Vec<MagNetPin>,
}

/// Routed magnetic connection wire between two 0D magnetic component pins.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MagNetLink {
    pub a: (usize, usize),
    pub b: (usize, usize),
    pub pts: Vec<[f32; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch_comp: Option<String>,
}

/// Model-map schematic layout for 0D magnetic reluctance networks.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MagNetLayout {
    pub comps: Vec<MagNetComp>,
    pub links: Vec<MagNetLink>,
    pub lo: [f32; 2],
    pub hi: [f32; 2],
}

/// Builds a model-map schematic layout of 0D magnetic reluctance components (`mag_ground`,
/// `mag_mmf`, `mag_core`, `mag_reluctance`, `mag_pm`, `mag_flux_probe`) and their magnetic wires.
pub fn build_mag_net_layout(project: &crate::model::Project) -> Option<MagNetLayout> {
    use crate::circuit::viz::route;
    use crate::library::{self, Domain};
    use std::collections::HashMap;

    let mut layout = MagNetLayout::default();
    let mut pin_map: HashMap<(u32, String), (usize, usize, [f32; 2], [f32; 2])> = HashMap::new();
    let mut lo = [f32::INFINITY; 2];
    let mut hi = [f32::NEG_INFINITY; 2];

    for c in &project.components {
        if !matches!(
            c.kind.as_str(),
            "mag_ground" | "mag_mmf" | "mag_core" | "mag_reluctance" | "mag_pm" | "mag_flux_probe"
        ) {
            continue;
        }
        let pts = library::interface_points(c);
        let mag_pts: Vec<_> = pts.into_iter().filter(|(pd, _, _)| pd.domain == Domain::Magnetic).collect();
        if mag_pts.is_empty() {
            continue;
        }
        let ci = layout.comps.len();
        let size = library::map_size(c);
        let mut pins = Vec::with_capacity(mag_pts.len());
        for (pd, pos, dir) in mag_pts {
            pin_map.insert((c.id, pd.name.clone()), (ci, pins.len(), pos, dir));
            pins.push(MagNetPin { name: pd.name, pos, dir });
        }
        lo[0] = lo[0].min(c.pos[0] - 0.5 * size[0]);
        lo[1] = lo[1].min(c.pos[1] - 0.5 * size[1]);
        hi[0] = hi[0].max(c.pos[0] + 0.5 * size[0]);
        hi[1] = hi[1].max(c.pos[1] + 0.5 * size[1]);
        layout.comps.push(MagNetComp { name: c.name.clone(), kind: c.kind.clone(), pos: c.pos, size, pins });
    }
    if layout.comps.is_empty() {
        return None;
    }
    let map_paths = crate::layout_flow::conn_paths(project);
    for (ci, con) in project.connections.iter().enumerate() {
        let ka = (con.a.comp, con.a.interface.clone());
        let kb = (con.b.comp, con.b.interface.clone());
        let (Some(&(ca, ia, pa, da)), Some(&(cb, ib, pb, db))) = (pin_map.get(&ka), pin_map.get(&kb)) else {
            continue;
        };
        let pts = if (con.auto_sides || con.ends.is_some())
            && let Some((mp, _, _)) = map_paths.get(ci).and_then(|o| o.as_ref())
            && mp.len() >= 2
        {
            mp.clone()
        } else if con.pts.is_empty() {
            route(pa, da, pb, db)
        } else {
            let mut v = vec![pa];
            v.extend(con.pts.iter().copied());
            v.push(pb);
            v
        };
        for q in &pts {
            lo[0] = lo[0].min(q[0]);
            lo[1] = lo[1].min(q[1]);
            hi[0] = hi[0].max(q[0]);
            hi[1] = hi[1].max(q[1]);
        }
        let branch_comp = if layout.comps[ca].kind != "mag_ground" {
            Some(layout.comps[ca].name.clone())
        } else if layout.comps[cb].kind != "mag_ground" {
            Some(layout.comps[cb].name.clone())
        } else {
            None
        };
        layout.links.push(MagNetLink { a: (ca, ia), b: (cb, ib), pts, branch_comp });
    }
    layout.lo = [lo[0] - 32.0, lo[1] - 32.0];
    layout.hi = [hi[0] + 32.0, hi[1] + 32.0];
    Some(layout)
}

/// One frame of magnetic operating quantities for a lumped / circuit-native magnetic device
/// (`el_solenoid`, `el_saturable_inductor`, `el_inductor`, `el_transformer`, `el_voice_coil`, machines).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MagDeviceFrame {
    pub t: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub freq: Option<f64>,
    pub current_a: f64,
    pub voltage_v: f64,
    pub flux_wb: f64,
    pub b_t: f64,
    pub h_am: f64,
    pub inductance_h: f64,
    pub force_n: f64,
    pub torque_nm: f64,
    pub energy_j: f64,
    pub core_loss_w: f64,
    pub copper_loss_w: f64,
    pub position_m: f64,
    pub gap_m: f64,
}

/// Optional 3D anchor metadata allowing a lumped magnetic actuator (`el_solenoid`, `el_voice_coil`)
/// to render coil/flux/force overlays in the 3D Animation view.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MagDevice3dMeta {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body_comp: Option<String>,
    pub origin: [f64; 3],
    pub axis: [f64; 3],
    pub radius: f64,
    pub length: f64,
    pub g0: f64,
    pub gap_sign: f64,
    pub n_turns: f64,
}

/// Magnetic operating-point history for one circuit-native / lumped magnetic device.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MagDeviceViz {
    pub comp: String,
    pub kind: String,
    /// True for dedicated magnetic components (`el_solenoid`, `el_saturable_inductor`, `el_transformer`, `el_coupled_inductors`, `el_voice_coil`).
    #[serde(default)]
    pub dedicated: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor_3d: Option<MagDevice3dMeta>,
    pub frames: Vec<MagDeviceFrame>,
}

/// All 0D/2D/axisymmetric magnetics visualization payloads of a case.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MagViz {
    pub domains: Vec<MagDomainViz>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cores: Vec<CoreBhViz>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub islands: Vec<MagIslandViz>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layout: Option<MagNetLayout>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub devices: Vec<MagDeviceViz>,
    /// Sweep axis label when populated by a DC Sweep study.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub sweep_name: String,
    /// Sweep axis unit when populated by a DC Sweep study.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub sweep_unit: String,
}

impl MagViz {
    pub fn is_empty(&self) -> bool {
        self.domains.is_empty() && self.cores.is_empty() && self.islands.is_empty() && self.devices.is_empty()
    }

    /// Merges another `MagViz` (e.g. circuit-native magnetic devices & B-H curves) into `self`.
    pub fn merge(&mut self, other: MagViz) {
        self.domains.extend(other.domains);
        for c in other.cores {
            if !self.cores.iter().any(|x| x.comp == c.comp) {
                self.cores.push(c);
            }
        }
        self.islands.extend(other.islands);
        if self.layout.is_none() {
            self.layout = other.layout;
        }
        for d in other.devices {
            if !self.devices.iter().any(|x| x.comp == d.comp) {
                self.devices.push(d);
            }
        }
        if self.sweep_name.is_empty() {
            self.sweep_name = other.sweep_name;
        }
        if self.sweep_unit.is_empty() {
            self.sweep_unit = other.sweep_unit;
        }
    }
}

/// Merges two optional `MagViz` payloads cleanly.
pub fn merge_mag_viz(base: Option<MagViz>, extra: Option<MagViz>) -> Option<MagViz> {
    match (base, extra) {
        (Some(mut a), Some(b)) => {
            a.merge(b);
            (!a.is_empty()).then_some(a)
        }
        (Some(a), None) => (!a.is_empty()).then_some(a),
        (None, Some(b)) => (!b.is_empty()).then_some(b),
        (None, None) => None,
    }
}

/// One 3D field frame stored compactly via 16-bit delta-coded `QField`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Mag3dFrame {
    pub t: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub freq: Option<f64>,
    pub phi: QField,
    pub bx: QField,
    pub by: QField,
    pub bz: QField,
    #[serde(default, skip_serializing_if = "QField::is_empty")]
    pub bx_im: QField,
    #[serde(default, skip_serializing_if = "QField::is_empty")]
    pub by_im: QField,
    #[serde(default, skip_serializing_if = "QField::is_empty")]
    pub bz_im: QField,
    pub b_mag: QField,
    #[serde(default, skip_serializing_if = "QField::is_empty")]
    pub hx: QField,
    #[serde(default, skip_serializing_if = "QField::is_empty")]
    pub hy: QField,
    #[serde(default, skip_serializing_if = "QField::is_empty")]
    pub hz: QField,
    #[serde(default, skip_serializing_if = "QField::is_empty")]
    pub h_mag: QField,
    #[serde(default, skip_serializing_if = "QField::is_empty")]
    pub energy_density: QField,
    #[serde(default, skip_serializing_if = "QField::is_empty")]
    pub j_mag: QField,
    #[serde(default, skip_serializing_if = "QField::is_empty")]
    pub loss_density: QField,
}

impl Mag3dFrame {
    pub fn from_slices(
        t: f64,
        freq: Option<f64>,
        phi: &[f32],
        bx: &[f32],
        by: &[f32],
        bz: &[f32],
        j_mag: &[f32],
        loss_density: &[f32],
    ) -> Self {
        let b_mag: Vec<f32> = bx.iter().zip(by).zip(bz).map(|((&x, &y), &z)| (x * x + y * y + z * z).sqrt()).collect();
        Self {
            t,
            freq,
            phi: QField::new(phi),
            bx: QField::new(bx),
            by: QField::new(by),
            bz: QField::new(bz),
            b_mag: QField::new(&b_mag),
            j_mag: if j_mag.is_empty() { QField::default() } else { QField::new(j_mag) },
            loss_density: if loss_density.is_empty() { QField::default() } else { QField::new(loss_density) },
            ..Default::default()
        }
    }

    pub fn from_harmonic_slices(
        t: f64,
        freq: Option<f64>,
        phi: &[f32],
        bx_re: &[f32],
        by_re: &[f32],
        bz_re: &[f32],
        bx_im: &[f32],
        by_im: &[f32],
        bz_im: &[f32],
        j_mag: &[f32],
        loss_density: &[f32],
    ) -> Self {
        let b_mag: Vec<f32> = (0..bx_re.len())
            .map(|i| {
                let xr = bx_re[i];
                let yr = by_re.get(i).copied().unwrap_or(0.0);
                let zr = bz_re.get(i).copied().unwrap_or(0.0);
                let xi = bx_im.get(i).copied().unwrap_or(0.0);
                let yi = by_im.get(i).copied().unwrap_or(0.0);
                let zi = bz_im.get(i).copied().unwrap_or(0.0);
                (xr * xr + xi * xi + yr * yr + yi * yi + zr * zr + zi * zi).sqrt()
            })
            .collect();
        Self {
            t,
            freq,
            phi: QField::new(phi),
            bx: QField::new(bx_re),
            by: QField::new(by_re),
            bz: QField::new(bz_re),
            bx_im: if bx_im.is_empty() { QField::default() } else { QField::new(bx_im) },
            by_im: if by_im.is_empty() { QField::default() } else { QField::new(by_im) },
            bz_im: if bz_im.is_empty() { QField::default() } else { QField::new(bz_im) },
            b_mag: QField::new(&b_mag),
            j_mag: if j_mag.is_empty() { QField::default() } else { QField::new(j_mag) },
            loss_density: if loss_density.is_empty() { QField::default() } else { QField::new(loss_density) },
            ..Default::default()
        }
    }

    /// Attaches element magnetic field intensity `(hx, hy, hz)` [A/m] and magnetic energy density
    /// `w_m = 0.5 * (B · H)` [J/m³] (computed from decoded `B` when `energy_density` is empty).
    pub fn with_h_and_energy(mut self, hx: &[f32], hy: &[f32], hz: &[f32], energy_density: &[f32]) -> Self {
        if !hx.is_empty() && hx.len() == hy.len() && hx.len() == hz.len() {
            let h_mag: Vec<f32> =
                hx.iter().zip(hy).zip(hz).map(|((&x, &y), &z)| (x * x + y * y + z * z).sqrt()).collect();
            self.hx = QField::new(hx);
            self.hy = QField::new(hy);
            self.hz = QField::new(hz);
            self.h_mag = QField::new(&h_mag);
            if energy_density.is_empty() && !self.bx.is_empty() {
                let bx = self.bx.decode();
                let by = self.by.decode();
                let bz = self.bz.decode();
                let wm: Vec<f32> = (0..hx.len().min(bx.len()))
                    .map(|i| 0.5 * (bx[i] * hx[i] + by[i] * hy[i] + bz[i] * hz[i]).max(0.0))
                    .collect();
                self.energy_density = QField::new(&wm);
            }
        }
        if !energy_density.is_empty() {
            self.energy_density = QField::new(energy_density);
        }
        self
    }
}

/// 3D spatial field probe marker (`mag_field_probe`) for 3D visualization & inspection.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MagProbe3dViz {
    pub name: String,
    pub pos: [f64; 3],
}

/// 3D coil / winding geometry (`mag_winding` with Circular loop, Coaxial solenoid, or Rect loop)
/// for drawing excitation coils in 3D Animation and cross-sections.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MagCoil3dViz {
    pub name: String,
    pub shape: String,
    pub center: [f64; 3],
    pub axis: [f64; 3],
    pub radius: f64,
    pub r_outer: f64,
    pub length: f64,
    pub turns: f64,
}

/// 3D magnetic domain mesh and compact quantized field frames for `View3D`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Mag3dDomainViz {
    pub comp: String,
    pub verts: Vec<[f32; 3]>,
    pub surf_tris: Vec<[u32; 3]>,
    pub tets: Vec<[u32; 4]>,
    pub elem_region: Vec<u32>,
    pub region_names: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub probes: Vec<MagProbe3dViz>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub coils: Vec<MagCoil3dViz>,
    pub frames: Vec<Mag3dFrame>,
}

/// All 3D magnetics visualization domains of a case.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Mag3dViz {
    pub domains: Vec<Mag3dDomainViz>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub sweep_name: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub sweep_unit: String,
}

pub fn has_mag_frames(v: &Option<MagViz>) -> bool {
    v.as_ref().is_some_and(|m| {
        m.domains.iter().any(|d| !d.frames.is_empty())
            || m.cores.iter().any(|c| !c.history.is_empty())
            || m.islands.iter().any(|isl| !isl.frames.is_empty())
            || m.devices.iter().any(|dev| !dev.frames.is_empty())
    })
}

pub fn has_mag3d_frames(v: &Option<Mag3dViz>) -> bool {
    v.as_ref().is_some_and(|m| m.domains.iter().any(|d| !d.frames.is_empty()))
}

/// True when the case has any magnetics field/device data that can be rendered in the 3D Animation view
/// (3D FE domains, 2D planar/axisymmetric FE domains, or 3D-anchored magnetic actuators).
pub fn has_mag_3d_overlay(mag: &Option<MagViz>, mag_3d: &Option<Mag3dViz>) -> bool {
    has_mag3d_frames(mag_3d)
        || mag.as_ref().is_some_and(|m| {
            m.domains.iter().any(|d| !d.frames.is_empty())
                || m.devices.iter().any(|d| d.anchor_3d.is_some() && !d.frames.is_empty())
        })
}

/// True when the case has primary/dedicated magnetics components (0D/2D/3D `mag_*` or dedicated
/// circuit-native magnetics like `el_solenoid` / `el_saturable_inductor`), as opposed to only a
/// plain RLC `el_inductor` or standard electric machine.
pub fn has_primary_mag(mag: &Option<MagViz>, mag_3d: &Option<Mag3dViz>) -> bool {
    has_mag3d_frames(mag_3d)
        || mag.as_ref().is_some_and(|m| {
            m.domains.iter().any(|d| !d.frames.is_empty())
                || m.cores.iter().any(|c| !c.history.is_empty())
                || m.islands.iter().any(|isl| !isl.frames.is_empty())
                || m.devices.iter().any(|d| d.dedicated && !d.frames.is_empty())
        })
}

/// Builds a generic complex [`FieldResult`] for the `Fields` tab from harmonic magnetic solutions.
pub fn build_harmonic_field_result(
    comp: impl Into<String>,
    name: impl Into<String>,
    unit: impl Into<String>,
    freqs: Vec<f64>,
    verts: Vec<[f32; 3]>,
    tris: Vec<[u32; 3]>,
    kinds: Vec<u8>,
    lines: Vec<[[f32; 3]; 2]>,
    points: Vec<[f32; 3]>,
    values: Vec<Vec<[f32; 2]>>,
) -> FieldResult {
    FieldResult {
        comp: comp.into(),
        name: name.into(),
        unit: unit.into(),
        freqs,
        verts,
        tris,
        kinds,
        lines,
        points,
        values,
        ..Default::default()
    }
}

/// Builds a [`FieldResult`] for a 2D planar (or meridional axisymmetric) harmonic magnetic sweep,
/// placing the mesh on the $z = 0$ plane with potential $A_z$ (or $u$) values per frequency.
pub fn build_harmonic_field_result_2d(
    comp: impl Into<String>,
    model: &Fem2dModel,
    freqs: &[f64],
    sols: &[Fem2dHarmonicSolution],
    probes: &[[f64; 2]],
) -> FieldResult {
    let verts: Vec<[f32; 3]> = model.nodes.iter().map(|p| [p[0] as f32, p[1] as f32, 0.0]).collect();
    let tris: Vec<[u32; 3]> = model.elems.iter().map(|e| [e[0] as u32, e[1] as u32, e[2] as u32]).collect();
    let kinds = vec![0u8; tris.len()];
    let lines: Vec<[[f32; 3]; 2]> = model
        .mesh
        .region_boundary_facets()
        .into_iter()
        .filter_map(|bf| {
            if bf.nodes.len() >= 2 { Some([verts[bf.nodes[0] as usize], verts[bf.nodes[1] as usize]]) } else { None }
        })
        .collect();
    let points: Vec<[f32; 3]> = probes.iter().map(|p| [p[0] as f32, p[1] as f32, 0.0]).collect();
    let values: Vec<Vec<[f32; 2]>> =
        sols.iter().map(|s| s.az.iter().map(|v| [v.re as f32, v.im as f32]).collect()).collect();
    build_harmonic_field_result(
        comp,
        "Vector potential Az",
        "Wb/m",
        freqs.to_vec(),
        verts,
        tris,
        kinds,
        lines,
        points,
        values,
    )
}
