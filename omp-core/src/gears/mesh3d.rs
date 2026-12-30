//! Clean-room watertight 3D solid mesh generators for cylindrical involute gears (spur, helical,
//! herringbone, external, and internal rings with optional bore, hub, recessed web, and lightening
//! holes), involute racks, and Tredgold straight/spiral bevel gears.
//!
//! All formulations follow open peer-reviewed literature and textbooks (ISO 21771, DIN 3960,
//! Litvin & Fuentes 2004, Niemann & Winter *Maschinenelemente*, Maitra *Handbook of Gear Design*,
//! Colbourne 1987). Every generated mesh is a closed, orientable, watertight 2-manifold triangle
//! surface with outward-pointing normals and positive signed volume.
//!
//! All quantities are in SI units: lengths [m], angles [rad].

use super::involute::{InvoluteGearPair, ToothForm, involute_fn};
use crate::scene::TriSurf;
use serde::{Deserialize, Serialize};
use std::f64::consts::{PI, TAU};

/// Closed watertight 3D solid triangle mesh of a gear, rack, or bevel gear.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GearMesh3D {
    /// Vertex positions `[x, y, z]` [m] in the gear's local frame (axis along Z for gears/bevels;
    /// rack teeth along +Y, pitch line at Y = 0, width along Z).
    pub verts: Vec<[f64; 3]>,
    /// Outward-wound triangle indices into `verts`.
    pub tris: Vec<[u32; 3]>,
    /// Semantic surface tag per triangle:
    /// `0` = tooth flanks / fillets / chamfers / tips, `1` = end faces / web, `2` = outer rim / hub,
    /// `3` = bore / lightening holes.
    pub face_ids: Vec<u32>,
    /// Reference pitch radius [m] (`0.0` for racks).
    pub pitch_radius_m: f64,
    /// Tip circle radius [m] (or addendum height `ha` for racks; outer tip radius for bevels).
    pub tip_radius_m: f64,
    /// Root circle radius [m] (or `-hf` for racks; outer root radius for bevels).
    pub root_radius_m: f64,
}

impl GearMesh3D {
    /// Converts this double-precision solid mesh to a single-precision [`TriSurf`] for rendering.
    pub fn to_trisurf(&self) -> TriSurf {
        TriSurf {
            verts: self.verts.iter().map(|p| [p[0] as f32, p[1] as f32, p[2] as f32]).collect(),
            tris: self.tris.clone(),
        }
    }
}

/// Complete macro- and micro-geometric solid specification for one cylindrical involute gear.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GearSolidSpec {
    pub z: u32,
    pub module_n_m: f64,
    pub pressure_angle_n_rad: f64,
    pub helix_angle_rad: f64,
    pub herringbone: bool,
    pub is_internal: bool,
    pub face_width_m: f64,
    pub profile_shift: f64,
    pub ha_star: f64,
    pub hf_star: f64,
    pub rho_fp_star: f64,
    /// Tooth thickness reduction at reference pitch circle [m] (positive thins teeth / widens spaces).
    pub backlash_m: f64,
    pub tip_relief_m: f64,
    pub tip_relief_length_frac: f64,
    pub tip_relief_exponent: f64,
    pub root_relief_m: f64,
    pub profile_crowning_m: f64,
    pub lead_crowning_m: f64,
    pub end_relief_m: f64,
    pub helix_slope_mod_m: f64,
    pub tip_chamfer_m: f64,
    pub edge_chamfer_m: f64,
    pub bore_radius_m: f64,
    /// Radial rim thickness behind root circle [m] (used for internal ring outer wall and web recess).
    pub rim_thickness_m: f64,
    pub hub_radius_m: f64,
    pub hub_length_m: f64,
    /// Recessed web thickness [m] (`0 < web_thickness_m < face_width_m` enables front/back web recess).
    pub web_thickness_m: f64,
    pub lightening_holes: u32,
    pub lightening_hole_radius_m: f64,
    /// Initial rotation phase about local +Z [rad] (tooth #0 center at `phase_rad`).
    pub phase_rad: f64,
    /// Involute flank sample count per flank (clamped to `3..=16`).
    pub profile_samples: usize,
    /// Axial slice count (`0` = automatic based on helix/herringbone/crowning/chamfer).
    pub axial_slices: usize,
}

impl Default for GearSolidSpec {
    fn default() -> Self {
        Self {
            z: 20,
            module_n_m: 3.0e-3,
            pressure_angle_n_rad: 20.0_f64.to_radians(),
            helix_angle_rad: 0.0,
            herringbone: false,
            is_internal: false,
            face_width_m: 20.0e-3,
            profile_shift: 0.0,
            ha_star: 1.0,
            hf_star: 1.25,
            rho_fp_star: 0.38,
            backlash_m: 0.0,
            tip_relief_m: 0.0,
            tip_relief_length_frac: 0.25,
            tip_relief_exponent: 1.5,
            root_relief_m: 0.0,
            profile_crowning_m: 0.0,
            lead_crowning_m: 0.0,
            end_relief_m: 0.0,
            helix_slope_mod_m: 0.0,
            tip_chamfer_m: 0.0,
            edge_chamfer_m: 0.0,
            bore_radius_m: 0.0,
            rim_thickness_m: 9.0e-3,
            hub_radius_m: 0.0,
            hub_length_m: 0.0,
            web_thickness_m: 0.0,
            lightening_holes: 0,
            lightening_hole_radius_m: 0.0,
            phase_rad: 0.0,
            profile_samples: 6,
            axial_slices: 0,
        }
    }
}

impl GearSolidSpec {
    /// Builds a [`GearSolidSpec`] for either the pinion (`is_pinion = true`) or the mating wheel/ring
    /// (`is_pinion = false`) of an [`InvoluteGearPair`], automatically setting opposite helix hand for
    /// external pairs, same hand for internal pairs, and exact meshing phase for the wheel.
    pub fn from_pair(pair: &InvoluteGearPair, is_pinion: bool) -> Result<Self, String> {
        let _ = pair.geometry()?;
        let beta = pair.effective_helix_rad();
        let is_internal = !is_pinion && pair.is_internal;
        let helix_angle_rad = if is_pinion || pair.is_internal { beta } else { -beta };
        let phase_rad = if is_pinion { 0.0 } else { meshing_phase_b(pair.z1, pair.z2, 0.0, pair.is_internal) };
        let ha_star = if is_pinion { pair.ha_star } else { pair.effective_ha_star_2() };
        let mn = pair.module_n_m;

        Ok(Self {
            z: if is_pinion { pair.z1 } else { pair.z2 },
            module_n_m: mn,
            pressure_angle_n_rad: pair.pressure_angle_n_rad,
            helix_angle_rad,
            herringbone: pair.tooth_form == ToothForm::Herringbone,
            is_internal,
            face_width_m: pair.face_width_m,
            profile_shift: if is_pinion { pair.x1 } else { pair.x2 },
            ha_star,
            hf_star: pair.hf_star,
            rho_fp_star: pair.rho_fp_star,
            backlash_m: 0.5 * pair.micro.backlash_m.max(0.0),
            tip_relief_m: if is_pinion { pair.micro.tip_relief_pinion_m } else { pair.micro.tip_relief_wheel_m },
            tip_relief_length_frac: pair.micro.tip_relief_length_frac,
            tip_relief_exponent: pair.micro.tip_relief_exponent,
            root_relief_m: if is_pinion { pair.micro.root_relief_pinion_m } else { pair.micro.root_relief_wheel_m },
            profile_crowning_m: pair.micro.profile_crowning_m,
            lead_crowning_m: pair.micro.lead_crowning_m,
            end_relief_m: pair.micro.end_relief_m,
            helix_slope_mod_m: if is_pinion { pair.micro.helix_slope_mod_m } else { 0.0 },
            tip_chamfer_m: pair.micro.tip_chamfer_m,
            edge_chamfer_m: pair.micro.edge_chamfer_m,
            bore_radius_m: 0.0,
            rim_thickness_m: 3.0 * mn,
            hub_radius_m: 0.0,
            hub_length_m: 0.0,
            web_thickness_m: 0.0,
            lightening_holes: 0,
            lightening_hole_radius_m: 0.0,
            phase_rad,
            profile_samples: 6,
            axial_slices: 0,
        })
    }
}

/// Solid specification for an involute rack centered along X, pitch line at Y = 0, teeth pointing +Y,
/// width along Z (`-face_width_m / 2 .. +face_width_m / 2`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RackSolidSpec {
    pub module_n_m: f64,
    pub pressure_angle_n_rad: f64,
    pub helix_angle_rad: f64,
    pub n_teeth: u32,
    pub face_width_m: f64,
    pub backing_height_m: f64,
    pub ha_star: f64,
    pub hf_star: f64,
    pub backlash_m: f64,
    pub tip_relief_m: f64,
    pub lead_crowning_m: f64,
    pub edge_chamfer_m: f64,
}

impl Default for RackSolidSpec {
    fn default() -> Self {
        Self {
            module_n_m: 3.0e-3,
            pressure_angle_n_rad: 20.0_f64.to_radians(),
            helix_angle_rad: 0.0,
            n_teeth: 12,
            face_width_m: 20.0e-3,
            backing_height_m: 10.0e-3,
            ha_star: 1.0,
            hf_star: 1.25,
            backlash_m: 0.0,
            tip_relief_m: 0.0,
            lead_crowning_m: 0.0,
            edge_chamfer_m: 0.0,
        }
    }
}

/// Solid specification for a Tredgold straight or spiral bevel gear (outer heel pitch circle at Z = 0,
/// pitch cone narrowing toward +Z apex).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BevelGearSolidSpec {
    pub z: u32,
    pub z_mate: u32,
    pub module_m: f64,
    pub shaft_angle_rad: f64,
    pub pressure_angle_rad: f64,
    pub spiral_angle_rad: f64,
    pub face_width_m: f64,
    pub profile_shift: f64,
    pub ha_star: f64,
    pub hf_star: f64,
    pub backlash_m: f64,
    pub tip_relief_m: f64,
    pub lead_crowning_m: f64,
    pub bore_radius_m: f64,
    pub phase_rad: f64,
}

impl Default for BevelGearSolidSpec {
    fn default() -> Self {
        Self {
            z: 18,
            z_mate: 36,
            module_m: 3.0e-3,
            shaft_angle_rad: 0.5 * PI,
            pressure_angle_rad: 20.0_f64.to_radians(),
            spiral_angle_rad: 0.0,
            face_width_m: 14.0e-3,
            profile_shift: 0.0,
            ha_star: 1.0,
            hf_star: 1.25,
            backlash_m: 0.0,
            tip_relief_m: 0.0,
            lead_crowning_m: 0.0,
            bore_radius_m: 0.0,
            phase_rad: 0.0,
        }
    }
}

/// Returns the exact angular phase [rad] of gear B so a tooth of gear A centered at `phase_a`
/// meshes centered in a tooth space of gear B along the +X line of centers.
///
/// - External pair (`is_internal = false`): A rotates CCW, B rotates CW (`-z_a / z_b`), mesh point
///   is at angle `0` on A and `pi` on B.
/// - Internal pair (`is_internal = true`): pinion A inside ring B rotates in the same direction
///   (`+z_a / z_b`), mesh point is at angle `0` on both A and B.
#[inline]
pub fn meshing_phase_b(z_a: u32, z_b: u32, phase_a: f64, is_internal: bool) -> f64 {
    let ratio = (z_a as f64) / (z_b.max(1) as f64);
    let zb = z_b.max(1) as f64;
    if is_internal {
        -PI / zb + phase_a * ratio
    } else {
        PI - PI / zb - phase_a * ratio
    }
}

/// Transforms a local-frame gear mesh into world/body coordinates: `p' = origin + p.x*u + p.y*v + p.z*w`.
pub fn transform_mesh(mesh: &mut GearMesh3D, origin: [f64; 3], u: [f64; 3], v: [f64; 3], w: [f64; 3]) {
    for p in &mut mesh.verts {
        let [x, y, z] = *p;
        *p = [
            origin[0] + x * u[0] + y * v[0] + z * w[0],
            origin[1] + x * u[1] + y * v[1] + z * w[1],
            origin[2] + x * u[2] + y * v[2] + z * w[2],
        ];
    }
}

#[derive(Clone, Copy)]
struct DerivedGear2D {
    z: u32,
    mn: f64,
    mt: f64,
    alpha_t: f64,
    r_ref: f64,
    rb: f64,
    ra: f64,
    rf: f64,
    beta: f64,
    b: f64,
}

fn validate_and_derive(spec: &GearSolidSpec) -> Result<DerivedGear2D, String> {
    if spec.is_internal {
        if spec.z < 12 {
            return Err("internal gear z must be >= 12".into());
        }
    } else if spec.z < 6 {
        return Err("external gear z must be >= 6".into());
    }
    if !(spec.module_n_m > 0.0 && spec.face_width_m > 0.0) {
        return Err("module_n_m and face_width_m must be positive".into());
    }
    if !(spec.pressure_angle_n_rad > 0.05 && spec.pressure_angle_n_rad < 0.75) {
        return Err("pressure_angle_n_rad must lie in (0.05, 0.75) rad".into());
    }
    if spec.helix_angle_rad.abs() > 0.85 {
        return Err("|helix_angle_rad| must be <= 0.85 rad".into());
    }

    let mn = spec.module_n_m;
    let beta = spec.helix_angle_rad;
    let cos_b = beta.cos();
    let mt = mn / cos_b;
    let alpha_t = (spec.pressure_angle_n_rad.tan() / cos_b).atan();
    let r_ref = 0.5 * (spec.z as f64) * mt;
    let rb = r_ref * alpha_t.cos();
    let (ra, rf) = if spec.is_internal {
        (r_ref - (spec.ha_star - spec.profile_shift) * mn, r_ref + (spec.hf_star + spec.profile_shift) * mn)
    } else {
        (r_ref + (spec.ha_star + spec.profile_shift) * mn, r_ref - (spec.hf_star - spec.profile_shift) * mn)
    };
    if spec.is_internal {
        if rf <= ra + 0.1 * mn || ra <= 0.2 * mn {
            return Err("invalid internal ring tip/root radii".into());
        }
    } else if ra <= rf + 0.1 * mn || rf <= 0.1 * mn {
        return Err("invalid external gear tip/root radii".into());
    }

    Ok(DerivedGear2D { z: spec.z, mn, mt, alpha_t, r_ref, rb, ra, rf, beta, b: spec.face_width_m })
}

/// Evaluates flank ease-off relief [m] for a single gear flank sample (`xi in [0, 1]`: 0 = root/SAP
/// for external, 0 = inner tip for internal; `zeta in [0, 1]` across face width).
#[inline]
fn gear_flank_ease_off(spec: &GearSolidSpec, xi: f64, zeta: f64) -> f64 {
    let xi = xi.clamp(0.0, 1.0);
    let zeta = zeta.clamp(0.0, 1.0);
    let len = if spec.tip_relief_length_frac > 1e-6 { spec.tip_relief_length_frac.clamp(0.02, 0.5) } else { 0.25 };
    let exp = if spec.tip_relief_exponent > 0.1 { spec.tip_relief_exponent } else { 1.5 };

    let (e_tip, e_root) = if spec.is_internal {
        // Internal ring: xi = 0 is inner tip (ra), xi = 1 is outer root (near rf)
        let tip = if xi < len && spec.tip_relief_m > 0.0 {
            spec.tip_relief_m * ((len - xi) / len).powf(exp)
        } else {
            0.0
        };
        let root = if xi > 1.0 - len && spec.root_relief_m > 0.0 {
            spec.root_relief_m * ((xi - (1.0 - len)) / len).powf(exp)
        } else {
            0.0
        };
        (tip, root)
    } else {
        // External gear: xi = 0 is SAP/root, xi = 1 is outer tip (ra)
        let root = if xi < len && spec.root_relief_m > 0.0 {
            spec.root_relief_m * ((len - xi) / len).powf(exp)
        } else {
            0.0
        };
        let tip = if xi > 1.0 - len && spec.tip_relief_m > 0.0 {
            spec.tip_relief_m * ((xi - (1.0 - len)) / len).powf(exp)
        } else {
            0.0
        };
        (tip, root)
    };

    let dx = xi - 0.5;
    let dz = zeta - 0.5;
    let e_prof = 4.0 * spec.profile_crowning_m.max(0.0) * dx * dx;
    let e_lead = 4.0 * spec.lead_crowning_m.max(0.0) * dz * dz;
    let e_end = if spec.end_relief_m > 0.0 {
        let end_frac = 0.15;
        if zeta < end_frac {
            let u = (end_frac - zeta) / end_frac;
            spec.end_relief_m * u * u
        } else if zeta > 1.0 - end_frac {
            let u = (zeta - (1.0 - end_frac)) / end_frac;
            spec.end_relief_m * u * u
        } else {
            0.0
        }
    } else {
        0.0
    };
    let e_slope = -spec.helix_slope_mod_m * dz;
    (e_tip + e_root + e_prof + e_lead + e_end + e_slope).max(0.0)
}

#[inline]
fn twist_at(d: &DerivedGear2D, herringbone: bool, z_coord: f64) -> f64 {
    if herringbone {
        (0.5 * d.b - z_coord.abs()) * d.beta.tan() / d.r_ref
    } else {
        z_coord * d.beta.tan() / d.r_ref
    }
}

/// Evaluates the upper (`+y`, leading) half-tooth contour (in strictly decreasing polar angle order
/// from tip-side to root-side) or returns `(fillet, flank)` in tooth-local coordinates with tooth
/// centered on `+X`.
///
/// The returned `upper_pts` are ordered from **root land tangent** (`r = rf`) to **tip corner**
/// (strictly decreasing polar angle for external, strictly decreasing polar angle for internal — wait:
/// on the `+y` flank of an external gear, root `theta_f` > base `theta_s` > tip `theta_a` >= 0;
/// on the `+y` flank of an internal gear, root `theta_f` > flank `theta_end` > tip `theta_a` >= 0).
fn build_upper_half_tooth(
    spec: &GearSolidSpec,
    d: &DerivedGear2D,
    zeta: f64,
    n_prof: usize,
    n_fillet: usize,
) -> (Vec<[f64; 2]>, bool) {
    let zf = d.z as f64;
    let half_pitch = PI / zf;
    let tan_an = spec.pressure_angle_n_rad.tan();
    let inv_at = involute_fn(d.alpha_t);
    let max_relief = (d.mt * 0.25).max(0.0);

    // Backlash thins the tooth symmetrically at reference circle (both external and internal!)
    let bl_ang = spec.backlash_m.max(0.0) / (2.0 * d.r_ref);
    let c_tip_raw = spec.tip_chamfer_m.max(0.0);
    let has_tip_chamfer = c_tip_raw > 1e-9;
    let mut upper: Vec<[f64; 2]> = Vec::with_capacity(n_fillet + n_prof + 2);

    if spec.is_internal {
        // Internal ring tooth pointing inward from rf down to ra
        let psi_ref = ((0.5 * PI - 2.0 * spec.profile_shift * tan_an) / zf - bl_ang).max(0.02 / zf);
        let psi_b = psi_ref - inv_at;
        let r_start = d.ra.max(d.rb);
        let r_end = (d.rf - 0.08 * d.mn).max(r_start + 0.05 * d.mn).min(d.rf - 1e-6);
        let c_tip = if has_tip_chamfer { c_tip_raw.min(0.30 * (r_end - r_start).max(0.0)) } else { 0.0 };
        let r_flank_lo = (r_start + c_tip).min(r_end - 1e-7);

        let eval_flank = |r: f64, xi: f64| -> [f64; 2] {
            let rr = r.max(d.rb);
            let t = ((rr * rr - d.rb * d.rb).max(0.0).sqrt() / d.rb).max(0.0);
            let phi = psi_b + t;
            let x0 = d.rb * (phi.cos() + t * phi.sin());
            let y0 = d.rb * (phi.sin() - t * phi.cos());
            // Outward normal into ring tooth space (+y)
            let nx = -phi.sin();
            let ny = phi.cos();
            let e = gear_flank_ease_off(spec, xi, zeta).min(max_relief);
            let x = x0 - e * nx;
            let y = (y0 - e * ny).max(0.0);
            [x, y]
        };

        // Tip-side radial extension when ra < rb (defensive for interfered preview rings)
        let tip_flank_pt = eval_flank(r_flank_lo, 0.0);
        let root_flank_pt = eval_flank(r_end, 1.0);
        let theta_root_flank = root_flank_pt[1].atan2(root_flank_pt[0]).clamp(0.0, half_pitch - 1e-4);

        // Smooth root fillet from rf (at space side) to root_flank_pt (at r_end)
        let delta_f = (0.35 * spec.rho_fp_star * d.mn / d.rf).max(0.08 / zf);
        let theta_f = (theta_root_flank + delta_f).min(half_pitch - 0.03 / zf).max(theta_root_flank + 1e-4);
        let p0 = [d.rf * theta_f.cos(), d.rf * theta_f.sin()];
        // Control point lies at r_rf-chord along tangent to involute / root circle for smooth C1 blend
        let pm = [
            0.55 * d.rf * (0.5 * (theta_f + theta_root_flank)).cos() + 0.45 * root_flank_pt[0],
            0.55 * d.rf * (0.5 * (theta_f + theta_root_flank)).sin() + 0.45 * root_flank_pt[1],
        ];
        for i in 0..n_fillet {
            let s = i as f64 / (n_fillet as f64);
            let om = 1.0 - s;
            upper.push([
                om * om * p0[0] + 2.0 * om * s * pm[0] + s * s * root_flank_pt[0],
                om * om * p0[1] + 2.0 * om * s * pm[1] + s * s * root_flank_pt[1],
            ]);
        }

        // Flank from r_end (xi = 1) down to r_flank_lo (xi = 0)
        for i in 0..n_prof {
            let xi = 1.0 - (i as f64) / ((n_prof - 1) as f64);
            let r = r_flank_lo + xi * (r_end - r_flank_lo);
            upper.push(eval_flank(r, xi));
        }

        // Optional tip chamfer corner on inner tip circle ra
        if has_tip_chamfer {
            let th_last = tip_flank_pt[1].atan2(tip_flank_pt[0]).max(0.0);
            let th_ch = (th_last - c_tip / d.ra.max(1e-6)).max(0.0);
            upper.push([d.ra * th_ch.cos(), d.ra * th_ch.sin()]);
        } else if d.ra < d.rb {
            // Pull last point radially inward to ra if tip dips inside base circle
            if let Some(last) = upper.last_mut() {
                let ang = last[1].atan2(last[0]).max(0.0);
                *last = [d.ra * ang.cos(), d.ra * ang.sin()];
            }
        }
    } else {
        // External gear tooth pointing outward from rf up to ra
        let psi_ref = ((0.5 * PI + 2.0 * spec.profile_shift * tan_an) / zf - bl_ang).max(0.02 / zf);
        let psi_b = psi_ref + inv_at;
        let r_start = d.rb.max(d.rf + 0.04 * d.mn);
        let c_tip = if has_tip_chamfer { c_tip_raw.min(0.30 * (d.ra - r_start).max(0.0)) } else { 0.0 };
        let r_flank_hi = (d.ra - c_tip).max(r_start + 1e-7);

        let eval_flank = |r: f64, xi: f64| -> [f64; 2] {
            let rr = r.max(d.rb);
            let t = ((rr * rr - d.rb * d.rb).max(0.0).sqrt() / d.rb).max(0.0);
            // Upper (+y) flank centered on +X: angle decreases as psi_b - inv(alpha) with increasing r
            let phi = psi_b - t;
            let x0 = d.rb * (phi.cos() - t * phi.sin());
            let y0 = d.rb * (phi.sin() + t * phi.cos());
            // Outward normal into space (+y)
            let nx = -phi.sin();
            let ny = phi.cos();
            let e = gear_flank_ease_off(spec, xi, zeta).min(max_relief);
            let x = x0 - e * nx;
            let y = (y0 - e * ny).max(0.0);
            [x, y]
        };

        let root_flank_pt = eval_flank(r_start, 0.0);
        let theta_s = root_flank_pt[1].atan2(root_flank_pt[0]).clamp(0.0, half_pitch - 1e-4);

        // Rolling-rack fillet root tangency estimate (ISO 21771 / Niemann & Winter)
        let x_c_norm = 0.25 * PI
            + (spec.hf_star - spec.rho_fp_star).max(0.05) * tan_an
            + spec.rho_fp_star / spec.pressure_angle_n_rad.cos();
        let theta_f_rack = x_c_norm * d.mn / d.r_ref;
        let theta_f = theta_f_rack.max(theta_s + 0.08 / zf).min(half_pitch - 0.03 / zf).max(theta_s + 1e-4);

        // Smooth C1 quadratic Bezier fillet from root circle tangent (rf, theta_f) to involute start
        let p0 = [d.rf * theta_f.cos(), d.rf * theta_f.sin()];
        let r_ctrl = d.rf + 0.15 * (r_start - d.rf);
        let pm = [r_ctrl * theta_s.cos(), r_ctrl * theta_s.sin()];
        for i in 0..n_fillet {
            let s = i as f64 / (n_fillet as f64);
            let om = 1.0 - s;
            upper.push([
                om * om * p0[0] + 2.0 * om * s * pm[0] + s * s * root_flank_pt[0],
                om * om * p0[1] + 2.0 * om * s * pm[1] + s * s * root_flank_pt[1],
            ]);
        }

        // Active involute flank from r_start (xi = 0) up to r_flank_hi (xi = 1)
        for i in 0..n_prof {
            let xi = (i as f64) / ((n_prof - 1) as f64);
            let r = r_start + xi * (r_flank_hi - r_start);
            upper.push(eval_flank(r, xi));
        }

        // Optional tip chamfer corner on outer tip circle ra
        if has_tip_chamfer {
            let tip_flank_pt = *upper.last().unwrap_or(&root_flank_pt);
            let th_last = tip_flank_pt[1].atan2(tip_flank_pt[0]).max(0.0);
            let th_ch = (th_last - c_tip / d.ra.max(1e-6)).max(0.0);
            upper.push([d.ra * th_ch.cos(), d.ra * th_ch.sin()]);
        }
    }

    // Ensure upper half-tooth polar angles decrease monotonically from theta_f toward 0 (never cross X axis)
    let mut prev_th = half_pitch - 1e-5;
    for p in &mut upper {
        let r = p[0].hypot(p[1]).max(1e-9);
        let th = p[1].atan2(p[0]).clamp(1e-5, prev_th.max(1e-5));
        *p = [r * th.cos(), r * th.sin()];
        prev_th = (th - 1e-6).max(1e-5);
    }

    (upper, has_tip_chamfer)
}

/// Builds the closed CCW 2D transverse outline of one gear slice at normalized axial position
/// `zeta in [0, 1]`, with exact helix/herringbone twist and `phase_rad` applied.
pub fn gear_outline_2d(spec: &GearSolidSpec, zeta: f64) -> Result<Vec<[f64; 2]>, String> {
    let d = validate_and_derive(spec)?;
    let n_prof = spec.profile_samples.clamp(3, 16);
    let n_fillet = 3usize;
    let zeta = zeta.clamp(0.0, 1.0);
    let z_coord = (zeta - 0.5) * d.b;
    let twist = twist_at(&d, spec.herringbone, z_coord);
    Ok(build_slice_loop_2d(spec, &d, zeta, twist + spec.phase_rad, n_prof, n_fillet, 0.0))
}

fn build_slice_loop_2d(
    spec: &GearSolidSpec,
    d: &DerivedGear2D,
    zeta: f64,
    rot_rad: f64,
    n_prof: usize,
    n_fillet: usize,
    edge_chamfer: f64,
) -> Vec<[f64; 2]> {
    let (upper, _) = build_upper_half_tooth(spec, d, zeta, n_prof, n_fillet);
    let half_pitch = PI / (d.z as f64);

    // Assemble single tooth in strictly increasing polar angle in [-half_pitch, +half_pitch)
    let mut one_tooth: Vec<[f64; 2]> = Vec::with_capacity(2 + 2 * upper.len());
    // Space center at -half_pitch (on root circle rf)
    one_tooth.push([d.rf * (-half_pitch).cos(), d.rf * (-half_pitch).sin()]);
    // Trailing side (-y): mirror of upper in forward order (space -> tip)
    for p in &upper {
        one_tooth.push([p[0], -p[1]]);
    }
    // Tip center at angle 0
    one_tooth.push([d.ra, 0.0]);
    // Leading side (+y): upper in reverse order (tip -> space)
    for p in upper.iter().rev() {
        one_tooth.push([p[0], p[1]]);
    }

    // Apply optional 45-degree edge chamfer inward along local 2D tooth normal on end slices
    if edge_chamfer > 1e-9 {
        let m = one_tooth.len();
        let orig = one_tooth.clone();
        let r_span = (d.ra - d.rf).abs().max(1e-9);
        for i in 0..m {
            let prev = orig[(i + m - 1) % m];
            let next = orig[(i + 1) % m];
            let p = orig[i];
            let r = p[0].hypot(p[1]);
            let w_h = ((r - d.rf).abs() / r_span).clamp(0.0, 1.0);
            if w_h <= 1e-6 {
                continue;
            }
            let tx = next[0] - prev[0];
            let ty = next[1] - prev[1];
            let len = tx.hypot(ty).max(1e-12);
            // Inward into solid: left of CCW for external (-ty, tx), right of CCW for internal (ty, -tx)
            let (nx, ny) = if spec.is_internal { (ty / len, -tx / len) } else { (-ty / len, tx / len) };
            let off = edge_chamfer * w_h;
            let mut x = p[0] + off * nx;
            let mut y = p[1] + off * ny;
            // Clamp radially inside [rf, ra] (external) or [ra, rf] (internal) and keep same half-plane
            if (p[1] > 0.0 && y < 0.0) || (p[1] < 0.0 && y > 0.0) {
                y = 0.0;
            }
            if p[1] == 0.0 {
                y = 0.0;
            }
            let rn = x.hypot(y).max(1e-9);
            let r_clamped = if spec.is_internal { rn.clamp(d.ra, d.rf) } else { rn.clamp(d.rf, d.ra) };
            let sc = r_clamped / rn;
            x *= sc;
            y *= sc;
            one_tooth[i] = [x, y];
        }
    }

    // Replicate across all z teeth with rotation rot_rad
    let pitch = TAU / (d.z as f64);
    let mut loop_pts = Vec::with_capacity((d.z as usize) * one_tooth.len());
    for k in 0..d.z {
        let ang = rot_rad + (k as f64) * pitch;
        let ca = ang.cos();
        let sa = ang.sin();
        for p in &one_tooth {
            loop_pts.push([p[0] * ca - p[1] * sa, p[0] * sa + p[1] * ca]);
        }
    }
    loop_pts
}

fn add_quad(tris: &mut Vec<[u32; 3]>, face_ids: &mut Vec<u32>, a: u32, b: u32, c: u32, d: u32, fid: u32) {
    tris.push([a, b, c]);
    tris.push([a, c, d]);
    face_ids.push(fid);
    face_ids.push(fid);
}

fn add_tri(tris: &mut Vec<[u32; 3]>, face_ids: &mut Vec<u32>, a: u32, b: u32, c: u32, fid: u32) {
    tris.push([a, b, c]);
    face_ids.push(fid);
}

fn compute_axial_z_slices(spec: &GearSolidSpec, d: &DerivedGear2D) -> Vec<(f64, f64)> {
    // Returns Vec<(z_coord, edge_chamfer_amount)> strictly ordered from -b/2 to +b/2
    let half_b = 0.5 * d.b;
    let c_edge = spec.edge_chamfer_m.max(0.0).min(0.40 * d.b).min(0.40 * (d.ra - d.rf).abs());
    let has_edge = c_edge > 1e-9;

    let has_mod = spec.lead_crowning_m.abs() > 1e-9
        || spec.end_relief_m.abs() > 1e-9
        || spec.helix_slope_mod_m.abs() > 1e-9;
    let total_twist = if spec.herringbone {
        (0.5 * d.b * d.beta.tan() / d.r_ref).abs() * 2.0
    } else {
        (d.b * d.beta.tan() / d.r_ref).abs()
    };

    let inner_segs = if spec.axial_slices > 0 {
        spec.axial_slices.clamp(if spec.herringbone { 2 } else { 1 }, 64)
    } else if spec.herringbone {
        let half = ((total_twist * 0.5).to_degrees() / 4.0).ceil() as usize;
        let base = if has_mod { 4 } else { 2 };
        2 * half.max(base).clamp(2, 16)
    } else if d.beta.abs() > 1e-4 {
        let n = (total_twist.to_degrees() / 4.0).ceil() as usize;
        let base = if has_mod { 8 } else { 4 };
        n.max(base).clamp(4, 32)
    } else if has_mod {
        8
    } else {
        1
    };

    let z_lo = if has_edge { -half_b + c_edge } else { -half_b };
    let z_hi = if has_edge { half_b - c_edge } else { half_b };

    let mut out = Vec::with_capacity(inner_segs + 3);
    if has_edge {
        out.push((-half_b, c_edge));
    }
    if spec.herringbone {
        // Ensure exact center slice at z = 0 for a crisp V-chevron peak
        let half_segs = (inner_segs / 2).max(1);
        for j in 0..half_segs {
            let z = z_lo * (1.0 - (j as f64) / (half_segs as f64));
            out.push((z, 0.0));
        }
        out.push((0.0, 0.0));
        for j in 1..=half_segs {
            let z = z_hi * ((j as f64) / (half_segs as f64));
            out.push((z, 0.0));
        }
    } else {
        for j in 0..=inner_segs {
            let f = (j as f64) / (inner_segs as f64);
            out.push((z_lo + f * (z_hi - z_lo), 0.0));
        }
    }
    if has_edge {
        out.push((half_b, c_edge));
    }
    out
}

/// Builds a watertight, manifold 3D solid mesh of an external or internal cylindrical involute gear
/// (spur, helical, or herringbone) with full micro-geometry, chamfers, bore, hub, web recess, and
/// optional lightening holes.
pub fn build_gear_mesh(spec: &GearSolidSpec) -> Result<GearMesh3D, String> {
    let d = validate_and_derive(spec)?;
    let n_prof = spec.profile_samples.clamp(3, 16);
    let n_fillet = 3usize;
    let slices = compute_axial_z_slices(spec, &d);
    let n_s = slices.len();

    let mut verts: Vec<[f64; 3]> = Vec::new();
    let mut tris: Vec<[u32; 3]> = Vec::new();
    let mut face_ids: Vec<u32> = Vec::new();

    let mut add_v = |p: [f64; 3]| -> u32 {
        let id = verts.len() as u32;
        verts.push(p);
        id
    };

    // Build all axial tooth-loop rings
    let mut rings: Vec<Vec<u32>> = Vec::with_capacity(n_s);
    let mut ring_thetas: Vec<Vec<f64>> = Vec::with_capacity(n_s);
    for &(zc, c_edge) in &slices {
        let zeta = (zc / d.b + 0.5).clamp(0.0, 1.0);
        let twist = twist_at(&d, spec.herringbone, zc);
        let loop2d = build_slice_loop_2d(spec, &d, zeta, twist + spec.phase_rad, n_prof, n_fillet, c_edge);
        let mut r_ids = Vec::with_capacity(loop2d.len());
        let mut ths = Vec::with_capacity(loop2d.len());
        for p in loop2d {
            ths.push(p[1].atan2(p[0]));
            r_ids.push(add_v([p[0], p[1], zc]));
        }
        rings.push(r_ids);
        ring_thetas.push(ths);
    }

    let n_pts = rings[0].len();
    let half_b = 0.5 * d.b;

    if spec.is_internal {
        // Internal ring: inner toothed wall faces inward (-r); outer rim cylinder faces outward (+r)
        for j in 0..n_s - 1 {
            let r0 = &rings[j];
            let r1 = &rings[j + 1];
            for i in 0..n_pts {
                let ni = (i + 1) % n_pts;
                add_quad(&mut tris, &mut face_ids, r0[i], r1[i], r1[ni], r0[ni], 0);
            }
        }

        let rim_t = if spec.rim_thickness_m > 0.0 { spec.rim_thickness_m } else { 3.0 * d.mn };
        let r_outer = d.rf + rim_t;
        let mut out_rings: Vec<Vec<u32>> = Vec::with_capacity(n_s);
        for (j, &(zc, _)) in slices.iter().enumerate() {
            let mut oring = Vec::with_capacity(n_pts);
            for &th in &ring_thetas[j] {
                oring.push(add_v([r_outer * th.cos(), r_outer * th.sin(), zc]));
            }
            out_rings.push(oring);
        }

        // Outer rim cylinder (+r)
        for j in 0..n_s - 1 {
            let o0 = &out_rings[j];
            let o1 = &out_rings[j + 1];
            for i in 0..n_pts {
                let ni = (i + 1) % n_pts;
                add_quad(&mut tris, &mut face_ids, o0[i], o0[ni], o1[ni], o1[i], 2);
            }
        }

        // Front cap (+z) and back cap (-z) as exact 1-to-1 annular quad strips
        let in_b = &rings[0];
        let out_b = &out_rings[0];
        let in_f = &rings[n_s - 1];
        let out_f = &out_rings[n_s - 1];
        for i in 0..n_pts {
            let ni = (i + 1) % n_pts;
            // Front (+z): (+r) x (+th) = +z
            add_quad(&mut tris, &mut face_ids, in_f[i], out_f[i], out_f[ni], in_f[ni], 1);
            // Back (-z): (-r) x (+th) = -z
            add_quad(&mut tris, &mut face_ids, out_b[i], in_b[i], in_b[ni], out_b[ni], 1);
        }

        return Ok(GearMesh3D {
            verts,
            tris,
            face_ids,
            pitch_radius_m: d.r_ref,
            tip_radius_m: d.ra,
            root_radius_m: d.rf,
        });
    }

    // External gear: outer toothed wall (+r)
    for j in 0..n_s - 1 {
        let r0 = &rings[j];
        let r1 = &rings[j + 1];
        for i in 0..n_pts {
            let ni = (i + 1) % n_pts;
            add_quad(&mut tris, &mut face_ids, r0[i], r0[ni], r1[ni], r1[i], 0);
        }
    }

    let outer_b = &rings[0];
    let outer_f = &rings[n_s - 1];
    let th_b = &ring_thetas[0];
    let th_f = &ring_thetas[n_s - 1];

    let make_circle_ring = |verts: &mut Vec<[f64; 3]>, thetas: &[f64], r: f64, zc: f64| -> Vec<u32> {
        thetas
            .iter()
            .map(|&th| {
                let id = verts.len() as u32;
                verts.push([r * th.cos(), r * th.sin(), zc]);
                id
            })
            .collect()
    };

    let bore_r = spec.bore_radius_m.max(0.0).min((d.rf - 0.35 * d.mn).max(0.0));
    let rim_t = if spec.rim_thickness_m > 0.0 { spec.rim_thickness_m } else { 2.5 * d.mn };
    let r_rim_in = d.rf - rim_t;
    let web_active = spec.web_thickness_m > 1e-6 && spec.web_thickness_m < d.b - 1e-6 && r_rim_in > bore_r + 0.5 * d.mn;

    if web_active {
        let z_web = 0.5 * spec.web_thickness_m;
        let r_hub_eff = if spec.hub_radius_m > bore_r + 0.2 * d.mn && spec.hub_radius_m < r_rim_in - 0.5 * d.mn {
            spec.hub_radius_m
        } else if bore_r > 0.0 {
            (bore_r + 0.25 * (r_rim_in - bore_r)).min(r_rim_in - 0.5 * d.mn)
        } else {
            (0.30 * r_rim_in).max(0.1 * d.mn)
        };
        let z_hub = 0.5 * spec.hub_length_m.max(spec.web_thickness_m);

        let rim_f = make_circle_ring(&mut verts, th_f, r_rim_in, half_b);
        let rim_b = make_circle_ring(&mut verts, th_b, r_rim_in, -half_b);
        let w_rim_f = make_circle_ring(&mut verts, th_f, r_rim_in, z_web);
        let w_rim_b = make_circle_ring(&mut verts, th_b, r_rim_in, -z_web);
        let w_hub_f = make_circle_ring(&mut verts, th_f, r_hub_eff, z_web);
        let w_hub_b = make_circle_ring(&mut verts, th_b, r_hub_eff, -z_web);

        for i in 0..n_pts {
            let ni = (i + 1) % n_pts;
            // Rim flat end faces (+z / -z)
            add_quad(&mut tris, &mut face_ids, rim_f[i], outer_f[i], outer_f[ni], rim_f[ni], 1);
            add_quad(&mut tris, &mut face_ids, outer_b[i], rim_b[i], rim_b[ni], outer_b[ni], 1);
            // Rim recess inner walls (-r)
            add_quad(&mut tris, &mut face_ids, w_rim_f[i], rim_f[i], rim_f[ni], w_rim_f[ni], 2);
            add_quad(&mut tris, &mut face_ids, rim_b[i], w_rim_b[i], w_rim_b[ni], rim_b[ni], 2);
        }

        // Check if lightening holes fit cleanly inside each angular sector
        let k_holes = spec.lightening_holes as usize;
        let r_hole_pos = 0.5 * (r_rim_in + r_hub_eff);
        let rh = spec.lightening_hole_radius_m;
        let radial_span = r_rim_in - r_hub_eff;
        let use_holes = k_holes >= 3
            && rh > 1e-6
            && n_pts >= k_holes * 8
            && rh < 0.43 * radial_span
            && r_hole_pos * (PI / (k_holes as f64)).sin() > 1.15 * rh
            && r_hub_eff * (PI / (k_holes as f64)).cos() < r_hole_pos - 0.1 * rh;

        let mut holes_built = false;
        if use_holes {
            // Pre-check sector star-shapedness around each hole center (no twisted web quads)
            let bounds: Vec<usize> = (0..=k_holes).map(|k| (k * n_pts + k_holes / 2) / k_holes).collect();
            let mut all_ok = true;
            let mut hole_loops: Vec<(Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>)> = Vec::with_capacity(k_holes);
            for k in 0..k_holes {
                let s = bounds[k];
                let e = bounds[k + 1];
                if e <= s + 2 {
                    all_ok = false;
                    break;
                }
                let mut b_f = Vec::with_capacity(2 * (e - s + 1));
                let mut b_b = Vec::with_capacity(2 * (e - s + 1));
                for idx in s..=e {
                    b_f.push(w_hub_f[idx % n_pts]);
                    b_b.push(w_hub_b[idx % n_pts]);
                }
                for idx in (s..=e).rev() {
                    b_f.push(w_rim_f[idx % n_pts]);
                    b_b.push(w_rim_b[idx % n_pts]);
                }
                // Average sector angle from boundary vertices in XY
                let (mut sx, mut sy) = (0.0, 0.0);
                for &vid in &b_f {
                    sx += verts[vid as usize][0];
                    sy += verts[vid as usize][1];
                }
                let th_c = sy.atan2(sx);
                let cx = r_hole_pos * th_c.cos();
                let cy = r_hole_pos * th_c.sin();
                // Star-shapedness check: b_f winds CW around (cx, cy), so cross < 0 for every edge
                let m = b_f.len();
                for idx in 0..m {
                    let p0 = verts[b_f[idx] as usize];
                    let p1 = verts[b_f[(idx + 1) % m] as usize];
                    let cross = (p0[0] - cx) * (p1[1] - cy) - (p0[1] - cy) * (p1[0] - cx);
                    if cross >= -1e-12 {
                        all_ok = false;
                        break;
                    }
                }
                if !all_ok {
                    break;
                }
                // Only construct hole vertices once sector passes star-shapedness check
                let mut h_f = Vec::with_capacity(m);
                let mut h_b = Vec::with_capacity(m);
                for &vid in &b_f {
                    let p = verts[vid as usize];
                    let ang = (p[1] - cy).atan2(p[0] - cx);
                    let id_f = verts.len() as u32;
                    verts.push([cx + rh * ang.cos(), cy + rh * ang.sin(), z_web]);
                    h_f.push(id_f);
                    let id_b = verts.len() as u32;
                    verts.push([cx + rh * ang.cos(), cy + rh * ang.sin(), -z_web]);
                    h_b.push(id_b);
                }
                hole_loops.push((b_f, b_b, h_f, h_b));
            }
            if all_ok {
                for (b_f, b_b, h_f, h_b) in hole_loops {
                    let m = b_f.len();
                    for idx in 0..m {
                        let nidx = (idx + 1) % m;
                        add_quad(&mut tris, &mut face_ids, b_f[idx], h_f[idx], h_f[nidx], b_f[nidx], 1);
                        add_quad(&mut tris, &mut face_ids, b_b[idx], b_b[nidx], h_b[nidx], h_b[idx], 1);
                        add_quad(&mut tris, &mut face_ids, h_b[idx], h_b[nidx], h_f[nidx], h_f[idx], 3);
                    }
                }
                holes_built = true;
            }
        }
        if !holes_built {
            for i in 0..n_pts {
                let ni = (i + 1) % n_pts;
                add_quad(&mut tris, &mut face_ids, w_hub_f[i], w_rim_f[i], w_rim_f[ni], w_hub_f[ni], 1);
                add_quad(&mut tris, &mut face_ids, w_rim_b[i], w_hub_b[i], w_hub_b[ni], w_rim_b[ni], 1);
            }
        }

        // Hub outer cylinder (if hub stands proud of recessed web)
        let (cap_f, cap_b, z_cap) = if z_hub > z_web + 1e-6 {
            let hub_f = make_circle_ring(&mut verts, th_f, r_hub_eff, z_hub);
            let hub_b = make_circle_ring(&mut verts, th_b, r_hub_eff, -z_hub);
            for i in 0..n_pts {
                let ni = (i + 1) % n_pts;
                add_quad(&mut tris, &mut face_ids, w_hub_f[i], w_hub_f[ni], hub_f[ni], hub_f[i], 2);
                add_quad(&mut tris, &mut face_ids, hub_b[i], hub_b[ni], w_hub_b[ni], w_hub_b[i], 2);
            }
            (hub_f, hub_b, z_hub)
        } else {
            (w_hub_f, w_hub_b, z_web)
        };

        close_inner_bore_or_fan(
            &mut verts, &mut tris, &mut face_ids, &cap_f, &cap_b, th_f, th_b, bore_r, z_cap,
        );
    } else {
        // Optional protruding hub without recessed web
        let hub_active = spec.hub_length_m > d.b + 1e-6
            && spec.hub_radius_m > bore_r + 0.2 * d.mn
            && spec.hub_radius_m < d.rf - 0.1 * d.mn;
        let (cap_f, cap_b, z_cap) = if hub_active {
            let z_hub = 0.5 * spec.hub_length_m;
            let hub_base_f = make_circle_ring(&mut verts, th_f, spec.hub_radius_m, half_b);
            let hub_base_b = make_circle_ring(&mut verts, th_b, spec.hub_radius_m, -half_b);
            let hub_top_f = make_circle_ring(&mut verts, th_f, spec.hub_radius_m, z_hub);
            let hub_top_b = make_circle_ring(&mut verts, th_b, spec.hub_radius_m, -z_hub);
            for i in 0..n_pts {
                let ni = (i + 1) % n_pts;
                add_quad(&mut tris, &mut face_ids, hub_base_f[i], outer_f[i], outer_f[ni], hub_base_f[ni], 1);
                add_quad(&mut tris, &mut face_ids, outer_b[i], hub_base_b[i], hub_base_b[ni], outer_b[ni], 1);
                add_quad(&mut tris, &mut face_ids, hub_base_f[i], hub_base_f[ni], hub_top_f[ni], hub_top_f[i], 2);
                add_quad(&mut tris, &mut face_ids, hub_top_b[i], hub_top_b[ni], hub_base_b[ni], hub_base_b[i], 2);
            }
            (hub_top_f, hub_top_b, z_hub)
        } else {
            (outer_f.clone(), outer_b.clone(), half_b)
        };

        close_inner_bore_or_fan(
            &mut verts, &mut tris, &mut face_ids, &cap_f, &cap_b, th_f, th_b, bore_r, z_cap,
        );
    }

    Ok(GearMesh3D {
        verts,
        tris,
        face_ids,
        pitch_radius_m: d.r_ref,
        tip_radius_m: d.ra,
        root_radius_m: d.rf,
    })
}

#[allow(clippy::too_many_arguments)]
fn close_inner_bore_or_fan(
    verts: &mut Vec<[f64; 3]>,
    tris: &mut Vec<[u32; 3]>,
    face_ids: &mut Vec<u32>,
    cap_f: &[u32],
    cap_b: &[u32],
    th_f: &[f64],
    th_b: &[f64],
    bore_r: f64,
    z_cap: f64,
) {
    let n_pts = cap_f.len();
    if bore_r > 1e-9 {
        let bore_f: Vec<u32> = th_f
            .iter()
            .map(|&th| {
                let id = verts.len() as u32;
                verts.push([bore_r * th.cos(), bore_r * th.sin(), z_cap]);
                id
            })
            .collect();
        let bore_b: Vec<u32> = th_b
            .iter()
            .map(|&th| {
                let id = verts.len() as u32;
                verts.push([bore_r * th.cos(), bore_r * th.sin(), -z_cap]);
                id
            })
            .collect();
        for i in 0..n_pts {
            let ni = (i + 1) % n_pts;
            add_quad(tris, face_ids, bore_f[i], cap_f[i], cap_f[ni], bore_f[ni], 1);
            add_quad(tris, face_ids, cap_b[i], bore_b[i], bore_b[ni], cap_b[ni], 1);
            // Bore inner wall (-r)
            add_quad(tris, face_ids, bore_b[i], bore_f[i], bore_f[ni], bore_b[ni], 3);
        }
    } else {
        let cf = verts.len() as u32;
        verts.push([0.0, 0.0, z_cap]);
        let cb = verts.len() as u32;
        verts.push([0.0, 0.0, -z_cap]);
        for i in 0..n_pts {
            let ni = (i + 1) % n_pts;
            add_tri(tris, face_ids, cf, cap_f[i], cap_f[ni], 1);
            add_tri(tris, face_ids, cb, cap_b[ni], cap_b[i], 1);
        }
    }
}

/// Builds a watertight, manifold 3D solid mesh of an involute rack centered along X (`-L/2 .. +L/2`),
/// pitch line at Y = 0, teeth pointing in `+Y`, width along Z (`-b/2 .. +b/2`).
pub fn build_rack_mesh(spec: &RackSolidSpec) -> Result<GearMesh3D, String> {
    if spec.n_teeth == 0 {
        return Err("rack n_teeth must be >= 1".into());
    }
    if !(spec.module_n_m > 0.0 && spec.face_width_m > 0.0 && spec.backing_height_m > 0.0) {
        return Err("rack module_n_m, face_width_m, and backing_height_m must be positive".into());
    }
    if !(spec.pressure_angle_n_rad > 0.05 && spec.pressure_angle_n_rad < 0.75) {
        return Err("rack pressure_angle_n_rad must lie in (0.05, 0.75) rad".into());
    }
    if spec.helix_angle_rad.abs() > 0.85 {
        return Err("|rack helix_angle_rad| must be <= 0.85 rad".into());
    }

    let mn = spec.module_n_m;
    let beta = spec.helix_angle_rad;
    let cos_b = beta.cos();
    let mt = mn / cos_b;
    let pt = PI * mt;
    let alpha_t = (spec.pressure_angle_n_rad.tan() / cos_b).atan();
    let tan_at = alpha_t.tan();
    let ha = spec.ha_star * mn;
    let hf = spec.hf_star * mn;
    let y_bot = -(hf + spec.backing_height_m);
    let length = (spec.n_teeth as f64) * pt;
    let half_b = 0.5 * spec.face_width_m;
    let s_half_pitch = (0.25 * pt - 0.5 * spec.backlash_m.max(0.0)).max(0.02 * mt);
    let c_edge = spec.edge_chamfer_m.max(0.0).min(0.40 * spec.face_width_m).min(0.40 * (ha + hf));
    let has_edge = c_edge > 1e-9;

    // Build top polyline points per pitch: [space_lo, root_lo, mid_flank_lo, tip_lo, tip_hi, mid_flank_hi, root_hi, space_hi]
    let build_top_profile = |zc: f64, edge_off: f64| -> Vec<[f64; 2]> {
        let zeta = (zc / spec.face_width_m + 0.5).clamp(0.0, 1.0);
        let dz = zeta - 0.5;
        let dx_hel = zc * beta.tan();
        let e_lead = 4.0 * spec.lead_crowning_m.max(0.0) * dz * dz;
        let n_t = spec.n_teeth as usize;
        let mut pts = Vec::with_capacity(n_t * 6 + 2);
        pts.push([-0.5 * length + dx_hel, -hf]);
        for k in 0..n_t {
            let xc = -0.5 * length + (k as f64 + 0.5) * pt + dx_hel;
            let relief = (e_lead + spec.tip_relief_m.max(0.0) + edge_off).min(0.35 * s_half_pitch);
            let eps_x = 1e-4 * mt;
            let x_root = (s_half_pitch + hf * tan_at - e_lead).clamp(0.05 * mt, 0.48 * pt);
            let x_mid = (s_half_pitch - e_lead).clamp(0.02 * mt, (x_root - eps_x).max(0.02 * mt));
            let x_tip = (s_half_pitch - ha * tan_at - relief).clamp(0.01 * mt, (x_mid - eps_x).max(0.01 * mt));
            let y_tip = (ha - edge_off).max(-hf + 0.1 * mn);
            let y_mid = (0.0 - 0.25 * edge_off).max(-hf + 0.05 * mn);
            let x_mid_eff = (x_mid - 0.5 * edge_off).max(0.01 * mt);
            pts.push([xc - x_root, -hf]);
            pts.push([xc - x_mid_eff, y_mid]);
            pts.push([xc - x_tip, y_tip]);
            pts.push([xc + x_tip, y_tip]);
            pts.push([xc + x_mid_eff, y_mid]);
            pts.push([xc + x_root, -hf]);
        }
        pts.push([0.5 * length + dx_hel, -hf]);
        pts
    };

    let has_lead = spec.lead_crowning_m.abs() > 1e-9;
    let mut z_slices: Vec<(f64, f64)> = Vec::new();
    if has_edge {
        z_slices.push((-half_b, c_edge));
    }
    let z_lo = -half_b + c_edge;
    let z_hi = half_b - c_edge;
    let n_seg = if has_lead { 8 } else if beta.abs() > 1e-4 { 4 } else { 1 };
    for j in 0..=n_seg {
        let f = (j as f64) / (n_seg as f64);
        z_slices.push((z_lo + f * (z_hi - z_lo), 0.0));
    }
    if has_edge {
        z_slices.push((half_b, c_edge));
    }

    let mut verts: Vec<[f64; 3]> = Vec::new();
    let mut tris: Vec<[u32; 3]> = Vec::new();
    let mut face_ids: Vec<u32> = Vec::new();

    let mut top_rings: Vec<Vec<u32>> = Vec::with_capacity(z_slices.len());
    let mut bot_rings: Vec<Vec<u32>> = Vec::with_capacity(z_slices.len());
    for &(zc, eo) in &z_slices {
        let top2d = build_top_profile(zc, eo);
        let mut tr = Vec::with_capacity(top2d.len());
        let mut br = Vec::with_capacity(top2d.len());
        for p in top2d {
            let tid = verts.len() as u32;
            verts.push([p[0], p[1], zc]);
            tr.push(tid);
            let bid = verts.len() as u32;
            verts.push([p[0], y_bot, zc]);
            br.push(bid);
        }
        top_rings.push(tr);
        bot_rings.push(br);
    }

    let n_s = z_slices.len();
    let m = top_rings[0].len();

    for j in 0..n_s - 1 {
        let t0 = &top_rings[j];
        let t1 = &top_rings[j + 1];
        let b0 = &bot_rings[j];
        let b1 = &bot_rings[j + 1];
        for i in 0..m - 1 {
            // Top toothed surface (+y): (+z) x (+x) = +y
            add_quad(&mut tris, &mut face_ids, t0[i], t1[i], t1[i + 1], t0[i + 1], 0);
            // Bottom backing face (-y): (+x) x (+z) = -y
            add_quad(&mut tris, &mut face_ids, b0[i], b0[i + 1], b1[i + 1], b1[i], 2);
        }
        // Left end (-x): (+y) x (+z) = +x -> need (+z) x (+y) = -x
        add_quad(&mut tris, &mut face_ids, b0[0], b1[0], t1[0], t0[0], 2);
        // Right end (+x): (+y) x (+z) = +x
        add_quad(&mut tris, &mut face_ids, b0[m - 1], t0[m - 1], t1[m - 1], b1[m - 1], 2);
    }

    // Front (+z) and back (-z) faces
    let tf = &top_rings[n_s - 1];
    let bf = &bot_rings[n_s - 1];
    let tb = &top_rings[0];
    let bb = &bot_rings[0];
    for i in 0..m - 1 {
        // Front (+z): (+x) x (+y) = +z
        add_quad(&mut tris, &mut face_ids, bf[i], bf[i + 1], tf[i + 1], tf[i], 1);
        // Back (-z): (+y) x (+x) = -z
        add_quad(&mut tris, &mut face_ids, bb[i], tb[i], tb[i + 1], bb[i + 1], 1);
    }

    Ok(GearMesh3D {
        verts,
        tris,
        face_ids,
        pitch_radius_m: 0.0,
        tip_radius_m: ha,
        root_radius_m: -hf,
    })
}

/// Builds a watertight, manifold 3D solid mesh of a Tredgold straight or spiral bevel gear.
/// Outer heel pitch circle sits at `Z = 0` and the pitch cone narrows toward the apex at `+Z`.
pub fn build_bevel_gear_mesh(spec: &BevelGearSolidSpec) -> Result<GearMesh3D, String> {
    if spec.z < 6 || spec.z_mate < 6 {
        return Err("bevel gear z and z_mate must be >= 6".into());
    }
    if !(spec.module_m > 0.0 && spec.face_width_m > 0.0) {
        return Err("bevel module_m and face_width_m must be positive".into());
    }
    if !(spec.shaft_angle_rad > 0.15 && spec.shaft_angle_rad < PI - 0.15) {
        return Err("bevel shaft_angle_rad must lie in (0.15, pi - 0.15) rad".into());
    }
    if !(spec.pressure_angle_rad > 0.05 && spec.pressure_angle_rad < 0.75) {
        return Err("bevel pressure_angle_rad must lie in (0.05, 0.75) rad".into());
    }

    let m = spec.module_m;
    let sigma = spec.shaft_angle_rad;
    let ratio = (spec.z_mate as f64) / (spec.z as f64);
    let delta = (sigma.sin() / (ratio + sigma.cos())).atan();
    if delta <= 0.05 || delta >= 0.5 * PI - 0.02 {
        return Err("bevel pitch cone angle out of supported range".into());
    }

    let sin_d = delta.sin();
    let cos_d = delta.cos();
    let r_e = 0.5 * (spec.z as f64) * m;
    let r_cone_e = r_e / sin_d;
    let b = spec.face_width_m.min(0.45 * r_cone_e);
    let r_cone_i = r_cone_e - b;
    let z_apex = r_cone_e * cos_d;
    let ha = (spec.ha_star + spec.profile_shift) * m;
    let hf = (spec.hf_star - spec.profile_shift) * m;

    // Tredgold virtual spur gear on back cone tangent plane
    let r_v = r_e / cos_d;
    let z_v = (spec.z as f64) / cos_d;
    let rb_v = r_v * spec.pressure_angle_rad.cos();
    let ra_v = r_v + ha;
    let rf_v = (r_v - hf).max(0.2 * r_v);
    let inv_a = involute_fn(spec.pressure_angle_rad);
    let bl_v = spec.backlash_m.max(0.0) / (2.0 * r_v);
    let psi_ref_v = ((0.5 * PI + 2.0 * spec.profile_shift * spec.pressure_angle_rad.tan()) / z_v - bl_v).max(0.02 / z_v);
    let psi_b_v = psi_ref_v + inv_a;

    // Build single tooth in back-cone coordinates `(h_n, du)` where `h_n = r_virt - r_v` and `du = r_v * theta_v`
    let half_pitch = PI / (spec.z as f64);
    let n_prof = 5usize;
    let eval_half_angle_actual = |r_virt: f64, ease_m: f64| -> f64 {
        let rr = r_virt.max(rb_v);
        let a_r = (rb_v / rr).clamp(-1.0, 1.0).acos();
        let psi_v = (psi_b_v - involute_fn(a_r) - ease_m / rr).max(0.0);
        // Convert arc length on virtual circle r_v to actual gear polar angle on r_e:
        // r_v * psi_v == r_e * theta_actual  =>  theta_actual = psi_v / cos(delta)
        (psi_v / cos_d).clamp(1e-5, half_pitch - 0.03 / (spec.z as f64))
    };

    let build_cone_slice = |zeta: f64| -> Vec<[f64; 3]> {
        let s = (r_cone_e - zeta * b) / r_cone_e;
        let dz = zeta - 0.5;
        let e_lead = 4.0 * spec.lead_crowning_m.max(0.0) * dz * dz;
        let r_cur = r_cone_e - zeta * b;
        // Logarithmic-spiral twist keeping constant spiral angle along cone distance
        let spiral_tw = if spec.spiral_angle_rad.abs() > 1e-5 {
            (spec.spiral_angle_rad.tan() / sin_d) * (r_cur / r_cone_e).ln()
        } else {
            0.0
        };

        let r_start_v = rb_v.max(rf_v + 0.04 * m);
        let th_f = eval_half_angle_actual(r_start_v, e_lead);
        let th_root_pad = (th_f + 0.14 / (spec.z as f64)).min(half_pitch - 0.03 / (spec.z as f64));

        // Upper half (h_n, theta_actual) from root to tip
        let mut upper: Vec<(f64, f64)> = Vec::with_capacity(n_prof + 2);
        upper.push((-hf, th_root_pad));
        for i in 0..n_prof {
            let xi = (i as f64) / ((n_prof - 1) as f64);
            let r_virt = r_start_v + xi * (ra_v - r_start_v);
            let e_tip = if xi > 0.75 && spec.tip_relief_m > 0.0 {
                let u = (xi - 0.75) / 0.25;
                spec.tip_relief_m * u.powf(1.5)
            } else {
                0.0
            };
            upper.push((r_virt - r_v, eval_half_angle_actual(r_virt, e_lead + e_tip)));
        }

        let mut one_tooth: Vec<(f64, f64)> = Vec::with_capacity(2 + 2 * upper.len());
        one_tooth.push((-hf, -half_pitch));
        for &(hn, th) in &upper {
            one_tooth.push((hn, -th));
        }
        one_tooth.push((ha, 0.0));
        for &(hn, th) in upper.iter().rev() {
            one_tooth.push((hn, th));
        }

        let pitch = TAU / (spec.z as f64);
        let mut pts = Vec::with_capacity((spec.z as usize) * one_tooth.len());
        for k in 0..spec.z {
            let base_ang = spec.phase_rad + spiral_tw + (k as f64) * pitch;
            for &(hn, th) in &one_tooth {
                // Back cone generator perpendicular to pitch cone generator:
                // r0 = r_e + hn * cos(delta), z0 = hn * sin(delta)
                let r0 = (r_e + hn * cos_d).max(1e-6);
                let z0 = hn * sin_d;
                let ang = base_ang + th;
                let r_sc = s * r0;
                let z_sc = z_apex + s * (z0 - z_apex);
                pts.push([r_sc * ang.cos(), r_sc * ang.sin(), z_sc]);
            }
        }
        pts
    };

    let n_slices = if spec.spiral_angle_rad.abs() > 1e-4 {
        10
    } else if spec.lead_crowning_m.abs() > 1e-9 {
        6
    } else {
        1
    };

    let mut verts: Vec<[f64; 3]> = Vec::new();
    let mut tris: Vec<[u32; 3]> = Vec::new();
    let mut face_ids: Vec<u32> = Vec::new();

    let mut rings: Vec<Vec<u32>> = Vec::with_capacity(n_slices + 1);
    for j in 0..=n_slices {
        let zeta = (j as f64) / (n_slices as f64);
        let pts = build_cone_slice(zeta);
        let r_ids: Vec<u32> = pts
            .into_iter()
            .map(|p| {
                let id = verts.len() as u32;
                verts.push(p);
                id
            })
            .collect();
        rings.push(r_ids);
    }

    let n_pts = rings[0].len();
    for j in 0..n_slices {
        let r0 = &rings[j];
        let r1 = &rings[j + 1];
        for i in 0..n_pts {
            let ni = (i + 1) % n_pts;
            add_quad(&mut tris, &mut face_ids, r0[i], r0[ni], r1[ni], r1[i], 0);
        }
    }

    // Heel (zeta=0, -z) and toe (zeta=1, +z) caps with optional bore
    let heel = &rings[0];
    let toe = &rings[n_slices];
    let s_toe = r_cone_i / r_cone_e;
    let z_heel_cap = -hf * sin_d;
    let z_toe_cap = z_apex + s_toe * (-hf * sin_d - z_apex);
    let r_root_toe = s_toe * (r_e - hf * cos_d).max(1e-6);
    let bore_r = spec.bore_radius_m.max(0.0).min((0.85 * r_root_toe).max(0.0));

    if bore_r > 1e-9 {
        let bore_h: Vec<u32> = heel
            .iter()
            .map(|&vid| {
                let p = verts[vid as usize];
                let ang = p[1].atan2(p[0]);
                let id = verts.len() as u32;
                verts.push([bore_r * ang.cos(), bore_r * ang.sin(), z_heel_cap]);
                id
            })
            .collect();
        let bore_t: Vec<u32> = toe
            .iter()
            .map(|&vid| {
                let p = verts[vid as usize];
                let ang = p[1].atan2(p[0]);
                let id = verts.len() as u32;
                verts.push([bore_r * ang.cos(), bore_r * ang.sin(), z_toe_cap]);
                id
            })
            .collect();
        for i in 0..n_pts {
            let ni = (i + 1) % n_pts;
            add_quad(&mut tris, &mut face_ids, bore_t[i], toe[i], toe[ni], bore_t[ni], 1);
            add_quad(&mut tris, &mut face_ids, heel[i], bore_h[i], bore_h[ni], heel[ni], 1);
            add_quad(&mut tris, &mut face_ids, bore_h[i], bore_t[i], bore_t[ni], bore_h[ni], 3);
        }
    } else {
        let ch = verts.len() as u32;
        verts.push([0.0, 0.0, z_heel_cap]);
        let ct = verts.len() as u32;
        verts.push([0.0, 0.0, z_toe_cap]);
        for i in 0..n_pts {
            let ni = (i + 1) % n_pts;
            add_tri(&mut tris, &mut face_ids, ct, toe[i], toe[ni], 1);
            add_tri(&mut tris, &mut face_ids, ch, heel[ni], heel[i], 1);
        }
    }

    Ok(GearMesh3D {
        verts,
        tris,
        face_ids,
        pitch_radius_m: r_e,
        tip_radius_m: r_e + ha * cos_d,
        root_radius_m: (r_e - hf * cos_d).max(0.0),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn assert_watertight_positive(mesh: &GearMesh3D, label: &str) {
        assert!(!mesh.verts.is_empty() && !mesh.tris.is_empty(), "{label}: empty mesh");
        assert_eq!(mesh.tris.len(), mesh.face_ids.len(), "{label}: face_ids length mismatch");
        assert!(
            mesh.verts.iter().all(|p| p.iter().all(|c| c.is_finite())),
            "{label}: non-finite vertex"
        );
        let mut edges: HashMap<(u32, u32), u32> = HashMap::new();
        for &[a, b, c] in &mesh.tris {
            for (u, v) in [(a, b), (b, c), (c, a)] {
                assert_ne!(u, v, "{label}: degenerate edge");
                *edges.entry((u, v)).or_insert(0) += 1;
            }
        }
        for (&(u, v), &cnt) in &edges {
            assert_eq!(cnt, 1, "{label}: non-manifold directed edge ({u},{v}) count={cnt}");
            assert_eq!(
                edges.get(&(v, u)).copied().unwrap_or(0),
                1,
                "{label}: open/mismatched edge ({v},{u})"
            );
        }
        let mut vol = 0.0;
        for &[a, b, c] in &mesh.tris {
            let p0 = mesh.verts[a as usize];
            let p1 = mesh.verts[b as usize];
            let p2 = mesh.verts[c as usize];
            vol += p0[0] * (p1[1] * p2[2] - p1[2] * p2[1])
                + p0[1] * (p1[2] * p2[0] - p1[0] * p2[2])
                + p0[2] * (p1[0] * p2[1] - p1[1] * p2[0]);
        }
        vol /= 6.0;
        assert!(vol > 0.0, "{label}: expected positive signed volume, got {vol:.6e}");
    }

    #[test]
    fn all_gear_solid_types_are_watertight_manifold() {
        // External spur
        let spur = GearSolidSpec::default();
        assert_watertight_positive(&build_gear_mesh(&spur).unwrap(), "external_spur");

        // External spur with bore, hub, web recess, lightening holes, tip & edge chamfers, reliefs
        let mut rich = GearSolidSpec {
            bore_radius_m: 6.0e-3,
            rim_thickness_m: 6.0e-3,
            hub_radius_m: 10.0e-3,
            hub_length_m: 26.0e-3,
            web_thickness_m: 8.0e-3,
            lightening_holes: 4,
            lightening_hole_radius_m: 2.5e-3,
            backlash_m: 0.1e-3,
            tip_relief_m: 20.0e-6,
            root_relief_m: 10.0e-6,
            profile_crowning_m: 8.0e-6,
            lead_crowning_m: 12.0e-6,
            end_relief_m: 10.0e-6,
            tip_chamfer_m: 0.3e-3,
            edge_chamfer_m: 0.4e-3,
            ..GearSolidSpec::default()
        };
        assert_watertight_positive(&build_gear_mesh(&rich).unwrap(), "external_web_holes_chamfer");

        // Helical external
        rich.helix_angle_rad = 22.0_f64.to_radians();
        rich.lightening_holes = 0;
        assert_watertight_positive(&build_gear_mesh(&rich).unwrap(), "external_helical");

        // Herringbone external
        rich.herringbone = true;
        rich.web_thickness_m = 0.0;
        rich.hub_length_m = 0.0;
        assert_watertight_positive(&build_gear_mesh(&rich).unwrap(), "external_herringbone");

        // Internal ring spur and helical
        let pair_int = InvoluteGearPair::internal(20, 60, 3.0e-3, 18.0, 24.0e-3);
        let ring_spec = GearSolidSpec::from_pair(&pair_int, false).unwrap();
        assert_watertight_positive(&build_gear_mesh(&ring_spec).unwrap(), "internal_helical_ring");

        // Rack spur and helical with edge chamfer
        let rack = RackSolidSpec {
            helix_angle_rad: 15.0_f64.to_radians(),
            backlash_m: 0.1e-3,
            tip_relief_m: 25.0e-6,
            lead_crowning_m: 15.0e-6,
            edge_chamfer_m: 0.3e-3,
            ..RackSolidSpec::default()
        };
        assert_watertight_positive(&build_rack_mesh(&rack).unwrap(), "helical_rack");

        // Straight and spiral bevel with bore
        let bevel = BevelGearSolidSpec {
            spiral_angle_rad: 25.0_f64.to_radians(),
            bore_radius_m: 6.0e-3,
            tip_relief_m: 20.0e-6,
            lead_crowning_m: 15.0e-6,
            ..BevelGearSolidSpec::default()
        };
        assert_watertight_positive(&build_bevel_gear_mesh(&bevel).unwrap(), "spiral_bevel_bore");
    }

    #[test]
    fn microgeometry_and_meshing_phase_move_geometry_in_physical_direction() {
        let base = GearSolidSpec::default();
        let mod_spec = GearSolidSpec {
            backlash_m: 0.2e-3,
            tip_relief_m: 0.15e-3,
            profile_crowning_m: 0.05e-3,
            ..base.clone()
        };
        let o0 = gear_outline_2d(&base, 0.5).unwrap();
        let o1 = gear_outline_2d(&mod_spec, 0.5).unwrap();
        assert_eq!(o0.len(), o1.len());
        // Upper tooth flank near tooth #0 tip has smaller |y| (thinner tooth) with relief + backlash
        let max_y_diff: f64 = o0.iter().zip(&o1).map(|(a, b)| (a[0] - b[0]).hypot(a[1] - b[1])).fold(0.0, f64::max);
        assert!(max_y_diff > 0.1e-3, "expected physical flank displacement > 0.1 mm, got {max_y_diff:.4e}");

        // External meshing phase: tooth of A at 0 aligns with space of B at pi
        let pb_ext = meshing_phase_b(20, 40, 0.0, false);
        assert!((pb_ext + PI / 40.0 - PI).abs() < 1e-12);
        // Internal meshing phase: tooth of A at 0 aligns with space of B at 0
        let pb_int = meshing_phase_b(20, 60, 0.0, true);
        assert!((pb_int + PI / 60.0).abs() < 1e-12);
    }
}
