//! Parametric 2D electric-machine rotor/stator cross-section geometry templates, open ORNL 2010
//! Prius IPM benchmark preset, and MTPA / field-weakening / MTPV efficiency-map driver.
//!
//! Supported topologies:
//! * [`IpmVTemplate`] — Interior Permanent Magnet (V-shaped buried magnets + flux-barrier pockets).
//! * [`SynRmTemplate`] — Synchronous Reluctance Machine (multi-layer nested rotor flux barriers,
//!   zero permanent magnets).
//! * [`EesmTemplate`] — Electrically Excited Synchronous Machine (wound salient rotor field coils
//!   + pole-shoe copper damper bars).
//! * [`SrmTemplate`] — Switched Reluctance Machine (doubly-slotted salient stator/rotor poles).
//!
//! Every template generates painter's-order [`crate::mag::link::MagInlineRegion`] lists ready for
//! `mag_domain_2d` planar $A_z$ FEM meshing as well as lumped $d$–$q$ / phase inductance models for
//! rapid MTPA / MTPV efficiency-map studies via [`crate::studies::effmap`].
//!
//! # References
//! * T. A. Burress et al., *Evaluation of the 2010 Toyota Prius Hybrid Synergy Drive System*,
//!   ORNL/TM-2011/267, Oak Ridge National Laboratory, March 2011 (public-domain US DOE report).
//! * J. Pyrhönen, T. Jokinen, V. Hrabovcová, *Design of Rotating Electrical Machines*, 2nd ed.,
//!   Wiley, 2014.
//! * T. A. Lipo, *Introduction to AC Machine Design*, IEEE Press / Wiley, 2017.

use super::MU0;
use super::link::MagInlineRegion;
use crate::fe::{BoolOp, Feature, Shape};
use crate::studies::effmap::{
    DriveLimits, EffMap, EffMapSettings, MotorDrive, PmsmSpec, compute_map,
};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

fn region(
    name: impl Into<String>,
    material: impl Into<String>,
    features: Vec<Feature>,
    sigma: Option<f64>,
    pm_dir: Option<[f64; 2]>,
) -> MagInlineRegion {
    MagInlineRegion {
        id: None,
        name: name.into(),
        material: material.into(),
        features,
        sigma,
        j_src: None,
        pm_dir: pm_dir.map(|[x, y]| [x, y, 0.0]),
        bh_points: None,
        use_total_potential: None,
    }
}

fn circle(r: f64) -> Feature {
    Feature { op: BoolOp::Union, shape: Shape::Circle { center: [0.0, 0.0], r } }
}

fn sub_circle(r: f64) -> Feature {
    Feature { op: BoolOp::Subtract, shape: Shape::Circle { center: [0.0, 0.0], r } }
}

/// Generates stator yoke + slotted teeth core features and per-phase slot winding regions.
fn build_slotted_stator(
    r_stator_out: f64,
    r_stator_in: f64,
    n_slots: u32,
    pole_pairs: u32,
    slot_depth_frac: f64,
    slot_open_frac: f64,
    stator_material: &str,
) -> Vec<MagInlineRegion> {
    let r_yoke_in = r_stator_in + (r_stator_out - r_stator_in) * slot_depth_frac.clamp(0.25, 0.72);
    let pitch_ang = 2.0 * PI / n_slots as f64;
    let slot_w = r_stator_in * pitch_ang * slot_open_frac.clamp(0.25, 0.65);
    let slot_h = r_yoke_in - r_stator_in;
    let r_slot_mid = 0.5 * (r_stator_in + r_yoke_in);

    // Build stator annulus then subtract rectangular slots
    let mut core_feats = vec![circle(r_stator_out), sub_circle(r_stator_in)];
    for k in 0..n_slots {
        let ang = (k as f64 + 0.5) * pitch_ang;
        core_feats.push(Feature {
            op: BoolOp::Subtract,
            shape: Shape::Rect {
                center: [r_slot_mid * ang.cos(), r_slot_mid * ang.sin()],
                size: [slot_h * 1.02, slot_w],
                angle: ang.to_degrees(),
            },
        });
    }

    // Group 3-phase distributed slot assignments (A+, A-, B+, B-, C+, C-) by electrical angle
    let mut slot_groups: [Vec<Feature>; 6] = Default::default();
    for k in 0..n_slots {
        let ang_mech = (k as f64 + 0.5) * pitch_ang;
        let ang_elec = (ang_mech * pole_pairs as f64).rem_euclid(2.0 * PI);
        let sector = ((ang_elec / (PI / 3.0)).floor() as usize).min(5);
        // Standard 60-degree phase belt order: A+, C-, B+, A-, C+, B-
        let group_idx = match sector {
            0 => 0, // a_go
            1 => 5, // c_ret
            2 => 2, // b_go
            3 => 1, // a_ret
            4 => 4, // c_go
            _ => 3, // b_ret
        };
        slot_groups[group_idx].push(Feature {
            op: BoolOp::Union,
            shape: Shape::Rect {
                center: [r_slot_mid * ang_mech.cos(), r_slot_mid * ang_mech.sin()],
                size: [slot_h * 0.84, slot_w * 0.84],
                angle: ang_mech.to_degrees(),
            },
        });
    }

    let mut out = vec![
        region("stator_air", "Air", vec![circle(r_stator_out * 1.08)], Some(0.0), None),
        region("stator_core", stator_material, core_feats, Some(0.0), None),
    ];
    let names = ["a_go", "a_ret", "b_go", "b_ret", "c_go", "c_ret"];
    for (name, feats) in names.into_iter().zip(slot_groups) {
        if !feats.is_empty() {
            out.push(region(name, "Air", feats, Some(0.0), None));
        }
    }
    out
}

/// Parametric 2D Interior Permanent Magnet (V-magnet) synchronous machine template.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IpmVTemplate {
    pub name: String,
    pub pole_pairs: u32,
    pub n_slots: u32,
    /// Stator outer radius $R_{so}$ [m].
    pub r_stator_out_m: f64,
    /// Stator inner bore radius $R_{si}$ [m].
    pub r_stator_in_m: f64,
    /// Mechanical air-gap length $g$ [m].
    pub air_gap_m: f64,
    /// Rotor inner shaft bore radius $R_{ri}$ [m].
    pub r_rotor_in_m: f64,
    /// Active axial stack length $L_{\text{stk}}$ [m].
    pub stack_length_m: f64,
    /// Individual V-branch magnet thickness (magnetization direction) $h_m$ [m].
    pub magnet_thickness_m: f64,
    /// Individual V-branch magnet width $w_m$ [m].
    pub magnet_width_m: f64,
    /// Half V-opening angle from the d-axis $\theta_{V,\text{half}}$ [deg] (e.g. `65.0` deg -> 130° included V).
    pub v_half_angle_deg: f64,
    /// Radial distance from rotor OD to outer V-tip bridge [m].
    pub bridge_thickness_m: f64,
    /// Magnet remanence $B_r$ [T] (e.g. `1.20` T for NdFeB at 80 °C).
    pub magnet_br_t: f64,
    /// Stator electrical steel preset name.
    pub steel_material: String,
    /// Magnet grade preset name.
    pub magnet_material: String,
    /// Lumped stator phase resistance $R_s$ [$\Omega$].
    pub rs_ohm: f64,
    /// Lumped d-axis inductance $L_d$ [H].
    pub ld_h: f64,
    /// Lumped q-axis inductance $L_q$ [H].
    pub lq_h: f64,
    /// Lumped permanent-magnet peak phase flux linkage $\psi_f$ [Wb].
    pub psif_wb: f64,
    /// Hysteresis core-loss coefficient $k_h$ [W/(Hz·Wb²)].
    pub k_hyst: f64,
    /// Eddy-current core-loss coefficient $k_e$ [W/(Hz²·Wb²)].
    pub k_eddy: f64,
}

impl IpmVTemplate {
    /// Rotor outer radius $R_{ro} = R_{si} - g$ [m].
    pub fn r_rotor_out_m(&self) -> f64 {
        (self.r_stator_in_m - self.air_gap_m).max(self.r_rotor_in_m + 1e-3)
    }

    /// Generates painter's-order 2D FEM regions (stator core, 6 phase-belt slot regions, rotor air,
    /// rotor iron with V-barrier pockets, and alternating-polarity V-shaped magnet bars).
    pub fn build_regions_2d(&self) -> Vec<MagInlineRegion> {
        let mut regions = build_slotted_stator(
            self.r_stator_out_m,
            self.r_stator_in_m,
            self.n_slots,
            self.pole_pairs,
            0.52,
            0.48,
            &self.steel_material,
        );

        let r_ro = self.r_rotor_out_m();
        let r_gap = self.r_stator_in_m - 0.5 * self.air_gap_m;
        regions.push(region("rotor_air", "Air", vec![circle(r_gap)], Some(0.0), None));

        let mut rotor_feats = vec![circle(r_ro), sub_circle(self.r_rotor_in_m)];
        let n_poles = 2 * self.pole_pairs;
        let pole_pitch = 2.0 * PI / n_poles as f64;
        let v_rad = self.v_half_angle_deg.to_radians();
        let r_mid_v = (r_ro - self.bridge_thickness_m - 0.5 * self.magnet_width_m * v_rad.cos())
            .max(self.r_rotor_in_m + 0.5 * (r_ro - self.r_rotor_in_m));

        let mut mag_regions = Vec::with_capacity(n_poles as usize * 2);

        for pole in 0..n_poles {
            let theta_d = (pole as f64 + 0.5) * pole_pitch;
            let polarity = if pole % 2 == 0 { 1.0 } else { -1.0 };

            for &side in &[-1.0_f64, 1.0_f64] {
                // Local bar center offset tangentially from the pole d-axis
                let tang_off = side * 0.55 * self.magnet_width_m * v_rad.sin();
                let cx = r_mid_v * theta_d.cos() - tang_off * theta_d.sin();
                let cy = r_mid_v * theta_d.sin() + tang_off * theta_d.cos();
                let bar_ang = theta_d + side * (0.5 * PI - v_rad);

                // Subtract slightly longer flux barrier pocket from rotor iron
                rotor_feats.push(Feature {
                    op: BoolOp::Subtract,
                    shape: Shape::Rect {
                        center: [cx, cy],
                        size: [self.magnet_thickness_m * 1.05, self.magnet_width_m * 1.18],
                        angle: bar_ang.to_degrees(),
                    },
                });

                // Magnetization direction normal to the bar thickness (pointing into d-axis pole for N pole)
                let dir_ang = bar_ang + if polarity > 0.0 { 0.0 } else { PI };
                let pm_dir = [dir_ang.cos(), dir_ang.sin()];
                let mag_name = format!("pm_p{}_{}", pole, if side > 0.0 { "r" } else { "l" });
                mag_regions.push(region(
                    mag_name,
                    &self.magnet_material,
                    vec![Feature {
                        op: BoolOp::Union,
                        shape: Shape::Rect {
                            center: [cx, cy],
                            size: [self.magnet_thickness_m, self.magnet_width_m],
                            angle: bar_ang.to_degrees(),
                        },
                    }],
                    Some(6.25e5),
                    Some(pm_dir),
                ));
            }
        }

        regions.push(region("rotor_core", &self.steel_material, rotor_feats, Some(0.0), None));
        regions.extend(mag_regions);
        regions
    }

    /// Converts the template into a [`PmsmSpec`] for [`crate::studies::effmap`] MTPA/FW/MTPV studies.
    pub fn to_pmsm_spec(&self) -> PmsmSpec {
        let mut s = PmsmSpec::linear(
            self.pole_pairs as f64,
            self.rs_ohm,
            self.ld_h,
            self.lq_h,
            self.psif_wb,
        );
        s.k_hyst = self.k_hyst;
        s.k_eddy = self.k_eddy;
        s
    }
}

/// Parametric 2D Synchronous Reluctance Machine (SynRM) template with multi-layer nested flux barriers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SynRmTemplate {
    pub name: String,
    pub pole_pairs: u32,
    pub n_slots: u32,
    pub r_stator_out_m: f64,
    pub r_stator_in_m: f64,
    pub air_gap_m: f64,
    pub r_rotor_in_m: f64,
    pub stack_length_m: f64,
    /// Number of nested flux-barrier air layers per pole (typically `2`–`4`).
    pub n_barriers: u32,
    /// Air-to-iron insulation ratio $k_w \in (0.25, 0.65)$ along the q-axis.
    pub insulation_ratio: f64,
    pub steel_material: String,
    pub rs_ohm: f64,
    /// Aligned (d-axis, high-permeance) inductance $L_d$ [H].
    pub ld_h: f64,
    /// Unaligned (q-axis, flux-barrier) inductance $L_q$ [H] ($L_q < L_d$).
    pub lq_h: f64,
    pub k_hyst: f64,
    pub k_eddy: f64,
}

impl SynRmTemplate {
    /// Saliency ratio $\xi = L_d / L_q$ [-].
    pub fn saliency_ratio(&self) -> f64 {
        self.ld_h / self.lq_h.max(1e-9)
    }

    /// Maximum reluctance torque per ampere ($i_d = i_q = I / \sqrt{2}$, current angle $45^\circ$):
    /// $T_e = \frac{3}{4} p (L_d - L_q) I^2$ [N·m].
    pub fn mtpa_torque_nm(&self, i_amp: f64) -> f64 {
        0.75 * (self.pole_pairs as f64) * (self.ld_h - self.lq_h) * i_amp * i_amp
    }

    /// Generates painter's-order 2D FEM regions with slotted stator and multi-layer curved/chordal
    /// rotor flux-barrier air pockets.
    pub fn build_regions_2d(&self) -> Vec<MagInlineRegion> {
        let mut regions = build_slotted_stator(
            self.r_stator_out_m,
            self.r_stator_in_m,
            self.n_slots,
            self.pole_pairs,
            0.50,
            0.48,
            &self.steel_material,
        );
        let r_ro = (self.r_stator_in_m - self.air_gap_m).max(self.r_rotor_in_m + 1e-3);
        let r_gap = self.r_stator_in_m - 0.5 * self.air_gap_m;
        regions.push(region("rotor_air", "Air", vec![circle(r_gap)], Some(0.0), None));

        let mut rotor_feats = vec![circle(r_ro), sub_circle(self.r_rotor_in_m)];
        let n_poles = 2 * self.pole_pairs;
        let pole_pitch = 2.0 * PI / n_poles as f64;
        let nb = self.n_barriers.clamp(1, 5);
        let dr_avail = (r_ro - self.r_rotor_in_m) * 0.78;
        let thick_total = dr_avail * self.insulation_ratio.clamp(0.2, 0.65);
        let t_bar = thick_total / nb as f64;

        for pole in 0..n_poles {
            // Q-axis center of each barrier nest
            let theta_q = (pole as f64 + 0.5) * pole_pitch;
            for b in 0..nb {
                let frac = (b as f64 + 0.5) / nb as f64;
                let r_b = self.r_rotor_in_m + 0.14 * (r_ro - self.r_rotor_in_m) + frac * dr_avail;
                let span_chord = 2.0 * r_b * (0.38 * pole_pitch * (1.0 - 0.28 * frac)).sin();
                rotor_feats.push(Feature {
                    op: BoolOp::Subtract,
                    shape: Shape::Rect {
                        center: [r_b * theta_q.cos(), r_b * theta_q.sin()],
                        size: [t_bar, span_chord.max(2.0 * t_bar)],
                        angle: theta_q.to_degrees(),
                    },
                });
            }
        }
        regions.push(region("rotor_core", &self.steel_material, rotor_feats, Some(0.0), None));
        regions
    }

    /// Converts the SynRM into a zero-PM [`PmsmSpec`] (`psif = 0`) for efficiency-map evaluation.
    /// Note: in `effmap` convention ($L_q > L_d$ for IPM), swapping axes maps SynRM ($L_d > L_q$)
    /// cleanly onto the same reluctance-torque physics with `ld_eff = lq`, `lq_eff = ld`.
    pub fn to_effmap_spec(&self) -> PmsmSpec {
        let mut s = PmsmSpec::linear(
            self.pole_pairs as f64,
            self.rs_ohm,
            self.lq_h.min(self.ld_h),
            self.ld_h.max(self.lq_h),
            0.0,
        );
        s.k_hyst = self.k_hyst;
        s.k_eddy = self.k_eddy;
        s
    }
}

/// Parametric 2D Electrically Excited Synchronous Machine (EESM) template with wound rotor field
/// coils and pole-shoe copper damper bars (rare-earth-free automotive/grid synchronous machine).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EesmTemplate {
    pub name: String,
    pub pole_pairs: u32,
    pub n_slots: u32,
    pub r_stator_out_m: f64,
    pub r_stator_in_m: f64,
    pub air_gap_m: f64,
    pub r_rotor_in_m: f64,
    pub stack_length_m: f64,
    /// Number of copper damper bars embedded in each rotor pole shoe.
    pub damper_bars_per_pole: u32,
    /// Damper bar radius [m].
    pub damper_bar_radius_m: f64,
    pub steel_material: String,
    /// Stator phase resistance $R_s$ [$\Omega$].
    pub rs_ohm: f64,
    /// Rotor field winding resistance $R_f$ [$\Omega$].
    pub rf_ohm: f64,
    /// Stator-to-field mutual inductance $M_f$ [H] ($\psi_f = M_f I_f$).
    pub mf_h: f64,
    /// Nominal DC field excitation current $I_f$ [A].
    pub i_field_nom_a: f64,
    pub ld_h: f64,
    pub lq_h: f64,
    pub k_hyst: f64,
    pub k_eddy: f64,
}

impl EesmTemplate {
    /// Field flux linkage $\psi_f(I_f) = M_f I_f$ [Wb] and field copper loss $P_f = R_f I_f^2$ [W].
    pub fn field_flux_and_loss(&self, i_field_a: f64) -> (f64, f64) {
        (self.mf_h * i_field_a, self.rf_ohm * i_field_a * i_field_a)
    }

    /// Generates painter's-order 2D FEM regions: slotted stator, salient wound rotor core,
    /// rotor field coil go/return regions (`field_go`, `field_ret`), and pole-shoe copper damper bars.
    pub fn build_regions_2d(&self) -> Vec<MagInlineRegion> {
        let mut regions = build_slotted_stator(
            self.r_stator_out_m,
            self.r_stator_in_m,
            self.n_slots,
            self.pole_pairs,
            0.50,
            0.46,
            &self.steel_material,
        );

        let r_ro = (self.r_stator_in_m - self.air_gap_m).max(self.r_rotor_in_m + 1e-3);
        let r_gap = self.r_stator_in_m - 0.5 * self.air_gap_m;
        regions.push(region("rotor_air", "Air", vec![circle(r_gap)], Some(0.0), None));

        let n_poles = 2 * self.pole_pairs;
        let pole_pitch = 2.0 * PI / n_poles as f64;
        let r_hub = self.r_rotor_in_m + 0.32 * (r_ro - self.r_rotor_in_m);
        let r_shoe_in = r_ro - 0.22 * (r_ro - self.r_rotor_in_m);
        let pole_body_len = r_shoe_in - r_hub;
        let pole_body_w = r_hub * pole_pitch * 0.42;

        let mut rotor_feats = vec![circle(r_hub), sub_circle(self.r_rotor_in_m)];
        let mut field_go = Vec::new();
        let mut field_ret = Vec::new();
        let mut damper_feats = Vec::new();

        for pole in 0..n_poles {
            let th = (pole as f64 + 0.5) * pole_pitch;
            let r_mid = 0.5 * (r_hub + r_shoe_in);
            // Pole neck
            rotor_feats.push(Feature {
                op: BoolOp::Union,
                shape: Shape::Rect {
                    center: [r_mid * th.cos(), r_mid * th.sin()],
                    size: [pole_body_len * 1.1, pole_body_w],
                    angle: th.to_degrees(),
                },
            });
            // Pole shoe arc sector approximated by convex polygon
            let half_shoe = 0.36 * pole_pitch;
            let mut shoe_pts = Vec::with_capacity(8);
            for k in 0..=3 {
                let a = th - half_shoe + 2.0 * half_shoe * k as f64 / 3.0;
                shoe_pts.push([r_ro * a.cos(), r_ro * a.sin()]);
            }
            for k in (0..=3).rev() {
                let a = th - half_shoe + 2.0 * half_shoe * k as f64 / 3.0;
                shoe_pts.push([r_shoe_in * a.cos(), r_shoe_in * a.sin()]);
            }
            rotor_feats.push(Feature { op: BoolOp::Union, shape: Shape::Polygon { pts: shoe_pts } });

            // Field coils flanking each pole neck
            let coil_w = pole_body_w * 0.42;
            let coil_h = pole_body_len * 0.80;
            let tang = 0.5 * (pole_body_w + coil_w) * 1.05;
            for &side in &[-1.0_f64, 1.0_f64] {
                let cx = r_mid * th.cos() - side * tang * th.sin();
                let cy = r_mid * th.sin() + side * tang * th.cos();
                let f = Feature {
                    op: BoolOp::Union,
                    shape: Shape::Rect {
                        center: [cx, cy],
                        size: [coil_h, coil_w],
                        angle: th.to_degrees(),
                    },
                };
                let is_go = (pole % 2 == 0) == (side > 0.0);
                if is_go {
                    field_go.push(f);
                } else {
                    field_ret.push(f);
                }
            }

            // Damper bars near pole shoe outer edge
            let nb = self.damper_bars_per_pole;
            if nb > 0 && self.damper_bar_radius_m > 0.0 {
                let r_bar = r_ro - 2.2 * self.damper_bar_radius_m;
                for j in 0..nb {
                    let frac = if nb == 1 {
                        0.0
                    } else {
                        -1.0 + 2.0 * j as f64 / (nb - 1) as f64
                    };
                    let a = th + frac * 0.24 * pole_pitch;
                    damper_feats.push(Feature {
                        op: BoolOp::Union,
                        shape: Shape::Circle {
                            center: [r_bar * a.cos(), r_bar * a.sin()],
                            r: self.damper_bar_radius_m,
                        },
                    });
                }
            }
        }

        regions.push(region("rotor_core", &self.steel_material, rotor_feats, Some(0.0), None));
        if !field_go.is_empty() {
            regions.push(region("field_go", "Air", field_go, Some(0.0), None));
        }
        if !field_ret.is_empty() {
            regions.push(region("field_ret", "Air", field_ret, Some(0.0), None));
        }
        if !damper_feats.is_empty() {
            regions.push(region("damper_bars", "Air", damper_feats, Some(5.8e7), None));
        }
        regions
    }

    /// Converts the EESM at field current `i_field_a` into a [`PmsmSpec`].
    pub fn to_pmsm_spec(&self, i_field_a: f64) -> PmsmSpec {
        let mut s = PmsmSpec::linear(
            self.pole_pairs as f64,
            self.rs_ohm,
            self.ld_h,
            self.lq_h,
            self.mf_h * i_field_a,
        );
        s.k_hyst = self.k_hyst;
        s.k_eddy = self.k_eddy;
        s
    }
}

/// Parametric 2D Switched Reluctance Machine (SRM) template (doubly-slotted salient poles, e.g. 6/4, 8/6, 12/8).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SrmTemplate {
    pub name: String,
    /// Stator salient pole count $N_s$ (e.g. `6`, `8`, `12`).
    pub n_stator_poles: u32,
    /// Rotor salient pole count $N_r$ (e.g. `4`, `6`, `8`).
    pub n_rotor_poles: u32,
    pub r_stator_out_m: f64,
    pub r_stator_in_m: f64,
    pub air_gap_m: f64,
    pub r_rotor_in_m: f64,
    pub stack_length_m: f64,
    /// Stator pole arc fraction of stator pole pitch (typically `0.32`–`0.42`).
    pub beta_s_frac: f64,
    /// Rotor pole arc fraction of rotor pole pitch (typically `0.34`–`0.44`).
    pub beta_r_frac: f64,
    /// Concentrated turns per stator pole pair (series phase turns $N_{\text{ph}}$).
    pub turns_per_phase: u32,
    pub steel_material: String,
    /// Aligned unsaturated phase inductance $L_a$ [H].
    pub l_aligned_h: f64,
    /// Unaligned phase inductance $L_u$ [H].
    pub l_unaligned_h: f64,
    /// Magnetic saturation current scale $I_{\text{sat}}$ [A].
    pub i_sat_a: f64,
}

impl SrmTemplate {
    /// Analytical aligned-to-unaligned inductance estimate from air-gap permeance:
    /// $L_a \approx \mu_0 N_{\text{ph}}^2 A_p / (2 g)$ [H].
    pub fn estimated_aligned_inductance_h(&self) -> f64 {
        let pole_arc = self.beta_s_frac * 2.0 * PI / self.n_stator_poles.max(2) as f64;
        let area_pole = self.r_stator_in_m * pole_arc * self.stack_length_m;
        MU0 * (self.turns_per_phase as f64).powi(2) * area_pole / (2.0 * self.air_gap_m.max(1e-5))
    }

    /// Evaluates smooth periodic phase inductance $L(\theta)$ [H] and saturating electromagnetic
    /// torque $T(\theta, i) = \frac{1}{2} i_{\text{eff}}^2 dL/d\theta$ [N·m] at mechanical rotor angle `theta_rad`.
    pub fn phase_inductance_and_torque(&self, theta_rad: f64, current_a: f64) -> (f64, f64) {
        let nr = self.n_rotor_poles as f64;
        let l_avg = 0.5 * (self.l_aligned_h + self.l_unaligned_h);
        let l_amp = 0.5 * (self.l_aligned_h - self.l_unaligned_h);
        let l_unsat = l_avg + l_amp * (nr * theta_rad).cos();
        let dl_dtheta = -nr * l_amp * (nr * theta_rad).sin();
        // Smooth knee saturation on co-energy: W' = integral_0^i L_sat(xi) xi dxi
        let i_sat = self.i_sat_a.max(1.0);
        let sat_factor = 1.0 / (1.0 + (current_a / i_sat).powi(2)).sqrt();
        let l_eff = self.l_unaligned_h + (l_unsat - self.l_unaligned_h) * sat_factor;
        let torque = 0.5 * current_a * current_a * dl_dtheta * sat_factor;
        (l_eff, torque)
    }

    /// Generates painter's-order 2D FEM regions for the doubly-slotted SRM cross-section.
    pub fn build_regions_2d(&self) -> Vec<MagInlineRegion> {
        let r_ro = (self.r_stator_in_m - self.air_gap_m).max(self.r_rotor_in_m + 1e-3);
        let r_gap = self.r_stator_in_m - 0.5 * self.air_gap_m;
        let r_sy = self.r_stator_in_m + 0.58 * (self.r_stator_out_m - self.r_stator_in_m);
        let r_ry = self.r_rotor_in_m + 0.55 * (r_ro - self.r_rotor_in_m);

        let mut stator_feats = vec![circle(self.r_stator_out_m), sub_circle(r_sy)];
        let s_pitch = 2.0 * PI / self.n_stator_poles as f64;
        let s_pole_w = self.r_stator_in_m * s_pitch * self.beta_s_frac.clamp(0.2, 0.55);
        let s_pole_h = r_sy - self.r_stator_in_m;
        let r_s_mid = 0.5 * (self.r_stator_in_m + r_sy);

        for k in 0..self.n_stator_poles {
            let ang = k as f64 * s_pitch;
            stator_feats.push(Feature {
                op: BoolOp::Union,
                shape: Shape::Rect {
                    center: [r_s_mid * ang.cos(), r_s_mid * ang.sin()],
                    size: [s_pole_h * 1.08, s_pole_w],
                    angle: ang.to_degrees(),
                },
            });
        }

        let mut rotor_feats = vec![circle(r_ry), sub_circle(self.r_rotor_in_m)];
        let r_pitch = 2.0 * PI / self.n_rotor_poles as f64;
        let r_pole_w = r_ro * r_pitch * self.beta_r_frac.clamp(0.2, 0.55);
        let r_pole_h = r_ro - r_ry;
        let r_r_mid = 0.5 * (r_ry + r_ro);

        for k in 0..self.n_rotor_poles {
            let ang = k as f64 * r_pitch;
            rotor_feats.push(Feature {
                op: BoolOp::Union,
                shape: Shape::Rect {
                    center: [r_r_mid * ang.cos(), r_r_mid * ang.sin()],
                    size: [r_pole_h * 1.08, r_pole_w],
                    angle: ang.to_degrees(),
                },
            });
        }

        vec![
            region("stator_air", "Air", vec![circle(self.r_stator_out_m * 1.08)], Some(0.0), None),
            region("stator_core", &self.steel_material, stator_feats, Some(0.0), None),
            region("rotor_air", "Air", vec![circle(r_gap)], Some(0.0), None),
            region("rotor_core", &self.steel_material, rotor_feats, Some(0.0), None),
        ]
    }
}

/// Open ORNL 2010 Toyota Prius 60 kW / 207 N·m V-magnet IPM traction motor benchmark preset
/// (Burress et al., ORNL/TM-2011/267, March 2011: 8 poles, 48 slots, 264 mm OD, 161.9 mm bore,
/// 0.73 mm air gap, 50.8 mm stack length, 650 V DC link, max 13,500 rpm).
pub fn ornl_2010_prius_ipm() -> (IpmVTemplate, DriveLimits) {
    let tmpl = IpmVTemplate {
        name: "ORNL 2010 Prius IPM (8p/48s, 60 kW)".into(),
        pole_pairs: 4,
        n_slots: 48,
        r_stator_out_m: 0.1320,
        r_stator_in_m: 0.08095,
        air_gap_m: 0.00073,
        r_rotor_in_m: 0.0553,
        stack_length_m: 0.0508,
        magnet_thickness_m: 0.00716,
        magnet_width_m: 0.01788,
        v_half_angle_deg: 72.5,
        bridge_thickness_m: 0.0020,
        magnet_br_t: 1.18,
        steel_material: "Non-oriented electrical steel (0.35 mm)".into(),
        magnet_material: "N42 NdFeB".into(),
        rs_ohm: 0.077,
        ld_h: 0.65e-3,
        lq_h: 1.75e-3,
        psif_wb: 0.070,
        k_hyst: 16.0,
        k_eddy: 0.065,
    };
    let limits = DriveLimits {
        vdc: 650.0,
        k_u: 0.95,
        svpwm: true,
        i_max: 210.0,
    };
    (tmpl, limits)
}

/// 800 V SiC inverter variant of the ORNL 2010 Prius-class IPM traction drive (same 8p/48s machine
/// operated on an 800 V DC bus, extending base speed by ~23% and constant-power speed range).
pub fn ipm_800v_sic_drive_preset() -> (IpmVTemplate, DriveLimits) {
    let (mut tmpl, mut limits) = ornl_2010_prius_ipm();
    tmpl.name = "800 V SiC IPM traction drive (8p/48s)".into();
    limits.vdc = 800.0;
    (tmpl, limits)
}

/// Representative 4-pole / 36-slot 3-barrier SynRM preset (rare-earth-free industrial/EV auxiliary drive).
pub fn synrm_3barrier_preset() -> SynRmTemplate {
    SynRmTemplate {
        name: "SynRM 4-pole / 36-slot (3 flux barriers)".into(),
        pole_pairs: 2,
        n_slots: 36,
        r_stator_out_m: 0.110,
        r_stator_in_m: 0.068,
        air_gap_m: 0.0006,
        r_rotor_in_m: 0.026,
        stack_length_m: 0.140,
        n_barriers: 3,
        insulation_ratio: 0.44,
        steel_material: "Non-oriented electrical steel (0.35 mm)".into(),
        rs_ohm: 0.18,
        ld_h: 14.5e-3,
        lq_h: 2.3e-3,
        k_hyst: 12.0,
        k_eddy: 0.04,
    }
}

/// Representative 6-pole / 54-slot rare-earth-free automotive EESM preset.
pub fn eesm_automotive_preset() -> EesmTemplate {
    EesmTemplate {
        name: "EESM 6-pole / 54-slot (wound rotor + damper)".into(),
        pole_pairs: 3,
        n_slots: 54,
        r_stator_out_m: 0.125,
        r_stator_in_m: 0.078,
        air_gap_m: 0.0008,
        r_rotor_in_m: 0.032,
        stack_length_m: 0.120,
        damper_bars_per_pole: 3,
        damper_bar_radius_m: 0.0022,
        steel_material: "Non-oriented electrical steel (0.35 mm)".into(),
        rs_ohm: 0.065,
        rf_ohm: 2.4,
        mf_h: 0.012,
        i_field_nom_a: 9.0,
        ld_h: 0.85e-3,
        lq_h: 1.25e-3,
        k_hyst: 14.0,
        k_eddy: 0.05,
    }
}

/// Representative 12/8 Switched Reluctance Machine preset.
pub fn srm_12_8_preset() -> SrmTemplate {
    SrmTemplate {
        name: "SRM 12/8 doubly-slotted".into(),
        n_stator_poles: 12,
        n_rotor_poles: 8,
        r_stator_out_m: 0.105,
        r_stator_in_m: 0.062,
        air_gap_m: 0.0005,
        r_rotor_in_m: 0.024,
        stack_length_m: 0.110,
        beta_s_frac: 0.36,
        beta_r_frac: 0.38,
        turns_per_phase: 40,
        steel_material: "Non-oriented electrical steel (0.35 mm)".into(),
        l_aligned_h: 8.5e-3,
        l_unaligned_h: 1.1e-3,
        i_sat_a: 90.0,
    }
}

/// Summary of an MTPA / field-weakening / MTPV efficiency-map run for a machine template.
#[derive(Clone, Debug)]
pub struct TemplateEffMapReport {
    pub map: EffMap,
    /// Characteristic current $I_{\text{ch}} = \psi_f / L_d$ [A] (`0.0` for SynRM).
    pub characteristic_current_a: f64,
    /// Base speed [rpm].
    pub base_speed_rpm: f64,
    /// Peak motoring torque [N·m].
    pub peak_torque_nm: f64,
    /// Peak shaft mechanical power [W].
    pub peak_power_w: f64,
    /// Peak motoring efficiency [-].
    pub peak_efficiency: f64,
    /// Count of feasible operating grid points in MTPA, Field Weakening, and MTPV regimes.
    pub n_mtpa: usize,
    pub n_fw: usize,
    pub n_mtpv: usize,
}

/// Runs the MTPA / field-weakening / MTPV efficiency-map driver of [`crate::studies::effmap`]
/// on a [`PmsmSpec`] + [`DriveLimits`] pair.
pub fn compute_template_eff_map(
    spec: PmsmSpec,
    limits: DriveLimits,
    settings: &EffMapSettings,
) -> Result<TemplateEffMapReport, String> {
    let i_ch = match &spec.machine {
        crate::studies::effmap::MachineKind::Linear { ld, psif, .. } if *ld > 0.0 => psif / ld,
        _ => 0.0,
    };
    let drive = MotorDrive::new(spec, limits);
    let map = compute_map(&drive, settings)?;
    let mut n_mtpa = 0usize;
    let mut n_fw = 0usize;
    let mut n_mtpv = 0usize;
    for &r in &map.regime {
        if r.is_finite() {
            match r.round() as u8 {
                0 => n_mtpa += 1,
                1 => n_fw += 1,
                _ => n_mtpv += 1,
            }
        }
    }
    Ok(TemplateEffMapReport {
        base_speed_rpm: map.base_speed_rad * 60.0 / (2.0 * PI),
        peak_torque_nm: map.peak_torque,
        peak_power_w: map.peak_power_w,
        peak_efficiency: map.peak_efficiency,
        characteristic_current_a: i_ch,
        map,
        n_mtpa,
        n_fw,
        n_mtpv,
    })
}
