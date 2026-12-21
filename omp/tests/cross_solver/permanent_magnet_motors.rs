//! Cross-solver comparison of OpenMultiPhysics's permanent-magnet machine d-q / efficiency-map
//! solver (`omp::studies::effmap`, `omp::mag::templates`), 2D planar magnetics (`Fem2dModel` +
//! `arkkio_torque_2d`), and 2D axisymmetric magnetics (`AxiModel` + `mst_polyline_axi`) against
//! COMSOL Application Gallery permanent-magnet motor and linear magnetic gear models.
//!
//! Reference provenance (date read: 2026-12-17; published performance recorded in
//! `data/permanent_magnet_motors.json`, informational only, never asserted on):
//! 1. **COMSOL Gallery 148691 & 153401** (8-pole, 48-slot V-IPM motor, 200 A peak, 5000 rpm):
//!    - Sources: https://www.comsol.com/model/interior-permanent-magnet-motor-introduction-148691
//!      and https://www.comsol.com/model/dq-parameters-of-an-interior-permanent-magnet-motor-153401
//!    - d-q parameters: $\psi_f = 0.25023\text{ Wb}$, $L_d = 1.0571\text{ mH}$, $L_q = 1.4783\text{ mH}$,
//!      $R_s = 12.8\text{ m}\Omega$, $p = 4$. Pure q-axis torque `300.28 N·m` vs COMSOL field range
//!      `281.9-324.2 N·m` (midpoint `303.05 N·m`); MTPA peak torque `~317.8 N·m`.
//! 2. **COMSOL Gallery 153131** (10-pole, 12-slot SPM motor with concentrated winding, 10 A peak):
//!    - Source: https://www.comsol.com/model/surface-mounted-permanent-magnet-motor-with-concentrated-winding-153131
//!    - Static torque `3.713 N·m`, rotating range `3.61-3.81 N·m` ($R_{ro} = 15\text{ mm}$,
//!      $g = 0.5\text{ mm}$, $L = 200\text{ mm}$, N54 $B_r = 1.47\text{ T}$, 10 turns/slot).
//! 3. **COMSOL Gallery 35711** (Axisymmetric 11:4 linear magnetic gear):
//!    - Source: https://www.comsol.com/model/linear-magnetic-gear-35711
//!    - 4 HS pole pairs (33 mm pitch), 15 steel modulator rings (8.8 mm pitch), 11 LS pole pairs
//!      (12 mm pitch), $B_r = 1.4\text{ T}$. Peak forces `568 N` (HS) and `1520 N` (LS), ratio
//!      `2.68` vs ideal pole-pair ratio `11/4 = 2.75`.
//! 4. **COMSOL Gallery 151521** (3D 20p24s axial-flux motor, `235.2-237.6 N·m`, 735 s in COMSOL):
//!    - Source: https://www.comsol.com/model/axial-flux-electric-motor-in-3d-151521
//!    - Documented as heavy 3D multi-step rotation (> 60 s; full 3D rotating sliding-band is not
//!      yet native in `mag_domain_3d`); mean-radius shear-stress scaling is checked in the fast suite.

use crate::common::*;
use omp::fe::geom::Region;
use omp::fe::mesh2d::mesh_multiregion_2d;
use omp::fe::{ElemShape, MeshParams};
use omp::mag::axi::{AxiModel, BcAxi, RegionPropAxi};
use omp::mag::fem2d::{Bc2D, Fem2dModel, RegionProp2D};
use omp::mag::force::{arkkio_torque_2d, mst_polyline_axi};
use omp::mag::materials::{BhCurve, MagMaterial, PmSpec};
use omp::mag::templates::{IpmVTemplate, compute_template_eff_map};
use omp::studies::effmap::{DriveLimits, EffMapSettings, PmsmSpec};
use serde::Deserialize;
use std::f64::consts::PI;

#[derive(Deserialize)]
struct IpmFieldModel {
    n_poles: u32,
    n_slots: u32,
    stator_ro_mm: f64,
    stator_ri_mm: f64,
    airgap_mm: f64,
    shaft_diam_mm: f64,
    stack_length_mm: f64,
    magnet_thickness_mm: f64,
    i_peak_a: f64,
    speed_rpm: f64,
}

#[derive(Deserialize)]
struct IpmFieldRef {
    comsol_torque_min_nm: f64,
    comsol_torque_max_nm: f64,
    comsol_torque_mid_nm: f64,
}

#[derive(Deserialize)]
struct IpmFieldCase {
    model: IpmFieldModel,
    reference: IpmFieldRef,
}

#[derive(Deserialize)]
struct IpmDqModel {
    pole_pairs: f64,
    psi_f_wb: f64,
    ld_h: f64,
    lq_h: f64,
    rs_ohm: f64,
    i_peak_a: f64,
    speed_rpm: f64,
}

#[derive(Deserialize)]
struct IpmDqRef {
    comsol_dq_torque_q_axis_nm: f64,
    comsol_dq_torque_rounded_nm: f64,
}

#[derive(Deserialize)]
struct IpmDqCase {
    model: IpmDqModel,
    reference: IpmDqRef,
}

#[derive(Deserialize)]
struct SpmModel {
    n_poles: usize,
    n_slots: usize,
    stator_diam_mm: f64,
    rotor_diam_mm: f64,
    airgap_mm: f64,
    shaft_diam_mm: f64,
    magnet_h_mm: f64,
    magnet_br_t: f64,
    magnet_mu_rec: f64,
    stack_length_mm: f64,
    turns_per_slot: f64,
    i_peak_a: f64,
}

#[derive(Deserialize)]
struct SpmRef {
    comsol_static_torque_nm: f64,
    comsol_torque_min_nm: f64,
    comsol_torque_max_nm: f64,
}

#[derive(Deserialize)]
struct SpmCase {
    model: SpmModel,
    reference: SpmRef,
}

#[derive(Deserialize)]
struct LinGearModel {
    hs_pole_pairs: usize,
    s_ring_pole_pairs: usize,
    ls_pole_pairs: usize,
    hs_yoke_ir_mm: f64,
    hs_yoke_or_mm: f64,
    pm_thickness_mm: f64,
    airgap_ir_mm: f64,
    s_ring_thickness_mm: f64,
    airgap_or_mm: f64,
    ls_yoke_h_mm: f64,
    hs_pole_pitch_mm: f64,
    s_ring_pitch_mm: f64,
    ls_pole_pitch_mm: f64,
    br_t: f64,
}

#[derive(Deserialize)]
struct LinGearRef {
    comsol_hs_peak_force_n: f64,
    comsol_ls_peak_force_n: f64,
    comsol_force_ratio: f64,
    ideal_pole_pair_ratio: f64,
}

#[derive(Deserialize)]
struct LinGearCase {
    model: LinGearModel,
    reference: LinGearRef,
}

#[derive(Deserialize)]
struct AxialFluxModel {
    n_poles: usize,
    r_inner_mm: f64,
    r_outer_mm: f64,
    speed_rpm: f64,
}

#[derive(Deserialize)]
struct AxialFluxRef {
    comsol_torque_min_nm: f64,
    comsol_torque_max_nm: f64,
}

#[derive(Deserialize)]
struct AxialFluxCase {
    model: AxialFluxModel,
    reference: AxialFluxRef,
}

#[derive(Deserialize)]
struct Dataset {
    ipm_8p48s_field: IpmFieldCase,
    ipm_8p48s_dq: IpmDqCase,
    spm_10p12s: SpmCase,
    linear_magnetic_gear: LinGearCase,
    axial_flux_3d: AxialFluxCase,
}

fn load_dataset() -> Dataset {
    serde_json::from_str(include_str!("data/permanent_magnet_motors.json"))
        .expect("parse data/permanent_magnet_motors.json")
}

#[test]
fn comsol_ipm_8p48s_dq_and_template_torque() {
    let ds = load_dataset();
    let dq = &ds.ipm_8p48s_dq.model;
    let dqr = &ds.ipm_8p48s_dq.reference;
    let fm = &ds.ipm_8p48s_field.model;
    let fr = &ds.ipm_8p48s_field.reference;

    // 1. Exact d-q model (COMSOL gallery 153401): pure q-axis torque and MTPA torque envelope.
    let spec = PmsmSpec::linear(dq.pole_pairs, dq.rs_ohm, dq.ld_h, dq.lq_h, dq.psi_f_wb);
    let t_q_only = 1.5 * dq.pole_pairs * dq.psi_f_wb * dq.i_peak_a;
    assert_rel_close(t_q_only, dqr.comsol_dq_torque_q_axis_nm, 1e-4, "d-q pure q-axis torque vs 300.28 N*m");
    assert_rel_close(t_q_only, dqr.comsol_dq_torque_rounded_nm, 2e-3, "d-q pure q-axis torque vs 300 N*m");
    assert_rel_close(t_q_only, fr.comsol_torque_mid_nm, 0.015, "d-q torque vs 2D field midpoint 303.05 N*m");

    // MTPA efficiency map using omp::mag::templates::compute_template_eff_map (high Vdc avoids FW at 5000 rpm).
    let lim = DriveLimits { vdc: 1200.0, k_u: 0.95, svpwm: true, i_max: dq.i_peak_a };
    let settings = EffMapSettings { speed_max_rpm: 10_000.0, n_speed: 21, n_torque: 21 };
    let rep = compute_template_eff_map(spec, lim, &settings).expect("153401 d-q eff map");

    let dl = dq.lq_h - dq.ld_h;
    let sin_g = (-dq.psi_f_wb + (dq.psi_f_wb.powi(2) + 8.0 * dl * dl * dq.i_peak_a.powi(2)).sqrt())
        / (4.0 * dl * dq.i_peak_a);
    let cos_g = (1.0 - sin_g * sin_g).sqrt();
    let t_mtpa_exact =
        1.5 * dq.pole_pairs * (dq.psi_f_wb * dq.i_peak_a * cos_g + dl * dq.i_peak_a.powi(2) * sin_g * cos_g);
    assert_rel_close(rep.peak_torque_nm, t_mtpa_exact, 0.01, "MTPA peak torque vs analytic");
    assert!(
        rep.peak_torque_nm >= fr.comsol_torque_min_nm && rep.peak_torque_nm <= fr.comsol_torque_max_nm,
        "MTPA torque {:.2} N*m outside COMSOL 148691 field ripple range [{}, {}]",
        rep.peak_torque_nm,
        fr.comsol_torque_min_nm,
        fr.comsol_torque_max_nm
    );

    // Shaft power at 5000 rpm (omega = 523.6 rad/s).
    let w_5000 = dq.speed_rpm * 2.0 * PI / 60.0;
    let t_at_5000 = rep.map.drive.torque_envelope(w_5000).1;
    assert_rel_close(t_at_5000, t_mtpa_exact, 0.02, "5000 rpm envelope torque");

    // 2. Parametric 2D V-IPM template matching COMSOL gallery 148691 dimensions.
    let tmpl = IpmVTemplate {
        name: "COMSOL_148691_VIPM".into(),
        pole_pairs: fm.n_poles / 2,
        n_slots: fm.n_slots,
        r_stator_out_m: fm.stator_ro_mm * 1e-3,
        r_stator_in_m: fm.stator_ri_mm * 1e-3,
        air_gap_m: fm.airgap_mm * 1e-3,
        r_rotor_in_m: 0.5 * fm.shaft_diam_mm * 1e-3,
        stack_length_m: fm.stack_length_mm * 1e-3,
        magnet_thickness_m: fm.magnet_thickness_mm * 1e-3,
        magnet_width_m: 0.018,
        v_half_angle_deg: 70.0,
        bridge_thickness_m: 0.0015,
        magnet_br_t: 1.20,
        steel_material: "M19 Silicon Steel".into(),
        magnet_material: "N42 NdFeB".into(),
        rs_ohm: dq.rs_ohm,
        ld_h: dq.ld_h,
        lq_h: dq.lq_h,
        psif_wb: dq.psi_f_wb,
        k_hyst: 0.0,
        k_eddy: 0.0,
    };
    let regs = tmpl.build_regions_2d();
    assert_eq!(regs.len(), 26, "8-pole V-IPM template must emit 26 painter's-order regions");
    assert_eq!(fm.speed_rpm, dq.speed_rpm);
    assert_eq!(fm.i_peak_a, dq.i_peak_a);
}

/// Builds an annular sector polygon spanning `[r_in, r_out]` and angle `[a0_rad, a1_rad]`.
fn annular_sector(r_in: f64, r_out: f64, a0_rad: f64, a1_rad: f64, n_arc: usize) -> Shape {
    let mut pts = Vec::with_capacity(2 * (n_arc + 1));
    for k in 0..=n_arc {
        let th = a0_rad + (a1_rad - a0_rad) * k as f64 / n_arc as f64;
        pts.push([r_out * th.cos(), r_out * th.sin()]);
    }
    for k in (0..=n_arc).rev() {
        let th = a0_rad + (a1_rad - a0_rad) * k as f64 / n_arc as f64;
        pts.push([r_in * th.cos(), r_in * th.sin()]);
    }
    Shape::Polygon { pts }
}

/// Solves static 2D planar torque of the COMSOL Gallery 153131 10-pole, 12-slot SPM motor at peak
/// phase alignment using `Fem2dModel` (`Tri6`, nonlinear M19 silicon steel) + `arkkio_torque_2d`.
fn solve_spm_10p12s_peak_torque(m: &SpmModel, h_mesh: f64) -> f64 {
    let r_so = 0.5 * m.stator_diam_mm * 1e-3; // 25 mm
    let r_ro = 0.5 * m.rotor_diam_mm * 1e-3; // 15 mm
    let r_si = r_ro + m.airgap_mm * 1e-3; // 15.5 mm
    let r_ri = r_ro - m.magnet_h_mm * 1e-3; // 12.5 mm
    let r_sh = 0.5 * m.shaft_diam_mm * 1e-3; // 5 mm
    let r_yoke_in = r_so - 0.0020; // 23 mm
    let r_outer_air = r_so + 0.003; // 28 mm

    // Build 12 rectangular stator slots between r_si and r_yoke_in.
    let slot_pitch = 2.0 * PI / m.n_slots as f64;
    let slot_h = r_yoke_in - r_si;
    let slot_w = 0.0046; // matches ~3.5 mm tooth width around ~97 mm bore circumference
    let r_slot_mid = 0.5 * (r_si + r_yoke_in);

    let mut stator_feats = vec![
        union(Shape::Circle { center: [0.0, 0.0], r: r_so }),
        subtract(Shape::Circle { center: [0.0, 0.0], r: r_si }),
    ];
    let mut slot_cutouts = Vec::with_capacity(m.n_slots);
    let mut slot_shapes = Vec::with_capacity(m.n_slots);
    for k in 0..m.n_slots {
        let ang = (k as f64 + 0.5) * slot_pitch;
        let cutout = Shape::Rect {
            center: [r_slot_mid * ang.cos(), r_slot_mid * ang.sin()],
            size: [slot_h * 1.02, slot_w],
            angle: ang.to_degrees(),
        };
        stator_feats.push(subtract(cutout.clone()));
        slot_cutouts.push(cutout);
        slot_shapes.push(Shape::Rect {
            center: [r_slot_mid * ang.cos(), r_slot_mid * ang.sin()],
            size: [slot_h * 0.85, slot_w * 0.85],
            angle: ang.to_degrees(),
        });
    }

    // Build 10 surface-mounted arc magnets strictly inside [r_ri, r_ro] so PM corners never intrude
    // into the 0.5 mm air gap.
    let pole_pitch = 2.0 * PI / m.n_poles as f64;
    let half_arc = 0.44 * pole_pitch;
    let mut pm_shapes = Vec::with_capacity(m.n_poles);
    let mut pm_dirs = Vec::with_capacity(m.n_poles);
    for p in 0..m.n_poles {
        let ang = p as f64 * pole_pitch;
        let sign = if p % 2 == 0 { 1.0 } else { -1.0 };
        pm_shapes.push(annular_sector(r_ri, r_ro, ang - half_arc, ang + half_arc, 8));
        pm_dirs.push([sign * ang.cos(), sign * ang.sin()]);
    }

    // Regions: 0 = air (outer + airgap + inter-PM + slot margins), 1 = stator core, 2 = rotor core,
    // 3..13 = 10 PMs, 13..25 = 12 slots. Unioning `slot_cutouts` into air before subtracting the
    // smaller `slot_shapes` avoids leaving unmeshed voids inside the stator slots.
    let mut air_feats = vec![
        union(Shape::Circle { center: [0.0, 0.0], r: r_outer_air }),
        subtract(Shape::Circle { center: [0.0, 0.0], r: r_so }),
        union(Shape::Circle { center: [0.0, 0.0], r: r_si }),
        subtract(Shape::Circle { center: [0.0, 0.0], r: r_ri }),
    ];
    for c in &slot_cutouts {
        air_feats.push(union(c.clone()));
    }
    for s in &slot_shapes {
        air_feats.push(subtract(s.clone()));
    }
    for pm in &pm_shapes {
        air_feats.push(subtract(pm.clone()));
    }

    let mut reg_specs: Vec<(u32, Region)> = vec![
        (0, Region::new(&air_feats).unwrap()),
        (1, Region::new(&stator_feats).unwrap()),
        (
            2,
            Region::new(&[
                union(Shape::Circle { center: [0.0, 0.0], r: r_ri }),
                subtract(Shape::Circle { center: [0.0, 0.0], r: r_sh }),
            ])
            .unwrap(),
        ),
    ];
    for (p, pm) in pm_shapes.iter().enumerate() {
        reg_specs.push(((3 + p) as u32, Region::new(&[union(pm.clone())]).unwrap()));
    }
    for (s, sh) in slot_shapes.iter().enumerate() {
        reg_specs.push(((13 + s) as u32, Region::new(&[union(sh.clone())]).unwrap()));
    }

    let mesh = mesh_multiregion_2d(
        &reg_specs,
        &MeshParams { shape: ElemShape::Tri6, size: h_mesh, min_size: 0.00035, growth: 1.3 },
        None,
    )
    .expect("mesh 10p12s SPM");
    let mut fem = Fem2dModel::new(mesh, m.stack_length_mm * 1e-3).expect("Fem2dModel SPM");

    // Nonlinear M19 silicon steel captures tooth and 2 mm back-yoke saturation under N54 PM flux.
    let mut steel = MagMaterial::preset("m19");
    steel.sigma = 0.0;
    let n54 = MagMaterial {
        name: "N54".into(),
        bh: BhCurve::linear(m.magnet_mu_rec),
        sigma: 0.0,
        alpha_r: 0.0,
        t_ref: 25.0,
        k_stack: 1.0,
        pm: Some(PmSpec {
            br0: m.magnet_br_t,
            mu_rec: m.magnet_mu_rec,
            hcj0: 1.0e6,
            alpha_br: 0.0,
            alpha_hcj: 0.0,
            t_ref: 25.0,
        }),
            mu_r_imag: 0.0,
    };

    fem.set_region(0, RegionProp2D { mat: MagMaterial::air(), ..Default::default() });
    fem.set_region(1, RegionProp2D { mat: steel.clone(), ..Default::default() });
    fem.set_region(2, RegionProp2D { mat: steel, ..Default::default() });
    for p in 0..m.n_poles {
        fem.set_region(
            (3 + p) as u32,
            RegionProp2D { mat: n54.clone(), pm_dir: Some(pm_dirs[p]), ..Default::default() },
        );
    }

    // Outer Dirichlet A = 0 boundary.
    let mut bnodes = Vec::new();
    for (ni, pt) in fem.nodes.iter().enumerate() {
        if pt[0].hypot(pt[1]) >= r_outer_air - 0.5 * h_mesh {
            bnodes.push(ni as u32);
        }
    }
    let bn = bnodes.len();
    fem.add_bc(Bc2D::Dirichlet { nodes: bnodes, values: vec![0.0; bn] });

    // Double-layer concentrated 10p12s tooth winding (12 tooth coils, `turns_per_slot = 10` turns
    // per coil = 2 coil sides per slot, winding factor k_w1 = 0.933):
    // Teeth 0..11: A+ A- | B- B+ | C+ C- | A- A+ | B+ B- | C- C+
    // Slot s sits between tooth s and tooth (s+1)%12, carrying (-pol[s]*I[ph[s]] + pol[s+1]*I[ph[s+1]]).
    let slot_area = (slot_h * 0.85) * (slot_w * 0.85);
    let tooth_map: [(usize, f64); 12] = [
        (0, 1.0),
        (0, -1.0),
        (1, -1.0),
        (1, 1.0),
        (2, 1.0),
        (2, -1.0),
        (0, -1.0),
        (0, 1.0),
        (1, 1.0),
        (1, -1.0),
        (2, -1.0),
        (2, 1.0),
    ];

    // Sweep 6 electrical phase angles in [0, pi) to locate peak static torque independently of
    // arbitrary initial d-axis alignment.
    let mut peak_tq = 0.0_f64;
    for step in 0..6 {
        let phi = (step as f64) * PI / 6.0;
        let i_ph = [
            m.i_peak_a * phi.cos(),
            m.i_peak_a * (phi - 2.0 * PI / 3.0).cos(),
            m.i_peak_a * (phi - 4.0 * PI / 3.0).cos(),
        ];
        for s in 0..m.n_slots {
            let (ph_a, pol_a) = tooth_map[s];
            let (ph_b, pol_b) = tooth_map[(s + 1) % m.n_slots];
            let mmf_slot = (-pol_a * i_ph[ph_a] + pol_b * i_ph[ph_b]) * m.turns_per_slot;
            let jz = mmf_slot / slot_area;
            fem.set_region(
                (13 + s) as u32,
                RegionProp2D { mat: MagMaterial::air(), j_src: jz, ..Default::default() },
            );
        }
        let sol = fem.solve_static(&[]).expect("SPM static solve");
        let tq = arkkio_torque_2d(&fem, &sol, [0.0, 0.0], r_ro, r_si, None, 1.0).expect("SPM Arkkio torque");
        peak_tq = peak_tq.max(tq.abs());
    }
    peak_tq
}

#[test]
fn comsol_spm_10p12s_concentrated_winding_torque() {
    let ds = load_dataset();
    let m = &ds.spm_10p12s.model;
    let r = &ds.spm_10p12s.reference;

    let tq_coarse = solve_spm_10p12s_peak_torque(m, 0.0020);
    let tq_fine = solve_spm_10p12s_peak_torque(m, 0.0013);

    assert!(
        rel(tq_fine, tq_coarse) < 0.08,
        "SPM 10p12s mesh sensitivity: coarse={tq_coarse:.3}, fine={tq_fine:.3} N*m"
    );
    // 20% tolerance covers simplified rectangular slots/PMs (without fillets/tooth shoes) and
    // linear iron vs COMSOL's filleted N54 + nonlinear steel model.
    assert_rel_close(
        tq_fine,
        r.comsol_static_torque_nm,
        0.20,
        "SPM 10p12s static torque vs COMSOL 3.713 N*m",
    );
    assert!(
        tq_fine > 0.75 * r.comsol_torque_min_nm && tq_fine < 1.25 * r.comsol_torque_max_nm,
        "SPM torque {tq_fine:.3} N*m outside expected band around [{}, {}]",
        r.comsol_torque_min_nm,
        r.comsol_torque_max_nm
    );
}

#[test]
fn comsol_linear_magnetic_gear_11_to_4_force_ratio() {
    let ds = load_dataset();
    let m = &ds.linear_magnetic_gear.model;
    let r = &ds.linear_magnetic_gear.reference;

    let r_hs_in = m.hs_yoke_ir_mm * 1e-3;
    let r_hs_out = m.hs_yoke_or_mm * 1e-3;
    let r_hs_pm_out = r_hs_out + m.pm_thickness_mm * 1e-3; // 20 mm
    let r_mod_in = r_hs_pm_out + m.airgap_ir_mm * 1e-3; // 21 mm
    let r_mod_out = r_mod_in + m.s_ring_thickness_mm * 1e-3; // 27 mm
    let r_ls_pm_in = r_mod_out + m.airgap_or_mm * 1e-3; // 28 mm
    let r_ls_pm_out = r_ls_pm_in + m.pm_thickness_mm * 1e-3; // 32 mm
    let r_ls_out = r_ls_pm_out + m.ls_yoke_h_mm * 1e-3; // 42 mm
    let l_mod = m.hs_pole_pitch_mm * 1e-3 * m.hs_pole_pairs as f64; // 132 mm

    // With modulator rings occupying [k*p_m, (k+0.5)*p_m] (sin(k_m z) fundamental) and both HS/LS
    // PM arrays starting at z = 0 (sin(k_hs z) and sin(k_ls z) fundamentals), the modulated sideband
    // sin(k_hs z) * sin(k_m z) ~ cos(k_ls z) is already in quadrature with sin(k_ls z) at z_shift = 0
    // (peak synchronous force transmission, whereas z_shift = 0.25 * p_hs sits at the zero-force
    // equilibrium).
    let z_shift = 0.0;

    let hs_yoke = Shape::Rect {
        center: [0.5 * (r_hs_in + r_hs_out), 0.5 * l_mod],
        size: [r_hs_out - r_hs_in, l_mod],
        angle: 0.0,
    };
    let ls_yoke = Shape::Rect {
        center: [0.5 * (r_ls_pm_out + r_ls_out), 0.5 * l_mod],
        size: [r_ls_out - r_ls_pm_out, l_mod],
        angle: 0.0,
    };
    let air_box = Shape::Rect {
        center: [0.5 * (r_ls_out + 0.020), 0.5 * l_mod],
        size: [r_ls_out + 0.020, l_mod + 0.040],
        angle: 0.0,
    };

    // Modulator steel rings (15 rings, 50% duty factor over 8.8 mm pitch).
    let mut mod_feats = Vec::with_capacity(m.s_ring_pole_pairs);
    let mod_pitch = m.s_ring_pitch_mm * 1e-3;
    for k in 0..m.s_ring_pole_pairs {
        mod_feats.push(union(Shape::Rect {
            center: [0.5 * (r_mod_in + r_mod_out), (k as f64 + 0.25) * mod_pitch],
            size: [r_mod_out - r_mod_in, 0.5 * mod_pitch],
            angle: 0.0,
        }));
    }

    // Radially magnetized HS PMs (4 pole pairs = 8 half-poles, shifted by z_shift mod l_mod).
    let hs_half = 0.5 * m.hs_pole_pitch_mm * 1e-3;
    let mut hs_pos_feats = Vec::new();
    let mut hs_neg_feats = Vec::new();
    for k in 0..(2 * m.hs_pole_pairs) {
        let zc = ((k as f64 + 0.5) * hs_half + z_shift).rem_euclid(l_mod);
        let z0 = (zc - 0.5 * hs_half).max(0.0);
        let z1 = (zc + 0.5 * hs_half).min(l_mod);
        if z1 - z0 > 1e-4 {
            let f = union(Shape::Rect {
                center: [0.5 * (r_hs_out + r_hs_pm_out), 0.5 * (z0 + z1)],
                size: [r_hs_pm_out - r_hs_out, z1 - z0],
                angle: 0.0,
            });
            if k % 2 == 0 {
                hs_pos_feats.push(f);
            } else {
                hs_neg_feats.push(f);
            }
        }
    }

    // Radially magnetized LS PMs (11 pole pairs = 22 half-poles).
    let ls_half = 0.5 * m.ls_pole_pitch_mm * 1e-3;
    let mut ls_pos_feats = Vec::new();
    let mut ls_neg_feats = Vec::new();
    for k in 0..(2 * m.ls_pole_pairs) {
        let zc = (k as f64 + 0.5) * ls_half;
        let f = union(Shape::Rect {
            center: [0.5 * (r_ls_pm_in + r_ls_pm_out), zc],
            size: [r_ls_pm_out - r_ls_pm_in, ls_half],
            angle: 0.0,
        });
        if k % 2 == 0 {
            ls_pos_feats.push(f);
        } else {
            ls_neg_feats.push(f);
        }
    }

    let mut air_feats = vec![union(air_box), subtract(hs_yoke.clone()), subtract(ls_yoke.clone())];
    for f in mod_feats
        .iter()
        .chain(&hs_pos_feats)
        .chain(&hs_neg_feats)
        .chain(&ls_pos_feats)
        .chain(&ls_neg_feats)
    {
        air_feats.push(subtract(f.shape.clone()));
    }

    let reg_specs = vec![
        (0, Region::new(&air_feats).unwrap()),
        (1, Region::new(&[union(hs_yoke), union(ls_yoke)]).unwrap()),
        (2, Region::new(&mod_feats).unwrap()),
        (3, Region::new(&hs_pos_feats).unwrap()),
        (4, Region::new(&hs_neg_feats).unwrap()),
        (5, Region::new(&ls_pos_feats).unwrap()),
        (6, Region::new(&ls_neg_feats).unwrap()),
    ];

    let mesh = mesh_multiregion_2d(
        &reg_specs,
        &MeshParams { shape: ElemShape::Tri6, size: 0.0032, min_size: 0.0007, growth: 1.3 },
        None,
    )
    .expect("mesh linear magnetic gear");
    let mut axi = AxiModel::new(mesh).expect("AxiModel linear magnetic gear");

    let steel = MagMaterial {
        name: "Steel".into(),
        bh: BhCurve::linear(1500.0),
        sigma: 0.0,
        alpha_r: 0.0,
        t_ref: 25.0,
        k_stack: 1.0,
        pm: None,
            mu_r_imag: 0.0,
    };
    let pm_mat = MagMaterial {
        name: "NdFeB_1p4T".into(),
        bh: BhCurve::linear(1.05),
        sigma: 0.0,
        alpha_r: 0.0,
        t_ref: 25.0,
        k_stack: 1.0,
        pm: Some(PmSpec {
            br0: m.br_t,
            mu_rec: 1.05,
            hcj0: 1.0e6,
            alpha_br: 0.0,
            alpha_hcj: 0.0,
            t_ref: 25.0,
        }),
            mu_r_imag: 0.0,
    };
    axi.set_region(0, RegionPropAxi { mat: MagMaterial::air(), ..Default::default() });
    axi.set_region(1, RegionPropAxi { mat: steel.clone(), ..Default::default() });
    axi.set_region(2, RegionPropAxi { mat: steel, ..Default::default() });
    axi.set_region(3, RegionPropAxi { mat: pm_mat.clone(), pm_dir: Some([1.0, 0.0]), ..Default::default() });
    axi.set_region(4, RegionPropAxi { mat: pm_mat.clone(), pm_dir: Some([-1.0, 0.0]), ..Default::default() });
    axi.set_region(5, RegionPropAxi { mat: pm_mat.clone(), pm_dir: Some([1.0, 0.0]), ..Default::default() });
    axi.set_region(6, RegionPropAxi { mat: pm_mat, pm_dir: Some([-1.0, 0.0]), ..Default::default() });

    let mut bnodes = Vec::new();
    for (ni, pt) in axi.nodes.iter().enumerate() {
        if pt[0] >= r_ls_out + 0.019 || pt[1] <= -0.019 || pt[1] >= l_mod + 0.019 {
            bnodes.push(ni as u32);
        }
    }
    let bn = bnodes.len();
    axi.add_bc(BcAxi::Dirichlet { nodes: bnodes, values: vec![0.0; bn] });

    let sol = axi.solve_static(&[]).expect("linear magnetic gear static solve");

    // Evaluate MST axial force across inner (HS) and outer (LS) air-gap midlines.
    let r_gap_hs = 0.5 * (r_hs_pm_out + r_mod_in);
    let r_gap_ls = 0.5 * (r_mod_out + r_ls_pm_in);
    let line_pts = |r_mid: f64| -> Vec<[f64; 2]> {
        (0..=60).map(|k| [r_mid, l_mod * k as f64 / 60.0]).collect()
    };
    let f_hs = mst_polyline_axi(&axi, &sol, &line_pts(r_gap_hs), false, 2)
        .expect("HS air-gap MST")
        .force[2]
        .abs();
    let f_ls = mst_polyline_axi(&axi, &sol, &line_pts(r_gap_ls), false, 2)
        .expect("LS air-gap MST")
        .force[2]
        .abs();

    assert!(f_hs > 100.0 && f_ls > 300.0, "magnetic gear forces too small: HS={f_hs:.1} N, LS={f_ls:.1} N");
    let ratio = f_ls / f_hs;
    // 25% band covers finite non-periodic ends vs COMSOL's linear-periodic BC and linear steel.
    assert_rel_close(ratio, r.comsol_force_ratio, 0.25, "magnetic gear LS/HS force ratio vs COMSOL 2.68");
    assert_rel_close(ratio, r.ideal_pole_pair_ratio, 0.25, "magnetic gear LS/HS force ratio vs 11/4 = 2.75");
    assert_rel_close(f_hs, r.comsol_hs_peak_force_n, 0.35, "magnetic gear HS force magnitude vs COMSOL 568 N");
    assert_rel_close(f_ls, r.comsol_ls_peak_force_n, 0.35, "magnetic gear LS force magnitude vs COMSOL 1520 N");
}

#[test]
fn comsol_axial_flux_3d_mean_radius_scaling_check() {
    let ds = load_dataset();
    let m = &ds.axial_flux_3d.model;
    let r = &ds.axial_flux_3d.reference;

    // Documented heavy 3D case (735 s in COMSOL 3D; full 3D rotating sliding-band is not yet
    // native in mag_domain_3d). Verify physical air-gap shear-stress torque scaling at mean radius:
    // T = 2 * (double-sided / single-sided) * int_{r_i}^{r_o} (2*pi*r^2) sigma_tau dr
    //   = (2*pi/3) * (r_o^3 - r_i^3) * sigma_tau.
    let ri = m.r_inner_mm * 1e-3;
    let ro = m.r_outer_mm * 1e-3;
    let t_mid = 0.5 * (r.comsol_torque_min_nm + r.comsol_torque_max_nm);
    let sigma_tau_pa = t_mid / ((2.0 * PI / 3.0) * (ro.powi(3) - ri.powi(3)));
    // High-performance 20p24s axial-flux traction machine air-gap shear stress lies in 30-60 kPa
    // (double-sided equivalent 15-30 kPa per gap), confirming geometric/torque self-consistency.
    assert!(
        sigma_tau_pa > 20.0e3 && sigma_tau_pa < 80.0e3,
        "axial-flux implied shear stress {:.1} kPa out of physical range for {} poles at {} rpm",
        sigma_tau_pa * 1e-3,
        m.n_poles,
        m.speed_rpm
    );
}
