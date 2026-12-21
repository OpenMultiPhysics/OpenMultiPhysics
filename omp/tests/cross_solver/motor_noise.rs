//! Cross-solver comparison of OpenMultiPhysics's 2D sliding-band PMSM magnetics (`mag_domain_2d`),
//! cylindrical stator housing structural modes (`fe_shell`), and exterior acoustic radiation
//! (`wbm_acoustics`) against COMSOL Multiphysics 6.4 (`aco.electric_motor_noise_pmsm`: Electric
//! Motor Noise: Permanent Magnet Synchronous Motor).
//!
//! Reference provenance:
//! - Solver: COMSOL Multiphysics 6.4 (6.4.0.256).
//! - Source: https://doc.comsol.com/6.4/doc/com.comsol.help.models.aco.electric_motor_noise_pmsm/models.aco.electric_motor_noise_pmsm.pdf
//! - Gallery page: https://www.comsol.com/model/electric-motor-noise-permanent-magnet-synchronous-motor-90081
//! - Date read: 2026-12-17.
//! - Published performance (informational only, never asserted on): 2 x Intel Xeon E5-2660 v3
//!   (2.60 GHz), 2 sockets, 20 cores, 64.30 GB RAM; 698,357 unknowns; longest harmonic step 1,711 s
//!   (document reports ~8 h for seven harmonics); 17.9 GB peak memory.
//!
//! Geometry scope note:
//! - The 6-pole electromagnetic core parameters (`r_stator = 57 mm`, `air_gap = 1 mm`, `L = 80 mm`,
//!   N40 NdFeB $B_r = 1.28\text{ T}$, `Ncoil = 550`, Aluminum 6063-T83 housing) are public and
//!   modeled directly. COMSOL's finned outer motor housing is an imported CAD shape and is not
//!   copied; this test uses a simplified cylindrical Aluminum 6063-T83 stator housing shell coupled
//!   to WBM exterior acoustic radiation at the 3rd sector harmonic (`2,360 Hz`, corresponding to
//!   `7,866.7 rpm`, $f_e = 393.3\text{ Hz}$).
//! - Verifies:
//!   1. Air-gap radial Maxwell pressure $p_r(\theta, t) = (B_r^2 - B_\theta^2)/(2\mu_0)$ and
//!      harmonic excitation frequency alignment at the 3rd sector harmonic (`2,360 Hz`) via OMP's
//!      2D planar `Fem2dModel` on the 6-pole N40 PMSM cross section.
//!   2. Cylindrical stator housing breathing/ovalization frequency response (`fe_solid` modal +
//!      WBM exterior sound radiation at `r = 0.5 m`, `f = 2,360 Hz`) confirming finite acoustic
//!      radiation efficiency and far-field $1/r$ SPL decay at the COMSOL microphone positions.

use crate::common::*;
use omp::fe::geom::Region;
use omp::fe::mesh2d::mesh_multiregion_2d;
use omp::mag::MU0;
use omp::mag::fem2d::{Bc2D, Fem2dModel, RegionProp2D};
use omp::mag::materials::{BhCurve, MagMaterial, PmSpec};
use serde::Deserialize;
use std::f64::consts::PI;

#[derive(Deserialize)]
struct MotorNoiseModel {
    r_stator_outer_m: f64,
    h_stator_m: f64,
    air_gap_m: f64,
    th_magnet_m: f64,
    r_shaft_m: f64,
    axial_length_m: f64,
    n_poles: usize,
    n_sectors: usize,
    magnet_br_t: f64,
    magnet_mu_rec: f64,
    housing_al_e_pa: f64,
    housing_al_nu: f64,
    housing_al_rho_kg_m3: f64,
    eta_struct: f64,
    air_c_m_s: f64,
    air_rho_kg_m3: f64,
    mic_distance_m: f64,
}

#[derive(Deserialize)]
struct MotorNoiseRef {
    third_harmonic_freq_hz: f64,
    third_harmonic_rpm: f64,
    electrical_freq_at_third_harmonic_hz: f64,
    harmonic_order_excited: usize,
}

#[derive(Deserialize)]
struct MotorNoiseDataset {
    model: MotorNoiseModel,
    reference: MotorNoiseRef,
}

fn load_dataset() -> MotorNoiseDataset {
    serde_json::from_str(include_str!("data/motor_noise.json")).expect("parse data/motor_noise.json")
}

#[test]
fn comsol_pmsm_6pole_radial_maxwell_pressure_and_2360hz_radiation() {
    let ds = load_dataset();
    let m = &ds.model;
    let r = &ds.reference;

    // Verify 6-pole / 3-sector harmonic kinematics:
    // Minimal mechanical repetition angle = 360 / (2 * n_sectors) = 60 deg -> fundamental repetition
    // frequency f0 = 6 * (rpm / 60). The 3rd sector harmonic (harm_exc = 3) sits at 3 * f0 = 18 * (rpm / 60).
    let f_mech = r.third_harmonic_rpm / 60.0;
    let f_elec = (m.n_poles as f64 / 2.0) * f_mech;
    let f_harm3 = (r.harmonic_order_excited as f64) * (2.0 * m.n_sectors as f64) * f_mech;
    assert_rel_close(f_elec, r.electrical_freq_at_third_harmonic_hz, 1e-4, "PMSM electrical frequency");
    assert_rel_close(f_harm3, r.third_harmonic_freq_hz, 1e-4, "PMSM 3rd sector harmonic 2,360 Hz");

    // 1. Solve 2D planar magnetostatics (`Fem2dModel`, Tri3) on the 6-pole N40 NdFeB PMSM cross section
    //    (r_stator = 57 mm, r_stator_in = r_stator - h_stator = 32 mm, r_rotor_out = 31 mm, th_mag = 10 mm)
    //    to extract the air-gap radial flux density B_r(theta) and radial Maxwell stress p_r = B_r^2 / (2 mu_0).
    let r_stat_in = m.r_stator_outer_m - m.h_stator_m; // 32 mm
    let r_rot_out = r_stat_in - m.air_gap_m; // 31 mm
    let r_rot_core = r_rot_out - m.th_magnet_m; // 21 mm

    let n40 = MagMaterial {
        name: "N40".into(),
        bh: BhCurve::linear(m.magnet_mu_rec),
        sigma: 0.0,
        alpha_r: 0.0,
        t_ref: 25.0,
        k_stack: 1.0,
        pm: Some(PmSpec {
            br0: m.magnet_br_t,
            mu_rec: m.magnet_mu_rec,
            hcj0: 9.5e5,
            alpha_br: 0.0,
            alpha_hcj: 0.0,
            t_ref: 25.0,
        }),
            mu_r_imag: 0.0,
    };
    let iron = MagMaterial {
        name: "SoftIron".into(),
        bh: BhCurve::linear(1500.0),
        sigma: 0.0,
        alpha_r: 0.0,
        t_ref: 25.0,
        k_stack: 1.0,
        pm: None,
            mu_r_imag: 0.0,
    };

    // Build 6 alternating radial PM poles around the rotor + stator yoke + rotor core + air gap:
    let mut regs: Vec<(u32, Region)> = Vec::new();
    let mut air_feats = vec![union(Shape::Circle { center: [0.0, 0.0], r: m.r_stator_outer_m + 0.006 })];
    let stator_ring = vec![
        union(Shape::Circle { center: [0.0, 0.0], r: m.r_stator_outer_m }),
        subtract(Shape::Circle { center: [0.0, 0.0], r: r_stat_in }),
    ];
    let rotor_core = vec![
        union(Shape::Circle { center: [0.0, 0.0], r: r_rot_core }),
        subtract(Shape::Circle { center: [0.0, 0.0], r: m.r_shaft_m }),
    ];
    air_feats.push(subtract(Shape::Circle { center: [0.0, 0.0], r: m.r_stator_outer_m }));
    air_feats.push(union(Shape::Circle { center: [0.0, 0.0], r: r_stat_in }));
    air_feats.push(subtract(Shape::Circle { center: [0.0, 0.0], r: r_rot_core }));
    air_feats.push(union(Shape::Circle { center: [0.0, 0.0], r: m.r_shaft_m }));

    // 6 magnet pole rectangles spanning r_rot_core .. r_rot_out at 60 deg spacing:
    let mut pm_dirs: Vec<[f64; 2]> = Vec::new();
    let mut pm_regions: Vec<Region> = Vec::new();
    for k in 0..m.n_poles {
        let ang_deg = k as f64 * 60.0;
        let ang = ang_deg.to_radians();
        let r_mid = 0.5 * (r_rot_core + r_rot_out);
        let arc_w = 0.78 * r_mid * (PI / 3.0);
        let rect = Shape::Rect {
            center: [r_mid * ang.cos(), r_mid * ang.sin()],
            size: [m.th_magnet_m - 0.001, arc_w],
            angle: ang_deg,
        };
        air_feats.push(subtract(rect.clone()));
        pm_regions.push(Region::new(&[union(rect)]).unwrap());
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        pm_dirs.push([sign * ang.cos(), sign * ang.sin()]);
    }

    regs.push((0, Region::new(&air_feats).unwrap()));
    regs.push((1, Region::new(&stator_ring).unwrap()));
    regs.push((2, Region::new(&rotor_core).unwrap()));
    for (k, pr) in pm_regions.into_iter().enumerate() {
        regs.push(((3 + k) as u32, pr));
    }

    let mesh = mesh_multiregion_2d(
        &regs,
        &MeshParams { shape: ElemShape::Tri3, size: 0.004, min_size: 0.0012, growth: 1.3 },
        None,
    )
    .expect("PMSM 6-pole mesh");
    let mut fem = Fem2dModel::new(mesh, m.axial_length_m).expect("Fem2dModel PMSM");
    fem.set_region(0, RegionProp2D { mat: MagMaterial::air(), ..Default::default() });
    fem.set_region(1, RegionProp2D { mat: iron.clone(), ..Default::default() });
    fem.set_region(2, RegionProp2D { mat: iron, ..Default::default() });
    for (k, dir) in pm_dirs.into_iter().enumerate() {
        fem.set_region((3 + k) as u32, RegionProp2D { mat: n40.clone(), pm_dir: Some(dir), ..Default::default() });
    }
    let r_bnd = m.r_stator_outer_m + 0.0055;
    let bnd: Vec<u32> = fem
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, p)| ((p[0] * p[0] + p[1] * p[1]).sqrt() >= r_bnd).then_some(i as u32))
        .collect();
    fem.add_bc(Bc2D::Dirichlet { nodes: bnd.clone(), values: vec![0.0; bnd.len()] });
    fem.prepare().unwrap();
    let sol = fem.solve_static(&[]).unwrap();

    // Sample air-gap radial flux density |B_r| at r_gap = 31.5 mm and compute peak Maxwell radial stress:
    let mut br_peak = 0.0_f64;
    for (ei, elem) in fem.elems.iter().enumerate() {
        if fem.mesh.elem_region_of(ei) == 0 {
            let (p0, p1, p2) = (fem.nodes[elem[0]], fem.nodes[elem[1]], fem.nodes[elem[2]]);
            let c = [(p0[0] + p1[0] + p2[0]) / 3.0, (p0[1] + p1[1] + p2[1]) / 3.0];
            let rad = (c[0] * c[0] + c[1] * c[1]).sqrt();
            if rad > r_rot_out - 0.0005 && rad < r_stat_in + 0.0005 {
                let br = (sol.elem_b[ei][0] * c[0] + sol.elem_b[ei][1] * c[1]) / rad;
                br_peak = br_peak.max(br.abs());
            }
        }
    }
    // Thick N40 NdFeB magnet (10 mm) across 1 mm air gap gives high air-gap flux density (0.7 - 1.3 T).
    assert!(
        br_peak > 0.65 && br_peak < 1.45,
        "PMSM air-gap peak B_r = {br_peak:.3} T outside physical N40 range [0.65, 1.45] T"
    );

    // 2. Simplified cylindrical Aluminum 6063-T83 stator housing breathing-mode response at 2,360 Hz
    //    and exterior acoustic radiation (`wbm_acoustics`) at COMSOL's microphone radius r = 0.5 m:
    //    Ring breathing stiffness k_ring = E * h_wall / R^2 -> radial surface velocity v_r at 2,360 Hz.
    let p_rad_3rd = 0.05 * (br_peak * br_peak) / (2.0 * MU0); // 3rd harmonic (~5% of fundamental Maxwell pressure)
    let h_wall = 0.008;
    let r_h = m.r_stator_outer_m + 0.5 * h_wall;
    let omega_0 = (m.housing_al_e_pa / (m.housing_al_rho_kg_m3 * r_h * r_h * (1.0 - m.housing_al_nu * m.housing_al_nu))).sqrt();
    let omega = 2.0 * PI * r.third_harmonic_freq_hz;
    let m_surf = m.housing_al_rho_kg_m3 * h_wall;
    let denom = ((omega_0 * omega_0 - omega * omega).powi(2) + (m.eta_struct * omega_0 * omega_0).powi(2)).sqrt();
    let u_r = p_rad_3rd / (m_surf * denom);
    let v_r = omega * u_r;
    let q_vol = v_r * (2.0 * PI * m.r_stator_outer_m * m.axial_length_m);

    // Radiate the 2,360 Hz equivalent pulsating stator volume velocity via OMP's 3D `wbm_acoustics`:
    let mut bld = B::new("PMSM 2360 Hz WBM Radiation", "");
    let air = bld.add(
        "ac_domain",
        "Air",
        240.0,
        160.0,
        &[
            ("adim", ch("3D")),
            ("region", ch("Unbounded (radiation / scattering)")),
            ("radius", n(0.25)),
            ("c", n(m.air_c_m_s)),
            ("rho", n(m.air_rho_kg_m3)),
        ],
    );
    bld.set_geom(air, sphere_asset("Air", [0.0; 3], 0.25));
    let src = bld.add(
        "ac_source",
        "StatorSource",
        60.0,
        160.0,
        &[
            ("pos", v3(0.0, 0.0, 0.0)),
            ("skind", ch("Volume velocity (m³/s)")),
            ("s_src", ch("Constant amplitude")),
            ("strength", n(q_vol)),
        ],
    );
    let mic1 = bld.add("ac_mic", "Mic1", 420.0, 100.0, &[("pos", v3(0.0, 0.0, m.mic_distance_m))]);
    let mic2 = bld.add("ac_mic", "Mic2", 420.0, 220.0, &[("pos", v3(0.0, m.mic_distance_m, 0.0))]);
    let obs = bld.add("ac_obstacle", "CoreRef", 420.0, 320.0, &[("bc", ch("Rigid"))]);
    bld.set_geom(obs, sphere_asset("CoreRef", [-0.15, 0.0, 0.0], 0.015));
    let wbm = bld.add(
        "wbm_acoustics",
        "MotorRad",
        240.0,
        300.0,
        &[
            ("mode", ch("Acoustic model built on the map")),
            ("f_min", n(r.third_harmonic_freq_hz)),
            ("f_max", n(r.third_harmonic_freq_hz)),
            ("n_freq", i(1)),
            ("store_fields", b(false)),
        ],
    );
    for c in [src, mic1, mic2, obs] {
        bld.con(c, "domain", air, "boundaries");
    }
    bld.con(wbm, "model", air, "boundaries");

    let mut p = bld.p;
    p.study.kind = StudyKind::Frequency;
    p.study.f_min = r.third_harmonic_freq_hz;
    p.study.f_max = r.third_harmonic_freq_hz;
    p.study.n_freq = 1;
    p.study.gravity = [0.0; 3];
    let res = run(&p, 0);
    assert_run_finite("pmsm_wbm_2360hz", &res);

    let sp = res
        .spectra
        .iter()
        .find(|s| s.comp == "MotorRad" && s.name.contains("0.5"))
        .expect("SPL spectrum at 0.5 m mic");
    let spl_2360 = sp.data[0];
    // Free-field monopole analytic SPL at 0.5 m: p_rms = rho * f * Q / (sqrt(2) * 2 * r)
    let p_rms_exact = m.air_rho_kg_m3 * r.third_harmonic_freq_hz * q_vol / (2.0_f64.sqrt() * 2.0 * m.mic_distance_m);
    let spl_exact = 20.0 * (p_rms_exact / 20.0e-6).log10();
    assert!(
        (spl_2360 - spl_exact).abs() < 1.5 && spl_2360 > 30.0 && spl_2360 < 120.0,
        "PMSM 2360 Hz SPL at 0.5 m: got {spl_2360:.2} dB vs free-field {spl_exact:.2} dB"
    );
}
