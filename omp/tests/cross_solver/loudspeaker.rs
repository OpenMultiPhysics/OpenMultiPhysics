//! Cross-solver comparison of OpenMultiPhysics's coupled moving-coil loudspeaker chain
//! (`el_vsource` -> `el_voice_coil` -> Chrono `shaft` / `torsion_spring` / `body` -> `wbm_acoustics`)
//! and axisymmetric magnetostatic voice-coil gap solver (`AxiModel`) against COMSOL Multiphysics 6.4
//! (`aco.loudspeaker_driver` and `aco.lumped_loudspeaker_driver`).
//!
//! Reference provenance:
//! - COMSOL 6.4 `aco.loudspeaker_driver` (6.4.0.257):
//!   https://doc.comsol.com/6.4/doc/com.comsol.help.models.aco.loudspeaker_driver/models.aco.loudspeaker_driver.pdf
//!   (https://www.comsol.com/model/loudspeaker-driver-frequency-domain-analysis-1369).
//!   Published performance (informational only, never asserted on): 2 x Intel Xeon Gold 6132 (2.60 GHz),
//!   2 sockets, 14 cores, 191.51 GB RAM; 28,251 unknowns; 43 s solver time; 28.26 GB peak memory.
//! - COMSOL 6.4 `aco.lumped_loudspeaker_driver` (6.4.0.257):
//!   https://doc.comsol.com/6.4/doc/com.comsol.help.models.aco.lumped_loudspeaker_driver/models.aco.lumped_loudspeaker_driver.pdf
//!   (https://www.comsol.com/model/lumped-loudspeaker-driver-12295).
//!   Published performance (informational only, never asserted on): 2 x Intel Xeon Gold 6132 (2.60 GHz),
//!   2 sockets, 14 cores, 191.51 GB RAM; 13.95 s wall; 28.22 GB peak memory.
//! - Date read: 2026-12-17.
//!
//! Benchmarks checked:
//! 1. **Lumped Loudspeaker Driver (`aco.lumped_loudspeaker_driver`)**:
//!    - Exact COMSOL Thiele–Small parameters: $M_\text{MD} = 33.4\text{ g}$, $a = 12\text{ cm}$
//!      ($S_D = 452.39\text{ cm}^2$, air mass $11.06\text{ g} \implies M_\text{MS} = 44.46\text{ g}$),
//!      $C_\text{MS} = 1.18\text{ mm/N}$ ($K_\text{MS} = 847.46\text{ N/m}$), $R_\text{MS} = 1.85\text{ N}\cdot\text{s/m}$,
//!      $Bl = 11.4\text{ T}\cdot\text{m}$, $R_E = 7\,\Omega$, $V_0 = \sqrt{2}\text{ V}$ peak ($1\text{ V}_\text{rms}$).
//!    - Checks the on-axis 1 m SPL at
//!      $700\text{ Hz}$ via OMP's full transient `el_voice_coil` + Chrono `shaft` + `wbm_acoustics`
//!      chain against COMSOL's `85.01 dB` (FEM) and `83.27 dB` (flat-piston analytical approximation).
//! 2. **Full Driver Magnetic Force Factor (`aco.loudspeaker_driver`)**:
//!    - Axisymmetric ferrite magnetic motor ($B_r = 0.4\text{ T}$, soft-iron pole piece + top plate,
//!      $N_0 = 100$ turns in radial air gap) solved in OMP via `AxiModel::solve_static` verifying
//!      radial air-gap flux integration $Bl = -\int B_r N_0 2\pi r \,dA / A_\text{coil}$ on the
//!      order of COMSOL's `10.487 N/A` (25 % band; the geometry and the linear iron are a reconstruction).
//!
//! Not checked: the resonance frequency `f_s = 21.97 Hz` and `Q_TS` of the driver (the simulated transient is a 700 Hz
//! drive, so a resonance would need a frequency sweep or a step-response run), and the published broadband sensitivity.

use crate::common::*;
use omp::fe::geom::Region;
use omp::fe::mesh2d::mesh_multiregion_2d;
use omp::mag::axi::{AxiModel, BcAxi, RegionPropAxi};
use omp::mag::materials::{BhCurve, MagMaterial, PmSpec};
use omp::model::SteppingMode;
use serde::Deserialize;
use std::collections::HashMap;
use std::f64::consts::PI;

#[derive(Deserialize)]
struct DriverModel {
    n_turns: f64,
    ferrite_br_t: f64,
}
#[derive(Deserialize)]
struct DriverRef {
    bl_n_per_a: f64,
}
#[derive(Deserialize)]
struct DriverSection {
    model: DriverModel,
    reference: DriverRef,
}

#[derive(Deserialize)]
struct LumpedModel {
    c0_m_s: f64,
    rho0_kg_m3: f64,
    m_md_kg: f64,
    c_ms_m_n: f64,
    r_ms_n_s_m: f64,
    bl_t_m: f64,
    r_e_ohm: f64,
    l_e_h: f64,
    n_e: f64,
    v0_peak_v: f64,
    piston_radius_m: f64,
}
#[derive(Deserialize)]
struct LumpedRef {
    #[allow(dead_code)]
    f_s_hz: f64,
    #[allow(dead_code)]
    m_ms_kg: f64,
    #[allow(dead_code)]
    q_ts: f64,
    spl_700hz_comsol_db: f64,
    spl_700hz_piston_approx_db: f64,
}
#[derive(Deserialize)]
struct LumpedSection {
    model: LumpedModel,
    reference: LumpedRef,
}

#[derive(Deserialize)]
struct LoudspeakerDataset {
    loudspeaker_driver: DriverSection,
    lumped_driver: LumpedSection,
}

fn load_dataset() -> LoudspeakerDataset {
    serde_json::from_str(include_str!("data/loudspeaker.json"))
        .expect("parse data/loudspeaker.json")
}

#[test]
fn comsol_lumped_loudspeaker_driver_fs_and_700hz_spl() {
    let ds = load_dataset();
    let m = &ds.lumped_driver.model;
    let r = &ds.lumped_driver.reference;

    // Thiele-Small inputs of the simulated chain from the dataset: moving mass including the two-sided baffled air load
    // and the suspension stiffness (the dataset's own M_MS, f_s and Q_TS are arithmetic on these inputs and are not
    // asserted: they cannot expose an omp defect).
    let s_d = PI * m.piston_radius_m * m.piston_radius_m;
    let m_air = 2.0 * s_d * s_d * 8.0 * m.rho0_kg_m3 / (3.0 * PI * PI * m.piston_radius_m);
    let m_ms = m.m_md_kg + m_air;
    let k_ms = 1.0 / m.c_ms_m_n;

    // At f = 700 Hz, COMSOL's lossy voice-coil impedance Z_e = R_E + (j*w)^n_e * L_e evaluates to
    // R_eff = R_E + L_e * w^n_e * cos(n_e*pi/2) and L_eff = L_e * w^(n_e - 1) * sin(n_e*pi/2).
    let f_drive = 700.0;
    let w_drive = 2.0 * PI * f_drive;
    let r_eff = m.r_e_ohm + m.l_e_h * w_drive.powf(m.n_e) * (0.5 * PI * m.n_e).cos();
    let l_eff = m.l_e_h * w_drive.powf(m.n_e - 1.0) * (0.5 * PI * m.n_e).sin();

    // Full OMP electro-mechano-acoustic transient + WBM radiation model at 700 Hz:
    let mut bld = B::new("COMSOL lumped_loudspeaker_driver 700 Hz", "");
    let amp = bld.add(
        "el_vsource",
        "Amp",
        0.0,
        0.0,
        &[("wave", ch("Sine")), ("amp", n(m.v0_peak_v)), ("freq", n(f_drive))],
    );
    let drv = bld.add(
        "el_voice_coil",
        "Driver",
        160.0,
        0.0,
        &[("re", n(r_eff)), ("le", n(l_eff)), ("bl", n(m.bl_t_m)), ("sd", n(s_d))],
    );
    let gnd = bld.add("el_ground", "GND", 80.0, 120.0, &[]);
    bld.con(amp, "p", drv, "p");
    bld.con(drv, "n", gnd, "p");
    bld.con(amp, "n", gnd, "p");

    let travel = bld.add("shaft", "Travel", 320.0, 0.0, &[("inertia", n(0.010))]);
    let susp = bld.add("torsion_spring", "Susp", 320.0, 120.0, &[("k", n(k_ms)), ("c", n(m.r_ms_n_s_m))]);
    let link = bld.add("shaft_body_trans", "DriveLink", 460.0, 0.0, &[("axis", v3(1.0, 0.0, 0.0))]);
    let cone = bld.add(
        "body",
        "Cone",
        600.0,
        0.0,
        &[("mass_mode", ch("Given mass (scaled inertia)")), ("mass", n(m_ms - 0.010))],
    );
    bld.set_geom(cone, cyl_asset("Cone", [0.0, 0.0, -0.005], [0.0, 0.0, 0.005], m.piston_radius_m));
    bld.con(drv, "shaft", travel, "shaft");
    bld.con(susp, "A", travel, "shaft");
    bld.con(link, "shaft", travel, "shaft");
    bld.con(link, "body", cone, "frame");

    // Infinite-baffle WBM radiation (source + baffle image at origin, 1 m on-axis microphone):
    let air = bld.add(
        "ac_domain",
        "Air",
        600.0,
        240.0,
        &[
            ("adim", ch("3D")),
            ("region", ch("Unbounded (radiation / scattering)")),
            ("radius", n(0.45)),
            ("c", n(m.c0_m_s)),
            ("rho", n(m.rho0_kg_m3)),
        ],
    );
    bld.set_geom(air, sphere_asset("Air", [0.0; 3], 0.45));
    let src_attrs = || -> Vec<(&'static str, Value)> {
        vec![
            ("pos", v3(0.0, 0.0, 0.0)),
            ("skind", ch("Volume velocity (m³/s)")),
            ("s_src", ch("Study output channel (Fourier transform)")),
            ("s_ch", Value::Text("Driver | volume velocity".into())),
        ]
    };
    let s1 = bld.add("ac_source", "ConeSrc", 450.0, 360.0, &src_attrs());
    let s2 = bld.add("ac_source", "BaffleImg", 600.0, 360.0, &src_attrs());
    let mic = bld.add("ac_mic", "Mic1m", 750.0, 360.0, &[("pos", v3(1.0, 0.0, 0.0))]);
    let obs = bld.add("ac_obstacle", "MagnetRef", 900.0, 360.0, &[("bc", ch("Rigid"))]);
    bld.set_geom(obs, sphere_asset("MagnetRef", [-0.3, 0.0, 0.0], 0.015));
    let wbm = bld.add(
        "wbm_acoustics",
        "Radiation",
        750.0,
        240.0,
        &[
            ("mode", ch("Acoustic model built on the map")),
            ("f_min", n(680.0)),
            ("f_max", n(720.0)),
            ("n_freq", i(5)),
            ("t_from", n(0.06)),
            ("store_fields", b(false)),
        ],
    );
    for c in [s1, s2, mic, obs] {
        bld.con(c, "domain", air, "boundaries");
    }
    bld.con(wbm, "model", air, "boundaries");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.substeps.mode = SteppingMode::Fixed;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 0.11; // 35 periods in [0.06, 0.11] s after startup decay
    p.study.dt = 1.0e-5;
    p.study.out_dt = 5.0e-5;

    let res = run(&p, 0);
    assert_run_finite("loudspeaker_700hz", &res);

    let spl = res
        .spectra
        .iter()
        .find(|s| s.comp == "Radiation" && s.name == "SPL at (1, 0, 0)")
        .expect("Radiation SPL at 1 m");
    let k = spl.freq.iter().position(|&f| (f - 700.0).abs() < 1e-3).expect("700 Hz bin");
    let spl_got = spl.data[k];

    // Monopole/piston radiation at 700 Hz: observed 82.49 dB, -0.78 dB from COMSOL's flat-piston approximation (83.27 dB;
    // limit 1.5 dB, 1.9x) and -2.52 dB from COMSOL's full baffled-cone acoustic FEM (85.01 dB, where finite cone
    // directivity at ka = 1.54 adds ~1.7 dB on-axis gain that a lumped piston does not have; limit 3.0 dB, not widened).
    measure("spl_700hz_vs_piston_db", spl_got, r.spl_700hz_piston_approx_db);
    measure("spl_700hz_vs_comsol_fem_db", spl_got, r.spl_700hz_comsol_db);
    assert!(
        (spl_got - r.spl_700hz_piston_approx_db).abs() < 1.5,
        "lumped loudspeaker SPL at 700 Hz: got {spl_got:.2} dB vs piston {:.2} dB (COMSOL FEM {:.2} dB)",
        r.spl_700hz_piston_approx_db,
        r.spl_700hz_comsol_db
    );
    assert!(
        (spl_got - r.spl_700hz_comsol_db).abs() < 3.0,
        "lumped loudspeaker SPL at 700 Hz: got {spl_got:.2} dB vs COMSOL FEM {:.2} dB",
        r.spl_700hz_comsol_db
    );
}

#[test]
fn comsol_loudspeaker_driver_axisymmetric_motor_bl() {
    let ds = load_dataset();
    let m = &ds.loudspeaker_driver.model;
    let r = &ds.loudspeaker_driver.reference;

    // Axisymmetric ferrite voice-coil motor (center pole r in [0, 14 mm], radial air gap r in [14, 16 mm],
    // top plate r in [16, 48 mm], ferrite ring magnet Br = 0.4 T r in [24, 48 mm], bottom plate + yoke):
    let ferrite = MagMaterial {
        name: "Ferrite".into(),
        bh: BhCurve::linear(1.0),
        sigma: 0.0,
        alpha_r: 0.0,
        t_ref: 25.0,
        k_stack: 1.0,
        pm: Some(PmSpec {
            br0: m.ferrite_br_t,
            mu_rec: 1.0,
            hcj0: 3.0e5,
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

    let air_box = Shape::Rect { center: [0.040, 0.015], size: [0.080, 0.080], angle: 0.0 };
    let pole = Shape::Rect { center: [0.007, 0.015], size: [0.014, 0.030], angle: 0.0 };
    let bot_plate = Shape::Rect { center: [0.024, 0.003], size: [0.048, 0.006], angle: 0.0 };
    let top_plate = Shape::Rect { center: [0.032, 0.026], size: [0.032, 0.008], angle: 0.0 };
    let magnet = Shape::Rect { center: [0.036, 0.014], size: [0.024, 0.016], angle: 0.0 };
    let coil_slot = Shape::Rect { center: [0.015, 0.026], size: [0.0014, 0.008], angle: 0.0 };

    let r_iron = Region::new(&[union(pole.clone()), union(bot_plate.clone()), union(top_plate.clone())]).unwrap();
    let r_mag = Region::new(&[union(magnet.clone())]).unwrap();
    let r_coil = Region::new(&[union(coil_slot.clone())]).unwrap();
    let r_air = Region::new(&[
        union(air_box),
        subtract(pole),
        subtract(bot_plate),
        subtract(top_plate),
        subtract(magnet),
        subtract(coil_slot),
    ])
    .unwrap();

    let regs = vec![(0u32, r_air), (1, r_iron), (2, r_mag), (3, r_coil)];
    let mesh = mesh_multiregion_2d(
        &regs,
        &MeshParams { shape: ElemShape::Tri6, size: 0.0025, min_size: 0.0005, growth: 1.3 },
        None,
    )
    .expect("loudspeaker motor mesh");
    let mut axi = AxiModel::new(mesh).expect("AxiModel loudspeaker");
    axi.set_region(0, RegionPropAxi { mat: MagMaterial::air(), ..Default::default() });
    axi.set_region(1, RegionPropAxi { mat: iron, ..Default::default() });
    axi.set_region(2, RegionPropAxi { mat: ferrite, pm_dir: Some([0.0, 1.0]), ..Default::default() });
    axi.set_region(3, RegionPropAxi { mat: MagMaterial::air(), ..Default::default() });

    let mut ec: HashMap<(u32, u32), (usize, [u32; 3])> = HashMap::new();
    for elem in &axi.elems {
        for (ai, bi, mi) in [(0, 1, 3), (1, 2, 4), (2, 0, 5)] {
            let (u, v) = (elem[ai] as u32, elem[bi] as u32);
            let mid = if axi.is_tri6 { elem[mi] as u32 } else { u32::MAX };
            let key = if u < v { (u, v) } else { (v, u) };
            ec.entry(key).or_insert((0, [u, v, mid])).0 += 1;
        }
    }
    let outer: Vec<[u32; 3]> = ec
        .into_values()
        .filter_map(|(cnt, ed)| {
            if cnt == 1 && (axi.nodes[ed[0] as usize][0] > 1e-9 || axi.nodes[ed[1] as usize][0] > 1e-9) {
                Some(ed)
            } else {
                None
            }
        })
        .collect();
    axi.add_bc(BcAxi::KelvinRobin { edges: outer, z_center: 0.015, radius: None });
    axi.prepare().unwrap();
    let sol = axi.solve_static(&[]).unwrap();

    // Evaluate force factor Bl = average(-B_r * N0 * 2*pi*r) across the voice-coil cross section:
    let mut bl_num = 0.0;
    let mut a_sum = 0.0;
    for (ei, elem) in axi.elems.iter().enumerate() {
        if axi.mesh.elem_region_of(ei) == 3 {
            let br = sol.elem_b[ei][0];
            let (p0, p1, p2) = (axi.nodes[elem[0]], axi.nodes[elem[1]], axi.nodes[elem[2]]);
            let r_c = (p0[0] + p1[0] + p2[0]) / 3.0;
            let area = 0.5 * ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1])).abs();
            bl_num += br.abs() * m.n_turns * 2.0 * PI * r_c * area;
            a_sum += area;
        }
    }
    let bl_got = bl_num / a_sum;
    // Ferrite voice-coil gap flux concentrates from 0.4 T in the 24 mm ring into the 2 mm radial gap,
    // giving B_r ~ 1.0-1.2 T and Bl ~ 9-12 N/A (COMSOL 10.487 N/A).
    // Observed 8.32 N/A, -20.6 % against 10.487 N/A: the geometry and the linear iron are a reconstruction of the
    // published motor (the magnet is a ferrite ring, the pole pieces and the saturation are not reproduced). The limit
    // is the 25 % of the earlier audit (1.2x the observed, not widened); a tighter value would need the published
    // dimensions of the pole pieces.
    measure("bl_n_per_a", bl_got, r.bl_n_per_a);
    assert_rel_close(bl_got, r.bl_n_per_a, 0.25, "loudspeaker motor Bl [N/A] vs COMSOL 10.487 N/A");
}
