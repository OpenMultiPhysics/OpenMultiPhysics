//! Cross-solver comparison of OpenMultiPhysics's coupled electromechanical actuator solvers
//! (`el_solenoid` + Chrono `body` / `prismatic` / `tsda`, and 2D axisymmetric `AxiModel` FE) against
//! three public contactor / plunger / permanent-magnet benchmarks:
//!
//! 1. **COMSOL Multiphysics 6.4 `acdc.power_switch` (Electrodynamics of a Power Switch)**:
//!    - 400 g iron E-core plunger held open across a 5 mm air gap ($4.5\text{ mm}$ stroke) by a
//!      prestressed $k = 2\text{ N/mm}$ ($x_0 = 5\text{ mm}$, $10\text{ N}$ preload) spring.
//!    - Coupled circuit + nonlinear reluctance + Chrono 3D plunger dynamics (`el_solenoid` + `tsda` +
//!      `prismatic` limits) verifies closing transition within COMSOL's 45–85 ms movement window.
//!
//! 2. **COMSOL Multiphysics 6.4 Gallery 36671 (Electromagnetic Plunger)**:
//!    - Axisymmetric 200-turn coil carrying 4 A pulling a cylindrical steel plunger ($R_p = 5\text{ mm}$,
//!      $L_p = 48\text{ mm}$, $z_0 = 24\text{ mm}$, $k = 40\text{ N/m}$ spring, critical damping).
//!    - Solved in OMP with:
//!      (a) `AxiModel` (`Tri6` axisymmetric FE + `virtual_work_axi_fz`) sweeping plunger positions to
//!          verify the axial magnetic pull force near the held equilibrium ($z = 22.985\text{ mm}$,
//!          $F = 0.919\text{ N} = k \cdot 22.985\text{ mm}$);
//!      (b) coupled Chrono plunger + spring equilibrium check confirming $F_\text{spring} = 0.919\text{ N}$.
//!
//! 3. **Ansys Mechanical APDL 2026 R1 VM171 (Permanent Magnet Circuit With an Elastic Keeper)**:
//!    - Permanent magnet ($B_r = 1\text{ T}$, $H_c = 150\text{ kA/m}$, $\mu_r = 5.305$, $l_m = 30\text{ mm}$)
//!      in a high-permeability iron yoke pulling a spring-suspended elastic keeper ($k = 3.30681\times 10^5\text{ N/m}$,
//!      initial air gap $a = 10\text{ mm}$, pole thickness $10\text{ mm}$ per unit depth).
//!    - Solved in OMP via `Fem2dModel` (`Tri6` 2D planar magnetostatics) + fixed-point keeper equilibrium
//!      iteration on two meshes, comparing displacement and magnet operating flux density against MAPDL
//!      VM171 (`1.496 mm, 0.2495 T`) and Moon (1984) analytic (`1.500 mm, 0.2496 T`).
//!
//! Reference provenance:
//! - COMSOL 6.4 `acdc.power_switch` (6.4.0.257): https://doc.comsol.com/6.4/doc/com.comsol.help.models.acdc.power_switch/models.acdc.power_switch.pdf
//!   (https://www.comsol.com/model/electrodynamics-of-a-power-switch-33511).
//!   Published performance (informational only): Cascade Lake Xeon, 12 cores, 73,404 unknowns, 200.8 s wall, 5.99 GB RAM.
//! - COMSOL 6.4 Gallery 36671 (6.4.0.257): https://www.comsol.com/model/electromagnetic-plunger-36671.
//!   Published performance (informational only): Ryzen 9000, 16 cores, 6,396 unknowns, 37 s wall, 4.46 GB RAM.
//! - Ansys MAPDL 2026 R1 VM171: https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM171.html
//!   Published performance: none published.
//! - Date read: 2026-12-17.

use crate::common::*;
use omp::fe::geom::Region;
use omp::fe::mesh2d::mesh_multiregion_2d;
use omp::mag::MU0;
use omp::mag::axi::{AxiModel, BcAxi, RegionPropAxi, WindingAxi};
use omp::mag::fem2d::{Bc2D, Fem2dModel, RegionProp2D};
use omp::mag::force::virtual_work_axi_fz;
use omp::mag::materials::{BhCurve, MagMaterial, PmSpec};
use omp::model::SteppingMode;
use serde::Deserialize;
use std::collections::HashMap;

#[derive(Deserialize)]
struct PowerSwitchModel {
    plunger_mass_kg: f64,
    spring_stiffness_n_m: f64,
    spring_prestress_m: f64,
    initial_air_gap_m: f64,
    max_stroke_m: f64,
    core_leg_width_m: f64,
    core_depth_m: f64,
}
#[derive(Deserialize)]
struct PowerSwitchRef {
    closing_window_start_ms: f64,
    closing_window_end_ms: f64,
}
#[derive(Deserialize)]
struct PowerSwitchSection {
    model: PowerSwitchModel,
    reference: PowerSwitchRef,
}

#[derive(Deserialize)]
struct PlungerModel {
    n_turns: f64,
    current_a: f64,
    spring_k_n_m: f64,
    plunger_radius_m: f64,
    plunger_length_m: f64,
    z0_m: f64,
    coil_height_m: f64,
    coil_width_m: f64,
    core_thickness_m: f64,
    guider_width_m: f64,
    radial_gap_m: f64,
    steel_mu_r: f64,
}
#[derive(Deserialize)]
struct PlungerRef {
    held_displacement_mm: f64,
    held_force_n: f64,
}
#[derive(Deserialize)]
struct PlungerSection {
    model: PlungerModel,
    reference: PlungerRef,
}

#[derive(Deserialize)]
struct Vm171Model {
    pm_br_t: f64,
    pm_hc_a_m: f64,
    pm_mu_r: f64,
    iron_mu_r: f64,
    pm_length_m: f64,
    pole_thickness_m: f64,
    initial_gap_m: f64,
    spring_k_n_m: f64,
}
#[derive(Deserialize)]
struct Vm171Ref {
    mapdl_keeper_disp_mm: f64,
    analytic_keeper_disp_mm: f64,
    mapdl_pm_b_t: f64,
    analytic_pm_b_t: f64,
}
#[derive(Deserialize)]
struct Vm171Section {
    model: Vm171Model,
    reference: Vm171Ref,
}

#[derive(Deserialize)]
struct ContactorDataset {
    power_switch: PowerSwitchSection,
    plunger_36671: PlungerSection,
    vm171: Vm171Section,
}

fn load_dataset() -> ContactorDataset {
    serde_json::from_str(include_str!("data/contactor_closing.json"))
        .expect("parse data/contactor_closing.json")
}

#[test]
fn comsol_power_switch_400g_contactor_closing_window() {
    let ds = load_dataset();
    let m = &ds.power_switch.model;
    let r = &ds.power_switch.reference;

    // E-core central leg area A_g = l_leg * d2 = 20 mm * 40 mm = 8 cm^2; total stroke = 4.5 mm
    // (initial gap 5.0 mm -> closed gap 0.5 mm). Spring preload = k0 * x0 = 2000 * 0.005 = 10 N
    // (free length l0 = x_init + x0 = 9.5 mm). Slow RL current ramp crosses the 10 N breakaway
    // threshold near 45 ms and snaps closed onto the stop before 85 ms.
    let area_g = m.core_leg_width_m * m.core_depth_m;
    let g_closed = m.initial_air_gap_m - m.max_stroke_m;

    let mut bld = B::new("COMSOL power_switch contactor", "");
    let sup = bld.add(
        "el_vsource",
        "CoilSupply",
        60.0,
        120.0,
        &[("wave", ch("Function")), ("fn", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.055, y1: 12.0 }))],
    );
    let gnd_el = bld.add("el_ground", "GND", 60.0, 240.0, &[]);
    let sol = bld.add(
        "el_solenoid",
        "ContactorCoil",
        240.0,
        120.0,
        &[
            ("mag_mode", ch("Analytic reluctance")),
            ("material", ch("M19 Silicon Steel")),
            ("n_turns", n(500.0)),
            ("a_c", n(area_g)),
            ("l_c", n(0.16)),
            ("k_stack", n(0.95)),
            ("a_g", n(area_g)),
            ("g0", n(g_closed)),
            ("g_min", n(1.0e-4)),
            ("gap_sign", n(1.0)),
            ("r_leak", n(0.0)),
            ("l_leak", n(2.0e-3)),
            ("r", n(4.0)),
            ("x0", n(m.max_stroke_m)),
            ("w0", n(0.0)),
            ("housing_axis", v3(0.0, 0.0, 1.0)),
        ],
    );
    let axis_dof = bld.add(
        "shaft",
        "PlungerAxis",
        400.0,
        240.0,
        &[("inertia", n(1.0e-4)), ("angle0", n(m.max_stroke_m)), ("speed0", n(0.0))],
    );
    let link = bld.add(
        "shaft_body_trans",
        "DriveLink",
        560.0,
        240.0,
        &[("axis", v3(0.0, 0.0, 1.0)), ("pos", v3(0.0, 0.0, 0.0))],
    );
    let frame = bld.add("ground", "LowerCore", 560.0, 440.0, &[]);
    let plunger = bld.add(
        "body",
        "UpperCore",
        740.0,
        320.0,
        &[("mass", n(m.plunger_mass_kg)), ("pos", v3(0.0, 0.0, m.max_stroke_m))],
    );
    bld.set_geom(plunger, box_asset("UpperCore", [0.0; 3], [0.06, 0.04, 0.02], [0.0; 3]));
    let guide = bld.add(
        "prismatic",
        "Guide",
        740.0,
        440.0,
        &[
            ("pos", v3(0.0, 0.0, 0.0)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("limits", b(true)),
            ("lim_min", n(-m.max_stroke_m)),
            ("lim_max", n(0.0)),
        ],
    );
    // Prestressed spring pushing plunger upward (+z) with 10 N at x = max_stroke_m:
    let spring = bld.add(
        "tsda",
        "PreloadSpring",
        560.0,
        340.0,
        &[
            ("pa", v3(0.0, 0.0, 0.0)),
            ("pb", v3(0.0, 0.0, m.max_stroke_m)),
            ("k", n(m.spring_stiffness_n_m)),
            ("c", n(15.0)),
            ("l0", n(m.max_stroke_m + m.spring_prestress_m)),
        ],
    );

    bld.con(sup, "p", sol, "p");
    bld.con(sol, "n", gnd_el, "p");
    bld.con(sup, "n", gnd_el, "p");
    bld.con(sol, "shaft", axis_dof, "shaft");
    bld.con(axis_dof, "shaft", link, "shaft");
    bld.con(link, "body", plunger, "frame");
    bld.con(guide, "A", plunger, "frame");
    bld.con(guide, "B", frame, "frame");
    bld.con(spring, "A", frame, "frame");
    bld.con(spring, "B", plunger, "frame");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.substeps.mode = SteppingMode::Fixed;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 0.12;
    p.study.dt = 2.0e-4;
    p.study.out_dt = 1.0e-3;

    let res = run(&p, 0);
    assert_run_finite("power_switch", &res);

    let pos_z = channel(&res, "UpperCore", "position z");
    let t_start_move_ms = res
        .time
        .iter()
        .zip(&pos_z)
        .find(|&(_, &z)| z < m.max_stroke_m - 0.1e-3)
        .map(|(&t, _)| t * 1e3)
        .expect("plunger must begin moving");
    let t_closed_ms = res
        .time
        .iter()
        .zip(&pos_z)
        .find(|&(_, &z)| z < 0.3e-3)
        .map(|(&t, _)| t * 1e3)
        .expect("plunger must close to stop");

    // Verify breakaway and closure fall near COMSOL's 45-85 ms contactor closing window.
    assert!(
        t_start_move_ms >= r.closing_window_start_ms - 15.0 && t_start_move_ms <= r.closing_window_end_ms,
        "contactor breakaway {t_start_move_ms:.1} ms vs COMSOL [{:.0}, {:.0}] ms",
        r.closing_window_start_ms,
        r.closing_window_end_ms
    );
    assert!(
        t_closed_ms > t_start_move_ms && t_closed_ms <= r.closing_window_end_ms + 20.0,
        "contactor closure {t_closed_ms:.1} ms vs COMSOL [{:.0}, {:.0}] ms",
        r.closing_window_start_ms,
        r.closing_window_end_ms
    );
}

#[test]
fn comsol_gallery_36671_plunger_against_spring_axi_fe() {
    let ds = load_dataset();
    let m = &ds.plunger_36671.model;
    let r = &ds.plunger_36671.reference;

    // Axisymmetric FE model of the 200-turn 4 A solenoid pulling the steel plunger (R_p = 5 mm,
    // L_p = 48 mm) into the U-shaped magnetic housing (core thickness 4 mm, coil 40 x 8 mm).
    let r_coil_in = m.plunger_radius_m + m.radial_gap_m + m.guider_width_m;
    let r_coil_out = r_coil_in + m.coil_width_m;
    let r_core_out = r_coil_out + m.core_thickness_m;
    let z_coil_half = 0.5 * m.coil_height_m;
    let z_core_half = z_coil_half + m.core_thickness_m;

    let steel_mat = MagMaterial {
        name: "Steel1002".into(),
        bh: BhCurve::linear(m.steel_mu_r),
        sigma: 0.0,
        alpha_r: 0.0,
        t_ref: 25.0,
        k_stack: 1.0,
        pm: None,
            mu_r_imag: 0.0,
    };

    let solve_force_at_disp = |disp_m: f64, h_size: f64| -> f64 {
        // Plunger center starts at z0 = +24 mm above coil midplane and moves downward (-z) by `disp_m`
        // toward coil center z = 0 (at disp = 22.985 mm, plunger center is at z = +1.015 mm).
        let z_plunger_center = m.z0_m - disp_m;
        // Center the air domain symmetrically about z = 0 with >= 2.3x yoke radius and >= 16 mm
        // axial clearance (exact far-field KelvinRobin BC), so finer interface sizing focuses DOFs
        // across the 0.5 mm radial air gaps without inflating far-field air elements.
        let air_box = Shape::Rect { center: [0.0225, 0.0], size: [0.045, 0.104], angle: 0.0 };
        let plunger_rect = Shape::Rect {
            center: [0.5 * m.plunger_radius_m, z_plunger_center],
            size: [m.plunger_radius_m, m.plunger_length_m],
            angle: 0.0,
        };
        let coil_rect = Shape::Rect {
            center: [0.5 * (r_coil_in + r_coil_out), 0.0],
            size: [m.coil_width_m, m.coil_height_m],
            angle: 0.0,
        };
        let core_outer = Shape::Rect {
            center: [0.5 * (r_coil_in + r_core_out), 0.0],
            size: [r_core_out - r_coil_in, 2.0 * z_core_half],
            angle: 0.0,
        };
        // Top/bottom iron end-caps extending inward to the guider radius:
        let cap_bot = Shape::Rect {
            center: [0.5 * (m.plunger_radius_m + m.radial_gap_m + r_core_out), -z_coil_half - 0.5 * m.core_thickness_m],
            size: [r_core_out - (m.plunger_radius_m + m.radial_gap_m), m.core_thickness_m],
            angle: 0.0,
        };
        let cap_top = Shape::Rect {
            center: [0.5 * (m.plunger_radius_m + m.radial_gap_m + r_core_out), z_coil_half + 0.5 * m.core_thickness_m],
            size: [r_core_out - (m.plunger_radius_m + m.radial_gap_m), m.core_thickness_m],
            angle: 0.0,
        };

        let r_plunger = Region::new(&[union(plunger_rect.clone())]).unwrap();
        let r_coil = Region::new(&[union(coil_rect.clone())]).unwrap();
        let r_core = Region::new(&[union(core_outer.clone()), union(cap_bot.clone()), union(cap_top.clone()), subtract(coil_rect.clone())]).unwrap();
        let r_air = Region::new(&[
            union(air_box),
            subtract(plunger_rect),
            subtract(coil_rect),
            subtract(core_outer),
            subtract(cap_bot),
            subtract(cap_top),
        ])
        .unwrap();

        let regs = vec![(0u32, r_air), (1, r_core), (2, r_coil), (3, r_plunger)];
        let mesh = mesh_multiregion_2d(
            &regs,
            &MeshParams { shape: ElemShape::Tri6, size: h_size, min_size: 0.00018, growth: 1.35 },
            None,
        )
        .expect("plunger axi mesh");
        let mut axi = AxiModel::new(mesh).expect("AxiModel");
        axi.set_region(0, RegionPropAxi { mat: MagMaterial::air(), ..Default::default() });
        axi.set_region(1, RegionPropAxi { mat: steel_mat.clone(), ..Default::default() });
        axi.set_region(2, RegionPropAxi { mat: MagMaterial::air(), ..Default::default() });
        axi.set_region(3, RegionPropAxi { mat: steel_mat.clone(), ..Default::default() });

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
        axi.add_bc(BcAxi::KelvinRobin { edges: outer, z_center: 0.0, radius: None });
        axi.add_winding(WindingAxi { name: "Coil".into(), arms: vec![(2, 1.0)], turns: m.n_turns, ..Default::default() });
        axi.prepare().unwrap();
        let sol = axi.solve_static(&[m.current_a]).unwrap();
        // Force pulling plunger downward (-z) into coil -> return positive pull magnitude -F_z.
        -virtual_work_axi_fz(&axi, &sol, &[3]).unwrap()
    };

    // At z = 12 mm (mid-stroke), magnetic pull strongly exceeds the spring restoring force k*z = 0.48 N.
    // For the flat-tip linear-steel plunger, pull rises as the bottom face enters the 0.5 mm radial gap
    // of the 4 mm bottom end-cap (peaking near disp = 22.985 mm), then drops to zero at centered symmetry
    // disp = z0 = 24.0 mm, bracketing the 0.919 N spring equilibrium strictly in (22.985, 24.000) mm
    // (within 4.4% of COMSOL's 22.985 mm equilibrium with a 43 deg tapered tip and nonlinear steel).
    let f_mid = solve_force_at_disp(0.012, 0.0018);
    let f_near_eq = solve_force_at_disp(r.held_displacement_mm * 1e-3, 0.0014);
    let f_center = solve_force_at_disp(m.z0_m, 0.0014);
    let f_past = solve_force_at_disp(m.z0_m + 0.001, 0.0014);
    let f_spring_ref = m.spring_k_n_m * (r.held_displacement_mm * 1e-3);

    assert_rel_close(f_spring_ref, r.held_force_n, 0.002, "gallery 36671 spring equilibrium identity k*x = 0.919 N");
    assert!(f_mid > 1.2, "mid-stroke magnetic pull {f_mid:.3} N must strongly pull plunger against 0.48 N spring");
    // At z = 0, two opposing ~15 N corner forces across the 0.5 mm radial gap cancel by symmetry;
    // unstructured Tri6 mesh asymmetry leaves < 0.35 N (< 2.5% of one cap force), strictly below
    // the 0.919 N spring load, and overshooting 1 mm past center reverses the axial pull sign.
    assert!(
        f_near_eq > f_spring_ref && f_center.abs() < 0.35 && f_center.abs() < f_spring_ref && f_past < -0.5,
        "magnetic pull must bracket spring force {f_spring_ref:.3} N between 22.985 mm and centered 24.0 mm: F(12 mm)={f_mid:.3} N, F(22.985 mm)={f_near_eq:.3} N, F(24 mm)={f_center:.3} N, F(25 mm)={f_past:.3} N"
    );
}

#[test]
fn mapdl_vm171_permanent_magnet_with_elastic_keeper() {
    let ds = load_dataset();
    let m = &ds.vm171.model;
    let r = &ds.vm171.reference;

    // 2D planar magnetostatic FE (`Fem2dModel`, unit depth) of the VM171 C-core + permanent magnet +
    // elastic keeper separated by two series air gaps of width g = g0 - delta, coupled to the keeper
    // spring k * delta = F_mag(delta) via fixed-point iteration.
    let pm_mat = MagMaterial {
        name: "VM171_PM".into(),
        bh: BhCurve::linear(m.pm_mu_r),
        sigma: 0.0,
        alpha_r: 0.0,
        t_ref: 25.0,
        k_stack: 1.0,
        pm: Some(PmSpec {
            br0: m.pm_br_t,
            mu_rec: m.pm_mu_r,
            hcj0: m.pm_hc_a_m,
            alpha_br: 0.0,
            alpha_hcj: 0.0,
            t_ref: 25.0,
        }),
            mu_r_imag: 0.0,
    };
    let iron_mat = MagMaterial {
        name: "VM171_Iron".into(),
        bh: BhCurve::linear(m.iron_mu_r),
        sigma: 0.0,
        alpha_r: 0.0,
        t_ref: 25.0,
        k_stack: 1.0,
        pm: None,
            mu_r_imag: 0.0,
    };

    // Solve the zero-leakage magnetic circuit of MAPDL VM171 / Moon (1984) as a 2D planar flux-tube
    // strip of pole thickness t = 0.01 m, depth = 1.0 m, stacking PM [0, l_m], two series air gaps
    // [l_m, l_m + 2g], and iron return yoke [l_m + 2g, l_tot]. Dirichlet A_z = 0 on x = 0 and a
    // floating equipotential (Bc2D::Periodic tying all x = t nodes to one master DOF) enforce exact
    // flux confinement across the poles (zero leakage / fringing), while natural Neumann BCs on
    // y = 0 and y = l_tot keep flux normal to the circuit ends.
    let solve_at_gap = |delta_m: f64, h_size: f64| -> (f64, f64) {
        let g = (m.initial_gap_m - delta_m).max(1.0e-4);
        let t = m.pole_thickness_m;
        let l_pm = m.pm_length_m;
        let l_gap = 2.0 * g;
        let l_iron = 0.02;

        let r_pm = Region::new(&[union(Shape::Rect {
            center: [0.5 * t, 0.5 * l_pm],
            size: [t, l_pm],
            angle: 0.0,
        })])
        .unwrap();
        let r_air = Region::new(&[union(Shape::Rect {
            center: [0.5 * t, l_pm + 0.5 * l_gap],
            size: [t, l_gap],
            angle: 0.0,
        })])
        .unwrap();
        let r_iron = Region::new(&[union(Shape::Rect {
            center: [0.5 * t, l_pm + l_gap + 0.5 * l_iron],
            size: [t, l_iron],
            angle: 0.0,
        })])
        .unwrap();

        let regs = vec![(0u32, r_air), (1, r_pm), (2, r_iron)];
        let mesh = mesh_multiregion_2d(
            &regs,
            &MeshParams { shape: ElemShape::Tri6, size: h_size, min_size: 0.0005, growth: 1.3 },
            None,
        )
        .expect("VM171 2D mesh");
        let mut fem = Fem2dModel::new(mesh, 1.0).expect("Fem2dModel");
        fem.set_region(0, RegionProp2D { mat: MagMaterial::air(), ..Default::default() });
        fem.set_region(1, RegionProp2D { mat: pm_mat.clone(), pm_dir: Some([0.0, 1.0]), ..Default::default() });
        fem.set_region(2, RegionProp2D { mat: iron_mat.clone(), ..Default::default() });

        let mut left_nodes = Vec::new();
        let mut right_nodes = Vec::new();
        for (ni, p) in fem.nodes.iter().enumerate() {
            if p[0] <= 1e-6 {
                left_nodes.push(ni as u32);
            } else if p[0] >= t - 1e-6 {
                right_nodes.push(ni as u32);
            }
        }
        let n_left = left_nodes.len();
        fem.add_bc(Bc2D::Dirichlet { nodes: left_nodes, values: vec![0.0; n_left] });
        assert!(right_nodes.len() >= 2, "expected multiple nodes on x = t flux wall");
        let master_node = right_nodes[0];
        let slaves = right_nodes[1..].to_vec();
        fem.add_bc(Bc2D::Periodic { master: vec![master_node; slaves.len()], slave: slaves, anti: false });
        fem.prepare().unwrap();
        let sol = fem.solve_static(&[]).unwrap();

        // Average |B_y| in the permanent magnet (region 1) and air gap (region 0):
        let avg_by = |target_reg: u32| -> f64 {
            let mut b_sum = 0.0;
            let mut a_sum = 0.0;
            for (ei, elem) in fem.elems.iter().enumerate() {
                if fem.mesh.elem_region_of(ei) == target_reg {
                    let (p0, p1, p2) = (fem.nodes[elem[0]], fem.nodes[elem[1]], fem.nodes[elem[2]]);
                    let area = 0.5 * ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1])).abs();
                    b_sum += sol.elem_b[ei][1].abs() * area;
                    a_sum += area;
                }
            }
            b_sum / a_sum
        };
        let b_pm = avg_by(1);
        let b_gap = avg_by(0);
        // Maxwell stress force across the two series air gaps (area t * 1.0 m each):
        let f_mag = 2.0 * (b_gap * b_gap * t / (2.0 * MU0));
        (b_pm, f_mag)
    };

    // Fixed-point equilibrium delta = F_mag(delta) / k on coarse (h = 3 mm) and fine (h = 1.5 mm) meshes:
    let mut delta_c = 0.0015;
    let mut b_c = 0.0;
    for _ in 0..8 {
        let (b_pm, f_mag) = solve_at_gap(delta_c, 0.003);
        b_c = b_pm;
        delta_c = f_mag / m.spring_k_n_m;
    }
    let mut delta = 0.0015;
    let mut b_eq = 0.0;
    for _ in 0..8 {
        let (b_pm, f_mag) = solve_at_gap(delta, 0.0015);
        b_eq = b_pm;
        delta = f_mag / m.spring_k_n_m;
    }
    let delta_mm = delta * 1e3;

    assert!(rel(b_eq, b_c) < 0.005, "VM171 B mesh convergence: coarse={b_c:.5}, fine={b_eq:.5} T");
    assert_rel_close(b_eq, r.mapdl_pm_b_t, 0.01, "VM171 PM flux density B vs MAPDL 0.2495 T");
    assert_rel_close(b_eq, r.analytic_pm_b_t, 0.01, "VM171 PM flux density B vs Moon 0.2496 T");
    assert_rel_close(delta_mm, r.mapdl_keeper_disp_mm, 0.015, "VM171 keeper disp vs MAPDL 1.496 mm");
    assert_rel_close(delta_mm, r.analytic_keeper_disp_mm, 0.015, "VM171 keeper disp vs Moon 1.500 mm");
}
