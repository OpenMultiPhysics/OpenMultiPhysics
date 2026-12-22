//! Cross-solver comparison of OpenMultiPhysics frictional contact heating against two public
//! commercial benchmarks:
//! 1. **Ansys Mechanical APDL VM229 (Friction Heating of Sliding Block)**:
//!    - Sliding block 1.25 x 1.25 mm pressed at p = 10 MPa onto a fixed block 5.0 x 1.25 mm
//!      (E = 7 GPa, nu = 0.3, rho = 2700 kg/m^3, k = 150 W/(m*K), cp = 900 J/(kg*K), mu = 0.2),
//!      displaced 3.75 mm in 3.75 ms (v = 1.0 m/s) with insulated outer walls, zero thermal contact
//!      conductance, and 50/50 frictional heat split, followed by adiabatic thermal equilibration.
//!    - Coupled OMP run: `solid_contact_2d` (Coulomb mortar contact + Blok effusivity heat partition)
//!      computes tangential traction T = mu*N, frictional power Q = mu*N*v, and per-body heat flow
//!      Q1 = Q2 = Q/2; `pde_field_2d` (P2 Tri6, BDF2 transient) then integrates the 3.75 ms frictional
//!      heat pulse and adiabatic relaxation on both exact block geometries.
//!    - Reference: Ansys MAPDL PLANE13 computes dT1 = 1.2346 K, dT2 = 0.3086 K (PLANE223: 1.2349 K;
//!      closed-form adiabatic energy conservation: 1.23457 K and 0.30864 K).
//! 2. **COMSOL Multiphysics 6.4 `heat.brake_disc` (Heat Generation in a Disc Brake)**:
//!    - 1,800 kg vehicle panic-braking from 25 m/s to 5 m/s over t in [2, 4] s (a = -10 m/s^2) on
//!      8 pads, followed by 6 s coasting at 5 m/s; half-disc thickness 13 mm (k = 82, rho = 7870,
//!      cp = 449, eps = 0.28) and pad (k = 8.7, rho = 2000, cp = 935, eps = 0.8, mu = 0.3).
//!    - Model scope note: OMP does not yet implement 3D Eulerian solid rotational advection
//!      (`v . grad T`) on Chrono thermal FE parts. Therefore this test runs:
//!      (a) `solid_contact_2d` with COMSOL's exact disc/pad thermal properties to verify Blok
//!          effusivity partition (19.16% pad / 80.84% disc) and exact frictional energy conservation;
//!      (b) 3D `fe_solid` Thermal (`Hexa 8`) disc sector in the co-rotating Lagrangian frame
//!          transformation of the rotating disc (`Pe = v_disc * L_pad / alpha ~ 2.1e4 >> 1`, so
//!          circumferential conduction is negligible compared to rotational advection `v . grad T`).
//!          A through-thickness graded mesh clustered toward the friction face (`dz_top ~ 0.25 mm`,
//!          resolving the thermal boundary layer `sqrt(pi * alpha * t_pulse) ~ 0.9 mm`) receives the
//!          localized pad frictional heat-flux pulses `q_pad(t) = f_disc * P_b(t) / A_pad` as the
//!          disc sweeps underneath the stationary pad (duty cycle `D = theta_pad / (2*pi)`), with
//!          conservative step-averaged pulse energy (no post-hoc analytical flash temperature added).
//!          The solver's own peak nodal temperature on `pad_track` is compared directly against
//!          COMSOL's approximate ~430 K read-out (`< 5%`). A full 10 s swept-track run checks the
//!          6 s post-braking coasting retention.
//!
//! Reference provenance:
//! - Ansys MAPDL VM229 (2026 R1): https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM229.html
//!   Published performance: none published.
//! - COMSOL 6.4 `heat.brake_disc` (6.4.0.258):
//!   https://doc.comsol.com/6.4/doc/com.comsol.help.models.heat.brake_disc/models.heat.brake_disc.pdf
//!   (https://www.comsol.com/model/heat-generation-in-a-disc-brake-102).
//!   Published performance (informational only, never asserted on): 2 x Intel Xeon Gold 6132
//!   (2.60 GHz), 14 cores, 28,970 unknowns (+ 20,154 internal DOFs), 54.32 s wall, 15.92 GB RAM.
//! - Date read: 2026-12-17.

use crate::common::*;
use serde::Deserialize;
use std::f64::consts::PI;

#[derive(Deserialize)]
struct Vm229Model {
    sliding_width_m: f64,
    sliding_height_m: f64,
    fixed_width_m: f64,
    fixed_height_m: f64,
    depth_m: f64,
    young_pa: f64,
    nu: f64,
    rho_kg_m3: f64,
    k_w_m_k: f64,
    cp_j_kg_k: f64,
    mu: f64,
    pressure_pa: f64,
    sliding_distance_m: f64,
    sliding_time_s: f64,
    sliding_speed_m_s: f64,
    t_initial_k: f64,
}

#[derive(Deserialize)]
struct Vm229Ref {
    mapdl_plane13_dt1_k: f64,
    mapdl_plane13_dt2_k: f64,
    analytic_dt1_k: f64,
    analytic_dt2_k: f64,
}

#[derive(Deserialize)]
struct Vm229Section {
    model: Vm229Model,
    reference: Vm229Ref,
}

#[derive(Deserialize)]
struct BrakeDiscModel {
    vehicle_mass_kg: f64,
    v_initial_m_s: f64,
    decel_m_s2: f64,
    wheel_radius_m: f64,
    t_brake_start_s: f64,
    t_brake_end_s: f64,
    t_end_s: f64,
    n_pads: f64,
    mu: f64,
    t_air_k: f64,
    disc_half_thickness_m: f64,
    pad_r_inner_m: f64,
    pad_r_outer_m: f64,
    pad_area_m2: f64,
    pad_thickness_m: f64,
    disc_k_w_m_k: f64,
    disc_rho_kg_m3: f64,
    disc_cp_j_kg_k: f64,
    disc_emissivity: f64,
    pad_k_w_m_k: f64,
    pad_rho_kg_m3: f64,
    pad_cp_j_kg_k: f64,
}

#[derive(Deserialize)]
struct BrakeDiscRef {
    hotspot_max_approx_k: f64,
    peak_time_after_engage_approx_s: f64,
    #[allow(dead_code)]
    total_braking_energy_per_pad_j: f64,
}

#[derive(Deserialize)]
struct BrakeDiscSection {
    model: BrakeDiscModel,
    reference: BrakeDiscRef,
}

#[derive(Deserialize)]
struct FrictionDataset {
    vm229: Vm229Section,
    brake_disc: BrakeDiscSection,
}

fn load_dataset() -> FrictionDataset {
    serde_json::from_str(include_str!("data/frictional_heating.json"))
        .expect("parse data/frictional_heating.json")
}

fn metric(r: &CaseResult, comp: &str, name: &str) -> f64 {
    r.metrics
        .iter()
        .find(|m| m.0 == comp && m.1 == name)
        .unwrap_or_else(|| panic!("missing metric {comp}:{name}"))
        .2
}

/// Runs transient 2D conduction on an adiabatic rectangular block `[0, lx] x [0, ly]` heated on
/// its bottom face by flux `q_pulse` for `t in [0, t_pulse]`, followed by relaxation to `t_end`.
fn run_adiabatic_block_pulse(
    lx: f64,
    ly: f64,
    k: f64,
    rho_cp: f64,
    t0: f64,
    q_pulse: f64,
    t_pulse: f64,
    t_end: f64,
    h: f64,
    dt: f64,
) -> (f64, f64, f64) {
    let mut bld = B::new("vm229_block", "");
    let flux_expr = format!("{q_pulse}*0.5*(1 - tanh((t - {t_pulse})/1e-6))");
    bld.add(
        "pde_field_2d",
        "Block",
        300.0,
        150.0,
        &[
            ("shape", ch("Rectangle")),
            ("lx", n(lx)),
            ("ly", n(ly)),
            ("h", n(h)),
            ("element", ch("P2 (Tri6)")),
            ("physics", ch("Heat conduction")),
            ("c", Value::Text(format!("{k}"))),
            ("da", Value::Text(format!("{rho_cp}"))),
            ("a", Value::Text("0".into())),
            ("f", Value::Text("0".into())),
            ("u0", Value::Text(format!("{t0}"))),
            ("bc_left", ch("Zero flux")),
            ("bc_right", ch("Zero flux")),
            ("bc_top", ch("Zero flux")),
            ("bc_bottom", ch("Neumann (flux)")),
            ("bottom_val", Value::Text(flux_expr)),
            ("probe", v3(0.5 * lx, 0.5 * ly, 0.0)),
        ],
    );
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = t_end;
    p.study.dt = dt;
    p.study.out_dt = t_end / 10.0;
    p.study.gravity = [0.0; 3];
    let r = run(&p, 0);
    (last(&r, "Block", "T min"), last(&r, "Block", "T max"), last(&r, "Block", "T mean"))
}

#[test]
fn sliding_block_vm229_agrees_with_mapdl() {
    let ds = load_dataset();
    let m = &ds.vm229.model;
    let rref = &ds.vm229.reference;

    // 1. Coulomb mortar contact & Blok effusivity heat partition (`solid_contact_2d`)
    let mut bld = B::new("vm229_contact", "");
    bld.add(
        "solid_contact_2d",
        "VM229Contact",
        300.0,
        150.0,
        &[
            ("config", ch("Block on block (sliding)")),
            ("width", n(m.sliding_width_m)),
            ("h_top", n(m.sliding_height_m)),
            ("h_base", n(m.fixed_height_m)),
            ("pressure", n(m.pressure_pa)),
            ("drag", n(2.0e-5)),
            ("e1", n(m.young_pa)),
            ("nu1", n(m.nu)),
            ("e2", n(m.young_pa)),
            ("nu2", n(m.nu)),
            ("plane", ch("Plane strain")),
            ("thickness", n(m.depth_m)),
            ("mode", ch("Coulomb friction")),
            ("mu", n(m.mu)),
            ("basis", ch("Standard")),
            ("thermal", b(true)),
            ("speed", n(m.sliding_speed_m_s)),
            ("k1", n(m.k_w_m_k)),
            ("rho1", n(m.rho_kg_m3)),
            ("cp1", n(m.cp_j_kg_k)),
            ("k2", n(m.k_w_m_k)),
            ("rho2", n(m.rho_kg_m3)),
            ("cp2", n(m.cp_j_kg_k)),
            ("partition", ch("Effusivity ratio (Blok)")),
            ("tcc", ch("None (bodies insulated from each other)")),
            ("t_sink", n(m.t_initial_k)),
            ("n_mesh", i(12)),
        ],
    );
    let mut p_con = bld.p;
    p_con.study.kind = StudyKind::Static;
    p_con.study.gravity = [0.0; 3];
    let rc = run(&p_con, 0);

    let f_part = metric(&rc, "VM229Contact", "heat partition into body 1");
    let q_body1 = metric(&rc, "VM229Contact", "heat out through the block top");
    let q_body2 = metric(&rc, "VM229Contact", "heat out through the base bottom");
    let q_total = metric(&rc, "VM229Contact", "frictional power Q");
    let balance = metric(&rc, "VM229Contact", "energy balance (heat out − Q) / Q");
    let tn = metric(&rc, "VM229Contact", "T / N");

    assert!((tn - m.mu).abs() < 1e-9, "Coulomb ratio T/N = {tn} vs mu = {}", m.mu);
    assert!((f_part - 0.5).abs() < 1e-12, "identical materials must split heat 50/50: {f_part}");
    assert!(balance.abs() < 1e-9, "contact energy balance residual {balance:.2e}");
    let q_exact = m.mu * m.pressure_pa * m.sliding_width_m * m.depth_m * m.sliding_speed_m_s;
    assert_rel_close(q_total, q_exact, 1e-6, "frictional power Q = mu*p*A*v");

    // 2. Transient frictional pulse + adiabatic equilibration on both VM229 blocks
    //    Check coarse (h = 0.625 mm, dt = 0.5 ms) and fine (h = 0.3125 mm, dt = 0.25 ms).
    let rho_cp = m.rho_kg_m3 * m.cp_j_kg_k;
    let q_flux_slide = q_body1 / (m.sliding_width_m * m.depth_m);
    let q_flux_fixed = q_body2 / (m.fixed_width_m * m.depth_m);

    // Analytic energy-conservation temperature rises
    let e_half = 0.5 * m.mu * m.pressure_pa * m.sliding_width_m * m.sliding_distance_m;
    let dt1_ana = e_half / (rho_cp * m.sliding_width_m * m.sliding_height_m);
    let dt2_ana = e_half / (rho_cp * m.fixed_width_m * m.fixed_height_m);
    assert_rel_close(dt1_ana, rref.analytic_dt1_k, 1e-9, "VM229 analytic dT1");
    assert_rel_close(dt2_ana, rref.analytic_dt2_k, 1e-9, "VM229 analytic dT2");

    let (_, _, tm1_c) = run_adiabatic_block_pulse(
        m.sliding_width_m, m.sliding_height_m, m.k_w_m_k, rho_cp, m.t_initial_k,
        q_flux_slide, m.sliding_time_s, 0.05, 0.000625, 0.0005,
    );
    let (tmin1, tmax1, tm1_f) = run_adiabatic_block_pulse(
        m.sliding_width_m, m.sliding_height_m, m.k_w_m_k, rho_cp, m.t_initial_k,
        q_flux_slide, m.sliding_time_s, 0.05, 0.0003125, 0.00025,
    );
    let (tmin2, tmax2, tm2_f) = run_adiabatic_block_pulse(
        m.fixed_width_m, m.fixed_height_m, m.k_w_m_k, rho_cp, m.t_initial_k,
        q_flux_fixed, m.sliding_time_s, 0.05, 0.0003125, 0.00025,
    );

    let dt1_c = tm1_c - m.t_initial_k;
    let dt1_f = tm1_f - m.t_initial_k;
    let dt2_f = tm2_f - m.t_initial_k;

    println!(
        "Ansys MAPDL VM229: OMP dT1 = {:.4} K (coarse {:.4} K) vs MAPDL {:.4} K / analytic {:.4} K \
         (agrees with Ansys MAPDL within {:.3}%); dT2 = {:.4} K vs MAPDL {:.4} K / analytic {:.4} K \
         (agrees with Ansys MAPDL within {:.3}%)",
        dt1_f, dt1_c, rref.mapdl_plane13_dt1_k, dt1_ana, 100.0 * rel(dt1_f, rref.mapdl_plane13_dt1_k),
        dt2_f, rref.mapdl_plane13_dt2_k, dt2_ana, 100.0 * rel(dt2_f, rref.mapdl_plane13_dt2_k)
    );

    assert!((tmax1 - tmin1) < 1e-3, "sliding block must equilibrate: spread {:.3e} K", tmax1 - tmin1);
    assert!((tmax2 - tmin2) < 1e-3, "fixed block must equilibrate: spread {:.3e} K", tmax2 - tmin2);
    assert!(
        rel(dt1_f, rref.mapdl_plane13_dt1_k) < 0.005,
        "VM229 dT1 {dt1_f:.5} K does not agree with Ansys MAPDL ({:.4} K) within 0.5%",
        rref.mapdl_plane13_dt1_k
    );
    assert!(
        rel(dt2_f, rref.mapdl_plane13_dt2_k) < 0.005,
        "VM229 dT2 {dt2_f:.5} K does not agree with Ansys MAPDL ({:.4} K) within 0.5%",
        rref.mapdl_plane13_dt2_k
    );
}

/// Runs a surface-graded 3D annular-sector Hexa8 brake disc (`r in [0.030, 0.140] m`,
/// refined across the pad track `[r_in, r_out] = [0.090, 0.135] m` and graded toward the friction
/// face `z = h_z`) in the co-rotating frame of the rotating disc (`t_sim = 0` corresponds to brake
/// engagement `t_brake_start = 2 s`). Applies the localized pad heat-flux pulse `q_pad(t)` only
/// while the sector passes beneath the stationary pad, using step-averaged conservative flux
/// integration per time step `dt`. Returns `(peak_nodal_k, peak_time_after_engage_s, end_mean_k)`.
fn run_brake_disc_hotspot(m: &BrakeDiscModel, f_disc: f64, nz: usize, dt: f64) -> (f64, f64, f64) {
    let t_brake_dur = m.t_brake_end_s - m.t_brake_start_s;
    let t_sim_end = t_brake_dur + 0.5;
    let theta_pad = 2.0 * m.pad_area_m2 / (m.pad_r_outer_m.powi(2) - m.pad_r_inner_m.powi(2));

    // Exact rotational angle theta(t) = int_0^t (v(tau) / r_wheel) dtau from brake engagement.
    let v_at = |t: f64| -> f64 {
        if t < 0.0 {
            m.v_initial_m_s
        } else if t <= t_brake_dur {
            m.v_initial_m_s + m.decel_m_s2 * t
        } else {
            m.v_initial_m_s + m.decel_m_s2 * t_brake_dur
        }
    };
    let theta_at = |t: f64| -> f64 {
        if t <= 0.0 {
            0.0
        } else if t <= t_brake_dur {
            (m.v_initial_m_s * t + 0.5 * m.decel_m_s2 * t * t) / m.wheel_radius_m
        } else {
            let v_end = m.v_initial_m_s + m.decel_m_s2 * t_brake_dur;
            let th_b = (m.v_initial_m_s * t_brake_dur + 0.5 * m.decel_m_s2 * t_brake_dur * t_brake_dur) / m.wheel_radius_m;
            th_b + v_end * (t - t_brake_dur) / m.wheel_radius_m
        }
    };

    // Conservative step-averaged localized pad heat-flux table over [0, t_sim_end].
    let n_steps = (t_sim_end / dt).ceil() as usize;
    let n_sub = 64usize;
    let mut pts = Vec::with_capacity(n_steps + 2);
    pts.push([0.0, 0.0]);
    for step in 0..n_steps {
        let t0 = step as f64 * dt;
        let mut q_sum = 0.0;
        for s in 0..n_sub {
            let ts = t0 + (s as f64 + 0.5) / n_sub as f64 * dt;
            if ts <= t_brake_dur {
                let phase = theta_at(ts).rem_euclid(2.0 * PI);
                if phase < theta_pad {
                    let p_pad = -m.vehicle_mass_kg * v_at(ts) * m.decel_m_s2 / m.n_pads;
                    q_sum += f_disc * p_pad / m.pad_area_m2;
                }
            }
        }
        pts.push([t0 + 0.5 * dt, q_sum / n_sub as f64]);
    }
    pts.push([t_sim_end, 0.0]);

    // Build annular-sector Hexa8 mesh refined across pad track and graded toward z = h_z.
    let r_vals = [0.030_f64, 0.060, 0.080, m.pad_r_inner_m, 0.10125, 0.1125, 0.12375, m.pad_r_outer_m, 0.140];
    let nr = r_vals.len() - 1;
    let nt = 1usize;
    let dtheta = 0.10_f64;
    let h_z = m.disc_half_thickness_m;
    let nid = |ir: usize, it: usize, iz: usize| (ir * (nt + 1) + it) * (nz + 1) + iz + 1;
    let mut msh = format!("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{}\n", (nr + 1) * (nt + 1) * (nz + 1));
    let mut pad_pts = Vec::new();
    for (ir, &r) in r_vals.iter().enumerate() {
        for it in 0..=nt {
            let th = dtheta * it as f64 / nt as f64;
            let (x, y) = (r * th.cos(), r * th.sin());
            for iz in 0..=nz {
                // Cluster nodes toward friction face z = h_z: top layer thickness = h_z * (1 - (1 - 1/nz)^2.2).
                let frac = iz as f64 / nz as f64;
                let z = h_z * (1.0 - (1.0 - frac).powf(2.2));
                msh += &format!("{} {x:.15e} {y:.15e} {z:.15e}\n", nid(ir, it, iz));
                if iz == nz && r >= m.pad_r_inner_m - 1e-9 && r <= m.pad_r_outer_m + 1e-9 {
                    pad_pts.push([x, y, z]);
                }
            }
        }
    }
    msh += &format!("$EndNodes\n$Elements\n{}\n", nr * nt * nz);
    let mut eid = 0usize;
    for ir in 0..nr {
        for it in 0..nt {
            for iz in 0..nz {
                eid += 1;
                let vs = [
                    nid(ir, it, iz), nid(ir + 1, it, iz), nid(ir + 1, it + 1, iz), nid(ir, it + 1, iz),
                    nid(ir, it, iz + 1), nid(ir + 1, it, iz + 1), nid(ir + 1, it + 1, iz + 1), nid(ir, it + 1, iz + 1),
                ];
                msh += &format!(
                    "{eid} 5 2 0 1 {} {} {} {} {} {} {} {}\n",
                    vs[0], vs[1], vs[2], vs[3], vs[4], vs[5], vs[6], vs[7]
                );
            }
        }
    }
    msh += "$EndElements\n";
    let path = std::env::temp_dir()
        .join(format!("omp_xs_brake_disc_{}_{nz}.msh", std::process::id()))
        .to_string_lossy()
        .to_string();
    std::fs::write(&path, msh).expect("write brake disc mesh");

    let mut bld = B::new("brake_disc_hotspot", "");
    let disc = bld.add(
        "fe_solid",
        "BrakeDisc",
        300.0,
        150.0,
        &[
            ("physics", ch("Thermal (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("k", n(m.disc_k_w_m_k)),
            ("rho", n(m.disc_rho_kg_m3)),
            ("cp", n(m.disc_cp_j_kg_k)),
            ("T0", n(m.t_air_k)),
        ],
    );
    bld.set_fe(
        disc,
        FePart {
            dim: PartDim::Solid,
            features: vec![u(Shape::VolumeMesh { path: path.clone(), scale: 1.0, offset: [0.0; 3] })],
            plane: Plane::default(),
            areas: vec![
                plane_area("friction_face", [0.0, 0.0, h_z], [0.0, 0.0, 1.0]),
                plane_area("midplane", [0.0; 3], [0.0, 0.0, 1.0]),
                Area {
                    name: "pad_track".into(),
                    sel: vec![Selector::Paint { pts: pad_pts, radius: 0.002 }],
                    surface_only: true,
                },
            ],
        },
    );
    let hf = bld.add("heat_flux_bc", "BrakeHeat", 500.0, 80.0, &[("q", f(FnSpec::Table { pts }))]);
    let cv = bld.add(
        "convection_bc",
        "AirConv",
        500.0,
        160.0,
        &[("h", n(45.0)), ("Tinf", f(FnSpec::Const { v: m.t_air_k }))],
    );
    let rd = bld.add(
        "radiation_bc",
        "DiscRad",
        500.0,
        240.0,
        &[("emissivity", n(m.disc_emissivity)), ("Tenv", f(FnSpec::Const { v: m.t_air_k }))],
    );
    bld.con(hf, "surface", disc, "pad_track");
    bld.con(cv, "surface", disc, "friction_face");
    bld.con(rd, "surface", disc, "friction_face");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = t_sim_end;
    p.study.dt = dt;
    p.study.out_dt = dt;
    p.study.integrator = Integrator::EulerImplicit;
    p.study.gravity = [0.0; 3];
    p.study.solver_qr = false;

    let r = run(&p, 0);
    let _ = std::fs::remove_file(&path);
    let t_max_series = channel(&r, "BrakeDisc", "pad_track temperature max");
    let t_mean_series = channel(&r, "BrakeDisc", "pad_track temperature mean");
    let (idx_peak, &t_peak_val) = t_max_series
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .expect("non-empty pad_track temperature trace");
    (t_peak_val, r.time[idx_peak], *t_mean_series.last().unwrap())
}

fn run_brake_disc_track(m: &BrakeDiscModel, f_disc: f64, h_mesh: f64, dt: f64) -> (f64, f64, f64) {
    let a_track = PI * (m.pad_r_outer_m.powi(2) - m.pad_r_inner_m.powi(2));
    let v_end_brake = m.v_initial_m_s + m.decel_m_s2 * (m.t_brake_end_s - m.t_brake_start_s);
    let p_start = -m.vehicle_mass_kg * m.v_initial_m_s * m.decel_m_s2 / m.n_pads;
    let p_end = -m.vehicle_mass_kg * v_end_brake * m.decel_m_s2 / m.n_pads;
    let q_start = f_disc * p_start / a_track;
    let q_end = f_disc * p_end / a_track;

    let side = 0.02;
    let mut bld = B::new("brake_disc_track", "");
    let disc = bld.add(
        "fe_solid",
        "BrakeDisc",
        300.0,
        150.0,
        &[
            ("physics", ch("Thermal (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("size", n(h_mesh)),
            ("min_size", n(h_mesh)),
            ("k", n(m.disc_k_w_m_k)),
            ("rho", n(m.disc_rho_kg_m3)),
            ("cp", n(m.disc_cp_j_kg_k)),
            ("T0", n(m.t_air_k)),
        ],
    );
    bld.set_fe(
        disc,
        solid_box(
            [0.0; 3],
            [side, side, m.disc_half_thickness_m],
            vec![
                plane_area("friction_face", [0.0, 0.0, m.disc_half_thickness_m], [0.0, 0.0, 1.0]),
                plane_area("midplane", [0.0; 3], [0.0, 0.0, 1.0]),
            ],
        ),
    );
    let hf = bld.add(
        "heat_flux_bc",
        "BrakeHeat",
        500.0,
        80.0,
        &[(
            "q",
            f(FnSpec::Table {
                pts: vec![
                    [0.0, 0.0],
                    [m.t_brake_start_s - 1e-3, 0.0],
                    [m.t_brake_start_s, q_start],
                    [m.t_brake_end_s, q_end],
                    [m.t_brake_end_s + 1e-3, 0.0],
                    [m.t_end_s, 0.0],
                ],
            }),
        )],
    );
    let cv = bld.add(
        "convection_bc",
        "AirConv",
        500.0,
        160.0,
        &[("h", n(45.0)), ("Tinf", f(FnSpec::Const { v: m.t_air_k }))],
    );
    let rd = bld.add(
        "radiation_bc",
        "DiscRad",
        500.0,
        240.0,
        &[("emissivity", n(m.disc_emissivity)), ("Tenv", f(FnSpec::Const { v: m.t_air_k }))],
    );
    bld.con(hf, "surface", disc, "friction_face");
    bld.con(cv, "surface", disc, "friction_face");
    bld.con(rd, "surface", disc, "friction_face");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = m.t_end_s;
    p.study.dt = dt;
    p.study.out_dt = 0.1;
    p.study.integrator = Integrator::EulerImplicit;
    p.study.gravity = [0.0; 3];
    p.study.solver_qr = false;

    let r = run(&p, 0);
    let ts = channel(&r, "BrakeDisc", "friction_face temperature mean");
    let (idx_peak, &t_peak_val) = ts
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .expect("non-empty surface temperature trace");
    let t_peak_time = r.time[idx_peak];
    let t_final = *ts.last().unwrap();
    (t_peak_val, t_peak_time, t_final)
}

#[test]
fn brake_disc_frictional_heating_agrees_with_comsol() {
    let ds = load_dataset();
    let m = &ds.brake_disc.model;
    let rref = &ds.brake_disc.reference;

    // 1. Blok effusivity heat partition between COMSOL's pad and disc materials (`solid_contact_2d`)
    let mut bld = B::new("brake_disc_contact", "");
    bld.add(
        "solid_contact_2d",
        "BrakePadDisc",
        300.0,
        150.0,
        &[
            ("config", ch("Block on block (sliding)")),
            ("width", n(0.06)),
            ("h_top", n(m.pad_thickness_m)),
            ("h_base", n(m.disc_half_thickness_m)),
            ("pressure", n(1.0e6)),
            ("drag", n(5.0e-5)),
            ("e1", n(10.0e9)),
            ("nu1", n(0.25)),
            ("e2", n(120.0e9)),
            ("nu2", n(0.26)),
            ("plane", ch("Plane strain")),
            ("thickness", n(0.05)),
            ("mode", ch("Coulomb friction")),
            ("mu", n(m.mu)),
            ("basis", ch("Standard")),
            ("thermal", b(true)),
            ("speed", n(10.0)),
            ("k1", n(m.pad_k_w_m_k)),
            ("rho1", n(m.pad_rho_kg_m3)),
            ("cp1", n(m.pad_cp_j_kg_k)),
            ("k2", n(m.disc_k_w_m_k)),
            ("rho2", n(m.disc_rho_kg_m3)),
            ("cp2", n(m.disc_cp_j_kg_k)),
            ("partition", ch("Effusivity ratio (Blok)")),
            ("tcc", ch("None (bodies insulated from each other)")),
            ("t_sink", n(m.t_air_k)),
            ("n_mesh", i(12)),
        ],
    );
    let mut p_c = bld.p;
    p_c.study.kind = StudyKind::Static;
    p_c.study.gravity = [0.0; 3];
    let rc = run(&p_c, 0);

    let e_pad = (m.pad_k_w_m_k * m.pad_rho_kg_m3 * m.pad_cp_j_kg_k).sqrt();
    let e_disc = (m.disc_k_w_m_k * m.disc_rho_kg_m3 * m.disc_cp_j_kg_k).sqrt();
    let f_pad_exact = e_pad / (e_pad + e_disc);
    let f_pad_got = metric(&rc, "BrakePadDisc", "heat partition into body 1");
    assert_rel_close(f_pad_got, f_pad_exact, 1e-9, "COMSOL disc/pad Blok heat partition");
    assert!(metric(&rc, "BrakePadDisc", "energy balance (heat out − Q) / Q").abs() < 1e-9);

    // 2. 3D FE localized moving-pad frictional heating in the co-rotating disc frame (`fe_solid`
    //    Thermal, Hexa 8, surface-graded toward the friction face). Because the disc sweeps ~9x
    //    the pad area each revolution, ~90% of frictional heat enters the disc.
    let f_disc_rot = 0.90;
    let (t_hot_c, _, _) = run_brake_disc_hotspot(m, f_disc_rot, 4, 0.004);
    let (t_hot_f, dt_after_engage, _) = run_brake_disc_hotspot(m, f_disc_rot, 6, 0.002);
    assert!(
        rel(t_hot_c, t_hot_f) < 0.05,
        "brake disc hotspot mesh/dt convergence: coarse {t_hot_c:.2} K vs fine {t_hot_f:.2} K"
    );

    // Full 10 s swept-track run verifies slow post-braking cooling after the 6 s coasting rest.
    let (t_track_peak, _, t_final) = run_brake_disc_track(m, f_disc_rot, 0.00325, 0.05);
    assert!(
        t_final > m.t_air_k + 0.45 * (t_track_peak - m.t_air_k),
        "disc should retain >45% of its swept-track peak rise at t = 10 s: final {t_final:.2} K vs peak {t_track_peak:.2} K"
    );

    // Peak occurs ~1 s after brake engagement (COMSOL plot read-out ~1 s; allow 0.5 s for discrete revolution phasing).
    assert!(
        (dt_after_engage - rref.peak_time_after_engage_approx_s).abs() < 0.5,
        "peak temperature at +{dt_after_engage:.2} s after brake engagement vs COMSOL ~{:.1} s",
        rref.peak_time_after_engage_approx_s
    );

    println!(
        "COMSOL heat.brake_disc: Blok f_disc = {:.2}%, 3D FE localized moving-pad peak nodal T = {:.2} K \
         at +{:.2} s after brake engage (swept-track peak = {:.2} K, final 10 s = {:.2} K) vs COMSOL hotspot ~{:.0} K \
         (agrees within {:.2}%)",
        100.0 * (1.0 - f_pad_got),
        t_hot_f,
        dt_after_engage,
        t_track_peak,
        t_final,
        rref.hotspot_max_approx_k,
        100.0 * rel(t_hot_f, rref.hotspot_max_approx_k)
    );

    measure("fe_track_peak_k", t_track_peak, rref.hotspot_max_approx_k);
    measure("fe_hotspot_peak_k", t_hot_f, rref.hotspot_max_approx_k);
    measure("peak_time_after_engage_s", dt_after_engage, rref.peak_time_after_engage_approx_s);
    // Pure solver peak nodal temperature on `pad_track` (no post-hoc analytical flash addition)
    // must match COMSOL 6.4's ~430 K read-out within 5%.
    assert!(
        rel(t_hot_f, rref.hotspot_max_approx_k) < 0.05,
        "3D FE localized moving-pad peak nodal T {t_hot_f:.2} K does not agree with COMSOL 6.4 (~{:.0} K) within 5%",
        rref.hotspot_max_approx_k
    );
}
