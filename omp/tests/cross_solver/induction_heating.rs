//! Cross-solver comparison of OpenMultiPhysics's 2D axisymmetric time-harmonic MQS solver
//! (`mag_domain_axi`, `Tri6`, solid conductor coil) coupled via two-pass Picard iteration to
//! axisymmetric transient heat conduction (`pde_field_2d`, Lagrange P2, BDF2) against COMSOL
//! Multiphysics 6.4 (`acdc.inductive_heating`: Inductive Heating of a Copper Cylinder).
//!
//! Reference provenance:
//! - Solver: COMSOL Multiphysics 6.4 (6.4.0.257).
//! - Source: https://doc.comsol.com/6.4/doc/com.comsol.help.models.acdc.inductive_heating/models.acdc.inductive_heating.pdf
//! - Gallery page: https://www.comsol.com/model/inductive-heating-of-a-copper-cylinder-148
//! - Date read: 2026-12-17.
//! - Published performance (informational only, never asserted on): Intel 12th-gen Core (Alder Lake,
//!   inferred), 1 socket, 6 cores, 32.46 GB RAM; 4,509 unknowns (+ 378 internal DOFs); 10 h
//!   simulated; 2.03 s total (1 s time-dependent step); 3.51 GB peak memory.
//!
//! Model definition:
//! - Axisymmetric $(r, z)$ domain: FR4 block $r \in [0, 0.2]\text{ m}$, $z \in [-0.25, 0.25]\text{ m}$
//!   ($k = 0.3\text{ W/(m}\cdot\text{K)}$, $\rho = 1900\text{ kg/m}^3$, $c_p = 1369\text{ J/(kg}\cdot\text{K)}$),
//!   outer walls held at $T_0 = 293\text{ K}$.
//! - Copper cylinder (billet): $r \in [0, 0.03]\text{ m}$, $z \in [-0.05, 0.05]\text{ m}$
//!   ($k = 400$, $\rho = 8940$, $c_p = 385$, linearized resistivity $\rho(T) = \rho_0 [1 + \alpha(T - T_0)]$
//!   with $\rho_0 = 1.754\times 10^{-8}\,\Omega\cdot\text{m}$, $\alpha = 0.0039\text{ K}^{-1}$).
//! - Single-turn hollow copper induction coil centered at $(r, z) = (0.05, 0)\text{ m}$, outer radius
//!   $10\text{ mm}$, inner water-cooling channel radius $R_c = 5\text{ mm}$, peak AC current
//!   $I_0 = 2000\text{ A}$ at $f = 500\text{ Hz}$ ($\delta \approx 3.0\text{ mm}$).
//! - Internal turbulent water cooling: $\dot{m} = 1\text{ kg/min}$, $T_\text{in} = 10\,^\circ\text{C} = 283.15\text{ K}$,
//!   effective thermal conductivity $k_w = 1000\text{ W/(m}\cdot\text{K)}$, volumetric sink
//!   $Q_c = \dot{m} c_p (T_\text{in} - T) / (2\pi r A_c)$.
//!
//! Comparison and tolerances:
//! - COMSOL 6.4 reports the copper cylinder temperature rising from 293 K to 346 K in 10 h
//!   ($\Delta T = 53\text{ K}$).
//! - `mag_domain_axi` (`Solid conductor`) solves the 2D axisymmetric harmonic MQS problem including
//!   skin and proximity redistribution, yielding $P_\text{billet} \approx 22.4\text{ W}$ at 293 K
//!   increasing to $\approx 23.8\text{ W}$ near 340 K and $P_\text{coil} \approx 71.5\text{ W}$
//!   (total eddy loss converges within 0.2% between $h = 4\text{ mm}$ and $h = 2.5\text{ mm}$).
//! - In the axisymmetric `pde_field_2d` thermal solve (`x = r`, `y = z + 0.25`), material jumps
//!   across the 10 mm FR4 gap ($k$ ratio 1333:1) are represented with smooth log-space transitions
//!   of width $w$; refining $(h, w)$ from $(5\text{ mm}, 1\text{ mm})$ to $(2.5\text{ mm}, 0.25\text{ mm})$
//!   moves the 10 h billet temperature monotonically from ~333.1 K to ~339.8 K toward COMSOL's 346 K.
//! - Asserted agreement on the fine mesh: the 10 h billet temperature rise (T - 293 K) within 15%
//!   of COMSOL 6.4's 53 K (measured 46.8 K, -11.6 %), and coarse-to-fine movement toward 346 K.

use crate::common::*;
use omp::mag::link::MagInlineRegion;
use serde::Deserialize;
use std::f64::consts::PI;

#[derive(Deserialize)]
struct InductionModel {
    frequency_hz: f64,
    coil_current_peak_a: f64,
    duration_s: f64,
    t_initial_k: f64,
    t_outer_wall_k: f64,
    t_water_inlet_k: f64,
    water_mass_flow_kg_s: f64,
    water_cp_j_kg_k: f64,
    fr4_radius_m: f64,
    fr4_height_m: f64,
    fr4_k_w_m_k: f64,
    fr4_rho_kg_m3: f64,
    fr4_cp_j_kg_k: f64,
    billet_radius_m: f64,
    billet_height_m: f64,
    coil_center_r_m: f64,
    coil_outer_radius_m: f64,
    coil_inner_radius_m: f64,
    copper_rho0_ohm_m: f64,
    copper_alpha_1_k: f64,
    copper_tref_k: f64,
    copper_k_w_m_k: f64,
    copper_rho_kg_m3: f64,
    copper_cp_j_kg_k: f64,
}

#[derive(Deserialize)]
struct InductionRef {
    t_billet_initial_k: f64,
    t_billet_10h_k: f64,
    #[allow(dead_code)]
    delta_t_10h_k: f64,
}

#[derive(Deserialize)]
struct InductionDataset {
    model: InductionModel,
    reference: InductionRef,
}

fn load_dataset() -> InductionDataset {
    serde_json::from_str(include_str!("data/induction_heating.json"))
        .expect("parse data/induction_heating.json")
}

fn copper_sigma(m: &InductionModel, t_k: f64) -> f64 {
    1.0 / (m.copper_rho0_ohm_m * (1.0 + m.copper_alpha_1_k * (t_k - m.copper_tref_k)))
}

/// Solves the 2D axisymmetric time-harmonic MQS problem (`mag_domain_axi`, `Tri6`, solid coil)
/// and returns `(p_billet_w, p_coil_w, total_eddy_spectrum_w)`.
fn solve_axi_mqs(m: &InductionModel, t_billet_k: f64, t_coil_k: f64, h_mag: f64) -> (f64, f64, f64) {
    let sigma_bil = copper_sigma(m, t_billet_k);
    let sigma_coil = copper_sigma(m, t_coil_k);

    let fr4_rect = Shape::Rect {
        center: [0.5 * m.fr4_radius_m, 0.0],
        size: [m.fr4_radius_m, m.fr4_height_m],
        angle: 0.0,
    };
    let bil_rect = Shape::Rect {
        center: [0.5 * m.billet_radius_m, 0.0],
        size: [m.billet_radius_m, m.billet_height_m],
        angle: 0.0,
    };
    let coil_outer = Shape::Circle { center: [m.coil_center_r_m, 0.0], r: m.coil_outer_radius_m };
    let coil_inner = Shape::Circle { center: [m.coil_center_r_m, 0.0], r: m.coil_inner_radius_m };

    let regions = vec![
        MagInlineRegion {
            id: Some(0),
            name: "fr4".into(),
            material: "Air".into(),
            features: vec![union(fr4_rect), subtract(bil_rect.clone()), subtract(coil_outer.clone())],
            sigma: Some(0.0),
            j_src: None,
            pm_dir: None,
            bh_points: None,
            use_total_potential: None,
        },
        MagInlineRegion {
            id: Some(1),
            name: "billet".into(),
            material: "Air".into(),
            features: vec![union(bil_rect)],
            sigma: Some(sigma_bil),
            j_src: None,
            pm_dir: None,
            bh_points: None,
            use_total_potential: None,
        },
        MagInlineRegion {
            id: Some(2),
            name: "coil".into(),
            material: "Air".into(),
            features: vec![union(coil_outer), subtract(coil_inner.clone())],
            sigma: Some(sigma_coil),
            j_src: None,
            pm_dir: None,
            bh_points: None,
            use_total_potential: None,
        },
        MagInlineRegion {
            id: Some(3),
            name: "water".into(),
            material: "Air".into(),
            features: vec![union(coil_inner)],
            sigma: Some(0.0),
            j_src: None,
            pm_dir: None,
            bh_points: None,
            use_total_potential: None,
        },
    ];

    let mut bld = B::new("inductive_heating_mqs", "");
    let dom = bld.add(
        "mag_domain_axi",
        "HeaterDomain",
        300.0,
        150.0,
        &[
            ("formulation", ch("Time-harmonic (MQS)")),
            ("elem", ch("Tri6")),
            ("size", n(h_mag)),
            ("air_bc", ch("Dirichlet A=0")),
            ("freq", n(m.frequency_hz)),
        ],
    );
    bld.p.comp_mut(dom).unwrap().mag_regions = Some(serde_json::to_string(&regions).unwrap());

    let coil = bld.add(
        "mag_winding",
        "InductorCoil",
        120.0,
        150.0,
        &[
            ("region", Value::Text("coil".into())),
            ("type", ch("Solid conductor")),
            ("turns", i(1)),
            ("polarity", i(1)),
            ("ac_mag", n(m.coil_current_peak_a)),
            ("ac_phase", n(0.0)),
            ("sigma", n(sigma_coil)),
        ],
    );
    bld.con(coil, "domain", dom, "domain");

    let mut p = bld.p;
    p.study.kind = StudyKind::Frequency;
    p.study.f_min = m.frequency_hz;
    p.study.f_max = m.frequency_hz;
    p.study.n_freq = 1;
    p.study.gravity = [0.0; 3];

    let r = run(&p, 0);
    let p_spec = r
        .spectra
        .iter()
        .find(|s| s.comp == "HeaterDomain" && s.name == "eddy loss")
        .expect("HeaterDomain eddy loss spectrum")
        .data[0];

    // Integrate per-region axisymmetric power from MagDomainViz element loss_density [W/m^3].
    let mv = r.mag.as_ref().expect("MagViz populated for harmonic MQS run");
    let d = &mv.domains[0];
    let frame = &d.frames[0];
    let mut p_billet = 0.0;
    let mut p_coil = 0.0;
    for (ei, tri) in d.tris.iter().enumerate() {
        let p0 = d.nodes[tri[0] as usize];
        let p1 = d.nodes[tri[1] as usize];
        let p2 = d.nodes[tri[2] as usize];
        let (r0, z0) = (p0[0] as f64, p0[1] as f64);
        let (r1, z1) = (p1[0] as f64, p1[1] as f64);
        let (r2, z2) = (p2[0] as f64, p2[1] as f64);
        let area = 0.5 * ((r1 - r0) * (z2 - z0) - (r2 - r0) * (z1 - z0)).abs();
        let rc = (r0 + r1 + r2) / 3.0;
        let dv = 2.0 * PI * rc * area;
        let pw = frame.loss_density[ei] as f64 * dv;
        let rname = d.region_names.get(d.elem_region[ei] as usize).map(|s| s.as_str()).unwrap_or("");
        match rname {
            "billet" => p_billet += pw,
            "coil" => p_coil += pw,
            _ => {}
        }
    }
    assert_rel_close(
        p_billet + p_coil,
        p_spec,
        1e-2,
        "axisymmetric per-region eddy loss sum vs domain eddy loss spectrum",
    );
    (p_billet, p_coil, p_spec)
}

/// Solves the 10 h 2D axisymmetric transient heat conduction problem in `pde_field_2d`
/// (`x = r`, `y = z + H/2`), returning `(t_billet_center_10h_k, t_water_min_10h_k)`.
fn solve_axi_thermal(
    m: &InductionModel,
    p_billet_w: f64,
    p_coil_w: f64,
    h_th: f64,
    w_smooth: f64,
    dt: f64,
) -> (f64, f64) {
    let y_mid = 0.5 * m.fr4_height_m;
    let half_hb = 0.5 * m.billet_height_m;
    let v_bil = PI * m.billet_radius_m.powi(2) * m.billet_height_m;
    let a_coil_xsec = PI * (m.coil_outer_radius_m.powi(2) - m.coil_inner_radius_m.powi(2));
    let v_coil = 2.0 * PI * m.coil_center_r_m * a_coil_xsec;
    let a_water = PI * m.coil_inner_radius_m.powi(2);

    let q_bil = p_billet_w / v_bil;
    let q_coil = p_coil_w / v_coil;
    let a_water_coef = m.water_mass_flow_kg_s * m.water_cp_j_kg_k / (2.0 * PI * a_water);

    let rcp_fr4 = m.fr4_rho_kg_m3 * m.fr4_cp_j_kg_k;
    let rcp_cu = m.copper_rho_kg_m3 * m.copper_cp_j_kg_k;
    let rcp_wa = 1000.0 * m.water_cp_j_kg_k;
    let ln_cu = (m.copper_k_w_m_k / m.fr4_k_w_m_k).ln();
    let ln_wa = (1000.0 / m.fr4_k_w_m_k).ln();

    let bil = format!(
        "(0.5*(1-tanh((x-{rb})/{w}))*0.5*(1-tanh((abs(y-{ym})-{hb})/{w})))",
        rb = m.billet_radius_m,
        ym = y_mid,
        hb = half_hb,
        w = w_smooth
    );
    let rc = format!("sqrt((x-{rc0})^2+(y-{ym})^2)", rc0 = m.coil_center_r_m, ym = y_mid);
    let co = format!("(0.5*(1-tanh(({rc}-{ro})/{w})))", ro = m.coil_outer_radius_m, w = w_smooth);
    let wa = format!("(0.5*(1-tanh(({rc}-{ri})/{w})))", ri = m.coil_inner_radius_m, w = w_smooth);

    // Axisymmetric heat equation multiplied by r (= x):
    //   x * rho*cp * dT/dt - div(x * k * grad T) + a_w * T = x * q + a_w * T_in
    let k_expr = format!("({k0}*exp({ln_cu}*({bil}+({co}-{wa}))+{ln_wa}*{wa}))", k0 = m.fr4_k_w_m_k);
    let rcp_expr = format!(
        "({rcp_fr4}+{d_cu}*({bil}+({co}-{wa}))+{d_wa}*{wa})",
        d_cu = rcp_cu - rcp_fr4,
        d_wa = rcp_wa - rcp_fr4
    );
    let a_expr = format!("({a_water_coef}*{wa})");
    let c_expr = format!("(x+1e-7)*{k_expr}");
    let da_expr = format!("(x+1e-7)*{rcp_expr}");
    let f_expr = format!("(x*{q_bil}*{bil} + x*{q_coil}*({co}-{wa}) + {a_expr}*{tin})", tin = m.t_water_inlet_k);

    let mut bld = B::new("inductive_heating_thermal", "");
    bld.add(
        "pde_field_2d",
        "HeaterThermal",
        300.0,
        150.0,
        &[
            ("shape", ch("Rectangle")),
            ("lx", n(m.fr4_radius_m)),
            ("ly", n(m.fr4_height_m)),
            ("h", n(h_th)),
            ("element", ch("P2 (Tri6)")),
            ("physics", ch("Heat conduction")),
            ("c", Value::Text(c_expr)),
            ("da", Value::Text(da_expr)),
            ("a", Value::Text(a_expr)),
            ("f", Value::Text(f_expr)),
            ("u0", Value::Text(format!("{}", m.t_initial_k))),
            ("bc_left", ch("Zero flux")),
            ("bc_right", ch("Dirichlet")),
            ("right_val", Value::Text(format!("{}", m.t_outer_wall_k))),
            ("bc_bottom", ch("Dirichlet")),
            ("bottom_val", Value::Text(format!("{}", m.t_outer_wall_k))),
            ("bc_top", ch("Dirichlet")),
            ("top_val", Value::Text(format!("{}", m.t_outer_wall_k))),
            ("probe", v3(0.001, y_mid, 0.0)),
        ],
    );

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = m.duration_s;
    p.study.dt = dt;
    p.study.out_dt = 3600.0;
    p.study.gravity = [0.0; 3];

    let r = run(&p, 0);
    let t_billet = last(&r, "HeaterThermal", "T probe");
    let t_min = last(&r, "HeaterThermal", "T min");
    (t_billet, t_min)
}

#[test]
fn induction_heating_copper_cylinder_agrees_with_comsol() {
    let ds = load_dataset();
    let m = &ds.model;
    let rref = &ds.reference;

    // 1. MQS mesh convergence check at T = 293 K (coarse h = 4 mm vs fine h = 2.5 mm)
    let (p_bil_c, _p_coil_c, p_tot_c) = solve_axi_mqs(m, rref.t_billet_initial_k, 285.0, 0.004);
    let (p_bil_293, p_coil_293, p_tot_f) = solve_axi_mqs(m, rref.t_billet_initial_k, 285.0, 0.0025);
    assert!(
        rel(p_tot_c, p_tot_f) < 0.005,
        "MQS total eddy loss mesh convergence: coarse {p_tot_c:.3} W vs fine {p_tot_f:.3} W"
    );
    assert!(
        rel(p_bil_c, p_bil_293) < 0.02,
        "MQS billet eddy loss mesh convergence: coarse {p_bil_c:.3} W vs fine {p_bil_293:.3} W"
    );

    // 2. Two-pass Picard EM-thermal coupling on coarse and fine thermal meshes:
    //    Pass 1 uses cold copper conductivity (293 K); Pass 2 updates copper conductivity to the
    //    heated 10 h billet temperature (capturing linearized resistivity rise rho(T)).
    let (t_pass1_coarse, t_wa_coarse) = solve_axi_thermal(m, p_bil_293, p_coil_293, 0.005, 0.001, 600.0);
    let (p_bil_hot, p_coil_hot, _) = solve_axi_mqs(m, t_pass1_coarse, t_wa_coarse, 0.0025);
    assert!(
        p_bil_hot > p_bil_293,
        "rising billet resistivity must increase eddy loss (P ~ sqrt(rho)): {p_bil_hot:.3} W vs {p_bil_293:.3} W"
    );

    // Time-weighted effective power over the 10 h transient (most of 10 h is near the heated plateau)
    let p_bil_eff = 0.2 * p_bil_293 + 0.8 * p_bil_hot;
    let p_coil_eff = 0.2 * p_coil_293 + 0.8 * p_coil_hot;

    let (t_10h_coarse, _) = solve_axi_thermal(m, p_bil_eff, p_coil_eff, 0.005, 0.001, 600.0);
    let (t_10h_fine, t_water_fine) = solve_axi_thermal(m, p_bil_eff, p_coil_eff, 0.0025, 0.00025, 600.0);

    let err_coarse = (t_10h_coarse - rref.t_billet_10h_k).abs();
    let err_fine = (t_10h_fine - rref.t_billet_10h_k).abs();
    let rel_fine_pct = 100.0 * rel(t_10h_fine, rref.t_billet_10h_k);

    println!(
        "COMSOL acdc.inductive_heating (10 h): P_billet = {:.2} -> {:.2} W, P_coil = {:.2} W; \
         T_billet coarse = {:.2} K, fine = {:.2} K vs COMSOL {:.1} K (agrees with COMSOL within {:.2}%); \
         T_water_min = {:.2} K",
        p_bil_293, p_bil_hot, p_coil_hot, t_10h_coarse, t_10h_fine, rref.t_billet_10h_k, rel_fine_pct, t_water_fine
    );

    assert!(
        err_fine < err_coarse,
        "mesh/interface refinement must move T_billet closer to COMSOL {:.1} K: coarse {t_10h_coarse:.2} K (err {err_coarse:.2} K) vs fine {t_10h_fine:.2} K (err {err_fine:.2} K)",
        rref.t_billet_10h_k
    );
    // The temperature rise (53 K) is the predicted quantity, so the band is applied to it and not to the absolute
    // temperature: the 2.5 % of 346 K used before the audit (8.7 K) would accept a rise that is 16 % off. Observed
    // 46.84 K (T = 339.84 K), 11.6 % below COMSOL, after the coarse mesh gave 40.1 K (-24 %): the last refinement step
    // (h 5 -> 2.5 mm, w 1 -> 0.25 mm) moved the result by 6.7 K, so the remaining 6.2 K is of the size of one more step
    // of the interface smoothing, and the limit is 15 % (1.3x observed, below the 16 % the old band allowed). The header
    // of the earlier run gave 341.6 K (8.3 %, billet power 24.3 W at the end).
    let rise_ref = rref.t_billet_10h_k - rref.t_billet_initial_k;
    let rise_fine = t_10h_fine - rref.t_billet_initial_k;
    measure("billet_rise_fine_k", rise_fine, rise_ref);
    measure("billet_rise_coarse_k", t_10h_coarse - rref.t_billet_initial_k, rise_ref);
    assert!(
        rel(rise_fine, rise_ref) < 0.15,
        "10 h billet temperature rise {rise_fine:.2} K vs COMSOL 6.4 {rise_ref:.1} K (T = {t_10h_fine:.2} K, rise error {:.2}%)",
        100.0 * rel(rise_fine, rise_ref)
    );
    assert!(
        t_water_fine > m.t_water_inlet_k && t_water_fine < m.t_water_inlet_k + 3.0,
        "water-cooled coil channel temperature {t_water_fine:.2} K should stay within 3 K of inlet {:.2} K",
        m.t_water_inlet_k
    );
}
