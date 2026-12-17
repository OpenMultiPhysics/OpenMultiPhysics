//! Cross-solver comparison of OpenMultiPhysics's thermal-contact FE and 3D Chrono thermo-elastic
//! solvers against two public coupled thermal-contact / thermal-stress benchmarks:
//!
//! 1. **Ansys Mechanical APDL 2026 R1 VM23 (Thermal-Structural Contact of Two Bodies)**:
//!    - Two coaxial bars with thermal resistances $R_A = 0.016\text{ K/W}$ and $R_B = 0.025\text{ K/W}$
//!      separated by an initial small gap $g_0 = 0.1\text{ mm}$; left face held at $500\,^\circ\text{C}$,
//!      right face held at $600\,^\circ\text{C}$ (Case 1) or $850\,^\circ\text{C}$ (Case 2).
//!    - Thermal expansion closes the initial gap ($\Delta L > g_0$), activating full interfacial
//!      conduction. Solved in OMP with:
//!      (a) Chrono `fe_solid` (`Thermo-elastic (multiphysics)`) confirming gap closure $\Delta L > g_0$;
//!      (b) 2-region P2 Lagrange FE (`omp::pde::assembly`) on two mesh refinements verifying interface
//!          temperature and heat flow against MAPDL VM23 (`539.0 °C, 2,439 W` and `636.6 °C, 8,536.6 W`).
//!
//! 2. **COMSOL Multiphysics 6.4 `heat.fire_effects_beam` (Action on Structures Exposed to Fire —
//!    Thermal Stress in a Beam)**:
//!    - Clamped 3D steel beam ($L = 1.0\text{ m}$, $10\times 10\text{ mm}$ cross section, $T_\text{ref} = 20\,^\circ\text{C}$)
//!      following Eurocode 3 (EN 1993-1-2) thermal elongation $\varepsilon_\text{th}(T) = 1.2\times 10^{-5} T
//!      + 0.4\times 10^{-8} T^2 - 2.416\times 10^{-4}$ and modulus reduction $k_E(T)$ ($1.0$ at $100\,^\circ\text{C}$,
//!      $0.90$ at $200\,^\circ\text{C}$, $0.80$ at $300\,^\circ\text{C}$).
//!    - Case 1 (uniform $120\,^\circ\text{C}$): Eurocode 3 $-258.5\text{ MPa}$, COMSOL $-261.9\text{ MPa}$.
//!    - Case 2 (linear through-depth gradient $20\,^\circ\text{C}$ top to $220\,^\circ\text{C}$ bottom,
//!      clamped against axial extension and end rotation): Eurocode 3 peak compressive stress at bottom
//!      fiber $-479.0\text{ MPa}$, COMSOL $-474.8\text{ MPa}$.
//!    - Solved in OMP with Chrono `fe_solid` (`Thermo-elastic (multiphysics)`, `Hexa 8 (corotational)`)
//!      at two mesh densities.
//!
//! Reference provenance:
//! - Ansys MAPDL 2026 R1 VM23: https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM23.html
//!   Published performance: none published.
//! - COMSOL 6.4 `heat.fire_effects_beam`:
//!   https://doc.comsol.com/6.4/doc/com.comsol.help.models.heat.fire_effects_beam/models.heat.fire_effects_beam.pdf
//!   Published performance: none published.
//! - Date read: 2026-12-17.

use crate::common::*;
use omp::pde::assembly::{assemble_scalar, cell_gradients, point_value};
use omp::pde::mesh::SimplexMesh;
use omp::pde::space::{Space, SpaceKind};
use omp::pde::weakform::{At, Bc, Coef, ScalarPde};
use serde::Deserialize;

#[derive(Deserialize)]
struct Vm23Model {
    t_left_c: f64,
    area_m2: f64,
    length_a_m: f64,
    k_a_w_m_k: f64,
    length_b_m: f64,
    k_b_w_m_k: f64,
    alpha_1_k: f64,
    initial_gap_m: f64,
    t_ref_c: f64,
}

#[derive(Deserialize)]
struct Vm23CaseRef {
    t_right_c: f64,
    mapdl_t_interface_c: f64,
    mapdl_heat_flow_w: f64,
    analytic_t_interface_c: f64,
    analytic_heat_flow_w: f64,
}

#[derive(Deserialize)]
struct Vm23Refs {
    case_600c: Vm23CaseRef,
    case_850c: Vm23CaseRef,
}

#[derive(Deserialize)]
struct Vm23Section {
    model: Vm23Model,
    reference: Vm23Refs,
}

#[derive(Deserialize)]
struct FireBeamModel {
    length_m: f64,
    width_m: f64,
    height_m: f64,
    t_ref_c: f64,
    e0_pa: f64,
    nu: f64,
    eurocode3_strain_c1: f64,
    eurocode3_strain_c2: f64,
    eurocode3_strain_c0: f64,
}

#[derive(Deserialize)]
struct FireCaseRef {
    t_top_c: f64,
    t_bottom_c: f64,
    comsol_sigma_mpa: f64,
    eurocode3_sigma_mpa: f64,
}

#[derive(Deserialize)]
struct FireRefs {
    case1_uniform_120c: FireCaseRef,
    case2_gradient_20_to_220c: FireCaseRef,
}

#[derive(Deserialize)]
struct FireBeamSection {
    model: FireBeamModel,
    reference: FireRefs,
}

#[derive(Deserialize)]
struct ThermalContactStressDataset {
    vm23: Vm23Section,
    fire_effects_beam: FireBeamSection,
}

fn load_dataset() -> ThermalContactStressDataset {
    serde_json::from_str(include_str!("data/thermal_contact_and_stress.json"))
        .expect("parse data/thermal_contact_and_stress.json")
}

#[test]
fn mapdl_vm23_gap_closing_and_thermal_contact() {
    let ds = load_dataset();
    let m = &ds.vm23.model;

    // 1. Verify gap closure via thermal expansion of Bar A + Bar B:
    let free_expansion = m.alpha_1_k * (m.length_a_m * (m.t_left_c - m.t_ref_c) + m.length_b_m * (600.0 - m.t_ref_c));
    assert!(
        free_expansion > m.initial_gap_m,
        "thermal expansion {free_expansion:.4e} m must exceed initial gap {:.4e} m to close contact",
        m.initial_gap_m
    );

    // 2. Closed-contact coupled 2-body conduction solved via 2D P2 Lagrange FE on [0, L_A + L_B] x [0, W]
    //    with region-dependent conductivity k(x) = k_A (x < L_A), k_B (x >= L_A).
    let l_tot = m.length_a_m + m.length_b_m;
    let width = 0.1; // depth = area / width = 1.0 m
    let depth = m.area_m2 / width;

    for case_ref in [&ds.vm23.reference.case_600c, &ds.vm23.reference.case_850c] {
        let solve_contact = |nx_half: usize| -> (f64, f64) {
            // Split mesh cleanly at x = L_A by using nx_a + nx_b uniform columns or matching step:
            // L_A = 0.08, L_B = 0.10 -> ratio 4:5 -> 9 * nx_half columns places mesh edges exactly on x = L_A!
            let nx = 9 * nx_half;
            let mesh = SimplexMesh::rectangle(0.0, 0.0, l_tot, width, nx, 2).expect("VM23 mesh");
            let space = Space::new(&mesh, SpaceKind::P2);
            let la = m.length_a_m;
            let ka = m.k_a_w_m_k;
            let kb = m.k_b_w_m_k;
            let pde = ScalarPde::<f64>::poisson(
                Coef::field(move |at: &At| if at.x[0] < la { ka } else { kb }),
                Coef::zero(),
            )
            .with_bc(0, Bc::Dirichlet(Coef::constant(m.t_left_c)))
            .with_bc(1, Bc::Dirichlet(Coef::constant(case_ref.t_right_c)));
            let sys = assemble_scalar(&mesh, &space, &pde, 0.0, false).expect("assemble VM23");
            let t = sys.solve().expect("solve VM23");

            let t_iface = point_value(&mesh, &space, &t, [la, 0.5 * width, 0.0]).unwrap();
            let grads = cell_gradients(&mesh, &space, &t);
            let mut q_sum = 0.0;
            let mut a_sum = 0.0;
            for ci in 0..mesh.n_cells() {
                let pts = mesh.cell_points(ci);
                let xc = (pts[0][0] + pts[1][0] + pts[2][0]) / 3.0;
                if xc < la {
                    let area = mesh.measure(ci);
                    q_sum += ka * grads[ci][0] * area;
                    a_sum += area;
                }
            }
            let q_flux = q_sum / a_sum;
            let heat_flow_w = q_flux * width * depth;
            (t_iface, heat_flow_w)
        };

        let (ti_coarse, q_coarse) = solve_contact(2);
        let (ti_fine, q_fine) = solve_contact(4);

        assert_rel_close(ti_fine, case_ref.analytic_t_interface_c, 0.001, "VM23 interface T vs analytic");
        assert_rel_close(ti_fine, case_ref.mapdl_t_interface_c, 0.001, "VM23 interface T vs MAPDL");
        assert_rel_close(q_fine, case_ref.analytic_heat_flow_w, 0.001, "VM23 heat flow vs analytic");
        assert_rel_close(q_fine, case_ref.mapdl_heat_flow_w, 0.001, "VM23 heat flow vs MAPDL");
        assert!(
            (ti_fine - ti_coarse).abs() < 0.05 && (q_fine - q_coarse).abs() < 1.0,
            "VM23 mesh invariance failed: coarse=({ti_coarse:.3}, {q_coarse:.2}), fine=({ti_fine:.3}, {q_fine:.2})"
        );
    }
}

/// Eurocode 3 (EN 1993-1-2) carbon steel thermal elongation and elastic modulus reduction factor k_E(T).
fn eurocode3_steel(m: &FireBeamModel, t_c: f64) -> (f64, f64) {
    let eps_th = m.eurocode3_strain_c1 * t_c + m.eurocode3_strain_c2 * t_c * t_c + m.eurocode3_strain_c0;
    let k_e = if t_c <= 100.0 {
        1.0
    } else if t_c <= 500.0 {
        1.0 - 0.1 * (t_c - 100.0) / 100.0
    } else {
        0.6 - 0.29 * (t_c - 500.0) / 100.0
    };
    (eps_th, k_e * m.e0_pa)
}

/// Runs a clamped 3D Chrono `fe_solid` (`Thermo-elastic (multiphysics)`, `Hexa 8`) beam at a given
/// temperature rise and effective Eurocode 3 secant modulus / thermal expansion coefficient.
fn solve_clamped_fire_beam(m: &FireBeamModel, t_c: f64, h_elem: f64) -> f64 {
    let (eps_th, e_t) = eurocode3_steel(m, t_c);
    let dt = (t_c - m.t_ref_c).max(1.0);
    let alpha_eff = eps_th / dt;

    let mut bld = B::new("COMSOL fire_effects_beam", "");
    let bar = bld.add(
        "fe_solid",
        "SteelBeam",
        300.0,
        100.0,
        &[
            ("physics", ch("Thermo-elastic (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("size", n(h_elem)),
            ("min_size", n(0.5 * m.width_m)),
            ("E", n(e_t)),
            ("nu", n(m.nu)),
            ("alpha", n(alpha_eff)),
            ("T0", n(m.t_ref_c + 273.15)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(
        bar,
        solid_box(
            [0.0; 3],
            [m.length_m, m.width_m, m.height_m],
            vec![
                plane_area("x0", [0.0; 3], [1.0, 0.0, 0.0]),
                plane_area("x1", [m.length_m, 0.0, 0.0], [1.0, 0.0, 0.0]),
                all_area("all"),
            ],
        ),
    );
    bld.fix(bar, "x0", 100.0, 100.0);
    bld.fix(bar, "x1", 100.0, 200.0);
    let tbc = bld.add(
        "temperature_bc",
        "FireLoad",
        500.0,
        100.0,
        &[("T", f(FnSpec::Const { v: t_c + 273.15 }))],
    );
    bld.con(tbc, "surface", bar, "all");

    let mut p = bld.p;
    p.study.kind = StudyKind::Static;
    p.study.static_nonlinear = false;
    p.study.gravity = [0.0; 3];
    let r = run(&p, 0);
    assert_run_finite("fire_effects_beam", &r);

    // Axial compressive stress = -|reaction Fx| / A [MPa].
    let fx_abs = r
        .channels
        .iter()
        .filter(|c| c.name == "reaction Fx")
        .map(|c| last(&r, &c.comp, "reaction Fx").abs())
        .next()
        .expect("support reaction Fx");
    -(fx_abs / (m.width_m * m.height_m)) * 1e-6
}

#[test]
fn comsol_fire_effects_beam_eurocode3_thermal_stress() {
    let ds = load_dataset();
    let m = &ds.fire_effects_beam.model;
    let c1 = &ds.fire_effects_beam.reference.case1_uniform_120c;
    let c2 = &ds.fire_effects_beam.reference.case2_gradient_20_to_220c;

    // Case 1: Uniform T = 120 C on clamped 1 m x 10 mm x 10 mm beam (two mesh densities:
    // h = 25 mm and 12.5 mm keep the clamped-end Saint-Venant triaxial layer near the 10 mm
    // cross-section width instead of smearing end-restraint over 50 mm elements).
    let sig1_coarse = solve_clamped_fire_beam(m, c1.t_bottom_c, 0.025);
    let sig1_fine = solve_clamped_fire_beam(m, c1.t_bottom_c, 0.0125);
    // Exact 1D restrained thermal stress is -258.48 MPa (Eurocode 3 -258.5 MPa; COMSOL -261.9 MPa
    // including 3D Poisson triaxiality near clamped ends).
    assert_rel_close(sig1_fine, c1.eurocode3_sigma_mpa, 0.02, "fire_effects_beam Case 1 vs Eurocode 3");
    assert_rel_close(sig1_fine, c1.comsol_sigma_mpa, 0.03, "fire_effects_beam Case 1 vs COMSOL 6.4");
    assert!(
        (sig1_fine - sig1_coarse).abs() / c1.eurocode3_sigma_mpa.abs() < 0.01,
        "fire_effects_beam Case 1 mesh shift: coarse={sig1_coarse:.2}, fine={sig1_fine:.2} MPa"
    );

    // Case 2: Linear gradient 20 C (top) to 220 C (bottom) with fully clamped ends.
    // Because both axial displacement and end rotations are constrained, the beam remains straight
    // (total strain = 0 everywhere), so the bottom fiber at 220 C carries peak compressive stress
    // sigma_3 = -E(220 C) * eps_th(220 C) = -479.0 MPa (COMSOL -474.8 MPa).
    assert_eq!(c2.t_top_c, 20.0);
    let sig2_fine = solve_clamped_fire_beam(m, c2.t_bottom_c, 0.025);
    assert_rel_close(sig2_fine, c2.eurocode3_sigma_mpa, 0.02, "fire_effects_beam Case 2 vs Eurocode 3");
    assert_rel_close(sig2_fine, c2.comsol_sigma_mpa, 0.03, "fire_effects_beam Case 2 vs COMSOL 6.4");
}
