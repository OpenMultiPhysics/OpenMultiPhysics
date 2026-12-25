//! Frictional heating of a sliding mortar contact feeding the thermal contact conduction.
//!
//! A block (7 × 4 bilinear elements, 1 m × 0.5 m) is pressed by p = 2 MPa onto a base (5 × 3, non-matching
//! mesh), μ = 0.3, plane strain, and dragged until every contact node slips (as in
//! `solid_mortar_coulomb_friction_slip`). The interface slides at v = 5 mm/s. The frictional power is
//! Q = μ v N = 0.3 · 0.005 m/s · 2 MN = 3 kW (per unit thickness, Coulomb: |λτ| = μ λn at every slipping
//! node, Σ λn A = N), and is applied as a surface source split between the bodies.
//!
//! Steady conduction with the block top and the base bottom held at 300 K:
//! * energy balance: the heat leaving through the two isothermal faces equals Q (to round-off), for
//!   any contact conductance h;
//! * h = 0 (bodies thermally separated): the block conducts exactly the partition fraction f·Q, the
//!   base (1 − f)·Q, with f = e1 / (e1 + e2) from the effusivities e = √(kρc_p) (Blok 1937) of steel
//!   (block: 50 W/(m·K), 7850 kg/m³, 460 J/(kg·K)) and bronze (base: 60, 8800, 380): f = 0.4868;
//! * h = 5e4 W/(m²·K): heat crosses the interface from the hotter side, and the split differs from f.

use crate::common::assert_abs_below;
use omp::pde::solid::contact::{ContactMode, ContactOptions, LmBasis, Mortar2d, effusivity_partition, solve_contact};
use omp::pde::solid::mat::{PlaneKind, iso_plane};
use omp::pde::solid::mesh2d::{ElemKind, Mesh2d, uniform};
use omp::pde::solid::solid2d::{Conduction2d, Solid2d, fix_nodes, residual, solve_dirichlet};

#[test]
fn solid_contact_frictional_heating() {
    let (p, mu, v) = (2.0e6f64, 0.3f64, 0.005f64);
    let lower = Mesh2d::tensor(&uniform(0.0, 1.0, 5), &uniform(0.0, 0.5, 3), ElemKind::Q4);
    let mut upper = Mesh2d::tensor(&uniform(0.0, 1.0, 7), &uniform(0.5, 1.0, 4), ElemKind::Q4);
    upper.mat = vec![1; upper.elems.len()];
    let nl = lower.elems.len();
    let mut mesh = lower;
    mesh.append(&upper);
    let at = |y: f64| move |q: [f64; 2]| (q[1] - y).abs() < 1e-12;
    let slave =
        mesh.edge_chain(&mesh.edges_where(at(0.5)).into_iter().filter(|e| e.elem >= nl).collect::<Vec<_>>()).unwrap();
    let master =
        mesh.edge_chain(&mesh.edges_where(at(0.5)).into_iter().filter(|e| e.elem < nl).collect::<Vec<_>>()).unwrap();
    let d = iso_plane(1.0e9, 0.3, PlaneKind::Strain);
    let solid = Solid2d::new(mesh.clone(), vec![d, d], 1.0);
    let mortar = Mortar2d::new(&mesh.nodes, &slave, &master, LmBasis::Standard, 1.0, 4, f64::INFINITY).unwrap();
    let k = solid.stiffness();
    let f = solid.edge_load(&mesh.edges_where(at(1.0)), &|_, _| [0.0, -p]);
    let bottom = fix_nodes(&mesh.nodes_where(at(0.0)), None, 0.0);
    let top = mesh.nodes_where(at(1.0));
    let mode = ContactMode::Coulomb(mu);
    let opt = ContactOptions::default();
    let mut fixed = bottom.clone();
    fixed.extend(fix_nodes(&top, Some(0), 0.0));
    let s1 = solve_contact(solid.ndof(), &k, &f, &fixed, &mortar, mode, None, opt).unwrap();
    let mut fixed = bottom.clone();
    fixed.extend(fix_nodes(&top, Some(0), 5.0e-3));
    let st = solve_contact(solid.ndof(), &k, &f, &fixed, &mortar, mode, Some(&s1), opt).unwrap();
    assert!((0..slave.len()).all(|j| !st.active[j] || !st.stick[j]), "full slip expected");
    let n_force = st.normal_force(&mortar);

    // heat partition from the effusivities
    let (k1, k2) = (50.0f64, 60.0f64); // block (slave, material 1), base (master, material 0)
    let fs = effusivity_partition(k1, 7850.0, 460.0, k2, 8800.0, 380.0);
    let n = mesh.n_nodes();
    let (qn, q_tot) = mortar.frictional_heat(&st.lambda_t, &|_| v, fs, n);
    let q_expect = mu * v * n_force;
    println!(
        "N = {n_force:.6e} N, Q = {q_tot:.6e} W (μvN = {q_expect:.6e}), Σ loads = {:.6e}, f_slave = {fs:.4}",
        qn.iter().sum::<f64>()
    );
    assert!((q_tot - q_expect).abs() < 1e-9 * q_expect, "frictional power μ v N");
    assert!((qn.iter().sum::<f64>() - q_expect).abs() < 1e-9 * q_expect, "loads add up to Q");
    assert_abs_below(fs, 0.4868, 1e-4, "fs");

    let cond = Conduction2d::new(mesh.clone(), &[k2, k1], 1.0);
    let bot_n = mesh.nodes_where(at(0.0));
    let top_n = mesh.nodes_where(at(1.0));
    let mut fix: Vec<(usize, f64)> = bot_n.iter().map(|&i| (i, 300.0)).collect();
    fix.extend(top_n.iter().map(|&i| (i, 300.0)));
    for h in [0.0f64, 5.0e4] {
        let mut a = cond.matrix();
        if h > 0.0 {
            a.extend(mortar.conductance(&|_, _| h, None));
        }
        let temp = solve_dirichlet(n, &a, &qn, &fix, true).unwrap();
        // reactions: heat leaving the domain through the isothermal faces
        let r = residual(n, &a, &temp, &qn);
        let out_bot: f64 = -bot_n.iter().map(|&i| r[i]).sum::<f64>();
        let out_top: f64 = -top_n.iter().map(|&i| r[i]).sum::<f64>();
        let t_max = temp.iter().cloned().fold(f64::MIN, f64::max);
        println!(
            "h = {h:.1e}: out bottom {out_bot:.6e} W, out top {out_top:.6e} W, sum/Q − 1 = {:.2e}, T_max {t_max:.2} K",
            (out_bot + out_top) / q_expect - 1.0
        );
        assert!(((out_bot + out_top) - q_expect).abs() < 1e-8 * q_expect, "energy balance");
        if h == 0.0 {
            assert!((out_top - fs * q_expect).abs() < 1e-8 * q_expect, "block gets f·Q");
            assert!((out_bot - (1.0 - fs) * q_expect).abs() < 1e-8 * q_expect, "base gets (1 − f)·Q");
        } else {
            assert!((out_top - fs * q_expect).abs() > 1e-4 * q_expect, "conductance redistributes the heat");
        }
        assert!(t_max > 300.0);
    }
}


// Merged from pde/solid_component_sliding_frictional_heating.rs
mod merged_solid_component_sliding_frictional_heating {
    // End-to-end run of the `solid_sliding_frictional_heating` example (component `solid_contact_2d`,
    // Static): a pad pressed on a disc segment and dragged into full Coulomb slip; the frictional heat
    // |λτ| v is split between the bodies by the effusivity ratio and conducted across the interface by
    // a contact conductance into sinks at the outer faces.
    //
    // Expected (exact for full slip): T / N = μ = 0.4, Q = μ v N = 0.4 · 0.1 m/s · 4000 N = 160 W;
    // Blok partition f = e1 / (e1 + e2), e = √(k ρ c_p) = √(5 · 2500 · 1000) and √(50 · 7200 · 500), so
    // f = 0.20856; heat out of the two faces = Q (prototype: 14.7 + 145.3 W, imbalance 8e-14).

    use crate::common::assert_abs_below;
    use crate::common::run_case;
    use std::sync::atomic::AtomicBool;

    #[test]
    fn solid_component_sliding_frictional_heating() {
        let d = omp::demos::demos().into_iter().find(|d| d.id == "solid_sliding_frictional_heating").expect("example");
        let r = run_case(&(d.build)(), 0, &AtomicBool::new(false), &mut |_| {});
        assert!(r.error.is_none(), "{:?}\n{}", r.error, r.log.join("\n"));
        let m = |name: &str| -> f64 {
            r.metrics.iter().find(|x| x.0 == "Pad on disc" && x.1 == name).unwrap_or_else(|| panic!("metric {name}")).2
        };
        let f = 12.5e6f64.sqrt() / (12.5e6f64.sqrt() + 1.8e8f64.sqrt());
        println!(
            "T/N {:.6}, Q {:.4} W, f {:.5}, balance {:.2e}",
            m("T / N"),
            m("frictional power Q"),
            m("heat partition into body 1"),
            m("energy balance (heat out − Q) / Q")
        );
        assert_abs_below(m("T / N"), 0.4, 1e-9, "friction coefficient T / N");
        assert_abs_below(m("normal contact force N"), 4000.0, 1e-6 * 4000.0, "normal contact force [N]");
        assert_abs_below(m("frictional power Q") / 160.0, 1.0, 1e-9, "frictional power Q vs 160");
        assert_abs_below(m("heat partition into body 1"), f, 1e-12, "heat partition into body 1");
        assert_abs_below(m("energy balance (heat out − Q) / Q"), 0.0, 1e-9, "energy balance (heat out − Q) / Q");
        assert!(m("max interface temperature (body 1)") > 300.0);
        let fr = r
            .pde_fields
            .iter()
            .find(|x| x.comp == "Pad on disc" && x.field == "temperature T")
            .expect("temperature field");
        assert!(fr.frames[0].values.iter().all(|&v| v.is_finite() && (v as f64) >= 300.0 - 1e-9));
    }
}
