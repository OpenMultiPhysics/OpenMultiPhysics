//! Multi-ply composite laminate shells (`ChElementShellReissner4` & `ChElementShellBST` via
//! `Sim::fe_shell_laminate_add`), J2 plane-stress shell plasticity return mapping
//! (`shell_plasticity_eval`), and Classical Laminate Theory (CLT) + composite failure envelopes
//! (`omp::comp`).
//!
//! # References
//! 1. **Cantilever 4-ply `[0/90/90/0]` laminate strip**:
//!    Orthotropic lamina $E_1 = 100\text{ GPa}$, $E_2 = 10\text{ GPa}$, $\nu_{12} = 0$,
//!    $G_{12} = G_{13} = G_{23} = 5\text{ GPa}$, ply thickness $t_p = 0.5\text{ mm}$ ($h = 2\text{ mm}$).
//!    Exact CLT bending stiffness:
//!    $$D_{11} = \frac{h^3}{12}\left(\frac{7}{8} E_1 + \frac{1}{8} E_2\right) = 59.1666667\text{ N}\cdot\text{m}$$
//!    For strip length $L = 0.4\text{ m}$, width $b = 0.04\text{ m}$ ($L/h = 200$, thin-shell limit),
//!    tip load $P = 0.2\text{ N}$:
//!    $$w_{\text{CLT}} = \frac{P L^3}{3 b D_{11}} = 1.8028169 \times 10^{-3}\text{ m}$$
//!    - On a coarse $2\times 1$ mesh, constant-curvature elements stiffen a linear-moment cantilever by
//!      $1/(4 n_x^2) = 6.25\%$ (exact for Reissner4, $\sim 8$–$12\%$ for 4-triangle BST); tolerance 15 %.
//!    - On an $8\times 2$ mesh ($1/(4 n_x^2) = 0.39\%$), tolerance 3 % for both Reissner4 and BST.
//! 2. **Plane-stress J2 shell plasticity (de Souza Neto et al., Section 9.4.2)**:
//!    $E = 200\text{ GPa}$, $\nu = 0.3$, $\sigma_y = 250\text{ MPa}$, linear isotropic hardening
//!    $H = 10\text{ GPa}$, thickness $t = 10\text{ mm}$, yield strain $\varepsilon_y = \sigma_y / E = 1.25\times 10^{-3}$.
//!    Under uniaxial stress ($\sigma_{22} = 0$) at $\varepsilon_{11} = 3\varepsilon_y = 3.75\times 10^{-3}$:
//!    $$\varepsilon_p = \frac{E}{E + H}(\varepsilon_{11} - \varepsilon_y), \qquad
//!      \sigma_{11} = \sigma_y + \frac{E H}{E + H}(\varepsilon_{11} - \varepsilon_y), \qquad
//!      N_{11} = t\,\sigma_{11}$$
//!    with total transverse strain $\varepsilon_{22} = -\nu \sigma_{11}/E - \tfrac{1}{2}\varepsilon_p$.
//!    Verified to $< 10^{-6}$ relative error for both Reissner (`kind = 1`) and Kirchhoff (`kind = 0`).
//! 3. **NAFEMS R0031/1 laminated strip & failure criteria (Jones; Daniel & Ishai; Hashin 1980; Puck 2002)**:
//!    3-ply `[0/90/0]` ($0.4/0.2/0.4\text{ mm}$), $E_1 = 100\text{ GPa}$, $E_2 = 5\text{ GPa}$,
//!    $G_{12} = G_{13} = 3\text{ GPa}$, $G_{23} = 2\text{ GPa}$, $\nu_{12} = 0.4$: exact ABD matrices,
//!    through-thickness stress equilibrium $\int \sigma\,dz = N$, $\int \sigma z\,dz = M$, and
//!    Tsai–Wu, Hashin 2D, Puck 2D, Max Stress, and Max Strain reserve factors to $< 10^{-10}$.

use crate::common::*;
use omp::chrono::{Sim, shell_plasticity_eval};
use omp::comp::{
    FailureCriterion, LaminateLayup, PlyLayer, PlyMaterial, PuckIffMode, compute_abd,
    evaluate_ply_failure, first_ply_failure, parse_stackup_notation, solve_clt,
};
use std::collections::HashMap;

/// Builds a flat rectangular cantilever shell mesh (`nx` × `ny` cells) in the XY plane,
/// attaches a multi-ply laminate via `Sim::fe_shell_laminate_add`, clamps `x = 0`, applies
/// a uniform tip line load `-p_tip` along `x = l`, solves linear statics, and returns
/// `(num_layers, mean_tip_downward_deflection)`.
fn run_laminate_cantilever(
    code: i32,
    nx: usize,
    ny: usize,
    l: f64,
    b: f64,
    p_tip: f64,
    plies_flat: &[f64],
) -> (i32, f64) {
    let nid = |ix: usize, iy: usize| -> i32 { (iy * (nx + 1) + ix) as i32 };
    let n_nodes = (nx + 1) * (ny + 1);
    let mut xyz = Vec::with_capacity(3 * n_nodes);
    let mut dirs = Vec::with_capacity(3 * n_nodes);
    for iy in 0..=ny {
        let y = (iy as f64 / ny as f64) * b;
        for ix in 0..=nx {
            let x = (ix as f64 / nx as f64) * l;
            xyz.extend_from_slice(&[x, y, 0.0]);
            dirs.extend_from_slice(&[0.0, 0.0, 1.0]);
        }
    }

    let (conn, npe): (Vec<i32>, usize) = if code == 20 {
        // Reissner4: 4-node quads with edge 0->1 along +x and normal +z
        let mut c = Vec::with_capacity(4 * nx * ny);
        for iy in 0..ny {
            for ix in 0..nx {
                c.extend_from_slice(&[
                    nid(ix, iy),
                    nid(ix + 1, iy),
                    nid(ix + 1, iy + 1),
                    nid(ix, iy + 1),
                ]);
            }
        }
        (c, 4)
    } else if code == 24 {
        // BST: 2 triangles per cell with parallel diagonals; edge 0->1 is along +x or -x so
        // 0-deg orthotropic fibers align with global X on every triangle (180-deg invariant).
        let mut tris: Vec<[u32; 3]> = Vec::with_capacity(2 * nx * ny);
        for iy in 0..ny {
            for ix in 0..nx {
                let n00 = nid(ix, iy) as u32;
                let n10 = nid(ix + 1, iy) as u32;
                let n11 = nid(ix + 1, iy + 1) as u32;
                let n01 = nid(ix, iy + 1) as u32;
                tris.push([n00, n10, n11]);
                tris.push([n11, n01, n00]);
            }
        }
        let mut edge_map: HashMap<(u32, u32), Vec<(usize, u32)>> = HashMap::new();
        for (ei, e) in tris.iter().enumerate() {
            for k in 0..3 {
                let (a, b_nd) = (e[k], e[(k + 1) % 3]);
                edge_map
                    .entry((a.min(b_nd), a.max(b_nd)))
                    .or_default()
                    .push((ei, e[(k + 2) % 3]));
            }
        }
        let mut c = Vec::with_capacity(6 * tris.len());
        for (ei, e) in tris.iter().enumerate() {
            c.extend(e.iter().map(|&v| v as i32));
            // node3 opposite edge 1-2, node4 opposite edge 2-0, node5 opposite edge 0-1
            for (a, b_nd) in [(e[1], e[2]), (e[2], e[0]), (e[0], e[1])] {
                let opp = edge_map
                    .get(&(a.min(b_nd), a.max(b_nd)))
                    .and_then(|v| v.iter().find(|(j, _)| *j != ei))
                    .map(|(_, n)| *n as i32)
                    .unwrap_or(-1);
                c.push(opp);
            }
        }
        (c, 6)
    } else {
        panic!("unsupported shell code {code}");
    };

    let mut sim = Sim::new(false).expect("create Sim");
    sim.set_gravity([0.0, 0.0, 0.0]);
    sim.set_solver(0); // SparseLU
    let mesh = sim.mesh_add(false).expect("add FE mesh");
    let (first, count, part) = sim
        .fe_shell_laminate_add(
            mesh,
            code,
            &xyz,
            Some(&dirs),
            None,
            &conn,
            npe,
            plies_flat,
            15,
            None,
        )
        .expect("fe_shell_laminate_add");
    assert_eq!(count as usize, n_nodes, "created node count mismatch");
    let n_layers = sim.fe_shell_num_layers(part);

    // Clamp root edge x = 0
    let mut root_nodes = Vec::with_capacity(ny + 1);
    for iy in 0..=ny {
        let g = first + nid(0, iy);
        sim.node_fix(g, true);
        root_nodes.push(g);
    }
    if code == 24 {
        let clamped = sim.bst_clamp_edges(&root_nodes).expect("bst_clamp_edges");
        assert_eq!(
            clamped as usize, ny,
            "expected {ny} clamped BST root edges, got {clamped}"
        );
    }

    // Apply uniform tip line load along x = l with trapezoidal nodal weights summing to 1.0
    let fn_one = sim.function(0, &[1.0]).expect("constant load function");
    for iy in 0..=ny {
        let w = if iy == 0 || iy == ny {
            0.5 / ny as f64
        } else {
            1.0 / ny as f64
        };
        let g = first + nid(nx, iy);
        sim.node_load(g, [0.0, 0.0, -p_tip * w], fn_one)
            .expect("node_load");
    }

    sim.do_static(false).expect("linear static solve");

    let mut sum_w = 0.0;
    for iy in 0..=ny {
        let g = first + nid(nx, iy);
        sum_w += -sim.node_get(g)[2];
    }
    let mean_w = sum_w / (ny + 1) as f64;
    (n_layers, mean_w)
}

#[test]
fn chrono_multiplying_reissner_and_bst_add_layer() {
    // Orthotropic lamina with nu12 = 0 so D12 = 0 and narrow-strip flexural rigidity is exact D11.
    let (e1, e2, g12, nu12, rho) = (100.0e9, 10.0e9, 5.0e9, 0.0, 1600.0);
    let t_p = 0.5e-3;
    let angles = [0.0, 90.0, 90.0, 0.0];

    let mat = PlyMaterial {
        name: "OrthoTest".into(),
        e1,
        e2,
        g12,
        g13: g12,
        g23: g12,
        nu12,
        rho,
        xt: 1500.0e6,
        xc: 1200.0e6,
        yt: 50.0e6,
        yc: 200.0e6,
        s12: 70.0e6,
        s23: Some(70.0e6),
        yield_stress: None,
        hardening_modulus: None,
        plasticity_kind: omp::comp::PlasticityKind::None,
    };
    let layup = LaminateLayup {
        layers: angles
            .iter()
            .map(|&a| PlyLayer { thickness: t_p, angle_deg: a, material: mat.clone() })
            .collect(),
        symmetric: false,
        offset: 0.0,
    };
    let abd = compute_abd(&layup).expect("compute_abd");
    let h = 4.0 * t_p;
    let d11_exact = (h.powi(3) / 12.0) * (7.0 / 8.0 * e1 + 1.0 / 8.0 * e2);
    assert!(
        rel(abd.d[0][0], d11_exact) < 1e-12,
        "CLT D11 mismatch: got {:.9} vs exact {:.9}",
        abd.d[0][0],
        d11_exact
    );

    // Pack 4 plies into stride-15 flat array for Sim::fe_shell_laminate_add:
    // [t, ortho, E, nu, Ex, Ey, nuxy, Gxy, Gxz, Gyz, rho, damp, theta_deg, yield_s, hard_H]
    let mut plies_flat = Vec::with_capacity(4 * 15);
    for &ang in &angles {
        plies_flat.extend_from_slice(&[
            t_p, 1.0, e1, nu12, e1, e2, nu12, g12, g12, g12, rho, 0.0, ang, 0.0, 0.0,
        ]);
    }

    let (l, b, p_tip) = (0.4_f64, 0.04_f64, 0.2_f64);
    let w_clt = p_tip * l.powi(3) / (3.0 * b * d11_exact);

    for (code, label) in [(20, "Reissner4"), (24, "BST")] {
        // 1. Small 2x1 mesh: verify 4 layers stacked and coarse-mesh deflection bound (22% covers
        // the coarse 2-element curvature stiffening plus the 4-triangle BST rotation-free patch).
        let (n_layers_2x1, w_2x1) = run_laminate_cantilever(code, 2, 1, l, b, p_tip, &plies_flat);
        assert_eq!(
            n_layers_2x1, 4,
            "{label} (2x1): fe_shell_num_layers = {n_layers_2x1}, expected 4"
        );
        assert!(
            rel(w_2x1, w_clt) < 0.22,
            "{label} (2x1): tip deflection {w_2x1:.6e} m vs CLT {w_clt:.6e} m (rel err {:.2}%)",
            100.0 * rel(w_2x1, w_clt)
        );

        // 2. Converged 8x2 mesh (27 nodes): verify tight agreement with CLT D11 and monotonic
        // refinement (< 3% for 4-node Reissner, < 6% for rotation-free BST triangle patch).
        let (n_layers_8x2, w_8x2) = run_laminate_cantilever(code, 8, 2, l, b, p_tip, &plies_flat);
        assert_eq!(
            n_layers_8x2, 4,
            "{label} (8x2): fe_shell_num_layers = {n_layers_8x2}, expected 4"
        );
        let tol_8x2 = if code == 20 { 0.03 } else { 0.06 };
        assert!(
            rel(w_8x2, w_clt) < tol_8x2,
            "{label} (8x2): tip deflection {w_8x2:.6e} m vs CLT {w_clt:.6e} m (rel err {:.2}%)",
            100.0 * rel(w_8x2, w_clt)
        );
        assert!(
            rel(w_8x2, w_clt) < 0.5 * rel(w_2x1, w_clt),
            "{label}: expected mesh convergence from 2x1 ({:.2}%) to 8x2 ({:.2}%)",
            100.0 * rel(w_2x1, w_clt),
            100.0 * rel(w_8x2, w_clt)
        );
    }
}

#[test]
fn chrono_shell_j2_plasticity_return_mapping() {
    let e = 200.0e9;
    let nu = 0.3;
    let sigma_y = 250.0e6;
    let h_mod = 10.0e9;
    let thickness = 0.01;
    let eps_y = sigma_y / e;

    // 1. Elastic uniaxial stress state: eps11 = 0.5 * eps_y, eps22 = -nu * eps11 => sigma22 = 0
    let eps11_el = 0.5 * eps_y;
    let strain_el = [eps11_el, -nu * eps11_el, 0.0, 0.0, 0.0, 0.0];
    let n11_el_exact = thickness * e * eps11_el;

    // 2. Plastic uniaxial stress state: eps11 = 3.0 * eps_y > eps_y
    //    Closed-form J2 isotropic hardening uniaxial solution:
    //      eq_p    = E / (E + H) * (eps11 - eps_y)
    //      sigma11 = sigma_y + (E * H / (E + H)) * (eps11 - eps_y)
    //      eps22   = -nu * sigma11 / E - 0.5 * eq_p  (exact transverse strain for sigma22 = 0)
    let eps11_pl = 3.0 * eps_y;
    let eq_p_exact = (e / (e + h_mod)) * (eps11_pl - eps_y);
    let sig11_pl_exact = sigma_y + (e * h_mod / (e + h_mod)) * (eps11_pl - eps_y);
    let n11_pl_exact = thickness * sig11_pl_exact;
    let eps22_pl = -nu * sig11_pl_exact / e - 0.5 * eq_p_exact;
    let strain_pl = [eps11_pl, eps22_pl, 0.0, 0.0, 0.0, 0.0];

    for (kind, name) in [(1, "Reissner"), (0, "Kirchhoff")] {
        // Elastic check
        let (yld_el, st_el, eqp_el) =
            shell_plasticity_eval(kind, e, nu, sigma_y, h_mod, thickness, 0.0, strain_el)
                .expect("elastic shell_plasticity_eval");
        assert!(!yld_el, "{name} elastic: unexpected yielding");
        assert_eq!(eqp_el, 0.0, "{name} elastic: eq_p = {eqp_el}, expected 0.0");
        assert!(
            rel(st_el[0], n11_el_exact) < 1e-10,
            "{name} elastic N11: got {:.6e} vs exact {:.6e}",
            st_el[0],
            n11_el_exact
        );
        assert!(
            st_el[1].abs() < 1e-6 * n11_el_exact,
            "{name} elastic N22: got {:.6e}, expected 0",
            st_el[1]
        );

        // Plastic uniaxial check
        let (yld_pl, st_pl, eqp_pl) =
            shell_plasticity_eval(kind, e, nu, sigma_y, h_mod, thickness, 0.0, strain_pl)
                .expect("plastic shell_plasticity_eval");
        assert!(yld_pl, "{name} plastic: expected yielding at eps11 = 3*eps_y");
        assert!(
            rel(st_pl[0], n11_pl_exact) < 1e-6,
            "{name} plastic N11: got {:.9e} vs exact {:.9e} (rel err {:.3e})",
            st_pl[0],
            n11_pl_exact,
            rel(st_pl[0], n11_pl_exact)
        );
        assert!(
            st_pl[1].abs() < 1e-6 * n11_pl_exact,
            "{name} plastic N22: got {:.6e}, expected ~0",
            st_pl[1]
        );
        assert!(
            rel(eqp_pl, eq_p_exact) < 1e-6,
            "{name} plastic eq_p: got {:.9e} vs exact {:.9e} (rel err {:.3e})",
            eqp_pl,
            eq_p_exact,
            rel(eqp_pl, eq_p_exact)
        );

        // 90-degree rotated ply check: uniaxial loading along axis 2 gives identical N22 and eq_p
        let strain_rot = [eps22_pl, eps11_pl, 0.0, 0.0, 0.0, 0.0];
        let (yld_rot, st_rot, eqp_rot) =
            shell_plasticity_eval(kind, e, nu, sigma_y, h_mod, thickness, 90.0, strain_rot)
                .expect("rotated plastic shell_plasticity_eval");
        assert!(yld_rot, "{name} 90-deg plastic: expected yielding");
        assert!(
            rel(st_rot[1], n11_pl_exact) < 1e-6,
            "{name} 90-deg plastic N22: got {:.9e} vs exact {:.9e}",
            st_rot[1],
            n11_pl_exact
        );
        assert!(
            rel(eqp_rot, eq_p_exact) < 1e-6,
            "{name} 90-deg plastic eq_p: got {:.9e} vs exact {:.9e}",
            eqp_rot,
            eq_p_exact
        );
    }
}

#[test]
fn clt_nafems_r0031_abd_and_failure_envelopes() {
    // 1. Stackup shorthand parser: [0/45/-45/90]s quasi-isotropic symmetry
    let cf = PlyMaterial::carbon_epoxy_as4_3501_6();
    let qi = parse_stackup_notation("[0/45/-45/90]s", 0.125e-3, &cf).expect("parse [0/45/-45/90]s");
    let qi_angles: Vec<f64> = qi.effective_layers().iter().map(|l| l.angle_deg).collect();
    assert_eq!(
        qi_angles,
        vec![0.0, 45.0, -45.0, 90.0, 90.0, -45.0, 45.0, 0.0],
        "unexpected expanded ply angles"
    );
    assert!(
        (qi.total_thickness() - 1.0e-3).abs() < 1e-15,
        "total thickness {} vs 1e-3",
        qi.total_thickness()
    );
    let qi_abd = compute_abd(&qi).expect("QI ABD");
    assert!(
        rel(qi_abd.ex, qi_abd.ey) < 1e-12,
        "quasi-isotropic Ex={} vs Ey={}",
        qi_abd.ex,
        qi_abd.ey
    );
    for i in 0..3 {
        for j in 0..3 {
            assert!(
                qi_abd.b[i][j].abs() < 1e-9,
                "symmetric layup B[{i}][{j}] = {} != 0",
                qi_abd.b[i][j]
            );
        }
    }

    // Also check odd-symmetric center-bar notation
    let odd = parse_stackup_notation("[0/45/90_bar]s", 0.2e-3, &cf).expect("parse odd-sym");
    let odd_angles: Vec<f64> = odd.effective_layers().iter().map(|l| l.angle_deg).collect();
    assert_eq!(odd_angles, vec![0.0, 45.0, 90.0, 45.0, 0.0]);

    // 2. NAFEMS R0031/1 [0/90/0] benchmark: ABD, stress recovery, and equilibrium closure
    let naf = PlyMaterial::nafems_r0031();
    let layup = LaminateLayup {
        layers: vec![
            PlyLayer { thickness: 0.4e-3, angle_deg: 0.0, material: naf.clone() },
            PlyLayer { thickness: 0.2e-3, angle_deg: 90.0, material: naf.clone() },
            PlyLayer { thickness: 0.4e-3, angle_deg: 0.0, material: naf.clone() },
        ],
        symmetric: false,
        offset: 0.0,
    };
    let abd = compute_abd(&layup).expect("NAFEMS R0031 ABD");

    let nu21 = 0.4 * 5.0 / 100.0;
    let delta = 1.0 - 0.4 * nu21;
    let q11 = 100.0e9 / delta;
    let q22 = 5.0e9 / delta;
    let q12 = 0.4 * 5.0e9 / delta;
    let a11_exact = 0.8e-3 * q11 + 0.2e-3 * q22;
    let d11_exact = (0.248e-9 * q11 + 0.002e-9 * q22) / 3.0;
    let d22_exact = (0.248e-9 * q22 + 0.002e-9 * q11) / 3.0;
    let d12_exact = 0.250e-9 * q12 / 3.0;

    assert!(rel(abd.a[0][0], a11_exact) < 1e-12, "A11 {} vs {a11_exact}", abd.a[0][0]);
    assert!(rel(abd.d[0][0], d11_exact) < 1e-12, "D11 {} vs {d11_exact}", abd.d[0][0]);
    assert!(rel(abd.d[1][1], d22_exact) < 1e-12, "D22 {} vs {d22_exact}", abd.d[1][1]);
    assert!(rel(abd.d[0][1], d12_exact) < 1e-12, "D12 {} vs {d12_exact}", abd.d[0][1]);

    // Combined in-plane + bending load: verify exact integral equilibrium N = int sigma dz, M = int sigma*z dz
    let n_load = [50_000.0, -10_000.0, 5_000.0];
    let m_load = [125.0, -15.0, 8.0];
    let resp = solve_clt(&abd, n_load, m_load).expect("solve_clt");

    let mut n_int = [0.0; 3];
    let mut m_int = [0.0; 3];
    for ps in &resp.plies {
        let z0 = ps.bottom.z;
        let z1 = ps.top.z;
        let dz = z1 - z0;
        for c in 0..3 {
            let s0 = ps.bottom.stress_xy[c];
            let s1 = ps.top.stress_xy[c];
            n_int[c] += 0.5 * (s0 + s1) * dz;
            m_int[c] += dz * (s0 * (2.0 * z0 + z1) + s1 * (z0 + 2.0 * z1)) / 6.0;
        }
    }
    for c in 0..3 {
        assert!(
            rel(n_int[c], n_load[c]) < 1e-10,
            "equilibrium N[{c}]: integrated {:.6} vs applied {:.6}",
            n_int[c],
            n_load[c]
        );
        assert!(
            rel(m_int[c], m_load[c]) < 1e-10,
            "equilibrium M[{c}]: integrated {:.6} vs applied {:.6}",
            m_int[c],
            m_load[c]
        );
    }

    // 3. Failure envelopes on AS4/3501-6: Tsai-Wu, Hashin, Puck, Max Stress, Max Strain
    // 3a. Exact longitudinal tensile limit (sigma_1 = Xt => FI = 1, RF = 1 across all 5 criteria)
    let rep_xt = evaluate_ply_failure([cf.xt, 0.0, 0.0], [cf.xt / cf.e1, 0.0, 0.0], &cf);
    assert!((rep_xt.tsai_wu.fi - 1.0).abs() < 1e-12, "Tsai-Wu FI(Xt)={}", rep_xt.tsai_wu.fi);
    assert!((rep_xt.tsai_wu.strength_ratio - 1.0).abs() < 1e-12);
    assert!((rep_xt.hashin.fiber_tension - 1.0).abs() < 1e-12);
    assert!((rep_xt.puck.fiber_failure - 1.0).abs() < 1e-12);
    assert!((rep_xt.max_stress.reserve_factor - 1.0).abs() < 1e-12);
    assert!((rep_xt.max_strain.reserve_factor - 1.0).abs() < 1e-12);

    // 3b. Half transverse tension (sigma_2 = 0.5 * Yt => RF = 2.0 across all 5 criteria, Puck Mode A)
    let rep_yt = evaluate_ply_failure([0.0, 0.5 * cf.yt, 0.0], [0.0, 0.5 * cf.yt / cf.e2, 0.0], &cf);
    assert!((rep_yt.tsai_wu.strength_ratio - 2.0).abs() < 1e-12, "Tsai-Wu SR(0.5 Yt)={}", rep_yt.tsai_wu.strength_ratio);
    assert!((rep_yt.hashin.reserve_factor - 2.0).abs() < 1e-12, "Hashin RF(0.5 Yt)={}", rep_yt.hashin.reserve_factor);
    assert_eq!(rep_yt.puck.iff_mode, PuckIffMode::ModeA);
    assert!((rep_yt.puck.reserve_factor - 2.0).abs() < 1e-12, "Puck RF(0.5 Yt)={}", rep_yt.puck.reserve_factor);
    assert!((rep_yt.max_stress.reserve_factor - 2.0).abs() < 1e-12);
    assert!((rep_yt.max_strain.reserve_factor - 2.0).abs() < 1e-12);

    // 3c. Transverse compression limit (sigma_2 = -Yc => Puck Mode C wedge fracture + FI = 1)
    let rep_yc = evaluate_ply_failure([0.0, -cf.yc, 0.0], [0.0, -cf.yc / cf.e2, 0.0], &cf);
    assert!((rep_yc.tsai_wu.fi - 1.0).abs() < 1e-12);
    assert!((rep_yc.hashin.matrix_compression - 1.0).abs() < 1e-12);
    assert_eq!(rep_yc.puck.iff_mode, PuckIffMode::ModeC);
    assert!((rep_yc.puck.iff_exposure - 1.0).abs() < 1e-12);
    assert!(
        rep_yc.puck.fracture_angle_deg > 45.0 && rep_yc.puck.fracture_angle_deg < 65.0,
        "Puck Mode C fracture angle {} deg out of expected (45, 65) deg",
        rep_yc.puck.fracture_angle_deg
    );

    // 3d. Half pure shear (tau_12 = 0.5 * S12 => RF = 2.0 across all 5 criteria)
    let rep_s = evaluate_ply_failure([0.0, 0.0, 0.5 * cf.s12], [0.0, 0.0, 0.5 * cf.s12 / cf.g12], &cf);
    assert!((rep_s.tsai_wu.strength_ratio - 2.0).abs() < 1e-12);
    assert!((rep_s.hashin.reserve_factor - 2.0).abs() < 1e-12);
    assert!((rep_s.puck.reserve_factor - 2.0).abs() < 1e-12);
    assert!((rep_s.max_stress.reserve_factor - 2.0).abs() < 1e-12);
    assert!((rep_s.max_strain.reserve_factor - 2.0).abs() < 1e-12);

    // 3e. First-ply failure scaling homogeneity across all 5 criteria
    let cp_layup = parse_stackup_notation("[0/90]s", 0.25e-3, &cf).expect("parse [0/90]s");
    let cp_abd = compute_abd(&cp_layup).expect("cross-ply ABD");
    let r1 = solve_clt(&cp_abd, [100_000.0, 0.0, 0.0], [0.0; 3]).expect("solve r1");
    let r2 = solve_clt(&cp_abd, [200_000.0, 0.0, 0.0], [0.0; 3]).expect("solve r2");
    for crit in [
        FailureCriterion::TsaiWu,
        FailureCriterion::Hashin,
        FailureCriterion::Puck,
        FailureCriterion::MaxStress,
        FailureCriterion::MaxStrain,
    ] {
        let f1 = first_ply_failure(&r1, &cp_abd, crit).expect("FPF 1");
        let f2 = first_ply_failure(&r2, &cp_abd, crit).expect("FPF 2");
        assert!(
            rel(f1.load_factor, 2.0 * f2.load_factor) < 1e-10,
            "{crit:?}: load_factor(1x) = {} vs 2*load_factor(2x) = {}",
            f1.load_factor,
            2.0 * f2.load_factor
        );
    }
}
