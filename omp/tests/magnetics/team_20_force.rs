//! COMPUMAG TEAM Workshop Problem 20: 3D nonlinear static magnetic force on a steel plunger
//! versus coil ampere-turns (1000, 3000, and 5000 A-turns).
//!
//! Reference: T. Nakata, N. Takahashi & K. Fujiwara, "3-D Static Force Problem (TEAM Problem 20),"
//! International COMPUMAG Society (`https://www.compumag.org/wp/wp-content/uploads/2018/06/problem20.pdf`),
//! and N. Takahashi, T. Nakata & H. Morishige, "Summary of results for benchmark problem 20
//! (3-D static force problem)," *COMPEL* 14(2/3), 57–75 (1995).
//!
//! Geometry in quarter-symmetry (`x >= 0, y >= 0`, all dimensions in mm):
//! * Center pole (movable plunger): `x in [0, 12.5]`, `y in [0, 5.0]`, `z in [26.5, 125.0]`
//!   (`1.5 mm` bottom air gap above yoke base `z = 25.0 mm`, `1.0 mm` radial air gap to top yoke).
//! * Outer steel yoke:
//!   - Bottom base: `x in [0, 63.5]`, `y in [0, 12.5]`, `z in [0, 25.0]`
//!   - Side leg:    `x in [38.5, 63.5]`, `y in [0, 12.5]`, `z in [25.0, 150.0]`
//!   - Top overhang:`x in [13.5, 63.5]`, `y in [0, 12.5]`, `z in [125.0, 150.0]`
//! * Exciting DC racetrack coil: `z in [26.7, 123.3]` (`96.6 mm` height, `18 mm` radial build),
//!   inner half-bounds `x = 19.5 mm, y = 12.5 mm` (`R5` inner corner), outer half-bounds
//!   `x = 37.5 mm, y = 30.5 mm` (`R23` outer corner).
//! * Nonlinear steel B-H curve: official 38-point COMPUMAG Table 1 extended by `B = mu_0 H + 2.16 T`
//!   for `B > 2.30 T`.
//! * Boundary conditions: `n x A = 0` (`B . n = 0`) on both symmetry planes `x = 0` and `y = 0`
//!   and on the truncated far-field box walls.
//!
//! Published COMPUMAG TEAM 20 measured axial force `|F_z|` on the full center pole (`4 * |F_z,1/4|`):
//! * 1000 AT: `8.1 N`
//! * 3000 AT: `54.4 N`
//! * 5000 AT: `80.1 N` (heavy steel saturation rolls off force from quadratic `~I^2` scaling)
//!
//! Computed via `omp::mag::fem3d_edge::solve_edge_static` + `force_virtual_work_edge` (Coulomb–Eggs
//! virtual work over air shell adjacent to the plunger). The Maxwell-stress force from `force_mst_edge` is
//! cross-checked against the virtual-work force on the same field: both must agree within 2 % (observed -0.3 / -0.6 / -1.1 % at 1000 / 3000 / 5000 AT; they are two
//! evaluations of the same discrete field, so the difference measures the discretization of the force
//! extraction, not the physics; the deviation is recorded with `OMP-MEASURE`). The measured forces above
//! are those of the cited summary paper; the problem specification itself prints only an empty results table, so
//! they are not re-derivable from the specification.
//! Tolerance: 8 % on measured axial force across 1000, 3000, and 5000 AT (observed +3.3 / +6.0 / +4.3 %, reflecting coarse 3D
//! Tet4 mesh resolution in the 1.5 mm bottom gap and 1.0 mm side gap plus experimental force
//! measurement scatter reported across COMPUMAG submissions).

use omp::fe::{ElemShape, Mesh};
use omp::mag::MU0;
use omp::mag::fem3d_edge::{
    EdgeDirichletBc, EdgeGauge, EdgeRegionSpec, EdgeStaticConfig, force_mst_edge, force_virtual_work_edge,
    solve_edge_static,
};
use omp::mag::gauge::EdgeMesh;
use omp::mag::materials::{BhCurve, MagMaterial};

const REG_AIR: u32 = 0;
const REG_PLUNGER: u32 = 1;
const REG_YOKE: u32 = 2;

/// Official COMPUMAG TEAM Problem 20 steel B-H curve (Table 1 + `B = mu_0 H + 2.16 T` for `B > 2.3 T`).
fn team20_steel() -> MagMaterial {
    let mut hb: Vec<[f64; 2]> = vec![
        [0.0, 0.0],
        [27.0, 0.01],
        [58.0, 0.025],
        [100.0, 0.05],
        [153.0, 0.10],
        [185.0, 0.15],
        [205.0, 0.20],
        [233.0, 0.30],
        [255.0, 0.40],
        [285.0, 0.50],
        [320.0, 0.60],
        [355.0, 0.70],
        [405.0, 0.80],
        [470.0, 0.90],
        [555.0, 1.00],
        [673.0, 1.10],
        [836.0, 1.20],
        [1065.0, 1.30],
        [1220.0, 1.35],
        [1420.0, 1.40],
        [1720.0, 1.45],
        [2130.0, 1.50],
        [2670.0, 1.55],
        [3480.0, 1.60],
        [4500.0, 1.65],
        [5950.0, 1.70],
        [7650.0, 1.75],
        [10_100.0, 1.80],
        [13_000.0, 1.85],
        [15_900.0, 1.90],
        [21_100.0, 1.95],
        [26_300.0, 2.00],
        [32_900.0, 2.05],
        [42_700.0, 2.10],
        [61_700.0, 2.15],
        [84_300.0, 2.20],
        [110_000.0, 2.25],
        [135_000.0, 2.30],
    ];
    for &h in &[200_000.0_f64, 400_000.0, 1_000_000.0] {
        hb.push([h, MU0 * h + 2.16]);
    }
    MagMaterial {
        name: "TEAM20 Steel".into(),
        bh: BhCurve::from_table(hb).expect("valid TEAM 20 B-H curve"),
        sigma: 0.0,
        alpha_r: 0.0,
        t_ref: 25.0,
        k_stack: 1.0,
        pm: None,
        mu_r_imag: 0.0,
    }
}

/// Discretely solenoidal element current density `J_s = curl(T_z e_z)` [A/m^2] in the first
/// quadrant (`x >= 0, y >= 0`) of the TEAM 20 racetrack coil (`z in [26.5, 123.3] mm`, inner
/// half-size `19.5 x 12.5 mm` with `R5` corner centered at `(14.5, 7.5) mm`, outer
/// `37.5 x 30.5 mm` with `R23` corner), satisfying `G^T f_j = 0` to machine precision under
/// `EdgeGauge::TreeCotree`.
fn team20_coil_elem_js(mesh: &Mesh, ni_at: f64) -> Vec<[f64; 3]> {
    let (z_lo, z_hi) = (0.0265, 0.1233);
    let k_sheet = ni_at / (z_hi - z_lo);
    let (cx, cy) = (0.0145, 0.0075);
    let tz_node: Vec<f64> = mesh
        .nodes
        .iter()
        .map(|p| {
            let dx = (p[0].abs() - cx).max(0.0);
            let dy = (p[1].abs() - cy).max(0.0);
            let d = dx.hypot(dy);
            let phi = if d <= 0.005 {
                1.0
            } else if d >= 0.023 {
                0.0
            } else {
                (0.023 - d) / 0.018
            };
            k_sheet * phi
        })
        .collect();

    let mut elem_js = vec![[0.0; 3]; mesh.elems.len()];
    for (ei, e) in mesh.elems.iter().enumerate() {
        let p = [
            mesh.nodes[e[0] as usize],
            mesh.nodes[e[1] as usize],
            mesh.nodes[e[2] as usize],
            mesh.nodes[e[3] as usize],
        ];
        let zc = 0.25 * (p[0][2] + p[1][2] + p[2][2] + p[3][2]);
        if !(z_lo..z_hi).contains(&zc) {
            continue;
        }
        let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let cross = |a: [f64; 3], b: [f64; 3]| {
            [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
        };
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let (e1, e2, e3) = (sub(p[1], p[0]), sub(p[2], p[0]), sub(p[3], p[0]));
        let inv_det = 1.0 / dot(e1, cross(e2, e3));
        let (c23, c31, c12) = (cross(e2, e3), cross(e3, e1), cross(e1, e2));
        let g1 = [c23[0] * inv_det, c23[1] * inv_det, c23[2] * inv_det];
        let g2 = [c31[0] * inv_det, c31[1] * inv_det, c31[2] * inv_det];
        let g3 = [c12[0] * inv_det, c12[1] * inv_det, c12[2] * inv_det];
        let g0 = [-(g1[0] + g2[0] + g3[0]), -(g1[1] + g2[1] + g3[1]), -(g1[2] + g2[2] + g3[2])];
        let g = [g0, g1, g2, g3];
        let (mut dtz_dx, mut dtz_dy) = (0.0, 0.0);
        for k in 0..4 {
            let tv = tz_node[e[k] as usize];
            dtz_dx += tv * g[k][0];
            dtz_dy += tv * g[k][1];
        }
        elem_js[ei] = [dtz_dy, -dtz_dx, 0.0];
    }
    elem_js
}

fn team20_region(c: [f64; 3]) -> u32 {
    let (x, y, z) = (c[0], c[1], c[2]);
    // Center pole (plunger): x in [0, 12.5], y in [0, 5.0], z in [26.5, 125.0] mm
    if (0.0..0.0125).contains(&x) && (0.0..0.005).contains(&y) && (0.0265..0.125).contains(&z) {
        return REG_PLUNGER;
    }
    // Outer yoke: y in [0, 12.5] mm
    if (0.0..0.0125).contains(&y) {
        // Bottom base: x in [0, 63.5], z in [0, 25.0]
        if (0.0..0.0635).contains(&x) && (0.0..0.025).contains(&z) {
            return REG_YOKE;
        }
        // Vertical side leg: x in [38.5, 63.5], z in [25.0, 150.0]
        if (0.0385..0.0635).contains(&x) && (0.025..0.150).contains(&z) {
            return REG_YOKE;
        }
        // Top overhang: x in [13.5, 63.5], z in [125.0, 150.0]
        if (0.0135..0.0635).contains(&x) && (0.125..0.150).contains(&z) {
            return REG_YOKE;
        }
    }
    REG_AIR
}

fn build_graded_tet4_mesh(xs: &[f64], ys: &[f64], zs: &[f64], reg_fn: impl Fn([f64; 3]) -> u32) -> Mesh {
    let (nx, ny, nz) = (xs.len(), ys.len(), zs.len());
    let nid = |i: usize, j: usize, k: usize| -> u32 { ((i * ny + j) * nz + k) as u32 };
    let mut nodes = Vec::with_capacity(nx * ny * nz);
    for &x in xs {
        for &y in ys {
            for &z in zs {
                nodes.push([x, y, z]);
            }
        }
    }
    let n_hex = (nx - 1) * (ny - 1) * (nz - 1);
    let mut elems = Vec::with_capacity(n_hex * 5);
    let mut elem_region = Vec::with_capacity(n_hex * 5);
    for i in 0..(nx - 1) {
        let xm = 0.5 * (xs[i] + xs[i + 1]);
        for j in 0..(ny - 1) {
            let ym = 0.5 * (ys[j] + ys[j + 1]);
            for k in 0..(nz - 1) {
                let zm = 0.5 * (zs[k] + zs[k + 1]);
                let reg = reg_fn([xm, ym, zm]);
                let (c000, c100, c110, c010) = (nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k), nid(i, j + 1, k));
                let (c001, c101, c111, c011) =
                    (nid(i, j, k + 1), nid(i + 1, j, k + 1), nid(i + 1, j + 1, k + 1), nid(i, j + 1, k + 1));
                let tets: [[u32; 4]; 5] = if (i + j + k) % 2 == 0 {
                    [
                        [c000, c110, c011, c101],
                        [c100, c110, c000, c101],
                        [c010, c000, c110, c011],
                        [c001, c101, c000, c011],
                        [c111, c110, c101, c011],
                    ]
                } else {
                    [
                        [c100, c010, c001, c111],
                        [c000, c100, c010, c001],
                        [c110, c010, c100, c111],
                        [c101, c100, c001, c111],
                        [c011, c001, c010, c111],
                    ]
                };
                for t in tets {
                    elems.push(t.to_vec());
                    elem_region.push(reg);
                }
            }
        }
    }
    let mut mesh = Mesh { nodes, elems, shape: ElemShape::Tet4, elem_region, ..Default::default() };
    mesh.finalize();
    mesh
}

#[test]
fn team_20_plunger_static_magnetic_force_vs_ampere_turns() {
    // Exact graded planes matching plunger, 1.5 mm bottom gap (3 layers), 1.0 mm top gap (2 layers), yoke, and coil.
    let xs = [
        0.0, 0.003, 0.006, 0.009, 0.011, 0.0125, 0.0130, 0.0135, 0.0145, 0.0165, 0.0195, 0.024, 0.0285, 0.033, 0.0375,
        0.0385, 0.044, 0.050, 0.0565, 0.0635, 0.085, 0.125, 0.190,
    ];
    let ys = [
        0.0, 0.0016, 0.0033, 0.005, 0.006, 0.0075, 0.010, 0.0125, 0.017, 0.0215, 0.026, 0.0305, 0.045, 0.080, 0.140,
    ];
    let zs = [
        -0.080, 0.0, 0.008, 0.016, 0.021, 0.025, 0.0255, 0.026, 0.0265, 0.0275, 0.030, 0.036, 0.050, 0.070, 0.090,
        0.110, 0.120, 0.1233, 0.125, 0.1265, 0.129, 0.134, 0.141, 0.150, 0.180, 0.240,
    ];

    let mesh = build_graded_tet4_mesh(&xs, &ys, &zs, team20_region);
    let edge_mesh = EdgeMesh::from_tet4_mesh(&mesh).expect("EdgeMesh");

    // Quarter-symmetry BCs: n x A = 0 (Dirichlet a_e = 0) on x = 0, y = 0, and outer far-field walls.
    let dirichlet_a: Vec<EdgeDirichletBc> = edge_mesh
        .boundary_edges
        .iter()
        .enumerate()
        .filter_map(|(ei, &is_bnd)| is_bnd.then_some(EdgeDirichletBc { edge: ei, value: 0.0 }))
        .collect();

    let materials = vec![MagMaterial::air(), team20_steel()];
    let regions = vec![
        EdgeRegionSpec { material_idx: 0, temp_c: 25.0, pm_dir: [0.0, 0.0, 1.0] },
        EdgeRegionSpec { material_idx: 1, temp_c: 25.0, pm_dir: [0.0, 0.0, 1.0] },
        EdgeRegionSpec { material_idx: 1, temp_c: 25.0, pm_dir: [0.0, 0.0, 1.0] },
    ];

    // Published COMPUMAG TEAM 20 measured axial forces on the full plunger (1/4 model * 4).
    let cases: &[(f64, f64)] = &[(1000.0, 8.1), (3000.0, 54.4), (5000.0, 80.1)];
    let mut prev_force = 0.0;

    for &(ni_at, f_ref_n) in cases {
        let elem_js = team20_coil_elem_js(&mesh, ni_at);
        let mut cfg = EdgeStaticConfig::new(&regions);
        cfg.gauge = EdgeGauge::TreeCotree;
        cfg.dirichlet_a = &dirichlet_a;
        cfg.elem_js = Some(&elem_js);
        cfg.max_newton_iters = 45;
        cfg.rel_tol = 1e-6;

        let res = solve_edge_static(&mesh, &edge_mesh, &materials, &cfg).expect("TEAM 20 static solve");
        let (f_vw, _) = force_virtual_work_edge(&mesh, &res.elem_b, &[REG_PLUNGER], &[REG_AIR], [0.0; 3]);
        let (f_mst, _) = force_mst_edge(&mesh, &res.elem_b, &[REG_PLUNGER], &[REG_AIR], [0.0; 3]);

        // Plunger is attracted downward (-z) toward the bottom yoke base across the 1.5 mm gap.
        let fz_full = -4.0 * f_vw[2];
        let fz_mst_full = -4.0 * f_mst[2];
        assert!(
            fz_full > 0.0 && fz_mst_full > 0.0,
            "TEAM 20 {ni_at:.0} AT: plunger must be attracted toward -z (VW={fz_full:.2} N, MST={fz_mst_full:.2} N)"
        );
        let rel_err = (fz_full - f_ref_n).abs() / f_ref_n;
        crate::common::measure(&format!("t20_fz_vw_{ni_at:.0}at"), fz_full, f_ref_n);
        crate::common::measure(&format!("t20_fz_mst_vs_vw_{ni_at:.0}at"), fz_mst_full, fz_full);
        assert!(
            (fz_mst_full - fz_full).abs() <= 0.02 * fz_full,
            "TEAM 20 {ni_at:.0} AT: MST force {fz_mst_full:.2} N vs virtual work {fz_full:.2} N (> 2 %)"
        );
        assert!(
            rel_err <= 0.08,
            "TEAM 20 {ni_at:.0} AT: virtual-work |F_z| = {fz_full:.2} N (MST = {fz_mst_full:.2} N) vs measured {f_ref_n:.1} N (rel = {:.2}% > 8%)",
            100.0 * rel_err
        );
        assert!(fz_full > prev_force, "force must increase monotonically with ampere-turns");
        prev_force = fz_full;
    }
}
