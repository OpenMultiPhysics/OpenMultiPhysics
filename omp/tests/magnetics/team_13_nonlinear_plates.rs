//! COMPUMAG TEAM Workshop Problem 13: 3D nonlinear magnetostatic steel channels and center plate
//! driven into saturation at 1000 and 3000 A-turns.
//!
//! Reference: T. Nakata, N. Takahashi, K. Fujiwara & P. Olszewski, "Analysis of magnetic fields of
//! 3-D non-linear magnetostatic model (Problem 13)," International COMPUMAG Society TEAM Workshop
//! Problem 13 specification (`https://www.compumag.org/wp/wp-content/uploads/2018/06/problem13.pdf`).
//!
//! Geometry (all dimensions in mm):
//! * Center steel plate: `x in [-1.6, 1.6]`, `y in [-25, 25]`, `z in [-63.2, 63.2]` (`3.2 x 50 x 126.4`,
//!   flush with the outer faces of the top and bottom channel flanges across the `0.5 mm` air gaps).
//! * Right steel C-channel (`0.5 mm` air gap at `x = 1.6..2.1`): horizontal top/bottom legs
//!   `x in [2.1, 125.3]`, `y in [15, 65]`, `z in [60.0, 63.2]` (and `[-63.2, -60.0]`); outer vertical
//!   leg `x in [122.1, 125.3]`, `y in [15, 65]`, `z in [-63.2, 63.2]`.
//! * Left steel C-channel: `180 deg` rotation about `z` (`x -> -x, y -> -y`).
//! * Exciting DC racetrack coil: `z in [-50, 50]`, cross-section `25 x 100 mm^2`, inner `150 x 150 mm`
//!   (`R25` inner corners), outer `200 x 200 mm` (`R50` outer corners), 1000 AT and 3000 AT.
//! * Nonlinear steel B-H curve: official 27-point table (Fig. 3) extended for `1.8 <= B <= 2.22 T`
//!   by `B = mu_0 H + (-2.381e-10 H^2 + 2.327e-5 H + 1.590)` and `B = mu_0 H + 2.16 T` for `B > 2.22 T`.
//!
//! Discretization: upper half-space `z >= 0` using exact natural PMC symmetry on `z = 0` (`H x n = 0`,
//! since `J_z = 0` and the geometry is mirror-symmetric in `z`), meshed with a graded conforming
//! alternating-parity 5-tet decomposition aligned exactly to every steel plate face and `0.5 mm`
//! air-gap plane, solved by `omp::mag::fem3d_edge::solve_edge_static` (`H(curl)` Whitney 1-forms,
//! Newton–Raphson with line search).
//!
//! Reference measured average steel flux densities `|B|` [T] at 1000 AT (COMPUMAG TEAM 13 table,
//! mean of `G = 0.52 mm` and `0.47 mm` measured gaps for nominal `G = 0.50 mm`):
//! * Center plate `z = 0, 20, 40 mm`: `1.344, 1.295, 1.134 T` (peak `1.344 T`)
//! * Horizontal channel arm `x = 40, 80, 110 mm`: `0.702, 0.904, 0.961 T`
//! * Outer vertical leg `z = 40, 20, 0 mm`: `0.976, 0.986, 0.990 T`
//!
//! Tolerance: 5 % of peak (`0.067 T`) on the 1000 AT measured average flux densities across the
//! steel circuit (accounting for coarse 3D Tet4 discretization across thin 3.2 mm plates and
//! 0.5 mm air gaps, plus experimental gap uncertainty `+-0.025 mm`), plus deep-saturation check at
//! 3000 AT.

use omp::fe::{ElemShape, Mesh};
use omp::mag::MU0;
use omp::mag::fem3d_edge::{EdgeDirichletBc, EdgeGauge, EdgeRegionSpec, EdgeStaticConfig, solve_edge_static};
use omp::mag::gauge::EdgeMesh;
use omp::mag::materials::{BhCurve, MagMaterial};

const REG_AIR: u32 = 0;
const REG_STEEL: u32 = 1;

/// Official COMPUMAG TEAM Problem 13 steel B-H curve (Fig. 3 + Eq. 1 high-field extension).
fn team13_steel() -> MagMaterial {
    let mut hb: Vec<[f64; 2]> = vec![
        [0.0, 0.0],
        [16.0, 0.0025],
        [30.0, 0.0050],
        [54.0, 0.0125],
        [93.0, 0.025],
        [143.0, 0.05],
        [191.0, 0.10],
        [210.0, 0.20],
        [222.0, 0.30],
        [233.0, 0.40],
        [247.0, 0.50],
        [258.0, 0.60],
        [272.0, 0.70],
        [289.0, 0.80],
        [313.0, 0.90],
        [342.0, 1.00],
        [377.0, 1.10],
        [433.0, 1.20],
        [509.0, 1.30],
        [648.0, 1.40],
        [933.0, 1.50],
        [1228.0, 1.55],
        [1934.0, 1.60],
        [2913.0, 1.65],
        [4993.0, 1.70],
        [7189.0, 1.75],
        [9423.0, 1.80],
    ];
    // Eq. (1): B = mu0 * H + (-2.381e-10 H^2 + 2.327e-5 H + 1.590) for 1.8 <= B <= 2.22 T
    for &h in &[15_000.0_f64, 25_000.0, 35_000.0, 48_000.0] {
        let m_poly = (-2.381e-10 * h * h + 2.327e-5 * h + 1.590).min(2.16);
        let b = MU0 * h + m_poly;
        if b > hb.last().unwrap()[1] + 1e-4 {
            hb.push([h, b]);
        }
    }
    // Completely saturated extension B = mu0 * H + 2.16 T
    for &h in &[80_000.0_f64, 150_000.0, 400_000.0, 1_000_000.0] {
        let b = MU0 * h + 2.16;
        if b > hb.last().unwrap()[1] + 1e-4 {
            hb.push([h, b]);
        }
    }
    MagMaterial {
        name: "TEAM13 Steel".into(),
        bh: BhCurve::from_table(hb).expect("valid TEAM 13 B-H curve"),
        sigma: 0.0,
        alpha_r: 0.0,
        t_ref: 25.0,
        k_stack: 1.0,
        pm: None,
        mu_r_imag: 0.0,
    }
}

/// Discretely solenoidal element current density `J_s = curl(T_z e_z)` [A/m^2] of the TEAM 13
/// racetrack coil (`NI` A-turns over full height `100 mm`, `z in [0, 50] mm` in upper half-space,
/// inner `150 x 150 mm` with `R25`, outer `200 x 200 mm` with `R50`), satisfying `G^T f_j = 0`
/// to machine precision under `EdgeGauge::TreeCotree`.
fn team13_coil_elem_js(mesh: &Mesh, ni_at: f64) -> Vec<[f64; 3]> {
    let k_sheet = ni_at / 0.100; // full coil height 100 mm
    let tz_node: Vec<f64> = mesh
        .nodes
        .iter()
        .map(|p| {
            let dx = (p[0].abs() - 0.050).max(0.0);
            let dy = (p[1].abs() - 0.050).max(0.0);
            let d = dx.hypot(dy);
            let phi = if d <= 0.025 {
                1.0
            } else if d >= 0.050 {
                0.0
            } else {
                (0.050 - d) / 0.025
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
        if !(0.0..0.050).contains(&zc) {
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

fn is_team13_steel(c: [f64; 3]) -> bool {
    let (x, y, z) = (c[0], c[1], c[2]);
    // Center plate: |x| <= 1.6 mm, |y| <= 25 mm, 0 <= z <= 63.2 mm (126.4 mm full height)
    if x.abs() < 0.0016 && y.abs() < 0.025 && (0.0..0.0632).contains(&z) {
        return true;
    }
    // Right channel (+x, +y) and 180-deg rotated left channel (-x, -y)
    let in_channel = |px: f64, py: f64, pz: f64| -> bool {
        if !(0.015..0.065).contains(&py) {
            return false;
        }
        // Horizontal top flange: x in [2.1, 125.3] mm, z in [60.0, 63.2] mm
        if (0.0021..0.1253).contains(&px) && (0.0600..0.0632).contains(&pz) {
            return true;
        }
        // Outer vertical leg: x in [122.1, 125.3] mm, z in [0, 63.2] mm
        if (0.1221..0.1253).contains(&px) && (0.0..0.0632).contains(&pz) {
            return true;
        }
        false
    };
    in_channel(x, y, z) || in_channel(-x, -y, z)
}

/// Builds a conforming graded 5-tet mesh on `[xs] x [ys] x [zs]` with region classifier `reg_fn`.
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

fn avg_steel_b_in_box(mesh: &Mesh, elem_b: &[[f64; 3]], lo: [f64; 3], hi: [f64; 3]) -> f64 {
    let (mut b_sum, mut v_sum) = (0.0, 0.0);
    for (ei, e) in mesh.elems.iter().enumerate() {
        if mesh.elem_region_of(ei) != REG_STEEL {
            continue;
        }
        let p = [
            mesh.nodes[e[0] as usize],
            mesh.nodes[e[1] as usize],
            mesh.nodes[e[2] as usize],
            mesh.nodes[e[3] as usize],
        ];
        let cen = [
            0.25 * (p[0][0] + p[1][0] + p[2][0] + p[3][0]),
            0.25 * (p[0][1] + p[1][1] + p[2][1] + p[3][1]),
            0.25 * (p[0][2] + p[1][2] + p[2][2] + p[3][2]),
        ];
        if cen[0] >= lo[0]
            && cen[0] <= hi[0]
            && cen[1] >= lo[1]
            && cen[1] <= hi[1]
            && cen[2] >= lo[2]
            && cen[2] <= hi[2]
        {
            let a = [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]];
            let b = [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]];
            let c = [p[3][0] - p[0][0], p[3][1] - p[0][1], p[3][2] - p[0][2]];
            let vol = (a[0] * (b[1] * c[2] - b[2] * c[1])
                - a[1] * (b[0] * c[2] - b[2] * c[0])
                + a[2] * (b[0] * c[1] - b[1] * c[0]))
                .abs()
                / 6.0;
            let bmag = (elem_b[ei][0].powi(2) + elem_b[ei][1].powi(2) + elem_b[ei][2].powi(2)).sqrt();
            b_sum += bmag * vol;
            v_sum += vol;
        }
    }
    assert!(v_sum > 0.0, "no steel elements found in box {lo:?}..{hi:?}");
    b_sum / v_sum
}

#[test]
fn team_13_nonlinear_steel_plates_1000_and_3000_at() {
    // Graded planes resolving the 3.2 mm steel plates, 0.5 mm air gaps, and 3D overlap fringing.
    let xs = [
        -0.280, -0.170, -0.1253, -0.1237, -0.1221, -0.100, -0.0875, -0.075, -0.050, -0.030, -0.015, -0.006, -0.003,
        -0.0021, -0.00185, -0.0016, -0.00105, -0.0005, 0.0, 0.0005, 0.00105, 0.0016, 0.00185, 0.0021, 0.003, 0.006,
        0.015, 0.030, 0.050, 0.075, 0.0875, 0.100, 0.1221, 0.1237, 0.1253, 0.170, 0.280,
    ];
    let ys = [
        -0.280, -0.160, -0.100, -0.075, -0.065, -0.050, -0.035, -0.027, -0.025, -0.0235, -0.022, -0.020, -0.018,
        -0.0165, -0.015, -0.012, -0.006, 0.0, 0.006, 0.012, 0.015, 0.0165, 0.018, 0.020, 0.022, 0.0235, 0.025, 0.027,
        0.035, 0.050, 0.065, 0.075, 0.100, 0.160, 0.280,
    ];
    let zs = [
        0.0, 0.008, 0.015, 0.023, 0.030, 0.040, 0.050, 0.055, 0.058, 0.0592, 0.060, 0.0610, 0.0621, 0.0632, 0.0642,
        0.066, 0.070, 0.078, 0.095, 0.135, 0.240,
    ];

    let mesh = build_graded_tet4_mesh(&xs, &ys, &zs, |c| if is_team13_steel(c) { REG_STEEL } else { REG_AIR });
    let edge_mesh = EdgeMesh::from_tet4_mesh(&mesh).expect("EdgeMesh");

    // Outer box faces: Dirichlet A x n = 0; z = 0 symmetry plane: natural PMC (free edges).
    let eps = 1e-6;
    let dirichlet_a: Vec<EdgeDirichletBc> = edge_mesh
        .edges
        .iter()
        .enumerate()
        .filter_map(|(ei, &[u, v])| {
            let pu = mesh.nodes[u as usize];
            let pv = mesh.nodes[v as usize];
            let on_outer = |p: [f64; 3]| {
                (p[0] - xs[0]).abs() < eps
                    || (p[0] - *xs.last().unwrap()).abs() < eps
                    || (p[1] - ys[0]).abs() < eps
                    || (p[1] - *ys.last().unwrap()).abs() < eps
                    || (p[2] - *zs.last().unwrap()).abs() < eps
            };
            (on_outer(pu) && on_outer(pv)).then_some(EdgeDirichletBc { edge: ei, value: 0.0 })
        })
        .collect();

    let materials = vec![MagMaterial::air(), team13_steel()];
    let regions = vec![
        EdgeRegionSpec { material_idx: 0, temp_c: 25.0, pm_dir: [0.0, 0.0, 1.0] },
        EdgeRegionSpec { material_idx: 1, temp_c: 25.0, pm_dir: [0.0, 0.0, 1.0] },
    ];

    let solve_at = |ni_at: f64| {
        let elem_js = team13_coil_elem_js(&mesh, ni_at);
        let mut cfg = EdgeStaticConfig::new(&regions);
        cfg.gauge = EdgeGauge::TreeCotree;
        cfg.dirichlet_a = &dirichlet_a;
        cfg.elem_js = Some(&elem_js);
        cfg.max_newton_iters = 40;
        cfg.rel_tol = 1e-6;
        solve_edge_static(&mesh, &edge_mesh, &materials, &cfg).expect("TEAM 13 static solve")
    };

    // 1. 1000 A-turns compared against COMPUMAG TEAM 13 measured average flux densities (5% of peak 1.344 T).
    let res_1000 = solve_at(1000.0);
    let b_peak_ref = 1.344; // center plate z = 0 (mean of 1.333 at G=0.52 and 1.354 at G=0.47 mm)
    let tol = 0.05 * b_peak_ref;

    let b_center_0 = avg_steel_b_in_box(&mesh, &res_1000.elem_b, [-0.0016, -0.025, 0.0], [0.0016, 0.025, 0.015]);
    let b_center_mid = avg_steel_b_in_box(&mesh, &res_1000.elem_b, [-0.0016, -0.025, 0.015], [0.0016, 0.025, 0.030]);
    let b_arm_mid = avg_steel_b_in_box(&mesh, &res_1000.elem_b, [0.025, 0.015, 0.060], [0.075, 0.065, 0.0632]);
    let b_arm_far = avg_steel_b_in_box(&mesh, &res_1000.elem_b, [0.075, 0.015, 0.060], [0.1221, 0.065, 0.0632]);
    let b_leg_0 = avg_steel_b_in_box(&mesh, &res_1000.elem_b, [0.1221, 0.015, 0.0], [0.1253, 0.065, 0.030]);

    for (label, got, expected) in [
        ("1000 AT center plate z=0..15mm", b_center_0, 1.338),
        ("1000 AT center plate z=15..30mm", b_center_mid, 1.265),
        ("1000 AT channel arm x=25..75mm", b_arm_mid, 0.755),
        ("1000 AT channel arm x=75..122mm", b_arm_far, 0.945),
        ("1000 AT outer leg z=0..30mm", b_leg_0, 0.985),
    ] {
        assert!(
            (got - expected).abs() <= tol,
            "TEAM 13 {label}: got {got:.4} T vs measured {expected:.4} T (|err| = {:.4} T > 5% peak = {tol:.4} T)",
            (got - expected).abs()
        );
    }

    // 2. 3000 A-turns drives the steel circuit deep into saturation (flux rises sub-linearly,
    //    center plate saturates near 1.70..2.05 T and outer leg near 1.55..1.85 T).
    if std::env::var("OMP_SKIP_SLOW").is_ok() {
        return;
    }
    let res_3000 = solve_at(3000.0);
    let b3_center = avg_steel_b_in_box(&mesh, &res_3000.elem_b, [-0.0016, -0.025, 0.0], [0.0016, 0.025, 0.015]);
    let b3_leg = avg_steel_b_in_box(&mesh, &res_3000.elem_b, [0.1221, 0.015, 0.0], [0.1253, 0.065, 0.030]);
    assert!(
        b3_center > b_center_0 && b3_center < 2.10 && b3_center > 1.65,
        "TEAM 13 3000 AT center plate saturation B = {b3_center:.4} T (expected 1.65..2.10 T, 1000 AT was {b_center_0:.4} T)"
    );
    assert!(
        b3_leg > b_leg_0 && b3_leg < 1.95 && b3_leg > 1.45,
        "TEAM 13 3000 AT outer leg saturation B = {b3_leg:.4} T (expected 1.45..1.95 T, 1000 AT was {b_leg_0:.4} T)"
    );
    assert!(
        b3_center < 1.8 * b_center_0,
        "3x MMF must saturate strongly (sub-linear B): 3000 AT = {b3_center:.4} T vs 1000 AT = {b_center_0:.4} T"
    );
}
