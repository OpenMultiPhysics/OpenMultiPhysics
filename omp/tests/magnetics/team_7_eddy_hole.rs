//! COMPUMAG TEAM Workshop Problem 7: 3D time-harmonic eddy currents in an asymmetrical aluminum
//! conductor plate with an eccentric square hole at 50 Hz and 200 Hz.
//!
//! Reference: K. Fujiwara & T. Nakata, "Results for benchmark problem 7 (asymmetrical conductor
//! with a hole)," *COMPEL* 9(3), 137–154 (1990); International COMPUMAG Society TEAM Workshop
//! Problem 7 specification (`https://www.compumag.org/wp/wp-content/uploads/2018/06/problem7.pdf`).
//!
//! Geometry (all dimensions in mm):
//! * Aluminum plate: `x in [0, 294]`, `y in [0, 294]`, `z in [0, 19]`, `sigma = 3.526e7 S/m`,
//!   `mu_r = 1.0`, with a through-thickness square hole at `x in [18, 126]`, `y in [18, 126]`.
//! * Stranded racetrack exciting coil above the plate: `x in [94, 294]`, `y in [0, 200]`,
//!   `z in [49, 149]` (outer `200 x 200 mm` with `R50` corners, inner `150 x 150 mm` with `R25`
//!   corners, `25 x 100 mm` winding cross section, `2742 A-turns` peak sinusoidal excitation).
//! * Skin depth in aluminum: `delta = 12.0 mm` at 50 Hz, `6.0 mm` at 200 Hz.
//!
//! Published COMPUMAG TEAM 7 experimental reference lines:
//! * Line A1–B1 (`y = 72 mm, z = 34 mm` above plate), real (in-phase) component `Re(B_z)` [mT]:
//!   peak at `x = 126 mm` is `7.827 mT` (50 Hz) and `7.554 mT` (200 Hz); negative return field
//!   over the hole at `x = 36 mm` is `-2.252 mT` (50 Hz) and `-2.372 mT` (200 Hz).
//! * Line A3–B3 (`y = 72 mm, z = 19 mm`, top surface of plate), signed peak eddy current density
//!   `sign(Re(J_y)) * |J_y| = ±sqrt(J_y(wt=0)^2 + J_y(wt=90)^2)` [MA/m^2] (COMPUMAG Problem 7 Table 3):
//!   peak at the hole edge `x = 126 mm` is `1.879 MA/m^2` (50 Hz) and `4.770 MA/m^2`
//!   (200 Hz), reversing to `-1.597` / `-3.479 MA/m^2` at the outer edge `x = 288 mm`.
//!
//! Discretization: graded conforming 5-tet mesh aligned to plate faces, eccentric hole walls,
//! coil faces, and measurement planes (6 layers through the 19 mm plate thickness with a 1.2 mm
//! top skin layer), solved by `omp::mag::fem3d_edge::solve_edge_harmonic` (complex 3D `A-V` edge elements).
//!
//! Tolerance: `B_z` along line A1-B1 (sampled in air `z >= 19 mm` above the plate and hole) within an absolute
//! 0.65 mT at every tabulated point and 50 / 200 Hz (observed errors up to 0.44 mT as field offsets of both signs;
//! the previous bound was 10 % of the peak, 0.78 mT), with the sign of the return field checked for
//! `|B_z| >= 1.5 mT`; peak eddy current density `|J_y|` within 15 % of each point's own value (observed -10 % to
//! +6 %; sampled in the top skin layer `z >= 17.8 mm` within `r = 8 mm` of `(x, 72, 19) mm` to limit Tet4 centroid
//! averaging across the 6 mm skin depth at 200 Hz), compared as `|J_y|` plus a separate sign test on `Re(J_y)`.
//! The tabulated `B_z` points are a subset of the 17-point line `x = 0..288 mm` (step 18 mm): `x = 0, 90, 198, 234,
//! 288 mm` are missing because the specification prints only empty result tables (the measured values are in the
//! cited 1990 results paper, which is not openly readable), so they cannot be added from an open source. Every
//! compared value is recorded with `OMP-MEASURE` (`t7_bz_*`, `t7_jy_*`) before its assertion.

use num_complex::Complex64;
use omp::fe::{ElemShape, Mesh};
use omp::mag::fem3d_edge::{
    EdgeDirichletComplexBc, EdgeGauge, EdgeHarmonicConfig, EdgeRegionSpec, solve_edge_harmonic,
};
use omp::mag::gauge::EdgeMesh;
use omp::mag::materials::{BhCurve, MagMaterial};

const REG_AIR: u32 = 0;
const REG_PLATE: u32 = 1;
const NI_PEAK: f64 = 2742.0;

/// Official COMPUMAG TEAM 7 measured `Re(B_z)` [mT] along line A1–B1 (`y = 72 mm, z = 34 mm`):
/// `(x_mm, bz_50hz_mt, bz_200hz_mt)`.
const TEAM7_BZ_LINE: &[(f64, f64, f64)] = &[
    (18.0, -1.810, -1.850),
    (36.0, -2.252, -2.372),
    (54.0, -2.058, -2.165),
    (72.0, -1.597, -1.613),
    (108.0, 4.368, 4.441),
    (126.0, 7.827, 7.554),
    (144.0, 7.265, 6.356),
    (162.0, 6.207, 5.335),
    (180.0, 5.546, 4.890),
    (216.0, 5.514, 4.845),
    (252.0, 6.058, 5.372),
    (270.0, 5.371, 4.629),
];

/// Official COMPUMAG TEAM 7 measured signed peak `sign(Re(J_y)) * |J_y|` [MA/m^2] at top surface
/// (`y = 72 mm, z = 19 mm`, Table 3): `(x_mm, jy_50hz_ma_m2, jy_200hz_ma_m2)`.
const TEAM7_JY_KEY: &[(f64, f64, f64)] = &[
    (126.0, 1.879, 4.770),
    (144.0, 0.939, 1.652),
    (252.0, -0.698, -1.608),
    (288.0, -1.597, -3.479),
];

fn team7_aluminum() -> MagMaterial {
    MagMaterial {
        name: "TEAM7 Aluminum".into(),
        bh: BhCurve::linear(1.0),
        sigma: 3.526e7,
        alpha_r: 0.0,
        t_ref: 25.0,
        k_stack: 1.0,
        pm: None,
        mu_r_imag: 0.0,
    }
}

/// Racetrack coil electric vector potential `T_z(x, y)` [A/m] (`J_s = curl(T_z e_z)`) for the
/// TEAM 7 exciting coil centered at `(194, 100) mm`, `z in [49, 149] mm`, inner `150 x 150 mm`
/// (`R25`), outer `200 x 200 mm` (`R50`), CCW viewed from `+z` so `B_z > 0` inside the coil.
/// Evaluating `J_s = (dT_z/dy, -dT_z/dx, 0)` from nodal `T_z` on each Tet4 inside `z in [49, 149] mm`
/// is discretely divergence-free (`G^T f_j = 0` to machine precision), preventing spurious
/// spanning-tree return currents under `EdgeGauge::TreeCotree`.
fn team7_coil_elem_js(mesh: &Mesh) -> Vec<[f64; 3]> {
    let k_sheet = NI_PEAK / 0.100; // 2742 A-turns / 100 mm coil height
    let tz_node: Vec<f64> = mesh
        .nodes
        .iter()
        .map(|p| {
            let lx = p[0] - 0.194;
            let ly = p[1] - 0.100;
            let dx = (lx.abs() - 0.050).max(0.0);
            let dy = (ly.abs() - 0.050).max(0.0);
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
        if !(0.049..0.149).contains(&zc) {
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

fn team7_region(c: [f64; 3]) -> u32 {
    let (x, y, z) = (c[0], c[1], c[2]);
    if (0.0..0.294).contains(&x) && (0.0..0.294).contains(&y) && (0.0..0.019).contains(&z) {
        // Eccentric square through-hole: x, y in [18, 126] mm
        if (0.018..0.126).contains(&x) && (0.018..0.126).contains(&y) {
            REG_AIR
        } else {
            REG_PLATE
        }
    } else {
        REG_AIR
    }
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

fn elem_centroid(mesh: &Mesh, ei: usize) -> [f64; 3] {
    let e = &mesh.elems[ei];
    let mut c = [0.0; 3];
    for &nd in &e[..4] {
        let p = mesh.nodes[nd as usize];
        c[0] += 0.25 * p[0];
        c[1] += 0.25 * p[1];
        c[2] += 0.25 * p[2];
    }
    c
}

/// Inverse-distance weighted interpolation of complex element field `field[ei][comp]` at `pt`
/// restricted to elements in region `reg_filter` with `centroid.z >= z_min` within radius `r_search`.
fn sample_complex_field(
    mesh: &Mesh,
    centroids: &[[f64; 3]],
    field: &[[Complex64; 3]],
    reg_filter: u32,
    pt: [f64; 3],
    comp: usize,
    r_search: f64,
    z_min: f64,
) -> Complex64 {
    let (mut acc, mut w_sum) = (Complex64::new(0.0, 0.0), 0.0);
    for (ei, &cen) in centroids.iter().enumerate() {
        if mesh.elem_region_of(ei) != reg_filter || cen[2] < z_min {
            continue;
        }
        let d2 = (cen[0] - pt[0]).powi(2) + (cen[1] - pt[1]).powi(2) + (cen[2] - pt[2]).powi(2);
        if d2 <= r_search * r_search {
            let w = 1.0 / (d2 + 1e-8);
            acc += field[ei][comp] * w;
            w_sum += w;
        }
    }
    assert!(w_sum > 0.0, "no elements of region {reg_filter} near {pt:?} with z >= {z_min}");
    acc / w_sum
}

#[test]
fn team_7_asymmetric_conductor_with_hole_50hz_and_200hz() {
    // Graded planes aligning x = 108 mm probe, eccentric hole walls, outer edge, and 1.2 mm top skin layer.
    let xs = [
        -0.220, -0.080, 0.0, 0.018, 0.036, 0.054, 0.072, 0.094, 0.108, 0.119, 0.126, 0.1285, 0.134, 0.144, 0.153,
        0.162, 0.180, 0.216, 0.252, 0.270, 0.284, 0.288, 0.294, 0.360, 0.500,
    ];
    let ys = [
        -0.220, -0.080, 0.0, 0.018, 0.025, 0.054, 0.066, 0.072, 0.078, 0.090, 0.108, 0.126, 0.150, 0.175, 0.200,
        0.247, 0.294, 0.360, 0.500,
    ];
    let zs = [
        -0.220, -0.080, 0.0, 0.004, 0.009, 0.013, 0.016, 0.0178, 0.019, 0.0265, 0.034, 0.0415, 0.049, 0.099, 0.149,
        0.230, 0.380,
    ];

    let mesh = build_graded_tet4_mesh(&xs, &ys, &zs, team7_region);
    let edge_mesh = EdgeMesh::from_tet4_mesh(&mesh).expect("EdgeMesh");
    let centroids: Vec<[f64; 3]> = (0..mesh.elems.len()).map(|ei| elem_centroid(&mesh, ei)).collect();
    let elem_js = team7_coil_elem_js(&mesh);

    let dirichlet_a: Vec<EdgeDirichletComplexBc> = edge_mesh
        .boundary_edges
        .iter()
        .enumerate()
        .filter_map(|(ei, &is_bnd)| {
            is_bnd.then_some(EdgeDirichletComplexBc { edge: ei, value: Complex64::new(0.0, 0.0) })
        })
        .collect();

    let materials = vec![MagMaterial::air(), team7_aluminum()];
    let regions = vec![
        EdgeRegionSpec { material_idx: 0, temp_c: 25.0, pm_dir: [0.0, 0.0, 1.0] },
        EdgeRegionSpec { material_idx: 1, temp_c: 25.0, pm_dir: [0.0, 0.0, 1.0] },
    ];

    let freqs: &[(f64, usize)] = if crate::common::skip_if_slow("200 Hz column") {
        &[(50.0, 0)]
    } else {
        &[(50.0, 0), (200.0, 1)]
    };

    for &(freq_hz, col) in freqs {
        let mut cfg = EdgeHarmonicConfig::new(freq_hz, &regions);
        cfg.gauge = EdgeGauge::TreeCotree;
        cfg.dirichlet_a = &dirichlet_a;
        cfg.elem_js_real = Some(&elem_js);
        cfg.ground_unpinned_conductors = true;

        let res = solve_edge_harmonic(&mesh, &edge_mesh, &materials, &cfg).expect("TEAM 7 harmonic solve");
        assert!(res.total_eddy_loss > 0.0 && res.total_eddy_loss.is_finite(), "TEAM 7 {freq_hz} Hz eddy loss");

        // 1. Line A1-B1: Re(B_z(x, 72 mm, 34 mm)) [mT] against the measured line. Observed errors are field offsets of
        // up to 0.44 mT (-0.30 .. -0.44 mT on the far side x >= 144 mm, +0.3 .. +0.4 mT at x = 108 mm, -0.2 .. -0.4 mT
        // over the hole), so the tolerance is absolute: 0.65 mT (1.5x the largest observed, below the previous
        // 10 % of peak = 0.78 / 0.76 mT), and the sign of the return field (|ref| >= 1.5 mT) must agree.
        let bz_tol = 0.65;
        for &(x_mm, b50, b200) in TEAM7_BZ_LINE {
            let b_ref = if col == 0 { b50 } else { b200 };
            // Restrict B_z sampling to air above the plate (z >= 19 mm) so elements inside the hole do not bias x = 108..126 mm.
            let bz =
                sample_complex_field(&mesh, &centroids, &res.elem_b, REG_AIR, [x_mm * 1e-3, 0.072, 0.034], 2, 0.020, 0.019);
            let bz_mt = bz.re * 1e3;
            crate::common::measure(&format!("t7_bz_{freq_hz:.0}hz_x{x_mm:.0}"), bz_mt, b_ref);
            assert!(
                (bz_mt - b_ref).abs() <= bz_tol,
                "TEAM 7 {freq_hz} Hz B_z({x_mm:.0},72,34 mm) = {bz_mt:.3} mT vs measured {b_ref:.3} mT (|err| = {:.3} > {bz_tol} mT)",
                (bz_mt - b_ref).abs()
            );
            if b_ref.abs() >= 1.5 {
                assert!(
                    bz_mt.signum() == b_ref.signum(),
                    "TEAM 7 {freq_hz} Hz B_z({x_mm:.0} mm) sign: {bz_mt:.3} vs {b_ref:.3} mT"
                );
            }
        }

        // 2. Top plate surface: Re(J_y) sign and peak |J_y| [MA/m^2] at (x, 72 mm, 19 mm) vs Table 3.
        for &(x_mm, j50, j200) in TEAM7_JY_KEY {
            let j_ref = if col == 0 { j50 } else { j200 };
            let jy = sample_complex_field(
                &mesh,
                &centroids,
                &res.elem_je,
                REG_PLATE,
                [x_mm * 1e-3, 0.072, 0.019],
                1,
                0.008,
                0.0178,
            );
            let jy_re_ma = jy.re * 1e-6;
            let jy_mag_ma = jy.norm() * 1e-6;
            crate::common::measure(&format!("t7_jy_{freq_hz:.0}hz_x{x_mm:.0}"), jy_mag_ma * j_ref.signum(), j_ref);
            assert!(
                jy_re_ma.signum() == j_ref.signum(),
                "TEAM 7 {freq_hz} Hz J_y({x_mm:.0} mm) wrong sign: {jy_re_ma:.3} vs {j_ref:.3} MA/m^2"
            );
            // Per-point relative tolerance 15 % of |J_y| (observed -10.1 .. +6.2 %, largest at the 200 Hz edge value,
            // where the 6 mm skin depth is resolved by a 1.2 mm top layer of Tet4 centroids); 15 % of the peak is the
            // previous bound, so no point is looser than before.
            let jy_tol = 0.15 * j_ref.abs();
            assert!(
                (jy_mag_ma - j_ref.abs()).abs() <= jy_tol,
                "TEAM 7 {freq_hz} Hz |J_y|({x_mm:.0},72,19 mm) = {jy_mag_ma:.3} MA/m^2 vs measured {:.3} MA/m^2 (> 15 %)",
                j_ref.abs()
            );
        }
    }
}
