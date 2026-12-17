//! Cross-solver comparison of 2D and 3D multi-material steady thermal-bridge conduction against
//! COMSOL Multiphysics 6.4 public computed outputs:
//!
//! 1. **2D four-material composite wall (`heat.thermal_bridge_2d_composite_structure`)**:
//!    - Width 0.5 m, total height 47.5 mm; concrete (1.15 W/(m·K)), wood (0.12), insulation (0.029),
//!      and a 1.5 mm aluminum sheet/flange (230 W/(m·K)); bottom Robin convection (20 °C, R = 0.11
//!      m²·K/W), top Robin convection (0 °C, R = 0.06 m²·K/W), adiabatic sides.
//!    - Solved on two interface-conforming triangular meshes with P2 Lagrange elements; checked
//!      against COMSOL 6.4's computed inward heat flux (9.49281 W/m) and nine point temperatures,
//!      plus global flux balance (top + bottom = 0).
//! 2. **3D corner wall between two floors (`heat.thermal_bridge_3d_two_floors`)**:
//!    - Five materials (interior wall 0.7, insulation 0.04, exterior wall 1.0, horizontal balcony
//!      slab 2.5, floor screed 1.0 W/(m·K)) and three convective zones (alpha 20 °C, beta 15 °C,
//!      gamma 0 °C).
//!    - Solved on two interface-conforming tetrahedral meshes; checked against COMSOL 6.4's
//!      computed minimum surface temperatures on alpha (11.314 °C) and beta (11.099 °C), and total
//!      zone heat flows (46.19, 13.93, and −60.12 W).
//! 3. **3D iron bar penetrating an insulation slab (`heat.thermal_bridge_3d_iron_bar`)**:
//!    - 1 m × 0.2 m × 1 m insulation (k = 0.1 W/(m·K)) penetrated by a centered 0.1 m × 0.6 m ×
//!      0.05 m iron bar (k = 50 W/(m·K)); convective surfaces at 1 °C (internal, y >= 0.2 m) and
//!      0 °C (external, y = 0) with R = 0.10 m²·K/W.
//!    - Exploits quarter symmetry in x and z on two interface-conforming tetrahedral meshes; checked
//!      against COMSOL 6.4's computed external peak temperature (0.801 °C) and heat flow (0.542 W).
//!
//! Reference provenance (computed solver outputs only; no copyrighted standard tables included):
//! - Solver: COMSOL Multiphysics 6.4.
//! - 2D composite structure: https://doc.comsol.com/6.4/doc/com.comsol.help.models.heat.thermal_bridge_2d_composite_structure/models.heat.thermal_bridge_2d_composite_structure.pdf
//!   (gallery https://www.comsol.com/model/12571)
//! - 3D two floors: https://doc.comsol.com/6.4/doc/com.comsol.help.models.heat.thermal_bridge_3d_two_floors/models.heat.thermal_bridge_3d_two_floors.pdf
//!   (gallery https://www.comsol.com/model/12573)
//! - 3D iron bar: https://doc.comsol.com/6.4/doc/com.comsol.help.models.heat.thermal_bridge_3d_iron_bar/models.heat.thermal_bridge_3d_iron_bar.pdf
//!   (gallery https://www.comsol.com/model/12575)
//! - Date read: 2026-12-17.
//! - Published performance metrics: recorded in `data/thermal_bridges.json` (informational only;
//!   never asserted on).

use crate::common::*;
use omp::pde::assembly::{assemble_scalar, eval_in_cell, facet_rule, point_value};
use omp::pde::mesh::SimplexMesh;
use omp::pde::space::{Space, SpaceKind};
use omp::pde::weakform::{Bc, Coef, ScalarPde};
use serde::Deserialize;

#[derive(Deserialize)]
struct ProbeTemp {
    x_m: f64,
    y_m: f64,
    temp_c: f64,
}

#[derive(Deserialize)]
struct Case2dComputed {
    heat_flux_w_m: f64,
    probe_temperatures_c: Vec<ProbeTemp>,
}

#[derive(Deserialize)]
struct Case2dRef {
    comsol_computed: Case2dComputed,
}

#[derive(Deserialize)]
struct TwoFloorsComputed {
    min_temp_alpha_c: f64,
    min_temp_beta_c: f64,
    heat_flow_alpha_w: f64,
    heat_flow_beta_w: f64,
    heat_flow_gamma_w: f64,
}

#[derive(Deserialize)]
struct TwoFloorsRef {
    comsol_computed: TwoFloorsComputed,
}

#[derive(Deserialize)]
struct IronBarComputed {
    max_temp_external_c: f64,
    heat_flow_w: f64,
}

#[derive(Deserialize)]
struct IronBarRef {
    comsol_computed: IronBarComputed,
}

#[derive(Deserialize)]
struct ThermalBridgeCases {
    comsol_thermal_bridge_2d_composite_structure: Case2dRef,
    comsol_thermal_bridge_3d_two_floors: TwoFloorsRef,
    comsol_thermal_bridge_3d_iron_bar: IronBarRef,
}

#[derive(Deserialize)]
struct ThermalBridgeDataset {
    cases: ThermalBridgeCases,
}

fn load_dataset() -> ThermalBridgeDataset {
    serde_json::from_str(include_str!("data/thermal_bridges.json"))
        .expect("parse data/thermal_bridges.json")
}

/// Builds a 1D coordinate array spanning consecutive intervals `(x_end, n_sub)` starting at `x0`.
fn piecewise_grid(x0: f64, segs: &[(f64, usize)]) -> Vec<f64> {
    let mut xs = vec![x0];
    let mut cur = x0;
    for &(end, n) in segs {
        for k in 1..=n {
            xs.push(cur + (end - cur) * (k as f64 / n as f64));
        }
        cur = end;
    }
    xs
}

/// Splits a hexahedron `[v000, v100, v110, v010, v001, v101, v111, v011]` into 6 conforming
/// tetrahedra along the main diagonal `v000 -> v111`.
fn hex_to_6tets(v: [u32; 8]) -> [[u32; 4]; 6] {
    [
        [v[0], v[1], v[2], v[6]],
        [v[0], v[2], v[3], v[6]],
        [v[0], v[3], v[7], v[6]],
        [v[0], v[7], v[4], v[6]],
        [v[0], v[4], v[5], v[6]],
        [v[0], v[5], v[1], v[6]],
    ]
}

/// Builds a conforming 3D tetrahedral mesh on active cells of a rectilinear grid `(xs, ys, zs)`,
/// where `region_of(cx, cy, cz)` returns `Some(region_id)` for solid cells and `None` for void.
fn rectilinear_tets(
    xs: &[f64],
    ys: &[f64],
    zs: &[f64],
    region_of: impl Fn(f64, f64, f64) -> Option<u32>,
) -> SimplexMesh {
    let (nx, ny, nz) = (xs.len(), ys.len(), zs.len());
    let mut node_map = vec![u32::MAX; nx * ny * nz];
    let mut nodes = Vec::new();
    let mut cells = Vec::new();
    let mut regions = Vec::new();

    let idx = |i: usize, j: usize, k: usize| (k * ny + j) * nx + i;
    let mut get_node = |i: usize, j: usize, k: usize| -> u32 {
        let g = idx(i, j, k);
        if node_map[g] == u32::MAX {
            let id = nodes.len() as u32;
            nodes.push([xs[i], ys[j], zs[k]]);
            node_map[g] = id;
        }
        node_map[g]
    };

    for k in 0..nz - 1 {
        let cz = 0.5 * (zs[k] + zs[k + 1]);
        for j in 0..ny - 1 {
            let cy = 0.5 * (ys[j] + ys[j + 1]);
            for i in 0..nx - 1 {
                let cx = 0.5 * (xs[i] + xs[i + 1]);
                if let Some(reg) = region_of(cx, cy, cz) {
                    let v = [
                        get_node(i, j, k),
                        get_node(i + 1, j, k),
                        get_node(i + 1, j + 1, k),
                        get_node(i, j + 1, k),
                        get_node(i, j, k + 1),
                        get_node(i + 1, j, k + 1),
                        get_node(i + 1, j + 1, k + 1),
                        get_node(i, j + 1, k + 1),
                    ];
                    for tet in hex_to_6tets(v) {
                        cells.push(tet);
                        regions.push(reg);
                    }
                }
            }
        }
    }
    SimplexMesh::new(3, nodes, cells, regions).expect("build 3D rectilinear tet mesh")
}

/// Exact Galerkin convective boundary inflow `∫_{Γ_tag} h (T_inf - T_h) dΓ` per Robin boundary tag
/// using the same facet quadrature rule as `assemble_scalar`. Unlike `boundary_inflow` (which splits
/// corner nodal residuals equally onto adjacent adiabatic facets), this integrates only active Robin
/// facets and satisfies discrete conservation `Σ Q_tag = 0` to machine precision.
fn robin_inflow(mesh: &SimplexMesh, space: &Space, u: &[f64], robin: &[(u32, f64, f64)]) -> Vec<f64> {
    let ntag = mesh.bnd.iter().map(|b| b.tag as usize + 1).max().unwrap_or(0).max(mesh.tag_names.len());
    let mut flux = vec![0.0; ntag];
    let frule = facet_rule(mesh, 2 * space.kind.order() + 2);
    let rv = mesh.ref_vertices();
    for b in &mesh.bnd {
        let Some(&(_, h, u_inf)) = robin.iter().find(|&&(tag, _, _)| tag == b.tag) else {
            continue;
        };
        let c = b.cell as usize;
        let lv = mesh.facet_local(b.local as usize);
        let v0 = rv[lv[0]];
        let e1 = [rv[lv[1]][0] - v0[0], rv[lv[1]][1] - v0[1], rv[lv[1]][2] - v0[2]];
        let e2 = if lv.len() > 2 {
            [rv[lv[2]][0] - v0[0], rv[lv[2]][1] - v0[1], rv[lv[2]][2] - v0[2]]
        } else {
            [0.0; 3]
        };
        for (&s, &wq) in frule.pts.iter().zip(&frule.w) {
            let xi = [
                v0[0] + s[0] * e1[0] + s[1] * e2[0],
                v0[1] + s[0] * e1[1] + s[1] * e2[1],
                v0[2] + s[0] * e1[2] + s[1] * e2[2],
            ];
            let (t_val, _, map) = eval_in_cell(mesh, space, u, c, xi);
            let a = map.push(e1);
            let jac = if mesh.dim == 2 {
                (a[0] * a[0] + a[1] * a[1]).sqrt()
            } else {
                let bb = map.push(e2);
                let cr = [a[1] * bb[2] - a[2] * bb[1], a[2] * bb[0] - a[0] * bb[2], a[0] * bb[1] - a[1] * bb[0]];
                (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt()
            };
            flux[b.tag as usize] += wq * jac * h * (u_inf - t_val);
        }
    }
    flux
}

#[test]
fn thermal_bridge_2d_composite_structure_agrees_with_comsol() {
    let data = load_dataset();
    let ref2d = &data.cases.comsol_thermal_bridge_2d_composite_structure.comsol_computed;

    let solve_2d = |scale: usize| -> (f64, f64, Vec<f64>) {
        // Coordinates aligned exactly with all 4 material interfaces:
        // x: 0, 1.5 mm (Al stem), 15 mm (wood/Al flange), 500 mm (right edge)
        // y: 0, 1.5 mm (Al bottom), 35 mm (Al flange bottom), 36.5 mm (Al top / wood bottom),
        //    41.5 mm (wood/insulation top), 47.5 mm (concrete top)
        let xs = piecewise_grid(
            0.0,
            &[(0.0015, scale), (0.015, 3 * scale), (0.06, 4 * scale), (0.5, 8 * scale)],
        );
        let ys = piecewise_grid(
            0.0,
            &[
                (0.0015, scale),
                (0.035, 6 * scale),
                (0.0365, scale),
                (0.0415, 2 * scale),
                (0.0475, 2 * scale),
            ],
        );
        let (nx, ny) = (xs.len(), ys.len());
        let mut nodes = Vec::with_capacity(nx * ny);
        for &y in &ys {
            for &x in &xs {
                nodes.push([x, y, 0.0]);
            }
        }
        let mut cells = Vec::with_capacity(2 * (nx - 1) * (ny - 1));
        let mut regions = Vec::with_capacity(2 * (nx - 1) * (ny - 1));
        // Region conductivities: 0 = concrete (1.15), 1 = wood (0.12), 2 = insulation (0.029), 3 = aluminum (230.0)
        for j in 0..ny - 1 {
            let cy = 0.5 * (ys[j] + ys[j + 1]);
            for i in 0..nx - 1 {
                let cx = 0.5 * (xs[i] + xs[i + 1]);
                let reg = if cy > 0.0415 {
                    0
                } else if cy > 0.0365 {
                    if cx < 0.015 { 1 } else { 2 }
                } else if cy < 0.0015 || cx < 0.0015 || (cx < 0.015 && cy > 0.035) {
                    3
                } else {
                    2
                };
                let n00 = (j * nx + i) as u32;
                let n10 = (j * nx + i + 1) as u32;
                let n11 = ((j + 1) * nx + i + 1) as u32;
                let n01 = ((j + 1) * nx + i) as u32;
                cells.push([n00, n10, n11, 0]);
                cells.push([n00, n11, n01, 0]);
                regions.push(reg);
                regions.push(reg);
            }
        }
        let mut mesh = SimplexMesh::new(2, nodes, cells, regions).unwrap();
        // Tags: 0 = bottom (hot interior), 1 = top (cold exterior), 2 = adiabatic sides
        mesh.tag_boundary(vec!["bottom".into(), "top".into(), "adiabatic".into()], |c, _| {
            if c[1] < 1e-9 {
                0
            } else if (c[1] - 0.0475).abs() < 1e-9 {
                1
            } else {
                2
            }
        });
        let sp = Space::new(&mesh, SpaceKind::P2);
        let pde = ScalarPde::<f64>::poisson(Coef::Region(vec![1.15, 0.12, 0.029, 230.0]), Coef::zero())
            .with_bc(0, Bc::Robin { q: Coef::constant(1.0 / 0.11), u_inf: Coef::constant(20.0) })
            .with_bc(1, Bc::Robin { q: Coef::constant(1.0 / 0.06), u_inf: Coef::constant(0.0) });
        let sys = assemble_scalar(&mesh, &sp, &pde, 0.0, false).unwrap();
        let u = sys.solve().unwrap();
        let flux = robin_inflow(&mesh, &sp, &u, &[(0, 1.0 / 0.11, 20.0), (1, 1.0 / 0.06, 0.0)]);
        let probes: Vec<f64> = ref2d
            .probe_temperatures_c
            .iter()
            .map(|pt| point_value(&mesh, &sp, &u, [pt.x_m, pt.y_m, 0.0]).unwrap())
            .collect();
        (flux[0], flux[1], probes)
    };

    let (q_in_c, _q_out_c, probes_c) = solve_2d(1);
    let (q_in_f, q_out_f, probes_f) = solve_2d(2);

    let max_probe_diff_comsol = probes_f
        .iter()
        .zip(&ref2d.probe_temperatures_c)
        .map(|(&got, pt)| (got - pt.temp_c).abs())
        .fold(0.0_f64, f64::max);
    let max_probe_grid_diff = probes_f
        .iter()
        .zip(&probes_c)
        .map(|(&f, &c)| (f - c).abs())
        .fold(0.0_f64, f64::max);

    println!(
        "COMSOL 2D thermal bridge: Q_in coarse={q_in_c:.5} fine={q_in_f:.5} W/m \
         (agrees with COMSOL {:.5} W/m within {:.3}%), balance={:.2e} W/m, \
         max probe diff vs COMSOL={max_probe_diff_comsol:.4} C (mesh diff={max_probe_grid_diff:.4} C)",
        ref2d.heat_flux_w_m,
        100.0 * rel(q_in_f, ref2d.heat_flux_w_m),
        (q_in_f + q_out_f).abs(),
    );

    // P2 elements on interface-conforming mesh converge rapidly; 0.3% flux and 0.06 C temperature
    // cover both codes' discretization around the thin 1.5 mm aluminum re-entrant corner.
    assert!(
        rel(q_in_f, ref2d.heat_flux_w_m) < 0.003,
        "2D thermal bridge flux {q_in_f:.5} vs COMSOL {:.5} W/m",
        ref2d.heat_flux_w_m
    );
    assert!(
        (q_in_f + q_out_f).abs() < 1e-6,
        "2D thermal bridge energy balance: in={q_in_f:.6}, out={q_out_f:.6}"
    );
    assert!((q_in_f - q_in_c).abs() < 0.05, "2D mesh convergence: coarse={q_in_c:.5}, fine={q_in_f:.5}");
    for (pt, &got) in ref2d.probe_temperatures_c.iter().zip(&probes_f) {
        assert!(
            (got - pt.temp_c).abs() < 0.06,
            "2D probe ({:.1}, {:.1}) mm: got {got:.3} C vs COMSOL {:.2} C",
            pt.x_m * 1e3,
            pt.y_m * 1e3,
            pt.temp_c
        );
    }
}

#[test]
fn thermal_bridge_3d_iron_bar_agrees_with_comsol() {
    let data = load_dataset();
    let ref_bar = &data.cases.comsol_thermal_bridge_3d_iron_bar.comsol_computed;

    let solve_bar = |scale: usize| -> (f64, f64, f64) {
        // Quarter symmetry: x in [0.5, 1.0], y in [0.0, 0.6], z in [0.5, 1.0]
        // Insulation: y in [0.0, 0.2], all x, z (k = 0.1)
        // Iron bar:   x in [0.5, 0.55], y in [0.0, 0.6], z in [0.5, 0.525] (k = 50.0)
        let xs = piecewise_grid(0.5, &[(0.55, 2 * scale), (0.65, 2 * scale), (1.0, 3 * scale)]);
        let ys = piecewise_grid(0.0, &[(0.2, 4 * scale), (0.6, 4 * scale)]);
        let zs = piecewise_grid(0.5, &[(0.525, 2 * scale), (0.625, 2 * scale), (1.0, 3 * scale)]);

        let mut mesh = rectilinear_tets(&xs, &ys, &zs, |cx, cy, cz| {
            let in_bar = cx < 0.55 && cz < 0.525;
            if in_bar {
                Some(1)
            } else if cy < 0.2 {
                Some(0)
            } else {
                None
            }
        });
        // Tags: 0 = external (y = 0, T = 0 C), 1 = internal (y = 0.2 on insulation, and exposed
        // protruding bar surfaces for y >= 0.2 excluding symmetry planes x = 0.5, z = 0.5),
        // 2 = adiabatic (symmetry planes x = 0.5, z = 0.5 and outer cut planes x = 1.0, z = 1.0).
        mesh.tag_boundary(vec!["external".into(), "internal".into(), "adiabatic".into()], |c, n| {
            if c[1] < 1e-9 {
                0
            } else if c[0] < 0.5 + 1e-9 || c[2] < 0.5 + 1e-9 || c[0] > 1.0 - 1e-9 || c[2] > 1.0 - 1e-9 {
                2
            } else if c[1] >= 0.2 - 1e-9 || n[1] > 0.5 {
                1
            } else {
                2
            }
        });
        let sp = Space::new(&mesh, SpaceKind::P2);
        let pde = ScalarPde::<f64>::poisson(Coef::Region(vec![0.1, 50.0]), Coef::zero())
            .with_bc(0, Bc::Robin { q: Coef::constant(10.0), u_inf: Coef::constant(0.0) })
            .with_bc(1, Bc::Robin { q: Coef::constant(10.0), u_inf: Coef::constant(1.0) });
        let sys = assemble_scalar(&mesh, &sp, &pde, 0.0, false).unwrap();
        let u = sys.solve().unwrap();
        let flux = robin_inflow(&mesh, &sp, &u, &[(0, 10.0, 0.0), (1, 10.0, 1.0)]);
        // Peak external surface temperature occurs at the center of the iron bar face (0.5, 0.0, 0.5).
        let t_ext_max = point_value(&mesh, &sp, &u, [0.5, 0.0, 0.5]).unwrap();
        // Quarter symmetry -> multiply fluxes by 4.
        (4.0 * flux[1], 4.0 * flux[0], t_ext_max)
    };

    let (q_in_c, _q_out_c, tmax_c) = solve_bar(1);
    let (q_in_f, q_out_f, tmax_f) = solve_bar(2);

    println!(
        "COMSOL 3D iron bar: Q coarse={q_in_c:.5} fine={q_in_f:.5} W (agrees with COMSOL {:.5} W within {:.3}%), \
         T_ext_max coarse={tmax_c:.5} fine={tmax_f:.5} C (agrees with COMSOL {:.5} C within {:.4} C), \
         balance={:.2e} W",
        ref_bar.heat_flow_w,
        100.0 * rel(q_in_f, ref_bar.heat_flow_w),
        ref_bar.max_temp_external_c,
        (tmax_f - ref_bar.max_temp_external_c).abs(),
        (q_in_f + q_out_f).abs(),
    );

    // 1.5% heat flow and 0.01 C peak temperature cover 3D tetrahedral mesh discretization around
    // the 500:1 conductivity jump at the bar/insulation interface.
    assert!(
        rel(q_in_f, ref_bar.heat_flow_w) < 0.015,
        "3D iron bar heat flow {q_in_f:.5} vs COMSOL {:.5} W",
        ref_bar.heat_flow_w
    );
    assert!(
        (tmax_f - ref_bar.max_temp_external_c).abs() < 0.01,
        "3D iron bar peak T {tmax_f:.5} vs COMSOL {:.5} C",
        ref_bar.max_temp_external_c
    );
    assert!(
        (q_in_f + q_out_f).abs() < 1e-6,
        "3D iron bar balance: in={q_in_f:.6}, out={q_out_f:.6}"
    );
    assert!(rel(q_in_f, q_in_c) < 0.02, "3D iron bar mesh convergence: coarse={q_in_c:.5}, fine={q_in_f:.5}");
}

#[test]
fn thermal_bridge_3d_two_floors_agrees_with_comsol() {
    let data = load_dataset();
    let ref_tf = &data.cases.comsol_thermal_bridge_3d_two_floors.comsol_computed;

    let solve_two_floors = |scale: usize| -> (f64, f64, f64, f64, f64) {
        // Exact rectilinear breakpoints matching all 5 material domains:
        // x: -0.1 (ext face), 0.0 (insulation outer), 0.05 (insulation inner / slab edge), 0.2 (int wall face), 1.2 (cut plane)
        // y: -0.7 (balcony tip), -0.1 (ext face), 0.0 (insulation outer), 0.05 (insulation inner), 0.2 (int wall face), 1.2 (cut plane)
        // z: 0.0 (bottom cut), 1.0 (slab bottom), 1.15 (slab top / floor bottom), 1.2 (floor top), 2.15 (top cut)
        let xs = piecewise_grid(
            -0.1,
            &[(0.0, scale), (0.05, scale), (0.2, 2 * scale), (1.2, 4 * scale)],
        );
        let ys = piecewise_grid(
            -0.7,
            &[(-0.1, 2 * scale), (0.0, scale), (0.05, scale), (0.2, 2 * scale), (1.2, 4 * scale)],
        );
        let zs = piecewise_grid(
            0.0,
            &[(1.0, 4 * scale), (1.15, 2 * scale), (1.2, scale), (2.15, 4 * scale)],
        );

        // Regions: 0 = Interior Wall (0.7), 1 = Insulation (0.04), 2 = Exterior Wall (1.0),
        //          3 = Horizontal Structure (2.5), 4 = Floor (1.0)
        let mut mesh = rectilinear_tets(&xs, &ys, &zs, |cx, cy, cz| {
            let in_slab = cx > 0.05 && cy > -0.7 && cz > 1.0 && cz < 1.15;
            if in_slab {
                return Some(3);
            }
            let in_floor = cx > 0.2 && cy > 0.2 && cz > 1.15 && cz < 1.2;
            if in_floor {
                return Some(4);
            }
            let in_wall_footprint = cx > -0.1 && cy > -0.1 && (cx < 0.2 || cy < 0.2);
            if !in_wall_footprint {
                return None;
            }
            if cx < 0.0 || cy < 0.0 {
                Some(2)
            } else if cx < 0.05 || cy < 0.05 {
                Some(1)
            } else {
                Some(0)
            }
        });

        // Tags: 0 = Alpha (lower interior room, T=20 C, h=5),
        //       1 = Beta (upper interior room, T=15 C, h=5),
        //       2 = Gamma (exterior faces + balcony exterior, T=0 C, h=20),
        //       3 = Delta (adiabatic cut planes x=1.2, y=1.2, z=0, z=2.15)
        mesh.tag_boundary(
            vec!["alpha".into(), "beta".into(), "gamma".into(), "delta".into()],
            |c, _| {
                if (c[0] - 1.2).abs() < 1e-9
                    || (c[1] - 1.2).abs() < 1e-9
                    || c[2].abs() < 1e-9
                    || (c[2] - 2.15).abs() < 1e-9
                {
                    3
                } else if c[0] >= 0.2 - 1e-9 && c[1] >= 0.2 - 1e-9 && c[2] <= 1.0 + 1e-9 {
                    0
                } else if c[0] >= 0.2 - 1e-9 && c[1] >= 0.2 - 1e-9 && c[2] >= 1.2 - 1e-9 {
                    1
                } else {
                    2
                }
            },
        );

        let sp = Space::new(&mesh, SpaceKind::P1);
        let pde = ScalarPde::<f64>::poisson(Coef::Region(vec![0.7, 0.04, 1.0, 2.5, 1.0]), Coef::zero())
            .with_bc(0, Bc::Robin { q: Coef::constant(5.0), u_inf: Coef::constant(20.0) })
            .with_bc(1, Bc::Robin { q: Coef::constant(5.0), u_inf: Coef::constant(15.0) })
            .with_bc(2, Bc::Robin { q: Coef::constant(20.0), u_inf: Coef::constant(0.0) });
        let sys = assemble_scalar(&mesh, &sp, &pde, 0.0, false).unwrap();
        let u = sys.solve().unwrap();
        let flux = robin_inflow(&mesh, &sp, &u, &[(0, 5.0, 20.0), (1, 5.0, 15.0), (2, 20.0, 0.0)]);
        // Minimum interior surface temperatures sit at the re-entrant corner (0.2, 0.2, 1.0) on
        // Alpha and (0.2, 0.2, 1.2) on Beta.
        let t_alpha = point_value(&mesh, &sp, &u, [0.2, 0.2, 1.0]).unwrap();
        let t_beta = point_value(&mesh, &sp, &u, [0.2, 0.2, 1.2]).unwrap();
        (flux[0], flux[1], flux[2], t_alpha, t_beta)
    };

    let (qa_c, qb_c, _qg_c, ta_c, tb_c) = solve_two_floors(1);
    let (qa_f, qb_f, qg_f, ta_f, tb_f) = solve_two_floors(2);

    println!(
        "COMSOL 3D two floors: Q_alpha coarse={qa_c:.3} fine={qa_f:.3} W (COMSOL {:.3} W, {:.2}%), \
         Q_beta coarse={qb_c:.3} fine={qb_f:.3} W (COMSOL {:.3} W, {:.2}%), \
         Q_gamma fine={qg_f:.3} W (COMSOL {:.3} W, {:.2}%), \
         T_min alpha coarse={ta_c:.3} fine={ta_f:.3} C (COMSOL {:.3} C), \
         T_min beta coarse={tb_c:.3} fine={tb_f:.3} C (COMSOL {:.3} C)",
        ref_tf.heat_flow_alpha_w,
        100.0 * rel(qa_f, ref_tf.heat_flow_alpha_w),
        ref_tf.heat_flow_beta_w,
        100.0 * rel(qb_f, ref_tf.heat_flow_beta_w),
        ref_tf.heat_flow_gamma_w,
        100.0 * rel(qg_f, ref_tf.heat_flow_gamma_w),
        ref_tf.min_temp_alpha_c,
        ref_tf.min_temp_beta_c,
    );

    // P1 tetrahedra on a moderate 3D mesh (scale=2) have ~1-2% discretization error at the
    // sharp balcony-to-insulation thermal bridge; conservation closes to round-off.
    assert!(
        rel(qa_f, ref_tf.heat_flow_alpha_w) < 0.03,
        "Q_alpha {qa_f:.3} vs COMSOL {:.3} W",
        ref_tf.heat_flow_alpha_w
    );
    assert!(
        rel(qb_f, ref_tf.heat_flow_beta_w) < 0.03,
        "Q_beta {qb_f:.3} vs COMSOL {:.3} W",
        ref_tf.heat_flow_beta_w
    );
    assert!(
        rel(qg_f, ref_tf.heat_flow_gamma_w) < 0.03,
        "Q_gamma {qg_f:.3} vs COMSOL {:.3} W",
        ref_tf.heat_flow_gamma_w
    );
    assert!(
        (qa_f + qb_f + qg_f).abs() < 1e-6,
        "3D two-floors energy balance: sum = {:.3e} W",
        qa_f + qb_f + qg_f
    );
    assert!(
        (ta_f - ref_tf.min_temp_alpha_c).abs() < 0.35,
        "T_min alpha {ta_f:.3} vs COMSOL {:.3} C",
        ref_tf.min_temp_alpha_c
    );
    assert!(
        (tb_f - ref_tf.min_temp_beta_c).abs() < 0.35,
        "T_min beta {tb_f:.3} vs COMSOL {:.3} C",
        ref_tf.min_temp_beta_c
    );
}
