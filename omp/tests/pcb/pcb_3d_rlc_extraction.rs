//! 3D multi-conductor parasitic `R_DC`, `L_DC`, `R_AC(f)`, `L_AC(f)`, and electrostatic `C`
//! extraction validation (`omp::pcb::rlc3d::{extract_3d_rlc, extract_3d_capacitance_matrix}` and
//! `omp::mag::fem3d_edge::{extract_3d_rl_matrix, extract_3d_rl_sweep}`).
//!
//! # Physics & Independent References
//!
//! 1. **Single rectangular copper trace ($\ell = 10\;\mathrm{mm}$, $w = 1.0\;\mathrm{mm}$,
//!    $t = 0.5\;\mathrm{mm}$, $\sigma = 5.8\times 10^7\;\mathrm{S/m}$):**
//!    * **Exact DC resistance:** $R_{\mathrm{DC}} = \ell / (\sigma w t) = 3.44828\times 10^{-4}\;\Omega$.
//!    * **Self-inductance vs Grover/Rosa rectangular-bar & coaxial-shield formulas** (Rosa 1908,
//!      *Bull. Bureau of Standards* 4:301–344; Grover 1946, *Inductance Calculations*, ch. 5):
//!      with geometric mean distance $g_{\text{bar}} \approx 0.2235(w + t)$, inside a square PEC
//!      return box of half-width $B = 6.5\;\mathrm{mm}$ (effective outer radius $r_{\text{eff}} \approx 1.0787 B$):
//!      $$L_{\text{shield}} = \frac{\mu_0 \ell}{2\pi}\ln\!\left(\frac{1.0787 B}{0.2235(w + t)}\right) \approx 6.08\;\mathrm{nH},
//!        \qquad L_{\text{Grover}} = \frac{\mu_0 \ell}{2\pi}\left[\ln\!\left(\frac{2\ell}{w+t}\right) + \frac{1}{2} + 0.2235\frac{w+t}{\ell}\right] \approx 6.25\;\mathrm{nH}.$$
//!    * **High-frequency skin effect:** skin depth $\delta(f) = 1/\sqrt{\pi f \mu_0 \sigma}$ drops from
//!      $0.209\;\mathrm{mm}$ at $100\;\mathrm{kHz}$ to $0.047\;\mathrm{mm}$ at $2\;\mathrm{MHz}$
//!      ($\ll t/2 = 0.25\;\mathrm{mm}$), forcing current to the conductor perimeter so
//!      $R_{\mathrm{AC}}(f)$ increases monotonically above $R_{\mathrm{DC}}$ while internal magnetic
//!      flux expulsion causes $L_{\mathrm{AC}}(f)$ to decrease monotonically below $L_{\mathrm{DC}}$.
//!
//! 2. **Exact 3D parallel-plate capacitance & coupled 2-conductor parallel microstrip pair:**
//!    * **Parallel-plate capacitor** ($A = 4\times 4\;\mathrm{mm}^2$, dielectric thickness $h = 0.2\;\mathrm{mm}$,
//!      $\varepsilon_r = 4.0$, natural side walls): exact $C = \varepsilon_0 \varepsilon_r A / h$
//!      verified to `< 1e-9` relative.
//!    * **Coupled 2-conductor parallel microstrip pair** ($\ell = 10\;\mathrm{mm}$, $w = 1.0\;\mathrm{mm}$,
//!      $t = 0.2\;\mathrm{mm}$, gap $s = 0.4\;\mathrm{mm}$, substrate height $h = 0.4\;\mathrm{mm}$,
//!      FR-4 $\varepsilon_r = 4.2$): symmetric positive-definite $2\times 2$ $\mathbf{R}$, $\mathbf{L}$,
//!      $\mathbf{C}$ matrices, $0 < M_{12} < \sqrt{L_{11} L_{22}}$, negative Maxwell off-diagonal
//!      $C_{12}^{\text{Max}} < 0$, positive mutual coupling $C_{12}^{\text{mut}} = -C_{12}^{\text{Max}} > 0$,
//!      and self-capacitance consistent with parallel-plate plus fringing microstrip theory
//!      (Hammerstad & Jensen 1980).

use omp::fe::{ElemShape, Mesh};
use omp::mag::fem3d_edge::{
    ConductorPort3d, EdgeDirichletBc, EdgeGauge, EdgeRegionSpec, extract_3d_rl_matrix, extract_3d_rl_sweep,
};
use omp::mag::gauge::EdgeMesh;
use omp::mag::materials::MagMaterial;
use omp::pcb::l0::{EPS0, MU0, microstrip_hammerstad_jansen};
use omp::pcb::rlc3d::{Dielectric3dSpec, Rlc3dConfig, extract_3d_capacitance_matrix, extract_3d_rlc};
use std::f64::consts::PI;

/// Builds a conforming Kuhn 6-tet-per-hex `Tet4` mesh from non-uniform axis coordinates `(xs, ys, zs)`
/// with a caller-supplied region classifier `(ix, iy, iz) -> region_id`.
fn graded_box_tet4_mesh(
    xs: &[f64],
    ys: &[f64],
    zs: &[f64],
    region_fn: impl Fn(usize, usize, usize) -> u32,
) -> (Mesh, EdgeMesh) {
    let nx = xs.len() - 1;
    let ny = ys.len() - 1;
    let nz = zs.len() - 1;
    let mut nodes = Vec::with_capacity(xs.len() * ys.len() * zs.len());
    let mut boundary = Vec::with_capacity(xs.len() * ys.len() * zs.len());
    for (ix, &x) in xs.iter().enumerate() {
        for (iy, &y) in ys.iter().enumerate() {
            for (iz, &z) in zs.iter().enumerate() {
                nodes.push([x, y, z]);
                boundary.push(ix == 0 || ix == nx || iy == 0 || iy == ny || iz == 0 || iz == nz);
            }
        }
    }
    let idx = |ix: usize, iy: usize, iz: usize| -> u32 { ((ix * (ny + 1) + iy) * (nz + 1) + iz) as u32 };
    let mut elems = Vec::with_capacity(nx * ny * nz * 6);
    let mut elem_region = Vec::with_capacity(nx * ny * nz * 6);
    for ix in 0..nx {
        for iy in 0..ny {
            for iz in 0..nz {
                let v000 = idx(ix, iy, iz);
                let v100 = idx(ix + 1, iy, iz);
                let v010 = idx(ix, iy + 1, iz);
                let v110 = idx(ix + 1, iy + 1, iz);
                let v001 = idx(ix, iy, iz + 1);
                let v101 = idx(ix + 1, iy, iz + 1);
                let v011 = idx(ix, iy + 1, iz + 1);
                let v111 = idx(ix + 1, iy + 1, iz + 1);
                let reg = region_fn(ix, iy, iz);
                for tet in [
                    vec![v000, v100, v110, v111],
                    vec![v000, v100, v111, v101],
                    vec![v000, v010, v111, v110],
                    vec![v000, v010, v011, v111],
                    vec![v000, v001, v101, v111],
                    vec![v000, v001, v111, v011],
                ] {
                    elems.push(tet);
                    elem_region.push(reg);
                }
            }
        }
    }
    let mesh = Mesh { nodes, elems, shape: ElemShape::Tet4, boundary, elem_region, ..Default::default() };
    let edge_mesh = EdgeMesh::from_tet4_mesh(&mesh).expect("EdgeMesh::from_tet4_mesh");
    (mesh, edge_mesh)
}

/// Collects all unique nodes belonging to elements of `region_id` whose `z` coordinate matches `z_target`.
fn terminal_nodes_on_z(mesh: &Mesh, region_id: u32, z_target: f64, tol: f64) -> Vec<u32> {
    let mut nodes: Vec<u32> = Vec::new();
    for (ei, e) in mesh.elems.iter().enumerate() {
        if mesh.elem_region_of(ei) == region_id {
            for &nd in e {
                if (mesh.nodes[nd as usize][2] - z_target).abs() <= tol {
                    nodes.push(nd);
                }
            }
        }
    }
    nodes.sort_unstable();
    nodes.dedup();
    nodes
}

#[test]
fn pcb_3d_single_trace_dc_rl_and_skin_effect() {
    // Copper bar: width w = 1.0 mm (x in [-0.5, 0.5] mm), thickness t = 0.5 mm (y in [-0.25, 0.25] mm),
    // length L = 10.0 mm (z in [0, 10] mm), inside square PEC box [-6.5, 6.5]^2 mm.
    // Graded mesh resolves skin depth near the conductor faces and magnetic decay in air
    // (16 x 18 x 2 = 576 hexes = 3456 tets).
    let xs_mm = [-6.5, -3.5, -1.9, -1.0, -0.65, -0.5, -0.4, -0.2, 0.0, 0.2, 0.4, 0.5, 0.65, 1.0, 1.9, 3.5, 6.5];
    let ys_mm = [
        -6.5, -3.5, -1.9, -1.0, -0.5, -0.32, -0.25, -0.18, -0.09, 0.0, 0.09, 0.18, 0.25, 0.32, 0.5, 1.0, 1.9, 3.5,
        6.5,
    ];
    // 1/20 longitudinal slice (l_slice = 0.5 mm, dz = 0.25 mm) scaled by 20x to len = 10.0 mm
    // keeps Tet4 axial edge length comparable to the transverse skin-depth grading (0.07-0.10 mm),
    // preventing high-aspect-ratio Whitney-1-form damping of high-frequency skin effect (dz = 5 mm
    // collapsed R_AC(2 MHz)/R_DC from ~4.5x to ~1.05x).
    let scale = 20.0;
    let len = 10.0e-3;
    let l_slice = len / scale;
    let zs_mm = [0.0, 0.25, 0.5];
    let xs: Vec<f64> = xs_mm.iter().map(|v| v * 1e-3).collect();
    let ys: Vec<f64> = ys_mm.iter().map(|v| v * 1e-3).collect();
    let zs: Vec<f64> = zs_mm.iter().map(|v| v * 1e-3).collect();

    // Copper occupies ix in 5..11 ([-0.5, 0.5] mm), iy in 6..12 ([-0.25, 0.25] mm).
    let (mesh, edge_mesh) = graded_box_tet4_mesh(&xs, &ys, &zs, |ix, iy, _| {
        if (5..11).contains(&ix) && (6..12).contains(&iy) { 1 } else { 0 }
    });
    let dirichlet_a: Vec<EdgeDirichletBc> = edge_mesh
        .boundary_edges
        .iter()
        .enumerate()
        .filter_map(|(e, &is_b)| if is_b { Some(EdgeDirichletBc { edge: e, value: 0.0 }) } else { None })
        .collect();

    let copper = MagMaterial::copper();
    let sigma = copper.sigma_at(25.0);
    let materials = [MagMaterial::air(), copper];
    let regions = [
        EdgeRegionSpec { material_idx: 0, temp_c: 25.0, ..Default::default() },
        EdgeRegionSpec { material_idx: 1, temp_c: 25.0, ..Default::default() },
    ];

    let width = 1.0e-3;
    let thick = 0.5e-3;
    let box_half = 6.5e-3;
    let port = ConductorPort3d {
        name: "trace".into(),
        region_ids: vec![1],
        inlet_nodes: terminal_nodes_on_z(&mesh, 1, 0.0, 1e-9),
        outlet_nodes: terminal_nodes_on_z(&mesh, 1, l_slice, 1e-9),
        unit_js: None,
    };

    // 1. Direct DC extraction via extract_3d_rl_matrix(freq_hz = 0.0) and wideband sweep via extract_3d_rl_sweep.
    let dc_single = extract_3d_rl_matrix(
        &mesh,
        &edge_mesh,
        &materials,
        &regions,
        EdgeGauge::TreeCotree,
        &dirichlet_a,
        &[port.clone()],
        0.0,
    )
    .expect("extract_3d_rl_matrix DC");

    let freqs = [1.0e5, 5.0e5, 2.0e6]; // skin depths: 0.209 mm, 0.093 mm, 0.047 mm
    let sweep = extract_3d_rl_sweep(
        &mesh,
        &edge_mesh,
        &materials,
        &regions,
        EdgeGauge::TreeCotree,
        &dirichlet_a,
        &[port],
        &freqs,
    )
    .expect("extract_3d_rl_sweep");

    let r_dc = sweep.dc.r_ohm[0][0] * scale;
    let l_dc = sweep.dc.l_h[0][0] * scale;
    // Tolerances reflect curl-curl conditioning (cond(K) ~ 9e4 -> u*cond ~ 2e-11) and parallel
    // supernodal Cholesky reduction order across repeated factorizations.
    assert!(
        (dc_single.r_ohm[0][0] * scale - r_dc).abs() < 1e-12 * r_dc
            && (dc_single.l_h[0][0] * scale - l_dc).abs() < 1e-10 * l_dc,
        "extract_3d_rl_matrix(0.0) must match extract_3d_rl_sweep().dc"
    );

    // 2. Exact DC resistance R_DC = L / (sigma * w * t) within < 2% (exact linear potential in P1).
    let r_dc_exact = len / (sigma * width * thick);
    assert!(
        (r_dc - r_dc_exact).abs() / r_dc_exact < 0.02,
        "single trace R_DC = {r_dc:.6e} Ohm vs analytic L/(sigma w t) = {r_dc_exact:.6e} Ohm"
    );

    // 3. Self-inductance L_DC against Grover/Rosa rectangular-bar & coaxial square-shield formulas.
    //    Tolerance 12% / 15% reflects finite graded air expansion outside the trace in the 16x18x2 grid.
    let l_shield_ref = (MU0 * len / (2.0 * PI)) * ((1.0787 * box_half) / (0.2235 * (width + thick))).ln();
    let l_grover_ref =
        (MU0 * len / (2.0 * PI)) * ((2.0 * len / (width + thick)).ln() + 0.5 + 0.2235 * (width + thick) / len);
    assert!(
        (l_dc - l_shield_ref).abs() / l_shield_ref < 0.12,
        "single trace L_DC = {l_dc:.4e} H vs shielded bar formula {l_shield_ref:.4e} H"
    );
    assert!(
        (l_dc - l_grover_ref).abs() / l_grover_ref < 0.15,
        "single trace L_DC = {l_dc:.4e} H vs Grover rectangular-bar formula {l_grover_ref:.4e} H"
    );

    // 4. High-frequency skin effect: R_AC(f) rises strictly above R_DC and L_AC(f) drops strictly below L_DC.
    let r_100k = sweep.ac[0].r_ohm[0][0] * scale;
    let r_500k = sweep.ac[1].r_ohm[0][0] * scale;
    let r_2m = sweep.ac[2].r_ohm[0][0] * scale;
    let l_100k = sweep.ac[0].l_h[0][0] * scale;
    let l_500k = sweep.ac[1].l_h[0][0] * scale;
    let l_2m = sweep.ac[2].l_h[0][0] * scale;

    assert!(
        r_2m > r_500k && r_500k > r_100k && r_100k > r_dc,
        "skin effect must raise R_AC monotonically with frequency: R_dc={r_dc:.4e}, R(100k)={r_100k:.4e}, R(500k)={r_500k:.4e}, R(2M)={r_2m:.4e}"
    );
    assert!(
        r_2m > 2.5 * r_dc,
        "at 2 MHz (t/delta ~ 10.6), R_AC ({r_2m:.4e}) must exceed 2.5 * R_DC ({r_dc:.4e})"
    );
    assert!(
        l_2m < l_500k && l_500k < l_100k && l_100k < l_dc,
        "internal flux expulsion must reduce L_AC monotonically with frequency: L_dc={l_dc:.4e}, L(100k)={l_100k:.4e}, L(500k)={l_500k:.4e}, L(2M)={l_2m:.4e}"
    );
    // Verify Z(f) = R(f) + j * 2*pi*f * L(f) consistency.
    for m in &sweep.ac {
        let omega = 2.0 * PI * m.freq_hz;
        let z = m.z_ohm[0][0];
        assert!((z.re - m.r_ohm[0][0]).abs() < 1e-12 * z.re.abs().max(1e-15));
        assert!((z.im - omega * m.l_h[0][0]).abs() < 1e-12 * z.im.abs().max(1e-15));
    }
}

#[test]
fn pcb_3d_coupled_parallel_pair_rlc_and_capacitance() {
    // Part A: Exact 3D parallel-plate capacitor check via extract_3d_capacitance_matrix.
    //   Plate area A = 4 mm x 4 mm, gap h = 0.2 mm, dielectric eps_r = 4.0, natural side walls.
    //   Exact C = eps_0 * eps_r * A / h (linear potential phi(y) = y / h lies exactly in P1).
    {
        let xs = [0.0, 2.0e-3, 4.0e-3];
        let ys = [0.0, 0.1e-3, 0.2e-3];
        let zs = [0.0, 2.0e-3, 4.0e-3];
        let (mesh, _) = graded_box_tet4_mesh(&xs, &ys, &zs, |_, _, _| 0);
        let top_nodes: Vec<u32> = mesh
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, p)| if (p[1] - 0.2e-3).abs() < 1e-9 { Some(i as u32) } else { None })
            .collect();
        let bot_nodes: Vec<u32> = mesh
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, p)| if p[1].abs() < 1e-9 { Some(i as u32) } else { None })
            .collect();
        let diel = Dielectric3dSpec {
            region_eps_r: vec![4.0],
            ground_boundary_nodes: bot_nodes,
            outer_boundary_grounded: false,
        };
        let c_mat = extract_3d_capacitance_matrix(&mesh, &[top_nodes], &diel).expect("parallel plate C");
        let c_exact = EPS0 * 4.0 * (4.0e-3 * 4.0e-3) / 0.2e-3;
        assert!(
            (c_mat[0][0] - c_exact).abs() / c_exact < 1e-9,
            "parallel-plate 3D capacitance {:.6e} F vs exact eps0*er*A/h = {c_exact:.6e} F",
            c_mat[0][0]
        );
    }

    // Part B: Coupled 2-conductor parallel microstrip pair via unified extract_3d_rlc.
    //   Two identical copper traces: width w = 1.0 mm, thickness t = 0.2 mm, gap s = 0.4 mm,
    //   length L = 10.0 mm, sitting on an FR-4 dielectric substrate (h = 0.4 mm, eps_r = 4.2)
    //   above a grounded bottom plane y = 0, with air above y = 0.4 mm up to y = 3.0 mm.
    //   Trace 1: x in [-1.2, -0.2] mm; Trace 2: x in [0.2, 1.2] mm; y in [0.4, 0.6] mm.
    let xs_mm = [-4.0, -2.0, -1.2, -0.7, -0.2, 0.0, 0.2, 0.7, 1.2, 2.0, 4.0];
    let ys_mm = [0.0, 0.2, 0.4, 0.5, 0.6, 1.2, 3.0];
    let zs_mm = [0.0, 5.0, 10.0];
    let xs: Vec<f64> = xs_mm.iter().map(|v| v * 1e-3).collect();
    let ys: Vec<f64> = ys_mm.iter().map(|v| v * 1e-3).collect();
    let zs: Vec<f64> = zs_mm.iter().map(|v| v * 1e-3).collect();

    // Regions:
    //   0 = air (y >= 0.4 mm outside traces, eps_r = 1.0)
    //   1 = FR-4 dielectric substrate (y < 0.4 mm, eps_r = 4.2)
    //   2 = copper trace 1 (ix in 2..4, iy in 2..4)
    //   3 = copper trace 2 (ix in 6..8, iy in 2..4)
    let (mesh, edge_mesh) = graded_box_tet4_mesh(&xs, &ys, &zs, |ix, iy, _| {
        if iy < 2 {
            1
        } else if (2..4).contains(&iy) && (2..4).contains(&ix) {
            2
        } else if (2..4).contains(&iy) && (6..8).contains(&ix) {
            3
        } else {
            0
        }
    });

    let dirichlet_a: Vec<EdgeDirichletBc> = edge_mesh
        .boundary_edges
        .iter()
        .enumerate()
        .filter_map(|(e, &is_b)| if is_b { Some(EdgeDirichletBc { edge: e, value: 0.0 }) } else { None })
        .collect();
    let ground_nodes: Vec<u32> = mesh
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, p)| if p[1].abs() < 1e-9 { Some(i as u32) } else { None })
        .collect();

    let copper = MagMaterial::copper();
    let sigma = copper.sigma_at(25.0);
    let materials = [MagMaterial::air(), copper];
    let regions = [
        EdgeRegionSpec { material_idx: 0, temp_c: 25.0, ..Default::default() },
        EdgeRegionSpec { material_idx: 0, temp_c: 25.0, ..Default::default() },
        EdgeRegionSpec { material_idx: 1, temp_c: 25.0, ..Default::default() },
        EdgeRegionSpec { material_idx: 1, temp_c: 25.0, ..Default::default() },
    ];

    let len = 10.0e-3;
    let w = 1.0e-3;
    let t = 0.2e-3;
    let h = 0.4e-3;
    let er = 4.2;
    let ports = [
        ConductorPort3d {
            name: "trace_left".into(),
            region_ids: vec![2],
            inlet_nodes: terminal_nodes_on_z(&mesh, 2, 0.0, 1e-9),
            outlet_nodes: terminal_nodes_on_z(&mesh, 2, len, 1e-9),
            unit_js: None,
        },
        ConductorPort3d {
            name: "trace_right".into(),
            region_ids: vec![3],
            inlet_nodes: terminal_nodes_on_z(&mesh, 3, 0.0, 1e-9),
            outlet_nodes: terminal_nodes_on_z(&mesh, 3, len, 1e-9),
            unit_js: None,
        },
    ];

    let cfg = Rlc3dConfig {
        gauge: EdgeGauge::TreeCotree,
        dirichlet_a,
        freqs_hz: vec![2.0e5, 2.0e6],
        dielectric: Some(Dielectric3dSpec {
            region_eps_r: vec![1.0, er, 1.0, 1.0],
            ground_boundary_nodes: ground_nodes,
            outer_boundary_grounded: false,
        }),
    };

    let res = extract_3d_rlc(&mesh, &edge_mesh, &materials, &regions, &ports, &cfg).expect("extract_3d_rlc");

    // 1. DC resistance matrix: diagonal matches analytic L / (sigma w t) to < 2%, off-diagonal vanishes.
    let r_dc_exact = len / (sigma * w * t);
    for i in 0..2 {
        assert!(
            (res.r_dc_ohm[i][i] - r_dc_exact).abs() / r_dc_exact < 0.02,
            "pair R_DC[{i}][{i}] = {:.6e} Ohm vs analytic {r_dc_exact:.6e} Ohm",
            res.r_dc_ohm[i][i]
        );
    }
    assert!(
        res.r_dc_ohm[0][1].abs() < 1e-9 * r_dc_exact && res.r_dc_ohm[1][0].abs() < 1e-9 * r_dc_exact,
        "insulated traces must have zero DC mutual resistance: {:?}",
        res.r_dc_ohm
    );

    // 2. DC inductance matrix: symmetric positive-definite with 0 < M_12 < sqrt(L_11 * L_22).
    let l11 = res.l_dc_h[0][0];
    let l22 = res.l_dc_h[1][1];
    let m12 = res.l_dc_h[0][1];
    let m21 = res.l_dc_h[1][0];
    assert!((m12 - m21).abs() < 1e-10 * l11, "L_DC not symmetric: {m12:e} vs {m21:e}");
    assert!((l11 - l22).abs() / l11 < 0.02, "mirror-symmetric pair self-inductances differ: {l11:e} vs {l22:e}");
    assert!(l11 > 0.0 && l22 > 0.0, "self-inductances must be positive");
    let l_geom = (l11 * l22).sqrt();
    assert!(
        m12 > 0.0 && m12 < l_geom,
        "mutual inductance must satisfy 0 < M_12 < sqrt(L11 L22): M_12={m12:e}, sqrt(L11 L22)={l_geom:e}"
    );
    let k_coup = m12 / l_geom;
    assert!(k_coup > 0.10 && k_coup < 0.90, "unexpected inductive coupling factor k = {k_coup:.4}");

    // 3. AC sweep: R_AC rises above R_DC, L_AC drops below L_DC, matrices remain symmetric.
    let r_ac_hi = &res.r_ac_ohm[1];
    let l_ac_hi = &res.l_ac_h[1];
    assert!(r_ac_hi[0][0] > res.r_dc_ohm[0][0] && r_ac_hi[1][1] > res.r_dc_ohm[1][1]);
    assert!(l_ac_hi[0][0] < l11 && l_ac_hi[1][1] < l22);
    assert!((l_ac_hi[0][1] - l_ac_hi[1][0]).abs() < 1e-10 * l_ac_hi[0][0]);

    // 4. 2x2 Maxwell & mutual capacitance matrices: SPD, negative Maxwell off-diagonal, microstrip scaling.
    let c_max = res.c_maxwell_f.as_ref().expect("c_maxwell_f");
    let c_mut = res.c_mutual_f.as_ref().expect("c_mutual_f");
    let c11 = c_max[0][0];
    let c22 = c_max[1][1];
    let c12 = c_max[0][1];
    let c21 = c_max[1][0];
    assert!((c12 - c21).abs() < 1e-12 * c11, "C_Maxwell not symmetric: {c12:e} vs {c21:e}");
    assert!((c11 - c22).abs() / c11 < 0.02, "mirror-symmetric pair self-capacitances differ: {c11:e} vs {c22:e}");
    assert!(c11 > 0.0 && c11 * c22 - c12 * c21 > 0.0, "C_Maxwell must be positive definite");
    assert!(c12 < 0.0, "Maxwell off-diagonal C_12 must be negative, got {c12:e}");
    assert!((c_mut[0][1] + c12).abs() < 1e-15 * c11 && c_mut[0][1] > 0.0, "mutual C_12 = -C_Max,12 > 0");
    assert!(c_mut[0][0] > 0.0, "self capacitance to ground C_gnd = C_11 + C_12 must be positive");

    // Quantitative check against parallel-plate lower bound and single-trace Hammerstad-Jensen microstrip C:
    //   C_pp = eps0 * er * w * L / h (lower bound without fringing or neighbor coupling),
    //   C_ms_hj = microstrip C' * L (isolated single trace with fringing).
    //   With an adjacent grounded neighbor at gap s = 0.4 mm, C_11^Max exceeds C_pp and sits modestly above C_ms_hj.
    let c_pp = EPS0 * er * w * len / h;
    let hj = microstrip_hammerstad_jansen(w * 1e3, h * 1e3, t * 1e3, er, 0.0);
    let c_ms_single = hj.c_f_per_m * len;
    assert!(
        c11 > c_pp,
        "microstrip Maxwell self-capacitance {c11:.4e} F must exceed parallel-plate bound {c_pp:.4e} F"
    );
    assert!(
        c11 > 0.90 * c_ms_single && c11 < 1.80 * c_ms_single,
        "coupled microstrip self-capacitance {c11:.4e} F out of physical range vs isolated microstrip {c_ms_single:.4e} F"
    );
}
