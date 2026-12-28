//! 4-bar pin-jointed plane truss modeled as 3D solid flat plates coupled through deformable RBE3
//! pin interfaces and revolute joints (Code_Aster SSLL11 benchmark).
use crate::prelude::*;
use omp_core::geom::ImportSource;

/// Generates a structured right-handed Gmsh v2.2 Hex8 mesh for an oriented 3D flat plate spanning
/// from joint `p0` to joint `p1` in the XY plane, with in-plane width `w` and out-of-plane
/// thickness `t` centered at `z = 0`. Upgraded automatically to quadratic Hexa 20 on import.
fn plate_bar_msh(p0: [f64; 2], p1: [f64; 2], w: f64, t: f64, n_len: usize, n_w: usize) -> String {
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let len = dx.hypot(dy);
    let ex = [dx / len, dy / len];
    let ey = [-ex[1], ex[0]];
    let n_t = 1usize;

    let nid = |i: usize, j: usize, k: usize| (i * (n_w + 1) + j) * (n_t + 1) + k + 1;
    let n_nodes = (n_len + 1) * (n_w + 1) * (n_t + 1);
    let n_elems = n_len * n_w * n_t;

    let mut s = format!("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{n_nodes}\n");
    for i in 0..=n_len {
        let u = len * (i as f64 / n_len as f64);
        for j in 0..=n_w {
            let v = w * (j as f64 / n_w as f64 - 0.5);
            let x = p0[0] + ex[0] * u + ey[0] * v;
            let y = p0[1] + ex[1] * u + ey[1] * v;
            for k in 0..=n_t {
                let z = t * (k as f64 / n_t as f64 - 0.5);
                s.push_str(&format!("{} {x:.12e} {y:.12e} {z:.12e}\n", nid(i, j, k)));
            }
        }
    }
    s.push_str(&format!("$EndNodes\n$Elements\n{n_elems}\n"));
    let mut eid = 0usize;
    for i in 0..n_len {
        for j in 0..n_w {
            for k in 0..n_t {
                eid += 1;
                let vs = [
                    nid(i, j, k),
                    nid(i + 1, j, k),
                    nid(i + 1, j + 1, k),
                    nid(i, j + 1, k),
                    nid(i, j, k + 1),
                    nid(i + 1, j, k + 1),
                    nid(i + 1, j + 1, k + 1),
                    nid(i, j + 1, k + 1),
                ];
                s.push_str(&format!(
                    "{eid} 5 2 0 1 {} {} {} {} {} {} {} {}\n",
                    vs[0], vs[1], vs[2], vs[3], vs[4], vs[5], vs[6], vs[7]
                ));
            }
        }
    }
    s.push_str("$EndElements\n");
    s
}

/// Statically determinate 4-bar pin-jointed plane truss (Code_Aster SSLL11 / SFM 1990):
/// joints `A = (0, 0)`, `B = (1, 0)`, `C = (0.5, 0.5)`, `D = (2, 1)` m, steel `E = 196.2 GPa`,
/// `ν = 0.3`, cross sections `A_AC = A_BC = 2e-4 m²` (`25 × 8 mm`), `A_CD = A_BD = 1e-4 m²`
/// (`12.5 × 8 mm`), loaded by `F_y = -9810 N` at pin `D`.
///
/// Exact analytic solution (SSLL11):
/// - Joint `C`: `u_x = +0.26517 mm`, `u_y = +0.08839 mm`
/// - Joint `D`: `u_x = +3.47902 mm`, `u_y = -5.60035 mm`
/// - Member axial stresses: `σ_AC = +69.37 MPa` (tension), `σ_BC = -34.68 MPa` (compression),
///   `σ_CD = +155.11 MPa` (tension), `σ_BD = -208.10 MPa` (compression).
pub fn build() -> Project {
    let e_steel = 196.2e9_f64;
    let nu = 0.3_f64;
    let rho = 7850.0_f64;
    let thick = 0.008_f64;

    let pt_a = [0.0_f64, 0.0];
    let pt_b = [1.0_f64, 0.0];
    let pt_c = [0.5_f64, 0.5];
    let pt_d = [2.0_f64, 1.0];

    let mut b = B::new(
        "Pin-jointed 4-bar plate truss - RBE3 deformable pin couplings",
        "Statically determinate 4-bar plane truss (Code_Aster SSLL11 / SFM 1990 benchmark) modeled as \
         four 3D quadratic Hexa 20 solid steel plates (E = 196.2 GPa, nu = 0.3, rho = 7850 kg/m^3) \
         connecting joints A = (0, 0), B = (1, 0), C = (0.5, 0.5), and D = (2, 1) m. Bars AC and BC \
         have cross-section A = 2e-4 m^2 (25 x 8 mm); bars CD and BD have A = 1e-4 m^2 (12.5 x 8 mm). \
         Each bar end is coupled through a deformable distributing coupling (RBE3) to a clevis pin \
         body linked by Z-axis revolute joints at supports A, B and internal pins C, D so the end \
         faces stay free to contract transversely while transmitting zero in-plane bending moment. \
         Under F_y = -9810 N at pin D, exact analytic SSLL11 joint displacements are u_x(C) = 0.26517 mm, \
         u_y(C) = 0.08839 mm, u_x(D) = 3.47902 mm, u_y(D) = -5.60035 mm, and axial member stresses are \
         |sigma_AC| = 69.37 MPa (tension), |sigma_BC| = 34.68 MPa (compression), |sigma_CD| = 155.11 MPa \
         (tension), and |sigma_BD| = 208.10 MPa (compression). Replacing the RBE3 couplings with rigid \
         RBE2 spiders stiffens the joint regions by ~1% while leaving bar mid-span stresses unchanged.",
    );

    b.add_pbr_color(
        "steel_s355",
        "truss_steel_tension",
        "Structural Steel Plate (Slate Blue)",
        [72, 112, 158, 255],
        0.82,
        0.30,
    );
    b.add_pbr_color(
        "steel_s355",
        "truss_steel_comp",
        "Structural Steel Plate (Warm Graphite)",
        [124, 132, 144, 255],
        0.86,
        0.28,
    );
    b.add_pbr_color(
        "steel_s355",
        "truss_clevis_pin",
        "Hardened Chrome-Steel Clevis Pin",
        [204, 212, 222, 255],
        0.94,
        0.18,
    );
    b.add_pbr_color(
        "cu_c11000",
        "truss_bronze_bushing",
        "Machined Bronze Pin Bushing",
        [198, 146, 74, 255],
        0.88,
        0.26,
    );

    let add_bar = |b: &mut B,
                   name: &str,
                   p0: [f64; 2],
                   p1: [f64; 2],
                   area: f64,
                   mat_id: &str,
                   x: f32,
                   y: f32|
     -> u32 {
        let w = area / thick;
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let len = dx.hypot(dy);
        let ex = [dx / len, dy / len, 0.0];
        let msh = plate_bar_msh(p0, p1, w, thick, 10, 2);
        let src = ImportSource::from_embedded(format!("{name}.msh"), msh.as_bytes());
        let bar = b.add(
            "fe_solid",
            name,
            x,
            y,
            &[
                ("element", ch("Hexa 20 (corotational)")),
                ("E", n(e_steel)),
                ("nu", n(nu)),
                ("rho", n(rho)),
                ("gravity", no()),
            ],
        );
        if let Some(c) = b.p.comp_mut(bar) {
            c.size = Some([124.0, 68.0]);
            c.material = Some(mat_id.into());
        }
        let asset = GeometryAsset {
            name: name.into(),
            dim: GeomDim::D3,
            features: vec![geom_union(GeomOp::VolumeImport { src })],
            interfaces: vec![
                plane_iface("end_0", [p0[0], p0[1], 0.0], ex),
                plane_iface("end_1", [p1[0], p1[1], 0.0], ex),
            ],
            ..Default::default()
        };
        b.set_geom_mesh(bar, asset, ElemShape::Hex20, len / 10.0, thick, 1.3);
        bar
    };

    let add_pin = |b: &mut B, name: &str, pt: [f64; 2], main_pin: bool, x: f32, y: f32| -> u32 {
        let body = b.add(
            "body",
            name,
            x,
            y,
            &[
                ("mass_mode", ch("Given mass, COM and inertia")),
                ("mass", n(0.01)),
                ("inertia", v3(1e-6, 1e-6, 1e-6)),
                ("pos", v3(pt[0], pt[1], 0.0)),
            ],
        );
        if main_pin {
            b.set_geom(body, cyl_asset(name, [0.0, 0.0, -0.016], [0.0, 0.0, 0.016], 0.014));
            if let Some(c) = b.p.comp_mut(body) {
                c.material = Some("truss_clevis_pin".into());
            }
        } else {
            b.set_geom(body, cyl_asset(name, [0.0, 0.0, -0.010], [0.0, 0.0, 0.010], 0.011));
            if let Some(c) = b.p.comp_mut(body) {
                c.material = Some("truss_bronze_bushing".into());
            }
        }
        body
    };

    // Ground frame on the far left for support pins A and B.
    let gnd = b.add("ground", "Ground", 60.0, 320.0, &[]);

    // Support pins at A = (0, 0) and B = (1, 0).
    let rev_a = b.add("revolute", "PinA_Support", 200.0, 140.0, &[("pos", v3(pt_a[0], pt_a[1], 0.0)), ("axis", v3(0.0, 0.0, 1.0))]);
    let pin_a = add_pin(&mut b, "PinA", pt_a, true, 340.0, 140.0);
    b.con(rev_a, "A", gnd, "frame");
    b.con(rev_a, "B", pin_a, "frame");

    let rev_b_bc = b.add("revolute", "PinB_BC_Support", 200.0, 320.0, &[("pos", v3(pt_b[0], pt_b[1], 0.0)), ("axis", v3(0.0, 0.0, 1.0))]);
    let pin_b_bc = add_pin(&mut b, "PinB", pt_b, true, 340.0, 320.0);
    b.con(rev_b_bc, "A", gnd, "frame");
    b.con(rev_b_bc, "B", pin_b_bc, "frame");

    let rev_b_bd = b.add("revolute", "PinB_BD_Support", 200.0, 500.0, &[("pos", v3(pt_b[0], pt_b[1], 0.0)), ("axis", v3(0.0, 0.0, 1.0))]);
    let pin_b_bd = add_pin(&mut b, "EyeB_BD", pt_b, false, 340.0, 500.0);
    b.con(rev_b_bd, "A", gnd, "frame");
    b.con(rev_b_bd, "B", pin_b_bd, "frame");

    // Four 3D solid flat-plate bars.
    let bar_ac = add_bar(&mut b, "BarAC", pt_a, pt_c, 2.0e-4, "truss_steel_tension", 660.0, 140.0);
    let bar_bc = add_bar(&mut b, "BarBC", pt_b, pt_c, 2.0e-4, "truss_steel_comp", 660.0, 340.0);
    let bar_bd = add_bar(&mut b, "BarBD", pt_b, pt_d, 1.0e-4, "truss_steel_comp", 1040.0, 520.0);
    let bar_cd = add_bar(&mut b, "BarCD", pt_c, pt_d, 1.0e-4, "truss_steel_tension", 1540.0, 220.0);

    // RBE3 couplings from support pins A and B to bars AC, BC, BD.
    let cpl_ac_a = b.add("fe_rbe3", "RBE3_AC_A", 490.0, 140.0, &[]);
    b.con(cpl_ac_a, "ref", pin_a, "frame");
    b.con(cpl_ac_a, "nodes", bar_ac, "end_0");

    let cpl_bc_b = b.add("fe_rbe3", "RBE3_BC_B", 490.0, 340.0, &[]);
    b.con(cpl_bc_b, "ref", pin_b_bc, "frame");
    b.con(cpl_bc_b, "nodes", bar_bc, "end_0");

    let cpl_bd_b = b.add("fe_rbe3", "RBE3_BD_B", 490.0, 520.0, &[]);
    b.con(cpl_bd_b, "ref", pin_b_bd, "frame");
    b.con(cpl_bd_b, "nodes", bar_bd, "end_0");

    // Internal pin C = (0.5, 0.5): BarAC carries PinC; BarBC and BarCD hinge onto PinC via revolutes.
    let pin_c = add_pin(&mut b, "PinC", pt_c, true, 980.0, 140.0);
    let cpl_ac_c = b.add("fe_rbe3", "RBE3_AC_C", 830.0, 140.0, &[]);
    b.con(cpl_ac_c, "nodes", bar_ac, "end_1");
    b.con(cpl_ac_c, "ref", pin_c, "frame");

    let eye_bc_c = add_pin(&mut b, "EyeC_BC", pt_c, false, 980.0, 340.0);
    let cpl_bc_c = b.add("fe_rbe3", "RBE3_BC_C", 830.0, 340.0, &[]);
    b.con(cpl_bc_c, "nodes", bar_bc, "end_1");
    b.con(cpl_bc_c, "ref", eye_bc_c, "frame");
    let rev_bc_c = b.add("revolute", "PinC_BC", 980.0, 240.0, &[("pos", v3(pt_c[0], pt_c[1], 0.0)), ("axis", v3(0.0, 0.0, 1.0))]);
    b.con(rev_bc_c, "A", pin_c, "frame");
    b.con(rev_bc_c, "B", eye_bc_c, "frame");

    let rev_cd_c = b.add("revolute", "PinC_CD", 1120.0, 140.0, &[("pos", v3(pt_c[0], pt_c[1], 0.0)), ("axis", v3(0.0, 0.0, 1.0))]);
    let eye_cd_c = add_pin(&mut b, "EyeC_CD", pt_c, false, 1260.0, 140.0);
    b.con(rev_cd_c, "A", pin_c, "frame");
    b.con(rev_cd_c, "B", eye_cd_c, "frame");
    let cpl_cd_c = b.add("fe_rbe3", "RBE3_CD_C", 1390.0, 220.0, &[]);
    b.con(cpl_cd_c, "ref", eye_cd_c, "frame");
    b.con(cpl_cd_c, "nodes", bar_cd, "end_0");

    // Loaded pin D = (2.0, 1.0): BarCD carries PinD; BarBD hinges onto PinD via a revolute joint.
    let pin_d = add_pin(&mut b, "PinD", pt_d, true, 1840.0, 220.0);
    let cpl_cd_d = b.add("fe_rbe3", "RBE3_CD_D", 1700.0, 220.0, &[]);
    b.con(cpl_cd_d, "nodes", bar_cd, "end_1");
    b.con(cpl_cd_d, "ref", pin_d, "frame");

    let eye_bd_d = add_pin(&mut b, "EyeD_BD", pt_d, false, 1680.0, 520.0);
    let cpl_bd_d = b.add("fe_rbe3", "RBE3_BD_D", 1420.0, 520.0, &[]);
    b.con(cpl_bd_d, "nodes", bar_bd, "end_1");
    b.con(cpl_bd_d, "ref", eye_bd_d, "frame");
    let rev_bd_d = b.add("revolute", "PinD_BD", 1840.0, 380.0, &[("pos", v3(pt_d[0], pt_d[1], 0.0)), ("axis", v3(0.0, 0.0, 1.0))]);
    b.con(rev_bd_d, "A", pin_d, "frame");
    b.con(rev_bd_d, "B", eye_bd_d, "frame");

    // Vertical point load F_y = -9810 N applied to PinD.
    let load = b.add(
        "force",
        "LoadAtD",
        2000.0,
        220.0,
        &[("dir", v3(0.0, -9810.0, 0.0)), ("point", v3(pt_d[0], pt_d[1], 0.0))],
    );
    b.con(load, "to", pin_d, "frame");

    b.note(
        100.0,
        30.0,
        "SSLL11 4-bar plate truss: RBE3 + revolute pin joints at A, B, C, D. Analytic check: \
         PinC u = (0.265, 0.088) mm, PinD u = (3.479, -5.601) mm; |sigma| = 69.4 / 34.7 / 155.1 / 208.1 MPa.",
    );

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.static_nonlinear = false;
    s.gravity = [0.0; 3];
    b.p
}
