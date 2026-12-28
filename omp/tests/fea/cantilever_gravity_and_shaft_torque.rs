//! Gravity-loaded cantilever (axis-aligned and rotated 45 deg) and circular shaft under torsion.
//!
//! 1. **Cantilever under self-weight (unrotated and rotated 45 deg about X)**:
//!    - Steel solid beam `1.0 x 0.05 x 0.05 m`, `E = 205 GPa`, `nu = 0.28`, `rho = 7870 kg/m^3`,
//!      `g = 9.81 m/s^2`, fixed at `x = 0`, meshed with quadratic `Hexa 20 (corotational)` elements.
//!    - Uniform distributed weight `w = rho * b * h * g = 193.01175 N/m`, second moment of area
//!      `I = b * h^3 / 12 = 5.208333e-7 m^4`.
//!    - Closed-form Euler-Bernoulli free-end deflection (Young & Budynas, *Roark's Formulas for
//!      Stress and Strain*, 7th ed., Table 8.1 case 2a):
//!      `delta_eb = -w * L^4 / (8 * E * I) = -2.25965e-4 m`.
//!    - Timoshenko transverse shear adds `-w * L^2 / (2 * kappa * G * A) = -5.679e-7 m` (+0.25 %,
//!      with `kappa = 10(1 + nu)/(12 + 11 nu)`), while 3D root Poisson restraint stiffens the
//!      clamped face by ~0.2 %, so 3D linear elasticity agrees with `delta_eb` within 1 %.
//!    - Rotating both the beam and the gravity vector by +45 deg about the X axis checks frame
//!      indifference: the projected tip deflection along gravity matches the unrotated deflection
//!      within 1e-4, with negligible transverse drift.
//!
//! 2. **Solid circular shaft under pure torsion**:
//!    - Cylinder along Z (`L = 0.5 m`, `R = 0.1 m`), `E = 208 GPa`, `nu = 0.3` (`G = 80 GPa`),
//!      fixed at `z = 0`, torque `T = 50 kN*m` applied at `z = L` through a distributing coupling
//!      (`fe_rbe3`) to a reference body (plane sections stay free of artificial warping restraint).
//!    - Exact Saint-Venant torsion solution (Young, Budynas & Sadegh, *Roark's Formulas for Stress
//!      and Strain*, 8th ed., Table 10.1 case 1):
//!      `J = pi * R^4 / 2 = 1.570796e-4 m^4`,
//!      `theta = T * L / (G * J) = 1.989437e-3 rad`,
//!      `u_rim = R * theta = 1.989437e-4 m`,
//!      `tau_max = T * R / J = 31.83099 MPa`.

use crate::common::*;
use std::collections::HashMap;
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, FRAC_PI_4, PI};

/// Writes a structured `Hexa 20` (Gmsh v2 type 17) mesh for a `l x h x h` beam
/// (`x in [0, l]`, `y, z in [-h/2, +h/2]`) rigidly rotated by `rot_x_deg` about the +X axis.
/// Generating the rotated structured grid directly avoids falling back to an unstructured pillow
/// mesher on non-axis-aligned boxes while keeping identical mesh topology across orientations.
fn write_rotated_box_hex20(path: &str, l: f64, h: f64, nx: usize, ny: usize, nz: usize, rot_x_deg: f64) {
    let (sx, cx) = rot_x_deg.to_radians().sin_cos();
    let (na, nb, nc) = (2 * nx, 2 * ny, 2 * nz);
    let nid = |a: usize, b: usize, c: usize| (a * (nb + 1) + b) * (nc + 1) + c + 1;
    let n_nodes = (na + 1) * (nb + 1) * (nc + 1);
    let mut s = format!("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{n_nodes}\n");
    for a in 0..=na {
        let x = l * a as f64 / na as f64;
        for b in 0..=nb {
            let yl = -0.5 * h + h * b as f64 / nb as f64;
            for c in 0..=nc {
                let zl = -0.5 * h + h * c as f64 / nc as f64;
                let y = yl * cx - zl * sx;
                let z = yl * sx + zl * cx;
                s += &format!("{} {:.15e} {:.15e} {:.15e}\n", nid(a, b, c), x, y, z);
            }
        }
    }
    s += "$EndNodes\n";
    let corner = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]];
    let mid = |p: [usize; 3], q: [usize; 3]| [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2, (p[2] + q[2]) / 2];
    let edges = [(0, 1), (0, 3), (0, 4), (1, 2), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 7), (5, 6), (6, 7)];
    let mut elems: Vec<[usize; 20]> = Vec::with_capacity(nx * ny * nz);
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let cell: Vec<[usize; 3]> =
                    corner.iter().map(|d| [2 * (i + d[0]), 2 * (j + d[1]), 2 * (k + d[2])]).collect();
                let mut ids = [0usize; 20];
                for (m, p) in cell.iter().enumerate() {
                    ids[m] = nid(p[0], p[1], p[2]);
                }
                for (m, &(p, q)) in edges.iter().enumerate() {
                    let mp = mid(cell[p], cell[q]);
                    ids[8 + m] = nid(mp[0], mp[1], mp[2]);
                }
                elems.push(ids);
            }
        }
    }
    s += &format!("$Elements\n{}\n", elems.len());
    for (idx, e) in elems.iter().enumerate() {
        let joined = e.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" ");
        s += &format!("{} 17 2 0 1 {joined}\n", idx + 1);
    }
    s += "$EndElements\n";
    std::fs::write(path, s).expect("write rotated cantilever mesh");
}

/// Runs the steel cantilever under gravity either axis-aligned (`rot_x_deg = 0`) or rotated about
/// the X axis (`rot_x_deg = 45`), with gravity rotated by the same angle so it stays aligned with
/// the beam's local `-z` cross-section axis.
fn run_gravity_cantilever(rot_x_deg: f64) -> CaseResult {
    let (l, h, e, nu, rho, g) = (1.0f64, 0.05f64, 205.0e9f64, 0.28f64, 7870.0f64, 9.81f64);
    let path = std::env::temp_dir()
        .join(format!("omp_cantilever_grav_{}_{}.msh", std::process::id(), rot_x_deg.round() as i32))
        .to_string_lossy()
        .to_string();
    write_rotated_box_hex20(&path, l, h, 40, 2, 2, rot_x_deg);

    let mut bld = B::new("cantilever gravity", "");
    let beam = bld.add(
        "fe_solid",
        "Beam",
        300.0,
        100.0,
        &[
            ("element", ch("Hexa 20 (corotational)")),
            ("E", n(e)),
            ("nu", n(nu)),
            ("rho", n(rho)),
            ("beta", n(0.0)),
            ("ray_alpha", n(0.0)),
            ("gravity", b(true)),
        ],
    );
    bld.set_fe(
        beam,
        FePart {
            dim: PartDim::Solid,
            features: vec![union(Shape::VolumeMesh { path: path.clone(), scale: 1.0, offset: [0.0; 3] })],
            plane: Plane::default(),
            areas: vec![
                plane_area("root", [0.0; 3], [1.0, 0.0, 0.0]),
                plane_area("tip", [l, 0.0, 0.0], [1.0, 0.0, 0.0]),
            ],
        },
    );
    let root = bld.add("fixed_support", "Root", 100.0, 100.0, &[]);
    bld.con(root, "to", beam, "root");

    let (sx, cx) = rot_x_deg.to_radians().sin_cos();
    let mut prj = bld.p;
    static_study(&mut prj);
    prj.study.static_nonlinear = false;
    // R_x(rot_x_deg) * [0, 0, -g] = [0, +g * sin(theta), -g * cos(theta)].
    prj.study.gravity = [0.0, g * sx, -g * cx];
    let r = run(&prj, 0);
    let _ = std::fs::remove_file(&path);
    r
}

#[test]
fn cantilever_gravity_unrotated_and_rotated() {
    let (l, h, e, rho, g) = (1.0f64, 0.05f64, 205.0e9f64, 7870.0f64, 9.81f64);
    let w = rho * h * h * g;
    let inertia = h.powi(4) / 12.0;
    let delta_eb = -w * l.powi(4) / (8.0 * e * inertia);

    // 1. Axis-aligned cantilever
    let r0 = run_gravity_cantilever(0.0);
    let uz0 = last(&r0, "Beam", "tip mean displacement z");
    let fz0 = last(&r0, "Root", "reaction Fz");
    assert_rel_below(uz0, delta_eb, 0.01, "unrotated cantilever tip z vs Roark -w*L^4/(8*E*I)");
    assert_rel_below(fz0, w * l, 1e-3, "unrotated cantilever root reaction Fz vs weight");

    // 2. Rotated +45 deg around +X with gravity rotated identically
    let r45 = run_gravity_cantilever(45.0);
    let uy45 = last(&r45, "Beam", "tip mean displacement y");
    let uz45 = last(&r45, "Beam", "tip mean displacement z");
    // Component along local +z = [0, -sin 45, cos 45] (opposite gravity [0, +sin 45, -cos 45])
    let u_local_z = -uy45 * FRAC_1_SQRT_2 + uz45 * FRAC_1_SQRT_2;
    // Component perpendicular to gravity in the y-z plane: [0, cos 45, sin 45]
    let u_perp = uy45 * FRAC_1_SQRT_2 + uz45 * FRAC_1_SQRT_2;

    assert_rel_below(u_local_z, delta_eb, 0.01, "rotated 45 deg tip deflection vs Roark -w*L^4/(8*E*I)");
    assert_rel_below(u_local_z, uz0, 1e-4, "rotation invariance: rotated vs unrotated tip deflection");
    assert_abs_below(u_perp, 0.0, 1e-4 * delta_eb.abs(), "rotated cantilever transverse drift");
}

/// Writes a structured 5-block O-grid `Hexa 20` (Gmsh v2 type 17) mesh for a solid circular
/// cylinder of radius `r` and length `l` along the +Z axis (`z in [0, l]`). Curved mid-edge nodes
/// lie on the exact outer cylinder `r`, giving < 0.08 % cross-section area error at `ns = 2`.
fn write_ogrid_cylinder_z_hex20(path: &str, r: f64, l: f64, ns: usize, nz: usize) {
    let a = 0.48 * r;
    let map_block = |blk: usize, u: f64, v: f64| -> (f64, f64) {
        if blk == 0 {
            return (a * (2.0 * u - 1.0), a * (2.0 * v - 1.0));
        }
        let th0 = (blk - 1) as f64 * FRAC_PI_2 - FRAC_PI_4;
        let th = th0 + v * FRAC_PI_2;
        let (xi, yi) = match blk {
            1 => (a, a * (2.0 * v - 1.0)),
            2 => (a * (1.0 - 2.0 * v), a),
            3 => (-a, a * (1.0 - 2.0 * v)),
            _ => (a * (2.0 * v - 1.0), -a),
        };
        let (xo, yo) = (r * th.cos(), r * th.sin());
        ((1.0 - u) * xi + u * xo, (1.0 - u) * yi + u * yo)
    };

    let mut pts: Vec<[f64; 3]> = Vec::new();
    let mut lut: HashMap<(i64, i64, i64), usize> = HashMap::new();
    let mut get_id = |p: [f64; 3]| -> usize {
        let key = ((p[0] * 1e7).round() as i64, (p[1] * 1e7).round() as i64, (p[2] * 1e7).round() as i64);
        if let Some(&id) = lut.get(&key) {
            id
        } else {
            pts.push(p);
            let id = pts.len();
            lut.insert(key, id);
            id
        }
    };

    let c_idx = [
        [0usize, 0, 0],
        [2, 0, 0],
        [2, 2, 0],
        [0, 2, 0],
        [0, 0, 2],
        [2, 0, 2],
        [2, 2, 2],
        [0, 2, 2],
    ];
    let edges = [(0, 1), (0, 3), (0, 4), (1, 2), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 7), (5, 6), (6, 7)];
    let mut elems: Vec<[usize; 20]> = Vec::new();

    for blk in 0..5 {
        for i in 0..ns {
            for j in 0..ns {
                for k in 0..nz {
                    let pt = |d: [usize; 3]| -> [f64; 3] {
                        let u = (2 * i + d[0]) as f64 / (2 * ns) as f64;
                        let v = (2 * j + d[1]) as f64 / (2 * ns) as f64;
                        let z = l * (2 * k + d[2]) as f64 / (2 * nz) as f64;
                        let (x, y) = map_block(blk, u, v);
                        [x, y, z]
                    };
                    let mut ids = [0usize; 20];
                    for (m, &d) in c_idx.iter().enumerate() {
                        ids[m] = get_id(pt(d));
                    }
                    for (m, &(p, q)) in edges.iter().enumerate() {
                        let dm = [
                            (c_idx[p][0] + c_idx[q][0]) / 2,
                            (c_idx[p][1] + c_idx[q][1]) / 2,
                            (c_idx[p][2] + c_idx[q][2]) / 2,
                        ];
                        ids[8 + m] = get_id(pt(dm));
                    }
                    elems.push(ids);
                }
            }
        }
    }

    let mut s = format!("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{}\n", pts.len());
    for (idx, p) in pts.iter().enumerate() {
        s += &format!("{} {:.15e} {:.15e} {:.15e}\n", idx + 1, p[0], p[1], p[2]);
    }
    s += &format!("$EndNodes\n$Elements\n{}\n", elems.len());
    for (idx, e) in elems.iter().enumerate() {
        let joined = e.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" ");
        s += &format!("{} 17 2 0 1 {joined}\n", idx + 1);
    }
    s += "$EndElements\n";
    std::fs::write(path, s).expect("write O-grid cylinder mesh");
}

#[test]
fn circular_shaft_under_torque() {
    let (l, rad, e, nu, torque) = (0.5f64, 0.1f64, 208.0e9f64, 0.3f64, 50_000.0f64);
    let g = e / (2.0 * (1.0 + nu));
    let j_polar = PI * rad.powi(4) / 2.0;
    let theta_exact = torque * l / (g * j_polar);
    let u_rim_exact = rad * theta_exact;
    let tau_max_exact = torque * rad / j_polar;

    let path = std::env::temp_dir()
        .join(format!("omp_circular_shaft_torque_{}.msh", std::process::id()))
        .to_string_lossy()
        .to_string();
    write_ogrid_cylinder_z_hex20(&path, rad, l, 2, 4);

    let mut bld = B::new("circular shaft torque", "");
    let shaft = bld.add(
        "fe_solid",
        "Shaft",
        300.0,
        100.0,
        &[
            ("element", ch("Hexa 20 (corotational)")),
            ("E", n(e)),
            ("nu", n(nu)),
            ("rho", n(7800.0)),
            ("beta", n(0.0)),
            ("ray_alpha", n(0.0)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(
        shaft,
        FePart {
            dim: PartDim::Solid,
            features: vec![union(Shape::VolumeMesh { path: path.clone(), scale: 1.0, offset: [0.0; 3] })],
            plane: Plane::default(),
            areas: vec![
                plane_area("root", [0.0; 3], [0.0, 0.0, 1.0]),
                plane_area("tip", [0.0, 0.0, l], [0.0, 0.0, 1.0]),
                near_area("rim", [rad, 0.0, l]),
            ],
        },
    );
    bld.fix(shaft, "root", 100.0, 100.0);

    let ref_body = bld.add(
        "body",
        "Reference",
        700.0,
        100.0,
        &[("mass_mode", ch("Point mass")), ("mass", n(0.01)), ("pos", v3(0.0, 0.0, l))],
    );
    let rbe3 = bld.add("fe_rbe3", "RBE3", 500.0, 100.0, &[]);
    bld.con(rbe3, "nodes", shaft, "tip");
    bld.con(rbe3, "ref", ref_body, "frame");

    let moment = bld.add(
        "force",
        "Torque",
        700.0,
        240.0,
        &[("type", ch("Moment")), ("dir", v3(0.0, 0.0, torque)), ("fn", f(FnSpec::Const { v: 1.0 }))],
    );
    bld.con(moment, "to", ref_body, "frame");

    let mut prj = bld.p;
    static_study(&mut prj);
    prj.study.static_nonlinear = false;
    prj.study.store_stress_tensor = Some(true);
    let r = run(&prj, 0);
    let _ = std::fs::remove_file(&path);

    let theta_got = last(&r, "Reference", "orientation yaw (Z)").to_radians();
    let u_rim_got = last(&r, "Shaft", "rim displacement y");
    let tz_react = last(&r, "RBE3", "reaction Tz").abs();

    assert_rel_below(theta_got, theta_exact, 0.01, "shaft end twist vs T*L/(G*J)");
    assert_rel_below(u_rim_got, u_rim_exact, 0.01, "rim tangential displacement vs R*theta");
    assert_rel_below(tz_react, torque, 1e-3, "RBE3 reaction torque vs applied T");

    // Outer-surface shear stress from SPR nodal stress recovery in the Saint-Venant interior
    // (0.25*L <= z <= 0.75*L, r >= 0.99*R). Pure torsion gives tau_ztheta = sqrt(sxz^2 + syz^2).
    // Voigt order: [sxx, syy, szz, sxy, syz, sxz].
    let frame = r
        .stress_tensors
        .iter()
        .rev()
        .find(|f| f.part == "Shaft")
        .expect("Shaft stress tensor frame");
    assert!(!frame.nodal_tensors.is_empty(), "SPR nodal stress tensors missing for Shaft");
    let outer_taus: Vec<f64> = frame
        .nodal_tensors
        .iter()
        .zip(&frame.nodal_coords)
        .filter(|(_, c)| {
            let rr = (c[0] as f64).hypot(c[1] as f64);
            let zz = c[2] as f64;
            rr >= 0.99 * rad && zz >= 0.24 * l && zz <= 0.76 * l
        })
        .map(|(t, _)| (t[4] as f64).hypot(t[5] as f64))
        .collect();
    assert!(!outer_taus.is_empty(), "no outer-surface mid-span nodes found for torsion stress check");
    let tau_mean = outer_taus.iter().sum::<f64>() / outer_taus.len() as f64;
    // 3 % tolerance: 2-layer O-grid Hex20 with SPR boundary extrapolation on the curved outer surface.
    assert_rel_below(tau_mean, tau_max_exact, 0.03, "outer-surface shear stress vs T*R/J");
}
