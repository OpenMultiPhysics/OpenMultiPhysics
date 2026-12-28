//! Plane-strain thick-walled hollow cylinder (Lamé) and pinned steel bar swinging under gravity.
//!
//! 1. **Hollow cylinder in plane strain (Lamé / Code_Aster SSLV04 geometry)**:
//!    - 90 deg quarter sector (`r_i = 0.1 m`, `r_o = 0.2 m`, `h = 0.01 m`), `E = 200 GPa`,
//!      `nu = 0.3`, inner bore pressure `p_i = 60 MPa`.
//!    - Plane strain (`eps_zz = 0`) enforced by axial rollers `u_z = 0` on both `z = 0` and
//!      `z = h`, plus symmetry rollers `u_x = 0` on `x = 0` and `u_y = 0` on `y = 0`.
//!    - Exact Lamé plane-strain solution (Timoshenko & Goodier, *Theory of Elasticity*, §26 & §28):
//!      with `C = p_i * r_i^2 / (r_o^2 - r_i^2) = 20 MPa`,
//!      - `u_r(r_i) = ((1 + nu) / E) * C * ((1 - 2 * nu) * r_i + r_o^2 / r_i) = 5.7200e-5 m`
//!        (for contrast, open-end plane stress `sigma_zz = 0` gives `5.9000e-5 m`),
//!      - `sigma_rr(r_i) = -p_i = -60.0 MPa`,
//!      - `sigma_tt(r_i) = p_i * (r_o^2 + r_i^2) / (r_o^2 - r_i^2) = +100.0 MPa`,
//!      - `sigma_zz = nu * (sigma_rr + sigma_tt) = +12.0 MPa` (uniform across the wall).
//!
//! 2. **Pinned steel bar swinging under gravity**:
//!    - `1.0 x 0.1 x 0.1 m` steel bar (`E = 205 GPa`, `nu = 0.3`, `rho = 7870 kg/m^3`), hinged
//!      about the X axis at the origin (`fe_rbe2` coupling the pivot face to a reference body on a
//!      grounded `revolute` joint), released from rest at `theta_0 = 45 deg` from vertical upward
//!      (`+z`) under `g = 9.81 m/s^2` in `-z`.
//!    - Rigid-body energy conservation at the bottom of the swing (`theta = 180 deg`; Nelson et al.,
//!      *Schaum's Outline of Engineering Mechanics: Dynamics*):
//!      - Slender-rod formula (`I_O = m * L^2 / 3`):
//!        `omega = sqrt((3 * g / L) * (cos 45 deg - cos 180 deg)) = 7.08803 rad/s`,
//!        `v_tip = L * omega = 7.08803 m/s`.
//!      - Exact 3D rectangular prism inertia (`I_O = m * (L^2 / 3 + b^2 / 12)` for `b = 0.1 m`):
//!        `omega_3d = sqrt(g * L * (cos 45 deg + 1) / (L^2 / 3 + b^2 / 12)) = 7.07919 rad/s`,
//!        `v_tip_3d = 7.07919 m/s` (-0.125 % from the slender-rod value), reached at `t ~= 0.626 s`.

use crate::common::*;
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, FRAC_PI_4};

/// Structured polar quarter-annulus `Hexa 20` (Gmsh v2 type 17) mesh with curved mid-edge nodes
/// lying on exact concentric circles. Returns element centroids in element index order.
fn write_quarter_annulus_hex20(
    path: &str,
    ri: f64,
    ro: f64,
    h: f64,
    nr: usize,
    nt: usize,
) -> Vec<[f64; 3]> {
    let (na, nb, nc) = (2 * nr, 2 * nt, 2usize);
    let nid = |a: usize, b: usize, c: usize| (a * (nb + 1) + b) * (nc + 1) + c + 1;
    let n_nodes = (na + 1) * (nb + 1) * (nc + 1);
    let mut coords = vec![[0.0f64; 3]; n_nodes + 1];
    let mut s = format!("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{n_nodes}\n");
    for a in 0..=na {
        let r = ri + (ro - ri) * a as f64 / na as f64;
        for b in 0..=nb {
            let th = FRAC_PI_2 * b as f64 / nb as f64;
            for c in 0..=nc {
                let z = h * c as f64 / nc as f64;
                let id = nid(a, b, c);
                let p = [r * th.cos(), r * th.sin(), z];
                coords[id] = p;
                s += &format!("{id} {:.15e} {:.15e} {:.15e}\n", p[0], p[1], p[2]);
            }
        }
    }
    s += "$EndNodes\n";

    let corner = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]];
    let mid = |p: [usize; 3], q: [usize; 3]| [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2, (p[2] + q[2]) / 2];
    let edges = [(0, 1), (0, 3), (0, 4), (1, 2), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 7), (5, 6), (6, 7)];

    let mut elems: Vec<Vec<usize>> = Vec::with_capacity(nr * nt);
    let mut cents: Vec<[f64; 3]> = Vec::with_capacity(nr * nt);
    for i in 0..nr {
        for j in 0..nt {
            let cell: Vec<[usize; 3]> = corner.iter().map(|d| [2 * (i + d[0]), 2 * (j + d[1]), 2 * d[2]]).collect();
            let mut vs: Vec<usize> = cell.iter().map(|p| nid(p[0], p[1], p[2])).collect();
            let r_mid = ri + (ro - ri) * (i as f64 + 0.5) / nr as f64;
            let th_mid = FRAC_PI_2 * (j as f64 + 0.5) / nt as f64;
            let c = [r_mid * th_mid.cos(), r_mid * th_mid.sin(), 0.5 * h];
            vs.extend(edges.iter().map(|&(p, q)| {
                let m = mid(cell[p], cell[q]);
                nid(m[0], m[1], m[2])
            }));
            elems.push(vs);
            cents.push(c);
        }
    }
    s += &format!("$Elements\n{}\n", elems.len());
    for (idx, vs) in elems.iter().enumerate() {
        let joined = vs.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" ");
        s += &format!("{} 17 2 0 1 {joined}\n", idx + 1);
    }
    s += "$EndElements\n";
    std::fs::write(path, s).expect("write plane-strain cylinder mesh");
    cents
}

fn lagrange3(x: f64, xs: [f64; 3], ys: [f64; 3]) -> f64 {
    let mut sum = 0.0;
    for a in 0..3 {
        let mut l = 1.0;
        for b in 0..3 {
            if a != b {
                l *= (x - xs[b]) / (xs[a] - xs[b]);
            }
        }
        sum += l * ys[a];
    }
    sum
}

#[test]
fn hollow_cylinder_plane_strain_lame() {
    let (ri, ro, h, e, nu, p_in) = (0.1f64, 0.2f64, 0.01f64, 200.0e9f64, 0.3f64, 60.0e6f64);
    let (nr, nt) = (10usize, 8usize);

    let c_lame = p_in * ri * ri / (ro * ro - ri * ri);
    let ur_exact = ((1.0 + nu) / e) * c_lame * ((1.0 - 2.0 * nu) * ri + ro * ro / ri);
    let srr_exact = -p_in;
    let stt_exact = p_in * (ro * ro + ri * ri) / (ro * ro - ri * ri);
    let szz_exact = nu * (srr_exact + stt_exact);
    let fx_exact = p_in * ri * h;

    let path = std::env::temp_dir()
        .join(format!("omp_plane_strain_lame_{}.msh", std::process::id()))
        .to_string_lossy()
        .to_string();
    let cents = write_quarter_annulus_hex20(&path, ri, ro, h, nr, nt);

    let bore = Area {
        name: "bore".into(),
        sel: vec![Selector::Sphere { center: [0.0, 0.0, 0.5 * h], r: ri.hypot(0.5 * h) + 1e-4 }],
        surface_only: true,
    };

    let mut bld = B::new("plane strain cylinder", "");
    let cyl = bld.add(
        "fe_solid",
        "Cylinder",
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
        cyl,
        FePart {
            dim: PartDim::Solid,
            features: vec![union(Shape::VolumeMesh { path: path.clone(), scale: 1.0, offset: [0.0; 3] })],
            plane: Plane::default(),
            areas: vec![
                bore,
                near_area("bore_x", [ri, 0.0, 0.5 * h]),
                plane_area("x0", [0.0; 3], [1.0, 0.0, 0.0]),
                plane_area("y0", [0.0; 3], [0.0, 1.0, 0.0]),
                plane_area("z0", [0.0; 3], [0.0, 0.0, 1.0]),
                plane_area("z1", [0.0, 0.0, h], [0.0, 0.0, 1.0]),
            ],
        },
    );
    for (k, (area, mask)) in [("x0", "cx"), ("y0", "cy"), ("z0", "cz"), ("z1", "cz")].iter().enumerate() {
        let prm: Vec<(&str, Value)> =
            ["cx", "cy", "cz", "crx", "cry", "crz"].iter().map(|c| (*c, b(c == mask))).collect();
        let sp = bld.add("fixed_support", &format!("Roller {area}"), 100.0, 60.0 + 60.0 * k as f32, &prm);
        bld.con(sp, "to", cyl, area);
    }
    let pr = bld.add("pressure", "InnerPressure", 500.0, 100.0, &[("p", n(p_in)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(pr, "surface", cyl, "bore");

    let mut prj = bld.p;
    static_study(&mut prj);
    prj.study.static_nonlinear = false;
    prj.study.store_stress_tensor = Some(true);
    let r = run(&prj, 0);
    let _ = std::fs::remove_file(&path);

    let fx_got = last(&r, "InnerPressure", "resultant force x");
    let ur_got = last(&r, "Cylinder", "bore_x displacement x");
    assert_rel_below(fx_got, fx_exact, 1e-4, "quarter bore pressure resultant Fx vs p*ri*h");
    assert_rel_below(ur_got, ur_exact, 0.005, "plane-strain bore displacement u_r(ri) vs Lamé");

    // Extrapolate element-centroid radial/hoop stresses along the y ~= 0 sector (j = 0) to r = r_i.
    // Convert each centroid tensor [sxx, syy, szz, sxy, syz, sxz] to polar (sigma_rr, sigma_tt).
    let frame = r
        .stress_tensors
        .iter()
        .rev()
        .find(|f| f.part == "Cylinder")
        .expect("Cylinder stress tensor frame");
    assert_eq!(frame.tensors.len(), cents.len(), "element count mismatch");

    let polar_stress = |idx: usize| -> (f64, f64, f64) {
        let c = cents[idx];
        let r_c = c[0].hypot(c[1]);
        let (ct, st) = (c[0] / r_c, c[1] / r_c);
        let t = frame.tensors[idx];
        let (sxx, syy, sxy) = (t[0] as f64, t[1] as f64, t[3] as f64);
        let srr = sxx * ct * ct + syy * st * st + 2.0 * sxy * ct * st;
        let stt = sxx * st * st + syy * ct * ct - 2.0 * sxy * ct * st;
        (r_c, srr, stt)
    };
    let (r0, srr0, stt0) = polar_stress(0);
    let (r1, srr1, stt1) = polar_stress(nt);
    let (r2, srr2, stt2) = polar_stress(2 * nt);
    let srr_bore = lagrange3(ri, [r0, r1, r2], [srr0, srr1, srr2]);
    let stt_bore = lagrange3(ri, [r0, r1, r2], [stt0, stt1, stt2]);
    let szz_mean = frame.tensors.iter().map(|t| t[2] as f64).sum::<f64>() / frame.tensors.len() as f64;

    assert_rel_below(srr_bore, srr_exact, 0.01, "plane-strain bore radial stress sigma_rr(ri)");
    assert_rel_below(stt_bore, stt_exact, 0.01, "plane-strain bore hoop stress sigma_tt(ri)");
    assert_rel_below(szz_mean, szz_exact, 0.01, "plane-strain axial stress sigma_zz = nu*(srr + stt)");
}

/// Writes a structured `Hexa 8` (Gmsh v2 type 5) mesh for a `w x w x l` bar
/// (`x, y in [-w/2, +w/2]`, `z in [0, l]`) rigidly rotated by `rot_x_deg` about the +X axis.
/// Preserves exact right-handed element orientation (`det(R_x) = +1`) and puts exact nodes at the
/// pivot face center `(0, 0, 0)` and free tip center `R_x * [0, 0, l]`.
fn write_rotated_bar_hex8(path: &str, w: f64, l: f64, nw: usize, nl: usize, rot_x_deg: f64) {
    let (sx, cx) = rot_x_deg.to_radians().sin_cos();
    let nid = |i: usize, j: usize, k: usize| (i * (nw + 1) + j) * (nl + 1) + k + 1;
    let n_nodes = (nw + 1) * (nw + 1) * (nl + 1);
    let mut s = format!("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{n_nodes}\n");
    for i in 0..=nw {
        let x = -0.5 * w + w * i as f64 / nw as f64;
        for j in 0..=nw {
            let yl = -0.5 * w + w * j as f64 / nw as f64;
            for k in 0..=nl {
                let zl = l * k as f64 / nl as f64;
                let y = yl * cx - zl * sx;
                let z = yl * sx + zl * cx;
                s += &format!("{} {:.15e} {:.15e} {:.15e}\n", nid(i, j, k), x, y, z);
            }
        }
    }
    s += &format!("$EndNodes\n$Elements\n{}\n", nw * nw * nl);
    let mut elem_id = 0usize;
    for i in 0..nw {
        for j in 0..nw {
            for k in 0..nl {
                elem_id += 1;
                let c = [
                    nid(i, j, k),
                    nid(i + 1, j, k),
                    nid(i + 1, j + 1, k),
                    nid(i, j + 1, k),
                    nid(i, j, k + 1),
                    nid(i + 1, j, k + 1),
                    nid(i + 1, j + 1, k + 1),
                    nid(i, j + 1, k + 1),
                ];
                let joined = c.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" ");
                s += &format!("{elem_id} 5 2 0 1 {joined}\n");
            }
        }
    }
    s += "$EndElements\n";
    std::fs::write(path, s).expect("write rotated pinned bar mesh");
}

#[test]
fn pinned_bar_swing_under_gravity() {
    let (l, w, e, nu, rho, g) = (1.0f64, 0.1f64, 205.0e9f64, 0.3f64, 7870.0f64, 9.81f64);
    let th0 = FRAC_PI_4;
    // Exact 3D rectangular bar energy-conservation angular speed & tip speed at theta = 180 deg.
    let omega_3d = (g * l * (th0.cos() + 1.0) / (l * l / 3.0 + w * w / 12.0)).sqrt();
    let v_tip_3d = l * omega_3d;
    let v_tip_slender = (3.0 * g * l * (th0.cos() + 1.0)).sqrt();

    // Structured 2x2x20 Hex8 bar with pivot end face centered at (0, 0, 0), rotated -45 deg about X
    // so local +Z points along [0, +1/sqrt(2), +1/sqrt(2)] (45 deg from +Z).
    let bar_axis = [0.0, FRAC_1_SQRT_2, FRAC_1_SQRT_2];
    let tip_pt = [0.0, l * FRAC_1_SQRT_2, l * FRAC_1_SQRT_2];
    let path = std::env::temp_dir()
        .join(format!("omp_pinned_bar_swing_{}.msh", std::process::id()))
        .to_string_lossy()
        .to_string();
    write_rotated_bar_hex8(&path, w, l, 2, 20, -45.0);

    let mut bld = B::new("pinned bar swing", "");
    let bar = bld.add(
        "fe_solid",
        "Bar",
        300.0,
        100.0,
        &[
            ("element", ch("Hexa 8 (corotational)")),
            ("E", n(e)),
            ("nu", n(nu)),
            ("rho", n(rho)),
            ("beta", n(0.0)),
            ("ray_alpha", n(0.0)),
            ("gravity", b(true)),
        ],
    );
    bld.set_fe(
        bar,
        FePart {
            dim: PartDim::Solid,
            features: vec![union(Shape::VolumeMesh { path: path.clone(), scale: 1.0, offset: [0.0; 3] })],
            plane: Plane::default(),
            areas: vec![
                plane_area("pivot_face", [0.0; 3], bar_axis),
                near_area("tip_center", tip_pt),
            ],
        },
    );

    let hub = bld.add(
        "body",
        "PivotHub",
        500.0,
        100.0,
        &[("mass_mode", ch("Point mass")), ("mass", n(1e-4)), ("pos", v3(0.0, 0.0, 0.0))],
    );
    let rbe2 = bld.add("fe_rbe2", "PivotRBE2", 400.0, 100.0, &[]);
    bld.con(rbe2, "nodes", bar, "pivot_face");
    bld.con(rbe2, "ref", hub, "frame");

    let gnd = bld.add("ground", "Ground", 700.0, 100.0, &[]);
    let hinge = bld.add(
        "revolute",
        "Pin",
        600.0,
        100.0,
        &[
            ("loc_mode", ch("Absolute")),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("axis_mode", ch("Absolute")),
            ("axis", v3(1.0, 0.0, 0.0)),
        ],
    );
    bld.con(hinge, "A", hub, "frame");
    bld.con(hinge, "B", gnd, "frame");

    let mut prj = bld.p;
    prj.study.kind = StudyKind::Transient;
    prj.study.gravity = [0.0, 0.0, -g];
    prj.study.t_end = 0.72;
    prj.study.dt = 2.0e-3;
    prj.study.out_dt = 2.0e-3;
    prj.study.integrator = Integrator::Hht;
    let r = run(&prj, 0);
    let _ = std::fs::remove_file(&path);

    let v_tip = channel(&r, "Bar", "tip_center velocity |v|");
    let omega_hub = channel(&r, "PivotHub", "angular speed |ω|");
    let (idx_peak, v_peak) = v_tip
        .iter()
        .enumerate()
        .fold((0usize, 0.0f64), |acc, (k, &v)| if v > acc.1 { (k, v) } else { acc });
    let omega_peak = omega_hub.iter().copied().fold(0.0f64, f64::max);
    let t_peak = r.time[idx_peak];

    assert!(
        (0.58..=0.68).contains(&t_peak),
        "bottom-dead-center peak occurred at t = {t_peak:.4} s, expected near 0.626 s"
    );
    // 1.5 % tolerance on pivot angular speed and 2 % on tip speed: HHT time-step discretization
    // (dt = 2 ms) plus small elastic flexural oscillation superposed on the flexible steel bar.
    assert_rel_below(omega_peak, omega_3d, 0.015, "peak pivot angular speed vs 3D energy conservation");
    assert_rel_below(v_peak, v_tip_3d, 0.02, "peak tip speed vs 3D energy conservation");
    assert_rel_below(v_peak, v_tip_slender, 0.02, "peak tip speed vs slender-rod formula sqrt(3*g*L*(cos45+1))");
}
