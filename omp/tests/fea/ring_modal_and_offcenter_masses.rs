//! Free-free thick cylindrical ring natural frequencies (SDLS109) and circular cantilever with
//! off-center point masses (NAFEMS Test FV4).
//!
//! 1. **Free-free 3D thick cylindrical ring (thin-ring theory & Code_Aster SDLS109)**:
//!    - Ring dimensions: axial length `L = 0.05 m`, radial thickness `t = 0.048 m`, mean radius
//!      `R_m = 0.369 m` (`r_i = 0.345 m`, `r_o = 0.393 m`), `E = 185 GPa`, `nu = 0.3`,
//!      `rho = 7800 kg/m^3`, completely unsupported (6 rigid-body modes at 0 Hz).
//!    - Thin-ring closed-form upper bounds (Love, *A Treatise on the Mathematical Theory of
//!      Elasticity*; Blevins, *Formulas for Natural Frequency and Mode Shape*, Table 9-1):
//!      - In-plane flexural modes (`n = 2, 3`):
//!        `f_in(n) = (1/(2*pi)) * (n*(n^2 - 1)/sqrt(n^2 + 1)) * sqrt(E*I_in/(rho*A*R_m^4))`
//!        gives `211.65 Hz` (`n = 2`) and `598.64 Hz` (`n = 3`).
//!      - Out-of-plane flexural-torsional modes (`n = 2, 3`):
//!        `f_out(n) = (1/(2*pi)) * (n*(n^2 - 1)/sqrt(n^2 + E*I_out/(G*J))) * sqrt(E*I_out/(rho*A*R_m^4))`
//!        gives `208.14 Hz` (`n = 2`) and `605.39 Hz` (`n = 3`).
//!    - 3D thick-ring converged reference (Code_Aster validation case SDLS109, accounting for
//!      rotary inertia and transverse shear of `t/R_m = 0.13`, `L/R_m = 0.136`):
//!      four degenerate pairs: `205.89 Hz` (out-of-plane `n = 2`), `210.55 Hz` (in-plane `n = 2`),
//!      `587.92 Hz` (in-plane `n = 3`), and `588.88 Hz` (out-of-plane `n = 3`).
//!
//! 2. **Circular cantilever with two off-center point masses (NAFEMS Test FV4)**:
//!    - Reference: NAFEMS, *The Standard NAFEMS Benchmarks* (TNSB, Rev. 3), October 1990, Test FV4.
//!    - Straight circular cantilever along X: `L = 10.0 m`, diameter `D = 0.5 m` (`R = 0.25 m`),
//!      `E = 200 GPa`, `nu = 0.3`, `rho = 8000 kg/m^3`, clamped at `x = 0`.
//!    - Two off-center point masses rigidly connected to the free end (`x = 10.0 m`) via `fe_rbe2`
//!      and rigid links (`fixed_joint`): `10_000 kg` at `(10.0, +2.0, 0.0) m` and `1_000 kg` at
//!      `(10.0, -2.0, 0.0) m`.
//!    - First 6 natural frequencies (NAFEMS FV4 targets, also confirmed by 3D beam-element eigenanalysis):
//!      `1.723, 1.727, 7.413, 9.972, 18.155, 26.957 Hz`.

use crate::common::*;
use std::collections::HashMap;
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, TAU};

/// Writes a closed 360 deg cylindrical ring `Hexa 20` (Gmsh v2 type 17) mesh centered on the Z axis
/// (`r in [ri, ro]`, `z in [0, l]`) with periodic seam wrapping and curved quadratic arcs.
fn write_closed_ring_hex20(path: &str, ri: f64, ro: f64, l: f64, nr: usize, nt: usize, nz: usize) {
    let (na, nb, nc) = (2 * nr, 2 * nt, 2 * nz);
    // Periodic in b: index b in 0..nb wraps modulo nb so theta = 2*pi coincides with theta = 0.
    let nid = |a: usize, b: usize, c: usize| (a * nb + (b % nb)) * (nc + 1) + c + 1;
    let n_nodes = (na + 1) * nb * (nc + 1);
    let mut s = format!("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{n_nodes}\n");
    for a in 0..=na {
        let r = ri + (ro - ri) * a as f64 / na as f64;
        for b in 0..nb {
            let th = TAU * b as f64 / nb as f64;
            for c in 0..=nc {
                let z = l * c as f64 / nc as f64;
                let id = nid(a, b, c);
                s += &format!("{id} {:.15e} {:.15e} {:.15e}\n", r * th.cos(), r * th.sin(), z);
            }
        }
    }
    s += "$EndNodes\n";

    let corner = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]];
    let mid = |p: [usize; 3], q: [usize; 3]| [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2, (p[2] + q[2]) / 2];
    let edges = [(0, 1), (0, 3), (0, 4), (1, 2), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 7), (5, 6), (6, 7)];

    let mut elems: Vec<[usize; 20]> = Vec::with_capacity(nr * nt * nz);
    for i in 0..nr {
        for j in 0..nt {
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
    std::fs::write(path, s).expect("write closed ring mesh");
}

#[test]
fn free_thick_ring_modal_frequencies() {
    let (l, t, rm, e, nu, rho) = (0.05f64, 0.048f64, 0.369f64, 185.0e9f64, 0.3f64, 7800.0f64);
    let (ri, ro) = (rm - 0.5 * t, rm + 0.5 * t);

    // Thin-ring analytical upper bounds (Love / Blevins) for n = 2 and n = 3.
    let g = e / (2.0 * (1.0 + nu));
    let area = l * t;
    let i_in = l * t.powi(3) / 12.0;
    let i_out = t * l.powi(3) / 12.0;
    let (a_s, b_s) = (l.max(t), l.min(t));
    let r_s = b_s / a_s;
    let j_rect = a_s * b_s.powi(3) * (1.0 / 3.0 - 0.21 * r_s * (1.0 - r_s.powi(4) / 12.0));
    let f_in_thin = |n: f64| {
        (n * (n * n - 1.0) / (n * n + 1.0).sqrt()) * (e * i_in / (rho * area * rm.powi(4))).sqrt() / TAU
    };
    let f_out_thin = |n: f64| {
        (n * (n * n - 1.0) / (n * n + e * i_out / (g * j_rect)).sqrt())
            * (e * i_out / (rho * area * rm.powi(4))).sqrt()
            / TAU
    };

    let path = std::env::temp_dir()
        .join(format!("omp_thick_ring_modal_{}.msh", std::process::id()))
        .to_string_lossy()
        .to_string();
    write_closed_ring_hex20(&path, ri, ro, l, 2, 24, 2);

    let mut bld = B::new("free thick ring", "");
    let ring = bld.add(
        "fe_solid",
        "Ring",
        300.0,
        100.0,
        &[
            ("element", ch("Hexa 20 (corotational)")),
            ("E", n(e)),
            ("nu", n(nu)),
            ("rho", n(rho)),
            ("beta", n(0.0)),
            ("ray_alpha", n(0.0)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(
        ring,
        FePart {
            dim: PartDim::Solid,
            features: vec![union(Shape::VolumeMesh { path: path.clone(), scale: 1.0, offset: [0.0; 3] })],
            plane: Plane::default(),
            areas: vec![],
        },
    );

    let mut prj = bld.p;
    prj.study.kind = StudyKind::Modal;
    prj.study.gravity = [0.0; 3];
    prj.study.n_modes = 14; // 6 rigid-body modes + 8 elastic modes (4 degenerate pairs)
    let r = run(&prj, 0);
    let _ = std::fs::remove_file(&path);

    let rigid: Vec<f64> = r.modes.iter().map(|m| m.freq).filter(|&f| f < 1.0).collect();
    let elastic: Vec<f64> = r.modes.iter().map(|m| m.freq).filter(|&f| f >= 1.0).collect();
    assert_eq!(rigid.len(), 6, "free 3D ring must have 6 rigid-body modes, got {rigid:?}");
    assert!(elastic.len() >= 8, "expected at least 8 elastic modes, got {}", elastic.len());

    // Reference pairs from thick-ring 3D elasticity (SDLS109):
    // [out-of-plane n=2, in-plane n=2, in-plane n=3, out-of-plane n=3].
    let targets = [
        ("out-of-plane n=2", 205.89, f_out_thin(2.0), 0.02),
        ("in-plane n=2", 210.55, f_in_thin(2.0), 0.02),
        ("in-plane n=3", 587.92, f_in_thin(3.0), 0.025),
        ("out-of-plane n=3", 588.88, f_out_thin(3.0), 0.025),
    ];
    for (p, &(label, ref_hz, thin_upper, tol)) in targets.iter().enumerate() {
        let f_a = elastic[2 * p];
        let f_b = elastic[2 * p + 1];
        // Axisymmetry preserves degenerate pairs to tight numerical precision.
        assert_rel_below(f_a, f_b, 1e-3, &format!("ring pair degeneracy ({label})"));
        // 2 % / 2.5 % tolerance: 2x24x2 Hex20 discretization of thick ring (t/Rm = 0.13) and
        // finite wavelength resolution at n = 3 (8 quadratic elements per circumference wave).
        assert_rel_below(f_a, ref_hz, tol, &format!("ring {label} mode a vs thick-ring ref"));
        assert_rel_below(f_b, ref_hz, tol, &format!("ring {label} mode b vs thick-ring ref"));
        // Thick-ring shear & rotary inertia soften every mode below the thin-ring upper bound.
        assert!(
            f_a < 1.01 * thin_upper,
            "ring {label}: {f_a:.2} Hz exceeds thin-ring upper bound {thin_upper:.2} Hz"
        );
    }
}

/// Writes a structured 5-block O-grid `Hexa 20` (Gmsh v2 type 17) mesh for a solid circular
/// cylinder of radius `r` and length `l` along the +X axis (`x in [0, l]`).
fn write_ogrid_cylinder_x_hex20(path: &str, r: f64, l: f64, ns: usize, nx: usize) {
    let a = 0.48 * r;
    let map_block = |blk: usize, u: f64, v: f64| -> (f64, f64) {
        if blk == 0 {
            return (a * (2.0 * u - 1.0), a * (2.0 * v - 1.0));
        }
        let th0 = (blk - 1) as f64 * FRAC_PI_2 - FRAC_PI_4;
        let th = th0 + v * FRAC_PI_2;
        let (yi, zi) = match blk {
            1 => (a, a * (2.0 * v - 1.0)),
            2 => (a * (1.0 - 2.0 * v), a),
            3 => (-a, a * (1.0 - 2.0 * v)),
            _ => (a * (2.0 * v - 1.0), -a),
        };
        let (yo, zo) = (r * th.cos(), r * th.sin());
        ((1.0 - u) * yi + u * yo, (1.0 - u) * zi + u * zo)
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

    // Right-handed mapping (p = y, q = z, s = x): e_y x e_z = +e_x so element Jacobians are positive.
    for blk in 0..5 {
        for i in 0..ns {
            for j in 0..ns {
                for k in 0..nx {
                    let pt = |d: [usize; 3]| -> [f64; 3] {
                        let u = (2 * i + d[0]) as f64 / (2 * ns) as f64;
                        let v = (2 * j + d[1]) as f64 / (2 * ns) as f64;
                        let x = l * (2 * k + d[2]) as f64 / (2 * nx) as f64;
                        let (y, z) = map_block(blk, u, v);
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
    std::fs::write(path, s).expect("write O-grid cantilever mesh");
}

#[test]
fn nafems_fv4_cantilever_offcenter_masses() {
    let (l, r, e, nu, rho) = (10.0f64, 0.25f64, 200.0e9f64, 0.3f64, 8000.0f64);

    let path = std::env::temp_dir()
        .join(format!("omp_nafems_fv4_{}.msh", std::process::id()))
        .to_string_lossy()
        .to_string();
    write_ogrid_cylinder_x_hex20(&path, r, l, 2, 12);

    let mut bld = B::new("NAFEMS FV4", "");
    let beam = bld.add(
        "fe_solid",
        "Beam",
        250.0,
        100.0,
        &[
            ("element", ch("Hexa 20 (corotational)")),
            ("E", n(e)),
            ("nu", n(nu)),
            ("rho", n(rho)),
            ("beta", n(0.0)),
            ("ray_alpha", n(0.0)),
            ("gravity", b(false)),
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
    bld.fix(beam, "root", 80.0, 100.0);

    // Couple the tip face via a single RBE2 to a negligible-mass tip frame, then weld both
    // off-center point masses rigidly to it (avoids redundant constraints on the same node set).
    let tip_frame = bld.add(
        "body",
        "TipFrame",
        550.0,
        100.0,
        &[("mass_mode", ch("Point mass")), ("mass", n(1e-4)), ("pos", v3(l, 0.0, 0.0))],
    );
    let rbe2 = bld.add("fe_rbe2", "TipRBE2", 400.0, 100.0, &[]);
    bld.con(rbe2, "nodes", beam, "tip");
    bld.con(rbe2, "ref", tip_frame, "frame");

    let m1 = bld.add(
        "body",
        "Mass10000",
        800.0,
        40.0,
        &[("mass_mode", ch("Point mass")), ("mass", n(10_000.0)), ("pos", v3(l, 2.0, 0.0))],
    );
    let j1 = bld.add(
        "fixed_joint",
        "Arm1",
        680.0,
        40.0,
        &[("loc_mode", ch("Absolute")), ("pos", v3(l, 2.0, 0.0))],
    );
    bld.con(j1, "A", tip_frame, "frame");
    bld.con(j1, "B", m1, "frame");

    let m2 = bld.add(
        "body",
        "Mass1000",
        800.0,
        160.0,
        &[("mass_mode", ch("Point mass")), ("mass", n(1_000.0)), ("pos", v3(l, -2.0, 0.0))],
    );
    let j2 = bld.add(
        "fixed_joint",
        "Arm2",
        680.0,
        160.0,
        &[("loc_mode", ch("Absolute")), ("pos", v3(l, -2.0, 0.0))],
    );
    bld.con(j2, "A", tip_frame, "frame");
    bld.con(j2, "B", m2, "frame");

    let mut prj = bld.p;
    prj.study.kind = StudyKind::Modal;
    prj.study.gravity = [0.0; 3];
    prj.study.n_modes = 6;
    let res = run(&prj, 0);
    let _ = std::fs::remove_file(&path);

    assert!(res.modes.len() >= 6, "expected 6 modes for NAFEMS FV4, got {}", res.modes.len());
    let targets = [1.723f64, 1.727, 7.413, 9.972, 18.155, 26.957];
    let freqs: Vec<f64> = res.modes.iter().take(6).map(|m| m.freq).collect();

    // Closely spaced first bending pair: XY bending carries the rotary inertia of the +-2 m Y-offset
    // masses about Z and therefore lies strictly below the XZ bending mode.
    assert!(freqs[0] < freqs[1], "NAFEMS FV4 mode 1 ({:.4} Hz) must lie below mode 2 ({:.4} Hz)", freqs[0], freqs[1]);
    for (k, (&got, &target)) in freqs.iter().zip(&targets).enumerate() {
        // 2.5 % tolerance: 3D Hex20 continuum with rigid RBE2 end face vs NAFEMS FV4 beam target.
        assert_rel_below(got, target, 0.025, &format!("NAFEMS FV4 mode {}", k + 1));
    }
}
