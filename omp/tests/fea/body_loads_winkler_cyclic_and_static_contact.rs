//! 3D FEA body loads, Winkler elastic foundations, oblique planar rollers, cyclic symmetry ties,
//! solid initial velocity conservation, and quasi-static 3D FEA surface contact validation.
//!
//! References:
//! 1. **Centrifugal body load, oblique 45° roller, and 90° cyclic tie**: Timoshenko, S. P. &
//!    Goodier, J. N., *Theory of Elasticity*, 3rd ed., McGraw-Hill (1970), §31 (rotating annular
//!    disk, plane stress: $r_i = 0.10\,\text{m}$, $r_o = 0.20\,\text{m}$, $L_z = 0.02\,\text{m}$,
//!    $E = 200\,\text{GPa}$, $\nu = 0.3$, $\rho = 7850\,\text{kg/m}^3$, $\omega = 1000\,\text{rad/s}$):
//!    $$\sigma_\theta(r_i) = \frac{3+\nu}{4}\rho\omega^2\left(r_o^2 + \frac{1-\nu}{3+\nu} r_i^2\right)
//!      = 272.7875\,\text{MPa}, \qquad
//!      u_r(r_i) = \frac{r_i}{E}\sigma_\theta(r_i) = 1.36394\times 10^{-4}\,\text{m},$$
//!    $$\sigma_\theta(r_o) = \frac{3+\nu}{4}\rho\omega^2\left(r_i^2 + \frac{1-\nu}{3+\nu} r_o^2\right)
//!      = 119.7125\,\text{MPa}, \qquad
//!      u_r(r_o) = \frac{r_o}{E}\sigma_\theta(r_o) = 1.19713\times 10^{-4}\,\text{m}.$$
//! 2. **Spatial volume force expression**: 3D bar $[0, L]\times [0, w]^2$ ($\nu = 0$) under
//!    $f_x(x) = a x$: $u(x) = \frac{a}{2 E}(L^2 x - x^3/3)$, $u(L) = \frac{a L^3}{3 E}$,
//!    $u(L/2) = \frac{11 a L^3}{48 E}$, $R_x = -\frac{1}{2} a A L^2$.
//! 3. **Winkler elastic foundation (`fe_elastic_support`)**: stiff steel block ($0.4\times 0.4\times 0.2\,\text{m}$,
//!    $m = 249.6\,\text{kg}$, $A = 0.16\,\text{m}^2$) on grounded bed ($k_x = k_y = 2\times 10^5\,\text{N/m}^3$,
//!    $k_z = 2\times 10^6\,\text{N/m}^3$): pure vertical bounce $f_z = \frac{1}{2\pi}\sqrt{K_z/m} = 5.6987\,\text{Hz}$,
//!    pure yaw $f_{\theta z} = 1.8021\,\text{Hz}$, coupled sway-rocking pairs $1.7302\,\text{Hz}$ and $5.3087\,\text{Hz}$.
//! 4. **Solid initial velocity (`vel`)**: Newton's first law $\bar{\mathbf{u}}(t) = \mathbf{v}_0 t$ with zero stress.
//! 5. **Static 3D FEA surface contact (`StudyKind::Static`)**: two stacked elastic blocks ($E_1 = 10\,\text{MPa}$,
//!    $E_2 = 20\,\text{MPa}$) under uniform top pressure $p = 200\,\text{kPa}$: load transfer $F = p A = 500\,\text{N}$,
//!    uniaxial shortenings $\Delta L_1 = p L_1/E_1 = 1.0\,\text{mm}$ and $\Delta L_2 = p L_2/E_2 = 0.5\,\text{mm}$.

use crate::common::*;
use std::f64::consts::{FRAC_1_SQRT_2, PI};

const DISK_RI: f64 = 0.10;
const DISK_RO: f64 = 0.20;
const DISK_LZ: f64 = 0.02;
const DISK_E: f64 = 200.0e9;
const DISK_NU: f64 = 0.3;
const DISK_RHO: f64 = 7850.0;
const DISK_OMEGA: f64 = 1000.0;

/// Exact plane-stress Lamé rotating annular disk values: `(sigma_theta(ri), u_r(ri), u_r(ro))`.
fn lame_rotating_disk_exact() -> (f64, f64, f64) {
    let c = (3.0 + DISK_NU) / 4.0 * DISK_RHO * DISK_OMEGA * DISK_OMEGA;
    let ratio = (1.0 - DISK_NU) / (3.0 + DISK_NU);
    let st_ri = c * (DISK_RO * DISK_RO + ratio * DISK_RI * DISK_RI);
    let st_ro = c * (DISK_RI * DISK_RI + ratio * DISK_RO * DISK_RO);
    (st_ri, DISK_RI * st_ri / DISK_E, DISK_RO * st_ro / DISK_E)
}

/// Writes a structured geometrically graded `Hex8` Gmsh v2.2 annular disk sector
/// `r in [ri, ro]`, `theta in [0, sector_deg]`, `z in [0, lz]` with exact boundary coordinates
/// on `theta = 0`, `theta = 45°`, and `theta = 90°` so plane selectors and cyclic matching are exact.
fn write_annular_sector_hex8(
    path: &str,
    ri: f64,
    ro: f64,
    lz: f64,
    sector_deg: f64,
    nr: usize,
    nt: usize,
    nz: usize,
) {
    let alpha = sector_deg.to_radians();
    let nid = |ir: usize, it: usize, iz: usize| (ir * (nt + 1) + it) * (nz + 1) + iz + 1;
    let n_nodes = (nr + 1) * (nt + 1) * (nz + 1);
    let mut s = format!("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{n_nodes}\n");

    for ir in 0..=nr {
        // Geometric radial grading clusters elements slightly near the high-gradient bore r = ri.
        let r = ri * (ro / ri).powf(ir as f64 / nr as f64);
        for it in 0..=nt {
            let (ct, st) = if it == 0 {
                (1.0, 0.0)
            } else if it == nt && (sector_deg - 90.0).abs() < 1e-12 {
                (0.0, 1.0)
            } else if it == nt && (sector_deg - 45.0).abs() < 1e-12 {
                (FRAC_1_SQRT_2, FRAC_1_SQRT_2)
            } else {
                let th = alpha * it as f64 / nt as f64;
                (th.cos(), th.sin())
            };
            let x = r * ct;
            let y = r * st;
            for iz in 0..=nz {
                let z = lz * iz as f64 / nz as f64;
                let id = nid(ir, it, iz);
                s += &format!("{id} {x:.15e} {y:.15e} {z:.15e}\n");
            }
        }
    }
    s += "$EndNodes\n";

    let n_elems = nr * nt * nz;
    s += &format!("$Elements\n{n_elems}\n");
    let mut idx = 1usize;
    for ir in 0..nr {
        for it in 0..nt {
            for iz in 0..nz {
                let vs = [
                    nid(ir, it, iz),
                    nid(ir + 1, it, iz),
                    nid(ir + 1, it + 1, iz),
                    nid(ir, it + 1, iz),
                    nid(ir, it, iz + 1),
                    nid(ir + 1, it, iz + 1),
                    nid(ir + 1, it + 1, iz + 1),
                    nid(ir, it + 1, iz + 1),
                ];
                s += &format!(
                    "{idx} 5 2 0 1 {} {} {} {} {} {} {} {}\n",
                    vs[0], vs[1], vs[2], vs[3], vs[4], vs[5], vs[6], vs[7]
                );
                idx += 1;
            }
        }
    }
    s += "$EndElements\n";
    std::fs::write(path, s).expect("write annular sector Hex8 mesh");
}

#[test]
fn fe_body_load_centrifugal_lame_annular_disk() {
    let path = std::env::temp_dir()
        .join(format!("omp_centrifugal_q90_{}.msh", std::process::id()))
        .to_string_lossy()
        .to_string();
    write_annular_sector_hex8(&path, DISK_RI, DISK_RO, DISK_LZ, 90.0, 12, 10, 2);

    let mut bld = B::new("Centrifugal rotating annular disk", "");
    let disk = bld.add(
        "fe_solid",
        "Disk",
        300.0,
        150.0,
        &[
            ("element", ch("Hexa 8 (corotational)")),
            ("E", n(DISK_E)),
            ("nu", n(DISK_NU)),
            ("rho", n(DISK_RHO)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(
        disk,
        FePart {
            dim: PartDim::Solid,
            features: vec![u(Shape::VolumeMesh { path: path.clone(), scale: 1.0, offset: [0.0; 3] })],
            plane: Plane::default(),
            areas: vec![
                all_area("volume"),
                plane_area("x0", [0.0; 3], [1.0, 0.0, 0.0]),
                plane_area("y0", [0.0; 3], [0.0, 1.0, 0.0]),
                plane_area("z0", [0.0; 3], [0.0, 0.0, 1.0]),
                near_area("bore45", [DISK_RI * FRAC_1_SQRT_2, DISK_RI * FRAC_1_SQRT_2, 0.5 * DISK_LZ]),
                near_area("outer45", [DISK_RO * FRAC_1_SQRT_2, DISK_RO * FRAC_1_SQRT_2, 0.5 * DISK_LZ]),
            ],
        },
    );
    for (k, (area, axis)) in [("x0", "cx"), ("y0", "cy"), ("z0", "cz")].iter().enumerate() {
        let prm: Vec<(&str, Value)> =
            ["cx", "cy", "cz", "crx", "cry", "crz"].iter().map(|c| (*c, b(c == axis))).collect();
        let sup = bld.add("fixed_support", &format!("Roller_{area}"), 80.0, 60.0 + 90.0 * k as f32, &prm);
        bld.con(sup, "to", disk, area);
    }
    let bl = bld.add(
        "fe_body_load",
        "Centrifugal",
        520.0,
        150.0,
        &[
            ("mode", ch("Centrifugal")),
            ("omega", n(DISK_OMEGA)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("origin", v3(0.0, 0.0, 0.0)),
        ],
    );
    bld.con(bl, "region", disk, "volume");

    let mut prj = bld.p;
    static_study(&mut prj);
    prj.study.static_nonlinear = false;
    let r = run(&prj, 0);
    let _ = std::fs::remove_file(&path);

    let (st_ri_ex, ur_ri_ex, ur_ro_ex) = lame_rotating_disk_exact();
    let vol_ex = 0.25 * PI * (DISK_RO * DISK_RO - DISK_RI * DISK_RI) * DISK_LZ;
    let fx_ex = DISK_RHO * DISK_OMEGA * DISK_OMEGA * DISK_LZ * (DISK_RO.powi(3) - DISK_RI.powi(3)) / 3.0;

    let vol_got = last(&r, "Centrifugal", "loaded volume");
    let fx_got = last(&r, "Centrifugal", "resultant force x");
    let fy_got = last(&r, "Centrifugal", "resultant force y");
    let ur_ri_got = (last(&r, "Disk", "bore45 displacement x") + last(&r, "Disk", "bore45 displacement y")) * FRAC_1_SQRT_2;
    let ur_ro_got = (last(&r, "Disk", "outer45 displacement x") + last(&r, "Disk", "outer45 displacement y")) * FRAC_1_SQRT_2;
    let vm_max_got = last(&r, "Disk", "von Mises stress max");
    let s1_max_got = last(&r, "Disk", "max principal stress");

    measure("centrifugal_volume", vol_got, vol_ex);
    measure("centrifugal_fx", fx_got, fx_ex);
    measure("centrifugal_ur_ri", ur_ri_got, ur_ri_ex);
    measure("centrifugal_ur_ro", ur_ro_got, ur_ro_ex);
    measure("centrifugal_sigma_theta_ri", s1_max_got, st_ri_ex);

    // 1 % tolerance covers linear-facet polygonalization of the 10-segment circular arc (cos(pi/20) ~ 0.996).
    assert_rel_close(vol_got, vol_ex, 0.01, "Centrifugal quarter-disk volume");
    assert_rel_close(fx_got, fx_ex, 0.01, "Centrifugal quarter-disk resultant Fx");
    assert_rel_close(fy_got, fx_ex, 0.01, "Centrifugal quarter-disk resultant Fy");
    // 2 % tolerance covers Hex8 discretization and minor 3D thickness effect (lz / (ro - ri) = 0.2).
    assert_rel_close(ur_ri_got, ur_ri_ex, 0.02, "Centrifugal bore radial displacement u_r(ri)");
    assert_rel_close(ur_ro_got, ur_ro_ex, 0.02, "Centrifugal outer radial displacement u_r(ro)");
    // 6 % tolerance covers element-center evaluation at r_mid = 0.1030 m (exact sigma_vm(r_mid) is -4.1 % below bore).
    assert_rel_close(s1_max_got, st_ri_ex, 0.06, "Centrifugal peak hoop stress sigma_theta(ri)");
    assert_rel_close(vm_max_got, st_ri_ex, 0.06, "Centrifugal peak von Mises stress at bore");
}

#[test]
fn fe_body_load_spatial_volume_force_bar() {
    // Prismatic bar [0, L] x [0, w] x [0, w], nu = 0 (exact 1D axial elasticity in 3D),
    // clamped at x = 0, loaded by spatial body force fx(x) = a * x.
    // Exact: F_x = 0.5*a*A*L^2, u(x) = (a/(2E))*(L^2*x - x^3/3), sigma_x(0) = 0.5*a*L^2.
    let (l, w, e, a_coef) = (1.0_f64, 0.05_f64, 200.0e9_f64, 1.0e7_f64);
    let area = w * w;

    let mut bld = B::new("Spatial body force bar", "");
    let bar = bld.add(
        "fe_solid",
        "Bar",
        300.0,
        150.0,
        &[
            ("element", ch("Hexa 8 (corotational)")),
            ("size", n(0.05)),
            ("min_size", n(0.05)),
            ("E", n(e)),
            ("nu", n(0.0)),
            ("rho", n(7800.0)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(
        bar,
        solid_box(
            [0.0; 3],
            [l, w, w],
            vec![
                all_area("volume"),
                plane_area("root", [0.0; 3], [1.0, 0.0, 0.0]),
                plane_area("mid", [0.5 * l, 0.0, 0.0], [1.0, 0.0, 0.0]),
                plane_area("tip", [l, 0.0, 0.0], [1.0, 0.0, 0.0]),
            ],
        ),
    );
    let root = bld.add("fixed_support", "Root", 80.0, 150.0, &[]);
    bld.con(root, "to", bar, "root");
    let bl = bld.add("fe_body_load", "VolumeLoad", 520.0, 150.0, &[
        ("mode", ch("Volume force")),
        ("fx", Value::Text("1e7 * x".into())),
        ("fy", Value::Text("0".into())),
        ("fz", Value::Text("0".into())),
    ]);
    bld.con(bl, "region", bar, "volume");

    let mut prj = bld.p;
    static_study(&mut prj);
    prj.study.static_nonlinear = false;
    let r = run(&prj, 0);

    let fx_ex = 0.5 * a_coef * area * l * l;
    let u_mid_ex = 11.0 * a_coef * l.powi(3) / (48.0 * e);
    let u_tip_ex = a_coef * l.powi(3) / (3.0 * e);
    let sig_root_ex = 0.5 * a_coef * l * l;

    let fx_got = last(&r, "VolumeLoad", "resultant force x");
    let rx_got = last(&r, "Root", "reaction Fx");
    let u_mid_got = last(&r, "Bar", "mid mean displacement x");
    let u_tip_got = last(&r, "Bar", "tip mean displacement x");
    let vm_max_got = last(&r, "Bar", "von Mises stress max");

    measure("spatial_body_load_fx", fx_got, fx_ex);
    measure("spatial_body_load_root_rx", rx_got, -fx_ex);
    measure("spatial_body_load_u_mid", u_mid_got, u_mid_ex);
    measure("spatial_body_load_u_tip", u_tip_got, u_tip_ex);
    measure("spatial_body_load_sigma_root", vm_max_got, sig_root_ex);

    // 2x2x2 Gauss quadrature on Hex8 integrates linear f_x(x) = a*x times linear N_a(x) exactly.
    assert_rel_close(fx_got, fx_ex, 1e-6, "Spatial volume force resultant Fx");
    assert_rel_close(rx_got, -fx_ex, 1e-3, "Spatial volume force root reaction Fx");
    assert_rel_close(u_mid_got, u_mid_ex, 2e-3, "Spatial volume force midpoint displacement");
    assert_rel_close(u_tip_got, u_tip_ex, 2e-3, "Spatial volume force tip displacement");
    // First element centroid is at x = 0.025 m where exact stress is 4.9969 MPa (-0.06 % below root).
    assert_rel_close(vm_max_got, sig_root_ex, 5e-3, "Spatial volume force root stress");
}

#[test]
fn fe_elastic_support_winkler_modal_bounce_and_rocking() {
    // Stiff steel block [-a/2, a/2] x [-b/2, b/2] x [0, H] mounted on a grounded Winkler foundation.
    // E = 200 GPa makes internal elastic modes > 1000 Hz, completely separated from the 6 rigid-on-bed modes.
    let (a, b_dim, h, rho) = (0.4_f64, 0.4_f64, 0.2_f64, 7800.0_f64);
    let area = a * b_dim;
    let mass = rho * area * h;
    let i_yy = mass * (a * a + h * h) / 12.0;
    let i_zz = mass * (a * a + b_dim * b_dim) / 12.0;
    let (kh_w, kz_w) = (2.0e5_f64, 2.0e6_f64); // N/m^3

    let kx_tot = kh_w * area;
    let kz_tot = kz_w * area;

    // Closed-form continuum rigid-body frequencies on the bottom Winkler bed (CM at z = H/2):
    let fz_ex = (kz_tot / mass).sqrt() / (2.0 * PI);
    let k_tz = kh_w * (a * b_dim.powi(3) + b_dim * a.powi(3)) / 12.0;
    let ftz_ex = (k_tz / i_zz).sqrt() / (2.0 * PI);
    let k_ty = kz_w * b_dim * a.powi(3) / 12.0;
    let h_cm = 0.5 * h;
    let a11 = kx_tot / mass;
    let a22 = (k_ty + kx_tot * h_cm * h_cm) / i_yy;
    let a12 = -kx_tot * h_cm / (mass * i_yy).sqrt();
    let tr = a11 + a22;
    let disc = (tr * tr - 4.0 * (a11 * a22 - a12 * a12)).sqrt();
    let f_sway_ex = (0.5 * (tr - disc)).sqrt() / (2.0 * PI);
    let f_rock_ex = (0.5 * (tr + disc)).sqrt() / (2.0 * PI);
    let expected_modes = [f_sway_ex, f_sway_ex, ftz_ex, f_rock_ex, f_rock_ex, fz_ex];

    let build_winkler_project = |mode: &str, kx: f64, ky: f64, kz: f64| -> Project {
        let mut bld = B::new("Winkler block modal", "");
        let blk = bld.add(
            "fe_solid",
            "Block",
            300.0,
            150.0,
            &[
                ("element", ch("Hexa 8 (corotational)")),
                ("size", n(0.05)),
                ("min_size", n(0.05)),
                ("E", n(200.0e9)),
                ("nu", n(0.3)),
                ("rho", n(rho)),
                ("gravity", b(true)),
            ],
        );
        bld.set_fe(
            blk,
            solid_box(
                [-0.5 * a, -0.5 * b_dim, 0.0],
                [0.5 * a, 0.5 * b_dim, h],
                vec![plane_area("bottom", [0.0; 3], [0.0, 0.0, 1.0])],
            ),
        );
        let bed = bld.add(
            "fe_elastic_support",
            "Bed",
            100.0,
            150.0,
            &[("mode", ch(mode)), ("kx", n(kx)), ("ky", n(ky)), ("kz", n(kz))],
        );
        bld.con(bed, "surface", blk, "bottom");
        bld.p
    };

    // 1) Modal check in "Distributed (per area)" mode.
    let mut prj_dist = build_winkler_project("Distributed (per area)", kh_w, kh_w, kz_w);
    prj_dist.study.kind = StudyKind::Modal;
    prj_dist.study.n_modes = 6;
    prj_dist.study.damped_modal = false;
    prj_dist.study.gravity = [0.0; 3];
    let r_dist = run(&prj_dist, 0);
    assert_eq!(r_dist.modes.len(), 6, "expected 6 rigid-on-Winkler modes");

    let freqs_dist: Vec<f64> = r_dist.modes.iter().map(|m| m.freq).collect();
    measure("winkler_modal_sway_hz", freqs_dist[0], f_sway_ex);
    measure("winkler_modal_yaw_hz", freqs_dist[2], ftz_ex);
    measure("winkler_modal_rock_hz", freqs_dist[3], f_rock_ex);
    measure("winkler_modal_bounce_hz", freqs_dist[5], fz_ex);

    // Pure bounce f_z = (1/2pi)*sqrt(Kz/m) is independent of tributary moment-of-area quadrature (< 0.5 %).
    assert_rel_close(freqs_dist[5], fz_ex, 5.0e-3, "Winkler pure vertical bounce frequency");
    // Rotational modes on an 8x8 linear face grid carry +1.42 % tributary-area trapezoidal quadrature shift.
    for (k, (&got, &ex)) in freqs_dist.iter().zip(&expected_modes).enumerate() {
        assert_rel_close(got, ex, 0.025, &format!("Winkler mode {} frequency [Hz]", k + 1));
    }

    // 2) Modal check in "Total stiffness" mode with K = k * A: must reproduce identical modal frequencies.
    let (_k, _key, total_mode) = ("fe_elastic_support", "mode", "Total stiffness");
    let mut prj_tot = build_winkler_project(total_mode, kx_tot, kx_tot, kz_tot);
    prj_tot.study.kind = StudyKind::Modal;
    prj_tot.study.n_modes = 6;
    prj_tot.study.damped_modal = false;
    prj_tot.study.gravity = [0.0; 3];
    let r_tot = run(&prj_tot, 0);
    assert_eq!(r_tot.modes.len(), 6);
    for (k, (md, mt)) in r_dist.modes.iter().zip(&r_tot.modes).enumerate() {
        assert_rel_close(mt.freq, md.freq, 1e-5, &format!("Total vs Distributed Winkler mode {}", k + 1));
    }

    // 3) Static self-weight equilibrium check: settlement u_z = -m*g / K_z and foundation force F_z = +m*g.
    let g = 9.81;
    let mut prj_stat = build_winkler_project("Distributed (per area)", kh_w, kh_w, kz_w);
    prj_stat.study.kind = StudyKind::Static;
    prj_stat.study.static_nonlinear = false;
    prj_stat.study.gravity = [0.0, 0.0, -g];
    let r_stat = run(&prj_stat, 0);
    let uz_ex = -mass * g / kz_tot;
    let area_got = last(&r_stat, "Bed", "loaded area");
    let kz_got = last(&r_stat, "Bed", "total stiffness kz");
    let fz_got = last(&r_stat, "Bed", "foundation force Fz");
    let uz_got = last(&r_stat, "Block", "bottom mean displacement z");
    measure("winkler_static_uz", uz_got, uz_ex);
    measure("winkler_static_fz", fz_got, mass * g);
    assert_rel_close(area_got, area, 1e-6, "Winkler loaded area");
    assert_rel_close(kz_got, kz_tot, 1e-6, "Winkler total stiffness kz");
    assert_rel_close(fz_got, mass * g, 1e-3, "Winkler foundation vertical force Fz vs m*g");
    assert_rel_close(uz_got, uz_ex, 2e-3, "Winkler static settlement u_z vs -m*g/Kz");
}

#[test]
fn fixed_support_oblique_normal_roller_45deg_disk() {
    // 45° rotating annular sector [0°, 45°]: standard y=0 roller on theta = 0° and oblique normal_roller
    // (normal = [-1, 1, 0]) on theta = 45° must enforce n_hat . u = 0 while allowing exact Lamé radial sliding.
    let path = std::env::temp_dir()
        .join(format!("omp_oblique45_{}.msh", std::process::id()))
        .to_string_lossy()
        .to_string();
    write_annular_sector_hex8(&path, DISK_RI, DISK_RO, DISK_LZ, 45.0, 12, 6, 2);

    let mut bld = B::new("Oblique 45 deg roller disk", "");
    let disk = bld.add(
        "fe_solid",
        "Disk",
        300.0,
        150.0,
        &[
            ("element", ch("Hexa 8 (corotational)")),
            ("E", n(DISK_E)),
            ("nu", n(DISK_NU)),
            ("rho", n(DISK_RHO)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(
        disk,
        FePart {
            dim: PartDim::Solid,
            features: vec![u(Shape::VolumeMesh { path: path.clone(), scale: 1.0, offset: [0.0; 3] })],
            plane: Plane::default(),
            areas: vec![
                all_area("volume"),
                plane_area("y0", [0.0; 3], [0.0, 1.0, 0.0]),
                plane_area("z0", [0.0; 3], [0.0, 0.0, 1.0]),
                plane_area("plane45", [0.0; 3], [-FRAC_1_SQRT_2, FRAC_1_SQRT_2, 0.0]),
                near_area("bore45", [DISK_RI * FRAC_1_SQRT_2, DISK_RI * FRAC_1_SQRT_2, 0.5 * DISK_LZ]),
                near_area("outer45", [DISK_RO * FRAC_1_SQRT_2, DISK_RO * FRAC_1_SQRT_2, 0.5 * DISK_LZ]),
            ],
        },
    );
    let ry = bld.add(
        "fixed_support",
        "Roller_y0",
        80.0,
        60.0,
        &[("cx", b(false)), ("cy", b(true)), ("cz", b(false)), ("crx", b(false)), ("cry", b(false)), ("crz", b(false))],
    );
    bld.con(ry, "to", disk, "y0");
    let rz = bld.add(
        "fixed_support",
        "Roller_z0",
        80.0,
        150.0,
        &[("cx", b(false)), ("cy", b(false)), ("cz", b(true)), ("crx", b(false)), ("cry", b(false)), ("crz", b(false))],
    );
    bld.con(rz, "to", disk, "z0");
    let r45 = bld.add(
        "fixed_support",
        "ObliqueRoller45",
        80.0,
        240.0,
        &[("normal_roller", b(true)), ("normal", v3(-1.0, 1.0, 0.0))],
    );
    bld.con(r45, "to", disk, "plane45");

    let bl = bld.add(
        "fe_body_load",
        "Centrifugal",
        520.0,
        150.0,
        &[
            ("mode", ch("Centrifugal")),
            ("omega", n(DISK_OMEGA)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("origin", v3(0.0, 0.0, 0.0)),
        ],
    );
    bld.con(bl, "region", disk, "volume");

    let mut prj = bld.p;
    static_study(&mut prj);
    prj.study.static_nonlinear = false;
    let r = run(&prj, 0);
    let _ = std::fs::remove_file(&path);

    let (st_ri_ex, ur_ri_ex, ur_ro_ex) = lame_rotating_disk_exact();
    let (bx, by) = (last(&r, "Disk", "bore45 displacement x"), last(&r, "Disk", "bore45 displacement y"));
    let (ox, oy) = (last(&r, "Disk", "outer45 displacement x"), last(&r, "Disk", "outer45 displacement y"));
    let un_bore = (-bx + by) * FRAC_1_SQRT_2;
    let ur_bore = (bx + by) * FRAC_1_SQRT_2;
    let un_outer = (-ox + oy) * FRAC_1_SQRT_2;
    let ur_outer = (ox + oy) * FRAC_1_SQRT_2;
    let s1_max = last(&r, "Disk", "max principal stress");

    measure("oblique45_un_bore", un_bore, 0.0);
    measure("oblique45_ur_bore", ur_bore, ur_ri_ex);
    measure("oblique45_ur_outer", ur_outer, ur_ro_ex);
    measure("oblique45_sigma_theta_ri", s1_max, st_ri_ex);

    // Exact planar constraint n_hat . u = 0 on the 45° symmetry plane.
    assert_abs_below(un_bore, 0.0, 1e-10, "Oblique 45° roller normal displacement at bore");
    assert_abs_below(un_outer, 0.0, 1e-10, "Oblique 45° roller normal displacement at outer rim");
    // Free in-plane radial sliding matches Lamé rotating disk.
    assert_rel_close(ur_bore, ur_ri_ex, 0.02, "Oblique 45° roller bore radial displacement");
    assert_rel_close(ur_outer, ur_ro_ex, 0.02, "Oblique 45° roller outer radial displacement");
    assert_rel_close(s1_max, st_ri_ex, 0.06, "Oblique 45° roller peak hoop stress");
}

#[test]
fn fe_cyclic_tie_90deg_rotating_disk() {
    // 90° rotating annular sector using fe_cyclic_tie (u_slave = R_z(90°) * u_master) instead of
    // symmetry rollers on the two sector cut faces.
    let (nr, nt, nz) = (12usize, 10usize, 2usize);
    let path = std::env::temp_dir()
        .join(format!("omp_cyclic90_{}.msh", std::process::id()))
        .to_string_lossy()
        .to_string();
    write_annular_sector_hex8(&path, DISK_RI, DISK_RO, DISK_LZ, 90.0, nr, nt, nz);

    let mut bld = B::new("Cyclic 90 deg rotating disk", "");
    let disk = bld.add(
        "fe_solid",
        "Disk",
        300.0,
        150.0,
        &[
            ("element", ch("Hexa 8 (corotational)")),
            ("E", n(DISK_E)),
            ("nu", n(DISK_NU)),
            ("rho", n(DISK_RHO)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(
        disk,
        FePart {
            dim: PartDim::Solid,
            features: vec![u(Shape::VolumeMesh { path: path.clone(), scale: 1.0, offset: [0.0; 3] })],
            plane: Plane::default(),
            areas: vec![
                all_area("volume"),
                plane_area("master", [0.0; 3], [0.0, 1.0, 0.0]),
                plane_area("slave", [0.0; 3], [1.0, 0.0, 0.0]),
                plane_area("z0", [0.0; 3], [0.0, 0.0, 1.0]),
                near_area("pin_theta", [DISK_RI, 0.0, 0.0]),
                near_area("bore45", [DISK_RI * FRAC_1_SQRT_2, DISK_RI * FRAC_1_SQRT_2, 0.5 * DISK_LZ]),
                near_area("outer45", [DISK_RO * FRAC_1_SQRT_2, DISK_RO * FRAC_1_SQRT_2, 0.5 * DISK_LZ]),
            ],
        },
    );
    let cyc = bld.add(
        "fe_cyclic_tie",
        "Cyclic",
        100.0,
        60.0,
        &[
            ("angle_deg", n(90.0)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("origin", v3(0.0, 0.0, 0.0)),
            ("tol", n(1e-4)),
        ],
    );
    bld.con(cyc, "master", disk, "master");
    bld.con(cyc, "slave", disk, "slave");

    // Axial support (eliminates Z translation and X/Y tilt) plus one tangential pin to remove rigid Z-rotation.
    let rz = bld.add(
        "fixed_support",
        "Roller_z0",
        100.0,
        160.0,
        &[("cx", b(false)), ("cy", b(false)), ("cz", b(true)), ("crx", b(false)), ("cry", b(false)), ("crz", b(false))],
    );
    bld.con(rz, "to", disk, "z0");
    let pin = bld.add(
        "fixed_support",
        "PinTheta",
        100.0,
        250.0,
        &[("cx", b(false)), ("cy", b(true)), ("cz", b(false)), ("crx", b(false)), ("cry", b(false)), ("crz", b(false))],
    );
    bld.con(pin, "to", disk, "pin_theta");

    let bl = bld.add(
        "fe_body_load",
        "Centrifugal",
        520.0,
        150.0,
        &[
            ("mode", ch("Centrifugal")),
            ("omega", n(DISK_OMEGA)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("origin", v3(0.0, 0.0, 0.0)),
        ],
    );
    bld.con(bl, "region", disk, "volume");

    let mut prj = bld.p;
    static_study(&mut prj);
    prj.study.static_nonlinear = false;
    let r = run(&prj, 0);
    let _ = std::fs::remove_file(&path);

    let expected_pairs = ((nr + 1) * (nz + 1)) as f64;
    let pairs_got = last(&r, "Cyclic", "tied node pairs");
    let (st_ri_ex, ur_ri_ex, ur_ro_ex) = lame_rotating_disk_exact();
    let ur_ri_got = (last(&r, "Disk", "bore45 displacement x") + last(&r, "Disk", "bore45 displacement y")) * FRAC_1_SQRT_2;
    let ur_ro_got = (last(&r, "Disk", "outer45 displacement x") + last(&r, "Disk", "outer45 displacement y")) * FRAC_1_SQRT_2;
    let u_master_x = last(&r, "Disk", "master mean displacement x");
    let u_slave_y = last(&r, "Disk", "slave mean displacement y");
    let u_master_y = last(&r, "Disk", "master mean displacement y");
    let u_slave_x = last(&r, "Disk", "slave mean displacement x");
    let s1_max = last(&r, "Disk", "max principal stress");

    measure("cyclic90_tied_pairs", pairs_got, expected_pairs);
    measure("cyclic90_ur_ri", ur_ri_got, ur_ri_ex);
    measure("cyclic90_ur_ro", ur_ro_got, ur_ro_ex);
    measure("cyclic90_sigma_theta_ri", s1_max, st_ri_ex);

    assert_abs_below(pairs_got, expected_pairs, 1e-9, "Cyclic tie matched node pair count");
    // Exact 90° rotational coupling on the tied faces: u_slave = R_z(90°) u_master => (u_sx, u_sy) = (-u_my, u_mx).
    assert_rel_close(u_slave_y, u_master_x, 1e-6, "Cyclic tie u_slave_y == u_master_x");
    assert_abs_below(u_slave_x + u_master_y, 0.0, 1e-10, "Cyclic tie u_slave_x == -u_master_y");
    // Exact Lamé rotating disk displacements and peak bore hoop stress.
    assert_rel_close(ur_ri_got, ur_ri_ex, 0.02, "Cyclic 90° bore radial displacement");
    assert_rel_close(ur_ro_got, ur_ro_ex, 0.02, "Cyclic 90° outer radial displacement");
    assert_rel_close(s1_max, st_ri_ex, 0.06, "Cyclic 90° peak bore hoop stress");
}

#[test]
fn fe_solid_initial_velocity_momentum_conservation() {
    // Free-flying 3D elastic solid (corotational Hex8) and multiphysics hyperelastic solid under
    // zero gravity and zero external forces: Newton's first law gives u(t) = v0 * t with zero stress.
    let v_corot = [2.5_f64, -1.5, 0.8];
    let v_mp = [1.5_f64, 0.0, -0.5];
    let t_end = 0.2_f64;

    let mut bld = B::new("Free-flying solids vel", "");
    let blk1 = bld.add(
        "fe_solid",
        "CorotBlock",
        200.0,
        100.0,
        &[
            ("element", ch("Hexa 8 (corotational)")),
            ("size", n(0.05)),
            ("min_size", n(0.05)),
            ("E", n(200.0e9)),
            ("nu", n(0.3)),
            ("rho", n(7800.0)),
            ("vel", v3(v_corot[0], v_corot[1], v_corot[2])),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(blk1, solid_box([0.0; 3], [0.1; 3], vec![]));

    let blk2 = bld.add(
        "fe_solid",
        "MpBlock",
        200.0,
        240.0,
        &[
            ("physics", ch("Hyperelastic Neo-Hookean (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("size", n(0.05)),
            ("min_size", n(0.05)),
            ("E", n(10.0e6)),
            ("nu", n(0.3)),
            ("rho", n(1100.0)),
            ("vel", v3(v_mp[0], v_mp[1], v_mp[2])),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(blk2, solid_box([0.5, 0.0, 0.0], [0.6, 0.1, 0.1], vec![]));

    let mut prj = bld.p;
    prj.study.kind = StudyKind::Transient;
    prj.study.integrator = Integrator::EulerImplicit;
    prj.study.substeps.mode = omp::model::SteppingMode::Fixed;
    prj.study.gravity = [0.0; 3];
    prj.study.t_end = t_end;
    prj.study.dt = 5.0e-3;
    prj.study.out_dt = 0.02;

    let r = run(&prj, 0);
    let tf = *r.time.last().unwrap();

    for (comp, v0) in [("CorotBlock", v_corot), ("MpBlock", v_mp)] {
        let ux = last(&r, comp, "part mean displacement x");
        let uy = last(&r, comp, "part mean displacement y");
        let uz = last(&r, comp, "part mean displacement z");
        let vm = last(&r, comp, "von Mises stress max");
        measure(&format!("{comp}_ux"), ux, v0[0] * tf);
        measure(&format!("{comp}_uy"), uy, v0[1] * tf);
        measure(&format!("{comp}_uz"), uz, v0[2] * tf);
        assert_abs_below(ux, v0[0] * tf, 1e-5, &format!("{comp}: x(t) vs v_x * t"));
        assert_abs_below(uy, v0[1] * tf, 1e-5, &format!("{comp}: y(t) vs v_y * t"));
        assert_abs_below(uz, v0[2] * tf, 1e-5, &format!("{comp}: z(t) vs v_z * t"));
        assert!(vm < 10.0, "{comp}: free-flying stress should vanish, got {vm:.3e} Pa");
    }
}

#[test]
fn static_3d_fea_contact_two_elastic_blocks() {
    // Two stacked quarter-symmetry 3D elastic Hex8 blocks (Bottom E1 = 10 MPa, Top E2 = 20 MPa,
    // nu = 0.3, w = 0.05 m, L1 = L2 = 0.05 m) coupled solely by frictionless SMC surface-mesh
    // contact (r_c = 1 mm, E_c = 1 GPa = 100 * E1) under uniform downward top pressure p = 200 kPa
    // (F = 500 N) solved via StudyKind::Static (SolveStaticWithFeaContact).
    let (w, l_blk, e1, e2, nu) = (0.05_f64, 0.05_f64, 10.0e6_f64, 20.0e6_f64, 0.3_f64);
    let (rc, ec, p_top) = (1.0e-3_f64, 1.0e9_f64, 2.0e5_f64);
    let force_ex = p_top * w * w; // 500 N
    let dl1_ex = p_top * l_blk / e1; // 1.0 mm
    let dl2_ex = p_top * l_blk / e2; // 0.5 mm

    let mut bld = B::new("Static 3D FEA contact two blocks", "");
    let bot = bld.add(
        "fe_solid",
        "Bottom",
        250.0,
        240.0,
        &[
            ("element", ch("Hexa 8 (corotational)")),
            ("size", n(0.025)),
            ("min_size", n(0.025)),
            ("E", n(e1)),
            ("nu", n(nu)),
            ("rho", n(1000.0)),
            ("beta", n(5e-3)),
            ("gravity", b(false)),
            ("contact", ch("Surface mesh (faces)")),
            ("contact_radius", n(rc)),
            ("contact_young", n(ec)),
            ("contact_friction", n(0.0)),
            ("contact_restitution", n(0.0)),
        ],
    );
    bld.set_fe(
        bot,
        solid_box(
            [0.0, 0.0, 0.0],
            [w, w, l_blk],
            vec![
                plane_area("x0", [0.0; 3], [1.0, 0.0, 0.0]),
                plane_area("y0", [0.0; 3], [0.0, 1.0, 0.0]),
                plane_area("z0", [0.0; 3], [0.0, 0.0, 1.0]),
                plane_area("top", [0.0, 0.0, l_blk], [0.0, 0.0, 1.0]),
            ],
        ),
    );

    // Top block starts with swept surfaces touching (gap = 2 * r_c).
    let z_top_lo = l_blk + 2.0 * rc;
    let z_top_hi = z_top_lo + l_blk;
    let top = bld.add(
        "fe_solid",
        "Top",
        250.0,
        80.0,
        &[
            ("element", ch("Hexa 8 (corotational)")),
            ("size", n(0.025)),
            ("min_size", n(0.025)),
            ("E", n(e2)),
            ("nu", n(nu)),
            ("rho", n(1000.0)),
            ("beta", n(5e-3)),
            ("gravity", b(false)),
            ("contact", ch("Node cloud")),
            ("contact_radius", n(rc)),
            ("contact_young", n(ec)),
            ("contact_friction", n(0.0)),
            ("contact_restitution", n(0.0)),
        ],
    );
    bld.set_fe(
        top,
        solid_box(
            [0.0, 0.0, z_top_lo],
            [w, w, z_top_hi],
            vec![
                plane_area("x0", [0.0; 3], [1.0, 0.0, 0.0]),
                plane_area("y0", [0.0; 3], [0.0, 1.0, 0.0]),
                plane_area("bottom", [0.0, 0.0, z_top_lo], [0.0, 0.0, 1.0]),
                plane_area("top", [0.0, 0.0, z_top_hi], [0.0, 0.0, 1.0]),
            ],
        ),
    );

    // Quarter-symmetry rollers (leaving lateral Poisson expansion completely free).
    for (k, (part_id, tag, area, axis)) in [
        (bot, "Bot_x0", "x0", "cx"),
        (bot, "Bot_y0", "y0", "cy"),
        (bot, "Bot_z0", "z0", "cz"),
        (top, "Top_x0", "x0", "cx"),
        (top, "Top_y0", "y0", "cy"),
    ]
    .iter()
    .enumerate()
    {
        let prm: Vec<(&str, Value)> =
            ["cx", "cy", "cz", "crx", "cry", "crz"].iter().map(|c| (*c, b(c == axis))).collect();
        let sup = bld.add("fixed_support", tag, 60.0, 40.0 + 60.0 * k as f32, &prm);
        bld.con(sup, "to", *part_id, area);
    }

    // Positive pressure pushes inward (-z) on the top face of Top.
    let pr = bld.add("pressure", "TopLoad", 480.0, 80.0, &[("p", n(p_top)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(pr, "surface", top, "top");

    let mut prj = bld.p;
    static_study(&mut prj);
    prj.study.stiff_contact = true;
    let r = run(&prj, 0);

    let rz_base = last(&r, "Bot_z0", "reaction Fz");
    let fn_top = last(&r, "Top", "FE contact normal force (sum)");
    let fn_bot = last(&r, "Bottom", "FE contact normal force (sum)");
    let dl1_got = -last(&r, "Bottom", "top mean displacement z");
    let dl2_got = last(&r, "Top", "bottom mean displacement z") - last(&r, "Top", "top mean displacement z");
    let vm_bot = last(&r, "Bottom", "von Mises stress mean");
    let vm_top = last(&r, "Top", "von Mises stress mean");

    measure("static_contact_base_rz", rz_base, force_ex);
    measure("static_contact_fn_top", fn_top, force_ex);
    measure("static_contact_dl1", dl1_got, dl1_ex);
    measure("static_contact_dl2", dl2_got, dl2_ex);
    measure("static_contact_vm_bot", vm_bot, p_top);
    measure("static_contact_vm_top", vm_top, p_top);

    // Global vertical load equilibrium across the node-to-surface FEA contact interface (2% tol):
    assert_rel_close(rz_base, force_ex, 1e-3, "Static FEA contact base support reaction Fz");
    assert_rel_close(fn_top, fn_bot, 1e-3, "Static FEA contact action-reaction |F_top| == |F_bot|");
    assert_rel_close(fn_top, force_ex, 0.02, "Static FEA contact normal force on Top");
    assert_rel_close(fn_bot, force_ex, 0.02, "Static FEA contact normal force on Bottom");
    // Uniaxial elastic compression in both blocks (2.5% tol on discrete 2x2 face node-to-surface contact):
    assert_rel_close(dl1_got / dl2_got, e2 / e1, 0.025, "Static FEA contact shortening ratio dl1/dl2 == E2/E1");
    assert_rel_close(dl1_got, dl1_ex, 0.025, "Static FEA contact Bottom block shortening");
    assert_rel_close(dl2_got, dl2_ex, 0.025, "Static FEA contact Top block shortening");
    assert_rel_close(vm_bot, p_top, 0.025, "Static FEA contact Bottom block mean von Mises stress");
    assert_rel_close(vm_top, p_top, 0.025, "Static FEA contact Top block mean von Mises stress");
}
