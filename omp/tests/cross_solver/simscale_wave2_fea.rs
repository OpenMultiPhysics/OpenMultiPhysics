//! Cross-solver comparisons of Wave-2 3D structural FEA benchmarks against publicly accessible
//! SimScale (Code_Aster) validation cases and their published analytical references:
//!
//! 1. **NAFEMS Test 6(a) (`3d-triaxial-load-secondary-creep-nafems-test-6a`)**:
//!    https://www.simscale.com/docs/validation-cases/3d-triaxial-load-secondary-creep-nafems-test-6a/
//!    0.1 m steel cube (`E = 200 GPa, nu = 0.3, rho = 7870 kg/m^3`) under triaxial traction
//!    `(300, 200, 100) MPa` with secondary creep (`A = 8.6805556e-48 Pa^-5/s, N = 5, M = 0`)
//!    across Norton, Time-hardening, and Strain-hardening laws. Analytic / SimScale 1000 h creep
//!    strain `eps_xx^c = 4.218 / 4.21875`, `eps_eff^c = 4.871 / 4.87139`, `eps_yy^c = 0`.
//!    Published performance: none.
//! 2. **NAFEMS Test 6(b) (`3d-triaxial-displacement-secondary-creep-nafems-test-6b`)**:
//!    https://www.simscale.com/docs/validation-cases/3d-triaxial-displacement-secondary-creep-nafems-test-6b/
//!    0.1 m steel cube under imposed displacements `(0.3, 0.2, 0.1) mm` relaxing over 1000 h
//!    (`3.6e6 s`) with Norton and Time-hardening creep (`A = 8.681e-48, N = 5`). Final stress
//!    `sigma_xx(1000 h) = 1007.7 MPa` (NAFEMS R27) / `1008.23 MPa` (SimScale). Published
//!    performance: none.
//! 3. **NAFEMS Test 11 (`3d-triaxial-load-primary-creep-nafems-test-11`)**:
//!    https://www.simscale.com/docs/validation-cases/3d-triaxial-load-primary-creep-nafems-test-11/
//!    0.1 m steel cube under `(300, 200, 100) MPa` with Bailey-Norton primary creep
//!    (`A = 2.6041667e-46, N = 5, M = -0.5`) for Time-hardening and Strain-hardening laws.
//!    Analytic / SimScale 1000 h strain `eps_xx^c = 0.133380 / 0.133107`. Published performance: none.
//! 4. **Infinite Cylinder Under Volume Load (`volume-load`, Code_Aster SSLA100)**:
//!    https://www.simscale.com/docs/validation-cases/volume-load/
//!    Annulus `r_in = 1.0 m, r_out = 1.4 m, t = 0.5 m` (`E = 10 Pa, nu = 0.3`), plane strain
//!    `dz = 0`, inner pressure `1 Pa`, radial volume load `f_r = r^2 N/m^3` (`fx = r*x, fy = r*y`),
//!    weak inner elastic stabilizer. Radial displacement: `u_r(1.0) = 0.521309 / 0.521259 m`,
//!    `u_r(1.4) = 0.442031 / 0.441986 m` (SSLA100 / SimScale). Published performance: none.
//! 5. **Cylinder Under Rotational Force (`cylinder-under-rotational-force`, Code_Aster HPLA100)**:
//!    https://www.simscale.com/docs/validation-cases/cylinder-under-rotational-force/
//!    45 deg thin-walled steel cylinder sector (`r in [0.0195, 0.0205] m, h = 0.01 m`,
//!    `E = 200 GPa, nu = 0.3, rho = 8000 kg/m^3`) under centrifugal load `omega = 1 rad/s`,
//!    `dz = 0`, oblique planar symmetry roller at 45 deg. Compares `u_r` and `sigma_zz` at inner
//!    and outer walls against HPLA100 and SimScale Case A/B. Published performance: none.
//! 6. **Free Vibrations on Elastic Support (`free-vibrations-on-elastic-support`, Schaum)**:
//!    https://www.simscale.com/docs/validation-cases/free-vibrations-on-elastic-support/
//!    1 m cube (`E = 205 GPa, nu = 0.28, rho = 10 kg/m^3`, `g = 9.81 m/s^2`) on grounded Winkler
//!    elastic support (`K_tot = 9810 N/m`) in Total, Distributed, and combined isotropic/orthotropic
//!    half-face configurations (Cases A-1, B-1, B-2, B-3: `|dz| = 0.01 m`) plus modal and transient
//!    vertical free vibration (`omega = sqrt(K/m) = 31.3209 rad/s`, Case A-2). Published
//!    performance: none.
//! 7. **Quarter Shaft Subjected to a Fixed Rotation (`quarter-shaft-subjected-to-a-fixed-rotation`)**:
//!    https://www.simscale.com/docs/validation-cases/quarter-shaft-subjected-to-a-fixed-rotation/
//!    90 deg quarter shaft (`r = 0.1 m, l = 0.5 m`, `E = 205 GPa, nu = 0.3`) with `fe_cyclic_tie`
//!    between `theta = 0` and `theta = 90 deg` faces, clamped at `z = 0`, twisted by `2e-3 rad` at
//!    `z = 0.5 m`. Exact isotropic outer shear stress `tau_max = G*r*theta/l = 31.538 MPa` vs
//!    SimScale Case B/C (`31.564 / 31.565 MPa`) and Roark (`32.0 MPa` with rounded `G = 80 GPa`).
//!    Published performance: none.
//! 8. **Hyperelastic Equibiaxial Tension (`hyperelastic-equibiaxial-tension-test`, Treloar 1944)**:
//!    https://www.simscale.com/docs/validation-cases/hyperelastic-equibiaxial-tension-test/
//!    1 m rubber cube with SimScale's Neo-Hooke, Mooney-Rivlin, and Signorini fits (`D1 = 1e-6 Pa^-1`,
//!    `kappa = 2e6 Pa`) driven by per-DOF `prescribed_motion` leaving transverse thickness free.
//!    Published performance: none.
//! 9. **Hyperelastic Planar Tension (`hyperelastic-planar-tension-test`, Treloar 1944)**:
//!    https://www.simscale.com/docs/validation-cases/hyperelastic-planar-tension-test/
//!    1 m rubber cube under pure-shear / planar tension (`lambda_2 = 1`) with SimScale's Neo-Hooke,
//!    unconstrained negative-`C10` Mooney-Rivlin (`C10 = -99.16 Pa, C01 = 100.8 Pa`), and Signorini
//!    fits driven by per-DOF `prescribed_motion`. Published performance: none.
//!
//! Date read: 2026-12-27. Reference dataset: `omp/tests/cross_solver/data/simscale_wave2_fea.json`.

use crate::common::*;
use serde::Deserialize;
use std::collections::HashMap;
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, FRAC_PI_4};

#[derive(Deserialize)]
struct CreepMaterial {
    e_pa: f64,
    nu: f64,
    rho: f64,
    creep_a_si: f64,
    creep_n: f64,
    creep_m: f64,
}

#[derive(Deserialize)]
struct TriaxialTractions {
    tx: f64,
    ty: f64,
    tz: f64,
}

#[derive(Deserialize)]
struct Nafems6aRef {
    cube_edge_m: f64,
    material: CreepMaterial,
    tractions_pa: TriaxialTractions,
    t_ref_s: f64,
    nafems_eps_xx_c_1000h: f64,
    simscale_eps_xx_c_1000h: f64,
    exact_eps_eff_c_1000h: f64,
}

#[derive(Deserialize)]
struct PrescribedDisp {
    dx: f64,
    dy: f64,
    dz: f64,
}

#[derive(Deserialize)]
struct Nafems6bRef {
    cube_edge_m: f64,
    material: CreepMaterial,
    prescribed_disp_m: PrescribedDisp,
    t_end_s: f64,
    nafems_sigma_xx_mpa: f64,
    simscale_sigma_xx_mpa: f64,
}

#[derive(Deserialize)]
struct Nafems11Ref {
    cube_edge_m: f64,
    material: CreepMaterial,
    tractions_pa: TriaxialTractions,
    t_ref_s: f64,
    nafems_eps_xx_c_1000h: f64,
    simscale_eps_xx_c_1000h: f64,
    exact_eps_eff_c_1000h: f64,
}

#[derive(Deserialize)]
struct AnnulusGeom {
    r_inner: f64,
    r_outer: f64,
    thickness: f64,
}

#[derive(Deserialize)]
struct ElasticMat {
    e_pa: f64,
    nu: f64,
    rho: f64,
}

#[derive(Deserialize)]
struct VolumeLoadParams {
    inner_pressure_pa: f64,
    stabilizer_k_n_m: f64,
}

#[derive(Deserialize)]
struct VolumeLoadRef {
    geometry_m: AnnulusGeom,
    material: ElasticMat,
    loads: VolumeLoadParams,
    analytic_ur_inner_m: f64,
    simscale_ur_inner_m: f64,
    analytic_ur_outer_m: f64,
    simscale_ur_outer_m: f64,
}

#[derive(Deserialize)]
struct SectorGeom {
    r_inner: f64,
    r_outer: f64,
    height: f64,
    sector_deg: f64,
}

#[derive(Deserialize)]
struct RotForceRef {
    geometry_m: SectorGeom,
    material: ElasticMat,
    omega_rad_s: f64,
    hpla100_ur_inner_m: f64,
    simscale_b_ur_inner_m: f64,
    hpla100_ur_outer_m: f64,
    simscale_b_ur_outer_m: f64,
    hpla100_szz_inner_pa: f64,
    simscale_b_szz_inner_pa: f64,
    hpla100_szz_outer_pa: f64,
    simscale_b_szz_outer_pa: f64,
}

#[derive(Deserialize)]
struct ElasticSupportRef {
    cube_edge_m: f64,
    material: ElasticMat,
    gravity_m_s2: f64,
    k_total_n_m: f64,
    ref_static_dz_m: f64,
    simscale_static_dz_m: f64,
    ref_omega_rad_s: f64,
}

#[derive(Deserialize)]
struct ShaftGeom {
    radius: f64,
    length: f64,
    sector_deg: f64,
}

#[derive(Deserialize)]
struct ShaftMat {
    e_pa: f64,
    nu: f64,
}

#[derive(Deserialize)]
struct QuarterShaftRef {
    geometry_m: ShaftGeom,
    material: ShaftMat,
    rotation_rad: f64,
    roark_tau_max_mpa: f64,
    exact_isotropic_tau_max_mpa: f64,
    simscale_a_tau_max_mpa: f64,
    simscale_b_tau_max_mpa: f64,
    simscale_c_tau_max_mpa: f64,
}

#[derive(Deserialize)]
struct NeoHookeFit {
    c10_pa: f64,
}

#[derive(Deserialize)]
struct MooneyRivlinFit {
    c10_pa: f64,
    c01_pa: f64,
}

#[derive(Deserialize)]
struct SignoriniFit {
    c10_pa: f64,
    c01_pa: f64,
    c20_pa: f64,
}

#[derive(Deserialize)]
struct HyperelasticRef {
    cube_edge_m: f64,
    kappa_pa: f64,
    neo_hooke: NeoHookeFit,
    mooney_rivlin: MooneyRivlinFit,
    signorini: SignoriniFit,
}

#[derive(Deserialize)]
struct SimScaleWave2FeaDataset {
    nafems_6a_secondary_creep: Nafems6aRef,
    nafems_6b_creep_relaxation: Nafems6bRef,
    nafems_11_primary_creep: Nafems11Ref,
    volume_load_cylinder: VolumeLoadRef,
    cylinder_rotational_force: RotForceRef,
    elastic_support_vibrations: ElasticSupportRef,
    quarter_shaft_cyclic_symmetry: QuarterShaftRef,
    hyperelastic_equibiaxial: HyperelasticRef,
    hyperelastic_planar: HyperelasticRef,
}

fn load_dataset() -> SimScaleWave2FeaDataset {
    cross_solver::parse_typed_checked(
        "simscale_wave2_fea",
        include_str!("data/simscale_wave2_fea.json"),
    )
}

fn temp_msh(tag: &str) -> String {
    std::env::temp_dir()
        .join(format!("omp_xs_simscale_w2_fea_{tag}_{}.msh", std::process::id()))
        .to_string_lossy()
        .to_string()
}

/// Deduplicating Gmsh v2.2 Hex8 / Hex20 mesh writer.
struct GmshBuilder {
    nodes: Vec<[f64; 3]>,
    index: HashMap<(i64, i64, i64), usize>,
    elems: Vec<(u32, Vec<usize>)>,
}

impl GmshBuilder {
    fn new() -> Self {
        Self { nodes: Vec::new(), index: HashMap::new(), elems: Vec::new() }
    }

    fn node(&mut self, p: [f64; 3]) -> usize {
        let key = (
            (p[0] * 1.0e9).round() as i64,
            (p[1] * 1.0e9).round() as i64,
            (p[2] * 1.0e9).round() as i64,
        );
        if let Some(&id) = self.index.get(&key) {
            return id;
        }
        let id = self.nodes.len() + 1;
        self.nodes.push(p);
        self.index.insert(key, id);
        id
    }

    fn add_hex8(&mut self, corners: [[f64; 3]; 8]) {
        let ids: Vec<usize> = corners.iter().map(|&p| self.node(p)).collect();
        self.elems.push((5, ids));
    }

    fn add_hex20(
        &mut self,
        corners: [[f64; 3]; 8],
        mid_fn: impl Fn(usize, [f64; 3], [f64; 3]) -> [f64; 3],
    ) {
        // Gmsh Hex20 edge order: 01 03 04 12 15 23 26 37 45 47 56 67
        const EDGES: [(usize, usize); 12] = [
            (0, 1), (0, 3), (0, 4), (1, 2), (1, 5), (2, 3),
            (2, 6), (3, 7), (4, 5), (4, 7), (5, 6), (6, 7),
        ];
        let mut ids = Vec::with_capacity(20);
        for &c in &corners {
            ids.push(self.node(c));
        }
        for (ei, &(a, b)) in EDGES.iter().enumerate() {
            ids.push(self.node(mid_fn(ei, corners[a], corners[b])));
        }
        self.elems.push((17, ids));
    }

    fn write(&self, path: &str) {
        let mut s = format!("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{}\n", self.nodes.len());
        for (i, p) in self.nodes.iter().enumerate() {
            s += &format!("{} {:.17e} {:.17e} {:.17e}\n", i + 1, p[0], p[1], p[2]);
        }
        s += &format!("$EndNodes\n$Elements\n{}\n", self.elems.len());
        for (i, (etype, ns)) in self.elems.iter().enumerate() {
            let line: Vec<String> = ns.iter().map(|n| n.to_string()).collect();
            s += &format!("{} {etype} 2 0 1 {}\n", i + 1, line.join(" "));
        }
        s += "$EndElements\n";
        std::fs::write(path, s).expect("write Gmsh v2.2 mesh");
    }
}

fn linear_mid(_: usize, a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])]
}

fn write_box_hex_mesh(path: &str, lo: [f64; 3], hi: [f64; 3], n_div: [usize; 3], hex20: bool) {
    let mut g = GmshBuilder::new();
    let dx = (hi[0] - lo[0]) / n_div[0] as f64;
    let dy = (hi[1] - lo[1]) / n_div[1] as f64;
    let dz = (hi[2] - lo[2]) / n_div[2] as f64;
    let pt = |i: usize, j: usize, k: usize| {
        [lo[0] + i as f64 * dx, lo[1] + j as f64 * dy, lo[2] + k as f64 * dz]
    };
    for i in 0..n_div[0] {
        for j in 0..n_div[1] {
            for k in 0..n_div[2] {
                let c = [
                    pt(i, j, k),
                    pt(i + 1, j, k),
                    pt(i + 1, j + 1, k),
                    pt(i, j + 1, k),
                    pt(i, j, k + 1),
                    pt(i + 1, j, k + 1),
                    pt(i + 1, j + 1, k + 1),
                    pt(i, j + 1, k + 1),
                ];
                if hex20 {
                    g.add_hex20(c, linear_mid);
                } else {
                    g.add_hex8(c);
                }
            }
        }
    }
    g.write(path);
}

/// Writes a curved quadratic Hex20 annulus sector `r in [ri, ro]`, `theta in [0, angle_rad]`,
/// `z in [0, height]` with midside nodes lying on exact circular arcs.
/// Returns the element-centroid radii in element order (for radial stress recovery).
fn write_annulus_sector_hex20(
    path: &str,
    ri: f64,
    ro: f64,
    height: f64,
    angle_rad: f64,
    nr: usize,
    nt: usize,
    nz: usize,
) -> Vec<f64> {
    let mut g = GmshBuilder::new();
    let mut elem_r = Vec::with_capacity(nr * nt * nz);
    let cyl = |r: f64, th: f64, z: f64| [r * th.cos(), r * th.sin(), z];
    for ir in 0..nr {
        let r0 = ri + (ro - ri) * ir as f64 / nr as f64;
        let r1 = ri + (ro - ri) * (ir + 1) as f64 / nr as f64;
        let rm = 0.5 * (r0 + r1);
        for it in 0..nt {
            let t0 = angle_rad * it as f64 / nt as f64;
            let t1 = angle_rad * (it + 1) as f64 / nt as f64;
            let tm = 0.5 * (t0 + t1);
            for iz in 0..nz {
                let z0 = height * iz as f64 / nz as f64;
                let z1 = height * (iz + 1) as f64 / nz as f64;
                let zm = 0.5 * (z0 + z1);
                let corners = [
                    cyl(r0, t0, z0),
                    cyl(r1, t0, z0),
                    cyl(r1, t1, z0),
                    cyl(r0, t1, z0),
                    cyl(r0, t0, z1),
                    cyl(r1, t0, z1),
                    cyl(r1, t1, z1),
                    cyl(r0, t1, z1),
                ];
                // Exact curved midpoints in cylindrical coordinates for Gmsh Hex20 edge order:
                // 0:01(r) 1:03(th) 2:04(z) 3:12(th) 4:15(z) 5:23(r)
                // 6:26(z) 7:37(z) 8:45(r) 9:47(th) 10:56(th) 11:67(r)
                g.add_hex20(corners, |ei, _, _| match ei {
                    0 => cyl(rm, t0, z0),
                    1 => cyl(r0, tm, z0),
                    2 => cyl(r0, t0, zm),
                    3 => cyl(r1, tm, z0),
                    4 => cyl(r1, t0, zm),
                    5 => cyl(rm, t1, z0),
                    6 => cyl(r1, t1, zm),
                    7 => cyl(r0, t1, zm),
                    8 => cyl(rm, t0, z1),
                    9 => cyl(r0, tm, z1),
                    10 => cyl(r1, tm, z1),
                    11 => cyl(rm, t1, z1),
                    _ => unreachable!(),
                });
                elem_r.push(rm);
            }
        }
    }
    g.write(path);
    elem_r
}

/// Writes a 3-block O-grid Hex20 mesh of a solid 90-degree quarter cylinder (`r <= radius`,
/// `x >= 0, y >= 0, z in [0, length]`) whose `y = 0` master face and `x = 0` slave face are
/// exact 90-degree rotations of each other (`R_z(90 deg) * x_master == x_slave`).
/// Returns `(r_centroid, z_centroid)` for every element.
fn write_quarter_shaft_hex20(
    path: &str,
    radius: f64,
    length: f64,
    nc: usize,
    nr: usize,
    nz: usize,
) -> Vec<(f64, f64)> {
    let mut g = GmshBuilder::new();
    let mut elem_rz = Vec::with_capacity((nc * nc + 2 * nr * nc) * nz);
    let a = 0.45 * radius;

    let add_extruded_quad = |g: &mut GmshBuilder,
                             elem_rz: &mut Vec<(f64, f64)>,
                             p_fn: &dyn Fn(f64, f64) -> [f64; 2],
                             nu: usize,
                             nv: usize| {
        for iu in 0..nu {
            let u0 = iu as f64 / nu as f64;
            let u1 = (iu + 1) as f64 / nu as f64;
            let um = 0.5 * (u0 + u1);
            for iv in 0..nv {
                let v0 = iv as f64 / nv as f64;
                let v1 = (iv + 1) as f64 / nv as f64;
                let vm = 0.5 * (v0 + v1);
                let q00 = p_fn(u0, v0);
                let q10 = p_fn(u1, v0);
                let q11 = p_fn(u1, v1);
                let q01 = p_fn(u0, v1);
                let qm0 = p_fn(um, v0);
                let q1m = p_fn(u1, vm);
                let qm1 = p_fn(um, v1);
                let q0m = p_fn(u0, vm);
                let qc = p_fn(um, vm);
                let rc = (qc[0] * qc[0] + qc[1] * qc[1]).sqrt();
                for iz in 0..nz {
                    let z0 = length * iz as f64 / nz as f64;
                    let z1 = length * (iz + 1) as f64 / nz as f64;
                    let zm = 0.5 * (z0 + z1);
                    let corners = [
                        [q00[0], q00[1], z0],
                        [q10[0], q10[1], z0],
                        [q11[0], q11[1], z0],
                        [q01[0], q01[1], z0],
                        [q00[0], q00[1], z1],
                        [q10[0], q10[1], z1],
                        [q11[0], q11[1], z1],
                        [q01[0], q01[1], z1],
                    ];
                    g.add_hex20(corners, |ei, _, _| match ei {
                        0 => [qm0[0], qm0[1], z0],
                        1 => [q0m[0], q0m[1], z0],
                        2 => [q00[0], q00[1], zm],
                        3 => [q1m[0], q1m[1], z0],
                        4 => [q10[0], q10[1], zm],
                        5 => [qm1[0], qm1[1], z0],
                        6 => [q11[0], q11[1], zm],
                        7 => [q01[0], q01[1], zm],
                        8 => [qm0[0], qm0[1], z1],
                        9 => [q0m[0], q0m[1], z1],
                        10 => [q1m[0], q1m[1], z1],
                        11 => [qm1[0], qm1[1], z1],
                        _ => unreachable!(),
                    });
                    elem_rz.push((rc, zm));
                }
            }
        }
    };

    // Block 0: inner square [0, a] x [0, a] (positive Jacobian: du along +x, dv along +y).
    add_extruded_quad(&mut g, &mut elem_rz, &|u, v| [a * u, a * v], nc, nc);

    // Block 1: right wing from (a, a*v) to arc (R*cos(v*pi/4), R*sin(v*pi/4)), u in [0, 1].
    add_extruded_quad(
        &mut g,
        &mut elem_rz,
        &|u, v| {
            let th = v * FRAC_PI_4;
            let p0 = [a, a * v];
            let p1 = [radius * th.cos(), radius * th.sin()];
            [p0[0] + u * (p1[0] - p0[0]), p0[1] + u * (p1[1] - p0[1])]
        },
        nr,
        nc,
    );

    // Block 2: top wing — exact 90-degree rotation of Block 1: (x, y) = R_z(90 deg) * Block1.
    // Swapping (u, v) order preserves positive right-handed Jacobian (dx/du x dy/dv > 0).
    add_extruded_quad(
        &mut g,
        &mut elem_rz,
        &|u, v| {
            let s = 1.0 - u; // s = 0 at theta = 45 deg, s = 1 at theta = 90 deg (x = 0)
            let th = FRAC_PI_4 + s * FRAC_PI_4;
            let p0 = [a * (1.0 - s), a];
            let p1 = [radius * th.cos(), radius * th.sin()];
            [p0[0] + v * (p1[0] - p0[0]), p0[1] + v * (p1[1] - p0[1])]
        },
        nc,
        nr,
    );

    g.write(path);
    elem_rz
}

fn add_axis_roller(bld: &mut B, name: &str, part: u32, area: &str, axis: &str, y: f32) -> u32 {
    let prm: Vec<(&str, Value)> = ["cx", "cy", "cz", "crx", "cry", "crz"]
        .iter()
        .map(|&c| (c, b(c == axis)))
        .collect();
    let sp = bld.add("fixed_support", name, 100.0, y, &prm);
    bld.con(sp, "to", part, area);
    sp
}

// ============================================================================
// 1. NAFEMS Test 6(a): 3D Triaxial Load Secondary Creep
// ============================================================================

#[test]
fn simscale_nafems_6a_triaxial_secondary_creep() {
    let ds = load_dataset();
    let rf = &ds.nafems_6a_secondary_creep;
    let l = rf.cube_edge_m;
    let path = temp_msh("nafems_6a");
    write_box_hex_mesh(&path, [0.0; 3], [l; 3], [2, 2, 2], false);

    // Evaluate over t = 360 s (0.1 h) so Green-Lagrange strain stays in the small-strain regime
    // (< 0.15%) where constant nominal dead-load traction matches small-strain NAFEMS R0027
    // constant Cauchy stress within ~0.3% (1.3% on q^5), then scale the steady-state secondary
    // creep rate linearly to 1000 h = 3.6e6 s for direct comparison with SimScale Table 3.
    let t_run = 360.0;
    let dt = 36.0;
    let scale_1000h = rf.t_ref_s / t_run;
    let mut law_results = Vec::new();

    for law in ["Norton", "Time-hardening", "Strain-hardening"] {
        let mut bld = B::new(&format!("SimScale NAFEMS 6(a) {law}"), "");
        let cube = bld.add(
            "fe_solid",
            "Cube",
            300.0,
            100.0,
            &[
                ("physics", ch("Creep (multiphysics)")),
                ("element", ch("Hexa 8 (corotational)")),
                ("E", n(rf.material.e_pa)),
                ("nu", n(rf.material.nu)),
                ("rho", n(rf.material.rho)),
                ("creep_law", ch(law)),
                ("creep_a", n(rf.material.creep_a_si)),
                ("creep_n", n(rf.material.creep_n)),
                ("creep_m", n(rf.material.creep_m)),
                ("gravity", b(false)),
            ],
        );
        bld.set_fe(
            cube,
            FePart {
                dim: PartDim::Solid,
                features: vec![u(Shape::VolumeMesh { path: path.clone(), scale: 1.0, offset: [0.0; 3] })],
                plane: Plane::default(),
                areas: vec![
                    plane_area("x0", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
                    plane_area("y0", [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
                    plane_area("z0", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
                    plane_area("x1", [l, 0.0, 0.0], [1.0, 0.0, 0.0]),
                    plane_area("y1", [0.0, l, 0.0], [0.0, 1.0, 0.0]),
                    plane_area("z1", [0.0, 0.0, l], [0.0, 0.0, 1.0]),
                ],
            },
        );
        add_axis_roller(&mut bld, "FixX0", cube, "x0", "cx", 60.0);
        add_axis_roller(&mut bld, "FixY0", cube, "y0", "cy", 120.0);
        add_axis_roller(&mut bld, "FixZ0", cube, "z0", "cz", 180.0);

        for (k, (pname, area, tr)) in [
            ("Tx", "x1", rf.tractions_pa.tx),
            ("Ty", "y1", rf.tractions_pa.ty),
            ("Tz", "z1", rf.tractions_pa.tz),
        ]
        .iter()
        .enumerate()
        {
            let pr = bld.add(
                "pressure",
                pname,
                500.0,
                60.0 + 60.0 * k as f32,
                &[("p", n(*tr)), ("flip", b(true)), ("fn", f(FnSpec::Const { v: 1.0 }))],
            );
            bld.con(pr, "surface", cube, area);
        }

        let mut prj = bld.p;
        prj.study.kind = StudyKind::Transient;
        prj.study.gravity = [0.0; 3];
        prj.study.integrator = Integrator::EulerImplicit;
        prj.study.substeps.mode = omp::model::SteppingMode::Fixed;
        prj.study.t_end = t_run;
        prj.study.dt = dt;
        prj.study.out_dt = dt;
        let r = run(&prj, 0);

        let eq_c = last(&r, "Cube", "equivalent creep strain mean");
        let ux = channel(&r, "Cube", "x1 mean displacement x");
        let uy = channel(&r, "Cube", "y1 mean displacement y");
        let uz = channel(&r, "Cube", "z1 mean displacement z");
        // Difference between step 1 (t = dt) and t_end eliminates the constant initial elastic
        // strain cleanly, isolating the steady-state secondary creep rate d(eps^c)/dt.
        let dt_span = r.time[r.time.len() - 1] - r.time[1];
        let eps_xx_1000h = ((ux[ux.len() - 1] - ux[1]) / l) * (rf.t_ref_s / dt_span);
        let eps_yy_1000h = ((uy[uy.len() - 1] - uy[1]) / l) * (rf.t_ref_s / dt_span);
        let eps_zz_1000h = ((uz[uz.len() - 1] - uz[1]) / l) * (rf.t_ref_s / dt_span);
        let eps_eff_1000h = eq_c * scale_1000h;

        measure(&format!("nafems6a_{law}_eps_xx_1000h"), eps_xx_1000h, rf.simscale_eps_xx_c_1000h);
        measure(&format!("nafems6a_{law}_eps_eff_1000h"), eps_eff_1000h, rf.exact_eps_eff_c_1000h);

        // 2.5% tolerance covers finite-strain PK1->PK2 stress shift (~0.25% in q => ~1.25% in q^5)
        // over the 0.1 h dead-load window while remaining tight on the N=5 creep law.
        assert_rel_close(
            eps_xx_1000h,
            rf.simscale_eps_xx_c_1000h,
            0.025,
            &format!("NAFEMS 6(a) {law} eps_xx^c vs SimScale"),
        );
        assert_rel_close(
            eps_xx_1000h,
            rf.nafems_eps_xx_c_1000h,
            0.025,
            &format!("NAFEMS 6(a) {law} eps_xx^c vs NAFEMS R27"),
        );
        assert_rel_close(
            eps_eff_1000h,
            rf.exact_eps_eff_c_1000h,
            0.025,
            &format!("NAFEMS 6(a) {law} eps_eff^c vs analytic"),
        );
        assert_rel_close(
            eps_zz_1000h,
            -rf.simscale_eps_xx_c_1000h,
            0.025,
            &format!("NAFEMS 6(a) {law} eps_zz^c = -eps_xx^c"),
        );
        assert!(
            eps_yy_1000h.abs() < 0.02 * rf.simscale_eps_xx_c_1000h,
            "NAFEMS 6(a) {law}: expected eps_yy^c ≈ 0, got {eps_yy_1000h}"
        );
        law_results.push(eps_eff_1000h);
    }
    let _ = std::fs::remove_file(&path);

    // At M = 0, Norton, Time-hardening, and Strain-hardening are mathematically identical.
    assert_rel_close(law_results[1], law_results[0], 1e-4, "NAFEMS 6(a) Time-hardening vs Norton");
    assert_rel_close(law_results[2], law_results[0], 1e-4, "NAFEMS 6(a) Strain-hardening vs Norton");
}

// ============================================================================
// 2. NAFEMS Test 6(b): 3D Triaxial Displacement Secondary Creep Relaxation
// ============================================================================

#[test]
fn simscale_nafems_6b_triaxial_creep_relaxation() {
    let ds = load_dataset();
    let rf = &ds.nafems_6b_creep_relaxation;
    let l = rf.cube_edge_m;
    let path = temp_msh("nafems_6b");
    write_box_hex_mesh(&path, [0.0; 3], [l; 3], [2, 2, 2], false);

    let mut sig_results = Vec::new();
    for law in ["Norton", "Time-hardening"] {
        let mut bld = B::new(&format!("SimScale NAFEMS 6(b) {law}"), "");
        let cube = bld.add(
            "fe_solid",
            "Cube",
            300.0,
            100.0,
            &[
                ("physics", ch("Creep (multiphysics)")),
                ("element", ch("Hexa 8 (corotational)")),
                ("E", n(rf.material.e_pa)),
                ("nu", n(rf.material.nu)),
                ("rho", n(rf.material.rho)),
                ("creep_law", ch(law)),
                ("creep_a", n(rf.material.creep_a_si)),
                ("creep_n", n(rf.material.creep_n)),
                ("creep_m", n(rf.material.creep_m)),
                ("gravity", b(false)),
            ],
        );
        bld.set_fe(
            cube,
            FePart {
                dim: PartDim::Solid,
                features: vec![u(Shape::VolumeMesh { path: path.clone(), scale: 1.0, offset: [0.0; 3] })],
                plane: Plane::default(),
                areas: vec![
                    plane_area("x0", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
                    plane_area("y0", [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
                    plane_area("z0", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
                    plane_area("x1", [l, 0.0, 0.0], [1.0, 0.0, 0.0]),
                    plane_area("y1", [0.0, l, 0.0], [0.0, 1.0, 0.0]),
                    plane_area("z1", [0.0, 0.0, l], [0.0, 0.0, 1.0]),
                ],
            },
        );
        add_axis_roller(&mut bld, "FixX0", cube, "x0", "cx", 60.0);
        add_axis_roller(&mut bld, "FixY0", cube, "y0", "cy", 120.0);
        add_axis_roller(&mut bld, "FixZ0", cube, "z0", "cz", 180.0);

        // Per-DOF prescribed displacements leave transverse face motion free (uniform triaxial strain).
        let pmx = bld.add(
            "prescribed_motion",
            "DispX",
            500.0,
            60.0,
            &[
                ("cx", b(true)),
                ("cy", b(false)),
                ("cz", b(false)),
                ("x", f(FnSpec::Const { v: rf.prescribed_disp_m.dx })),
            ],
        );
        bld.con(pmx, "to", cube, "x1");
        let pmy = bld.add(
            "prescribed_motion",
            "DispY",
            500.0,
            120.0,
            &[
                ("cx", b(false)),
                ("cy", b(true)),
                ("cz", b(false)),
                ("y", f(FnSpec::Const { v: rf.prescribed_disp_m.dy })),
            ],
        );
        bld.con(pmy, "to", cube, "y1");
        let pmz = bld.add(
            "prescribed_motion",
            "DispZ",
            500.0,
            180.0,
            &[
                ("cx", b(false)),
                ("cy", b(false)),
                ("cz", b(true)),
                ("z", f(FnSpec::Const { v: rf.prescribed_disp_m.dz })),
            ],
        );
        bld.con(pmz, "to", cube, "z1");

        let mut prj = bld.p;
        prj.study.kind = StudyKind::Transient;
        prj.study.gravity = [0.0; 3];
        prj.study.integrator = Integrator::EulerImplicit;
        prj.study.t_end = rf.t_end_s;
        prj.study.dt = rf.t_end_s / 100.0; // 100 implicit steps to 1000 h (analytic BE error < 0.03%)
        prj.study.out_dt = rf.t_end_s / 10.0;
        prj.study.store_stress_tensor = Some(true);
        let r = run(&prj, 0);

        let fr = r
            .stress_tensors
            .iter()
            .rev()
            .find(|f| f.part == "Cube")
            .expect("NAFEMS 6(b) final stress tensor frame");
        let n_el = fr.tensors.len() as f64;
        let sxx_mpa = fr.tensors.iter().map(|t| t[0] as f64).sum::<f64>() / n_el * 1e-6;
        let syy_mpa = fr.tensors.iter().map(|t| t[1] as f64).sum::<f64>() / n_el * 1e-6;
        let szz_mpa = fr.tensors.iter().map(|t| t[2] as f64).sum::<f64>() / n_el * 1e-6;
        let smean_mpa = (sxx_mpa + syy_mpa + szz_mpa) / 3.0;

        measure(&format!("nafems6b_{law}_sxx_vs_simscale"), sxx_mpa, rf.simscale_sigma_xx_mpa);
        measure(&format!("nafems6b_{law}_sxx_vs_nafems"), sxx_mpa, rf.nafems_sigma_xx_mpa);

        // 0.5% tolerance covers finite Green-Lagrange strain (+0.12% on hydrostatic mean stress
        // at eps = 0.003) and 100-step implicit backward Euler discretization (< 0.03%).
        assert_rel_close(
            sxx_mpa,
            rf.simscale_sigma_xx_mpa,
            0.005,
            &format!("NAFEMS 6(b) {law} sigma_xx(1000 h) vs SimScale"),
        );
        assert_rel_close(
            sxx_mpa,
            rf.nafems_sigma_xx_mpa,
            0.005,
            &format!("NAFEMS 6(b) {law} sigma_xx(1000 h) vs NAFEMS R27"),
        );
        // Deviatoric relaxation preserves hydrostatic mean stress (~1000 MPa) and relaxes s_xx
        // far below its initial elastic value (~1154 MPa).
        assert_rel_close(smean_mpa, 1000.0, 0.005, &format!("NAFEMS 6(b) {law} hydrostatic mean stress"));
        assert!(
            sxx_mpa < 1020.0 && sxx_mpa > szz_mpa,
            "NAFEMS 6(b) {law}: expected relaxed sxx (~1008 MPa) > szz (~993 MPa), got sxx={sxx_mpa}, szz={szz_mpa}"
        );
        sig_results.push(sxx_mpa);
    }
    let _ = std::fs::remove_file(&path);
    assert_rel_close(sig_results[1], sig_results[0], 1e-4, "NAFEMS 6(b) Time-hardening vs Norton");
}

// ============================================================================
// 3. NAFEMS Test 11: 3D Triaxial Load Primary Creep (Bailey-Norton, M = -0.5)
// ============================================================================

#[test]
fn simscale_nafems_11_triaxial_primary_creep() {
    let ds = load_dataset();
    let rf = &ds.nafems_11_primary_creep;
    let l = rf.cube_edge_m;
    let path = temp_msh("nafems_11");
    write_box_hex_mesh(&path, [0.0; 3], [l; 3], [2, 2, 2], false);

    // Integrate over t = 36 s (0.01 h) where eps_xx^c ~ 4.2e-4 stays in the small-strain regime
    // so constant nominal traction matches small-strain NAFEMS Test 11, then scale by exact
    // Bailey-Norton t^(M+1) = sqrt(t_ref / t_run) to compare directly with 1000 h SimScale data.
    let t_run = 36.0;
    let dt = 3.0; // 12 steps so t = 0.25 * t_run = 9.0 s lands exactly on step 3
    let scale_1000h = (rf.t_ref_s / t_run).powf(rf.material.creep_m + 1.0);
    let mut law_eq = Vec::new();

    for law in ["Time-hardening", "Strain-hardening"] {
        let mut bld = B::new(&format!("SimScale NAFEMS 11 {law}"), "");
        let cube = bld.add(
            "fe_solid",
            "Cube",
            300.0,
            100.0,
            &[
                ("physics", ch("Creep (multiphysics)")),
                ("element", ch("Hexa 8 (corotational)")),
                ("E", n(rf.material.e_pa)),
                ("nu", n(rf.material.nu)),
                ("rho", n(rf.material.rho)),
                ("creep_law", ch(law)),
                ("creep_a", n(rf.material.creep_a_si)),
                ("creep_n", n(rf.material.creep_n)),
                ("creep_m", n(rf.material.creep_m)),
                ("gravity", b(false)),
            ],
        );
        bld.set_fe(
            cube,
            FePart {
                dim: PartDim::Solid,
                features: vec![u(Shape::VolumeMesh { path: path.clone(), scale: 1.0, offset: [0.0; 3] })],
                plane: Plane::default(),
                areas: vec![
                    plane_area("x0", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
                    plane_area("y0", [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
                    plane_area("z0", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
                    plane_area("x1", [l, 0.0, 0.0], [1.0, 0.0, 0.0]),
                    plane_area("y1", [0.0, l, 0.0], [0.0, 1.0, 0.0]),
                    plane_area("z1", [0.0, 0.0, l], [0.0, 0.0, 1.0]),
                ],
            },
        );
        add_axis_roller(&mut bld, "FixX0", cube, "x0", "cx", 60.0);
        add_axis_roller(&mut bld, "FixY0", cube, "y0", "cy", 120.0);
        add_axis_roller(&mut bld, "FixZ0", cube, "z0", "cz", 180.0);
        for (k, (pname, area, tr)) in [
            ("Tx", "x1", rf.tractions_pa.tx),
            ("Ty", "y1", rf.tractions_pa.ty),
            ("Tz", "z1", rf.tractions_pa.tz),
        ]
        .iter()
        .enumerate()
        {
            let pr = bld.add(
                "pressure",
                pname,
                500.0,
                60.0 + 60.0 * k as f32,
                &[("p", n(*tr)), ("flip", b(true)), ("fn", f(FnSpec::Const { v: 1.0 }))],
            );
            bld.con(pr, "surface", cube, area);
        }

        let mut prj = bld.p;
        prj.study.kind = StudyKind::Transient;
        prj.study.gravity = [0.0; 3];
        prj.study.integrator = Integrator::EulerImplicit;
        prj.study.substeps.mode = omp::model::SteppingMode::Fixed;
        prj.study.t_end = t_run;
        prj.study.dt = dt;
        prj.study.out_dt = dt;
        let r = run(&prj, 0);

        let eq_hist = channel(&r, "Cube", "equivalent creep strain mean");
        let eq_end = *eq_hist.last().unwrap();
        let i_quarter = index_at_time(&r.time, 0.25 * t_run);
        let ratio_sqrt_t = eq_end / eq_hist[i_quarter];
        // Decelerating primary creep with M = -0.5 satisfies eps^c(4t) / eps^c(t) = sqrt(4) = 2.0.
        assert_rel_close(ratio_sqrt_t, 2.0, 0.015, &format!("NAFEMS 11 {law} sqrt(t) scaling"));

        let eps_eff_1000h = eq_end * scale_1000h;
        // Triaxial stress ratio s_xx / q = 1 / sqrt(3) => eps_xx^c = (sqrt(3)/2) * eps_eff^c.
        let eps_xx_1000h = 0.5 * 3.0_f64.sqrt() * eps_eff_1000h;

        measure(&format!("nafems11_{law}_eps_xx_1000h"), eps_xx_1000h, rf.simscale_eps_xx_c_1000h);
        measure(&format!("nafems11_{law}_eps_eff_1000h"), eps_eff_1000h, rf.exact_eps_eff_c_1000h);

        assert_rel_close(
            eps_xx_1000h,
            rf.simscale_eps_xx_c_1000h,
            0.025,
            &format!("NAFEMS 11 {law} eps_xx^c vs SimScale"),
        );
        assert_rel_close(
            eps_xx_1000h,
            rf.nafems_eps_xx_c_1000h,
            0.025,
            &format!("NAFEMS 11 {law} eps_xx^c vs NAFEMS R27"),
        );
        assert_rel_close(
            eps_eff_1000h,
            rf.exact_eps_eff_c_1000h,
            0.025,
            &format!("NAFEMS 11 {law} eps_eff^c vs analytic"),
        );
        law_eq.push(eps_eff_1000h);
    }
    let _ = std::fs::remove_file(&path);
    // Under constant stress, Time-hardening and Strain-hardening integrate to the same strain;
    // 1e-3 covers the ~0.05% Total-Lagrangian dead-load PK2 shift over t = 0..36 s.
    assert_rel_close(law_eq[1], law_eq[0], 1e-3, "NAFEMS 11 Strain-hardening vs Time-hardening");
}

// ============================================================================
// 4. Infinite Cylinder Subjected to a Volume Load (Code_Aster SSLA100)
// ============================================================================

#[test]
fn simscale_volume_load_infinite_cylinder_ssla100() {
    let ds = load_dataset();
    let rf = &ds.volume_load_cylinder;
    let (ri, ro, thick) = (rf.geometry_m.r_inner, rf.geometry_m.r_outer, rf.geometry_m.thickness);
    let path = temp_msh("ssla100_vol_load");
    // 90-degree symmetric quarter annulus: 8 x 12 x 1 curved quadratic Hex20 elements.
    write_annulus_sector_hex20(&path, ri, ro, thick, FRAC_PI_2, 8, 12, 1);

    let mut bld = B::new("SimScale SSLA100 volume load", "");
    let cyl = bld.add(
        "fe_solid",
        "Annulus",
        300.0,
        100.0,
        &[
            ("element", ch("Hexa 20 (corotational)")),
            ("E", n(rf.material.e_pa)),
            ("nu", n(rf.material.nu)),
            ("rho", n(rf.material.rho)),
            ("gravity", b(false)),
        ],
    );
    let inner_pts: Vec<[f64; 3]> = (0..=48)
        .flat_map(|it| {
            let th = FRAC_PI_2 * it as f64 / 48.0;
            [0.0, 0.25 * thick, 0.5 * thick, 0.75 * thick, thick]
                .into_iter()
                .map(move |z| [ri * th.cos(), ri * th.sin(), z])
        })
        .collect();
    bld.set_fe(
        cyl,
        FePart {
            dim: PartDim::Solid,
            features: vec![u(Shape::VolumeMesh { path: path.clone(), scale: 1.0, offset: [0.0; 3] })],
            plane: Plane::default(),
            areas: vec![
                all_area("all"),
                plane_area("x0", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
                plane_area("y0", [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
                plane_area("z0", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
                plane_area("z1", [0.0, 0.0, thick], [0.0, 0.0, 1.0]),
                fe::Area {
                    name: "inner".into(),
                    sel: vec![fe::Selector::Paint { pts: inner_pts, radius: 0.01 }],
                    surface_only: true,
                },
                near_area("probe_in", [ri * FRAC_1_SQRT_2, ri * FRAC_1_SQRT_2, 0.5 * thick]),
                near_area("probe_out", [ro * FRAC_1_SQRT_2, ro * FRAC_1_SQRT_2, 0.5 * thick]),
            ],
        },
    );
    add_axis_roller(&mut bld, "SymX", cyl, "x0", "cx", 40.0);
    add_axis_roller(&mut bld, "SymY", cyl, "y0", "cy", 90.0);
    add_axis_roller(&mut bld, "PlaneZ0", cyl, "z0", "cz", 140.0);
    add_axis_roller(&mut bld, "PlaneZ1", cyl, "z1", "cz", 190.0);

    // Match SimScale's weak inner-wall isotropic elastic stabilizer (scaled by 1/4 for quarter sector).
    let k_q = 0.25 * rf.loads.stabilizer_k_n_m;
    let es = bld.add(
        "fe_elastic_support",
        "WeakStabilizer",
        100.0,
        250.0,
        &[("mode", ch("Total stiffness")), ("kx", n(k_q)), ("ky", n(k_q)), ("kz", n(0.0))],
    );
    bld.con(es, "surface", cyl, "inner");

    // Inner bore pressure p = 1 Pa.
    let pr = bld.add(
        "pressure",
        "InnerPress",
        500.0,
        80.0,
        &[("p", n(rf.loads.inner_pressure_pa)), ("fn", f(FnSpec::Const { v: 1.0 }))],
    );
    bld.con(pr, "surface", cyl, "inner");

    // Radial volume force density f_r = alpha * r^2 = r^2 => fx = r * x, fy = r * y, fz = 0.
    let bl = bld.add(
        "fe_body_load",
        "RadialVolLoad",
        500.0,
        160.0,
        &[
            ("mode", ch("Volume force")),
            ("fx", Value::Text("r * x".into())),
            ("fy", Value::Text("r * y".into())),
            ("fz", Value::Text("0".into())),
            ("fn", f(FnSpec::Const { v: 1.0 })),
        ],
    );
    bld.con(bl, "region", cyl, "all");

    let mut prj = bld.p;
    static_study(&mut prj);
    prj.study.static_nonlinear = false;
    let r = run(&prj, 0);
    let _ = std::fs::remove_file(&path);

    // Check consistent Gauss integration of volume force resultant on quarter annulus:
    // Fx = Fy = thick * integral_0^{pi/2} cos(th) dth * integral_{ri}^{ro} r^3 dr = thick * (ro^4 - ri^4) / 4.
    let f_exact = thick * (ro.powi(4) - ri.powi(4)) / 4.0;
    let fx_load = last(&r, "RadialVolLoad", "resultant force x");
    let fy_load = last(&r, "RadialVolLoad", "resultant force y");
    assert_rel_close(fx_load, f_exact, 2e-3, "SSLA100 volume load resultant Fx");
    assert_rel_close(fy_load, f_exact, 2e-3, "SSLA100 volume load resultant Fy");

    let ur_in = (last(&r, "Annulus", "probe_in displacement x")
        + last(&r, "Annulus", "probe_in displacement y"))
        * FRAC_1_SQRT_2;
    let ur_out = (last(&r, "Annulus", "probe_out displacement x")
        + last(&r, "Annulus", "probe_out displacement y"))
        * FRAC_1_SQRT_2;

    measure("ssla100_ur_in_vs_simscale", ur_in, rf.simscale_ur_inner_m);
    measure("ssla100_ur_out_vs_simscale", ur_out, rf.simscale_ur_outer_m);
    assert_rel_close(ur_in, rf.simscale_ur_inner_m, 0.005, "SSLA100 u_r(1.0 m) vs SimScale");
    assert_rel_close(ur_in, rf.analytic_ur_inner_m, 0.005, "SSLA100 u_r(1.0 m) vs SSLA100 analytic");
    assert_rel_close(ur_out, rf.simscale_ur_outer_m, 0.005, "SSLA100 u_r(1.4 m) vs SimScale");
    assert_rel_close(ur_out, rf.analytic_ur_outer_m, 0.005, "SSLA100 u_r(1.4 m) vs SSLA100 analytic");
}

// ============================================================================
// 5. Cylinder Under Rotational Force (Code_Aster HPLA100)
// ============================================================================

#[test]
fn simscale_cylinder_under_rotational_force_hpla100() {
    let ds = load_dataset();
    let rf = &ds.cylinder_rotational_force;
    let (ri, ro, h) = (rf.geometry_m.r_inner, rf.geometry_m.r_outer, rf.geometry_m.height);
    let ang = rf.geometry_m.sector_deg.to_radians();
    let path = temp_msh("hpla100_centrifugal");
    let elem_r = write_annulus_sector_hex20(&path, ri, ro, h, ang, 6, 8, 2);

    let mut bld = B::new("SimScale HPLA100 centrifugal cylinder", "");
    let cyl = bld.add(
        "fe_solid",
        "Cylinder",
        300.0,
        100.0,
        &[
            ("element", ch("Hexa 20 (corotational)")),
            ("E", n(rf.material.e_pa)),
            ("nu", n(rf.material.nu)),
            ("rho", n(rf.material.rho)),
            ("gravity", b(false)),
        ],
    );
    let n45 = [-ang.sin(), ang.cos(), 0.0];
    let th_mid = 0.5 * ang;
    bld.set_fe(
        cyl,
        FePart {
            dim: PartDim::Solid,
            features: vec![u(Shape::VolumeMesh { path: path.clone(), scale: 1.0, offset: [0.0; 3] })],
            plane: Plane::default(),
            areas: vec![
                all_area("all"),
                plane_area("z0", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
                plane_area("z1", [0.0, 0.0, h], [0.0, 0.0, 1.0]),
                plane_area("th0", [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
                plane_area("th45", [0.0, 0.0, 0.0], n45),
                near_area("probe_in", [ri * th_mid.cos(), ri * th_mid.sin(), 0.5 * h]),
                near_area("probe_out", [ro * th_mid.cos(), ro * th_mid.sin(), 0.5 * h]),
            ],
        },
    );
    add_axis_roller(&mut bld, "PlaneZ0", cyl, "z0", "cz", 40.0);
    add_axis_roller(&mut bld, "PlaneZ1", cyl, "z1", "cz", 90.0);
    add_axis_roller(&mut bld, "SymTh0", cyl, "th0", "cy", 140.0);
    // Oblique planar roller on theta = 45 deg sector symmetry face.
    let sym45 = bld.add(
        "fixed_support",
        "SymTh45",
        100.0,
        190.0,
        &[("normal_roller", b(true)), ("normal", v3(n45[0], n45[1], n45[2]))],
    );
    bld.con(sym45, "to", cyl, "th45");

    let cf = bld.add(
        "fe_body_load",
        "Centrifugal",
        500.0,
        100.0,
        &[
            ("mode", ch("Centrifugal")),
            ("omega", n(rf.omega_rad_s)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("origin", v3(0.0, 0.0, 0.0)),
            ("fn", f(FnSpec::Const { v: 1.0 })),
        ],
    );
    bld.con(cf, "region", cyl, "all");

    let mut prj = bld.p;
    static_study(&mut prj);
    prj.study.static_nonlinear = false;
    prj.study.store_stress_tensor = Some(true);
    let r = run(&prj, 0);
    let _ = std::fs::remove_file(&path);

    let ur_in = last(&r, "Cylinder", "probe_in displacement x") * th_mid.cos()
        + last(&r, "Cylinder", "probe_in displacement y") * th_mid.sin();
    let ur_out = last(&r, "Cylinder", "probe_out displacement x") * th_mid.cos()
        + last(&r, "Cylinder", "probe_out displacement y") * th_mid.sin();

    // Recover sigma_zz at inner and outer walls by linear least-squares fit of ring-averaged
    // element-centroid sigma_zz(r) across the 6 radial layers (sigma_zz is quadratic in r over a
    // thin 5% wall ratio, so linear surface extrapolation matches the boundary to < 0.2%).
    let fr = r
        .stress_tensors
        .iter()
        .rev()
        .find(|f| f.part == "Cylinder")
        .expect("HPLA100 stress tensor frame");
    let mut ring_sum = [0.0f64; 6];
    let mut ring_cnt = [0usize; 6];
    let mut ring_r = [0.0f64; 6];
    for (ei, &rc) in elem_r.iter().enumerate() {
        let ir = (((rc - ri) / (ro - ri)) * 6.0).floor().clamp(0.0, 5.0) as usize;
        ring_sum[ir] += fr.tensors[ei][2] as f64;
        ring_r[ir] += rc;
        ring_cnt[ir] += 1;
    }
    let pts: Vec<(f64, f64)> = (0..6)
        .map(|ir| (ring_r[ir] / ring_cnt[ir] as f64, ring_sum[ir] / ring_cnt[ir] as f64))
        .collect();
    let r_bar = pts.iter().map(|p| p.0).sum::<f64>() / 6.0;
    let s_bar = pts.iter().map(|p| p.1).sum::<f64>() / 6.0;
    let slope = pts.iter().map(|p| (p.0 - r_bar) * (p.1 - s_bar)).sum::<f64>()
        / pts.iter().map(|p| (p.0 - r_bar).powi(2)).sum::<f64>();
    let szz_in = s_bar + slope * (ri - r_bar);
    let szz_out = s_bar + slope * (ro - r_bar);

    measure("hpla100_ur_in_vs_simscale_b", ur_in, rf.simscale_b_ur_inner_m);
    measure("hpla100_ur_out_vs_simscale_b", ur_out, rf.simscale_b_ur_outer_m);
    measure("hpla100_szz_in_vs_simscale_b", szz_in, rf.simscale_b_szz_inner_pa);
    measure("hpla100_szz_out_vs_simscale_b", szz_out, rf.simscale_b_szz_outer_pa);

    assert_rel_close(ur_in, rf.simscale_b_ur_inner_m, 0.005, "HPLA100 u_r(0.0195 m) vs SimScale Case B");
    assert_rel_close(ur_in, rf.hpla100_ur_inner_m, 0.005, "HPLA100 u_r(0.0195 m) vs HPLA100");
    assert_rel_close(ur_out, rf.simscale_b_ur_outer_m, 0.005, "HPLA100 u_r(0.0205 m) vs SimScale Case B");
    assert_rel_close(ur_out, rf.hpla100_ur_outer_m, 0.005, "HPLA100 u_r(0.0205 m) vs HPLA100");
    assert_rel_close(szz_in, rf.simscale_b_szz_inner_pa, 0.01, "HPLA100 sigma_zz(0.0195 m) vs SimScale Case B");
    assert_rel_close(szz_in, rf.hpla100_szz_inner_pa, 0.01, "HPLA100 sigma_zz(0.0195 m) vs HPLA100");
    assert_rel_close(szz_out, rf.simscale_b_szz_outer_pa, 0.01, "HPLA100 sigma_zz(0.0205 m) vs SimScale Case B");
    assert_rel_close(szz_out, rf.hpla100_szz_outer_pa, 0.01, "HPLA100 sigma_zz(0.0205 m) vs HPLA100");
}

// ============================================================================
// 6. Free Vibrations on Elastic Support (Schaum, Cases A-1, B-1..B-3, A-2)
// ============================================================================

#[test]
fn simscale_free_vibrations_on_elastic_support() {
    let ds = load_dataset();
    let rf = &ds.elastic_support_vibrations;
    let l = rf.cube_edge_m;
    let path = temp_msh("elastic_support_cube");
    write_box_hex_mesh(&path, [0.0; 3], [l; 3], [2, 2, 2], false);

    let make_cube = |title: &str| -> (B, u32) {
        let mut bld = B::new(title, "");
        let cube = bld.add(
            "fe_solid",
            "Cube",
            300.0,
            100.0,
            &[
                ("element", ch("Hexa 8 (corotational)")),
                ("E", n(rf.material.e_pa)),
                ("nu", n(rf.material.nu)),
                ("rho", n(rf.material.rho)),
                ("beta", n(0.0)),
                ("ray_alpha", n(0.0)),
                ("gravity", b(true)),
            ],
        );
        bld.set_fe(
            cube,
            FePart {
                dim: PartDim::Solid,
                features: vec![u(Shape::VolumeMesh { path: path.clone(), scale: 1.0, offset: [0.0; 3] })],
                plane: Plane::default(),
                areas: vec![
                    plane_area("top", [0.5 * l, 0.5 * l, l], [0.0, 0.0, 1.0]),
                    plane_area("bottom", [0.5 * l, 0.5 * l, 0.0], [0.0, 0.0, 1.0]),
                    box_area("top_left", [-1e-4, -1e-4, l - 1e-4], [0.5 * l + 1e-4, l + 1e-4, l + 1e-4]),
                    box_area("top_right", [0.5 * l - 1e-4, -1e-4, l - 1e-4], [l + 1e-4, l + 1e-4, l + 1e-4]),
                ],
            },
        );
        (bld, cube)
    };

    // Static Cases A-1, B-1, B-2, B-3: all sum to K_total = 9810 N/m -> |dz| = mg/K = 0.01 m.
    for case_id in ["A-1", "B-1", "B-2", "B-3"] {
        let (mut bld, cube) = make_cube(&format!("SimScale elastic support {case_id}"));
        let k = rf.k_total_n_m;
        match case_id {
            "A-1" => {
                let s = bld.add(
                    "fe_elastic_support",
                    "SupA1",
                    100.0,
                    100.0,
                    &[("mode", ch("Total stiffness")), ("kx", n(k)), ("ky", n(k)), ("kz", n(k))],
                );
                bld.con(s, "surface", cube, "top");
            }
            "B-1" => {
                let s1 = bld.add(
                    "fe_elastic_support",
                    "SupLeft",
                    100.0,
                    80.0,
                    &[("mode", ch("Total stiffness")), ("kx", n(0.5 * k)), ("ky", n(0.5 * k)), ("kz", n(0.5 * k))],
                );
                bld.con(s1, "surface", cube, "top_left");
                let s2 = bld.add(
                    "fe_elastic_support",
                    "SupRight",
                    100.0,
                    160.0,
                    &[("mode", ch("Total stiffness")), ("kx", n(0.5 * k)), ("ky", n(0.5 * k)), ("kz", n(0.5 * k))],
                );
                bld.con(s2, "surface", cube, "top_right");
            }
            "B-2" => {
                let s1 = bld.add(
                    "fe_elastic_support",
                    "SupLeftDist",
                    100.0,
                    80.0,
                    &[("mode", ch("Distributed (per area)")), ("kx", n(k)), ("ky", n(k)), ("kz", n(k))],
                );
                bld.con(s1, "surface", cube, "top_left");
                let s2 = bld.add(
                    "fe_elastic_support",
                    "SupRightDist",
                    100.0,
                    160.0,
                    &[("mode", ch("Distributed (per area)")), ("kx", n(k)), ("ky", n(k)), ("kz", n(k))],
                );
                bld.con(s2, "surface", cube, "top_right");
            }
            "B-3" => {
                // 0.2*k Total on left + 0.2*k Total on right + 0.4*k Distributed (area 0.5) on each + 0.2*k Total on full = k.
                let s1 = bld.add(
                    "fe_elastic_support",
                    "SupL_Tot",
                    100.0,
                    40.0,
                    &[("mode", ch("Total stiffness")), ("kx", n(0.2 * k)), ("ky", n(0.2 * k)), ("kz", n(0.2 * k))],
                );
                bld.con(s1, "surface", cube, "top_left");
                let s2 = bld.add(
                    "fe_elastic_support",
                    "SupR_Tot",
                    100.0,
                    90.0,
                    &[("mode", ch("Total stiffness")), ("kx", n(0.2 * k)), ("ky", n(0.2 * k)), ("kz", n(0.2 * k))],
                );
                bld.con(s2, "surface", cube, "top_right");
                let s3 = bld.add(
                    "fe_elastic_support",
                    "SupL_Dist",
                    100.0,
                    140.0,
                    &[("mode", ch("Distributed (per area)")), ("kx", n(0.4 * k)), ("ky", n(0.4 * k)), ("kz", n(0.4 * k))],
                );
                bld.con(s3, "surface", cube, "top_left");
                let s4 = bld.add(
                    "fe_elastic_support",
                    "SupR_Dist",
                    100.0,
                    190.0,
                    &[("mode", ch("Distributed (per area)")), ("kx", n(0.4 * k)), ("ky", n(0.4 * k)), ("kz", n(0.4 * k))],
                );
                bld.con(s4, "surface", cube, "top_right");
                let s5 = bld.add(
                    "fe_elastic_support",
                    "SupFull_Tot",
                    100.0,
                    240.0,
                    &[("mode", ch("Total stiffness")), ("kx", n(0.2 * k)), ("ky", n(0.2 * k)), ("kz", n(0.2 * k))],
                );
                bld.con(s5, "surface", cube, "top");
            }
            _ => unreachable!(),
        }

        let mut prj = bld.p;
        prj.study.kind = StudyKind::Static;
        prj.study.static_nonlinear = false;
        prj.study.gravity = [0.0, 0.0, -rf.gravity_m_s2];
        let r = run(&prj, 0);

        let dz_mag = last(&r, "Cube", "bottom mean displacement z").abs();
        measure(&format!("elastic_sup_{case_id}_dz"), dz_mag, rf.simscale_static_dz_m);
        assert_rel_close(dz_mag, rf.simscale_static_dz_m, 1e-3, &format!("Elastic support {case_id} |dz| vs SimScale"));
        assert_rel_close(dz_mag, rf.ref_static_dz_m, 1e-3, &format!("Elastic support {case_id} |dz| vs Schaum"));
    }

    // Case A-2 (Modal): pure vertical bounce natural frequency omega = sqrt(K/m) = 31.3209 rad/s.
    {
        let (mut bld, cube) = make_cube("SimScale elastic support A-2 modal");
        let k = rf.k_total_n_m;
        let s = bld.add(
            "fe_elastic_support",
            "SupA2",
            100.0,
            100.0,
            &[("mode", ch("Total stiffness")), ("kx", n(k)), ("ky", n(k)), ("kz", n(k))],
        );
        bld.con(s, "surface", cube, "top");
        let mut prj = bld.p;
        prj.study.kind = StudyKind::Modal;
        prj.study.gravity = [0.0; 3];
        prj.study.n_modes = 6;
        let r = run(&prj, 0);

        let omegas: Vec<f64> = r.modes.iter().map(|m| std::f64::consts::TAU * m.freq).collect();
        let best_omega = omegas
            .iter()
            .copied()
            .min_by(|a, b| (a - rf.ref_omega_rad_s).abs().total_cmp(&(b - rf.ref_omega_rad_s).abs()))
            .expect("modal frequencies");
        measure("elastic_sup_a2_modal_omega", best_omega, rf.ref_omega_rad_s);
        assert_rel_close(best_omega, rf.ref_omega_rad_s, 0.005, "Elastic support A-2 modal omega vs sqrt(K/m)");
    }

    // Case A-2 (Transient): cube released from rest under gravity oscillates around z_eq = -0.01 m
    // with angular frequency omega = sqrt(K/m) = 31.3209 rad/s.
    {
        let (mut bld, cube) = make_cube("SimScale elastic support A-2 transient");
        let k = rf.k_total_n_m;
        let s = bld.add(
            "fe_elastic_support",
            "SupA2Dyn",
            100.0,
            100.0,
            &[("mode", ch("Total stiffness")), ("kx", n(k)), ("ky", n(k)), ("kz", n(k))],
        );
        bld.con(s, "surface", cube, "top");
        let mut prj = bld.p;
        prj.study.kind = StudyKind::Transient;
        prj.study.gravity = [0.0, 0.0, -rf.gravity_m_s2];
        prj.study.integrator = Integrator::Hht;
        prj.study.t_end = 1.0;
        prj.study.dt = 2.0e-3;
        prj.study.out_dt = 2.0e-3;
        let r = run(&prj, 0);

        let uz = channel(&r, "Cube", "bottom mean displacement z");
        let t_per = period(&r.time, &uz, 0.05);
        let omega_dyn = std::f64::consts::TAU / t_per;
        measure("elastic_sup_a2_transient_omega", omega_dyn, rf.ref_omega_rad_s);
        assert_rel_close(omega_dyn, rf.ref_omega_rad_s, 0.01, "Elastic support A-2 transient omega vs sqrt(K/m)");
    }

    let _ = std::fs::remove_file(&path);
}

// ============================================================================
// 7. Quarter Shaft Subjected to a Fixed Rotation (90 deg Cyclic Symmetry)
// ============================================================================

#[test]
fn simscale_quarter_shaft_cyclic_symmetry_torsion() {
    let ds = load_dataset();
    let rf = &ds.quarter_shaft_cyclic_symmetry;
    let (rad, len) = (rf.geometry_m.radius, rf.geometry_m.length);
    let path = temp_msh("quarter_shaft_cyclic");
    // 3-block O-grid Hex20 (198 elements): master face (y = 0) and slave face (x = 0) are exact
    // 90-degree rotations of each other.
    let elem_rz = write_quarter_shaft_hex20(&path, rad, len, 3, 4, 6);

    let mut bld = B::new("SimScale quarter shaft cyclic symmetry", "");
    let shaft = bld.add(
        "fe_solid",
        "Shaft",
        300.0,
        100.0,
        &[
            ("element", ch("Hexa 20 (corotational)")),
            ("E", n(rf.material.e_pa)),
            ("nu", n(rf.material.nu)),
            ("rho", n(7850.0)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(
        shaft,
        FePart {
            dim: PartDim::Solid,
            features: vec![u(Shape::VolumeMesh { path: path.clone(), scale: 1.0, offset: [0.0; 3] })],
            plane: Plane::default(),
            areas: vec![
                plane_area("base", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
                plane_area("top", [0.0, 0.0, len], [0.0, 0.0, 1.0]),
                plane_area("master", [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
                plane_area("slave", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
            ],
        },
    );
    bld.fix(shaft, "base", 100.0, 100.0);

    // Cyclic symmetry tie rotating master face (y = 0) by +90 deg about +Z onto slave face (x = 0).
    let cyc = bld.add(
        "fe_cyclic_tie",
        "Cyclic90",
        300.0,
        250.0,
        &[
            ("angle_deg", n(rf.geometry_m.sector_deg)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("origin", v3(0.0, 0.0, 0.0)),
            ("tol", n(1.0e-4)),
        ],
    );
    bld.con(cyc, "master", shaft, "master");
    bld.con(cyc, "slave", shaft, "slave");

    // Rigidly rotate top face z = L by 2e-3 rad about the true shaft axis [0, 0, L].
    let hub = bld.add(
        "body",
        "TopHub",
        550.0,
        100.0,
        &[("mass_mode", ch("Point mass")), ("mass", n(1.0e-3)), ("pos", v3(0.0, 0.0, len))],
    );
    let rbe = bld.add("fe_rbe2", "TopCoupling", 430.0, 100.0, &[("cm", Value::Text("123456".into()))]);
    bld.con(rbe, "nodes", shaft, "top");
    bld.con(rbe, "ref", hub, "frame");
    let twist = bld.add(
        "prescribed_motion",
        "Twist",
        680.0,
        100.0,
        &[
            ("cx", b(true)),
            ("cy", b(true)),
            ("cz", b(true)),
            ("x", f(FnSpec::Const { v: 0.0 })),
            ("y", f(FnSpec::Const { v: 0.0 })),
            ("z", f(FnSpec::Const { v: 0.0 })),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("angle", f(FnSpec::Const { v: rf.rotation_rad })),
        ],
    );
    bld.con(twist, "to", hub, "frame");

    let mut prj = bld.p;
    static_study(&mut prj);
    prj.study.static_nonlinear = false;
    prj.study.store_stress_tensor = Some(true);
    let r = run(&prj, 0);
    let _ = std::fs::remove_file(&path);

    let pairs = last(&r, "Cyclic90", "tied node pairs");
    assert!(pairs >= 40.0, "expected >= 40 tied cyclic node pairs on 90 deg sector faces, got {pairs}");

    // Saint-Venant torsion shear stress tau(r) = sqrt(s_xz^2 + s_yz^2) is linear in r.
    // Extrapolate outer-ring mid-length element centroids (r_c > 0.85 R) to the surface r = R.
    let fr = r
        .stress_tensors
        .iter()
        .rev()
        .find(|f| f.part == "Shaft")
        .expect("quarter shaft stress tensor frame");
    let mut sum_tau_surf = 0.0;
    let mut cnt = 0usize;
    for (ei, &(rc, zc)) in elem_rz.iter().enumerate() {
        if rc > 0.85 * rad && zc > 0.2 * len && zc < 0.8 * len {
            let t = fr.tensors[ei];
            let tau_c = (t[4] as f64).hypot(t[5] as f64);
            sum_tau_surf += tau_c * (rad / rc);
            cnt += 1;
        }
    }
    assert!(cnt > 0, "no outer-ring mid-length elements found");
    let tau_max_mpa = (sum_tau_surf / cnt as f64) * 1.0e-6;

    measure("quarter_shaft_tau_max_vs_simscale_b", tau_max_mpa, rf.simscale_b_tau_max_mpa);
    measure("quarter_shaft_tau_max_vs_exact_iso", tau_max_mpa, rf.exact_isotropic_tau_max_mpa);
    measure("quarter_shaft_tau_max_vs_roark", tau_max_mpa, rf.roark_tau_max_mpa);

    assert_rel_close(tau_max_mpa, rf.exact_isotropic_tau_max_mpa, 0.02, "Quarter shaft tau_max vs G*r*theta/l");
    assert_rel_close(tau_max_mpa, rf.simscale_b_tau_max_mpa, 0.02, "Quarter shaft tau_max vs SimScale Case B");
    assert_rel_close(tau_max_mpa, rf.simscale_c_tau_max_mpa, 0.02, "Quarter shaft tau_max vs SimScale Case C");
    assert_rel_close(tau_max_mpa, rf.simscale_a_tau_max_mpa, 0.025, "Quarter shaft tau_max vs SimScale Case A");
    // Roark table uses rounded G = 80 GPa vs exact E/(2(1+nu)) = 78.846 GPa (-1.44% offset).
    assert_rel_close(tau_max_mpa, rf.roark_tau_max_mpa, 0.03, "Quarter shaft tau_max vs Roark (G=80 GPa)");
}

// ============================================================================
// 8. Hyperelastic Equibiaxial Tension Test (Neo-Hooke, Mooney-Rivlin, Signorini)
// ============================================================================

/// Exact incompressible nominal (1st Piola-Kirchhoff) stress P(lambda) in equibiaxial tension
/// (`lambda_1 = lambda_2 = lambda`, `lambda_3 = lambda^-2`, `I1 = 2*lambda^2 + lambda^-4`) for
/// `W = C10*(I1 - 3) + C01*(I2 - 3) + C20*(I1 - 3)^2`.
fn nominal_equibiaxial(lam: f64, c10: f64, c01: f64, c20: f64) -> f64 {
    let i1 = 2.0 * lam * lam + lam.powi(-4);
    2.0 * (lam - lam.powi(-5)) * (c10 + 2.0 * c20 * (i1 - 3.0) + c01 * lam * lam)
}

#[test]
fn simscale_hyperelastic_equibiaxial_tension() {
    let ds = load_dataset();
    let rf = &ds.hyperelastic_equibiaxial;
    let l = rf.cube_edge_m;
    let path = temp_msh("hyper_equibiaxial");
    write_box_hex_mesh(&path, [0.0; 3], [l; 3], [2, 2, 2], false);

    // Test all three SimScale material fits on the unit cube driven by per-DOF prescribed_motion
    // ramping dx = dy = t from t = 0 to t = 3.0 s (stretch lambda = 1..4) with negligible density
    // (rho = 1e-6 kg/m^3) for smooth quasi-static continuation.
    let cases: [(&str, &str, f64, f64, f64); 3] = [
        ("neo_hooke", "Signorini (multiphysics)", rf.neo_hooke.c10_pa, 0.0, 0.0),
        ("mooney_rivlin", "Hyperelastic Mooney-Rivlin (multiphysics)", rf.mooney_rivlin.c10_pa, rf.mooney_rivlin.c01_pa, 0.0),
        ("signorini", "Signorini (multiphysics)", rf.signorini.c10_pa, rf.signorini.c01_pa, rf.signorini.c20_pa),
    ];

    for (tag, physics, c10, c01, c20) in cases {
        let mut bld = B::new(&format!("SimScale equibiaxial {tag}"), "");
        let mut params: Vec<(&str, Value)> = vec![
            ("physics", ch(physics)),
            ("element", ch("Hexa 8 (corotational)")),
            ("c10", n(c10)),
            ("c01", n(c01)),
            ("kappa", n(rf.kappa_pa)),
            ("rho", n(1.0e-6)),
            ("gravity", b(false)),
        ];
        if physics == "Signorini (multiphysics)" {
            params.push(("c20", n(c20)));
        }
        let cube = bld.add("fe_solid", "Rubber", 300.0, 100.0, &params);
        bld.set_fe(
            cube,
            FePart {
                dim: PartDim::Solid,
                features: vec![u(Shape::VolumeMesh { path: path.clone(), scale: 1.0, offset: [0.0; 3] })],
                plane: Plane::default(),
                areas: vec![
                    plane_area("x0", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
                    plane_area("y0", [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
                    plane_area("z0", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
                    plane_area("x1", [l, 0.0, 0.0], [1.0, 0.0, 0.0]),
                    plane_area("y1", [0.0, l, 0.0], [0.0, 1.0, 0.0]),
                    plane_area("z1", [0.0, 0.0, l], [0.0, 0.0, 1.0]),
                ],
            },
        );
        add_axis_roller(&mut bld, "FixX0", cube, "x0", "cx", 60.0);
        add_axis_roller(&mut bld, "FixY0", cube, "y0", "cy", 120.0);
        add_axis_roller(&mut bld, "FixZ0", cube, "z0", "cz", 180.0);

        let pmx = bld.add(
            "prescribed_motion",
            "PullX",
            500.0,
            60.0,
            &[
                ("cx", b(true)),
                ("cy", b(false)),
                ("cz", b(false)),
                ("x", f(FnSpec::Ramp { y0: 0.0, slope: 1.0 })),
            ],
        );
        bld.con(pmx, "to", cube, "x1");
        let pmy = bld.add(
            "prescribed_motion",
            "PullY",
            500.0,
            140.0,
            &[
                ("cx", b(false)),
                ("cy", b(true)),
                ("cz", b(false)),
                ("y", f(FnSpec::Ramp { y0: 0.0, slope: 1.0 })),
            ],
        );
        bld.con(pmy, "to", cube, "y1");

        let mut prj = bld.p;
        prj.study.kind = StudyKind::Transient;
        prj.study.gravity = [0.0; 3];
        prj.study.integrator = Integrator::EulerImplicit;
        prj.study.t_end = 3.0; // stretches from lambda = 1.0 to 4.0
        prj.study.dt = 0.10;
        prj.study.out_dt = 0.10;
        let r = run(&prj, 0);

        let fx = channel(&r, "PullX", "reaction Fx");
        let fy = channel(&r, "PullY", "reaction Fy");
        let uz = channel(&r, "Rubber", "z1 mean displacement z");

        for &lam in &[2.0_f64, 3.0, 4.0] {
            let idx = index_at_time(&r.time, lam - 1.0);
            let p_exact = nominal_equibiaxial(lam, c10, c01, c20);
            let px = fx[idx].abs() / (l * l);
            let py = fy[idx].abs() / (l * l);
            let lam_z = 1.0 + uz[idx] / l;
            let lam_z_exact = lam.powi(-2);

            measure(&format!("equibiaxial_{tag}_lam{lam:.0}_px"), px, p_exact);
            assert_rel_close(px, p_exact, 0.01, &format!("Equibiaxial {tag} lambda={lam} P_x"));
            assert_rel_close(py, p_exact, 0.01, &format!("Equibiaxial {tag} lambda={lam} P_y"));
            assert_rel_close(lam_z, lam_z_exact, 0.005, &format!("Equibiaxial {tag} lambda={lam} thickness contraction"));
        }
    }
    let _ = std::fs::remove_file(&path);
}

// ============================================================================
// 9. Hyperelastic Planar Tension Test (Pure Shear, Including Negative C10)
// ============================================================================

/// Exact incompressible nominal stress P(lambda) in planar tension (pure shear:
/// `lambda_1 = lambda`, `lambda_2 = 1`, `lambda_3 = lambda^-1`, `I1 = I2 = lambda^2 + 1 + lambda^-2`).
fn nominal_planar(lam: f64, c10: f64, c01: f64, c20: f64) -> f64 {
    let i1 = lam * lam + 1.0 + lam.powi(-2);
    2.0 * (lam - lam.powi(-3)) * (c10 + c01 + 2.0 * c20 * (i1 - 3.0))
}

/// Exact compressible planar-tension (pure-shear: `lambda_1 = lam`, `lambda_2 = 1`) nominal
/// stress `P_x` for the volumetric-deviatoric split
/// `W = C10*(I1_bar - 3) + C01*(I2_bar - 3) + C20*(I1_bar - 3)^2 + (kappa/2)*(J - 1)^2`
/// with stress-free thickness (`P_z = 0`). Matches `nominal_planar` as `kappa -> inf` and
/// accounts for finite-`kappa` compressibility when `C10` and `C01` nearly cancel (e.g. `C10 = -99.16`,
/// `C01 = +100.8 Pa` at `kappa = 2 MPa`).
fn nominal_planar_compressible(lam: f64, c10: f64, c01: f64, c20: f64, kappa: f64) -> (f64, f64) {
    let eval_p = |l3: f64| -> (f64, f64) {
        let j = lam * l3;
        let jm23 = j.powf(-2.0 / 3.0);
        let jm43 = jm23 * jm23;
        let i1 = lam * lam + 1.0 + l3 * l3;
        let i2 = lam * lam + l3 * l3 + lam * lam * l3 * l3;
        let i1b = jm23 * i1;
        let dw_di1b = c10 + 2.0 * c20 * (i1b - 3.0);
        let dw_dj = kappa * (j - 1.0)
            - (2.0 / 3.0) * (jm23 / j) * i1 * dw_di1b
            - (4.0 / 3.0) * (jm43 / j) * i2 * c01;
        let px = 2.0 * lam * (jm23 * dw_di1b + jm43 * (1.0 + l3 * l3) * c01) + dw_dj * l3;
        let pz = 2.0 * l3 * (jm23 * dw_di1b + jm43 * (1.0 + lam * lam) * c01) + dw_dj * lam;
        (px, pz)
    };
    let mut l3 = 1.0 / lam;
    for _ in 0..20 {
        let (_, pz) = eval_p(l3);
        let eps = 1e-7 * l3;
        let (_, pz_p) = eval_p(l3 + eps);
        let dpz = (pz_p - pz) / eps;
        l3 -= pz / dpz;
    }
    let (px, _) = eval_p(l3);
    (px, l3)
}

#[test]
fn simscale_hyperelastic_planar_tension() {
    let ds = load_dataset();
    let rf = &ds.hyperelastic_planar;
    let l = rf.cube_edge_m;
    let path = temp_msh("hyper_planar");
    write_box_hex_mesh(&path, [0.0; 3], [l; 3], [2, 2, 2], false);

    // Note SimScale's Mooney-Rivlin planar fit has C10 = -99.16 Pa < 0 and C01 = +100.8 Pa
    // (G0 = 2*(C10 + C01) = +3.28 Pa > 0), validating unconstrained signed C10/C01 routing.
    let cases: [(&str, &str, f64, f64, f64); 3] = [
        ("neo_hooke", "Signorini (multiphysics)", rf.neo_hooke.c10_pa, 0.0, 0.0),
        ("mooney_rivlin_neg_c10", "Hyperelastic Mooney-Rivlin (multiphysics)", rf.mooney_rivlin.c10_pa, rf.mooney_rivlin.c01_pa, 0.0),
        ("signorini", "Signorini (multiphysics)", rf.signorini.c10_pa, rf.signorini.c01_pa, rf.signorini.c20_pa),
    ];

    for (tag, physics, c10, c01, c20) in cases {
        let mut bld = B::new(&format!("SimScale planar {tag}"), "");
        let mut params: Vec<(&str, Value)> = vec![
            ("physics", ch(physics)),
            ("element", ch("Hexa 8 (corotational)")),
            ("c10", n(c10)),
            ("c01", n(c01)),
            ("kappa", n(rf.kappa_pa)),
            ("rho", n(1.0e-6)),
            ("gravity", b(false)),
        ];
        if physics == "Signorini (multiphysics)" {
            params.push(("c20", n(c20)));
        }
        let cube = bld.add("fe_solid", "Rubber", 300.0, 100.0, &params);
        bld.set_fe(
            cube,
            FePart {
                dim: PartDim::Solid,
                features: vec![u(Shape::VolumeMesh { path: path.clone(), scale: 1.0, offset: [0.0; 3] })],
                plane: Plane::default(),
                areas: vec![
                    plane_area("x0", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
                    plane_area("y0", [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
                    plane_area("y1", [0.0, l, 0.0], [0.0, 1.0, 0.0]),
                    plane_area("z0", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
                    plane_area("x1", [l, 0.0, 0.0], [1.0, 0.0, 0.0]),
                    plane_area("z1", [0.0, 0.0, l], [0.0, 0.0, 1.0]),
                ],
            },
        );
        add_axis_roller(&mut bld, "FixX0", cube, "x0", "cx", 50.0);
        add_axis_roller(&mut bld, "FixY0", cube, "y0", "cy", 100.0);
        add_axis_roller(&mut bld, "FixY1", cube, "y1", "cy", 150.0);
        add_axis_roller(&mut bld, "FixZ0", cube, "z0", "cz", 200.0);

        let pmx = bld.add(
            "prescribed_motion",
            "PullX",
            500.0,
            100.0,
            &[
                ("cx", b(true)),
                ("cy", b(false)),
                ("cz", b(false)),
                ("x", f(FnSpec::Ramp { y0: 0.0, slope: 1.0 })),
            ],
        );
        bld.con(pmx, "to", cube, "x1");

        let mut prj = bld.p;
        prj.study.kind = StudyKind::Transient;
        prj.study.gravity = [0.0; 3];
        prj.study.integrator = Integrator::EulerImplicit;
        prj.study.t_end = 3.0; // stretches from lambda = 1.0 to 4.0
        prj.study.dt = 0.10;
        prj.study.out_dt = 0.10;
        let r = run(&prj, 0);

        let fx = channel(&r, "PullX", "reaction Fx");
        let uz = channel(&r, "Rubber", "z1 mean displacement z");

        for &lam in &[2.0_f64, 3.0, 4.0] {
            let idx = index_at_time(&r.time, lam - 1.0);
            let p_incomp = nominal_planar(lam, c10, c01, c20);
            let (p_exact, lam_z_exact) = nominal_planar_compressible(lam, c10, c01, c20, rf.kappa_pa);
            let px = fx[idx].abs() / (l * l);
            let lam_z = 1.0 + uz[idx] / l;

            measure(&format!("planar_{tag}_lam{lam:.0}_px"), px, p_exact);
            assert_rel_close(px, p_exact, 5.0e-3, &format!("Planar {tag} lambda={lam} P_x (compressible exact)"));
            assert_rel_close(px, p_incomp, 0.025, &format!("Planar {tag} lambda={lam} P_x (vs incompressible)"));
            assert_rel_close(lam_z, lam_z_exact, 0.005, &format!("Planar {tag} lambda={lam} thickness contraction"));
        }
    }
    let _ = std::fs::remove_file(&path);
}
