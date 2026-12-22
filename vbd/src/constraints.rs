//! Constitutive models, mesh builders, collider signed-distance fields, and analytic
//! $3\times 3$ block derivatives for Unified Vertex Block Descent (SI units).
//!
//! References:
//! - A. H. Chen et al., "Vertex Block Descent," ACM Trans. Graph. 43(4), SIGGRAPH 2024.
//! - C. Giles et al., "Augmented Vertex Block Descent," ACM Trans. Graph. 44(4), SIGGRAPH 2025.
//! - B. Smith, F. de Goes, T. Kim, "Stable Neo-Hookean Flesh Simulation," ACM Trans. Graph. 37(2), 2018.
//! - A. Van Gelder, "Approximate Simulation of Elastic Membranes by Triangulated Spring Meshes,"
//!   J. Graphics Tools 3(2), 1998.
//! - E. Grinspun et al., "Discrete Shells," SCA, 2003; R. Bridson et al., SCA, 2003.
//! - M. Li et al., "Incremental Potential Contact," ACM Trans. Graph. 39(4), 2020.
//! - M. Teschner et al., "Optimized Spatial Hashing for Collision Detection of Deformable Objects,"
//!   VMV, 2003.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use crate::coloring::{Coloring, build_coloring};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BodyKind {
    Cloth,
    SoftTet,
    CableRod,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PinMode {
    TwoCorners,
    TopEdge,
    StartEnd,
    BothEnds,
    None,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColliderKind {
    Box = 0,
    Sphere = 1,
    Cylinder = 2,
    Capsule = 3,
}

/// Dynamic Chrono rigid-body collider passed at each co-simulation step.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Collider {
    pub id: i32,
    pub kind: ColliderKind,
    /// Center position in world frame [m].
    pub pos: [f64; 3],
    /// Unit quaternion `[w, x, y, z]`.
    pub quat: [f64; 4],
    /// Linear velocity in world frame [m/s].
    pub vel: [f64; 3],
    /// Angular velocity in world frame [rad/s].
    pub angvel: [f64; 3],
    /// Shape dimensions: Box `[lx, ly, lz]`, Sphere `[r, 0, 0]`,
    /// Cylinder `[r, height, axis(0/1/2)]`, Capsule `[r, height, axis(0/1/2)]`.
    pub dims: [f64; 3],
    /// Coulomb friction coefficient [-].
    pub friction: f64,
}

pub fn default_contact_thickness() -> f64 {
    0.008
}

/// Full configuration of a deformable body in SI units.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VbdConfig {
    pub kind: BodyKind,
    pub dims: [f64; 3],
    pub pos: [f64; 3],
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub rho: f64,
    pub young: f64,
    pub nu: f64,
    pub bending: f64,
    pub damping: f64,
    pub substeps: usize,
    pub iterations: usize,
    pub pin_mode: PinMode,
    pub friction: f64,
    pub floor_z: f64,
    #[serde(default)]
    pub self_collision: bool,
    #[serde(default = "default_contact_thickness")]
    pub contact_thickness: f64,
}

/// Summary telemetry emitted after a step.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct VbdStepStats {
    pub vertex_count: usize,
    pub kinetic_energy: f64,
    pub elastic_energy: f64,
    pub com: [f64; 3],
    pub max_disp: f64,
    pub min_det_f: f64,
    /// Step-averaged Rayleigh damping + contact friction dissipation power [W].
    #[serde(default)]
    pub dissipation_power: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct StretchEdge {
    pub a: u32,
    pub b: u32,
    pub rest_len: f64,
    pub stiffness: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct DihedralBend {
    pub v0: u32,
    pub v1: u32,
    pub v2: u32,
    pub v3: u32,
    pub rest_angle: f64,
    pub k_bend: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct TetElement {
    pub v: [u32; 4],
    pub rest_vol: f64,
    /// Material shape-function gradients `\nabla_X N_k` for `k = 0..4`.
    pub g: [[f64; 3]; 4],
}

#[derive(Clone, Copy, Debug)]
pub struct RodBend {
    pub v: [u32; 3],
    pub k_bend: f64,
}

/// Complete discrete VBD problem with precomputed CSR vertex-to-element adjacency and graph coloring.
#[derive(Clone, Debug)]
pub struct VbdProblem {
    pub config: VbdConfig,
    pub rest_pos: Vec<[f64; 3]>,
    pub masses: Vec<f64>,
    pub pinned: Vec<bool>,
    pub edges: Vec<StretchEdge>,
    pub bends: Vec<DihedralBend>,
    pub tets: Vec<TetElement>,
    pub rods: Vec<RodBend>,
    /// Lamé shear modulus `\mu = E / (2(1+\nu))` [Pa].
    pub mu: f64,
    /// Shifted Stable Neo-Hookean bulk parameter `\lambda_{\text{NH}} = \lambda_{\text{Lamé}} + \mu` [Pa].
    pub lam_nh: f64,
    /// Contact half-thickness margin [m].
    pub contact_margin: f64,
    /// Material/mass floor for rigid/floor/self penalty stiffness [N/m].
    pub k_pen_base: f64,
    /// Material/mass ceiling scale for penalty stiffness [N/m].
    pub k_pen_max: f64,
    /// Vertex-to-edge CSR: entries pack `(edge_id << 1) | slot`.
    pub v_edge_off: Vec<u32>,
    pub v_edge_list: Vec<u32>,
    /// Vertex-to-dihedral-bend CSR: entries pack `(bend_id << 2) | slot`.
    pub v_bend_off: Vec<u32>,
    pub v_bend_list: Vec<u32>,
    /// Vertex-to-tet CSR: entries pack `(tet_id << 2) | slot`.
    pub v_tet_off: Vec<u32>,
    pub v_tet_list: Vec<u32>,
    /// Vertex-to-rod-bend CSR: entries pack `(rod_id << 2) | slot`.
    pub v_rod_off: Vec<u32>,
    pub v_rod_list: Vec<u32>,
    /// 1-hop vertex adjacency CSR (sorted ascending per vertex, includes self).
    pub excl1_off: Vec<u32>,
    pub excl1_list: Vec<u32>,
    /// 2-hop vertex exclusion CSR (sorted ascending per vertex, graph distance <= 2).
    pub excl2_off: Vec<u32>,
    pub excl2_list: Vec<u32>,
    pub coloring: Coloring,
}

impl VbdProblem {
    pub fn num_verts(&self) -> usize {
        self.rest_pos.len()
    }

    pub fn from_config(cfg: &VbdConfig) -> Result<Self, String> {
        if cfg.rho <= 0.0 || !cfg.rho.is_finite() {
            return Err("rho must be finite and > 0 kg/m³".into());
        }
        if cfg.young <= 0.0 || !cfg.young.is_finite() {
            return Err("young must be finite and > 0 Pa".into());
        }
        if cfg.nu < 0.0 || cfg.nu >= 0.5 || !cfg.nu.is_finite() {
            return Err("Poisson ratio nu must lie in [0, 0.5)".into());
        }
        if cfg.bending < 0.0 || !cfg.bending.is_finite() {
            return Err("bending must be finite and >= 0 N·m".into());
        }
        if cfg.damping < 0.0 || !cfg.damping.is_finite() {
            return Err("damping must be finite and >= 0".into());
        }
        if cfg.friction < 0.0 || !cfg.friction.is_finite() {
            return Err("friction must be finite and >= 0".into());
        }
        if cfg.substeps == 0 || cfg.iterations == 0 {
            return Err("substeps and iterations must be >= 1".into());
        }
        if cfg.contact_thickness <= 0.0 || !cfg.contact_thickness.is_finite() {
            return Err("contact_thickness must be finite and > 0 m".into());
        }

        let mu = cfg.young / (2.0 * (1.0 + cfg.nu));
        let lam_lame = cfg.young * cfg.nu / ((1.0 + cfg.nu) * (1.0 - 2.0 * cfg.nu));
        let lam_nh = lam_lame + mu;

        let mut rest_pos = Vec::new();
        let mut masses = Vec::new();
        let mut pinned = Vec::new();
        let mut edges = Vec::new();
        let mut bends = Vec::new();
        let mut tets = Vec::new();
        let mut rods = Vec::new();
        let mut contact_margin = 0.0;

        match cfg.kind {
            BodyKind::Cloth => {
                let nx = cfg.nx.max(1);
                let ny = cfg.ny.max(1);
                let lx = cfg.dims[0].abs().max(1e-4);
                let ly = cfg.dims[1].abs().max(1e-4);
                let th = cfg.dims[2].abs().max(1e-4);
                let char_len = (lx / nx as f64).min(ly / ny as f64).max(1e-4);
                contact_margin = (0.5 * th.max(cfg.contact_thickness.abs())).clamp(1e-4, 0.25 * char_len);

                let nv = (nx + 1) * (ny + 1);
                rest_pos.resize(nv, [0.0; 3]);
                masses.resize(nv, 0.0);
                pinned.resize(nv, false);

                for iy in 0..=ny {
                    let y = cfg.pos[1] - 0.5 * ly + ly * (iy as f64) / (ny as f64);
                    for ix in 0..=nx {
                        let x = cfg.pos[0] - 0.5 * lx + lx * (ix as f64) / (nx as f64);
                        let id = iy * (nx + 1) + ix;
                        rest_pos[id] = [x, y, cfg.pos[2]];
                        pinned[id] = match cfg.pin_mode {
                            PinMode::TwoCorners => iy == ny && (ix == 0 || ix == nx),
                            PinMode::TopEdge => iy == ny,
                            PinMode::StartEnd => ix == 0,
                            PinMode::BothEnds => ix == 0 || ix == nx,
                            PinMode::None => false,
                        };
                    }
                }

                let mut tris: Vec<[u32; 3]> = Vec::with_capacity(2 * nx * ny);
                for iy in 0..ny {
                    for ix in 0..nx {
                        let v00 = (iy * (nx + 1) + ix) as u32;
                        let v10 = v00 + 1;
                        let v01 = v00 + (nx + 1) as u32;
                        let v11 = v01 + 1;
                        if (ix + iy) % 2 == 0 {
                            tris.push([v00, v10, v11]);
                            tris.push([v00, v11, v01]);
                        } else {
                            tris.push([v00, v10, v01]);
                            tris.push([v10, v11, v01]);
                        }
                    }
                }

                let mut edge_area: BTreeMap<(u32, u32), f64> = BTreeMap::new();
                let mut edge_tris: BTreeMap<(u32, u32), Vec<(u32, u32, u32)>> = BTreeMap::new();
                for [a, b, c] in tris {
                    let area = 0.5
                        * vnorm(vcross(
                            vsub(rest_pos[b as usize], rest_pos[a as usize]),
                            vsub(rest_pos[c as usize], rest_pos[a as usize]),
                        ));
                    let m_tri = cfg.rho * th * area;
                    masses[a as usize] += m_tri / 3.0;
                    masses[b as usize] += m_tri / 3.0;
                    masses[c as usize] += m_tri / 3.0;
                    for (u, v, opp) in [(a, b, c), (b, c, a), (c, a, b)] {
                        let key = (u.min(v), u.max(v));
                        *edge_area.entry(key).or_insert(0.0) += area;
                        edge_tris.entry(key).or_default().push((u, v, opp));
                    }
                }

                for ((u, v), a_sum) in &edge_area {
                    let l0 = vnorm(vsub(rest_pos[*u as usize], rest_pos[*v as usize]));
                    let ks = cfg.young * th * (*a_sum) / (l0 * l0);
                    edges.push(StretchEdge { a: *u, b: *v, rest_len: l0, stiffness: ks });
                }

                if cfg.bending > 0.0 {
                    for (key, ts) in &edge_tris {
                        if ts.len() == 2 {
                            let (e_a, e_b, wing2) = ts[0];
                            let (_, _, wing3) = ts[1];
                            let e_len = vnorm(vsub(rest_pos[e_b as usize], rest_pos[e_a as usize]));
                            let a_sum = edge_area[key];
                            let kb = cfg.bending * (e_len * e_len) / a_sum.max(1e-12);
                            let (_, _, _, theta0, _) = eval_dihedral_bend(
                                rest_pos[e_a as usize],
                                rest_pos[e_b as usize],
                                rest_pos[wing2 as usize],
                                rest_pos[wing3 as usize],
                                0.0,
                                kb,
                            );
                            bends.push(DihedralBend {
                                v0: e_a,
                                v1: e_b,
                                v2: wing2,
                                v3: wing3,
                                rest_angle: theta0,
                                k_bend: kb,
                            });
                        }
                    }
                }
            }
            BodyKind::SoftTet => {
                let nx = cfg.nx.max(1);
                let ny = cfg.ny.max(1);
                let nz = cfg.nz.max(1);
                let lx = cfg.dims[0].abs().max(1e-4);
                let ly = cfg.dims[1].abs().max(1e-4);
                let lz = cfg.dims[2].abs().max(1e-4);

                let nv = (nx + 1) * (ny + 1) * (nz + 1);
                rest_pos.resize(nv, [0.0; 3]);
                masses.resize(nv, 0.0);
                pinned.resize(nv, false);

                let vid = |ix: usize, iy: usize, iz: usize| -> usize { (iz * (ny + 1) + iy) * (nx + 1) + ix };

                for iz in 0..=nz {
                    let z = cfg.pos[2] - 0.5 * lz + lz * (iz as f64) / (nz as f64);
                    for iy in 0..=ny {
                        let y = cfg.pos[1] - 0.5 * ly + ly * (iy as f64) / (ny as f64);
                        for ix in 0..=nx {
                            let x = cfg.pos[0] - 0.5 * lx + lx * (ix as f64) / (nx as f64);
                            let id = vid(ix, iy, iz);
                            rest_pos[id] = [x, y, z];
                            pinned[id] = match cfg.pin_mode {
                                PinMode::None => false,
                                PinMode::StartEnd => ix == 0,
                                PinMode::BothEnds => ix == 0 || ix == nx,
                                PinMode::TopEdge => iz == nz,
                                PinMode::TwoCorners => iz == nz && iy == ny && (ix == 0 || ix == nx),
                            };
                        }
                    }
                }

                // Conforming 5-tet decomposition of hexahedral cells.
                for iz in 0..nz {
                    for iy in 0..ny {
                        for ix in 0..nx {
                            let c000 = vid(ix, iy, iz) as u32;
                            let c100 = vid(ix + 1, iy, iz) as u32;
                            let c010 = vid(ix, iy + 1, iz) as u32;
                            let c110 = vid(ix + 1, iy + 1, iz) as u32;
                            let c001 = vid(ix, iy, iz + 1) as u32;
                            let c101 = vid(ix + 1, iy, iz + 1) as u32;
                            let c011 = vid(ix, iy + 1, iz + 1) as u32;
                            let c111 = vid(ix + 1, iy + 1, iz + 1) as u32;

                            let local = if (ix + iy + iz) % 2 == 0 {
                                [
                                    [c000, c100, c110, c101],
                                    [c000, c110, c010, c011],
                                    [c000, c001, c101, c011],
                                    [c111, c110, c101, c011],
                                    [c000, c110, c101, c011],
                                ]
                            } else {
                                [
                                    [c000, c100, c010, c001],
                                    [c100, c110, c010, c111],
                                    [c100, c101, c001, c111],
                                    [c010, c001, c011, c111],
                                    [c100, c010, c001, c111],
                                ]
                            };

                            for [a, mut b, mut c, d] in local {
                                let dm = m3_cols(
                                    vsub(rest_pos[b as usize], rest_pos[a as usize]),
                                    vsub(rest_pos[c as usize], rest_pos[a as usize]),
                                    vsub(rest_pos[d as usize], rest_pos[a as usize]),
                                );
                                if m3_det(dm) < 0.0 {
                                    std::mem::swap(&mut b, &mut c);
                                }
                                let (v0, g) = tet_rest_data([
                                    rest_pos[a as usize],
                                    rest_pos[b as usize],
                                    rest_pos[c as usize],
                                    rest_pos[d as usize],
                                ])?;
                                let mt = cfg.rho * v0;
                                for &vv in &[a, b, c, d] {
                                    masses[vv as usize] += 0.25 * mt;
                                }
                                tets.push(TetElement { v: [a, b, c, d], rest_vol: v0, g });
                            }
                        }
                    }
                }
            }
            BodyKind::CableRod => {
                let nx = cfg.nx.max(1);
                let lx = cfg.dims[0].abs().max(1e-4);
                let r_sec = cfg.dims[1].abs().max(1e-4);
                let area = std::f64::consts::PI * r_sec * r_sec;
                let char_len = (lx / (nx as f64)).max(1e-4);
                contact_margin = r_sec.clamp(1e-4, 0.25 * char_len);
                let axis = if cfg.dims[2] >= 1.5 {
                    2usize
                } else if cfg.dims[2] >= 0.5 {
                    1usize
                } else {
                    0usize
                };

                let nv = nx + 1;
                rest_pos.resize(nv, [0.0; 3]);
                masses.resize(nv, 0.0);
                pinned.resize(nv, false);

                for ix in 0..=nx {
                    let s = (ix as f64) / (nx as f64);
                    rest_pos[ix] = match axis {
                        0 => [cfg.pos[0] + s * lx, cfg.pos[1], cfg.pos[2]],
                        1 => [cfg.pos[0], cfg.pos[1] + s * lx, cfg.pos[2]],
                        _ => {
                            // Tiny deterministic helical imperfection (5% of radius) breaks exact
                            // vertical axial symmetry so a dropped cable buckles and coils in 3D.
                            let eps_xy = 0.05 * r_sec;
                            let ang = 2.0 * std::f64::consts::PI * s;
                            [
                                cfg.pos[0] + eps_xy * ang.sin(),
                                cfg.pos[1] + eps_xy * (1.0 - ang.cos()),
                                cfg.pos[2] + s * lx,
                            ]
                        }
                    };
                    pinned[ix] = match cfg.pin_mode {
                        PinMode::StartEnd => ix == 0,
                        PinMode::BothEnds | PinMode::TwoCorners | PinMode::TopEdge => ix == 0 || ix == nx,
                        PinMode::None => false,
                    };
                }

                for ix in 0..nx {
                    let a = ix as u32;
                    let b = (ix + 1) as u32;
                    let l0 = vnorm(vsub(rest_pos[a as usize], rest_pos[b as usize]));
                    let m_seg = cfg.rho * area * l0;
                    masses[a as usize] += 0.5 * m_seg;
                    masses[b as usize] += 0.5 * m_seg;
                    let ks = cfg.young * area / l0;
                    edges.push(StretchEdge { a, b, rest_len: l0, stiffness: ks });
                }

                if cfg.bending > 0.0 && nx >= 2 {
                    for ix in 1..nx {
                        let l_avg = 0.5 * (edges[ix - 1].rest_len + edges[ix].rest_len);
                        rods.push(RodBend {
                            v: [(ix - 1) as u32, ix as u32, (ix + 1) as u32],
                            k_bend: cfg.bending / l_avg.max(1e-12),
                        });
                    }
                }
            }
        }

        Ok(Self::from_parts(
            cfg.clone(),
            rest_pos,
            masses,
            pinned,
            edges,
            bends,
            tets,
            rods,
            mu,
            lam_nh,
            contact_margin,
        ))
    }

    /// Builds CSR adjacency, 1-hop / 2-hop topological exclusion sets, and graph coloring
    /// from pre-assembled mesh and constraint arrays.
    pub fn from_parts(
        config: VbdConfig,
        rest_pos: Vec<[f64; 3]>,
        masses: Vec<f64>,
        pinned: Vec<bool>,
        edges: Vec<StretchEdge>,
        bends: Vec<DihedralBend>,
        tets: Vec<TetElement>,
        rods: Vec<RodBend>,
        mu: f64,
        lam_nh: f64,
        contact_margin: f64,
    ) -> Self {
        let nv = rest_pos.len();
        let char_len = match config.kind {
            BodyKind::Cloth => {
                (config.dims[0].abs() / config.nx.max(1) as f64).min(config.dims[1].abs() / config.ny.max(1) as f64)
            }
            BodyKind::SoftTet => (config.dims[0].abs() / config.nx.max(1) as f64)
                .min(config.dims[1].abs() / config.ny.max(1) as f64)
                .min(config.dims[2].abs() / config.nz.max(1) as f64),
            BodyKind::CableRod => config.dims[0].abs() / config.nx.max(2) as f64,
        }
        .max(1e-4);
        let total_mass = masses.iter().sum::<f64>();
        let k_pen_base = (total_mass * 2.0e3 / (nv.max(1) as f64)).max(config.young * char_len * 0.05);
        let k_pen_max = k_pen_base * 1.0e3;

        let (v_edge_off, v_edge_list) = build_csr(nv, edges.iter().map(|e| [e.a, e.b]), 1);
        let (v_bend_off, v_bend_list) = build_csr(nv, bends.iter().map(|b| [b.v0, b.v1, b.v2, b.v3]), 2);
        let (v_tet_off, v_tet_list) = build_csr(nv, tets.iter().map(|t| t.v), 2);
        let (v_rod_off, v_rod_list) = build_csr(nv, rods.iter().map(|r| r.v), 2);
        let (excl1_off, excl1_list, excl2_off, excl2_list) = build_topological_exclusions(nv, &edges, &tets);
        let coloring = build_coloring(nv, &edges, &bends, &tets, &rods);

        Self {
            config,
            rest_pos,
            masses,
            pinned,
            edges,
            bends,
            tets,
            rods,
            mu,
            lam_nh,
            contact_margin,
            k_pen_base,
            k_pen_max,
            v_edge_off,
            v_edge_list,
            v_bend_off,
            v_bend_list,
            v_tet_off,
            v_tet_list,
            v_rod_off,
            v_rod_list,
            excl1_off,
            excl1_list,
            excl2_off,
            excl2_list,
            coloring,
        }
    }

    /// Returns `true` if vertices `u` and `v` are within 1-hop graph distance (`dist <= 1`).
    #[inline]
    pub fn within_1hop(&self, u: u32, v: u32) -> bool {
        let a = self.excl1_off[u as usize] as usize;
        let b = self.excl1_off[u as usize + 1] as usize;
        self.excl1_list[a..b].binary_search(&v).is_ok()
    }

    /// Returns `true` if vertices `u` and `v` are within 2-hop graph distance (`dist <= 2`).
    #[inline]
    pub fn within_2hop(&self, u: u32, v: u32) -> bool {
        let a = self.excl2_off[u as usize] as usize;
        let b = self.excl2_off[u as usize + 1] as usize;
        self.excl2_list[a..b].binary_search(&v).is_ok()
    }
}

fn build_topological_exclusions(
    nv: usize,
    edges: &[StretchEdge],
    tets: &[TetElement],
) -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>) {
    let mut adj1: Vec<Vec<u32>> = (0..nv).map(|i| vec![i as u32]).collect();
    for e in edges {
        adj1[e.a as usize].push(e.b);
        adj1[e.b as usize].push(e.a);
    }
    for t in tets {
        for i in 0..4 {
            for j in (i + 1)..4 {
                let u = t.v[i];
                let v = t.v[j];
                adj1[u as usize].push(v);
                adj1[v as usize].push(u);
            }
        }
    }
    for list in &mut adj1 {
        list.sort_unstable();
        list.dedup();
    }

    let mut adj2: Vec<Vec<u32>> = vec![Vec::new(); nv];
    for i in 0..nv {
        let mut s = adj1[i].clone();
        for &nb in &adj1[i] {
            s.extend_from_slice(&adj1[nb as usize]);
        }
        s.sort_unstable();
        s.dedup();
        adj2[i] = s;
    }

    let pack = |lists: &[Vec<u32>]| -> (Vec<u32>, Vec<u32>) {
        let mut off = Vec::with_capacity(nv + 1);
        let mut flat = Vec::new();
        off.push(0);
        for l in lists {
            flat.extend_from_slice(l);
            off.push(flat.len() as u32);
        }
        (off, flat)
    };
    let (off1, list1) = pack(&adj1);
    let (off2, list2) = pack(&adj2);
    (off1, list1, off2, list2)
}

fn build_csr<const K: usize>(
    nv: usize,
    elems: impl Iterator<Item = [u32; K]> + Clone,
    slot_bits: u32,
) -> (Vec<u32>, Vec<u32>) {
    let mut counts = vec![0u32; nv];
    let mut total = 0usize;
    for vs in elems.clone() {
        for &v in &vs {
            counts[v as usize] += 1;
            total += 1;
        }
    }
    let mut off = Vec::with_capacity(nv + 1);
    let mut acc = 0u32;
    off.push(0);
    for &c in &counts {
        acc += c;
        off.push(acc);
    }
    let mut cursor = off[..nv].to_vec();
    let mut list = vec![0u32; total];
    for (eid, vs) in elems.enumerate() {
        for (slot, &v) in vs.iter().enumerate() {
            let p = cursor[v as usize] as usize;
            list[p] = ((eid as u32) << slot_bits) | (slot as u32);
            cursor[v as usize] += 1;
        }
    }
    (off, list)
}

// ------------------------------------------------------------------ 3D vector & matrix algebra

#[inline]
pub fn vadd(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub fn vsub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn vscale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub fn vdot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn vnorm2(a: [f64; 3]) -> f64 {
    vdot(a, a)
}

#[inline]
pub fn vnorm(a: [f64; 3]) -> f64 {
    vnorm2(a).sqrt()
}

#[inline]
pub fn vcross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
pub fn qrot(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let u = [q[1], q[2], q[3]];
    let s = q[0];
    let t = vscale(vcross(u, v), 2.0);
    vadd(vadd(v, vscale(t, s)), vcross(u, t))
}

#[inline]
pub fn qrot_inv(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    qrot([q[0], -q[1], -q[2], -q[3]], v)
}

#[inline]
pub fn m3_cols(c0: [f64; 3], c1: [f64; 3], c2: [f64; 3]) -> [[f64; 3]; 3] {
    [[c0[0], c1[0], c2[0]], [c0[1], c1[1], c2[1]], [c0[2], c1[2], c2[2]]]
}

#[inline]
pub fn m3_det(a: [[f64; 3]; 3]) -> f64 {
    a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
}

#[inline]
pub fn m3_cof(a: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let c0 = vcross([a[0][1], a[1][1], a[2][1]], [a[0][2], a[1][2], a[2][2]]);
    let c1 = vcross([a[0][2], a[1][2], a[2][2]], [a[0][0], a[1][0], a[2][0]]);
    let c2 = vcross([a[0][0], a[1][0], a[2][0]], [a[0][1], a[1][1], a[2][1]]);
    m3_cols(c0, c1, c2)
}

#[inline]
pub fn m3_inv(a: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let d = m3_det(a);
    if d.abs() < 1e-18 {
        return None;
    }
    let cof = m3_cof(a);
    let inv = 1.0 / d;
    Some([
        [cof[0][0] * inv, cof[1][0] * inv, cof[2][0] * inv],
        [cof[0][1] * inv, cof[1][1] * inv, cof[2][1] * inv],
        [cof[0][2] * inv, cof[1][2] * inv, cof[2][2] * inv],
    ])
}

#[inline]
pub fn m3_mv(a: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    ]
}

#[inline]
pub fn m3_mm(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

#[inline]
pub fn m3_t_m(a: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[0][i] * a[0][j] + a[1][i] * a[1][j] + a[2][i] * a[2][j];
        }
    }
    out
}

#[inline]
pub fn m3_m_mt(a: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * a[j][0] + a[i][1] * a[j][1] + a[i][2] * a[j][2];
        }
    }
    out
}

/// Solves symmetric positive definite $3\times 3$ system `H * dx = f` via modified `LDLT` with
/// diagonal floor clamping (`1e-9 * max(1e-12, tr(H)/3)`).
#[inline]
pub fn solve_3x3_ldlt(h: [[f64; 3]; 3], f: [f64; 3]) -> [f64; 3] {
    let tr = (h[0][0] + h[1][1] + h[2][2]) / 3.0;
    let eps = 1.0e-9 * tr.max(1.0e-12);
    let d0 = h[0][0].max(eps);
    let l10 = h[0][1] / d0;
    let l20 = h[0][2] / d0;
    let d1 = (h[1][1] - d0 * l10 * l10).max(eps);
    let l21 = (h[1][2] - d0 * l10 * l20) / d1;
    let d2 = (h[2][2] - d0 * l20 * l20 - d1 * l21 * l21).max(eps);

    let y0 = f[0];
    let y1 = f[1] - l10 * y0;
    let y2 = f[2] - l20 * y0 - l21 * y1;

    let z0 = y0 / d0;
    let z1 = y1 / d1;
    let z2 = y2 / d2;

    let dx2 = z2;
    let dx1 = z1 - l21 * dx2;
    let dx0 = z0 - l10 * dx1 - l20 * dx2;
    [dx0, dx1, dx2]
}

// ------------------------------------------------------------------ Element evaluators (f64)

pub fn tet_rest_data(x: [[f64; 3]; 4]) -> Result<(f64, [[f64; 3]; 4]), String> {
    let dm = m3_cols(vsub(x[1], x[0]), vsub(x[2], x[0]), vsub(x[3], x[0]));
    let det = m3_det(dm);
    if det <= 1e-15 {
        return Err(format!("degenerate or inverted rest tetrahedron (det={det:.3e})"));
    }
    let bm = m3_inv(dm).ok_or_else(|| "singular tet rest matrix".to_string())?;
    let g1 = bm[0];
    let g2 = bm[1];
    let g3 = bm[2];
    let g0 = [-(g1[0] + g2[0] + g3[0]), -(g1[1] + g2[1] + g3[1]), -(g1[2] + g2[2] + g3[2])];
    Ok((det / 6.0, [g0, g1, g2, g3]))
}

/// Evaluates Stable Neo-Hookean Tet4 energy, all 4 vertex gradients, all 4 diagonal $3\times 3$
/// Hessians (exact and always SPD), `J = det(F)`, `F`, and `cof(F)`.
pub fn eval_tet_neohookean(
    x: [[f64; 3]; 4],
    rest_vol: f64,
    g: [[f64; 3]; 4],
    mu: f64,
    lam_nh: f64,
) -> (f64, [[f64; 3]; 4], [[[f64; 3]; 3]; 4], f64, [[f64; 3]; 3], [[f64; 3]; 3]) {
    let mut f = [[0.0; 3]; 3];
    for k in 0..4 {
        for r in 0..3 {
            for c in 0..3 {
                f[r][c] += x[k][r] * g[k][c];
            }
        }
    }
    let j = m3_det(f);
    let cof = m3_cof(f);
    let mut ic = 0.0;
    for r in 0..3 {
        for c in 0..3 {
            ic += f[r][c] * f[r][c];
        }
    }
    let psi = 0.5 * mu * (ic - 3.0) - mu * (j - 1.0) + 0.5 * lam_nh * (j - 1.0) * (j - 1.0);
    let e = rest_vol * psi;
    let cj = lam_nh * (j - 1.0) - mu;
    let mut p = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            p[r][c] = mu * f[r][c] + cj * cof[r][c];
        }
    }

    let mut grad = [[0.0; 3]; 4];
    let mut h_diag = [[[0.0; 3]; 3]; 4];
    for k in 0..4 {
        grad[k] = vscale(m3_mv(p, g[k]), rest_vol);
        let w = m3_mv(cof, g[k]);
        let g2 = vnorm2(g[k]);
        for r in 0..3 {
            for c in 0..3 {
                let diag = if r == c { mu * g2 } else { 0.0 };
                h_diag[k][r][c] = rest_vol * (diag + lam_nh * w[r] * w[c]);
            }
        }
    }
    (e, grad, h_diag, j, f, cof)
}

/// Evaluates stretch spring energy, gradient on `xa`, and SPD-clamped $3\times 3$ Hessian.
pub fn eval_stretch_spring(xa: [f64; 3], xb: [f64; 3], rest_len: f64, k_s: f64) -> (f64, [f64; 3], [[f64; 3]; 3]) {
    let d = vsub(xa, xb);
    let l = vnorm(d);
    if l < 1e-12 {
        return (0.5 * k_s * rest_len * rest_len, [0.0; 3], [[0.0; 3]; 3]);
    }
    let n = vscale(d, 1.0 / l);
    let dl = l - rest_len;
    let e = 0.5 * k_s * dl * dl;
    let ga = vscale(n, k_s * dl);
    let c_perp = (1.0 - rest_len / l).max(0.0);
    let mut h = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            let eye = if r == c { 1.0 } else { 0.0 };
            let nn = n[r] * n[c];
            h[r][c] = k_s * (nn + c_perp * (eye - nn));
        }
    }
    (e, ga, h)
}

/// Evaluates Discrete Shells dihedral bending energy, 4-vertex gradients, Gauss-Newton SPD
/// diagonal Hessians, signed angle `theta`, and raw angle gradients `u`.
pub fn eval_dihedral_bend(
    x0: [f64; 3],
    x1: [f64; 3],
    x2: [f64; 3],
    x3: [f64; 3],
    theta0: f64,
    kb: f64,
) -> (f64, [[f64; 3]; 4], [[[f64; 3]; 3]; 4], f64, [[f64; 3]; 4]) {
    let e = vsub(x1, x0);
    let e_len = vnorm(e);
    if e_len < 1e-12 {
        return (0.0, [[0.0; 3]; 4], [[[0.0; 3]; 3]; 4], theta0, [[0.0; 3]; 4]);
    }
    let e_hat = vscale(e, 1.0 / e_len);
    let e02 = vsub(x2, x0);
    let e03 = vsub(x3, x0);
    let e12 = vsub(x2, x1);
    let e13 = vsub(x3, x1);

    let n1 = vcross(e, e02);
    let n2 = vcross(e03, e);
    let n1_len2 = vnorm2(n1);
    let n2_len2 = vnorm2(n2);
    if n1_len2 < 1e-24 || n2_len2 < 1e-24 {
        return (0.0, [[0.0; 3]; 4], [[[0.0; 3]; 3]; 4], theta0, [[0.0; 3]; 4]);
    }
    let n1_len = n1_len2.sqrt();
    let n2_len = n2_len2.sqrt();
    let n1_hat = vscale(n1, 1.0 / n1_len);
    let n2_hat = vscale(n2, 1.0 / n2_len);

    let cos_t = vdot(n1_hat, n2_hat).clamp(-1.0, 1.0);
    let sin_t = vdot(vcross(n2_hat, n1_hat), e_hat);
    let theta = sin_t.atan2(cos_t);

    let u2 = vscale(n1, e_len / n1_len2);
    let u3 = vscale(n2, e_len / n2_len2);
    let u0 = vadd(vscale(n1_hat, vdot(e12, e_hat) / n1_len), vscale(n2_hat, vdot(e13, e_hat) / n2_len));
    let u1 = vadd(vscale(n1_hat, -vdot(e02, e_hat) / n1_len), vscale(n2_hat, -vdot(e03, e_hat) / n2_len));

    let dtheta = theta - theta0;
    let energy = 0.5 * kb * dtheta * dtheta;
    let u = [u0, u1, u2, u3];
    let mut grad = [[0.0; 3]; 4];
    let mut h_gn = [[[0.0; 3]; 3]; 4];
    for k in 0..4 {
        grad[k] = vscale(u[k], kb * dtheta);
        for r in 0..3 {
            for c in 0..3 {
                h_gn[k][r][c] = kb * u[k][r] * u[k][c];
            }
        }
    }
    (energy, grad, h_gn, theta, u)
}

/// Evaluates Cable/Rod curvature bending `E = 0.5 * kb * ||t2 - t1||^2`, 3-vertex gradients,
/// Gauss-Newton SPD Hessians, and Jacobians `J_m`.
pub fn eval_rod_bend(
    xm: [f64; 3],
    xi: [f64; 3],
    xp: [f64; 3],
    kb: f64,
) -> (f64, [[f64; 3]; 3], [[[f64; 3]; 3]; 3], [[[f64; 3]; 3]; 3]) {
    let e1 = vsub(xi, xm);
    let e2 = vsub(xp, xi);
    let l1 = vnorm(e1);
    let l2 = vnorm(e2);
    if l1 < 1e-12 || l2 < 1e-12 {
        return (0.0, [[0.0; 3]; 3], [[[0.0; 3]; 3]; 3], [[[0.0; 3]; 3]; 3]);
    }
    let t1 = vscale(e1, 1.0 / l1);
    let t2 = vscale(e2, 1.0 / l2);
    let r = vsub(t2, t1);
    let energy = 0.5 * kb * vnorm2(r);

    let mut jm = [[0.0; 3]; 3];
    let mut jp = [[0.0; 3]; 3];
    let mut ji = [[0.0; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            let eye = if a == b { 1.0 } else { 0.0 };
            jm[a][b] = (eye - t1[a] * t1[b]) / l1;
            jp[a][b] = (eye - t2[a] * t2[b]) / l2;
            ji[a][b] = -(jm[a][b] + jp[a][b]);
        }
    }
    let js = [jm, ji, jp];
    let mut grad = [[0.0; 3]; 3];
    let mut h_gn = [[[0.0; 3]; 3]; 3];
    for k in 0..3 {
        grad[k] = vscale(m3_mv(js[k], r), kb);
        let jtj = m3_t_m(js[k]);
        for a in 0..3 {
            for b in 0..3 {
                h_gn[k][a][b] = kb * jtj[a][b];
            }
        }
    }
    (energy, grad, h_gn, js)
}

/// Evaluates signed distance `phi` [m] and outward unit normal `n` at world point `x` against `col`.
pub fn eval_collider_sdf(x: [f64; 3], col: &Collider) -> (f64, [f64; 3]) {
    let rel = vsub(x, col.pos);
    match col.kind {
        ColliderKind::Sphere => {
            let r_rad = col.dims[0].abs().max(1e-6);
            let dist = vnorm(rel);
            if dist < 1e-10 { (-r_rad, [0.0, 0.0, 1.0]) } else { (dist - r_rad, vscale(rel, 1.0 / dist)) }
        }
        ColliderKind::Box => {
            let xl = qrot_inv(col.quat, rel);
            let h = [
                0.5 * col.dims[0].abs().max(1e-6),
                0.5 * col.dims[1].abs().max(1e-6),
                0.5 * col.dims[2].abs().max(1e-6),
            ];
            let q = [xl[0].abs() - h[0], xl[1].abs() - h[1], xl[2].abs() - h[2]];
            let max_q = q[0].max(q[1]).max(q[2]);
            let (phi, n_loc) = if max_q > 0.0 {
                let qp = [q[0].max(0.0), q[1].max(0.0), q[2].max(0.0)];
                let d = vnorm(qp);
                if d > 1e-12 {
                    let nl = [xl[0].signum() * qp[0] / d, xl[1].signum() * qp[1] / d, xl[2].signum() * qp[2] / d];
                    (d, nl)
                } else {
                    let mut axis = 0;
                    if q[1] > q[axis] {
                        axis = 1;
                    }
                    if q[2] > q[axis] {
                        axis = 2;
                    }
                    let mut nl = [0.0; 3];
                    nl[axis] = if xl[axis] >= 0.0 { 1.0 } else { -1.0 };
                    (max_q, nl)
                }
            } else {
                let mut axis = 0;
                if q[1] > q[axis] {
                    axis = 1;
                }
                if q[2] > q[axis] {
                    axis = 2;
                }
                let mut nl = [0.0; 3];
                nl[axis] = if xl[axis] >= 0.0 { 1.0 } else { -1.0 };
                (max_q, nl)
            };
            (phi, qrot(col.quat, n_loc))
        }
        ColliderKind::Capsule => {
            let xl = qrot_inv(col.quat, rel);
            let r_rad = col.dims[0].abs().max(1e-6);
            let half_h = 0.5 * col.dims[1].abs();
            let ax = (col.dims[2].round() as usize).min(2);
            let mut c = [0.0; 3];
            c[ax] = xl[ax].clamp(-half_h, half_h);
            let dvec = vsub(xl, c);
            let dist = vnorm(dvec);
            let (phi, n_loc) = if dist < 1e-10 {
                let mut nl = [0.0; 3];
                nl[(ax + 1) % 3] = 1.0;
                (-r_rad, nl)
            } else {
                (dist - r_rad, vscale(dvec, 1.0 / dist))
            };
            (phi, qrot(col.quat, n_loc))
        }
        ColliderKind::Cylinder => {
            let xl = qrot_inv(col.quat, rel);
            let r_rad = col.dims[0].abs().max(1e-6);
            let half_h = 0.5 * col.dims[1].abs().max(1e-6);
            let ax = (col.dims[2].round() as usize).min(2);
            let a1 = (ax + 1) % 3;
            let a2 = (ax + 2) % 3;
            let r_perp = (xl[a1] * xl[a1] + xl[a2] * xl[a2]).sqrt();
            let dr = r_perp - r_rad;
            let dz = xl[ax].abs() - half_h;
            let mut n_loc = [0.0; 3];
            let phi = if dr > 0.0 && dz > 0.0 {
                let d = (dr * dr + dz * dz).sqrt();
                if r_perp > 1e-10 {
                    n_loc[a1] = (xl[a1] / r_perp) * (dr / d);
                    n_loc[a2] = (xl[a2] / r_perp) * (dr / d);
                }
                n_loc[ax] = xl[ax].signum() * (dz / d);
                d
            } else if dr > dz {
                if r_perp > 1e-10 {
                    n_loc[a1] = xl[a1] / r_perp;
                    n_loc[a2] = xl[a2] / r_perp;
                } else {
                    n_loc[a1] = 1.0;
                }
                dr
            } else {
                n_loc[ax] = if xl[ax] >= 0.0 { 1.0 } else { -1.0 };
                dz
            };
            (phi, qrot(col.quat, n_loc))
        }
    }
}

// ------------------------------------------------------------------ Self-collision spatial hash & narrowphase

/// Computes exact closest-point parameters `(s, t) in [0, 1]^2` between line segments
/// `P(s) = (1 - s) p1 + s q1` and `Q(t) = (1 - t) p2 + t q2` (Ericson §5.1.9 with
/// symmetric overlap-midpoint tie-breaking for parallel segments).
#[inline]
pub fn closest_seg_seg(p1: [f64; 3], q1: [f64; 3], p2: [f64; 3], q2: [f64; 3]) -> (f64, f64) {
    let d1 = vsub(q1, p1);
    let d2 = vsub(q2, p2);
    let r = vsub(p1, p2);
    let a = vnorm2(d1);
    let e = vnorm2(d2);
    let f = vdot(d2, r);
    let eps = 1.0e-12;

    if a <= eps && e <= eps {
        return (0.0, 0.0);
    }
    if a <= eps {
        return (0.0, (f / e).clamp(0.0, 1.0));
    }
    let c = vdot(d1, r);
    if e <= eps {
        return ((-c / a).clamp(0.0, 1.0), 0.0);
    }

    let b = vdot(d1, d2);
    let denom = a * e - b * b;
    let mut s = if denom > 1.0e-8 * a * e {
        ((b * f - c * e) / denom).clamp(0.0, 1.0)
    } else {
        // Nearly parallel segments: use midpoint of overlapping interval for zero torque bias.
        let s0 = (-c / a).clamp(0.0, 1.0);
        let s1 = ((b - c) / a).clamp(0.0, 1.0);
        0.5 * (s0 + s1)
    };

    let t_nom = b * s + f;
    let t = if t_nom < 0.0 {
        s = (-c / a).clamp(0.0, 1.0);
        0.0
    } else if t_nom > e {
        s = ((b - c) / a).clamp(0.0, 1.0);
        1.0
    } else {
        t_nom / e
    };

    (s, t)
}

/// Returns the Euclidean distance between segments `(p1, q1)` and `(p2, q2)`.
#[inline]
pub fn seg_seg_distance(p1: [f64; 3], q1: [f64; 3], p2: [f64; 3], q2: [f64; 3]) -> f64 {
    let (s, t) = closest_seg_seg(p1, q1, p2, q2);
    let p = vadd(vscale(p1, 1.0 - s), vscale(q1, s));
    let q = vadd(vscale(p2, 1.0 - t), vscale(q2, t));
    vnorm(vsub(p, q))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelfContactPair {
    /// Vertex-vertex contact `(a, b)` with same-color Jacobi majorizer multiplier (`1` or `2`).
    VertexVertex { a: u32, b: u32, sc_mult: u32 },
    /// Rod segment-to-segment contact `e1 = (v[0], v[1])`, `e2 = (v[2], v[3])` with 4-bit packed
    /// per-slot same-color Jacobi multiplicities `(m0 | (m1<<4) | (m2<<8) | (m3<<12))`.
    SegSeg { v: [u32; 4], sc_mult_packed: u32 },
}

/// Deterministic spatial-hash broadphase self-collision pair list with per-vertex CSR.
#[derive(Clone, Debug, Default)]
pub struct SelfContactList {
    pub pairs: Vec<SelfContactPair>,
    /// Per-vertex CSR offsets into `v_list` (`len == nv + 1`).
    pub v_off: Vec<u32>,
    /// Per-vertex packed entries `(pair_id << 3) | (kind_bit << 2) | slot`.
    /// `kind_bit == 0`: vertex-vertex (`slot in 0..=1`);
    /// `kind_bit == 1`: segment-segment (`slot in 0..=3`).
    pub v_list: Vec<u32>,
}

impl SelfContactList {
    pub fn empty(nv: usize) -> Self {
        Self { pairs: Vec::new(), v_off: vec![0; nv + 1], v_list: Vec::new() }
    }

    /// Packs `v_off`, `v_list`, and pair descriptors `[v0, v1, v2, v3, sc_mult]` into a single
    /// contiguous `u32` buffer for GPU kernels, returning `(buf, off_sc_list, off_sc_pairs)`.
    pub fn pack_gpu_u32(&self) -> (Vec<u32>, u32, u32) {
        let mut out = Vec::new();
        let (off_sc_list, off_sc_pairs) = self.pack_gpu_u32_into(&mut out);
        (out, off_sc_list, off_sc_pairs)
    }

    /// Packs `v_off`, `v_list`, and pair descriptors into a reusable `u32` buffer `out`.
    pub fn pack_gpu_u32_into(&self, out: &mut Vec<u32>) -> (u32, u32) {
        out.clear();
        let need = self.v_off.len() + self.v_list.len().max(1) + self.pairs.len().max(1) * 5;
        if out.capacity() < need {
            out.reserve(need - out.capacity());
        }
        out.extend_from_slice(&self.v_off);
        let off_sc_list = out.len() as u32;
        if self.v_list.is_empty() {
            out.push(0);
        } else {
            out.extend_from_slice(&self.v_list);
        }
        let off_sc_pairs = out.len() as u32;
        if self.pairs.is_empty() {
            out.extend_from_slice(&[0; 5]);
        } else {
            for p in &self.pairs {
                match *p {
                    SelfContactPair::VertexVertex { a, b, sc_mult } => {
                        out.extend_from_slice(&[a, b, 0, 0, sc_mult]);
                    }
                    SelfContactPair::SegSeg { v, sc_mult_packed } => {
                        out.extend_from_slice(&[v[0], v[1], v[2], v[3], sc_mult_packed]);
                    }
                }
            }
        }
        (off_sc_list, off_sc_pairs)
    }
}

/// Persistent reusable scratch buffers for zero-allocation spatial-hash self-collision broadphase.
#[derive(Clone, Debug, Default)]
pub struct SelfContactScratch {
    cell_entries: Vec<(u32, u32)>,
    seg_bounds: Vec<([i32; 3], [i32; 3])>,
    v_cells: Vec<[i32; 3]>,
    v_buckets: Vec<u32>,
    counts: Vec<u32>,
    off: Vec<u32>,
    cursor: Vec<u32>,
    bucket_items: Vec<u32>,
    cand: Vec<(u32, u32)>,
    v_counts: Vec<u32>,
    v_cursor: Vec<u32>,
}

/// Minimum element count (vertices or rod segments) before dispatching Rayon parallelism in
/// [`build_self_contacts_into`]. Keeps tiny meshes overhead-free while parallelizing real scenes.
const SELF_CONTACT_PAR_MIN: usize = 512;
const SELF_CONTACT_CHUNK: usize = 256;

#[inline]
fn emit_rod_segment_cells(
    eid: u32,
    xa: [f64; 3],
    xb: [f64; 3],
    pad: f64,
    inv_cell: f64,
    cell_size: f64,
    mask: u32,
    out_entries: &mut Vec<(u32, u32)>,
) -> ([i32; 3], [i32; 3]) {
    if !xa.iter().chain(xb.iter()).all(|v| v.is_finite()) {
        return ([0; 3], [-1; 3]);
    }
    let lo = [
        ((xa[0].min(xb[0]) - pad) * inv_cell).floor() as i32,
        ((xa[1].min(xb[1]) - pad) * inv_cell).floor() as i32,
        ((xa[2].min(xb[2]) - pad) * inv_cell).floor() as i32,
    ];
    let hi = [
        ((xa[0].max(xb[0]) + pad) * inv_cell).floor() as i32,
        ((xa[1].max(xb[1]) + pad) * inv_cell).floor() as i32,
        ((xa[2].max(xb[2]) + pad) * inv_cell).floor() as i32,
    ];

    let span_x = (hi[0] as i64 - lo[0] as i64 + 1).max(1);
    let span_y = (hi[1] as i64 - lo[1] as i64 + 1).max(1);
    let span_z = (hi[2] as i64 - lo[2] as i64 + 1).max(1);
    let aabb_cells = span_x.saturating_mul(span_y).saturating_mul(span_z);
    if aabb_cells <= 64 {
        for iz in lo[2]..=hi[2] {
            for iy in lo[1]..=hi[1] {
                for ix in lo[0]..=hi[0] {
                    let b = spatial_hash_cell(ix, iy, iz, mask) as u32;
                    out_entries.push((b, eid));
                }
            }
        }
    } else {
        // For long segments, march along the segment at <= 0.5*cell_size spacing instead
        // of rasterizing the full 3D AABB volume or truncating at 16 cells.
        let seg_d = vsub(xb, xa);
        let seg_len = vnorm(seg_d);
        let n_steps = ((seg_len * 2.0 * inv_cell).ceil() as usize).clamp(1, 2048);
        let pad_step = (pad + 0.5 * (seg_len / (n_steps as f64))).min(4.0 * cell_size);
        let mut has_prev = false;
        let mut p_lo = [0i32; 3];
        let mut p_hi = [-1i32; 3];
        for k in 0..=n_steps {
            let t = (k as f64) / (n_steps as f64);
            let p = vadd(xa, vscale(seg_d, t));
            let slo = [
                ((p[0] - pad_step) * inv_cell).floor() as i32,
                ((p[1] - pad_step) * inv_cell).floor() as i32,
                ((p[2] - pad_step) * inv_cell).floor() as i32,
            ];
            let shi = [
                ((p[0] + pad_step) * inv_cell).floor() as i32,
                ((p[1] + pad_step) * inv_cell).floor() as i32,
                ((p[2] + pad_step) * inv_cell).floor() as i32,
            ];
            for iz in slo[2]..=shi[2] {
                for iy in slo[1]..=shi[1] {
                    for ix in slo[0]..=shi[0] {
                        if has_prev
                            && ix >= p_lo[0]
                            && ix <= p_hi[0]
                            && iy >= p_lo[1]
                            && iy <= p_hi[1]
                            && iz >= p_lo[2]
                            && iz <= p_hi[2]
                        {
                            continue;
                        }
                        let b = spatial_hash_cell(ix, iy, iz, mask) as u32;
                        out_entries.push((b, eid));
                    }
                }
            }
            p_lo = slo;
            p_hi = shi;
            has_prev = true;
        }
    }
    (lo, hi)
}

#[inline]
fn eval_rod_narrowphase_pair(
    problem: &VbdProblem,
    pos: &[[f64; 3]],
    e1: u32,
    e2: u32,
    d_detect: f64,
    rest_clear: f64,
) -> Option<SelfContactPair> {
    let s1 = &problem.edges[e1 as usize];
    let s2 = &problem.edges[e2 as usize];
    // Exclude only directly adjacent segments sharing an endpoint vertex.
    if s1.a == s2.a || s1.a == s2.b || s1.b == s2.a || s1.b == s2.b {
        return None;
    }
    let dist = seg_seg_distance(pos[s1.a as usize], pos[s1.b as usize], pos[s2.a as usize], pos[s2.b as usize]);
    if dist >= d_detect {
        return None;
    }
    // Guarantee rest geometry never self-collides even for very fine discretizations.
    let endpoints_2hop = problem.within_2hop(s1.a, s2.a)
        || problem.within_2hop(s1.a, s2.b)
        || problem.within_2hop(s1.b, s2.a)
        || problem.within_2hop(s1.b, s2.b);
    if endpoints_2hop {
        let d_rest = seg_seg_distance(
            problem.rest_pos[s1.a as usize],
            problem.rest_pos[s1.b as usize],
            problem.rest_pos[s2.a as usize],
            problem.rest_pos[s2.b as usize],
        );
        if d_rest < rest_clear {
            return None;
        }
    }
    let vs = [s1.a, s1.b, s2.a, s2.b];
    let cols = [
        problem.coloring.colors[vs[0] as usize],
        problem.coloring.colors[vs[1] as usize],
        problem.coloring.colors[vs[2] as usize],
        problem.coloring.colors[vs[3] as usize],
    ];
    let mut sc_mult_packed = 0u32;
    for slot in 0..4 {
        let mut cnt = 0u32;
        for &c in &cols {
            if c == cols[slot] {
                cnt += 1;
            }
        }
        sc_mult_packed |= (cnt.clamp(1, 4)) << (slot * 4);
    }
    Some(SelfContactPair::SegSeg { v: vs, sc_mult_packed })
}

/// Deterministic 3D spatial hash cell key (Teschner et al. 2003 prime XOR hash).
#[inline]
pub fn spatial_hash_cell(ix: i32, iy: i32, iz: i32, mask: u32) -> usize {
    let h = (ix as u32).wrapping_mul(73_856_093)
        ^ (iy as u32).wrapping_mul(19_349_663)
        ^ (iz as u32).wrapping_mul(83_492_791);
    (h & mask) as usize
}

/// Runs deterministic 3D spatial-hash grid broadphase (`cell_size = 2 * contact_thickness`)
/// and topological exclusion, collecting all candidate self-collision pairs within
/// `d_detect = 2.0 * contact_thickness`.
pub fn build_self_contacts(problem: &VbdProblem, pos: &[[f64; 3]]) -> SelfContactList {
    let mut scratch = SelfContactScratch::default();
    let mut out = SelfContactList::default();
    let d_hat = problem.config.contact_thickness.max(1e-4);
    build_self_contacts_into(problem, pos, 2.0 * d_hat, &mut scratch, &mut out);
    out
}

/// Zero-allocation spatial-hash self-collision broadphase with configurable detection radius
/// `d_detect_min` (clamped at least `2 * contact_thickness`, with `cell_size = d_detect`).
pub fn build_self_contacts_into(
    problem: &VbdProblem,
    pos: &[[f64; 3]],
    d_detect_min: f64,
    scratch: &mut SelfContactScratch,
    out: &mut SelfContactList,
) {
    let nv = problem.num_verts();
    out.pairs.clear();
    out.v_list.clear();
    if !problem.config.self_collision || nv < 2 {
        out.v_off.resize(nv + 1, 0);
        out.v_off.fill(0);
        return;
    }

    let d_hat = problem.config.contact_thickness.max(1e-4);
    let d_detect = d_detect_min.max(2.0 * d_hat);
    let cell_size = d_detect;
    let inv_cell = 1.0 / cell_size;
    let d_detect2 = d_detect * d_detect;
    let rest_clear = 1.05 * d_hat;

    if problem.config.kind == BodyKind::CableRod && !problem.edges.is_empty() {
        // Rod segment-to-segment broadphase via deterministic 3D spatial hash.
        let ne = problem.edges.len();
        let table_size = (4 * ne).next_power_of_two().max(256);
        let mask = (table_size - 1) as u32;

        // Collect (bucket, seg_id) entries for every cell overlapped by each segment
        // inflated by 0.5 * d_detect (so any two segments within d_detect share >= 1 cell).
        let pad = 0.5 * d_detect;
        scratch.cell_entries.clear();
        scratch.seg_bounds.clear();
        if scratch.seg_bounds.capacity() < ne {
            scratch.seg_bounds.reserve(ne - scratch.seg_bounds.capacity());
        }

        for (eid, e) in problem.edges.iter().enumerate() {
            if ne >= SELF_CONTACT_PAR_MIN {
                break;
            }
            let xa = pos[e.a as usize];
            let xb = pos[e.b as usize];
            let bounds =
                emit_rod_segment_cells(eid as u32, xa, xb, pad, inv_cell, cell_size, mask, &mut scratch.cell_entries);
            scratch.seg_bounds.push(bounds);
        }
        if ne >= SELF_CONTACT_PAR_MIN {
            let n_chunks = ne.div_ceil(SELF_CONTACT_CHUNK);
            let chunks: Vec<(Vec<([i32; 3], [i32; 3])>, Vec<(u32, u32)>)> = (0..n_chunks)
                .into_par_iter()
                .map(|c| {
                    let s0 = c * SELF_CONTACT_CHUNK;
                    let s1 = (s0 + SELF_CONTACT_CHUNK).min(ne);
                    let mut local_bounds = Vec::with_capacity(s1 - s0);
                    let mut local_entries = Vec::with_capacity((s1 - s0) * 4);
                    for eid in s0..s1 {
                        let e = &problem.edges[eid];
                        let xa = pos[e.a as usize];
                        let xb = pos[e.b as usize];
                        let bnd = emit_rod_segment_cells(
                            eid as u32,
                            xa,
                            xb,
                            pad,
                            inv_cell,
                            cell_size,
                            mask,
                            &mut local_entries,
                        );
                        local_bounds.push(bnd);
                    }
                    (local_bounds, local_entries)
                })
                .collect();
            for (bnds, ents) in chunks {
                scratch.seg_bounds.extend_from_slice(&bnds);
                scratch.cell_entries.extend_from_slice(&ents);
            }
        }

        // Deterministic CSR bucket table via counting sort.
        scratch.counts.clear();
        scratch.counts.resize(table_size, 0);
        for &(b, _) in &scratch.cell_entries {
            scratch.counts[b as usize] += 1;
        }
        scratch.off.clear();
        scratch.off.resize(table_size + 1, 0);
        for i in 0..table_size {
            scratch.off[i + 1] = scratch.off[i] + scratch.counts[i];
        }
        scratch.cursor.clear();
        scratch.cursor.extend_from_slice(&scratch.off[..table_size]);
        scratch.bucket_items.resize(scratch.cell_entries.len(), 0);
        for &(b, eid) in &scratch.cell_entries {
            let p = scratch.cursor[b as usize] as usize;
            scratch.bucket_items[p] = eid;
            scratch.cursor[b as usize] += 1;
        }

        scratch.cand.clear();
        if ne >= SELF_CONTACT_PAR_MIN {
            let off = &scratch.off;
            let bucket_items = &scratch.bucket_items;
            let seg_bounds = &scratch.seg_bounds;
            let n_bchunks = table_size.div_ceil(SELF_CONTACT_CHUNK);
            let cand_chunks: Vec<Vec<(u32, u32)>> = (0..n_bchunks)
                .into_par_iter()
                .map(|c| {
                    let b0 = c * SELF_CONTACT_CHUNK;
                    let b1 = (b0 + SELF_CONTACT_CHUNK).min(table_size);
                    let mut local = Vec::new();
                    for b in b0..b1 {
                        let s0 = off[b] as usize;
                        let s1 = off[b + 1] as usize;
                        if s1 - s0 < 2 {
                            continue;
                        }
                        for idx1 in s0..s1 {
                            let e1 = bucket_items[idx1];
                            for idx2 in (idx1 + 1)..s1 {
                                let e2 = bucket_items[idx2];
                                if e1 == e2 {
                                    continue;
                                }
                                let (lo_e, hi_e) = if e1 < e2 { (e1, e2) } else { (e2, e1) };
                                let (a_lo, a_hi) = seg_bounds[lo_e as usize];
                                let (b_lo, b_hi) = seg_bounds[hi_e as usize];
                                if a_hi[0] < b_lo[0]
                                    || b_hi[0] < a_lo[0]
                                    || a_hi[1] < b_lo[1]
                                    || b_hi[1] < a_lo[1]
                                    || a_hi[2] < b_lo[2]
                                    || b_hi[2] < a_lo[2]
                                {
                                    continue;
                                }
                                local.push((lo_e, hi_e));
                            }
                        }
                    }
                    local
                })
                .collect();
            for chunk in cand_chunks {
                scratch.cand.extend_from_slice(&chunk);
            }
            scratch.cand.par_sort_unstable();
            scratch.cand.dedup();
            // Rayon `collect` preserves exact input order of sorted `scratch.cand`.
            let pairs: Vec<SelfContactPair> = scratch
                .cand
                .par_iter()
                .filter_map(|&(e1, e2)| eval_rod_narrowphase_pair(problem, pos, e1, e2, d_detect, rest_clear))
                .collect();
            out.pairs.extend_from_slice(&pairs);
        } else {
            for b in 0..table_size {
                let s0 = scratch.off[b] as usize;
                let s1 = scratch.off[b + 1] as usize;
                if s1 - s0 < 2 {
                    continue;
                }
                for idx1 in s0..s1 {
                    let e1 = scratch.bucket_items[idx1];
                    for idx2 in (idx1 + 1)..s1 {
                        let e2 = scratch.bucket_items[idx2];
                        if e1 == e2 {
                            continue;
                        }
                        let (lo_e, hi_e) = if e1 < e2 { (e1, e2) } else { (e2, e1) };
                        // Quick cell-AABB overlap test before narrowphase (filters hash collisions).
                        let (a_lo, a_hi) = scratch.seg_bounds[lo_e as usize];
                        let (b_lo, b_hi) = scratch.seg_bounds[hi_e as usize];
                        if a_hi[0] < b_lo[0]
                            || b_hi[0] < a_lo[0]
                            || a_hi[1] < b_lo[1]
                            || b_hi[1] < a_lo[1]
                            || a_hi[2] < b_lo[2]
                            || b_hi[2] < a_lo[2]
                        {
                            continue;
                        }
                        scratch.cand.push((lo_e, hi_e));
                    }
                }
            }
            scratch.cand.sort_unstable();
            scratch.cand.dedup();

            for &(e1, e2) in &scratch.cand {
                if let Some(pair) = eval_rod_narrowphase_pair(problem, pos, e1, e2, d_detect, rest_clear) {
                    out.pairs.push(pair);
                }
            }
        }
    } else {
        // Vertex-vertex broadphase via deterministic 3D spatial hash (`cell_size = d_detect`).
        let table_size = (4 * nv).next_power_of_two().max(64);
        let mask = (table_size - 1) as u32;

        scratch.v_cells.resize(nv, [0; 3]);
        scratch.v_buckets.resize(nv, 0);
        if nv >= SELF_CONTACT_PAR_MIN {
            scratch
                .v_cells
                .par_iter_mut()
                .zip(scratch.v_buckets.par_iter_mut())
                .zip(pos.par_iter())
                .for_each(|((cell, bucket), p)| {
                    let c = [
                        (p[0] * inv_cell).floor() as i32,
                        (p[1] * inv_cell).floor() as i32,
                        (p[2] * inv_cell).floor() as i32,
                    ];
                    *cell = c;
                    *bucket = spatial_hash_cell(c[0], c[1], c[2], mask) as u32;
                });
        } else {
            for (vi, p) in pos.iter().enumerate() {
                let c = [
                    (p[0] * inv_cell).floor() as i32,
                    (p[1] * inv_cell).floor() as i32,
                    (p[2] * inv_cell).floor() as i32,
                ];
                scratch.v_cells[vi] = c;
                scratch.v_buckets[vi] = spatial_hash_cell(c[0], c[1], c[2], mask) as u32;
            }
        }
        scratch.counts.clear();
        scratch.counts.resize(table_size, 0);
        for &b in &scratch.v_buckets {
            scratch.counts[b as usize] += 1;
        }
        scratch.off.clear();
        scratch.off.resize(table_size + 1, 0);
        for i in 0..table_size {
            scratch.off[i + 1] = scratch.off[i] + scratch.counts[i];
        }
        scratch.cursor.clear();
        scratch.cursor.extend_from_slice(&scratch.off[..table_size]);
        scratch.bucket_items.resize(nv, 0);
        for (vi, &b) in scratch.v_buckets.iter().enumerate() {
            let bu = b as usize;
            let p = scratch.cursor[bu] as usize;
            scratch.bucket_items[p] = vi as u32;
            scratch.cursor[bu] += 1;
        }

        scratch.cand.clear();
        if nv >= SELF_CONTACT_PAR_MIN {
            // Partition vertices into contiguous chunks `[i0, i1)`. Because every emitted pair
            // `(i, j)` satisfies `i in [i0, i1)` and `j > i`, sorting and deduplicating inside
            // each chunk and concatenating in ascending chunk order produces the exact globally
            // sorted, deduplicated pair list regardless of Rayon thread count.
            let v_cells = &scratch.v_cells;
            let off = &scratch.off;
            let bucket_items = &scratch.bucket_items;
            let n_chunks = nv.div_ceil(SELF_CONTACT_CHUNK);
            let cand_chunks: Vec<Vec<(u32, u32)>> = (0..n_chunks)
                .into_par_iter()
                .map(|c| {
                    let i0 = c * SELF_CONTACT_CHUNK;
                    let i1 = (i0 + SELF_CONTACT_CHUNK).min(nv);
                    let mut local = Vec::new();
                    for i in i0..i1 {
                        let ci = v_cells[i];
                        let xi = pos[i];
                        for dz in -1..=1 {
                            for dy in -1..=1 {
                                for dx in -1..=1 {
                                    let b = spatial_hash_cell(ci[0] + dx, ci[1] + dy, ci[2] + dz, mask);
                                    let s0 = off[b] as usize;
                                    let s1 = off[b + 1] as usize;
                                    for &j_u32 in &bucket_items[s0..s1] {
                                        let j = j_u32 as usize;
                                        if j <= i {
                                            continue;
                                        }
                                        let cj = v_cells[j];
                                        if (cj[0] - ci[0]).abs() > 1
                                            || (cj[1] - ci[1]).abs() > 1
                                            || (cj[2] - ci[2]).abs() > 1
                                        {
                                            continue;
                                        }
                                        if vnorm2(vsub(xi, pos[j])) < d_detect2 && !problem.within_2hop(i as u32, j_u32)
                                        {
                                            local.push((i as u32, j_u32));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    local.sort_unstable();
                    local.dedup();
                    local
                })
                .collect();
            let total: usize = cand_chunks.iter().map(Vec::len).sum();
            scratch.cand.reserve(total);
            for chunk in cand_chunks {
                scratch.cand.extend_from_slice(&chunk);
            }
        } else {
            for i in 0..nv {
                let ci = scratch.v_cells[i];
                let xi = pos[i];
                for dz in -1..=1 {
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            let b = spatial_hash_cell(ci[0] + dx, ci[1] + dy, ci[2] + dz, mask);
                            let s0 = scratch.off[b] as usize;
                            let s1 = scratch.off[b + 1] as usize;
                            for &j_u32 in &scratch.bucket_items[s0..s1] {
                                let j = j_u32 as usize;
                                if j <= i {
                                    continue;
                                }
                                // Filter hash collisions using exact integer cell difference.
                                let cj = scratch.v_cells[j];
                                if (cj[0] - ci[0]).abs() > 1 || (cj[1] - ci[1]).abs() > 1 || (cj[2] - ci[2]).abs() > 1 {
                                    continue;
                                }
                                if vnorm2(vsub(xi, pos[j])) < d_detect2 && !problem.within_2hop(i as u32, j_u32) {
                                    scratch.cand.push((i as u32, j_u32));
                                }
                            }
                        }
                    }
                }
            }
            scratch.cand.sort_unstable();
            scratch.cand.dedup();
        }

        for &(a, b) in &scratch.cand {
            let sc_mult =
                if problem.coloring.colors[a as usize] == problem.coloring.colors[b as usize] { 2u32 } else { 1u32 };
            out.pairs.push(SelfContactPair::VertexVertex { a, b, sc_mult });
        }
    }

    // Build per-vertex CSR referencing `out.pairs`.
    scratch.v_counts.clear();
    scratch.v_counts.resize(nv, 0);
    let mut total_entries = 0usize;
    for p in &out.pairs {
        match *p {
            SelfContactPair::VertexVertex { a, b, .. } => {
                scratch.v_counts[a as usize] += 1;
                scratch.v_counts[b as usize] += 1;
                total_entries += 2;
            }
            SelfContactPair::SegSeg { v, .. } => {
                for &vi in &v {
                    scratch.v_counts[vi as usize] += 1;
                }
                total_entries += 4;
            }
        }
    }
    out.v_off.resize(nv + 1, 0);
    out.v_off[0] = 0;
    for i in 0..nv {
        out.v_off[i + 1] = out.v_off[i] + scratch.v_counts[i];
    }
    scratch.v_cursor.clear();
    scratch.v_cursor.extend_from_slice(&out.v_off[..nv]);
    out.v_list.resize(total_entries, 0);
    for (pid, p) in out.pairs.iter().enumerate() {
        let pid_u = pid as u32;
        match *p {
            SelfContactPair::VertexVertex { a, b, .. } => {
                let pa = scratch.v_cursor[a as usize] as usize;
                out.v_list[pa] = (pid_u << 3) | 0;
                scratch.v_cursor[a as usize] += 1;
                let pb = scratch.v_cursor[b as usize] as usize;
                out.v_list[pb] = (pid_u << 3) | 1;
                scratch.v_cursor[b as usize] += 1;
            }
            SelfContactPair::SegSeg { v, .. } => {
                for (slot, &vi) in v.iter().enumerate() {
                    let pos_idx = scratch.v_cursor[vi as usize] as usize;
                    out.v_list[pos_idx] = (pid_u << 3) | (1 << 2) | (slot as u32);
                    scratch.v_cursor[vi as usize] += 1;
                }
            }
        }
    }
}

/// Evaluates vertex-vertex self-collision normal repulsion + convex IRLS sliding friction
/// contribution on vertex `x_i` against `x_j` (Chen et al. 2024 VBD formulation, strictly SPD
/// 3x3 Hessian with same-color Jacobi majorizer `h_scale`). Returns penetration depth `d_pen > 0`.
#[inline]
pub fn eval_self_contact_vv(
    x_i: [f64; 3],
    x_j: [f64; 3],
    x_prev_i: [f64; 3],
    x_prev_j: [f64; 3],
    d_hat: f64,
    k_s: f64,
    mu_f: f64,
    h: f64,
    h_scale: f64,
    f_acc: &mut [f64; 3],
    h_acc: &mut [[f64; 3]; 3],
) -> f64 {
    let r = vsub(x_i, x_j);
    let dist = vnorm(r);
    let d_pen = d_hat - dist;
    if d_pen <= 0.0 {
        return 0.0;
    }
    let n = if dist > 1.0e-10 { vscale(r, 1.0 / dist) } else { [0.0, 0.0, 1.0] };

    let fn_mag = k_s * d_pen;
    for a in 0..3 {
        f_acc[a] += fn_mag * n[a];
        for b in 0..3 {
            h_acc[a][b] += h_scale * k_s * n[a] * n[b];
        }
    }

    if mu_f > 0.0 {
        let du = vsub(vsub(x_i, x_prev_i), vsub(x_j, x_prev_j));
        let du_n = vdot(du, n);
        let u_t = vsub(du, vscale(n, du_n));
        let ut_norm = vnorm(u_t);
        let eps_u = (1.0e-3 * h).max(1.0e-9);
        let f1_eff = if ut_norm < eps_u { 2.0 / eps_u - ut_norm / (eps_u * eps_u) } else { 1.0 / ut_norm };
        let w_f = mu_f * fn_mag * f1_eff;
        for a in 0..3 {
            f_acc[a] -= w_f * u_t[a];
            for b in 0..3 {
                let t_ab = (if a == b { 1.0 } else { 0.0 }) - n[a] * n[b];
                h_acc[a][b] += h_scale * w_f * t_ab;
            }
        }
    }
    d_pen
}

/// Evaluates rod segment-to-segment self-collision normal repulsion + convex IRLS sliding friction
/// contribution on vertex `slot` (`0..=3`) of stencil `[a, b, c, d]` (`e1 = (a,b)`, `e2 = (c,d)`),
/// yielding strictly SPD 3x3 diagonal Hessian `h_scale * alpha^2 * (k_s n n^T + w_f (I - n n^T))`.
/// Returns penetration depth `d_pen > 0`.
#[inline]
pub fn eval_self_contact_ss(
    x: [[f64; 3]; 4],
    x_prev: [[f64; 3]; 4],
    slot: usize,
    d_hat: f64,
    k_s: f64,
    mu_f: f64,
    h: f64,
    h_scale: f64,
    f_acc: &mut [f64; 3],
    h_acc: &mut [[f64; 3]; 3],
) -> f64 {
    let (s, t) = closest_seg_seg(x[0], x[1], x[2], x[3]);
    let p = vadd(vscale(x[0], 1.0 - s), vscale(x[1], s));
    let q = vadd(vscale(x[2], 1.0 - t), vscale(x[3], t));
    let r = vsub(p, q);
    let dist = vnorm(r);
    let d_pen = d_hat - dist;
    if d_pen <= 0.0 {
        return 0.0;
    }
    let n = if dist > 1.0e-10 {
        vscale(r, 1.0 / dist)
    } else {
        let cr = vcross(vsub(x[1], x[0]), vsub(x[3], x[2]));
        let cn = vnorm(cr);
        if cn > 1.0e-10 { vscale(cr, 1.0 / cn) } else { [0.0, 0.0, 1.0] }
    };

    let alphas = [1.0 - s, s, -(1.0 - t), -t];
    let alpha = alphas[slot];
    if alpha.abs() < 1.0e-12 {
        return d_pen;
    }
    let a2 = alpha * alpha;
    let fn_mag = k_s * d_pen;
    for a in 0..3 {
        f_acc[a] += fn_mag * alpha * n[a];
        for b in 0..3 {
            h_acc[a][b] += h_scale * k_s * a2 * n[a] * n[b];
        }
    }

    if mu_f > 0.0 {
        let mut du = [0.0; 3];
        for k in 0..4 {
            let dxk = vsub(x[k], x_prev[k]);
            du = vadd(du, vscale(dxk, alphas[k]));
        }
        let du_n = vdot(du, n);
        let u_t = vsub(du, vscale(n, du_n));
        let ut_norm = vnorm(u_t);
        let eps_u = (1.0e-3 * h).max(1.0e-9);
        let f1_eff = if ut_norm < eps_u { 2.0 / eps_u - ut_norm / (eps_u * eps_u) } else { 1.0 / ut_norm };
        let w_f = mu_f * fn_mag * f1_eff;
        for a in 0..3 {
            f_acc[a] -= w_f * alpha * u_t[a];
            for b in 0..3 {
                let t_ab = (if a == b { 1.0 } else { 0.0 }) - n[a] * n[b];
                h_acc[a][b] += h_scale * w_f * a2 * t_ab;
            }
        }
    }
    d_pen
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seg_seg_self_contact_force_matches_fd_and_hessian_is_spd() {
        let x = [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.05, -0.05, 0.005], [0.05, 0.05, 0.005]];
        let d_hat = 0.012;
        let k_s = 1000.0;
        let eps = 1e-6;

        let energy = |pts: [[f64; 3]; 4]| -> f64 {
            let d = seg_seg_distance(pts[0], pts[1], pts[2], pts[3]);
            let g = (d_hat - d).max(0.0);
            0.5 * k_s * g * g
        };

        let mut f_sum = [0.0; 3];
        for slot in 0..4 {
            let mut f = [0.0; 3];
            let mut h_mat = [[0.0; 3]; 3];
            let d_pen = eval_self_contact_ss(x, x, slot, d_hat, k_s, 0.0, 1e-3, 1.0, &mut f, &mut h_mat);
            assert!((d_pen - 0.007).abs() < 1e-12);
            f_sum = vadd(f_sum, f);

            // Check force = -grad E via central finite differences
            for a in 0..3 {
                let mut xp = x;
                let mut xm = x;
                xp[slot][a] += eps;
                xm[slot][a] -= eps;
                let f_fd = -(energy(xp) - energy(xm)) / (2.0 * eps);
                assert!((f[a] - f_fd).abs() < 1e-5, "slot {slot} axis {a}: an={} fd={f_fd}", f[a]);
            }
            // Check 3x3 Hessian is symmetric positive semi-definite
            for r in 0..3 {
                for c in 0..3 {
                    assert!((h_mat[r][c] - h_mat[c][r]).abs() < 1e-12);
                }
            }
            let v_test = [0.3, -0.7, 0.5];
            assert!(vdot(v_test, m3_mv(h_mat, v_test)) >= -1e-12);
        }
        // Linear momentum conservation across 4-vertex stencil
        assert!(vnorm(f_sum) < 1e-10, "net force must vanish: {f_sum:?}");
    }

    #[test]
    fn analytical_neohookean_grad_and_3x3_hessian_match_finite_differences() {
        let x_rest = [[0.0, 0.0, 0.0], [0.2, 0.01, -0.02], [0.02, 0.25, 0.01], [0.01, 0.02, 0.3]];
        let (v0, g) = tet_rest_data(x_rest).unwrap();
        let mu = 4.0e4;
        let lam_lame = 6.0e4;
        let lam_nh = lam_lame + mu;
        let x_def = [[0.01, -0.02, 0.015], [0.23, 0.03, -0.01], [-0.01, 0.28, 0.04], [0.02, -0.01, 0.26]];
        let (_, grad, h_diag, j, _, _) = eval_tet_neohookean(x_def, v0, g, mu, lam_nh);
        assert!(j > 0.0);

        let eps = 1e-6;
        for k in 0..4 {
            for a in 0..3 {
                let mut xp = x_def;
                let mut xm = x_def;
                xp[k][a] += eps;
                xm[k][a] -= eps;
                let (ep, gp, _, _, _, _) = eval_tet_neohookean(xp, v0, g, mu, lam_nh);
                let (em, gm, _, _, _, _) = eval_tet_neohookean(xm, v0, g, mu, lam_nh);
                let g_fd = (ep - em) / (2.0 * eps);
                let g_err = (grad[k][a] - g_fd).abs() / g_fd.abs().max(1.0);
                assert!(g_err < 1e-6, "grad rel err={g_err}");

                let h_fd = vscale(vsub(gp[k], gm[k]), 1.0 / (2.0 * eps));
                let h_an = [h_diag[k][0][a], h_diag[k][1][a], h_diag[k][2][a]];
                let h_err = vnorm(vsub(h_an, h_fd)) / vnorm(h_fd).max(1.0);
                assert!(h_err < 1e-6, "hessian rel err={h_err}");
            }
        }
    }

    #[test]
    fn analytical_stretch_dihedral_and_rod_gradients_match_fd() {
        let eps = 1e-6;
        let xa = [0.1, 0.2, 0.3];
        let xb = [0.5, -0.1, 0.2];
        let (_, ga, ha) = eval_stretch_spring(xa, xb, 0.35, 1200.0);
        for a in 0..3 {
            let mut xap = xa;
            let mut xam = xa;
            xap[a] += eps;
            xam[a] -= eps;
            let (ep, gp, _) = eval_stretch_spring(xap, xb, 0.35, 1200.0);
            let (em, gm, _) = eval_stretch_spring(xam, xb, 0.35, 1200.0);
            assert!(((ga[a] - (ep - em) / (2.0 * eps)).abs()) < 1e-6);
            let h_fd = vscale(vsub(gp, gm), 1.0 / (2.0 * eps));
            assert!(vnorm(vsub([ha[0][a], ha[1][a], ha[2][a]], h_fd)) < 1e-5);
        }

        let pts = [[0.0, 0.0, 0.0], [0.3, 0.02, -0.01], [0.1, 0.25, 0.08], [0.15, -0.28, 0.06]];
        let (_, gb, _, _, _) = eval_dihedral_bend(pts[0], pts[1], pts[2], pts[3], 0.0, 0.05);
        for k in 0..4 {
            for a in 0..3 {
                let mut pp = pts;
                let mut pm = pts;
                pp[k][a] += eps;
                pm[k][a] -= eps;
                let (ep, _, _, _, _) = eval_dihedral_bend(pp[0], pp[1], pp[2], pp[3], 0.0, 0.05);
                let (em, _, _, _, _) = eval_dihedral_bend(pm[0], pm[1], pm[2], pm[3], 0.0, 0.05);
                assert!((gb[k][a] - (ep - em) / (2.0 * eps)).abs() < 1e-6);
            }
        }

        let rpts = [[0.0, 0.0, 0.0], [0.2, 0.05, 0.01], [0.42, -0.02, 0.03]];
        let (_, gr, _, _) = eval_rod_bend(rpts[0], rpts[1], rpts[2], 0.08);
        for k in 0..3 {
            for a in 0..3 {
                let mut pp = rpts;
                let mut pm = rpts;
                pp[k][a] += eps;
                pm[k][a] -= eps;
                let (ep, _, _, _) = eval_rod_bend(pp[0], pp[1], pp[2], 0.08);
                let (em, _, _, _) = eval_rod_bend(pm[0], pm[1], pm[2], 0.08);
                assert!((gr[k][a] - (ep - em) / (2.0 * eps)).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn box_sdf_subnormal_and_ldlt_tiny_stiffness_are_well_conditioned() {
        let box_col = Collider {
            id: 1,
            kind: ColliderKind::Box,
            pos: [0.0, 0.0, 0.0],
            quat: [1.0, 0.0, 0.0, 0.0],
            vel: [0.0; 3],
            angvel: [0.0; 3],
            dims: [0.2, 0.2, 0.2],
            friction: 0.3,
        };
        let (phi, n) = eval_collider_sdf([0.1 + 1.0e-320, 0.0, 0.0], &box_col);
        assert!(phi.is_finite());
        assert!((vnorm(n) - 1.0).abs() < 1e-12, "normal not unit: {n:?}");

        let h_tiny = [[1.0e-13, 0.0, 0.0], [0.0, 1.0e-13, 0.0], [0.0, 0.0, 1.0e-13]];
        let dx = solve_3x3_ldlt(h_tiny, [1.0e-13, -2.0e-13, 3.0e-13]);
        assert!((dx[0] - 1.0).abs() < 1e-6 && (dx[1] + 2.0).abs() < 1e-6 && (dx[2] - 3.0).abs() < 1e-6);
    }

    #[test]
    fn cablerod_broadphase_handles_long_segments_and_2hop_folding() {
        let cfg = VbdConfig {
            kind: BodyKind::CableRod,
            dims: [1.5, 0.0025, 0.0],
            pos: [0.0, 0.0, 0.0],
            nx: 3,
            ny: 1,
            nz: 1,
            rho: 1200.0,
            young: 1.0e6,
            nu: 0.3,
            bending: 1.0e-3,
            damping: 0.0,
            substeps: 1,
            iterations: 4,
            pin_mode: PinMode::None,
            friction: 0.3,
            floor_z: -10.0,
            self_collision: true,
            contact_thickness: 0.005,
        };
        // Three 0.5m segments spanning 50 cells each (cell_size = 0.01 m), folded onto each other.
        let prob = VbdProblem::from_config(&cfg).unwrap();
        let folded = vec![[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, 0.004, 0.0], [0.0, 0.004, 0.0]];
        let sc = build_self_contacts(&prob, &folded);
        assert_eq!(sc.pairs.len(), 1, "expected segment (0,1) vs (2,3) 2-hop folded collision across 50-cell span");
    }

    #[test]
    fn parallel_broadphase_cloth_and_rod_are_deterministic_and_exact() {
        // 1. Folded 25x25 cloth (676 vertices >= SELF_CONTACT_PAR_MIN)
        let cloth_cfg = VbdConfig {
            kind: BodyKind::Cloth,
            dims: [1.0, 1.0, 0.0],
            pos: [0.0, 0.0, 0.0],
            nx: 25,
            ny: 25,
            nz: 1,
            rho: 1000.0,
            young: 1.0e5,
            nu: 0.3,
            bending: 1.0e-3,
            damping: 0.0,
            substeps: 1,
            iterations: 4,
            pin_mode: PinMode::None,
            friction: 0.2,
            floor_z: -10.0,
            self_collision: true,
            contact_thickness: 0.02,
        };
        let cloth = VbdProblem::from_config(&cloth_cfg).unwrap();
        assert!(cloth.num_verts() >= SELF_CONTACT_PAR_MIN);
        // Fold upper half (y > 0) onto lower half at z = 0.008 < 2*contact_margin = 0.02.
        let mut folded_cloth = cloth.rest_pos.clone();
        for p in &mut folded_cloth {
            if p[1] > 0.0 {
                p[1] = -p[1];
                p[2] = 0.008;
            }
        }
        let sc1 = build_self_contacts(&cloth, &folded_cloth);
        let sc2 = build_self_contacts(&cloth, &folded_cloth);
        assert!(!sc1.pairs.is_empty(), "folded cloth should produce self-contact pairs");
        assert_eq!(sc1.pairs, sc2.pairs, "parallel cloth broadphase must be deterministic");
        assert_eq!(sc1.v_off, sc2.v_off);
        assert_eq!(sc1.v_list, sc2.v_list);
        // Check strictly ascending lexicographical pair ordering & exact brute-force parity.
        let d_detect2 = (2.0 * cloth.contact_margin).powi(2);
        let mut ref_pairs = Vec::new();
        for i in 0..cloth.num_verts() {
            for j in (i + 1)..cloth.num_verts() {
                if vnorm2(vsub(folded_cloth[i], folded_cloth[j])) < d_detect2
                    && !cloth.within_2hop(i as u32, j as u32)
                {
                    let sc_mult = if cloth.coloring.colors[i] == cloth.coloring.colors[j] { 2 } else { 1 };
                    ref_pairs.push(SelfContactPair::VertexVertex { a: i as u32, b: j as u32, sc_mult });
                }
            }
        }
        assert_eq!(sc1.pairs, ref_pairs, "parallel cloth broadphase must match exact reference");

        // 2. Folded 600-segment CableRod (>= SELF_CONTACT_PAR_MIN)
        let rod_cfg = VbdConfig {
            kind: BodyKind::CableRod,
            dims: [6.0, 0.0025, 0.0],
            pos: [0.0, 0.0, 0.0],
            nx: 600,
            ny: 1,
            nz: 1,
            rho: 1200.0,
            young: 1.0e6,
            nu: 0.3,
            bending: 1.0e-3,
            damping: 0.0,
            substeps: 1,
            iterations: 4,
            pin_mode: PinMode::None,
            friction: 0.2,
            floor_z: -10.0,
            self_collision: true,
            contact_thickness: 0.006,
        };
        let rod = VbdProblem::from_config(&rod_cfg).unwrap();
        assert!(rod.edges.len() >= SELF_CONTACT_PAR_MIN);
        let mut folded_rod = rod.rest_pos.clone();
        for (i, p) in folded_rod.iter_mut().enumerate() {
            if i > 300 {
                p[0] = 6.0 - p[0];
                p[1] = 0.004;
            }
        }
        let r1 = build_self_contacts(&rod, &folded_rod);
        let r2 = build_self_contacts(&rod, &folded_rod);
        assert!(!r1.pairs.is_empty(), "folded rod should produce self-contact pairs");
        assert_eq!(r1.pairs, r2.pairs, "parallel rod broadphase must be deterministic");
        assert_eq!(r1.v_off, r2.v_off);
        assert_eq!(r1.v_list, r2.v_list);
    }
}
