//! Visualization data of the mechanical system on the model map (Mechanics view): the layout of
//! every mechanical component (glyph kind, interfaces, the recorded channels that drive it) and
//! connection, with the power flow along the connections and the energy balance derived from the
//! channels of a run.
//!
//! Power is routed through the network by energy conservation: every component has a power it
//! absorbs from its neighbors (inertias J·ω·α, springs −F·v̇, dampers and clutches their
//! dissipation, sources minus the power they deliver); the rest is attributed to the rigid bodies
//! (whose mass is not tracked) and the flows along the connections follow from Kirchhoff's law
//! over a spanning tree of the connection graph.

use crate::assemble::Visual;
use crate::library::{self, Cat, Domain};
use crate::model::{FnSpec, Project};
use crate::result::ChannelMeta;
use crate::run::CaseResult;
use crate::scene::NodeSrc;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use crate::math::{v3_add as add3, v3_cross as cross3, v3_dot as dot3, v3_sub as sub3};

fn fin(x: f64) -> f32 {
    if x.is_finite() { x as f32 } else { 0.0 }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MechViz {
    pub layout: MechLayout,
    /// per frame: kinetic energy of the bodies, of the shafts, gravitational potential energy,
    /// total elastic energy (springs, bushings, and FE strain), work done by the sources
    /// (cumulative), energy dissipated by dampers, clutches and bushings (cumulative), contact count
    pub energy: Vec<[f32; 7]>,
    /// per frame: total FE elastic strain energy across solid and shell FE parts [J]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fe_strain_energy: Vec<f32>,
    /// per frame: total connector elastic energy (linear & nonlinear springs, RSDA, torsion springs,
    /// bushings, valvetrain springs) [J]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub connector_elastic_energy: Vec<f32>,
    /// per frame and component: power absorbed from the network [W] (negative: delivers)
    pub power: Vec<Vec<f32>>,
    /// per frame and link: power flowing from end a to end b [W]
    pub flow: Vec<Vec<f32>>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MechLayout {
    pub comps: Vec<MechGeo>,
    pub links: Vec<MechLink>,
    pub lo: [f32; 2],
    pub hi: [f32; 2],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MechGeo {
    pub name: String,
    pub kind: String,
    /// glyph class: shaft, ground, body, spring, rspring, gear, clutch, source, load, joint, other
    pub role: String,
    pub pos: [f32; 2],
    pub size: [f32; 2],
    pub pins: Vec<MechPin>,
    /// recorded channels of the component: (name, index into the case's channels)
    pub ch: Vec<(String, usize)>,
    /// numeric attributes that matter for the glyph (stiffness k, damping c, inertia j, ratio,
    /// pitch radii ra / rb, planetary ratio t0, tooth counts teeth_*)
    pub par: Vec<(String, f64)>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MechPin {
    pub name: String,
    pub pos: [f32; 2],
    pub dir: [f32; 2],
    /// 1D shaft interface (otherwise 3D frame)
    pub shaft: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MechLink {
    pub a: (usize, usize),
    pub b: (usize, usize),
    pub pts: Vec<[f32; 2]>,
    pub shaft: bool,
}

fn unit3(v: [f64; 3]) -> [f64; 3] {
    let n = dot3(v, v).sqrt();
    if n > 1e-12 { [v[0] / n, v[1] / n, v[2] / n] } else { [0.0; 3] }
}

fn rot_quat(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let qv = [q[1], q[2], q[3]];
    let t = cross3(qv, v);
    let t2 = [2.0 * t[0], 2.0 * t[1], 2.0 * t[2]];
    let ct = cross3(qv, t2);
    [v[0] + q[0] * t2[0] + ct[0], v[1] + q[0] * t2[1] + ct[1], v[2] + q[0] * t2[2] + ct[2]]
}

/// Integrates spring elastic potential energy $U(\delta) = \int_0^\delta F(s)\,ds$ [J] for a
/// nonlinear force-deflection law (`FnSpec`). Piecewise-linear tables are integrated exactly;
/// general analytic functions use a 32-panel composite trapezoidal rule.
pub fn integrate_spring_potential(spec: &FnSpec, deflection: f64) -> f64 {
    if !deflection.is_finite() || deflection.abs() <= 1e-18 {
        return 0.0;
    }
    match spec {
        FnSpec::Table { pts } | FnSpec::File { pts, .. } if !pts.is_empty() => {
            let mut sorted = pts.clone();
            sorted.sort_by(|a, b| a[0].total_cmp(&b[0]));
            let (lo, hi, sgn) = if deflection >= 0.0 {
                (0.0, deflection, 1.0)
            } else {
                (deflection, 0.0, -1.0)
            };
            let mut xs = Vec::with_capacity(sorted.len() + 2);
            xs.push(lo);
            for p in &sorted {
                if p[0] > lo && p[0] < hi {
                    xs.push(p[0]);
                }
            }
            xs.push(hi);
            let mut acc = 0.0;
            for w in xs.windows(2) {
                let (x0, x1) = (w[0], w[1]);
                acc += 0.5 * (spec.eval(x0) + spec.eval(x1)) * (x1 - x0);
            }
            sgn * acc
        }
        _ => {
            let n = 32usize;
            let h = deflection / n as f64;
            let mut acc = 0.5 * (spec.eval(0.0) + spec.eval(deflection));
            for i in 1..n {
                acc += spec.eval(i as f64 * h);
            }
            acc * h
        }
    }
}

fn tet_vol(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> f64 {
    dot3(sub3(b, a), cross3(sub3(c, a), sub3(d, a))).abs() / 6.0
}

fn tri_area3(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let cr = cross3(sub3(b, a), sub3(c, a));
    0.5 * dot3(cr, cr).sqrt()
}

/// Computes reference volume [m³] of a VTK 3D volume cell from its corner coordinates.
fn vtk_cell_volume(vtk_type: u8, pts: &[[f64; 3]]) -> f64 {
    match (vtk_type, pts.len()) {
        // VTK_TETRA (10)
        (10, 4..) => tet_vol(pts[0], pts[1], pts[2], pts[3]),
        // VTK_HEXAHEDRON (12): 6-tet decomposition around diagonal 0-6
        (12, 8..) => {
            tet_vol(pts[0], pts[1], pts[2], pts[6])
                + tet_vol(pts[0], pts[2], pts[3], pts[6])
                + tet_vol(pts[0], pts[1], pts[6], pts[5])
                + tet_vol(pts[0], pts[5], pts[6], pts[4])
                + tet_vol(pts[0], pts[4], pts[6], pts[7])
                + tet_vol(pts[0], pts[7], pts[6], pts[3])
        }
        // VTK_WEDGE (13): 3-tet decomposition
        (13, 6..) => {
            tet_vol(pts[0], pts[1], pts[2], pts[3])
                + tet_vol(pts[1], pts[2], pts[3], pts[4])
                + tet_vol(pts[2], pts[3], pts[4], pts[5])
        }
        // VTK_PYRAMID (14): 2-tet decomposition
        (14, 5..) => tet_vol(pts[0], pts[1], pts[2], pts[4]) + tet_vol(pts[0], pts[2], pts[3], pts[4]),
        _ => 0.0,
    }
}

/// Isotropic 3D elastic strain energy density $u = \frac{1}{2}\boldsymbol{\sigma}:\boldsymbol{\varepsilon}$ [J/m³]
/// from Voigt Cauchy stress `[sxx, syy, szz, sxy, syz, sxz]` [Pa], Young's modulus `e` [Pa], and Poisson ratio `nu`.
#[inline]
fn solid_strain_energy_density(s: [f32; 6], e: f64, nu: f64) -> f64 {
    if !(e > 0.0 && e.is_finite()) {
        return 0.0;
    }
    let (sxx, syy, szz) = (s[0] as f64, s[1] as f64, s[2] as f64);
    let (sxy, syz, sxz) = (s[3] as f64, s[4] as f64, s[5] as f64);
    let u = (sxx * sxx + syy * syy + szz * szz
        - 2.0 * nu * (sxx * syy + syy * szz + szz * sxx)
        + 2.0 * (1.0 + nu) * (sxy * sxy + syz * syz + sxz * sxz))
        / (2.0 * e);
    if u.is_finite() { u.max(0.0) } else { 0.0 }
}

/// Thin-shell membrane + bending elastic strain energy density per unit area [J/m²] from section
/// resultants `[Nxx, Nyy, Nxy, Mxx, Myy, Mxy, Qx, Qy]` (forces in N/m, moments in N·m/m),
/// Young's modulus `e` [Pa], Poisson ratio `nu`, and thickness `h` [m].
#[inline]
fn shell_strain_energy_density(r: [f32; 8], e: f64, nu: f64, h: f64) -> f64 {
    if !(e > 0.0 && h > 0.0 && e.is_finite() && h.is_finite()) {
        return 0.0;
    }
    let (nxx, nyy, nxy) = (r[0] as f64, r[1] as f64, r[2] as f64);
    let (mxx, myy, mxy) = (r[3] as f64, r[4] as f64, r[5] as f64);
    let u_mem = (nxx * nxx + nyy * nyy - 2.0 * nu * nxx * nyy + 2.0 * (1.0 + nu) * nxy * nxy) / (2.0 * e * h);
    let u_bend = 6.0 * (mxx * mxx + myy * myy - 2.0 * nu * mxx * myy + 2.0 * (1.0 + nu) * mxy * mxy) / (e * h * h * h);
    let u = u_mem + u_bend;
    if u.is_finite() { u.max(0.0) } else { 0.0 }
}

/// Evaluates total FE elastic strain energy [J] at every timestamp of `res.time` from captured
/// elemental Cauchy stress tensors (`res.stress_tensors`), 3D volume cells (`res.fe_volumes`),
/// shell mesh areas (`res.visuals`), and component material parameters (`E`, `nu`, `t`).
pub fn compute_fe_strain_energy(project: &Project, res: &CaseResult) -> Vec<f64> {
    let nt = res.sample_count();
    if nt == 0 || res.stress_tensors.is_empty() || res.frames.is_empty() {
        return vec![0.0; nt];
    }
    let snap0 = &res.frames[0];
    let node_pos = |src: &NodeSrc, gid: i32| -> Option<[f64; 3]> {
        if gid < 0 {
            return None;
        }
        let i = gid as usize;
        match src {
            NodeSrc::Global => snap0.nodes.get(i).map(|p| [p[0] as f64, p[1] as f64, p[2] as f64]),
            NodeSrc::Mp(m) => snap0.mp.get(*m).and_then(|v| v.get(i)).map(|p| [p[0] as f64, p[1] as f64, p[2] as f64]),
        }
    };

    // Per-element volumes for 3D solid FE parts (indexed by part name -> Vec<f64> by elem_id)
    let mut solid_vols: HashMap<&str, Vec<f64>> = HashMap::new();
    for fv in &res.fe_volumes {
        let nc = fv.cell_count();
        let max_eid = fv.elem_ids.iter().copied().max().map(|m| m as usize + 1).unwrap_or(nc);
        let mut vols = vec![0.0; max_eid.max(nc)];
        let mut pts = Vec::with_capacity(8);
        for ci in 0..nc {
            let Some(cnodes) = fv.cell_nodes(ci) else { continue };
            pts.clear();
            let mut ok = true;
            for &loc in cnodes {
                let Some(&gid) = fv.nodes.get(loc as usize) else {
                    ok = false;
                    break;
                };
                if let Some(p) = node_pos(&fv.src, gid) {
                    pts.push(p);
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                let eid = fv.elem_ids.get(ci).copied().map(|e| e as usize).unwrap_or(ci);
                if eid < vols.len() {
                    vols[eid] += vtk_cell_volume(fv.vtk_types[ci], &pts);
                }
            }
        }
        solid_vols.insert(fv.name.as_str(), vols);
    }

    // Per-element surface areas for 2D shell FE parts from Visual::Mesh
    let mut shell_areas: HashMap<&str, Vec<f64>> = HashMap::new();
    for vis in &res.visuals {
        if let Visual::Mesh { src, nodes, tris, tri_elem, name, .. } = vis {
            if tris.is_empty() || tri_elem.len() != tris.len() {
                continue;
            }
            let max_eid = tri_elem.iter().copied().max().map(|m| m as usize + 1).unwrap_or(0);
            let mut areas = vec![0.0; max_eid];
            for (ti, tri) in tris.iter().enumerate() {
                let (Some(&g0), Some(&g1), Some(&g2)) =
                    (nodes.get(tri[0] as usize), nodes.get(tri[1] as usize), nodes.get(tri[2] as usize))
                else {
                    continue;
                };
                if let (Some(p0), Some(p1), Some(p2)) = (node_pos(src, g0), node_pos(src, g1), node_pos(src, g2)) {
                    let eid = tri_elem[ti] as usize;
                    if eid < areas.len() {
                        areas[eid] += tri_area3(p0, p1, p2);
                    }
                }
            }
            shell_areas.insert(name.as_str(), areas);
        }
    }

    // Group stress frames by part name and compute per-frame strain energy (t, U_part [J])
    let mut part_series: HashMap<&str, Vec<(f64, f64)>> = HashMap::new();
    for sf in &res.stress_tensors {
        let Some(comp) = project.components.iter().find(|c| c.name == sf.part) else { continue };
        let p = crate::assemble::P { comp, project, case: res.case };
        let e_mod = p.num("E").or_else(|_| p.num("Ex")).unwrap_or(0.0);
        let nu = p.num("nu").or_else(|_| p.num("nuxy")).unwrap_or(0.3).clamp(-0.99, 0.499);
        if !(e_mod > 0.0 && e_mod.is_finite()) {
            continue;
        }
        let u_part = if comp.kind == "fe_shell" {
            let h = p.num("t").unwrap_or(0.005).max(1e-9);
            if let Some(areas) = shell_areas.get(sf.part.as_str()) {
                if !sf.shell_resultants.is_empty() {
                    sf.shell_resultants
                        .iter()
                        .enumerate()
                        .map(|(ei, &sr)| {
                            let ar = areas.get(ei).copied().unwrap_or(0.0);
                            shell_strain_energy_density(sr, e_mod, nu, h) * ar
                        })
                        .sum::<f64>()
                } else {
                    sf.tensors
                        .iter()
                        .enumerate()
                        .map(|(ei, &st)| {
                            let ar = areas.get(ei).copied().unwrap_or(0.0);
                            solid_strain_energy_density(st, e_mod, nu) * ar * h
                        })
                        .sum::<f64>()
                }
            } else {
                0.0
            }
        } else if let Some(vols) = solid_vols.get(sf.part.as_str()) {
            sf.tensors
                .iter()
                .enumerate()
                .map(|(ei, &st)| {
                    let vol = vols.get(ei).copied().unwrap_or(0.0);
                    solid_strain_energy_density(st, e_mod, nu) * vol
                })
                .sum::<f64>()
        } else {
            0.0
        };
        part_series.entry(sf.part.as_str()).or_default().push((sf.t, u_part));
    }

    // Interpolate each part's strain energy series onto res.time (spill-safe) and sum
    let times = res.time_cow();
    let mut total = vec![0.0; nt];
    for (_, mut pts) in part_series {
        if pts.is_empty() {
            continue;
        }
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut cursor = 0usize;
        for (k, &t) in times.iter().enumerate() {
            while cursor + 1 < pts.len() && pts[cursor + 1].0 <= t {
                cursor += 1;
            }
            let u = if pts.len() == 1 || t <= pts[0].0 {
                pts[0].1
            } else if cursor + 1 >= pts.len() {
                pts[pts.len() - 1].1
            } else {
                let (t0, u0) = pts[cursor];
                let (t1, u1) = pts[cursor + 1];
                if t1 > t0 { u0 + (u1 - u0) * (t - t0) / (t1 - t0) } else { u1 }
            };
            total[k] += u;
        }
    }
    total
}

fn role_of(kind: &str) -> &'static str {
    match kind {
        "shaft" => "shaft",
        "shaft_ground" | "ground" | "floor" | "fixed_support" => "ground",
        "body" | "beam" | "cable" | "plate" | "fe_line" | "fe_shell" | "fe_solid" | "conveyor" => "body",
        "tsda" | "bushing" | "distance" => "spring",
        "rsda" | "torsion_spring" => "rspring",
        "gear" | "gearbox" | "planetary" | "gear_3d" | "pulley" | "screw" | "rack_pinion" | "elastic_gear" => "gear",
        "clutch" | "brake" | "freewheel" | "torque_converter" | "bearing_journal" | "bearing_rolling"
        | "joint_brake" => "clutch",
        "motor_speed"
        | "motor_angle"
        | "torque_source"
        | "applied_torque"
        | "engine"
        | "motor_rot"
        | "motor_lin"
        | "motor_driveline"
        | "motor_driveline_lin"
        | "lin_actuator"
        | "hydraulic_actuator"
        | "prescribed_motion"
        | "el_pmsm"
        | "el_induction"
        | "el_dc_motor"
        | "el_voice_coil"
        | "el_solenoid"
        | "gas_cylinder"
        | "gas_turbine"
        | "hyd_turbine"
        | "hyd_cylinder"
        | "ref_turbine"
        | "mag_motion_link" => "source",
        "force" | "pressure" | "hyd_pump" | "ref_compressor" | "ref_pump" | "rom_shaft" | "gas_compressor" => "load",
        "revolute" | "spherical" | "prismatic" | "cylindrical" | "universal" | "fixed_joint" | "planar" | "rev_sph"
        | "rev_trans" | "oldham" | "rev_prismatic" => "joint",
        "vt_cam" => "vt_cam",
        "vt_valve" => "vt_valve",
        "vt_spring" => "vt_spring",
        "vt_actuator" => "vt_actuator",
        "vt_tappet" | "vt_pushrod" | "vt_rocker" | "vt_desmo" | "vt_hydraulic" => "valvetrain",
        _ => "other",
    }
}

use crate::circuit::viz::route;

/// Cross-domain mechanical shaft / 3D transducer, bearing, brake, ROM, and rotordynamics kinds
/// included in the mechanical schematic alongside pure mechanical components.
const EXTRA_MECH_KINDS: &[&str] = &[
    "el_pmsm",
    "el_induction",
    "el_dc_motor",
    "el_voice_coil",
    "el_solenoid",
    "gas_cylinder",
    "gas_turbine",
    "gas_compressor",
    "hyd_pump",
    "hyd_turbine",
    "hyd_cylinder",
    "ref_compressor",
    "ref_pump",
    "ref_turbine",
    "bearing_journal",
    "bearing_rolling",
    "joint_brake",
    "mag_motion_link",
    "rom_shaft",
    "rotor_dynamics",
];

/// Whether the component is part of the mechanical schematic.
fn is_mech(c: &crate::model::Component) -> bool {
    let extra = EXTRA_MECH_KINDS.contains(&c.kind.as_str());
    if !extra
        && (super::circuit::is_circuit(&c.kind)
            || c.kind.starts_with("gas_")
            || c.kind.starts_with("th_")
            || c.kind.starts_with("chem_"))
    {
        return false;
    }
    if !extra && library::def(&c.kind).is_none_or(|d| d.cat == Cat::Electric) {
        return false;
    }
    // Use dynamic `interfaces_of` so `fe_line`, `fe_shell`, and `fe_solid` connection areas are seen.
    library::interfaces_of(c)
        .into_iter()
        .any(|p| matches!(p.domain, Domain::Mech | Domain::Shaft | Domain::Valvetrain))
}

/// Builds the visualization of the mechanical system from a finished case (transient: every frame;
/// static: initial and equilibrium; modal / frequency: the base state); `energy` is `Sim::energy()` at
/// every frame. None for models without mechanical components.
pub fn build(project: &Project, res: &CaseResult, energy: &[[f64; 4]]) -> Option<MechViz> {
    let nt = res.sample_count();
    if nt == 0 {
        return None;
    }
    let mut layout = MechLayout::default();
    let mut index: HashMap<u32, usize> = HashMap::new();
    let mut lo = [f32::INFINITY; 2];
    let mut hi = [f32::NEG_INFINITY; 2];
    let mut interface_geo: HashMap<(u32, String), (usize, usize, [f32; 2], [f32; 2])> = HashMap::new();
    struct CompMeta {
        dir: [f64; 3],
        point: [f64; 3],
        local: bool,
        axis: [f64; 3],
        pa: [f64; 3],
        pb: [f64; 3],
        mass_kg: f64,
        shaft_wired: bool,
        tsda_table: Option<FnSpec>,
        bushing_k: [f64; 6],
        bushing_c: [f64; 6],
    }
    let mut meta: Vec<CompMeta> = vec![];
    for c in project.components.iter().filter(|c| is_mech(c)) {
        let ci = layout.comps.len();
        let size = library::map_size(c);
        let mut pins = vec![];
        for (pd, pos, dir) in library::interface_points(c) {
            if !matches!(pd.domain, Domain::Mech | Domain::Shaft | Domain::Valvetrain) {
                continue;
            }
            interface_geo.insert((c.id, pd.name.clone()), (ci, pins.len(), pos, dir));
            pins.push(MechPin { name: pd.name.clone(), pos, dir, shaft: pd.domain == Domain::Shaft });
        }
        if pins.is_empty() {
            continue;
        }
        lo[0] = lo[0].min(c.pos[0] - 0.5 * size[0]);
        lo[1] = lo[1].min(c.pos[1] - 0.5 * size[1]);
        hi[0] = hi[0].max(c.pos[0] + 0.5 * size[0]);
        hi[1] = hi[1].max(c.pos[1] + 0.5 * size[1]);
        let ch: Vec<(String, usize)> = res
            .channels
            .iter()
            .enumerate()
            .filter(|(_, m)| m.comp == c.name)
            .map(|(i, m)| (m.name.clone(), i))
            .collect();
        let p = crate::assemble::P { comp: c, project, case: res.case };
        let mut par = vec![];
        for k in [
            "k",
            "c",
            "inertia",
            "ratio",
            "tmax",
            "ra",
            "rb",
            "t0",
            "epicyclic",
            "internal",
            "teeth_a",
            "teeth_b",
            "teeth_in",
            "teeth_out",
            "teeth_sun",
            "teeth_ring",
            "module_mm",
            "pressure_angle_deg",
            "helix_angle_deg",
            "alpha",
            "beta",
            "face_width_mm",
            "profile_shift_a",
            "profile_shift_b",
            "backlash_mm",
            "n_planets",
            "radius",
            "rack_length",
            "rate",
            "damping",
        ] {
            if let Ok(v) = p.num(k)
                && library::def(&c.kind).is_some_and(|d| d.param(k).is_some())
            {
                par.push((k.to_string(), v));
            }
        }
        if library::def(&c.kind).is_some_and(|d| d.param("tooth_form").is_some()) {
            let tf_code = match p.choice("tooth_form").as_str() {
                "Helical" => 1.0,
                "Herringbone" => 2.0,
                "Bevel" => 3.0,
                _ => 0.0,
            };
            par.push(("tooth_form".to_string(), tf_code));
        }
        let tsda_table = if c.kind == "tsda" && p.choice("law") == "Nonlinear table" {
            Some(p.func("f_defl"))
        } else {
            None
        };
        let (bushing_k, bushing_c) = if c.kind == "bushing" {
            let bty = p.choice("type");
            let kt = p.vec3("kt").unwrap_or([0.0; 3]);
            let ct = p.vec3("ct").unwrap_or([0.0; 3]);
            let (kr, cr) = if bty.starts_with("Spherical") || bty.starts_with("Plastic") {
                ([0.0; 3], [0.0; 3])
            } else {
                (p.vec3("kr").unwrap_or([0.0; 3]), p.vec3("cr").unwrap_or([0.0; 3]))
            };
            ([kt[0], kt[1], kt[2], kr[0], kr[1], kr[2]], [ct[0], ct[1], ct[2], cr[0], cr[1], cr[2]])
        } else {
            ([0.0; 6], [0.0; 6])
        };
        meta.push(CompMeta {
            dir: unit3(p.vec3("dir").unwrap_or([0.0, 0.0, 1.0])),
            point: p.vec3("point").unwrap_or([0.0; 3]),
            local: matches!(c.params.get("local"), Some(crate::model::Value::Bool(true))),
            axis: unit3(p.vec3("axis").unwrap_or([0.0, 0.0, 1.0])),
            pa: p.vec3("pa").unwrap_or([0.0; 3]),
            pb: p.vec3("pb").unwrap_or([0.5, 0.0, 0.0]),
            mass_kg: if c.kind == "vt_valve" { p.num("mass").unwrap_or(0.0) * 1e-3 } else { 0.0 },
            shaft_wired: false,
            tsda_table,
            bushing_k,
            bushing_c,
        });
        index.insert(c.id, ci);
        layout.comps.push(MechGeo {
            name: c.name.clone(),
            kind: c.kind.clone(),
            role: role_of(&c.kind).into(),
            pos: c.pos,
            size,
            pins,
            ch,
            par,
        });
    }
    if layout.comps.is_empty() {
        return None;
    }
    let map_paths = crate::layout_flow::conn_paths(project);
    for (ci, con) in project.connections.iter().enumerate() {
        let ka = (con.a.comp, con.a.interface.clone());
        let kb = (con.b.comp, con.b.interface.clone());
        let (Some(&(ca, ia, pa, da)), Some(&(cb, ib, pb, db))) = (interface_geo.get(&ka), interface_geo.get(&kb))
        else {
            continue;
        };
        let pts = if (con.auto_sides || con.ends.is_some())
            && let Some((mp, _, _)) = map_paths.get(ci).and_then(|o| o.as_ref())
            && mp.len() >= 2
        {
            mp.clone()
        } else if con.pts.is_empty() {
            route(pa, da, pb, db)
        } else {
            let mut v = vec![pa];
            v.extend(con.pts.iter().copied());
            v.push(pb);
            v
        };
        for q in &pts {
            lo[0] = lo[0].min(q[0]);
            lo[1] = lo[1].min(q[1]);
            hi[0] = hi[0].max(q[0]);
            hi[1] = hi[1].max(q[1]);
        }
        let shaft = layout.comps[ca].pins[ia].shaft && layout.comps[cb].pins[ib].shaft;
        if shaft {
            if layout.comps[ca].pins[ia].name == "shaft" {
                meta[ca].shaft_wired = true;
            }
            if layout.comps[cb].pins[ib].name == "shaft" {
                meta[cb].shaft_wired = true;
            }
        }
        layout.links.push(MechLink { a: (ca, ia), b: (cb, ib), pts, shaft });
    }
    layout.lo = [lo[0] - 30.0, lo[1] - 30.0];
    layout.hi = [hi[0] + 30.0, hi[1] + 30.0];

    // spanning forest of the connection graph (roots: grounds)
    let nc = layout.comps.len();
    let mut adj: Vec<Vec<(usize, usize, bool)>> = vec![vec![]; nc];
    let mut uf = crate::dsu::Dsu::new(nc);
    for (k, l) in layout.links.iter().enumerate() {
        let (a, b) = (l.a.0, l.b.0);
        if a == b {
            continue;
        }
        if uf.union(a, b) {
            adj[a].push((b, k, true));
            adj[b].push((a, k, false));
        }
    }
    let mut roots: Vec<usize> = (0..nc).filter(|c| layout.comps[*c].role == "ground").collect();
    roots.extend(0..nc);
    let mut seen = vec![false; nc];
    let mut order = vec![];
    let mut parent: Vec<Option<(usize, usize, bool)>> = vec![None; nc];
    for r in roots {
        if seen[r] {
            continue;
        }
        seen[r] = true;
        let mut stack = vec![r];
        while let Some(u) = stack.pop() {
            order.push(u);
            for &(v, k, fwd) in &adj[u] {
                if !seen[v] {
                    seen[v] = true;
                    parent[v] = Some((u, k, fwd));
                    stack.push(v);
                }
            }
        }
    }

    let nt = res.time.len();
    let ch = |c: &MechGeo, name: &str| c.ch.iter().find(|x| x.0 == name).map(|x| x.1);
    let val = |ci: Option<usize>, k: usize| ci.and_then(|i| res.channel_at(i, k)).unwrap_or(0.0);
    let par = |c: &MechGeo, n: &str| c.par.iter().find(|x| x.0 == n).map(|x| x.1).unwrap_or(0.0);
    let bodies: Vec<usize> = (0..nc).filter(|c| layout.comps[*c].role == "body").collect();
    let grounds: Vec<usize> = (0..nc).filter(|c| layout.comps[*c].role == "ground").collect();
    let vt_valves: Vec<usize> = (0..nc).filter(|c| layout.comps[*c].role == "vt_valve").collect();
    let sinks: Vec<usize> = if !bodies.is_empty() {
        bodies
    } else if !grounds.is_empty() {
        grounds
    } else {
        vt_valves
    };

    let peer_of = |ci: usize, pin: &str| -> Option<(usize, String)> {
        let pi = layout.comps[ci].pins.iter().position(|p| p.name == pin)?;
        layout.links.iter().find_map(|l| {
            if l.a == (ci, pi) {
                Some((l.b.0, layout.comps[l.b.0].pins[l.b.1].name.clone()))
            } else if l.b == (ci, pi) {
                Some((l.a.0, layout.comps[l.a.0].pins[l.a.1].name.clone()))
            } else {
                None
            }
        })
    };
    let comp_vel = |ci: usize, pin_iface: &str, k: usize, dt: f64| -> [f64; 3] {
        let g = &layout.comps[ci];
        if g.role == "ground" {
            return [0.0; 3];
        }
        if ch(g, "velocity x").is_some() {
            return [val(ch(g, "velocity x"), k), val(ch(g, "velocity y"), k), val(ch(g, "velocity z"), k)];
        }
        if k > 0 && dt > 0.0 {
            let disp = |ax: &str, k_idx: usize| -> f64 {
                ch(g, &format!("{pin_iface} mean displacement {ax}"))
                    .or_else(|| ch(g, &format!("part mean displacement {ax}")))
                    .map(|ci_ch| val(Some(ci_ch), k_idx))
                    .unwrap_or(0.0)
            };
            return [
                (disp("x", k) - disp("x", k - 1)) / dt,
                (disp("y", k) - disp("y", k - 1)) / dt,
                (disp("z", k) - disp("z", k - 1)) / dt,
            ];
        }
        [0.0; 3]
    };
    let comp_omega = |ci: usize, k: usize| -> [f64; 3] {
        let g = &layout.comps[ci];
        if g.role == "ground" || ch(g, "angular velocity x").is_none() {
            return [0.0; 3];
        }
        [val(ch(g, "angular velocity x"), k), val(ch(g, "angular velocity y"), k), val(ch(g, "angular velocity z"), k)]
    };
    let comp_pos = |ci: usize, k: usize| -> Option<[f64; 3]> {
        let g = &layout.comps[ci];
        ch(g, "position x")
            .map(|_| [val(ch(g, "position x"), k), val(ch(g, "position y"), k), val(ch(g, "position z"), k)])
    };
    let comp_quat = |ci: usize, k: usize| -> Option<[f64; 4]> {
        let g = &layout.comps[ci];
        let w = val(ch(g, "quaternion w"), k);
        let x = val(ch(g, "quaternion x"), k);
        let y = val(ch(g, "quaternion y"), k);
        let z = val(ch(g, "quaternion z"), k);
        let n = (w * w + x * x + y * y + z * z).sqrt();
        (n > 1e-12 && ch(g, "quaternion w").is_some()).then_some([w / n, x / n, y / n, z / n])
    };

    let times = res.time_cow();
    let fe_strain = compute_fe_strain_energy(project, res);
    let mut bush_d = vec![[0.0f64; 6]; nc];
    let mut viz = MechViz { layout: layout.clone(), ..Default::default() };
    let (mut w_in, mut e_diss) = (0.0f64, 0.0f64);
    for k in 0..nt {
        let dt = if k == 0 {
            0.0
        } else {
            times.get(k).zip(times.get(k - 1)).map(|(&t1, &t0)| t1 - t0).unwrap_or(0.0)
        };
        let mut p_abs = vec![0.0f64; nc];
        let (mut e_el, mut p_src, mut p_dis) = (0.0f64, 0.0f64, 0.0f64);
        for (i, c) in layout.comps.iter().enumerate() {
            match c.role.as_str() {
                "shaft" => {
                    p_abs[i] = par(c, "inertia") * val(ch(c, "speed"), k) * val(ch(c, "acceleration"), k);
                }
                "spring" => {
                    if c.kind == "bushing" {
                        // Kelvin-Voigt 6-DOF bushing: c_m * d(delta_m)/dt + k_m * delta_m = F_m
                        let labels = [
                            "bushing Fx (local)",
                            "bushing Fy (local)",
                            "bushing Fz (local)",
                            "bushing Tx (local)",
                            "bushing Ty (local)",
                            "bushing Tz (local)",
                        ];
                        let mut p_b = 0.0;
                        for (m, lbl) in labels.iter().enumerate() {
                            let km = meta[i].bushing_k[m];
                            let cm = meta[i].bushing_c[m].max(0.0);
                            if !(km > 0.0) {
                                continue;
                            }
                            let fm = val(ch(c, lbl), k);
                            let d_prev = bush_d[i][m];
                            let d_new = if k == 0 || dt <= 0.0 || cm <= 0.0 {
                                fm / km
                            } else {
                                (cm * d_prev + dt * fm) / (cm + km * dt)
                            };
                            bush_d[i][m] = d_new;
                            e_el += 0.5 * km * d_new * d_new;
                            if k > 0 && dt > 0.0 {
                                let v_m = (d_new - d_prev) / dt;
                                p_dis += cm * v_m * v_m;
                                p_b += fm * v_m;
                            }
                        }
                        p_abs[i] = p_b;
                    } else {
                        let (f, v, d) =
                            (val(ch(c, "force"), k), val(ch(c, "length rate"), k), val(ch(c, "deflection"), k));
                        p_abs[i] = -f * v;
                        if let Some(spec) = &meta[i].tsda_table {
                            e_el += integrate_spring_potential(spec, d).max(0.0);
                        } else {
                            e_el += 0.5 * par(c, "k") * d * d;
                        }
                        p_dis += par(c, "c") * v * v;
                    }
                }
                "rspring" => {
                    if c.kind == "torsion_spring" {
                        p_abs[i] = -val(ch(c, "torque"), k) * val(ch(c, "twist rate"), k);
                        e_el += val(ch(c, "elastic energy"), k);
                        p_dis += par(c, "c") * val(ch(c, "twist rate"), k).powi(2);
                    } else {
                        let (t, w, a) =
                            (val(ch(c, "torque"), k), val(ch(c, "angular rate"), k), val(ch(c, "angle"), k));
                        p_abs[i] = -t * w;
                        e_el += 0.5 * par(c, "k") * a * a;
                        p_dis += par(c, "c") * w * w;
                    }
                }
                "clutch" => {
                    let d = match c.kind.as_str() {
                        "bearing_journal" | "bearing_rolling" => val(ch(c, "power loss"), k).max(0.0),
                        "joint_brake" => {
                            if let Some(idx) = ch(c, "dissipated power") {
                                val(Some(idx), k).max(0.0)
                            } else {
                                let t_vec = [
                                    val(ch(c, "reaction Tx"), k),
                                    val(ch(c, "reaction Ty"), k),
                                    val(ch(c, "reaction Tz"), k),
                                ];
                                let wa = peer_of(i, "A").map(|(pi, _)| comp_omega(pi, k)).unwrap_or([0.0; 3]);
                                let wb = peer_of(i, "B").map(|(pi, _)| comp_omega(pi, k)).unwrap_or([0.0; 3]);
                                dot3(t_vec, sub3(wb, wa)).abs()
                            }
                        }
                        _ => val(ch(c, "dissipated power"), k),
                    };
                    p_abs[i] = d;
                    p_dis += d;
                }
                "source" => {
                    // channels report the power delivered into the system, or compute F·v / T·ω
                    let p = ch(c, "power").map(|x| val(Some(x), k)).unwrap_or_else(|| match c.kind.as_str() {
                        "motor_driveline" => val(ch(c, "torque"), k) * val(ch(c, "speed"), k),
                        "motor_driveline_lin" => val(ch(c, "force"), k) * val(ch(c, "speed"), k),
                        "applied_torque" => val(ch(c, "applied torque"), k) * val(ch(c, "shaft speed"), k),
                        "prescribed_motion" => {
                            let f = [
                                val(ch(c, "reaction Fx"), k),
                                val(ch(c, "reaction Fy"), k),
                                val(ch(c, "reaction Fz"), k),
                            ];
                            let t = [
                                val(ch(c, "reaction Tx"), k),
                                val(ch(c, "reaction Ty"), k),
                                val(ch(c, "reaction Tz"), k),
                            ];
                            let v = [
                                val(ch(c, "imposed velocity x"), k),
                                val(ch(c, "imposed velocity y"), k),
                                val(ch(c, "imposed velocity z"), k),
                            ];
                            let w = val(ch(c, "imposed angular velocity"), k);
                            // GetReaction2 is on ground; force/torque on body is -reaction
                            -(dot3(f, v) + dot3(t, meta[i].axis) * w)
                        }
                        "lin_actuator" => {
                            let f = [
                                val(ch(c, "reaction Fx"), k),
                                val(ch(c, "reaction Fy"), k),
                                val(ch(c, "reaction Fz"), k),
                            ];
                            let t = [
                                val(ch(c, "reaction Tx"), k),
                                val(ch(c, "reaction Ty"), k),
                                val(ch(c, "reaction Tz"), k),
                            ];
                            let va = peer_of(i, "A").map(|(pi, iface)| comp_vel(pi, &iface, k, dt)).unwrap_or([0.0; 3]);
                            let vb = peer_of(i, "B").map(|(pi, iface)| comp_vel(pi, &iface, k, dt)).unwrap_or([0.0; 3]);
                            let wa = peer_of(i, "A").map(|(pi, _)| comp_omega(pi, k)).unwrap_or([0.0; 3]);
                            let wb = peer_of(i, "B").map(|(pi, _)| comp_omega(pi, k)).unwrap_or([0.0; 3]);
                            dot3(f, sub3(vb, va)) + dot3(t, sub3(wb, wa))
                        }
                        "hydraulic_actuator" => {
                            let f_act = val(ch(c, "actuator force"), k);
                            let pa_peer = peer_of(i, "A");
                            let pb_peer = peer_of(i, "B");
                            let pos_a = pa_peer.as_ref().and_then(|(pi, _)| comp_pos(*pi, k)).unwrap_or(meta[i].pa);
                            let pos_b = pb_peer.as_ref().and_then(|(pi, _)| comp_pos(*pi, k)).unwrap_or(meta[i].pb);
                            let u = unit3(sub3(pos_b, pos_a));
                            let va = pa_peer.map(|(pi, iface)| comp_vel(pi, &iface, k, dt)).unwrap_or([0.0; 3]);
                            let vb = pb_peer.map(|(pi, iface)| comp_vel(pi, &iface, k, dt)).unwrap_or([0.0; 3]);
                            f_act * dot3(sub3(vb, va), u)
                        }
                        "el_pmsm" | "el_induction" | "el_dc_motor" => {
                            ch(c, "mechanical power").map(|x| val(Some(x), k)).unwrap_or_else(|| {
                                val(ch(c, "electromagnetic torque"), k) * val(ch(c, "speed"), k)
                            })
                        }
                        "el_voice_coil" => {
                            ch(c, "mechanical power")
                                .map(|x| val(Some(x), k))
                                .unwrap_or_else(|| val(ch(c, "force"), k) * val(ch(c, "velocity"), k))
                        }
                        "el_solenoid" => val(ch(c, "force"), k) * val(ch(c, "velocity"), k),
                        "gas_cylinder" => {
                            let trq = val(ch(c, "indicated torque"), k) - val(ch(c, "friction torque"), k);
                            let omega = peer_of(i, "crank")
                                .or_else(|| peer_of(i, "shaft"))
                                .map(|(pi, _)| val(ch(&layout.comps[pi], "speed"), k))
                                .unwrap_or(0.0);
                            trq * omega
                        }
                        "gas_turbine" => val(ch(c, "power"), k),
                        "hyd_turbine" => {
                            val(ch(c, "torque"), k) * val(ch(c, "speed"), k) * (std::f64::consts::PI / 30.0)
                        }
                        "ref_turbine" => ch(c, "shaft power").map(|x| val(Some(x), k)).unwrap_or_else(|| {
                            val(ch(c, "torque"), k) * val(ch(c, "speed"), k) * (std::f64::consts::PI / 30.0)
                        }),
                        "hyd_cylinder" => {
                            ch(c, "hydraulic power")
                                .map(|x| val(Some(x), k))
                                .unwrap_or_else(|| val(ch(c, "hydraulic force"), k) * val(ch(c, "speed"), k))
                        }
                        "mag_motion_link" => {
                            let v = val(ch(c, "velocity"), k);
                            if ch(c, "torque z").is_some() && meta[i].shaft_wired {
                                let t_vec = [
                                    val(ch(c, "torque x"), k),
                                    val(ch(c, "torque y"), k),
                                    val(ch(c, "torque z"), k),
                                ];
                                dot3(t_vec, meta[i].axis) * v
                            } else {
                                val(ch(c, "force |F|"), k) * v
                            }
                        }
                        _ => 0.0,
                    });
                    p_abs[i] = -p;
                    p_src += p;
                }
                "load" => {
                    match c.kind.as_str() {
                        // Shaft-driven loads absorb positive mechanical power from the shaft.
                        "hyd_pump" => {
                            p_abs[i] =
                                val(ch(c, "torque"), k) * val(ch(c, "speed"), k) * (std::f64::consts::PI / 30.0);
                        }
                        "ref_compressor" | "ref_pump" => {
                            p_abs[i] = ch(c, "shaft power").map(|x| val(Some(x), k)).unwrap_or_else(|| {
                                val(ch(c, "torque"), k) * val(ch(c, "speed"), k) * (std::f64::consts::PI / 30.0)
                            });
                        }
                        "rom_shaft" => {
                            p_abs[i] = ch(c, "power")
                                .map(|x| val(Some(x), k))
                                .unwrap_or_else(|| val(ch(c, "load torque"), k) * val(ch(c, "speed"), k));
                        }
                        "gas_compressor" => {
                            p_abs[i] = val(ch(c, "power"), k);
                        }
                        _ => {
                            let p = match c.kind.as_str() {
                        "force" => {
                            if let Some((pi, iface)) = peer_of(i, "to") {
                                let is_moment = ch(c, "applied moment").is_some()
                                    || ch(c, "applied moment x").is_some()
                                    || ch(c, "applied moment y").is_some()
                                    || ch(c, "applied moment z").is_some()
                                    || ch(c, "applied moment x (body frame)").is_some();
                                let base = if is_moment { "applied moment" } else { "applied force" };
                                let sfx = if meta[i].local { " (body frame)" } else { "" };
                                let vec_local_or_world = if ch(c, &format!("{base} x{sfx}")).is_some()
                                    || ch(c, &format!("{base} y{sfx}")).is_some()
                                    || ch(c, &format!("{base} z{sfx}")).is_some()
                                    || ch(c, &format!("{base} x")).is_some()
                                    || ch(c, &format!("{base} y")).is_some()
                                    || ch(c, &format!("{base} z")).is_some()
                                {
                                    let get_ax = |ax: &str| {
                                        ch(c, &format!("{base} {ax}{sfx}"))
                                            .or_else(|| ch(c, &format!("{base} {ax}")))
                                            .map(|ci_ch| val(Some(ci_ch), k))
                                            .unwrap_or(0.0)
                                    };
                                    [get_ax("x"), get_ax("y"), get_ax("z")]
                                } else {
                                    let mag = val(ch(c, base), k);
                                    [mag * meta[i].dir[0], mag * meta[i].dir[1], mag * meta[i].dir[2]]
                                };
                                let q = comp_quat(pi, k);
                                let w_vec = if meta[i].local {
                                    q.map(|qq| rot_quat(qq, vec_local_or_world)).unwrap_or(vec_local_or_world)
                                } else {
                                    vec_local_or_world
                                };
                                let omega = comp_omega(pi, k);
                                if is_moment {
                                    dot3(w_vec, omega)
                                } else {
                                    let v_cm = comp_vel(pi, &iface, k, dt);
                                    let r_arm = if meta[i].local {
                                        q.map(|qq| rot_quat(qq, meta[i].point)).unwrap_or(meta[i].point)
                                    } else if let Some(pos_cm) = comp_pos(pi, k) {
                                        sub3(meta[i].point, pos_cm)
                                    } else {
                                        [0.0; 3]
                                    };
                                    let v_pt = add3(v_cm, cross3(omega, r_arm));
                                    dot3(w_vec, v_pt)
                                }
                            } else {
                                0.0
                            }
                        }
                        "pressure" => {
                            let f = [
                                val(ch(c, "resultant force x"), k),
                                val(ch(c, "resultant force y"), k),
                                val(ch(c, "resultant force z"), k),
                            ];
                            let v = peer_of(i, "surface")
                                .map(|(pi, iface)| comp_vel(pi, &iface, k, dt))
                                .unwrap_or([0.0; 3]);
                            dot3(f, v)
                        }
                                _ => 0.0,
                            };
                            p_abs[i] = -p;
                            p_src += p;
                        }
                    }
                    // work taken off the shaft by a driven machine leaves the mechanical system: negative source work
                    if matches!(c.kind.as_str(), "hyd_pump" | "ref_compressor" | "ref_pump" | "rom_shaft" | "gas_compressor")
                    {
                        p_src -= p_abs[i];
                    }
                }
                "vt_cam" => {
                    if !meta[i].shaft_wired {
                        let p = val(ch(c, "contact force"), k) * val(ch(c, "lift velocity"), k);
                        p_abs[i] = -p;
                        p_src += p;
                    }
                }
                "vt_actuator" => {
                    let v = peer_of(i, "valve").map(|(vi, _)| val(ch(&layout.comps[vi], "velocity"), k)).unwrap_or(0.0);
                    let p = val(ch(c, "force"), k) * v;
                    p_abs[i] = -p;
                    p_src += p;
                }
                "vt_spring" => {
                    let v = peer_of(i, "valve").map(|(vi, _)| val(ch(&layout.comps[vi], "velocity"), k)).unwrap_or(0.0);
                    p_abs[i] = val(ch(c, "force"), k) * v;
                    let d_m = val(ch(c, "compression"), k) * 1e-3;
                    let k_nm = par(c, "rate") * 1e3;
                    e_el += 0.5 * k_nm * d_m * d_m;
                    p_dis += par(c, "damping") * v * v;
                }
                "vt_valve" => {
                    p_abs[i] = meta[i].mass_kg * val(ch(c, "velocity"), k) * val(ch(c, "acceleration"), k);
                }
                _ => {}
            }
        }
        // the remainder (rigid body energies, which are not tracked per body) goes to the bodies
        let known: f64 = p_abs.iter().sum();
        if !sinks.is_empty() {
            let share = -known / sinks.len() as f64;
            for s in &sinks {
                p_abs[*s] += share;
            }
        }
        // power through the connections: subtree sums of the injected power (−absorbed)
        let mut sub: Vec<f64> = p_abs.iter().map(|x| -x).collect();
        let mut flow = vec![0.0f64; layout.links.len()];
        for &u in order.iter().rev() {
            if let Some((p, l, fwd)) = parent[u] {
                let s = sub[u];
                flow[l] = if fwd { -s } else { s };
                sub[p] += s;
            }
        }
        w_in += p_src * dt;
        e_diss += p_dis * dt;
        let fe_k = fe_strain.get(k).copied().unwrap_or(0.0);
        let e = energy.get(k).copied().unwrap_or([0.0; 4]);
        viz.energy.push([fin(e[0]), fin(e[1]), fin(e[2]), fin(e_el + fe_k), fin(w_in), fin(e_diss), fin(e[3])]);
        viz.fe_strain_energy.push(fin(fe_k));
        viz.connector_elastic_energy.push(fin(e_el));
        viz.power.push(p_abs.iter().map(|x| fin(*x)).collect());
        viz.flow.push(flow.iter().map(|x| fin(*x)).collect());
    }
    Some(viz)
}

/// Post-run mechanical energy closure and diagnostic channel augmentation.
///
/// 1. Augments each `energy_probe` component's `"total mechanical energy"` [J] to include FE elastic
///    strain energy, bushing elastic energy, and nonlinear force-table spring potential energy
///    (fixing the linear-spring-only live total).
/// 2. Appends `"FE strain energy"` [J], `"connector elastic energy"` [J], cumulative
///    `"source work"` [J], cumulative `"dissipated energy"` [J], and `"energy balance residual"` [J]
///    $= (E_{\text{tot}}(t) - E_{\text{tot}}(0)) - W_{\text{src}}(t) + E_{\text{diss}}(t)$
///    on every `energy_probe` component (or `"Energy"` when `res.mech` exists without a probe),
///    plus final-frame summary metrics so KPIs, CSV export, and MCP can assert mechanical energy
///    closure.
/// 3. Splits link constraint violations into `"max. translational constraint violation"` [m] and
///    `"max. rotational constraint violation"` [rad] from per-joint diagnostic channels (retaining
///    the legacy combined `"max. constraint violation"` channels for backward compatibility).
pub fn append_energy_balance_channels(project: &Project, res: &mut CaseResult) {
    let nt = res.sample_count();
    if nt == 0 {
        return;
    }

    // Aggregate per-joint translational [m] and rotational [rad] constraint violations
    let mut max_trans = vec![0.0f64; nt];
    let mut max_rot = vec![0.0f64; nt];
    let mut has_trans = false;
    let mut has_rot = false;
    for (ci, ch) in res.channels.iter().enumerate() {
        if ch.name == "translational constraint violation" {
            let series = res.channel_cow(ci);
            if series.len() == nt {
                has_trans = true;
                for k in 0..nt {
                    let v = series[k];
                    if v.is_finite() {
                        max_trans[k] = max_trans[k].max(v.abs());
                    }
                }
            }
        } else if ch.name == "rotational constraint violation" {
            let series = res.channel_cow(ci);
            if series.len() == nt {
                has_rot = true;
                for k in 0..nt {
                    let v = series[k];
                    if v.is_finite() {
                        max_rot[k] = max_rot[k].max(v.abs());
                    }
                }
            }
        }
    }

    let fe_strain: Vec<f64> = if let Some(mv) = &res.mech
        && mv.fe_strain_energy.len() == nt
    {
        mv.fe_strain_energy.iter().map(|&x| x as f64).collect()
    } else {
        compute_fe_strain_energy(project, res)
    };
    let conn_el_mech: Vec<f64> = if let Some(mv) = &res.mech
        && mv.connector_elastic_energy.len() == nt
    {
        mv.connector_elastic_energy.iter().map(|&x| x as f64).collect()
    } else {
        vec![0.0; nt]
    };
    let source_work: Vec<f64> = if let Some(mv) = &res.mech
        && mv.energy.len() == nt
    {
        mv.energy.iter().map(|e| e[4] as f64).collect()
    } else {
        vec![0.0; nt]
    };
    let dissipated: Vec<f64> = if let Some(mv) = &res.mech
        && mv.energy.len() == nt
    {
        mv.energy.iter().map(|e| e[5] as f64).collect()
    } else {
        vec![0.0; nt]
    };

    let probes: Vec<String> = project
        .components
        .iter()
        .filter(|c| c.kind == "energy_probe")
        .map(|c| c.name.clone())
        .collect();

    let mut targets = probes.clone();
    if targets.is_empty() && res.mech.is_some() {
        targets.push("Energy".to_string());
    }

    let has_ch = |res: &CaseResult, comp: &str, name: &str| {
        res.channels.iter().any(|c| c.comp == comp && c.name == name)
    };
    let find_ch = |res: &CaseResult, comp: &str, name: &str| {
        res.channels.iter().position(|c| c.comp == comp && c.name == name)
    };
    if res.data.len() < res.channels.len() {
        res.data.resize_with(res.channels.len(), Vec::new);
    }

    for target in &targets {
        // Compute effective connector elastic energy (never below Chrono's linear spring energy)
        let lin_el: Vec<f64> = find_ch(res, target, "elastic energy (springs)")
            .map(|i| res.channel_cow(i).into_owned())
            .filter(|v| v.len() == nt)
            .unwrap_or_else(|| vec![0.0; nt]);
        let connector_el: Vec<f64> =
            (0..nt).map(|k| conn_el_mech[k].max(lin_el[k])).collect();

        // Reconstruct true total mechanical energy = KE_bodies + KE_shafts + PE_gravity + connector_el + fe_strain
        let ke_b: Vec<f64> = find_ch(res, target, "kinetic energy (bodies)")
            .map(|i| res.channel_cow(i).into_owned())
            .filter(|v| v.len() == nt)
            .unwrap_or_else(|| {
                res.mech
                    .as_ref()
                    .filter(|mv| mv.energy.len() == nt)
                    .map(|mv| mv.energy.iter().map(|e| e[0] as f64).collect())
                    .unwrap_or_else(|| vec![0.0; nt])
            });
        let ke_s: Vec<f64> = find_ch(res, target, "kinetic energy (shafts)")
            .map(|i| res.channel_cow(i).into_owned())
            .filter(|v| v.len() == nt)
            .unwrap_or_else(|| {
                res.mech
                    .as_ref()
                    .filter(|mv| mv.energy.len() == nt)
                    .map(|mv| mv.energy.iter().map(|e| e[1] as f64).collect())
                    .unwrap_or_else(|| vec![0.0; nt])
            });
        let pe_g: Vec<f64> = find_ch(res, target, "potential energy (gravity)")
            .map(|i| res.channel_cow(i).into_owned())
            .filter(|v| v.len() == nt)
            .unwrap_or_else(|| {
                res.mech
                    .as_ref()
                    .filter(|mv| mv.energy.len() == nt)
                    .map(|mv| mv.energy.iter().map(|e| e[2] as f64).collect())
                    .unwrap_or_else(|| vec![0.0; nt])
            });

        let total_mech: Vec<f64> =
            (0..nt).map(|k| ke_b[k] + ke_s[k] + pe_g[k] + connector_el[k] + fe_strain[k]).collect();
        let e0 = total_mech[0];
        let balance_residual: Vec<f64> =
            (0..nt).map(|k| (total_mech[k] - e0) - source_work[k] + dissipated[k]).collect();

        // Update live "total mechanical energy" in place when present in res.data, else append it
        if let Some(ti) = find_ch(res, target, "total mechanical energy") {
            if let Some(slot) = res.data.get_mut(ti)
                && slot.len() == nt
            {
                *slot = total_mech.clone();
            }
        } else {
            res.channels.push(ChannelMeta {
                comp: target.clone(),
                name: "total mechanical energy".into(),
                unit: "J".into(),
            });
            res.data.push(total_mech.clone());
        }

        let extra: [(&str, &str, Vec<f64>); 5] = [
            ("FE strain energy", "J", fe_strain.clone()),
            ("connector elastic energy", "J", connector_el.clone()),
            ("source work", "J", source_work.clone()),
            ("dissipated energy", "J", dissipated.clone()),
            ("energy balance residual", "J", balance_residual.clone()),
        ];
        for (cname, unit, vals) in extra {
            if !has_ch(res, target, cname) {
                res.channels.push(ChannelMeta { comp: target.clone(), name: cname.into(), unit: unit.into() });
                res.data.push(vals);
            }
        }
        if has_trans && !has_ch(res, target, "max. translational constraint violation") {
            res.channels.push(ChannelMeta {
                comp: target.clone(),
                name: "max. translational constraint violation".into(),
                unit: "m".into(),
            });
            res.data.push(max_trans.clone());
        }
        if has_rot && !has_ch(res, target, "max. rotational constraint violation") {
            res.channels.push(ChannelMeta {
                comp: target.clone(),
                name: "max. rotational constraint violation".into(),
                unit: "rad".into(),
            });
            res.data.push(max_rot.clone());
        }

        // Scalar energy-closure and violation summary metrics for KPIs / CSV / MCP
        let last = nt - 1;
        res.metrics.push((target.clone(), "final FE strain energy".into(), fe_strain[last], "J".into()));
        res.metrics.push((target.clone(), "final connector elastic energy".into(), connector_el[last], "J".into()));
        res.metrics.push((target.clone(), "cumulative source work".into(), source_work[last], "J".into()));
        res.metrics.push((target.clone(), "cumulative dissipated energy".into(), dissipated[last], "J".into()));
        res.metrics.push((target.clone(), "energy balance residual".into(), balance_residual[last], "J".into()));
        if has_trans {
            let pk = max_trans.iter().copied().fold(0.0f64, f64::max);
            res.metrics.push((target.clone(), "max. translational constraint violation".into(), pk, "m".into()));
        }
        if has_rot {
            let pk = max_rot.iter().copied().fold(0.0f64, f64::max);
            res.metrics.push((target.clone(), "max. rotational constraint violation".into(), pk, "rad".into()));
        }
    }

    // Also attach split constraint violations to any Solver component carrying "max. constraint violation"
    let solver_comps: Vec<String> = res
        .channels
        .iter()
        .filter(|c| c.name == "max. constraint violation")
        .map(|c| c.comp.clone())
        .collect();
    for sc in solver_comps {
        if has_trans && !has_ch(res, &sc, "max. translational constraint violation") {
            res.channels.push(ChannelMeta {
                comp: sc.clone(),
                name: "max. translational constraint violation".into(),
                unit: "m".into(),
            });
            res.data.push(max_trans.clone());
        }
        if has_rot && !has_ch(res, &sc, "max. rotational constraint violation") {
            res.channels.push(ChannelMeta {
                comp: sc.clone(),
                name: "max. rotational constraint violation".into(),
                unit: "rad".into(),
            });
            res.data.push(max_rot.clone());
        }
    }
}

/// Tooth counts of gears. A gear component either gives no tooth counts (0 = unspecified: the
/// radii or the ratio are used as given and the viewer picks a drawing count) or gives the counts
/// of both gears, which then fix the geometry through one module m = 2 r / z:
///
/// * pitch radii of a pair (3D gear, elastic gear, toothed belt): the first radius is kept and the
///   second follows, r_b = m z_b / 2 = r_a z_b / z_a, so the transmission ratio is z_b / z_a;
/// * speed ratio of an ideal 1D gear: ω_out / ω_in = ∓ z_in / z_out (the sign of the `ratio`
///   attribute is kept: negative = external pair, positive = internal pair or belt);
/// * ordinary ratio of a planetary set (Willis): t0 = ω_sun / ω_ring = −z_ring / z_sun.
pub mod teeth {
    /// Smallest and largest tooth count the viewer draws for a gear without a given count.
    pub const DRAW_MIN: u32 = 8;
    pub const DRAW_MAX: u32 = 200;
    /// Tooth count of the smaller gear when none is given.
    pub const DRAW_DEFAULT: u32 = 20;

    fn counts(za: i64, zb: i64) -> Result<Option<(f64, f64)>, String> {
        if za < 0 || zb < 0 {
            return Err("the number of teeth cannot be negative".into());
        }
        match (za, zb) {
            (0, 0) => Ok(None),
            (0, _) | (_, 0) => {
                Err("give the number of teeth of both gears (or leave both at 0 to use the radii / ratio)".into())
            }
            (a, b) => Ok(Some((a as f64, b as f64))),
        }
    }

    /// Pitch radii [m] of a gear pair or toothed-belt pulleys: radii as given for 0 / 0 teeth,
    /// otherwise `ra` and r_b = ra z_b / z_a (the common module is 2 ra / z_a).
    pub fn pair_radii(ra: f64, rb: f64, za: i64, zb: i64) -> Result<[f64; 2], String> {
        Ok(match counts(za, zb)? {
            None => [ra, rb],
            Some((a, b)) => [ra, ra * b / a],
        })
    }

    /// Speed ratio ω_out / ω_in of an ideal 1D gear: `ratio` as given for 0 / 0 teeth, otherwise
    /// ±z_in / z_out with the sign of `ratio` (negative, the default, for an external pair).
    pub fn speed_ratio(ratio: f64, z_in: i64, z_out: i64) -> Result<f64, String> {
        Ok(match counts(z_in, z_out)? {
            None => ratio,
            Some((a, b)) => (if ratio > 0.0 { 1.0 } else { -1.0 }) * a / b,
        })
    }

    /// Ordinary ratio t0 = ω_sun / ω_ring (carrier held) of a planetary set: `t0` as given for
    /// 0 / 0 teeth, otherwise −z_ring / z_sun.
    pub fn willis_t0(t0: f64, z_sun: i64, z_ring: i64) -> Result<f64, String> {
        Ok(match counts(z_sun, z_ring)? {
            None => t0,
            Some((s, r)) => -r / s,
        })
    }

    /// Tooth counts used to draw a pair with pitch radii (ra, rb): the given counts, or a common
    /// module chosen so that the smaller gear has `DRAW_DEFAULT` teeth.
    pub fn draw_counts(ra: f64, rb: f64, za: i64, zb: i64) -> [u32; 2] {
        if za > 0 && zb > 0 {
            return [za as u32, zb as u32];
        }
        let small = ra.abs().min(rb.abs()).max(1e-12);
        let z =
            |r: f64| ((DRAW_DEFAULT as f64) * r.abs() / small).round().clamp(DRAW_MIN as f64, DRAW_MAX as f64) as u32;
        [z(ra), z(rb)]
    }

    /// Returns `true` when a gear component should use legacy sizing (`"Pitch radii"`, `"Ratio"`,
    /// `"Ordinary ratio t0"`, or `"Pitch radius"`) rather than physical `"Module & teeth"`.
    ///
    /// Rules (100% backward compatible with existing demos, tests, and saved models):
    /// 1. Explicit `"sizing"` choice always wins.
    /// 2. Without `"sizing"`, if positive `"module_mm"` AND all required `tooth_keys` (positive)
    ///    are explicitly set in `comp.params`, physical `"Module & teeth"` sizing is used.
    /// 3. Otherwise, if any legacy key (`ra`/`rb`/`ratio`/`t0`/`radius`) is present in
    ///    `comp.params`, legacy sizing is used.
    /// 4. Otherwise (fresh default component), physical `"Module & teeth"` sizing is used.
    pub fn gear_uses_legacy_sizing(
        comp: &crate::model::Component,
        legacy_choice: &str,
        legacy_keys: &[&str],
        tooth_keys: &[&str],
    ) -> bool {
        if let Some(crate::model::Value::Choice(s)) = comp.params.get("sizing") {
            return s == legacy_choice;
        }
        let has_pos = |k: &str| match comp.params.get(k) {
            Some(crate::model::Value::Num(x)) => *x > 0.0,
            Some(crate::model::Value::Int(i)) => *i > 0,
            Some(crate::model::Value::Param(_)) => true,
            _ => false,
        };
        let has_pos_module = has_pos("module_mm");
        let has_pos_teeth = !tooth_keys.is_empty() && tooth_keys.iter().all(|k| has_pos(k));
        if has_pos_module && (tooth_keys.is_empty() || has_pos_teeth) {
            return false;
        }
        if legacy_keys.iter().any(|k| comp.params.contains_key(*k)) {
            return true;
        }
        false
    }

    /// Returns `val` only for pre-overhaul components that did not store an explicit `"sizing"`
    /// choice, so default tooth counts inserted by `Project::add` never override an explicit
    /// `"Ratio"`, `"Ordinary ratio t0"`, `"Pitch radii"`, or `"Pitch radius"` sizing mode.
    pub fn legacy_explicit_teeth(comp: &crate::model::Component, key: &str, val: i64) -> i64 {
        if !comp.params.contains_key("sizing") && comp.params.contains_key(key) { val } else { 0 }
    }

    /// Resolves the effective cylindrical [`crate::gears::involute::ToothForm`] of a gear component,
    /// preserving non-zero helix angles on legacy models that did not specify `"tooth_form"`.
    pub fn gear_effective_tooth_form(
        comp: &crate::model::Component,
        beta_deg: f64,
    ) -> crate::gears::involute::ToothForm {
        use crate::gears::involute::ToothForm;
        match comp.params.get("tooth_form") {
            Some(crate::model::Value::Choice(s)) | Some(crate::model::Value::Text(s)) => match s.as_str() {
                "Helical" => ToothForm::Helical,
                "Herringbone" => ToothForm::Herringbone,
                _ => ToothForm::Spur,
            },
            _ => {
                if beta_deg.abs() > 1e-9 {
                    ToothForm::Helical
                } else {
                    ToothForm::Spur
                }
            }
        }
    }
}

/// Mechanical joint and drivetrain glyphs of the 3D animation viewer: pure geometry (world-space
/// polylines) of revolute / prismatic / spherical / cylindrical / universal / fixed joints, rotary
/// and linear motors, gear pairs (toothed outlines on the pitch circles) and belt pulleys (belt
/// path wrapped around both pulleys with moving tick marks), rotational spring-dampers (a clock spring wound by the
/// relative rotation), bushings (rubber struts between two sleeves, stretched by the relative offset) and screws
/// (threaded rod with a nut that advances with the relative translation). The viewer supplies the current
/// positions of the anchor points on the two bodies and the rotation of each body about the joint
/// axis since the reference pose (`twist_about`), and draws the polylines by tone.
pub mod glyph {
    use crate::math::{v3_add as add, v3_cross as cross, v3_dot as dot, v3_scale as mul, v3_sub as sub};
    use serde::{Deserialize, Serialize};
    use std::f64::consts::{PI, TAU};

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
    pub enum GlyphKind {
        Revolute,
        Prismatic,
        Spherical,
        Cylindrical,
        Universal,
        Fixed,
        MotorRot,
        MotorLin,
        Gear,
        Pulley,
        /// rotational spring-damper: a clock spring wound about the axis
        Rsda,
        /// bushing: a rubber sleeve between an outer and an inner sleeve
        Bushing,
        /// screw: a threaded rod with a nut
        Screw,
        /// rack and pinion: pinion pitch circle & involute profile with mating rack pitch line
        RackPinion,
    }

    impl GlyphKind {
        /// Glyph of a component kind (None: the kind is drawn as a plain joint dot).
        pub fn of(kind: &str) -> Option<GlyphKind> {
            Some(match kind {
                "revolute" => GlyphKind::Revolute,
                "prismatic" => GlyphKind::Prismatic,
                "spherical" => GlyphKind::Spherical,
                "cylindrical" => GlyphKind::Cylindrical,
                "universal" => GlyphKind::Universal,
                "fixed_joint" => GlyphKind::Fixed,
                "motor_rot" => GlyphKind::MotorRot,
                "motor_lin" => GlyphKind::MotorLin,
                "gear_3d" => GlyphKind::Gear,
                "pulley" => GlyphKind::Pulley,
                "rsda" => GlyphKind::Rsda,
                "bushing" => GlyphKind::Bushing,
                "screw" => GlyphKind::Screw,
                "rack_pinion" => GlyphKind::RackPinion,
                _ => return None,
            })
        }
    }

    /// What the viewer needs to draw a joint or drivetrain component (stored in the visuals).
    #[derive(Clone, Copy, Debug, Serialize, Deserialize)]
    pub struct Glyph {
        pub kind: GlyphKind,
        /// joint / shaft axis: absolute at the reference pose, or in the frame of the first anchor's
        /// body when `body_frame` (gears and pulleys)
        pub axis: [f64; 3],
        pub body_frame: bool,
        /// pitch radii of a gear pair or pulleys [m] (for `RackPinion`: `[r_pinion, rack_length]`)
        pub r: [f64; 2],
        /// tooth counts (0: not given, see `teeth::draw_counts`)
        pub teeth: [u32; 2],
        /// internal (epicyclic) gear: the second gear is a ring around the first
        pub internal: bool,
        /// thread pitch of a screw (advance per turn) [m]
        #[serde(default)]
        pub pitch: f64,
        /// normal pressure angle [deg] (0 falls back to 20 deg)
        #[serde(default)]
        pub pressure_angle_deg: f64,
        /// reference helix angle [deg] (0 = spur)
        #[serde(default)]
        pub helix_angle_deg: f64,
        /// face width [m] (0 = derive from pitch radius)
        #[serde(default)]
        pub face_width: f64,
        /// profile shift coefficients `[x1, x2]` [-]
        #[serde(default)]
        pub profile_shift: [f64; 2],
        /// circumferential pitch-circle backlash [m]
        #[serde(default)]
        pub backlash: f64,
        /// double-helical herringbone tooth form
        #[serde(default)]
        pub herringbone: bool,
        /// rack translation direction in world/reference frame (for `RackPinion` glyphs so the pitch line stays fixed during stroke)
        #[serde(default)]
        pub rack_dir: [f64; 3],
    }

    impl Glyph {
        /// Joint or motor at a point with an axis (absolute at the reference pose).
        pub fn joint(kind: GlyphKind, axis: [f64; 3]) -> Glyph {
            Glyph {
                kind,
                axis,
                body_frame: false,
                r: [0.0; 2],
                teeth: [0; 2],
                internal: false,
                pitch: 0.0,
                pressure_angle_deg: 0.0,
                helix_angle_deg: 0.0,
                face_width: 0.0,
                profile_shift: [0.0; 2],
                backlash: 0.0,
                herringbone: false,
                rack_dir: [0.0; 3],
            }
        }
        /// Screw with the thread pitch `pitch` [m per turn] about an axis (absolute at the reference pose).
        pub fn screw(axis: [f64; 3], pitch: f64) -> Glyph {
            Glyph { pitch, ..Glyph::joint(GlyphKind::Screw, axis) }
        }
        /// Gear pair or pulleys on the two bodies' origins; `axis` in the frame of the first body.
        pub fn coupling(kind: GlyphKind, axis: [f64; 3], r: [f64; 2], teeth: [u32; 2], internal: bool) -> Glyph {
            Glyph {
                kind,
                axis,
                body_frame: true,
                r,
                teeth,
                internal,
                pitch: 0.0,
                pressure_angle_deg: 20.0,
                helix_angle_deg: 0.0,
                face_width: 0.0,
                profile_shift: [0.0; 2],
                backlash: 0.0,
                herringbone: false,
                rack_dir: [0.0; 3],
            }
        }
        /// Detailed gear pair overlay carrying physical macro- and micro-geometry.
        #[allow(clippy::too_many_arguments)]
        pub fn gear_detailed(
            axis: [f64; 3],
            r: [f64; 2],
            teeth: [u32; 2],
            internal: bool,
            pressure_angle_deg: f64,
            helix_angle_deg: f64,
            face_width: f64,
            profile_shift: [f64; 2],
            backlash: f64,
            herringbone: bool,
        ) -> Glyph {
            Glyph {
                kind: GlyphKind::Gear,
                axis,
                body_frame: true,
                r,
                teeth,
                internal,
                pitch: 0.0,
                pressure_angle_deg,
                helix_angle_deg,
                face_width,
                profile_shift,
                backlash,
                herringbone,
                rack_dir: [0.0; 3],
            }
        }
        /// Rack-and-pinion overlay: `r = [r_pinion, rack_length]`, `teeth = [teeth_pinion, 0]`,
        /// `axis` = pinion axis in the pinion body's local frame.
        #[allow(clippy::too_many_arguments)]
        pub fn rack_pinion(
            axis: [f64; 3],
            r_pinion: f64,
            rack_length: f64,
            teeth_pinion: u32,
            pressure_angle_deg: f64,
            helix_angle_deg: f64,
            face_width: f64,
            profile_shift: f64,
            backlash: f64,
        ) -> Glyph {
            Glyph {
                kind: GlyphKind::RackPinion,
                axis,
                body_frame: true,
                r: [r_pinion, rack_length],
                teeth: [teeth_pinion, 0],
                internal: false,
                pitch: 0.0,
                pressure_angle_deg,
                helix_angle_deg,
                face_width,
                profile_shift: [profile_shift, 0.0],
                backlash,
                herringbone: false,
                rack_dir: [0.0; 3],
            }
        }
        /// Sets the fixed rack translation direction so the rack pitch-line overlay stays aligned
        /// across arbitrary rack strokes.
        pub fn with_rack_dir(mut self, rack_dir: [f64; 3]) -> Self {
            self.rack_dir = rack_dir;
            self
        }
    }

    /// Role of a polyline (the viewer picks its color and width).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Tone {
        /// stationary part (housing, guide)
        Housing,
        /// part that moves with the first body (rotor, slider, gear teeth, spokes)
        Moving,
        /// axis pin and similar construction lines
        Pin,
        /// belt
        Belt,
        /// belt tick marks (move with the belt); the rubber of a bushing
        Tick,
    }

    #[derive(Clone, Debug)]
    pub struct Poly {
        pub pts: Vec<[f64; 3]>,
        pub tone: Tone,
    }

    /// An anchor point on one of the two connected bodies: current world position and rotation of
    /// the body about the axis since the reference pose [rad].
    #[derive(Clone, Copy, Debug, Default)]
    pub struct Side {
        pub pos: [f64; 3],
        pub phase: f64,
    }

    type Frame = ([f64; 3], [f64; 3], [f64; 3]);

    fn unit(a: [f64; 3]) -> [f64; 3] {
        let l = dot(a, a).sqrt();
        if l < 1e-12 { [0.0, 0.0, 1.0] } else { mul(a, 1.0 / l) }
    }

    /// Right-handed frame (u, v, w) with w along the axis.
    fn frame(axis: [f64; 3]) -> Frame {
        let w = unit(axis);
        let h = if w[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
        let u = unit(cross(h, w));
        (u, cross(w, u), w)
    }

    /// Point at angle `a` and radius `r` in the plane through `c` spanned by (u, v), offset `z` along w.
    fn at(c: [f64; 3], f: &Frame, r: f64, a: f64, z: f64) -> [f64; 3] {
        add(c, add(add(mul(f.0, r * a.cos()), mul(f.1, r * a.sin())), mul(f.2, z)))
    }

    fn arc(c: [f64; 3], f: &Frame, r: f64, a0: f64, a1: f64, z: f64, n: usize) -> Vec<[f64; 3]> {
        (0..=n).map(|i| at(c, f, r, a0 + (a1 - a0) * i as f64 / n as f64, z)).collect()
    }

    /// Rotation of `q_rel` (the body's rotation since the reference, [w, x, y, z]) about `axis`
    /// (swing-twist decomposition), in (−π, π].
    pub fn twist_about(q_rel: [f64; 4], axis: [f64; 3]) -> f64 {
        let w = unit(axis);
        let s = q_rel[1] * w[0] + q_rel[2] * w[1] + q_rel[3] * w[2];
        let mut t = 2.0 * s.atan2(q_rel[0]);
        while t > PI {
            t -= TAU;
        }
        while t <= -PI {
            t += TAU;
        }
        t
    }

    /// Wireframe box centered at `c` with half sizes `h` along the frame axes.
    fn wire_box(c: [f64; 3], f: &Frame, h: [f64; 3], tone: Tone, out: &mut Vec<Poly>) {
        let p = |a: f64, b: f64, d: f64| add(c, add(add(mul(f.0, a * h[0]), mul(f.1, b * h[1])), mul(f.2, d * h[2])));
        for d in [-1.0, 1.0] {
            out.push(Poly {
                pts: vec![p(-1.0, -1.0, d), p(1.0, -1.0, d), p(1.0, 1.0, d), p(-1.0, 1.0, d), p(-1.0, -1.0, d)],
                tone,
            });
        }
        for (a, b) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            out.push(Poly { pts: vec![p(a, b, -1.0), p(a, b, 1.0)], tone });
        }
    }

    /// Wireframe cylinder along the axis from z0 to z1.
    fn wire_cyl(c: [f64; 3], f: &Frame, r: f64, z0: f64, z1: f64, tone: Tone, out: &mut Vec<Poly>) {
        for z in [z0, z1] {
            out.push(Poly { pts: arc(c, f, r, 0.0, TAU, z, 24), tone });
        }
        for k in 0..4 {
            let a = k as f64 * PI * 0.5;
            out.push(Poly { pts: vec![at(c, f, r, a, z0), at(c, f, r, a, z1)], tone });
        }
    }

    /// Radial spokes of a rotor / pulley, the first at angle `phase`.
    fn spokes(c: [f64; 3], f: &Frame, r: f64, phase: f64, z: f64, n: usize, tone: Tone, out: &mut Vec<Poly>) {
        for k in 0..n {
            let a = phase + TAU * k as f64 / n as f64;
            out.push(Poly { pts: vec![at(c, f, 0.0, 0.0, z), at(c, f, r, a, z)], tone });
        }
    }

    /// Glyph of a joint or motor. `axis` is the current world axis, `size` the glyph radius [m]
    /// (about 5 % of the model size), `a` / `b` the anchors on the first / second connected body.
    /// Joints: `a` is the moving side, `b` the guide / housing.
    pub fn joint(g: &Glyph, axis: [f64; 3], size: f64, a: Side, b: Side) -> Vec<Poly> {
        let f = frame(axis);
        let s = size;
        let mut out = vec![];
        let rel = a.phase - b.phase;
        // translation of the moving side relative to the guide along the axis
        let slide = dot(sub(a.pos, b.pos), f.2);
        match g.kind {
            GlyphKind::Revolute => {
                let c = b.pos;
                wire_cyl(c, &f, s, -0.3 * s, 0.3 * s, Tone::Housing, &mut out);
                out.push(Poly {
                    pts: vec![at(c, &f, 0.0, 0.0, -1.6 * s), at(c, &f, 0.0, 0.0, 1.6 * s)],
                    tone: Tone::Pin,
                });
                // marker of the moving body: radial tick on the front face
                out.push(Poly {
                    pts: vec![at(c, &f, 0.0, 0.0, 0.3 * s), at(c, &f, 1.15 * s, rel, 0.3 * s)],
                    tone: Tone::Moving,
                });
            }
            GlyphKind::Cylindrical => {
                let ext = (2.0 * s).max(slide.abs() + s);
                out.push(Poly {
                    pts: vec![at(b.pos, &f, 0.0, 0.0, -ext), at(b.pos, &f, 0.0, 0.0, ext)],
                    tone: Tone::Pin,
                });
                let c = add(b.pos, mul(f.2, slide));
                wire_cyl(c, &f, 0.8 * s, -0.4 * s, 0.4 * s, Tone::Housing, &mut out);
                out.push(Poly { pts: vec![c, at(c, &f, 1.1 * s, rel, 0.4 * s)], tone: Tone::Moving });
            }
            GlyphKind::Prismatic => {
                let ext = (2.0 * s).max(slide.abs() + 1.2 * s);
                wire_box(b.pos, &f, [0.35 * s, 0.35 * s, ext], Tone::Housing, &mut out);
                let c = add(b.pos, mul(f.2, slide));
                wire_box(c, &f, [0.7 * s, 0.7 * s, 0.6 * s], Tone::Moving, &mut out);
            }
            GlyphKind::Spherical => {
                let c = b.pos;
                for k in 0..3 {
                    let ff = match k {
                        0 => f,
                        1 => (f.1, f.2, f.0),
                        _ => (f.2, f.0, f.1),
                    };
                    out.push(Poly { pts: arc(c, &ff, 0.8 * s, 0.0, TAU, 0.0, 24), tone: Tone::Housing });
                }
            }
            GlyphKind::Universal => {
                let c = b.pos;
                out.push(Poly { pts: arc(c, &f, 0.9 * s, 0.0, TAU, 0.0, 24), tone: Tone::Housing });
                let ff = (f.1, f.2, f.0);
                out.push(Poly { pts: arc(c, &ff, 0.9 * s, 0.0, TAU, 0.0, 24), tone: Tone::Housing });
                out.push(Poly {
                    pts: vec![at(c, &f, 0.0, 0.0, -1.5 * s), at(c, &f, 0.0, 0.0, 1.5 * s)],
                    tone: Tone::Pin,
                });
            }
            GlyphKind::Fixed => {
                let c = b.pos;
                wire_box(c, &f, [0.5 * s, 0.5 * s, 0.5 * s], Tone::Housing, &mut out);
                out.push(Poly {
                    pts: vec![at(c, &f, 0.0, 0.0, -0.9 * s), at(c, &f, 0.0, 0.0, 0.9 * s)],
                    tone: Tone::Pin,
                });
            }
            GlyphKind::MotorRot => {
                let c = b.pos;
                // stator housing, shaft stub and rotor disc with spokes turning with the rotor body
                wire_cyl(c, &f, s, -s, 0.4 * s, Tone::Housing, &mut out);
                let cr = add(c, mul(f.2, 0.4 * s));
                out.push(Poly { pts: vec![cr, at(cr, &f, 0.0, 0.0, 0.9 * s)], tone: Tone::Pin });
                out.push(Poly { pts: arc(cr, &f, 0.65 * s, 0.0, TAU, 0.0, 20), tone: Tone::Moving });
                spokes(cr, &f, 0.65 * s, rel, 0.0, 3, Tone::Moving, &mut out);
                out.push(Poly {
                    pts: vec![at(cr, &f, 0.65 * s, rel, 0.0), at(cr, &f, s, rel, 0.0)],
                    tone: Tone::Moving,
                });
            }
            GlyphKind::MotorLin => {
                let c = b.pos;
                wire_cyl(c, &f, 0.7 * s, -1.4 * s, 0.4 * s, Tone::Housing, &mut out);
                // rod and piston follow the slider; the rod starts inside the housing
                let tip = add(b.pos, mul(f.2, slide));
                out.push(Poly {
                    pts: vec![at(c, &f, 0.0, 0.0, -0.4 * s), add(tip, mul(f.2, 0.4 * s))],
                    tone: Tone::Moving,
                });
                wire_box(tip, &f, [0.5 * s, 0.5 * s, 0.15 * s], Tone::Moving, &mut out);
            }
            GlyphKind::Rsda => {
                let c = b.pos;
                // drum (the guide side) with the spiral spring inside: the outer end is fixed to the drum, the inner end
                // to the hub of the moving body, so the spring winds by the relative rotation
                let (r_out, r_in) = (0.9 * s, 0.18 * s);
                for z in [-0.25 * s, 0.25 * s] {
                    out.push(Poly { pts: arc(c, &f, s, 0.0, TAU, z, 28), tone: Tone::Housing });
                }
                for k in 0..4 {
                    let a0 = b.phase + k as f64 * PI * 0.5;
                    out.push(Poly {
                        pts: vec![at(c, &f, s, a0, -0.25 * s), at(c, &f, s, a0, 0.25 * s)],
                        tone: Tone::Housing,
                    });
                }
                out.push(Poly {
                    pts: vec![at(c, &f, 0.0, 0.0, -0.6 * s), at(c, &f, 0.0, 0.0, 0.6 * s)],
                    tone: Tone::Pin,
                });
                out.push(Poly { pts: spiral(c, &f, r_out, r_in, b.phase, rel), tone: Tone::Moving });
                // hub and its radial marker (turn with the moving body)
                let a_in = b.phase + SPIRAL_TURNS * TAU + rel;
                out.push(Poly { pts: arc(c, &f, r_in, 0.0, TAU, 0.0, 16), tone: Tone::Moving });
                out.push(Poly {
                    pts: vec![at(c, &f, 0.0, 0.0, 0.0), at(c, &f, 1.15 * s, a_in, 0.0)],
                    tone: Tone::Moving,
                });
                // tab of the outer end on the drum
                out.push(Poly {
                    pts: vec![at(c, &f, r_out, b.phase, 0.0), at(c, &f, s, b.phase, 0.0)],
                    tone: Tone::Housing,
                });
            }
            GlyphKind::Bushing => {
                let c = b.pos;
                let (r_o, r_i, h_o, h_i) = (0.95 * s, 0.45 * s, 0.5 * s, 0.7 * s);
                let ci = bushing_center(&f, s, a.pos, b.pos);
                wire_cyl(c, &f, r_o, -h_o, h_o, Tone::Housing, &mut out);
                wire_cyl(ci, &f, r_i, -h_i, h_i, Tone::Moving, &mut out);
                // rubber: struts between the sleeves at three sections, stretched and swirled by the deflection and twist
                for k in 0..12 {
                    let ang = TAU * k as f64 / 12.0;
                    for z in [-0.8 * h_o, 0.0, 0.8 * h_o] {
                        out.push(Poly {
                            pts: vec![at(c, &f, r_o, ang, z), at(ci, &f, r_i, ang + rel, z)],
                            tone: Tone::Tick,
                        });
                    }
                }
            }
            GlyphKind::Screw => {
                let c = b.pos;
                let r_rod = 0.35 * s;
                let ext = (2.2 * s).max(slide.abs() + s);
                // threaded rod fixed to the guide side: the thread is a helix of the (drawn) pitch
                let turns = if g.pitch > 1e-12 { (2.0 * ext / g.pitch).clamp(4.0, 16.0) } else { 8.0 };
                let n = (turns * 10.0).round() as usize;
                let thread: Vec<[f64; 3]> = (0..=n)
                    .map(|i| {
                        let t = i as f64 / n as f64;
                        at(c, &f, r_rod, TAU * turns * t + b.phase, -ext + 2.0 * ext * t)
                    })
                    .collect();
                out.push(Poly { pts: thread, tone: Tone::Housing });
                out.push(Poly { pts: vec![at(c, &f, 0.0, 0.0, -ext), at(c, &f, 0.0, 0.0, ext)], tone: Tone::Pin });
                // hexagonal nut on the moving body: it advances along the rod and turns with the relative rotation
                let cn = add(c, mul(f.2, slide));
                for z in [-0.25 * s, 0.25 * s] {
                    out.push(Poly {
                        pts: (0..=6).map(|i| at(cn, &f, 0.9 * s, rel + TAU * i as f64 / 6.0, z)).collect(),
                        tone: Tone::Moving,
                    });
                }
                for i in 0..6 {
                    let ang = rel + TAU * i as f64 / 6.0;
                    out.push(Poly {
                        pts: vec![at(cn, &f, 0.9 * s, ang, -0.25 * s), at(cn, &f, 0.9 * s, ang, 0.25 * s)],
                        tone: Tone::Moving,
                    });
                }
                out.push(Poly {
                    pts: vec![at(cn, &f, 0.0, 0.0, 0.25 * s), at(cn, &f, 1.2 * s, rel, 0.25 * s)],
                    tone: Tone::Moving,
                });
            }
            GlyphKind::Gear | GlyphKind::Pulley | GlyphKind::RackPinion => {}
        }
        out
    }

    /// Turns of the spiral spring of a clock-spring glyph.
    const SPIRAL_TURNS: f64 = 3.0;

    /// Spiral of the radius `r0` at the angle `a0` (the fixed outer end) winding inward to the radius `r1` over
    /// [`SPIRAL_TURNS`] turns; the inner end is turned by `twist` further than in the relaxed shape, distributed over the
    /// spiral in proportion to the length along it (the spring winds up by the relative rotation).
    fn spiral(c: [f64; 3], f: &Frame, r0: f64, r1: f64, a0: f64, twist: f64) -> Vec<[f64; 3]> {
        let n = 72;
        (0..=n)
            .map(|i| {
                let t = i as f64 / n as f64;
                at(c, f, r0 + (r1 - r0) * t, a0 + t * (SPIRAL_TURNS * TAU + twist), 0.0)
            })
            .collect()
    }

    /// Center of the inner sleeve of a bushing glyph: the guide anchor `b` displaced by the relative offset of the
    /// anchors, limited to the room inside the outer sleeve.
    fn bushing_center(f: &Frame, s: f64, a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
        let d = sub(a, b);
        let (dx, dy, dz) = (dot(d, f.0), dot(d, f.1), dot(d, f.2));
        let lim = 0.4 * s;
        let rad = dx.hypot(dy);
        let k = if rad > lim { lim / rad } else { 1.0 };
        add(b, add(add(mul(f.0, dx * k), mul(f.1, dy * k)), mul(f.2, dz.clamp(-0.5 * s, 0.5 * s))))
    }

    /// Deflection of a bushing glyph: 0 undeflected, 1 at the largest deflection or twist the glyph can show (radial
    /// offset of 0.4 size, axial of 0.5 size, twist of 0.5 rad): the viewer tints the rubber by it.
    pub fn bushing_strain(axis: [f64; 3], size: f64, a: Side, b: Side) -> f64 {
        let f = frame(axis);
        let d = sub(a.pos, b.pos);
        let s = size.max(1e-12);
        let radial = dot(d, f.0).hypot(dot(d, f.1)) / (0.4 * s);
        let axial = dot(d, f.2).abs() / (0.5 * s);
        let twist = (a.phase - b.phase).abs() / 0.5;
        radial.max(axial).max(twist).clamp(0.0, 1.0)
    }

    /// Fallback trapezoidal outline when involute generation is out of valid range (e.g., `z < 6`).
    fn gear_outline_fallback(
        c: [f64; 3],
        f: &Frame,
        rp: f64,
        z: u32,
        phi: f64,
        zo: f64,
        internal: bool,
    ) -> Vec<[f64; 3]> {
        let z = z.max(3);
        let m = 2.0 * rp / z as f64;
        let (tip, root) = if internal { (rp - m, rp + 1.25 * m) } else { (rp + m, (rp - 1.25 * m).max(0.4 * rp)) };
        let d = TAU / z as f64;
        let mut pts = Vec::with_capacity(4 * z as usize + 1);
        for k in 0..z {
            let t = phi + k as f64 * d;
            for (da, r) in [(-0.30, root), (-0.15, tip), (0.15, tip), (0.30, root)] {
                pts.push(at(c, f, r, t + da * d, zo));
            }
        }
        let first = pts[0];
        pts.push(first);
        pts
    }

    /// Evaluates a closed 2D involute outline via [`crate::gears::mesh3d::gear_outline_2d`],
    /// returning `None` if the parameters fall outside valid involute bounds.
    #[allow(clippy::too_many_arguments)]
    fn involute_loop_2d(
        rp: f64,
        z: u32,
        phi: f64,
        internal: bool,
        alpha_deg: f64,
        beta_deg: f64,
        face_width: f64,
        x_shift: f64,
        backlash: f64,
        herringbone: bool,
        zeta: f64,
    ) -> Option<Vec<[f64; 2]>> {
        if !(rp > 0.0 && rp.is_finite()) {
            return None;
        }
        let min_z = if internal { 12 } else { 6 };
        if z < min_z {
            return None;
        }
        let alpha = if alpha_deg > 5.0 && alpha_deg < 40.0 { alpha_deg } else { 20.0 }.to_radians();
        let beta = beta_deg.clamp(-45.0, 45.0).to_radians();
        let mn = 2.0 * rp * beta.cos() / (z as f64);
        if !(mn > 0.0 && mn.is_finite()) {
            return None;
        }
        let b = if face_width > 1e-6 { face_width } else { (10.0 * mn).max(1e-4) };
        let spec = crate::gears::mesh3d::GearSolidSpec {
            z,
            module_n_m: mn,
            pressure_angle_n_rad: alpha,
            helix_angle_rad: beta,
            herringbone,
            is_internal: internal,
            face_width_m: b,
            profile_shift: x_shift,
            ha_star: if internal { 0.8 } else { 1.0 },
            hf_star: 1.25,
            rho_fp_star: 0.38,
            backlash_m: 0.5 * backlash.max(0.0),
            phase_rad: phi,
            profile_samples: 4,
            ..Default::default()
        };
        let mut pts = crate::gears::mesh3d::gear_outline_2d(&spec, zeta).ok()?;
        if let Some(&first) = pts.first() {
            pts.push(first);
        }
        Some(pts)
    }

    /// Outline of a gear with `z` teeth and pitch radius `rp` about `c` in the plane of `f`,
    /// first tooth centered at angle `phi`, at offset `zo` along the axis. Uses true involute
    /// tooth geometry when valid, falling back to a trapezoidal profile otherwise.
    #[allow(clippy::too_many_arguments)]
    fn gear_outline(
        c: [f64; 3],
        f: &Frame,
        rp: f64,
        z: u32,
        phi: f64,
        zo: f64,
        internal: bool,
        alpha_deg: f64,
        beta_deg: f64,
        face_width: f64,
        x_shift: f64,
        backlash: f64,
        herringbone: bool,
        zeta: f64,
    ) -> Vec<[f64; 3]> {
        if let Some(loop2d) =
            involute_loop_2d(rp, z, phi, internal, alpha_deg, beta_deg, face_width, x_shift, backlash, herringbone, zeta)
        {
            return loop2d
                .into_iter()
                .map(|p| add(c, add(add(mul(f.0, p[0]), mul(f.1, p[1])), mul(f.2, zo))))
                .collect();
        }
        gear_outline_fallback(c, f, rp, z, phi, zo, internal)
    }

    /// Planar involute tooth outline (x right, y up) of a gear with pitch radius `rp` and `z` teeth,
    /// the first tooth centered at angle `phi`, for 2D schematics.
    pub fn outline_2d(rp: f64, z: u32, phi: f64, internal: bool) -> Vec<[f64; 2]> {
        if let Some(pts) = involute_loop_2d(rp, z, phi, internal, 20.0, 0.0, 0.0, 0.0, 0.0, false, 0.5) {
            return pts;
        }
        let f = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]);
        gear_outline_fallback([0.0; 3], &f, rp, z.max(3), phi, 0.0, internal)
            .into_iter()
            .map(|p| [p[0], p[1]])
            .collect()
    }

    /// In-plane frame of a two-center drawing: u along the line of centers, w along the axis.
    fn plane(axis: [f64; 3], pa: [f64; 3], pb: [f64; 3]) -> Frame {
        let w = unit(axis);
        let d = sub(pb, pa);
        let e = sub(d, mul(w, dot(d, w)));
        if dot(e, e) < 1e-18 {
            return frame(axis);
        }
        let u = unit(e);
        (u, cross(w, u), w)
    }

    /// Gear pair on the body origins `a.pos` / `b.pos`: involute tooth outlines (front and back
    /// faces), pitch circles, line of action at the working pressure angle, spokes, and axis pins.
    pub fn gear(g: &Glyph, axis: [f64; 3], a: Side, b: Side) -> Vec<Poly> {
        let f = if dot(g.rack_dir, g.rack_dir) > 1e-12 {
            let w = unit(axis);
            let rd_proj = sub(g.rack_dir, mul(w, dot(g.rack_dir, w)));
            if dot(rd_proj, rd_proj) > 1e-12 {
                let rd = unit(rd_proj);
                let n_cand = cross(w, rd);
                let sgn = if dot(sub(b.pos, a.pos), n_cand) >= 0.0 { 1.0 } else { -1.0 };
                let u = mul(n_cand, sgn);
                (u, cross(w, u), w)
            } else {
                plane(axis, a.pos, b.pos)
            }
        } else {
            plane(axis, a.pos, b.pos)
        };
        let [ra, rb] = g.r;
        if ra <= 0.0 || rb <= 0.0 {
            return vec![];
        }
        let [za, zb] = super::teeth::draw_counts(ra, rb, g.teeth[0] as i64, g.teeth[1] as i64);
        let alpha_deg = if g.pressure_angle_deg > 5.0 { g.pressure_angle_deg } else { 20.0 };
        let beta_deg = g.helix_angle_deg;
        let hw = if g.face_width > 1e-6 { 0.5 * g.face_width } else { 0.15 * ra.min(rb) };
        let fw = 2.0 * hw;
        // at the contact point (line of centers) gear A has a tooth and gear B a gap
        let (dir_a, dir_b) = if g.internal { (PI, PI) } else { (0.0, PI) };
        let phi_a = dir_a + a.phase;
        let phi_b = dir_b + PI / zb as f64 + b.phase;
        let beta_b = if g.internal { beta_deg } else { -beta_deg };
        let mut out = vec![];
        for (z, zeta) in [(-hw, 0.0), (hw, 1.0)] {
            out.push(Poly {
                pts: gear_outline(
                    a.pos,
                    &f,
                    ra,
                    za,
                    phi_a,
                    z,
                    false,
                    alpha_deg,
                    beta_deg,
                    fw,
                    g.profile_shift[0],
                    g.backlash,
                    g.herringbone,
                    zeta,
                ),
                tone: Tone::Moving,
            });
            out.push(Poly {
                pts: gear_outline(
                    b.pos,
                    &f,
                    rb,
                    zb,
                    phi_b,
                    z,
                    g.internal,
                    alpha_deg,
                    beta_b,
                    fw,
                    g.profile_shift[1],
                    g.backlash,
                    g.herringbone,
                    zeta,
                ),
                tone: Tone::Moving,
            });
        }
        // Pitch circles (mid-plane overlay)
        out.push(Poly { pts: arc(a.pos, &f, ra, 0.0, TAU, 0.0, 48), tone: Tone::Housing });
        out.push(Poly { pts: arc(b.pos, &f, rb, 0.0, TAU, 0.0, 48), tone: Tone::Housing });
        // Line of action through the pitch point tilted by the transverse pressure angle
        let alpha_t = (alpha_deg.to_radians().tan() / beta_deg.to_radians().cos().max(1e-3)).atan();
        let pitch_sign = if g.internal { -1.0 } else { 1.0 };
        let p_pitch = add(a.pos, mul(f.0, pitch_sign * ra));
        let loa_dir = add(mul(f.1, alpha_t.cos()), mul(f.0, pitch_sign * alpha_t.sin()));
        let loa_half = 0.55 * ra.min(rb);
        out.push(Poly {
            pts: vec![add(p_pitch, mul(loa_dir, -loa_half)), add(p_pitch, mul(loa_dir, loa_half))],
            tone: Tone::Pin,
        });
        spokes(a.pos, &f, ra * 0.9, a.phase, hw, 3, Tone::Moving, &mut out);
        spokes(b.pos, &f, rb * 0.9, b.phase, hw, 3, Tone::Moving, &mut out);
        out.push(Poly {
            pts: vec![at(a.pos, &f, 0.0, 0.0, -1.4 * hw), at(a.pos, &f, 0.0, 0.0, 1.4 * hw)],
            tone: Tone::Pin,
        });
        out.push(Poly {
            pts: vec![at(b.pos, &f, 0.0, 0.0, -1.4 * hw), at(b.pos, &f, 0.0, 0.0, 1.4 * hw)],
            tone: Tone::Pin,
        });
        out
    }

    /// Rack-and-pinion overlay: involute pinion tooth outline & pitch circle on `a.pos`, mating
    /// rack pitch line on `b.pos`, line of action, spokes, and pinion axis pin.
    pub fn rack_pinion_polys(g: &Glyph, axis: [f64; 3], a: Side, b: Side) -> Vec<Poly> {
        let rp = g.r[0];
        if rp <= 0.0 {
            return vec![];
        }
        let rack_len = if g.r[1] > 1e-6 { g.r[1] } else { 4.0 * rp };
        let z = if g.teeth[0] >= 6 { g.teeth[0] } else { super::teeth::DRAW_DEFAULT };
        let alpha_deg = if g.pressure_angle_deg > 5.0 { g.pressure_angle_deg } else { 20.0 };
        let beta_deg = g.helix_angle_deg;
        let hw = if g.face_width > 1e-6 { 0.5 * g.face_width } else { 0.15 * rp };
        let fw = 2.0 * hw;
        let f = if dot(g.rack_dir, g.rack_dir) > 1e-12 {
            let w = unit(axis);
            let rd_proj = sub(g.rack_dir, mul(w, dot(g.rack_dir, w)));
            if dot(rd_proj, rd_proj) > 1e-12 {
                let rd = unit(rd_proj);
                let n_cand = cross(w, rd);
                let sgn = if dot(sub(b.pos, a.pos), n_cand) >= 0.0 { 1.0 } else { -1.0 };
                let u = mul(n_cand, sgn);
                (u, cross(w, u), w)
            } else {
                plane(axis, a.pos, b.pos)
            }
        } else {
            plane(axis, a.pos, b.pos)
        };
        let mut out = vec![];
        for (zc, zeta) in [(-hw, 0.0), (hw, 1.0)] {
            out.push(Poly {
                pts: gear_outline(
                    a.pos,
                    &f,
                    rp,
                    z,
                    a.phase,
                    zc,
                    false,
                    alpha_deg,
                    beta_deg,
                    fw,
                    g.profile_shift[0],
                    g.backlash,
                    false,
                    zeta,
                ),
                tone: Tone::Moving,
            });
        }
        // Pinion pitch circle and spokes
        out.push(Poly { pts: arc(a.pos, &f, rp, 0.0, TAU, 0.0, 48), tone: Tone::Housing });
        spokes(a.pos, &f, rp * 0.9, a.phase, hw, 3, Tone::Moving, &mut out);
        out.push(Poly {
            pts: vec![at(a.pos, &f, 0.0, 0.0, -1.4 * hw), at(a.pos, &f, 0.0, 0.0, 1.4 * hw)],
            tone: Tone::Pin,
        });
        // Rack pitch line and contact line of action
        let p_pitch = add(a.pos, mul(f.0, rp));
        let half_l = 0.5 * rack_len;
        out.push(Poly {
            pts: vec![add(b.pos, mul(f.1, -half_l)), add(b.pos, mul(f.1, half_l))],
            tone: Tone::Housing,
        });
        let alpha_t = (alpha_deg.to_radians().tan() / beta_deg.to_radians().cos().max(1e-3)).atan();
        let loa_dir = add(mul(f.1, alpha_t.cos()), mul(f.0, alpha_t.sin()));
        let loa_half = 0.55 * rp;
        out.push(Poly {
            pts: vec![add(p_pitch, mul(loa_dir, -loa_half)), add(p_pitch, mul(loa_dir, loa_half))],
            tone: Tone::Pin,
        });
        out
    }

    /// Path of an open belt around two pulleys (radii r[0] at c[0], r[1] at c[1], centers apart
    /// along u): clockwise in the (u, v) plane, as points with the cumulative length. The two
    /// tangent lines leave the pulleys at angle ±(π/2 − α), sin α = (r0 − r1) / d.
    fn belt_path(c: [[f64; 3]; 2], f: &Frame, r: [f64; 2]) -> (Vec<[f64; 3]>, Vec<f64>) {
        let d = dot(sub(c[1], c[0]), f.0).max(1e-9);
        let al = ((r[0] - r[1]) / d).clamp(-0.999, 0.999).asin();
        let top = PI * 0.5 - al;
        // upper tangent from A to B, wrap around B (through angle 0), lower tangent back,
        // wrap around A (through angle π)
        let mut pts = vec![at(c[0], f, r[0], top, 0.0)];
        pts.extend(arc(c[1], f, r[1], top, -top, 0.0, 16));
        pts.extend(arc(c[0], f, r[0], -top, top - TAU, 0.0, 28));
        let mut len = vec![0.0];
        for i in 1..pts.len() {
            let e = sub(pts[i], pts[i - 1]);
            len.push(len[i - 1] + dot(e, e).sqrt());
        }
        (pts, len)
    }

    /// Belt (open, around both pulleys) between pulleys at `a.pos` / `b.pos`; tick marks run
    /// along the belt with the first pulley's rotation (belt speed r_a ω_a).
    pub fn pulley(g: &Glyph, axis: [f64; 3], a: Side, b: Side, size: f64) -> Vec<Poly> {
        let f = if dot(g.rack_dir, g.rack_dir) > 1e-12 {
            let w = unit(axis);
            let rd_proj = sub(g.rack_dir, mul(w, dot(g.rack_dir, w)));
            if dot(rd_proj, rd_proj) > 1e-12 {
                let rd = unit(rd_proj);
                let n_cand = cross(w, rd);
                let sgn = if dot(sub(b.pos, a.pos), n_cand) >= 0.0 { 1.0 } else { -1.0 };
                let u = mul(n_cand, sgn);
                (u, cross(w, u), w)
            } else {
                plane(axis, a.pos, b.pos)
            }
        } else {
            plane(axis, a.pos, b.pos)
        };
        let r = g.r;
        if r[0] <= 0.0 || r[1] <= 0.0 {
            return vec![];
        }
        let hw = 0.15 * r[0].min(r[1]);
        let mut out = vec![];
        for (s, ri) in [(a, r[0]), (b, r[1])] {
            out.push(Poly { pts: arc(s.pos, &f, ri, 0.0, TAU, 0.0, 32), tone: Tone::Housing });
            spokes(s.pos, &f, ri, s.phase, 0.0, 4, Tone::Moving, &mut out);
            out.push(Poly {
                pts: vec![at(s.pos, &f, 0.0, 0.0, -1.4 * hw), at(s.pos, &f, 0.0, 0.0, 1.4 * hw)],
                tone: Tone::Pin,
            });
        }
        let (pts, len) = belt_path([a.pos, b.pos], &f, r);
        let total = len.last().copied().unwrap_or(0.0);
        out.push(Poly { pts: pts.clone(), tone: Tone::Belt });
        if total > 1e-9 {
            // a tick every ~ 0.7 size along the belt, shifted by the belt travel r_a θ_a (the path
            // runs clockwise: a positive rotation about the axis moves the belt backwards along it)
            let n = ((total / (0.7 * size).max(1e-9)).round() as usize).clamp(6, 80);
            let pitch = total / n as f64;
            let shift = (-(r[0] * a.phase)).rem_euclid(pitch);
            for j in 0..n {
                let s = (shift + j as f64 * pitch).rem_euclid(total);
                let i = len.partition_point(|x| *x < s).clamp(1, pts.len() - 1);
                let t = (s - len[i - 1]) / (len[i] - len[i - 1]).max(1e-12);
                let p = add(pts[i - 1], mul(sub(pts[i], pts[i - 1]), t));
                let tang = unit(sub(pts[i], pts[i - 1]));
                let nrm = cross(f.2, tang);
                out.push(Poly {
                    pts: vec![add(p, mul(nrm, -0.25 * size)), add(p, mul(nrm, 0.25 * size))],
                    tone: Tone::Tick,
                });
            }
        }
        out
    }

    /// Polylines of a glyph. `axis` is the current world axis; `size` the nominal glyph size [m].
    pub fn polys(g: &Glyph, axis: [f64; 3], size: f64, a: Side, b: Side) -> Vec<Poly> {
        match g.kind {
            GlyphKind::Gear => gear(g, axis, a, b),
            GlyphKind::Pulley => pulley(g, axis, a, b, size),
            GlyphKind::RackPinion => rack_pinion_polys(g, axis, a, b),
            _ => joint(g, axis, size, a, b),
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn twist_recovers_the_rotation_about_the_axis() {
            let th: f64 = 0.7;
            let q = [(th / 2.0).cos(), 0.0, 0.0, (th / 2.0).sin()];
            assert!((twist_about(q, [0.0, 0.0, 1.0]) - th).abs() < 1e-12);
            assert!(twist_about(q, [1.0, 0.0, 0.0]).abs() < 1e-12);
        }

        #[test]
        fn belt_length_matches_the_open_belt_formula() {
            let (ra, rb, d) = (0.2, 0.15, 0.6);
            // the frame the glyph uses: u along the line of centers (a bare `frame` picks an arbitrary in-plane direction)
            let f = plane([0.0, 0.0, 1.0], [0.0; 3], [d, 0.0, 0.0]);
            let (pts, len) = belt_path([[0.0; 3], [d, 0.0, 0.0]], &f, [ra, rb]);
            let al = ((ra - rb) / d).asin();
            // L = 2 sqrt(d² − (ra − rb)²) + ra (π + 2α) + rb (π − 2α); the polyline is slightly shorter
            let exact = 2.0 * (d * d - (ra - rb) * (ra - rb)).sqrt() + ra * (PI + 2.0 * al) + rb * (PI - 2.0 * al);
            let e = sub(pts[0], *pts.last().unwrap());
            let l = *len.last().unwrap() + dot(e, e).sqrt();
            assert!((l - exact).abs() / exact < 5e-3, "{l} vs {exact}");
        }

        fn side(pos: [f64; 3], phase: f64) -> Side {
            Side { pos, phase }
        }

        /// Polylines of a tone, in order.
        fn of_tone(v: &[Poly], tone: Tone) -> Vec<&Poly> {
            v.iter().filter(|p| p.tone == tone).collect()
        }

        /// (min + max) / 2 of one coordinate of a polyline.
        fn mid(p: &Poly, k: usize) -> f64 {
            let lo = p.pts.iter().map(|q| q[k]).fold(f64::INFINITY, f64::min);
            let hi = p.pts.iter().map(|q| q[k]).fold(f64::NEG_INFINITY, f64::max);
            0.5 * (lo + hi)
        }

        #[test]
        fn glyph_kinds_of_the_new_components() {
            assert_eq!(GlyphKind::of("rsda"), Some(GlyphKind::Rsda));
            assert_eq!(GlyphKind::of("bushing"), Some(GlyphKind::Bushing));
            assert_eq!(GlyphKind::of("screw"), Some(GlyphKind::Screw));
            assert_eq!(GlyphKind::of("tsda"), None);
            let g = Glyph::screw([0.0, 0.0, 1.0], 0.01);
            assert_eq!((g.kind, g.pitch, g.body_frame), (GlyphKind::Screw, 0.01, false));
        }

        #[test]
        fn rsda_spring_winds_with_the_relative_rotation() {
            let g = Glyph::joint(GlyphKind::Rsda, [0.0, 0.0, 1.0]);
            let spiral = |rel: f64| {
                let v = polys(&g, [0.0, 0.0, 1.0], 0.05, side([0.0; 3], rel), side([0.0; 3], 0.0));
                // the spring is the long Moving polyline
                v.iter().find(|p| p.tone == Tone::Moving && p.pts.len() > 60).expect("spiral").pts.clone()
            };
            let (p0, p1) = (spiral(0.0), spiral(0.6));
            // outer end fixed on the drum, inner end turned by the relative rotation, radii unchanged
            assert!(sub(p0[0], p1[0]).iter().all(|d| d.abs() < 1e-12), "outer end moves");
            let (e0, e1) = (p0.last().unwrap(), p1.last().unwrap());
            let r0 = e0[0].hypot(e0[1]);
            assert!((r0 - e1[0].hypot(e1[1])).abs() < 1e-12);
            let turn = (e1[1].atan2(e1[0]) - e0[1].atan2(e0[0]) + 3.0 * PI).rem_euclid(TAU) - PI;
            assert!((turn - 0.6).abs() < 1e-9, "inner end turned by {turn} rad");
            // the spiral runs from the drum radius to the hub radius
            assert!((p0[0][0].hypot(p0[0][1]) - 0.9 * 0.05).abs() < 1e-12);
            assert!((r0 - 0.18 * 0.05).abs() < 1e-12);
        }

        #[test]
        fn bushing_inner_sleeve_follows_the_relative_offset() {
            let g = Glyph::joint(GlyphKind::Bushing, [0.0, 0.0, 1.0]);
            let s = 0.05;
            let at_off = |dx: f64| polys(&g, [0.0, 0.0, 1.0], s, side([dx, 0.0, 0.0], 0.0), side([0.0; 3], 0.0));
            let centre = |v: &[Poly]| {
                let m = of_tone(v, Tone::Moving);
                (mid(m[0], 0), mid(m[0], 1))
            };
            let (cx, cy) = centre(&at_off(0.3 * s));
            assert!((cx - 0.3 * s).abs() < 1e-12 && cy.abs() < 1e-12, "inner sleeve at ({cx}, {cy})");
            // the deflection is limited to the room inside the outer sleeve (0.4 size)
            let (cx, _) = centre(&at_off(5.0 * s));
            assert!((cx - 0.4 * s).abs() < 1e-12, "limited offset {cx}");
            // 36 rubber struts, stretched between the sleeves: undeflected they are radial and 0.5 size long
            let v = at_off(0.0);
            let rubber = of_tone(&v, Tone::Tick);
            assert_eq!(rubber.len(), 36);
            for p in &rubber {
                assert!((dot(sub(p.pts[1], p.pts[0]), sub(p.pts[1], p.pts[0])).sqrt() - 0.5 * s).abs() < 1e-12);
            }
        }

        #[test]
        fn bushing_strain_grows_with_deflection_and_saturates() {
            let (axis, s) = ([0.0, 0.0, 1.0], 0.05);
            let strain = |dx: f64, ph: f64| bushing_strain(axis, s, side([dx, 0.0, 0.0], ph), side([0.0; 3], 0.0));
            assert_eq!(strain(0.0, 0.0), 0.0);
            assert!((strain(0.2 * s, 0.0) - 0.5).abs() < 1e-12);
            assert!((strain(0.0, 0.25) - 0.5).abs() < 1e-12, "twist counts too");
            assert_eq!(strain(10.0 * s, 0.0), 1.0);
        }

        #[test]
        fn screw_nut_advances_with_the_slide_and_turns_with_the_rotation() {
            let pitch = 0.01;
            let g = Glyph::screw([0.0, 0.0, 1.0], pitch);
            let s = 0.05;
            let rel = 1.2;
            // a nut turned by rel advances by pitch·rel/2π along the axis
            let slide = pitch * rel / TAU;
            let v = polys(&g, [0.0, 0.0, 1.0], s, side([0.0, 0.0, slide], rel), side([0.0; 3], 0.0));
            let hexes: Vec<&Poly> = v.iter().filter(|p| p.tone == Tone::Moving && p.pts.len() == 7).collect();
            assert_eq!(hexes.len(), 2, "two hexagon outlines");
            let z = 0.5 * (mid(hexes[0], 2) + mid(hexes[1], 2));
            assert!((z - slide).abs() < 1e-12, "nut at z = {z} vs {slide}");
            // the nut is a closed hexagon of 0.9 size about the axis
            for h in &hexes {
                assert!(h.pts[0] == h.pts[6] || sub(h.pts[0], h.pts[6]).iter().all(|d| d.abs() < 1e-12));
            }
            // the rod is long enough to hold the nut after a long slide, and carries the helix of the thread
            let far = polys(&g, [0.0, 0.0, 1.0], s, side([0.0, 0.0, 0.3], 0.0), side([0.0; 3], 0.0));
            let thread = far.iter().find(|p| p.tone == Tone::Housing && p.pts.len() > 30).expect("thread");
            let top = thread.pts.iter().map(|q| q[2]).fold(f64::NEG_INFINITY, f64::max);
            assert!(top >= 0.3 + s - 1e-12, "rod ends at {top}");
        }

        #[test]
        fn glyph_saved_before_the_pitch_existed_still_loads() {
            let g = Glyph::coupling(GlyphKind::Gear, [0.0, 0.0, 1.0], [0.1, 0.2], [20, 40], false);
            let mut j = serde_json::to_value(g).unwrap();
            assert!(j.as_object_mut().unwrap().remove("pitch").is_some(), "the glyph writes its pitch");
            let old: Glyph = serde_json::from_value(j).expect("glyph without pitch");
            assert_eq!(old.pitch, 0.0);
            assert_eq!(old.kind, GlyphKind::Gear);
            assert_eq!(old.teeth, [20, 40]);
        }

        #[test]
        fn teeth_rules() {
            use super::super::teeth::*;
            assert_eq!(pair_radii(0.1, 0.2, 0, 0).unwrap(), [0.1, 0.2]);
            let r = pair_radii(0.1, 0.9, 20, 60).unwrap();
            assert!((r[1] - 0.3).abs() < 1e-12);
            assert!(pair_radii(0.1, 0.2, 20, 0).is_err());
            assert!((speed_ratio(-0.5, 20, 60).unwrap() + 1.0 / 3.0).abs() < 1e-12);
            assert!((speed_ratio(0.5, 20, 60).unwrap() - 1.0 / 3.0).abs() < 1e-12);
            assert!((willis_t0(-2.5, 24, 84).unwrap() + 3.5).abs() < 1e-12);
            assert_eq!(draw_counts(0.1, 0.2, 0, 0), [20, 40]);
        }
    }
}
