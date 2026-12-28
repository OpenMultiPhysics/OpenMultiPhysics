//! Finite element part assembly (1D beams/cables, 2D shells, 3D solids, modal reduction,
//! multiphysics thermal/J2 solids, and electrostatics parts).

use super::{Ctx, NodeSet, NodeSrc, P, Probe, Target, Visual, parse_cap_hardening};
use crate::fe::params::{
    FeContactParams, FeLineParams, FeReductionParams, FeShellParams, FeSolidModeParams, FeSolidParams,
};
use crate::fe::{self, ElemShape, PartDim};
use crate::math::{v3_add as add, v3_cross as cross, v3_norm as norm, v3_scale as scale, v3_sub as sub};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

fn node_set(
    label: String,
    nodes: Vec<i32>,
    pos: Vec<[f64; 3]>,
    mp: Option<i32>,
    rot: bool,
    scalar: bool,
    thermal: bool,
) -> NodeSet {
    let mut c = [0.0; 3];
    for q in &pos {
        c = add(c, *q);
    }
    let center = scale(c, 1.0 / pos.len().max(1) as f64);
    let n = nodes.len();
    NodeSet {
        label,
        nodes,
        pos,
        mp,
        rot,
        scalar,
        facets: vec![],
        facet_elems: vec![],
        elems: vec![],
        node_vol: vec![0.0; n],
        thermal,
        center,
        part_dim: 0,
        segs: vec![],
        section: None,
    }
}

// ------------------------------------------------------------------ FE parts

/// Builds a finite element part and returns its interfaces.
/// Stress channels of a part in `Ctx::stress_parts[si]` (solids at element centres, shells at the
/// critical surface with 8 section resultants, beams/cables/bars at the critical fiber/station).
/// All channels share a single `omp_fe_part_stress_all` evaluation per output frame.
fn stress_channels(cx: &mut Ctx, name: &str, si: usize, is_shell: bool) {
    let (pid, ne) = cx.stress_parts[si];
    cx.ch(name, "von Mises stress max", "Pa", Probe::StressAll(pid, ne, is_shell, 0));
    cx.ch(name, "von Mises stress mean", "Pa", Probe::StressAll(pid, ne, is_shell, 1));
    cx.ch(name, "max principal stress", "Pa", Probe::StressAll(pid, ne, is_shell, 2));
    cx.ch(name, "min principal stress", "Pa", Probe::StressAll(pid, ne, is_shell, 3));
    cx.ch(name, "Tresca stress max", "Pa", Probe::StressAll(pid, ne, is_shell, 4));
    cx.ch(name, "hydrostatic stress (peak)", "Pa", Probe::StressAll(pid, ne, is_shell, 5));
    cx.ch(name, "max von Mises x", "m", Probe::StressAll(pid, ne, is_shell, 6));
    cx.ch(name, "max von Mises y", "m", Probe::StressAll(pid, ne, is_shell, 7));
    cx.ch(name, "max von Mises z", "m", Probe::StressAll(pid, ne, is_shell, 8));
    if is_shell {
        cx.ch(name, "max membrane Nxx", "N/m", Probe::StressAll(pid, ne, true, 10));
        cx.ch(name, "max membrane Nyy", "N/m", Probe::StressAll(pid, ne, true, 11));
        cx.ch(name, "max membrane Nxy", "N/m", Probe::StressAll(pid, ne, true, 12));
        cx.ch(name, "max bending Mxx", "N·m/m", Probe::StressAll(pid, ne, true, 13));
        cx.ch(name, "max bending Myy", "N·m/m", Probe::StressAll(pid, ne, true, 14));
        cx.ch(name, "max bending Mxy", "N·m/m", Probe::StressAll(pid, ne, true, 15));
        cx.ch(name, "max transverse shear Qx", "N/m", Probe::StressAll(pid, ne, true, 16));
        cx.ch(name, "max transverse shear Qy", "N/m", Probe::StressAll(pid, ne, true, 17));
    }
}

/// Section resultant channels of a line part (signed peak over the part, `Probe::Section`). Euler / Timoshenko beams and
/// cables evaluate them in the elements (ends and middle); IGA and ANCF beams recover them by equilibrium from the
/// assembled internal nodal forces of the beam on one side of each cut (`omp_fe_part_section`). Beams: all six resultants,
/// cables N and bending moments, bars N and axial stress, springs the spring force. `code`: element code (`fe::ELEMENTS`).
fn section_channels(cx: &mut Ctx, name: &str, pid: i32, code: i32) {
    let all: [(usize, &str, &str); 7] = [
        (0, "section axial force N (peak)", "N"),
        (1, "section shear force Vy (peak)", "N"),
        (2, "section shear force Vz (peak)", "N"),
        (3, "section torque T (peak)", "N·m"),
        (4, "section bending moment My (peak)", "N·m"),
        (5, "section bending moment Mz (peak)", "N·m"),
        (6, "axial stress (peak)", "Pa"),
    ];
    let keep: &[usize] = match code {
        0..=5 => &[0, 1, 2, 3, 4, 5],
        6 => &[0, 4, 5],
        7 => &[0, 6],
        _ => &[],
    };
    if code == 8 {
        cx.ch(name, "spring force (peak)", "N", Probe::Section(pid, 0));
    }
    for (k, l, u) in all.iter().filter(|c| keep.contains(&c.0)) {
        cx.ch(name, l, u, Probe::Section(pid, *k));
    }
}

pub(super) fn fe_part(
    cx: &mut Ctx,
    comp: &crate::model::Component,
    p: &P,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<(String, Target)>, String> {
    let name = comp.name.as_str();
    let gr = comp.geom.as_ref().ok_or("the part has no bound Geometry Asset")?;
    let asset =
        p.project.geometry(gr.asset_id).ok_or_else(|| format!("references missing Geometry Asset #{}", gr.asset_id))?;
    let expected_dim = match comp.kind.as_str() {
        "fe_line" => crate::geom::GeomDim::D1,
        "fe_shell" => crate::geom::GeomDim::D2,
        _ => crate::geom::GeomDim::D3,
    };
    if asset.dim != expected_dim {
        return Err(format!(
            "Geometry Asset '{}' is {} which does not match {}",
            asset.name,
            asset.dim.name(),
            comp.kind
        ));
    }
    let part_dim = asset.dim.to_part_dim();

    let label = p.choice("element");
    let info = fe::elem_info(&label).ok_or_else(|| format!("unknown element type '{label}'"))?;
    if info.dim != part_dim {
        return Err(format!("element type '{label}' does not match the part dimension"));
    }
    let physics = if part_dim == PartDim::Solid {
        FeSolidModeParams::try_read(p)?.physics
    } else {
        "Elastic (corotational / ANCF)".into()
    };
    let mp_mode = match physics.as_str() {
        "Thermal (multiphysics)" => Some(0),
        "Thermo-elastic (multiphysics)" => Some(1),
        "Hyperelastic Neo-Hookean (multiphysics)" => Some(3),
        "Elastoplastic J2 (multiphysics)"
        | "Hyperelastic Mooney-Rivlin (multiphysics)"
        | "Hyperelastic Ogden (multiphysics)"
        | "Signorini (multiphysics)"
        | "Creep (multiphysics)" => Some(2),
        _ => None,
    };
    let scalar = physics.starts_with("Scalar field");
    let mut shape = info.shape;
    let mut code = info.code;
    if mp_mode.is_some() && !(shape == ElemShape::Tet4 || shape == ElemShape::Hex8) || mp_mode.is_some() && code > 42 {
        return Err(format!(
            "{physics} uses the multiphysics field elements: choose 'Tetra 4 (corotational)' or 'Hexa 8 (corotational)' as element shape"
        ));
    }
    if scalar && code != 47 {
        cx.log.push(format!("{name}: {physics} needs Tetra 4_P elements; using them instead of '{label}'"));
        code = 47;
        shape = ElemShape::Tet4;
    }
    if !scalar && code == 47 {
        return Err("Tetra 4_P is a scalar-field element: choose a 'Scalar field' physics".into());
    }

    let env = crate::geom::eval::case_env(&p.project.cases, p.case);
    let mut spec = asset.effective_mesh_spec();
    if !spec.enabled {
        return Err(format!("meshing is disabled on Geometry Asset '{}'", asset.name));
    }
    let target_shape = if mp_mode.is_some() || scalar { shape.linear() } else { shape };
    if let Some(orig) = &asset.mesh_spec
        && orig.shape != target_shape
    {
        // A graded tetrahedral MeshSpec stores the coarse interior size in `size` and the
        // feature-resolving surface size in `min_size`. Uniform hexahedral meshing ignores
        // `min_size`, so switching from graded tetrahedra to hexahedra (e.g. across parameterized
        // cases) starts from `min_size` instead of the coarse interior size.
        if orig.shape.linear() == ElemShape::Tet4
            && target_shape.linear() == ElemShape::Hex8
            && spec.preset.is_none()
            && spec.min_size > 0.0
            && spec.min_size < spec.size
        {
            cx.log.push(format!(
                "{name}: Geometry Asset '{}' MeshSpec is graded {:?} (size {}, min_size {}); meshing uniform {:?} with element size {} m",
                asset.name,
                orig.shape,
                crate::model::fmt_num(spec.size),
                crate::model::fmt_num(spec.min_size),
                target_shape,
                crate::model::fmt_num(spec.min_size)
            ));
            spec.size = spec.min_size;
        } else {
            cx.log.push(format!(
                "{name}: Geometry Asset '{}' MeshSpec shape ({:?}) differs from component element '{label}' ({:?}); meshing with {:?}",
                asset.name, orig.shape, target_shape, target_shape
            ));
        }
    }
    spec.shape = target_shape;

    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err(crate::run::STOPPED.into());
    }
    // Geometry evaluation and FE meshing create no Chrono collision shapes: release `assembly_lock`
    // so parallel cases mesh concurrently and cannot stall each other behind a slow mesher.
    let (full_mesh, mut resolved) = {
        let _assembly_open = crate::run::assembly_lock::release();
        let outcome = crate::geom::eval::eval_asset_cached(asset, &env, Some(&p.project.geometries))?;
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(crate::run::STOPPED.into());
        }
        let full_mesh =
            crate::geom::mesh::mesh_asset_with_spec_cancel(asset, &spec, &env, Some(&p.project.geometries), cancel)
                .map_err(|e| if e == fe::CANCELLED { crate::run::STOPPED.into() } else { e })?;
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(crate::run::STOPPED.into());
        }
        // hexahedra that are invalid at a Gauss point (det J ≤ 0) would give a wrong stiffness and mass: stop (the model check reports
        // the same from the latest mesh)
        if let Some(w) = full_mesh.warnings.iter().find(|w| w.starts_with("invalid hexahedra")) {
            return Err(format!("{name}: mesh: {w}"));
        }
        let resolved = crate::geom::mesh::resolve_interfaces(&full_mesh, asset, Some(&outcome.preview))?;
        (full_mesh, resolved)
    };
    // Restore this system's collision defaults after re-acquiring `assembly_lock` so Chrono's
    // FEA ChContactSurfaceMesh sees this study's envelope/margin even if another thread assembled
    // a different ChSystemNSC/SMC while FE meshing ran.
    cx.sim.set_collision_envelope(p.project.study.collision_envelope, p.project.study.collision_margin);
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err(crate::run::STOPPED.into());
    }

    let mut mesh = full_mesh;
    if let Some(ref reg_name) = gr.region
        && !reg_name.trim().is_empty()
    {
        let rid = asset
            .region_index(Some(reg_name))
            .ok_or_else(|| format!("region '{}' not found on Geometry Asset '{}'", reg_name, asset.name))?;
        let needs_filter =
            mesh.regions_present().len() > 1 || (0..mesh.elems.len()).any(|ei| mesh.elem_region_of(ei) != rid);
        if needs_filter {
            let mut old_to_new = vec![u32::MAX; mesh.nodes.len()];
            let mut new_nodes = Vec::new();
            let mut new_elems = Vec::new();
            for (ei, e) in mesh.elems.iter().enumerate() {
                if mesh.elem_region_of(ei) == rid {
                    let mut ne = Vec::with_capacity(e.len());
                    for &n in e {
                        let ni = n as usize;
                        if old_to_new[ni] == u32::MAX {
                            old_to_new[ni] = new_nodes.len() as u32;
                            new_nodes.push(mesh.nodes[ni]);
                        }
                        ne.push(old_to_new[ni]);
                    }
                    new_elems.push(ne);
                }
            }
            if new_elems.is_empty() {
                return Err(format!("region '{}' contains no elements", reg_name));
            }
            let n_elems = new_elems.len();
            let mut sub = fe::Mesh {
                nodes: new_nodes,
                elems: new_elems,
                shape: mesh.shape,
                elem_region: vec![rid; n_elems],
                warnings: mesh.warnings.clone(),
                ..Default::default()
            };
            sub.finalize();
            let nc = sub.shape.linear().faces().first().map(|f| f.len()).unwrap_or(1).max(1);
            for ri in &mut resolved {
                let mut mapped_nodes: Vec<u32> = ri
                    .nodes
                    .iter()
                    .filter_map(|&n| old_to_new.get(n as usize).copied().filter(|&x| x != u32::MAX))
                    .collect();
                mapped_nodes.sort_unstable();
                mapped_nodes.dedup();
                let nset: std::collections::HashSet<u32> = mapped_nodes.iter().copied().collect();
                let mut mapped_facets = Vec::new();
                for (fi, f) in sub.bfaces.iter().enumerate() {
                    if f.nodes[..nc].iter().all(|n| nset.contains(n)) {
                        mapped_facets.push(fi);
                    }
                }
                ri.nodes = mapped_nodes;
                ri.facets = mapped_facets;
            }
            mesh = Arc::new(sub);
        }
    }

    if code == 24 {
        let mut m = (*mesh).clone();
        if bst_parallel_diagonals(&mut m) > 0 {
            m.finalize_keep_patches();
            mesh = Arc::new(m);
        }
    }
    for w in &mesh.warnings {
        cx.log.push(format!("{name}: {w}"));
    }
    cx.log.push(format!("{name}: mesh {}", mesh.stats()));
    let bb = mesh.bbox();
    cx.pts.push(bb.lo);
    cx.pts.push(bb.hi);
    let xyz: Vec<f64> = mesh.nodes.iter().flat_map(|q| *q).collect();
    let dirs: Vec<f64> = mesh.normals.iter().flat_map(|q| *q).collect();
    let npe = if code == 24 { 6 } else { shape.n_nodes() };
    let mut conn: Vec<i32> = Vec::with_capacity(mesh.elems.len() * npe);
    if code == 24 {
        // BST: corners plus the node opposite each edge in the neighbouring triangle
        let mut edge: HashMap<(u32, u32), Vec<(usize, u32)>> = HashMap::new();
        for (ei, e) in mesh.elems.iter().enumerate() {
            for k in 0..3 {
                let (a, b) = (e[k], e[(k + 1) % 3]);
                edge.entry((a.min(b), a.max(b))).or_default().push((ei, e[(k + 2) % 3]));
            }
        }
        for (ei, e) in mesh.elems.iter().enumerate() {
            conn.extend(e.iter().map(|x| *x as i32));
            // node3 opposite edge 1-2, node4 opposite edge 2-0, node5 opposite edge 0-1
            for (a, b) in [(e[1], e[2]), (e[2], e[0]), (e[0], e[1])] {
                let o = edge
                    .get(&(a.min(b), a.max(b)))
                    .and_then(|v| v.iter().find(|(j, _)| *j != ei))
                    .map(|(_, n)| *n as i32)
                    .unwrap_or(-1);
                conn.push(o);
            }
        }
    } else {
        for e in &mesh.elems {
            conn.extend(e.iter().map(|x| *x as i32));
        }
    }
    // geometry interfaces (nodes and boundary/region-interface facets)
    let rb_facets = mesh.region_boundary_facets();
    for ri in &resolved {
        for w in &ri.unmapped_overrides {
            cx.log.push(format!("{name}: interface '{}': {w}", ri.name));
        }
        if ri.nodes.is_empty() {
            cx.log.push(format!("{name}: geometry interface '{}' contains no nodes", ri.name));
        }
    }
    let red_preview = FeReductionParams::read(p);
    let user_reduce = red_preview.reduce && mp_mode.is_none() && !scalar;
    // Chrono::Modal (ChCmsAssembly) supports 6-DOF beams/shells (Euler, IGA, Timoshenko, Reissner4)
    // and 3-DOF corotational solids (Tet4, Tet10, Hex8, Hex20).
    if user_reduce && !matches!(code, 0..=3 | 20 | 40..=43) {
        return Err(format!(
            "{name}: modal reduction supports Euler/IGA/Timoshenko beams, Reissner shells, and corotational Tet4/Tet10/Hex8/Hex20 solids, not '{label}'"
        ));
    }
    enum PartParams {
        Line(FeLineParams),
        Shell(FeShellParams),
        Solid(FeSolidParams),
    }
    let part_params = match part_dim {
        PartDim::Line => PartParams::Line(FeLineParams::try_read(p)?),
        PartDim::Shell => PartParams::Shell(FeShellParams::try_read(p)?),
        PartDim::Solid => PartParams::Solid(FeSolidParams::try_read(p)?),
    };
    let gravity = match &part_params {
        PartParams::Line(lp) => lp.gravity,
        PartParams::Shell(sp) => sp.gravity,
        PartParams::Solid(sp) => sp.gravity,
    };
    let mut boundary = vec![0i32; mesh.nodes.len()];
    for ri in &resolved {
        for &n in &ri.nodes {
            boundary[n as usize] = 1;
        }
    }
    let ct_opt = FeContactParams::read(p).contact;
    let has_contact_opt = ct_opt != "None" && !ct_opt.is_empty();
    let is_plastic_line = matches!(&part_params, PartParams::Line(lp) if lp.plastic);
    let has_nonzero_vel = match &part_params {
        PartParams::Line(lp) => lp.vel != [0.0; 3],
        PartParams::Solid(sp) => sp.vel != [0.0; 3],
        _ => false,
    };
    let n_boundary = boundary.iter().filter(|&&b| b != 0).count();
    let n_internal = mesh.nodes.len().saturating_sub(n_boundary);
    let can_auto_reduce = cx.opts.rt_auto_reduce_fea
        && !user_reduce
        && mp_mode.is_none()
        && !scalar
        && !has_contact_opt
        && !is_plastic_line
        && !has_nonzero_vel
        && matches!(code, 0..=3 | 20 | 40..=43)
        && n_boundary > 0
        && n_internal >= 4;
    let reduce = user_reduce || can_auto_reduce;
    // material vector
    let mat: Vec<f64> = match &part_params {
        PartParams::Line(lp) => {
            let y = lp.ydir;
            if label.starts_with("ANCF beam") && lp.section == "Circular" {
                cx.log.push(format!("{name}: ANCF beams have rectangular sections: the circular section is modelled as the square of equal bending stiffness (side 0.877·d, area 2 % smaller)"));
            }
            vec![
                lp.e_mod,
                lp.nu,
                lp.rho,
                if lp.section == "Circular" { 1.0 } else { 0.0 },
                lp.wy,
                lp.wz,
                lp.alpha,
                lp.beta,
                y[0],
                y[1],
                y[2],
                lp.order as f64,
                lp.damping,
                lp.d,
                lp.k,
                lp.c,
                if lp.plastic { 1.0 } else { 0.0 },
                lp.yield_n,
                lp.yield_m,
                lp.hardening,
                if lp.rayleigh {
                    1.0
                } else if p.project.study.kind == crate::model::StudyKind::Transient
                    && matches!(
                        p.project.study.integrator,
                        crate::model::Integrator::EulerExplicitII
                            | crate::model::Integrator::EulerSemiImplicit
                            | crate::model::Integrator::Leapfrog
                    )
                {
                    2.0
                } else {
                    0.0
                },
            ]
        }
        PartParams::Shell(sp) => {
            let ancf = (21..=23).contains(&code);
            vec![
                sp.t,
                if sp.material == "Orthotropic" { 1.0 } else { 0.0 },
                sp.e_mod,
                sp.nu,
                sp.ex,
                sp.ey,
                sp.nuxy,
                sp.gxy,
                sp.gxz,
                sp.gyz,
                sp.rho,
                if ancf { sp.damping } else { sp.beta },
                sp.fiber,
            ]
        }
        PartParams::Solid(sp) => {
            if scalar {
                vec![
                    if physics.contains("electro") { 1.0 } else { 0.0 },
                    sp.k,
                    sp.rho,
                    sp.cp,
                    sp.eps,
                    if physics.contains("electro") { 0.0 } else { sp.t0 },
                ]
            } else {
                let plast = match sp.plasticity.as_str() {
                    "J2 (von Mises)" => 1.0,
                    "Drucker-Prager" => 2.0,
                    "Drucker-Prager cap" => 3.0,
                    _ => 0.0,
                };
                let mut v = vec![
                    sp.e_mod,
                    sp.nu,
                    sp.rho,
                    sp.beta,
                    plast,
                    sp.yield_stress,
                    sp.hardening_slope,
                    sp.friction_angle,
                    sp.dilatancy,
                    sp.ray_alpha,
                ];
                if plast >= 2.0 {
                    // v[10] cone match (1 tension, 2 compression, 3 shear), v[11] cap ratio (0: 0.5·tan φ), v[12] table length,
                    // then the cap hardening pairs (α, p_b)
                    v.push(match sp.dp_match.as_str() {
                        "Tension" => 1.0,
                        "Compression" => 2.0,
                        _ => 3.0,
                    });
                    v.push(sp.cap_beta);
                    let table = if plast >= 3.0 {
                        parse_cap_hardening(&sp.cap_hardening)
                            .map_err(|e| format!("{name}: cap hardening table: {e}"))?
                    } else {
                        vec![]
                    };
                    v.push(table.len() as f64);
                    for (alpha, pb) in table {
                        v.push(alpha);
                        v.push(pb);
                    }
                }
                v
            }
        }
    };
    // create the Chrono objects; `gid` maps mesh nodes to bridge node ids
    let mut section_part: Option<i32> = None;
    let mut fe_contact_part: Option<i32> = None;
    let section_code = code;
    let (gid, mp, stress, efield_idx): (Vec<i32>, Option<i32>, Option<usize>, Option<usize>) = if let Some(mode) =
        mp_mode
    {
        let PartParams::Solid(sp) = &part_params else { unreachable!() };
        let etype = if shape == ElemShape::Tet4 { 0 } else { 1 };
        let m8 = [sp.rho, sp.e_mod, sp.nu, sp.k, sp.cp, sp.alpha, sp.t0, gravity as i32 as f64];
        let solid = cx.sim.mp_part_add(mode, etype, &xyz, &conn, m8)?;
        if mode != 0 && sp.vel != [0.0; 3] {
            cx.sim.mp_init_vel(solid, sp.vel)?;
        }
        match physics.as_str() {
            "Elastoplastic J2 (multiphysics)" => {
                // strain formulation: 0 = Green-Lagrange (additive), 1 = Hencky (logarithmic, multiplicative)
                let hencky = if sp.strain_measure.starts_with("Finite") { 1.0 } else { 0.0 };
                cx.sim.mp_material_set(
                    solid,
                    0,
                    &[sp.rho, sp.e_mod, sp.nu, sp.sy, sp.h_iso, sp.sigma_inf, sp.voce_delta, sp.h_kin, hencky],
                )?;
                cx.ch(name, "equivalent plastic strain max", "-", Probe::MpPlastic(solid, mesh.elems.len(), 0));
                cx.ch(name, "equivalent plastic strain mean", "-", Probe::MpPlastic(solid, mesh.elems.len(), 1));
            }
            "Hyperelastic Mooney-Rivlin (multiphysics)" => {
                // Route Mooney-Rivlin through ChMaterial3DStressSignorini(c10, c01, 0, kappa) so arbitrary real
                // signs of C10/C01 (including negative C10 or C01 fits) work with closed-form analytic tangents.
                cx.sim.mp_signorini_add(solid, sp.rho, sp.c10, sp.c01, 0.0, sp.kappa)?;
            }
            "Signorini (multiphysics)" => {
                cx.sim.mp_signorini_add(solid, sp.rho, sp.c10, sp.c01, sp.c20, sp.kappa)?;
            }
            "Creep (multiphysics)" => {
                let law = match sp.creep_law.as_str() {
                    "Time-hardening" => 1,
                    "Strain-hardening" => 2,
                    _ => 0,
                };
                cx.sim.mp_creep_add(solid, sp.rho, sp.e_mod, sp.nu, sp.creep_a, sp.creep_n, sp.creep_m, law)?;
                cx.ch(name, "equivalent creep strain max", "-", Probe::MpPlastic(solid, mesh.elems.len(), 0));
                cx.ch(name, "equivalent creep strain mean", "-", Probe::MpPlastic(solid, mesh.elems.len(), 1));
            }
            "Hyperelastic Ogden (multiphysics)" => {
                let mut v = vec![sp.rho, sp.kappa];
                for (mu, a) in [(sp.ogden_mu1, sp.ogden_a1), (sp.ogden_mu2, sp.ogden_a2), (sp.ogden_mu3, sp.ogden_a3)] {
                    if mu != 0.0 {
                        v.push(mu);
                        v.push(a);
                    }
                }
                cx.sim.mp_material_set(solid, 2, &v)?;
            }
            _ => {}
        }
        cx.mp_solids.push(solid);
        if has_contact_opt {
            let ct_p = FeContactParams::try_read(p)?;
            let ty = if ct_p.contact.starts_with("Node") { 0 } else { 1 };
            cx.sim.mp_contact(
                solid,
                ty,
                ct_p.contact_radius,
                ct_p.contact_friction,
                ct_p.contact_young,
                ct_p.contact_restitution,
                ct_p.contact_rolling_friction,
                ct_p.contact_spinning_friction,
            )?;
            fe_contact_part = Some(-solid - 1);
        }
        // stress of deforming parts: the multiphysics solid as stress part −solid − 1 (`omp_fe_part_stress_kind`)
        let stress = (mode != 0).then(|| {
            cx.stress_parts.push((-solid - 1, mesh.elems.len()));
            cx.stress_parts.len() - 1
        });
        if physics == "Elastoplastic J2 (multiphysics)"
            && let Some(si) = stress
        {
            cx.plastic_parts.push((si, solid, mesh.elems.len()));
        }
        ((0..mesh.nodes.len() as i32).collect(), Some(solid), stress, None)
    } else {
        let has_contact = has_contact_opt;
        let mesh_id = if reduce {
            let red_p = if user_reduce { Some(FeReductionParams::try_read(p)?) } else { None };
            let method = if red_p.as_ref().is_some_and(|r| r.reduction == "Herting") { 1 } else { 0 };
            if resolved.iter().all(|ri| ri.nodes.is_empty()) {
                return Err("modal reduction needs at least one geometry interface (boundary nodes)".into());
            }
            let req_modes = if let Some(ref r) = red_p {
                r.n_modes as i32
            } else {
                let target = if cx.opts.rt_modal_modes > 0 { cx.opts.rt_modal_modes } else { 8 };
                let dof_per_node = if code >= 40 { 3 } else { 6 };
                let max_cb_modes = ((n_internal * dof_per_node).saturating_sub(2) / 2).max(1) as i32;
                target.clamp(1, max_cb_modes)
            };
            let (ray_alpha, ray_beta) = match &part_params {
                PartParams::Line(lp) => (lp.alpha, lp.beta),
                PartParams::Shell(sp) => (0.0, sp.beta),
                PartParams::Solid(sp) => (sp.ray_alpha, sp.beta),
            };
            let static_correction = red_p.as_ref().map(|r| r.static_correction).unwrap_or(true);
            let modal_zeta = red_p.as_ref().map(|r| r.modal_zeta.max(0.0)).unwrap_or(0.0);
            let red_label = if method == 1 { "Herting" } else { "Craig-Bampton" };
            let tag = if user_reduce { "" } else { ", RT auto-reduced" };
            cx.log.push(format!("{name}: reduced with Chrono::Modal ({req_modes} modes, {red_label}{tag})"));
            let mid = cx.sim.mesh_add_modal(gravity, req_modes, method, ray_alpha, ray_beta)?;
            cx.sim.mesh_set_modal_options(mid, static_correction, modal_zeta)?;
            mid
        } else if has_contact {
            // Contact surfaces (AddAllNodes/AddAllSegments/AddFacesFromBoundary) bind to an entire ChMesh,
            // so contacting FE parts keep a dedicated ChMesh.
            cx.sim.mesh_add(gravity)?
        } else if let Some(&id) = cx.shared_fe_meshes.get(&(gravity, scalar)) {
            id
        } else {
            let id = cx.sim.mesh_add(gravity)?;
            cx.shared_fe_meshes.insert((gravity, scalar), id);
            id
        };
        let layup = if let PartParams::Shell(sp) = &part_params {
            crate::materials::parse_layup(&sp.layup).map_err(|e| format!("{name}: layup: {e}"))?
        } else {
            vec![]
        };
        let (first, n, pid) = if layup.is_empty() {
            cx.sim.fe_part_add(
                mesh_id,
                code,
                &xyz,
                Some(&dirs),
                if reduce { Some(&boundary) } else { None },
                &conn,
                npe,
                &mat,
            )?
        } else {
            cx.log.push(format!(
                "{name}: laminate of {} plies, h = {:.4e} m",
                layup.len(),
                crate::materials::layup_thickness(&layup)
            ));
            let plies = crate::materials::layup_ply_table(&layup, mat[11]);
            cx.sim.fe_shell_laminate_add(
                mesh_id,
                code,
                &xyz,
                Some(&dirs),
                if reduce { Some(&boundary) } else { None },
                &conn,
                npe,
                &plies,
                crate::materials::LAYUP_STRIDE,
                None,
            )?
        };
        if reduce {
            cx.modal_node_ranges.push((first, n));
        }
        if let PartParams::Line(lp) = &part_params
            && lp.vel != [0.0; 3]
        {
            cx.sim.nodes_set_vel(first, n, lp.vel)?;
        }
        if let PartParams::Solid(sp) = &part_params
            && !scalar
            && sp.vel != [0.0; 3]
        {
            cx.sim.fea_init_vel(pid, sp.vel)?;
        }
        if has_contact {
            let ct_p = FeContactParams::try_read(p)?;
            let ty = if ct_p.contact.starts_with("Node") {
                0
            } else if ct_p.contact.starts_with("Segments") {
                2
            } else {
                1
            };
            cx.sim.fe_contact_restitution(
                mesh_id,
                ty,
                ct_p.contact_radius,
                ct_p.contact_friction,
                ct_p.contact_young,
                ct_p.contact_restitution,
                ct_p.contact_rolling_friction,
                ct_p.contact_spinning_friction,
            )?;
            fe_contact_part = Some(pid);
        }
        let gid: Vec<i32> = if n as usize == mesh.nodes.len() {
            (first..first + n).collect()
        } else {
            // IGA control points: map every mesh node to the nearest created node
            let created: Vec<[f64; 3]> = (first..first + n)
                .map(|i| {
                    let q = cx.sim.node_get(i);
                    [q[0], q[1], q[2]]
                })
                .collect();
            mesh.nodes
                .iter()
                .map(|q| {
                    let (k, _) = created
                        .iter()
                        .enumerate()
                        .min_by(|a, b| norm(sub(*a.1, *q)).partial_cmp(&norm(sub(*b.1, *q))).unwrap())
                        .unwrap();
                    first + k as i32
                })
                .collect()
        };
        let stress = if (40..=46).contains(&code) || (20..=24).contains(&code) || (0..=7).contains(&code) {
            cx.stress_parts.push((pid, mesh.elems.len()));
            Some(cx.stress_parts.len() - 1)
        } else {
            None
        };
        let mut efield_idx = None;
        if scalar {
            cx.has_field = true;
            if physics.contains("electro")
                && let PartParams::Solid(sp) = &part_params
            {
                efield_idx = Some(cx.electro.len());
                let eb = crate::fe::electro::Builder::new(name, pid, first, &mesh, sp.eps, sp.sigma)?
                    .with_thermal(comp.id, sp.sigma_tc, sp.t_ref)
                    .with_electro_force(sp.electro_force);
                cx.electro.push(eb);
            }
        }
        if matches!(code, 0..=8) {
            section_part = Some(pid);
        }
        if matches!(code, 0..=5)
            && let PartParams::Line(lp) = &part_params
        {
            // stress recovery data of the Beam Stress Monitor: the section's own, unless overridden
            let (wy, wz) = (lp.wy, lp.wz);
            let (c0, a0, i0) = if lp.section == "Circular" {
                (0.5 * wy, std::f64::consts::PI * wy * wy / 4.0, std::f64::consts::PI * wy.powi(4) / 64.0)
            } else {
                (0.5 * wy, wy * wz, wz * wy.powi(3) / 12.0)
            };
            let pick = |v: f64, d: f64| if v > 0.0 { v } else { d };
            cx.beam_parts.push((pid, pick(lp.stress_c, c0), pick(lp.stress_area, a0), pick(lp.stress_inertia, i0)));
        }
        (gid, None, stress, efield_idx)
    };
    let rot = matches!(code, 0..=3 | 20);
    let thermal = mp_mode.map(|m| m <= 1).unwrap_or(false) || (scalar && !physics.contains("electro"));
    // per-node volume shares (scalar heat sources)
    let mut node_vol = vec![0.0; mesh.nodes.len()];
    if part_dim == PartDim::Solid {
        let mut elem_vols = if thermal { Vec::with_capacity(mesh.elems.len()) } else { Vec::new() };
        for e in &mesh.elems {
            let q = |k: usize| mesh.nodes[e[k] as usize];
            let v = match shape.linear() {
                ElemShape::Tet4 => fe::tet_volume(q(0), q(1), q(2), q(3)).abs(),
                _ => {
                    let d = sub(q(6), q(0));
                    (d[0] * d[1] * d[2]).abs()
                }
            };
            if thermal {
                elem_vols.push(v);
            }
            for k in e {
                node_vol[*k as usize] += v / e.len() as f64;
            }
        }
        if thermal {
            cx.thermal_fe_parts.push(crate::fe::electro::ThermalFePart {
                comp_id: comp.id,
                name: name.to_string(),
                mp,
                first: if mp.is_some() { 0 } else { gid.first().copied().unwrap_or(0) },
                nodes: mesh.nodes.clone(),
                elems: mesh.elems.clone(),
                elem_vols,
            });
        }
    }
    let mut out = vec![];
    for ri in &resolved {
        let ids: Vec<i32> = ri.nodes.iter().map(|n| gid[*n as usize]).collect();
        if ids.len() == 1 && mp.is_none() && !scalar {
            out.push((ri.name.clone(), Target::Node(ids[0], rot)));
            continue;
        }
        let pos: Vec<[f64; 3]> = ri.nodes.iter().map(|n| mesh.nodes[*n as usize]).collect();
        let mut s = node_set(format!("{name}:{}", ri.name), ids, pos, mp, rot, scalar, thermal);
        s.node_vol = ri.nodes.iter().map(|n| node_vol[*n as usize]).collect();
        s.part_dim = match part_dim {
            PartDim::Line => 1,
            PartDim::Shell => 2,
            PartDim::Solid => 3,
        };
        let set: std::collections::HashSet<u32> = ri.nodes.iter().copied().collect();
        match &part_params {
            PartParams::Solid(_) => {
                for f in ri.facets.iter().filter_map(|i| rb_facets.get(*i)) {
                    s.facets.push((f.nodes.iter().map(|n| gid[*n as usize]).collect(), mesh.facet_area(f)));
                    let nc = if shape.linear() == ElemShape::Tet4 { 3 } else { 4 };
                    s.facet_elems.push((f.elem as i32, f.nodes[..nc].iter().map(|n| *n as i32).collect()));
                }
                for (ei, e) in mesh.elems.iter().enumerate() {
                    if e.iter().all(|n| set.contains(n)) {
                        s.elems.push(ei as i32);
                    }
                }
            }
            PartParams::Shell(sp) => {
                s.section = Some((false, sp.t, 0.0, [0.0; 3]));
                for (ei, e) in mesh.elems.iter().enumerate() {
                    if e.iter().all(|n| set.contains(n)) {
                        let a = mesh.elem_area(ei);
                        let nn = mesh.normals[e[0] as usize];
                        s.facets.push((e.iter().map(|n| gid[*n as usize]).collect(), scale(nn, a)));
                    }
                }
            }
            PartParams::Line(lp) => {
                // line elements (end nodes: the first two of Chrono's node order) and the section for fluid loads
                for e in &mesh.elems {
                    if e.len() >= 2 && e.iter().all(|n| set.contains(n)) {
                        s.segs.push([gid[e[0] as usize], gid[e[1] as usize]]);
                    }
                }
                s.segs.retain(|g| g[0] != g[1]);
                s.section = match label.as_str() {
                    "Spring-damper" => None,
                    "ANCF cable" | "Truss bar" => Some((true, lp.d, lp.d, [0.0, 1.0, 0.0])),
                    _ => Some((lp.section == "Circular", lp.wy, lp.wz, lp.ydir)),
                };
            }
        }
        out.push((ri.name.clone(), Target::Set(Arc::new(s))));
    }
    // visual
    let mut tri_elem = vec![];
    match part_dim {
        PartDim::Solid => {
            for f in &mesh.bfaces {
                let k = if shape.linear() == ElemShape::Tet4 { 1 } else { 2 };
                for _ in 0..k {
                    tri_elem.push(f.elem);
                }
            }
        }
        PartDim::Shell => {
            for (ei, _) in mesh.elems.iter().enumerate() {
                let k = if shape.linear() == ElemShape::Tri3 { 1 } else { 2 };
                for _ in 0..k {
                    tri_elem.push(ei as u32);
                }
            }
        }
        PartDim::Line => {}
    }
    let color = match part_dim {
        PartDim::Line => [90, 200, 110],
        PartDim::Shell => [150, 180, 210],
        PartDim::Solid => [170, 170, 200],
    };
    let src = match mp {
        Some(_) => NodeSrc::Mp(cx.mp_solids.len() - 1),
        None => NodeSrc::Global,
    };
    let line_radius = if let PartParams::Line(lp) = &part_params {
        match label.as_str() {
            "Spring-damper" => 0.0,
            "ANCF cable" | "Truss bar" => 0.5 * lp.d,
            _ => {
                if lp.section == "Circular" {
                    0.5 * lp.wy
                } else {
                    0.5 * lp.wy.max(lp.wz)
                }
            }
        }
    } else {
        0.0
    };
    let node_ids = Arc::new(gid.clone());
    if part_dim == PartDim::Solid {
        let vol = super::build_fe_volume_cells(comp.id, name.into(), src, &mesh, Arc::clone(&node_ids));
        if !vol.vtk_types.is_empty() {
            cx.fe_volumes.push(vol);
        }
    }
    cx.visuals.push(Visual::Mesh {
        comp: comp.id,
        src,
        nodes: node_ids,
        tris: Arc::new(mesh.tris.clone()),
        tri_elem: Arc::new(tri_elem),
        lines: Arc::new(mesh.lines.clone()),
        color,
        name: name.into(),
        stress,
        scalar,
        efield: efield_idx,
        line_radius: line_radius as f32,
    });
    // channels
    let mut whole = node_set(format!("{name}:all"), gid.clone(), mesh.nodes.clone(), mp, rot, scalar, thermal);
    // linear solid elements: lumped nodal volumes weight the mean temperature of the part
    if part_dim == PartDim::Solid && mesh.elems.iter().all(|e| e.len() == 4 || e.len() == 8) {
        whole.node_vol = node_vol.clone();
    }
    cx.set_channels(name, "part", &whole);
    if thermal
        && let Some(m) = mp
        && let PartParams::Solid(sp) = &part_params
        && sp.k > 0.0
    {
        cx.ch(name, "max heat flux", "W/m²", Probe::MpHeatFlux(m, Arc::clone(&mesh), sp.k, 0));
        cx.ch(name, "mean heat flux", "W/m²", Probe::MpHeatFlux(m, Arc::clone(&mesh), sp.k, 1));
    }
    if let Some(si) = stress {
        let is_shell = mp.is_none() && (20..=24).contains(&code);
        stress_channels(cx, name, si, is_shell);
    }
    if let Some(cpid) = fe_contact_part {
        cx.ch(name, "FE contact normal force (sum)", "N", Probe::FeContact(cpid, 0));
        cx.ch(name, "FE contact tangential force (sum)", "N", Probe::FeContact(cpid, 1));
        cx.ch(name, "FE contact max pressure", "Pa", Probe::FeContact(cpid, 2));
    }
    if let Some(pid) = section_part {
        section_channels(cx, name, pid, section_code);
    }
    for (interface, t) in &out {
        match t {
            Target::Set(s) => cx.set_channels(name, interface, s),
            Target::Node(n, _) => cx.node_disp_channels(name, interface, *n),
            _ => {}
        }
    }
    Ok(out)
}

/// Splits the nearly rectangular lattice cells of a triangle mesh (pairs of triangles forming a cell) along parallel
/// diagonals; returns the number of flipped cells. BST shells recover the curvature of an element from its six
/// patch nodes, which has soft modes on lattices with alternating ("union jack") diagonals: a simply supported
/// square plate deflects about 1.7× the plate-theory value there, and does not converge with mesh refinement.
fn bst_parallel_diagonals(mesh: &mut fe::Mesh) -> usize {
    if mesh.shape != ElemShape::Tri3 {
        return 0;
    }
    // a generic direction: of the two diagonals of every cell of a lattice, the one closer to it is kept
    let u = [0.802, 0.535, 0.267];
    let p = |i: u32| mesh.nodes[i as usize];
    let len = |a: [f64; 3]| norm(a);
    let mut edge: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    for (ei, e) in mesh.elems.iter().enumerate() {
        for k in 0..3 {
            edge.entry((e[k].min(e[(k + 1) % 3]), e[k].max(e[(k + 1) % 3]))).or_default().push(ei);
        }
    }
    let mut used = vec![false; mesh.elems.len()];
    let mut flips: Vec<(usize, usize, [u32; 3], [u32; 3])> = vec![];
    for ei in 0..mesh.elems.len() {
        for k in 0..3 {
            if used[ei] {
                break;
            }
            let e = &mesh.elems[ei];
            let (a, b, c) = (e[k], e[(k + 1) % 3], e[(k + 2) % 3]);
            let Some(&ej) = edge[&(a.min(b), a.max(b))].iter().find(|j| **j != ei) else { continue };
            if used[ej] {
                continue;
            }
            let Some(&d) = mesh.elems[ej].iter().find(|n| **n != a && **n != b) else { continue };
            let (ab, cd) = (sub(p(b), p(a)), sub(p(d), p(c)));
            let l = len(ab);
            let mid = sub(add(p(a), p(b)), add(p(c), p(d)));
            // a lattice cell, also after the mesher has moved its nodes (by up to ~0.3 element sizes):
            // diagonals of similar length that cross near their midpoints
            if (len(ab) - len(cd)).abs() > 0.3 * l || 0.5 * len(mid) > 0.3 * l {
                continue;
            }
            let dot = |v: [f64; 3]| (v[0] * u[0] + v[1] * u[1] + v[2] * u[2]).abs();
            if dot(cd) <= dot(ab) + 1e-6 * l {
                continue;
            }
            // only flips that keep the orientation of both triangles and do not make their smallest angle worse
            let nrm = cross(ab, sub(p(c), p(a)));
            let oriented = |x: u32, y: u32, z: u32| {
                let w = cross(sub(p(y), p(x)), sub(p(z), p(x)));
                w[0] * nrm[0] + w[1] * nrm[1] + w[2] * nrm[2] > 0.0
            };
            let min_angle = |x: u32, y: u32, z: u32| {
                [(x, y, z), (y, z, x), (z, x, y)]
                    .iter()
                    .map(|&(o, s, t)| {
                        let (e1, e2) = (sub(p(s), p(o)), sub(p(t), p(o)));
                        ((e1[0] * e2[0] + e1[1] * e2[1] + e1[2] * e2[2]) / (len(e1) * len(e2))).clamp(-1.0, 1.0).acos()
                    })
                    .fold(f64::INFINITY, f64::min)
            };
            if !oriented(a, d, c)
                || !oriented(d, b, c)
                || min_angle(a, d, c).min(min_angle(d, b, c)) < 0.7 * min_angle(a, b, c).min(min_angle(b, a, d))
            {
                continue;
            }
            // a-b-c and b-a-d become a-d-c and d-b-c (same orientation)
            flips.push((ei, ej, [a, d, c], [d, b, c]));
            used[ei] = true;
            used[ej] = true;
        }
    }
    for (ei, ej, ti, tj) in &flips {
        mesh.elems[*ei] = ti.to_vec();
        mesh.elems[*ej] = tj.to_vec();
    }
    flips.len()
}
