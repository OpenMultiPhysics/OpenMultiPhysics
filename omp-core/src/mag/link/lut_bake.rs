use super::build::{
    build_domain_mesh, compute_pm_dir_2d, magnetic_nets, outer_boundary_nodes, parse_pm_spec, parse_regions_json,
    resolve_region_list, split_sliding_meshes,
};
use super::{MachineLut, default_core_loss_speed_exp};
use crate::fe::ElemShape;
use crate::mag::fem2d::{Bc2D, Fem2dModel, Fem2dSolution, RegionProp2D, Winding2D};
use crate::mag::force::{arkkio_torque_2d, mst_circle_2d};
use crate::mag::is_magnetic;
use crate::mag::materials::BhCurve;
use crate::mag::sliding::{SlidingGeometry, SlidingInterface, SlidingModel2D};
use crate::model::{FnSpec, Project};
use crate::params::P;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;

pub(super) fn sliding_circular_torque(
    stator: &Fem2dModel,
    rotor: &Fem2dModel,
    last_stator: &Fem2dSolution,
    last_rotor: &Fem2dSolution,
    center: [f64; 2],
    radius: f64,
    air_region_ids: &[u32],
    sym_mult: f64,
) -> f64 {
    let r_mid = radius;
    let air_set: HashSet<u32> = air_region_ids.iter().copied().collect();
    let elem_c_r = |m: &Fem2dModel, ei: usize| {
        let e = &m.elems[ei];
        let cx = (m.nodes[e[0]][0] + m.nodes[e[1]][0] + m.nodes[e[2]][0]) / 3.0;
        let cy = (m.nodes[e[0]][1] + m.nodes[e[1]][1] + m.nodes[e[2]][1]) / 3.0;
        (cx - center[0]).hypot(cy - center[1])
    };
    let is_air = |m: &Fem2dModel, rid: u32| -> bool {
        if !air_set.is_empty() {
            air_set.contains(&rid)
        } else {
            m.regions
                .get(&rid)
                .is_some_and(|rp| rp.mat.pm.is_none() && rp.j_src == 0.0 && rp.mat.name.eq_ignore_ascii_case("Air"))
        }
    };
    let mut r_in = 0.0f64;
    for ei in 0..rotor.elems.len() {
        let rid = rotor.mesh.elem_region_of(ei);
        if !is_air(rotor, rid) {
            let e = &rotor.elems[ei];
            for &ni in &e[..3] {
                let rv = (rotor.nodes[ni][0] - center[0]).hypot(rotor.nodes[ni][1] - center[1]);
                if rv < r_mid - 1e-6 {
                    r_in = r_in.max(rv);
                }
            }
        }
    }
    if r_in <= 0.0 || r_in >= r_mid - 1e-5 {
        r_in = 0.95 * r_mid;
    }
    let mut r_out = f64::INFINITY;
    for ei in 0..stator.elems.len() {
        let rid = stator.mesh.elem_region_of(ei);
        if !is_air(stator, rid) {
            let e = &stator.elems[ei];
            for &ni in &e[..3] {
                let rv = (stator.nodes[ni][0] - center[0]).hypot(stator.nodes[ni][1] - center[1]);
                if rv > r_mid + 1e-6 {
                    r_out = r_out.min(rv);
                }
            }
        }
    }
    if !r_out.is_finite() || r_out <= r_mid + 1e-5 {
        r_out = 1.05 * r_mid;
    }
    let has_air = |m: &Fem2dModel, lo: f64, hi: f64| -> bool {
        (0..m.elems.len()).any(|ei| {
            let rid = m.mesh.elem_region_of(ei);
            if !is_air(m, rid) {
                return false;
            }
            let rc = elem_c_r(m, ei);
            rc > lo && rc < hi
        })
    };
    let air_opt = (!air_region_ids.is_empty()).then_some(air_region_ids);
    let mut wsum = 0.0;
    let mut tsum = 0.0;
    let dr_r = r_mid - r_in;
    if dr_r > 1e-6
        && has_air(rotor, r_in, r_mid)
        && let Ok(tr) = arkkio_torque_2d(rotor, last_rotor, center, r_in, r_mid, air_opt, sym_mult)
    {
        wsum += dr_r;
        tsum += tr * dr_r;
    }
    let dr_s = r_out - r_mid;
    if dr_s > 1e-6
        && has_air(stator, r_mid, r_out)
        && let Ok(ts) = arkkio_torque_2d(stator, last_stator, center, r_mid, r_out, air_opt, sym_mult)
    {
        wsum += dr_s;
        tsum += ts * dr_s;
    }
    if wsum > 0.0 {
        tsum / wsum
    } else {
        mst_circle_2d(stator, last_stator, center, r_mid * 1.005, 96).map(|l| l.torque[2]).unwrap_or(0.0)
    }
}

/// Result of baking a 2D sliding-band rotating electric machine into a [`MachineLut`].
#[derive(Clone, Debug)]
pub struct BakedMotorLut {
    pub lut: MachineLut,
    pub pole_pairs: i32,
    pub r_phase_ohm: f64,
    pub ld0_h: f64,
    pub lq0_h: f64,
    pub psif0_wb: f64,
    pub theta_d0_rad: f64,
    pub max_rel_error: f64,
    pub rms_rel_error: f64,
    pub check_points: usize,
}

pub(super) fn clarke_dq_forward(psi_vec: &[f64], n_w: usize, th_e: f64, seq_sign: f64) -> (f64, f64) {
    let (s, c) = th_e.sin_cos();
    let (alpha, beta) = if n_w >= 3 {
        let pa = psi_vec.first().copied().unwrap_or(0.0);
        let pb = psi_vec.get(1).copied().unwrap_or(0.0);
        let pc = psi_vec.get(2).copied().unwrap_or(0.0);
        ((2.0 / 3.0) * (pa - 0.5 * pb - 0.5 * pc), (2.0 / 3.0) * (0.5 * 3.0f64.sqrt() * (pb - pc)))
    } else if n_w == 2 {
        (psi_vec[0], psi_vec[1])
    } else {
        (psi_vec.first().copied().unwrap_or(0.0), 0.0)
    };
    let pd = alpha * c + beta * s;
    let pq = seq_sign * (-alpha * s + beta * c);
    (pd, pq)
}

pub(super) fn dq_to_phase_currents(id: f64, iq: f64, n_w: usize, th_e: f64, seq_sign: f64) -> Vec<f64> {
    let iq_s = seq_sign * iq;
    let (s, c) = th_e.sin_cos();
    let mut w_cur = vec![0.0; n_w];
    if n_w == 1 {
        w_cur[0] = id * c - iq_s * s;
    } else if n_w == 2 {
        w_cur[0] = id * c - iq_s * s;
        w_cur[1] = id * s + iq_s * c;
    } else {
        for (m, w) in w_cur.iter_mut().enumerate().take(3) {
            let ang = th_e - (m as f64) * (2.0 * PI / 3.0);
            *w = id * ang.cos() - iq_s * ang.sin();
        }
    }
    w_cur
}

pub(super) fn magnetic_domain_children(project: &Project, domain_id: u32) -> Vec<&crate::model::Component> {
    let nets = magnetic_nets(project);
    let Some(dom_net) = nets.net(domain_id, "domain") else {
        return Vec::new();
    };
    let child_ids: HashSet<u32> = nets.members[dom_net].iter().map(|m| m.0).filter(|&cid| cid != domain_id).collect();
    project.components.iter().filter(|c| is_magnetic(&c.kind) && child_ids.contains(&c.id)).collect()
}

/// Pure-Rust parallel `(i_d, i_q, theta_mech)` FEA sweep of a `mag_domain_2d` sliding-band motor
/// into a validated [`MachineLut`], executed under [`crate::exec::run_with_budget`].
pub fn bake_sliding_motor_lut(
    project: &Project,
    domain_id: u32,
    case: usize,
    id_points: usize,
    iq_points: usize,
    theta_points: usize,
    i_max_override: Option<f64>,
) -> Result<BakedMotorLut, String> {
    let dom_comp = project
        .comp(domain_id)
        .filter(|c| c.kind == "mag_domain_2d")
        .ok_or_else(|| format!("component {domain_id} is not a mag_domain_2d"))?;
    let p = P { comp: dom_comp, project, case };
    let children = magnetic_domain_children(project, domain_id);
    let sl_comp = children
        .iter()
        .copied()
        .find(|c| {
            c.kind == "mag_motion_link" && {
                let sp = P { comp: c, project, case };
                sp.boolean("sliding_band") && sp.choice("motion") == "Rotation"
            }
        })
        .ok_or_else(|| format!("{}: no rotating sliding-band mag_motion_link found", dom_comp.name))?;

    let inline_regs = parse_regions_json(dom_comp, &p)?;
    let shape = if p.choice("elem") == "Tri6" { ElemShape::Tri6 } else { ElemShape::Tri3 };
    let size = p.num("size")?.max(1e-5);
    let depth = p.num("depth")?.max(1e-6);
    let (mesh, region_names, mut materials, _) = build_domain_mesh(dom_comp, &p, 2, shape, size, &inline_regs)?;
    let mut region_id_by_name: HashMap<String, u32> = HashMap::new();
    for (i, nm) in region_names.iter().enumerate() {
        region_id_by_name.insert(nm.to_ascii_lowercase(), i as u32);
    }

    let mut magnets = Vec::new();
    for ch in children.iter().copied().filter(|c| c.kind == "mag_magnet") {
        let cp = P { comp: ch, project, case };
        let rids = resolve_region_list(&cp.text("region"), &region_id_by_name);
        let spec = parse_pm_spec(&cp)?;
        for &rid in &rids {
            if let Some(m) = materials.get_mut(rid as usize) {
                m.bh = BhCurve::linear(spec.mu_rec);
                m.pm = Some(spec.clone());
            }
        }
        magnets.push((
            rids,
            cp.choice("dir_mode"),
            cp.vec3("dir").unwrap_or([0.0, 1.0, 0.0]),
            cp.int("pole_pairs").unwrap_or(4),
            cp.vec3("origin").unwrap_or([0.0; 3]),
            project.study.circuit.t_amb,
        ));
    }

    let sp = P { comp: sl_comp, project, case };
    let r_rids = {
        let t = sp.text("rotor_region");
        let v = resolve_region_list(&t, &region_id_by_name);
        if v.is_empty() { resolve_region_list(&sp.text("region"), &region_id_by_name) } else { v }
    };
    let mut air_rids = resolve_region_list(&sp.text("air_regions"), &region_id_by_name);
    if air_rids.is_empty() {
        for (i, mat) in materials.iter().enumerate() {
            if mat.pm.is_none() && mat.bh.is_linear() && region_names[i].to_ascii_lowercase().contains("air") {
                air_rids.push(i as u32);
            }
        }
    }
    let (stator_mesh, rotor_mesh, stator_edges, rotor_edges, _, _) = split_sliding_meshes(&mesh, &r_rids)?;
    let mut stator = Fem2dModel::new(stator_mesh, depth)?;
    let mut rotor = Fem2dModel::new(rotor_mesh, depth)?;

    for (i, mat) in materials.iter().enumerate() {
        let mut rp = RegionProp2D {
            mat: mat.clone(),
            sigma_override: inline_regs.get(i).and_then(|ir| ir.sigma),
            temp_c: project.study.circuit.t_amb,
            pm_dir: inline_regs.get(i).and_then(|ir| ir.pm_dir).map(|d| [d[0], d[1]]),
            j_src: inline_regs.get(i).and_then(|ir| ir.j_src).unwrap_or(0.0),
        };
        for m in &magnets {
            if m.0.contains(&(i as u32)) {
                rp.temp_c = m.5;
            }
        }
        stator.set_region(i as u32, rp.clone());
        rotor.set_region(i as u32, rp);
    }

    let fill_pm_dirs = |m: &mut Fem2dModel| -> Result<(), String> {
        let mut dirs = vec![None; m.elems.len()];
        for (ei, elem) in m.elems.iter().enumerate() {
            let rid = m.mesh.elem_region_of(ei);
            if let Some(pm) = magnets.iter().find(|pm| pm.0.contains(&rid)) {
                let cx_p = (m.nodes[elem[0]][0] + m.nodes[elem[1]][0] + m.nodes[elem[2]][0]) / 3.0;
                let cy_p = (m.nodes[elem[0]][1] + m.nodes[elem[1]][1] + m.nodes[elem[2]][1]) / 3.0;
                dirs[ei] = Some(compute_pm_dir_2d(&pm.1, pm.2, pm.3, pm.4, [cx_p, cy_p]));
            }
        }
        m.set_elem_pm_dirs(dirs)
    };
    fill_pm_dirs(&mut stator)?;
    fill_pm_dirs(&mut rotor)?;

    let shared_s_nodes: HashSet<u32> = stator_edges.iter().flat_map(|e| [e[0], e[1]]).collect();
    let outer_s_nodes: Vec<u32> =
        outer_boundary_nodes(&stator.mesh).into_iter().filter(|n| !shared_s_nodes.contains(n)).collect();
    if !outer_s_nodes.is_empty() {
        stator.add_bc(Bc2D::Dirichlet { nodes: outer_s_nodes.clone(), values: vec![0.0; outer_s_nodes.len()] });
    }

    let r_set: HashSet<u32> = r_rids.iter().copied().collect();
    let mut stator_winding_count = 0usize;
    let mut rotor_winding_count = 0usize;
    let mut r_sum = 0.0_f64;
    let mut r_cnt = 0usize;
    let mut i_peak_est = 0.0_f64;

    for ch in children.iter().copied().filter(|c| c.kind == "mag_winding") {
        let cp = P { comp: ch, project, case };
        let rids = resolve_region_list(&cp.text("region"), &region_id_by_name);
        let ret_rids = resolve_region_list(&cp.text("return_region"), &region_id_by_name);
        let on_rot = rids.iter().any(|r| r_set.contains(r));
        let polarity = if cp.int("polarity").unwrap_or(1) >= 0 { 1.0 } else { -1.0 };
        let mut arms: Vec<(u32, f64)> = rids.iter().map(|&r| (r, polarity)).collect();
        arms.extend(ret_rids.iter().map(|&r| (r, -polarity)));
        let r_dc = cp.num("r_dc")?.max(0.0);
        let r_end = cp.num("r_end")?.max(0.0);
        let turns = cp.num("turns")?.max(1.0);
        let sigma = cp.num("sigma")?.max(0.0);
        let fill = cp.num("fill").unwrap_or(0.5).clamp(0.05, 1.0);
        if !on_rot {
            let mut r_w = r_dc + r_end;
            if r_w <= 0.0 && sigma > 0.0 {
                let mut coil_area = 0.0;
                let reg_set: HashSet<u32> = arms.iter().map(|(r, _)| *r).collect();
                for (ei, elem) in stator.elems.iter().enumerate() {
                    if reg_set.contains(&stator.mesh.elem_region_of(ei)) {
                        let p0 = stator.nodes[elem[0]];
                        let p1 = stator.nodes[elem[1]];
                        let p2 = stator.nodes[elem[2]];
                        coil_area +=
                            0.5 * ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1])).abs();
                    }
                }
                if coil_area > 1e-12 {
                    let n_arms = arms.len().max(1) as f64;
                    r_w = n_arms * turns * turns * depth / (sigma * (coil_area / n_arms) * fill);
                }
            }
            if r_w > 0.0 {
                r_sum += r_w;
                r_cnt += 1;
            }
            let i_est = match cp.func("i_src") {
                FnSpec::Const { v } => v.abs(),
                FnSpec::Sine { amp, offset, .. } => amp.abs() + offset.abs(),
                FnSpec::Ramp { y0, slope } => y0.abs() + slope.abs(),
                FnSpec::Step { y0, y1, .. } => y0.abs().max(y1.abs()),
                FnSpec::Pulse { value, .. } => value.abs(),
                FnSpec::Table { pts } | FnSpec::File { pts, .. } => pts.iter().map(|q| q[1].abs()).fold(0.0, f64::max),
                FnSpec::Poly { c } => c.first().copied().unwrap_or(0.0).abs(),
            };
            i_peak_est = i_peak_est.max(i_est);
        }
        let w2 = Winding2D {
            name: ch.name.clone(),
            arms,
            turns,
            solid: cp.choice("type") == "Solid conductor",
            sigma,
            r_dc,
            r_end,
            l_end: cp.num("l_end")?.max(0.0),
            alpha_r: cp.num("alpha_r")?,
            t_ref: cp.num("T_ref")?,
            temp_c: project.study.circuit.t_amb,
        };
        if on_rot {
            rotor.add_winding(w2);
            rotor_winding_count += 1;
        } else {
            stator.add_winding(w2);
            stator_winding_count += 1;
        }
    }
    if stator_winding_count == 0 {
        return Err(format!("{}: no stator mag_winding children found for LUT extraction", dom_comp.name));
    }

    let origin = sp.vec3("origin").unwrap_or([0.0; 3]);
    let center = [origin[0], origin[1]];
    let gap_radius = sp.num("gap_radius")?.max(1e-6);
    let sym_mult = sp.num("sym_mult").unwrap_or(1.0).max(1.0);
    let geom =
        SlidingGeometry::Circular { center, radius: gap_radius, period_rad: 2.0 * PI / sym_mult, anti_periodic: false };
    let mut base_model = SlidingModel2D::new(stator, rotor, SlidingInterface { geom, stator_edges, rotor_edges });
    base_model.prepare()?;

    let pole_pairs = magnets
        .iter()
        .find(|m| m.1 == "Radial" || m.1 == "Halbach")
        .or_else(|| magnets.first())
        .map(|m| m.3.max(1))
        .unwrap_or_else(|| (sym_mult.round() as i32).max(1));
    let pp = pole_pairs as f64;
    let r_phase_ohm = if r_cnt > 0 { (r_sum / r_cnt as f64).max(1e-4) } else { 0.5 };
    let foc_imax = project
        .components
        .iter()
        .filter(|c| c.kind == "el_foc")
        .filter_map(|c| P { comp: c, project, case }.num("i_max").ok())
        .fold(0.0_f64, f64::max);
    let i_max = i_max_override.unwrap_or_else(|| (1.25 * i_peak_est.max(foc_imax)).max(10.0)).max(1.0);

    // Probe zero-current PM flux alignment and electrical rotation direction.
    let rc_zero = vec![0.0; rotor_winding_count];
    let sc_zero = vec![0.0; stator_winding_count];
    let sol0 = base_model.solve_static(0.0, &sc_zero, &rc_zero)?;
    let (pa0, pb0) = clarke_dq_forward(&sol0.stator.winding_flux_linkage, stator_winding_count, 0.0, 1.0);
    let (theta_d0_rad, seq_sign) = if pa0.hypot(pb0) > 1e-12 {
        let th0 = pb0.atan2(pa0);
        let dth_probe = (0.05 / pp).min(0.25 * std::f64::consts::TAU / pp);
        let sol1 = base_model.solve_static(dth_probe, &sc_zero, &rc_zero)?;
        let (pa1, pb1) = clarke_dq_forward(&sol1.stator.winding_flux_linkage, stator_winding_count, 0.0, 1.0);
        let ang1 = pb1.atan2(pa1);
        let d_ang = (ang1 - th0 + PI).rem_euclid(2.0 * PI) - PI;
        (th0, if d_ang >= 0.0 { 1.0 } else { -1.0 })
    } else {
        (0.0, 1.0)
    };

    let nd = id_points.max(3);
    let nq = iq_points.max(3);
    let nt = theta_points.max(2);
    let id_grid: Vec<f64> = (0..nd).map(|i| -i_max + 2.0 * i_max * i as f64 / (nd - 1) as f64).collect();
    let iq_grid: Vec<f64> = (0..nq).map(|j| -i_max + 2.0 * i_max * j as f64 / (nq - 1) as f64).collect();
    let angles_rad: Vec<f64> = (0..nt).map(|k| (2.0 * PI / pp) * k as f64 / (nt - 1) as f64).collect();

    // Identify stator iron elements for Bertotti waveform core loss calculation.
    let stator_iron_elems: Vec<(usize, f64, f64)> = (0..base_model.stator.elems.len())
        .filter_map(|ei| {
            let rid = base_model.stator.mesh.elem_region_of(ei);
            let rp = base_model.stator.regions.get(&rid)?;
            if !rp.mat.bh.is_linear() && rp.mat.pm.is_none() {
                let e = &base_model.stator.elems[ei];
                let p0 = base_model.stator.nodes[e[0]];
                let p1 = base_model.stator.nodes[e[1]];
                let p2 = base_model.stator.nodes[e[2]];
                let area = 0.5 * ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1])).abs();
                let vol = area * base_model.stator.depth * rp.mat.k_stack;
                let kc = crate::mag::loss::lamination_kc(rp.mat.sigma.max(1e5), 0.35e-3);
                Some((ei, vol, kc))
            } else {
                None
            }
        })
        .collect();
    let fe_ref = 50.0_f64;
    let omega_ref = 2.0 * PI * fe_ref / pp;
    let t_wave: Vec<f64> = (0..nt).map(|k| (1.0 / fe_ref) * k as f64 / (nt - 1) as f64).collect();

    let jobs: Vec<(usize, usize)> = (0..nd).flat_map(|i| (0..nq).map(move |j| (i, j))).collect();
    struct GridCol {
        ii: usize,
        jj: usize,
        pd: Vec<f64>,
        pq: Vec<f64>,
        tq: Vec<f64>,
        core_w: f64,
        rotor_w: f64,
        ac_w: f64,
    }

    let results: Vec<Result<GridCol, String>> = crate::exec::run_with_budget(|| {
        jobs.par_iter()
            .map_init(
                || base_model.clone(),
                |model, &(ii, jj)| {
                    let id = id_grid[ii];
                    let iq = iq_grid[jj];
                    let mut pd_col = Vec::with_capacity(nt);
                    let mut pq_col = Vec::with_capacity(nt);
                    let mut tq_col = Vec::with_capacity(nt);
                    let mut rot_acc = 0.0;
                    let mut ac_acc = 0.0;
                    let mut bx_hist = vec![vec![0.0; nt]; stator_iron_elems.len()];
                    let mut by_hist = vec![vec![0.0; nt]; stator_iron_elems.len()];

                    for (kk, &th_mech) in angles_rad.iter().enumerate() {
                        let th_e = theta_d0_rad + seq_sign * pp * th_mech;
                        let sc = dq_to_phase_currents(id, iq, stator_winding_count, th_e, seq_sign);
                        let sol = model.solve_static(th_mech, &sc, &rc_zero)?;
                        let (pd, pq) =
                            clarke_dq_forward(&sol.stator.winding_flux_linkage, stator_winding_count, th_e, seq_sign);
                        let tz = sliding_circular_torque(
                            &model.stator,
                            &model.rotor,
                            &sol.stator,
                            &sol.rotor,
                            center,
                            gap_radius,
                            &air_rids,
                            sym_mult,
                        );
                        pd_col.push(pd);
                        pq_col.push(pq);
                        tq_col.push(tz);
                        rot_acc += sol.rotor.total_eddy_loss;
                        ac_acc += sol.stator.total_eddy_loss;
                        for (idx, &(ei, _, _)) in stator_iron_elems.iter().enumerate() {
                            if let Some(b) = sol.stator.elem_b.get(ei) {
                                bx_hist[idx][kk] = b[0];
                                by_hist[idx][kk] = b[1];
                            }
                        }
                    }

                    let mut core_w = 0.0;
                    if nt >= 3 && !stator_iron_elems.is_empty() {
                        for (idx, &(_, vol, kc)) in stator_iron_elems.iter().enumerate() {
                            let (phx, pcx, pex) = crate::mag::loss::bertotti_waveform_power_density(
                                120.0,
                                kc,
                                0.8,
                                1.8,
                                &t_wave,
                                &bx_hist[idx],
                            );
                            let (phy, pcy, pey) = crate::mag::loss::bertotti_waveform_power_density(
                                120.0,
                                kc,
                                0.8,
                                1.8,
                                &t_wave,
                                &by_hist[idx],
                            );
                            core_w += (phx + pcx + pex + phy + pcy + pey) * vol;
                        }
                    }

                    Ok(GridCol {
                        ii,
                        jj,
                        pd: pd_col,
                        pq: pq_col,
                        tq: tq_col,
                        core_w,
                        rotor_w: rot_acc / nt as f64,
                        ac_w: ac_acc / nt as f64,
                    })
                },
            )
            .collect()
    });

    let mut psi_d = vec![vec![vec![0.0; nt]; nq]; nd];
    let mut psi_q = vec![vec![vec![0.0; nt]; nq]; nd];
    let mut torque = vec![vec![vec![0.0; nt]; nq]; nd];
    let mut stator_core_loss_w = vec![vec![0.0; nq]; nd];
    let mut rotor_loss_w = vec![vec![0.0; nq]; nd];
    let mut winding_ac_loss_w = vec![vec![0.0; nq]; nd];

    for item in results {
        let c = item?;
        psi_d[c.ii][c.jj] = c.pd;
        psi_q[c.ii][c.jj] = c.pq;
        torque[c.ii][c.jj] = c.tq;
        stator_core_loss_w[c.ii][c.jj] = c.core_w;
        rotor_loss_w[c.ii][c.jj] = c.rotor_w;
        winding_ac_loss_w[c.ii][c.jj] = c.ac_w;
    }

    let has_core = stator_core_loss_w.iter().any(|r| r.iter().any(|&v| v > 0.0));
    let has_rotor = rotor_loss_w.iter().any(|r| r.iter().any(|&v| v > 0.0));
    let has_ac = winding_ac_loss_w.iter().any(|r| r.iter().any(|&v| v > 0.0));

    let lut = MachineLut {
        domain: dom_comp.name.clone(),
        pole_pairs,
        angles_rad: angles_rad.clone(),
        id_grid: id_grid.clone(),
        iq_grid: iq_grid.clone(),
        psi_d,
        psi_q,
        torque,
        stator_core_loss_w: if has_core { stator_core_loss_w } else { Vec::new() },
        rotor_loss_w: if has_rotor { rotor_loss_w } else { Vec::new() },
        winding_ac_loss_w: if has_ac { winding_ac_loss_w } else { Vec::new() },
        loss_ref_speed_rad_s: if has_core || has_rotor || has_ac { omega_ref } else { 0.0 },
        core_loss_speed_exp: default_core_loss_speed_exp(),
    };
    lut.validate()?;
    let (ld0_h, lq0_h, psif0_wb) = lut.linear_equivalent();

    // Validate against held-out FOM cell midpoints in parallel (deduplicated so small grids
    // never double-count cells or bias RMS error).
    let mut val_cells = std::collections::BTreeSet::new();
    let i_pick = [nd / 4, nd / 2, (3 * nd / 4).min(nd - 2)];
    let j_pick = [nq / 4, nq / 2, (3 * nq / 4).min(nq - 2)];
    for &ii in &i_pick {
        let i0 = ii.min(nd - 2);
        for &jj in &j_pick {
            let j0 = jj.min(nq - 2);
            let k0 = ((ii + jj) % (nt - 1)).min(nt - 2);
            val_cells.insert((i0, j0, k0));
        }
    }
    let val_pts: Vec<(f64, f64, f64)> = val_cells
        .into_iter()
        .map(|(i0, j0, k0)| {
            (
                0.5 * (id_grid[i0] + id_grid[i0 + 1]),
                0.5 * (iq_grid[j0] + iq_grid[j0 + 1]),
                0.5 * (angles_rad[k0] + angles_rad[k0 + 1]),
            )
        })
        .collect();
    let val_res: Vec<Result<(f64, f64, f64, f64, f64, f64), String>> = crate::exec::run_with_budget(|| {
        val_pts
            .par_iter()
            .map_init(
                || base_model.clone(),
                |model, &(id, iq, th_mech)| {
                    let th_e = theta_d0_rad + seq_sign * pp * th_mech;
                    let sc = dq_to_phase_currents(id, iq, stator_winding_count, th_e, seq_sign);
                    let sol = model.solve_static(th_mech, &sc, &rc_zero)?;
                    let (pd_fom, pq_fom) =
                        clarke_dq_forward(&sol.stator.winding_flux_linkage, stator_winding_count, th_e, seq_sign);
                    let tq_fom = sliding_circular_torque(
                        &model.stator,
                        &model.rotor,
                        &sol.stator,
                        &sol.rotor,
                        center,
                        gap_radius,
                        &air_rids,
                        sym_mult,
                    );
                    let sample = lut.eval(id, iq, th_mech);
                    Ok((pd_fom, pq_fom, tq_fom, sample.psi[0], sample.psi[1], sample.torque))
                },
            )
            .collect()
    });

    let mut psi_scale = psif0_wb.abs().max(1e-6);
    let mut tq_scale = 1e-6_f64;
    let mut pairs = Vec::with_capacity(val_res.len());
    for r in val_res {
        let tup = r?;
        psi_scale = psi_scale.max(tup.0.abs()).max(tup.1.abs());
        tq_scale = tq_scale.max(tup.2.abs());
        pairs.push(tup);
    }
    let mut max_rel_error = 0.0_f64;
    let mut sq_sum = 0.0_f64;
    let mut count = 0usize;
    for (pd_f, pq_f, tq_f, pd_l, pq_l, tq_l) in &pairs {
        let ed = (pd_l - pd_f).abs() / psi_scale;
        let eq = (pq_l - pq_f).abs() / psi_scale;
        let et = (tq_l - tq_f).abs() / tq_scale;
        max_rel_error = max_rel_error.max(ed).max(eq).max(et);
        sq_sum += ed * ed + eq * eq + et * et;
        count += 3;
    }
    let rms_rel_error = (sq_sum / count.max(1) as f64).sqrt();

    Ok(BakedMotorLut {
        lut,
        pole_pairs,
        r_phase_ohm,
        ld0_h,
        lq0_h,
        psif0_wb,
        theta_d0_rad,
        max_rel_error,
        rms_rel_error,
        check_points: pairs.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::super::build::{TEST_KINDS, random_mag_project};
    use super::*;
    use crate::comp_types::Domain;
    use crate::library;

    /// Former child look-up of a magnetic domain, verbatim.
    fn legacy_children(project: &Project, domain_id: u32) -> Vec<u32> {
        fn find_uf(p: &mut [usize], mut i: usize) -> usize {
            while p[i] != i {
                p[i] = p[p[i]];
                i = p[i];
            }
            i
        }
        let mag_comps: Vec<&crate::model::Component> =
            project.components.iter().filter(|c| is_magnetic(&c.kind)).collect();
        let mut keys: Vec<(u32, String)> = Vec::new();
        for c in &mag_comps {
            for iface in library::interfaces_of(c) {
                if iface.domain == Domain::Magnetic {
                    keys.push((c.id, iface.name.clone()));
                }
            }
        }
        let key_idx: HashMap<(u32, String), usize> = keys.iter().cloned().enumerate().map(|(i, k)| (k, i)).collect();
        let mut parent: Vec<usize> = (0..keys.len()).collect();
        for con in &project.connections {
            if let (Some(&ia), Some(&ib)) = (
                key_idx.get(&(con.a.comp, con.a.interface.clone())),
                key_idx.get(&(con.b.comp, con.b.interface.clone())),
            ) {
                let ra = find_uf(&mut parent, ia);
                let rb = find_uf(&mut parent, ib);
                parent[ra] = rb;
            }
        }
        let Some(&dom_idx) = key_idx.get(&(domain_id, "domain".to_string())) else {
            return Vec::new();
        };
        let dom_root = find_uf(&mut parent, dom_idx);
        let mut child_ids = HashSet::new();
        for (i, (cid, _)) in keys.iter().enumerate() {
            if *cid != domain_id && find_uf(&mut parent, i) == dom_root {
                child_ids.insert(*cid);
            }
        }
        mag_comps.into_iter().filter(|c| child_ids.contains(&c.id)).map(|c| c.id).collect()
    }

    #[test]
    fn domain_children_match_the_former_look_up_on_generated_graphs() {
        let mut with_children = 0;
        for seed in 0..400u64 {
            let p = random_mag_project(seed, TEST_KINDS);
            for c in &p.components {
                let now: Vec<u32> = magnetic_domain_children(&p, c.id).iter().map(|k| k.id).collect();
                let before = legacy_children(&p, c.id);
                assert_eq!(now, before, "seed {seed} component {}", c.id);
                if !now.is_empty() {
                    with_children += 1;
                }
            }
        }
        assert!(with_children > 5, "{with_children}");
    }
}
