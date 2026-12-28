use super::build::{compute_pm_dir_2d, compute_pm_dir_3d, dot3, norm3, sliding_shift_for_motion, sub3, unit3};
use super::lut_bake::sliding_circular_torque;
use super::summary::{infer_airgap_radii, sample_domain_probe};
use super::{DomainSolver, FeDomain, Island0D, MagCircuitPort, MagRuntime, MotionTarget};
use crate::circuit::engine::{Circuit, Coef, Kind};
use crate::circuit::waveform::Waveform;
use crate::fe::Mesh;
use crate::mag::biotsavart::{BiotSavartField, BiotSavartSource, CircularLoop, CoaxialSolenoid, RectCoilLoop};
use crate::mag::fem2d::{Fem2dSolution, TransientExcitation};
use crate::mag::fem3d_edge::{
    EdgeCoilExcitation, EdgeCoilSpec, EdgeStaticCache, EdgeStaticConfig, EdgeTransientStepConfig,
    edge_unit_load_dots, edge_unit_load_vector, extract_edge_inductance_matrix, force_mst_edge,
    force_virtual_work_edge, lorentz_force_and_torque, solve_edge_static_cached,
    solve_edge_static_with_windings_cached,
};
use crate::mag::fem3d_scalar::{
    ScalarSolveConfig, force_mst_scalar, force_virtual_work_scalar,
    solve_scalar_3d_with_windings_cached,
};
use crate::mag::force::{
    EmLoad, arkkio_torque_2d, has_air_interface_3d, inductance_matrix_2d, inductance_matrix_axi, mst_circle_2d,
    nodal_forces_2d, nodal_forces_3d, nodal_forces_axi, virtual_work_2d, virtual_work_axi_fz,
};
use crate::mag::reluctance::{MagBranch, TransientMmfExcitation};
use crate::mag::sliding::SlidingGeometry;
use crate::mag::{MU0, wrench};
use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;

impl MagRuntime {
    /// Reads displacement `disp` [m or rad] for each 0D `mag_reluctance` motion link from Chrono.
    /// When `stator_body` or `stator_shaft` is wired, computes the relative motion `(mover - stator)`.
    pub(super) fn sync_0d_motion(&mut self, sim: &mut crate::chrono::Sim) {
        for isl in &mut self.islands {
            for g in &mut isl.gaps {
                let mover_disp = match &g.target {
                    MotionTarget::Shaft { sid, theta0, .. } => sim.shaft_get(*sid)[0] - *theta0,
                    MotionTarget::Body { bid, pos0, .. } => {
                        let b = sim.body_get(*bid);
                        let dx = [b[0] - pos0[0], b[1] - pos0[1], b[2] - pos0[2]];
                        dot3(dx, g.axis)
                    }
                    MotionTarget::FePart { set } if !set.nodes.is_empty() => {
                        let (disp, _, _, _, _) =
                            super::morph::read_fe_set_kinematics(sim, set, &[], [0.0; 3], g.axis, false, g.last_disp);
                        disp
                    }
                    _ => continue,
                };
                let stator_disp = match &g.reaction {
                    MotionTarget::Shaft { sid, theta0, .. } => sim.shaft_get(*sid)[0] - *theta0,
                    MotionTarget::Body { bid, pos0, .. } => {
                        let b = sim.body_get(*bid);
                        let dx = [b[0] - pos0[0], b[1] - pos0[1], b[2] - pos0[2]];
                        dot3(dx, g.axis)
                    }
                    MotionTarget::FePart { set } if !set.nodes.is_empty() => {
                        let (disp, _, _, _, _) =
                            super::morph::read_fe_set_kinematics(sim, set, &[], [0.0; 3], g.axis, false, 0.0);
                        disp
                    }
                    _ => 0.0,
                };
                g.last_disp = mover_disp - stator_disp;
            }
        }
    }

    /// Reads displacement & velocity for every FE `mag_motion_link` from Chrono, morphs FE-coupled
    /// magnetic domain meshes smoothly without element inversion, and updates sliding-band shifts
    /// (respecting the sign of `axis` and matching each band to its link).
    pub(super) fn sync_fe_motion(&mut self, sim: &mut crate::chrono::Sim) -> Result<(), String> {
        for dom in &mut self.domains {
            for mot in &mut dom.motions {
                if let Some((sid, _, th0)) = mot.target_shaft {
                    let s = sim.shaft_get(sid);
                    let mut disp = s[0] - th0;
                    let mut vel = s[1];
                    if mot.sliding_band
                        && let Some((rsid, _)) = mot.reaction_shaft
                    {
                        let rs = sim.shaft_get(rsid);
                        disp -= rs[0];
                        vel -= rs[1];
                    }
                    mot.last_disp = disp;
                    mot.last_vel = vel;
                } else if let Some((bid, pos0, _)) = mot.target_body {
                    let b = sim.body_get(bid);
                    let dx = [b[0] - pos0[0], b[1] - pos0[1], b[2] - pos0[2]];
                    if mot.rotational {
                        // Angle about `axis` since `body_q0`, continuous over several turns
                        let q = [b[3], b[4], b[5], b[6]];
                        let mut ang = wrench::angle_about_axis(q, mot.body_q0, mot.axis);
                        let mut vel = dot3([b[10], b[11], b[12]], mot.axis);
                        if mot.sliding_band
                            && let Some((rbid, _)) = mot.reaction_body
                        {
                            let rb = sim.body_get(rbid);
                            let rq = [rb[3], rb[4], rb[5], rb[6]];
                            ang -= wrench::angle_about_axis(rq, [1.0, 0.0, 0.0, 0.0], mot.axis);
                            vel -= dot3([rb[10], rb[11], rb[12]], mot.axis);
                        }
                        mot.last_disp = wrench::unwrap_angle(ang, mot.last_disp);
                        mot.last_vel = vel;
                    } else {
                        let mut disp = dot3(dx, mot.axis);
                        let mut vel = dot3([b[7], b[8], b[9]], mot.axis);
                        if mot.sliding_band
                            && let Some((rbid, _)) = mot.reaction_body
                        {
                            let rb = sim.body_get(rbid);
                            let rdx = [rb[0] - mot.origin[0], rb[1] - mot.origin[1], rb[2] - mot.origin[2]];
                            disp -= dot3(rdx, mot.axis);
                            vel -= dot3([rb[7], rb[8], rb[9]], mot.axis);
                        }
                        mot.last_disp = disp;
                        mot.last_vel = vel;
                    }
                }
                if let Some(set) = &mot.target_fe {
                    let (disp, vel, disp_nodes, quats, _) = super::morph::read_fe_set_kinematics(
                        sim,
                        set,
                        &mot.fe_q0,
                        mot.origin,
                        mot.axis,
                        mot.rotational,
                        mot.last_disp,
                    );
                    mot.fe_last_disp = disp_nodes;
                    mot.fe_last_q = quats;
                    if mot.target_shaft.is_none() && mot.target_body.is_none() {
                        mot.last_disp = disp;
                        mot.last_vel = vel;
                    }
                }
            }

            if !dom.morph_caches.is_empty() {
                let mut any_clamped = false;
                match &mut dom.solver {
                    DomainSolver::Planar { model, .. } => {
                        if let Some(cache) = dom.morph_caches.get_mut(0) {
                            let mut presc = Vec::new();
                            for mot in &dom.motions {
                                if mot.target_fe.is_some() {
                                    presc.extend(super::morph::motion_node_displacements(mot, cache.base_nodes()));
                                }
                            }
                            if let Some((pts, clamped)) = cache.compute_morphed_nodes(&presc)? {
                                any_clamped |= clamped;
                                for (i, p) in pts.iter().enumerate() {
                                    model.nodes[i] = [p[0], p[1]];
                                    model.mesh.nodes[i][0] = p[0];
                                    model.mesh.nodes[i][1] = p[1];
                                }
                                model.prepare()?;
                            }
                        }
                    }
                    DomainSolver::Axi { model, .. } => {
                        if let Some(cache) = dom.morph_caches.get_mut(0) {
                            let mut presc = Vec::new();
                            for mot in &dom.motions {
                                if mot.target_fe.is_some() {
                                    presc.extend(super::morph::motion_node_displacements(mot, cache.base_nodes()));
                                }
                            }
                            if let Some((pts, clamped)) = cache.compute_morphed_nodes(&presc)? {
                                any_clamped |= clamped;
                                for (i, p) in pts.iter().enumerate() {
                                    let r = p[0].max(0.0);
                                    model.nodes[i] = [r, p[1]];
                                    model.mesh.nodes[i][0] = r;
                                    model.mesh.nodes[i][1] = p[1];
                                }
                                model.prepare()?;
                            }
                        }
                    }
                    DomainSolver::PlanarSliding { model, .. } => {
                        let mut changed = false;
                        if let Some(cache) = dom.morph_caches.get_mut(0) {
                            let mut presc = Vec::new();
                            for mot in &dom.motions {
                                if mot.target_fe.is_some() && !mot.on_rotor {
                                    presc.extend(super::morph::motion_node_displacements(mot, cache.base_nodes()));
                                }
                            }
                            if let Some((pts, clamped)) = cache.compute_morphed_nodes(&presc)? {
                                any_clamped |= clamped;
                                changed = true;
                                for (i, p) in pts.iter().enumerate() {
                                    model.stator.nodes[i] = [p[0], p[1]];
                                    model.stator.mesh.nodes[i][0] = p[0];
                                    model.stator.mesh.nodes[i][1] = p[1];
                                }
                            }
                        }
                        if let Some(cache) = dom.morph_caches.get_mut(1) {
                            let mut presc = Vec::new();
                            for mot in &dom.motions {
                                if mot.target_fe.is_some() && mot.on_rotor {
                                    presc.extend(super::morph::motion_node_displacements(mot, cache.base_nodes()));
                                }
                            }
                            if let Some((pts, clamped)) = cache.compute_morphed_nodes(&presc)? {
                                any_clamped |= clamped;
                                changed = true;
                                for (i, p) in pts.iter().enumerate() {
                                    model.rotor.nodes[i] = [p[0], p[1]];
                                    model.rotor.mesh.nodes[i][0] = p[0];
                                    model.rotor.mesh.nodes[i][1] = p[1];
                                }
                            }
                        }
                        if changed {
                            model.prepare()?;
                        }
                    }
                    DomainSolver::PlanarMultiSliding { model, .. } => {
                        let mut changed = false;
                        if let Some(cache) = dom.morph_caches.get_mut(0) {
                            let mut presc = Vec::new();
                            for mot in &dom.motions {
                                if mot.target_fe.is_some() && mot.band_idx.is_none() {
                                    presc.extend(super::morph::motion_node_displacements(mot, cache.base_nodes()));
                                }
                            }
                            if let Some((pts, clamped)) = cache.compute_morphed_nodes(&presc)? {
                                any_clamped |= clamped;
                                changed = true;
                                for (i, p) in pts.iter().enumerate() {
                                    model.stator.nodes[i] = [p[0], p[1]];
                                    model.stator.mesh.nodes[i][0] = p[0];
                                    model.stator.mesh.nodes[i][1] = p[1];
                                }
                            }
                        }
                        for (k, mv) in model.movers.iter_mut().enumerate() {
                            if let Some(cache) = dom.morph_caches.get_mut(1 + k) {
                                let mut presc = Vec::new();
                                for mot in &dom.motions {
                                    if mot.target_fe.is_some() && mot.band_idx == Some(k) {
                                        presc.extend(super::morph::motion_node_displacements(mot, cache.base_nodes()));
                                    }
                                }
                                if let Some((pts, clamped)) = cache.compute_morphed_nodes(&presc)? {
                                    any_clamped |= clamped;
                                    changed = true;
                                    for (i, p) in pts.iter().enumerate() {
                                        mv.nodes[i] = [p[0], p[1]];
                                        mv.mesh.nodes[i][0] = p[0];
                                        mv.mesh.nodes[i][1] = p[1];
                                    }
                                }
                            }
                        }
                        if changed {
                            model.prepare()?;
                        }
                    }
                    DomainSolver::Scalar3D { mesh, static_cache, .. } => {
                        if let Some(cache) = dom.morph_caches.get_mut(0) {
                            let mut presc = Vec::new();
                            for mot in &dom.motions {
                                if mot.target_fe.is_some() {
                                    presc.extend(super::morph::motion_node_displacements(mot, cache.base_nodes()));
                                }
                            }
                            if let Some((pts, clamped)) = cache.compute_morphed_nodes(&presc)? {
                                any_clamped |= clamped;
                                mesh.nodes = pts;
                                static_cache.invalidate();
                            }
                        }
                    }
                    DomainSolver::Edge3D { mesh, edge_mesh, static_cache, transient, .. } => {
                        if let Some(cache) = dom.morph_caches.get_mut(0) {
                            let mut presc = Vec::new();
                            for mot in &dom.motions {
                                if mot.target_fe.is_some() {
                                    presc.extend(super::morph::motion_node_displacements(mot, cache.base_nodes()));
                                }
                            }
                            if let Some((pts, clamped)) = cache.compute_morphed_nodes(&presc)? {
                                any_clamped |= clamped;
                                mesh.nodes = pts;
                                *static_cache = EdgeStaticCache::default();
                                transient.invalidate();
                                for w in &mut dom.windings {
                                    if let Some(js) = &w.edge_js_unit {
                                        w.edge_f_unit = edge_unit_load_vector(mesh, edge_mesh, js).ok();
                                    }
                                }
                            }
                        }
                    }
                }
                if any_clamped && !dom.morph_clamped_noted {
                    dom.morph_clamped_noted = true;
                    dom.notes.push(format!(
                        "{}: FE-coupled air-gap morphing clamped displacement at the minimum Jacobian threshold (5% of initial element size) to prevent element inversion",
                        dom.comp_name
                    ));
                }
            }

            match &mut dom.solver {
                DomainSolver::PlanarSliding { model, shift, sliding_motion_idx, .. } => {
                    if let Some(mot) = dom.motions.get(*sliding_motion_idx) {
                        *shift = sliding_shift_for_motion(&model.interface.geom, mot);
                    }
                }
                DomainSolver::PlanarMultiSliding { model, shifts, motion_indices, .. } => {
                    for (k, &mi) in motion_indices.iter().enumerate() {
                        if let (Some(mot), Some(iface), Some(sh)) =
                            (dom.motions.get(mi), model.interfaces.get(k), shifts.get_mut(k))
                        {
                            *sh = sliding_shift_for_motion(&iface.geom, mot);
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    pub(super) fn branch_disps_for(isl: &Island0D) -> Vec<f64> {
        let mut disps = vec![0.0; isl.net.branches.len()];
        for g in &isl.gaps {
            disps[g.branch_idx] = g.last_disp;
        }
        disps
    }

    /// Reads winding port currents from the electrical `Circuit` (or falls back to `i_src(t)`).
    pub(super) fn port_current(circuit: Option<&Circuit>, port: &MagCircuitPort) -> f64 {
        let Some(c) = circuit else { return 0.0 };
        let br = c.n_nodes - 1 + c.elems[port.v_elem].br;
        c.x.get(br).copied().unwrap_or(0.0)
    }

    pub(super) fn port_voltage(circuit: Option<&Circuit>, port: &MagCircuitPort) -> f64 {
        let Some(c) = circuit else { return 0.0 };
        let vp = if port.p == 0 { 0.0 } else { c.x.get(port.p - 1).copied().unwrap_or(0.0) };
        let vn = if port.n == 0 { 0.0 } else { c.x.get(port.n - 1).copied().unwrap_or(0.0) };
        vp - vn
    }

    /// Stamps implicit Thevenin companion $(Z_{\text{th}}, V_{\text{hist}})$ into `circuit` before
    /// `circuit.advance(dt)` so switching power electronics and magnetic windings converge without
    /// algebraic-loop lag.
    pub fn prepare_circuit_ports(
        &mut self,
        t0: f64,
        dt: f64,
        circuit: &mut Circuit,
        sim: &mut crate::chrono::Sim,
    ) -> Result<(), String> {
        self.sync_0d_motion(sim);
        let cf = Coef::be(dt.max(1e-12));

        // Tier 0 islands: exact incremental companion port matrix
        for isl in &mut self.islands {
            let disps = Self::branch_disps_for(isl);
            let mut cur_all = Vec::with_capacity(isl.mmfs.len());
            let mut wired_ports = Vec::new();
            for m in &isl.mmfs {
                if m.imposed {
                    cur_all.push(0.0);
                } else if m.elec_wired
                    && let Some(port) = self.circuit_ports.get(&m.comp_id)
                {
                    let i_val = Self::port_current(Some(circuit), port);
                    cur_all.push(i_val);
                    wired_ports.push((m.comp_id, i_val));
                } else {
                    cur_all.push(m.i_src.eval(t0));
                }
            }
            if wired_ports.is_empty() {
                continue;
            }
            let comp = isl.net.eval_companion_port(cf, dt, &disps, &cur_all)?;
            for (j, &(cid, _)) in wired_ports.iter().enumerate() {
                let port = &self.circuit_ports[&cid];
                let r_diag = comp.z_th[j][j].max(1e-6);
                let mut v_off = comp.v_hist[j];
                for (k, &(_, ik)) in wired_ports.iter().enumerate() {
                    if k != j {
                        v_off += comp.z_th[j][k] * ik;
                    }
                }
                if let Kind::R { r, r0, .. } = &mut circuit.elems[port.r_elem].kind {
                    *r = r_diag;
                    *r0 = r_diag;
                }
                if let Kind::V(src) = &mut circuit.elems[port.v_elem].kind {
                    src.wave = Waveform::Dc(v_off);
                    src.last = v_off;
                }
            }
        }

        // Tier 1/2 FE domains: L_diff companion + PM/motional back-EMF or R(T) + a0*L_end
        for dom in &mut self.domains {
            let lmat = &dom.last_inductance;
            let mut wired_indices = Vec::new();
            for (wi, w) in dom.windings.iter().enumerate() {
                if w.elec_wired
                    && let Some(port) = self.circuit_ports.get(&w.comp_id)
                {
                    wired_indices.push((wi, w.comp_id, Self::port_current(Some(circuit), port)));
                }
            }
            for &(wi, cid, i_now) in &wired_indices {
                let w = &dom.windings[wi];
                let port = &self.circuit_ports[&cid];
                let r_base = if w.solid { w.r_end } else { w.r_dc + w.r_end };
                let r_t = (r_base * (1.0 + w.alpha_r * (w.temp_c - w.t_ref)).max(0.05)).max(1e-6);
                let l_self = if w.on_rotor {
                    w.l_end
                } else {
                    lmat.get(w.winding_idx).and_then(|row| row.get(w.winding_idx)).copied().unwrap_or(w.l_end)
                };
                let z_diag = r_t + cf.a0 * l_self;
                // Residual back-EMF from PM/motion/saturation beyond L_self * di/dt
                let v_emf_rem = if w.has_prev && dt > 0.0 {
                    (w.last_psi - w.prev_psi) / dt - l_self * (w.last_i - w.prev_i) / dt
                } else {
                    0.0
                };
                let mut v_hist = -cf.a0 * l_self * i_now + v_emf_rem;
                // Add mutual dPsi/dt back-EMF estimate from other windings
                if !w.on_rotor
                    && let Some(row) = lmat.get(w.winding_idx)
                {
                    for &(wj, _, ij) in &wired_indices {
                        if wj != wi && !dom.windings[wj].on_rotor {
                            let l_mut = row.get(dom.windings[wj].winding_idx).copied().unwrap_or(0.0);
                            let i_prev = if dom.windings[wj].has_prev { dom.windings[wj].prev_i } else { ij };
                            v_hist += l_mut * (ij - i_prev) / dt.max(1e-12);
                        }
                    }
                }
                if let Kind::R { r, r0, .. } = &mut circuit.elems[port.r_elem].kind {
                    *r = z_diag;
                    *r0 = z_diag;
                }
                if let Kind::V(src) = &mut circuit.elems[port.v_elem].kind {
                    src.wave = Waveform::Dc(v_hist);
                    src.last = v_hist;
                }
            }
        }
        Ok(())
    }

    /// Solves magnetostatic equilibrium at time `t` (used at t = 0 and in `Built::do_static`).
    /// Messages of the FE domain solves for the run log since the last call (e.g. the CG + AMS fallback to the
    /// direct solver).
    pub fn take_notes(&mut self) -> Vec<String> {
        self.domains.iter_mut().flat_map(|d| std::mem::take(&mut d.notes)).collect()
    }

    pub fn solve_static(&mut self, t: f64) -> Result<(), String> {
        self.last_t = t;
        for isl in &mut self.islands {
            let disps = Self::branch_disps_for(isl);
            let mut currents = Vec::with_capacity(isl.mmfs.len());
            for m in &isl.mmfs {
                if m.imposed {
                    if let MagBranch::Mmf(mb) = &mut isl.net.branches[m.branch_idx] {
                        mb.imposed_mmf = Some(m.i_src.eval(t));
                    }
                    currents.push(0.0);
                } else if !m.elec_wired {
                    currents.push(m.i_src.eval(t));
                } else {
                    // Electrical pins `p`/`n` are wired: `i_src` is ignored and the circuit supplies the current.
                    currents.push(0.0);
                }
            }
            let sol = isl.net.solve_static(&disps, &currents)?;
            for g in &mut isl.gaps {
                g.last_force = sol.branches.get(g.branch_idx).map(|r| r.force).unwrap_or(0.0);
            }
            isl.last_sol = sol;
        }

        for dom in &mut self.domains {
            let mut w_cur = vec![0.0; dom.windings.len()];
            for (wi, w) in dom.windings.iter().enumerate() {
                if !w.elec_wired {
                    w_cur[wi] = w.i_src.eval(t);
                }
            }
            Self::solve_domain_static(dom, &w_cur)?;
        }
        Ok(())
    }

    /// Static solve reading current body/shaft poses from Chrono before solving and pushing loads back.
    pub fn solve_static_with_sim(&mut self, t: f64, sim: &mut crate::chrono::Sim) -> Result<(), String> {
        self.sync_0d_motion(sim);
        self.sync_fe_motion(sim)?;
        self.solve_static(t)?;
        self.push_forces_to_chrono(sim)?;
        self.collect_channels();
        Ok(())
    }

    /// Coupled static solve with electrical `Circuit` DC operating point currents.
    pub fn solve_static_with_circuit(&mut self, circuit: &Circuit, sim: &mut crate::chrono::Sim) -> Result<(), String> {
        self.sync_0d_motion(sim);
        self.sync_fe_motion(sim)?;
        for isl in &mut self.islands {
            let disps = Self::branch_disps_for(isl);
            let mut currents = Vec::with_capacity(isl.mmfs.len());
            for m in &isl.mmfs {
                if m.imposed {
                    if let MagBranch::Mmf(mb) = &mut isl.net.branches[m.branch_idx] {
                        mb.imposed_mmf = Some(m.i_src.eval(0.0));
                    }
                    currents.push(0.0);
                } else if m.elec_wired
                    && let Some(port) = self.circuit_ports.get(&m.comp_id)
                {
                    currents.push(Self::port_current(Some(circuit), port));
                } else {
                    currents.push(m.i_src.eval(0.0));
                }
            }
            let sol = isl.net.solve_static(&disps, &currents)?;
            for g in &mut isl.gaps {
                g.last_force = sol.branches.get(g.branch_idx).map(|r| r.force).unwrap_or(0.0);
            }
            isl.last_sol = sol;
        }
        for dom in &mut self.domains {
            let mut w_cur = vec![0.0; dom.windings.len()];
            for (wi, w) in dom.windings.iter().enumerate() {
                if w.elec_wired
                    && let Some(port) = self.circuit_ports.get(&w.comp_id)
                {
                    w_cur[wi] = Self::port_current(Some(circuit), port);
                } else {
                    w_cur[wi] = w.i_src.eval(0.0);
                }
            }
            Self::solve_domain_static(dom, &w_cur)?;
        }
        self.push_forces_to_chrono(sim)?;
        self.collect_channels();
        Ok(())
    }

    /// Pushes winding and permanent-magnet temperatures into the underlying FE solver models.
    pub(super) fn sync_domain_temps(dom: &mut FeDomain) {
        for w in &dom.windings {
            match &mut dom.solver {
                DomainSolver::Planar { model, .. } => {
                    if let Some(mw) = model.windings.get_mut(w.winding_idx) {
                        mw.temp_c = w.temp_c;
                    }
                }
                DomainSolver::PlanarSliding { model, .. } => {
                    let mw = if w.on_rotor {
                        model.rotor.windings.get_mut(w.winding_idx)
                    } else {
                        model.stator.windings.get_mut(w.winding_idx)
                    };
                    if let Some(mw) = mw {
                        mw.temp_c = w.temp_c;
                    }
                }
                DomainSolver::PlanarMultiSliding { model, .. } => {
                    let mw = match w.band_idx {
                        Some(k) => model.movers.get_mut(k).and_then(|m| m.windings.get_mut(w.winding_idx)),
                        None => model.stator.windings.get_mut(w.winding_idx),
                    };
                    if let Some(mw) = mw {
                        mw.temp_c = w.temp_c;
                    }
                }
                DomainSolver::Axi { model, .. } => {
                    if let Some(mw) = model.windings.get_mut(w.winding_idx) {
                        mw.temp_c = w.temp_c;
                    }
                }
                _ => {}
            }
        }
        for m in &dom.magnets {
            match &mut dom.solver {
                DomainSolver::Planar { model, .. } => {
                    for &rid in &m.region_ids {
                        if let Some(rp) = model.regions.get_mut(&rid) {
                            rp.temp_c = m.temp_c;
                        }
                    }
                }
                DomainSolver::PlanarSliding { model, .. } => {
                    for &rid in &m.region_ids {
                        if let Some(rp) = model.stator.regions.get_mut(&rid) {
                            rp.temp_c = m.temp_c;
                        }
                        if let Some(rp) = model.rotor.regions.get_mut(&rid) {
                            rp.temp_c = m.temp_c;
                        }
                    }
                }
                DomainSolver::PlanarMultiSliding { model, .. } => {
                    for &rid in &m.region_ids {
                        if let Some(rp) = model.stator.regions.get_mut(&rid) {
                            rp.temp_c = m.temp_c;
                        }
                        for mv in &mut model.movers {
                            if let Some(rp) = mv.regions.get_mut(&rid) {
                                rp.temp_c = m.temp_c;
                            }
                        }
                    }
                }
                DomainSolver::Axi { model, .. } => {
                    for &rid in &m.region_ids {
                        if let Some(rp) = model.regions.get_mut(&rid) {
                            rp.temp_c = m.temp_c;
                        }
                    }
                }
                DomainSolver::Scalar3D { region_specs, .. } => {
                    for &rid in &m.region_ids {
                        if let Some(rs) = region_specs.get_mut(rid as usize) {
                            rs.temp_c = m.temp_c;
                        }
                    }
                }
                DomainSolver::Edge3D { region_specs, .. } => {
                    for &rid in &m.region_ids {
                        if let Some(rs) = region_specs.get_mut(rid as usize) {
                            rs.temp_c = m.temp_c;
                        }
                    }
                }
            }
        }
    }

    pub(super) fn solve_domain_static(dom: &mut FeDomain, w_cur: &[f64]) -> Result<(), String> {
        Self::solve_domain_static_opt(dom, w_cur, true)
    }

    /// Static domain solve; computes the full winding inductance matrix lazily only when
    /// `need_inductance` is set (static studies / metrics) or at least one winding is wired to an
    /// external circuit port.
    pub(super) fn solve_domain_static_opt(
        dom: &mut FeDomain,
        w_cur: &[f64],
        need_inductance: bool,
    ) -> Result<(), String> {
        Self::sync_domain_temps(dom);
        let want_l = need_inductance || dom.windings.iter().any(|w| w.elec_wired);

        match &mut dom.solver {
            DomainSolver::Planar { model, last_sol, .. } => {
                let mut currents = vec![0.0; model.windings.len()];
                for (wi, w) in dom.windings.iter().enumerate() {
                    currents[w.winding_idx] = w_cur.get(wi).copied().unwrap_or(0.0);
                }
                let sol = model.solve_static(&currents)?;
                if want_l
                    && !model.windings.is_empty()
                    && let Ok(lmat) = inductance_matrix_2d(model, &sol, true)
                {
                    dom.last_inductance = lmat;
                }
                *last_sol = sol;
            }
            DomainSolver::PlanarSliding { model, last_stator, last_rotor, shift, .. } => {
                let mut sc = vec![0.0; model.stator.windings.len()];
                let mut rc = vec![0.0; model.rotor.windings.len()];
                for (wi, w) in dom.windings.iter().enumerate() {
                    let v = w_cur.get(wi).copied().unwrap_or(0.0);
                    if w.on_rotor {
                        rc[w.winding_idx] = v;
                    } else {
                        sc[w.winding_idx] = v;
                    }
                }
                let sol = model.solve_static(*shift, &sc, &rc)?;
                if want_l
                    && !model.stator.windings.is_empty()
                    && let Ok(lmat) = inductance_matrix_2d(&mut model.stator, &sol.stator, true)
                {
                    dom.last_inductance = lmat;
                }
                *last_stator = sol.stator;
                *last_rotor = sol.rotor;
            }
            DomainSolver::PlanarMultiSliding { model, last_stator, last_movers, shifts, .. } => {
                let mut sc = vec![0.0; model.stator.windings.len()];
                let mut mc: Vec<Vec<f64>> = model.movers.iter().map(|m| vec![0.0; m.windings.len()]).collect();
                for (wi, w) in dom.windings.iter().enumerate() {
                    let v = w_cur.get(wi).copied().unwrap_or(0.0);
                    match w.band_idx {
                        Some(k) => {
                            if let Some(row) = mc.get_mut(k)
                                && let Some(slot) = row.get_mut(w.winding_idx)
                            {
                                *slot = v;
                            }
                        }
                        None => {
                            if let Some(slot) = sc.get_mut(w.winding_idx) {
                                *slot = v;
                            }
                        }
                    }
                }
                let sol = model.solve_static(shifts, &sc, &mc)?;
                if want_l
                    && !model.stator.windings.is_empty()
                    && let Ok(lmat) = inductance_matrix_2d(&mut model.stator, &sol.stator, true)
                {
                    dom.last_inductance = lmat;
                }
                *last_stator = sol.stator;
                *last_movers = sol.movers;
            }
            DomainSolver::Axi { model, last_sol, .. } => {
                let mut currents = vec![0.0; model.windings.len()];
                for (wi, w) in dom.windings.iter().enumerate() {
                    currents[w.winding_idx] = w_cur.get(wi).copied().unwrap_or(0.0);
                }
                let sol = model.solve_static(&currents)?;
                if want_l
                    && !model.windings.is_empty()
                    && let Ok(lmat) = inductance_matrix_axi(model, &sol, true)
                {
                    dom.last_inductance = lmat;
                }
                *last_sol = sol;
            }
            DomainSolver::Scalar3D {
                mesh,
                materials,
                region_specs,
                dirichlet,
                formulation,
                static_cache,
                last_sol,
                ..
            } => {
                let mut bs = BiotSavartField::new();
                let mut unit_sources: Vec<Option<BiotSavartField>> = Vec::with_capacity(dom.windings.len());
                let mut cur_slice: Vec<f64> = Vec::with_capacity(dom.windings.len());
                for (wi, w) in dom.windings.iter().enumerate() {
                    let cur = w_cur.get(wi).copied().unwrap_or(0.0);
                    cur_slice.push(cur);
                    let mut ubs = BiotSavartField::new();
                    match w.coil_shape.as_str() {
                        "Circular loop" => {
                            let ax = unit3(w.axis);
                            let rad = w.radius.max(1e-6);
                            bs.push(BiotSavartSource::Loop(CircularLoop {
                                center: w.center,
                                axis: ax,
                                radius: rad,
                                current: cur * w.turns * w.polarity,
                                core_radius: 1e-4,
                            }));
                            ubs.push(BiotSavartSource::Loop(CircularLoop {
                                center: w.center,
                                axis: ax,
                                radius: rad,
                                current: w.turns * w.polarity,
                                core_radius: 1e-4,
                            }));
                        }
                        "Coaxial solenoid" => {
                            let ax = unit3(w.axis);
                            let r_in = w.radius.max(1e-6);
                            let r_out = w.r_outer.max(w.radius);
                            let clen = w.coil_len.max(1e-6);
                            if let Ok(sol) =
                                CoaxialSolenoid::thick(w.center, ax, r_in, r_out, clen, w.turns, cur * w.polarity, 2, 8)
                            {
                                bs.push(BiotSavartSource::Solenoid(sol));
                            }
                            if let Ok(usol) =
                                CoaxialSolenoid::thick(w.center, ax, r_in, r_out, clen, w.turns, w.polarity, 2, 8)
                            {
                                ubs.push(BiotSavartSource::Solenoid(usol));
                            }
                        }
                        "Rect loop" => {
                            let ax = unit3(w.axis);
                            let hint = if ax[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
                            let su = 2.0 * w.radius.max(1e-5);
                            let sv = 2.0 * w.r_outer.max(1e-5);
                            let cw = w.coil_len.max(1e-4);
                            if let Ok(rl) =
                                RectCoilLoop::new(w.center, ax, hint, su, sv, cw, cw, cur * w.turns * w.polarity, 2, 2)
                            {
                                bs.push(BiotSavartSource::RectLoop(rl));
                            }
                            if let Ok(url) =
                                RectCoilLoop::new(w.center, ax, hint, su, sv, cw, cw, w.turns * w.polarity, 2, 2)
                            {
                                ubs.push(BiotSavartSource::RectLoop(url));
                            }
                        }
                        _ => {}
                    }
                    unit_sources.push((!ubs.is_empty()).then_some(ubs));
                }
                let mut cfg = ScalarSolveConfig::new(*formulation, region_specs);
                cfg.dirichlet = dirichlet;
                if let Some(tol) = dom.rt_newton_tol {
                    cfg.rel_tol = tol;
                }
                if !bs.is_empty() {
                    cfg.source = Some(&bs);
                }
                let need_pm_cb = dom.magnets.iter().any(|m| m.dir_mode != "Uniform");
                let magnets_clone = if need_pm_cb { dom.magnets.clone() } else { Vec::new() };
                let pm_cb = |reg: u32, cen: [f64; 3]| -> [f64; 3] {
                    if let Some(m) = magnets_clone.iter().find(|m| m.region_ids.contains(&reg)) {
                        compute_pm_dir_3d(&m.dir_mode, m.dir, m.pole_pairs, m.origin, cen)
                    } else {
                        [0.0, 0.0, 1.0]
                    }
                };
                if need_pm_cb {
                    cfg.pm_dir_fn = Some(&pm_cb);
                }
                *last_sol = solve_scalar_3d_with_windings_cached(
                    mesh,
                    materials,
                    &cfg,
                    &unit_sources,
                    &cur_slice,
                    static_cache,
                )?;
                for (wi, w) in dom.windings.iter_mut().enumerate() {
                    w.solve_i = cur_slice[wi];
                }
            }
            DomainSolver::Edge3D {
                mesh,
                edge_mesh,
                materials,
                region_specs,
                gauge,
                ams_cg,
                dirichlet_a,
                static_cache,
                transient,
                last_b,
                last_h,
                last_je,
                last_loss,
                last_energy,
                last_coenergy,
                last_max_b,
                ..
            } => {
                let mut elem_js = vec![[0.0; 3]; mesh.elems.len()];
                let mut cur_slice: Vec<f64> = Vec::with_capacity(dom.windings.len());
                for (wi, w) in dom.windings.iter().enumerate() {
                    let cur = w_cur.get(wi).copied().unwrap_or(0.0);
                    cur_slice.push(cur);
                    if let Some(unit_js) = &w.edge_js_unit {
                        for (ei, j) in unit_js.iter().enumerate() {
                            elem_js[ei][0] += j[0] * cur;
                            elem_js[ei][1] += j[1] * cur;
                            elem_js[ei][2] += j[2] * cur;
                        }
                    }
                }
                let mut cfg = EdgeStaticConfig::new(region_specs);
                cfg.gauge = *gauge;
                cfg.ams_cg = *ams_cg;
                cfg.dirichlet_a = dirichlet_a;
                if let Some(tol) = dom.rt_newton_tol {
                    cfg.rel_tol = tol;
                }
                let all_have_f = dom.windings.iter().all(|w| w.edge_js_unit.is_none() || w.edge_f_unit.is_some());
                let res = if all_have_f {
                    let unit_f_refs: Vec<Option<&[f64]>> =
                        dom.windings.iter().map(|w| w.edge_f_unit.as_deref()).collect();
                    solve_edge_static_with_windings_cached(
                        mesh,
                        edge_mesh,
                        materials,
                        &cfg,
                        &unit_f_refs,
                        &cur_slice,
                        static_cache,
                    )?
                } else {
                    cfg.elem_js = Some(&elem_js);
                    solve_edge_static_cached(mesh, edge_mesh, materials, &cfg, static_cache)?
                };
                if all_have_f {
                    for (wi, w) in dom.windings.iter_mut().enumerate() {
                        let cur = cur_slice[wi];
                        let r_base = if w.solid { w.r_end } else { w.r_dc + w.r_end };
                        let r_eff = (r_base * (1.0 + w.alpha_r * (w.temp_c - w.t_ref)).max(0.05)).max(1e-6);
                        w.solve_i = cur;
                        w.edge_psi = w
                            .edge_f_unit
                            .as_ref()
                            .map_or(0.0, |fu| fu.iter().zip(&res.a_edge).map(|(f, a)| f * a).sum());
                        w.edge_last_v = r_eff * cur;
                        w.edge_last_cu = r_eff * cur * cur;
                    }
                    if want_l && !dom.windings.is_empty() {
                        let unit_f_refs: Vec<Option<&[f64]>> =
                            dom.windings.iter().map(|w| w.edge_f_unit.as_deref()).collect();
                        let l_opt = static_cache.linear_basis_inductance(&unit_f_refs).or_else(|| {
                            extract_edge_inductance_matrix(
                                mesh,
                                edge_mesh,
                                materials,
                                region_specs,
                                *gauge,
                                dirichlet_a,
                                &unit_f_refs,
                                Some(&res.a_edge),
                                true,
                            )
                            .ok()
                        });
                        if let Some(mut lmat) = l_opt {
                            for (wi, w) in dom.windings.iter().enumerate() {
                                if let Some(row) = lmat.get_mut(w.winding_idx)
                                    && let Some(diag) = row.get_mut(w.winding_idx)
                                {
                                    *diag += w.l_end;
                                }
                                let _ = wi;
                            }
                            dom.last_inductance = lmat;
                        }
                    }
                } else {
                    let unit_js: Vec<Option<&[[f64; 3]]>> =
                        dom.windings.iter().map(|w| w.edge_js_unit.as_deref()).collect();
                    let psi = edge_unit_load_dots(mesh, edge_mesh, materials, region_specs, &unit_js, &res.a_edge)?;
                    for (wi, w) in dom.windings.iter_mut().enumerate() {
                        let cur = cur_slice[wi];
                        let r_base = if w.solid { w.r_end } else { w.r_dc + w.r_end };
                        let r_eff = (r_base * (1.0 + w.alpha_r * (w.temp_c - w.t_ref)).max(0.05)).max(1e-6);
                        w.solve_i = cur;
                        w.edge_psi = psi[wi];
                        w.edge_last_v = r_eff * cur;
                        w.edge_last_cu = r_eff * cur * cur;
                    }
                }
                if transient.time == 0.0 && transient.a_prev.len() == res.a_edge.len() {
                    transient.a_prev = res.a_edge.clone();
                    transient.set_initial_currents(cur_slice);
                }
                if let Some(n) = &res.linear_note
                    && !dom.ams_fallback_noted
                {
                    dom.ams_fallback_noted = true;
                    dom.notes.push(format!("{}: {n}", dom.comp_name));
                }
                *last_b = res.elem_b;
                *last_h = res.elem_h;
                *last_je = elem_js;
                *last_loss = vec![0.0; mesh.elems.len()];
                *last_energy = res.energy;
                *last_coenergy = res.coenergy;
                *last_max_b = res.max_b;
            }
        }
        Self::update_domain_motions(dom);
        Self::update_domain_winding_states(dom);
        Ok(())
    }

    pub(super) fn update_domain_winding_states(dom: &mut FeDomain) {
        let mut cur_psi = Vec::with_capacity(dom.windings.len());
        for w in &dom.windings {
            let (cur, psi) = match &dom.solver {
                DomainSolver::Planar { last_sol, .. } => (
                    last_sol.winding_currents.get(w.winding_idx).copied().unwrap_or(0.0),
                    last_sol.winding_flux_linkage.get(w.winding_idx).copied().unwrap_or(0.0),
                ),
                DomainSolver::PlanarSliding { last_stator, last_rotor, .. } => {
                    let s = if w.on_rotor { last_rotor } else { last_stator };
                    (
                        s.winding_currents.get(w.winding_idx).copied().unwrap_or(0.0),
                        s.winding_flux_linkage.get(w.winding_idx).copied().unwrap_or(0.0),
                    )
                }
                DomainSolver::PlanarMultiSliding { last_stator, last_movers, .. } => {
                    let s = match w.band_idx {
                        Some(k) => last_movers.get(k).unwrap_or(last_stator),
                        None => last_stator,
                    };
                    (
                        s.winding_currents.get(w.winding_idx).copied().unwrap_or(0.0),
                        s.winding_flux_linkage.get(w.winding_idx).copied().unwrap_or(0.0),
                    )
                }
                DomainSolver::Axi { last_sol, .. } => (
                    last_sol.winding_currents.get(w.winding_idx).copied().unwrap_or(0.0),
                    last_sol.winding_flux_linkage.get(w.winding_idx).copied().unwrap_or(0.0),
                ),
                DomainSolver::Edge3D { .. } => (w.solve_i, w.edge_psi),
                _ => (0.0, 0.0),
            };
            cur_psi.push((cur, psi));
        }
        for (w, (cur, psi)) in dom.windings.iter_mut().zip(cur_psi) {
            if w.has_prev {
                w.prev_i = w.last_i;
                w.prev_psi = w.last_psi;
            } else {
                w.prev_i = cur;
                w.prev_psi = psi;
                w.has_prev = true;
            }
            w.last_i = cur;
            w.last_psi = psi;
        }
    }

    pub(super) fn update_domain_motions(dom: &mut FeDomain) {
        let mut computed = Vec::with_capacity(dom.motions.len());
        for mot in &dom.motions {
            let load = match &dom.solver {
                DomainSolver::Planar { model, last_sol, .. } => {
                    if mot.virtual_work && !mot.region_ids.is_empty() {
                        virtual_work_2d(model, last_sol, &mot.region_ids, [mot.origin[0], mot.origin[1]])
                            .unwrap_or_default()
                    } else if mot.rotational {
                        let (r_in, r_out) =
                            infer_airgap_radii(model, &mot.air_region_ids, [mot.origin[0], mot.origin[1]]);
                        let tz = arkkio_torque_2d(
                            model,
                            last_sol,
                            [mot.origin[0], mot.origin[1]],
                            r_in,
                            r_out,
                            (!mot.air_region_ids.is_empty()).then_some(mot.air_region_ids.as_slice()),
                            mot.sym_mult,
                        )
                        .unwrap_or(0.0);
                        EmLoad { force: [0.0; 3], torque: [0.0, 0.0, tz] }
                    } else if !mot.region_ids.is_empty() {
                        virtual_work_2d(model, last_sol, &mot.region_ids, [mot.origin[0], mot.origin[1]])
                            .unwrap_or_default()
                    } else {
                        mst_circle_2d(model, last_sol, [mot.origin[0], mot.origin[1]], 0.05, 64).unwrap_or_default()
                    }
                }
                DomainSolver::PlanarSliding { model, last_stator, last_rotor, .. } => {
                    if mot.rotational && (mot.sliding_band || mot.on_rotor) {
                        if let SlidingGeometry::Circular { center, radius, .. } = &model.interface.geom {
                            let tz = sliding_circular_torque(
                                &model.stator,
                                &model.rotor,
                                last_stator,
                                last_rotor,
                                *center,
                                *radius,
                                &mot.air_region_ids,
                                mot.sym_mult,
                            );
                            EmLoad { force: [0.0; 3], torque: [0.0, 0.0, tz] }
                        } else if !mot.region_ids.is_empty() {
                            virtual_work_2d(&model.rotor, last_rotor, &mot.region_ids, [mot.origin[0], mot.origin[1]])
                                .unwrap_or_default()
                        } else {
                            EmLoad::default()
                        }
                    } else if !mot.region_ids.is_empty() {
                        let (sub_m, sub_s) =
                            if mot.on_rotor { (&model.rotor, last_rotor) } else { (&model.stator, last_stator) };
                        virtual_work_2d(sub_m, sub_s, &mot.region_ids, [mot.origin[0], mot.origin[1]])
                            .unwrap_or_default()
                    } else {
                        EmLoad::default()
                    }
                }
                DomainSolver::PlanarMultiSliding { model, last_stator, last_movers, .. } => {
                    if let Some(k) = mot.band_idx {
                        let mv = &model.movers[k];
                        let ms = &last_movers[k];
                        if mot.rotational
                            && let SlidingGeometry::Circular { center, radius, .. } = &model.interfaces[k].geom
                        {
                            let tz = sliding_circular_torque(
                                &model.stator,
                                mv,
                                last_stator,
                                ms,
                                *center,
                                *radius,
                                &mot.air_region_ids,
                                mot.sym_mult,
                            );
                            EmLoad { force: [0.0; 3], torque: [0.0, 0.0, tz] }
                        } else if !mot.region_ids.is_empty() {
                            virtual_work_2d(mv, ms, &mot.region_ids, [mot.origin[0], mot.origin[1]]).unwrap_or_default()
                        } else {
                            EmLoad::default()
                        }
                    } else if !mot.region_ids.is_empty() {
                        virtual_work_2d(&model.stator, last_stator, &mot.region_ids, [mot.origin[0], mot.origin[1]])
                            .unwrap_or_default()
                    } else {
                        EmLoad::default()
                    }
                }
                DomainSolver::Axi { model, last_sol, .. } => {
                    let fz = if !mot.region_ids.is_empty() {
                        virtual_work_axi_fz(model, last_sol, &mot.region_ids).unwrap_or(0.0)
                    } else {
                        0.0
                    };
                    EmLoad { force: [0.0, 0.0, fz], torque: [0.0; 3] }
                }
                DomainSolver::Scalar3D { mesh, last_sol, .. } => {
                    let (f, t) = if mot.virtual_work {
                        force_virtual_work_scalar(mesh, last_sol, &mot.region_ids, &mot.air_region_ids, mot.origin)
                    } else {
                        force_mst_scalar(mesh, last_sol, &mot.region_ids, &mot.air_region_ids, mot.origin)
                    };
                    EmLoad { force: f, torque: t }
                }
                DomainSolver::Edge3D { mesh, last_b, last_je, .. } => {
                    // Surrounding air-shell MST/virtual-work integral already encloses all volume
                    // currents (source + induced) inside `mot.region_ids`; only fall back to
                    // volumetric Lorentz J x B when no air interface bounds `mot.region_ids`.
                    let (f, t) = if has_air_interface_3d(mesh, &mot.region_ids, &mot.air_region_ids) {
                        if mot.virtual_work {
                            force_virtual_work_edge(mesh, last_b, &mot.region_ids, &mot.air_region_ids, mot.origin)
                        } else {
                            force_mst_edge(mesh, last_b, &mot.region_ids, &mot.air_region_ids, mot.origin)
                        }
                    } else {
                        lorentz_force_and_torque(mesh, last_je, last_b, &mot.region_ids, mot.origin)
                    };
                    EmLoad { force: f, torque: t }
                }
            };
            computed.push(load);
        }
        for (mot, load) in dom.motions.iter_mut().zip(computed) {
            mot.last_load = load;
        }
    }

    /// Advances one magnetics transient step over `[t0, t0 + dt]`.
    pub fn step_transient(
        &mut self,
        t0: f64,
        dt: f64,
        sim: &mut crate::chrono::Sim,
        circuit: Option<&Circuit>,
    ) -> Result<(), String> {
        let t1 = t0 + dt;
        self.last_t = t1;
        self.sync_0d_motion(sim);
        let cf = Coef::be(dt.max(1e-12));

        // 1. Sync FE motion link displacements & velocities from Chrono and morph FE-coupled meshes
        self.sync_fe_motion(sim)?;

        {
            let Self { islands, domains, heat_hooks, circuit_ports, .. } = self;

            // 2. Step 0D reluctance islands
            for isl in islands.iter_mut() {
                let disps = Self::branch_disps_for(isl);
                let mut exc = Vec::with_capacity(isl.mmfs.len());
                for m in &isl.mmfs {
                    if m.imposed {
                        exc.push(TransientMmfExcitation::ImposedMmf(m.i_src.eval(t1)));
                    } else if m.elec_wired
                        && let Some(port) = circuit_ports.get(&m.comp_id)
                    {
                        exc.push(TransientMmfExcitation::Voltage(Self::port_voltage(circuit, port)));
                    } else {
                        exc.push(TransientMmfExcitation::Current(m.i_src.eval(t1)));
                    }
                }
                let sol = isl.net.step_transient(cf, dt, &disps, &exc)?;
                for g in &mut isl.gaps {
                    g.last_force = sol.branches.get(g.branch_idx).map(|r| r.force).unwrap_or(0.0);
                }
                for cb in &mut isl.cores {
                    if let Some(br) = sol.branches.get(cb.branch_idx) {
                        cb.t_hist.push(t1);
                        cb.b_hist.push(br.b);
                        if let Some(hi) = cb.heat_idx {
                            heat_hooks[hi].add_loss_power(br.core_loss, dt);
                        }
                    }
                }
                for mb in &isl.mmfs {
                    if let Some(hi) = mb.heat_idx
                        && let Some(br) = sol.branches.get(mb.branch_idx)
                    {
                        heat_hooks[hi].add_loss_power(br.copper_loss, dt);
                    }
                }
                isl.last_sol = sol;
            }

            // 3. Step FE domains
            for dom in domains.iter_mut() {
                let is_stat = dom.formulation == "Magnetostatic";
                let mut w_cur = vec![0.0; dom.windings.len()];
                let mut w_exc = Vec::with_capacity(dom.windings.len());
                for (wi, w) in dom.windings.iter().enumerate() {
                    if w.elec_wired
                        && let Some(port) = circuit_ports.get(&w.comp_id)
                    {
                        w_cur[wi] = Self::port_current(circuit, port);
                        w_exc.push(TransientExcitation::Voltage(Self::port_voltage(circuit, port)));
                    } else {
                        let i_val = w.i_src.eval(t1);
                        w_cur[wi] = i_val;
                        w_exc.push(TransientExcitation::Current(i_val));
                    }
                }

                Self::sync_domain_temps(dom);
                if is_stat {
                    let need_l = dom.last_inductance.is_empty();
                    Self::solve_domain_static_opt(dom, &w_cur, need_l)?;
                } else {
                    match &mut dom.solver {
                        DomainSolver::Planar { model, last_sol, .. } => {
                            let mut exc = vec![TransientExcitation::Current(0.0); model.windings.len()];
                            for (wi, w) in dom.windings.iter().enumerate() {
                                exc[w.winding_idx] = w_exc[wi];
                            }
                            *last_sol = model.step_transient(cf, &exc)?;
                        }
                        DomainSolver::PlanarSliding { model, last_stator, last_rotor, shift, .. } => {
                            let mut s_exc = vec![TransientExcitation::Current(0.0); model.stator.windings.len()];
                            let mut r_exc = vec![TransientExcitation::Current(0.0); model.rotor.windings.len()];
                            for (wi, w) in dom.windings.iter().enumerate() {
                                if w.on_rotor {
                                    r_exc[w.winding_idx] = w_exc[wi];
                                } else {
                                    s_exc[w.winding_idx] = w_exc[wi];
                                }
                            }
                            let sol = model.step_transient(cf, *shift, &s_exc, &r_exc)?;
                            *last_stator = sol.stator;
                            *last_rotor = sol.rotor;
                        }
                        DomainSolver::PlanarMultiSliding { model, last_stator, last_movers, shifts, .. } => {
                            let mut s_exc = vec![TransientExcitation::Current(0.0); model.stator.windings.len()];
                            let mut m_excs: Vec<Vec<TransientExcitation>> = model
                                .movers
                                .iter()
                                .map(|m| vec![TransientExcitation::Current(0.0); m.windings.len()])
                                .collect();
                            for (wi, w) in dom.windings.iter().enumerate() {
                                match w.band_idx {
                                    Some(k) => {
                                        if let Some(row) = m_excs.get_mut(k)
                                            && let Some(slot) = row.get_mut(w.winding_idx)
                                        {
                                            *slot = w_exc[wi];
                                        }
                                    }
                                    None => {
                                        if let Some(slot) = s_exc.get_mut(w.winding_idx) {
                                            *slot = w_exc[wi];
                                        }
                                    }
                                }
                            }
                            let sol = model.step_transient(cf, shifts, &s_exc, &m_excs)?;
                            *last_stator = sol.stator;
                            *last_movers = sol.movers;
                        }
                        DomainSolver::Axi { model, last_sol, .. } => {
                            let mut exc = vec![TransientExcitation::Current(0.0); model.windings.len()];
                            for (wi, w) in dom.windings.iter().enumerate() {
                                exc[w.winding_idx] = w_exc[wi];
                            }
                            *last_sol = model.step_transient(cf, &exc)?;
                        }
                        DomainSolver::Scalar3D { .. } => {
                            Self::solve_domain_static(dom, &w_cur)?;
                        }
                        DomainSolver::Edge3D {
                            mesh,
                            edge_mesh,
                            materials,
                            region_specs,
                            gauge,
                            ams_cg,
                            dirichlet_a,
                            transient,
                            last_b,
                            last_h,
                            last_je,
                            last_loss,
                            last_energy,
                            last_max_b,
                            last_eddy_loss,
                            ..
                        } => {
                            let has_voltage = w_exc.iter().any(|e| matches!(e, TransientExcitation::Voltage(_)));
                            if has_voltage {
                                let mut cfg = EdgeTransientStepConfig::new(dt, region_specs);
                                cfg.gauge = *gauge;
                                cfg.ams_cg = *ams_cg;
                                cfg.dirichlet_a = dirichlet_a;
                                if let Some(tol) = dom.rt_newton_tol {
                                    cfg.rel_tol = tol;
                                }
                                let coils: Vec<EdgeCoilSpec<'_>> = dom
                                    .windings
                                    .iter()
                                    .map(|w| {
                                        let r_base = if w.solid { w.r_end } else { w.r_dc + w.r_end };
                                        let r_eff = (r_base
                                            * (1.0 + w.alpha_r * (w.temp_c - w.t_ref)).max(0.05))
                                        .max(1e-6);
                                        EdgeCoilSpec {
                                            resistance: r_eff,
                                            l_end: w.l_end,
                                            unit_js: if w.edge_f_unit.is_none() {
                                                w.edge_js_unit.as_deref()
                                            } else {
                                                None
                                            },
                                            coupling_vec: w.edge_f_unit.as_deref(),
                                        }
                                    })
                                    .collect();
                                let exc_3d: Vec<EdgeCoilExcitation> = w_exc
                                    .iter()
                                    .map(|&e| match e {
                                        TransientExcitation::Current(iv) => EdgeCoilExcitation::Current(iv),
                                        TransientExcitation::Voltage(vv) => EdgeCoilExcitation::Voltage(vv),
                                    })
                                    .collect();
                                let step_res =
                                    transient.step_voltage(mesh, edge_mesh, materials, &cfg, &coils, &exc_3d)?;
                                for (wi, w) in dom.windings.iter_mut().enumerate() {
                                    w.solve_i = step_res.currents[wi];
                                    w.edge_psi = step_res.flux_linkages[wi];
                                    w.edge_last_v = step_res.voltages[wi];
                                    w.edge_last_cu = step_res.copper_losses[wi];
                                }
                                *last_b = step_res.state.elem_b;
                                *last_h = step_res.state.elem_h;
                                *last_je = step_res.state.elem_je;
                                *last_loss = step_res.state.elem_loss_density;
                                *last_energy = step_res.state.energy;
                                *last_max_b = step_res.state.max_b;
                                *last_eddy_loss = step_res.eddy_loss_w;
                            } else {
                                let all_have_f =
                                    dom.windings.iter().all(|w| w.edge_js_unit.is_none() || w.edge_f_unit.is_some());
                                let mut f_j_buf = Vec::new();
                                let mut elem_js_buf = Vec::new();
                                let mut cfg = EdgeTransientStepConfig::new(dt, region_specs);
                                cfg.gauge = *gauge;
                                cfg.ams_cg = *ams_cg;
                                cfg.dirichlet_a = dirichlet_a;
                                if let Some(tol) = dom.rt_newton_tol {
                                    cfg.rel_tol = tol;
                                }
                                if all_have_f {
                                    f_j_buf.resize(edge_mesh.n_edges(), 0.0);
                                    for (wi, w) in dom.windings.iter().enumerate() {
                                        let cur = w_cur[wi];
                                        if cur != 0.0
                                            && let Some(fu) = &w.edge_f_unit
                                        {
                                            for (e, &fv) in fu.iter().enumerate() {
                                                f_j_buf[e] += fv * cur;
                                            }
                                        }
                                    }
                                    cfg.precomputed_f_j = Some(&f_j_buf);
                                } else {
                                    elem_js_buf.resize(mesh.elems.len(), [0.0; 3]);
                                    for (wi, w) in dom.windings.iter().enumerate() {
                                        let cur = w_cur[wi];
                                        if let Some(unit_js) = &w.edge_js_unit {
                                            for (ei, j) in unit_js.iter().enumerate() {
                                                elem_js_buf[ei][0] += j[0] * cur;
                                                elem_js_buf[ei][1] += j[1] * cur;
                                                elem_js_buf[ei][2] += j[2] * cur;
                                            }
                                        }
                                    }
                                    cfg.elem_js = Some(&elem_js_buf);
                                }
                                let st = transient.step(mesh, edge_mesh, materials, &cfg)?;
                                let inv_dt = 1.0 / dt.max(1e-12);
                                if all_have_f {
                                    for (wi, w) in dom.windings.iter_mut().enumerate() {
                                        let cur = w_cur[wi];
                                        let psi_new = w
                                            .edge_f_unit
                                            .as_ref()
                                            .map_or(0.0, |fu| fu.iter().zip(&st.a_edge).map(|(f, a)| f * a).sum());
                                        let r_base = if w.solid { w.r_end } else { w.r_dc + w.r_end };
                                        let r_eff = (r_base
                                            * (1.0 + w.alpha_r * (w.temp_c - w.t_ref)).max(0.05))
                                        .max(1e-6);
                                        let di_dt = if w.has_prev { (cur - w.last_i) * inv_dt } else { 0.0 };
                                        let dpsi_dt = if w.has_prev { (psi_new - w.last_psi) * inv_dt } else { 0.0 };
                                        w.solve_i = cur;
                                        w.edge_psi = psi_new;
                                        w.edge_last_v = r_eff * cur + w.l_end * di_dt + dpsi_dt;
                                        w.edge_last_cu = r_eff * cur * cur;
                                    }
                                } else {
                                    let unit_js: Vec<Option<&[[f64; 3]]>> =
                                        dom.windings.iter().map(|w| w.edge_js_unit.as_deref()).collect();
                                    let psi = edge_unit_load_dots(
                                        mesh,
                                        edge_mesh,
                                        materials,
                                        region_specs,
                                        &unit_js,
                                        &st.a_edge,
                                    )?;
                                    for (wi, w) in dom.windings.iter_mut().enumerate() {
                                        let cur = w_cur[wi];
                                        let r_base = if w.solid { w.r_end } else { w.r_dc + w.r_end };
                                        let r_eff = (r_base
                                            * (1.0 + w.alpha_r * (w.temp_c - w.t_ref)).max(0.05))
                                        .max(1e-6);
                                        let di_dt = if w.has_prev { (cur - w.last_i) * inv_dt } else { 0.0 };
                                        let dpsi_dt = if w.has_prev { (psi[wi] - w.last_psi) * inv_dt } else { 0.0 };
                                        w.solve_i = cur;
                                        w.edge_psi = psi[wi];
                                        w.edge_last_v = r_eff * cur + w.l_end * di_dt + dpsi_dt;
                                        w.edge_last_cu = r_eff * cur * cur;
                                    }
                                }
                                transient.set_initial_currents(w_cur.clone());
                                *last_b = st.elem_b;
                                *last_h = st.elem_h;
                                *last_je = st.elem_je;
                                *last_loss = st.elem_loss_density;
                                *last_energy = st.energy;
                                *last_max_b = st.max_b;
                                *last_eddy_loss = st.total_eddy_loss;
                            }
                        }
                    }
                    Self::update_domain_motions(dom);
                    if dom.windings.iter().any(|w| w.elec_wired) {
                        match &mut dom.solver {
                            DomainSolver::Planar { model, last_sol, .. } if !model.windings.is_empty() => {
                                if let Ok(lmat) = inductance_matrix_2d(model, last_sol, true) {
                                    dom.last_inductance = lmat;
                                }
                            }
                            DomainSolver::PlanarSliding { model, last_stator, .. }
                                if !model.stator.windings.is_empty() =>
                            {
                                if let Ok(lmat) = inductance_matrix_2d(&mut model.stator, last_stator, true) {
                                    dom.last_inductance = lmat;
                                }
                            }
                            DomainSolver::PlanarMultiSliding { model, last_stator, .. }
                                if !model.stator.windings.is_empty() =>
                            {
                                if let Ok(lmat) = inductance_matrix_2d(&mut model.stator, last_stator, true) {
                                    dom.last_inductance = lmat;
                                }
                            }
                            DomainSolver::Axi { model, last_sol, .. } if !model.windings.is_empty() => {
                                if let Ok(lmat) = inductance_matrix_axi(model, last_sol, true) {
                                    dom.last_inductance = lmat;
                                }
                            }
                            DomainSolver::Edge3D {
                                mesh,
                                edge_mesh,
                                materials,
                                region_specs,
                                gauge,
                                dirichlet_a,
                                transient,
                                ..
                            } if !dom.windings.is_empty() => {
                                let all_linear = materials.iter().all(|m| m.bh.is_linear());
                                if dom.last_inductance.is_empty() || !all_linear {
                                    let unit_f_refs: Vec<Option<&[f64]>> =
                                        dom.windings.iter().map(|w| w.edge_f_unit.as_deref()).collect();
                                    if let Ok(mut lmat) = extract_edge_inductance_matrix(
                                        mesh,
                                        edge_mesh,
                                        materials,
                                        region_specs,
                                        *gauge,
                                        dirichlet_a,
                                        &unit_f_refs,
                                        Some(&transient.a_prev),
                                        true,
                                    ) {
                                        for w in &dom.windings {
                                            if let Some(row) = lmat.get_mut(w.winding_idx)
                                                && let Some(diag) = row.get_mut(w.winding_idx)
                                            {
                                                *diag += w.l_end;
                                            }
                                        }
                                        dom.last_inductance = lmat;
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    Self::update_domain_winding_states(dom);
                }

                // Accumulate winding copper + eddy losses and domain-level losses to heat hooks
                if let Some(hi) = dom.heat_idx {
                    let dom_loss = dom.last_core_loss_w
                        + match &dom.solver {
                            DomainSolver::Planar { last_sol, .. } => last_sol.total_eddy_loss,
                            DomainSolver::PlanarSliding { last_stator, last_rotor, .. } => {
                                last_stator.total_eddy_loss + last_rotor.total_eddy_loss
                            }
                            DomainSolver::PlanarMultiSliding { last_stator, last_movers, .. } => {
                                last_stator.total_eddy_loss + last_movers.iter().map(|m| m.total_eddy_loss).sum::<f64>()
                            }
                            DomainSolver::Axi { last_sol, .. } => last_sol.total_eddy_loss,
                            DomainSolver::Edge3D { last_eddy_loss, .. } => *last_eddy_loss,
                            _ => 0.0,
                        };
                    heat_hooks[hi].add_loss_power(dom_loss, dt);
                }
                for w in &dom.windings {
                    if let Some(hi) = w.heat_idx {
                        let cu = match &dom.solver {
                            DomainSolver::Planar { last_sol, .. } => {
                                last_sol.winding_copper_loss.get(w.winding_idx).copied().unwrap_or(0.0)
                            }
                            DomainSolver::PlanarSliding { last_stator, last_rotor, .. } => {
                                if w.on_rotor {
                                    last_rotor.winding_copper_loss.get(w.winding_idx).copied().unwrap_or(0.0)
                                } else {
                                    last_stator.winding_copper_loss.get(w.winding_idx).copied().unwrap_or(0.0)
                                }
                            }
                            DomainSolver::PlanarMultiSliding { last_stator, last_movers, .. } => {
                                let s = match w.band_idx {
                                    Some(k) => last_movers.get(k).unwrap_or(last_stator),
                                    None => last_stator,
                                };
                                s.winding_copper_loss.get(w.winding_idx).copied().unwrap_or(0.0)
                            }
                            DomainSolver::Axi { last_sol, .. } => {
                                last_sol.winding_copper_loss.get(w.winding_idx).copied().unwrap_or(0.0)
                            }
                            DomainSolver::Edge3D { .. } => w.edge_last_cu,
                            _ => 0.0,
                        };
                        heat_hooks[hi].add_loss_power(cu, dt);
                    }
                }
            }
        }

        self.push_forces_to_chrono(sim)?;
        self.collect_channels();
        Ok(())
    }

    /// Commits accepted step history for `ReluctanceNetwork`, `Fem2dModel`, `AxiModel`, `SlidingModel`.
    pub fn commit_step(&mut self, dt: f64) {
        let cf = Coef::be(dt.max(1e-12));
        for isl in &mut self.islands {
            isl.net.commit_step(dt, cf);
        }
        for dom in &mut self.domains {
            match &mut dom.solver {
                DomainSolver::Planar { model, .. } => model.commit_step(cf),
                DomainSolver::PlanarSliding { model, .. } => model.commit_step(cf),
                DomainSolver::PlanarMultiSliding { model, .. } => model.commit_step(cf),
                DomainSolver::Axi { model, .. } => model.commit_step(cf),
                DomainSolver::Scalar3D { .. } | DomainSolver::Edge3D { .. } => {}
            }
        }
    }

    /// Pushes computed electromagnetic forces and torques to Chrono shafts, rigid bodies, and FE parts.
    ///
    /// Nodal loads on structural FE parts are accumulated (`+=`) across all acting links (including
    /// multiple `mag_motion_link`s on one FE part and stator reactions on FE parts/nodes) before a
    /// single `sim.nodes_ext_force` / `sim.nodes_ext_torque` update per step.
    pub fn push_forces_to_chrono(&self, sim: &mut crate::chrono::Sim) -> Result<(), String> {
        let mut fe_forces: HashMap<i32, [f64; 3]> = HashMap::new();
        let mut fe_torques: HashMap<i32, [f64; 3]> = HashMap::new();
        let add_vec = |map: &mut HashMap<i32, [f64; 3]>, nid: i32, v: [f64; 3]| {
            let e = map.entry(nid).or_insert([0.0; 3]);
            e[0] += v[0];
            e[1] += v[1];
            e[2] += v[2];
        };

        for isl in &self.islands {
            for g in &isl.gaps {
                match &g.target {
                    MotionTarget::Shaft { item, .. } => {
                        sim.shaft_torque_set(*item, g.last_force);
                    }
                    MotionTarget::Body { fns, .. } => {
                        for k in 0..3 {
                            sim.function_set_const(fns[k], g.last_force * g.axis[k]);
                            sim.function_set_const(fns[3 + k], 0.0);
                        }
                    }
                    MotionTarget::FePart { set } if !set.nodes.is_empty() => {
                        for &nid in &set.nodes {
                            fe_forces.entry(nid).or_insert([0.0; 3]);
                        }
                        let inv_n = 1.0 / (set.pos.len().max(1) as f64);
                        let mut cen = [0.0; 3];
                        for p in &set.pos {
                            cen[0] += p[0] * inv_n;
                            cen[1] += p[1] * inv_n;
                            cen[2] += p[2] * inv_n;
                        }
                        let w_act = EmLoad {
                            force: [g.last_force * g.axis[0], g.last_force * g.axis[1], g.last_force * g.axis[2]],
                            torque: [0.0; 3],
                        };
                        let (f_struct, _) = wrench::distribute_wrench_to_nodes(w_act, cen, &set.pos);
                        for (&nid, &fv) in set.nodes.iter().zip(&f_struct) {
                            add_vec(&mut fe_forces, nid, fv);
                        }
                    }
                    _ => {}
                }
                match &g.reaction {
                    MotionTarget::Shaft { item, .. } => {
                        sim.shaft_torque_set(*item, -g.last_force);
                    }
                    MotionTarget::Body { fns, .. } => {
                        for k in 0..3 {
                            sim.function_set_const(fns[k], -g.last_force * g.axis[k]);
                            sim.function_set_const(fns[3 + k], 0.0);
                        }
                    }
                    MotionTarget::FePart { set } if !set.nodes.is_empty() => {
                        for &nid in &set.nodes {
                            fe_forces.entry(nid).or_insert([0.0; 3]);
                        }
                        let inv_n = 1.0 / (set.pos.len().max(1) as f64);
                        let mut cen = [0.0; 3];
                        for p in &set.pos {
                            cen[0] += p[0] * inv_n;
                            cen[1] += p[1] * inv_n;
                            cen[2] += p[2] * inv_n;
                        }
                        let w_react = EmLoad {
                            force: [-g.last_force * g.axis[0], -g.last_force * g.axis[1], -g.last_force * g.axis[2]],
                            torque: [0.0; 3],
                        };
                        let (f_struct, _) = wrench::distribute_wrench_to_nodes(w_react, cen, &set.pos);
                        for (&nid, &fv) in set.nodes.iter().zip(&f_struct) {
                            add_vec(&mut fe_forces, nid, fv);
                        }
                    }
                    _ => {}
                }
            }
        }
        for dom in &self.domains {
            for mot in &dom.motions {
                let load = mot.last_load;
                if let Some((_, item, _)) = mot.target_shaft {
                    sim.shaft_torque_set(item, wrench::shaft_torque(load, mot.axis));
                }
                if let Some((_, item)) = mot.reaction_shaft {
                    sim.shaft_torque_set(item, wrench::shaft_torque(wrench::reaction(load), mot.axis));
                }
                if let Some((_, _, fns)) = mot.target_body {
                    for (f, v) in fns.iter().zip(wrench::body_load_values(load)) {
                        sim.function_set_const(*f, v);
                    }
                }
                if let Some((_, fns)) = mot.reaction_body {
                    for (f, v) in fns.iter().zip(wrench::body_load_values(wrench::reaction(load))) {
                        sim.function_set_const(*f, v);
                    }
                }
                if mot.map_fe_loads
                    && let Some(set) = &mot.target_fe
                    && !mot.fe_node_map.is_empty()
                {
                    for &nid in &set.nodes {
                        fe_forces.entry(nid).or_insert([0.0; 3]);
                    }
                    let nodal_src: Option<(Vec<[f64; 3]>, Vec<[f64; 3]>)> = match &dom.solver {
                        DomainSolver::Planar { model, last_sol, .. } => {
                            nodal_forces_2d(model, last_sol, &mot.region_ids).ok().map(|fm| {
                                let pos = model.nodes.iter().map(|p| [p[0], p[1], 0.0]).collect();
                                (fm, pos)
                            })
                        }
                        DomainSolver::PlanarSliding { model, last_stator, last_rotor, .. } => {
                            let (sub_m, sub_s) =
                                if mot.on_rotor { (&model.rotor, last_rotor) } else { (&model.stator, last_stator) };
                            nodal_forces_2d(sub_m, sub_s, &mot.region_ids).ok().map(|fm| {
                                let pos = sub_m.nodes.iter().map(|p| [p[0], p[1], 0.0]).collect();
                                (fm, pos)
                            })
                        }
                        DomainSolver::PlanarMultiSliding { model, last_stator, last_movers, .. } => {
                            let (sub_m, sub_s) = match mot.band_idx {
                                Some(k) => (&model.movers[k], &last_movers[k]),
                                None => (&model.stator, last_stator),
                            };
                            nodal_forces_2d(sub_m, sub_s, &mot.region_ids).ok().map(|fm| {
                                let pos = sub_m.nodes.iter().map(|p| [p[0], p[1], 0.0]).collect();
                                (fm, pos)
                            })
                        }
                        DomainSolver::Axi { model, last_sol, .. } => {
                            nodal_forces_axi(model, last_sol, &mot.region_ids).ok().map(|fm| {
                                let pos = model.nodes.iter().map(|p| [p[0], 0.0, p[1]]).collect();
                                (fm, pos)
                            })
                        }
                        DomainSolver::Scalar3D { mesh, last_sol, .. } => {
                            let fm =
                                nodal_forces_3d(mesh, &last_sol.elem_b, None, &mot.region_ids, &mot.air_region_ids);
                            Some((fm, mesh.nodes.clone()))
                        }
                        DomainSolver::Edge3D { mesh, last_b, last_je, .. } => {
                            let fm = nodal_forces_3d(mesh, last_b, Some(last_je), &mot.region_ids, &mot.air_region_ids);
                            Some((fm, mesh.nodes.clone()))
                        }
                    };
                    if let Some((fm, src_pos)) = nodal_src {
                        let pos_cur: Vec<[f64; 3]> = if mot.fe_last_disp.len() == set.pos.len() {
                            set.pos
                                .iter()
                                .zip(&mot.fe_last_disp)
                                .map(|(p, u)| [p[0] + u[0], p[1] + u[1], p[2] + u[2]])
                                .collect()
                        } else {
                            set.pos.clone()
                        };
                        let (f_struct, resid_t) =
                            wrench::map_nodal_conservative(&fm, &src_pos, &mot.fe_node_map, &pos_cur);
                        for (&nid, &fv) in set.nodes.iter().zip(&f_struct) {
                            add_vec(&mut fe_forces, nid, fv);
                        }
                        if norm3(resid_t) > 1e-12 && !set.nodes.is_empty() {
                            let share = 1.0 / (set.nodes.len() as f64);
                            let tv = [resid_t[0] * share, resid_t[1] * share, resid_t[2] * share];
                            for &nid in &set.nodes {
                                add_vec(&mut fe_torques, nid, tv);
                            }
                        }
                    }
                } else if !mot.map_fe_loads
                    && mot.target_body.is_none()
                    && mot.target_shaft.is_none()
                    && let Some(set) = &mot.target_fe
                    && !set.nodes.is_empty()
                {
                    for &nid in &set.nodes {
                        fe_forces.entry(nid).or_insert([0.0; 3]);
                    }
                    let pos_cur: Vec<[f64; 3]> = if mot.fe_last_disp.len() == set.pos.len() {
                        set.pos
                            .iter()
                            .zip(&mot.fe_last_disp)
                            .map(|(p, u)| [p[0] + u[0], p[1] + u[1], p[2] + u[2]])
                            .collect()
                    } else {
                        set.pos.clone()
                    };
                    let (f_struct, resid_t) = wrench::distribute_wrench_to_nodes(load, mot.origin, &pos_cur);
                    for (&nid, &fv) in set.nodes.iter().zip(&f_struct) {
                        add_vec(&mut fe_forces, nid, fv);
                    }
                    if norm3(resid_t) > 1e-12 {
                        let share = 1.0 / (set.nodes.len() as f64);
                        let tv = [resid_t[0] * share, resid_t[1] * share, resid_t[2] * share];
                        for &nid in &set.nodes {
                            add_vec(&mut fe_torques, nid, tv);
                        }
                    }
                }
                if let Some(set) = &mot.reaction_fe
                    && !set.nodes.is_empty()
                {
                    for &nid in &set.nodes {
                        fe_forces.entry(nid).or_insert([0.0; 3]);
                    }
                    let w_react = wrench::reaction(load);
                    let (f_struct, resid_t) = wrench::distribute_wrench_to_nodes(w_react, mot.origin, &set.pos);
                    for (&nid, &fv) in set.nodes.iter().zip(&f_struct) {
                        add_vec(&mut fe_forces, nid, fv);
                    }
                    if norm3(resid_t) > 1e-12 {
                        let share = 1.0 / (set.nodes.len() as f64);
                        let tv = [resid_t[0] * share, resid_t[1] * share, resid_t[2] * share];
                        for &nid in &set.nodes {
                            add_vec(&mut fe_torques, nid, tv);
                        }
                    }
                }
                if let Some((nid, r_node)) = mot.reaction_node {
                    let w_react = wrench::reaction(load);
                    let d = sub3(mot.origin, r_node);
                    let f = w_react.force;
                    let t_shift = [d[1] * f[2] - d[2] * f[1], d[2] * f[0] - d[0] * f[2], d[0] * f[1] - d[1] * f[0]];
                    add_vec(&mut fe_forces, nid, f);
                    add_vec(
                        &mut fe_torques,
                        nid,
                        [
                            w_react.torque[0] + t_shift[0],
                            w_react.torque[1] + t_shift[1],
                            w_react.torque[2] + t_shift[2],
                        ],
                    );
                }
            }
        }
        if !fe_forces.is_empty() {
            let mut entries: Vec<(i32, [f64; 3])> = fe_forces.into_iter().collect();
            entries.sort_by_key(|&(id, _)| id);
            let ids: Vec<i32> = entries.iter().map(|&(id, _)| id).collect();
            let fs: Vec<[f64; 3]> = entries.iter().map(|&(_, f)| f).collect();
            sim.nodes_ext_force(&ids, &fs)?;
        }
        if !fe_torques.is_empty() {
            let mut entries: Vec<(i32, [f64; 3])> = fe_torques.into_iter().collect();
            entries.sort_by_key(|&(id, _)| id);
            let ids: Vec<i32> = entries.iter().map(|&(id, _)| id).collect();
            let ts: Vec<[f64; 3]> = entries.iter().map(|&(_, t)| t).collect();
            let _ = sim.nodes_ext_torque(&ids, &ts)?;
        }
        Ok(())
    }

    /// Pushes accumulated losses from the last step into `thermal_net` (before `thermal.before`).
    pub fn push_heat_to_thermal(&mut self, th: &mut crate::thermal_net::Runtime, dt: f64) {
        if dt <= 0.0 {
            return;
        }
        for hk in &mut self.heat_hooks {
            let Some(ei) = hk.ext_idx else { continue };
            let e_j = hk.take_loss_j();
            let p_mean = e_j / dt;
            let t_k = th.ext_temp(ei);
            // In thermal_net::Runtime, `e.q` is heat LEAVING the node, so `-p_mean` injects heat.
            let extra = hk.debt_j / dt;
            th.ext_set(ei, 0.0, t_k, -p_mean - extra);
            hk.last_q_sent = p_mean;
            hk.last_dt = dt;
        }
    }

    /// Pulls updated node temperatures from `thermal_net` (after `thermal.after`), pushes them
    /// into windings ($R(T), \sigma(T)$) and magnets ($B_r(T), H_{cJ}(T)$), and refreshes
    /// magnetostatic / algebraic states immediately so temperature steps take effect at the
    /// same exchange step without a 2-step lag.
    pub fn pull_temp_from_thermal(&mut self, th: &crate::thermal_net::Runtime) {
        for hk in &mut self.heat_hooks {
            let Some(ei) = hk.ext_idx else { continue };
            if hk.last_dt > 0.0 {
                // `ext_heat` is heat leaving the node -> `-ext_heat` entered the node
                let q_absorbed = -th.ext_heat(ei);
                hk.debt_j += (hk.last_q_sent - q_absorbed) * hk.last_dt;
                hk.last_dt = 0.0;
            }
            hk.set_temp_k(th.ext_temp(ei));
        }

        let mut any_changed = false;
        {
            let Self { islands, domains, heat_hooks, .. } = self;
            for isl in islands.iter_mut() {
                let mut pm_changed = false;
                let mut mmf_changed = false;
                for m in &isl.mmfs {
                    if let Some(hi) = m.heat_idx
                        && let MagBranch::Mmf(mb) = &mut isl.net.branches[m.branch_idx]
                    {
                        let tc = heat_hooks[hi].temp_c();
                        if (tc - mb.temp_c).abs() > 1e-12 {
                            mb.temp_c = tc;
                            mmf_changed = true;
                        }
                    }
                }
                for c in &isl.cores {
                    if let Some(hi) = c.heat_idx
                        && let MagBranch::Core(cb) = &mut isl.net.branches[c.branch_idx]
                    {
                        let tc = heat_hooks[hi].temp_c();
                        if (tc - cb.temp_c).abs() > 1e-12 {
                            cb.temp_c = tc;
                            any_changed = true;
                        }
                    }
                }
                for p in &isl.pms {
                    if let Some(hi) = p.heat_idx
                        && let MagBranch::Pm(pb) = &mut isl.net.branches[p.branch_idx]
                    {
                        let tc = heat_hooks[hi].temp_c();
                        if (tc - pb.temp_c).abs() > 1e-12 {
                            pb.temp_c = tc;
                            pm_changed = true;
                        }
                    }
                }
                if pm_changed || mmf_changed {
                    any_changed = true;
                }
                let has_ja = isl.net.branches.iter().any(|b| matches!(b, MagBranch::Core(c) if c.ja.is_some()));
                let has_wired_mmf = isl.mmfs.iter().any(|m| m.elec_wired);
                if pm_changed && !has_ja && !has_wired_mmf {
                    let disps = Self::branch_disps_for(isl);
                    let last_currents: Vec<f64> = isl
                        .mmfs
                        .iter()
                        .map(|m| {
                            if m.imposed {
                                0.0
                            } else {
                                isl.last_sol.branches.get(m.branch_idx).map(|r| r.current).unwrap_or(0.0)
                            }
                        })
                        .collect();
                    if let Ok(sol) = isl.net.refresh_algebraic_preserving_history(&disps, &last_currents) {
                        for g in &mut isl.gaps {
                            g.last_force = sol.branches.get(g.branch_idx).map(|r| r.force).unwrap_or(0.0);
                        }
                        isl.last_sol = sol;
                    }
                } else if mmf_changed {
                    let mut total_cu = 0.0;
                    for m in &isl.mmfs {
                        if !m.imposed
                            && let MagBranch::Mmf(mb) = &isl.net.branches[m.branch_idx]
                            && let Some(br) = isl.last_sol.branches.get_mut(m.branch_idx)
                        {
                            br.copper_loss = mb.r_at_temp() * br.current * br.current;
                            total_cu += br.copper_loss;
                        }
                    }
                    isl.last_sol.total_copper_loss = total_cu;
                }
            }
            for dom in domains.iter_mut() {
                let mut w_changed = false;
                let mut pm_changed = false;
                for w in &mut dom.windings {
                    if let Some(hi) = w.heat_idx {
                        let tc = heat_hooks[hi].temp_c();
                        if (tc - w.temp_c).abs() > 1e-12 {
                            w.temp_c = tc;
                            w_changed = true;
                        }
                    }
                }
                for m in &mut dom.magnets {
                    if let Some(hi) = m.heat_idx {
                        let tc = heat_hooks[hi].temp_c();
                        if (tc - m.temp_c).abs() > 1e-12 {
                            m.temp_c = tc;
                            pm_changed = true;
                        }
                    }
                }
                if !(w_changed || pm_changed) {
                    continue;
                }
                any_changed = true;
                Self::sync_domain_temps(dom);
                if pm_changed
                    && (dom.formulation == "Magnetostatic" || matches!(dom.solver, DomainSolver::Scalar3D { .. }))
                {
                    let is_3d_dom = matches!(dom.solver, DomainSolver::Scalar3D { .. } | DomainSolver::Edge3D { .. });
                    let last_w_cur: Vec<f64> =
                        dom.windings.iter().map(|w| if is_3d_dom { w.solve_i } else { w.last_i }).collect();
                    let _ = Self::solve_domain_static_opt(dom, &last_w_cur, false);
                } else if w_changed {
                    // Refresh stranded winding copper loss P(T) = R(T) I^2 immediately without re-solving FE
                    for w in &dom.windings {
                        if w.solid {
                            continue;
                        }
                        let r_eff = ((w.r_dc + w.r_end) * (1.0 + w.alpha_r * (w.temp_c - w.t_ref)).max(0.05)).max(1e-6);
                        match &mut dom.solver {
                            DomainSolver::Planar { last_sol, .. } => {
                                if let Some(cu) = last_sol.winding_copper_loss.get_mut(w.winding_idx) {
                                    let cur = last_sol.winding_currents.get(w.winding_idx).copied().unwrap_or(0.0);
                                    *cu = r_eff * cur * cur;
                                }
                            }
                            DomainSolver::PlanarSliding { last_stator, last_rotor, .. } => {
                                let s = if w.on_rotor { last_rotor } else { last_stator };
                                if let Some(cu) = s.winding_copper_loss.get_mut(w.winding_idx) {
                                    let cur = s.winding_currents.get(w.winding_idx).copied().unwrap_or(0.0);
                                    *cu = r_eff * cur * cur;
                                }
                            }
                            DomainSolver::PlanarMultiSliding { last_stator, last_movers, .. } => {
                                let s = match w.band_idx {
                                    Some(k) => last_movers.get_mut(k).unwrap_or(last_stator),
                                    None => last_stator,
                                };
                                if let Some(cu) = s.winding_copper_loss.get_mut(w.winding_idx) {
                                    let cur = s.winding_currents.get(w.winding_idx).copied().unwrap_or(0.0);
                                    *cu = r_eff * cur * cur;
                                }
                            }
                            DomainSolver::Axi { last_sol, .. } => {
                                if let Some(cu) = last_sol.winding_copper_loss.get_mut(w.winding_idx) {
                                    let cur = last_sol.winding_currents.get(w.winding_idx).copied().unwrap_or(0.0);
                                    *cu = r_eff * cur * cur;
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        if any_changed {
            self.collect_channels();
        }
    }

    /// Updates all output channels in `self.out`.
    pub fn collect_channels(&mut self) {
        for isl in &self.islands {
            let sol = &isl.last_sol;
            for g in &isl.gaps {
                if let Some(r) = sol.branches.get(g.branch_idx) {
                    self.out[g.out_base] = r.flux;
                    self.out[g.out_base + 1] = r.b;
                    self.out[g.out_base + 2] = r.mmf_drop;
                    self.out[g.out_base + 3] = r.reluctance;
                    let gap_val = if let MagBranch::Reluctance(rb) = &isl.net.branches[g.branch_idx] {
                        rb.effective_gap(g.last_disp)
                    } else {
                        0.0
                    };
                    self.out[g.out_base + 4] = gap_val;
                    self.out[g.out_base + 5] = r.force;
                    self.out[g.out_base + 6] = r.energy;
                }
            }
            for c in &isl.cores {
                if let Some(r) = sol.branches.get(c.branch_idx) {
                    let mu_r = if r.h.abs() > 1e-12 { (r.b / (MU0 * r.h)).abs() } else { 1.0 };
                    let t_k = c.heat_idx.map(|i| self.heat_hooks[i].temp_k).unwrap_or(298.15);
                    self.out[c.out_base] = r.flux;
                    self.out[c.out_base + 1] = r.b;
                    self.out[c.out_base + 2] = r.h;
                    self.out[c.out_base + 3] = mu_r;
                    self.out[c.out_base + 4] = r.core_loss;
                    self.out[c.out_base + 5] = t_k;
                }
            }
            for p in &isl.pms {
                if let Some(r) = sol.branches.get(p.branch_idx) {
                    self.out[p.out_base] = r.flux;
                    self.out[p.out_base + 1] = r.b;
                    self.out[p.out_base + 2] = r.h;
                    self.out[p.out_base + 3] = if r.demagnetized { 1.0 } else { 0.0 };
                }
            }
            for m in &isl.mmfs {
                if let Some(r) = sol.branches.get(m.branch_idx) {
                    let mmf_val = if let MagBranch::Mmf(mb) = &isl.net.branches[m.branch_idx] {
                        mb.turns * r.current
                    } else {
                        r.mmf_drop
                    };
                    self.out[m.out_base] = r.flux;
                    self.out[m.out_base + 1] = mmf_val;
                    self.out[m.out_base + 2] = r.current;
                    self.out[m.out_base + 3] = r.voltage;
                    self.out[m.out_base + 4] = r.back_emf;
                    self.out[m.out_base + 5] = r.copper_loss;
                }
            }
            for pr in &isl.probes {
                if let Some(r) = sol.branches.get(pr.branch_idx) {
                    self.out[pr.out_base] = r.flux;
                    self.out[pr.out_base + 1] = r.b;
                    self.out[pr.out_base + 2] = r.dflux_dt;
                }
            }
        }

        for dom in &self.domains {
            let (e_st, ce_st, max_b, eddy_w) = match &dom.solver {
                DomainSolver::Planar { last_sol, .. } => {
                    (last_sol.total_energy, last_sol.total_coenergy, last_sol.max_b, last_sol.total_eddy_loss)
                }
                DomainSolver::PlanarSliding { last_stator, last_rotor, .. } => (
                    last_stator.total_energy + last_rotor.total_energy,
                    last_stator.total_coenergy + last_rotor.total_coenergy,
                    last_stator.max_b.max(last_rotor.max_b),
                    last_stator.total_eddy_loss + last_rotor.total_eddy_loss,
                ),
                DomainSolver::PlanarMultiSliding { last_stator, last_movers, .. } => (
                    last_stator.total_energy + last_movers.iter().map(|m| m.total_energy).sum::<f64>(),
                    last_stator.total_coenergy + last_movers.iter().map(|m| m.total_coenergy).sum::<f64>(),
                    last_movers.iter().fold(last_stator.max_b, |a, m| a.max(m.max_b)),
                    last_stator.total_eddy_loss + last_movers.iter().map(|m| m.total_eddy_loss).sum::<f64>(),
                ),
                DomainSolver::Axi { last_sol, .. } => {
                    (last_sol.total_energy, last_sol.total_coenergy, last_sol.max_b, last_sol.total_eddy_loss)
                }
                DomainSolver::Scalar3D { last_sol, .. } => (last_sol.energy, last_sol.coenergy, last_sol.max_b, 0.0),
                DomainSolver::Edge3D { last_energy, last_coenergy, last_max_b, last_eddy_loss, .. } => {
                    (*last_energy, *last_coenergy, *last_max_b, *last_eddy_loss)
                }
            };
            self.out[dom.out_base] = e_st;
            self.out[dom.out_base + 1] = ce_st;
            self.out[dom.out_base + 2] = max_b;
            self.out[dom.out_base + 3] = eddy_w;
            self.out[dom.out_base + 4] = dom.last_core_loss_w;

            let n_active_3d = dom.windings.iter().filter(|x| x.solve_i != 0.0).count();
            for w in &dom.windings {
                let (cur, volt, psi, cu) = match &dom.solver {
                    DomainSolver::Planar { last_sol, .. } => (
                        last_sol.winding_currents.get(w.winding_idx).copied().unwrap_or(0.0),
                        last_sol.winding_voltages.get(w.winding_idx).copied().unwrap_or(0.0),
                        last_sol.winding_flux_linkage.get(w.winding_idx).copied().unwrap_or(0.0),
                        last_sol.winding_copper_loss.get(w.winding_idx).copied().unwrap_or(0.0),
                    ),
                    DomainSolver::PlanarSliding { last_stator, last_rotor, .. } => {
                        let s = if w.on_rotor { last_rotor } else { last_stator };
                        (
                            s.winding_currents.get(w.winding_idx).copied().unwrap_or(0.0),
                            s.winding_voltages.get(w.winding_idx).copied().unwrap_or(0.0),
                            s.winding_flux_linkage.get(w.winding_idx).copied().unwrap_or(0.0),
                            s.winding_copper_loss.get(w.winding_idx).copied().unwrap_or(0.0),
                        )
                    }
                    DomainSolver::PlanarMultiSliding { last_stator, last_movers, .. } => {
                        let s = match w.band_idx {
                            Some(k) => last_movers.get(k).unwrap_or(last_stator),
                            None => last_stator,
                        };
                        (
                            s.winding_currents.get(w.winding_idx).copied().unwrap_or(0.0),
                            s.winding_voltages.get(w.winding_idx).copied().unwrap_or(0.0),
                            s.winding_flux_linkage.get(w.winding_idx).copied().unwrap_or(0.0),
                            s.winding_copper_loss.get(w.winding_idx).copied().unwrap_or(0.0),
                        )
                    }
                    DomainSolver::Axi { last_sol, .. } => (
                        last_sol.winding_currents.get(w.winding_idx).copied().unwrap_or(0.0),
                        last_sol.winding_voltages.get(w.winding_idx).copied().unwrap_or(0.0),
                        last_sol.winding_flux_linkage.get(w.winding_idx).copied().unwrap_or(0.0),
                        last_sol.winding_copper_loss.get(w.winding_idx).copied().unwrap_or(0.0),
                    ),
                    // 3D scalar potential: the imposed current; Ψ = 2W / I when this is the only current-carrying winding of a
                    // linear problem without magnets (W is the total field energy, so W = ½ L I² and Ψ = L I). Otherwise Ψ is
                    // not separable from the stored energy and reads 0.
                    DomainSolver::Scalar3D { materials, last_sol, .. } => {
                        let separable = n_active_3d == 1
                            && w.solve_i != 0.0
                            && dom.magnets.is_empty()
                            && materials.iter().all(|m| m.bh.is_linear());
                        let psi = if separable { 2.0 * last_sol.energy / w.solve_i } else { 0.0 };
                        (w.solve_i, 0.0, psi, 0.0)
                    }
                    // 3D edge elements: solved/imposed current, terminal voltage, Ψ = ∫ A·J_unit dV, and copper loss
                    DomainSolver::Edge3D { .. } => (w.solve_i, w.edge_last_v, w.edge_psi, w.edge_last_cu),
                };
                let l_3d = (matches!(dom.solver, DomainSolver::Scalar3D { .. } | DomainSolver::Edge3D { .. })
                    && n_active_3d == 1
                    && w.solve_i != 0.0
                    && psi != 0.0)
                    .then(|| psi / w.solve_i);
                let l_self = l_3d.unwrap_or_else(|| {
                    dom.last_inductance
                        .get(w.winding_idx)
                        .and_then(|r| r.get(w.winding_idx))
                        .copied()
                        .unwrap_or(w.l_end)
                });
                let r_base = if w.solid { w.r_end } else { w.r_dc + w.r_end };
                let r_eff = (r_base * (1.0 + w.alpha_r * (w.temp_c - w.t_ref)).max(0.05)).max(1e-6);
                self.out[w.out_base] = cur;
                self.out[w.out_base + 1] = volt;
                self.out[w.out_base + 2] = psi;
                self.out[w.out_base + 3] = l_self;
                self.out[w.out_base + 4] = volt - r_eff * cur;
                self.out[w.out_base + 5] = cu;
                self.out[w.out_base + 6] = 0.0;
            }

            for m in &dom.magnets {
                let r_set: HashSet<u32> = m.region_ids.iter().copied().collect();
                let mut sum_vol = 0.0;
                let mut sum_b_vol = 0.0;
                let mut sum_eddy = 0.0;
                let mut min_h_par = f64::INFINITY;
                let mut scan_2d = |mesh: &Mesh, sol: &Fem2dSolution, depth: f64| {
                    for (ei, e) in mesh.elems.iter().enumerate() {
                        if !r_set.contains(&mesh.elem_region_of(ei)) {
                            continue;
                        }
                        let p0 = mesh.nodes[e[0] as usize];
                        let p1 = mesh.nodes[e[1] as usize];
                        let p2 = mesh.nodes[e[2] as usize];
                        let area = 0.5 * ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1])).abs();
                        let vol = area * depth;
                        let bv = sol.elem_b.get(ei).copied().unwrap_or([0.0, 0.0]);
                        let hv = sol.elem_h.get(ei).copied().unwrap_or([0.0, 0.0]);
                        let cx = (p0[0] + p1[0] + p2[0]) / 3.0;
                        let cy = (p0[1] + p1[1] + p2[1]) / 3.0;
                        let dir = compute_pm_dir_2d(&m.dir_mode, m.dir, m.pole_pairs, m.origin, [cx, cy]);
                        let h_par = hv[0] * dir[0] + hv[1] * dir[1];
                        sum_vol += vol;
                        sum_b_vol += vol * bv[0].hypot(bv[1]);
                        sum_eddy += vol * sol.elem_eddy_loss.get(ei).copied().unwrap_or(0.0);
                        min_h_par = min_h_par.min(h_par);
                    }
                };
                let (margin, _demag) = match &dom.solver {
                    DomainSolver::Planar { model, last_sol, .. } => {
                        scan_2d(&model.mesh, last_sol, model.depth);
                        (last_sol.pm_min_demag_margin_pct, last_sol.pm_demagnetized)
                    }
                    DomainSolver::PlanarSliding { model, last_stator, last_rotor, .. } => {
                        scan_2d(&model.stator.mesh, last_stator, model.stator.depth);
                        scan_2d(&model.rotor.mesh, last_rotor, model.rotor.depth);
                        (
                            last_stator.pm_min_demag_margin_pct.min(last_rotor.pm_min_demag_margin_pct),
                            last_stator.pm_demagnetized || last_rotor.pm_demagnetized,
                        )
                    }
                    DomainSolver::PlanarMultiSliding { model, last_stator, last_movers, .. } => {
                        scan_2d(&model.stator.mesh, last_stator, model.stator.depth);
                        let mut m_min = last_stator.pm_min_demag_margin_pct;
                        let mut dem = last_stator.pm_demagnetized;
                        for (mv, ms) in model.movers.iter().zip(last_movers) {
                            scan_2d(&mv.mesh, ms, mv.depth);
                            m_min = m_min.min(ms.pm_min_demag_margin_pct);
                            dem |= ms.pm_demagnetized;
                        }
                        (m_min, dem)
                    }
                    DomainSolver::Axi { model, last_sol, .. } => {
                        for (ei, e) in model.elems.iter().enumerate() {
                            if !r_set.contains(&model.mesh.elem_region_of(ei)) {
                                continue;
                            }
                            let p0 = model.nodes[e[0]];
                            let p1 = model.nodes[e[1]];
                            let p2 = model.nodes[e[2]];
                            let area =
                                0.5 * ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1])).abs();
                            let rc = ((p0[0] + p1[0] + p2[0]) / 3.0).max(0.0);
                            let vol = 2.0 * PI * rc * area;
                            let bv = last_sol.elem_b.get(ei).copied().unwrap_or([0.0, 0.0]);
                            let hv = last_sol.elem_h.get(ei).copied().unwrap_or([0.0, 0.0]);
                            let zc = (p0[1] + p1[1] + p2[1]) / 3.0;
                            let dir = compute_pm_dir_2d(&m.dir_mode, m.dir, m.pole_pairs, m.origin, [rc, zc]);
                            sum_vol += vol;
                            sum_b_vol += vol * bv[0].hypot(bv[1]);
                            sum_eddy += vol * last_sol.elem_eddy_loss.get(ei).copied().unwrap_or(0.0);
                            min_h_par = min_h_par.min(hv[0] * dir[0] + hv[1] * dir[1]);
                        }
                        (last_sol.pm_min_demag_margin_pct, last_sol.pm_demagnetized)
                    }
                    _ => (100.0, false),
                };
                self.out[m.out_base] = if sum_vol > 0.0 { sum_b_vol / sum_vol } else { max_b };
                self.out[m.out_base + 1] = if min_h_par.is_finite() { min_h_par } else { 0.0 };
                self.out[m.out_base + 2] = sum_eddy;
                self.out[m.out_base + 3] = margin;
            }

            for mot in &dom.motions {
                let f = mot.last_load.force;
                let tr = mot.last_load.torque;
                let fmag = norm3(f);
                self.out[mot.out_base] = f[0];
                self.out[mot.out_base + 1] = f[1];
                self.out[mot.out_base + 2] = f[2];
                self.out[mot.out_base + 3] = fmag;
                self.out[mot.out_base + 4] = tr[0];
                self.out[mot.out_base + 5] = tr[1];
                self.out[mot.out_base + 6] = tr[2];
                self.out[mot.out_base + 7] = mot.last_disp;
                self.out[mot.out_base + 8] = mot.last_vel;
            }

            for pr in &dom.probes {
                let (b, h_mag, jz, az) = sample_domain_probe(&dom.solver, pr);
                let b_mag = norm3(b);
                let sig_val = match pr.component.as_str() {
                    "Bx" => b[0],
                    "By" => b[1],
                    "Bz" => b[2],
                    "|H|" => h_mag,
                    "Jz" => jz,
                    "Az" => az,
                    _ => b_mag,
                };
                self.out[pr.out_base] = b[0];
                self.out[pr.out_base + 1] = b[1];
                self.out[pr.out_base + 2] = b[2];
                self.out[pr.out_base + 3] = b_mag;
                self.out[pr.out_base + 4] = h_mag;
                self.out[pr.out_base + 5] = jz;
                self.out[pr.out_base + 6] = az;
                self.out[pr.out_base + 7] = sig_val;
            }
        }
    }
}
