use super::build::{norm3, unit3};
use super::{
    DomainSolver, Island0D, MachineLut, MagDomainSummary, MagFieldSummary, MagRuntime, default_core_loss_speed_exp,
};
use crate::mag::fem2d::HarmonicExcitation;
use crate::mag::fem3d_edge::{
    EdgeDirichletComplexBc, EdgeHarmonicConfig, recover_node_b_tet4, solve_edge_harmonic_sweep,
};
use crate::mag::fem3d_scalar::ScalarResult;
use crate::mag::reluctance::{AcMmfExcitation, MagBranch};
use crate::mag::viz::{
    CoreBhViz, Mag3dDomainViz, Mag3dFrame, Mag3dViz, MagCoil3dViz, MagDomainViz, MagFrame, MagIslandViz, MagProbe3dViz,
    MagProbeViz, MagViz, ReluctanceBranchViz, ReluctanceFrameViz, build_harmonic_field_result,
    build_harmonic_field_result_2d,
};
use crate::model::FnSpec;
use crate::wbm_link::{FieldResult, Spectrum};
use num_complex::Complex64 as C64;
use std::f64::consts::PI;

impl MagRuntime {
    pub(super) fn build_scalar3d_frame(t: f64, last_sol: &ScalarResult) -> Mag3dFrame {
        let phi: Vec<f32> = last_sol.phi.iter().map(|&v| v as f32).collect();
        let bx: Vec<f32> = last_sol.elem_b.iter().map(|b| b[0] as f32).collect();
        let by: Vec<f32> = last_sol.elem_b.iter().map(|b| b[1] as f32).collect();
        let bz: Vec<f32> = last_sol.elem_b.iter().map(|b| b[2] as f32).collect();
        let hx: Vec<f32> = last_sol.elem_h.iter().map(|h| h[0] as f32).collect();
        let hy: Vec<f32> = last_sol.elem_h.iter().map(|h| h[1] as f32).collect();
        let hz: Vec<f32> = last_sol.elem_h.iter().map(|h| h[2] as f32).collect();
        Mag3dFrame::from_slices(t, None, &phi, &bx, &by, &bz, &[], &[]).with_h_and_energy(&hx, &hy, &hz, &[])
    }

    pub(super) fn build_edge3d_frame(
        t: f64,
        last_b: &[[f64; 3]],
        last_h: &[[f64; 3]],
        last_je: &[[f64; 3]],
        last_loss: &[f64],
    ) -> Mag3dFrame {
        let bx: Vec<f32> = last_b.iter().map(|b| b[0] as f32).collect();
        let by: Vec<f32> = last_b.iter().map(|b| b[1] as f32).collect();
        let bz: Vec<f32> = last_b.iter().map(|b| b[2] as f32).collect();
        let hx: Vec<f32> = last_h.iter().map(|h| h[0] as f32).collect();
        let hy: Vec<f32> = last_h.iter().map(|h| h[1] as f32).collect();
        let hz: Vec<f32> = last_h.iter().map(|h| h[2] as f32).collect();
        let jm: Vec<f32> = last_je.iter().map(|j| norm3(*j) as f32).collect();
        let ld: Vec<f32> = last_loss.iter().map(|&p| p as f32).collect();
        Mag3dFrame::from_slices(t, None, &[], &bx, &by, &bz, &jm, &ld).with_h_and_energy(&hx, &hy, &hz, &[])
    }

    pub(super) fn downsample_vec<T>(v: &mut Vec<T>, max_frames: usize) {
        if max_frames == 0 {
            v.clear();
            return;
        }
        if max_frames == 1 {
            if v.len() > 1 {
                let last = v.pop().unwrap();
                v.clear();
                v.push(last);
            }
            return;
        }
        while v.len() > max_frames {
            let last_idx = v.len() - 1;
            let mut idx = 0usize;
            v.retain(|_| {
                let keep = (idx % 2 == 0) || (idx == last_idx);
                idx += 1;
                keep
            });
        }
    }

    /// Captures one time frame for 0D (`MagIslandViz`/`CoreBhViz`), 2D (`MagViz`), and 3D (`Mag3dViz`) visualization viewers.
    pub fn collect_viz_frame(&mut self, t: f64) {
        for isl in &mut self.islands {
            for cb in &isl.cores {
                if let Some(br) = isl.last_sol.branches.get(cb.branch_idx)
                    && let Some(cv) = isl.core_viz.get_mut(cb.viz_idx)
                {
                    cv.push_sample(t, br.h, br.b);
                }
            }
            isl.viz_frames.push(Self::build_island_frame(isl, t, None, None));
        }
        for dom in &mut self.domains {
            let mot_disp = dom.motions.first().map(|m| m.last_disp).unwrap_or(0.0);
            let mot_rot = dom.motions.first().is_some_and(|m| m.rotational);
            match &mut dom.solver {
                DomainSolver::Planar { last_sol, frames, .. } => {
                    frames.push(MagFrame::from_fem2d(
                        t,
                        last_sol,
                        if mot_rot { mot_disp } else { 0.0 },
                        if !mot_rot { mot_disp } else { 0.0 },
                    ));
                }
                DomainSolver::PlanarSliding {
                    last_stator,
                    last_rotor,
                    stator_frames,
                    rotor_frames,
                    shift,
                    sliding_motion_idx,
                    ..
                } => {
                    let s_rot = dom.motions.get(*sliding_motion_idx).is_some_and(|m| m.rotational);
                    stator_frames.push(MagFrame::from_fem2d(t, last_stator, 0.0, 0.0));
                    rotor_frames.push(MagFrame::from_fem2d(
                        t,
                        last_rotor,
                        if s_rot { *shift } else { 0.0 },
                        if !s_rot { *shift } else { 0.0 },
                    ));
                }
                DomainSolver::PlanarMultiSliding {
                    last_stator,
                    last_movers,
                    stator_frames,
                    mover_frames,
                    shifts,
                    motion_indices,
                    ..
                } => {
                    stator_frames.push(MagFrame::from_fem2d(t, last_stator, 0.0, 0.0));
                    for (k, ms) in last_movers.iter().enumerate() {
                        let m_rot =
                            motion_indices.get(k).and_then(|&mi| dom.motions.get(mi)).is_some_and(|m| m.rotational);
                        let sh = shifts.get(k).copied().unwrap_or(0.0);
                        mover_frames[k].push(MagFrame::from_fem2d(
                            t,
                            ms,
                            if m_rot { sh } else { 0.0 },
                            if !m_rot { sh } else { 0.0 },
                        ));
                    }
                }
                DomainSolver::Axi { last_sol, frames, .. } => {
                    frames.push(MagFrame::from_axi(t, last_sol));
                }
                DomainSolver::Scalar3D { last_sol, frames, .. } => {
                    frames.push(Self::build_scalar3d_frame(t, last_sol));
                }
                DomainSolver::Edge3D { last_b, last_h, last_je, last_loss, frames, .. } => {
                    frames.push(Self::build_edge3d_frame(t, last_b, last_h, last_je, last_loss));
                }
            }
        }
    }

    /// Builds a 0D reluctance visualization frame from `isl.last_sol` (or AC phasor `ac` when given).
    pub(super) fn build_island_frame(
        isl: &Island0D,
        t: f64,
        freq: Option<f64>,
        ac: Option<&crate::mag::reluctance::ReluctanceAcSolution>,
    ) -> ReluctanceFrameViz {
        let sol = &isl.last_sol;
        let mut meta: Vec<(usize, &str, &str)> = Vec::new();
        for m in &isl.mmfs {
            meta.push((m.branch_idx, m.comp_name.as_str(), "mag_mmf"));
        }
        for c in &isl.cores {
            meta.push((c.branch_idx, c.comp_name.as_str(), "mag_core"));
        }
        for p in &isl.pms {
            meta.push((p.branch_idx, p.comp_name.as_str(), "mag_pm"));
        }
        for g in &isl.gaps {
            meta.push((g.branch_idx, g.comp_name.as_str(), "mag_reluctance"));
        }
        for pr in &isl.probes {
            meta.push((pr.branch_idx, pr.comp_name.as_str(), "mag_flux_probe"));
        }
        meta.sort_by_key(|x| x.0);

        let mut branches = Vec::with_capacity(meta.len());
        let mut peak_b = 0.0f64;
        let mut min_margin = 100.0f64;
        let mut demag = false;
        for (bi, comp, kind) in meta {
            let dc = sol.branches.get(bi);
            let (mut flux_wb, mut flux_im_wb, mut b_t, h_am, force_n, energy_j, margin, is_demag) = match dc {
                Some(r) => (r.flux, 0.0, r.b, r.h, r.force, r.energy, r.demag_margin_pct, r.demagnetized),
                None => (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 100.0, false),
            };
            if let Some(ac_sol) = ac
                && let Some(&phi) = ac_sol.branch_flux.get(bi)
            {
                flux_wb = phi.re;
                flux_im_wb = phi.im;
                let area = match isl.net.branches.get(bi) {
                    Some(MagBranch::Core(c)) => c.effective_area(),
                    Some(MagBranch::Pm(p)) => p.area,
                    Some(MagBranch::Reluctance(r)) => r.area,
                    _ => 0.0,
                };
                if area > 1e-18 {
                    b_t = phi.norm() / area;
                }
            }
            peak_b = peak_b.max(b_t.abs());
            if is_demag {
                demag = true;
            }
            if kind == "mag_pm" {
                min_margin = min_margin.min(margin);
            }
            branches.push(ReluctanceBranchViz {
                comp: comp.to_string(),
                kind: kind.to_string(),
                flux_wb,
                flux_im_wb,
                b_t,
                h_am,
                force_n,
                energy_j,
                demag_margin_pct: margin,
                demagnetized: is_demag,
            });
        }
        ReluctanceFrameViz {
            t,
            freq,
            stored_energy_j: sol.total_energy,
            core_loss_w: ac.map(|a| a.total_core_loss).unwrap_or(sol.total_core_loss),
            copper_loss_w: sol.total_copper_loss,
            peak_b_t: peak_b,
            min_demag_margin_pct: min_margin,
            demagnetized: demag,
            branches,
        }
    }

    pub(super) fn build_viz(&self, include_frames: bool) -> (Option<MagViz>, Option<Mag3dViz>) {
        let mut mv = MagViz { layout: self.layout.clone(), ..Default::default() };
        let mut mv3 = Mag3dViz::default();

        for isl in &self.islands {
            for c in &isl.core_viz {
                if include_frames {
                    if !c.history.is_empty() {
                        mv.cores.push(c.clone());
                    }
                } else {
                    mv.cores.push(CoreBhViz { comp: c.comp.clone(), curve: c.curve.clone(), history: Vec::new() });
                }
            }
            if include_frames {
                if !isl.viz_frames.is_empty() {
                    mv.islands.push(MagIslandViz { name: isl.name.clone(), frames: isl.viz_frames.clone() });
                }
            } else {
                mv.islands.push(MagIslandViz { name: isl.name.clone(), frames: Vec::new() });
            }
        }
        for dom in &self.domains {
            let probes_2d: Vec<MagProbeViz> = dom
                .probes
                .iter()
                .map(|p| MagProbeViz { name: p.comp_name.clone(), pos: [p.pos[0], p.pos[1]] })
                .collect();
            let (dom_axis, dom_origin, dom_motion_axis) = if let Some(m) = dom.motions.first() {
                let ax = if m.rotational { m.axis } else { [0.0, 0.0, 1.0] };
                let m_ax = if m.rotational { [0.0; 3] } else { m.axis };
                (ax, m.origin, m_ax)
            } else {
                ([0.0, 0.0, 1.0], [0.0; 3], [0.0; 3])
            };
            match &dom.solver {
                DomainSolver::Planar { model, frames, .. } => {
                    let mut dv = MagDomainViz::from_fem2d(
                        &dom.comp_name,
                        model,
                        dom.region_names.clone(),
                        dom.region_kinds.clone(),
                        probes_2d,
                    );
                    dv.axis = dom_axis;
                    dv.origin = dom_origin;
                    dv.motion_axis = dom_motion_axis;
                    if include_frames {
                        dv.frames = frames.clone();
                    }
                    mv.domains.push(dv);
                }
                DomainSolver::PlanarSliding {
                    model,
                    stator_frames,
                    rotor_frames,
                    stator_region_names,
                    stator_region_kinds,
                    rotor_region_names,
                    rotor_region_kinds,
                    ..
                } => {
                    let mut ds = MagDomainViz::from_fem2d(
                        format!("{} (stator)", dom.comp_name),
                        &model.stator,
                        stator_region_names.clone(),
                        stator_region_kinds.clone(),
                        probes_2d.clone(),
                    );
                    ds.axis = dom_axis;
                    ds.origin = dom_origin;
                    ds.motion_axis = dom_motion_axis;
                    if include_frames {
                        ds.frames = stator_frames.clone();
                    }
                    mv.domains.push(ds);
                    let mut dr = MagDomainViz::from_fem2d(
                        format!("{} (rotor)", dom.comp_name),
                        &model.rotor,
                        rotor_region_names.clone(),
                        rotor_region_kinds.clone(),
                        probes_2d,
                    );
                    dr.axis = dom_axis;
                    dr.origin = dom_origin;
                    dr.motion_axis = dom_motion_axis;
                    if include_frames {
                        dr.frames = rotor_frames.clone();
                    }
                    mv.domains.push(dr);
                }
                DomainSolver::PlanarMultiSliding {
                    model,
                    stator_frames,
                    mover_frames,
                    region_names,
                    region_kinds,
                    motion_indices,
                    ..
                } => {
                    let mut ds = MagDomainViz::from_fem2d(
                        format!("{} (stator)", dom.comp_name),
                        &model.stator,
                        region_names.clone(),
                        region_kinds.clone(),
                        probes_2d.clone(),
                    );
                    ds.axis = dom_axis;
                    ds.origin = dom_origin;
                    ds.motion_axis = dom_motion_axis;
                    if include_frames {
                        ds.frames = stator_frames.clone();
                    }
                    mv.domains.push(ds);
                    for (k, mv_mod) in model.movers.iter().enumerate() {
                        let (m_axis, m_origin, m_motion_axis) = motion_indices
                            .get(k)
                            .and_then(|&mi| dom.motions.get(mi))
                            .map(|m| {
                                let ax = if m.rotational { m.axis } else { [0.0, 0.0, 1.0] };
                                let max = if m.rotational { [0.0; 3] } else { m.axis };
                                (ax, m.origin, max)
                            })
                            .unwrap_or((dom_axis, dom_origin, dom_motion_axis));
                        let mut dr = MagDomainViz::from_fem2d(
                            format!("{} (mover {})", dom.comp_name, k + 1),
                            mv_mod,
                            region_names.clone(),
                            region_kinds.clone(),
                            probes_2d.clone(),
                        );
                        dr.axis = m_axis;
                        dr.origin = m_origin;
                        dr.motion_axis = m_motion_axis;
                        if include_frames {
                            dr.frames = mover_frames[k].clone();
                        }
                        mv.domains.push(dr);
                    }
                }
                DomainSolver::Axi { model, frames, .. } => {
                    let mut dv = MagDomainViz::from_axi(
                        &dom.comp_name,
                        model,
                        dom.region_names.clone(),
                        dom.region_kinds.clone(),
                        probes_2d,
                    );
                    dv.axis = dom_axis;
                    dv.origin = dom_origin;
                    dv.motion_axis = dom_motion_axis;
                    if include_frames {
                        dv.frames = frames.clone();
                    }
                    mv.domains.push(dv);
                }
                DomainSolver::Scalar3D { mesh, frames, .. } | DomainSolver::Edge3D { mesh, frames, .. } => {
                    let verts: Vec<[f32; 3]> =
                        mesh.nodes.iter().map(|p| [p[0] as f32, p[1] as f32, p[2] as f32]).collect();
                    let tets: Vec<[u32; 4]> = mesh.elems.iter().map(|e| [e[0], e[1], e[2], e[3]]).collect();
                    let elem_region: Vec<u32> = (0..mesh.elems.len()).map(|ei| mesh.elem_region_of(ei)).collect();
                    let probes_3d: Vec<MagProbe3dViz> =
                        dom.probes.iter().map(|p| MagProbe3dViz { name: p.comp_name.clone(), pos: p.pos }).collect();
                    let coils_3d: Vec<MagCoil3dViz> = dom
                        .windings
                        .iter()
                        .filter(|w| w.coil_shape != "Region / Mesh" && !w.coil_shape.is_empty() && w.radius > 1e-9)
                        .map(|w| MagCoil3dViz {
                            name: w.comp_name.clone(),
                            shape: w.coil_shape.clone(),
                            center: w.center,
                            axis: unit3(w.axis),
                            radius: w.radius,
                            r_outer: w.r_outer,
                            length: w.coil_len,
                            turns: w.turns,
                        })
                        .collect();
                    mv3.domains.push(Mag3dDomainViz {
                        comp: dom.comp_name.clone(),
                        verts,
                        surf_tris: mesh.tris.clone(),
                        tets,
                        elem_region,
                        region_names: dom.region_names.clone(),
                        probes: probes_3d,
                        coils: coils_3d,
                        frames: if include_frames { frames.clone() } else { Vec::new() },
                    });
                }
            }
        }
        ((!mv.is_empty()).then_some(mv), (!mv3.domains.is_empty()).then_some(mv3))
    }

    /// Exports 0D/2D (`MagViz`) and 3D (`Mag3dViz`) visualization payloads at the end of a run.
    pub fn finish_viz(&self) -> (Option<MagViz>, Option<Mag3dViz>) {
        self.build_viz(true)
    }

    /// Incrementally exports only newly added 0D/2D/3D magnetics visualization frames since the
    /// previous live emission, avoiding O(N²) full-history cloning across transient live updates.
    ///
    /// * On the first call (`!*initialized`), returns the full initial static meshes/metadata and
    ///   frames collected so far with `is_delta = false`, and records per-series frame cursors in
    ///   `cursors = [cores, islands, domains_2d, domains_3d]`.
    /// * On subsequent calls (`*initialized == true`), returns lightweight delta payloads carrying
    ///   only component/domain names and newly appended frames since `cursors` with `is_delta = true`
    ///   (skipping all static mesh cloning and previously emitted frames).
    pub fn live_viz_delta(
        &self,
        initialized: &mut bool,
        cursors: &mut [Vec<usize>; 4],
    ) -> (Option<MagViz>, Option<Mag3dViz>, bool) {
        if !*initialized {
            let (mv, mv3) = self.build_viz(true);
            cursors[0].clear();
            cursors[1].clear();
            cursors[2].clear();
            cursors[3].clear();
            for isl in &self.islands {
                for c in &isl.core_viz {
                    cursors[0].push(c.history.len());
                }
                cursors[1].push(isl.viz_frames.len());
            }
            for dom in &self.domains {
                match &dom.solver {
                    DomainSolver::Planar { frames, .. } | DomainSolver::Axi { frames, .. } => {
                        cursors[2].push(frames.len());
                    }
                    DomainSolver::PlanarSliding { stator_frames, rotor_frames, .. } => {
                        cursors[2].push(stator_frames.len());
                        cursors[2].push(rotor_frames.len());
                    }
                    DomainSolver::PlanarMultiSliding { stator_frames, mover_frames, .. } => {
                        cursors[2].push(stator_frames.len());
                        for mf in mover_frames {
                            cursors[2].push(mf.len());
                        }
                    }
                    DomainSolver::Scalar3D { frames, .. } | DomainSolver::Edge3D { frames, .. } => {
                        cursors[3].push(frames.len());
                    }
                }
            }
            *initialized = true;
            return (mv, mv3, false);
        }

        let mut mv = MagViz::default();
        let mut mv3 = Mag3dViz::default();
        let mut core_i = 0usize;
        let mut isl_i = 0usize;
        for isl in &self.islands {
            for c in &isl.core_viz {
                let prev = cursors[0].get(core_i).copied().unwrap_or(0).min(c.history.len());
                if c.history.len() > prev {
                    mv.cores.push(CoreBhViz {
                        comp: c.comp.clone(),
                        curve: Vec::new(),
                        history: c.history[prev..].to_vec(),
                    });
                }
                if let Some(slot) = cursors[0].get_mut(core_i) {
                    *slot = c.history.len();
                } else {
                    cursors[0].push(c.history.len());
                }
                core_i += 1;
            }
            let prev = cursors[1].get(isl_i).copied().unwrap_or(0).min(isl.viz_frames.len());
            if isl.viz_frames.len() > prev {
                mv.islands.push(MagIslandViz { name: isl.name.clone(), frames: isl.viz_frames[prev..].to_vec() });
            }
            if let Some(slot) = cursors[1].get_mut(isl_i) {
                *slot = isl.viz_frames.len();
            } else {
                cursors[1].push(isl.viz_frames.len());
            }
            isl_i += 1;
        }

        let mut d2_i = 0usize;
        let mut d3_i = 0usize;
        let mut push_2d = |comp: String, frames: &[MagFrame], cursors_2d: &mut Vec<usize>, out: &mut MagViz| {
            let prev = cursors_2d.get(d2_i).copied().unwrap_or(0).min(frames.len());
            if frames.len() > prev {
                out.domains.push(MagDomainViz { comp, frames: frames[prev..].to_vec(), ..Default::default() });
            }
            if let Some(slot) = cursors_2d.get_mut(d2_i) {
                *slot = frames.len();
            } else {
                cursors_2d.push(frames.len());
            }
            d2_i += 1;
        };

        for dom in &self.domains {
            match &dom.solver {
                DomainSolver::Planar { frames, .. } | DomainSolver::Axi { frames, .. } => {
                    push_2d(dom.comp_name.clone(), frames, &mut cursors[2], &mut mv);
                }
                DomainSolver::PlanarSliding { stator_frames, rotor_frames, .. } => {
                    push_2d(format!("{} (stator)", dom.comp_name), stator_frames, &mut cursors[2], &mut mv);
                    push_2d(format!("{} (rotor)", dom.comp_name), rotor_frames, &mut cursors[2], &mut mv);
                }
                DomainSolver::PlanarMultiSliding { stator_frames, mover_frames, .. } => {
                    push_2d(format!("{} (stator)", dom.comp_name), stator_frames, &mut cursors[2], &mut mv);
                    for (k, mf) in mover_frames.iter().enumerate() {
                        push_2d(format!("{} (mover {})", dom.comp_name, k + 1), mf, &mut cursors[2], &mut mv);
                    }
                }
                DomainSolver::Scalar3D { frames, .. } | DomainSolver::Edge3D { frames, .. } => {
                    let prev = cursors[3].get(d3_i).copied().unwrap_or(0).min(frames.len());
                    if frames.len() > prev {
                        mv3.domains.push(Mag3dDomainViz {
                            comp: dom.comp_name.clone(),
                            frames: frames[prev..].to_vec(),
                            ..Default::default()
                        });
                    }
                    if let Some(slot) = cursors[3].get_mut(d3_i) {
                        *slot = frames.len();
                    } else {
                        cursors[3].push(frames.len());
                    }
                    d3_i += 1;
                }
            }
        }
        ((!mv.is_empty()).then_some(mv), (!mv3.domains.is_empty()).then_some(mv3), true)
    }

    /// Returns true if the runtime contains at least one 2D planar, sliding-band, or axisymmetric FE domain.
    pub fn has_2d_or_axi_domains(&self) -> bool {
        self.domains.iter().any(|d| {
            matches!(
                d.solver,
                DomainSolver::Planar { .. }
                    | DomainSolver::PlanarSliding { .. }
                    | DomainSolver::PlanarMultiSliding { .. }
                    | DomainSolver::Axi { .. }
            )
        })
    }

    /// Returns true if the runtime contains at least one 3D scalar or edge-element FE domain.
    pub fn has_3d_domains(&self) -> bool {
        self.domains.iter().any(|d| matches!(d.solver, DomainSolver::Scalar3D { .. } | DomainSolver::Edge3D { .. }))
    }

    /// Returns true if the runtime contains at least one 0D magnetic reluctance island.
    pub fn has_islands(&self) -> bool {
        !self.islands.is_empty()
    }

    /// Builds static visualization geometry/metadata templates with empty `frames` / `history`
    /// (preserving meshes, regions, probes, coils, 0D layout, and core reference B-H curves)
    /// for one-time `RtInit` transmission to `RealtimeView`.
    pub fn viz_static_templates(&self) -> (Option<MagViz>, Option<Mag3dViz>) {
        self.build_viz(false)
    }

    /// Captures one live frame per 2D/axi/sliding domain member (matching the exact order of
    /// [`Self::viz_static_templates`]) and per 3D domain without mutating `self`, together with
    /// summary telemetry `[peak_b_t, stored_energy_j, core_loss_w, eddy_loss_w, copper_loss_w, max_em_force_or_torque]`.
    pub fn capture_live_frames(&self, t: f64) -> (Vec<MagFrame>, Vec<Mag3dFrame>, [f64; 6]) {
        let mut frames_2d = Vec::new();
        let mut frames_3d = Vec::new();
        for dom in &self.domains {
            let mot_disp = dom.motions.first().map(|m| m.last_disp).unwrap_or(0.0);
            let mot_rot = dom.motions.first().is_some_and(|m| m.rotational);
            match &dom.solver {
                DomainSolver::Planar { last_sol, .. } => {
                    frames_2d.push(MagFrame::from_fem2d(
                        t,
                        last_sol,
                        if mot_rot { mot_disp } else { 0.0 },
                        if !mot_rot { mot_disp } else { 0.0 },
                    ));
                }
                DomainSolver::PlanarSliding { last_stator, last_rotor, shift, sliding_motion_idx, .. } => {
                    let s_rot = dom.motions.get(*sliding_motion_idx).is_some_and(|m| m.rotational);
                    frames_2d.push(MagFrame::from_fem2d(t, last_stator, 0.0, 0.0));
                    frames_2d.push(MagFrame::from_fem2d(
                        t,
                        last_rotor,
                        if s_rot { *shift } else { 0.0 },
                        if !s_rot { *shift } else { 0.0 },
                    ));
                }
                DomainSolver::PlanarMultiSliding { last_stator, last_movers, shifts, motion_indices, .. } => {
                    frames_2d.push(MagFrame::from_fem2d(t, last_stator, 0.0, 0.0));
                    for (k, ms) in last_movers.iter().enumerate() {
                        let m_rot =
                            motion_indices.get(k).and_then(|&mi| dom.motions.get(mi)).is_some_and(|m| m.rotational);
                        let sh = shifts.get(k).copied().unwrap_or(0.0);
                        frames_2d.push(MagFrame::from_fem2d(
                            t,
                            ms,
                            if m_rot { sh } else { 0.0 },
                            if !m_rot { sh } else { 0.0 },
                        ));
                    }
                }
                DomainSolver::Axi { last_sol, .. } => {
                    frames_2d.push(MagFrame::from_axi(t, last_sol));
                }
                DomainSolver::Scalar3D { last_sol, .. } => {
                    frames_3d.push(Self::build_scalar3d_frame(t, last_sol));
                }
                DomainSolver::Edge3D { last_b, last_h, last_je, last_loss, .. } => {
                    frames_3d.push(Self::build_edge3d_frame(t, last_b, last_h, last_je, last_loss));
                }
            }
        }
        let s = self.summary();
        let mut max_em = 0.0f64;
        for isl in &self.islands {
            for g in &isl.gaps {
                max_em = max_em.max(g.last_force.abs());
            }
        }
        for dom in &self.domains {
            for m in &dom.motions {
                max_em = max_em.max(norm3(m.last_load.force)).max(norm3(m.last_load.torque));
            }
        }
        (
            frames_2d,
            frames_3d,
            [
                s.peak_b_t,
                s.total_stored_energy_j,
                s.total_core_loss_w,
                s.total_eddy_loss_w,
                s.total_copper_loss_w,
                max_em,
            ],
        )
    }

    /// Halves any stored domain/island/core visualization history exceeding `max_frames` by keeping
    /// even indices plus the final frame so realtime memory stays bounded.
    pub fn downsample_viz_frames(&mut self, max_frames: usize) {
        for isl in &mut self.islands {
            Self::downsample_vec(&mut isl.viz_frames, max_frames);
            for c in &mut isl.core_viz {
                Self::downsample_vec(&mut c.history, max_frames);
            }
        }
        for dom in &mut self.domains {
            match &mut dom.solver {
                DomainSolver::Planar { frames, .. } | DomainSolver::Axi { frames, .. } => {
                    Self::downsample_vec(frames, max_frames);
                }
                DomainSolver::PlanarSliding { stator_frames, rotor_frames, .. } => {
                    Self::downsample_vec(stator_frames, max_frames);
                    Self::downsample_vec(rotor_frames, max_frames);
                }
                DomainSolver::PlanarMultiSliding { stator_frames, mover_frames, .. } => {
                    Self::downsample_vec(stator_frames, max_frames);
                    for mf in mover_frames {
                        Self::downsample_vec(mf, max_frames);
                    }
                }
                DomainSolver::Scalar3D { frames, .. } | DomainSolver::Edge3D { frames, .. } => {
                    Self::downsample_vec(frames, max_frames);
                }
            }
        }
    }

    /// Clears all stored 0D/2D/3D visualization frames and core B-H operating-point histories.
    pub fn clear_viz_frames(&mut self) {
        for isl in &mut self.islands {
            isl.viz_frames.clear();
            for c in &mut isl.core_viz {
                c.history.clear();
            }
        }
        for dom in &mut self.domains {
            match &mut dom.solver {
                DomainSolver::Planar { frames, .. } | DomainSolver::Axi { frames, .. } => frames.clear(),
                DomainSolver::PlanarSliding { stator_frames, rotor_frames, .. } => {
                    stator_frames.clear();
                    rotor_frames.clear();
                }
                DomainSolver::PlanarMultiSliding { stator_frames, mover_frames, .. } => {
                    stator_frames.clear();
                    for mf in mover_frames {
                        mf.clear();
                    }
                }
                DomainSolver::Scalar3D { frames, .. } | DomainSolver::Edge3D { frames, .. } => frames.clear(),
            }
        }
    }

    /// Frequency-domain MQS & 0D AC small-signal sweep over `freqs` [Hz].
    ///
    /// Returns `(fields_for_3d_viewer, spectra)` for `CaseResult::fields` and `CaseResult::spectra`.
    pub fn solve_frequency(&mut self, freqs: &[f64]) -> Result<(Vec<FieldResult>, Vec<Spectrum>), String> {
        let mut fields = Vec::new();
        let mut spectra = Vec::new();
        if freqs.is_empty() {
            return Ok((fields, spectra));
        }

        // Ensure DC operating point exists for 0D reluctance small-signal linearization
        self.solve_static(0.0)?;

        for isl in &mut self.islands {
            isl.viz_frames.clear();
            for c in &mut isl.core_viz {
                c.history.clear();
            }
            let disps = Self::branch_disps_for(isl);
            let mut flux_amps: Vec<Vec<f64>> = vec![Vec::with_capacity(freqs.len()); isl.mmfs.len()];
            let mut z_mags: Vec<Vec<f64>> = vec![Vec::with_capacity(freqs.len()); isl.mmfs.len()];
            let mut closs: Vec<f64> = Vec::with_capacity(freqs.len());

            for &f in freqs {
                let omega = 2.0 * PI * f;
                let mut ac_exc = Vec::with_capacity(isl.mmfs.len());
                for m in &isl.mmfs {
                    let ph = C64::from_polar(m.ac_mag, m.ac_phase_deg.to_radians());
                    if m.imposed {
                        ac_exc.push(AcMmfExcitation::ImposedMmf(ph));
                    } else {
                        ac_exc.push(AcMmfExcitation::Current(ph));
                    }
                }
                let ac = isl.net.solve_ac(omega, &isl.last_sol, &disps, &ac_exc)?;
                closs.push(ac.total_core_loss);
                for (wi, m) in isl.mmfs.iter().enumerate() {
                    flux_amps[wi].push(ac.branch_flux[m.branch_idx].norm());
                    let i_c = ac.winding_currents[wi];
                    let v_c = ac.winding_voltages[wi];
                    z_mags[wi].push(if i_c.norm() > 1e-18 { (v_c / i_c).norm() } else { 0.0 });
                }
                for cb in &isl.cores {
                    if let Some(dc) = isl.last_sol.branches.get(cb.branch_idx)
                        && let Some(cv) = isl.core_viz.get_mut(cb.viz_idx)
                    {
                        cv.push_sample(0.0, dc.h, dc.b);
                    }
                }
                isl.viz_frames.push(Self::build_island_frame(isl, 0.0, Some(f), Some(&ac)));
            }
            for (wi, m) in isl.mmfs.iter().enumerate() {
                spectra.push(Spectrum {
                    comp: m.comp_name.clone(),
                    name: "flux amplitude".into(),
                    unit: "Wb".into(),
                    freq: freqs.to_vec(),
                    data: flux_amps[wi].clone(),
                });
                if !m.imposed {
                    spectra.push(Spectrum {
                        comp: m.comp_name.clone(),
                        name: "|Z|".into(),
                        unit: "Ω".into(),
                        freq: freqs.to_vec(),
                        data: z_mags[wi].clone(),
                    });
                }
            }
            for c in &isl.cores {
                spectra.push(Spectrum {
                    comp: c.comp_name.clone(),
                    name: "core loss".into(),
                    unit: "W".into(),
                    freq: freqs.to_vec(),
                    data: closs.clone(),
                });
            }
        }

        for dom in &mut self.domains {
            let probes_2d: Vec<[f64; 2]> = dom.probes.iter().map(|p| [p.pos[0], p.pos[1]]).collect();
            let exc: Vec<HarmonicExcitation> = dom
                .windings
                .iter()
                .map(|w| HarmonicExcitation::Current(C64::from_polar(w.ac_mag, w.ac_phase_deg.to_radians())))
                .collect();

            let omegas: Vec<f64> = freqs.iter().map(|&f| 2.0 * PI * f).collect();
            match &mut dom.solver {
                DomainSolver::Planar { model, frames, .. } => {
                    let mut m_exc = vec![HarmonicExcitation::Current(C64::new(0.0, 0.0)); model.windings.len()];
                    for (wi, w) in dom.windings.iter().enumerate() {
                        m_exc[w.winding_idx] = exc[wi];
                    }
                    let excs = vec![m_exc; freqs.len()];
                    let sols = model.solve_harmonic_sweep(&omegas, &excs, 6)?;
                    let mut eddy_loss = Vec::with_capacity(freqs.len());
                    let mut max_b = Vec::with_capacity(freqs.len());
                    for (&f, s) in freqs.iter().zip(&sols) {
                        eddy_loss.push(s.total_eddy_loss);
                        max_b.push(s.max_b);
                        frames.push(MagFrame::from_fem2d_harmonic(f, s));
                    }
                    fields.push(build_harmonic_field_result_2d(&dom.comp_name, model, freqs, &sols, &probes_2d));
                    spectra.push(Spectrum {
                        comp: dom.comp_name.clone(),
                        name: "eddy loss".into(),
                        unit: "W".into(),
                        freq: freqs.to_vec(),
                        data: eddy_loss,
                    });
                    spectra.push(Spectrum {
                        comp: dom.comp_name.clone(),
                        name: "max |B|".into(),
                        unit: "T".into(),
                        freq: freqs.to_vec(),
                        data: max_b,
                    });
                }
                DomainSolver::PlanarSliding { model, stator_frames, rotor_frames, shift, .. } => {
                    let mut s_exc = vec![HarmonicExcitation::Current(C64::new(0.0, 0.0)); model.stator.windings.len()];
                    let mut r_exc = vec![HarmonicExcitation::Current(C64::new(0.0, 0.0)); model.rotor.windings.len()];
                    for (wi, w) in dom.windings.iter().enumerate() {
                        if w.on_rotor {
                            r_exc[w.winding_idx] = exc[wi];
                        } else {
                            s_exc[w.winding_idx] = exc[wi];
                        }
                    }
                    let shifts = vec![*shift; freqs.len()];
                    let s_excs = vec![s_exc; freqs.len()];
                    let r_excs = vec![r_exc; freqs.len()];
                    let sols = model.solve_harmonic_sweep(&omegas, &shifts, &s_excs, &r_excs)?;
                    let mut eddy_loss = Vec::with_capacity(freqs.len());
                    let mut max_b = Vec::with_capacity(freqs.len());
                    for (&f, s) in freqs.iter().zip(&sols) {
                        eddy_loss.push(s.stator.total_eddy_loss + s.rotor.total_eddy_loss);
                        max_b.push(s.stator.max_b.max(s.rotor.max_b));
                        stator_frames.push(MagFrame::from_fem2d_harmonic(f, &s.stator));
                        rotor_frames.push(MagFrame::from_fem2d_harmonic(f, &s.rotor));
                    }
                    spectra.push(Spectrum {
                        comp: dom.comp_name.clone(),
                        name: "eddy loss".into(),
                        unit: "W".into(),
                        freq: freqs.to_vec(),
                        data: eddy_loss,
                    });
                    spectra.push(Spectrum {
                        comp: dom.comp_name.clone(),
                        name: "max |B|".into(),
                        unit: "T".into(),
                        freq: freqs.to_vec(),
                        data: max_b,
                    });
                }
                DomainSolver::Axi { model, frames, .. } => {
                    let mut m_exc = vec![HarmonicExcitation::Current(C64::new(0.0, 0.0)); model.windings.len()];
                    for (wi, w) in dom.windings.iter().enumerate() {
                        m_exc[w.winding_idx] = exc[wi];
                    }
                    let excs = vec![m_exc; freqs.len()];
                    let sols = model.solve_harmonic_sweep(&omegas, &excs, 6)?;
                    let mut eddy_loss = Vec::with_capacity(freqs.len());
                    let mut max_b = Vec::with_capacity(freqs.len());
                    let mut values = Vec::with_capacity(freqs.len());
                    for (&f, s) in freqs.iter().zip(&sols) {
                        eddy_loss.push(s.total_eddy_loss);
                        max_b.push(s.max_b);
                        values.push(s.u.iter().map(|v| [v.re as f32, v.im as f32]).collect());
                        frames.push(MagFrame::from_axi_harmonic(f, s));
                    }
                    let verts: Vec<[f32; 3]> = model.nodes.iter().map(|p| [p[0] as f32, p[1] as f32, 0.0]).collect();
                    let tris: Vec<[u32; 3]> =
                        model.elems.iter().map(|e| [e[0] as u32, e[1] as u32, e[2] as u32]).collect();
                    let kinds = vec![0u8; tris.len()];
                    fields.push(build_harmonic_field_result(
                        &dom.comp_name,
                        "Modified flux r*A_phi",
                        "Wb",
                        freqs.to_vec(),
                        verts,
                        tris,
                        kinds,
                        vec![],
                        probes_2d.iter().map(|p| [p[0] as f32, p[1] as f32, 0.0]).collect(),
                        values,
                    ));
                    spectra.push(Spectrum {
                        comp: dom.comp_name.clone(),
                        name: "eddy loss".into(),
                        unit: "W".into(),
                        freq: freqs.to_vec(),
                        data: eddy_loss,
                    });
                    spectra.push(Spectrum {
                        comp: dom.comp_name.clone(),
                        name: "max |B|".into(),
                        unit: "T".into(),
                        freq: freqs.to_vec(),
                        data: max_b,
                    });
                }
                DomainSolver::Edge3D { mesh, edge_mesh, materials, region_specs, gauge, frames, .. } => {
                    let mut eddy_loss = Vec::with_capacity(freqs.len());
                    let mut max_b = Vec::with_capacity(freqs.len());
                    let mut values = Vec::with_capacity(freqs.len());
                    let dirichlet_a: Vec<EdgeDirichletComplexBc> = edge_mesh
                        .boundary_edges
                        .iter()
                        .enumerate()
                        .filter_map(|(ei, &b)| {
                            b.then_some(EdgeDirichletComplexBc { edge: ei, value: C64::new(0.0, 0.0) })
                        })
                        .collect();
                    let mut elem_js = vec![[C64::new(0.0, 0.0); 3]; mesh.elems.len()];
                    for w in &dom.windings {
                        let i_ac = C64::from_polar(w.ac_mag, w.ac_phase_deg.to_radians());
                        if let Some(unit_js) = &w.edge_js_unit {
                            for (ei, j) in unit_js.iter().enumerate() {
                                elem_js[ei][0] += i_ac * j[0];
                                elem_js[ei][1] += i_ac * j[1];
                                elem_js[ei][2] += i_ac * j[2];
                            }
                        }
                    }
                    let mut base_cfg = EdgeHarmonicConfig::new(freqs.first().copied().unwrap_or(50.0), region_specs);
                    base_cfg.gauge = *gauge;
                    base_cfg.dirichlet_a = &dirichlet_a;
                    base_cfg.elem_js = Some(&elem_js);
                    let results = solve_edge_harmonic_sweep(mesh, edge_mesh, materials, &base_cfg, freqs)?;
                    for (&f, res) in freqs.iter().zip(&results) {
                        eddy_loss.push(res.total_eddy_loss);
                        max_b.push(res.max_b);
                        let b_re: Vec<[f64; 3]> = res.elem_b.iter().map(|b| [b[0].re, b[1].re, b[2].re]).collect();
                        let b_im: Vec<[f64; 3]> = res.elem_b.iter().map(|b| [b[0].im, b[1].im, b[2].im]).collect();
                        let nb_re = recover_node_b_tet4(mesh, &b_re);
                        let nb_im = recover_node_b_tet4(mesh, &b_im);
                        values.push(
                            nb_re.iter().zip(&nb_im).map(|(r, i)| [(norm3(*r)) as f32, (norm3(*i)) as f32]).collect(),
                        );
                        let bx_re: Vec<f32> = res.elem_b.iter().map(|b| b[0].re as f32).collect();
                        let by_re: Vec<f32> = res.elem_b.iter().map(|b| b[1].re as f32).collect();
                        let bz_re: Vec<f32> = res.elem_b.iter().map(|b| b[2].re as f32).collect();
                        let bx_im: Vec<f32> = res.elem_b.iter().map(|b| b[0].im as f32).collect();
                        let by_im: Vec<f32> = res.elem_b.iter().map(|b| b[1].im as f32).collect();
                        let bz_im: Vec<f32> = res.elem_b.iter().map(|b| b[2].im as f32).collect();
                        let hx_re: Vec<f32> = res.elem_h.iter().map(|h| h[0].re as f32).collect();
                        let hy_re: Vec<f32> = res.elem_h.iter().map(|h| h[1].re as f32).collect();
                        let hz_re: Vec<f32> = res.elem_h.iter().map(|h| h[2].re as f32).collect();
                        let h_mag: Vec<f32> = res
                            .elem_h
                            .iter()
                            .map(|h| (h[0].norm_sqr() + h[1].norm_sqr() + h[2].norm_sqr()).sqrt() as f32)
                            .collect();
                        // Time-averaged magnetic energy density for peak phasors: w_m = 0.25 * Re(B · H*) [J/m³].
                        let wm: Vec<f32> = res
                            .elem_b
                            .iter()
                            .zip(&res.elem_h)
                            .map(|(b, h)| {
                                let bh = (b[0] * h[0].conj() + b[1] * h[1].conj() + b[2] * h[2].conj()).re;
                                (0.25 * bh).max(0.0) as f32
                            })
                            .collect();
                        let jm: Vec<f32> = res
                            .elem_je
                            .iter()
                            .map(|j| (j[0].norm_sqr() + j[1].norm_sqr() + j[2].norm_sqr()).sqrt() as f32)
                            .collect();
                        let ld: Vec<f32> = res.elem_loss_density.iter().map(|&p| p as f32).collect();
                        let mut frame = Mag3dFrame::from_harmonic_slices(
                            0.0,
                            Some(f),
                            &[],
                            &bx_re,
                            &by_re,
                            &bz_re,
                            &bx_im,
                            &by_im,
                            &bz_im,
                            &jm,
                            &ld,
                        )
                        .with_h_and_energy(&hx_re, &hy_re, &hz_re, &wm);
                        if !h_mag.is_empty() {
                            frame.h_mag = crate::cfd::viz::QField::new(&h_mag);
                        }
                        frames.push(frame);
                    }
                    let verts: Vec<[f32; 3]> =
                        mesh.nodes.iter().map(|p| [p[0] as f32, p[1] as f32, p[2] as f32]).collect();
                    let tris = mesh.tris.clone();
                    let kinds = vec![0u8; tris.len()];
                    fields.push(build_harmonic_field_result(
                        &dom.comp_name,
                        "|B| (3D MQS)",
                        "T",
                        freqs.to_vec(),
                        verts,
                        tris,
                        kinds,
                        vec![],
                        dom.probes.iter().map(|p| [p.pos[0] as f32, p.pos[1] as f32, p.pos[2] as f32]).collect(),
                        values,
                    ));
                    spectra.push(Spectrum {
                        comp: dom.comp_name.clone(),
                        name: "eddy loss".into(),
                        unit: "W".into(),
                        freq: freqs.to_vec(),
                        data: eddy_loss,
                    });
                    spectra.push(Spectrum {
                        comp: dom.comp_name.clone(),
                        name: "max |B|".into(),
                        unit: "T".into(),
                        freq: freqs.to_vec(),
                        data: max_b,
                    });
                }
                DomainSolver::Scalar3D { .. } | DomainSolver::PlanarMultiSliding { .. } => {}
            }
        }
        Ok((fields, spectra))
    }

    /// Exports flux-linkage $\Psi_d(i_d, i_q, \theta), \Psi_q(i_d, i_q, \theta)$ and torque $T(i_d, i_q, \theta)$
    /// lookup tables from a 2D planar or sliding-band machine domain (`mag_domain_2d`).
    pub fn extract_machine_lut(
        &mut self,
        domain_name: Option<&str>,
        pole_pairs: i32,
        angles_rad: &[f64],
        id_grid: &[f64],
        iq_grid: &[f64],
    ) -> Result<MachineLut, String> {
        let dom = match domain_name {
            Some(nm) => self.domains.iter_mut().find(|d| d.comp_name == nm),
            None => self.domains.first_mut(),
        }
        .ok_or_else(|| "no matching 2D magnetic domain found for LUT extraction".to_string())?;

        let pp = pole_pairs.max(1) as f64;
        let n_w = dom.windings.len();
        if n_w == 0 {
            return Err(format!("{}: domain has no mag_winding children for LUT extraction", dom.comp_name));
        }

        let mut psi_d = vec![vec![vec![0.0; angles_rad.len()]; iq_grid.len()]; id_grid.len()];
        let mut psi_q = vec![vec![vec![0.0; angles_rad.len()]; iq_grid.len()]; id_grid.len()];
        let mut torque = vec![vec![vec![0.0; angles_rad.len()]; iq_grid.len()]; id_grid.len()];
        let mut stator_core_loss_w = vec![vec![0.0; iq_grid.len()]; id_grid.len()];
        let mut rotor_loss_w = vec![vec![0.0; iq_grid.len()]; id_grid.len()];
        let mut winding_ac_loss_w = vec![vec![0.0; iq_grid.len()]; id_grid.len()];
        let inv_nt = 1.0 / (angles_rad.len().max(1) as f64);

        for (ii, &id) in id_grid.iter().enumerate() {
            for (jj, &iq) in iq_grid.iter().enumerate() {
                let mut core_acc = 0.0;
                let mut rotor_acc = 0.0;
                let mut w_ac_acc = 0.0;
                for (kk, &th_mech) in angles_rad.iter().enumerate() {
                    let th_e = pp * th_mech;
                    let (s, c) = th_e.sin_cos();
                    // Amplitude-invariant Park -> phase currents (1, 2, or 3+ phases)
                    let mut w_cur = vec![0.0; n_w];
                    if n_w == 1 {
                        w_cur[0] = id * c - iq * s;
                    } else if n_w == 2 {
                        w_cur[0] = id * c - iq * s;
                        w_cur[1] = id * s + iq * c;
                    } else {
                        for m in 0..3 {
                            let ang = th_e - (m as f64) * (2.0 * PI / 3.0);
                            w_cur[m] = id * ang.cos() - iq * ang.sin();
                        }
                    }
                    if let DomainSolver::PlanarSliding { shift, .. } = &mut dom.solver {
                        *shift = th_mech;
                    } else if let DomainSolver::PlanarMultiSliding { shifts, .. } = &mut dom.solver
                        && let Some(first_sh) = shifts.first_mut()
                    {
                        *first_sh = th_mech;
                    }
                    Self::solve_domain_static(dom, &w_cur)?;

                    let psi_vec: Vec<f64> = match &dom.solver {
                        DomainSolver::Planar { last_sol, .. } => last_sol.winding_flux_linkage.clone(),
                        DomainSolver::PlanarSliding { last_stator, .. }
                        | DomainSolver::PlanarMultiSliding { last_stator, .. } => {
                            last_stator.winding_flux_linkage.clone()
                        }
                        _ => vec![0.0; n_w],
                    };
                    let (pd, pq) = if n_w >= 3 {
                        let pa = psi_vec.first().copied().unwrap_or(0.0);
                        let pb = psi_vec.get(1).copied().unwrap_or(0.0);
                        let pc = psi_vec.get(2).copied().unwrap_or(0.0);
                        let alpha = (2.0 / 3.0) * (pa - 0.5 * pb - 0.5 * pc);
                        let beta = (2.0 / 3.0) * (0.5 * 3.0f64.sqrt() * (pb - pc));
                        (alpha * c + beta * s, -alpha * s + beta * c)
                    } else if n_w == 2 {
                        let pa = psi_vec[0];
                        let pb = psi_vec[1];
                        (pa * c + pb * s, -pa * s + pb * c)
                    } else {
                        (psi_vec.first().copied().unwrap_or(0.0), 0.0)
                    };
                    psi_d[ii][jj][kk] = pd;
                    psi_q[ii][jj][kk] = pq;
                    torque[ii][jj][kk] = dom.motions.first().map(|m| m.last_load.torque[2]).unwrap_or(0.0);
                    core_acc += dom.last_core_loss_w;
                    match &dom.solver {
                        DomainSolver::PlanarSliding { last_stator, last_rotor, .. } => {
                            rotor_acc += last_rotor.total_eddy_loss;
                            w_ac_acc += last_stator.total_eddy_loss;
                        }
                        DomainSolver::PlanarMultiSliding { last_stator, last_movers, .. } => {
                            rotor_acc += last_movers.iter().map(|m| m.total_eddy_loss).sum::<f64>();
                            w_ac_acc += last_stator.total_eddy_loss;
                        }
                        DomainSolver::Planar { last_sol, .. } => {
                            w_ac_acc += last_sol.total_eddy_loss;
                        }
                        _ => {}
                    }
                }
                stator_core_loss_w[ii][jj] = core_acc * inv_nt;
                rotor_loss_w[ii][jj] = rotor_acc * inv_nt;
                winding_ac_loss_w[ii][jj] = w_ac_acc * inv_nt;
            }
        }

        let has_core = stator_core_loss_w.iter().any(|r| r.iter().any(|&v| v > 0.0));
        let has_rotor = rotor_loss_w.iter().any(|r| r.iter().any(|&v| v > 0.0));
        let has_ac = winding_ac_loss_w.iter().any(|r| r.iter().any(|&v| v > 0.0));

        Ok(MachineLut {
            domain: dom.comp_name.clone(),
            pole_pairs,
            angles_rad: angles_rad.to_vec(),
            id_grid: id_grid.to_vec(),
            iq_grid: iq_grid.to_vec(),
            psi_d,
            psi_q,
            torque,
            stator_core_loss_w: if has_core { stator_core_loss_w } else { Vec::new() },
            rotor_loss_w: if has_rotor { rotor_loss_w } else { Vec::new() },
            winding_ac_loss_w: if has_ac { winding_ac_loss_w } else { Vec::new() },
            loss_ref_speed_rad_s: 0.0,
            core_loss_speed_exp: default_core_loss_speed_exp(),
        })
    }

    /// Structured summary for MCP `get_mag_field_summary`.
    pub fn summary(&self) -> MagFieldSummary {
        let mut out = MagFieldSummary { min_demag_margin_pct: 100.0, ..Default::default() };
        for isl in &self.islands {
            let sol = &isl.last_sol;
            let mut max_b = 0.0f64;
            let mut min_margin = 100.0f64;
            let mut demag = false;
            for r in &sol.branches {
                max_b = max_b.max(r.b.abs());
                if r.demagnetized {
                    demag = true;
                }
                if r.demag_margin_pct != 0.0 {
                    min_margin = min_margin.min(r.demag_margin_pct);
                }
            }
            out.total_stored_energy_j += sol.total_energy;
            out.peak_b_t = out.peak_b_t.max(max_b);
            out.total_core_loss_w += sol.total_core_loss;
            out.total_copper_loss_w += sol.total_copper_loss;
            out.min_demag_margin_pct = out.min_demag_margin_pct.min(min_margin);
            out.demagnetized |= demag;
            out.domains.push(MagDomainSummary {
                comp: isl.name.clone(),
                kind: "0D reluctance network".into(),
                stored_energy_j: sol.total_energy,
                coenergy_j: sol.total_energy,
                peak_b_t: max_b,
                core_loss_w: sol.total_core_loss,
                eddy_loss_w: 0.0,
                copper_loss_w: sol.total_copper_loss,
                forces_n: isl.gaps.iter().map(|g| (g.comp_name.clone(), [g.last_force, 0.0, 0.0])).collect(),
                torques_nm: vec![],
                inductance_h: vec![],
                min_demag_margin_pct: min_margin,
                demagnetized: demag,
            });
        }
        for dom in &self.domains {
            let (w, wp, max_b, eddy, cu, min_m, demag) = match &dom.solver {
                DomainSolver::Planar { last_sol, .. } => (
                    last_sol.total_energy,
                    last_sol.total_coenergy,
                    last_sol.max_b,
                    last_sol.total_eddy_loss,
                    last_sol.winding_copper_loss.iter().sum(),
                    last_sol.pm_min_demag_margin_pct,
                    last_sol.pm_demagnetized,
                ),
                DomainSolver::PlanarSliding { last_stator, last_rotor, .. } => (
                    last_stator.total_energy + last_rotor.total_energy,
                    last_stator.total_coenergy + last_rotor.total_coenergy,
                    last_stator.max_b.max(last_rotor.max_b),
                    last_stator.total_eddy_loss + last_rotor.total_eddy_loss,
                    last_stator.winding_copper_loss.iter().sum::<f64>()
                        + last_rotor.winding_copper_loss.iter().sum::<f64>(),
                    last_stator.pm_min_demag_margin_pct.min(last_rotor.pm_min_demag_margin_pct),
                    last_stator.pm_demagnetized || last_rotor.pm_demagnetized,
                ),
                DomainSolver::PlanarMultiSliding { last_stator, last_movers, .. } => (
                    last_stator.total_energy + last_movers.iter().map(|m| m.total_energy).sum::<f64>(),
                    last_stator.total_coenergy + last_movers.iter().map(|m| m.total_coenergy).sum::<f64>(),
                    last_movers.iter().fold(last_stator.max_b, |a, m| a.max(m.max_b)),
                    last_stator.total_eddy_loss + last_movers.iter().map(|m| m.total_eddy_loss).sum::<f64>(),
                    last_stator.winding_copper_loss.iter().sum::<f64>()
                        + last_movers.iter().flat_map(|m| m.winding_copper_loss.iter()).sum::<f64>(),
                    last_movers
                        .iter()
                        .fold(last_stator.pm_min_demag_margin_pct, |a, m| a.min(m.pm_min_demag_margin_pct)),
                    last_stator.pm_demagnetized || last_movers.iter().any(|m| m.pm_demagnetized),
                ),
                DomainSolver::Axi { last_sol, .. } => (
                    last_sol.total_energy,
                    last_sol.total_coenergy,
                    last_sol.max_b,
                    last_sol.total_eddy_loss,
                    last_sol.winding_copper_loss.iter().sum(),
                    last_sol.pm_min_demag_margin_pct,
                    last_sol.pm_demagnetized,
                ),
                DomainSolver::Scalar3D { last_sol, .. } => {
                    (last_sol.energy, last_sol.coenergy, last_sol.max_b, 0.0, 0.0, 100.0, false)
                }
                DomainSolver::Edge3D { last_energy, last_coenergy, last_max_b, last_eddy_loss, .. } => {
                    (*last_energy, *last_coenergy, *last_max_b, *last_eddy_loss, 0.0, 100.0, false)
                }
            };
            out.total_stored_energy_j += w;
            out.total_coenergy_j += wp;
            out.peak_b_t = out.peak_b_t.max(max_b);
            out.total_core_loss_w += dom.last_core_loss_w;
            out.total_eddy_loss_w += eddy;
            out.total_copper_loss_w += cu;
            out.min_demag_margin_pct = out.min_demag_margin_pct.min(min_m);
            out.demagnetized |= demag;
            out.domains.push(MagDomainSummary {
                comp: dom.comp_name.clone(),
                kind: dom.kind.clone(),
                stored_energy_j: w,
                coenergy_j: wp,
                peak_b_t: max_b,
                core_loss_w: dom.last_core_loss_w,
                eddy_loss_w: eddy,
                copper_loss_w: cu,
                forces_n: dom.motions.iter().map(|m| (m.comp_name.clone(), m.last_load.force)).collect(),
                torques_nm: dom.motions.iter().map(|m| (m.comp_name.clone(), m.last_load.torque)).collect(),
                inductance_h: dom.last_inductance.clone(),
                min_demag_margin_pct: min_m,
                demagnetized: demag,
            });
        }
        out
    }

    pub fn summary_text(&self) -> String {
        let s = self.summary();
        format!(
            "magnetics: {} island(s), {} FE domain(s), peak |B| {:.3} T, stored energy {:.4e} J, core/eddy/copper loss {:.3}/{:.3}/{:.3} W{}",
            self.islands.len(),
            self.domains.len(),
            s.peak_b_t,
            s.total_stored_energy_j,
            s.total_core_loss_w,
            s.total_eddy_loss_w,
            s.total_copper_loss_w,
            if s.demagnetized { " [DEMAGNETIZED]" } else { "" }
        )
    }

    /// Emits scalar metrics into `CaseResult::metrics`.
    pub fn metrics(&self, out: &mut Vec<(String, String, f64, String)>) {
        let s = self.summary();
        let mut has_pm: Vec<bool> = self.islands.iter().map(|isl| !isl.pms.is_empty()).collect();
        has_pm.extend(self.domains.iter().map(|dom| !dom.magnets.is_empty()));
        for (di, d) in s.domains.iter().enumerate() {
            out.push((d.comp.clone(), "peak |B|".into(), d.peak_b_t, "T".into()));
            out.push((d.comp.clone(), "stored energy".into(), d.stored_energy_j, "J".into()));
            if d.eddy_loss_w > 0.0 {
                out.push((d.comp.clone(), "eddy loss".into(), d.eddy_loss_w, "W".into()));
            }
            if d.core_loss_w > 0.0 {
                out.push((d.comp.clone(), "core loss".into(), d.core_loss_w, "W".into()));
            }
            if d.copper_loss_w > 0.0 {
                out.push((d.comp.clone(), "copper loss".into(), d.copper_loss_w, "W".into()));
            }
            for (i, row) in d.inductance_h.iter().enumerate() {
                for (j, &val) in row.iter().enumerate().skip(i) {
                    if !val.is_finite() {
                        continue;
                    }
                    let lbl = if i == j {
                        if i < 9 {
                            format!("inductance L_{}{}", i + 1, i + 1)
                        } else {
                            format!("inductance L_{}_{}", i + 1, i + 1)
                        }
                    } else if i < 9 && j < 9 {
                        format!("mutual inductance M_{}{}", i + 1, j + 1)
                    } else {
                        format!("mutual inductance M_{}_{}", i + 1, j + 1)
                    };
                    out.push((d.comp.clone(), lbl, val, "H".into()));
                }
            }
            if (has_pm.get(di).copied().unwrap_or(false) || d.demagnetized || d.min_demag_margin_pct < 100.0)
                && d.min_demag_margin_pct.is_finite()
            {
                out.push((d.comp.clone(), "min demag margin".into(), d.min_demag_margin_pct, "%".into()));
            }
            for (mn, f) in &d.forces_n {
                let fm = norm3(*f);
                if fm > 0.0 {
                    out.push((mn.clone(), "electromagnetic force |F|".into(), fm, "N".into()));
                }
            }
            for (mn, tr) in &d.torques_nm {
                let tm = norm3(*tr);
                if tm > 0.0 {
                    out.push((mn.clone(), "electromagnetic torque |T|".into(), tm, "N·m".into()));
                }
            }
        }
    }

    /// Drives an external input (`i_src` or `mmf`) from a `ctl_pid` controller.
    pub fn set_input(&mut self, comp: &str, key: &str, val: f64) -> bool {
        if !matches!(key, "i_src" | "mmf") {
            return false;
        }
        let mut hit = false;
        for isl in &mut self.islands {
            for m in &mut isl.mmfs {
                if m.comp_name == comp && !m.elec_wired {
                    if (m.imposed && key == "mmf") || (!m.imposed && key == "i_src") {
                        m.i_src = FnSpec::Const { v: val };
                        hit = true;
                    }
                }
            }
        }
        for dom in &mut self.domains {
            for w in &mut dom.windings {
                if w.comp_name == comp && !w.elec_wired && key == "i_src" {
                    w.i_src = FnSpec::Const { v: val };
                    hit = true;
                }
            }
        }
        hit
    }
}
