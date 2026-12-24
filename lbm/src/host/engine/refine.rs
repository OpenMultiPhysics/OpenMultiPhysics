//! Static refinement levels: boxes of the coarse lattice simulated at half the cell size and half the time step
//! (`LEVEL`), coupled to the coarse lattice by the transfer kernels of [`crate::kernels::refine`].
//!
//! A level is a nested single-domain lattice (an [`LbmEngine`] on the same device) whose outermost layer of cells
//! is the ghost layer filled from the coarse lattice; on an axis that a level spans completely on a periodic coarse
//! lattice, the level is periodic itself and has no ghost layer on that axis. The coarse lattice keeps running
//! under the level; its cells there hold the restricted fine solution after every step, so field output, `BUDGET`
//! and a level switched off at any time continue from a complete coarse state.
//!
//! Supported: isothermal hydrodynamics (BGK or Smagorinsky), the uniform volume force, the startup ramp (its frame
//! acceleration is a uniform force) and the hydrostatic start, single domain, one level per lattice, static objects
//! that lie at least three coarse cells inside the level (simulated on the level), and otherwise no solid, wall,
//! inlet or outlet cell within three coarse cells of the level. Everything else switches the refinement off with one
//! `stderr` line and the run continues on the coarse lattice.

use cubecl::prelude::*;
use cubecl::server::Handle;

use super::{LbmEngine, run_kernel};
use crate::flags::{CELL_FLUID, CELL_MOVING, CELL_SOLID, MASK_BOUNDARY};
use crate::gpu::staging::HostStaging;
use crate::host::objects::{LbmObject, periodic_axis};
use crate::host::probes::{PROBE_STENCIL, finish_probe_gather, probe_gather_len};
use crate::host::startup::StartupState;
use crate::kernels::core::{
    CoreLaunchCfg, InteriorBox, launch_collide_and_stream_mhd_opt_sub, launch_macroscopic_update_mhd_opt,
    launch_probe_sample,
};
use crate::kernels::voxel::{
    launch_curved_wall_ibb, launch_force_cells_ext, launch_force_cells_ibb, launch_ibb_defect_add, launch_ibb_mass_fix,
};
use crate::kernels::refine::{
    LEVEL_GHOST_STRIDE, launch_level_ghost, launch_level_mass_delta, launch_level_mass_sum, launch_level_mass_total,
    launch_level_restrict, launch_level_ring_fix, launch_level_shift, launch_level_snapshot, level_snap_stride,
};

/// Coarse cells between a level and the nearest cell that is not plain fluid.
const LEVEL_MARGIN: u32 = 3;

/// A requested level: half-open box `[lo, hi)` in coarse cells.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct LevelBox {
    pub lo: [u32; 3],
    pub hi: [u32; 3],
}

/// One active level and its transfer lists.
pub(super) struct RefineLevel {
    pub(super) bx: LevelBox,
    /// Axes the level spans completely on a periodic coarse lattice (and the `z` axis of a 2D lattice).
    span: [bool; 3],
    pub(super) fine: Box<LbmEngine>,
    ibox: InteriorBox,
    snap_cells: Handle,
    n_snap: u32,
    snap: [Handle; 2],
    ghost: Handle,
    n_ghost: u32,
    restrict: Handle,
    n_restrict: u32,
    /// Objects simulated on the level (ascending id); their forces come from the level.
    pub(super) objs: Vec<u16>,
    /// Objects of the level that are not voxelized on the lattice (ascending id): every object that moved on the
    /// level. The lattice cells under them are plain fluid that the restriction overwrites, so the lattice step
    /// under the level stays a closed mass balance.
    pub(super) detached: Vec<u16>,
    /// Fine steps accumulated in the level's force accumulators since the last fold (resting / moving objects).
    fine_steps: u64,
    fine_mov_steps: u64,
    /// Uniform force of the level that its populations are matched to (zero at `START`, where both levels start
    /// from the same raw momentum), and its value at `SAVE`.
    pub(super) f_rec: [f32; 3],
    pub(super) f_rec_saved: [f32; 3],
    /// `detached` at `SAVE` (`RESTORE` needs the same set).
    pub(super) detached_saved: Vec<u16>,
    /// Mass bookkeeping (one entry per restricted cell): the level's gain against the lattice's transfer during
    /// the step (`dm`), the representation difference after the restriction (`d_rest`), its sum (`d_prev`, one
    /// value), the last correction and its running sum (`mass_acc`, two values, coarse density units), the fine
    /// ring cells that receive it and the density each actually received (`ring_app`); `mass_saved` holds
    /// `mass_acc`, `d_prev` and `ring_app` at `SAVE`.
    dm: Handle,
    d_rest: Handle,
    d_prev: Handle,
    mass_acc: Handle,
    ring: Handle,
    ring_app: Handle,
    n_ring: u32,
    mass_saved: Option<Vec<f32>>,
}

impl RefineLevel {
    /// Width of the ghost layer on axis `a` (`0` on spanned axes).
    fn ghost_w(&self, a: usize) -> u32 {
        u32::from(!self.span[a])
    }

    /// Fine-lattice coordinate of the coarse point `p` (coarse cell units) on axis `a`.
    fn to_fine(&self, a: usize, p: f32) -> f32 {
        if a == 2 && self.fine.cfg.nz == 1 {
            p
        } else if self.span[a] {
            2.0 * p
        } else {
            2.0 * (p - self.bx.lo[a] as f32) + self.ghost_w(a) as f32
        }
    }

    /// Whether the probe point `p` and its fine sampling stencil lie inside the level's interior cells.
    fn contains_probe(&self, p: [f32; 3]) -> bool {
        (0..3).all(|a| {
            self.span[a] || (p[a] >= self.bx.lo[a] as f32 + 0.25 && p[a] <= self.bx.hi[a] as f32 - 0.25)
        })
    }

    /// `POSE` of a lattice object at lattice step `t` in the level's units: position on the level, the same
    /// lattice velocity (acoustic scaling), half the angular velocity per fine step.
    fn fine_pose(&self, o: &LbmObject, t: u64) -> String {
        let (c, q) = o.pose_at(t);
        format!(
            "POSE {} {} {} {} {} {} {} {} {} {} {} {} {} {}",
            o.id,
            self.to_fine(0, c[0]),
            self.to_fine(1, c[1]),
            self.to_fine(2, c[2]),
            q.w,
            q.x,
            q.y,
            q.z,
            o.v[0],
            o.v[1],
            o.v[2],
            0.5 * o.w[0],
            0.5 * o.w[1],
            0.5 * o.w[2],
        )
    }

    /// Whether every fine cell of object `id` lies at least the margin (in lattice cells) inside the level.
    fn fine_deep(&self, id: u16) -> bool {
        let f = &*self.fine;
        let n = [f.cfg.nx, f.cfg.ny, f.cfg.nz];
        let m = 2 * LEVEL_MARGIN;
        f.objects.get(&id).is_some_and(|o| {
            o.cells.iter().all(|&c| {
                let p = [c % n[0], (c / n[0]) % n[1], c / (n[0] * n[1])];
                (0..3).all(|a| {
                    let g = self.ghost_w(a);
                    self.span[a] || (a == 2 && n[2] == 1) || (p[a] >= g + m && p[a] + g + m < n[a])
                })
            })
        })
    }

    /// Snapshot `which` (0: step `t` before the coarse collision, 1: step `t + 1` after it) of the coarse cells
    /// around the level.
    pub(super) fn snapshot(
        &self,
        client: &Client,
        ccfg: CoreLaunchCfg,
        cfi: &Handle,
        t: u64,
        which: usize,
    ) -> Result<(), String> {
        run_kernel("launch_level_snapshot", || {
            launch_level_snapshot(client, ccfg, t, cfi, &self.snap_cells, self.n_snap, &self.snap[which]);
        })
    }

    /// After the coarse step to `t_next`: two fine sub-steps with ghost layers interpolated between the coarse
    /// snapshots, then the restriction of the fine solution onto the coarse cells under the level.
    pub(super) fn advance(
        &mut self,
        client: &Client,
        ccfg: CoreLaunchCfg,
        cfi: &Handle,
        t_next: u64,
    ) -> Result<(), String> {
        self.snapshot(client, ccfg, cfi, t_next, 1)?;
        let fine = &mut *self.fine;
        // acoustic scaling: the uniform force density of the level is half that of the lattice
        let f_new = ccfg.f_vol.map(|f| 0.5 * f);
        fine.cfg.f_vol = f_new;
        let fcfg = fine.cfg;
        let fg = fine.gpu.as_ref().ok_or("STEP: missing level GPU buffers")?;
        if f_new != self.f_rec {
            // a force change moves the Guo velocity of each level by half its own change; shift the level by the
            // difference so that both keep the same velocity (at START, the force itself)
            let dj = [0, 1, 2].map(|a| 0.5 * (f_new[a] - self.f_rec[a]));
            let tf = fine.t_flow;
            run_kernel("launch_level_shift", || launch_level_shift(client, fcfg, tf, &fg.fi, &fg.flags, dj))?;
            self.f_rec = f_new;
        }
        // moving objects: the force of every fine step goes to the moving accumulator (the first step of a block
        // overwrites it); the impulse of each re-voxelization is added when the level moves them
        let mov_acc = fine.mov_acc.as_ref().filter(|a| !a.entries.is_empty() && !self.detached.is_empty());
        for k in 0..2_u32 {
            let tf = fine.t_flow;
            let alpha = 0.5 * k as f32;
            let accum = self.fine_mov_steps > 0;
            run_kernel("launch_level_ghost", || {
                launch_level_ghost(
                    client,
                    fcfg,
                    tf,
                    &fg.fi,
                    &self.ghost,
                    self.n_ghost,
                    &self.snap[0],
                    &self.snap[1],
                    self.n_snap,
                    alpha,
                );
                launch_collide_and_stream_mhd_opt_sub(
                    client,
                    fcfg,
                    tf,
                    &fg.fi,
                    &fg.flags,
                    &fg.rho,
                    &fg.u,
                    None,
                    None,
                    fine.rheo,
                    None,
                    fine.mhd,
                    self.ibox,
                );
                let links = fg.ibb_links.as_ref().filter(|_| fine.ibb_enabled && fg.ibb_link_count > 0);
                if let Some(links) = links {
                    let (n, fix) = (fg.ibb_link_count, fg.ibb_fix.as_ref());
                    launch_curved_wall_ibb(client, fcfg, tf + 1, &fg.fi, &fg.flags, &fg.u, links, n, fix);
                }
                if let Some(acc) = fine.rest_acc.as_ref().filter(|a| a.total_cells > 0) {
                    if links.is_some() {
                        launch_force_cells_ibb(
                            client,
                            fcfg,
                            tf + 1,
                            &fg.fi,
                            &fg.flags,
                            &fg.u,
                            &acc.cells_handle,
                            acc.total_cells,
                            &acc.fx_handle,
                            &acc.fy_handle,
                            &acc.fz_handle,
                            true,
                            true,
                        );
                    } else {
                        launch_force_cells_ext(
                            client,
                            fcfg,
                            tf + 1,
                            &fg.fi,
                            &fg.flags,
                            &fg.u,
                            None,
                            &acc.cells_handle,
                            acc.total_cells,
                            &acc.fx_handle,
                            &acc.fy_handle,
                            &acc.fz_handle,
                            true,
                        );
                    }
                }
                if let Some(acc) = mov_acc.filter(|a| a.total_cells > 0) {
                    let (cells, n, fx, fy, fz) =
                        (&acc.cells_handle, acc.total_cells, &acc.fx_handle, &acc.fy_handle, &acc.fz_handle);
                    let (fi, fl, u) = (&fg.fi, &fg.flags, &fg.u);
                    if links.is_some() {
                        launch_force_cells_ibb(client, fcfg, tf + 1, fi, fl, u, cells, n, fx, fy, fz, accum, true);
                    } else {
                        launch_force_cells_ext(client, fcfg, tf + 1, fi, fl, u, None, cells, n, fx, fy, fz, accum);
                    }
                }
                if let (Some(_), Some(fix)) = (links, fg.ibb_fix.as_ref()) {
                    if fine.ibb_mass {
                        launch_ibb_mass_fix(client, fcfg, tf + 1, &fg.fi, fg.ibb_link_count, fix);
                    } else if self.n_ring > 0 {
                        // uncorrected links: the mass they change is the fluid's, as on the lattice, so the level
                        // keeps it instead of handing it to the correction at its ring cells
                        let scale = if fcfg.nz == 1 { -0.25 } else { -0.125 };
                        launch_ibb_defect_add(client, fg.ibb_link_count, fix, &self.d_prev, scale);
                    }
                }
            })?;
            if fine.rest_acc.as_ref().is_some_and(|a| a.total_cells > 0) {
                self.fine_steps += 1;
            }
            if mov_acc.is_some() {
                self.fine_mov_steps += 1;
            }
            fine.t += 1;
            fine.t_flow += 1;
        }
        let tf = fine.t_flow;
        let nr = self.n_restrict;
        let fix = self.n_ring > 0;
        run_kernel("launch_level_restrict", || {
            if fix {
                // conservation: the level keeps only the mass the lattice moved into it over the step
                let (rl, dm, dp, acc, ring) = (&self.restrict, &self.dm, &self.d_prev, &self.mass_acc, &self.ring);
                let (app, n) = (&self.ring_app, self.n_ring);
                launch_level_mass_delta(client, ccfg, fcfg, t_next, tf, cfi, &fg.fi, &fg.flags, rl, dm, nr);
                launch_level_mass_total(client, dm, nr, dp, app, n, acc, if fcfg.nz == 1 { 4 } else { 8 });
                launch_level_ring_fix(client, fcfg, tf, &fg.fi, acc, ring, app, n);
            }
            let (rl, dr) = (&self.restrict, &self.d_rest);
            launch_level_restrict(client, ccfg, fcfg, t_next, tf, cfi, &fg.fi, &fg.flags, rl, dr, nr);
            if fix {
                launch_level_mass_sum(client, &self.d_rest, nr, &self.d_prev, 1.0);
            }
        })
    }

    /// Keeps the mass bookkeeping at `SAVE` (small read-backs).
    pub(super) fn mass_save(&mut self, client: &Client) -> Result<(), String> {
        let mut v = HostStaging::read_typed::<f32>(client, self.mass_acc.clone())?;
        v.truncate(2);
        v.push(HostStaging::read_typed::<f32>(client, self.d_prev.clone())?[0]);
        v.extend(HostStaging::read_typed::<f32>(client, self.ring_app.clone())?);
        self.mass_saved = Some(v);
        Ok(())
    }

    /// Puts the mass bookkeeping of the `SAVE` back (`false` when there was none).
    pub(super) fn mass_restore(&mut self, client: &Client) -> bool {
        let Some(v) = self.mass_saved.as_ref() else {
            return false;
        };
        self.mass_acc = HostStaging::upload_slice(client, &v[..2]);
        self.d_prev = HostStaging::upload_slice(client, &v[2..3]);
        self.ring_app = HostStaging::upload_slice(client, &v[3..]);
        true
    }

    /// Representation difference of the cells under the level in the current state (at `START` and after
    /// `RESTORE`): `d_prev = sum(rho_c - sum(rho_child) / 2^D)`.
    pub(super) fn mass_init(&self, client: &Client, ccfg: CoreLaunchCfg, cfi: &Handle, t: u64) -> Result<(), String> {
        let fine = &*self.fine;
        let fg = fine.gpu.as_ref().ok_or("LEVEL: missing level GPU buffers")?;
        let (fcfg, tf, nr) = (fine.cfg, fine.t_flow, self.n_restrict);
        run_kernel("launch_level_mass_delta", || {
            launch_level_mass_delta(client, ccfg, fcfg, t, tf, cfi, &fg.fi, &fg.flags, &self.restrict, &self.dm, nr);
            launch_level_mass_sum(client, &self.dm, nr, &self.d_prev, -1.0);
        })
    }
}

impl LbmEngine {
    /// `LEVEL x0 y0 z0 x1 y1 z1` (before `START`): refines the coarse box `[x0, x1) x [y0, y1) x [z0, z1)` by a
    /// factor of two; `LEVEL clear` removes the requested levels.
    pub fn set_level(&mut self, tokens: &[&str]) -> Result<(), String> {
        if self.started {
            return Err("LEVEL: levels are set before START".to_string());
        }
        if tokens.len() == 2 && tokens[1] == "clear" {
            self.level_req.clear();
            return Ok(());
        }
        if tokens.len() != 7 {
            return Err(format!(
                "LEVEL expects 6 arguments (x0 y0 z0 x1 y1 z1), clear or STATS, got {}",
                tokens.len().saturating_sub(1)
            ));
        }
        let mut v = [0_u32; 6];
        for (k, t) in tokens[1..].iter().enumerate() {
            v[k] = t.parse::<u32>().map_err(|_| format!("LEVEL: '{t}' is not a cell index"))?;
        }
        let bx = LevelBox { lo: [v[0], v[1], v[2]], hi: [v[3], v[4], v[5]] };
        let n = [self.cfg.nx, self.cfg.ny, self.cfg.nz];
        for a in 0..3 {
            if bx.lo[a] >= bx.hi[a] || bx.hi[a] > n[a] {
                return Err(format!("LEVEL: empty box or box outside the lattice on axis {a}"));
            }
        }
        if n[2] == 1 && (bx.lo[2] != 0 || bx.hi[2] != 1) {
            return Err("LEVEL: a 2D level spans z0 = 0, z1 = 1".to_string());
        }
        if !self.level_req.is_empty() {
            return Err("LEVEL: one level per lattice in this version (LEVEL clear first)".to_string());
        }
        self.level_req.push(bx);
        Ok(())
    }

    /// Reason why the refinement cannot run on this lattice in its current state, if any.
    fn level_unsupported(&self) -> Option<String> {
        let fixed: [(bool, &str); 13] = [
            (self.devices.len() > 1 || self.multi.is_some(), "multi-domain lattice"),
            (self.thermal, "thermal lattice"),
            (self.comp.enabled, "compressible lattice"),
            (self.fs, "free surface"),
            (self.scalars.is_on() || self.react.nr > 0, "transported scalars"),
            (self.ibm.any_allocated(), "immersed-boundary markers"),
            (!self.particles.is_empty(), "Lagrangian particles"),
            (self.rheo.enabled, "non-Newtonian rheology"),
            (self.mhd.enabled, "magnetohydrodynamic forcing"),
            (!self.porous.is_empty(), "porous or fan zones"),
            (!self.vforces.is_empty(), "volume force fields (VFORCE)"),
            (self.cfg.tau_b > 0.0, "bulk viscosity other than BGK"),
            (self.frozen_flow, "frozen flow"),
        ];
        if let Some((_, why)) = fixed.iter().find(|(on, _)| *on) {
            return Some((*why).to_string());
        }
        let mut owned: Vec<u16> = self.levels.iter().flat_map(|l| l.objs.iter().copied()).collect();
        for bx in self.level_req.iter() {
            match self.level_objects(bx) {
                Ok(ids) if self.levels.is_empty() => owned.extend(ids),
                Ok(_) => {}
                Err(why) => return Some(why),
            }
        }
        if let Some((&id, _)) = self.objects.iter().find(|(id, o)| o.posed && o.moving() && !owned.contains(id)) {
            return Some(format!("object {id} moves outside the level"));
        }
        None
    }

    /// Posed objects that the level `bx` simulates: every object with a cell within the margin of the box must lie
    /// at least the margin inside it on the refined axes (`Err` names the first one that does not).
    fn level_objects(&self, bx: &LevelBox) -> Result<Vec<u16>, String> {
        let n = [self.cfg.nx, self.cfg.ny, self.cfg.nz];
        let g = self.level_grown(bx);
        let coords = |c: u32| [c % n[0], (c / n[0]) % n[1], c / (n[0] * n[1])];
        let near = |p: [u32; 3]| (0..3).all(|a| g[a].is_none_or(|(lo, hi)| p[a] >= lo && p[a] < hi));
        let deep = |p: [u32; 3]| {
            (0..3).all(|a| g[a].is_none() || (p[a] >= bx.lo[a] + LEVEL_MARGIN && p[a] + LEVEL_MARGIN < bx.hi[a]))
        };
        let mut ids = Vec::new();
        for (&id, o) in &self.objects {
            if !o.posed || !o.cells.iter().any(|&c| near(coords(c))) {
                continue;
            }
            if !o.cells.iter().all(|&c| deep(coords(c))) {
                return Err(format!(
                    "object {id} crosses the level face \
                     (an object on a level keeps {LEVEL_MARGIN} cells from its faces)"
                ));
            }
            ids.push(id);
        }
        Ok(ids)
    }

    /// Box grown by the margin on the refined axes (`None`: spanned axis, every coordinate inside).
    fn level_grown(&self, bx: &LevelBox) -> [Option<(u32, u32)>; 3] {
        let n = [self.cfg.nx, self.cfg.ny, self.cfg.nz];
        [0, 1, 2].map(|a| {
            let spanned = (a == 2 && n[2] == 1)
                || (bx.lo[a] == 0 && bx.hi[a] == n[a] && periodic_axis(&self.faces, n[2], a));
            if spanned {
                None
            } else {
                Some((bx.lo[a].saturating_sub(LEVEL_MARGIN), (bx.hi[a] + LEVEL_MARGIN).min(n[a])))
            }
        })
    }

    /// Geometric admissibility of a level: margin to the lattice faces and plain fluid around it.
    fn level_geometry_error(&self, bx: &LevelBox) -> Option<String> {
        let n = [self.cfg.nx, self.cfg.ny, self.cfg.nz];
        let g = self.level_grown(bx);
        for a in 0..3 {
            if g[a].is_some() && (bx.lo[a] < LEVEL_MARGIN || bx.hi[a] + LEVEL_MARGIN > n[a]) {
                return Some(format!(
                    "level closer than {LEVEL_MARGIN} cells to a lattice face on axis {a} \
                     (span a periodic axis completely or move it inwards)"
                ));
            }
            if g[a].is_some() && bx.hi[a] - bx.lo[a] < 2 {
                return Some(format!("level thinner than 2 cells on axis {a}"));
            }
        }
        let objs = self.level_objects(bx).unwrap_or_default();
        let r = |a: usize| g[a].unwrap_or((0, n[a]));
        let (rx, ry, rz) = (r(0), r(1), r(2));
        for z in rz.0..rz.1 {
            for y in ry.0..ry.1 {
                for x in rx.0..rx.1 {
                    let c = ((z * n[1] + y) * n[0] + x) as usize;
                    let own = self.host_owner[c];
                    // fluid next to a moving solid is fluid
                    let bo = self.host_flags[c] & MASK_BOUNDARY;
                    if bo != CELL_FLUID && bo != CELL_MOVING && !objs.contains(&own) {
                        return Some(format!(
                            "cell ({x}, {y}, {z}) within {LEVEL_MARGIN} cells of the level is not plain fluid \
                             (wall, inlet, outlet or solid)"
                        ));
                    }
                }
            }
        }
        None
    }

    /// Builds the requested levels at `START` (or logs why the refinement is off).
    pub(super) fn build_levels(&mut self) -> Result<(), String> {
        self.levels.clear();
        if self.level_req.is_empty() {
            return Ok(());
        }
        let why = self.level_unsupported().or_else(|| self.level_req.iter().find_map(|b| self.level_geometry_error(b)));
        if let Some(why) = why {
            eprintln!("omp-lbm: refinement off: {why}");
            return Ok(());
        }
        let boxes = self.level_req.clone();
        for bx in boxes {
            let lv = self.build_level(bx)?;
            self.levels.push(lv);
        }
        self.level_mass_init()?;
        // the curved-wall mass correction of the lattice leaves the cells under the levels to them
        self.ibb_dirty = true;
        let cells: u64 = self.levels.iter().map(|l| l.ibox.cells() as u64).sum();
        eprintln!("omp-lbm: refinement: {} level(s), {cells} fine cells", self.levels.len());
        Ok(())
    }

    fn build_level(&mut self, bx: LevelBox) -> Result<RefineLevel, String> {
        let n = [self.cfg.nx, self.cfg.ny, self.cfg.nz];
        let two_d = n[2] == 1;
        let g = self.level_grown(&bx);
        let span = [g[0].is_none(), g[1].is_none(), g[2].is_none()];
        let gw = span.map(|s| u32::from(!s));
        let nf: [u32; 3] = [0, 1, 2].map(|a| {
            if a == 2 && two_d {
                1
            } else if span[a] {
                2 * n[a]
            } else {
                2 * (bx.hi[a] - bx.lo[a]) + 2
            }
        });
        let nu_c = (self.cfg.tau0 - 0.5) / 3.0;
        let fv = self.cfg.f_vol;
        let lattice = match self.cfg.lattice {
            crate::lattice::LatticeKind::D2Q9 => "D2Q9",
            crate::lattice::LatticeKind::D3Q19 => "D3Q19",
            crate::lattice::LatticeKind::D3Q27 => "D3Q27",
        };
        let init = format!(
            "INIT {} {} {} {:e} {:e} {:e} {:e} 0 0 {} lattice={lattice} fp={} les={} thermal=0 ibb={}",
            nf[0],
            nf[1],
            nf[2],
            2.0 * nu_c,
            0.5 * fv[0],
            0.5 * fv[1],
            0.5 * fv[2],
            self.device.id,
            if self.cfg.fp16s { "FP16S" } else { "FP32" },
            u8::from(self.cfg.les),
            u8::from(self.ibb_enabled),
        );
        let toks: Vec<&str> = init.split_whitespace().collect();
        let mut fine = Box::new(LbmEngine::init(&toks).map_err(|e| format!("LEVEL: {e}"))?);
        // with a startup ramp the level starts at rest like the lattice; the ramp's frame acceleration reaches it
        // through the uniform force of every step
        fine.init_u = if self.startup.ramps_farfield() { [0.0; 3] } else { self.init_u };
        fine.init_rho = self.init_rho;
        if self.startup.hydro {
            // hydrostatic start: the level's own profile about its centre plus the constant that makes it continue
            // the lattice's profile, 3 f . (X - N/2) at the coarse position X of every fine cell centre
            fine.startup = StartupState { hydro: true, ..StartupState::default() };
            let mut shift = 0.0_f64;
            for a in 0..3 {
                if a == 2 && two_d {
                    continue;
                }
                let lo = if span[a] { 0.0 } else { bx.lo[a] as f64 };
                let d = lo - 0.5 * gw[a] as f64 + 0.25 * nf[a] as f64 - 0.5 * n[a] as f64;
                shift += 3.0 * fv[a] as f64 * d;
            }
            fine.hydro_shift = shift as f32;
        }
        fine.probe_linear = self.probe_linear;
        fine.ibb_obj_off = self.ibb_obj_off.clone();
        // the level's curved-wall links follow the lattice's rule (the level itself has no open faces); their defect
        // is always summed so that the level's mass bookkeeping can leave uncorrected links alone
        fine.ibb_mass = self.ibb_mass_applies();
        fine.ibb_track_defect = true;
        let objs = self.level_objects(&bx)?;
        let to_fine = |a: usize, p: f32| {
            if a == 2 && two_d {
                p
            } else if span[a] {
                2.0 * p
            } else {
                2.0 * (p - bx.lo[a] as f32) + gw[a] as f32
            }
        };
        for &id in &objs {
            let o = &self.objects[&id];
            let geom: Vec<f32> = o.geom.iter().map(|v| 2.0 * v).collect();
            fine.set_object(i64::from(id), o.kind, i64::from(o.marker), geom).map_err(|e| format!("LEVEL: {e}"))?;
            let (c, q) = o.pose_at(self.t);
            let pose = format!(
                "POSE {id} {} {} {} {} {} {} {} {} {} {} {} {} {}",
                to_fine(0, c[0]),
                to_fine(1, c[1]),
                to_fine(2, c[2]),
                q.w,
                q.x,
                q.y,
                q.z,
                o.v[0],
                o.v[1],
                o.v[2],
                0.5 * o.w[0],
                0.5 * o.w[1],
                0.5 * o.w[2],
            );
            let toks: Vec<&str> = pose.split_whitespace().collect();
            fine.set_pose(&toks).map_err(|e| format!("LEVEL: {e}"))?;
        }
        fine.start().map_err(|e| format!("LEVEL: {e}"))?;
        // keep the exact fine relaxation time of the transfer (2 (tau_c - 1/2) + 1/2) and force halving
        fine.cfg.tau0 = 2.0 * self.cfg.tau0 - 0.5;
        fine.cfg.f_vol = [0.5 * fv[0], 0.5 * fv[1], 0.5 * fv[2]];

        // coarse cells read by the ghost reconstruction: two rings outside the level and its outermost layer
        let rng = |a: usize| g[a].map_or((0, n[a]), |(_, _)| (bx.lo[a] - 2, bx.hi[a] + 2));
        let (rx, ry, rz) = (rng(0), rng(1), rng(2));
        let deep = |a: usize, p: u32| span[a] || (p > bx.lo[a] && p + 1 < bx.hi[a]);
        let mut snap_idx = std::collections::HashMap::new();
        let mut snap_cells = Vec::new();
        for z in rz.0..rz.1 {
            for y in ry.0..ry.1 {
                for x in rx.0..rx.1 {
                    if deep(0, x) && deep(1, y) && deep(2, z) {
                        continue;
                    }
                    let c = (z * n[1] + y) * n[0] + x;
                    snap_idx.insert(c, snap_cells.len() as u32);
                    snap_cells.push(c);
                }
            }
        }
        let wrap = |a: usize, p: i64| -> u32 { p.rem_euclid(n[a] as i64) as u32 };
        let mut ghost = Vec::new();
        for fz in 0..nf[2] {
            for fy in 0..nf[1] {
                for fx in 0..nf[0] {
                    let fl = [fx, fy, fz];
                    if !(0..3).any(|a| !span[a] && (fl[a] == 0 || fl[a] + 1 == nf[a])) {
                        continue;
                    }
                    // global fine coordinate, parent coarse cell and child side
                    let mut parent = [0_u32; 3];
                    let mut sign = 0_u32;
                    for a in 0..3 {
                        if a == 2 && two_d {
                            continue;
                        }
                        let gf = fl[a] as i64 - gw[a] as i64 + 2 * if span[a] { 0 } else { bx.lo[a] as i64 };
                        parent[a] = wrap(a, gf.div_euclid(2));
                        if gf.rem_euclid(2) == 1 {
                            sign |= 1 << a;
                        }
                    }
                    let cidx = |p: [u32; 3]| (p[2] * n[1] + p[1]) * n[0] + p[0];
                    let look = |p: [u32; 3]| {
                        snap_idx.get(&cidx(p)).copied().ok_or_else(|| "LEVEL: internal ghost stencil error".to_string())
                    };
                    let fcell = (fz * nf[1] + fy) * nf[0] + fx;
                    let mut e = [fcell, look(parent)?, 0, 0, 0, 0, 0, 0, sign];
                    for a in 0..3 {
                        let (m, p) = if a == 2 && two_d {
                            (parent, parent)
                        } else {
                            let mut m = parent;
                            let mut p = parent;
                            m[a] = wrap(a, parent[a] as i64 - 1);
                            p[a] = wrap(a, parent[a] as i64 + 1);
                            (m, p)
                        };
                        e[2 + 2 * a] = look(m)?;
                        e[3 + 2 * a] = look(p)?;
                    }
                    ghost.extend_from_slice(&e);
                }
            }
        }
        // moving objects are simulated on the level only: off the lattice, whose cells under them become fluid
        let detached: Vec<u16> = objs.iter().copied().filter(|id| self.objects[id].moving()).collect();
        for &id in &detached {
            self.unplace_object(id)?;
        }
        let mut restrict = self.level_restrict_cells(&bx, span, nf);
        debug_assert_eq!(ghost.len() % LEVEL_GHOST_STRIDE, 0);
        let client = &self.client;
        let n_snap = snap_cells.len() as u32;
        let n_ghost = (ghost.len() / LEVEL_GHOST_STRIDE) as u32;
        let n_restrict = (restrict.len() / 2) as u32;
        // every buffer holds at least one element (a level spanning every axis has no ghost layer)
        let zeros = vec![0.0_f32; snap_cells.len().max(1) * level_snap_stride(self.cfg.q())];
        if snap_cells.is_empty() {
            snap_cells.push(0);
        }
        if ghost.is_empty() {
            ghost.resize(LEVEL_GHOST_STRIDE, 0);
        }
        if restrict.is_empty() {
            restrict.resize(2, 0);
        }
        // fine cells next to the ghost layer (interior, non-solid): they take the mass correction
        let mut ring = Vec::new();
        for fz in 0..nf[2] {
            for fy in 0..nf[1] {
                for fx in 0..nf[0] {
                    let fl = [fx, fy, fz];
                    let interior = (0..3).all(|a| span[a] || (fl[a] >= gw[a] && fl[a] + gw[a] < nf[a]));
                    let next = (0..3).any(|a| !span[a] && (fl[a] == gw[a] || fl[a] + gw[a] + 1 == nf[a]));
                    let c = (fz * nf[1] + fy) * nf[0] + fx;
                    if interior && next && fine.host_flags[c as usize] & MASK_BOUNDARY != CELL_SOLID {
                        ring.push(c);
                    }
                }
            }
        }
        let ibox = InteriorBox {
            hx: gw[0],
            hy: gw[1],
            hz: if two_d { 0 } else { gw[2] },
            inx: nf[0] - 2 * gw[0],
            iny: nf[1] - 2 * gw[1],
            inz: if two_d { 1 } else { nf[2] - 2 * gw[2] },
        };
        Ok(RefineLevel {
            bx,
            span,
            ibox,
            snap_cells: HostStaging::upload_slice(client, &snap_cells),
            n_snap,
            snap: [HostStaging::upload_slice(client, &zeros), HostStaging::upload_slice(client, &zeros)],
            n_ghost,
            ghost: HostStaging::upload_slice(client, &ghost),
            n_restrict,
            restrict: HostStaging::upload_slice(client, &restrict),
            fine,
            objs,
            detached,
            fine_steps: 0,
            fine_mov_steps: 0,
            f_rec: [0.0; 3],
            f_rec_saved: [0.0; 3],
            detached_saved: Vec::new(),
            dm: HostStaging::upload_slice(client, &vec![0.0_f32; n_restrict.max(1) as usize]),
            d_rest: HostStaging::upload_slice(client, &vec![0.0_f32; n_restrict.max(1) as usize]),
            d_prev: HostStaging::upload_slice(client, &[0.0_f32]),
            mass_acc: HostStaging::upload_slice(client, &[0.0_f32; 2]),
            n_ring: ring.len() as u32,
            ring_app: HostStaging::upload_slice(client, &vec![0.0_f32; ring.len().max(1)]),
            ring: HostStaging::upload_slice(client, if ring.is_empty() { &[0_u32][..] } else { &ring[..] }),
            mass_saved: None,
        })
    }

    /// Restriction list of a level, `(lattice cell, first fine child)` pairs: every lattice cell under the level
    /// that is not solid on the lattice.
    fn level_restrict_cells(&self, bx: &LevelBox, span: [bool; 3], nf: [u32; 3]) -> Vec<u32> {
        let n = [self.cfg.nx, self.cfg.ny, self.cfg.nz];
        let two_d = n[2] == 1;
        let gw = span.map(|s| u32::from(!s));
        let mut restrict = Vec::new();
        let rb = |a: usize| if span[a] { (0, n[a]) } else { (bx.lo[a], bx.hi[a]) };
        let (bx_r, by_r, bz_r) = (rb(0), rb(1), rb(2));
        for z in bz_r.0..bz_r.1 {
            for y in by_r.0..by_r.1 {
                for x in bx_r.0..bx_r.1 {
                    let p = [x, y, z];
                    let f: [u32; 3] = [0, 1, 2].map(|a| {
                        if a == 2 && two_d {
                            0
                        } else {
                            2 * (p[a] - if span[a] { 0 } else { bx.lo[a] }) + gw[a]
                        }
                    });
                    let c = (z * n[1] + y) * n[0] + x;
                    if self.host_flags[c as usize] & MASK_BOUNDARY == CELL_SOLID {
                        continue;
                    }
                    restrict.push(c);
                    restrict.push((f[2] * nf[1] + f[1]) * nf[0] + f[0]);
                }
            }
        }
        restrict
    }

    /// Takes object `id` of level `li` off the lattice (it moves on the level from now on): its lattice cells
    /// become fluid, join the restriction, and the level's mass bookkeeping restarts from the current state.
    fn level_detach(&mut self, li: usize, id: u16) -> Result<(), String> {
        if self.levels[li].detached.contains(&id) {
            return Ok(());
        }
        self.unplace_object(id)?;
        let (bx, span) = (self.levels[li].bx, self.levels[li].span);
        let fc = self.levels[li].fine.cfg;
        let mut restrict = self.level_restrict_cells(&bx, span, [fc.nx, fc.ny, fc.nz]);
        let n_restrict = (restrict.len() / 2) as u32;
        if restrict.is_empty() {
            restrict.resize(2, 0);
        }
        let client = self.client.clone();
        let lv = &mut self.levels[li];
        lv.detached.push(id);
        lv.detached.sort_unstable();
        lv.n_restrict = n_restrict;
        lv.restrict = HostStaging::upload_slice(&client, &restrict);
        lv.dm = HostStaging::upload_slice(&client, &vec![0.0_f32; n_restrict.max(1) as usize]);
        lv.d_rest = HostStaging::upload_slice(&client, &vec![0.0_f32; n_restrict.max(1) as usize]);
        let gpu = self.gpu.as_ref().ok_or("POSE: missing GPU buffers")?;
        self.levels[li].mass_init(&client, self.cfg, &gpu.fi, self.t_flow)
    }

    /// Level whose objects include `id`, if any.
    pub(super) fn level_of(&self, id: u16) -> Option<usize> {
        self.levels.iter().position(|l| l.objs.contains(&id))
    }

    /// `POSE` of an object simulated on a level after `START`: the object leaves the lattice (if it was still on
    /// it) and the pose goes to the level, which moves the object or places it again there.
    pub(super) fn level_pose(&mut self, li: usize, id: u16) -> Result<(), String> {
        self.level_detach(li, id)?;
        let pose = self.levels[li].fine_pose(&self.objects[&id], self.t);
        let toks: Vec<&str> = pose.split_whitespace().collect();
        self.levels[li].fine.set_pose(&toks).map_err(|e| format!("POSE (level): {e}"))
    }

    /// Moves the moving objects of every level to the pose of the current lattice step (at the end of each block
    /// of `revox` lattice steps, after the fold of the block's forces); the impulse of each re-voxelization is
    /// added to the object's force sum as on the lattice. Returns the reason to switch the refinement off when an
    /// object came closer to a level face than the margin.
    pub(super) fn level_move_objects(&mut self) -> Result<Option<String>, String> {
        let mut why = None;
        let client = self.client.clone();
        for lv in &mut self.levels {
            if lv.detached.is_empty() {
                continue;
            }
            let fine = &mut *lv.fine;
            if lv.fine_mov_steps > 0 {
                fine.fold_moving_accumulator(lv.fine_mov_steps)?;
                lv.fine_mov_steps = 0;
            }
            let ids: Vec<u16> =
                fine.objects.iter().filter(|(_, o)| o.posed && o.moving()).map(|(&id, _)| id).collect();
            fine.move_dm = 0.0;
            for &id in &ids {
                let (c, q, v, w) = {
                    let o = &fine.objects[&id];
                    let (c, q) = o.pose_at(fine.t);
                    (c, q, o.v, o.w)
                };
                fine.move_object(id, c, q, v, w)?;
                let o = fine.objects.get_mut(&id).expect("object exists");
                for a in 0..3 {
                    o.s_f[a] += o.f_p[a];
                    o.s_t[a] += o.f_l[a];
                    o.f_p[a] = 0.0;
                    o.f_l[a] = 0.0;
                }
            }
            // the fluid mass of the level follows the fluid volume across a re-voxelization as on a uniform lattice
            // (covered cells hand their mass to the object, refilled cells take the local density): the move's
            // change of the fluid and transit mass enters the representation difference, so that the next
            // correction does not undo it
            if fine.move_dm != 0.0 && lv.n_ring > 0 {
                let nch = if fine.cfg.nz == 1 { 4.0 } else { 8.0 };
                let mut d = HostStaging::read_typed::<f32>(&client, lv.d_prev.clone())?;
                d[0] -= (fine.move_dm / nch) as f32;
                lv.d_prev = HostStaging::upload_slice(&client, &d[..1]);
            }
            if why.is_none() {
                if let Some(&id) = ids.iter().find(|&&id| !lv.fine_deep(id)) {
                    why = Some(format!("object {id} came closer than {LEVEL_MARGIN} cells to a face of its level"));
                }
            }
        }
        Ok(why)
    }

    /// Switches the refinement off (one `stderr` line): the objects that moved on a level go back onto the
    /// lattice at their current pose, and the lattice continues from its complete state.
    pub(super) fn level_off(&mut self, why: &str) -> Result<(), String> {
        eprintln!("omp-lbm: refinement off: {why}");
        let (sf, st) = self.level_force_scale();
        let mut levels = std::mem::take(&mut self.levels);
        self.ibb_dirty = true;
        // the force the level summed so far in this STEP stays in the objects' mean over the call: momentum in
        // lattice units (2^-D of the level's, two level steps per lattice step)
        for lv in &mut levels {
            let fine = &mut *lv.fine;
            if lv.fine_steps > 0 {
                fine.fold_rest_accumulator(lv.fine_steps)?;
                lv.fine_steps = 0;
            }
            if lv.fine_mov_steps > 0 {
                fine.fold_moving_accumulator(lv.fine_mov_steps)?;
                lv.fine_mov_steps = 0;
            }
            for &id in &lv.objs {
                if let (Some(fo), Some(co)) = (fine.objects.get(&id), self.objects.get_mut(&id)) {
                    if fo.n_f > 0 {
                        for a in 0..3 {
                            co.s_f[a] += fo.s_f[a] * 0.5 * sf as f64;
                            co.s_t[a] += fo.s_t[a] * 0.5 * st as f64;
                        }
                        co.n_f += fo.n_f / 2;
                    }
                }
            }
        }
        for lv in &levels {
            for &id in &lv.detached {
                let o = &self.objects[&id];
                if o.vox.is_some() || !o.posed {
                    continue;
                }
                let (c, q) = o.pose_at(self.t);
                let (v, w) = (o.v, o.w);
                self.put_object(id, c, q, v, w)?;
            }
        }
        Ok(())
    }

    /// Mass bookkeeping of every level from the current state (at `START` and after `RESTORE`).
    pub(super) fn level_mass_init(&mut self) -> Result<(), String> {
        let Some(gpu) = self.gpu.as_ref() else {
            return Ok(());
        };
        for lv in &self.levels {
            lv.mass_init(&self.client, self.cfg, &gpu.fi, self.t_flow)?;
        }
        Ok(())
    }

    /// At every `STEP`: switches the refinement off (one `stderr` line) when the lattice gained a feature that the
    /// levels do not support; the coarse lattice continues from its complete state.
    pub(super) fn level_check_step(&mut self) {
        if self.levels.is_empty() {
            return;
        }
        let mut why = self.level_unsupported();
        if why.is_none() {
            for lv in &self.levels {
                // objects still on the lattice are found by their cells, the detached ones by their fine cells
                let now = self.level_objects(&lv.bx).unwrap_or_default();
                let placed: Vec<u16> = lv.objs.iter().copied().filter(|id| !lv.detached.contains(id)).collect();
                if now != placed {
                    why = Some("an object entered or left the level after START".to_string());
                    break;
                }
                if let Some(&id) = lv.detached.iter().find(|&&id| !lv.fine_deep(id)) {
                    why = Some(format!("object {id} came closer than {LEVEL_MARGIN} cells to a face of its level"));
                    break;
                }
                for id in &lv.objs {
                    let (co, fo) = (&self.objects[id], &lv.fine.objects[id]);
                    if co.geom.len() != fo.geom.len() || co.kind != fo.kind {
                        why = Some(format!("object {id} on the level was redefined after START"));
                    }
                }
            }
        }
        if let Some(why) = why {
            // the objects that moved on a level go back onto the lattice
            if let Err(e) = self.level_off(&why) {
                eprintln!("omp-lbm: refinement off: {e}");
            }
        }
    }

    /// Whether the lattice cell `c` lies under an active level (its state comes from the restriction).
    pub(super) fn under_level(&self, c: u32) -> bool {
        let (nx, ny) = (self.cfg.nx, self.cfg.ny);
        let p = [c % nx, (c / nx) % ny, c / (nx * ny)];
        self.levels.iter().any(|lv| (0..3).all(|a| lv.bx.lo[a] <= p[a] && p[a] < lv.bx.hi[a]))
    }

    /// At the start of every block of steps: rebuilds the curved-wall links and the force accumulator of the levels
    /// that simulate objects when they are stale.
    pub(super) fn level_prepare_block(&mut self) -> Result<(), String> {
        for lv in &mut self.levels {
            if lv.objs.is_empty() {
                continue;
            }
            let fine = &mut *lv.fine;
            if fine.ibb_dirty {
                fine.sync_ibb_links_gpu()?;
            }
            if fine.rest_dirty || fine.rest_acc.is_none() {
                fine.rebuild_rest_accumulator()?;
            }
            if !lv.detached.is_empty() && (fine.mov_dirty || fine.mov_acc.is_none()) {
                fine.rebuild_moving_accumulator()?;
            }
        }
        Ok(())
    }

    /// Lattice-unit factors that map a force and a torque of a level to this lattice: forces scale with
    /// `dx^(D+1) / dt^2` (per unit depth in 2D), torques with one more `dx`.
    fn level_force_scale(&self) -> (f32, f32) {
        if self.cfg.nz == 1 { (0.5, 0.25) } else { (0.25, 0.125) }
    }

    /// At the end of `STEP`: the forces and torques of the objects simulated on a level are the level's, mean over
    /// its fine steps of the call (or instantaneous for `STEP 0`), in this lattice's units.
    pub(super) fn level_finish_forces(&mut self) -> Result<(), String> {
        let (sf, st) = self.level_force_scale();
        for lv in &mut self.levels {
            if lv.objs.is_empty() {
                continue;
            }
            let fine = &mut *lv.fine;
            if lv.fine_steps > 0 {
                fine.fold_rest_accumulator(lv.fine_steps)?;
                lv.fine_steps = 0;
            }
            if lv.fine_mov_steps > 0 {
                fine.fold_moving_accumulator(lv.fine_mov_steps)?;
                lv.fine_mov_steps = 0;
            }
            if fine.objects.values().any(|o| o.n_f > 0) {
                for o in fine.objects.values_mut() {
                    let nf = o.n_f.max(1) as f64;
                    o.last_f = [0, 1, 2].map(|a| (o.s_f[a] / nf) as f32);
                    o.last_tq = [0, 1, 2].map(|a| (o.s_t[a] / nf) as f32);
                    o.s_f = [0.0; 3];
                    o.s_t = [0.0; 3];
                    o.n_f = 0;
                }
            } else if fine.t_eval != Some(fine.t) {
                fine.evaluate_all_objects_instant()?;
                fine.t_eval = Some(fine.t);
            }
            for &id in &lv.objs {
                if let (Some(fo), Some(co)) = (fine.objects.get(&id), self.objects.get_mut(&id)) {
                    co.last_f = fo.last_f.map(|v| v * sf);
                    co.last_tq = fo.last_tq.map(|v| v * st);
                }
            }
        }
        Ok(())
    }

    /// Mass removed by the curved-wall correction on the levels since `START`, in lattice units.
    pub(super) fn level_ibb_removed(&self) -> Result<f64, String> {
        let d = if self.cfg.nz == 1 { 4.0 } else { 8.0 };
        let mut m = 0.0;
        for lv in &self.levels {
            m += lv.fine.ibb_removed()? / d;
        }
        Ok(m)
    }

    /// Curved-wall link counts with the objects of the levels counted on their level.
    pub(super) fn level_ibb_stats(
        &mut self,
        stats: &mut std::collections::BTreeMap<u16, (u32, u32)>,
    ) -> Result<(), String> {
        for lv in &mut self.levels {
            if lv.objs.is_empty() {
                continue;
            }
            let fine = &mut *lv.fine;
            if fine.ibb_dirty {
                fine.sync_ibb_links_gpu()?;
            }
            for id in &lv.objs {
                stats.remove(id);
                if let Some(&v) = fine.ibb_stats.get(id) {
                    stats.insert(*id, v);
                }
            }
        }
        Ok(())
    }

    /// Replaces the rows of the probes that lie inside a level by the values sampled on the level.
    pub(super) fn level_probe_rows(&mut self, rows: &mut [Vec<f32>]) -> Result<(), String> {
        for li in 0..self.levels.len() {
            let (idx, pts): (Vec<usize>, Vec<[f32; 3]>) = {
                let lv = &self.levels[li];
                self.probes
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| lv.contains_probe(**p))
                    .map(|(i, p)| (i, [lv.to_fine(0, p[0]), lv.to_fine(1, p[1]), lv.to_fine(2, p[2])]))
                    .unzip()
            };
            if idx.is_empty() {
                continue;
            }
            let fine = &mut *self.levels[li].fine;
            if fine.probes != pts || fine.probe_linear != self.probe_linear {
                fine.probe_linear = self.probe_linear;
                fine.probes = pts;
                fine.refresh_probe_stencils();
                fine.probes_dirty = true;
            }
            let sampled = fine.sample_own_probes()?;
            for (k, &i) in idx.iter().enumerate() {
                if let (Some(dst), Some(src)) = (rows.get_mut(i), sampled.get(k)) {
                    let m = dst.len().min(src.len());
                    dst[..m].copy_from_slice(&src[..m]);
                }
            }
        }
        Ok(())
    }

    /// Probe rows `(rho, ux, uy, uz, T)` of an isothermal single-domain lattice at its current step.
    fn sample_own_probes(&mut self) -> Result<Vec<Vec<f32>>, String> {
        const STRIDE: usize = 5;
        let np = self.probes.len();
        let client = self.client.clone();
        let cfg = self.cfg;
        let t_flow = self.t_flow;
        let mhd = self.mhd;
        let n_cells = self.n_cells();
        let gpu = self.gpu.as_mut().ok_or("STEP: missing level GPU buffers")?;
        if self.probes_dirty || gpu.probe_cells.is_none() || gpu.probe_cap_n != np {
            gpu.probe_cells = Some(HostStaging::upload_slice(&client, &self.probe_st_cells));
        }
        if gpu.probe_out.is_none() || gpu.probe_cap_n != np || gpu.probe_cap_stride != STRIDE {
            gpu.probe_out = Some(HostStaging::upload_slice(&client, &vec![0.0_f32; np * probe_gather_len(STRIDE)]));
        }
        gpu.probe_cap_n = np;
        gpu.probe_cap_stride = STRIDE;
        self.probes_dirty = false;
        let gpu = self.gpu.as_ref().ok_or("STEP: missing level GPU buffers")?;
        let out = gpu.probe_out.clone().expect("probe_out allocated");
        run_kernel("launch_level_probes", || {
            launch_macroscopic_update_mhd_opt(
                &client,
                cfg,
                t_flow,
                &gpu.fi,
                &gpu.flags,
                &gpu.rho,
                &gpu.u,
                None,
                &gpu.dummy_f32,
                None,
                None,
                mhd,
            );
            launch_probe_sample(
                &client,
                n_cells,
                gpu.probe_cells.as_ref().expect("probe_cells allocated"),
                np as u32,
                &gpu.flags,
                &gpu.rho,
                &gpu.u,
                None,
                None,
                0,
                0,
                false,
                &out,
            );
        })?;
        let flat = HostStaging::read_typed::<f32>(&client, out)?;
        Ok(flat
            .chunks_exact(probe_gather_len(STRIDE))
            .zip(self.probe_st_w.chunks_exact(PROBE_STENCIL))
            .map(|(g, w)| finish_probe_gather(g, w, STRIDE))
            .collect())
    }

    /// Mass of the fluid cells of this single-domain lattice inside the box `[lo, hi)` (all cells when `None`),
    /// from freshly computed densities.
    fn fluid_mass(&mut self, within: Option<([u32; 3], [u32; 3])>, outside: &[LevelBox]) -> Result<f64, String> {
        let client = self.client.clone();
        let cfg = self.cfg;
        let gpu = self.gpu.as_ref().ok_or("LEVEL: missing GPU buffers")?;
        run_kernel("launch_macroscopic_update_mhd_opt(level mass)", || {
            launch_macroscopic_update_mhd_opt(
                &client,
                cfg,
                self.t_flow,
                &gpu.fi,
                &gpu.flags,
                &gpu.rho,
                &gpu.u,
                gpu.f_field.as_ref(),
                &gpu.dummy_f32,
                None,
                None,
                self.mhd,
            );
        })?;
        let rho = HostStaging::read_typed::<f32>(&client, gpu.rho.clone())?;
        let flags = HostStaging::read_typed::<u32>(&client, gpu.flags.clone())?;
        let (nx, ny, nz) = (cfg.nx, cfg.ny, cfg.nz);
        let (lo, hi) = within.unwrap_or(([0, 0, 0], [nx, ny, nz]));
        let mut m = 0.0_f64;
        for z in lo[2]..hi[2] {
            for y in lo[1]..hi[1] {
                for x in lo[0]..hi[0] {
                    let p = [x, y, z];
                    if outside.iter().any(|b| (0..3).all(|a| p[a] >= b.lo[a] && p[a] < b.hi[a])) {
                        continue;
                    }
                    let c = ((z * ny + y) * nx + x) as usize;
                    let bo = flags[c] & MASK_BOUNDARY;
                    if bo == CELL_FLUID || bo == crate::flags::CELL_MOVING {
                        m += f64::from(rho[c]);
                    }
                }
            }
        }
        Ok(m)
    }

    /// `LEVEL STATS`: `LEVELS <n> <mass>` (mass of the composite lattice: coarse cells outside the levels plus
    /// every level's interior mass over `2^D`), then `LEVEL <id> <x0 y0 z0 x1 y1 z1> <fine cells> <mass>`.
    pub fn level_stats_lines(&mut self) -> Result<Vec<String>, String> {
        if !self.started {
            return Err("LEVEL STATS needs START first".to_string());
        }
        let boxes: Vec<LevelBox> = self.levels.iter().map(|l| l.bx).collect();
        let coarse = self.fluid_mass(None, &boxes)?;
        let d = if self.cfg.nz == 1 { 4.0 } else { 8.0 };
        let mut lines = Vec::new();
        let mut total = coarse;
        for (k, lv) in self.levels.iter_mut().enumerate() {
            let ib = lv.ibox;
            let interior = ([ib.hx, ib.hy, ib.hz], [ib.hx + ib.inx, ib.hy + ib.iny, ib.hz + ib.inz]);
            let m = lv.fine.fluid_mass(Some(interior), &[])? / d;
            total += m;
            let removed =
                if lv.n_ring > 0 { HostStaging::read_typed::<f32>(&self.client, lv.mass_acc.clone())?[1] } else { 0.0 };
            let b = lv.bx;
            lines.push(format!(
                "LEVEL {k} {} {} {} {} {} {} {} {m:.9e} {removed:.6e}",
                b.lo[0],
                b.lo[1],
                b.lo[2],
                b.hi[0],
                b.hi[1],
                b.hi[2],
                ib.cells()
            ));
        }
        lines.insert(0, format!("LEVELS {} {total:.9e}", self.levels.len()));
        Ok(lines)
    }
}
