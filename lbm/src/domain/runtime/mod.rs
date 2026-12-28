//! Multi-GPU and intra-GPU `MultiDomainRuntime` orchestration.
//!
//! Coordinates per-subdomain GPU buffer allocation (`SubDomainGpu`), halo finalization,
//! sequential `X -> Y -> Z` DDF and slab exchanges (`HaloExchanger`), deterministic `0..S-1`
//! reductions, moving-solid re-voxelization, thermal shells, scalars/chemistry, IBM, probes,
//! slice/volume stitching, budget, and `SAVE`/`RESTORE` snapshots when `grid.subdomains.len() > 1`.

mod diag;
mod ibm_part;
mod init;
mod io;
mod objects;
mod scalars;
mod step;

use crate::domain::decomp::{DomainGrid, SubDomainSpec};
use crate::domain::exchanger::HaloExchanger;
use crate::host::objects::coords;
use crate::host::save::GpuShadowSnapshot;
use crate::kernels::compressible::CompressibleCfg;
use crate::kernels::core::{CoreLaunchCfg, InteriorBox, MhdCfg};
use crate::kernels::particles::ParticleGpuBuffers;
use cubecl::server::Handle;
use std::collections::BTreeMap;

pub use diag::StepDiagResult;
pub use init::{closed_outer_mask_for, finalize_grid_for_start, required_halo_width};
pub use objects::MovePoolSnapshot;

/// Per-subdomain thermal shell GPU buffers (`TWALL` / `TWALL_FIELD`).
pub struct SubShellGpu {
    pub local_cells: Vec<u32>,
    pub global_cells: Vec<u32>,
    pub cells_handle: Handle,
    pub tw_cells: Option<Handle>,
    pub acc: Handle,
    pub n_cells: u32,
}

/// Per-subdomain volumetric `SOURCE` / `QWALL` GPU buffers.
pub struct SubSourceGpu {
    pub local_cells: Vec<u32>,
    pub cells: Handle,
    pub dm: Option<Handle>,
    pub d_t: Option<Handle>,
    pub n_cells: u32,
    pub cached_global_cells: Vec<u32>,
}

/// Per-subdomain scalar transport GPU buffers.
pub struct SubScalarsGpu {
    pub buf: [Handle; 2],
    pub sid: Handle,
    pub tab: Handle,
    pub tab_len: usize,
    pub mcell: Handle,
    pub d_turb: Option<Handle>,
    pub bcells: Option<Handle>,
    pub bacc: Option<Handle>,
    pub nb: u32,
    pub sources: BTreeMap<i64, SubSourceGpu>,
}

/// Per-subdomain reaction GPU buffers.
pub struct SubReactGpu {
    pub tab: Handle,
    pub tab_len: usize,
    pub acc: Handle,
    pub smax: Handle,
}

/// Per-subdomain IBM marker partition and GPU buffers.
pub struct SubIbmGpu {
    pub nm: u32,
    pub c0_local: [f32; 3],
    pub coord_offset: [f32; 3],
    pub global_indices: Vec<usize>,
    pub local_markers: Vec<f32>,
    pub mk: Handle,
    pub mfn: Handle,
    pub mf: Handle,
    pub ms: Handle,
    pub tot: Handle,
    pub enc_pts: Option<Handle>,
    pub enc_red: Option<Handle>,
    pub enc_groups: u32,
}

/// Per-subdomain object force accumulator (resting or moving).
pub struct SubRestAccumulator {
    pub cells_handle: Handle,
    pub fx_handle: Handle,
    pub fy_handle: Handle,
    pub fz_handle: Handle,
    pub cap: usize,
    pub flat_global_cells: Vec<u32>,
    pub entries: Vec<(u16, usize, usize)>,
    pub total_cells: u32,
}

/// Per-subdomain free-surface VOF GPU buffers (`fs=1`).
pub struct SubFsGpu {
    pub mass: Handle,
    pub phi: Handle,
    pub kappa: Handle,
    pub fs_mark: Handle,
    pub dm_redist: Handle,
    pub metrics_out: Handle,
    pub metrics_groups: u32,
}

/// Per-subdomain Lagrangian particle partition and GPU buffers (`PSEED`).
pub struct SubParticleGpu {
    pub np: u32,
    pub coord_offset: [f32; 3],
    pub orig_indices: Vec<u32>,
    pub buffers: ParticleGpuBuffers,
    pub migrated_flag: Handle,
}

/// Complete GPU state allocated for one Cartesian sub-domain.
pub struct SubDomainGpu {
    pub spec: SubDomainSpec,
    pub ccfg: CoreLaunchCfg,
    pub ibox: InteriorBox,
    pub fi: Handle,
    pub flags: Handle,
    pub rho: Handle,
    pub u: Handle,
    /// Lazily allocated `3 * padded_cells` SoA body-force buffer (`None` when unused).
    pub f_field: Option<Handle>,
    /// Reusable 4-byte zero handle passed as a dummy binding to `#[comptime]`-elided optional inputs.
    pub dummy_f32: Handle,
    pub max_u_buf: Handle,
    pub trange_buf: Handle,
    pub mhd_mean_buf: Handle,
    pub vf_cells: Option<Handle>,
    pub vf_df: Option<Handle>,
    pub vf_cap: usize,
    pub probe_cells: Option<Handle>,
    pub probe_out: Option<Handle>,
    pub probe_cap_n: usize,
    pub probe_cap_stride: usize,
    pub gi: Option<Handle>,
    pub t_buf: Option<Handle>,
    pub t_frozen: Option<Handle>,
    pub comp_e: Option<Handle>,
    pub comp_ss: Option<Handle>,
    pub comp_rho_tmp: Option<Handle>,
    pub comp_u_tmp: Option<Handle>,
    pub comp_t_tmp: Option<Handle>,
    pub comp_e_tmp: Option<Handle>,
    pub comp_face_bc: Option<Handle>,
    pub comp_extrema_buf: Option<Handle>,
    pub fs: Option<SubFsGpu>,
    pub shells: BTreeMap<u16, SubShellGpu>,
    pub sc: Option<SubScalarsGpu>,
    pub ch: Option<SubReactGpu>,
    pub ibms: BTreeMap<(i32, [i32; 3]), SubIbmGpu>,
    pub particles: BTreeMap<u16, SubParticleGpu>,
    pub dep_grids: BTreeMap<u16, Handle>,
    pub rest_acc: Option<SubRestAccumulator>,
    pub mov_acc: Option<SubRestAccumulator>,
    pub porous_tab: Option<Handle>,
    pub porous_len: usize,
    pub omega_t_frozen: Option<Handle>,
    /// Packed curved-wall links owned by this sub-domain (`4 * ibb_link_count` `u32` words,
    /// padded local indices; see `curved_wall_ibb_kernel`).
    pub ibb_links: Option<Handle>,
    pub ibb_link_count: u32,
    /// Curved-wall mass correction of this sub-domain's links (closed or periodic boxes); the net mass change is
    /// summed over all sub-domains and shared over all their link nodes.
    pub ibb_fix: Option<crate::kernels::voxel::IbbMassFix>,
}

/// Saved IBM partition metadata and force history for one `(id, ws)` entry (`SAVE`/`RESTORE`).
#[derive(Clone, Debug)]
pub struct SavedSubIbm {
    pub nm: u32,
    pub c0_local: [f32; 3],
    pub coord_offset: [f32; 3],
    pub global_indices: Vec<usize>,
    pub local_markers: Vec<f32>,
    pub mf: Vec<f32>,
}

/// Saved Lagrangian particle partition state for one `id` (`SAVE`/`RESTORE`).
#[derive(Clone, Debug)]
pub struct SavedSubParticles {
    pub np: u32,
    pub coord_offset: [f32; 3],
    pub orig_indices: Vec<u32>,
    pub pv: Vec<f32>,
    pub old_fj: Vec<f32>,
    pub active: Vec<u32>,
}

/// Captured checkpoint snapshot for one sub-domain (`SAVE`/`RESTORE`).
#[derive(Clone, Debug)]
pub struct SubSavedBuffers {
    pub snapshot: GpuShadowSnapshot,
    pub ibms: BTreeMap<(i32, [i32; 3]), SavedSubIbm>,
    pub particles: BTreeMap<u16, SavedSubParticles>,
}

/// Multi-GPU and intra-GPU runtime orchestrating `S > 1` Cartesian sub-domains.
pub struct MultiDomainRuntime {
    pub grid: DomainGrid,
    pub split_mask: u32,
    pub exchanger: HaloExchanger,
    pub subs: Vec<SubDomainGpu>,
    /// Global probe indices sampled (fully or in part) by each sub-domain, in its probe buffer order.
    pub probe_routing: Vec<Vec<usize>>,
    pub saved_subs: Option<Vec<SubSavedBuffers>>,
    pub migrated_ibm: BTreeMap<i32, (Vec<f32>, [f64; 6])>,
    pub mhd: MhdCfg,
    pub comp: CompressibleCfg,
    /// Interpolated bounce-back active: links uploaded, and object forces evaluated per owned link.
    pub ibb_on: bool,
}

#[inline]
pub fn pad_local_idx(spec: &SubDomainSpec, lx: u32, ly: u32, lz: u32) -> u32 {
    (lz * spec.padded[1] + ly) * spec.padded[0] + lx
}

fn for_each_interior_local(spec: &SubDomainSpec, mut f: impl FnMut(usize)) {
    let px = spec.padded[0] as usize;
    let pxy = px * (spec.padded[1] as usize);
    for z in spec.halo[2]..(spec.halo[2] + spec.interior[2]) {
        let z_off = (z as usize) * pxy;
        for y in spec.halo[1]..(spec.halo[1] + spec.interior[1]) {
            let y_off = z_off + (y as usize) * px;
            for x in spec.halo[0]..(spec.halo[0] + spec.interior[0]) {
                f(y_off + (x as usize));
            }
        }
    }
}

fn extract_interior_slice<T: Copy>(
    global: &[T],
    g_dims: [u32; 3],
    spec: &SubDomainSpec,
    comps: usize,
    fill: T,
) -> Vec<T> {
    let n_glob = (g_dims[0] as usize) * (g_dims[1] as usize) * (g_dims[2] as usize);
    let n_pad = spec.padded_cells() as usize;
    let mut out = vec![fill; comps * n_pad];
    let gx_s = g_dims[0] as usize;
    let gxy = gx_s * (g_dims[1] as usize);
    let px_s = spec.padded[0] as usize;
    let pxy = px_s * (spec.padded[1] as usize);

    for k in 0..comps {
        let g_base = k * n_glob;
        let p_base = k * n_pad;
        for iz in 0..spec.interior[2] {
            let gz = (spec.origin[2] + iz) as usize;
            let lz = (spec.halo[2] + iz) as usize;
            for iy in 0..spec.interior[1] {
                let gy = (spec.origin[1] + iy) as usize;
                let ly = (spec.halo[1] + iy) as usize;
                let g_row = g_base + gz * gxy + gy * gx_s + (spec.origin[0] as usize);
                let l_row = p_base + lz * pxy + ly * px_s + (spec.halo[0] as usize);
                let w = spec.interior[0] as usize;
                out[l_row..l_row + w].copy_from_slice(&global[g_row..g_row + w]);
            }
        }
    }
    out
}

fn scatter_interior_into<T: Copy>(
    padded_src: &[T],
    spec: &SubDomainSpec,
    dst_global: &mut [T],
    g_dims: [u32; 3],
    comps: usize,
) {
    let n_glob = (g_dims[0] as usize) * (g_dims[1] as usize) * (g_dims[2] as usize);
    let n_pad = spec.padded_cells() as usize;
    let gx_s = g_dims[0] as usize;
    let gxy = gx_s * (g_dims[1] as usize);
    let px_s = spec.padded[0] as usize;
    let pxy = px_s * (spec.padded[1] as usize);

    for k in 0..comps {
        let g_base = k * n_glob;
        let p_base = k * n_pad;
        for iz in 0..spec.interior[2] {
            let gz = (spec.origin[2] + iz) as usize;
            let lz = (spec.halo[2] + iz) as usize;
            for iy in 0..spec.interior[1] {
                let gy = (spec.origin[1] + iy) as usize;
                let ly = (spec.halo[1] + iy) as usize;
                let g_row = g_base + gz * gxy + gy * gx_s + (spec.origin[0] as usize);
                let l_row = p_base + lz * pxy + ly * px_s + (spec.halo[0] as usize);
                let w = spec.interior[0] as usize;
                dst_global[g_row..g_row + w].copy_from_slice(&padded_src[l_row..l_row + w]);
            }
        }
    }
}

pub fn group_global_cells_by_sub(grid: &DomainGrid, global_cells: &[u32]) -> Vec<Vec<(usize, u32, u32)>> {
    let mut out = vec![Vec::new(); grid.subdomains.len()];
    for (k, &gc) in global_cells.iter().enumerate() {
        let (gx, gy, gz) = coords(gc, grid.global[0], grid.global[1]);
        let (sid, lx, ly, lz) = grid.global_to_owner(gx, gy, gz);
        let lc = pad_local_idx(&grid.subdomains[sid], lx, ly, lz);
        out[sid].push((k, gc, lc));
    }
    out
}

/// Returns `(sid, padded_local_idx)` for every sub-domain whose interior + 1-cell halo
/// `[hx - 1 ..= hx + inx]` contains global cell `(gx, gy, gz)` (wrapping periodic split axes).
fn global_to_interior_and_halo1_subs(grid: &DomainGrid, gx: u32, gy: u32, gz: u32) -> Vec<(usize, u32)> {
    let axis_coord = |g_coord: u32, g_len: u32, split: u32, orig: u32, int: u32, halo: u32| -> Option<u32> {
        if split <= 1 {
            return Some(g_coord);
        }
        let gl = g_len as i32;
        for sh in [0_i32, -gl, gl] {
            let rel = (g_coord as i32) + sh - (orig as i32);
            if rel >= -1 && rel <= (int as i32) {
                return Some((rel + (halo as i32)) as u32);
            }
        }
        None
    };
    let mut out = Vec::with_capacity(4);
    for sub in &grid.subdomains {
        let Some(lx) = axis_coord(gx, grid.global[0], grid.split[0], sub.origin[0], sub.interior[0], sub.halo[0])
        else {
            continue;
        };
        let Some(ly) = axis_coord(gy, grid.global[1], grid.split[1], sub.origin[1], sub.interior[1], sub.halo[1])
        else {
            continue;
        };
        let Some(lz) = axis_coord(gz, grid.global[2], grid.split[2], sub.origin[2], sub.interior[2], sub.halo[2])
        else {
            continue;
        };
        out.push((sub.sid, pad_local_idx(sub, lx, ly, lz)));
    }
    out
}
