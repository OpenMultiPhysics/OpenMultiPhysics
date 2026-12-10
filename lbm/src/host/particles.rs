//! Lagrangian particle (`PSEED`, `PREMOVE`, `PART`, `SAVE`/`RESTORE`) host state,
//! command parsing, binary checkpoint serialization, and deterministic Cartesian
//! sub-domain partitioning/re-binning (`lbm/PROTOCOL.md`).

use std::collections::BTreeMap;

use crate::domain::decomp::{DomainGrid, SubDomainSpec};
use crate::host::engine::{FaceConfig, FaceType};
use crate::host::save::SavedParticleSet;
use crate::kernels::particles::{DepKernelCfg, PART_OLD_FJ_STRIDE, PART_PV_STRIDE};

pub const MAX_PARTICLE_ID: i64 = 255;
pub const MAX_PARTICLE_COUNT: i64 = 100_000_000;
pub const DEFAULT_PARTICLE_DIAMETER: f32 = 0.25;
pub const DEFAULT_PARTICLE_RESTITUTION: f32 = 1.0;
pub const DEFAULT_PARTICLE_STRIDE: u32 = 1;
pub const PARTICLE_SAVE_RECORD_BYTES: usize = 52; // pv(6 f32) + old_fj(6 f32) + active(1 u32)

/// Particle advection/coupling mode for `PSEED`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParticleMode {
    Passive,
    Coupled,
}

impl ParticleMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "passive" => Ok(Self::Passive),
            "coupled" => Ok(Self::Coupled),
            other => Err(format!(
                "PSEED: invalid mode '{other}' (expected passive or coupled)"
            )),
        }
    }

    #[inline]
    pub const fn is_coupled(self) -> bool {
        matches!(self, Self::Coupled)
    }
}

/// Parsed `PSEED` header command prior to binary `[x, y, z]` payload ingestion.
#[derive(Clone, Debug, PartialEq)]
pub struct PseedCommand {
    pub id: u16,
    pub n: u32,
    pub mode: ParticleMode,
    pub rho_p: f32,
    pub d: f32,
    pub v0: [f32; 3],
    pub e: f32,
    pub stride: u32,
}

/// Outcome of applying a `PSEED` update on `ParticlesState`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParticleUpdateAction {
    Removed { id: u16 },
    Upserted { id: u16 },
}

/// Per-particle-set host mirror in global coordinates `[0..Nx) x [0..Ny) x [0..Nz)`,
/// indexed deterministically by original particle index `0..n`.
#[derive(Clone, Debug)]
pub struct ParticleSet {
    pub id: u16,
    pub n: u32,
    pub mode: ParticleMode,
    pub rho_p: f32,
    pub d: f32,
    pub v0: [f32; 3],
    pub e: f32,
    pub stride: u32,
    pub pv: Vec<f32>,
    pub old_fj: Vec<f32>,
    pub active: Vec<u32>,
    pub allocated: bool,
}

impl ParticleSet {
    /// Emits `PART` report data ordered by ascending original particle index, applying `stride`
    /// decimation and skipping `active[i] == 0` exited particles.
    pub fn build_part_report(&self) -> StepPartReport {
        let stride = self.stride.max(1) as usize;
        let mut data = Vec::new();
        for i in (0..(self.n as usize)).step_by(stride) {
            if self.active.get(i).copied().unwrap_or(0) != 0 {
                let b = i * PART_PV_STRIDE;
                data.extend_from_slice(&self.pv[b..b + PART_PV_STRIDE]);
            }
        }
        let n_out = data.len() / PART_PV_STRIDE;
        StepPartReport {
            id: self.id,
            n_out,
            stride: stride as u32,
            data,
        }
    }

    /// Serializes this set into `SavedParticleSet` matching `lbm/src/host/save.rs`.
    pub fn to_saved_set(&self) -> SavedParticleSet {
        let count = self.n as usize;
        let mut payload_bytes = Vec::with_capacity(count * PARTICLE_SAVE_RECORD_BYTES);
        for &v in &self.pv {
            payload_bytes.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.old_fj {
            payload_bytes.extend_from_slice(&v.to_le_bytes());
        }
        for &a in &self.active {
            payload_bytes.extend_from_slice(&a.to_le_bytes());
        }
        SavedParticleSet {
            id: self.id,
            count: self.n,
            coupled: self.mode.is_coupled(),
            rho_p: self.rho_p,
            diameter: self.d,
            restitution: self.e,
            stride: self.stride.max(1),
            payload_bytes,
        }
    }

    /// Validates parity and restores `(pv, old_fj, active)` + parameters from `SavedParticleSet`.
    pub fn restore_from_saved(&mut self, saved: &SavedParticleSet) -> Result<(), String> {
        if saved.id != self.id || saved.count != self.n {
            return Err(format!(
                "RESTORE: particle set {} changed since the SAVE",
                self.id
            ));
        }
        let expected_len = (saved.count as usize) * PARTICLE_SAVE_RECORD_BYTES;
        if saved.payload_bytes.len() != expected_len {
            return Err(format!(
                "RESTORE: particle set {} payload length mismatch (expected {expected_len}, got {})",
                self.id,
                saved.payload_bytes.len()
            ));
        }
        let n = saved.count as usize;
        let pv_bytes = n * PART_PV_STRIDE * 4;
        let fj_bytes = n * PART_OLD_FJ_STRIDE * 4;
        let mut pv = Vec::with_capacity(n * PART_PV_STRIDE);
        for chunk in saved.payload_bytes[..pv_bytes].chunks_exact(4) {
            pv.push(f32::from_le_bytes(chunk.try_into().unwrap()));
        }
        let mut old_fj = Vec::with_capacity(n * PART_OLD_FJ_STRIDE);
        for chunk in saved.payload_bytes[pv_bytes..pv_bytes + fj_bytes].chunks_exact(4) {
            old_fj.push(f32::from_le_bytes(chunk.try_into().unwrap()));
        }
        let mut active = Vec::with_capacity(n);
        for chunk in saved.payload_bytes[pv_bytes + fj_bytes..].chunks_exact(4) {
            active.push(u32::from_le_bytes(chunk.try_into().unwrap()));
        }

        self.mode = if saved.coupled {
            ParticleMode::Coupled
        } else {
            ParticleMode::Passive
        };
        self.rho_p = saved.rho_p;
        self.d = saved.diameter;
        self.e = saved.restitution;
        self.stride = saved.stride.max(1);
        self.pv = pv;
        self.old_fj = old_fj;
        self.active = active;
        Ok(())
    }
}

/// Collection of active Lagrangian particle sets (`id` in `0..=255`).
#[derive(Clone, Debug, Default)]
pub struct ParticlesState {
    pub sets: BTreeMap<u16, ParticleSet>,
    pub dep_fields: BTreeMap<u16, DepFieldCfg>,
}

/// Host dielectrophoresis (`DEP_FIELD`) configuration for one particle set (`id`).
///
/// Pre-multiplies `alpha * grad` in `f64` and normalizes spatial grids so tiny
/// Clausius–Mossotti prefactors paired with large `\nabla|\mathbf{E}|^2` never underflow `f32`.
#[derive(Clone, Debug, PartialEq)]
pub struct DepFieldCfg {
    pub enabled: bool,
    pub alpha: f64,
    pub uniform_grad: [f64; 3],
    pub f_uniform: [f32; 3],
    pub grid_dims: [u32; 3],
    /// Normalized gradient field `grad / g_max` in SoA `[gx, gy, gz]`.
    pub grid_norm: Option<Vec<f32>>,
    /// Pre-multiplied `f32` scale `alpha * g_max` applied to `grid_norm`.
    pub alpha_scale: f32,
}

impl Default for DepFieldCfg {
    fn default() -> Self {
        Self {
            enabled: false,
            alpha: 0.0,
            uniform_grad: [0.0; 3],
            f_uniform: [0.0; 3],
            grid_dims: [1, 1, 1],
            grid_norm: None,
            alpha_scale: 0.0,
        }
    }
}

impl DepFieldCfg {
    /// Builds a normalized/pre-multiplied GPU-ready configuration from a parsed `DEP_FIELD` command.
    pub fn from_command(
        cmd: &DepFieldCommand,
        payload_grid: Option<Vec<f32>>,
        nz: u32,
    ) -> Result<Self, String> {
        let is_2d = nz == 1;
        match cmd.spec {
            DepFieldSpec::Off => Ok(Self::default()),
            DepFieldSpec::Uniform(g) => {
                let gz = if is_2d { 0.0 } else { g[2] };
                let fx = (cmd.alpha * g[0]) as f32;
                let fy = (cmd.alpha * g[1]) as f32;
                let fz = (cmd.alpha * gz) as f32;
                if !(fx.is_finite() && fy.is_finite() && fz.is_finite()) {
                    return Err("DEP_FIELD: force product underflows/overflows f32".to_string());
                }
                let enabled = cmd.alpha != 0.0 && (fx != 0.0 || fy != 0.0 || fz != 0.0);
                Ok(Self {
                    enabled,
                    alpha: cmd.alpha,
                    uniform_grad: [g[0], g[1], gz],
                    f_uniform: [fx, fy, fz],
                    grid_dims: [1, 1, 1],
                    grid_norm: None,
                    alpha_scale: 0.0,
                })
            }
            DepFieldSpec::Grid { dims } => {
                let Some(raw) = payload_grid else {
                    return Err("DEP_FIELD: grid mode missing binary payload".to_string());
                };
                let n_cells = (dims[0] as usize)
                    .checked_mul(dims[1] as usize)
                    .and_then(|v| v.checked_mul(dims[2] as usize))
                    .ok_or_else(|| "DEP_FIELD: grid dimensions overflow".to_string())?;
                let expected = n_cells
                    .checked_mul(3)
                    .ok_or_else(|| "DEP_FIELD: grid float count overflow".to_string())?;
                if raw.len() != expected {
                    return Err(format!(
                        "DEP_FIELD: expected {expected} grid floats, got {}",
                        raw.len()
                    ));
                }
                for (idx, &v) in raw.iter().enumerate() {
                    if !v.is_finite() {
                        return Err(format!("DEP_FIELD: non-finite grid gradient at index {idx}"));
                    }
                }
                let mut g_max = 0.0_f64;
                for (idx, &v) in raw.iter().enumerate() {
                    if is_2d && idx >= 2 * n_cells {
                        continue;
                    }
                    g_max = g_max.max((v as f64).abs());
                }
                if g_max == 0.0 || cmd.alpha == 0.0 {
                    return Ok(Self::default());
                }
                let alpha_scale_f64 = cmd.alpha * g_max;
                let alpha_scale = alpha_scale_f64 as f32;
                if !alpha_scale.is_finite() || alpha_scale == 0.0 {
                    return Err("DEP_FIELD: grid scale product underflows/overflows f32".to_string());
                }
                let inv_g = 1.0_f64 / g_max;
                let mut grid_norm = vec![0.0_f32; expected];
                let copy_len = if is_2d { 2 * n_cells } else { expected };
                for i in 0..copy_len {
                    grid_norm[i] = ((raw[i] as f64) * inv_g) as f32;
                }
                Ok(Self {
                    enabled: true,
                    alpha: cmd.alpha,
                    uniform_grad: [0.0; 3],
                    f_uniform: [0.0; 3],
                    grid_dims: dims,
                    grid_norm: Some(grid_norm),
                    alpha_scale,
                })
            }
        }
    }

    #[inline]
    pub fn to_kernel_cfg(&self, coord_offset: [f32; 3], global_dims: [u32; 3]) -> DepKernelCfg {
        DepKernelCfg {
            enabled: self.enabled,
            has_grid: self.enabled && self.grid_norm.is_some(),
            f_uniform: self.f_uniform,
            alpha_scale: self.alpha_scale,
            grid_dims: self.grid_dims,
            coord_offset,
            global_dims,
        }
    }
}

/// Spatial distribution mode of a `DEP_FIELD` command.
#[derive(Clone, Debug, PartialEq)]
pub enum DepFieldSpec {
    Off,
    Uniform([f64; 3]),
    Grid { dims: [u32; 3] },
}

/// Parsed `DEP_FIELD` protocol header prior to optional binary spatial payload.
#[derive(Clone, Debug, PartialEq)]
pub struct DepFieldCommand {
    pub id: u16,
    pub alpha: f64,
    pub spec: DepFieldSpec,
}

impl ParticlesState {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.sets.is_empty()
    }

    #[inline]
    pub fn any_coupled(&self) -> bool {
        self.sets.values().any(|s| s.mode.is_coupled())
    }

    /// Inserts, replaces, or removes (`cmd.n == 0`) particle set `cmd.id`.
    /// In 2D (`nz == 1`), clamps initial `z` to `0.5` and zeroes `vz`.
    pub fn upsert(
        &mut self,
        cmd: &PseedCommand,
        payload_xyz: Vec<f32>,
        nz: u32,
        fs: bool,
    ) -> Result<ParticleUpdateAction, String> {
        if fs && cmd.mode.is_coupled() {
            return Err(
                "PSEED: two-way coupled particles are not supported with free surface (fs=1); use passive"
                    .to_string(),
            );
        }
        if cmd.n == 0 {
            self.sets.remove(&cmd.id);
            self.dep_fields.remove(&cmd.id);
            return Ok(ParticleUpdateAction::Removed { id: cmd.id });
        }
        let n = cmd.n as usize;
        if payload_xyz.len() != n * 3 {
            return Err(format!(
                "PSEED: expected {} coordinate floats, got {}",
                n * 3,
                payload_xyz.len()
            ));
        }
        for (i, &val) in payload_xyz.iter().enumerate() {
            if !val.is_finite() {
                let comp = ["x", "y", "z"][i % 3];
                return Err(format!(
                    "PSEED: non-finite coordinate (set {}, particle {} of {n}, {comp})",
                    cmd.id,
                    i / 3
                ));
            }
        }

        let is_2d = nz == 1;
        let mut pv = Vec::with_capacity(n * PART_PV_STRIDE);
        let init_v = match cmd.mode {
            ParticleMode::Passive => [0.0_f32; 3],
            ParticleMode::Coupled => [
                cmd.v0[0],
                cmd.v0[1],
                if is_2d { 0.0_f32 } else { cmd.v0[2] },
            ],
        };
        for p in payload_xyz.chunks_exact(3) {
            pv.push(p[0]);
            pv.push(p[1]);
            pv.push(if is_2d { 0.5_f32 } else { p[2] });
            pv.push(init_v[0]);
            pv.push(init_v[1]);
            pv.push(init_v[2]);
        }

        let set = ParticleSet {
            id: cmd.id,
            n: cmd.n,
            mode: cmd.mode,
            rho_p: cmd.rho_p,
            d: cmd.d,
            v0: init_v,
            e: cmd.e,
            stride: cmd.stride.max(1),
            pv,
            old_fj: vec![0.0_f32; n * PART_OLD_FJ_STRIDE],
            active: vec![1_u32; n],
            allocated: false,
        };
        self.sets.insert(cmd.id, set);
        Ok(ParticleUpdateAction::Upserted { id: cmd.id })
    }

    /// Removes particle set `id`, returning `ERR` if `id` is unknown (`PREMOVE id`).
    pub fn remove(&mut self, id: u16) -> Result<ParticleSet, String> {
        self.dep_fields.remove(&id);
        self.sets
            .remove(&id)
            .ok_or_else(|| format!("PREMOVE: unknown particle set {id}"))
    }

    /// Sets or clears dielectrophoresis field for particle set `id` (`DEP_FIELD`).
    pub fn set_dep_field(
        &mut self,
        cmd: &DepFieldCommand,
        payload_grid: Option<Vec<f32>>,
        nz: u32,
    ) -> Result<DepFieldCfg, String> {
        let cfg = DepFieldCfg::from_command(cmd, payload_grid, nz)?;
        if cfg.enabled {
            self.dep_fields.insert(cmd.id, cfg.clone());
        } else {
            self.dep_fields.remove(&cmd.id);
        }
        Ok(cfg)
    }

    /// Builds deterministic `@@OMP PART` reports for all active sets ordered by ascending set `id`.
    pub fn build_step_reports(&self) -> Vec<StepPartReport> {
        self.sets.values().map(ParticleSet::build_part_report).collect()
    }

    /// Captures snapshots for all active sets for `SAVE`.
    pub fn capture_saved_map(&self) -> BTreeMap<u16, SavedParticleSet> {
        self.sets
            .iter()
            .map(|(&id, s)| (id, s.to_saved_set()))
            .collect()
    }

    /// Restores all sets from `SavedParticleSet` snapshots after `SavedState::validate_restore_parity`.
    pub fn restore_from_saved_map(
        &mut self,
        saved: &BTreeMap<u16, SavedParticleSet>,
    ) -> Result<(), String> {
        if saved.len() != self.sets.len() {
            return Err("RESTORE: particle set count changed since the SAVE".to_string());
        }
        for (&id, sp) in saved {
            let set = self
                .sets
                .get_mut(&id)
                .ok_or_else(|| format!("RESTORE: particle set {id} changed since the SAVE"))?;
            set.restore_from_saved(sp)?;
        }
        Ok(())
    }
}

/// Per-set particle report emitted after `STEP` (`@@OMP PART <id> <n_out> <bytes> [<stride>]`).
#[derive(Clone, Debug, PartialEq)]
pub struct StepPartReport {
    pub id: u16,
    pub n_out: usize,
    pub stride: u32,
    pub data: Vec<f32>,
}

/// Parses `PSEED id n mode rho_p [d=<diam> vx=<vx> vy=<vy> vz=<vz> e=<rest> stride=<k>]`.
/// Validates id (`0..=255`), count (`0..=100_000_000`), mode (`passive` | `coupled`),
/// free-surface compatibility, positive `rho_p` and `d`, finite velocities, `e in [0, 1]`,
/// and `stride >= 1`.
pub fn parse_pseed(tokens: &[&str], fs: bool) -> Result<PseedCommand, String> {
    if tokens.len() < 3 {
        return Err(
            "PSEED: expected PSEED id n mode rho_p [d= vx= vy= vz= e= stride=]".to_string(),
        );
    }
    let id_i64 = tokens[1]
        .parse::<i64>()
        .map_err(|_| format!("PSEED: bad id {}", tokens[1]))?;
    if !(0..=MAX_PARTICLE_ID).contains(&id_i64) {
        return Err(format!("PSEED: id must be 0 ... {MAX_PARTICLE_ID}"));
    }
    let id = id_i64 as u16;

    let n_i64 = tokens[2]
        .parse::<i64>()
        .map_err(|_| format!("PSEED: bad count {}", tokens[2]))?;
    if !(0..=MAX_PARTICLE_COUNT).contains(&n_i64) {
        return Err(format!("PSEED: bad count {}", tokens[2]));
    }
    let n = n_i64 as u32;

    if tokens.len() == 3 && n == 0 {
        return Ok(PseedCommand {
            id,
            n: 0,
            mode: ParticleMode::Passive,
            rho_p: 1.0,
            d: DEFAULT_PARTICLE_DIAMETER,
            v0: [0.0; 3],
            e: DEFAULT_PARTICLE_RESTITUTION,
            stride: DEFAULT_PARTICLE_STRIDE,
        });
    }

    if tokens.len() < 5 {
        return Err(
            "PSEED: expected PSEED id n mode rho_p [d= vx= vy= vz= e= stride=]".to_string(),
        );
    }
    let mode = ParticleMode::parse(tokens[3])?;
    if fs && mode.is_coupled() {
        return Err(
            "PSEED: two-way coupled particles are not supported with free surface (fs=1); use passive"
                .to_string(),
        );
    }
    let rho_p = tokens[4]
        .parse::<f32>()
        .map_err(|_| format!("PSEED: bad rho_p {}", tokens[4]))?;
    if !rho_p.is_finite() || rho_p <= 0.0 {
        return Err("PSEED: rho_p must be finite and > 0".to_string());
    }

    let mut d = DEFAULT_PARTICLE_DIAMETER;
    let mut v0 = [0.0_f32; 3];
    let mut e = DEFAULT_PARTICLE_RESTITUTION;
    let mut stride = DEFAULT_PARTICLE_STRIDE;

    for tok in &tokens[5..] {
        let Some((key, val)) = tok.split_once('=') else {
            return Err(format!("PSEED: expected key=value option, got '{tok}'"));
        };
        match key {
            "d" => {
                d = val
                    .parse::<f32>()
                    .map_err(|_| format!("PSEED: bad diameter '{val}'"))?;
                if !d.is_finite() || d <= 0.0 {
                    return Err("PSEED: d must be finite and > 0".to_string());
                }
            }
            "vx" => {
                v0[0] = val
                    .parse::<f32>()
                    .map_err(|_| format!("PSEED: bad vx '{val}'"))?;
                if !v0[0].is_finite() {
                    return Err("PSEED: vx must be finite".to_string());
                }
            }
            "vy" => {
                v0[1] = val
                    .parse::<f32>()
                    .map_err(|_| format!("PSEED: bad vy '{val}'"))?;
                if !v0[1].is_finite() {
                    return Err("PSEED: vy must be finite".to_string());
                }
            }
            "vz" => {
                v0[2] = val
                    .parse::<f32>()
                    .map_err(|_| format!("PSEED: bad vz '{val}'"))?;
                if !v0[2].is_finite() {
                    return Err("PSEED: vz must be finite".to_string());
                }
            }
            "e" => {
                e = val
                    .parse::<f32>()
                    .map_err(|_| format!("PSEED: bad restitution '{val}'"))?;
                if !e.is_finite() || !(0.0..=1.0).contains(&e) {
                    return Err("PSEED: e must be in [0, 1]".to_string());
                }
            }
            "stride" => {
                let s = val
                    .parse::<i64>()
                    .map_err(|_| format!("PSEED: bad stride '{val}'"))?;
                if s < 1 || s > i64::from(u32::MAX) {
                    return Err("PSEED: stride must be >= 1".to_string());
                }
                stride = s as u32;
            }
            _ => return Err(format!("PSEED: unknown option '{key}'")),
        }
    }

    Ok(PseedCommand {
        id,
        n,
        mode,
        rho_p,
        d,
        v0,
        e,
        stride,
    })
}

/// Parses `PREMOVE id`.
pub fn parse_premove(tokens: &[&str]) -> Result<u16, String> {
    if tokens.len() != 2 {
        return Err("PREMOVE: expected PREMOVE id".to_string());
    }
    let id_i64 = tokens[1]
        .parse::<i64>()
        .map_err(|_| format!("PREMOVE: bad id {}", tokens[1]))?;
    if !(0..=MAX_PARTICLE_ID).contains(&id_i64) {
        return Err(format!("PREMOVE: id must be 0 ... {MAX_PARTICLE_ID}"));
    }
    Ok(id_i64 as u16)
}

/// Parses `DEP_FIELD id off` or `DEP_FIELD id alpha uniform gx gy gz` or `DEP_FIELD id alpha grid nxg nyg nzg`.
pub fn parse_dep_field(tokens: &[&str]) -> Result<DepFieldCommand, String> {
    if tokens.len() < 3 {
        return Err(
            "DEP_FIELD: expected DEP_FIELD id <off | alpha uniform gx gy gz | alpha grid nxg nyg nzg>"
                .to_string(),
        );
    }
    let id_i64 = tokens[1]
        .parse::<i64>()
        .map_err(|_| format!("DEP_FIELD: bad id {}", tokens[1]))?;
    if !(0..=MAX_PARTICLE_ID).contains(&id_i64) {
        return Err(format!("DEP_FIELD: id must be 0 ... {MAX_PARTICLE_ID}"));
    }
    let id = id_i64 as u16;
    if tokens[2] == "off" {
        if tokens.len() != 3 {
            return Err("DEP_FIELD: 'off' takes no extra arguments".to_string());
        }
        return Ok(DepFieldCommand {
            id,
            alpha: 0.0,
            spec: DepFieldSpec::Off,
        });
    }
    let alpha = tokens[2]
        .parse::<f64>()
        .map_err(|_| format!("DEP_FIELD: bad alpha {}", tokens[2]))?;
    if !alpha.is_finite() {
        return Err("DEP_FIELD: alpha must be finite".to_string());
    }
    if tokens.len() < 4 {
        return Err("DEP_FIELD: expected 'uniform' or 'grid' after alpha".to_string());
    }
    match tokens[3] {
        "uniform" => {
            if tokens.len() != 7 {
                return Err("DEP_FIELD uniform expects: DEP_FIELD id alpha uniform gx gy gz".to_string());
            }
            let gx = tokens[4]
                .parse::<f64>()
                .map_err(|_| format!("DEP_FIELD: bad gx {}", tokens[4]))?;
            let gy = tokens[5]
                .parse::<f64>()
                .map_err(|_| format!("DEP_FIELD: bad gy {}", tokens[5]))?;
            let gz = tokens[6]
                .parse::<f64>()
                .map_err(|_| format!("DEP_FIELD: bad gz {}", tokens[6]))?;
            if !(gx.is_finite() && gy.is_finite() && gz.is_finite()) {
                return Err("DEP_FIELD: gradient components must be finite".to_string());
            }
            Ok(DepFieldCommand {
                id,
                alpha,
                spec: DepFieldSpec::Uniform([gx, gy, gz]),
            })
        }
        "grid" => {
            if tokens.len() != 7 {
                return Err("DEP_FIELD grid expects: DEP_FIELD id alpha grid nxg nyg nzg".to_string());
            }
            let mut dims = [0_u32; 3];
            for (k, tok) in tokens[4..7].iter().enumerate() {
                let d = tok
                    .parse::<i64>()
                    .map_err(|_| format!("DEP_FIELD: bad grid dimension '{tok}'"))?;
                if d < 1 || d > 4096 {
                    return Err(format!("DEP_FIELD: grid dimension must be in 1..=4096, got {d}"));
                }
                dims[k] = d as u32;
            }
            let n_cells = (dims[0] as usize)
                .checked_mul(dims[1] as usize)
                .and_then(|v| v.checked_mul(dims[2] as usize))
                .ok_or_else(|| "DEP_FIELD: grid dimensions overflow".to_string())?;
            if n_cells > 64_000_000 {
                return Err("DEP_FIELD: grid exceeds 64M voxels".to_string());
            }
            Ok(DepFieldCommand {
                id,
                alpha,
                spec: DepFieldSpec::Grid { dims },
            })
        }
        other => Err(format!(
            "DEP_FIELD: unknown mode '{other}' (expected uniform, grid, or off)"
        )),
    }
}

/// Returns bitmask of periodic global faces (`bit 0 = X`, `bit 1 = Y`, `bit 2 = Z`).
#[inline]
pub fn periodic_mask_for(faces: &[FaceConfig; 6]) -> u32 {
    (u32::from(faces[0].kind == FaceType::Periodic))
        | (u32::from(faces[2].kind == FaceType::Periodic) << 1)
        | (u32::from(faces[4].kind == FaceType::Periodic) << 2)
}

/// Returns local-minus-global coordinate offset `[ox, oy, oz]` for `sub` (`local = global + offset`
/// along split axes, `0.0` along unsplit axes).
#[inline]
pub fn subdomain_coord_offset(grid: &DomainGrid, sub: &SubDomainSpec) -> [f32; 3] {
    let mut off = [0.0_f32; 3];
    for ax in 0..3 {
        if grid.split[ax] > 1 {
            off[ax] = (sub.halo[ax] as f32) - (sub.origin[ax] as f32);
        }
    }
    off
}

#[inline]
fn wrap_float_host(x: f32, len: f32) -> f32 {
    let mut r = x.rem_euclid(len);
    if r >= len {
        r = 0.0_f32;
    }
    r
}

/// Per-subdomain particle partition bin ordered deterministically by `orig_indices`.
#[derive(Clone, Debug)]
pub struct ParticleSubBin {
    pub coord_offset: [f32; 3],
    pub orig_indices: Vec<u32>,
    pub pv: Vec<f32>,
    pub old_fj: Vec<f32>,
    pub active: Vec<u32>,
}

/// Partitions global particle set `set` into per-subdomain local-coordinate bins while
/// preserving each particle's deterministic original index (`orig_indices`).
pub fn partition_particles(
    grid: &DomainGrid,
    faces: &[FaceConfig; 6],
    set: &ParticleSet,
) -> Vec<ParticleSubBin> {
    let periodic = [
        faces[0].kind == FaceType::Periodic,
        faces[2].kind == FaceType::Periodic,
        faces[4].kind == FaceType::Periodic,
    ];
    let mut bins: Vec<ParticleSubBin> = grid
        .subdomains
        .iter()
        .map(|sub| ParticleSubBin {
            coord_offset: subdomain_coord_offset(grid, sub),
            orig_indices: Vec::new(),
            pv: Vec::new(),
            old_fj: Vec::new(),
            active: Vec::new(),
        })
        .collect();

    for orig_idx in 0..(set.n as usize) {
        let pvb = orig_idx * PART_PV_STRIDE;
        let fjb = orig_idx * PART_OLD_FJ_STRIDE;

        let mut g_cell = [0_u32; 3];
        let mut p_glob = [0.0_f32; 3];
        let mut wrap_delta = [0.0_f32; 3];
        for ax in 0..3 {
            let raw_pos = if ax == 2 && grid.global[2] == 1 {
                0.5_f32
            } else {
                set.pv[pvb + ax]
            };
            let len_i = grid.global[ax] as i64;
            let len_f = grid.global[ax] as f32;
            let raw_cell = raw_pos.floor() as i64;
            let wrapped_cell = if periodic[ax] {
                raw_cell.rem_euclid(len_i)
            } else {
                raw_cell.clamp(0, len_i - 1)
            };
            if periodic[ax] {
                let w = wrap_float_host(raw_pos, len_f);
                wrap_delta[ax] = w - raw_pos;
                p_glob[ax] = w;
            } else {
                p_glob[ax] = raw_pos;
            }
            g_cell[ax] = wrapped_cell as u32;
        }

        let (sid, _, _, _) = grid.global_to_owner(g_cell[0], g_cell[1], g_cell[2]);
        let bin = &mut bins[sid];
        bin.orig_indices.push(orig_idx as u32);
        for ax in 0..3 {
            bin.pv.push(p_glob[ax] + bin.coord_offset[ax]);
        }
        for ax in 0..3 {
            bin.pv.push(set.pv[pvb + 3 + ax]);
        }
        for ax in 0..3 {
            bin.old_fj.push(set.old_fj[fjb + ax]);
        }
        for ax in 0..3 {
            bin.old_fj
                .push(set.old_fj[fjb + 3 + ax] + wrap_delta[ax] + bin.coord_offset[ax]);
        }
        bin.active.push(set.active[orig_idx]);
    }

    bins
}

/// Gathers per-subdomain particle slices back into global arrays ordered strictly by original
/// particle index (`0..n_global`), wrapping periodic positions to `[0, L_a)` and applying
/// matching periodic wrap deltas to `old_fj[3..6]` so stale-force positions remain continuous.
pub fn gather_particles_to_global<'a, I>(
    grid: &DomainGrid,
    faces: &[FaceConfig; 6],
    n_global: u32,
    sub_slices: I,
) -> Result<(Vec<f32>, Vec<f32>, Vec<u32>), String>
where
    I: IntoIterator<Item = (&'a [u32], [f32; 3], &'a [f32], &'a [f32], &'a [u32])>,
{
    let n = n_global as usize;
    let periodic = [
        faces[0].kind == FaceType::Periodic,
        faces[2].kind == FaceType::Periodic,
        faces[4].kind == FaceType::Periodic,
    ];
    let mut pv = vec![0.0_f32; n * PART_PV_STRIDE];
    let mut old_fj = vec![0.0_f32; n * PART_OLD_FJ_STRIDE];
    let mut active = vec![0_u32; n];
    let mut seen = vec![false; n];

    for (orig_indices, coord_offset, pv_loc, old_fj_loc, act_loc) in sub_slices {
        let m = orig_indices.len();
        if pv_loc.len() != m * PART_PV_STRIDE
            || old_fj_loc.len() != m * PART_OLD_FJ_STRIDE
            || act_loc.len() != m
        {
            return Err("gather_particles_to_global: sub-domain slice length mismatch".to_string());
        }
        for (li, &gi_u32) in orig_indices.iter().enumerate() {
            let gi = gi_u32 as usize;
            if gi >= n || seen[gi] {
                return Err(format!(
                    "gather_particles_to_global: invalid or duplicate global particle index {gi}"
                ));
            }
            seen[gi] = true;
            let lb = li * PART_PV_STRIDE;
            let gb = gi * PART_PV_STRIDE;
            let lf = li * PART_OLD_FJ_STRIDE;
            let gf = gi * PART_OLD_FJ_STRIDE;

            let mut wrap_delta = [0.0_f32; 3];
            for ax in 0..3 {
                let raw_g = if ax == 2 && grid.global[2] == 1 {
                    0.5_f32
                } else {
                    pv_loc[lb + ax] - coord_offset[ax]
                };
                if periodic[ax] {
                    let w = wrap_float_host(raw_g, grid.global[ax] as f32);
                    wrap_delta[ax] = w - raw_g;
                    pv[gb + ax] = w;
                } else {
                    pv[gb + ax] = raw_g;
                }
                pv[gb + 3 + ax] = if ax == 2 && grid.global[2] == 1 {
                    0.0_f32
                } else {
                    pv_loc[lb + 3 + ax]
                };

                old_fj[gf + ax] = if ax == 2 && grid.global[2] == 1 {
                    0.0_f32
                } else {
                    old_fj_loc[lf + ax]
                };
                old_fj[gf + 3 + ax] = if ax == 2 && grid.global[2] == 1 {
                    0.5_f32
                } else {
                    old_fj_loc[lf + 3 + ax] - coord_offset[ax] + wrap_delta[ax]
                };
            }
            active[gi] = act_loc[li];
        }
    }

    if !seen.iter().all(|&s| s) {
        return Err("gather_particles_to_global: missing particle indices after re-bin".to_string());
    }
    Ok((pv, old_fj, active))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::decomp::plan_decomposition;
    use crate::lattice::LatticeKind;

    #[test]
    fn pseed_and_premove_parsing_validation() {
        // Default values + passive.
        let cmd = parse_pseed(&["PSEED", "0", "4", "passive", "1.5"], false).unwrap();
        assert_eq!(cmd.id, 0);
        assert_eq!(cmd.n, 4);
        assert_eq!(cmd.mode, ParticleMode::Passive);
        assert_eq!(cmd.rho_p, 1.5);
        assert_eq!(cmd.d, DEFAULT_PARTICLE_DIAMETER);
        assert_eq!(cmd.v0, [0.0; 3]);
        assert_eq!(cmd.e, 1.0);
        assert_eq!(cmd.stride, 1);

        // Optional key=val overrides + coupled.
        let cmd2 = parse_pseed(
            &[
                "PSEED", "3", "10", "coupled", "2.5", "d=0.4", "vx=0.01", "vy=-0.02", "vz=0.03",
                "e=0.75", "stride=5",
            ],
            false,
        )
        .unwrap();
        assert_eq!(cmd2.id, 3);
        assert_eq!(cmd2.mode, ParticleMode::Coupled);
        assert_eq!(cmd2.d, 0.4);
        assert_eq!(cmd2.v0, [0.01, -0.02, 0.03]);
        assert_eq!(cmd2.e, 0.75);
        assert_eq!(cmd2.stride, 5);

        // Free-surface + coupled returns exact §12 ERR.
        let err = parse_pseed(&["PSEED", "0", "2", "coupled", "2.0"], true).unwrap_err();
        assert_eq!(
            err,
            "PSEED: two-way coupled particles are not supported with free surface (fs=1); use passive"
        );
        // Passive with fs=1 is allowed.
        assert!(parse_pseed(&["PSEED", "0", "2", "passive", "1.0"], true).is_ok());

        // Bounds checks.
        assert!(parse_pseed(&["PSEED", "256", "1", "passive", "1.0"], false).is_err());
        assert!(parse_pseed(&["PSEED", "0", "1", "passive", "0.0"], false).is_err());
        assert!(parse_pseed(&["PSEED", "0", "1", "passive", "1.0", "d=0.0"], false).is_err());
        assert!(parse_pseed(&["PSEED", "0", "1", "passive", "1.0", "e=1.1"], false).is_err());
        assert!(parse_pseed(&["PSEED", "0", "1", "passive", "1.0", "stride=0"], false).is_err());

        // PREMOVE valid & unknown.
        assert_eq!(parse_premove(&["PREMOVE", "12"]).unwrap(), 12);
        assert!(parse_premove(&["PREMOVE", "256"]).is_err());
        let mut state = ParticlesState::default();
        assert!(state.remove(12).is_err());
    }

    #[test]
    fn pseed_2d_clamping_and_stride_decimation_output() {
        let cmd = parse_pseed(
            &[
                "PSEED", "1", "6", "coupled", "2.0", "vx=0.02", "vy=-0.01", "vz=0.99", "stride=2",
            ],
            false,
        )
        .unwrap();
        let coords = vec![
            1.0, 2.0, 9.0,
            2.0, 3.0, 8.0,
            3.0, 4.0, 7.0,
            4.0, 5.0, 6.0,
            5.0, 6.0, 5.0,
            6.0, 7.0, 4.0,
        ];
        let mut state = ParticlesState::default();
        assert_eq!(
            state.upsert(&cmd, coords, 1, false).unwrap(),
            ParticleUpdateAction::Upserted { id: 1 }
        );
        let set = state.sets.get_mut(&1).unwrap();
        // Verify 2D clamped z = 0.5 and vz = 0.0 on all particles.
        for i in 0..6 {
            assert_eq!(set.pv[i * 6 + 2], 0.5);
            assert_eq!(set.pv[i * 6 + 5], 0.0);
            assert_eq!(set.pv[i * 6 + 3], 0.02);
        }
        // Deactivate particle 2 (`i = 2`, included by stride=2) -> only 0 and 4 emit.
        set.active[2] = 0;
        let rep = set.build_part_report();
        assert_eq!(rep.id, 1);
        assert_eq!(rep.stride, 2);
        assert_eq!(rep.n_out, 2);
        assert_eq!(rep.data.len(), 12);
        assert_eq!(rep.data[0], 1.0); // particle 0
        assert_eq!(rep.data[6], 5.0); // particle 4
    }

    #[test]
    fn saved_particle_set_roundtrip_parity() {
        let mut state = ParticlesState::default();
        let cmd = parse_pseed(&["PSEED", "2", "3", "coupled", "3.0", "e=0.8", "stride=2"], false)
            .unwrap();
        let coords = vec![1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5];
        state.upsert(&cmd, coords, 16, false).unwrap();
        let set = state.sets.get_mut(&2).unwrap();
        set.old_fj[0] = -1.25;
        set.old_fj[3] = 1.5;
        set.active[1] = 0;

        let saved_map = state.capture_saved_map();
        let sp = &saved_map[&2];
        assert_eq!(sp.payload_bytes.len(), 3 * PARTICLE_SAVE_RECORD_BYTES);

        // Mutate state then restore and check bitwise equality.
        let set_mut = state.sets.get_mut(&2).unwrap();
        set_mut.pv.fill(99.0);
        set_mut.old_fj.fill(77.0);
        set_mut.active.fill(1);
        state.restore_from_saved_map(&saved_map).unwrap();

        let restored = &state.sets[&2];
        assert_eq!(restored.pv[0], 1.5);
        assert_eq!(restored.pv[2], 3.5);
        assert_eq!(restored.old_fj[0], -1.25);
        assert_eq!(restored.old_fj[3], 1.5);
        assert_eq!(restored.active, vec![1, 0, 1]);
    }

    #[test]
    fn multidomain_migration_binning_preserves_orig_idx_and_periodic_fj() {
        let grid =
            plan_decomposition(20, 8, 1, LatticeKind::D2Q9, false, 2, 1, Some([2, 1, 1]), 0, 0)
                .unwrap();
        let faces = [FaceConfig::default(); 6];
        let mut state = ParticlesState::default();
        let cmd = parse_pseed(&["PSEED", "0", "3", "coupled", "2.0"], false).unwrap();
        // Particle 0 in Sub 0 (x=2.0), Particle 1 near right seam of Sub 1 (x=19.8), Particle 2 in Sub 0 (x=4.0).
        let coords = vec![2.0, 4.0, 0.5, 19.8, 4.0, 0.5, 4.0, 4.0, 0.5];
        state.upsert(&cmd, coords, 1, false).unwrap();
        let set = state.sets.get_mut(&0).unwrap();
        set.old_fj[6] = 0.125; // Jx on particle 1
        set.old_fj[9] = 19.8; // ox on particle 1

        let bins = partition_particles(&grid, &faces, set);
        assert_eq!(bins[0].orig_indices, vec![0, 2]);
        assert_eq!(bins[1].orig_indices, vec![1]);

        // Simulate particle 1 migrating across periodic +X seam of Sub 1:
        // local x moves from (19.8 - 10 + h1) to (20.3 - 10 + h1) inside Sub 1's right halo.
        let b0 = bins[0].clone();
        let mut b1 = bins[1].clone();
        let h1 = grid.subdomains[1].halo[0] as f32;
        b1.pv[0] = (20.3 - 10.0) + h1;
        b1.old_fj[3] = (20.3 - 10.0) + h1;

        let (g_pv, g_fj, g_act) = gather_particles_to_global(
            &grid,
            &faces,
            set.n,
            [b0, b1]
                .iter()
                .map(|b| (b.orig_indices.as_slice(), b.coord_offset, b.pv.as_slice(), b.old_fj.as_slice(), b.active.as_slice())),
        )
        .unwrap();
        // Particle 1 wrapped cleanly to x = 0.3 in global coordinates, with continuous old_fj ox = 0.3!
        assert!((g_pv[6] - 0.3).abs() < 1e-5);
        assert!((g_fj[6] - 0.125).abs() < 1e-6);
        assert!((g_fj[9] - 0.3).abs() < 1e-5);

        set.pv = g_pv;
        set.old_fj = g_fj;
        set.active = g_act;
        let bins2 = partition_particles(&grid, &faces, set);
        // Particle 1 now belongs to Sub 0 (`orig_indices` [0, 1, 2] sorted!).
        assert_eq!(bins2[0].orig_indices, vec![0, 1, 2]);
        assert!(bins2[1].orig_indices.is_empty());
        let h0 = grid.subdomains[0].halo[0] as f32;
        assert!((bins2[0].pv[6] - (0.3 + h0)).abs() < 1e-5);
        assert!((bins2[0].old_fj[9] - (0.3 + h0)).abs() < 1e-5);

        // PART report stays sorted identically by original index [0, 1, 2].
        let rep = set.build_part_report();
        assert_eq!(rep.n_out, 3);
        assert!((rep.data[0] - 2.0).abs() < 1e-5);
        assert!((rep.data[6] - 0.3).abs() < 1e-5);
        assert!((rep.data[12] - 4.0).abs() < 1e-5);
    }

    #[test]
    fn dep_field_parsing_and_normalization_avoids_underflow() {
        let cmd_u =
            parse_dep_field(&["DEP_FIELD", "2", "1.5e-24", "uniform", "2.0e16", "-3.0e16", "0.0"])
                .unwrap();
        let cfg_u = DepFieldCfg::from_command(&cmd_u, None, 1).unwrap();
        assert!(cfg_u.enabled);
        assert!((cfg_u.f_uniform[0] - 3.0e-8_f32).abs() < 1e-13);
        assert!((cfg_u.f_uniform[1] + 4.5e-8_f32).abs() < 1e-13);
        assert_eq!(cfg_u.f_uniform[2], 0.0);

        // Negative CM prefactor (nDEP) is allowed.
        let cmd_n =
            parse_dep_field(&["DEP_FIELD", "2", "-1.0e-24", "uniform", "1.0e16", "0.0", "0.0"])
                .unwrap();
        let cfg_n = DepFieldCfg::from_command(&cmd_n, None, 1).unwrap();
        assert!(cfg_n.f_uniform[0] < 0.0);

        // Spatial grid normalizes to [-1, 1] and preserves alpha * g_max in alpha_scale.
        let cmd_g = parse_dep_field(&["DEP_FIELD", "0", "2.0e-22", "grid", "2", "1", "1"]).unwrap();
        let raw = vec![1.0e15_f32, -2.0e15_f32, 0.5e15_f32, 0.0, 0.0, 0.0];
        let cfg_g = DepFieldCfg::from_command(&cmd_g, Some(raw), 1).unwrap();
        assert!(cfg_g.enabled);
        assert!((cfg_g.alpha_scale - 4.0e-7_f32).abs() < 1e-12);
        let gn = cfg_g.grid_norm.as_ref().unwrap();
        assert!((gn[0] - 0.5).abs() < 1e-6);
        assert!((gn[1] + 1.0).abs() < 1e-6);

        assert!(parse_dep_field(&["DEP_FIELD", "2", "off"]).is_ok());
        assert!(parse_dep_field(&["DEP_FIELD", "300", "off"]).is_err());
    }
}
