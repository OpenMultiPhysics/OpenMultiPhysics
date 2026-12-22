//! Run-time post-processing hooks of a CFD domain that work on samples of the lattice at points of the model:
//!
//! * [`FwhRt`]: a Ffowcs Williams–Hawkings surface (sphere of panels) whose data come from the lattice every
//!   exchange and whose noise at fixed observers is evaluated causally ([`fwh::FwhStream`]).
//! * [`SprayRt`]: droplet / particle parcels (`spray.rs`) advanced one-way with the gas velocity the lattice has at
//!   their positions: drag, d²-law evaporation, Finnie erosion of a wall face.
//! * [`VofLoads`]: wall pressure of a free-surface (VOF) lattice at the surface of an FE solid mapped to nodal
//!   loads (`vof_fe.rs`).
//!
//! The lattice delivers `[p, ux, uy, uz, T]` (SI, gauge pressure) at the sample points a hook asked for in
//! `Dom::place`; the hooks only keep their own state. All positions are world coordinates.

use super::fsi::Flex;
use super::fwh::{FwhMedium, FwhPanel, FwhStream};
use super::geom::{V3, add, cross, dot, norm, scale, sub};
use super::spray::{
    self, Droplet, ErosionModel, Evaporation, Fate, Gas, Liquid, LocalGas, SprayConfig, Wall, WallResponse,
};
use super::vof_fe::{FeSurface, MapOptions, WallSamples, map_pressure_to_nodes};

// ------------------------------------------------------------------------------------------------
// FW-H surface
// ------------------------------------------------------------------------------------------------

/// Parses `x, y, z; x, y, z; ...` (also newlines as separators) into observer positions.
pub(super) fn parse_observers(text: &str) -> Result<Vec<V3>, String> {
    let mut out = vec![];
    for (i, item) in text.split([';', '\n']).map(str::trim).filter(|s| !s.is_empty()).enumerate() {
        let v: Vec<f64> = item
            .split([',', ' ', '\t'])
            .filter(|s| !s.is_empty())
            .map(|s| s.parse::<f64>().map_err(|_| format!("observer {}: '{s}' is not a number", i + 1)))
            .collect::<Result<_, _>>()?;
        if v.len() != 3 || v.iter().any(|x| !x.is_finite()) {
            return Err(format!("observer {}: '{item}' needs three coordinates x, y, z", i + 1));
        }
        out.push([v[0], v[1], v[2]]);
    }
    if out.is_empty() {
        return Err("no observers given (write them as 'x, y, z; x, y, z')".into());
    }
    if out.len() > 16 {
        return Err("at most 16 observers".into());
    }
    Ok(out)
}

/// FW-H surface of a `cfd_probe`, its observers and their results.
pub(super) struct FwhRt {
    pub comp: String,
    /// index of the first panel among the sample points of the domain (set at every placement)
    pub first: usize,
    stream: FwhStream,
    obs: Vec<V3>,
    /// `p'` at the observers at the newest time [Pa]
    pub p_obs: Vec<f64>,
    /// travel-time spread: from the first sample until this long all panels have not reached every observer [s]
    spread: f64,
    t_valid: Option<f64>,
    // statistics since the surface is fully heard (Welford)
    n: f64,
    mean: Vec<f64>,
    m2: Vec<f64>,
    peak: Vec<f64>,
    // step-rate acoustic history since the surface is fully heard (for audio tracks and narrowband spectra)
    t_hist: Vec<f64>,
    p_hist: Vec<Vec<f64>>,
}

impl FwhRt {
    const MAX_HIST_SAMPLES: usize = 200_000;

    pub fn new(comp: &str, panels: Vec<FwhPanel>, obs: Vec<V3>, rho0: f64, c0: f64, tau: f64) -> FwhRt {
        let r_max =
            obs.iter().map(|x| panels.iter().map(|p| norm(sub(*x, p.pos))).fold(0.0, f64::max)).fold(0.0, f64::max);
        let no = obs.len();
        FwhRt {
            comp: comp.to_string(),
            first: 0,
            stream: FwhStream::new(panels, FwhMedium { rho0, c0 }, tau),
            obs,
            p_obs: vec![0.0; no],
            spread: r_max / c0,
            t_valid: None,
            n: 0.0,
            mean: vec![0.0; no],
            m2: vec![0.0; no],
            peak: vec![0.0; no],
            t_hist: Vec::new(),
            p_hist: vec![Vec::new(); no],
        }
    }

    /// Panel positions (the sample points).
    pub fn positions(&self) -> impl Iterator<Item = V3> + '_ {
        self.stream.panels.iter().map(|p| p.pos)
    }

    pub fn n_obs(&self) -> usize {
        self.obs.len()
    }

    /// Takes the samples of time `t`; `sampled` holds `[p, ux, uy, uz, T]` at the domain's sample points.
    pub fn update(&mut self, sampled: &[[f64; 5]], t: f64) -> Result<(), String> {
        let np = self.stream.panels.len();
        let mut p = Vec::with_capacity(np);
        let mut u = Vec::with_capacity(np);
        for k in 0..np {
            let s = sampled.get(self.first + k).copied().ok_or("FW-H surface: sample missing")?;
            if !s[..4].iter().all(|x| x.is_finite()) {
                return Err(format!(
                    "{}: the lattice delivered a non-finite value on the FW-H surface (the flow diverged)",
                    self.comp
                ));
            }
            p.push(s[0]);
            u.push([s[1], s[2], s[3]]);
        }
        self.stream.push(t, &p, &u)?;
        let t_valid = *self.t_valid.get_or_insert(t + self.spread);
        for i in 0..self.obs.len() {
            let v = self.stream.pressure_at(self.obs[i], t);
            self.p_obs[i] = v;
            if t >= t_valid {
                // statistics of all observers advance together (same n)
                let k = self.n + 1.0;
                let d = v - self.mean[i];
                self.mean[i] += d / k;
                self.m2[i] += d * (v - self.mean[i]);
                self.peak[i] = self.peak[i].max((v - self.mean[i]).abs());
            }
        }
        if t >= t_valid {
            self.n += 1.0;
            if self.t_hist.len() < Self::MAX_HIST_SAMPLES {
                self.t_hist.push(t);
                for (i, &v) in self.p_obs.iter().enumerate() {
                    self.p_hist[i].push(v);
                }
            }
        }
        Ok(())
    }

    /// Exports step-rate acoustic `audio::Track`s and narrowband SPL / pressure spectra for all
    /// FW-H observers using the samples recorded once the retarded surface is fully heard.
    pub fn audio_and_spectra(
        &self,
    ) -> (Vec<crate::acoustics::audio::Track>, Vec<crate::wbm_link::Spectrum>) {
        let mut tracks = Vec::new();
        let mut spectra = Vec::new();
        let m = self.t_hist.len();
        if m <= 16 {
            return (tracks, spectra);
        }
        let t0 = self.t_hist[0];
        let span = self.t_hist[m - 1] - t0;
        let dt = span / ((m - 1) as f64);
        if !(dt > 0.0 && dt.is_finite()) {
            return (tracks, spectra);
        }
        for (i, p_raw) in self.p_hist.iter().enumerate() {
            if p_raw.len() != m {
                continue;
            }
            let offset = self.mean.get(i).copied().unwrap_or(0.0);
            let data_f32: Vec<f32> = p_raw.iter().map(|&v| (v - offset) as f32).collect();
            tracks.push(crate::acoustics::audio::Track {
                comp: self.comp.clone(),
                name: format!("FW-H observer {} sound pressure", i + 1),
                unit: "Pa".into(),
                t0,
                dt,
                offset,
                data: data_f32,
            });
            // Hann-windowed narrowband single-sided amplitude and SPL spectra (dB re 20 uPa).
            let mean = p_raw.iter().sum::<f64>() / (m as f64);
            let mut win_sum = 0.0;
            let mut xw = Vec::with_capacity(m);
            for (k, &v) in p_raw.iter().enumerate() {
                let w = 0.5 * (1.0 - (2.0 * std::f64::consts::PI * (k as f64) / ((m - 1) as f64)).cos());
                win_sum += w;
                xw.push((v - mean) * w);
            }
            let scale = if win_sum > 0.0 { (m as f64) / win_sum } else { 1.0 };
            let (freq, amp_raw) = super::fwh::amplitude_spectrum(&xw, dt);
            let amp: Vec<f64> = amp_raw.into_iter().map(|a| a * scale).collect();
            let spl: Vec<f64> = amp
                .iter()
                .map(|&a| {
                    let prms = a / std::f64::consts::SQRT_2;
                    crate::psychoacoustics::pa2_to_db_spl(prms * prms)
                })
                .collect();
            if freq.len() >= 2 {
                spectra.push(crate::wbm_link::Spectrum {
                    comp: self.comp.clone(),
                    name: format!("FW-H observer {} pressure amplitude", i + 1),
                    unit: "Pa".into(),
                    freq: freq.clone(),
                    data: amp,
                });
                spectra.push(crate::wbm_link::Spectrum {
                    comp: self.comp.clone(),
                    name: format!("FW-H observer {} SPL", i + 1),
                    unit: "dB".into(),
                    freq,
                    data: spl,
                });
            }
        }
        (tracks, spectra)
    }

    /// Overall sound pressure level of observer `i` [dB re 20 µPa] since the surface is fully heard (0 before).
    pub fn oaspl(&self, i: usize) -> f64 {
        if self.n < 2.0 {
            return 0.0;
        }
        crate::psychoacoustics::pa2_to_db_spl(self.m2[i] / self.n)
    }

    /// R.m.s. pressure fluctuation of observer `i` since the surface is fully heard [Pa].
    pub fn rms(&self, i: usize) -> f64 {
        if self.n < 2.0 { 0.0 } else { (self.m2[i] / self.n).sqrt() }
    }

    /// Largest |p' − mean| of observer `i` since the surface is fully heard [Pa].
    pub fn peak(&self, i: usize) -> f64 {
        self.peak[i]
    }
}

// ------------------------------------------------------------------------------------------------
// Droplet parcels
// ------------------------------------------------------------------------------------------------

/// Faces of the domain box in the order of `defs::FACES`: axis = f / 2, upper side = f % 2.
fn face_wall(
    name: &str,
    f: usize,
    lo: V3,
    size: V3,
    response: WallResponse,
    erosion: ErosionModel,
    bins: usize,
) -> Wall {
    let axis = f / 2;
    let upper = f % 2 == 1;
    let mut point = add(lo, scale(size, 0.5));
    point[axis] = if upper { lo[axis] + size[axis] } else { lo[axis] };
    let mut n = [0.0; 3];
    n[axis] = if upper { -1.0 } else { 1.0 };
    let mut w = Wall::new(name, point, n, [0.0; 4], bins, bins, response, erosion);
    let half = |e: V3| 0.5 * (0..3).map(|k| e[k].abs() * size[k]).sum::<f64>() * 1.0001;
    let (hu, hv) = (half(w.e_u), half(w.e_v));
    w.bounds = [-hu, hu, -hv, hv];
    w
}

/// Parameters of a droplet set (all SI), filled from the attributes of the `cfd_particles` component.
pub(super) struct SprayParams {
    pub liquid: Liquid,
    pub gas: Gas,
    pub evaporation: Evaporation,
    pub gravity: V3,
    pub lo: V3,
    pub size: V3,
    pub dim3: bool,
    pub weight: f64,
    /// walls: no-slip faces per axis (x, y, z), the eroding face (index into the faces) with `(flow stress, ψ, K)`
    pub noslip: [bool; 3],
    pub erosion: Option<(usize, f64, f64, f64)>,
    /// normal restitution (0: the parcels stick)
    pub rest: f64,
    pub d_min: f64,
    /// whether evaporated vapor mass, cooling heat, and drag reaction feed back into LBM
    pub two_way: bool,
    pub vforce_id: i64,
    pub src_base: i64,
}

/// Bucket of pending two-way droplet exchanges accumulated for one lattice cell.
#[derive(Clone, Debug, Default)]
pub(super) struct SpraySourceBucket {
    pub evap_mass: f64,
    pub evap_t_mass: f64,
    pub heat_to_gas: f64,
    pub impulse_to_gas: V3,
}

/// A droplet set (`cfd_particles`, droplet mode) with its walls and statistics.
pub(super) struct SprayRt {
    pub comp: String,
    /// index of the first parcel among the sample points of the domain (set at every placement)
    pub first: usize,
    pub parcels: Vec<Droplet>,
    walls: Vec<Wall>,
    /// index of the eroding wall among `walls`
    eroding: Option<usize>,
    cfg: SprayConfig,
    lo: V3,
    size: V3,
    dim3: bool,
    pub two_way: bool,
    pub vforce_id: i64,
    pub src_base: i64,
    pub prev_src_slots: usize,
    pending: std::collections::BTreeMap<(usize, usize, usize), SpraySourceBucket>,
    m0: f64,
    evaporated: f64,
    impacts: usize,
    // statistics of the last step
    pub n_air: f64,
    pub mean_d: f64,
    pub mean_d2: f64,
    pub mean_t: f64,
    pub mean_pos: V3,
    pub mean_speed: f64,
    pub heat_to_gas_rate: f64,
    pub force_to_gas: V3,
}

impl SprayRt {
    pub fn new(comp: &str, pos: &[V3], v0: V3, d0: f64, t_drop: f64, sp: SprayParams) -> SprayRt {
        let cfg = SprayConfig {
            liquid: sp.liquid,
            gas: sp.gas,
            evaporation: sp.evaporation,
            drag: true,
            gravity: sp.gravity,
            dt_max: 1.0,
            cfl: 0.5,
            t_end: 1.0,
            d_min: sp.d_min,
        };
        let parcels: Vec<Droplet> = pos.iter().map(|x| Droplet::new(*x, v0, d0, t_drop, sp.weight)).collect();
        let m0 = parcels.iter().map(|d| d.weight * d.mass(sp.liquid.rho)).sum();
        let mut walls = vec![];
        let mut eroding = None;
        let nd = if sp.dim3 { 3 } else { 2 };
        let response =
            if sp.rest > 0.0 { WallResponse::Reflect { e_n: sp.rest, e_t: 1.0 } } else { WallResponse::Stick };
        const NAMES: [&str; 6] = ["x- wall", "x+ wall", "y- wall", "y+ wall", "z- wall", "z+ wall"];
        for f in 0..2 * nd {
            let is_eroding = sp.erosion.is_some_and(|e| e.0 == f);
            if !(sp.noslip[f / 2] || is_eroding) {
                continue;
            }
            let erosion = match sp.erosion {
                Some((fe, flow_stress, psi, k)) if fe == f => ErosionModel::Finnie { flow_stress, psi, k },
                _ => ErosionModel::None,
            };
            if is_eroding {
                eroding = Some(walls.len());
            }
            walls.push(face_wall(NAMES[f], f, sp.lo, sp.size, response, erosion, 16));
        }
        let mut s = SprayRt {
            comp: comp.to_string(),
            first: 0,
            parcels,
            walls,
            eroding,
            cfg,
            lo: sp.lo,
            size: sp.size,
            dim3: sp.dim3,
            two_way: sp.two_way,
            vforce_id: sp.vforce_id,
            src_base: sp.src_base,
            prev_src_slots: 0,
            pending: std::collections::BTreeMap::new(),
            m0,
            evaporated: 0.0,
            impacts: 0,
            n_air: 0.0,
            mean_d: 0.0,
            mean_d2: 0.0,
            mean_t: t_drop,
            mean_pos: [0.0; 3],
            mean_speed: 0.0,
            heat_to_gas_rate: 0.0,
            force_to_gas: [0.0; 3],
        };
        s.stats();
        s
    }

    /// Positions of the parcels (the sample points of the lattice).
    pub fn positions(&self) -> impl Iterator<Item = V3> + '_ {
        self.parcels.iter().map(|d| d.x)
    }

    /// Advances the parcels by `dt` with the gas velocity (and temperature, `has_t`) the lattice has at them.
    pub fn update(&mut self, sampled: &[[f64; 5]], has_t: bool, dx: f64, n_lat: [usize; 3], dt: f64) -> Result<(), String> {
        let base = self.cfg.gas;
        let env: Vec<LocalGas> = (0..self.parcels.len())
            .map(|i| {
                let s = sampled.get(self.first + i).copied().unwrap_or([0.0, 0.0, 0.0, 0.0, base.t]);
                let mut u = [s[1], s[2], s[3]];
                if !self.dim3 {
                    u[2] = 0.0;
                }
                let mut gas = base;
                if has_t && s[4].is_finite() {
                    gas.t = s[4].max(100.0);
                }
                LocalGas { u, gas }
            })
            .collect();
        if env.iter().any(|e| !e.u.iter().all(|x| x.is_finite())) {
            return Err(format!("{}: the gas velocity at the droplets is not finite (the flow diverged)", self.comp));
        }
        if self.two_way {
            let (ev, ni, srcs) = spray::advance_in_local_flow_two_way(
                &env,
                &self.cfg,
                dt,
                self.lo,
                self.size,
                &mut self.parcels,
                &mut self.walls,
            );
            self.evaporated += ev;
            self.impacts += ni;
            let mut q_tot = 0.0_f64;
            let mut j_tot = [0.0_f64; 3];
            let inv_dx = 1.0 / dx.max(1e-12);
            for sc in srcs {
                q_tot += sc.heat_to_gas;
                j_tot[0] += sc.impulse_to_gas[0];
                j_tot[1] += sc.impulse_to_gas[1];
                j_tot[2] += sc.impulse_to_gas[2];
                let ix = (((sc.x[0] - self.lo[0]) * inv_dx).floor() as isize)
                    .clamp(0, n_lat[0].saturating_sub(1) as isize) as usize;
                let iy = (((sc.x[1] - self.lo[1]) * inv_dx).floor() as isize)
                    .clamp(0, n_lat[1].saturating_sub(1) as isize) as usize;
                let iz = if self.dim3 {
                    (((sc.x[2] - self.lo[2]) * inv_dx).floor() as isize)
                        .clamp(0, n_lat[2].saturating_sub(1) as isize) as usize
                } else {
                    0
                };
                let b = self.pending.entry((ix, iy, iz)).or_default();
                b.evap_mass += sc.evap_mass;
                b.evap_t_mass += sc.evap_t_mass;
                b.heat_to_gas += sc.heat_to_gas;
                b.impulse_to_gas[0] += sc.impulse_to_gas[0];
                b.impulse_to_gas[1] += sc.impulse_to_gas[1];
                b.impulse_to_gas[2] += sc.impulse_to_gas[2];
            }
            let inv_dt = if dt > 0.0 { 1.0 / dt } else { 0.0 };
            self.heat_to_gas_rate = q_tot * inv_dt;
            self.force_to_gas = [j_tot[0] * inv_dt, j_tot[1] * inv_dt, j_tot[2] * inv_dt];
        } else {
            let (ev, ni) =
                spray::advance_in_local_flow(&env, &self.cfg, dt, self.lo, self.size, &mut self.parcels, &mut self.walls);
            self.evaporated += ev;
            self.impacts += ni;
        }
        self.stats();
        Ok(())
    }

    /// Drains pending two-way droplet cell buckets when `nsteps > 0`.
    pub(super) fn drain_pending_sources(&mut self) -> Vec<((usize, usize, usize), SpraySourceBucket)> {
        std::mem::take(&mut self.pending).into_iter().collect()
    }

    fn stats(&mut self) {
        let (mut n, mut st, mut spd) = (0.0, 0.0, 0.0);
        let mut pos = [0.0; 3];
        let (mut n_d, mut sdd, mut sdd2) = (0.0, 0.0, 0.0);
        for d in &self.parcels {
            match d.fate {
                Fate::Airborne => {
                    n += 1.0;
                    st += d.t;
                    spd += norm(d.v);
                    pos = add(pos, d.x);
                    n_d += 1.0;
                    sdd += d.d;
                    sdd2 += d.d * d.d;
                }
                Fate::Evaporated => {
                    n_d += 1.0;
                    sdd += d.d;
                    sdd2 += d.d * d.d;
                }
                _ => {}
            }
        }
        self.n_air = n;
        if n > 0.0 {
            self.mean_t = st / n;
            self.mean_speed = spd / n;
            self.mean_pos = scale(pos, 1.0 / n);
        }
        if n_d > 0.0 {
            self.mean_d = sdd / n_d;
            self.mean_d2 = sdd2 / n_d;
        }
    }

    /// Evaporated mass over the initial liquid mass.
    pub fn evaporated_fraction(&self) -> f64 {
        if self.m0 > 0.0 { self.evaporated / self.m0 } else { 0.0 }
    }

    /// Evaporated mass [kg] (parcel weights applied).
    pub fn evaporated_mass(&self) -> f64 {
        self.evaporated
    }

    /// Wall impacts so far (parcels, weights not applied).
    pub fn impacts(&self) -> f64 {
        self.impacts as f64
    }

    /// Eroded volume of the eroding wall [m³] (parcel weights applied), and its peak erosion depth [m].
    pub fn erosion(&self) -> (f64, f64) {
        match self.eroding {
            Some(i) => {
                let w = &self.walls[i];
                (w.total_volume(), w.depth_map().into_iter().fold(0.0, f64::max))
            }
            None => (0.0, 0.0),
        }
    }

    pub fn has_erosion(&self) -> bool {
        self.eroding.is_some()
    }
}

// ------------------------------------------------------------------------------------------------
// VOF wall pressure → FE loads
// ------------------------------------------------------------------------------------------------

/// Wall-pressure loads of an FE solid in a free-surface lattice.
///
/// The lattice delivers the gauge pressure `p_s` at probes `off` away from the centroid of every surface triangle
/// along its outward normal `n`. With the hydrostatic gradient `∇p = ρ g` the pressure at the wall is
/// `p_w = p_s − ρ (g·n) off`; a probe is dry when `p_s` is below `p_eps` (a quarter of a cell of hydrostatic head):
/// the gas of the free-surface lattice is at gauge zero. The wet / dry state and the wall pressures enter the
/// moving-least-squares map of `vof_fe` that returns the consistent nodal forces `−p n dA`.
pub(super) struct VofLoads {
    /// index of the first probe among the sample points of the domain (set at every placement)
    pub first: usize,
    off: f64,
    rho: f64,
    g: V3,
    p_eps: f64,
    /// +1 when the triangle's winding gives the outward normal, −1 otherwise
    sgn: Vec<f64>,
    cen: Vec<V3>,
    nrm: Vec<V3>,
    area: Vec<f64>,
    /// last results: total force on the structure [N], mean and peak wall pressure [Pa]
    pub force: V3,
    pub p_mean: f64,
    pub p_max: f64,
}

impl VofLoads {
    pub fn new(fx: &Flex, off: f64, rho: f64, g: V3, p_eps: f64) -> VofLoads {
        let sgn = fx
            .tris
            .iter()
            .map(|(tr, av)| {
                let r = tr.map(|k| fx.ref_pos[k as usize]);
                if dot(cross(sub(r[1], r[0]), sub(r[2], r[0])), *av) < 0.0 { -1.0 } else { 1.0 }
            })
            .collect();
        let nt = fx.tris.len();
        VofLoads {
            first: 0,
            off,
            rho,
            g,
            p_eps,
            sgn,
            cen: vec![[0.0; 3]; nt],
            nrm: vec![[0.0; 3]; nt],
            area: vec![0.0; nt],
            force: [0.0; 3],
            p_mean: 0.0,
            p_max: 0.0,
        }
    }

    /// Probe points: centroid of every surface triangle (at the present shape) moved `off` along its outward normal.
    pub fn points(&mut self, fx: &Flex) -> Vec<V3> {
        let mut out = Vec::with_capacity(fx.tris.len());
        for (k, (tr, _)) in fx.tris.iter().enumerate() {
            let x = tr.map(|i| fx.pos[i as usize]);
            let na = scale(cross(sub(x[1], x[0]), sub(x[2], x[0])), 0.5 * self.sgn[k]);
            let a = norm(na);
            let n = if a > 0.0 { scale(na, 1.0 / a) } else { [0.0, 0.0, 1.0] };
            let c = scale(add(add(x[0], x[1]), x[2]), 1.0 / 3.0);
            self.cen[k] = c;
            self.nrm[k] = n;
            self.area[k] = a;
            out.push(add(c, scale(n, self.off)));
        }
        out
    }

    /// Nodal loads [N] (indexed like `fx.nodes`) from the probe values `sampled` of this step.
    pub fn loads(&mut self, fx: &Flex, sampled: &[[f64; 5]]) -> Result<Vec<V3>, String> {
        let nt = fx.tris.len();
        let mut p = Vec::with_capacity(nt);
        let mut fill = Vec::with_capacity(nt);
        for k in 0..nt {
            let ps = sampled.get(self.first + k).map_or(0.0, |s| s[0]);
            let wet = ps.is_finite() && ps > self.p_eps;
            fill.push(if wet { 1.0 } else { 0.0 });
            p.push(if wet { ps - self.rho * dot(self.g, self.nrm[k]) * self.off } else { 0.0 });
        }
        let facets = fx
            .tris
            .iter()
            .enumerate()
            .map(|(k, (tr, _))| {
                if self.sgn[k] >= 0.0 {
                    vec![tr[0] as usize, tr[1] as usize, tr[2] as usize]
                } else {
                    vec![tr[0] as usize, tr[2] as usize, tr[1] as usize]
                }
            })
            .collect();
        let surf = FeSurface { nodes: fx.pos.clone(), facets };
        let samples = WallSamples { pos: self.cen.clone(), p, fill: Some(fill), area: Some(self.area.clone()) };
        let res = map_pressure_to_nodes(&surf, &samples, &MapOptions::default())?;
        self.force = res.total;
        self.p_mean = res.p_mean;
        self.p_max = res.p_max;
        Ok(res.force)
    }
}
