//! Immersed boundary method (`IBM`, `IBMCFG`, `IBMT`, `IBMP`, `IBMF`) host state,
//! Rodrigues kinematics, enclosed-fluid bounding-box layout, and reply formatting.

use std::collections::BTreeMap;

use crate::host::engine::FaceConfig;
use crate::host::objects::periodic_axis;

pub const IBM_GAIN: f32 = 1.0;
/// Relaxation gain for multi-direct forcing inner correction passes (`gain_m <= 1.0`,
/// Kang & Hassan 2011; Kempe & Fröhlich 2012, J. Comput. Phys. 231:3663).
pub const IBM_MDF_GAIN: f32 = 0.85;
pub const IBM_MK_STRIDE: usize = 10; // x, y, z, vx, vy, vz, a, nx, ny, nz
pub const IBM_MFN_STRIDE: usize = 10; // fx, fy, fz, xx, xy, xz, pp, pm, u_tau, tau_w
pub const IBM_MS_STRIDE: usize = 7; // fx, fy, fz, dp+, dp-, u_tau, tau_w
pub const IBM_MF_STRIDE: usize = 6; // applied fx, fy, fz, px, py, pz
pub const IBM_ENC_WG: u32 = 64;
pub const MAX_IBM_ID: i64 = 255;
pub const MAX_IBM_MARKERS: i64 = 50_000_000;

/// Mode bit: slip-velocity log-law wall model (`mode & 1`).
pub const IBM_MODE_LOGLAW: u32 = 1;
/// Mode bit: two-sided pressure probes (`X +/- h*n`, `mode & 2`).
pub const IBM_MODE_TWOSIDED: u32 = 2;
/// Mode bit: closed surface with outward normals (`IBMP` enclosed fluid report, `mode & 4`).
pub const IBM_MODE_CLOSED: u32 = 4;

/// Global multi-direct forcing configuration (`IBMCFG iters h`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IbmConfig {
    pub iters: u32,
    pub h: f32,
}

impl Default for IbmConfig {
    fn default() -> Self {
        Self { iters: 3, h: 2.0 }
    }
}

/// Enclosed-fluid diagnostic state at start (`0`) and end (`1`) of a `STEP` call (`IBMP`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct IbmEnclosedState {
    pub vol: f64,
    pub p0: [f64; 3],
    pub l0: [f64; 3],
    pub p1: [f64; 3],
    pub l1: [f64; 3],
}

/// Host state for one immersed boundary marker set (`id` in `0..=255`).
#[derive(Clone, Debug)]
pub struct IbmSet {
    pub id: i32,
    pub n: u32,
    pub mode: u32,
    pub markers: Vec<f32>,
    pub c0: [f32; 3],
    pub v: [f32; 3],
    pub w: [f32; 3],
    pub t0: u64,
    pub allocated: bool,
    pub nsum: u64,
    pub mean: Vec<f32>,
    pub force: [f64; 3],
    pub torque: [f64; 3],
    pub enclosed: IbmEnclosedState,
}

impl IbmSet {
    pub fn new(id: i32) -> Self {
        Self {
            id,
            n: 0,
            mode: 0,
            markers: Vec::new(),
            c0: [0.0; 3],
            v: [0.0; 3],
            w: [0.0; 3],
            t0: 0,
            allocated: false,
            nsum: 0,
            mean: Vec::new(),
            force: [0.0; 3],
            torque: [0.0; 3],
            enclosed: IbmEnclosedState::default(),
        }
    }

    #[inline]
    pub fn is_closed(&self) -> bool {
        (self.mode & IBM_MODE_CLOSED) != 0
    }
}

/// Outcome of an `IBM` command update telling Wave B GPU orchestration whether existing device
/// force buffers can be reused (`keep_forces = true`) or must be reallocated/removed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IbmUpdateAction {
    Removed,
    KeepForces { id: i32 },
    Reallocate { id: i32 },
}

/// Collection of IBM marker sets plus `IBMCFG` settings.
#[derive(Clone, Debug, Default)]
pub struct IbmState {
    pub cfg: IbmConfig,
    pub sets: BTreeMap<i32, IbmSet>,
}

impl IbmState {
    pub fn any_allocated(&self) -> bool {
        self.sets.values().any(|s| s.allocated)
    }

    /// Parses `IBMCFG iters h` (`lbm/PROTOCOL.md`).
    pub fn configure(&mut self, iters: i64, h: f32) -> Result<(), String> {
        if !(1..=8).contains(&iters) {
            return Err("IBMCFG: iters must be 1 ... 8".to_string());
        }
        if !h.is_finite() || !(0.5..=8.0).contains(&h) {
            return Err("IBMCFG: h must be 0.5 ... 8 cells".to_string());
        }
        self.cfg.iters = iters as u32;
        self.cfg.h = h;
        Ok(())
    }

    /// Parses/validates `IBM id n cx cy cz vx vy vz wx wy wz mode` + `n * 10 f32` payload
    /// (`lbm/PROTOCOL.md`).
    pub fn upsert(
        &mut self,
        id: i64,
        n: i64,
        mut c0: [f32; 3],
        mut v: [f32; 3],
        mut w: [f32; 3],
        mode: i64,
        mut payload: Vec<f32>,
        nz: u32,
        t_now: u64,
        started: bool,
        fs: bool,
    ) -> Result<IbmUpdateAction, String> {
        if fs {
            return Err("IBM: immersed boundary markers are not supported with free surface (fs=1)".to_string());
        }
        if !(0..=MAX_IBM_ID).contains(&id) {
            return Err(format!("IBM: id must be 0 ... {MAX_IBM_ID}"));
        }
        if !(0..=MAX_IBM_MARKERS).contains(&n) {
            return Err(format!("IBM: bad count {n}"));
        }
        if payload.len() != (n as usize) * IBM_MK_STRIDE {
            return Err("IBM: marker payload length mismatch".to_string());
        }

        const FIELD_NAMES: [&str; IBM_MK_STRIDE] = ["x", "y", "z", "vx", "vy", "vz", "area", "nx", "ny", "nz"];
        for (i, &val) in payload.iter().enumerate() {
            if !val.is_finite() {
                return Err(format!(
                    "IBM: the payload contains a non-finite number (set {id}, marker {} of {n}, {}): the structure or flow that feeds it has diverged",
                    i / IBM_MK_STRIDE,
                    FIELD_NAMES[i % IBM_MK_STRIDE]
                ));
            }
        }
        if c0.iter().chain(v.iter()).chain(w.iter()).any(|val| !val.is_finite()) {
            return Err(format!("IBM: the reference point or rigid motion of set {id} is not finite"));
        }
        if !(0..=7).contains(&mode) {
            return Err("IBM: mode must be 0 ... 7".to_string());
        }

        if nz == 1 {
            c0[2] = 0.5;
            v[2] = 0.0;
            w[0] = 0.0;
            w[1] = 0.0;
            for mk in payload.chunks_exact_mut(IBM_MK_STRIDE) {
                mk[2] = 0.5;
                mk[5] = 0.0;
                mk[9] = 0.0;
            }
        }

        let id_i32 = id as i32;
        if n == 0 {
            self.sets.remove(&id_i32);
            return Ok(IbmUpdateAction::Removed);
        }

        let s = self.sets.entry(id_i32).or_insert_with(|| IbmSet::new(id_i32));
        let keep = started && s.allocated && s.n == n as u32 && s.mode == mode as u32;
        s.n = n as u32;
        s.mode = mode as u32;
        s.markers = payload;
        s.c0 = c0;
        s.v = v;
        s.w = w;
        s.t0 = t_now;

        if keep {
            Ok(IbmUpdateAction::KeepForces { id: id_i32 })
        } else {
            s.allocated = false;
            s.mean.clear();
            s.mean.resize((n as usize) * IBM_MS_STRIDE, 0.0);
            s.force = [0.0; 3];
            s.torque = [0.0; 3];
            s.nsum = 0;
            Ok(IbmUpdateAction::Reallocate { id: id_i32 })
        }
    }
}

/// Rodrigues vector rotation for axis-angle vector `a` applied to `v`.
#[inline]
pub fn ibm_rotate(a: [f32; 3], v: [f32; 3]) -> [f32; 3] {
    let th2 = a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
    let th = th2.sqrt();
    if th < 1e-9 {
        let cr = cross3(a, v);
        return [v[0] + cr[0], v[1] + cr[1], v[2] + cr[2]];
    }
    let inv = 1.0 / th;
    let k = [a[0] * inv, a[1] * inv, a[2] * inv];
    let c = th.cos();
    let s = th.sin();
    let kv = cross3(k, v);
    let kd = (k[0] * v[0] + k[1] * v[1] + k[2] * v[2]) * (1.0 - c);
    [v[0] * c + kv[0] * s + k[0] * kd, v[1] * c + kv[1] * s + k[1] * kd, v[2] * c + kv[2] * s + k[2] * kd]
}

/// Evaluates marker `i` world position `X`, velocity `V`, and area-weighted outward normal `a*n`
/// at step offset `k = (t - t0) as f32`.
#[inline]
pub fn marker_pose_and_area_normal(
    markers: &[f32],
    i: usize,
    c0: [f32; 3],
    v: [f32; 3],
    w: [f32; 3],
    k: f32,
) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let m = &markers[i * IBM_MK_STRIDE..(i + 1) * IBM_MK_STRIDE];
    let x0 = [m[0], m[1], m[2]];
    let v0 = [m[3], m[4], m[5]];
    let area = m[6];
    let n0 = [m[7], m[8], m[9]];

    let r0 = [x0[0] - c0[0], x0[1] - c0[1], x0[2] - c0[2]];
    let wr = cross3(w, r0);
    let vr = [v0[0] - (v[0] + wr[0]), v0[1] - (v[1] + wr[1]), v0[2] - (v[2] + wr[2])];
    let phi = [w[0] * k, w[1] * k, w[2] * k];
    let ck = [c0[0] + v[0] * k, c0[1] + v[1] * k, c0[2] + v[2] * k];
    let r_disp = [r0[0] + vr[0] * k, r0[1] + vr[1] * k, r0[2] + vr[2] * k];
    let rot_r = ibm_rotate(phi, r_disp);
    let x = [ck[0] + rot_r[0], ck[1] + rot_r[1], ck[2] + rot_r[2]];

    let wxr = cross3(w, rot_r);
    let rot_vr = ibm_rotate(phi, vr);
    let vel = [v[0] + wxr[0] + rot_vr[0], v[1] + wxr[1] + rot_vr[1], v[2] + wxr[2] + rot_vr[2]];
    let rot_n = ibm_rotate(phi, n0);
    let an = [rot_n[0] * area, rot_n[1] * area, rot_n[2] * area];
    (x, vel, an)
}

/// Builds the `6 * n` enclosed-fluid point payload `(X, a * n)` and bounding box `[b0, bn]`
/// for a closed marker set (`mode & IBM_MODE_CLOSED != 0`).
pub fn enclosed_points_and_box(
    set: &IbmSet,
    faces: &[FaceConfig; 6],
    nx: u32,
    ny: u32,
    nz: u32,
    t_now: u64,
) -> Option<(Vec<f32>, [f32; 3], [i32; 3], [u32; 3])> {
    if !set.allocated || !set.is_closed() || set.n == 0 {
        return None;
    }
    let k = t_now.saturating_sub(set.t0) as f32;
    let ck = [set.c0[0] + set.v[0] * k, set.c0[1] + set.v[1] * k, set.c0[2] + set.v[2] * k];
    let mut pts = Vec::with_capacity((set.n as usize) * 6);
    let mut lo = [1e30_f32; 3];
    let mut hi = [-1e30_f32; 3];
    for i in 0..set.n as usize {
        let (x, _, an) = marker_pose_and_area_normal(&set.markers, i, set.c0, set.v, set.w, k);
        pts.extend_from_slice(&[x[0], x[1], x[2], an[0], an[1], an[2]]);
        for c in 0..3 {
            lo[c] = lo[c].min(x[c]);
            hi[c] = hi[c].max(x[c]);
        }
    }

    let dims = [nx as i32, ny as i32, nz as i32];
    let mut b0 = [0_i32; 3];
    let mut bn = [0_u32; 3];
    for c in 0..3 {
        let mut a = (lo[c].floor() as i32) - 2;
        let mut e = (hi[c].ceil() as i32) + 2;
        if periodic_axis(faces, nz, c) {
            e = e.min(a + dims[c] - 1);
        } else {
            a = a.max(0);
            e = e.min(dims[c] - 1);
        }
        b0[c] = a;
        bn[c] = if e >= a { (e - a + 1) as u32 } else { 0 };
    }
    if nz == 1 {
        b0[2] = 0;
        bn[2] = 1;
    }
    if bn[0] == 0 || bn[1] == 0 || bn[2] == 0 {
        return None;
    }
    Some((pts, ck, b0, bn))
}

/// Folds device `dms` (`5 * n`) and `dtot` (`6`) accumulators into `set.mean`, `set.force`,
/// `set.torque` and resets `set.nsum = 0`.
pub fn collect_set_averages(set: &mut IbmSet, dms: &[f32], dtot: &[f32]) {
    if !set.allocated || set.nsum == 0 {
        return;
    }
    let inv = 1.0 / (set.nsum as f64);
    let len = (set.n as usize) * IBM_MS_STRIDE;
    set.mean.resize(len, 0.0);
    for (dst, &src) in set.mean.iter_mut().zip(dms.iter().take(len)) {
        *dst = ((src as f64) * inv) as f32;
    }
    for c in 0..3 {
        set.force[c] = (dtot[c] as f64) * inv;
        set.torque[c] = (dtot[3 + c] as f64) * inv;
    }
    set.nsum = 0;
}

/// Formats the `@@OMP IBMT` reply line.
pub fn format_ibmt_line(set: &IbmSet) -> String {
    format!(
        "@@OMP IBMT {} {:.9} {:.9} {:.9} {:.9} {:.9} {:.9}",
        set.id, set.force[0], set.force[1], set.force[2], set.torque[0], set.torque[1], set.torque[2]
    )
}

/// Formats the `@@OMP IBMP` reply line.
pub fn format_ibmp_line(set: &IbmSet) -> String {
    let e = &set.enclosed;
    format!(
        "@@OMP IBMP {} {:.12} {:.12} {:.12} {:.12} {:.12} {:.12} {:.12} {:.12} {:.12} {:.12} {:.12} {:.12} {:.12}",
        set.id,
        e.vol,
        e.p0[0],
        e.p0[1],
        e.p0[2],
        e.l0[0],
        e.l0[1],
        e.l0[2],
        e.p1[0],
        e.p1[1],
        e.p1[2],
        e.l1[0],
        e.l1[1],
        e.l1[2]
    )
}

/// Host reference wall-shear evaluation matching `ibm_force_kernel`:
///
/// Given relative tangential flow speed `u_t` [lattice units] sampled at wall distance `h` [cells],
/// fluid kinematic viscosity `nu_lat` [cells²/step], local density `rho_lat`, and whether the
/// smooth-wall logarithmic law (`kappa = 0.41`, `B = 5.2`) is active (`log_law`), returns
/// `(u_tau, y_plus, tau_w)` in lattice units (`y_plus = 0.5 * u_tau / nu_lat`, `tau_w = rho * u_tau²`).
#[inline]
pub fn ibm_wall_shear_model(u_t: f32, h: f32, nu_lat: f32, rho_lat: f32, log_law: bool) -> (f32, f32, f32) {
    if !(u_t > 1.0e-9 && h > 0.0 && nu_lat > 0.0) {
        return (0.0, 0.0, 0.0);
    }
    let mut ub = (nu_lat * u_t / h).sqrt();
    if log_law && u_t > 1.0e-6 && (h * u_t / nu_lat).sqrt() > 11.0 {
        for _ in 0..8 {
            let fv = u_t / ub - ((h * ub / nu_lat).ln() / 0.41 + 5.2);
            let df = -u_t / (ub * ub) - 1.0 / (0.41 * ub);
            ub = (ub - fv / df).max(1.0e-9);
        }
    }
    let y_plus = 0.5 * ub / nu_lat;
    let tau_w = rho_lat.max(0.0) * ub * ub;
    (ub, y_plus, tau_w)
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ibm_parse_and_2d_clamp_exact() {
        let mut st = IbmState::default();
        assert!(st.configure(0, 2.0).is_err());
        assert!(st.configure(4, 9.0).is_err());
        st.configure(4, 1.5).unwrap();

        let payload = vec![3.0, 4.0, 9.0, 0.01, -0.02, 0.5, 1.0, 0.0, 1.0, 0.7];
        assert!(
            st.upsert(0, 1, [3.0, 4.0, 5.0], [0.0, 0.0, 1.0], [0.1, 0.2, 0.3], 4, payload.clone(), 1, 0, false, true,)
                .is_err()
        );

        let act = st
            .upsert(0, 1, [3.0, 4.0, 5.0], [0.0, 0.0, 1.0], [0.1, 0.2, 0.3], 4, payload, 1, 10, false, false)
            .unwrap();
        assert_eq!(act, IbmUpdateAction::Reallocate { id: 0 });
        let s = &st.sets[&0];
        assert_eq!(s.c0[2], 0.5);
        assert_eq!(s.v[2], 0.0);
        assert_eq!(s.w, [0.0, 0.0, 0.3]);
        assert_eq!(s.markers[2], 0.5);
        assert_eq!(s.markers[5], 0.0);
        assert_eq!(s.markers[9], 0.0);
    }

    #[test]
    fn rodrigues_kinematics_and_enclosed_box() {
        let half_turn = [0.0_f32, 0.0, std::f32::consts::FRAC_PI_2];
        let mut st = IbmState::default();
        let payload = vec![5.0, 4.0, 0.5, 0.0, std::f32::consts::FRAC_PI_2, 0.0, 1.0, 1.0, 0.0, 0.0];
        st.upsert(
            0,
            1,
            [4.0, 4.0, 0.5],
            [0.0; 3],
            [0.0, 0.0, std::f32::consts::FRAC_PI_2],
            IBM_MODE_CLOSED as i64,
            payload,
            1,
            0,
            true,
            false,
        )
        .unwrap();
        let set = st.sets.get_mut(&0).unwrap();
        set.allocated = true;

        let (x, _v, an) = marker_pose_and_area_normal(&set.markers, 0, set.c0, set.v, set.w, 1.0);
        assert!((x[0] - 4.0).abs() < 1e-5);
        assert!((x[1] - 5.0).abs() < 1e-5);
        assert!((an[1] - 1.0).abs() < 1e-5);

        let rot = ibm_rotate(half_turn, [1.0, 0.0, 0.0]);
        assert!((rot[1] - 1.0).abs() < 1e-5);

        let faces = [FaceConfig::default(); 6];
        let (pts, ck, b0, bn) = enclosed_points_and_box(set, &faces, 16, 16, 1, 1).unwrap();
        assert_eq!(pts.len(), 6);
        assert_eq!(ck, [4.0, 4.0, 0.5]);
        assert_eq!(b0[2], 0);
        assert_eq!(bn[2], 1);
    }

    #[test]
    fn ibm_upsert_actions_cover_keep_reallocate_and_remove() {
        let mut st = IbmState::default();
        let mk = |n: usize| vec![1.0_f32; n * IBM_MK_STRIDE];

        let act = st.upsert(2, 3, [0.0; 3], [0.0; 3], [0.0; 3], 0, mk(3), 4, 0, true, false).unwrap();
        assert_eq!(act, IbmUpdateAction::Reallocate { id: 2 });
        st.sets.get_mut(&2).unwrap().allocated = true;

        let act = st.upsert(2, 3, [1.0, 0.0, 0.0], [0.0; 3], [0.0; 3], 0, mk(3), 4, 5, true, false).unwrap();
        assert_eq!(act, IbmUpdateAction::KeepForces { id: 2 });

        let act = st.upsert(2, 4, [0.0; 3], [0.0; 3], [0.0; 3], 0, mk(4), 4, 6, true, false).unwrap();
        assert_eq!(act, IbmUpdateAction::Reallocate { id: 2 });
        assert!(!st.sets[&2].allocated);
        assert_eq!(st.sets[&2].n, 4);

        let act = st.upsert(2, 0, [0.0; 3], [0.0; 3], [0.0; 3], 0, Vec::new(), 4, 7, true, false).unwrap();
        assert_eq!(act, IbmUpdateAction::Removed);
        assert!(!st.sets.contains_key(&2));
    }

    #[test]
    fn ibm_wall_shear_positive_in_laminar_and_loglaw_shear_flow() {
        // Laminar Couette shear: U = 0.05 at h = 2.0 cells, nu = 0.05, rho = 1.0
        // => tau_w = rho * nu * U / h = 0.00125, u_tau = sqrt(0.00125), y+ = 0.5 * u_tau / nu > 0
        let (u_tau_lam, y_plus_lam, tau_w_lam) = ibm_wall_shear_model(0.05, 2.0, 0.05, 1.0, false);
        assert!(u_tau_lam > 0.0 && y_plus_lam > 0.0 && tau_w_lam > 0.0);
        assert!((tau_w_lam - 0.00125).abs() < 1e-6);
        assert!((y_plus_lam - 0.5 * u_tau_lam / 0.05).abs() < 1e-6);

        // Turbulent log-law shear: U = 0.1 at h = 2.0, nu = 1e-4 => sqrt(h*U/nu) = 44.7 > 11
        let (u_tau_log, y_plus_log, tau_w_log) = ibm_wall_shear_model(0.1, 2.0, 1e-4, 1.0, true);
        assert!(u_tau_log > 0.0 && y_plus_log > 11.0 && tau_w_log > 0.0);
        let lhs = 0.1 / u_tau_log;
        let rhs = (2.0 * u_tau_log / 1e-4).ln() / 0.41 + 5.2;
        assert!((lhs - rhs).abs() < 1e-4, "log-law residual lhs={lhs} rhs={rhs}");
        assert!((tau_w_log - u_tau_log * u_tau_log).abs() < 1e-7);
    }
}
