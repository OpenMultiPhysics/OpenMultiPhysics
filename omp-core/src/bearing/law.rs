//! Force laws between two bodies evaluated in Rust and applied by Chrono as a `ChLoadBodyBody`
//! (the bridge class `OmpLoadBodyBodyLaw`, numerical Jacobian).
//!
//! The bridge passes the relative motion of the load frame on body A (inner ring, journal, shaft)
//! with respect to the load frame on body B (outer ring, bushing, housing), expressed in frame B,
//! and receives the wrench that acts on body A, expressed in frame B about the origin of frame A.
//! Chrono applies the opposite wrench to body B.
//!
//! C callback layout (`omp_bodybody_law_add`):
//! * `input[13]` = relative position [m], rotation [rad], velocity [m/s], angular velocity
//!   [rad/s] of frame A in frame B, time [s]. The rotation is given as the tilts of the z axis of A
//!   about x and y (γx = -z_A·y, γy = z_A·x) and the angle of the x axis of A about z (the spin,
//!   in (-π, π]), which stay meaningful at any spin angle;
//! * `mode` 0: `out[0..6]` = force [N] and torque [N m] on A; mode 1: `out[0..n]` = the diagnostic
//!   values named by [`BodyLaw::channels`]; mode 2: commit the state at the start of a time step
//!   (called once per step before it is integrated, never during the Jacobian evaluation); mode 3:
//!   optional analytic wrench and local 6x6 tangent matrices (`out[0..6]` = wrench, `out[6..42]` =
//!   row-major `K_loc = -dw/dq_rel`, `out[42..78]` = row-major `C_loc = -dw/du_rel`; returns `0`
//!   when supported, `1` to fall back to Chrono's numerical Jacobian).

use std::os::raw::{c_int, c_void};

/// Number of `f64` in the callback input.
pub const IN_LEN: usize = 13;

/// Relative motion of frame A with respect to frame B, in frame B (z = bearing axis).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RelState {
    /// position of the origin of A [m]
    pub pos: [f64; 3],
    /// tilts of the z axis of A about x and y, and the spin angle of A about z in (-π, π] [rad]
    pub rot: [f64; 3],
    /// velocity of the origin of A [m/s]
    pub vel: [f64; 3],
    /// angular velocity of A [rad/s]
    pub angvel: [f64; 3],
    /// time [s]
    pub t: f64,
}

impl RelState {
    /// Reads the callback input layout.
    pub fn from_slice(i: &[f64]) -> RelState {
        let g = |k: usize| -> f64 { i.get(k).copied().unwrap_or(0.0) };
        RelState {
            pos: [g(0), g(1), g(2)],
            rot: [g(3), g(4), g(5)],
            vel: [g(6), g(7), g(8)],
            angvel: [g(9), g(10), g(11)],
            t: g(12),
        }
    }

    /// Writes the callback input layout.
    pub fn to_array(&self) -> [f64; IN_LEN] {
        let mut o = [0.0f64; IN_LEN];
        o[0..3].copy_from_slice(&self.pos);
        o[3..6].copy_from_slice(&self.rot);
        o[6..9].copy_from_slice(&self.vel);
        o[9..12].copy_from_slice(&self.angvel);
        o[12] = self.t;
        o
    }
}

/// A force law between two bodies.
pub trait BodyLaw: Send {
    /// Force [N] (0..3) and torque [N m] (3..6) on body A, in frame B, about the origin of frame A.
    fn wrench(&self, s: &RelState) -> [f64; 6];
    /// Names and units of the diagnostic values written by [`BodyLaw::diagnostics`].
    fn channels(&self) -> Vec<(&'static str, &'static str)>;
    /// Diagnostic values at the state `s` (`out.len()` = number of channels).
    fn diagnostics(&self, s: &RelState, out: &mut [f64]);
    /// Accepts the state at the start of a time step (for laws with internal state, such as the
    /// unwrapped cage angle of a rolling bearing). The default does nothing.
    fn commit(&mut self, _s: &RelState) {}
    /// Optional analytic wrench and local 6×6 stiffness/damping matrices `(wrench, K_loc, C_loc)`
    /// at state `s`, where `K_loc[i][j] = -∂wrench[i]/∂q_rel[j]` and
    /// `C_loc[i][j] = -∂wrench[i]/∂u_rel[j]` in frame B (`[x, y, z, rx, ry, rz]`).
    /// Returning `None` falls back to Chrono's numerical finite-difference Jacobian.
    fn wrench_and_jacobian(&self, _s: &RelState) -> Option<([f64; 6], [[f64; 6]; 6], [[f64; 6]; 6])> {
        None
    }
}

/// Callback signature of `omp_bodybody_law_add`.
pub type LawFn =
    unsafe extern "C" fn(ctx: *mut c_void, mode: c_int, input: *const f64, out: *mut f64, nout: c_int) -> c_int;
/// Destructor of the callback context (called by the bridge when the load is destroyed).
pub type FreeFn = unsafe extern "C" fn(ctx: *mut c_void);

/// Owning handle of a boxed law passed to the bridge: `omp_bodybody_law_add` takes ownership of
/// `ctx` and frees it with `free` when the load is destroyed, or at once when the call fails.
pub struct Handle {
    pub ctx: *mut c_void,
    pub call: LawFn,
    pub free: FreeFn,
    /// number of diagnostic values
    pub n_diag: usize,
}

/// Moves `law` to the heap and returns the handle for the bridge.
pub fn into_handle(law: Box<dyn BodyLaw>) -> Handle {
    let n_diag = law.channels().len();
    let outer: Box<Box<dyn BodyLaw>> = Box::new(law);
    Handle { ctx: Box::into_raw(outer) as *mut c_void, call: law_call, free: law_free, n_diag }
}

/// Calls the law behind a handle context like the bridge does (for tests and diagnostics).
///
/// # Safety
/// `ctx` must come from [`into_handle`] and not have been freed.
pub unsafe fn call(ctx: *mut c_void, mode: i32, s: &RelState, out: &mut [f64]) -> i32 {
    let input = s.to_array();
    // SAFETY: Caller guarantees `ctx` is a live `into_handle` pointer; `input` and `out` are valid slices.
    unsafe { law_call(ctx, mode as c_int, input.as_ptr(), out.as_mut_ptr(), out.len() as c_int) }
}

unsafe extern "C" fn law_call(ctx: *mut c_void, mode: c_int, input: *const f64, out: *mut f64, nout: c_int) -> c_int {
    if ctx.is_null() || input.is_null() || (out.is_null() && mode != 2) {
        return -1;
    }
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> c_int {
        let law: &mut Box<dyn BodyLaw> = unsafe { &mut *(ctx as *mut Box<dyn BodyLaw>) };
        let s = RelState::from_slice(unsafe { std::slice::from_raw_parts(input, IN_LEN) });
        match mode {
            0 => {
                let o = unsafe { std::slice::from_raw_parts_mut(out, nout.max(0) as usize) };
                let w = law.wrench(&s);
                for (k, v) in o.iter_mut().take(6).enumerate() {
                    *v = if w[k].is_finite() { w[k] } else { 0.0 };
                }
                0
            }
            1 => {
                let o = unsafe { std::slice::from_raw_parts_mut(out, nout.max(0) as usize) };
                for v in o.iter_mut() {
                    *v = 0.0;
                }
                law.diagnostics(&s, o);
                0
            }
            2 => {
                law.commit(&s);
                0
            }
            3 => {
                if nout < 78 {
                    return -1;
                }
                let Some((w, k, c)) = law.wrench_and_jacobian(&s) else {
                    return 1;
                };
                let o = unsafe { std::slice::from_raw_parts_mut(out, 78) };
                for idx in 0..6 {
                    o[idx] = if w[idx].is_finite() { w[idx] } else { 0.0 };
                }
                for i in 0..6 {
                    for j in 0..6 {
                        let kv = k[i][j];
                        let cv = c[i][j];
                        o[6 + i * 6 + j] = if kv.is_finite() { kv } else { 0.0 };
                        o[42 + i * 6 + j] = if cv.is_finite() { cv } else { 0.0 };
                    }
                }
                0
            }
            _ => -1,
        }
    }));
    r.unwrap_or(-1)
}

unsafe extern "C" fn law_free(ctx: *mut c_void) {
    if !ctx.is_null() {
        drop(unsafe { Box::from_raw(ctx as *mut Box<dyn BodyLaw>) });
    }
}

/// Wraps an angle to (-π, π].
pub fn wrap_pi(a: f64) -> f64 {
    let two_pi = 2.0 * std::f64::consts::PI;
    let mut x = (a + std::f64::consts::PI).rem_euclid(two_pi) - std::f64::consts::PI;
    if x <= -std::f64::consts::PI {
        x += two_pi;
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Spring {
        k: f64,
        commits: usize,
    }

    impl BodyLaw for Spring {
        fn wrench(&self, s: &RelState) -> [f64; 6] {
            [-self.k * s.pos[0], -self.k * s.pos[1], -self.k * s.pos[2], 0.0, 0.0, 0.0]
        }
        fn channels(&self) -> Vec<(&'static str, &'static str)> {
            vec![("commits", "-"), ("x", "m")]
        }
        fn diagnostics(&self, s: &RelState, out: &mut [f64]) {
            out[0] = self.commits as f64;
            out[1] = s.pos[0];
        }
        fn commit(&mut self, _s: &RelState) {
            self.commits += 1;
        }
    }

    #[test]
    fn handle_roundtrip_calls_and_frees_the_law() {
        let h = into_handle(Box::new(Spring { k: 10.0, commits: 0 }));
        assert_eq!(h.n_diag, 2);
        let s = RelState { pos: [0.1, -0.2, 0.0], t: 1.0, ..Default::default() };
        let mut w = [0.0f64; 6];
        assert_eq!(unsafe { call(h.ctx, 0, &s, &mut w) }, 0);
        assert!((w[0] + 1.0).abs() < 1e-12 && (w[1] - 2.0).abs() < 1e-12);
        assert_eq!(unsafe { call(h.ctx, 2, &s, &mut []) }, 0);
        let mut d = [0.0f64; 2];
        assert_eq!(unsafe { call(h.ctx, 1, &s, &mut d) }, 0);
        assert_eq!(d, [1.0, 0.1]);
        assert_eq!(unsafe { call(h.ctx, 7, &s, &mut d) }, -1);
        unsafe { (h.free)(h.ctx) };
    }

    #[test]
    fn wrap_pi_range() {
        for a in [-7.0f64, -3.2, -std::f64::consts::PI, 0.0, 3.0, std::f64::consts::PI, 9.5] {
            let w = wrap_pi(a);
            assert!(w > -std::f64::consts::PI - 1e-15 && w <= std::f64::consts::PI + 1e-15, "{a} -> {w}");
            assert!(
                ((a - w) / (2.0 * std::f64::consts::PI)).fract().abs() < 1e-12
                    || ((a - w) / (2.0 * std::f64::consts::PI)).fract().abs() > 1.0 - 1e-12
            );
        }
    }
}
