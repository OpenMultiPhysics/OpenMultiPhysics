//! Template of an OpenMultiPhysics user-code module (plugin ABI 1): a discrete PI controller for a `ctl_wasm` block.
//!
//! The module is `no_std` and imports nothing, which the sandbox requires. Every entry point has the signature
//! `(in_ptr, in_len, out_ptr, out_len) -> status` (lengths in `f64` elements, status 0 = success); export the ones
//! the module implements (`omp_init`, `omp_step`, `omp_property`, `omp_htc`, `omp_friction`, `omp_source`,
//! `omp_kpi`, see `omp/src/usercode/mod.rs` for their inputs and outputs). State lives in statics: a WebAssembly
//! instance is single-threaded and keeps its memory between calls.
#![no_std]

use core::cell::UnsafeCell;

/// Plugin ABI version this module is written for.
const ABI_VERSION: i32 = 1;
/// Doubles the scratch area holds; `omp_alloc` refuses larger requests.
const SCRATCH_LEN: usize = 4096;

/// A cell for statics of a single-threaded WebAssembly module.
struct Global<T>(UnsafeCell<T>);
// SAFETY: a WebAssembly instance without the threads proposal runs one thread.
unsafe impl<T> Sync for Global<T> {}

static SCRATCH: Global<[f64; SCRATCH_LEN]> = Global(UnsafeCell::new([0.0; SCRATCH_LEN]));

struct Pi {
    kp: f64,
    ki: f64,
    u_min: f64,
    u_max: f64,
    integ: f64,
    e_prev: f64,
    last_u: f64,
    first: bool,
}

static PI: Global<Pi> = Global(UnsafeCell::new(Pi { kp: 1.0, ki: 0.0, u_min: -1e300, u_max: 1e300, integ: 0.0, e_prev: 0.0, last_u: 0.0, first: true }));

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    // a panic becomes a trap (`unreachable`): the host reports it as an error of the block
    core::arch::wasm32::unreachable()
}

fn input<'a>(ptr: *const f64, len: i32) -> &'a [f64] {
    // SAFETY: the host passes a region of `len` doubles it got from `omp_alloc`.
    unsafe { core::slice::from_raw_parts(ptr, len.max(0) as usize) }
}

fn output<'a>(ptr: *mut f64, len: i32) -> &'a mut [f64] {
    // SAFETY: see `input`.
    unsafe { core::slice::from_raw_parts_mut(ptr, len.max(0) as usize) }
}

#[no_mangle]
pub extern "C" fn omp_abi_version() -> i32 {
    ABI_VERSION
}

/// Room for `n` doubles, valid until the next call of `omp_alloc`; 0 refuses.
#[no_mangle]
pub extern "C" fn omp_alloc(n: i32) -> i32 {
    if n < 0 || n as usize > SCRATCH_LEN {
        return 0;
    }
    SCRATCH.0.get() as usize as i32
}

/// Parameters `[kp, ki, u_min, u_max]`.
#[no_mangle]
pub extern "C" fn omp_init(in_ptr: *const f64, in_len: i32, _out_ptr: *mut f64, _out_len: i32) -> i32 {
    let p = input(in_ptr, in_len);
    if p.len() < 4 {
        return 2;
    }
    // SAFETY: single-threaded, no other reference to PI is alive.
    let s = unsafe { &mut *PI.0.get() };
    *s = Pi { kp: p[0], ki: p[1], u_min: p[2], u_max: p[3], integ: 0.0, e_prev: 0.0, last_u: 0.0f64.clamp(p[2], p[3]), first: true };
    0
}

/// Inputs `[t, dt, sp, meas]`, output `[u]`.
#[no_mangle]
pub extern "C" fn omp_step(in_ptr: *const f64, in_len: i32, out_ptr: *mut f64, out_len: i32) -> i32 {
    let u_in = input(in_ptr, in_len);
    let y = output(out_ptr, out_len);
    if u_in.len() < 4 || y.is_empty() {
        return 2;
    }
    // SAFETY: single-threaded, no other reference to PI is alive.
    let s = unsafe { &mut *PI.0.get() };
    let dt = u_in[1];
    let e = u_in[2] - u_in[3];
    if !s.first && dt > 0.0 {
        let di = s.ki * s.e_prev * dt;
        let hold = (s.last_u >= s.u_max && di > 0.0) || (s.last_u <= s.u_min && di < 0.0);
        if !hold {
            s.integ += di;
        }
    }
    let u = (s.kp * e + s.integ).clamp(s.u_min, s.u_max);
    s.last_u = u;
    s.e_prev = e;
    s.first = false;
    y[0] = u;
    0
}
