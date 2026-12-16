//! WGSL source of the GPU CSR SpMV and the GPU-resident CG / BiCGStab kernels (Jacobi-preconditioned).
//!
//! One module per precision: the template below is instantiated with `f32` or `f64` (`f64` needs the `SHADER_F64`
//! device feature, which wgpu exposes on Vulkan only). All kernels share one bind group layout:
//!
//! | binding | contents | type |
//! |---|---|---|
//! | 0 | `Params { n, stride, nparts }` | uniform |
//! | 1, 2, 3 | CSR `row_ptr`, `col_idx` (u32) and `vals` (T) | read-only storage |
//! | 4 | `V`: all work vectors, slot `s` at `[s * stride, s * stride + n)` | read-write storage |
//! | 5 | `part`: per-workgroup partial sums of the dot products | read-write storage |
//! | 6 | `sc`: the iteration scalars (see `SC_*`) | read-write storage |
//!
//! Scalars (`alpha`, `beta`, `rho`, ...) never leave the GPU inside a batch of iterations: every dot product is a
//! workgroup tree reduction into `part` followed by a one-workgroup "finalize" kernel that sums the partials and
//! updates `sc`. A kernel that must not run any more (converged, breakdown, iteration limit) sees `sc[SC_FLAG] != 0`
//! and turns its step lengths into 0, so a batch can overshoot the stopping point without changing the iterate.

/// Workgroup size of every kernel.
pub const WG: usize = 256;

// ---- work-vector slots (slot `s` occupies `[s * stride, (s + 1) * stride)` of `V`) ----
pub const SLOT_X: usize = 0;
pub const SLOT_B: usize = 1;
pub const SLOT_R: usize = 2;
/// Inverse Jacobi diagonal (all ones without a preconditioner).
pub const SLOT_DI: usize = 3;
pub const SLOT_P: usize = 4;
/// `A p` (CG) / `A p_hat` (BiCGStab); also the output of the plain SpMV.
pub const SLOT_V: usize = 5;
/// Preconditioned residual (CG) / shadow residual `r_hat` (BiCGStab).
pub const SLOT_Z: usize = 6;
pub const SLOT_PH: usize = 7;
pub const SLOT_S: usize = 8;
pub const SLOT_SH: usize = 9;
pub const SLOT_T: usize = 10;
/// Slots needed by the plain SpMV, CG and BiCGStab.
pub const NSLOTS_SPMV: usize = SLOT_V + 1;
pub const NSLOTS_CG: usize = SLOT_Z + 1;
pub const NSLOTS_BICGSTAB: usize = SLOT_T + 1;

// ---- scalar slots in `sc` ----
pub const SC_RZ: usize = 0;
pub const SC_ALPHA: usize = 1;
pub const SC_BETA: usize = 2;
/// Squared 2-norm of the current residual (recurrence).
pub const SC_RR: usize = 3;
/// Iterations performed so far (a frozen iteration does not count).
pub const SC_ITERS: usize = 4;
/// Squared stopping threshold on `rr`.
pub const SC_T2: usize = 5;
/// 0 running, 1 converged, 2 breakdown, 3 iteration limit.
pub const SC_FLAG: usize = 6;
pub const SC_RHO: usize = 7;
pub const SC_OMEGA: usize = 8;
/// Iteration limit.
pub const SC_MAXIT: usize = 9;
pub const SC_LEN: usize = 16;

/// Kernel entry points; every one becomes a compute pipeline.
pub const ENTRIES: &[&str] = &[
    "spmv_x_v",
    "spmv_p_v_pq",
    "spmv_ph_v_rv",
    "spmv_sh_t_tt", // standalone SpMV + fused SpMV/dot kernels
    "cg_init",
    "cg_init_fin",
    "cg_alpha",
    "cg_update",
    "cg_beta",
    "cg_p", //
    "bi_init",
    "bi_init_fin",
    "bi_p",
    "bi_alpha",
    "bi_s",
    "bi_omega",
    "bi_update",
    "bi_fin",
];

/// WGSL source for `f32` or `f64` arithmetic.
pub fn source(f64_arith: bool) -> String {
    let consts = format!(
        "const S_X: u32 = {SLOT_X}u; const S_B: u32 = {SLOT_B}u; const S_R: u32 = {SLOT_R}u; const S_DI: u32 = {SLOT_DI}u;\n\
         const S_P: u32 = {SLOT_P}u; const S_V: u32 = {SLOT_V}u; const S_Z: u32 = {SLOT_Z}u; const S_PH: u32 = {SLOT_PH}u;\n\
         const S_S: u32 = {SLOT_S}u; const S_SH: u32 = {SLOT_SH}u; const S_T: u32 = {SLOT_T}u;\n\
         const SC_RZ: u32 = {SC_RZ}u; const SC_ALPHA: u32 = {SC_ALPHA}u; const SC_BETA: u32 = {SC_BETA}u;\n\
         const SC_RR: u32 = {SC_RR}u; const SC_ITERS: u32 = {SC_ITERS}u; const SC_T2: u32 = {SC_T2}u;\n\
         const SC_FLAG: u32 = {SC_FLAG}u; const SC_RHO: u32 = {SC_RHO}u; const SC_OMEGA: u32 = {SC_OMEGA}u;\n\
         const SC_MAXIT: u32 = {SC_MAXIT}u;\n"
    );
    let (t, z, one, two, three) =
        if f64_arith { ("f64", "0.0lf", "1.0lf", "2.0lf", "3.0lf") } else { ("f32", "0.0", "1.0", "2.0", "3.0") };
    TEMPLATE
        .replace("@CONSTS@", &consts)
        .replace("@T@", t)
        .replace("@Z@", z)
        .replace("@ONE@", one)
        .replace("@TWO@", two)
        .replace("@THREE@", three)
}

const TEMPLATE: &str = r#"
struct Params { n: u32, stride: u32, nparts: u32, pad: u32 }

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> row_ptr: array<u32>;
@group(0) @binding(2) var<storage, read> col_idx: array<u32>;
@group(0) @binding(3) var<storage, read> vals: array<@T@>;
@group(0) @binding(4) var<storage, read_write> V: array<@T@>;
@group(0) @binding(5) var<storage, read_write> part: array<@T@>;
@group(0) @binding(6) var<storage, read_write> sc: array<@T@>;

@CONSTS@

var<workgroup> sh0: array<@T@, 256>;
var<workgroup> sh1: array<@T@, 256>;

fn at(slot: u32, i: u32) -> u32 { return slot * P.stride + i; }

// ---- reductions: per-workgroup partial sums, then a one-workgroup total ----

fn reduce1(lid: u32, wg: u32, a: @T@) {
    sh0[lid] = a;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid < s) { sh0[lid] = sh0[lid] + sh0[lid + s]; }
        workgroupBarrier();
    }
    if (lid == 0u) { part[wg] = sh0[0]; }
}

fn reduce2(lid: u32, wg: u32, a: @T@, b: @T@) {
    sh0[lid] = a;
    sh1[lid] = b;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid < s) {
            sh0[lid] = sh0[lid] + sh0[lid + s];
            sh1[lid] = sh1[lid] + sh1[lid + s];
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        part[wg] = sh0[0];
        part[P.nparts + wg] = sh1[0];
    }
}

// Sum of part[base .. base + nparts), valid in every invocation of the (single) workgroup.
fn total(lid: u32, base: u32) -> @T@ {
    var acc = @Z@;
    for (var k = lid; k < P.nparts; k = k + 256u) { acc = acc + part[base + k]; }
    sh0[lid] = acc;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid < s) { sh0[lid] = sh0[lid] + sh0[lid + s]; }
        workgroupBarrier();
    }
    let r = sh0[0];
    workgroupBarrier();
    return r;
}

// ---- SpMV: one invocation per row (CSR-scalar) ----

fn spmv_row(src: u32, i: u32) -> @T@ {
    var s = @Z@;
    let e = row_ptr[i + 1u];
    for (var k = row_ptr[i]; k < e; k = k + 1u) {
        s = s + vals[k] * V[at(src, col_idx[k])];
    }
    return s;
}

@compute @workgroup_size(256)
fn spmv_x_v(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= P.n) { return; }
    V[at(S_V, g.x)] = spmv_row(S_X, g.x);
}

// ======================================================================================================
// Preconditioned CG.  Slots: X, B, R, DI, P, V (= A p), Z.
// ======================================================================================================

// v = A x, r = b - v, z = D^-1 r, p = z; partials of r.z and r.r
@compute @workgroup_size(256)
fn cg_init(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_index) lid: u32,
           @builtin(workgroup_id) w: vec3<u32>) {
    var rz = @Z@;
    var rr = @Z@;
    if (g.x < P.n) {
        let i = g.x;
        let ax = spmv_row(S_X, i);
        V[at(S_V, i)] = ax;
        let r = V[at(S_B, i)] - ax;
        let z = V[at(S_DI, i)] * r;
        V[at(S_R, i)] = r;
        V[at(S_Z, i)] = z;
        V[at(S_P, i)] = z;
        rz = r * z;
        rr = r * r;
    }
    reduce2(lid, w.x, rz, rr);
}

@compute @workgroup_size(256)
fn cg_init_fin(@builtin(local_invocation_index) lid: u32) {
    let rz = total(lid, 0u);
    let rr = total(lid, P.nparts);
    if (lid == 0u) {
        sc[SC_RZ] = rz;
        sc[SC_RR] = rr;
        sc[SC_ALPHA] = @Z@;
        sc[SC_BETA] = @Z@;
        sc[SC_ITERS] = @Z@;
        sc[SC_FLAG] = select(@Z@, @ONE@, rr <= sc[SC_T2]);
    }
}

// Fused v = A p and partials of p.(A p)
@compute @workgroup_size(256)
fn spmv_p_v_pq(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_index) lid: u32,
               @builtin(workgroup_id) w: vec3<u32>) {
    var pq = @Z@;
    if (g.x < P.n) {
        let i = g.x;
        let v = spmv_row(S_P, i);
        V[at(S_V, i)] = v;
        pq = V[at(S_P, i)] * v;
    }
    reduce1(lid, w.x, pq);
}

// alpha = rz / (p.Ap); non-positive curvature is a breakdown
@compute @workgroup_size(256)
fn cg_alpha(@builtin(local_invocation_index) lid: u32) {
    let pq = total(lid, 0u);
    if (lid == 0u) {
        var fl = sc[SC_FLAG];
        if (fl == @Z@ && sc[SC_ITERS] >= sc[SC_MAXIT]) {
            fl = @THREE@;
            sc[SC_FLAG] = fl;
        }
        var al = @Z@;
        if (fl == @Z@) {
            if (pq > @Z@) {
                al = sc[SC_RZ] / pq;
                sc[SC_ITERS] = sc[SC_ITERS] + @ONE@;
            } else {
                sc[SC_FLAG] = @TWO@;
            }
        }
        sc[SC_ALPHA] = al;
    }
}

// x += alpha p, r -= alpha A p, z = D^-1 r; partials of r.z and r.r
@compute @workgroup_size(256)
fn cg_update(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_index) lid: u32,
             @builtin(workgroup_id) w: vec3<u32>) {
    let al = sc[SC_ALPHA];
    var rz = @Z@;
    var rr = @Z@;
    if (g.x < P.n) {
        let i = g.x;
        V[at(S_X, i)] = V[at(S_X, i)] + al * V[at(S_P, i)];
        let r = V[at(S_R, i)] - al * V[at(S_V, i)];
        let z = V[at(S_DI, i)] * r;
        V[at(S_R, i)] = r;
        V[at(S_Z, i)] = z;
        rz = r * z;
        rr = r * r;
    }
    reduce2(lid, w.x, rz, rr);
}

// beta = rz_new / rz_old; convergence test on the recurrence residual
@compute @workgroup_size(256)
fn cg_beta(@builtin(local_invocation_index) lid: u32) {
    let rzn = total(lid, 0u);
    let rr = total(lid, P.nparts);
    if (lid == 0u) {
        var be = @Z@;
        if (sc[SC_FLAG] == @Z@) {
            let rzo = sc[SC_RZ];
            if (rzo != @Z@) { be = rzn / rzo; }
            sc[SC_RZ] = rzn;
            sc[SC_RR] = rr;
            if (rr <= sc[SC_T2]) { sc[SC_FLAG] = @ONE@; }
        }
        sc[SC_BETA] = be;
    }
}

// p = z + beta p
@compute @workgroup_size(256)
fn cg_p(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x < P.n) {
        V[at(S_P, g.x)] = V[at(S_Z, g.x)] + sc[SC_BETA] * V[at(S_P, g.x)];
    }
}

// ======================================================================================================
// Right-preconditioned BiCGStab.  Slots: X, B, R, DI, P, V, Z (= r_hat), PH, S, SH, T.
// ======================================================================================================

// r = b - A x, r_hat = r, p = v = 0; partials of r.r
@compute @workgroup_size(256)
fn bi_init(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_index) lid: u32,
           @builtin(workgroup_id) w: vec3<u32>) {
    var rr = @Z@;
    if (g.x < P.n) {
        let i = g.x;
        let ax = spmv_row(S_X, i);
        let r = V[at(S_B, i)] - ax;
        V[at(S_R, i)] = r;
        V[at(S_Z, i)] = r;
        V[at(S_P, i)] = @Z@;
        V[at(S_V, i)] = @Z@;
        rr = r * r;
    }
    reduce1(lid, w.x, rr);
}

@compute @workgroup_size(256)
fn bi_init_fin(@builtin(local_invocation_index) lid: u32) {
    let rr = total(lid, 0u);
    if (lid == 0u) {
        sc[SC_RR] = rr;
        sc[SC_RHO] = rr;
        sc[SC_ALPHA] = @ONE@;
        sc[SC_OMEGA] = @ONE@;
        sc[SC_BETA] = @Z@;
        sc[SC_ITERS] = @Z@;
        sc[SC_FLAG] = select(@Z@, @ONE@, rr <= sc[SC_T2]);
    }
}

// p = r + beta (p - omega v), p_hat = D^-1 p
@compute @workgroup_size(256)
fn bi_p(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x < P.n) {
        let i = g.x;
        let p = V[at(S_R, i)] + sc[SC_BETA] * (V[at(S_P, i)] - sc[SC_OMEGA] * V[at(S_V, i)]);
        V[at(S_P, i)] = p;
        V[at(S_PH, i)] = V[at(S_DI, i)] * p;
    }
}

// Fused v = A p_hat and partials of r_hat.v
@compute @workgroup_size(256)
fn spmv_ph_v_rv(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_index) lid: u32,
                @builtin(workgroup_id) w: vec3<u32>) {
    var rv = @Z@;
    if (g.x < P.n) {
        let i = g.x;
        let v = spmv_row(S_PH, i);
        V[at(S_V, i)] = v;
        rv = V[at(S_Z, i)] * v;
    }
    reduce1(lid, w.x, rv);
}

// alpha = rho / (r_hat.v)
@compute @workgroup_size(256)
fn bi_alpha(@builtin(local_invocation_index) lid: u32) {
    let rv = total(lid, 0u);
    if (lid == 0u) {
        var fl = sc[SC_FLAG];
        if (fl == @Z@ && sc[SC_ITERS] >= sc[SC_MAXIT]) {
            fl = @THREE@;
            sc[SC_FLAG] = fl;
        }
        var al = @Z@;
        if (fl == @Z@) {
            if (rv != @Z@) {
                al = sc[SC_RHO] / rv;
                sc[SC_ITERS] = sc[SC_ITERS] + @ONE@;
            } else {
                sc[SC_FLAG] = @TWO@;
            }
        }
        sc[SC_ALPHA] = al;
    }
}

// s = r - alpha v, s_hat = D^-1 s
@compute @workgroup_size(256)
fn bi_s(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x < P.n) {
        let i = g.x;
        let s = V[at(S_R, i)] - sc[SC_ALPHA] * V[at(S_V, i)];
        V[at(S_S, i)] = s;
        V[at(S_SH, i)] = V[at(S_DI, i)] * s;
    }
}

// Fused t = A s_hat and partials of t.s and t.t
@compute @workgroup_size(256)
fn spmv_sh_t_tt(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_index) lid: u32,
                @builtin(workgroup_id) w: vec3<u32>) {
    var ts = @Z@;
    var tt = @Z@;
    if (g.x < P.n) {
        let i = g.x;
        let t = spmv_row(S_SH, i);
        V[at(S_T, i)] = t;
        ts = t * V[at(S_S, i)];
        tt = t * t;
    }
    reduce2(lid, w.x, ts, tt);
}

// omega = (t.s) / (t.t)
@compute @workgroup_size(256)
fn bi_omega(@builtin(local_invocation_index) lid: u32) {
    let ts = total(lid, 0u);
    let tt = total(lid, P.nparts);
    if (lid == 0u) {
        var om = @Z@;
        if (sc[SC_FLAG] == @Z@ && tt > @Z@) { om = ts / tt; }
        sc[SC_OMEGA] = om;
    }
}

// x += alpha p_hat + omega s_hat, r = s - omega t; partials of r_hat.r and r.r
@compute @workgroup_size(256)
fn bi_update(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_index) lid: u32,
             @builtin(workgroup_id) w: vec3<u32>) {
    let al = sc[SC_ALPHA];
    let om = sc[SC_OMEGA];
    var rho = @Z@;
    var rr = @Z@;
    if (g.x < P.n) {
        let i = g.x;
        V[at(S_X, i)] = V[at(S_X, i)] + al * V[at(S_PH, i)] + om * V[at(S_SH, i)];
        let r = V[at(S_S, i)] - om * V[at(S_T, i)];
        V[at(S_R, i)] = r;
        rho = V[at(S_Z, i)] * r;
        rr = r * r;
    }
    reduce2(lid, w.x, rho, rr);
}

// beta = (rho_new / rho) (alpha / omega); convergence test on the recurrence residual
@compute @workgroup_size(256)
fn bi_fin(@builtin(local_invocation_index) lid: u32) {
    let rhon = total(lid, 0u);
    let rr = total(lid, P.nparts);
    if (lid == 0u) {
        var be = @Z@;
        if (sc[SC_FLAG] == @Z@) {
            let om = sc[SC_OMEGA];
            let rho = sc[SC_RHO];
            sc[SC_RR] = rr;
            if (rr <= sc[SC_T2]) {
                sc[SC_FLAG] = @ONE@;
            } else if (om == @Z@ || rho == @Z@) {
                sc[SC_FLAG] = @TWO@;
            } else {
                be = (rhon / rho) * (sc[SC_ALPHA] / om);
            }
            sc[SC_RHO] = rhon;
        }
        sc[SC_BETA] = be;
    }
}
"#;
