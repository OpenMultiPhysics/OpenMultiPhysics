//! Surface-patch pressure quadrature (`eval_hydroelastic_pair`) for hydroelastic contact.
//!
//! # Governing Equations (SI units)
//! Given a body pair $(A, B)$ with world poses/velocities [`BodyKin`], signed distance fields
//! [`HydroSdf`], and triangulated surface quadrature meshes [`SurfaceQuadMesh`]:
//!
//! 1. **Hydroelastic static pressure** (Elandt et al. 2019; Masterjohn et al. 2022):
//!    $$p_i = E_h \, \frac{\max(0,\, -\phi(\mathbf{x}_i))}{d_{\mathrm{ref}}} \quad [\mathrm{Pa}]$$
//! 2. **Hunt & Crossley (1975) normal contact dissipation**:
//!    $$\dot{\delta}_{n,i} = -\mathbf{v}_{\mathrm{rel},i} \cdot \hat{\mathbf{n}}_i, \qquad
//!      p_{\mathrm{eff},i} = p_i \, \max\!\big(0,\, 1 + d \cdot \dot{\delta}_{n,i}\big) \quad [\mathrm{Pa}]$$
//! 3. **Opposing-normal projected element area & 3-point triangle Gauss quadrature**:
//!    $$A_{\mathrm{eff},i} = w_i \, \max\!\big(0,\, -\hat{\mathbf{n}}_A(\mathbf{x}_i)\cdot\hat{\mathbf{n}}_B\big) \quad [\mathrm{m}^2]$$
//! 4. **Normal and regularized Coulomb tangential tractions**:
//!    $$\mathbf{f}_{n,i} = p_{\mathrm{eff},i}\, A_{\mathrm{eff},i}\, \hat{\mathbf{n}}_i, \qquad
//!      \mathbf{f}_{t,i} = -\mu\, p_{\mathrm{eff},i}\, A_{\mathrm{eff},i}\, \tanh\!\left(\frac{\|\mathbf{v}_{t,i}\|}{v_\varepsilon}\right)\hat{\mathbf{v}}_{t,i} \quad [\mathrm{N}]$$
//! 5. **Action–reaction wrench closure**:
//!    $$\mathbf{F}_A + \mathbf{F}_B = \mathbf{0}, \qquad \mathbf{M}_A^{(O)} + \mathbf{M}_B^{(O)} = \mathbf{0}.$$
//!
//! # References
//! - Elandt, R., Drumwright, E., Sherman, M., & Ruina, A. (2019). *A pressure field model for fast,
//!   robust approximation of net contact force and moment between nominally rigid objects*. IEEE/RSJ IROS.
//! - Masterjohn, J., Guoy, D., Shepherd, J., & Castro, A. (2022). *Velocity level approximation of
//!   pressure field contact patches*. IEEE Robot. Autom. Lett. 7(4), 11593–11600.
//! - Hunt, K. H., & Crossley, F. R. E. (1975). *Coefficient of restitution interpreted as damping
//!   in vibroimpact*. ASME J. Appl. Mech. 42(2), 440–445.

use super::sdf::{
    HydroSdf, MeshBlock, SurfaceQuadMesh, add3, box_dist2, clip_tri_halfspace, cross3, dot3,
    eval_threaded_screw_grad, norm3, qconj, qmul, qnorm, qrot, scale3, screw_profile_params,
    sub3, wrap_period,
};
use rayon::prelude::*;
use std::f64::consts::TAU;

/// World-frame rigid-body kinematic state at its reference origin.
#[derive(Clone, Copy, Debug)]
pub struct BodyKin {
    /// Reference-frame origin in world coordinates [m].
    pub pos: [f64; 3],
    /// Reference-frame orientation quaternion `(w, x, y, z)`.
    pub quat: [f64; 4],
    /// Reference-frame linear velocity in world coordinates [m/s].
    pub vel: [f64; 3],
    /// Angular velocity in world coordinates [rad/s].
    pub angvel: [f64; 3],
}

impl Default for BodyKin {
    fn default() -> Self {
        Self {
            pos: [0.0; 3],
            quat: [1.0, 0.0, 0.0, 0.0],
            vel: [0.0; 3],
            angvel: [0.0; 3],
        }
    }
}

impl BodyKin {
    /// Transforms a local point into world coordinates.
    #[inline]
    pub fn world_point(&self, local: [f64; 3]) -> [f64; 3] {
        add3(self.pos, qrot(self.quat, local))
    }

    /// Transforms a world point into body-local coordinates.
    #[inline]
    pub fn local_point(&self, world: [f64; 3]) -> [f64; 3] {
        qrot(qconj(self.quat), sub3(world, self.pos))
    }

    /// Transforms a local direction into world coordinates.
    #[inline]
    pub fn world_dir(&self, local: [f64; 3]) -> [f64; 3] {
        qrot(self.quat, local)
    }

    /// World velocity of a material point fixed to this body at world position `x_w`.
    #[inline]
    pub fn point_vel(&self, x_w: [f64; 3]) -> [f64; 3] {
        add3(self.vel, cross3(self.angvel, sub3(x_w, self.pos)))
    }
}

/// Constitutive and quadrature parameters for hydroelastic contact.
#[derive(Clone, Copy, Debug)]
pub struct HydroContactParams {
    /// Hydroelastic elastic modulus $E_h$ [Pa].
    pub hydro_modulus: f64,
    /// Characteristic compliant layer thickness $d_{\mathrm{ref}}$ [m] (`<= 0` = auto-derived).
    pub d_ref: f64,
    /// Hunt & Crossley nonlinear dissipation factor $d$ [s/m].
    pub dissipation: f64,
    /// Coulomb friction coefficient $\mu \ge 0$ [-].
    pub friction: f64,
    /// Smooth tangential friction transition velocity $v_\varepsilon > 0$ [m/s].
    pub v_eps: f64,
    /// Maximum adaptive 1-to-4 subdivision depth on boundary-straddling triangles.
    pub max_adapt: usize,
}

impl Default for HydroContactParams {
    fn default() -> Self {
        Self {
            hydro_modulus: 1.0e6,
            d_ref: 0.0,
            dissipation: 0.2,
            friction: 0.3,
            v_eps: 1.0e-3,
            max_adapt: 2,
        }
    }
}

/// Result of evaluating one hydroelastic contact pair at a given instant.
#[derive(Clone, Copy, Debug, Default)]
pub struct HydroContactEval {
    /// Net contact force acting on body A in world frame [N].
    pub force_a: [f64; 3],
    /// Net contact torque acting on body A about `kin_a.pos` in world frame [N·m].
    pub torque_a: [f64; 3],
    /// Net contact force acting on body B in world frame [N] (`= -force_a`).
    pub force_b: [f64; 3],
    /// Net contact torque acting on body B about `kin_b.pos` in world frame [N·m].
    pub torque_b: [f64; 3],
    /// Summed normal contact force magnitude $\sum_i p_{\mathrm{eff},i} A_{\mathrm{eff},i}$ [N].
    pub fn_sum: f64,
    /// Summed tangential friction force magnitude $\sum_i \|\mathbf{f}_{t,i}\|$ [N].
    pub ft_sum: f64,
    /// Total active projected contact patch area $A_p$ [m²].
    pub patch_area: f64,
    /// Peak effective contact pressure $p_{\max}$ [Pa].
    pub peak_pressure: f64,
    /// Maximum geometric penetration depth $\max_i(-\phi_i)$ [m].
    pub max_penetration: f64,
    /// Pressure-weighted contact patch centroid in world coordinates [m].
    pub pressure_centroid: [f64; 3],
}

#[derive(Default)]
struct Accum {
    f_s: [f64; 3],
    t_s: [f64; 3],
    fn_sum: f64,
    ft_sum: f64,
    area_sum: f64,
    p_max: f64,
    pen_max: f64,
    cp_num_s: [f64; 3],
    cp_den: f64,
}

impl Accum {
    #[inline]
    fn merge(mut self, other: Self) -> Self {
        self.f_s = add3(self.f_s, other.f_s);
        self.t_s = add3(self.t_s, other.t_s);
        self.fn_sum += other.fn_sum;
        self.ft_sum += other.ft_sum;
        self.area_sum += other.area_sum;
        if other.p_max > self.p_max {
            self.p_max = other.p_max;
        }
        if other.pen_max > self.pen_max {
            self.pen_max = other.pen_max;
        }
        self.cp_num_s = add3(self.cp_num_s, other.cp_num_s);
        self.cp_den += other.cp_den;
        self
    }
}

/// Precomputed rigid transform and relative velocity operator mapping `mesh`-local coordinates
/// directly into `sdf`-local coordinates for one quadrature pass.
struct RelXform {
    q_rel: [f64; 4],
    p_rel: [f64; 3],
    /// Element-wise absolute value of the 3x3 rotation matrix of `q_rel` (for tight OBB-to-AABB culling).
    rot_abs: [[f64; 3]; 3],
    v_rel0: [f64; 3],
    w_rel_in_sdf: [f64; 3],
}

impl RelXform {
    #[inline]
    fn from_pair(kin_mesh: &BodyKin, kin_sdf: &BodyKin) -> Self {
        let qs_inv = qconj(kin_sdf.quat);
        let q_rel = qnorm(qmul(qs_inv, kin_mesh.quat));
        let p_rel = qrot(qs_inv, sub3(kin_mesh.pos, kin_sdf.pos));
        let c0 = qrot(q_rel, [1.0, 0.0, 0.0]);
        let c1 = qrot(q_rel, [0.0, 1.0, 0.0]);
        let c2 = qrot(q_rel, [0.0, 0.0, 1.0]);
        let rot_abs = [
            [c0[0].abs(), c1[0].abs(), c2[0].abs()],
            [c0[1].abs(), c1[1].abs(), c2[1].abs()],
            [c0[2].abs(), c1[2].abs(), c2[2].abs()],
        ];
        let w_mesh_in_sdf = qrot(qs_inv, kin_mesh.angvel);
        let w_sdf_in_sdf = qrot(qs_inv, kin_sdf.angvel);
        let v_rel0 = sub3(
            qrot(qs_inv, sub3(kin_mesh.vel, kin_sdf.vel)),
            cross3(w_mesh_in_sdf, p_rel),
        );
        let w_rel_in_sdf = sub3(w_mesh_in_sdf, w_sdf_in_sdf);
        Self {
            q_rel,
            p_rel,
            rot_abs,
            v_rel0,
            w_rel_in_sdf,
        }
    }

    #[inline]
    fn obb_disjoint_from_aabb(&self, cen_s: [f64; 3], half_local: [f64; 3], lo: [f64; 3], hi: [f64; 3]) -> bool {
        let hz = self.rot_abs[2][0] * half_local[0]
            + self.rot_abs[2][1] * half_local[1]
            + self.rot_abs[2][2] * half_local[2];
        if cen_s[2] + hz < lo[2] || cen_s[2] - hz > hi[2] {
            return true;
        }
        let hx = self.rot_abs[0][0] * half_local[0]
            + self.rot_abs[0][1] * half_local[1]
            + self.rot_abs[0][2] * half_local[2];
        if cen_s[0] + hx < lo[0] || cen_s[0] - hx > hi[0] {
            return true;
        }
        let hy = self.rot_abs[1][0] * half_local[0]
            + self.rot_abs[1][1] * half_local[1]
            + self.rot_abs[1][2] * half_local[2];
        cen_s[1] + hy < lo[1] || cen_s[1] - hy > hi[1]
    }

    #[inline]
    fn point(&self, local_mesh: [f64; 3]) -> [f64; 3] {
        add3(self.p_rel, qrot(self.q_rel, local_mesh))
    }

    #[inline]
    fn rel_vel_at(&self, x_s: [f64; 3]) -> [f64; 3] {
        add3(self.v_rel0, cross3(self.w_rel_in_sdf, x_s))
    }
}

struct PassCtx<'a> {
    xform: &'a RelXform,
    sdf: &'a HydroSdf,
    sdf_bounds: Option<([f64; 3], [f64; 3])>,
    mesh_sdf: Option<&'a HydroSdf>,
    d_ref: f64,
    eh: f64,
    diss: f64,
    mu: f64,
    v_eps: f64,
}

#[inline]
fn process_leaf_sdf(
    a_s: [f64; 3],
    b_s: [f64; 3],
    c_s: [f64; 3],
    ctx: &PassCtx<'_>,
    acc: &mut Accum,
) {
    let cr = cross3(sub3(b_s, a_s), sub3(c_s, a_s));
    let cr_n = norm3(cr);
    let area = 0.5 * cr_n;
    if area < 1e-18 {
        return;
    }
    let n_mesh_s = scale3(cr, 1.0 / cr_n);

    // Interior 3-point degree-2 triangle Gauss quadrature (barycentric 2/3, 1/6, 1/6): exact for
    // quadratic integrands (linear pressure and moment fields) and strictly interior to clipped
    // boundary triangles so points never fall on the phi = 0 contour.
    let q_pts = [
        scale3(add3(scale3(a_s, 4.0), add3(b_s, c_s)), 1.0 / 6.0),
        scale3(add3(scale3(b_s, 4.0), add3(c_s, a_s)), 1.0 / 6.0),
        scale3(add3(scale3(c_s, 4.0), add3(a_s, b_s)), 1.0 / 6.0),
    ];
    let w_q = area / 3.0;

    for x_s in q_pts {
        let (phi, n_sdf_s) = ctx.sdf.eval_grad(x_s);
        if phi >= 0.0 {
            continue;
        }
        let pen = -phi;
        // Project onto opposing normal face to eliminate tangential side-wall hydrostatic artifacts
        let align = (-dot3(n_sdf_s, n_mesh_s)).max(0.0);
        if align <= 1e-9 {
            continue;
        }
        let a_eff = w_q * align;
        let p_stat = ctx.eh * pen / ctx.d_ref;

        let v_rel = ctx.xform.rel_vel_at(x_s);
        // Normal approaching speed (positive when mesh approaches SDF body along -n_sdf_s)
        let delta_dot = -dot3(v_rel, n_sdf_s);
        let p_eff = p_stat * (1.0 + ctx.diss * delta_dot).max(0.0);

        let f_n = scale3(n_sdf_s, p_eff * a_eff);
        let f_t = if ctx.mu > 0.0 {
            let v_t = sub3(v_rel, scale3(n_sdf_s, dot3(v_rel, n_sdf_s)));
            let vt_mag = norm3(v_t);
            let fac = if vt_mag > 1e-15 {
                (vt_mag / ctx.v_eps).tanh() / vt_mag
            } else {
                1.0 / ctx.v_eps
            };
            scale3(v_t, -ctx.mu * p_eff * a_eff * fac)
        } else {
            [0.0; 3]
        };

        let f_tot = add3(f_n, f_t);
        acc.f_s = add3(acc.f_s, f_tot);
        acc.t_s = add3(acc.t_s, cross3(sub3(x_s, ctx.xform.p_rel), f_tot));
        acc.fn_sum += p_eff * a_eff;
        acc.ft_sum += norm3(f_t);
        acc.area_sum += a_eff;
        if p_eff > acc.p_max {
            acc.p_max = p_eff;
        }
        if pen > acc.pen_max {
            acc.pen_max = pen;
        }
        let pa = p_eff * a_eff;
        acc.cp_num_s = add3(acc.cp_num_s, scale3(x_s, pa));
        acc.cp_den += pa;
    }
}

#[inline]
fn eval_leaf_with_phis(
    v_s: [[f64; 3]; 3],
    phis: [f64; 3],
    phi_c: f64,
    r_tri: f64,
    ctx: &PassCtx<'_>,
    acc: &mut Accum,
) {
    if phis[0] < 0.0 && phis[1] < 0.0 && phis[2] < 0.0 {
        process_leaf_sdf(v_s[0], v_s[1], v_s[2], ctx, acc);
    } else if phis[0] < 0.0 || phis[1] < 0.0 || phis[2] < 0.0 {
        let (sub_tris, n_sub) = clip_tri_halfspace(v_s, phis);
        for &st in &sub_tris[..n_sub] {
            process_leaf_sdf(st[0], st[1], st[2], ctx, acc);
        }
    } else if phi_c < 1.05 * r_tri + 1e-12 {
        process_leaf_sdf(v_s[0], v_s[1], v_s[2], ctx, acc);
    }
}

#[inline]
fn projected_midpoints(
    al: [f64; 3],
    bl: [f64; 3],
    cl: [f64; 3],
    a_s: [f64; 3],
    b_s: [f64; 3],
    c_s: [f64; 3],
    ctx: &PassCtx<'_>,
) -> ([f64; 3], [f64; 3], [f64; 3], [f64; 3], [f64; 3], [f64; 3], f64) {
    let ab_flat = scale3(add3(al, bl), 0.5);
    let bc_flat = scale3(add3(bl, cl), 0.5);
    let ca_flat = scale3(add3(cl, al), 0.5);
    let mut abl = ab_flat;
    let mut bcl = bc_flat;
    let mut cal = ca_flat;
    let mut sagitta = 0.0f64;
    if let Some(ms) = ctx.mesh_sdf {
        if let Some(p) = ms.project_surface_local(ab_flat) {
            sagitta = sagitta.max(norm3(sub3(p, ab_flat)));
            abl = p;
        }
        if let Some(p) = ms.project_surface_local(bc_flat) {
            sagitta = sagitta.max(norm3(sub3(p, bc_flat)));
            bcl = p;
        }
        if let Some(p) = ms.project_surface_local(ca_flat) {
            sagitta = sagitta.max(norm3(sub3(p, ca_flat)));
            cal = p;
        }
    }
    let (ab_s, bc_s, ca_s) = if sagitta > 0.0 {
        (ctx.xform.point(abl), ctx.xform.point(bcl), ctx.xform.point(cal))
    } else {
        (
            scale3(add3(a_s, b_s), 0.5),
            scale3(add3(b_s, c_s), 0.5),
            scale3(add3(c_s, a_s), 0.5),
        )
    };
    (abl, bcl, cal, ab_s, bc_s, ca_s, sagitta)
}

#[inline]
fn is_threaded_screw(sdf: Option<&HydroSdf>) -> bool {
    match sdf {
        Some(HydroSdf::ThreadedScrew { .. }) => true,
        Some(HydroSdf::Transformed { inner, .. }) => is_threaded_screw(Some(inner.as_ref())),
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn recurse_tri_known(
    al: [f64; 3],
    bl: [f64; 3],
    cl: [f64; 3],
    a_s: [f64; 3],
    b_s: [f64; 3],
    c_s: [f64; 3],
    pa: f64,
    pb: f64,
    pc: f64,
    phi_c: f64,
    r_tri: f64,
    ctx: &PassCtx<'_>,
    depth: usize,
    acc: &mut Accum,
) {
    if depth == 0 {
        if pa < 0.0 && pb < 0.0 && pc < 0.0 {
            process_leaf_sdf(a_s, b_s, c_s, ctx, acc);
        } else if pa < 0.0 || pb < 0.0 || pc < 0.0 {
            let (sub_tris, n_sub) = clip_tri_halfspace([a_s, b_s, c_s], [pa, pb, pc]);
            for &st in &sub_tris[..n_sub] {
                process_leaf_sdf(st[0], st[1], st[2], ctx, acc);
            }
        } else if phi_c < 0.0 {
            // Small body poking into interior of triangle while all 3 vertices >= 0: subdivide once
            let (_abl, _bcl, _cal, ab_s, bc_s, ca_s, _sag) =
                projected_midpoints(al, bl, cl, a_s, b_s, c_s, ctx);
            let p_ab = ctx.sdf.eval(ab_s);
            let p_bc = ctx.sdf.eval(bc_s);
            let p_ca = ctx.sdf.eval(ca_s);
            let children = [
                ([a_s, ab_s, ca_s], [pa, p_ab, p_ca]),
                ([b_s, bc_s, ab_s], [pb, p_bc, p_ab]),
                ([c_s, ca_s, bc_s], [pc, p_ca, p_bc]),
                ([ab_s, bc_s, ca_s], [p_ab, p_bc, p_ca]),
            ];
            for (vs, ps) in children {
                let cen_ch = scale3(add3(add3(vs[0], vs[1]), vs[2]), 1.0 / 3.0);
                let r_ch = norm3(sub3(vs[0], cen_ch))
                    .max(norm3(sub3(vs[1], cen_ch)))
                    .max(norm3(sub3(vs[2], cen_ch)));
                let phi_ch = ctx.sdf.eval(cen_ch);
                if phi_ch <= 1.05 * r_ch + 1e-12 {
                    eval_leaf_with_phis(vs, ps, phi_ch, r_ch, ctx, acc);
                }
            }
        } else if phi_c < 1.05 * r_tri + 1e-12 {
            process_leaf_sdf(a_s, b_s, c_s, ctx, acc);
        }
        return;
    }

    if pa < 0.0 && pb < 0.0 && pc < 0.0 && ctx.mesh_sdf.is_none() {
        process_leaf_sdf(a_s, b_s, c_s, ctx, acc);
        return;
    }

    let (abl, bcl, cal, ab_s, bc_s, ca_s, sagitta) =
        projected_midpoints(al, bl, cl, a_s, b_s, c_s, ctx);

    if pa < 0.0 && pb < 0.0 && pc < 0.0 {
        let pen_avg = -(pa + pb + pc) / 3.0;
        let floor_frac = if is_threaded_screw(ctx.mesh_sdf) { 5e-4 } else { 1e-5 };
        let tol = (0.01 * pen_avg).max(floor_frac * ctx.d_ref);
        if sagitta <= tol {
            process_leaf_sdf(a_s, b_s, c_s, ctx, acc);
            return;
        }
    }

    let p_ab = ctx.sdf.eval(ab_s);
    let p_bc = ctx.sdf.eval(bc_s);
    let p_ca = ctx.sdf.eval(ca_s);

    let children = [
        ([al, abl, cal], [a_s, ab_s, ca_s], [pa, p_ab, p_ca]),
        ([bl, bcl, abl], [b_s, bc_s, ab_s], [pb, p_bc, p_ab]),
        ([cl, cal, bcl], [c_s, ca_s, bc_s], [pc, p_ca, p_bc]),
        ([abl, bcl, cal], [ab_s, bc_s, ca_s], [p_ab, p_bc, p_ca]),
    ];
    for (vl, vs, ps) in children {
        let cen_ch = scale3(add3(add3(vs[0], vs[1]), vs[2]), 1.0 / 3.0);
        let r_ch = norm3(sub3(vs[0], cen_ch))
            .max(norm3(sub3(vs[1], cen_ch)))
            .max(norm3(sub3(vs[2], cen_ch)));
        if let Some((lo, hi)) = ctx.sdf_bounds {
            let lim = 1.05 * r_ch + 1e-12;
            if box_dist2(lo, hi, cen_ch) > lim * lim {
                continue;
            }
        }
        let phi_ch = ctx.sdf.eval(cen_ch);
        if phi_ch > 1.05 * r_ch + 1e-12 {
            continue;
        }
        recurse_tri_known(
            vl[0],
            vl[1],
            vl[2],
            vs[0],
            vs[1],
            vs[2],
            ps[0],
            ps[1],
            ps[2],
            phi_ch,
            r_ch,
            ctx,
            depth - 1,
            acc,
        );
    }
}

#[inline]
fn eval_root_tri(
    al: [f64; 3],
    bl: [f64; 3],
    cl: [f64; 3],
    ctx: &PassCtx<'_>,
    max_adapt: usize,
    acc: &mut Accum,
) {
    let a_s = ctx.xform.point(al);
    let b_s = ctx.xform.point(bl);
    let c_s = ctx.xform.point(cl);
    let cen_s = scale3(add3(add3(a_s, b_s), c_s), 1.0 / 3.0);
    let r_tri = norm3(sub3(a_s, cen_s))
        .max(norm3(sub3(b_s, cen_s)))
        .max(norm3(sub3(c_s, cen_s)));
    // Exact AABB overlap culling (Z first for threaded screws / axial parts) before SDF eval.
    // Pad when `mesh_sdf` is present so curved-surface midpoint bulge is never falsely culled.
    if let Some((lo, hi)) = ctx.sdf_bounds {
        let pad = if ctx.mesh_sdf.is_some() {
            0.35 * r_tri + 1e-12
        } else {
            1e-12
        };
        if a_s[2].max(b_s[2]).max(c_s[2]) + pad < lo[2]
            || a_s[2].min(b_s[2]).min(c_s[2]) - pad > hi[2]
        {
            return;
        }
        if a_s[0].max(b_s[0]).max(c_s[0]) + pad < lo[0]
            || a_s[0].min(b_s[0]).min(c_s[0]) - pad > hi[0]
        {
            return;
        }
        if a_s[1].max(b_s[1]).max(c_s[1]) + pad < lo[1]
            || a_s[1].min(b_s[1]).min(c_s[1]) - pad > hi[1]
        {
            return;
        }
    }
    let lim = 1.05 * r_tri + 1e-12;
    let phi_c = ctx.sdf.eval(cen_s);
    if phi_c > lim {
        return;
    }
    let pa = ctx.sdf.eval(a_s);
    let pb = ctx.sdf.eval(b_s);
    let pc = ctx.sdf.eval(c_s);
    recurse_tri_known(
        al,
        bl,
        cl,
        a_s,
        b_s,
        c_s,
        pa,
        pb,
        pc,
        phi_c,
        r_tri,
        ctx,
        max_adapt,
        acc,
    );
}

#[inline]
fn eval_block(
    blk: &MeshBlock,
    mesh: &SurfaceQuadMesh,
    ctx: &PassCtx<'_>,
    max_adapt: usize,
    acc: &mut Accum,
) {
    let bcen_s = ctx.xform.point(blk.cen);
    let lim = 1.06 * blk.rad + 1e-12;
    if let Some((lo, hi)) = ctx.sdf_bounds {
        let pad = if ctx.mesh_sdf.is_some() {
            0.06 * blk.rad + 1e-12
        } else {
            1e-12
        };
        let half_padded = [blk.half[0] + pad, blk.half[1] + pad, blk.half[2] + pad];
        if ctx.xform.obb_disjoint_from_aabb(bcen_s, half_padded, lo, hi) {
            return;
        }
        if box_dist2(lo, hi, bcen_s) > lim * lim {
            return;
        }
    }
    if ctx.sdf.eval(bcen_s) > lim {
        return;
    }
    let end = blk.start as usize + blk.len as usize;
    for &[i0, i1, i2] in &mesh.tris[blk.start as usize..end] {
        eval_root_tri(
            mesh.verts[i0 as usize],
            mesh.verts[i1 as usize],
            mesh.verts[i2 as usize],
            ctx,
            max_adapt,
            acc,
        );
    }
}

/// Result of a single-sided surface-patch pass (`mesh` on `kin_mesh` against `sdf` on `kin_sdf`).
#[derive(Clone, Copy, Debug, Default)]
pub struct SurfacePassEval {
    pub force_mesh: [f64; 3],
    pub torque_mesh: [f64; 3],
    pub force_sdf: [f64; 3],
    pub torque_sdf: [f64; 3],
    pub fn_sum: f64,
    pub ft_sum: f64,
    pub patch_area: f64,
    pub peak_pressure: f64,
    pub max_penetration: f64,
    pub pressure_centroid: [f64; 3],
}

#[inline]
fn finish_pass_eval(acc: &Accum, kin_mesh: &BodyKin, kin_sdf: &BodyKin) -> SurfacePassEval {
    let f_mesh = qrot(kin_sdf.quat, acc.f_s);
    let t_mesh = qrot(kin_sdf.quat, acc.t_s);
    let force_sdf = scale3(f_mesh, -1.0);
    // Compute world-origin moment directly from (pos_mesh x force_mesh + torque_mesh) so
    // action-reaction angular momentum closure holds to machine precision without sum cancellation.
    let m_origin = add3(cross3(kin_mesh.pos, f_mesh), t_mesh);
    let torque_sdf = sub3(scale3(m_origin, -1.0), cross3(kin_sdf.pos, force_sdf));
    let pressure_centroid = if acc.cp_den > 1e-20 {
        kin_sdf.world_point(scale3(acc.cp_num_s, 1.0 / acc.cp_den))
    } else {
        [0.0; 3]
    };

    SurfacePassEval {
        force_mesh: f_mesh,
        torque_mesh: t_mesh,
        force_sdf,
        torque_sdf,
        fn_sum: acc.fn_sum,
        ft_sum: acc.ft_sum,
        patch_area: acc.area_sum,
        peak_pressure: acc.p_max,
        max_penetration: acc.pen_max,
        pressure_centroid,
    }
}

/// 4-point Gauss-Legendre nodes and weights on `[0, 1]`.
const GL4_01: [(f64, f64); 4] = [
    (0.06943184420297371, 0.17392742256872693),
    (0.33000947820757187, 0.3260725774312731),
    (0.6699905217924281, 0.3260725774312731),
    (0.9305681557970263, 0.17392742256872693),
];

/// 2-point Gauss-Legendre nodes and weights on `[0, 1]`.
const GL2_01: [(f64, f64); 2] = [
    (0.21132486540518713, 0.5),
    (0.7886751345948129, 0.5),
];

/// Exact 1D helical-symmetry surface quadrature for a coaxial `ThreadedScrew` surface `M`
/// evaluated against a coaxial `ThreadedScrew` SDF `S` of identical pitch.
///
/// Along any helical fiber at fixed profile coordinate `u`, the relative helical phase
/// `u_s = wrap_period(u + dz - (P / 2π) dθ, P)` and cylindrical relative velocity `(0, ω_z r, v_z)`
/// are invariant with respect to `z` and `θ`. The axial integral over the interior overlap is
/// evaluated analytically in closed form (including fractional-turn transverse terms via exact
/// trigonometric antiderivatives), and end-cap transition strips of width `|φ_rad|` use exact
/// 2-point Gauss-Legendre quadrature.
#[allow(clippy::too_many_arguments)]
fn eval_coaxial_screw_pass(
    major_m: f64,
    minor_m: f64,
    len_m: f64,
    int_m: bool,
    kin_mesh: &BodyKin,
    major_s: f64,
    minor_s: f64,
    len_s: f64,
    int_s: bool,
    kin_sdf: &BodyKin,
    pitch: f64,
    d_ref: f64,
    params: &HydroContactParams,
) -> SurfacePassEval {
    let xform = RelXform::from_pair(kin_mesh, kin_sdf);
    let dz = xform.p_rel[2];
    let dtheta = 2.0 * xform.q_rel[3].atan2(xform.q_rel[0]);
    let vz = xform.v_rel0[2];
    let wz = xform.w_rel_in_sdf[2];

    let half_lm = 0.5 * len_m;
    let half_ls = 0.5 * len_s;
    let z_lo = (-half_lm + dz).max(-half_ls);
    let z_hi = (half_lm + dz).min(half_ls);
    if z_hi <= z_lo + 1e-15 {
        return SurfacePassEval::default();
    }

    let d_ref = d_ref.max(1e-9);
    let eh = params.hydro_modulus.max(0.0);
    let diss = params.dissipation.max(0.0);
    let mu = params.friction.max(0.0);
    let v_eps = params.v_eps.max(1e-12);
    let k_hel = pitch / TAU;
    let omega = TAU / pitch;
    let inv_omega = k_hel;
    let inv_omega2 = inv_omega * inv_omega;
    let sgn = if !int_m { 1.0 } else { -1.0 };

    let (w_c, w_r, half_p) = screw_profile_params(major_m, minor_m, pitch);
    let prof = [
        (-half_p, minor_m),
        (-w_r, minor_m),
        (-w_c, major_m),
        (w_c, major_m),
        (w_r, minor_m),
        (half_p, minor_m),
    ];

    let eval_s_rad = |u_m: f64, r_m: f64| -> (f64, [f64; 3]) {
        let u_s = wrap_period(u_m + dz - k_hel * dtheta, pitch);
        eval_threaded_screw_grad([r_m, 0.0, u_s], major_s, minor_s, pitch, 1.0e9, int_s)
    };

    let traction_cyl = |pen: f64, n_sdf: [f64; 3], v_rel: [f64; 3]| -> (f64, [f64; 3], f64) {
        let p_stat = eh * pen / d_ref;
        let delta_dot = -dot3(v_rel, n_sdf);
        let p_eff = p_stat * (1.0 + diss * delta_dot).max(0.0);
        let f_n = scale3(n_sdf, p_eff);
        let (f_t, ft_mag) = if mu > 0.0 {
            let v_t = sub3(v_rel, scale3(n_sdf, dot3(v_rel, n_sdf)));
            let vt_mag = norm3(v_t);
            let fac = if vt_mag > 1e-15 {
                (vt_mag / v_eps).tanh() / vt_mag
            } else {
                1.0 / v_eps
            };
            let ft = scale3(v_t, -mu * p_eff * fac);
            (ft, norm3(ft))
        } else {
            ([0.0; 3], 0.0)
        };
        (p_eff, add3(f_n, f_t), ft_mag)
    };

    let mut acc = Accum::default();

    for iu in 0..5 {
        let (u0, r0) = prof[iu];
        let (u1, r1) = prof[iu + 1];
        let seg_du = u1 - u0;
        let seg_dr = r1 - r0;
        let is_flank = seg_dr.abs() > 1e-12;
        if seg_du.abs() < 1e-15 && !is_flank {
            continue;
        }
        let n_sub = if is_flank { 4usize } else { 2usize };

        for isub in 0..n_sub {
            let t_a0 = (isub as f64) / (n_sub as f64);
            let t_b0 = ((isub + 1) as f64) / (n_sub as f64);
            let (pa, _) = eval_s_rad(u0 + t_a0 * seg_du, r0 + t_a0 * seg_dr);
            let (pb, _) = eval_s_rad(u0 + t_b0 * seg_du, r0 + t_b0 * seg_dr);

            let (t_lo, t_hi) = if pa < 0.0 && pb < 0.0 {
                (t_a0, t_b0)
            } else if pa < 0.0 && pb >= 0.0 {
                let frac = (-pa / (pb - pa).max(1e-30)).clamp(0.0, 1.0);
                (t_a0, t_a0 + frac * (t_b0 - t_a0))
            } else if pb < 0.0 && pa >= 0.0 {
                let frac = (pa / (pa - pb).max(1e-30)).clamp(0.0, 1.0);
                (t_a0 + frac * (t_b0 - t_a0), t_b0)
            } else {
                let t_mid = 0.5 * (t_a0 + t_b0);
                let (pm, _) = eval_s_rad(u0 + t_mid * seg_du, r0 + t_mid * seg_dr);
                if pm < 0.0 {
                    (t_a0, t_b0)
                } else {
                    continue;
                }
            };
            let dt_sub = t_hi - t_lo;
            if dt_sub <= 1e-15 {
                continue;
            }

            for &(xi, wi) in &GL4_01 {
                let t = t_lo + xi * dt_sub;
                let u = u0 + t * seg_du;
                let r = r0 + t * seg_dr;
                let (phi_rad, n_rad) = eval_s_rad(u, r);
                if phi_rad >= 0.0 {
                    continue;
                }
                let pen_rad = -phi_rad;

                let nx_r = sgn * r * seg_du;
                let nx_t = sgn * k_hel * seg_dr;
                let nx_z = -sgn * r * seg_dr;
                let jac = (nx_r * nx_r + nx_t * nx_t + nx_z * nx_z).sqrt();
                if jac < 1e-18 {
                    continue;
                }
                let nm = [nx_r / jac, nx_t / jac, nx_z / jac];
                // Surface area per unit axial length dz_s for this quadrature weight
                let w_z = jac * (wi * dt_sub) * omega;
                let v_rel = [0.0, wz * r, vz];
                let psi = dtheta - omega * (dz + u);

                let z_int_lo = z_lo.max(-half_ls + pen_rad);
                let z_int_hi = z_hi.min(half_ls - pen_rad);

                // 1. Interior axial overlap (exact closed-form integration in z_s)
                if z_int_hi > z_int_lo {
                    let align = (-dot3(n_rad, nm)).max(0.0);
                    if align > 1e-9 {
                        let a_per_z = w_z * align;
                        let (p_eff, f_cyl, ft_mag) = traction_cyl(pen_rad, n_rad, v_rel);
                        let len_int = z_int_hi - z_int_lo;
                        let th_a = omega * z_int_lo + psi;
                        let th_b = omega * z_int_hi + psi;
                        let (sa, ca) = th_a.sin_cos();
                        let (sb, cb) = th_b.sin_cos();
                        let ic = (sb - sa) * inv_omega;
                        let is_ = (ca - cb) * inv_omega;
                        let zma = z_int_lo - dz;
                        let zmb = z_int_hi - dz;
                        let izc = (zmb * sb - zma * sa) * inv_omega + (cb - ca) * inv_omega2;
                        let izs = (-zmb * cb + zma * ca) * inv_omega + (sb - sa) * inv_omega2;

                        let [fr, ft, fz] = f_cyl;
                        acc.f_s[0] += a_per_z * (fr * ic - ft * is_);
                        acc.f_s[1] += a_per_z * (fr * is_ + ft * ic);
                        acc.f_s[2] += a_per_z * fz * len_int;
                        acc.t_s[0] += a_per_z * (-ft * izc - fr * izs + r * fz * is_);
                        acc.t_s[1] += a_per_z * (-ft * izs + fr * izc - r * fz * ic);
                        acc.t_s[2] += a_per_z * r * ft * len_int;

                        let area_tot = a_per_z * len_int;
                        let pa_z = p_eff * a_per_z;
                        acc.fn_sum += p_eff * area_tot;
                        acc.ft_sum += ft_mag * area_tot;
                        acc.area_sum += area_tot;
                        if p_eff > acc.p_max {
                            acc.p_max = p_eff;
                        }
                        if pen_rad > acc.pen_max {
                            acc.pen_max = pen_rad;
                        }
                        acc.cp_num_s[0] += pa_z * r * ic;
                        acc.cp_num_s[1] += pa_z * r * is_;
                        acc.cp_num_s[2] += pa_z * 0.5 * (z_int_hi * z_int_hi - z_int_lo * z_int_lo);
                        acc.cp_den += p_eff * area_tot;
                    }
                }

                // 2. End-cap transition strips where phi_z = |z_s| - L_s/2 > phi_rad (exact 2-pt GL)
                let strips = [
                    (z_lo, z_int_lo.min(z_hi)),
                    (z_int_hi.max(z_lo), z_hi),
                ];
                for (za, zb) in strips {
                    let dz_st = zb - za;
                    if dz_st <= 1e-15 {
                        continue;
                    }
                    for &(gx, gw) in &GL2_01 {
                        let zs = za + gx * dz_st;
                        let phi_z = zs.abs() - half_ls;
                        if phi_z >= 0.0 {
                            continue;
                        }
                        let (pen, n_sdf) = if phi_z > phi_rad {
                            (-phi_z, [0.0, 0.0, if zs >= 0.0 { 1.0 } else { -1.0 }])
                        } else {
                            (pen_rad, n_rad)
                        };
                        let align = (-dot3(n_sdf, nm)).max(0.0);
                        if align <= 1e-9 {
                            continue;
                        }
                        let a_eff = w_z * align * (gw * dz_st);
                        let (p_eff, f_cyl, ft_mag) = traction_cyl(pen, n_sdf, v_rel);
                        let th = omega * zs + psi;
                        let (sn, cs) = th.sin_cos();
                        let [fr, ft, fz] = f_cyl;
                        let fx = (fr * cs - ft * sn) * a_eff;
                        let fy = (fr * sn + ft * cs) * a_eff;
                        let fz_w = fz * a_eff;
                        let x_s = [r * cs, r * sn, zs];
                        acc.f_s[0] += fx;
                        acc.f_s[1] += fy;
                        acc.f_s[2] += fz_w;
                        acc.t_s = add3(acc.t_s, cross3([x_s[0], x_s[1], zs - dz], [fx, fy, fz_w]));
                        let pa = p_eff * a_eff;
                        acc.fn_sum += pa;
                        acc.ft_sum += ft_mag * a_eff;
                        acc.area_sum += a_eff;
                        if p_eff > acc.p_max {
                            acc.p_max = p_eff;
                        }
                        if pen > acc.pen_max {
                            acc.pen_max = pen;
                        }
                        acc.cp_num_s = add3(acc.cp_num_s, scale3(x_s, pa));
                        acc.cp_den += pa;
                    }
                }
            }
        }
    }

    finish_pass_eval(&acc, kin_mesh, kin_sdf)
}

#[allow(clippy::too_many_arguments)]
fn try_coaxial_screw_pair(
    sdf_a: &HydroSdf,
    kin_a: &BodyKin,
    sdf_b: &HydroSdf,
    kin_b: &BodyKin,
    d_ref: f64,
    params: &HydroContactParams,
) -> Option<HydroContactEval> {
    let (
        HydroSdf::ThreadedScrew {
            major_r: ma,
            minor_r: mia,
            pitch: pa,
            length: la,
            is_internal: ia,
        },
        HydroSdf::ThreadedScrew {
            major_r: mb,
            minor_r: mib,
            pitch: pb,
            length: lb,
            is_internal: ib,
        },
    ) = (sdf_a, sdf_b)
    else {
        return None;
    };
    if ia == ib || *pa <= 1e-9 || (*pa - *pb).abs() > 1e-12 * pa.max(1e-6) {
        return None;
    }
    // Guard end-disk interference: external bolt end disks have radius minor_ext and lie in bore
    let (minor_ext, minor_int) = if !ia { (*mia, *mib) } else { (*mib, *mia) };
    if minor_ext > minor_int + 1e-12 {
        return None;
    }
    let xf = RelXform::from_pair(kin_a, kin_b);
    // Coaxial pose check: radial offset < 1e-7 m and axis tilt < 1e-6 rad (same axial direction)
    let r_off2 = xf.p_rel[0] * xf.p_rel[0] + xf.p_rel[1] * xf.p_rel[1];
    if r_off2 > 1e-14 {
        return None;
    }
    let z_ax = qrot(xf.q_rel, [0.0, 0.0, 1.0]);
    if z_ax[2] <= 0.0 || (z_ax[0] * z_ax[0] + z_ax[1] * z_ax[1]) > 1e-12 {
        return None;
    }
    // Coaxial velocity check: zero transverse relative translation / rotation
    let v_xy2 = xf.v_rel0[0] * xf.v_rel0[0] + xf.v_rel0[1] * xf.v_rel0[1];
    let w_xy2 = xf.w_rel_in_sdf[0] * xf.w_rel_in_sdf[0] + xf.w_rel_in_sdf[1] * xf.w_rel_in_sdf[1];
    if v_xy2 > 1e-18 || w_xy2 > 1e-18 {
        return None;
    }

    // Pass 1: B surface against A SDF
    let p1 = eval_coaxial_screw_pass(
        *mb, *mib, *lb, *ib, kin_b, *ma, *mia, *la, *ia, kin_a, *pa, d_ref, params,
    );
    // Pass 2: A surface against B SDF
    let p2 = eval_coaxial_screw_pass(
        *ma, *mia, *la, *ia, kin_a, *mb, *mib, *lb, *ib, kin_b, *pa, d_ref, params,
    );

    let fa = scale3(add3(p1.force_sdf, p2.force_mesh), 0.5);
    let ta = scale3(add3(p1.torque_sdf, p2.torque_mesh), 0.5);
    let fb = scale3(add3(p1.force_mesh, p2.force_sdf), 0.5);
    let tb = scale3(add3(p1.torque_mesh, p2.torque_sdf), 0.5);
    let fn_s = 0.5 * (p1.fn_sum + p2.fn_sum);
    let ft_s = 0.5 * (p1.ft_sum + p2.ft_sum);
    let area = 0.5 * (p1.patch_area + p2.patch_area);
    let cp = if p1.fn_sum + p2.fn_sum > 1e-20 {
        scale3(
            add3(
                scale3(p1.pressure_centroid, p1.fn_sum),
                scale3(p2.pressure_centroid, p2.fn_sum),
            ),
            1.0 / (p1.fn_sum + p2.fn_sum),
        )
    } else {
        [0.0; 3]
    };
    Some(HydroContactEval {
        force_a: fa,
        torque_a: ta,
        force_b: fb,
        torque_b: tb,
        fn_sum: fn_s,
        ft_sum: ft_s,
        patch_area: area,
        peak_pressure: p1.peak_pressure.max(p2.peak_pressure),
        max_penetration: p1.max_penetration.max(p2.max_penetration),
        pressure_centroid: cp,
    })
}

/// Evaluates surface-patch pressure quadrature of `mesh` (attached to `kin_mesh`) against
/// `sdf` (attached to `kin_sdf`).
///
/// Returned forces and torques satisfy exact action–reaction closure:
/// `force_sdf = -force_mesh` and `pos_sdf × force_sdf + torque_sdf = -(pos_mesh × force_mesh + torque_mesh)`.
#[allow(clippy::too_many_arguments)]
pub fn eval_surface_against_sdf(
    mesh: &SurfaceQuadMesh,
    mesh_sdf: Option<&HydroSdf>,
    kin_mesh: &BodyKin,
    sdf: &HydroSdf,
    kin_sdf: &BodyKin,
    d_ref: f64,
    params: &HydroContactParams,
) -> SurfacePassEval {
    eval_surface_against_sdf_ex(mesh, mesh_sdf, kin_mesh, sdf, kin_sdf, d_ref, params, true)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_surface_against_sdf_ex(
    mesh: &SurfaceQuadMesh,
    mesh_sdf: Option<&HydroSdf>,
    kin_mesh: &BodyKin,
    sdf: &HydroSdf,
    kin_sdf: &BodyKin,
    d_ref: f64,
    params: &HydroContactParams,
    parallel_tris: bool,
) -> SurfacePassEval {
    if mesh.tris.is_empty() {
        return SurfacePassEval::default();
    }

    let xform = RelXform::from_pair(kin_mesh, kin_sdf);
    let sdf_bounds = sdf.bounds();

    if !mesh.blocks.is_empty() {
        let root_cen_s = xform.point(mesh.cen);
        let root_lim = 1.06 * mesh.rad + 1e-12;
        if let Some((lo, hi)) = sdf_bounds
            && box_dist2(lo, hi, root_cen_s) > root_lim * root_lim
        {
            return SurfacePassEval::default();
        }
        if sdf.eval(root_cen_s) > root_lim {
            return SurfacePassEval::default();
        }
    }

    let ctx = PassCtx {
        xform: &xform,
        sdf,
        sdf_bounds,
        mesh_sdf,
        d_ref: d_ref.max(1e-9),
        eh: params.hydro_modulus.max(0.0),
        diss: params.dissipation.max(0.0),
        mu: params.friction.max(0.0),
        v_eps: params.v_eps.max(1e-12),
    };

    let acc = if mesh.blocks.is_empty() {
        let mut a = Accum::default();
        for &[i0, i1, i2] in &mesh.tris {
            eval_root_tri(
                mesh.verts[i0 as usize],
                mesh.verts[i1 as usize],
                mesh.verts[i2 as usize],
                &ctx,
                params.max_adapt,
                &mut a,
            );
        }
        a
    } else if parallel_tris && mesh.tris.len() >= 256 && mesh.blocks.len() > 1 {
        mesh.blocks
            .par_iter()
            .fold(Accum::default, |mut a, blk| {
                eval_block(blk, mesh, &ctx, params.max_adapt, &mut a);
                a
            })
            .reduce(Accum::default, Accum::merge)
    } else {
        let mut a = Accum::default();
        for blk in &mesh.blocks {
            eval_block(blk, mesh, &ctx, params.max_adapt, &mut a);
        }
        a
    };

    finish_pass_eval(&acc, kin_mesh, kin_sdf)
}

/// Evaluates hydroelastic contact between pair $(A, B)$.
///
/// * If one shape is an infinite `Plane` and the other is finite, evaluates the finite surface
///   mesh against the `Plane` SDF (invariant to ordering $A \leftrightarrow B$).
/// * If both shapes are finite and both meshes are provided (or generated from `samples > 0`),
///   evaluates symmetric two-way pressure-patch quadrature and averages $\frac{1}{2}(B\to A + A\to B)$,
///   preserving exact action–reaction closure and $A \leftrightarrow B$ symmetry.
#[allow(clippy::too_many_arguments)]
pub fn eval_hydroelastic_pair(
    sdf_a: &HydroSdf,
    mesh_a: Option<&SurfaceQuadMesh>,
    kin_a: &BodyKin,
    sdf_b: &HydroSdf,
    mesh_b: Option<&SurfaceQuadMesh>,
    kin_b: &BodyKin,
    params: &HydroContactParams,
    samples: usize,
) -> HydroContactEval {
    eval_hydroelastic_pair_ex(sdf_a, mesh_a, kin_a, sdf_b, mesh_b, kin_b, params, samples, true)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_hydroelastic_pair_ex(
    sdf_a: &HydroSdf,
    mesh_a: Option<&SurfaceQuadMesh>,
    kin_a: &BodyKin,
    sdf_b: &HydroSdf,
    mesh_b: Option<&SurfaceQuadMesh>,
    kin_b: &BodyKin,
    params: &HydroContactParams,
    samples: usize,
    parallel_tris: bool,
) -> HydroContactEval {
    let inf_a = sdf_a.is_infinite();
    let inf_b = sdf_b.is_infinite();

    let d_ref = if params.d_ref > 0.0 {
        params.d_ref
    } else if inf_a && !inf_b {
        sdf_b.default_d_ref()
    } else if inf_b && !inf_a {
        sdf_a.default_d_ref()
    } else {
        sdf_a.default_d_ref().min(sdf_b.default_d_ref())
    };

    if inf_a && inf_b {
        return HydroContactEval::default();
    }

    if inf_a {
        let owned_b;
        let mb = match mesh_b {
            Some(m) => m,
            None => {
                owned_b = sdf_b.build_surface_mesh(samples.max(8));
                match owned_b.as_ref() {
                    Some(m) => m,
                    None => return HydroContactEval::default(),
                }
            }
        };
        let p = eval_surface_against_sdf_ex(
            mb,
            Some(sdf_b),
            kin_b,
            sdf_a,
            kin_a,
            d_ref,
            params,
            parallel_tris,
        );
        return HydroContactEval {
            force_a: p.force_sdf,
            torque_a: p.torque_sdf,
            force_b: p.force_mesh,
            torque_b: p.torque_mesh,
            fn_sum: p.fn_sum,
            ft_sum: p.ft_sum,
            patch_area: p.patch_area,
            peak_pressure: p.peak_pressure,
            max_penetration: p.max_penetration,
            pressure_centroid: p.pressure_centroid,
        };
    }

    if inf_b {
        let owned_a;
        let ma = match mesh_a {
            Some(m) => m,
            None => {
                owned_a = sdf_a.build_surface_mesh(samples.max(8));
                match owned_a.as_ref() {
                    Some(m) => m,
                    None => return HydroContactEval::default(),
                }
            }
        };
        let p = eval_surface_against_sdf_ex(
            ma,
            Some(sdf_a),
            kin_a,
            sdf_b,
            kin_b,
            d_ref,
            params,
            parallel_tris,
        );
        return HydroContactEval {
            force_a: p.force_mesh,
            torque_a: p.torque_mesh,
            force_b: p.force_sdf,
            torque_b: p.torque_sdf,
            fn_sum: p.fn_sum,
            ft_sum: p.ft_sum,
            patch_area: p.patch_area,
            peak_pressure: p.peak_pressure,
            max_penetration: p.max_penetration,
            pressure_centroid: p.pressure_centroid,
        };
    }

    // Exact coaxial helical-symmetry fast path for ThreadedScrew-ThreadedScrew pairs
    if (mesh_a.is_some() || samples > 0)
        && (mesh_b.is_some() || samples > 0)
        && let Some(ev) = try_coaxial_screw_pair(sdf_a, kin_a, sdf_b, kin_b, d_ref, params)
    {
        return ev;
    }

    // Both finite
    let owned_a;
    let owned_b;
    let ma_opt = match mesh_a {
        Some(m) => Some(m),
        None if samples > 0 => {
            owned_a = sdf_a.build_surface_mesh(samples);
            owned_a.as_ref()
        }
        None => None,
    };
    let mb_opt = match mesh_b {
        Some(m) => Some(m),
        None if samples > 0 => {
            owned_b = sdf_b.build_surface_mesh(samples);
            owned_b.as_ref()
        }
        None => None,
    };

    match (ma_opt, mb_opt) {
        (Some(ma), Some(mb)) => {
            // Single combined Rayon dispatch across Pass 1 (B->A) and Pass 2 (A->B) blocks
            let (p1, p2) = if parallel_tris
                && !mb.blocks.is_empty()
                && !ma.blocks.is_empty()
                && (mb.tris.len() + ma.tris.len()) >= 256
                && (mb.blocks.len() + ma.blocks.len()) > 1
            {
                let xf1 = RelXform::from_pair(kin_b, kin_a);
                let sb1 = sdf_a.bounds();
                let active1 = {
                    let rc = xf1.point(mb.cen);
                    let rl = 1.06 * mb.rad + 1e-12;
                    let box_ok = sb1.is_none_or(|(lo, hi)| box_dist2(lo, hi, rc) <= rl * rl);
                    box_ok && sdf_a.eval(rc) <= rl
                };
                let xf2 = RelXform::from_pair(kin_a, kin_b);
                let sb2 = sdf_b.bounds();
                let active2 = {
                    let rc = xf2.point(ma.cen);
                    let rl = 1.06 * ma.rad + 1e-12;
                    let box_ok = sb2.is_none_or(|(lo, hi)| box_dist2(lo, hi, rc) <= rl * rl);
                    box_ok && sdf_b.eval(rc) <= rl
                };
                let d_ref_c = d_ref.max(1e-9);
                let eh = params.hydro_modulus.max(0.0);
                let diss = params.dissipation.max(0.0);
                let mu = params.friction.max(0.0);
                let v_eps = params.v_eps.max(1e-12);
                let ctx1 = PassCtx { xform: &xf1, sdf: sdf_a, sdf_bounds: sb1, mesh_sdf: Some(sdf_b), d_ref: d_ref_c, eh, diss, mu, v_eps };
                let ctx2 = PassCtx { xform: &xf2, sdf: sdf_b, sdf_bounds: sb2, mesh_sdf: Some(sdf_a), d_ref: d_ref_c, eh, diss, mu, v_eps };
                let n1 = if active1 { mb.blocks.len() } else { 0 };
                let n2 = if active2 { ma.blocks.len() } else { 0 };
                let (acc1, acc2) = if n1 + n2 == 0 {
                    (Accum::default(), Accum::default())
                } else {
                    (0..(n1 + n2))
                        .into_par_iter()
                        .fold(
                            || (Accum::default(), Accum::default()),
                            |(mut a1, mut a2), idx| {
                                if idx < n1 {
                                    eval_block(&mb.blocks[idx], mb, &ctx1, params.max_adapt, &mut a1);
                                } else {
                                    eval_block(&ma.blocks[idx - n1], ma, &ctx2, params.max_adapt, &mut a2);
                                }
                                (a1, a2)
                            },
                        )
                        .reduce(
                            || (Accum::default(), Accum::default()),
                            |(a1, a2), (b1, b2)| (a1.merge(b1), a2.merge(b2)),
                        )
                };
                (
                    if active1 { finish_pass_eval(&acc1, kin_b, kin_a) } else { SurfacePassEval::default() },
                    if active2 { finish_pass_eval(&acc2, kin_a, kin_b) } else { SurfacePassEval::default() },
                )
            } else {
                let p1 = eval_surface_against_sdf_ex(
                    mb,
                    Some(sdf_b),
                    kin_b,
                    sdf_a,
                    kin_a,
                    d_ref,
                    params,
                    false,
                );
                let p2 = eval_surface_against_sdf_ex(
                    ma,
                    Some(sdf_a),
                    kin_a,
                    sdf_b,
                    kin_b,
                    d_ref,
                    params,
                    false,
                );
                (p1, p2)
            };

            let fa = scale3(add3(p1.force_sdf, p2.force_mesh), 0.5);
            let ta = scale3(add3(p1.torque_sdf, p2.torque_mesh), 0.5);
            let fb = scale3(add3(p1.force_mesh, p2.force_sdf), 0.5);
            let tb = scale3(add3(p1.torque_mesh, p2.torque_sdf), 0.5);
            let fn_s = 0.5 * (p1.fn_sum + p2.fn_sum);
            let ft_s = 0.5 * (p1.ft_sum + p2.ft_sum);
            let area = 0.5 * (p1.patch_area + p2.patch_area);
            let cp = if p1.fn_sum + p2.fn_sum > 1e-20 {
                scale3(
                    add3(
                        scale3(p1.pressure_centroid, p1.fn_sum),
                        scale3(p2.pressure_centroid, p2.fn_sum),
                    ),
                    1.0 / (p1.fn_sum + p2.fn_sum),
                )
            } else {
                [0.0; 3]
            };
            HydroContactEval {
                force_a: fa,
                torque_a: ta,
                force_b: fb,
                torque_b: tb,
                fn_sum: fn_s,
                ft_sum: ft_s,
                patch_area: area,
                peak_pressure: p1.peak_pressure.max(p2.peak_pressure),
                max_penetration: p1.max_penetration.max(p2.max_penetration),
                pressure_centroid: cp,
            }
        }
        (None, Some(mb)) => {
            let p = eval_surface_against_sdf_ex(
                mb,
                Some(sdf_b),
                kin_b,
                sdf_a,
                kin_a,
                d_ref,
                params,
                parallel_tris,
            );
            HydroContactEval {
                force_a: p.force_sdf,
                torque_a: p.torque_sdf,
                force_b: p.force_mesh,
                torque_b: p.torque_mesh,
                fn_sum: p.fn_sum,
                ft_sum: p.ft_sum,
                patch_area: p.patch_area,
                peak_pressure: p.peak_pressure,
                max_penetration: p.max_penetration,
                pressure_centroid: p.pressure_centroid,
            }
        }
        (Some(ma), None) => {
            let p = eval_surface_against_sdf_ex(
                ma,
                Some(sdf_a),
                kin_a,
                sdf_b,
                kin_b,
                d_ref,
                params,
                parallel_tris,
            );
            HydroContactEval {
                force_a: p.force_mesh,
                torque_a: p.torque_mesh,
                force_b: p.force_sdf,
                torque_b: p.torque_sdf,
                fn_sum: p.fn_sum,
                ft_sum: p.ft_sum,
                patch_area: p.patch_area,
                peak_pressure: p.peak_pressure,
                max_penetration: p.max_penetration,
                pressure_centroid: p.pressure_centroid,
            }
        }
        (None, None) => HydroContactEval::default(),
    }
}
